//! The card side. The first test needs no device; the others run only with
//! `VCSTORE_TEST_DEVICE` set (`1`: the default adapter, `warp`: WARP), with the debug
//! layer, one at a time (`--test-threads=1`).

use std::sync::Arc;
use std::time::Duration;

use vcs_graph::{Width, WriteLabel};
use vcs_mem::{AlwaysCopy, FakeTitle, Mem, Protection, TitleMemory};
use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::core::PCSTR;

use super::*;
use crate::d3d12::{D3d12Host, D3d12Rec, create_device};
use crate::host::{Host, HostKind, HostPriority, HostQueueId};
use crate::mem_bridge::{MemBridge, MemOver, MemUse, Tap};

#[test]
fn differ_finds_the_runs_that_changed() {
    let a = vec![0u8; 40];
    let mut b = a.clone();
    assert!(differ(&a, &b).is_empty());
    b[3] = 1;
    b[4] = 2;
    b[17] = 9;
    b[39] = 1;
    assert_eq!(differ(&a, &b), vec![(3, 5), (17, 18), (39, 40)]);
}

/// The byte-by-byte comparison [`differ`] must give: runs of changed bytes, those that
/// touch joined.
fn differ_bytes(a: &[u8], b: &[u8]) -> Vec<(usize, usize)> {
    let mut out: Vec<(usize, usize)> = Vec::new();
    for i in 0..a.len().min(b.len()) {
        if a[i] != b[i] {
            match out.last_mut() {
                Some((_, end)) if *end == i => *end = i + 1,
                _ => out.push((i, i + 1)),
            }
        }
    }
    out
}

/// A small generator of test bytes (xorshift), so the cases are the same every run.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

/// Random buffers, at every length and offset near the word and block edges, with changes
/// from none to all bytes, single bits and whole stretches: the runs are the byte-by-byte
/// ones, exactly.
#[test]
fn differ_gives_the_byte_by_byte_runs() {
    let mut r = Rng(0x9e37_79b9_7f4a_7c15);
    let base: Vec<u8> = (0..4096).map(|_| r.next() as u8).collect();
    let mut cases = 0;
    for density in [0u64, 1, 8, 64, 128, 250, 256] {
        for len in (0..130).chain([255, 256, 257, 1000, 4000]) {
            for off in [0usize, 1, 3, 7, 8, 31] {
                let a = &base[off..off + len];
                let mut b = a.to_vec();
                for x in &mut b {
                    // `density` in 256 bytes changed: one bit, or the whole byte.
                    let v = r.next();
                    if (v & 0xff) < density {
                        *x ^= if v & 0x100 != 0 { 1 << ((v >> 9) & 7) } else { ((v >> 16) as u8) | 1 };
                    }
                }
                // Stretches changed whole, across word and block edges.
                if len > 40 && density == 8 {
                    for x in &mut b[5..37] {
                        *x = !*x;
                    }
                }
                assert_eq!(differ(a, &b), differ_bytes(a, &b), "density {density}, len {len}, offset {off}");
                cases += 1;
            }
        }
    }
    // Buffers of different lengths: the common part.
    let (a, mut b) = (base[..100].to_vec(), base[..77].to_vec());
    b[76] ^= 0x80;
    assert_eq!(differ(&a, &b), vec![(76, 77)]);
    assert_eq!(differ(&b, &a), vec![(76, 77)]);
    assert!(cases > 5000);
}

/// What the word-wise diff costs against the byte-by-byte one over 16 MiB with one byte in
/// 64 changed (a retire's case: millions of runs of a few bytes). No timing is asserted:
/// `cargo test --release -p vcs-gpu-back --lib -- differ_over --nocapture` prints it.
#[test]
fn differ_over_sixteen_mebibytes() {
    let mut r = Rng(7);
    let a: Vec<u8> = (0..16 << 20).map(|_| r.next() as u8).collect();
    let mut b = a.clone();
    for x in &mut b {
        if r.next().trailing_zeros() >= 6 {
            *x ^= 0x5a;
        }
    }
    let t = std::time::Instant::now();
    let words = differ(&a, &b);
    let word_took = t.elapsed();
    let t = std::time::Instant::now();
    let bytes = differ_bytes(&a, &b);
    let byte_took = t.elapsed();
    assert_eq!(words, bytes);
    println!("{} runs: by words {word_took:?}, byte by byte {byte_took:?}", words.len());
}

pub(crate) fn device() -> Option<ID3D12Device> {
    let v = std::env::var("VCSTORE_TEST_DEVICE").ok()?;
    Some(create_device(v.eq_ignore_ascii_case("warp"), true).expect("a device"))
}

/// 4 GiB of title addresses from 1 GiB (the run's window is the title's whole one).
const WINDOW: Span = Span::new(1 << 30, 5 << 30);
const SEC: u64 = 1;
/// The section's view, and a second view of it.
const AT: u64 = (1 << 30) + 0x40_0000;
const ALIAS: u64 = (1 << 30) + 0x80_0000;
const SEC_BYTES: u64 = 0x2_0000;

/// Reads `src` through a root view, writes `dst` through another: every dword + 1
/// (`mode` 0), or only even dwords, as `3 v + 7` (`mode` 1).
const KERNEL: &str = r#"
#define RS "RootConstants(num32BitConstants=2, b0), SRV(t0), UAV(u0)"
cbuffer K : register(b0) { uint mode; uint words; };
ByteAddressBuffer src : register(t0);
RWByteAddressBuffer dst : register(u0);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 t : SV_DispatchThreadID) {
    uint i = t.x;
    if (i >= words) return;
    uint v = src.Load(i * 4);
    if (mode == 0) dst.Store(i * 4, v + 1);
    else if ((i & 1) == 0) dst.Store(i * 4, v * 3 + 7);
}
"#;

pub(crate) fn compile(source: &str, entry: &str, target: &str) -> Vec<u8> {
    let entry = format!("{entry}\0");
    let target = format!("{target}\0");
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: the source and names live through the call; out pointers ours.
    let r = unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            PCSTR::null(),
            None,
            None,
            PCSTR(entry.as_ptr()),
            PCSTR(target.as_ptr()),
            0,
            0,
            &raw mut code,
            Some(&raw mut errors),
        )
    };
    let bytes = |b: &ID3DBlob| {
        // SAFETY: a blob's own bytes.
        unsafe { std::slice::from_raw_parts(b.GetBufferPointer().cast::<u8>(), b.GetBufferSize()).to_vec() }
    };
    match (r, code) {
        (Ok(()), Some(c)) => bytes(&c),
        _ => panic!("{}", errors.map_or_else(|| "no message".into(), |e| String::from_utf8_lossy(&bytes(&e)).into_owned())),
    }
}

pub(crate) struct Kernel {
    pub root: ID3D12RootSignature,
    pub pso: ID3D12PipelineState,
}

pub(crate) fn kernel(device: &ID3D12Device, source: &str) -> Kernel {
    let code = compile(source, "main", "cs_5_1");
    // SAFETY: plain object creation from the shader's own root signature.
    unsafe {
        let root: ID3D12RootSignature = device.CreateRootSignature(0, &code).expect("root signature");
        let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
            ..Default::default()
        };
        let pso = device.CreateComputePipelineState(&raw const desc).expect("pipeline");
        Kernel { root, pso }
    }
}

type Bridge = MemOver<AlwaysCopy<FakeTitle, Tap<D3d12Card>>>;

pub(crate) struct Rig {
    pub device: ID3D12Device,
    pub host: Arc<D3d12Host>,
    pub card: Arc<CardShared>,
    bridge: Bridge,
    pub q: HostQueueId,
    /// The view `title_write` and `title_read` go through.
    at: u64,
}

fn sec(a: u64, b: u64) -> PhysSpan {
    PhysSpan::new(Backing::Section(SEC), Span::new(a, b))
}

impl Rig {
    /// "Always copy" over the device's card, with one section shown at [`AT`] and
    /// [`ALIAS`].
    pub fn new(device: ID3D12Device) -> Self {
        Self::over(device, WINDOW, &[AT, ALIAS])
    }

    /// As [`new`](Self::new), over `window`, the section shown at `views` (the first is
    /// the one [`title_write`](Self::title_write) writes through).
    pub fn over(device: ID3D12Device, window: Span, views: &[u64]) -> Self {
        let card = CardShared::new(&device, window).expect("card");
        Self::with_card(device, card, views)
    }

    /// As [`new`](Self::new), comparing writes on the card (`diff`) or copying them out,
    /// whatever `VCSTORE_CARD_DIFF` says.
    pub fn diffing(device: ID3D12Device, diff: bool) -> Self {
        Self::finding(device, if diff { Compare::Diff } else { Compare::Copy })
    }

    /// As [`new`](Self::new), finding what submissions wrote as `mode` says, whatever the
    /// environment says.
    pub fn finding(device: ID3D12Device, mode: Compare) -> Self {
        let card = CardShared::with_mode(&device, WINDOW, mode).expect("card");
        assert_eq!(card.pass.is_some(), mode == Compare::Diff, "the compare pass is made");
        assert!(card.pieces.is_some(), "the pieces pass is made (large writes use it in every mode)");
        assert_eq!(card.all_pieces, mode == Compare::Pieces);
        Self::with_card(device, card, &[AT, ALIAS])
    }

    fn with_card(device: ID3D12Device, card: Arc<CardShared>, views: &[u64]) -> Self {
        let host = Arc::new(D3d12Host::new(&device, false).expect("host"));
        host.set_card_space(Box::new(Arc::clone(&card)));
        let (tap, taken) = Tap::new(D3d12Card(Arc::clone(&card)), false);
        let mut mem = AlwaysCopy::new(FakeTitle::default(), tap);
        mem.section_created(SEC, SEC_BYTES).unwrap();
        for &at in views {
            mem.reserve(Span::new(at, at + SEC_BYTES)).unwrap();
            mem.map_view(Span::new(at, at + SEC_BYTES), SEC, 0, Protection::READ_WRITE).unwrap();
        }
        let q = host.create_queue(HostKind::Direct, HostPriority::Normal).expect("queue");
        Self { device, host, card, bridge: MemOver::new(mem, taken), q, at: views[0] }
    }

    /// The title's bytes at section offset `off`.
    pub fn title_write(&self, off: u64, bytes: &[u8]) {
        let p = sec(off, off + bytes.len() as u64);
        self.bridge.mem().title_mut().write(self.at + off, p, bytes).unwrap();
    }

    pub fn title_read(&self, off: u64, n: usize) -> Vec<u8> {
        let mut out = vec![0; n];
        self.bridge.mem().title_mut().read(self.at + off, sec(off, off + n as u64), &mut out).unwrap();
        out
    }

    fn run(&self, rec: D3d12Rec) -> u64 {
        let list = self.host.close(rec).expect("close");
        self.host.execute(self.q, vec![list]).expect("execute")
    }

    /// A segment as the backend runs it: `mem` told, tiles mapped, uploads, copies out
    /// before, the work, copies out after; then, once it passed, `between` (the title's
    /// stores while it was in flight) and the landing.
    pub fn segment(&self, seq: u64, used: &MemUse, labels: &[WriteLabel], work: impl FnOnce(&D3d12Rec), between: impl FnOnce()) {
        self.segment_on((HostKind::Direct, self.q), seq, used, labels, work, between);
    }

    /// [`segment`](Self::segment) with the uploads, the copies out and the work in lists
    /// of `on`'s kind, run on its queue.
    pub fn segment_on(&self, on: (HostKind, HostQueueId), seq: u64, used: &MemUse, labels: &[WriteLabel], work: impl FnOnce(&D3d12Rec), between: impl FnOnce()) {
        let (kind, q) = on;
        let run = |rec: D3d12Rec| {
            let list = self.host.close(rec).expect("close");
            self.host.execute(q, vec![list]).expect("execute")
        };
        let stagings = self.bridge.submit(seq, used, labels);
        self.host.card_map(q);
        if !stagings.is_empty() {
            let mut rec = self.host.open(kind).expect("open");
            for st in &stagings {
                assert_eq!(self.host.upload(&mut rec, st, 0).expect("upload"), None);
            }
            run(rec);
        }
        let back = self.host.card_reads_back(seq);
        if back {
            let mut rec = self.host.open(kind).expect("open");
            self.host.card_before(&mut rec, seq);
            run(rec);
        }
        let rec = self.host.open(kind).expect("open");
        work(&rec);
        let mut v = run(rec);
        if back {
            let mut rec = self.host.open(kind).expect("open");
            self.host.card_after(&mut rec, seq);
            v = run(rec);
        }
        assert!(self.host.wait_cpu(&[(self.host.queue_fence(q), v)], Duration::from_secs(10)).unwrap());
        between();
        self.bridge.passed(seq, labels, &|_| 0);
        assert_eq!(self.bridge.errors(), 0, "mem refused nothing");
    }

    /// Bytes of a buffer of ours, copied out in a call of its own.
    pub fn copy_out(&self, from: &ID3D12Resource, offset: u64, n: u64) -> Vec<u8> {
        let back = buffer(&self.device, n, D3D12_HEAP_TYPE_READBACK).expect("readback");
        let rec = self.host.open(HostKind::Direct).expect("open");
        // SAFETY: buffers of ours.
        unsafe { rec.list.CopyBufferRegion(&back, 0, from, offset, n) };
        let v = self.run(rec);
        assert!(self.host.wait_cpu(&[(self.host.queue_fence(self.q), v)], Duration::from_secs(10)).unwrap());
        let mut p = std::ptr::null_mut();
        // SAFETY: a readback buffer of ours after its copy finished, `n` bytes.
        unsafe {
            back.Map(0, None, Some(&raw mut p)).expect("map");
            std::slice::from_raw_parts(p.cast::<u8>(), n as usize).to_vec()
        }
    }

    pub fn errors(&self) -> Vec<String> {
        self.host.debug_errors()
    }
}

fn dispatch(rec: &D3d12Rec, k: &Kernel, mode: u32, words: u32, src: u64, dst: u64) {
    // SAFETY: an open list; addresses of mapped tiles or buffers of ours.
    unsafe {
        rec.list.SetComputeRootSignature(&k.root);
        rec.list.SetPipelineState(&k.pso);
        rec.list.SetComputeRoot32BitConstants(0, 2, [mode, words].as_ptr().cast(), 0);
        rec.list.SetComputeRootShaderResourceView(1, src);
        rec.list.SetComputeRootUnorderedAccessView(2, dst);
        rec.list.Dispatch(words.div_ceil(64), 1, 1);
    }
}

fn words(seed: u32, n: usize) -> Vec<u8> {
    (0..n as u32).flat_map(|i| (i.wrapping_mul(2_654_435_761) ^ seed).to_le_bytes()).collect()
}

fn dwords(b: &[u8]) -> Vec<u32> {
    b.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}

/// The title's bytes reach the card before the work that reads them, and the work reads
/// them through a root view at their title address: here through a second view of the
/// same pages, so the card's copy is one tile mapped at both addresses.
#[test]
fn device_upload_then_a_dispatch_reads_it_through_a_root_view() {
    let Some(device) = device() else { return };
    let rig = Rig::new(device);
    let k = kernel(&rig.device, KERNEL);
    let src = words(0x5eed, 256);
    rig.title_write(0x100, &src);
    let out = buffer(&rig.device, 1 << 16, D3D12_HEAP_TYPE_DEFAULT).expect("out");
    // SAFETY: a buffer of ours.
    let out_gpu = unsafe { out.GetGPUVirtualAddress() };
    let read_at = rig.card.gpu_address(ALIAS + 0x100).expect("in the window");
    let used = MemUse {
        reads: vec![Span::new(ALIAS + 0x100, ALIAS + 0x100 + 1024), Span::new(AT + 0x100, AT + 0x100 + 1024)],
        ..MemUse::default()
    };
    rig.segment(1, &used, &[], |rec| dispatch(rec, &k, 0, 256, read_at, out_gpu), || {});
    let got = dwords(&rig.copy_out(&out, 0, 1024));
    let want: Vec<u32> = dwords(&src).iter().map(|v| v + 1).collect();
    assert_eq!(got, want);
    assert_eq!(rig.card.mapped_bytes(), TILE, "one page, one tile, two addresses");
    assert!(rig.errors().is_empty(), "{:#?}", rig.errors());
}

/// What the card wrote lands; bytes of the declared write it did not touch keep the
/// title's stores made while it was in flight; a label lands its value.
#[test]
fn device_landing_brings_back_only_what_the_card_changed() {
    let Some(device) = device() else { return };
    let rig = Rig::new(device);
    landing_brings_back_only_what_the_card_changed(&rig);
    if rig.card.pass.is_none() {
        assert!(rig.card.counters().read_back >= 2 * 1024);
    }
}

/// As above, the writes compared on the card (`VCSTORE_CARD_DIFF`): the same bytes land,
/// and what comes back is the 16 changed chunks of 64 bytes (every other dword changed),
/// not the 1 KiB written twice.
#[test]
fn device_landing_compared_on_the_card_brings_back_only_what_changed() {
    let Some(device) = device() else { return };
    let rig = Rig::diffing(device, true);
    landing_brings_back_only_what_the_card_changed(&rig);
    let n = rig.card.counters();
    assert_eq!(n.compared, 1024);
    // Every chunk changed: 16 records, no hash.
    assert_eq!(n.read_back, diff::HEADER + 16 * diff::RECORD);
}

fn landing_brings_back_only_what_the_card_changed(rig: &Rig) {
    let k = kernel(&rig.device, KERNEL);
    let src = words(0xabc, 256);
    let dst0 = words(0x111, 256);
    let dst1 = words(0x222, 256);
    rig.title_write(0, &src);
    // The target lies on the section's second page.
    let d = 0x1_0040;
    rig.title_write(d, &dst0);
    let used = MemUse {
        reads: vec![Span::new(AT, AT + 1024)],
        writes: vec![Span::new(AT + d, AT + d + 1024)],
        ..MemUse::default()
    };
    let label = WriteLabel::set(AT + 0x1_8000, Width::W64, 0x1122_3344_5566_7788);
    let (s, t) = (rig.card.gpu_address(AT).unwrap(), rig.card.gpu_address(AT + d).unwrap());
    rig.segment(
        1,
        &used,
        &[label],
        |rec| dispatch(rec, &k, 1, 256, s, t),
        // The title rewrites the whole target while the card runs.
        || rig.title_write(d, &dst1),
    );
    let got = dwords(&rig.title_read(d, 1024));
    let (src, dst1) = (dwords(&src), dwords(&dst1));
    for i in 0..256 {
        let want = if i % 2 == 0 { src[i].wrapping_mul(3).wrapping_add(7) } else { dst1[i] };
        assert_eq!(got[i], want, "dword {i}");
    }
    assert_eq!(rig.title_read(0x1_8000, 8), 0x1122_3344_5566_7788u64.to_le_bytes());
    assert_eq!(rig.card.mapped_bytes(), 2 * TILE);
    assert!(rig.errors().is_empty(), "{:#?}", rig.errors());
}

/// Flips byte 2 of every `stride`-th of `words` dwords at a root view, as a shader
/// writing a few bytes of a buffer bound whole.
const SPARSE: &str = r#"
#define RS "RootConstants(num32BitConstants=2, b0), UAV(u0)"
cbuffer K : register(b0) { uint stride; uint words; };
RWByteAddressBuffer dst : register(u0);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 t : SV_DispatchThreadID) {
    uint i = t.x;
    if (i >= words || (i % stride) != 0) return;
    dst.Store(i * 4, dst.Load(i * 4) ^ 0x00ff0000);
}
"#;

/// The section's bytes after a write declared over an odd range across its two pages
/// (two pieces, neither aligned), which the card changes in a few bytes, some just
/// outside it; the title stores next to them while it runs. Writes compared on the card
/// (`diff`), hashed by pieces or copied out.
fn sparse_landing(device: ID3D12Device, mode: Compare) -> (Vec<u8>, Vec<u8>, CardCounters) {
    sparse_landing_on(&Rig::finding(device, mode))
}

/// [`sparse_landing`] on `rig`.
fn sparse_landing_on(rig: &Rig) -> (Vec<u8>, Vec<u8>, CardCounters) {
    const STRIDE: u32 = 401;
    let k = kernel(&rig.device, SPARSE);
    let start = words(0x5151, (SEC_BYTES / 4) as usize);
    rig.title_write(0, &start);
    let (lo, hi) = (0xfff3u64, 0x1_8001u64);
    let used = MemUse { writes: vec![Span::new(AT + lo, AT + hi)], ..MemUse::default() };
    // Dwords from the one holding `lo`; dword 0's byte 2 lies before `lo`.
    let first = lo & !3;
    let n = ((hi + 3 - first) / 4) as u32;
    let at = rig.card.gpu_address(AT + first).unwrap();
    let stores = [(first + 4 * u64::from(STRIDE) * 2, 0xaau8), (0x1_2345, 0x55), (hi - 1, 0x77)];
    rig.segment(
        1,
        &used,
        &[],
        |rec| {
            // SAFETY: an open list; the dwords lie in mapped tiles.
            unsafe {
                rec.list.SetComputeRootSignature(&k.root);
                rec.list.SetPipelineState(&k.pso);
                rec.list.SetComputeRoot32BitConstants(0, 2, [STRIDE, n].as_ptr().cast(), 0);
                rec.list.SetComputeRootUnorderedAccessView(1, at);
                rec.list.Dispatch(n.div_ceil(64), 1, 1);
            }
        },
        || {
            for (off, v) in stores {
                rig.title_write(off, &[v]);
            }
        },
    );
    let mut want = start;
    for (off, v) in stores {
        want[off as usize] = v;
    }
    for i in (0..n).step_by(STRIDE as usize) {
        let b = first + 4 * u64::from(i) + 2;
        if (lo..hi).contains(&b) {
            want[b as usize] ^= 0xff;
        }
    }
    assert!(rig.errors().is_empty(), "{:#?}", rig.errors());
    (rig.title_read(0, SEC_BYTES as usize), want, rig.card.counters())
}

/// Compared on the card or copied out, the same bytes land: the card's few changes inside
/// the declared range, none outside it, and the title's stores made while it ran stay.
/// Compared on the card, what comes back is a few chunks, not the range twice.
#[test]
fn device_landing_compared_on_the_card_matches_the_copies_out() {
    let Some(device) = device() else { return };
    let (copied, want, _) = sparse_landing(device.clone(), Compare::Copy);
    assert!(copied == want, "copied out: the bytes that landed");
    let (diffed, want, n) = sparse_landing(device, Compare::Diff);
    assert!(diffed == want, "compared on the card: the bytes that landed");
    let declared = 0x1_8001 - 0xfff3;
    assert_eq!(n.compared, declared);
    // A hash for each 64 bytes (an eighth), and the few changed chunks.
    assert!(n.read_back < declared / 4, "brought back {} of {declared}", n.read_back);
}

/// Hashed by pieces or copied out, the same bytes land (the sparse case above: a range
/// over the section's two tiles, a few bytes changed in each).
#[test]
fn device_landing_hashed_by_pieces_matches_the_copies_out() {
    let Some(device) = device() else { return };
    let (copied, want, _) = sparse_landing(device.clone(), Compare::Copy);
    assert!(copied == want, "copied out: the bytes that landed");
    let (pieced, want, n) = sparse_landing(device, Compare::Pieces);
    assert!(pieced == want, "hashed by pieces: the bytes that landed");
    assert_eq!((n.pieces_hashed, n.pieces_changed), (2, 2));
    // Both changed, neither held before: each comes back with its baseline.
    assert_eq!(n.pieces_read, 2 * pieces::META + 4 * TILE);
    assert_eq!(n.compared, 0);
}

/// A large write is hashed by pieces whatever the mode, in batches when it has more
/// pieces than one pass takes (here: a write of 32 KiB or more is large, which the sparse
/// case's write of 32,782 bytes over two tiles is, and a batch is one piece, so its two
/// tiles are two batches): the bytes the copies out land, and only the pieces come back.
#[test]
fn device_a_large_write_is_hashed_by_pieces_in_batches_whatever_the_mode() {
    let Some(device) = device() else { return };
    let (copied, want, n) = sparse_landing(device.clone(), Compare::Copy);
    assert!(copied == want, "copied out: the bytes that landed");
    assert_eq!(n.pieces_hashed, 0, "a small write is copied out");
    for mode in [Compare::Copy, Compare::Diff, Compare::Pieces] {
        let rig = Rig::finding(device.clone(), mode);
        rig.card.set_large(0x8000, 1);
        let (pieced, want, n) = sparse_landing_on(&rig);
        assert!(pieced == want, "{mode:?}, large: the bytes that landed");
        assert_eq!((n.pieces_hashed, n.pieces_changed, n.compared, n.unlanded), (2, 2, 0, 0), "{mode:?}");
        assert_eq!(n.read_back, 2 * pieces::META + 4 * TILE, "{mode:?}: the pieces alone, not the copies out");
    }
}

/// The landing case with a label, hashed by pieces: the same bytes land; the write lies
/// in one tile, which alone comes back.
#[test]
fn device_landing_hashed_by_pieces_brings_back_only_what_changed() {
    let Some(device) = device() else { return };
    let rig = Rig::finding(device, Compare::Pieces);
    landing_brings_back_only_what_the_card_changed(&rig);
    let n = rig.card.counters();
    assert_eq!((n.pieces_hashed, n.pieces_changed), (1, 1));
    assert_eq!(n.read_back, pieces::META + 2 * TILE);
}

/// A write declared over the section's two tiles that the card changes in one: only that
/// tile comes back (with its baseline, the first time; alone the next, the CPU holding
/// its bytes from the first, which the card's hash confirms), the title's store made in
/// the other tile while the card ran stays, and the card's hash is the one the CPU
/// computes.
#[test]
fn device_a_write_in_one_piece_brings_back_only_that_piece() {
    const STRIDE: u32 = 401;
    let Some(device) = device() else { return };
    let rig = Rig::finding(device, Compare::Pieces);
    let k = kernel(&rig.device, SPARSE);
    let start = words(0x9a9a, (SEC_BYTES / 4) as usize);
    rig.title_write(0, &start);
    let used = MemUse { writes: vec![Span::new(AT, AT + SEC_BYTES)], ..MemUse::default() };
    let n = (TILE / 4) as u32;
    let at = rig.card.gpu_address(AT).unwrap();
    let flip = |rec: &D3d12Rec| {
        // SAFETY: an open list; the dwords lie in the section's first (mapped) tile.
        unsafe {
            rec.list.SetComputeRootSignature(&k.root);
            rec.list.SetPipelineState(&k.pso);
            rec.list.SetComputeRoot32BitConstants(0, 2, [STRIDE, n].as_ptr().cast(), 0);
            rec.list.SetComputeRootUnorderedAccessView(1, at);
            rec.list.Dispatch(n.div_ceil(64), 1, 1);
        }
    };
    let store = (0x1_0100u64, 0x3cu8);
    rig.segment(1, &used, &[], flip, || rig.title_write(store.0, &[store.1]));
    let mut want = start.clone();
    want[store.0 as usize] = store.1;
    for i in (0..n).step_by(STRIDE as usize) {
        want[4 * i as usize + 2] ^= 0xff;
    }
    assert!(rig.title_read(0, SEC_BYTES as usize) == want, "the first landing");
    let c = rig.card.counters();
    assert_eq!((c.pieces_hashed, c.pieces_changed), (2, 1));
    assert_eq!(c.pieces_read, 2 * pieces::META + 2 * TILE, "the changed tile and its baseline");
    // The card's hash of the tile it holds is the CPU's.
    let off = AT - WINDOW.start;
    let held = lock(&rig.card.state).known.get(&off).map(|k| k.hash).expect("the changed tile is held");
    assert_eq!(held, pieces::hash(&rig.copy_out(rig.card.buffer(), off, TILE)));
    // Again: the flips undone; the tile's bytes before are the ones held.
    rig.segment(2, &used, &[], flip, || {});
    want = start;
    want[store.0 as usize] = store.1;
    assert!(rig.title_read(0, SEC_BYTES as usize) == want, "the second landing");
    let d = rig.card.counters();
    assert_eq!((d.pieces_hashed, d.pieces_changed), (4, 2));
    assert_eq!(d.pieces_read - c.pieces_read, 2 * pieces::META + TILE, "the changed tile alone");
    assert!(rig.errors().is_empty(), "{:#?}", rig.errors());
}

/// A submission whose copies out are recorded on a copy queue (no compute there) is
/// copied out even with the compare on, and lands as it would.
#[test]
fn device_a_copy_queue_submission_is_copied_out_with_the_compare_on() {
    let Some(device) = device() else { return };
    copy_queue_submission_is_copied_out(&Rig::diffing(device.clone(), true));
    copy_queue_submission_is_copied_out(&Rig::finding(device, Compare::Pieces));
}

fn copy_queue_submission_is_copied_out(rig: &Rig) {
    let copy = rig.host.create_queue(HostKind::Copy, HostPriority::Normal).expect("copy queue");
    let before = words(0x600d, 256);
    rig.title_write(0x100, &before);
    let src = buffer(&rig.device, 1 << 16, D3D12_HEAP_TYPE_UPLOAD).expect("upload");
    let bytes = words(0xc0de, 64);
    // SAFETY: an upload buffer of ours, mapped to write `bytes` once.
    unsafe {
        let mut p = std::ptr::null_mut();
        src.Map(0, None, Some(&raw mut p)).expect("map");
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), p.cast::<u8>(), bytes.len());
        src.Unmap(0, None);
    }
    let used = MemUse { writes: vec![Span::new(AT + 0x100, AT + 0x500)], ..MemUse::default() };
    let (window, off) = rig.card.locate_title(AT + 0x200, 256).expect("in the window");
    rig.segment_on(
        (HostKind::Copy, copy),
        1,
        &used,
        &[],
        // SAFETY: an open copy list; both ranges lie in their buffers.
        |rec| unsafe { rec.list.CopyBufferRegion(&window, off, &src, 0, 256) },
        || rig.title_write(0x480, &[0x99]),
    );
    let mut want = before;
    want[0x100..0x200].copy_from_slice(&bytes);
    want[0x380] = 0x99;
    assert_eq!(rig.title_read(0x100, 0x400), want);
    let n = rig.card.counters();
    assert_eq!(n.compared, 0);
    assert!(n.read_back >= 2 * 0x400);
    assert!(rig.errors().is_empty(), "{:#?}", rig.errors());
}

/// The run's window: a reserved buffer of 255 GiB is made, and nothing is mapped.
#[test]
fn device_takes_the_whole_title_window() {
    let Some(device) = device() else { return };
    let card = CardShared::new(&device, Span::new(1 << 30, 256 << 30)).expect("the window");
    assert_eq!(card.mapped_bytes(), 0);
    assert!(card.gpu_address((256 << 30) - 1).is_some());
    assert!(card.gpu_address(256 << 30).is_none());
}

/// A descriptor the title wrote names title memory: `desc` makes its host view in the
/// window buffer (the card's copy), places it in the host heap at the title's slot, and
/// a dispatch reads the title's bytes through the table.
#[test]
fn device_a_descriptor_table_naming_title_memory_is_read_by_a_dispatch() {
    use vcs_desc::d3d12::{D3d12Host as DescHost, ViewMaker};
    use vcs_desc::{BufferView, DescHeap, Layout, Sel, TitleHeap};
    let Some(device) = device() else { return };
    let rig = Rig::new(device);
    let k = kernel(&rig.device, &KERNEL.replace("SRV(t0)", "DescriptorTable(SRV(t0))"));
    let src = words(0x7ab1e, 256);
    rig.title_write(0x200, &src);
    let resolve = CardResolve { card: Arc::clone(&rig.card), textures: None, images: None, generations: None };
    let mut dhost = DescHost::new(&rig.device, 4096, 256, ViewMaker { resolve }).expect("heaps");
    let mut heap = DescHeap::new(Layout::new(4096, 1024).expect("layout"), &mut dhost);
    // The title's view heap and the words it wrote at slot 5.
    let base = 0x4000_0000;
    let mut written = vcs_desc::FakeTitle::new();
    written.map(base..base + 64 * 32);
    let view = BufferView {
        address: AT + 0x200,
        stride: 0,
        records: 1024,
        swizzle: Sel::XYZW,
        format: 0,
        index_stride: 0,
        add_tid: false,
        swizzle_enable: 0,
        oob_select: 3,
    };
    written.write_words(base + 5 * 32, &view.encode());
    let id = heap.register(TitleHeap { base, slots: 64 });
    heap.set_direct(Some(id));
    heap.check_at_submission(&mut written, &mut dhost);
    assert_eq!(heap.counters().direct_views, 1, "{:?}", heap.counters());
    assert_eq!(heap.counters().no_view, 0, "{:?}", heap.counters());
    rig.host.set_view_heap(Some(dhost.heap().clone()));
    let table = dhost.gpu(5);
    let out = buffer(&rig.device, 1 << 16, D3D12_HEAP_TYPE_DEFAULT).expect("out");
    // SAFETY: a buffer of ours.
    let out_gpu = unsafe { out.GetGPUVirtualAddress() };
    let used = MemUse { reads: vec![Span::new(AT + 0x200, AT + 0x200 + 1024)], ..MemUse::default() };
    rig.segment(
        1,
        &used,
        &[],
        // SAFETY: an open list, opened with the host view heap bound.
        |rec| unsafe {
            rec.list.SetComputeRootSignature(&k.root);
            rec.list.SetPipelineState(&k.pso);
            rec.list.SetComputeRoot32BitConstants(0, 2, [0u32, 256].as_ptr().cast(), 0);
            rec.list.SetComputeRootDescriptorTable(1, table);
            rec.list.SetComputeRootUnorderedAccessView(2, out_gpu);
            rec.list.Dispatch(4, 1, 1);
        },
        || {},
    );
    let got = dwords(&rig.copy_out(&out, 0, 1024));
    let want: Vec<u32> = dwords(&src).iter().map(|v| v + 1).collect();
    assert_eq!(got, want);
    assert!(rig.errors().is_empty(), "{:#?}", rig.errors());
}

/// The run's whole window ([1 GiB, 256 GiB)), as `vcstore` makes it.
const RUN_WINDOW: Span = Span::new(1 << 30, 256 << 30);

/// A view heap's slots past NVIDIA's limit (a synthetic size).
const PAST_THE_LIMIT: u32 = vcs_desc::d3d12::PORTABLE_VIEWS + (1 << 18);

/// Fails with the device's removal report if it was removed.
fn assert_alive(device: &ID3D12Device, after: &str) {
    // SAFETY: a device of ours.
    let alive = unsafe { device.GetDeviceRemovedReason() }.is_ok();
    assert!(alive, "the device was removed after {after}:\n{}", crate::removed::report(device));
}

/// Past the view limit, a refusal and not a removed device: the view limit's probe, and a
/// shader-visible view heap past NVIDIA's 1,000,000 views. Whether the card makes the
/// heap is printed; the device must outlive both.
#[test]
fn device_outlives_the_probe_and_a_view_heap_past_the_limit() {
    let Some(device) = device() else { return };
    let max = vcs_desc::d3d12::max_shader_visible_views(&device);
    let limit = vcs_desc::d3d12::probe_view_limit(&device);
    assert_alive(&device, "the probe");
    let desc = D3D12_DESCRIPTOR_HEAP_DESC {
        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        NumDescriptors: PAST_THE_LIMIT,
        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        NodeMask: 0,
    };
    // SAFETY: plain heap creation.
    let made = unsafe { device.CreateDescriptorHeap::<ID3D12DescriptorHeap>(&raw const desc) };
    eprintln!("reported limit {max:?}, probed {limit:?}, a heap of {PAST_THE_LIMIT}: {:?}", made.as_ref().map(|_| ()));
    assert_alive(&device, "a view heap past the limit");
    // The debug layer refuses that heap with an error on purpose. A process has one device
    // per adapter, so its messages would reach the next test's check: cleared here.
    if let Ok(q) = device.cast::<ID3D12InfoQueue>() {
        // SAFETY: the message queue of our device.
        unsafe { q.ClearStoredMessages() };
    }
}

/// Title memory anywhere in the run's 255 GiB window reaches the card and comes back:
/// pages shown only at one address (so uploads and copies out go to that address's tiles)
/// low in the window, between 2 and 4 GiB, past 4 GiB and at its very end, uploaded, read
/// by a dispatch through a root view and copied out. Copies at a window-buffer offset
/// past 4 GiB lost their bytes without an error.
#[test]
fn device_maps_uploads_and_copies_across_the_run_window() {
    let Some(device) = device() else { return };
    for (n, at) in [AT, RUN_WINDOW.start + (2560 << 20), RUN_WINDOW.start + (5 << 30), RUN_WINDOW.end - 0x40_0000].into_iter().enumerate() {
        let rig = Rig::over(device.clone(), RUN_WINDOW, &[at]);
        let k = kernel(&rig.device, KERNEL);
        let src = words(0x70b + n as u32, 256);
        rig.title_write(0x100, &src);
        let out = buffer(&rig.device, 1 << 16, D3D12_HEAP_TYPE_DEFAULT).expect("out");
        // SAFETY: a buffer of ours.
        let out_gpu = unsafe { out.GetGPUVirtualAddress() };
        let read_at = rig.card.gpu_address(at + 0x100).expect("in the window");
        let used = MemUse { reads: vec![Span::new(at + 0x100, at + 0x100 + 1024)], ..MemUse::default() };
        rig.segment(1, &used, &[], |rec| dispatch(rec, &k, 0, 256, read_at, out_gpu), || {});
        assert_alive(&rig.device, "mapping, uploading and reading tiles");
        let got = dwords(&rig.copy_out(&out, 0, 1024));
        let want: Vec<u32> = dwords(&src).iter().map(|v| v + 1).collect();
        assert_eq!(got, want, "title memory at {:#x} into the window", at - RUN_WINDOW.start);
        let mut back = vec![0; 1024];
        CardMemory::read_now(&mut D3d12Card(Arc::clone(&rig.card)), sec(0x100, 0x100 + 1024), &mut back).expect("read now");
        assert_eq!(back, src, "copied out from {:#x} into the window", at - RUN_WINDOW.start);
        assert!(rig.errors().is_empty(), "{:#?}", rig.errors());
    }
}

/// A view heap past the limit, as a title may make: `desc` over the probed limit takes
/// it, its views naming title memory low and high in the run's window (tens of GiB past
/// its start) and past the direct region; the direct region is placed and a list runs
/// with the host view heap bound. Views of the window buffer past 4 GiB from its start
/// removed the device (the debug layer's checks of a buffer view are in 32 bits).
#[test]
fn device_outlives_the_first_check_of_a_title_heap_past_the_limit() {
    use vcs_desc::d3d12::{D3d12Host as DescHost, ViewMaker};
    use vcs_desc::{BufferView, DescHeap, Layout, Sel, TitleHeap};
    let Some(device) = device() else { return };
    let rig = Rig::over(device, RUN_WINDOW, &[AT]);
    let limit = vcs_desc::d3d12::probe_view_limit(&rig.device);
    let layout = Layout::new(limit.views, Layout::DIRECT_DEFAULT).expect("layout");
    let resolve = CardResolve { card: Arc::clone(&rig.card), textures: None, images: None, generations: None };
    let mut dhost = DescHost::new(&rig.device, layout.views(), 1 << 18, ViewMaker { resolve }).expect("heaps");
    let mut heap = DescHeap::new(layout, &mut dhost);
    let (base, slots) = (RUN_WINDOW.start + (2 << 30), PAST_THE_LIMIT);
    let mut title = vcs_desc::FakeTitle::new();
    title.map(base..base + u64::from(slots) * 32);
    let view = |address| BufferView {
        address,
        stride: 0,
        records: 1 << 20,
        swizzle: Sel::XYZW,
        format: 0,
        index_stride: 0,
        add_tid: false,
        swizzle_enable: 0,
        oob_select: 3,
    };
    let last_direct = u64::from(layout.direct()) - 1;
    let high = RUN_WINDOW.start + (40 << 30);
    let top = RUN_WINDOW.end - (4 << 20);
    for (slot, address) in [(0, AT), (1, high), (last_direct, top), (u64::from(limit.views), AT), (u64::from(slots) - 1, high)] {
        title.write_words(base + slot * 32, &view(address).encode());
    }
    let id = heap.register(TitleHeap { base, slots });
    heap.set_direct(Some(id));
    heap.check_at_submission(&mut title, &mut dhost);
    assert_alive(&rig.device, "the first check");
    assert_eq!(heap.counters().direct_views, 3, "{:?}", heap.counters());
    assert_eq!(heap.counters().no_view, 0, "{:?}", heap.counters());
    assert_eq!(heap.counters().beyond_direct, 2, "{:?}", heap.counters());
    rig.host.set_view_heap(Some(dhost.heap().clone()));
    rig.segment(1, &MemUse::default(), &[], |_| {}, || {});
    assert_alive(&rig.device, "a list with the host view heap bound");
    assert!(rig.errors().is_empty(), "{:#?}", rig.errors());
}

/// A descriptor naming title memory tens of GiB into the window is read by a dispatch
/// through its table: its view is made in the view buffer over that part of the window,
/// whose tiles show the same pages as the window buffer's.
#[test]
fn device_a_descriptor_table_naming_title_memory_high_in_the_window_is_read() {
    use vcs_desc::d3d12::{D3d12Host as DescHost, ViewMaker};
    use vcs_desc::{BufferView, DescHeap, Layout, Sel, TitleHeap};
    let Some(device) = device() else { return };
    let high = RUN_WINDOW.start + (40 << 30) + 0x40_0000;
    let rig = Rig::over(device, RUN_WINDOW, &[high]);
    let k = kernel(&rig.device, &KERNEL.replace("SRV(t0)", "DescriptorTable(SRV(t0))"));
    let src = words(0x41d, 256);
    rig.title_write(0x200, &src);
    let resolve = CardResolve { card: Arc::clone(&rig.card), textures: None, images: None, generations: None };
    let mut dhost = DescHost::new(&rig.device, 4096, 256, ViewMaker { resolve }).expect("heaps");
    let mut heap = DescHeap::new(Layout::new(4096, 1024).expect("layout"), &mut dhost);
    let base = 0x4000_0000;
    let mut written = vcs_desc::FakeTitle::new();
    written.map(base..base + 64 * 32);
    let view = BufferView {
        address: high + 0x200,
        stride: 0,
        records: 1024,
        swizzle: Sel::XYZW,
        format: 0,
        index_stride: 0,
        add_tid: false,
        swizzle_enable: 0,
        oob_select: 3,
    };
    written.write_words(base + 5 * 32, &view.encode());
    let id = heap.register(TitleHeap { base, slots: 64 });
    heap.set_direct(Some(id));
    heap.check_at_submission(&mut written, &mut dhost);
    assert_alive(&rig.device, "the check");
    assert_eq!(heap.counters().direct_views, 1, "{:?}", heap.counters());
    assert_eq!(rig.card.view_buffers(), 1);
    rig.host.set_view_heap(Some(dhost.heap().clone()));
    let table = dhost.gpu(5);
    let out = buffer(&rig.device, 1 << 16, D3D12_HEAP_TYPE_DEFAULT).expect("out");
    // SAFETY: a buffer of ours.
    let out_gpu = unsafe { out.GetGPUVirtualAddress() };
    let used = MemUse { reads: vec![Span::new(high + 0x200, high + 0x200 + 1024)], ..MemUse::default() };
    rig.segment(
        1,
        &used,
        &[],
        // SAFETY: an open list, opened with the host view heap bound.
        |rec| unsafe {
            rec.list.SetComputeRootSignature(&k.root);
            rec.list.SetPipelineState(&k.pso);
            rec.list.SetComputeRoot32BitConstants(0, 2, [0u32, 256].as_ptr().cast(), 0);
            rec.list.SetComputeRootDescriptorTable(1, table);
            rec.list.SetComputeRootUnorderedAccessView(2, out_gpu);
            rec.list.Dispatch(4, 1, 1);
        },
        || {},
    );
    let got = dwords(&rig.copy_out(&out, 0, 1024));
    let want: Vec<u32> = dwords(&src).iter().map(|v| v + 1).collect();
    assert_eq!(got, want);
    assert!(rig.errors().is_empty(), "{:#?}", rig.errors());
}

/// A tile remap waits for the work other queues have in flight (D3D12 refuses a remap of
/// tiles that work still uses: debug layer error 1047, and it may remove the device):
/// the card's mappings do not pass until a queue's pending fence value is reached. Made
/// without the debug layer, which a test machine may lack.
#[test]
fn device_a_remap_waits_for_work_in_flight_on_other_queues() {
    let Ok(v) = std::env::var("VCSTORE_TEST_DEVICE") else { return };
    let device = create_device(v.eq_ignore_ascii_case("warp"), false).expect("a device");
    let card = CardShared::new(&device, WINDOW).expect("the card side");
    // SAFETY: plain object creation.
    let (other, submitter): (ID3D12Fence, ID3D12CommandQueue) = unsafe {
        (
            device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("a fence"),
            device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
                .expect("a queue"),
        )
    };
    // However the test ends, the fence is signalled: no queue is left waiting on it.
    let _release = Release(vec![other.clone()]);
    // A tile of the window the card's queue was told is mapped, unmapped: a change for
    // the next submission.
    {
        let mut st = lock(&card.state);
        st.on_card.insert(WINDOW.start / TILE, 0);
        st.pending.insert(WINDOW.start / TILE, None);
    }
    // Another queue's work, still in flight: its fence reaches 1 only when the CPU says.
    card.map_on(&submitter, &[(other.clone(), 1)], false);
    let mapped = *lock(&card.value);
    std::thread::sleep(Duration::from_millis(100));
    // SAFETY: fences of ours.
    assert!(unsafe { card.fence.GetCompletedValue() } < mapped, "tiles remapped under work still in flight");
    // SAFETY: as above.
    unsafe { other.Signal(1) }.expect("the other queue's work ends");
    let end = std::time::Instant::now() + Duration::from_secs(5);
    // SAFETY: as above.
    while unsafe { card.fence.GetCompletedValue() } < mapped {
        assert!(std::time::Instant::now() < end, "the mappings never passed after the work ended");
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(card.counters().remaps_waited, 1);
}

#[test]
fn fresh_mappings_go_at_once_and_unmappings_and_changes_wait() {
    let mut on_card = HashMap::from([(10, 1), (11, 2), (12, 3)]);
    let pending = [(9, Some(7)), (10, None), (11, Some(5)), (12, Some(3)), (13, None)];
    let (fresh, slow) = split(&pending, &mut on_card);
    // 9 showed nothing; 12 shows the same tile again (for a new view buffer).
    assert_eq!(fresh, vec![(9, Some(7)), (12, Some(3))]);
    // 10 is unmapped, 11 changes; 13 showed nothing and still does.
    assert_eq!(slow, vec![(10, None), (11, Some(5))]);
    assert_eq!(on_card, HashMap::from([(9, 7), (11, 5), (12, 3)]));
}

/// Runs its closure when dropped, a test's assertions failing or not.
struct Finally<F: FnMut()>(F);

impl<F: FnMut()> Drop for Finally<F> {
    fn drop(&mut self) {
        (self.0)();
    }
}

/// Signals each fence to 1 when dropped (a test's assertions failing or not): a queue
/// left waiting on a fence nobody signals hangs the process when the device goes.
struct Release(Vec<ID3D12Fence>);

impl Drop for Release {
    fn drop(&mut self) {
        for f in &self.0 {
            // SAFETY: a fence of the test's.
            let _ = unsafe { f.Signal(1) };
        }
    }
}

/// A queue made on `device` and a fence of its own at 0.
fn queue_and_fence(device: &ID3D12Device) -> (ID3D12CommandQueue, ID3D12Fence) {
    // SAFETY: plain object creation.
    unsafe {
        (
            device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
                .expect("a queue"),
            device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("a fence"),
        )
    }
}

/// Whether `fence` reaches `value` within `within`.
fn reaches(fence: &ID3D12Fence, value: u64, within: Duration) -> bool {
    let end = Instant::now() + within;
    // SAFETY: a fence of ours.
    while unsafe { fence.GetCompletedValue() } < value {
        if Instant::now() >= end {
            return false;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    true
}

/// A fresh mapping (the address showed nothing) cannot be in use by work in flight: it
/// is made at once, not after the other queues' work.
#[test]
fn device_a_fresh_mapping_does_not_wait_for_work_in_flight() {
    let Ok(v) = std::env::var("VCSTORE_TEST_DEVICE") else { return };
    let device = create_device(v.eq_ignore_ascii_case("warp"), false).expect("a device");
    let card = CardShared::new(&device, WINDOW).expect("the card side");
    let (submitter, other) = queue_and_fence(&device);
    let _release = Release(vec![other.clone()]);
    let va = WINDOW.start / TILE;
    card.show(&mut lock(&card.state), va, Key::Private(va));
    card.map_on(&submitter, &[(other.clone(), 1)], false);
    let mapped = *lock(&card.value);
    assert!(reaches(&card.fence, mapped, Duration::from_secs(5)), "a fresh mapping waited for work in flight");
    assert_eq!(card.counters().remaps_waited, 0);
}

/// Every queue waits for the last mappings before running more, even with nothing of its
/// own to map: a third queue's work does not run against tiles not mapped yet.
#[test]
fn device_a_queue_with_nothing_to_map_waits_for_the_last_mappings() {
    let Ok(v) = std::env::var("VCSTORE_TEST_DEVICE") else { return };
    let device = create_device(v.eq_ignore_ascii_case("warp"), false).expect("a device");
    let card = CardShared::new(&device, WINDOW).expect("the card side");
    let (submitter, other) = queue_and_fence(&device);
    let (third, third_fence) = queue_and_fence(&device);
    let _release = Release(vec![other.clone()]);
    // An address tile that shows one tile changes to another, behind another queue's
    // work still in flight.
    let va = WINDOW.start / TILE;
    {
        let mut st = lock(&card.state);
        let id = card.tile_of(&mut st, Key::Private(va)).expect("a card tile");
        st.on_card.insert(va, id + 1);
        st.pending.insert(va, Some(id));
    }
    card.map_on(&submitter, &[(other.clone(), 1)], false);
    // The third queue submits with nothing pending, then says where it is.
    card.map_on(&third, &[], false);
    // SAFETY: a queue and a fence of ours.
    unsafe { third.Signal(&third_fence, 1) }.expect("Signal");
    assert!(
        !reaches(&third_fence, 1, Duration::from_millis(100)),
        "a queue ran past mappings not made yet"
    );
    // SAFETY: a fence of ours.
    unsafe { other.Signal(1) }.expect("the other queue's work ends");
    assert!(reaches(&third_fence, 1, Duration::from_secs(5)), "the third queue never ran after the mappings");
}

/// A dropped tile is not given out again before its unmapping is on the card's queue:
/// a fresh mapping, made at once, would otherwise hand new work a tile that work in
/// flight still uses through its old address.
#[test]
fn device_a_dropped_tile_is_quarantined_until_its_unmapping_is_sent() {
    let Ok(v) = std::env::var("VCSTORE_TEST_DEVICE") else { return };
    let device = create_device(v.eq_ignore_ascii_case("warp"), false).expect("a device");
    let card = CardShared::new(&device, WINDOW).expect("the card side");
    let (submitter, other) = queue_and_fence(&device);
    let _release = Release(vec![other.clone()]);
    let (a, b) = (WINDOW.start / TILE, WINDOW.start / TILE + 1);
    card.show(&mut lock(&card.state), a, Key::Private(a));
    card.map_on(&submitter, &[], false);
    let old = lock(&card.state).tiles[&Key::Private(a)].id;
    let new = {
        let mut st = lock(&card.state);
        card.drop_key(&mut st, Key::Private(a));
        card.tile_of(&mut st, Key::Private(b)).expect("a card tile")
    };
    assert_ne!(new, old, "a dropped tile given out before its unmapping was sent");
    card.map_on(&submitter, &[(other.clone(), 1)], false);
    assert_eq!(lock(&card.state).free, vec![old], "free again once its unmapping is sent");
}

/// A queue with a fence wait whose signal is not sent yet (a title fence the CPU or
/// another queue signals later) is waited for only up to that wait: its signal may come
/// behind the wait for these mappings, and waiting past it would hang every queue.
#[test]
fn device_a_remap_does_not_wait_past_a_fence_wait_not_met() {
    let Ok(v) = std::env::var("VCSTORE_TEST_DEVICE") else { return };
    let device = create_device(v.eq_ignore_ascii_case("warp"), false).expect("a device");
    let card = CardShared::new(&device, WINDOW).expect("the card side");
    let host = D3d12Host::new(&device, false).expect("the host");
    host.set_card_space(Box::new(Arc::clone(&card)));
    let a = host.create_queue(HostKind::Direct, HostPriority::Normal).expect("a queue");
    let b = host.create_queue(HostKind::Direct, HostPriority::Normal).expect("a queue");
    let title = host.create_fence(0).expect("a fence");
    // However the test ends, the title's signal comes: `b` is not left waiting on it.
    let _release = Finally(|| {
        let _ = host.signal_cpu(title, 1);
    });
    // Work on `b` ahead of the wait, then the wait, then work behind it.
    let run = |q: HostQueueId| {
        let list = host.close(host.open(HostKind::Direct).expect("a list")).expect("closed");
        host.execute(q, vec![list]).expect("executed")
    };
    run(b);
    host.wait(b, title, 1).expect("the wait");
    run(b);
    // An address tile that shows a tile is unmapped: a change that waits.
    {
        let mut st = lock(&card.state);
        st.on_card.insert(WINDOW.start / TILE, 0);
        st.pending.insert(WINDOW.start / TILE, None);
    }
    host.card_map(a);
    let mapped = *lock(&card.value);
    assert!(
        reaches(&card.fence, mapped, Duration::from_secs(5)),
        "the mappings waited for work behind a fence wait not met"
    );
    // `b`'s work ahead of the wait may be done already, so the batch may not have
    // waited at all; it was bounded either way.
    assert_eq!(card.counters().remaps_bounded, 1);
    // The title's signal, from the CPU: `b` goes on.
    host.signal_cpu(title, 1).expect("the signal");
    let end = Instant::now() + Duration::from_secs(5);
    while host.queue_completed(b) < 2 {
        assert!(Instant::now() < end, "the queue never passed its wait");
        std::thread::sleep(Duration::from_millis(5));
    }
}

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

fn device() -> Option<ID3D12Device> {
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
        let host = Arc::new(D3d12Host::new(&device, false).expect("host"));
        let card = CardShared::new(&device, window).expect("card");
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
        let stagings = self.bridge.submit(seq, used, labels);
        self.host.card_map(self.q);
        if !stagings.is_empty() {
            let mut rec = self.host.open(HostKind::Direct).expect("open");
            for st in &stagings {
                assert_eq!(self.host.upload(&mut rec, st, 0).expect("upload"), None);
            }
            self.run(rec);
        }
        let back = self.host.card_reads_back(seq);
        if back {
            let mut rec = self.host.open(HostKind::Direct).expect("open");
            self.host.card_before(&mut rec, seq);
            self.run(rec);
        }
        let rec = self.host.open(HostKind::Direct).expect("open");
        work(&rec);
        let mut v = self.run(rec);
        if back {
            let mut rec = self.host.open(HostKind::Direct).expect("open");
            self.host.card_after(&mut rec, seq);
            v = self.run(rec);
        }
        assert!(self.host.wait_cpu(&[(self.host.queue_fence(self.q), v)], Duration::from_secs(10)).unwrap());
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
    assert!(rig.card.counters().read_back >= 2 * 1024);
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

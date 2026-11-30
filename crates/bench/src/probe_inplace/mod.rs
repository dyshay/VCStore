//! Probe #2 of the design ("4090 probe"): what it costs the card to read
//! constants the CPU wrote, in place in CPU memory, against copying the
//! changed parts to video memory once per submission.
//!
//! Synthetic only: no title is involved. Each frame the CPU rewrites K % of
//! N constant slices (256 B..4 KiB, at varied 256-byte aligned offsets of a
//! 64-256 MB region), then N compute dispatches each read one slice through
//! a root constant buffer view. One frame is in flight at a time, so the GPU
//! times of the variants are not mixed.
//!
//! Variants:
//! - `a-map`: a pagefile-backed section (`SEC_COMMIT`) mapped with
//!   `MapViewOfFile3`; the heap opened over it with
//!   `ID3D12Device3::OpenExistingHeapFromFileMapping`; CBVs read it in place.
//! - `a-view`: the same section's view opened with
//!   `ID3D12Device13::OpenExistingHeapFromAddress1` (address and size).
//! - `a-addr`: a `VirtualAlloc` block opened with
//!   `ID3D12Device3::OpenExistingHeapFromAddress`.
//! - `b-copy`: the CPU writes plain memory; the changed slices are copied to
//!   an UPLOAD buffer, then by `CopyBufferRegion` to a DEFAULT buffer that the
//!   CBVs read (video memory).
//! - `c-gpu-upload`: the CPU writes straight into a `D3D12_HEAP_TYPE_GPU_UPLOAD`
//!   buffer (video memory the CPU can write), when the device has them.

pub mod gpu;
pub mod memory;

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::time::Instant;

use windows::Win32::Graphics::Direct3D12::{
    D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_GPU_UPLOAD, D3D12_HEAP_TYPE_UPLOAD, D3D12_RANGE,
    D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST,
    D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER, ID3D12Device3,
    ID3D12Device13, ID3D12Heap, ID3D12Resource,
};
use windows::core::Interface;

use crate::rng::Rng;
use crate::slices::{self, MAX_SLICE, Slice};
use crate::stats::{Summary, summarize};
use gpu::{Gpu, OUT_SLOTS, buffer_desc, transition};
use memory::{Block, Section};

const MB: u64 = 1 << 20;

/// One way of giving the card the CPU's constants.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Variant {
    InPlaceMapping,
    InPlaceView,
    InPlaceAddress,
    CopyToVram,
    GpuUpload,
}

impl Variant {
    pub const ALL: [Self; 5] = [Self::InPlaceMapping, Self::InPlaceView, Self::InPlaceAddress, Self::CopyToVram, Self::GpuUpload];

    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::InPlaceMapping => "a-map",
            Self::InPlaceView => "a-view",
            Self::InPlaceAddress => "a-addr",
            Self::CopyToVram => "b-copy",
            Self::GpuUpload => "c-gpu-upload",
        }
    }

    #[must_use]
    pub fn from_name(s: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|v| v.name() == s)
    }
}

/// The probe's settings.
#[derive(Clone, Debug, PartialEq)]
pub struct Options {
    /// Run on WARP, briefly (CI-style check), instead of the card.
    pub warp: bool,
    pub draws: usize,
    pub region_mb: u64,
    pub rewrite_pct: f64,
    pub frames: usize,
    pub warmup: usize,
    pub seed: u64,
    pub variants: Vec<Variant>,
    /// Run folder; default `%LOCALAPPDATA%\vcstore\runs\probe-inplace-<time>`.
    pub out: Option<PathBuf>,
}

impl Options {
    /// The card's defaults: 6000 draws, 128 MB, 5 %, 300 frames after 30.
    #[must_use]
    pub fn card() -> Self {
        Self {
            warp: false,
            draws: 6000,
            region_mb: 128,
            rewrite_pct: 5.0,
            frames: 300,
            warmup: 30,
            seed: 0x5EED,
            variants: Variant::ALL.to_vec(),
            out: None,
        }
    }

    /// WARP's defaults: small and short.
    #[must_use]
    pub fn warp() -> Self {
        Self { warp: true, draws: 200, region_mb: 8, frames: 12, warmup: 2, ..Self::card() }
    }

    /// Parses the arguments after `probe-inplace`.
    pub fn parse(args: &[String]) -> Result<Self, String> {
        let mut o = if args.iter().any(|a| a == "--warp") { Self::warp() } else { Self::card() };
        let mut it = args.iter();
        while let Some(a) = it.next() {
            if a == "--warp" {
                continue;
            }
            let mut value = || it.next().ok_or_else(|| format!("{a} needs a value"));
            match a.as_str() {
                "--draws" => o.draws = num(a, value()?)?,
                "--region-mb" => o.region_mb = num(a, value()?)?,
                "--rewrite-pct" => o.rewrite_pct = num(a, value()?)?,
                "--frames" => o.frames = num(a, value()?)?,
                "--warmup" => o.warmup = num(a, value()?)?,
                "--seed" => o.seed = num(a, value()?)?,
                "--out" => o.out = Some(PathBuf::from(value()?)),
                "--variants" => {
                    o.variants = value()?
                        .split(',')
                        .map(|s| Variant::from_name(s.trim()).ok_or_else(|| format!("unknown variant {s:?}")))
                        .collect::<Result<_, _>>()?;
                }
                _ => return Err(format!("unknown argument {a:?}")),
            }
        }
        if o.frames == 0 || o.draws == 0 || o.region_mb == 0 {
            return Err("--frames, --draws and --region-mb must be above zero".into());
        }
        if !(0.0..=100.0).contains(&o.rewrite_pct) {
            return Err("--rewrite-pct must be within 0..=100".into());
        }
        slices::layout(o.region_mb * MB, o.draws, o.seed).map_err(|e| e.to_string())?;
        Ok(o)
    }
}

fn num<T: std::str::FromStr>(flag: &str, v: &str) -> Result<T, String> {
    v.parse().map_err(|_| format!("{flag}: {v:?} is not a number"))
}

/// One measured frame.
#[derive(Clone, Copy, Debug, Default)]
pub struct Frame {
    /// The "title" rewriting its slices.
    pub cpu_write_ms: f64,
    /// The layer copying the changed slices to the upload buffer (b only).
    pub cpu_copy_ms: f64,
    /// Recording and submitting the frame's commands.
    pub cpu_record_ms: f64,
    /// Start of the frame to the card's fence.
    pub wall_ms: f64,
    pub gpu_ms: f64,
    /// The copies at the frame's start (b only).
    pub gpu_copy_ms: f64,
    pub changed_bytes: u64,
}

/// What one variant gave.
#[derive(Clone, Debug)]
pub struct Outcome {
    pub variant: Variant,
    /// `ok`, or why the variant did not run.
    pub status: String,
    /// Where the shaders read the constants.
    pub location: &'static str,
    /// Opening the heap over CPU memory (a), or making the buffers (b, c).
    pub open_ms: f64,
    pub ws_delta: i64,
    pub pagefile_delta: i64,
    pub frames: Vec<Frame>,
    /// Bytes the layer copies per frame (b: CPU to upload, then upload to VRAM).
    pub copies_bytes_per_frame: bool,
}

/// Where the CBVs point, and what the CPU writes into.
struct Target {
    gpu_va: u64,
    title: *mut u8,
    copy: Option<CopyPath>,
    location: &'static str,
    // Dropped in this order: resources, then the heap, then the memory under it.
    _buffer: ID3D12Resource,
    _heap: Option<ID3D12Heap>,
    _memory: Memory,
}

struct CopyPath {
    upload: ID3D12Resource,
    upload_ptr: *mut u8,
    vram: ID3D12Resource,
}

enum Memory {
    Section(Section),
    Block(Block),
    None,
}

struct Opened {
    target: Target,
    open_ms: f64,
    ws_delta: i64,
    pagefile_delta: i64,
}

fn delta(after: u64, before: u64) -> i64 {
    after as i64 - before as i64
}

fn open_in_place(g: &Gpu, variant: Variant, region: u64) -> Result<Opened, Box<dyn std::error::Error>> {
    let size = region as usize;
    let memory = if variant == Variant::InPlaceAddress { Memory::Block(Block::new(size)?) } else { Memory::Section(Section::new(size)?) };
    let ptr = match &memory {
        Memory::Section(s) => s.ptr(),
        Memory::Block(b) => b.ptr(),
        Memory::None => unreachable!(),
    };
    // SAFETY: the whole region we just made.
    unsafe { memory::fill(ptr, size) };
    let (ws0, pf0) = memory::working_set();
    let start = Instant::now();
    // SAFETY: opening heaps over memory of ours that outlives them (dropped
    // after them in `Target`), and placing one buffer at its start.
    let (heap, buffer) = unsafe {
        let heap: ID3D12Heap = match (&memory, variant) {
            (Memory::Section(s), Variant::InPlaceMapping) => g.device.cast::<ID3D12Device3>()?.OpenExistingHeapFromFileMapping(s.handle)?,
            (Memory::Section(s), Variant::InPlaceView) => g.device.cast::<ID3D12Device13>()?.OpenExistingHeapFromAddress1(s.ptr().cast(), size)?,
            (Memory::Block(b), _) => g.device.cast::<ID3D12Device3>()?.OpenExistingHeapFromAddress(b.ptr().cast())?,
            _ => unreachable!(),
        };
        let mut buffer: Option<ID3D12Resource> = None;
        g.device.CreatePlacedResource(
            &heap,
            0,
            &buffer_desc(region, D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER),
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &raw mut buffer,
        )?;
        (heap, buffer.ok_or("no placed buffer")?)
    };
    let open_ms = start.elapsed().as_secs_f64() * 1e3;
    let (ws1, pf1) = memory::working_set();
    // SAFETY: a buffer of ours.
    let gpu_va = unsafe { buffer.GetGPUVirtualAddress() };
    Ok(Opened {
        target: Target {
            gpu_va,
            title: ptr,
            copy: None,
            location: "system memory, in place",
            _buffer: buffer,
            _heap: Some(heap),
            _memory: memory,
        },
        open_ms,
        ws_delta: delta(ws1, ws0),
        pagefile_delta: delta(pf1, pf0),
    })
}

fn map(r: &ID3D12Resource) -> windows::core::Result<*mut u8> {
    let mut p = std::ptr::null_mut();
    // SAFETY: mapping a CPU-visible buffer of ours for writing; nothing is read.
    unsafe { r.Map(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }), Some(&raw mut p))? };
    Ok(p.cast())
}

fn open_copy(g: &mut Gpu, region: u64, ring: u64) -> Result<Opened, Box<dyn std::error::Error>> {
    let size = region as usize;
    let block = Block::new(size)?;
    // SAFETY: the whole block we just made.
    unsafe { memory::fill(block.ptr(), size) };
    let (ws0, pf0) = memory::working_set();
    let start = Instant::now();
    let vram = g.committed(D3D12_HEAP_TYPE_DEFAULT, region, D3D12_RESOURCE_STATE_COPY_DEST)?;
    let upload = g.committed(D3D12_HEAP_TYPE_UPLOAD, ring, D3D12_RESOURCE_STATE_GENERIC_READ)?;
    let upload_ptr = map(&upload)?;
    {
        // The first full copy, through a staging buffer of the region's size.
        let staging = g.committed(D3D12_HEAP_TYPE_UPLOAD, region, D3D12_RESOURCE_STATE_GENERIC_READ)?;
        let sp = map(&staging)?;
        // SAFETY: both hold `size` bytes; then a copy of ours on our list.
        unsafe {
            std::ptr::copy_nonoverlapping(block.ptr(), sp, size);
            g.begin()?;
            g.list.CopyBufferRegion(&vram, 0, &staging, 0, region);
            g.list.ResourceBarrier(&[transition(&vram, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER)]);
        }
        let v = g.submit()?;
        g.wait(v)?;
    }
    let open_ms = start.elapsed().as_secs_f64() * 1e3;
    let (ws1, pf1) = memory::working_set();
    // SAFETY: a buffer of ours.
    let gpu_va = unsafe { vram.GetGPUVirtualAddress() };
    Ok(Opened {
        target: Target {
            gpu_va,
            title: block.ptr(),
            copy: Some(CopyPath { upload, upload_ptr, vram: vram.clone() }),
            location: "video memory, copied per frame",
            _buffer: vram,
            _heap: None,
            _memory: Memory::Block(block),
        },
        open_ms,
        ws_delta: delta(ws1, ws0),
        pagefile_delta: delta(pf1, pf0),
    })
}

fn open_gpu_upload(g: &Gpu, region: u64) -> Result<Opened, Box<dyn std::error::Error>> {
    if !g.gpu_upload_supported() {
        return Err("no GPU upload heaps (D3D12_OPTIONS16.GPUUploadHeapSupported is false: resizable BAR off, or an old runtime)".into());
    }
    let (ws0, pf0) = memory::working_set();
    let start = Instant::now();
    let buffer = g.committed(D3D12_HEAP_TYPE_GPU_UPLOAD, region, D3D12_RESOURCE_STATE_COMMON)?;
    let ptr = map(&buffer)?;
    let open_ms = start.elapsed().as_secs_f64() * 1e3;
    let (ws1, pf1) = memory::working_set();
    // SAFETY: the mapped buffer holds `region` bytes.
    unsafe { memory::fill(ptr, region as usize) };
    // SAFETY: a buffer of ours.
    let gpu_va = unsafe { buffer.GetGPUVirtualAddress() };
    Ok(Opened {
        target: Target {
            gpu_va,
            title: ptr,
            copy: None,
            location: "video memory, written by the CPU (BAR)",
            _buffer: buffer,
            _heap: None,
            _memory: Memory::None,
        },
        open_ms,
        ws_delta: delta(ws1, ws0),
        pagefile_delta: delta(pf1, pf0),
    })
}

/// Runs the frames of one variant.
#[allow(clippy::many_single_char_names)]
fn frames(g: &mut Gpu, t: &Target, o: &Options, layout: &[Slice]) -> Result<Vec<Frame>, Box<dyn std::error::Error>> {
    let total = o.warmup + o.frames;
    let count = slices::changed_count(o.draws, o.rewrite_pct);
    let mut rng = Rng::new(o.seed ^ 0xF00D);
    let (mut scratch, mut changed) = (Vec::new(), Vec::new());
    let mut pattern = vec![0u8; MAX_SLICE as usize];
    let mut out = Vec::with_capacity(total);
    let mut copies: Vec<(u64, u64, u64)> = Vec::with_capacity(count);
    for frame in 0..total {
        let start = Instant::now();
        slices::pick_changed(o.draws, count, &mut rng, &mut scratch, &mut changed);
        let value = (frame as f32).to_le_bytes();
        for chunk in pattern.as_chunks_mut::<4>().0 {
            *chunk = value;
        }
        for &i in &changed {
            let s = layout[i as usize];
            // SAFETY: slices lie inside the region `title` points to.
            unsafe { std::ptr::copy_nonoverlapping(pattern.as_ptr(), t.title.add(s.offset as usize), s.size as usize) };
        }
        let wrote = Instant::now();
        copies.clear();
        if let Some(c) = &t.copy {
            let mut cursor = 0u64;
            for &i in &changed {
                let s = layout[i as usize];
                // SAFETY: the ring holds `count` slices of up to MAX_SLICE bytes.
                unsafe {
                    std::ptr::copy_nonoverlapping(t.title.add(s.offset as usize), c.upload_ptr.add(cursor as usize), s.size as usize);
                }
                copies.push((s.offset, cursor, u64::from(s.size)));
                cursor += u64::from(s.size);
            }
        }
        let copied = Instant::now();
        let q = (frame * 3) as u32;
        g.begin()?;
        g.timestamp(q);
        if let Some(c) = &t.copy {
            // SAFETY: recording on our open list, buffers of ours.
            unsafe {
                g.list.ResourceBarrier(&[transition(&c.vram, D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER, D3D12_RESOURCE_STATE_COPY_DEST)]);
                for &(dst, src, n) in &copies {
                    g.list.CopyBufferRegion(&c.vram, dst, &c.upload, src, n);
                }
                g.list.ResourceBarrier(&[transition(&c.vram, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER)]);
            }
        }
        g.timestamp(q + 1);
        for (d, s) in layout.iter().enumerate() {
            let constants = [s.size / 16, (d as u32 % OUT_SLOTS) * 64];
            // SAFETY: recording on our open list; the address lies in the buffer.
            unsafe {
                g.list.SetComputeRoot32BitConstants(0, 2, constants.as_ptr().cast(), 0);
                g.list.SetComputeRootConstantBufferView(1, t.gpu_va + s.offset);
                g.list.Dispatch(1, 1, 1);
            }
        }
        g.timestamp(q + 2);
        g.resolve(q, 3);
        let v = g.submit()?;
        let submitted = Instant::now();
        g.wait(v)?;
        let done = Instant::now();
        out.push(Frame {
            cpu_write_ms: ms(wrote - start),
            cpu_copy_ms: ms(copied - wrote),
            cpu_record_ms: ms(submitted - copied),
            wall_ms: ms(done - start),
            gpu_ms: 0.0,
            gpu_copy_ms: 0.0,
            changed_bytes: slices::bytes_of(layout, &changed),
        });
    }
    let ts = g.timestamps((total * 3) as u32)?;
    let hz = g.timestamp_hz as f64;
    for (i, f) in out.iter_mut().enumerate() {
        let (begin, copied, end) = (ts[i * 3], ts[i * 3 + 1], ts[i * 3 + 2]);
        f.gpu_ms = end.saturating_sub(begin) as f64 * 1e3 / hz;
        f.gpu_copy_ms = copied.saturating_sub(begin) as f64 * 1e3 / hz;
    }
    Ok(out.split_off(o.warmup))
}

fn ms(d: std::time::Duration) -> f64 {
    d.as_secs_f64() * 1e3
}

fn run_variant(g: &mut Gpu, v: Variant, o: &Options, layout: &[Slice]) -> Outcome {
    let region = o.region_mb * MB;
    let ring = (slices::changed_count(o.draws, o.rewrite_pct).max(1) as u64 * u64::from(MAX_SLICE)).next_multiple_of(1 << 16);
    let opened = match v {
        Variant::InPlaceMapping | Variant::InPlaceView | Variant::InPlaceAddress => open_in_place(g, v, region),
        Variant::CopyToVram => open_copy(g, region, ring),
        Variant::GpuUpload => open_gpu_upload(g, region),
    };
    let mut outcome = Outcome {
        variant: v,
        status: String::new(),
        location: "",
        open_ms: f64::NAN,
        ws_delta: 0,
        pagefile_delta: 0,
        frames: Vec::new(),
        copies_bytes_per_frame: v == Variant::CopyToVram,
    };
    match opened {
        Err(e) => outcome.status = format!("not run: {e}"),
        Ok(op) => {
            outcome.location = op.target.location;
            outcome.open_ms = op.open_ms;
            outcome.ws_delta = op.ws_delta;
            outcome.pagefile_delta = op.pagefile_delta;
            match frames(g, &op.target, o, layout) {
                Ok(f) => {
                    outcome.frames = f;
                    outcome.status = "ok".into();
                }
                Err(e) => outcome.status = format!("failed: {e}"),
            }
            // Nothing of the target is in use once its last frame's fence passed;
            // after a failure, wait for whatever was submitted before dropping it.
            let _ = g.idle();
        }
    }
    outcome
}

/// What a probe run gave, and where it wrote it.
pub struct Report {
    pub dir: PathBuf,
    pub text: String,
    pub outcomes: Vec<Outcome>,
}

/// Runs the probe with `o`, writes the run folder, returns the report.
pub fn run(o: &Options) -> Result<Report, Box<dyn std::error::Error>> {
    let layout = slices::layout(o.region_mb * MB, o.draws, o.seed)?;
    let total = (o.warmup + o.frames) as u32;
    let mut g = Gpu::new(o.warp, total)?;
    let dir = match &o.out {
        Some(d) => d.clone(),
        None => default_dir(o.warp)?,
    };
    std::fs::create_dir_all(&dir)?;
    let outcomes: Vec<Outcome> = o.variants.iter().map(|&v| run_variant(&mut g, v, o, &layout)).collect();
    let text = report_text(o, &g, &layout, &outcomes);
    std::fs::write(dir.join("summary.txt"), &text)?;
    std::fs::write(dir.join("summary.csv"), summary_csv(o, &layout, &outcomes))?;
    std::fs::write(dir.join("frames.csv"), frames_csv(&outcomes))?;
    Ok(Report { dir, text, outcomes })
}

fn default_dir(warp: bool) -> Result<PathBuf, Box<dyn std::error::Error>> {
    let base = std::env::var_os("LOCALAPPDATA").ok_or("LOCALAPPDATA is not set")?;
    // SAFETY: fills a structure of ours.
    let t = unsafe { windows::Win32::System::SystemInformation::GetLocalTime() };
    let name = format!(
        "probe-inplace-{:04}{:02}{:02}-{:02}{:02}{:02}{}",
        t.wYear,
        t.wMonth,
        t.wDay,
        t.wHour,
        t.wMinute,
        t.wSecond,
        if warp { "-warp" } else { "" }
    );
    Ok(Path::new(&base).join("vcstore").join("runs").join(name))
}

/// Bytes the shaders read per frame (every slice, every frame).
fn read_bytes(layout: &[Slice]) -> u64 {
    layout.iter().map(|s| u64::from(s.size)).sum()
}

struct Row {
    gpu: Summary,
    gpu_copy: Summary,
    cpu: Summary,
    write: Summary,
    copy: Summary,
    record: Summary,
    wall: Summary,
    changed: f64,
}

fn row(out: &Outcome) -> Row {
    let col = |f: fn(&Frame) -> f64| summarize(&out.frames.iter().map(f).collect::<Vec<_>>());
    Row {
        gpu: col(|f| f.gpu_ms),
        gpu_copy: col(|f| f.gpu_copy_ms),
        cpu: col(|f| f.cpu_write_ms + f.cpu_copy_ms + f.cpu_record_ms),
        write: col(|f| f.cpu_write_ms),
        copy: col(|f| f.cpu_copy_ms),
        record: col(|f| f.cpu_record_ms),
        wall: col(|f| f.wall_ms),
        changed: col(|f| f.changed_bytes as f64).mean,
    }
}

fn report_text(o: &Options, g: &Gpu, layout: &[Slice], outcomes: &[Outcome]) -> String {
    let mut s = String::new();
    let _ = writeln!(s, "probe-inplace on {}{}", g.adapter_name, if o.warp { " (WARP)" } else { "" });
    let _ = writeln!(
        s,
        "draws {} | region {} MB | rewrite {} % of slices per frame | {} frames after {} warm-up | seed {:#x} | shader {} ({:.1} ms)",
        o.draws, o.region_mb, o.rewrite_pct, o.frames, o.warmup, o.seed, g.compiler, g.compile_ms
    );
    let _ = writeln!(s, "shaders read {:.2} MB per frame; one frame in flight; times in ms (mean / p95)\n", read_bytes(layout) as f64 / MB as f64);
    let _ = writeln!(
        s,
        "{:<13} {:>9} {:>8} {:>17} {:>8} {:>17} {:>8} {:>8} {:>8} {:>10} {:>10}  status",
        "variant", "open ms", "WS +MB", "GPU ms", "GPU cp", "CPU ms", "write", "copy", "record", "MB/frame", "copied MB"
    );
    for out in outcomes {
        if out.frames.is_empty() {
            let _ = writeln!(s, "{:<13} {:>9} {:>8} {:>17} {:>8} {:>17} {:>8} {:>8} {:>8} {:>10} {:>10}  {}", out.variant.name(), "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", out.status);
            continue;
        }
        let r = row(out);
        let copied = if out.copies_bytes_per_frame { r.changed / MB as f64 } else { 0.0 };
        let _ = writeln!(
            s,
            "{:<13} {:>9.2} {:>8.1} {:>8.3} / {:>6.3} {:>8.3} {:>8.3} / {:>6.3} {:>8.3} {:>8.3} {:>8.3} {:>10.2} {:>10.2}  {} ({})",
            out.variant.name(),
            out.open_ms,
            out.ws_delta as f64 / MB as f64,
            r.gpu.mean,
            r.gpu.p95,
            r.gpu_copy.mean,
            r.cpu.mean,
            r.cpu.p95,
            r.write.mean,
            r.copy.mean,
            r.record.mean,
            r.changed / MB as f64,
            copied,
            out.status,
            out.location
        );
    }
    let _ = writeln!(
        s,
        "\nopen ms: opening the heap over CPU memory (a), or making the buffers and the first full copy (b), or the GPU upload buffer (c).\n\
         WS +MB: working-set change over that step. MB/frame: bytes the CPU rewrote. copied MB: bytes the layer copied (CPU to upload, then upload to VRAM).\n\
         GPU cp: the copies at the frame's start. CPU ms = write + copy + record (submission included, the wait for the card excluded)."
    );
    s
}

fn summary_csv(o: &Options, layout: &[Slice], outcomes: &[Outcome]) -> String {
    let mut s = String::from(
        "variant,status,location,draws,region_mb,rewrite_pct,frames,open_ms,ws_delta_bytes,pagefile_delta_bytes,\
         gpu_ms_mean,gpu_ms_median,gpu_ms_p95,gpu_copy_ms_mean,cpu_ms_mean,cpu_ms_p95,cpu_write_ms_mean,cpu_copy_ms_mean,\
         cpu_record_ms_mean,wall_ms_mean,cpu_written_bytes_per_frame,layer_copied_bytes_per_frame,shader_read_bytes_per_frame\n",
    );
    for out in outcomes {
        let r = row(out);
        let copied = if out.copies_bytes_per_frame { r.changed } else { 0.0 };
        let _ = writeln!(
            s,
            "{},\"{}\",\"{}\",{},{},{},{},{:.4},{},{},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.0},{:.0},{}",
            out.variant.name(),
            out.status.replace('"', "'"),
            out.location,
            o.draws,
            o.region_mb,
            o.rewrite_pct,
            out.frames.len(),
            out.open_ms,
            out.ws_delta,
            out.pagefile_delta,
            r.gpu.mean,
            r.gpu.median,
            r.gpu.p95,
            r.gpu_copy.mean,
            r.cpu.mean,
            r.cpu.p95,
            r.write.mean,
            r.copy.mean,
            r.record.mean,
            r.wall.mean,
            r.changed,
            copied,
            read_bytes(layout)
        );
    }
    s
}

fn frames_csv(outcomes: &[Outcome]) -> String {
    let mut s = String::from("variant,frame,gpu_ms,gpu_copy_ms,cpu_write_ms,cpu_copy_ms,cpu_record_ms,wall_ms,changed_bytes\n");
    for out in outcomes {
        for (i, f) in out.frames.iter().enumerate() {
            let _ = writeln!(
                s,
                "{},{},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{}",
                out.variant.name(),
                i,
                f.gpu_ms,
                f.gpu_copy_ms,
                f.cpu_write_ms,
                f.cpu_copy_ms,
                f.cpu_record_ms,
                f.wall_ms,
                f.changed_bytes
            );
        }
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(s: &str) -> Vec<String> {
        s.split_whitespace().map(String::from).collect()
    }

    #[test]
    fn defaults_match_the_design() {
        let o = Options::parse(&[]).unwrap();
        assert_eq!((o.draws, o.region_mb, o.frames, o.warmup), (6000, 128, 300, 30));
        assert!((o.rewrite_pct - 5.0).abs() < f64::EPSILON);
        assert_eq!(o.variants.len(), 5);
        assert!(!o.warp);
        let w = Options::parse(&args("--warp")).unwrap();
        assert!(w.warp && w.draws < 6000 && w.frames < 300);
    }

    #[test]
    fn parse_reads_every_flag() {
        let o = Options::parse(&args("--draws 100 --region-mb 64 --rewrite-pct 10 --frames 5 --warmup 1 --seed 3 --variants a-map,b-copy --out x")).unwrap();
        assert_eq!((o.draws, o.region_mb, o.frames, o.warmup, o.seed), (100, 64, 5, 1, 3));
        assert_eq!(o.variants, vec![Variant::InPlaceMapping, Variant::CopyToVram]);
        assert_eq!(o.out, Some(PathBuf::from("x")));
        // --warp keeps explicit values.
        assert_eq!(Options::parse(&args("--draws 50 --warp")).unwrap().draws, 50);
    }

    #[test]
    fn parse_refuses_bad_input() {
        for bad in ["--draws", "--draws x", "--variants a-map,zz", "--frames 0", "--rewrite-pct 101", "--what", "--region-mb 1 --draws 6000"] {
            assert!(Options::parse(&args(bad)).is_err(), "{bad}");
        }
    }

    #[test]
    fn variant_names_round_trip() {
        for v in Variant::ALL {
            assert_eq!(Variant::from_name(v.name()), Some(v));
        }
    }

    #[test]
    fn csv_has_one_line_per_frame_and_variant() {
        let layout = slices::layout(8 * MB, 10, 1).unwrap();
        let o = Options { draws: 10, region_mb: 8, ..Options::warp() };
        let mk = |v, n| Outcome {
            variant: v,
            status: if n > 0 { "ok".into() } else { "not run: \"x\"".into() },
            location: "here",
            open_ms: 1.0,
            ws_delta: 0,
            pagefile_delta: 0,
            frames: vec![Frame { gpu_ms: 1.0, changed_bytes: 512, ..Frame::default() }; n],
            copies_bytes_per_frame: v == Variant::CopyToVram,
        };
        let outs = [mk(Variant::InPlaceMapping, 3), mk(Variant::CopyToVram, 2), mk(Variant::GpuUpload, 0)];
        assert_eq!(frames_csv(&outs).lines().count(), 1 + 5);
        let sum = summary_csv(&o, &layout, &outs);
        assert_eq!(sum.lines().count(), 1 + 3);
        let header_cols = sum.lines().next().unwrap().split(',').count();
        assert!(sum.lines().nth(2).unwrap().contains(",512,512,"));
        assert_eq!(sum.lines().nth(1).unwrap().split(',').count(), header_cols);
    }
}

//! The D3D12 host. The first test needs no device; the others run only with
//! `VCSTORE_TEST_DEVICE` set (`1`: the default adapter, `warp`: WARP), with the debug
//! layer when the system has it.

use std::sync::Arc;
use std::time::Duration;

use vcs_graph::fake::FakeMemory;
use vcs_graph::{
    Access as GAccess, Command, Config, FenceId, Frame, List, Placement, Plane, Queue, Rect,
    ResourceId, Runner, Scaling, State, Subresource, WaitMemory, Width, WriteLabel,
};
use vcs_mem::{Backing, PhysSpan, Span, Staging};
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM;

use super::*;
use crate::backend::{Backend, BackendConfig};
use crate::fake::FakeBridge;
use crate::mem_bridge::MemUse;
use crate::record::{EncodeWork, Encoder, Recorder};

#[test]
fn our_barrier_values_are_d3d12s() {
    use crate::barrier::Legacy;
    assert_eq!(sync(Sync::ALL_SHADING), D3D12_BARRIER_SYNC_ALL_SHADING);
    assert_eq!(
        sync(Sync::COMPUTE_SHADING),
        D3D12_BARRIER_SYNC_COMPUTE_SHADING
    );
    assert_eq!(sync(Sync::COPY), D3D12_BARRIER_SYNC_COPY);
    assert_eq!(sync(Sync::RENDER_TARGET), D3D12_BARRIER_SYNC_RENDER_TARGET);
    assert_eq!(sync(Sync::DEPTH_STENCIL), D3D12_BARRIER_SYNC_DEPTH_STENCIL);
    assert_eq!(
        sync(Sync::EXECUTE_INDIRECT),
        D3D12_BARRIER_SYNC_EXECUTE_INDIRECT
    );
    assert_eq!(sync(Sync::ALL), D3D12_BARRIER_SYNC_ALL);
    assert_eq!(access(Access::NO_ACCESS), D3D12_BARRIER_ACCESS_NO_ACCESS);
    assert_eq!(
        access(Access::SHADER_RESOURCE),
        D3D12_BARRIER_ACCESS_SHADER_RESOURCE
    );
    assert_eq!(
        access(Access::UNORDERED_ACCESS),
        D3D12_BARRIER_ACCESS_UNORDERED_ACCESS
    );
    assert_eq!(
        access(Access::RENDER_TARGET),
        D3D12_BARRIER_ACCESS_RENDER_TARGET
    );
    assert_eq!(
        access(Access::DEPTH_STENCIL_READ),
        D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ
    );
    assert_eq!(
        access(Access::DEPTH_STENCIL_WRITE),
        D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE
    );
    assert_eq!(access(Access::COPY_DEST), D3D12_BARRIER_ACCESS_COPY_DEST);
    assert_eq!(
        access(Access::COPY_SOURCE),
        D3D12_BARRIER_ACCESS_COPY_SOURCE
    );
    assert_eq!(
        access(Access::INDIRECT_ARGUMENT),
        D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT
    );
    assert_eq!(
        access(Access::CONSTANT_BUFFER),
        D3D12_BARRIER_ACCESS_CONSTANT_BUFFER
    );
    assert_eq!(
        access(Access::VERTEX_BUFFER),
        D3D12_BARRIER_ACCESS_VERTEX_BUFFER
    );
    assert_eq!(
        access(Access::INDEX_BUFFER),
        D3D12_BARRIER_ACCESS_INDEX_BUFFER
    );
    let l = |x: Legacy| D3D12_RESOURCE_STATES(x.0 as i32);
    assert_eq!(l(Legacy::RENDER_TARGET), D3D12_RESOURCE_STATE_RENDER_TARGET);
    assert_eq!(
        l(Legacy::UNORDERED_ACCESS),
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS
    );
    assert_eq!(l(Legacy::DEPTH_WRITE), D3D12_RESOURCE_STATE_DEPTH_WRITE);
    assert_eq!(l(Legacy::DEPTH_READ), D3D12_RESOURCE_STATE_DEPTH_READ);
    assert_eq!(
        l(Legacy::NON_PIXEL_SHADER_RESOURCE),
        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
    );
    assert_eq!(
        l(Legacy::PIXEL_SHADER_RESOURCE),
        D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE
    );
    assert_eq!(
        l(Legacy::INDIRECT_ARGUMENT),
        D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT
    );
    assert_eq!(l(Legacy::COPY_DEST), D3D12_RESOURCE_STATE_COPY_DEST);
    assert_eq!(l(Legacy::COPY_SOURCE), D3D12_RESOURCE_STATE_COPY_SOURCE);
    assert_eq!(
        l(Legacy::VERTEX_AND_CONSTANT_BUFFER),
        D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER
    );
    assert_eq!(l(Legacy::INDEX_BUFFER), D3D12_RESOURCE_STATE_INDEX_BUFFER);
}

/// A device, only with `VCSTORE_TEST_DEVICE` set (agents never run these).
fn device() -> Option<ID3D12Device> {
    let v = std::env::var("VCSTORE_TEST_DEVICE").ok()?;
    Some(create_device(v.eq_ignore_ascii_case("warp"), true).expect("a device"))
}

/// Records nothing but the barriers: the debug layer checks them.
struct NoWork;

impl Encoder<D3d12Host> for NoWork {
    fn encode(&self, _: &D3d12Host, _: &mut D3d12Rec, _: &EncodeWork<'_>, _: &mut MemUse) {}
    fn compose(&self, _: &D3d12Host, _: &mut D3d12Rec, _: Queue, _: &[Plane], _: &mut MemUse) {}
}

fn work(accesses: &[(Subresource, State)]) -> Command {
    Command::Work {
        words: vec![0],
        accesses: accesses
            .iter()
            .map(|&(s, st)| GAccess::new(s, st))
            .collect(),
    }
}

fn texture_for_test(device: &ID3D12Device) -> ID3D12Resource {
    texture(
        device,
        64,
        64,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_RESOURCE_STATE_COMMON,
    )
    .expect("texture")
}

/// One frame over three queues on the device: a render target read by compute (a lifted
/// barrier with enhanced barriers; another texture is presented), a buffer written by compute and copied by the copy
/// queue, labels, a title fence placed in memory, a CPU-path memory wait met by a label.
fn frame_on_three_queues(force_legacy: bool) {
    let Some(device) = device() else { return };
    let host = Arc::new(D3d12Host::new(&device, force_legacy).expect("host"));
    let tex = ResourceId(1);
    let buf = ResourceId(2);
    let out = ResourceId(3);
    let shown = ResourceId(4);
    // Everything starts common (the only state legacy-made textures may leave by
    // enhanced barriers).
    host.register(tex, &texture_for_test(&device), ResKind::Texture);
    let b = super::buffer(&device, 1 << 16, D3D12_HEAP_TYPE_DEFAULT).expect("buffer");
    host.register(buf, &b, ResKind::Buffer);
    let o = super::buffer(&device, 1 << 16, D3D12_HEAP_TYPE_DEFAULT).expect("buffer");
    host.register(out, &o, ResKind::Buffer);
    host.register(shown, &texture_for_test(&device), ResKind::Texture);

    let memory = Arc::new(FakeMemory::default());
    let bridge = Arc::new(FakeBridge::new(Arc::clone(&memory)));
    let backend = Backend::new(
        Arc::clone(&host),
        Arc::clone(&bridge),
        BackendConfig::default(),
    );
    let recorder = Recorder::new(Arc::clone(&host), NoWork);
    let mut runner = Runner::new(
        Arc::new(recorder),
        backend,
        Arc::clone(&memory),
        Config {
            workers: 3,
            watchdog: Duration::from_secs(2),
            hang: Some(Duration::from_secs(10)),
            label_fence: false,
        },
    );
    runner.declare(tex, 1, State::COMMON);
    runner.declare(buf, 1, State::COMMON);
    runner.declare(out, 1, State::COMMON);
    runner.declare(shown, 1, State::COMMON);

    let t = Subresource::new(1, 0);
    let bsub = Subresource::new(2, 0);
    let osub = Subresource::new(3, 0);
    let flag = 0x1000;
    let gfx: List = vec![
        work(&[(t, State::RENDER_TARGET)]),
        Command::WriteLabel(WriteLabel::set(flag, Width::W32, 1)),
    ]
    .into();
    let compute: List = vec![
        Command::WaitMemory(WaitMemory::new(
            flag,
            Width::W32,
            vcs_graph::Compare::Equal,
            1,
        )),
        work(&[(t, State::SHADER_RESOURCE), (bsub, State::UNORDERED_ACCESS)]),
    ]
    .into();
    let copy: List = vec![work(&[
        (bsub, State::COPY_SOURCE),
        (osub, State::COPY_DEST),
    ])]
    .into();
    let plane = Plane {
        sub: Subresource::new(4, 0),
        source: Rect {
            left: 0,
            top: 0,
            right: 64,
            bottom: 64,
        },
        placement: Placement::FULL,
        scaling: Scaling::Default,
        token: 1,
    };
    let mut frame = Frame::new();
    frame
        .execute(Queue::GRAPHICS, &[gfx])
        .execute(Queue::COMPUTE, &[compute])
        .signal(Queue::COMPUTE, FenceId(1), 1)
        .wait_fence(Queue::COPY, FenceId(1), 1)
        .execute(Queue::COPY, &[copy])
        .signal_at(Queue::COPY, FenceId(2), 7, 0x2000)
        .present(Queue::GRAPHICS, &[plane]);
    for _ in 0..3 {
        let report = runner.run_frame(&frame);
        assert!(report.stuck.is_none(), "the label met the wait");
        runner.queues_mut().flush_all();
    }
    let backend = runner.queues();
    let last = backend.lander().last();
    assert!(backend.lander().wait_landed(last, Duration::from_secs(10)));
    assert_eq!(memory.value(0x2000), 7, "the fence in memory landed");
    let c = backend.counters();
    assert_eq!(
        c.errors,
        0,
        "{c:?}: {:?}
{:#?}",
        backend.last_error(),
        host.debug_errors()
    );
    if host.model() == BarrierModel::Enhanced {
        assert!(
            c.lifts > 0,
            "render target to shader read is lifted off compute"
        );
    }
    let errors = host.debug_errors();
    assert!(errors.is_empty(), "debug layer: {errors:#?}");
}

#[test]
fn device_runs_a_frame_on_three_queues() {
    frame_on_three_queues(false);
}

#[test]
fn device_runs_a_frame_on_three_queues_with_legacy_barriers() {
    frame_on_three_queues(true);
}

struct OneBuffer(ID3D12Resource);

impl CardSpace for OneBuffer {
    fn locate(&self, phys: PhysSpan) -> Option<(ID3D12Resource, u64)> {
        Some((self.0.clone(), phys.span.start))
    }
}

#[test]
fn device_uploads_a_staging_into_the_card_space() {
    let Some(device) = device() else { return };
    let host = D3d12Host::new(&device, false).expect("host");
    let card = super::buffer(&device, 1 << 16, D3D12_HEAP_TYPE_DEFAULT).expect("card");
    let back = super::buffer(&device, 1 << 16, D3D12_HEAP_TYPE_READBACK).expect("readback");
    host.set_card_space(Box::new(OneBuffer(card.clone())));
    let q = host
        .create_queue(HostKind::Direct, crate::HostPriority::Normal)
        .expect("queue");
    let bytes: Vec<u8> = (0..4096u32).map(|i| (i * 7) as u8).collect();
    let mut st = Staging::new(vcs_mem::Fence(1));
    st.push(
        PhysSpan::new(Backing::Section(1), Span::new(256, 256 + 4096)),
        &bytes,
    );
    let st = Arc::new(st);
    // Twice: the second reuses a recycled list and ring space.
    for _ in 0..2 {
        let mut rec = host.open(HostKind::Direct).expect("open");
        assert_eq!(host.upload(&mut rec, &st, 0).expect("upload"), None);
        let list = host.close(rec).expect("close");
        host.execute(q, vec![list]).expect("execute");
        // The read back in a call of its own, as the backend runs uploads: the card
        // buffer, promoted to a copy destination by the upload, decays to common at the
        // boundary and is promoted to a copy source here.
        let rec = host.open(HostKind::Direct).expect("open");
        // SAFETY: buffers of ours.
        unsafe { rec.list.CopyBufferRegion(&back, 0, &card, 256, 4096) };
        let list = host.close(rec).expect("close");
        let v = host.execute(q, vec![list]).expect("execute");
        assert!(
            host.wait_cpu(&[(host.queue_fence(q), v)], Duration::from_secs(10))
                .unwrap()
        );
    }
    let mut p = std::ptr::null_mut();
    // SAFETY: a readback buffer of ours, after its copy finished.
    unsafe { back.Map(0, None, Some(&raw mut p)) }.expect("map");
    // SAFETY: 4096 bytes of the mapped readback buffer.
    let got = unsafe { std::slice::from_raw_parts(p.cast::<u8>(), 4096) };
    assert_eq!(got, &bytes[..]);
    assert!(host.debug_errors().is_empty(), "{:#?}", host.debug_errors());
}

/// A host dropped while its queues still run (here a large copy just executed) waits for
/// them: D3D12 reports a queue final-released while in use, in the device's messages,
/// which the next host on the same device reads.
#[test]
fn device_a_host_dropped_with_work_in_flight_waits_for_it() {
    let Some(device) = device() else { return };
    let len = 256u64 << 20;
    // The buffers outlive the host (the copy uses them until it has waited).
    let from = super::buffer(&device, len, D3D12_HEAP_TYPE_DEFAULT).expect("buffer");
    let to = super::buffer(&device, len, D3D12_HEAP_TYPE_DEFAULT).expect("buffer");
    {
        let host = D3d12Host::new(&device, false).expect("host");
        let q = host.create_queue(HostKind::Copy, crate::HostPriority::Normal).expect("queue");
        let rec = host.open(HostKind::Copy).expect("open");
        // SAFETY: buffers of ours, of `len` bytes.
        unsafe { rec.list.CopyBufferRegion(&to, 0, &from, 0, len) };
        let list = host.close(rec).expect("close");
        host.execute(q, vec![list]).expect("execute");
    }
    let next = D3d12Host::new(&device, false).expect("host");
    let errors = next.debug_errors();
    assert!(
        !errors.iter().any(|e| e.contains("while still in use")),
        "{errors:#?}"
    );
}

/// A staging four times the upload ring streams through it: the host stops when the ring
/// holds only this list's copies, the list runs, and the next one goes on from there;
/// every byte reaches the card.
#[test]
fn device_streams_a_staging_larger_than_the_upload_ring() {
    let Some(device) = device() else { return };
    let ring = 1 << 16;
    let host = D3d12Host::new(&device, false).expect("host").with_upload_ring(ring);
    let len = 4 * ring as usize;
    let card = super::buffer(&device, len as u64 + 256, D3D12_HEAP_TYPE_DEFAULT).expect("card");
    let back = super::buffer(&device, len as u64, D3D12_HEAP_TYPE_READBACK).expect("readback");
    host.set_card_space(Box::new(OneBuffer(card.clone())));
    let q = host
        .create_queue(HostKind::Direct, crate::HostPriority::Normal)
        .expect("queue");
    let bytes: Vec<u8> = (0..len as u32).map(|i| (i * 13 + i / 251) as u8).collect();
    let mut st = Staging::new(vcs_mem::Fence(1));
    // Two slices, the second the larger.
    let cut = len / 3;
    st.push(PhysSpan::new(Backing::Section(1), Span::new(256, 256 + cut as u64)), &bytes[..cut]);
    st.push(PhysSpan::new(Backing::Section(1), Span::new(256 + cut as u64, 256 + len as u64)), &bytes[cut..]);
    let st = Arc::new(st);
    let mut from = 0;
    let mut calls = 0;
    loop {
        let mut rec = host.open(HostKind::Direct).expect("open");
        let next = host.upload(&mut rec, &st, from).expect("upload");
        let list = host.close(rec).expect("close");
        host.execute(q, vec![list]).expect("execute");
        calls += 1;
        match next {
            Some(at) => {
                assert!(at > from, "each call moves on");
                from = at;
            }
            None => break,
        }
    }
    assert!(calls >= 4, "a ring of a quarter of the staging: {calls} calls");
    let rec = host.open(HostKind::Direct).expect("open");
    // SAFETY: buffers of ours.
    unsafe { rec.list.CopyBufferRegion(&back, 0, &card, 256, len as u64) };
    let list = host.close(rec).expect("close");
    let v = host.execute(q, vec![list]).expect("execute");
    assert!(host.wait_cpu(&[(host.queue_fence(q), v)], Duration::from_secs(10)).unwrap());
    let mut p = std::ptr::null_mut();
    // SAFETY: a readback buffer of ours, after its copy finished.
    unsafe { back.Map(0, None, Some(&raw mut p)) }.expect("map");
    // SAFETY: `len` bytes of the mapped readback buffer.
    let got = unsafe { std::slice::from_raw_parts(p.cast::<u8>(), len) };
    assert!(got == &bytes[..], "every byte reached the card");
    assert!(host.debug_errors().is_empty(), "{:#?}", host.debug_errors());
}

#[test]
fn device_presents_on_a_window() {
    use windows::Win32::UI::WindowsAndMessaging::{
        CreateWindowExW, DestroyWindow, WINDOW_EX_STYLE, WS_OVERLAPPEDWINDOW,
    };
    let Some(device) = device() else { return };
    let host = Arc::new(D3d12Host::new(&device, false).expect("host"));
    let q = host
        .create_queue(HostKind::Direct, crate::HostPriority::Normal)
        .expect("queue");
    // SAFETY: a plain window of a system class, destroyed at the end.
    let hwnd = unsafe {
        CreateWindowExW(
            WINDOW_EX_STYLE(0),
            windows::core::w!("STATIC"),
            windows::core::w!("vcs-gpu-back test"),
            WS_OVERLAPPEDWINDOW,
            0,
            0,
            320,
            240,
            None,
            None,
            None,
            None,
        )
    }
    .expect("window");
    let mut chain =
        SwapChain::new(&host, q, hwnd, 320, 240, DXGI_FORMAT_R8G8B8A8_UNORM).expect("swap chain");
    for _ in 0..4 {
        let outcome = chain.present(&host, q, &[]);
        assert!(
            matches!(outcome, PresentOutcome::Shown { .. }),
            "{outcome:?}"
        );
    }
    chain
        .close(&host, q)
        .expect("the chain closes once its queue is idle");
    // SAFETY: our window.
    unsafe {
        let _ = DestroyWindow(hwnd);
    }
    assert!(host.debug_errors().is_empty(), "{:#?}", host.debug_errors());
}

/// Timestamp labels read the clock the title is given (the performance counter, between
/// two readings of it taken around them), and it moves; a high-priority compute queue is
/// made as one.
#[test]
fn device_clocks_move_and_queue_priorities_are_kept() {
    let Some(device) = device() else { return };
    let host = D3d12Host::new(&device, false).expect("host");
    let qpc = || {
        let mut n = 0i64;
        // SAFETY: an out-pointer to a local.
        let _ = unsafe { windows::Win32::System::Performance::QueryPerformanceCounter(&raw mut n) };
        n.cast_unsigned()
    };
    let q = host
        .create_queue(HostKind::Compute, crate::HostPriority::High)
        .expect("queue");
    assert_eq!(host.queue_priority(q), crate::HostPriority::High);
    let before = qpc();
    let (g0, s0) = (
        host.clock(vcs_graph::TimeSource::Gpu),
        host.clock(vcs_graph::TimeSource::System),
    );
    std::thread::sleep(Duration::from_millis(5));
    let (g1, s1) = (
        host.clock(vcs_graph::TimeSource::Gpu),
        host.clock(vcs_graph::TimeSource::System),
    );
    let after = qpc();
    assert!(g1 > g0 && s1 > s0, "gpu {g0} -> {g1}, system {s0} -> {s1}");
    for v in [g0, s0, g1, s1] {
        assert!((before..=after).contains(&v), "{v} not on the title's clock ({before}..={after})");
    }
}

/// A cleared output, presented with a capture asked for, reads back as that colour in the
/// PNG written from it; the capture at the end does too.
#[test]
fn device_captures_the_presented_image() {
    use std::sync::Mutex;

    use windows::Win32::UI::WindowsAndMessaging::{CreateWindowExW, DestroyWindow, WINDOW_EX_STYLE, WS_OVERLAPPEDWINDOW};
    struct Keep(Arc<Mutex<Vec<Readback>>>);
    impl CaptureSink for Keep {
        fn wanted(&mut self) -> bool {
            true
        }
        fn taken(&mut self, r: Readback) {
            self.0.lock().unwrap().push(r);
        }
    }
    let Some(device) = device() else { return };
    let host = Arc::new(D3d12Host::new(&device, false).expect("host"));
    let q = host.create_queue(HostKind::Direct, crate::HostPriority::Normal).expect("queue");
    // SAFETY: a plain window of a system class, destroyed at the end.
    let hwnd = unsafe {
        CreateWindowExW(WINDOW_EX_STYLE(0), windows::core::w!("STATIC"), windows::core::w!("vcs-gpu-back capture"), WS_OVERLAPPEDWINDOW, 0, 0, 64, 32, None, None, None, None)
    }
    .expect("window");
    let mut chain = SwapChain::new(&host, q, hwnd, 64, 32, DXGI_FORMAT_R8G8B8A8_UNORM).expect("swap chain");
    // Clear the output to a colour.
    // SAFETY: a heap and a view of ours, recorded and run before the present.
    unsafe {
        let heap: ID3D12DescriptorHeap = device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV, NumDescriptors: 1, ..Default::default() })
            .expect("rtv heap");
        let rtv = heap.GetCPUDescriptorHandleForHeapStart();
        device.CreateRenderTargetView(chain.output(), None, rtv);
        let rec = host.open(HostKind::Direct).expect("list");
        rec.list.ClearRenderTargetView(rtv, &[1.0, 0.5, 0.0, 1.0], None);
        let list = host.close(rec).expect("closed");
        host.execute(q, vec![list]).expect("executed");
    }
    let kept = Arc::new(Mutex::new(Vec::new()));
    chain.set_capture(Some(Box::new(Keep(Arc::clone(&kept)))));
    assert!(matches!(chain.present(&host, q, &[]), PresentOutcome::Shown { .. }));
    let end = chain.capture_now(&host, q).expect("capture at the end");
    let mut readbacks = std::mem::take(&mut *kept.lock().unwrap());
    readbacks.push(end);
    for r in &readbacks {
        let start = std::time::Instant::now();
        while host.queue_completed(r.queue) < r.value {
            assert!(start.elapsed() < Duration::from_secs(10), "the copy finishes");
            std::thread::sleep(Duration::from_millis(2));
        }
        let rgba = r.rgba().expect("maps");
        let png = crate::capture::png_rgba(r.width, r.height, &rgba, 1).expect("png");
        let (w, h, back) = crate::capture::read_png_rgba(&png).expect("reads");
        assert_eq!((w, h), (64, 32));
        assert!(back[0] == 255 && (127..=128).contains(&back[1]) && back[2] == 0 && back[3] == 255, "the cleared colour: {:?}", &back[..4]);
    }
    chain.close(&host, q).expect("closes");
    // SAFETY: our window.
    unsafe {
        let _ = DestroyWindow(hwnd);
    }
    assert!(host.debug_errors().is_empty(), "{:#?}", host.debug_errors());
}

/// A resized chain presents at its new size: its buffers, its output (which the host's
/// compositions render into) and its captures all take it.
#[test]
fn device_resizes_the_chain_and_its_output() {
    use windows::Win32::UI::WindowsAndMessaging::{CreateWindowExW, DestroyWindow, WINDOW_EX_STYLE, WS_OVERLAPPEDWINDOW};
    let Some(device) = device() else { return };
    let host = Arc::new(D3d12Host::new(&device, false).expect("host"));
    let q = host.create_queue(HostKind::Direct, crate::HostPriority::Normal).expect("queue");
    // SAFETY: a plain window of a system class, destroyed at the end.
    let hwnd = unsafe {
        CreateWindowExW(WINDOW_EX_STYLE(0), windows::core::w!("STATIC"), windows::core::w!("vcs-gpu-back resize"), WS_OVERLAPPEDWINDOW, 0, 0, 64, 32, None, None, None, None)
    }
    .expect("window");
    let mut chain = SwapChain::new(&host, q, hwnd, 64, 32, DXGI_FORMAT_R8G8B8A8_UNORM).expect("swap chain");
    assert!(matches!(chain.present(&host, q, &[]), PresentOutcome::Shown { .. }));
    chain.resize(&host, q, 128, 96).expect("resized");
    assert_eq!(chain.size(), (128, 96));
    // SAFETY: a resource of ours.
    let d = unsafe { chain.output().GetDesc() };
    assert_eq!((d.Width, d.Height), (128, 96));
    assert!(host.output().is_some_and(|o| &o == chain.output()), "compositions render into the new output");
    assert!(matches!(chain.present(&host, q, &[]), PresentOutcome::Shown { .. }));
    chain.resize(&host, q, 128, 96).expect("the same size: nothing to do");
    let r = chain.capture_now(&host, q).expect("capture");
    assert_eq!((r.width, r.height), (128, 96));
    chain.close(&host, q).expect("closes");
    // SAFETY: our window.
    unsafe {
        let _ = DestroyWindow(hwnd);
    }
    assert!(host.debug_errors().is_empty(), "{:#?}", host.debug_errors());
}

/// A title render target, a depth buffer of a console-only format and an unordered-access
/// volume get host copies under the title's numbers; a texture the card only reads and a
/// buffer do not; a release takes the copy away.
#[test]
fn device_makes_copies_of_the_textures_the_card_writes() {
    use crate::resources::{TitleResourceDesc, TitleResources};
    let Some(device) = device() else { return };
    let host = D3d12Host::new(&device, false).expect("host");
    let d = |dimension, format, flags| TitleResourceDesc {
        dimension,
        width: 256,
        height: 128,
        depth_or_array_size: 1,
        mip_levels: 1,
        format,
        sample_count: 1,
        flags,
        layout: 0,
        address: 0,
    };
    let made = [
        (ResourceId(1), d(3, 28, 0x1 | 0x2_0000)),
        (ResourceId(2), d(3, 118, 0x2)),
        (ResourceId(3), d(4, 10, 0x4)),
    ];
    for (id, desc) in made {
        host.created(id, &desc).expect("made");
        assert!(host.resource(id).is_some(), "{id:?}");
    }
    host.created(ResourceId(4), &d(3, 28, 0)).unwrap();
    host.created(ResourceId(5), &d(1, 0, 0x4)).unwrap();
    assert!(host.resource(ResourceId(4)).is_none() && host.resource(ResourceId(5)).is_none());
    host.released(ResourceId(1));
    assert!(host.resource(ResourceId(1)).is_none());
}

/// The host copies of title textures are made castable to every format of their size
/// where the card allows it, as the console views them: an 8-bit single-channel view of
/// an A8 copy and a 32-bit float view of an RGBA8 copy are taken (both refused by D3D12
/// on copies made without castable formats), and the device lives.
#[test]
fn device_makes_title_texture_copies_castable_to_their_size() {
    use vcs_desc::views::{HostDim, HostView};
    use vcs_desc::Usage;
    let Some(device) = device() else { return };
    let Some(_) = castable_device(&device) else {
        eprintln!("no relaxed format casting on this card: nothing to check");
        return;
    };
    // SAFETY: plain heap creation.
    let heap: ID3D12DescriptorHeap = unsafe {
        device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, NumDescriptors: 1, ..Default::default() })
    }
    .expect("heap");
    // SAFETY: a heap of ours.
    let at = unsafe { heap.GetCPUDescriptorHandleForHeapStart() };
    // The last: a 32-bit unsigned texture written as unordered access, read as shared-
    // exponent colour.
    for (format, view, flags) in [(65u32, 61u32, 0x1), (28, 41, 0x1), (10, 16, 0x1), (42, 67, 0x4)] {
        let d = crate::resources::TitleResourceDesc { dimension: 3, width: 64, height: 64, depth_or_array_size: 1, mip_levels: 1, format, sample_count: 1, flags, layout: 0, address: 0 };
        let tex = title_texture(&device, &d).expect("made");
        assert!(vcs_desc::d3d12::facts(&tex).castable, "format {format}");
        let h = HostView {
            usage: Usage::Srv,
            format: view,
            dim: HostDim::Tex2d,
            mapping: 0x1688,
            first_mip: 0,
            mips: 1,
            first_layer: 0,
            layers: 1,
            plane: 0,
            min_lod: 0.0,
            first_element: 0,
            elements: 0,
            stride: 0,
        };
        vcs_desc::d3d12::checked_view(&device, &tex, &h, at).unwrap_or_else(|e| panic!("{format} as {view}: {e:?}"));
        // SAFETY: a device of ours.
        assert!(unsafe { device.GetDeviceRemovedReason() }.is_ok(), "{format} as {view}");
    }
    // Depth keeps its family: not castable, and made as before.
    let d = crate::resources::TitleResourceDesc { dimension: 3, width: 64, height: 64, depth_or_array_size: 1, mip_levels: 1, format: 45, sample_count: 1, flags: 0x2, layout: 0, address: 0 };
    assert!(!vcs_desc::d3d12::facts(&title_texture(&device, &d).expect("made")).castable);
    let errors = D3d12Host::new(&device, false).expect("host").debug_errors();
    assert!(errors.is_empty(), "debug layer: {errors:#?}");
}

/// An unordered-access view the title names in an sRGB format, of a title texture made in
/// it: D3D12 takes no sRGB format for unordered access (debug message 342, then the
/// device is removed), so the view is made in its linear twin and the debug layer stays
/// quiet; a format the card takes for no unordered access at all is refused (its slot
/// reads null) rather than made.
#[test]
fn device_makes_srgb_unordered_access_views_linear() {
    use vcs_desc::views::{HostDim, HostView};
    use vcs_desc::Usage;
    let Some(device) = device() else { return };
    // SAFETY: plain heap creation.
    let heap: ID3D12DescriptorHeap = unsafe {
        device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, NumDescriptors: 1, ..Default::default() })
    }
    .expect("heap");
    // SAFETY: a heap of ours.
    let at = unsafe { heap.GetCPUDescriptorHandleForHeapStart() };
    let uav = |format| HostView {
        usage: Usage::Uav,
        format,
        dim: HostDim::Tex2d,
        mapping: 0x1688,
        first_mip: 0,
        mips: 1,
        first_layer: 0,
        layers: 1,
        plane: 0,
        min_lod: 0.0,
        first_element: 0,
        elements: 0,
        stride: 0,
    };
    for format in [29u32, 91] {
        let d = crate::resources::TitleResourceDesc { dimension: 3, width: 64, height: 64, depth_or_array_size: 1, mip_levels: 1, format, sample_count: 1, flags: 0x4, layout: 0, address: 0 };
        let tex = title_texture(&device, &d).expect("made");
        if vcs_desc::d3d12::facts(&tex).flags & 0x4 == 0 {
            eprintln!("format {format}: no unordered access on its copy here: nothing to check");
            continue;
        }
        vcs_desc::d3d12::checked_view(&device, &tex, &uav(format), at).unwrap_or_else(|e| panic!("{format}: {e:?}"));
        // SAFETY: a device of ours.
        assert!(unsafe { device.GetDeviceRemovedReason() }.is_ok(), "{format}");
    }
    // Shared-exponent colour takes no unordered access on any card: refused, not made.
    let d = crate::resources::TitleResourceDesc { dimension: 3, width: 64, height: 64, depth_or_array_size: 1, mip_levels: 1, format: 42, sample_count: 1, flags: 0x4, layout: 0, address: 0 };
    let tex = title_texture(&device, &d).expect("made");
    assert!(vcs_desc::d3d12::checked_view(&device, &tex, &uav(67), at).is_err());
    let errors = D3d12Host::new(&device, false).expect("host").debug_errors();
    assert!(errors.is_empty(), "debug layer: {errors:#?}");
}

/// Render-target and depth views are checked as D3D12 checks them before they are made:
/// a format outside the texture's family and castable formats, a mip or layer past its
/// own, are refused (they would remove the device).
#[test]
fn device_refuses_target_views_d3d12_would_refuse() {
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
    let Some(device) = device() else { return };
    let d = crate::resources::TitleResourceDesc { dimension: 3, width: 64, height: 64, depth_or_array_size: 1, mip_levels: 1, format: 65, sample_count: 1, flags: 0x1, layout: 0, address: 0 };
    let tex = title_texture(&device, &d).expect("made");
    assert!(target_view_ok(&tex, DXGI_FORMAT(65), 0, 0, false).is_ok());
    assert!(target_view_ok(&tex, DXGI_FORMAT(28), 0, 0, false).is_err(), "32 bits over 8");
    assert!(target_view_ok(&tex, DXGI_FORMAT(65), 1, 0, false).is_err());
    assert!(target_view_ok(&tex, DXGI_FORMAT(65), 0, 1, false).is_err());
    let castable = castable_device(&device).is_some();
    assert_eq!(target_view_ok(&tex, DXGI_FORMAT(61), 0, 0, false).is_ok(), castable, "R8 over A8 only when castable");
    // The card takes no depth in an 8-bit colour format.
    assert!(target_view_ok(&tex, DXGI_FORMAT(65), 0, 0, true).is_err());
    // A typeless texture: a typed render target of its family, never its own format.
    let d = crate::resources::TitleResourceDesc { format: 27, ..d };
    let tex = title_texture(&device, &d).expect("made");
    assert!(target_view_ok(&tex, DXGI_FORMAT(27), 0, 0, false).is_err(), "typeless");
    assert!(target_view_ok(&tex, DXGI_FORMAT(vcs_desc::formats::typed(27) as i32), 0, 0, false).is_ok());
    // A typeless depth texture: its depth member.
    let d = crate::resources::TitleResourceDesc { format: 39, flags: 0x2, ..d };
    let tex = title_texture(&device, &d).expect("made");
    assert!(target_view_ok(&tex, DXGI_FORMAT(39), 0, 0, true).is_err(), "typeless");
    assert!(target_view_ok(&tex, DXGI_FORMAT(vcs_desc::formats::depth_typed(39) as i32), 0, 0, true).is_ok());
    let errors = D3d12Host::new(&device, false).expect("host").debug_errors();
    assert!(errors.is_empty(), "debug layer: {errors:#?}");
}

/// A plane the composition reads: a typeless copy is read in its typed member, a layer
/// past its own is refused, and a depth copy (which the card cannot read as made) too.
#[test]
fn device_reads_planes_only_in_views_d3d12_takes() {
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
    let Some(device) = device() else { return };
    let d = crate::resources::TitleResourceDesc { dimension: 3, width: 64, height: 64, depth_or_array_size: 1, mip_levels: 1, format: 27, sample_count: 1, flags: 0x1, layout: 0, address: 0 };
    let tex = title_texture(&device, &d).expect("made");
    assert_eq!(plane_view_format(&tex, 0, 0), Ok(DXGI_FORMAT(28)));
    assert!(plane_view_format(&tex, 0, 1).is_err());
    assert!(plane_view_format(&tex, 1, 0).is_err());
    let d = crate::resources::TitleResourceDesc { format: 45, flags: 0x2, ..d };
    let tex = title_texture(&device, &d).expect("made");
    assert!(plane_view_format(&tex, 0, 0).is_err(), "depth-stencil format");
}

/// Whole-resource and buffer copies are checked as D3D12 checks them (no device needed).
#[test]
fn copies_d3d12_would_refuse_are_refused() {
    let tex = |format: i32, w: u64| D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: w,
        Height: 16,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT(format),
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        ..Default::default()
    };
    let buf = |w: u64| D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: w, Height: 1, DepthOrArraySize: 1, MipLevels: 1, ..Default::default() };
    assert!(copy_ok(&tex(28, 16), &tex(29, 16)).is_ok(), "one family");
    assert!(copy_ok(&tex(28, 16), &tex(41, 16)).is_ok(), "one size, castable");
    assert!(copy_ok(&tex(28, 16), &tex(28, 32)).is_err(), "sizes");
    assert!(copy_ok(&tex(71, 16), &tex(28, 16)).is_err(), "block-compressed against colour");
    assert!(copy_ok(&tex(28, 16), &tex(61, 16)).is_err(), "32 against 8 bits");
    assert!(copy_ok(&tex(28, 16), &buf(16)).is_err());
    assert!(copy_ok(&buf(256), &buf(256)).is_ok());
    assert!(copy_ok(&buf(256), &buf(512)).is_err());
    assert!(buffer_copy_ok(&buf(256), 0, &buf(512), 256, 256).is_ok());
    assert!(buffer_copy_ok(&buf(256), 16, &buf(512), 0, 256).is_err());
    assert!(buffer_copy_ok(&buf(256), 0, &buf(512), u64::MAX, 2).is_err());
    assert!(buffer_copy_ok(&tex(28, 16), 0, &buf(512), 0, 4).is_err());
}

/// Texture-region copies are checked as D3D12 checks them (no device needed): the
/// console places footprints at 256 bytes, where D3D12 asks 512.
#[test]
fn texture_region_copies_d3d12_would_refuse_are_refused() {
    use CopySide::{Placed, Texture};
    let tex = |format: i32, w: u64, mips: u16| D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: w,
        Height: 64,
        DepthOrArraySize: 2,
        MipLevels: mips,
        Format: DXGI_FORMAT(format),
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        ..Default::default()
    };
    let foot = |format: i32, w: u32, h: u32, pitch: u32| D3D12_SUBRESOURCE_FOOTPRINT { Format: DXGI_FORMAT(format), Width: w, Height: h, Depth: 1, RowPitch: pitch };
    let rgba = tex(28, 64, 3);
    let up = foot(28, 64, 64, 256);
    let b = |l, t, r, bo| D3D12_BOX { left: l, top: t, front: 0, right: r, bottom: bo, back: 1 };
    assert!(texture_copy_ok(Texture(&rgba, 0), [0; 3], Placed(0, &up), None).is_ok(), "an upload of mip 0");
    assert!(texture_copy_ok(Placed(1024, &up), [0; 3], Texture(&rgba, 0), None).is_ok(), "a read-back");
    assert!(texture_copy_ok(Texture(&rgba, 0), [0; 3], Placed(256, &up), None).is_err(), "256-byte placement");
    assert!(texture_copy_ok(Texture(&rgba, 0), [0; 3], Placed(0, &foot(28, 64, 64, 128)), None).is_err(), "pitch");
    assert!(texture_copy_ok(Texture(&rgba, 1), [0; 3], Placed(0, &up), None).is_err(), "64 texels into mip 1 (32)");
    assert!(texture_copy_ok(Texture(&rgba, 1), [0; 3], Placed(0, &up), Some(&b(0, 0, 32, 32))).is_ok(), "a box of it");
    assert!(texture_copy_ok(Texture(&rgba, 0), [48, 0, 0], Placed(0, &up), Some(&b(0, 0, 32, 32))).is_err(), "past the right edge");
    assert!(texture_copy_ok(Texture(&rgba, 5), [0; 3], Placed(0, &up), Some(&b(0, 0, 16, 16))).is_ok(), "mip 2 of layer 1 (16 texels)");
    assert!(texture_copy_ok(Texture(&rgba, 6), [0; 3], Placed(0, &up), None).is_err(), "past 3 mips x 2 layers");
    assert!(texture_copy_ok(Texture(&rgba, 0), [0; 3], Placed(0, &foot(61, 64, 64, 256)), None).is_err(), "8 against 32 bits");
    assert!(texture_copy_ok(Texture(&rgba, 0), [0; 3], Texture(&tex(41, 64, 1), 0), None).is_ok(), "castable textures");
    assert!(texture_copy_ok(Texture(&rgba, 0), [0; 3], Placed(0, &up), Some(&b(8, 0, 8, 4))).is_err(), "empty");
    let bc = tex(71, 64, 1);
    let bc_up = foot(71, 64, 64, 256);
    assert!(texture_copy_ok(Texture(&bc, 0), [4, 8, 0], Placed(0, &bc_up), Some(&b(0, 0, 16, 16))).is_ok(), "whole blocks");
    assert!(texture_copy_ok(Texture(&bc, 0), [2, 0, 0], Placed(0, &bc_up), Some(&b(0, 0, 16, 16))).is_err(), "half a block");
    assert!(texture_copy_ok(Placed(0, &up), [0; 3], Placed(0, &up), None).is_err(), "no texture");
    // Blocks a card compressed, written as 64- or 128-bit texels and copied into the
    // compressed texture: one texel a block.
    let blocks = |format| D3D12_RESOURCE_DESC { Height: 16, ..tex(format, 16, 1) };
    let blocks64 = blocks(17); // R32G32_UINT
    let blocks128 = blocks(3); // R32G32B32A32_UINT
    let bc3 = tex(78, 64, 1);
    assert!(texture_copy_ok(Texture(&bc, 0), [0; 3], Texture(&blocks64, 0), None).is_ok(), "BC1 from 16 x 16 blocks (64 x 64 texels)");
    assert!(texture_copy_ok(Texture(&bc, 0), [32, 0, 0], Texture(&blocks64, 0), Some(&b(0, 0, 8, 8))).is_ok(), "8 x 8 blocks at 32");
    assert!(texture_copy_ok(Texture(&bc, 0), [48, 0, 0], Texture(&blocks64, 0), Some(&b(0, 0, 8, 8))).is_err(), "past the right edge");
    assert!(texture_copy_ok(Texture(&bc3, 0), [0; 3], Texture(&blocks128, 0), None).is_ok(), "BC3 from 128-bit texels");
    assert!(texture_copy_ok(Texture(&bc3, 0), [0; 3], Texture(&blocks64, 0), None).is_err(), "BC3 blocks are 128 bits");
    assert!(texture_copy_ok(Texture(&blocks64, 0), [0; 3], Texture(&bc, 0), None).is_ok(), "and back out");
    assert!(texture_copy_ok(Texture(&bc, 0), [0; 3], Placed(0, &foot(17, 16, 16, 256)), None).is_err(), "not from a footprint");
}

/// A texture the card only reads: no copy at its creation; a view's ask makes one, filled
/// before the next submission from the title's bytes (tiled in the console's layout),
/// detiled; when the title's bytes change, the next submissions fill it again.
#[test]
#[allow(clippy::many_single_char_names)]
fn device_fills_the_copy_of_a_texture_the_card_only_reads() {
    use crate::resources::{TitleResourceDesc, TitleResources};
    use vcs_formats::texture::{Dimension, Texture, TextureDesc, layout_swizzle};
    let Some(device) = device() else { return };
    let host = D3d12Host::new(&device, false).expect("host");
    let q = host.create_queue(HostKind::Direct, crate::HostPriority::Normal).expect("queue");
    let (w, h) = (64u32, 32u32);
    let tile = |seed: u8| -> (Vec<u8>, Vec<u8>) {
        let swizzle = layout_swizzle(Dimension::Tex2d, 0, 0).expect("swizzle");
        let mut t = Texture::new(&TextureDesc { dimension: Dimension::Tex2d, width: w, height: h, depth_or_array: 1, mips: 1, format: 28, samples: 1, swizzle }).expect("layout");
        t.planes[0].layout.configure_xor(vcs_res::console::current().pipes());
        let linear: Vec<u8> = (0..w * h * 4).map(|i| (i as u8).wrapping_mul(7).wrapping_add(seed)).collect();
        let mut tiled = vec![0u8; t.size as usize];
        t.planes[0].layout.tile(&mut tiled, 0, 0, &linear, w as usize * 4, (w * h * 4) as usize).expect("tiles");
        (tiled, linear)
    };
    let (tiled, linear) = tile(1);
    let mut title = tiled.clone();
    let desc = TitleResourceDesc { dimension: 3, width: u64::from(w), height: h, depth_or_array_size: 1, mip_levels: 1, format: 28, sample_count: 1, flags: 0, layout: 0, address: title.as_ptr() as u64 };
    host.created(ResourceId(9), &desc).expect("told");
    assert!(host.resource(ResourceId(9)).is_none(), "no copy until a view names it");
    let copy = host.read_only_copy(ResourceId(9)).expect("made on ask");
    let back = super::buffer(&device, u64::from(256 * h), D3D12_HEAP_TYPE_READBACK).expect("readback");
    let read = || -> Vec<u8> {
        let rec = host.open(HostKind::Direct).expect("open");
        // SAFETY: an open list of ours; locations borrow live resources.
        unsafe {
            let dst = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&back),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: DXGI_FORMAT_R8G8B8A8_UNORM, Width: w, Height: h, Depth: 1, RowPitch: 256 },
                    },
                },
            };
            let src = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&copy),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            rec.list.CopyTextureRegion(&raw const dst, 0, 0, 0, &raw const src, None);
        }
        let list = host.close(rec).expect("close");
        let v = host.execute(q, vec![list]).expect("execute");
        assert!(host.wait_cpu(&[(host.queue_fence(q), v)], Duration::from_secs(10)).unwrap());
        let mut p = std::ptr::null_mut();
        // SAFETY: a readback buffer of ours, after its copy finished.
        unsafe { back.Map(0, None, Some(&raw mut p)) }.expect("map");
        // SAFETY: the mapped buffer's bytes.
        let got = unsafe { std::slice::from_raw_parts(p.cast::<u8>(), (256 * h) as usize) }.to_vec();
        // SAFETY: mapped above.
        unsafe { back.Unmap(0, None) };
        got
    };
    host.before_segment(q);
    assert_eq!(read(), linear, "filled, detiled");
    let c = host.fill_counters();
    assert_eq!((c.made, c.fills, c.refills, c.unsupported), (1, 1, 0, 0), "{c:?}");
    host.before_segment(q);
    assert_eq!(host.fill_counters().fills, 1, "unchanged: not filled again");
    let (tiled2, linear2) = tile(99);
    title.copy_from_slice(&tiled2);
    // The worker finds the change within a pass; the next submission fills it again.
    let until = std::time::Instant::now() + Duration::from_secs(5);
    while host.fill_counters().refills == 0 && std::time::Instant::now() < until {
        std::thread::sleep(super::fill::PASS_EVERY / 4);
        host.before_segment(q);
    }
    assert_eq!(read(), linear2, "filled again after the title's bytes changed");
    assert_eq!(host.fill_counters().refills, 1);
    host.released(ResourceId(9));
    assert!(host.debug_errors().is_empty(), "{:#?}", host.debug_errors());
}

/// A texture filled while its bytes are all zero (a video's frame buffer, filled at a menu
/// long before the first frame is decoded into it) is probed once a frame, however many
/// submissions went by: the title's first write is on the card at the first submission
/// after the next present, not at the worker's next pass (until then the card sampled
/// zeros: the movie's first frames were green).
#[test]
#[allow(clippy::many_single_char_names)]
fn device_sees_the_first_write_to_a_texture_filled_while_zero_by_the_next_frame() {
    use crate::resources::{TitleResourceDesc, TitleResources};
    use vcs_formats::texture::{Dimension, Texture, TextureDesc, layout_swizzle};
    let Some(device) = device() else { return };
    let host = D3d12Host::new(&device, false).expect("host");
    let q = host.create_queue(HostKind::Direct, crate::HostPriority::Normal).expect("queue");
    let (w, h) = (64u32, 32u32);
    let swizzle = layout_swizzle(Dimension::Tex2d, 0, 0).expect("swizzle");
    let mut t = Texture::new(&TextureDesc { dimension: Dimension::Tex2d, width: w, height: h, depth_or_array: 1, mips: 1, format: 28, samples: 1, swizzle }).expect("layout");
    t.planes[0].layout.configure_xor(vcs_res::console::current().pipes());
    let mut title = vec![0u8; t.size as usize];
    let desc = TitleResourceDesc { dimension: 3, width: u64::from(w), height: h, depth_or_array_size: 1, mip_levels: 1, format: 28, sample_count: 1, flags: 0, layout: 0, address: title.as_ptr() as u64 };
    host.created(ResourceId(11), &desc).expect("told");
    host.read_only_copy(ResourceId(11)).expect("made on ask");
    host.before_segment(q);
    let c = host.fill_counters();
    assert_eq!((c.fills, c.zero_fills), (1, 1), "filled once, from zeros: {c:?}");
    // More submissions than a changed copy stays hot for, with it unchanged.
    for _ in 0..=crate::d3d12::fill::HOT {
        host.before_segment(q);
    }
    assert_eq!(host.fill_counters().refills, 0, "unchanged, not filled again");
    // The title writes it (a decoded frame), presents and submits: probed once this
    // frame already, it is probed again after the present.
    let linear: Vec<u8> = (0..w * h * 4).map(|i| (i as u8).wrapping_mul(5).wrapping_add(3)).collect();
    t.planes[0].layout.tile(&mut title, 0, 0, &linear, w as usize * 4, (w * h * 4) as usize).expect("tiles");
    host.presented();
    host.before_segment(q);
    assert_eq!(host.fill_counters().refills, 1, "filled again at the next frame's first submission, not a pass later");
    host.released(ResourceId(11));
    assert!(host.debug_errors().is_empty(), "{:#?}", host.debug_errors());
}

/// An image view the title made from memory, with no texture resource: a host texture of
/// the view's own description (size, format, tiling mode), filled from the title's bytes,
/// detiled; the same description asked again is the same texture.
#[test]
fn device_makes_and_fills_a_texture_for_an_image_view_with_no_resource() {
    use vcs_desc::encode::{ResDim, Resource, ViewDesc, view_words};
    use vcs_formats::texture::{Dimension, Swizzle, Texture, TextureDesc};
    let Some(device) = device() else { return };
    let host = D3d12Host::new(&device, false).expect("host");
    let q = host.create_queue(HostKind::Direct, crate::HostPriority::Normal).expect("queue");
    let (width, height) = (64u32, 64u32);
    let mut texture = Texture::new(&TextureDesc { dimension: Dimension::Tex2d, width, height, depth_or_array: 1, mips: 1, format: 28, samples: 1, swizzle: Swizzle::SW_4KB_S }).expect("layout");
    texture.planes[0].layout.configure_xor(vcs_res::console::current().pipes());
    let linear: Vec<u8> = (0..width * height * 4).map(|i| (i as u8).wrapping_mul(13)).collect();
    // Title memory: the tiled bytes at a 64 KiB boundary of a buffer of ours.
    let mut memory = vec![0u8; texture.size as usize + 0x1_0000];
    let skip = (memory.as_ptr() as usize).next_multiple_of(0x1_0000) - memory.as_ptr() as usize;
    let at = &mut memory[skip..skip + texture.size as usize];
    texture.planes[0].layout.tile(at, 0, 0, &linear, width as usize * 4, (width * height * 4) as usize).expect("tiles");
    let address = at.as_ptr() as u64;
    let r = Resource { address, dim: ResDim::Tex2d, width: u64::from(width), height, depth_or_array: 1, mips: 1, format: 28, samples: 1, tiling: Swizzle::SW_4KB_S.0 as u8, stencil_offset: None };
    let words = view_words(&r, &ViewDesc::whole(&r)).expect("encoded");
    let vcs_desc::View::Image(view) = vcs_desc::decode_view(words).expect("decoded") else { panic!("an image") };
    let desc = fill::desc_of_view(&view).expect("described");
    assert_eq!((desc.width, desc.height, desc.format, desc.layout, desc.address), (64, 64, 28, 0x100 | 5, address));
    let (id, copy) = host.view_texture(desc, ViewAddress::NeverResource).expect("made");
    assert_eq!(host.view_texture(desc, ViewAddress::NeverResource).expect("again").0, id, "one texture per description");
    host.before_segment(q);
    let back = super::buffer(&device, u64::from(256 * height), D3D12_HEAP_TYPE_READBACK).expect("readback");
    let rec = host.open(HostKind::Direct).expect("open");
    // SAFETY: an open list of ours; locations borrow live resources.
    unsafe {
        let dst = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&back),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: DXGI_FORMAT_R8G8B8A8_UNORM, Width: width, Height: height, Depth: 1, RowPitch: 256 },
                },
            },
        };
        let src = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&copy),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        rec.list.CopyTextureRegion(&raw const dst, 0, 0, 0, &raw const src, None);
    }
    let list = host.close(rec).expect("close");
    let v = host.execute(q, vec![list]).expect("execute");
    assert!(host.wait_cpu(&[(host.queue_fence(q), v)], Duration::from_secs(10)).unwrap());
    let mut p = std::ptr::null_mut();
    // SAFETY: a readback buffer of ours, after its copy finished.
    unsafe { back.Map(0, None, Some(&raw mut p)) }.expect("map");
    // SAFETY: the mapped buffer's bytes.
    let got = unsafe { std::slice::from_raw_parts(p.cast::<u8>(), (256 * height) as usize) };
    assert!(got == &linear[..], "filled, detiled");
    assert_eq!(host.fill_counters().fills, 1);
    assert!(host.debug_errors().is_empty(), "{:#?}", host.debug_errors());
}

/// A copy whose last subresource is narrower than a row pitch (a 1 x 1 texture, mips of
/// a small one) is filled: the upload buffer runs to the last subresource's last pitch,
/// past the total the host gives (which ends at its last row's bytes).
#[test]
fn device_fills_tiny_textures_and_their_mips() {
    use crate::resources::{TitleResourceDesc, TitleResources};
    use vcs_formats::texture::{Dimension, Swizzle, Texture, TextureDesc};
    let Some(device) = device() else { return };
    let host = D3d12Host::new(&device, false).expect("host");
    let q = host.create_queue(HostKind::Direct, crate::HostPriority::Normal).expect("queue");
    let mut keep = Vec::new();
    for (id, width, mips) in [(1u32, 1u32, 1u16), (2, 4, 3)] {
        let mut t = Texture::new(&TextureDesc { dimension: Dimension::Tex2d, width, height: width, depth_or_array: 1, mips: u32::from(mips), format: 28, samples: 1, swizzle: Swizzle::SW_4KB_S }).expect("layout");
        t.planes[0].layout.configure_xor(vcs_res::console::current().pipes());
        let memory = vec![0x5Au8; t.size as usize + 0x1_0000];
        let skip = (memory.as_ptr() as usize).next_multiple_of(0x1_0000) - memory.as_ptr() as usize;
        let address = memory.as_ptr() as u64 + skip as u64;
        let desc = TitleResourceDesc { dimension: 3, width: u64::from(width), height: width, depth_or_array_size: 1, mip_levels: mips, format: 28, sample_count: 1, flags: 0, layout: 0x105, address };
        host.created(ResourceId(id), &desc).expect("told");
        host.read_only_copy(ResourceId(id)).expect("made");
        keep.push(memory);
    }
    host.before_segment(q);
    let c = host.fill_counters();
    assert_eq!((c.fills, c.unsupported), (2, 0), "{c:?} {:?}", host.fill_reasons());
    assert_eq!((c.ring_fills, c.own_buffers), (2, 0), "detiled into the upload ring");
    let fence = host.queue_fence(q);
    assert!(host.wait_cpu(&[(fence, host.executed(q))], Duration::from_secs(10)).unwrap());
    assert!(host.debug_errors().is_empty(), "{:#?}", host.debug_errors());
}

/// #79: a render target the title made without unordered access is made with it where
/// the card takes the format for it (`R32_FLOAT`), since the console's compute programs
/// write such targets; a format the card does not write that way (sRGB) is made a render
/// target alone, with no refused creation first.
#[test]
fn device_render_targets_take_unordered_access_where_the_format_allows() {
    use crate::resources::{TitleResourceDesc, TitleResources};
    let Some(device) = device() else { return };
    let host = D3d12Host::new(&device, false).expect("host");
    for (id, format, writable) in [(1u32, 41u32, true), (2, 29, false)] {
        let d = TitleResourceDesc { dimension: 3, width: 64, height: 64, depth_or_array_size: 1, mip_levels: 1, format, sample_count: 1, flags: 0x1, layout: 0, address: 0 };
        host.created(ResourceId(id), &d).expect("made");
        let r = host.resource(ResourceId(id)).expect("registered");
        // SAFETY: a resource of ours.
        let flags = unsafe { r.GetDesc() }.Flags;
        assert_ne!(flags.0 & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET.0, 0, "format {format}");
        assert_eq!(flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 != 0, writable, "format {format}");
    }
    assert!(host.debug_errors().is_empty(), "{:#?}", host.debug_errors());
}

/// A copy of a texture the card only reads is made writable where its format allows (a
/// shader may write it through a view the title made for that), and a copy the card
/// writes is no longer filled again from title memory.
#[test]
fn device_read_only_copies_are_writable_where_the_format_allows() {
    use crate::resources::{TitleResourceDesc, TitleResources};
    let Some(device) = device() else { return };
    let host = D3d12Host::new(&device, false).expect("host");
    let q = host.create_queue(HostKind::Direct, crate::HostPriority::Normal).expect("queue");
    let mut title = vec![7u8; 64 * 64];
    let other = vec![7u8; 64 * 64];
    // R8 (a movie's plane) takes writes; BC1 cannot.
    for (id, format, at) in [(1u32, 61u32, title.as_ptr() as u64), (2, 71, other.as_ptr() as u64)] {
        let d = TitleResourceDesc { dimension: 3, width: 64, height: 64, depth_or_array_size: 1, mip_levels: 1, format, sample_count: 1, flags: 0, layout: 0x100, address: at };
        host.created(ResourceId(id), &d).expect("told");
        let copy = host.read_only_copy(ResourceId(id)).expect("made");
        // SAFETY: a resource of ours.
        let flags = unsafe { copy.GetDesc() }.Flags;
        assert_eq!(flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 != 0, format == 61, "format {format}");
    }
    host.before_segment(q);
    let filled = host.fill_counters().fills;
    host.written_on_card(ResourceId(1));
    title.fill(9);
    for _ in 0..3 {
        host.before_segment(q);
    }
    assert_eq!(host.fill_counters().fills, filled, "its title bytes changed: not filled again");
    assert!(host.debug_errors().is_empty(), "{:#?}", host.debug_errors());
}

/// The census of view copies counts them by where their address lies, the addresses with
/// more than one and what differs between them, and those asked for lately. No device.
#[test]
fn the_view_census_counts_by_address_and_by_what_differs() {
    let mut c = ViewCensus::default();
    let key = |mips: u16, format: u32| (0x1000u64, 3u32, 256u64, 256u32, 1u16, mips, format, 0x100u32);
    c.made(ResourceId(VIEW_TEXTURES), key(9, 28), ViewAddress::LiveResource, 1 << 20);
    c.made(ResourceId(VIEW_TEXTURES + 1), key(1, 28), ViewAddress::LiveResource, 1 << 20);
    c.made(ResourceId(VIEW_TEXTURES + 2), key(1, 29), ViewAddress::ReleasedResource, 1 << 20);
    let other = (0x9000u64, 3u32, 64u64, 64u32, 1u16, 1u16, 28u32, 0x100u32);
    c.made(ResourceId(VIEW_TEXTURES + 3), other, ViewAddress::NeverResource, 1 << 20);
    assert_eq!(c.made, [2, 1, 1]);
    assert_eq!(c.shared_addresses, 1, "one address, three descriptions");
    assert_eq!(c.differs, [0, 0, 0, 0, 1, 1, 0], "mips once, then the format once");
    let line = c.line(Duration::from_secs(10));
    assert!(line.contains("asked for in the last 10 s 4 of 4"), "{line}");
}

/// A view copy released for another texture over its bytes: its address gets another
/// generation, it is no longer filled, and its host texture is kept while a list opened
/// before the release is not executed, then until the queue has passed that list; the
/// debug layer sees no use of a released resource.
#[test]
fn device_a_released_view_copy_waits_for_the_open_list_and_its_fence() {
    use crate::resources::TitleResourceDesc;
    let Some(device) = device() else { return };
    let host = D3d12Host::new(&device, false).expect("host");
    let q = host.create_queue(HostKind::Direct, crate::HostPriority::Normal).expect("queue");
    let memory = vec![3u8; 0x4_0000];
    let address = (memory.as_ptr() as u64).next_multiple_of(0x1_0000);
    let desc = |width: u64| TitleResourceDesc { dimension: 3, width, height: width as u32, depth_or_array_size: 1, mip_levels: 1, format: 28, sample_count: 1, flags: 0, layout: 0x100, address };
    let (old, _) = host.view_texture(desc(64), ViewAddress::NeverResource).expect("made");
    host.before_segment(q);
    // A list recorded (it could hold a table naming the old copy), not submitted yet.
    let rec = host.open(HostKind::Direct).expect("open");
    let (new, _) = host.view_texture(desc(32), ViewAddress::NeverResource).expect("made");
    assert_ne!(old, new);
    let never = |_: u64| false;
    let mut mapped = |s: &[(u64, u64)]| vec![false; s.len()];
    assert_eq!(host.view_generation(address), 0);
    assert_eq!(host.views_tick(&[], &never, &never, &mut mapped), vec![address]);
    assert_ne!(host.view_generation(address), 0);
    assert!(host.resource(old).is_none(), "no longer the host's");
    assert!(host.views_line().contains("waiting for lists 1 for fences 0"), "{}", host.views_line());
    let list = host.close(rec).expect("close");
    let v = host.execute(q, vec![list]).expect("execute");
    host.views_tick(&[], &never, &never, &mut mapped);
    assert!(host.views_line().contains("waiting for lists 0"), "{}", host.views_line());
    assert!(host.wait_cpu(&[(host.queue_fence(q), v)], Duration::from_secs(10)).unwrap());
    host.views_tick(&[], &never, &never, &mut mapped);
    assert!(host.views_line().contains("waiting for lists 0 for fences 0"), "{}", host.views_line());
    assert!(host.views_line().starts_with("view copies live 1"), "{}", host.views_line());
    host.before_segment(q);
    assert!(host.wait_cpu(&[(host.queue_fence(q), host.executed(q))], Duration::from_secs(10)).unwrap());
    assert!(host.debug_errors().is_empty(), "{:#?}", host.debug_errors());
    drop(memory);
}

/// Fills go through the upload ring again and again, its space freed as the queue passes
/// each fill (far more bytes than the ring holds in all), every copy right.
#[test]
fn device_fills_reuse_the_upload_ring() {
    use crate::resources::{TitleResourceDesc, TitleResources};
    let Some(device) = device() else { return };
    let host = D3d12Host::new(&device, false).expect("host");
    let q = host.create_queue(HostKind::Direct, crate::HostPriority::Normal).expect("queue");
    // 64 MiB of 4 MiB textures, filled 8 times over: 512 MiB through a 256 MiB ring.
    let mut keep = Vec::new();
    for id in 1..=16u32 {
        let memory = vec![id as u8; (4 << 20) + 0x1_0000];
        let skip = (memory.as_ptr() as usize).next_multiple_of(0x1_0000) - memory.as_ptr() as usize;
        let address = memory.as_ptr() as u64 + skip as u64;
        let desc = TitleResourceDesc { dimension: 3, width: 1024, height: 1024, depth_or_array_size: 1, mip_levels: 1, format: 28, sample_count: 1, flags: 0, layout: 0x100, address };
        host.created(ResourceId(id), &desc).expect("told");
        host.read_only_copy(ResourceId(id)).expect("made");
        keep.push(memory);
    }
    host.before_segment(q);
    for round in 0..8u8 {
        for m in &mut keep {
            m.fill(round.wrapping_mul(31));
        }
        // The worker finds the change within a pass; the fills follow at a submission.
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        let want = 16 * (u64::from(round) + 2);
        while host.fill_counters().fills < want && std::time::Instant::now() < deadline {
            host.before_segment(q);
            std::thread::sleep(Duration::from_millis(20));
        }
    }
    let c = host.fill_counters();
    assert!(c.fills >= 16 * 9, "{c:?}");
    assert!(c.ring_fills > c.own_buffers, "{c:?}");
    assert!(host.wait_cpu(&[(host.queue_fence(q), host.executed(q))], Duration::from_secs(10)).unwrap());
    assert!(host.debug_errors().is_empty(), "{:#?}", host.debug_errors());
}

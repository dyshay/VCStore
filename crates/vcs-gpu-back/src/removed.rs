//! A removed device, said once and with its cause.
//!
//! - **Before the device**: [`enable_dred`] asks the runtime to keep its removal data
//!   (automatic breadcrumbs with their context strings, and the allocations around a page
//!   fault). It must run before the device is made; [`crate::d3d12::create_device`] calls
//!   it.
//! - **The first failure**: every host call of this crate that fails reports its result
//!   to [`check`]. The first one that says the device was removed or reset writes one
//!   report: the operation that failed, `GetDeviceRemovedReason`, the breadcrumbs of every
//!   list the card did not finish (the operation it stopped at, with the ones around it),
//!   the page fault's address with the allocations that held or last held it, and the
//!   last errors of the debug layer when it runs. Later failures say nothing more: every
//!   host call fails from then on, and the first is the one that tells.
//! - **Notes of recorded works** ([`note`], given by `vcs-gpu-front`'s draw markers,
//!   `VCSTORE_DRAW_MARKERS`): the last lines recorded, by list name. The runtime keeps no
//!   context string for those markers, so the report prints each marker of an unfinished
//!   list with its note (the k-th marker of the list is its k-th note), and the work the
//!   list stopped in.

use std::collections::VecDeque;
use std::fmt::Write as _;
use std::sync::{Mutex, OnceLock, PoisonError};
use std::sync::atomic::{AtomicBool, Ordering};

// The D3D12 namespace is used by many names here.
#[allow(clippy::wildcard_imports)]
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::{DXGI_ERROR_DEVICE_REMOVED, DXGI_ERROR_DEVICE_RESET};
use windows::core::Interface;

/// Lists reported, at most (unfinished first).
const MAX_LISTS: usize = 12;
/// Operations shown before the one a list stopped at (with draw markers on, every other
/// one is a marker).
const BEFORE: u32 = 8;
/// And after it.
const AFTER: u32 = 4;
/// Allocations shown per kind (held, freed).
const MAX_ALLOCATIONS: usize = 12;
/// Debug-layer errors shown (the last ones).
const MAX_MESSAGES: usize = 16;

struct Watched(ID3D12Device);
// SAFETY: D3D12 devices are free-threaded.
unsafe impl Send for Watched {}
// SAFETY: as above.
unsafe impl Sync for Watched {}

/// Notes kept, at most (the oldest go first).
const MAX_NOTES: usize = 4096;

/// [`note`]'s lines: the list's name, the text.
static NOTES: Mutex<VecDeque<(String, String)>> = Mutex::new(VecDeque::new());

static DEVICE: OnceLock<Watched> = OnceLock::new();
static TOLD: AtomicBool = AtomicBool::new(false);
static DRED: AtomicBool = AtomicBool::new(false);

/// Whether `hr` says the device is gone.
#[must_use]
pub const fn lost(hr: i32) -> bool {
    hr == DXGI_ERROR_DEVICE_REMOVED.0 || hr == DXGI_ERROR_DEVICE_RESET.0
}

/// Asks the runtime to keep removal data for devices made from now on. Returns whether
/// it could.
pub fn enable_dred() -> bool {
    let mut s: Option<ID3D12DeviceRemovedExtendedDataSettings1> = None;
    // SAFETY: a settings interface of the runtime's, used before any device is made.
    let on = unsafe {
        if D3D12GetDebugInterface(&raw mut s).is_err() {
            return false;
        }
        let Some(s) = s else { return false };
        s.SetAutoBreadcrumbsEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
        s.SetPageFaultEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
        s.SetBreadcrumbContextEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
        true
    };
    DRED.store(on, Ordering::Relaxed);
    on
}

/// Keeps `text`, a recorded work's note, for the report of an unfinished list named
/// `list` (module documentation).
pub fn note(list: &str, text: &str) {
    let mut notes = NOTES.lock().unwrap_or_else(PoisonError::into_inner);
    if notes.len() >= MAX_NOTES {
        notes.pop_front();
    }
    notes.push_back((list.to_owned(), text.to_owned()));
}

/// The notes kept for list `list`, oldest first. The name the runtime gives back may
/// carry more after the one set (the debug layer adds ` (debug layer indirect)`): its
/// first word is matched.
fn notes_of(list: &str) -> Vec<String> {
    let list = list.split(' ').next().unwrap_or_default();
    let notes = NOTES.lock().unwrap_or_else(PoisonError::into_inner);
    notes.iter().filter(|(l, _)| l == list).map(|(_, t)| t.clone()).collect()
}

/// The device [`check`] reports on (the first one given is kept).
pub fn watch(device: &ID3D12Device) {
    let _ = DEVICE.set(Watched(device.clone()));
}

/// A host call `what` returned `hr`: if it says the device is gone and nothing was said
/// yet, the report is written (module documentation). Returns whether it was written now.
pub fn check(what: &str, hr: i32) -> bool {
    if !lost(hr) || TOLD.swap(true, Ordering::AcqRel) {
        return false;
    }
    let report = DEVICE.get().map_or_else(
        || format!("no device watched: nothing more is known (hr {hr:#010x})"),
        |d| report(&d.0),
    );
    tracing::error!(
        what,
        hr = format_args!("{:#010x}", hr as u32),
        dred = DRED.load(Ordering::Relaxed),
        "the device was removed; first host call that failed\n{report}"
    );
    true
}

/// The device's removal report: the reason, breadcrumbs, page fault and the debug
/// layer's last errors.
#[must_use]
pub fn report(device: &ID3D12Device) -> String {
    let mut out = String::new();
    // SAFETY: a device of ours; DRED's output lives as long as the device.
    unsafe {
        let reason = device.GetDeviceRemovedReason();
        let _ = writeln!(out, "reason: {}", reason.map_or_else(|e| format!("{:#010x} {}", e.code().0 as u32, e.message()), |()| "S_OK (not removed)".into()));
        match device.cast::<ID3D12DeviceRemovedExtendedData1>() {
            Ok(dred) => {
                breadcrumbs(&dred, &mut out);
                page_fault(&dred, &mut out);
            }
            Err(e) => {
                let _ = writeln!(out, "no removal data (DRED): {e}");
            }
        }
        messages(device, &mut out);
    }
    out
}

/// # Safety
/// `dred` is the removed device's.
unsafe fn breadcrumbs(dred: &ID3D12DeviceRemovedExtendedData1, out: &mut String) {
    // SAFETY: the caller's; the nodes live as long as the device.
    let Ok(o) = (unsafe { dred.GetAutoBreadcrumbsOutput1() }) else {
        let _ = writeln!(out, "breadcrumbs: none (not enabled before the device was made)");
        return;
    };
    let mut node = o.pHeadAutoBreadcrumbNode;
    let (mut lists, mut finished, mut shown) = (0usize, 0usize, 0usize);
    while !node.is_null() {
        // SAFETY: a node of the runtime's list.
        let n = unsafe { &*node };
        node = n.pNext;
        lists += 1;
        // SAFETY: the runtime's counter, alive with the device.
        let last = if n.pLastBreadcrumbValue.is_null() { 0 } else { unsafe { n.pLastBreadcrumbValue.read_volatile() } };
        if last >= n.BreadcrumbCount {
            finished += 1;
            continue;
        }
        if shown >= MAX_LISTS {
            continue;
        }
        shown += 1;
        // SAFETY: the node's names, null or terminated.
        let (queue, list) = unsafe { (name(n.pCommandQueueDebugNameW, n.pCommandQueueDebugNameA), name(n.pCommandListDebugNameW, n.pCommandListDebugNameA)) };
        let _ = writeln!(out, "unfinished list {list} on queue {queue}: {last} of {} operations done", n.BreadcrumbCount);
        // SAFETY: the history holds `BreadcrumbCount` operations, alive with the device.
        let history = unsafe { std::slice::from_raw_parts(n.pCommandHistory, n.BreadcrumbCount as usize) };
        // SAFETY: the node's contexts, `BreadcrumbContextsCount` of them.
        let contexts: Vec<String> = (0..n.BreadcrumbCount).map(|i| unsafe { context(n, i) }).collect();
        list_lines(out, history, last, &contexts, &notes_of(&list));
    }
    let _ = writeln!(out, "breadcrumbs: {lists} lists, {finished} finished, {shown} shown");
}

/// The operations of an unfinished list around `last`, the one it stopped at: each with
/// its breadcrumb context string (`contexts`, by operation), and each marker with the
/// note recorded for it. The draw markers (`vcs-gpu-front`'s `marker`) are the list's
/// only markers, one per work in recording order, so the k-th marker of the history is
/// the list's k-th note. Pure, for testing.
fn list_lines(out: &mut String, history: &[D3D12_AUTO_BREADCRUMB_OP], last: u32, contexts: &[String], notes: &[String]) {
    let is_marker = |o: &D3D12_AUTO_BREADCRUMB_OP| *o == D3D12_AUTO_BREADCRUMB_OP_SETMARKER;
    // The note of the marker at `at`.
    let note_at = |at: usize| notes.get(history[..at].iter().filter(|o| is_marker(o)).count());
    let count = history.len() as u32;
    let from = last.saturating_sub(BEFORE);
    let to = (last + AFTER + 1).min(count);
    for i in from..to {
        let op = history[i as usize];
        let stop = if i == last { "  <- stopped here" } else { "" };
        let ctx = contexts.get(i as usize).map_or("", String::as_str);
        let note = if is_marker(&op) {
            note_at(i as usize).map_or_else(String::new, |t| format!(": {t}"))
        } else {
            String::new()
        };
        let _ = writeln!(out, "  [{i}] {}{ctx}{note}{stop}", op_name(op));
    }
    // The work the list stopped in: the last marker at or before the stop.
    let end = (last as usize + 1).min(history.len());
    if let Some(t) = history[..end].iter().rposition(is_marker).and_then(note_at) {
        let _ = writeln!(out, "  stopped in the work: {t}");
    }
}

/// # Safety
/// `n` is a node of the runtime's.
unsafe fn context(n: &D3D12_AUTO_BREADCRUMB_NODE1, i: u32) -> String {
    if n.pBreadcrumbContexts.is_null() {
        return String::new();
    }
    for k in 0..n.BreadcrumbContextsCount as usize {
        // SAFETY: the caller's.
        let c = unsafe { &*n.pBreadcrumbContexts.add(k) };
        if c.BreadcrumbIndex == i && !c.pContextString.is_null() {
            // SAFETY: a terminated string of the runtime's.
            return format!(" \"{}\"", unsafe { c.pContextString.to_string() }.unwrap_or_default());
        }
    }
    String::new()
}

/// # Safety
/// `dred` is the removed device's.
unsafe fn page_fault(dred: &ID3D12DeviceRemovedExtendedData1, out: &mut String) {
    // SAFETY: the caller's.
    let Ok(p) = (unsafe { dred.GetPageFaultAllocationOutput1() }) else {
        let _ = writeln!(out, "page fault: none reported");
        return;
    };
    if p.PageFaultVA == 0 && p.pHeadExistingAllocationNode.is_null() && p.pHeadRecentFreedAllocationNode.is_null() {
        let _ = writeln!(out, "page fault: none");
        return;
    }
    let _ = writeln!(out, "page fault at GPU address {:#x}", p.PageFaultVA);
    for (what, head) in [("held by", p.pHeadExistingAllocationNode), ("freed recently", p.pHeadRecentFreedAllocationNode)] {
        let mut node = head;
        let mut k = 0;
        while !node.is_null() && k < MAX_ALLOCATIONS {
            // SAFETY: a node of the runtime's list.
            let n = unsafe { &*node };
            node = n.pNext;
            k += 1;
            // SAFETY: the node's names, null or terminated.
            let label = unsafe { name(n.ObjectNameW, n.ObjectNameA) };
            let _ = writeln!(out, "  {what}: {label} ({})", allocation_name(n.AllocationType));
        }
    }
}

/// The debug layer's last errors, when it runs.
///
/// # Safety
/// `device` is ours.
unsafe fn messages(device: &ID3D12Device, out: &mut String) {
    let Ok(q) = device.cast::<ID3D12InfoQueue>() else { return };
    let mut errors = Vec::new();
    // SAFETY: the message queue of our device; each message is read into a buffer of the
    // size the first call gives.
    unsafe {
        for i in 0..q.GetNumStoredMessages() {
            let mut len = 0usize;
            if q.GetMessage(i, None, &raw mut len).is_err() || len == 0 {
                continue;
            }
            let mut buf = vec![0u64; len.div_ceil(8)];
            let msg = buf.as_mut_ptr().cast::<D3D12_MESSAGE>();
            if q.GetMessage(i, Some(msg), &raw mut len).is_err() {
                continue;
            }
            let m = &*msg;
            if m.Severity == D3D12_MESSAGE_SEVERITY_ERROR || m.Severity == D3D12_MESSAGE_SEVERITY_CORRUPTION {
                errors.push(windows::core::PCSTR(m.pDescription).to_string().unwrap_or_default());
            }
        }
    }
    let skip = errors.len().saturating_sub(MAX_MESSAGES);
    let _ = writeln!(out, "debug layer: {} errors stored, the last {} follow", errors.len(), errors.len() - skip);
    for e in &errors[skip..] {
        let _ = writeln!(out, "  {e}");
    }
}

/// # Safety
/// Each pointer is null or a terminated string.
unsafe fn name(w: windows::core::PCWSTR, a: *const u8) -> String {
    if !w.is_null() {
        // SAFETY: the caller's.
        return unsafe { w.to_string() }.unwrap_or_default();
    }
    if !a.is_null() {
        // SAFETY: the caller's.
        return unsafe { windows::core::PCSTR(a).to_string() }.unwrap_or_default();
    }
    "(unnamed)".into()
}

/// A breadcrumb operation's name.
#[must_use]
pub fn op_name(op: D3D12_AUTO_BREADCRUMB_OP) -> String {
    const NAMES: [&str; 49] = [
        "SetMarker",
        "BeginEvent",
        "EndEvent",
        "DrawInstanced",
        "DrawIndexedInstanced",
        "ExecuteIndirect",
        "Dispatch",
        "CopyBufferRegion",
        "CopyTextureRegion",
        "CopyResource",
        "CopyTiles",
        "ResolveSubresource",
        "ClearRenderTargetView",
        "ClearUnorderedAccessView",
        "ClearDepthStencilView",
        "ResourceBarrier",
        "ExecuteBundle",
        "Present",
        "ResolveQueryData",
        "BeginSubmission",
        "EndSubmission",
        "DecodeFrame",
        "ProcessFrames",
        "AtomicCopyBufferUint",
        "AtomicCopyBufferUint64",
        "ResolveSubresourceRegion",
        "WriteBufferImmediate",
        "DecodeFrame1",
        "SetProtectedResourceSession",
        "DecodeFrame2",
        "ProcessFrames1",
        "BuildRaytracingAccelerationStructure",
        "EmitRaytracingAccelerationStructurePostbuildInfo",
        "CopyRaytracingAccelerationStructure",
        "DispatchRays",
        "InitializeMetaCommand",
        "ExecuteMetaCommand",
        "EstimateMotion",
        "ResolveMotionVectorHeap",
        "SetPipelineState1",
        "InitializeExtensionCommand",
        "ExecuteExtensionCommand",
        "DispatchMesh",
        "EncodeFrame",
        "ResolveEncoderOutputMetadata",
        "Barrier",
        "BeginCommandList",
        "DispatchGraph",
        "SetProgram",
    ];
    usize::try_from(op.0).ok().and_then(|i| NAMES.get(i)).map_or_else(|| format!("op {}", op.0), |s| (*s).to_string())
}

/// An allocation kind's name.
#[must_use]
pub fn allocation_name(t: D3D12_DRED_ALLOCATION_TYPE) -> String {
    let s = match t {
        D3D12_DRED_ALLOCATION_TYPE_COMMAND_QUEUE => "command queue",
        D3D12_DRED_ALLOCATION_TYPE_COMMAND_ALLOCATOR => "command allocator",
        D3D12_DRED_ALLOCATION_TYPE_PIPELINE_STATE => "pipeline state",
        D3D12_DRED_ALLOCATION_TYPE_COMMAND_LIST => "command list",
        D3D12_DRED_ALLOCATION_TYPE_FENCE => "fence",
        D3D12_DRED_ALLOCATION_TYPE_DESCRIPTOR_HEAP => "descriptor heap",
        D3D12_DRED_ALLOCATION_TYPE_HEAP => "heap",
        D3D12_DRED_ALLOCATION_TYPE_QUERY_HEAP => "query heap",
        D3D12_DRED_ALLOCATION_TYPE_COMMAND_SIGNATURE => "command signature",
        D3D12_DRED_ALLOCATION_TYPE_PIPELINE_LIBRARY => "pipeline library",
        D3D12_DRED_ALLOCATION_TYPE_RESOURCE => "resource",
        D3D12_DRED_ALLOCATION_TYPE_STATE_OBJECT => "state object",
        _ => return format!("kind {}", t.0),
    };
    s.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_lost_device_is_reported() {
        assert!(lost(DXGI_ERROR_DEVICE_REMOVED.0));
        assert!(lost(DXGI_ERROR_DEVICE_RESET.0));
        assert!(!lost(windows::Win32::Foundation::E_OUTOFMEMORY.0));
        assert!(!lost(0));
    }

    #[test]
    fn notes_are_kept_by_list_in_order_and_bounded() {
        note("s1.0.0", "first");
        note("s2.0.0", "other");
        note("s1.0.0", "second");
        assert_eq!(notes_of("s1.0.0"), ["first", "second"]);
        // The name as the debug layer gives it back.
        assert_eq!(notes_of("s1.0.0 (debug layer indirect)"), ["first", "second"]);
        assert!(notes_of("s9.0.0").is_empty());
        for k in 0..MAX_NOTES {
            note("s3.0.0", &k.to_string());
        }
        // The oldest went first.
        assert!(notes_of("s1.0.0").is_empty());
        let all = notes_of("s3.0.0");
        assert_eq!(all.len(), MAX_NOTES);
        assert_eq!(all.last().map(String::as_str), Some(&*(MAX_NOTES - 1).to_string()));
    }

    /// The report of a list stopped at a draw prints each marker's note and names the
    /// work it stopped in, with no context strings from the runtime.
    #[test]
    fn the_report_prints_each_markers_note_and_the_work_stopped_in() {
        use D3D12_AUTO_BREADCRUMB_OP_BEGIN_COMMAND_LIST as BEGIN;
        use D3D12_AUTO_BREADCRUMB_OP_CLEARRENDERTARGETVIEW as CLEAR;
        use D3D12_AUTO_BREADCRUMB_OP_DISPATCH as DISPATCH;
        use D3D12_AUTO_BREADCRUMB_OP_DRAWINDEXEDINSTANCED as INDEXED;
        use D3D12_AUTO_BREADCRUMB_OP_DRAWINSTANCED as DRAW;
        use D3D12_AUTO_BREADCRUMB_OP_SETMARKER as MARK;
        let history = [BEGIN, MARK, DISPATCH, CLEAR, MARK, DRAW, MARK, DRAW, MARK, INDEXED, MARK, INDEXED, MARK, INDEXED];
        let notes: Vec<String> = ["dispatch p1", "draw p2", "draw p3", "indexed p4", "indexed p5 table ring", "indexed p6"]
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        let mut out = String::new();
        list_lines(&mut out, &history, 11, &[], &notes);
        assert!(out.contains("  [4] SetMarker: draw p2\n"), "{out}");
        assert!(out.contains("  [10] SetMarker: indexed p5 table ring\n"), "{out}");
        assert!(out.contains("  [11] DrawIndexedInstanced  <- stopped here\n"), "{out}");
        assert!(out.contains("  [12] SetMarker: indexed p6\n"), "{out}");
        assert!(out.contains("  stopped in the work: indexed p5 table ring\n"), "{out}");
        // Context strings, when the runtime keeps them, still show; no notes, no work.
        let contexts: Vec<String> = (0..history.len()).map(|i| if i == 10 { " \"ctx\"".into() } else { String::new() }).collect();
        let mut out = String::new();
        list_lines(&mut out, &history, 11, &contexts, &[]);
        assert!(out.contains("  [10] SetMarker \"ctx\"\n"), "{out}");
        assert!(!out.contains("stopped in the work"), "{out}");
    }

    #[test]
    fn operations_and_allocations_have_names() {
        assert_eq!(op_name(D3D12_AUTO_BREADCRUMB_OP_COPYBUFFERREGION), "CopyBufferRegion");
        assert_eq!(op_name(D3D12_AUTO_BREADCRUMB_OP_BARRIER), "Barrier");
        assert_eq!(op_name(D3D12_AUTO_BREADCRUMB_OP_SETPROGRAM), "SetProgram");
        assert_eq!(op_name(D3D12_AUTO_BREADCRUMB_OP(99)), "op 99");
        assert_eq!(allocation_name(D3D12_DRED_ALLOCATION_TYPE_RESOURCE), "resource");
        assert_eq!(allocation_name(D3D12_DRED_ALLOCATION_TYPE(7)), "kind 7");
    }
}

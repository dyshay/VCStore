//! The directory of title memory by address: how translated shaders find the card's copy
//! of a title address they read or write through a raw pointer (`vcs_shader`'s
//! `emit::SLOT_MEMORY`; the structure builder of ray tracing and the programs that walk
//! its structures).
//!
//! **What the shaders read.**
//! - A root read-only view of [`MEMORY_PAGES`] entries, one per 64 KiB page of title
//!   addresses, two dwords each: the number of the copy that holds the page (0: none),
//!   and the page's first byte in that copy.
//! - A user-data dword: the view-heap slot `base`. Copy `n` is the raw read-write view at
//!   slot `base + n`; slot `base` is a null view (reads zeros, drops writes).
//! - A root read-write view of [`MEMORY_FAULTS`] dwords where they note the pages they
//!   found no copy of.
//!
//! **What the copies are.** Title memory lies on the card in one reserved buffer over the
//! title's window, and in view buffers over its parts ([`crate::card`], "Views and
//! copies"); a view must end within 4 GiB of its resource's start. So copy 1 is the
//! window buffer's first [`VIEW_BYTES`] and holds the pages of the window's first
//! `VIEW_BYTES - VIEW_STEP`; copy `k` (`k` from 2) is view buffer `k` and holds the pages
//! of the window's `k`-th GiB. A page's accesses run at most 64 KiB past its first byte,
//! which stays inside its copy.
//!
//! **Kept current.** The entries change when a copy appears: copy 1 when the directory
//! is made, copy `k` when the card first makes view buffer `k` (as tiles there are first
//! shown). The card bumps its count of view buffers; at each submission's mapping
//! ([`crate::card::CardShared`]'s `map_on`), if the count moved, the entries of the new
//! copies (and only those: at most 256 KiB) are uploaded on the card's queue, which the
//! submission's queue waits for, as for tile mappings. A copy is never taken back (view
//! buffers live as long as the card): a work recorded before an upload reads zeros where a
//! new copy is, never a wrong copy. Pages whose tiles are not mapped read zeros through
//! their copy, as reserved buffers do.
//!
//! **Not yet:** the fault notes are bound for the shaders to write but not read back.

use std::collections::BTreeSet;
use std::ops::Range;

pub use vcs_res::{MEMORY_FAULTS, MEMORY_PAGES, MEMORY_READ_ONLY};
use vcs_mem::Span;
// The D3D12 namespace is used by many names here.
#[allow(clippy::wildcard_imports)]
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_TYPELESS;

use crate::card::{TILE, VIEW_BYTES, VIEW_STEP};
use crate::d3d12::buffer;

/// The pages translated shaders noted as reached by address with no copy, from the fault
/// notes' bytes (`notes`: [`MEMORY_FAULTS`] dwords; a shader stores page `p` at dword
/// `p % (MEMORY_FAULTS - 1) + 1`, dword 0 being a sink): sorted. A dword that is not at
/// its page's place is not a note. Two pages that share a place leave the last stored.
#[must_use]
pub fn noted_pages(notes: &[u8]) -> Vec<u32> {
    let mut pages: Vec<u32> = notes
        .as_chunks::<4>()
        .0
        .iter()
        .enumerate()
        .skip(1)
        .filter_map(|(place, w)| {
            let page = u32::from_le_bytes(*w);
            (page != 0 && page < MEMORY_PAGES && (page % (MEMORY_FAULTS - 1) + 1) as usize == place).then_some(page)
        })
        .collect();
    pages.sort_unstable();
    pages
}

/// Bytes of a directory entry.
pub const ENTRY_BYTES: u64 = 8;

/// The entries a copy newly gives: from page `first_page`, one per page.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Patch {
    /// The copy whose entries these are, new with them (0: entries of copies already
    /// given out, rewritten).
    pub copy: u32,
    pub first_page: u32,
    pub entries: Vec<[u32; 2]>,
}

/// The directory's contents on the CPU: which copies are given out, and the entries they
/// make (module documentation).
#[derive(Clone, Debug)]
pub struct Directory {
    window: Span,
    present: BTreeSet<u32>,
    version: u64,
}

impl Directory {
    /// An empty directory over the title's window (copy 1 comes with the first
    /// [`Directory::update`]).
    #[must_use]
    pub fn new(window: Span) -> Self {
        Self { window, present: BTreeSet::new(), version: 0 }
    }

    /// The view-heap slots the copies of `window` take, the null view included.
    #[must_use]
    pub fn slots(window: Span) -> u32 {
        let last = window.len().saturating_sub(1) / VIEW_STEP;
        (last.max(1) + 1) as u32
    }

    /// The copy that holds window offset `off`, and its view buffer (`None`: the window
    /// buffer), and where the copy's byte 0 lies in the window.
    #[must_use]
    pub const fn copy_of(off: u64) -> (u32, Option<u64>, u64) {
        if off < VIEW_BYTES - VIEW_STEP {
            (1, None, 0)
        } else {
            let k = off / VIEW_STEP;
            (k as u32, Some(k), k * VIEW_STEP)
        }
    }

    /// The title addresses whose entries name copy `copy` (empty for none).
    #[must_use]
    pub fn covers(&self, copy: u32) -> Span {
        let w = self.window;
        let (lo, hi) = match copy {
            0 => (0, 0),
            1 => (0, VIEW_BYTES - VIEW_STEP),
            k => (u64::from(k) * VIEW_STEP, (u64::from(k) + 1) * VIEW_STEP),
        };
        let start = (w.start + lo).min(w.end);
        let end = (w.start + hi).min(w.end);
        Span::new(start, end.max(start))
    }

    /// The pages (directory entries) of `span`, without the directory's last entry,
    /// which shaders clamp every address past the directory to and so is never filled.
    fn pages(span: Span) -> Range<u32> {
        let cap = u64::from(MEMORY_PAGES - 1);
        let lo = (span.start / TILE).min(cap);
        let hi = span.end.div_ceil(TILE).min(cap);
        lo as u32..hi.max(lo) as u32
    }

    /// Takes the view buffers the card has made (by index) and gives the entries of the
    /// copies that are new: copy 1 on the first call, copy `k` once view buffer `k` is
    /// made. Nothing when nothing is new (the version stays).
    pub fn update(&mut self, view_buffers: impl IntoIterator<Item = u64>) -> Vec<Patch> {
        let last = Self::slots(self.window) - 1;
        let mut new: BTreeSet<u32> = view_buffers
            .into_iter()
            .filter(|&k| k >= 2 && k <= u64::from(last))
            .map(|k| k as u32)
            .collect();
        new.insert(1);
        new.retain(|c| !self.present.contains(c));
        let mut out = Vec::new();
        for copy in new {
            let span = self.covers(copy);
            let pages = Self::pages(span);
            if pages.is_empty() {
                continue;
            }
            let (_, _, first) = Self::copy_of(span.start - self.window.start);
            let base = self.window.start + first;
            let entries = pages.clone().map(|p| [copy, (u64::from(p) * TILE - base) as u32]).collect();
            out.push(Patch { copy, first_page: pages.start, entries });
            self.present.insert(copy);
        }
        if !out.is_empty() {
            self.version += 1;
        }
        out
    }

    /// How many times the entries changed.
    #[must_use]
    pub const fn version(&self) -> u64 {
        self.version
    }

    /// The copies given out.
    #[must_use]
    pub const fn copies(&self) -> &BTreeSet<u32> {
        &self.present
    }

    /// The entry of title address `addr` as the directory holds it now.
    #[must_use]
    pub fn entry(&self, addr: u64) -> [u32; 2] {
        let page = (addr / TILE).min(u64::from(MEMORY_PAGES - 1));
        if page == u64::from(MEMORY_PAGES - 1) || !(self.window.start..self.window.end).contains(&(page * TILE)) {
            return [0, 0];
        }
        let off = page * TILE - self.window.start;
        let (copy, _, base) = Self::copy_of(off);
        if self.present.contains(&copy) { [copy, (off - base) as u32] } else { [0, 0] }
    }
}

/// Where the shaders find the directory: its host address (a root read-only view), the
/// fault notes' (a root read-write view), and the view-heap slot of the null view before
/// the copies' views (the user-data dword).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DirectoryBinding {
    pub directory: u64,
    pub faults: u64,
    pub base: u32,
}

/// The directory on the card: its buffer, the fault notes, the copies' views in the
/// host's view heap, and the uploads of its entries (module documentation).
pub(crate) struct D3d12Directory {
    device: ID3D12Device,
    cpu: Directory,
    buffer: ID3D12Resource,
    faults: ID3D12Resource,
    /// The heap's first slot's CPU handle, and its slot size.
    heap_cpu: usize,
    step: usize,
    base: u32,
    /// Its uploads (lists and upload buffers in turn).
    up: crate::tables::Uploader,
}

impl D3d12Directory {
    /// The directory of `window` with its copies' views in slots `own` of `heap` (a
    /// shader-visible view heap).
    pub(crate) fn new(device: &ID3D12Device, window: Span, heap: &ID3D12DescriptorHeap, own: Range<u32>) -> Result<Self, String> {
        let need = Directory::slots(window);
        if own.len() < need as usize {
            return Err(format!("{} own view slots, {need} needed", own.len()));
        }
        let dir = buffer(device, u64::from(MEMORY_PAGES) * ENTRY_BYTES, D3D12_HEAP_TYPE_DEFAULT)
            .map_err(|e| format!("the directory: {e}"))?;
        let faults = buffer(device, u64::from(MEMORY_FAULTS) * 4, D3D12_HEAP_TYPE_DEFAULT)
            .map_err(|e| format!("the fault notes: {e}"))?;
        // SAFETY: queries of a heap and a device of ours.
        let (heap_cpu, step) = unsafe {
            (heap.GetCPUDescriptorHandleForHeapStart().ptr, device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize)
        };
        let up = crate::tables::Uploader::new(device)?;
        let d = Self {
            device: device.clone(),
            cpu: Directory::new(window),
            buffer: dir,
            faults,
            heap_cpu,
            step,
            base: own.start,
            up,
        };
        // Every slot a null raw view until its copy appears: no entry names one before
        // then, but a slot left unwritten is no view of any kind (a table over them, or an
        // index gone astray, would find garbage).
        for copy in 0..need {
            d.view(copy, None, 0);
        }
        Ok(d)
    }

    /// Where the shaders find it.
    pub(crate) fn binding(&self) -> DirectoryBinding {
        // SAFETY: queries of buffers of ours.
        unsafe {
            DirectoryBinding {
                directory: self.buffer.GetGPUVirtualAddress(),
                faults: self.faults.GetGPUVirtualAddress(),
                base: self.base,
            }
        }
    }

    /// The fault notes.
    pub(crate) const fn faults(&self) -> &ID3D12Resource {
        &self.faults
    }

    /// The directory's entries as they are on the CPU.
    pub(crate) const fn contents(&self) -> &Directory {
        &self.cpu
    }

    /// Writes the raw read-write view of copy `copy`: the first `bytes` of `resource`
    /// (`None`: the null view).
    fn view(&self, copy: u32, resource: Option<&ID3D12Resource>, bytes: u64) {
        let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV { FirstElement: 0, NumElements: (bytes / 4) as u32, Flags: D3D12_BUFFER_UAV_FLAG_RAW, ..Default::default() },
            },
        };
        let at = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: self.heap_cpu + (self.base + copy) as usize * self.step };
        // SAFETY: a view into an own slot of the heap, which no work reads before the
        // directory names it; the resource is ours.
        unsafe { self.device.CreateUnorderedAccessView(resource, None::<&ID3D12Resource>, Some(&raw const desc), at) };
    }

    /// Brings the directory up to the view buffers `views` (index, buffer, bytes) over the
    /// window buffer `window` of `window_bytes`: the new copies' views are written and
    /// their entries copied on `queue`, which signals `fence` with `next` right after.
    /// Whether anything was sent.
    pub(crate) fn sync(
        &mut self,
        window: (&ID3D12Resource, u64),
        views: &[(u64, ID3D12Resource, u64)],
        queue: &ID3D12CommandQueue,
        fence: &ID3D12Fence,
        next: u64,
    ) -> bool {
        let patches = self.cpu.update(views.iter().map(|v| v.0));
        if patches.is_empty() {
            return false;
        }
        for p in &patches {
            if p.copy == 1 {
                self.view(1, Some(window.0), VIEW_BYTES.min(window.1));
            } else if p.copy >= 2
                && let Some((_, b, bytes)) = views.iter().find(|v| v.0 == u64::from(p.copy))
            {
                self.view(p.copy, Some(b), *bytes);
            }
        }
        match self.send(&patches, queue, fence, next) {
            Ok(()) => true,
            Err(e) => {
                tracing::error!(%e, "the directory of title memory by address was not brought up to date");
                false
            }
        }
    }

    /// Uploads `patches` and copies them into the directory on `queue`, whose next signal
    /// of `fence` is `next`.
    fn send(&mut self, patches: &[Patch], queue: &ID3D12CommandQueue, fence: &ID3D12Fence, next: u64) -> Result<(), String> {
        // Through lists and upload buffers used in turn: two uploads before one signal
        // (new copies and pages closed to stores at one mapping) never share a list, and
        // none waits for a value not signalled yet.
        let pieces: Vec<(u64, &[u8])> = patches
            .iter()
            .map(|p| {
                // SAFETY: plain integers viewed as bytes.
                let bytes = unsafe { std::slice::from_raw_parts(p.entries.as_ptr().cast::<u8>(), p.entries.len() * ENTRY_BYTES as usize) };
                (u64::from(p.first_page) * ENTRY_BYTES, bytes)
            })
            .collect();
        self.up.send(&self.buffer, &pieces, queue, fence, next)
    }
}

#[cfg(test)]
mod tests;

//! CPU-side "title memory" for the probe: a pagefile-backed section mapped
//! with `MapViewOfFile3` (how a layer holds the title's memory), or a plain
//! `VirtualAlloc` block; and the process's working set.

use windows::Win32::Foundation::{CloseHandle, HANDLE, INVALID_HANDLE_VALUE};
use windows::Win32::System::Memory::{
    CreateFileMappingW, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, MEMORY_MAPPED_VIEW_ADDRESS,
    MapViewOfFile3, PAGE_READWRITE, SEC_COMMIT, UnmapViewOfFile, VIRTUAL_ALLOCATION_TYPE,
    VirtualAlloc, VirtualFree,
};
use windows::Win32::System::ProcessStatus::{GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
use windows::Win32::System::Threading::GetCurrentProcess;
use windows::core::PCWSTR;

/// A pagefile-backed section (`SEC_COMMIT`) and one read-write view of it.
pub struct Section {
    pub handle: HANDLE,
    view: MEMORY_MAPPED_VIEW_ADDRESS,
    pub size: usize,
}

impl Section {
    pub fn new(size: usize) -> windows::core::Result<Self> {
        let size64 = size as u64;
        // SAFETY: an anonymous section of `size` bytes; no name, no attributes.
        let handle = unsafe {
            CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                None,
                PAGE_READWRITE | SEC_COMMIT,
                (size64 >> 32) as u32,
                size64 as u32,
                PCWSTR::null(),
            )?
        };
        // SAFETY: the whole section, mapped into this process at an address the
        // system picks.
        let view = unsafe {
            MapViewOfFile3(handle, None, None, 0, size, VIRTUAL_ALLOCATION_TYPE(0), PAGE_READWRITE.0, None)
        };
        if view.Value.is_null() {
            let e = windows::core::Error::from_thread();
            // SAFETY: the handle we just created.
            unsafe { CloseHandle(handle).ok() };
            return Err(e);
        }
        Ok(Self { handle, view, size })
    }

    #[must_use]
    pub fn ptr(&self) -> *mut u8 {
        self.view.Value.cast()
    }
}

impl Drop for Section {
    fn drop(&mut self) {
        // SAFETY: the view and handle this value owns; the card no longer uses
        // them (the probe waits for its fence before dropping a target).
        unsafe {
            UnmapViewOfFile(self.view).ok();
            CloseHandle(self.handle).ok();
        }
    }
}

/// A committed `VirtualAlloc` block.
pub struct Block {
    ptr: *mut u8,
    pub size: usize,
}

impl Block {
    pub fn new(size: usize) -> windows::core::Result<Self> {
        // SAFETY: a fresh read-write allocation of `size` bytes.
        let ptr = unsafe { VirtualAlloc(None, size, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) };
        if ptr.is_null() {
            return Err(windows::core::Error::from_thread());
        }
        Ok(Self { ptr: ptr.cast(), size })
    }

    #[must_use]
    pub fn ptr(&self) -> *mut u8 {
        self.ptr
    }
}

impl Drop for Block {
    fn drop(&mut self) {
        // SAFETY: the allocation this value owns, released whole.
        unsafe { VirtualFree(self.ptr.cast(), 0, MEM_RELEASE).ok() };
    }
}

/// The process's working set and pagefile-backed commit, in bytes.
#[must_use]
pub fn working_set() -> (u64, u64) {
    let mut c = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process; the structure's size is given.
    match unsafe { GetProcessMemoryInfo(GetCurrentProcess(), &raw mut c, c.cb) } {
        Ok(()) => (c.WorkingSetSize as u64, c.PagefileUsage as u64),
        Err(_) => (0, 0),
    }
}

/// Writes a recognisable pattern over all of `len` bytes at `ptr`, touching
/// every page (the title's memory is in use before a layer opens it).
///
/// # Safety
/// `ptr` must be valid for writes of `len` bytes.
pub unsafe fn fill(ptr: *mut u8, len: usize) {
    let words = len / 4;
    for i in 0..words {
        let bytes = ((i % 1024) as f32 * 0.25).to_le_bytes();
        // SAFETY: inside the `len` bytes the caller vouches for.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr.add(i * 4), 4) };
    }
}

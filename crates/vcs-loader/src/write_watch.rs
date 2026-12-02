// VCStore: a hardware write watchpoint on the place a spin-wait reads, to name its writer.
// Copyright (C) 2026 the VCStore contributors
//
// This program is free software: you can redistribute it and/or modify it under the terms of
// the GNU General Public License as published by the Free Software Foundation, either version 3
// of the License, or (at your option) any later version.
//
// This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY;
// without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See
// the GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License along with this program.
// If not, see <https://www.gnu.org/licenses/>.

//! `VCSTORE_WATCH_WAITED=1` (off by default, a diagnostic): the first `MONITORX` the handler
//! emulates names the place a thread is about to wait on. A hardware watchpoint goes on that
//! quadword in every thread of the process (debug register 0, eight bytes, writes only), and
//! each write a CPU thread makes there is logged (`waited-on place written`): the writing
//! thread (id and name), the code right after the store (module+offset), and the value now.
//! After [`MAX_HITS`] writes the watchpoint is taken off everywhere.
//!
//! A helper thread puts it on every thread there is, then again every second on threads
//! that lack it (threads started later, or one whose debug registers were reset), suspending
//! each for the change. A write the CPU does not make (a device's, through a mapping) is not
//! seen: the place then changes with no write logged, which is an answer too.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::time::Duration;

use windows_sys::Win32::Foundation::{CloseHandle, EXCEPTION_SINGLE_STEP, INVALID_HANDLE_VALUE};
use windows_sys::Win32::System::Diagnostics::Debug::{
    CONTEXT, CONTEXT_DEBUG_REGISTERS_AMD64, EXCEPTION_POINTERS, GetThreadContext, SetThreadContext,
};
use windows_sys::Win32::System::Diagnostics::ToolHelp::{
    CreateToolhelp32Snapshot, TH32CS_SNAPTHREAD, THREADENTRY32, Thread32First, Thread32Next,
};
use windows_sys::Win32::System::Threading::{
    GetCurrentProcessId, GetCurrentThreadId, OpenThread, ResumeThread, SuspendThread,
    THREAD_GET_CONTEXT, THREAD_QUERY_LIMITED_INFORMATION, THREAD_SET_CONTEXT,
    THREAD_SUSPEND_RESUME,
};

/// Writes logged before the watchpoint comes off.
pub(crate) const MAX_HITS: u32 = 32;

/// The quadword watched (0: none yet).
static WATCHED: AtomicU64 = AtomicU64::new(0);
static HITS: AtomicU32 = AtomicU32::new(0);

/// Whether `VCSTORE_WATCH_WAITED` is on (set and not `0`).
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VCSTORE_WATCH_WAITED").is_some_and(|v| v != "0"))
}

/// DR7 for a write watchpoint on eight bytes in debug register 0: L0 (bit 0), R/W0 = 01
/// (writes, bits 17:16), LEN0 = 10 (eight bytes, bits 19:18).
pub(crate) const DR7_WRITE8: u64 = 1 | 0b01 << 16 | 0b10 << 18;

/// The bits of DR7 that belong to debug register 0.
const DR7_SLOT0: u64 = 0b11 | 0b1111 << 16;

/// Sets (or, with `on` false, clears) the watchpoint in `context`, a thread's state.
pub(crate) fn set_in(context: &mut CONTEXT, addr: u64, on: bool) {
    context.ContextFlags |= CONTEXT_DEBUG_REGISTERS_AMD64;
    if on {
        context.Dr0 = addr;
        context.Dr7 = context.Dr7 & !DR7_SLOT0 | DR7_WRITE8;
    } else {
        context.Dr7 &= !DR7_SLOT0;
    }
}

/// Called by `MONITORX`'s emulation, with the faulting thread's state: the first call puts
/// the watchpoint on `addr`'s quadword (in this thread through `context`, in the others from
/// a helper thread).
pub(crate) fn on_monitor(addr: u64, context: &mut CONTEXT) {
    if !enabled() {
        return;
    }
    let place = addr & !7;
    if WATCHED
        .compare_exchange(0, place, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        return;
    }
    set_in(context, place, true);
    // SAFETY: a plain query.
    let me = unsafe { GetCurrentThreadId() };
    tracing::info!(
        "watching writes to the waited-on place {place:#x} (first MONITORX, thread {me})"
    );
    let _ = std::thread::Builder::new()
        .name("vcs-write-watch".into())
        .spawn(move || keep_on(place));
}

/// The helper: puts the watchpoint on every other thread, again each second, until
/// [`MAX_HITS`] writes; then takes it off everywhere.
///
/// The faulting thread is treated like the others: its state in the handler already holds
/// the watchpoint, so the values set from here agree with what it resumes with.
fn keep_on(place: u64) {
    // SAFETY: plain queries.
    let me = unsafe { GetCurrentThreadId() };
    loop {
        let done = HITS.load(Ordering::Acquire) >= MAX_HITS;
        for id in threads() {
            if id == me {
                continue;
            }
            set_on_thread(id, place, !done);
        }
        if done {
            tracing::info!("watchpoint on {place:#x} taken off after {MAX_HITS} writes");
            return;
        }
        std::thread::sleep(Duration::from_secs(1));
    }
}

/// Ids of this process's threads.
fn threads() -> Vec<u32> {
    let mut ids = Vec::new();
    // SAFETY: a snapshot of every thread, walked with a sized entry, closed after.
    unsafe {
        let process = GetCurrentProcessId();
        let snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
        if snapshot == INVALID_HANDLE_VALUE {
            return ids;
        }
        let mut entry = THREADENTRY32 {
            dwSize: size_of::<THREADENTRY32>() as u32,
            ..std::mem::zeroed()
        };
        let mut more = Thread32First(snapshot, &mut entry) != 0;
        while more {
            if entry.th32OwnerProcessID == process {
                ids.push(entry.th32ThreadID);
            }
            more = Thread32Next(snapshot, &mut entry) != 0;
        }
        CloseHandle(snapshot);
    }
    ids
}

/// A thread's state with room for the debug registers (CONTEXT must be 16-byte aligned).
#[repr(C, align(16))]
struct Aligned(CONTEXT);

/// Puts the watchpoint on (or takes it off) thread `id`, if it differs. Nothing is allocated
/// while the thread is suspended (it may hold the heap's lock).
fn set_on_thread(id: u32, place: u64, on: bool) {
    // SAFETY: a thread of this process, suspended while its debug registers change, resumed.
    unsafe {
        let thread = OpenThread(
            THREAD_SUSPEND_RESUME
                | THREAD_GET_CONTEXT
                | THREAD_SET_CONTEXT
                | THREAD_QUERY_LIMITED_INFORMATION,
            0,
            id,
        );
        if thread.is_null() {
            return;
        }
        if SuspendThread(thread) != u32::MAX {
            let mut c = Aligned(std::mem::zeroed());
            c.0.ContextFlags = CONTEXT_DEBUG_REGISTERS_AMD64;
            if GetThreadContext(thread, &mut c.0) != 0 {
                let has = c.0.Dr0 == place && c.0.Dr7 & DR7_SLOT0 == DR7_WRITE8;
                if has != on {
                    set_in(&mut c.0, place, on);
                    c.0.ContextFlags = CONTEXT_DEBUG_REGISTERS_AMD64;
                    SetThreadContext(thread, &c.0);
                }
            }
            ResumeThread(thread);
        }
        CloseHandle(thread);
    }
}

/// The name a thread was given, if any.
fn thread_name() -> String {
    use windows_sys::Win32::Foundation::LocalFree;
    use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadDescription};
    let mut name: windows_sys::core::PWSTR = std::ptr::null_mut();
    // SAFETY: the system allocates the name, freed below.
    unsafe {
        if GetThreadDescription(GetCurrentThread(), &mut name) < 0 || name.is_null() {
            return String::new();
        }
        let mut n = 0;
        while *name.add(n) != 0 {
            n += 1;
        }
        let s = String::from_utf16_lossy(std::slice::from_raw_parts(name, n));
        LocalFree(name.cast());
        s
    }
}

/// From the vectored handler: a write to the watched place (`EXCEPTION_SINGLE_STEP` with
/// DR6.B0). Logs it (the first [`MAX_HITS`]) and lets the thread go on; takes the
/// watchpoint off this thread once enough were seen. `false` for anything else.
///
/// # Safety
/// `info` is the exception being dispatched.
pub(crate) unsafe fn on_single_step(info: *mut EXCEPTION_POINTERS) -> bool {
    // SAFETY: the system passes a valid record and context.
    let (record, context) = unsafe { (&*(*info).ExceptionRecord, &mut *(*info).ContextRecord) };
    let place = WATCHED.load(Ordering::Acquire);
    if record.ExceptionCode != EXCEPTION_SINGLE_STEP || place == 0 || context.Dr6 & 1 == 0 {
        return false;
    }
    context.Dr6 = 0;
    context.ContextFlags |= CONTEXT_DEBUG_REGISTERS_AMD64;
    let n = HITS.fetch_add(1, Ordering::AcqRel);
    if n < MAX_HITS {
        // SAFETY: the CPU just wrote the place, so it can be read.
        let value = unsafe { (place as *const u64).read_volatile() };
        // SAFETY: a plain query.
        let id = unsafe { GetCurrentThreadId() };
        tracing::info!(
            "waited-on place written ({}/{MAX_HITS}): {place:#x} = {value:#x} by thread {id} \
             \"{}\", after the store at {}",
            n + 1,
            thread_name(),
            crate::crash::locate(context.Rip as usize),
        );
    }
    if n + 1 >= MAX_HITS {
        set_in(context, place, false);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dr7_names_a_write_watch_on_eight_bytes_in_slot_0() {
        assert_eq!(DR7_WRITE8, 0x0009_0001);
        // SAFETY: an all-zero CONTEXT is valid.
        let mut c: CONTEXT = unsafe { std::mem::zeroed() };
        c.Dr7 = 0x0400_0004; // slot 1 in use by someone else: kept
        set_in(&mut c, 0x1000, true);
        assert_eq!((c.Dr0, c.Dr7), (0x1000, 0x0409_0005));
        set_in(&mut c, 0x1000, false);
        assert_eq!(c.Dr7, 0x0400_0004);
    }

    /// A real watchpoint, put on a helper thread from outside (as the helper does), catches
    /// that thread's store; our own handler for it is installed by the test.
    #[test]
    fn a_store_on_another_thread_trips_the_watchpoint() {
        use std::sync::atomic::AtomicBool;
        use windows_sys::Win32::System::Diagnostics::Debug::{
            AddVectoredExceptionHandler, RemoveVectoredExceptionHandler,
        };
        static TRIPPED: AtomicU32 = AtomicU32::new(0);
        static PLACE: AtomicU64 = AtomicU64::new(0);
        unsafe extern "system" fn handler(info: *mut EXCEPTION_POINTERS) -> i32 {
            // SAFETY: from the system.
            let (record, context) =
                unsafe { (&*(*info).ExceptionRecord, &mut *(*info).ContextRecord) };
            if record.ExceptionCode == EXCEPTION_SINGLE_STEP
                && context.Dr6 & 1 != 0
                && context.Dr0 == PLACE.load(Ordering::Relaxed)
            {
                TRIPPED.fetch_add(1, Ordering::Relaxed);
                context.Dr6 = 0;
                set_in(context, 0, false);
                return -1;
            }
            0
        }
        let cell = Box::new(AtomicU64::new(0));
        let place = cell.as_ptr() as u64;
        PLACE.store(place, Ordering::Relaxed);
        // SAFETY: a handler of ours, removed below.
        let h = unsafe { AddVectoredExceptionHandler(1, Some(handler)) };
        let go = std::sync::Arc::new(AtomicBool::new(false));
        let (tx, rx) = std::sync::mpsc::channel();
        let worker = {
            let go = go.clone();
            let cell: &'static AtomicU64 = Box::leak(cell);
            std::thread::spawn(move || {
                // SAFETY: a plain query.
                tx.send(unsafe { GetCurrentThreadId() }).unwrap();
                while !go.load(Ordering::Acquire) {
                    std::hint::spin_loop();
                }
                cell.store(42, Ordering::Relaxed);
            })
        };
        let id = rx.recv().unwrap();
        set_on_thread(id, place, true);
        go.store(true, Ordering::Release);
        worker.join().unwrap();
        // SAFETY: ours.
        unsafe { RemoveVectoredExceptionHandler(h) };
        assert_eq!(TRIPPED.load(Ordering::Relaxed), 1);
    }
}

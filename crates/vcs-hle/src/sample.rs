//! Where the title's main thread spends its time (`VCSTORE_SAMPLE=1`, a diagnostic: off
//! by default).
//!
//! A thread of ours stops the title's main thread (the one that made its window) every
//! millisecond, reads where it is (its instruction pointer), lets it go on, and counts
//! the place by module: the title's executable, its DLLs, ours, the system's (`ntdll`,
//! where exception dispatch runs), or no module (generated code). Every 5 s the core logs
//! the counts ([`take`]), with the most-hit 64 KiB pieces of the module hit most, to find
//! a hot loop.
//!
//! A sample in the system's library (`ntdll`) is a wait in a system call, most likely:
//! it is also counted by who waits (the first return address on the stack outside the
//! system's libraries), the handle (a register a call preserves holding a value shaped
//! like a handle: the call's own argument registers are not kept across a system call)
//! and the time-out (a negative count of 100 ns on the stack, in whole milliseconds).
//! Both are guesses from the stack and registers, shown as such.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock, PoisonError};
use std::time::Duration;

/// Whether the main thread is sampled (`VCSTORE_SAMPLE=1`).
#[must_use]
pub fn asked() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VCSTORE_SAMPLE").is_some_and(|v| v == "1"))
}

/// The thread sampled (its system id), once known.
static THREAD: AtomicU32 = AtomicU32::new(0);
static STARTED: AtomicBool = AtomicBool::new(false);

#[derive(Default)]
struct Counts {
    samples: u64,
    /// By module name.
    modules: HashMap<String, u64>,
    /// By (module, 64 KiB piece).
    pieces: HashMap<(String, u64), u64>,
    /// Samples in the system's library (`ntdll`, where a wait sits in its system call), by
    /// (the first return address on the stack outside the system's libraries: module and
    /// offset; the first argument register, the handle of a single-object wait; the time-out
    /// in ms, -1 for none; both read as the module notes say).
    waits: HashMap<(String, u64, u64, i64), u64>,
}

static COUNTS: Mutex<Option<Counts>> = Mutex::new(None);

/// The calling thread made the title's window: it is the one sampled (with the switch).
pub fn main_thread_is_this_one() {
    if !asked() || STARTED.swap(true, Ordering::AcqRel) {
        return;
    }
    // SAFETY: a plain query of the calling thread.
    let id = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
    THREAD.store(id, Ordering::Release);
    tracing::info!(thread = id, "the title's main thread is sampled every millisecond (VCSTORE_SAMPLE)");
    if let Err(e) = std::thread::Builder::new().name("vcstore-sampler".into()).spawn(move || run(id)) {
        tracing::warn!(%e, "no sampler thread");
    }
}

/// A module's name and base for `at`, or none.
fn module_of(at: u64) -> Option<(String, u64)> {
    use windows_sys::Win32::System::LibraryLoader::{GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, GetModuleFileNameW, GetModuleHandleExW};
    let mut module = std::ptr::null_mut();
    // SAFETY: a query by address into a handle of ours (no reference taken).
    let ok = unsafe { GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, at as *const u16, &raw mut module) };
    if ok == 0 || module.is_null() {
        return None;
    }
    let mut name = [0u16; 260];
    // SAFETY: a buffer of its size.
    let n = unsafe { GetModuleFileNameW(module, name.as_mut_ptr(), name.len() as u32) } as usize;
    let path = String::from_utf16_lossy(&name[..n.min(name.len())]);
    let file = path.rsplit(['\\', '/']).next().unwrap_or(&path).to_owned();
    Some((file, module as u64))
}

#[repr(C, align(16))]
struct Context(windows_sys::Win32::System::Diagnostics::Debug::CONTEXT);

fn run(id: u32) {
    use windows_sys::Win32::System::Diagnostics::Debug::{CONTEXT_CONTROL_AMD64, CONTEXT_INTEGER_AMD64, GetThreadContext};
    use windows_sys::Win32::System::Threading::{OpenThread, ResumeThread, SuspendThread, THREAD_GET_CONTEXT, THREAD_QUERY_INFORMATION, THREAD_SUSPEND_RESUME};
    // SAFETY: opening a thread of our own process.
    let thread = unsafe { OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION, 0, id) };
    if thread.is_null() {
        tracing::warn!("the sampler could not open the title's main thread");
        return;
    }
    // Modules by base, as found (a module stays where it is while mapped).
    let mut bases: Vec<(u64, u64, String)> = Vec::new();
    loop {
        std::thread::sleep(Duration::from_millis(1));
        // SAFETY: a zeroed context with the part asked for; the thread is stopped while
        // it is read and let go at once.
        let (rip, rsp, saved, stack) = unsafe {
            if SuspendThread(thread) == u32::MAX {
                return;
            }
            let mut c: Context = std::mem::zeroed();
            c.0.ContextFlags = CONTEXT_CONTROL_AMD64 | CONTEXT_INTEGER_AMD64;
            let ok = GetThreadContext(thread, &raw mut c.0);
            // The stack's first 64 quadwords, read while the thread is stopped (its own
            // memory: read through the system, which fails instead of faulting).
            let mut stack = [0u64; 64];
            let mut got = 0usize;
            if ok != 0 {
                windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory(
                    windows_sys::Win32::System::Threading::GetCurrentProcess(),
                    c.0.Rsp as *const _,
                    stack.as_mut_ptr().cast(),
                    size_of_val(&stack),
                    &raw mut got,
                );
            }
            ResumeThread(thread);
            if ok == 0 {
                continue;
            }
            // A thread stopped in a system call keeps only the registers a call preserves:
            // the handle it waits on is in one of them (`saved`).
            let saved = [c.0.Rbx, c.0.Rsi, c.0.Rdi, c.0.Rbp, c.0.R12, c.0.R13, c.0.R14, c.0.R15];
            (c.0.Rip, c.0.Rsp, saved, stack)
        };
        let _ = rsp;
        // Not under the thread's stop: a lookup may take the loader's lock.
        let (name, base) = match bases.iter().find(|(lo, hi, _)| (*lo..*hi).contains(&rip)) {
            Some((lo, _, n)) => (n.clone(), *lo),
            None => match module_of(rip) {
                Some((n, base)) => {
                    // A module's extent is not asked; 256 MiB from its base stands for it.
                    bases.push((base, base + (256 << 20), n.clone()));
                    (n, base)
                }
                None => ("(no module)".to_owned(), rip & !0xFFFF),
            },
        };
        // In the system's library: a wait in its system call (the handle in r10, as the
        // call stub moves the first argument there; the time-out pointer in r8), and who
        // made it (the first return address outside the system's libraries).
        let wait = if name.eq_ignore_ascii_case("ntdll.dll") {
            let caller = stack.iter().find_map(|&a| {
                if a < 0x10000 {
                    return None;
                }
                let (m, base) = match bases.iter().find(|(lo, hi, _)| (*lo..*hi).contains(&a)) {
                    Some((lo, _, n)) => (n.clone(), *lo),
                    None => {
                        let (m, base) = module_of(a)?;
                        bases.push((base, base + (256 << 20), m.clone()));
                        (m, base)
                    }
                };
                let lower = m.to_ascii_lowercase();
                (!matches!(lower.as_str(), "ntdll.dll" | "kernelbase.dll" | "kernel32.dll")).then(|| (m, (a - base) & !0xFF))
            });
            // The time-out: a relative one is a negative count of 100 ns on the waiting
            // function's stack, a whole number of milliseconds (-1: none found).
            let timeout = stack
                .iter()
                .map(|&v| v as i64)
                .find(|&v| v < 0 && v > -864_000_000_000 && (-v) % 10_000 == 0)
                .map_or(-1, |v| (-v) / 10_000);
            // The handle: a preserved register holding a value shaped like one (small, a
            // multiple of 4; 0: none).
            let handle = saved.iter().copied().find(|&v| v > 0 && v < 0x10_0000 && v % 4 == 0).unwrap_or(0);
            caller.map(|(m, off)| (m, off, handle, timeout))
        } else {
            None
        };
        let mut c = COUNTS.lock().unwrap_or_else(PoisonError::into_inner);
        let c = c.get_or_insert_with(Counts::default);
        c.samples += 1;
        if let Some(w) = wait {
            *c.waits.entry(w).or_default() += 1;
        }
        *c.modules.entry(name.clone()).or_default() += 1;
        *c.pieces.entry((name, (rip - base) & !0xFFFF)).or_default() += 1;
    }
}

/// The samples since the last call: the total, the modules by hits (most first), the
/// most-hit 64 KiB pieces (module, offset) with their hits, and the waits sampled in the
/// system's library (caller module, caller offset, handle, time-out ms, hits), most first.
#[must_use]
#[allow(clippy::type_complexity)]
pub fn take() -> Option<(u64, Vec<(String, u64)>, Vec<(String, u64, u64)>, Vec<(String, u64, u64, i64, u64)>)> {
    let c = COUNTS.lock().unwrap_or_else(PoisonError::into_inner).take()?;
    let mut waits: Vec<(String, u64, u64, i64, u64)> = c.waits.into_iter().map(|((m, off, h, t), n)| (m, off, h, t, n)).collect();
    waits.sort_by_key(|w| std::cmp::Reverse(w.4));
    waits.truncate(8);
    let mut modules: Vec<(String, u64)> = c.modules.into_iter().collect();
    modules.sort_by_key(|m| std::cmp::Reverse(m.1));
    let mut pieces: Vec<(String, u64, u64)> = c.pieces.into_iter().map(|((m, off), n)| (m, off, n)).collect();
    pieces.sort_by_key(|p| std::cmp::Reverse(p.2));
    pieces.truncate(12);
    Some((c.samples, modules, pieces, waits))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_address_of_ours_is_in_our_module() {
        let here = an_address_of_ours_is_in_our_module as *const () as u64;
        let (name, base) = module_of(here).expect("a module");
        assert!(name.to_ascii_lowercase().ends_with(".exe"), "{name}");
        assert!(base <= here);
        assert!(module_of(0x10).is_none());
    }

    /// A thread waiting on an event with a time-out is sampled in the system's library,
    /// with the handle it waits on, its time-out and its caller (our module).
    #[test]
    fn a_waiting_thread_shows_its_handle_time_out_and_caller() {
        use windows_sys::Win32::System::Threading::{CreateEventW, GetCurrentThreadId, WaitForSingleObject};
        // SAFETY: an unnamed manual-reset event of ours, never set.
        let event = unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) } as usize;
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            // SAFETY: a plain query; a wait on our own event.
            unsafe {
                tx.send(GetCurrentThreadId()).unwrap();
                WaitForSingleObject(event as _, 2000);
            }
        });
        let id = rx.recv().unwrap();
        // Our samples only: the other test's sampler may run too.
        let _ = take();
        std::thread::spawn(move || run(id));
        std::thread::sleep(Duration::from_millis(300));
        let (_, _, _, waits) = take().expect("samples");
        assert!(
            waits.iter().any(|w| w.2 == event as u64 && w.3 == 2000 && w.0.to_ascii_lowercase().ends_with(".exe")),
            "{waits:?} (event {event:#x})"
        );
    }

    /// A thread that spins in our code is sampled, and its samples land in our module.
    #[test]
    fn a_busy_thread_is_sampled_in_its_module() {
        let stop = std::sync::Arc::new(AtomicBool::new(false));
        let (tx, rx) = std::sync::mpsc::channel();
        let s = std::sync::Arc::clone(&stop);
        let worker = std::thread::spawn(move || {
            // SAFETY: a plain query of the calling thread.
            tx.send(unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() }).unwrap();
            let mut x = 0u64;
            while !s.load(Ordering::Relaxed) {
                x = std::hint::black_box(x.wrapping_mul(31).wrapping_add(7));
            }
            x
        });
        let id = rx.recv().unwrap();
        std::thread::spawn(move || run(id));
        std::thread::sleep(Duration::from_millis(200));
        let (samples, modules, _, _) = take().expect("samples");
        stop.store(true, Ordering::Relaxed);
        let _ = worker.join();
        assert!(samples > 20, "{samples}");
        let ours = modules.iter().find(|(m, _)| m.to_ascii_lowercase().ends_with(".exe")).map_or(0, |m| m.1);
        assert!(ours * 2 > samples, "mostly in the test's own code: {modules:?}");
    }
}

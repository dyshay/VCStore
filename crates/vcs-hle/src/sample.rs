//! Where the title's main thread spends its time (`VCSTORE_SAMPLE=1`, a diagnostic: off
//! by default).
//!
//! A thread of ours stops the title's main thread (the one that made its window) every
//! millisecond, reads where it is (its instruction pointer), lets it go on, and counts
//! the place by module: the title's executable, its DLLs, ours, the system's (`ntdll`,
//! where exception dispatch runs), or no module (generated code). Every 5 s the core logs
//! the counts ([`take`]), with the most-hit 64 KiB pieces of the module hit most, to find
//! a hot loop.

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
    use windows_sys::Win32::System::Diagnostics::Debug::{CONTEXT_CONTROL_AMD64, GetThreadContext};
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
        let rip = unsafe {
            if SuspendThread(thread) == u32::MAX {
                return;
            }
            let mut c: Context = std::mem::zeroed();
            c.0.ContextFlags = CONTEXT_CONTROL_AMD64;
            let ok = GetThreadContext(thread, &raw mut c.0);
            ResumeThread(thread);
            if ok == 0 {
                continue;
            }
            c.0.Rip
        };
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
        let mut c = COUNTS.lock().unwrap_or_else(PoisonError::into_inner);
        let c = c.get_or_insert_with(Counts::default);
        c.samples += 1;
        *c.modules.entry(name.clone()).or_default() += 1;
        *c.pieces.entry((name, (rip - base) & !0xFFFF)).or_default() += 1;
    }
}

/// The samples since the last call: the total, the modules by hits (most first), and
/// the most-hit 64 KiB pieces (module, offset) with their hits.
#[must_use]
pub fn take() -> Option<(u64, Vec<(String, u64)>, Vec<(String, u64, u64)>)> {
    let c = COUNTS.lock().unwrap_or_else(PoisonError::into_inner).take()?;
    let mut modules: Vec<(String, u64)> = c.modules.into_iter().collect();
    modules.sort_by_key(|m| std::cmp::Reverse(m.1));
    let mut pieces: Vec<(String, u64, u64)> = c.pieces.into_iter().map(|((m, off), n)| (m, off, n)).collect();
    pieces.sort_by_key(|p| std::cmp::Reverse(p.2));
    pieces.truncate(12);
    Some((c.samples, modules, pieces))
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
        let (samples, modules, _) = take().expect("samples");
        stop.store(true, Ordering::Relaxed);
        let _ = worker.join();
        assert!(samples > 20, "{samples}");
        let ours = modules.iter().find(|(m, _)| m.to_ascii_lowercase().ends_with(".exe")).map_or(0, |m| m.1);
        assert!(ours * 2 > samples, "mostly in the test's own code: {modules:?}");
    }
}

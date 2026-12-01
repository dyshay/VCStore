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
    /// By (module, its base, the place's offset): the exact places, to name the hottest.
    places: HashMap<(String, u64, u64), u64>,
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

/// The bytes of the module at `base` (its image's size).
fn module_size(base: u64) -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{GetModuleInformation, MODULEINFO};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut info = MODULEINFO { lpBaseOfDll: std::ptr::null_mut(), SizeOfImage: 0, EntryPoint: std::ptr::null_mut() };
    // SAFETY: a query of a module of our process into a structure of its size.
    let ok = unsafe { GetModuleInformation(GetCurrentProcess(), base as _, &raw mut info, size_of::<MODULEINFO>() as u32) };
    if ok == 0 { 0x1_0000 } else { u64::from(info.SizeOfImage) }
}

/// The export of the module at `base` at or below `rva`, and how far past it `rva` is:
/// a name for a place in a system library.
#[must_use]
pub fn nearest_export(base: u64, rva: u64) -> Option<(String, u64)> {
    // SAFETY: reads of a loaded module's own headers and export table, within its image.
    unsafe {
        let at = |o: u64| base + o;
        let pe = u64::from((at(0x3C) as *const u32).read_unaligned());
        let dir = at(pe + 24 + 112) as *const u32; // the export directory's entry
        let (export_rva, export_len) = (u64::from(dir.read_unaligned()), u64::from(dir.add(1).read_unaligned()));
        if export_rva == 0 || export_len == 0 {
            return None;
        }
        let e = at(export_rva) as *const u32;
        let names = e.add(6).read_unaligned() as usize; // NumberOfNames
        let functions = u64::from(e.add(7).read_unaligned());
        let name_table = u64::from(e.add(8).read_unaligned());
        let ordinal_table = u64::from(e.add(9).read_unaligned());
        let mut best: Option<(String, u64)> = None;
        for i in 0..names {
            let ordinal = u64::from((at(ordinal_table) as *const u16).add(i).read_unaligned());
            let f = u64::from((at(functions) as *const u32).add(ordinal as usize).read_unaligned());
            if f > rva || (export_rva..export_rva + export_len).contains(&f) {
                continue;
            }
            if best.as_ref().is_none_or(|b| rva - f < b.1) {
                let name_at = at(u64::from((at(name_table) as *const u32).add(i).read_unaligned())) as *const std::ffi::c_char;
                best = Some((std::ffi::CStr::from_ptr(name_at).to_string_lossy().into_owned(), rva - f));
            }
        }
        best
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
            // A thread that has ended is not sampled any more.
            if windows_sys::Win32::System::Threading::WaitForSingleObject(thread, 0) == 0 || SuspendThread(thread) == u32::MAX {
                windows_sys::Win32::Foundation::CloseHandle(thread);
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
                    bases.push((base, base + module_size(base), n.clone()));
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
                        bases.push((base, base + module_size(base), m.clone()));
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
        *c.places.entry((name.clone(), base, rip - base)).or_default() += 1;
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
    // The hottest places, named by the export at or below them (system libraries).
    let mut places: Vec<((String, u64, u64), u64)> = c.places.into_iter().collect();
    places.sort_by_key(|p| std::cmp::Reverse(p.1));
    let named: Vec<(String, u64, u64)> = places
        .into_iter()
        .take(4)
        .map(|((m, base, off), n)| {
            let export = nearest_export(base, off).map_or_else(|| format!("{m}+{off:#x}"), |(e, past)| format!("{m}!{e}+{past:#x}"));
            (export, off, n)
        })
        .collect();
    pieces.extend(named);
    Some((c.samples, modules, pieces, waits))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The samples are the process's: the tests that sample take turns.
    static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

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
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(PoisonError::into_inner);
        let _ = take();
        std::thread::spawn(move || run(id));
        std::thread::sleep(Duration::from_millis(300));
        let (_, _, _, waits) = take().expect("samples");
        // The waiting thread ends, and its sampler with it, before the next test samples.
        // SAFETY: our own event.
        unsafe { windows_sys::Win32::System::Threading::SetEvent(event as _) };
        std::thread::sleep(Duration::from_millis(20));
        assert!(
            waits.iter().any(|w| w.2 == event as u64 && w.3 == 2000 && w.0.to_ascii_lowercase().ends_with(".exe")),
            "{waits:?} (event {event:#x})"
        );
    }

    /// A place in a system library is named by its export.
    #[test]
    fn a_system_function_is_named_by_its_export() {
        use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
        // SAFETY: plain lookups in a library every process has.
        let f = unsafe { GetProcAddress(GetModuleHandleA(c"ntdll.dll".as_ptr().cast()), c"NtWaitForSingleObject".as_ptr().cast()) }.expect("found") as usize as u64;
        let (name, base) = module_of(f + 4).expect("module");
        assert!(name.eq_ignore_ascii_case("ntdll.dll"), "{name}");
        assert!(module_size(base) > f - base);
        let (export, past) = nearest_export(base, f + 4 - base).expect("an export");
        assert!(export.ends_with("WaitForSingleObject") && past == 4, "{export}+{past}");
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
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(PoisonError::into_inner);
        let _ = take();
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

/// The title's message calls, timed with the sampler (`VCSTORE_SAMPLE=1`): `PeekMessage`,
/// `GetMessage` and `DispatchMessage` (either character set) go through wrappers that
/// pass them on and count, per 5 s, their calls, time and longest call, and the messages
/// they returned or dispatched.
pub mod messages {
    use std::collections::{BTreeMap, HashMap};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Mutex, PoisonError};
    use std::time::{Duration, Instant};

    use windows_sys::Win32::UI::WindowsAndMessaging::MSG;

    const NAMES: [&str; 6] = ["PeekMessageA", "PeekMessageW", "GetMessageA", "GetMessageW", "DispatchMessageA", "DispatchMessageW"];
    static ORIGINALS: [AtomicUsize; 6] = [const { AtomicUsize::new(0) }; 6];

    #[derive(Default)]
    struct Times {
        /// Per call: calls, total, longest.
        calls: BTreeMap<&'static str, (u64, Duration, Duration)>,
        /// Messages returned or dispatched, by number.
        messages: HashMap<u32, u64>,
    }
    static TIMES: Mutex<Option<Times>> = Mutex::new(None);

    fn note(i: usize, took: Duration, message: Option<u32>) {
        let mut t = TIMES.lock().unwrap_or_else(PoisonError::into_inner);
        let t = t.get_or_insert_with(Times::default);
        let e = t.calls.entry(NAMES[i]).or_default();
        e.0 += 1;
        e.1 += took;
        e.2 = e.2.max(took);
        if let Some(m) = message {
            *t.messages.entry(m).or_default() += 1;
        }
    }

    type Peek = extern "system" fn(*mut MSG, usize, u32, u32, u32) -> i32;
    type Get = extern "system" fn(*mut MSG, usize, u32, u32) -> i32;
    type Dispatch = extern "system" fn(*const MSG) -> isize;

    fn original<F: Copy>(i: usize) -> F {
        let at = ORIGINALS[i].load(Ordering::Acquire);
        // SAFETY: bound only once its original is stored, with the original's type.
        unsafe { std::mem::transmute_copy::<usize, F>(&at) }
    }

    fn peek(i: usize, msg: *mut MSG, hwnd: usize, min: u32, max: u32, remove: u32) -> i32 {
        let since = Instant::now();
        let r = original::<Peek>(i)(msg, hwnd, min, max, remove);
        // SAFETY: the title's message structure, filled when a message is returned.
        let m = (r != 0 && !msg.is_null()).then(|| unsafe { (*msg).message });
        note(i, since.elapsed(), m);
        r
    }
    extern "system" fn peek_a(msg: *mut MSG, hwnd: usize, min: u32, max: u32, remove: u32) -> i32 {
        peek(0, msg, hwnd, min, max, remove)
    }
    extern "system" fn peek_w(msg: *mut MSG, hwnd: usize, min: u32, max: u32, remove: u32) -> i32 {
        peek(1, msg, hwnd, min, max, remove)
    }
    fn get(i: usize, msg: *mut MSG, hwnd: usize, min: u32, max: u32) -> i32 {
        let since = Instant::now();
        let r = original::<Get>(i)(msg, hwnd, min, max);
        // SAFETY: as above.
        let m = (r > 0 && !msg.is_null()).then(|| unsafe { (*msg).message });
        note(i, since.elapsed(), m);
        r
    }
    extern "system" fn get_a(msg: *mut MSG, hwnd: usize, min: u32, max: u32) -> i32 {
        get(2, msg, hwnd, min, max)
    }
    extern "system" fn get_w(msg: *mut MSG, hwnd: usize, min: u32, max: u32) -> i32 {
        get(3, msg, hwnd, min, max)
    }
    fn dispatch(i: usize, msg: *const MSG) -> isize {
        let since = Instant::now();
        let r = original::<Dispatch>(i)(msg);
        // SAFETY: the title's message.
        let m = (!msg.is_null()).then(|| unsafe { (*msg).message });
        note(i, since.elapsed(), m);
        r
    }
    extern "system" fn dispatch_a(msg: *const MSG) -> isize {
        dispatch(4, msg)
    }
    extern "system" fn dispatch_w(msg: *const MSG) -> isize {
        dispatch(5, msg)
    }

    /// The address the title's import of `name` (from the system's user library) is bound
    /// to: a timing wrapper for a message call, with the sampler on; else `address`.
    pub fn wrap(dll: &str, name: &str, address: usize) -> usize {
        wrap_with(super::asked(), dll, name, address)
    }

    fn wrap_with(on: bool, dll: &str, name: &str, address: usize) -> usize {
        if !on || address == 0 || !dll.to_ascii_lowercase().starts_with("user32") {
            return address;
        }
        let Some(i) = NAMES.iter().position(|&n| n == name) else { return address };
        if ORIGINALS[i].compare_exchange(0, address, Ordering::AcqRel, Ordering::Acquire).is_err_and(|a| a != address) {
            return address;
        }
        match i {
            0 => peek_a as *const () as usize,
            1 => peek_w as *const () as usize,
            2 => get_a as *const () as usize,
            3 => get_w as *const () as usize,
            4 => dispatch_a as *const () as usize,
            _ => dispatch_w as *const () as usize,
        }
    }

    /// The message calls since the last call: per call (name, calls, total ms, longest
    /// ms), and the messages seen (number, count), most first.
    #[must_use]
    #[allow(clippy::type_complexity)]
    pub fn take() -> Option<(Vec<(&'static str, u64, f64, f64)>, Vec<(u32, u64)>)> {
        let t = TIMES.lock().unwrap_or_else(PoisonError::into_inner).take()?;
        let calls = t.calls.into_iter().map(|(k, (n, total, most))| (k, n, total.as_secs_f64() * 1e3, most.as_secs_f64() * 1e3)).collect();
        let mut messages: Vec<(u32, u64)> = t.messages.into_iter().collect();
        messages.sort_by_key(|m| std::cmp::Reverse(m.1));
        messages.truncate(16);
        Some((calls, messages))
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// A peek through the wrapper returns the message the real call does, and is
        /// counted with it.
        #[test]
        fn a_peek_is_passed_on_and_counted() {
            use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, LoadLibraryA, GetProcAddress};
            use windows_sys::Win32::System::Threading::GetCurrentThreadId;
            use windows_sys::Win32::UI::WindowsAndMessaging::{PM_REMOVE, PostThreadMessageW, WM_USER};
            // SAFETY: plain lookups in the system's user library.
            let real = unsafe {
                let _ = LoadLibraryA(c"user32.dll".as_ptr().cast());
                GetProcAddress(GetModuleHandleA(c"user32.dll".as_ptr().cast()), c"PeekMessageW".as_ptr().cast())
            }
            .expect("found") as usize;
            let w = wrap_with(true, "user32.dll", "PeekMessageW", real);
            assert_ne!(w, real);
            // SAFETY: the wrapper has the call's type.
            let peek: Peek = unsafe { std::mem::transmute(w) };
            let mut msg: MSG = unsafe { std::mem::zeroed() };
            // A queue for this thread, then a message on it.
            peek(&raw mut msg, 0, 0, 0, 0);
            // SAFETY: a message to our own thread.
            unsafe { PostThreadMessageW(GetCurrentThreadId(), WM_USER + 7, 0, 0) };
            assert_eq!(peek(&raw mut msg, 0, 0, 0, PM_REMOVE), 1);
            assert_eq!(msg.message, WM_USER + 7);
            let (calls, messages) = take().expect("counted");
            assert!(calls.iter().any(|c| c.0 == "PeekMessageW" && c.1 >= 2));
            assert!(messages.contains(&(WM_USER + 7, 1)));
        }
    }
}

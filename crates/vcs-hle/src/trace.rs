//! A trace of the title's calls into the system and the HLE, for a few seconds at a time
//! (`VCSTORE_TRACE_IMPORTS=1`, a diagnostic: off by default).
//!
//! With the switch, every import the title's images bind to the host or to the HLE goes
//! through a small piece of generated code that notes the call (which import, which
//! thread, when) and jumps on to it, its arguments and stack untouched (the integer and
//! the first four vector argument registers are saved around the note). Notes are only
//! kept while a trace runs ([`trace_for`], started where the code wants a look, e.g. when
//! a movie is paused); at its end each thread's calls are logged: how many of each
//! import, and its last ones in order. Calls through interfaces (COM methods) are not
//! imports and are not seen.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock, PoisonError};
use std::time::{Duration, Instant};

/// Whether imports are traced (`VCSTORE_TRACE_IMPORTS=1`).
#[must_use]
pub fn asked() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VCSTORE_TRACE_IMPORTS").is_some_and(|v| v == "1"))
}

/// One traced import.
struct Site {
    name: String,
}

/// A call noted.
struct Note {
    thread: u32,
    site: &'static Site,
    at: Duration,
}

/// Notes kept at most per trace.
const MOST: usize = 1 << 20;

static ACTIVE: AtomicBool = AtomicBool::new(false);
static NOTES: Mutex<Option<(Instant, Vec<Note>)>> = Mutex::new(None);

fn thread_id() -> u32 {
    // SAFETY: a plain query of the calling thread.
    unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() }
}

/// Called by the generated code before each traced import.
extern "system" fn note(site: &'static Site) {
    if !ACTIVE.load(Ordering::Relaxed) {
        return;
    }
    let mut n = NOTES.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some((start, notes)) = n.as_mut()
        && notes.len() < MOST
    {
        notes.push(Note { thread: thread_id(), site, at: start.elapsed() });
    }
}

/// Traces the title's imports for `seconds` from now, then logs each thread's calls;
/// `why` says what started it. Nothing without the switch, or while a trace runs.
pub fn trace_for(seconds: u64, why: &'static str) {
    if !asked() || ACTIVE.swap(true, Ordering::AcqRel) {
        return;
    }
    *NOTES.lock().unwrap_or_else(PoisonError::into_inner) = Some((Instant::now(), Vec::new()));
    tracing::info!(seconds, why, "imports traced (VCSTORE_TRACE_IMPORTS)");
    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_secs(seconds));
        ACTIVE.store(false, Ordering::Release);
        let Some((_, notes)) = NOTES.lock().unwrap_or_else(PoisonError::into_inner).take() else { return };
        report(why, &notes);
    });
}

/// Logs each thread's calls: the count of each import, and the last ones in order.
fn report(why: &str, notes: &[Note]) {
    let mut threads: HashMap<u32, Vec<&Note>> = HashMap::new();
    for n in notes {
        threads.entry(n.thread).or_default().push(n);
    }
    let mut order: Vec<(u32, Vec<&Note>)> = threads.into_iter().collect();
    order.sort_by_key(|(_, v)| std::cmp::Reverse(v.len()));
    tracing::info!(why, calls = notes.len(), threads = order.len(), "imports traced: each thread's calls follow");
    for (thread, calls) in order {
        let mut counts: HashMap<&str, usize> = HashMap::new();
        for c in &calls {
            *counts.entry(c.site.name.as_str()).or_default() += 1;
        }
        let mut counts: Vec<(&str, usize)> = counts.into_iter().collect();
        counts.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
        counts.truncate(20);
        let last: Vec<String> = calls.iter().rev().take(30).rev().map(|c| format!("{:.1}ms {}", c.at.as_secs_f64() * 1e3, c.site.name)).collect();
        tracing::info!(thread, calls = calls.len(), ?counts, ?last, "a thread's imports");
    }
}

/// Bytes of one piece of generated code.
const CODE: usize = 144;

/// Executable memory the generated code is written in, a block at a time.
struct Block {
    base: usize,
    len: usize,
    used: usize,
}

static BLOCK: Mutex<Option<Block>> = Mutex::new(None);
static WRAPPED: Mutex<Option<HashMap<usize, usize>>> = Mutex::new(None);

/// The code that notes a call of `site` and jumps to `target` (see the module notes).
fn code(site: &'static Site, target: usize) -> Vec<u8> {
    let mut c = Vec::with_capacity(CODE);
    // sub rsp, 0x88: shadow space and room for the saved registers; aligned to 16 for
    // the call (the entry's 8 plus 0x88).
    c.extend([0x48, 0x81, 0xEC, 0x88, 0, 0, 0]);
    // mov [rsp+0x20..0x38], rcx, rdx, r8, r9
    c.extend([0x48, 0x89, 0x4C, 0x24, 0x20, 0x48, 0x89, 0x54, 0x24, 0x28, 0x4C, 0x89, 0x44, 0x24, 0x30, 0x4C, 0x89, 0x4C, 0x24, 0x38]);
    // movdqu [rsp+0x40..0x70], xmm0..xmm3
    c.extend([0xF3, 0x0F, 0x7F, 0x44, 0x24, 0x40, 0xF3, 0x0F, 0x7F, 0x4C, 0x24, 0x50, 0xF3, 0x0F, 0x7F, 0x54, 0x24, 0x60, 0xF3, 0x0F, 0x7F, 0x5C, 0x24, 0x70]);
    // mov rcx, site; mov rax, note; call rax
    c.extend([0x48, 0xB9]);
    c.extend((site as *const Site as u64).to_le_bytes());
    c.extend([0x48, 0xB8]);
    let f = note as extern "system" fn(&'static Site);
    c.extend((f as *const () as u64).to_le_bytes());
    c.extend([0xFF, 0xD0]);
    // movdqu xmm0..xmm3, [rsp+0x40..0x70]
    c.extend([0xF3, 0x0F, 0x6F, 0x44, 0x24, 0x40, 0xF3, 0x0F, 0x6F, 0x4C, 0x24, 0x50, 0xF3, 0x0F, 0x6F, 0x54, 0x24, 0x60, 0xF3, 0x0F, 0x6F, 0x5C, 0x24, 0x70]);
    // mov rcx, rdx, r8, r9, [rsp+0x20..0x38]
    c.extend([0x48, 0x8B, 0x4C, 0x24, 0x20, 0x48, 0x8B, 0x54, 0x24, 0x28, 0x4C, 0x8B, 0x44, 0x24, 0x30, 0x4C, 0x8B, 0x4C, 0x24, 0x38]);
    // add rsp, 0x88; mov rax, target; jmp rax
    c.extend([0x48, 0x81, 0xC4, 0x88, 0, 0, 0]);
    c.extend([0x48, 0xB8]);
    c.extend((target as u64).to_le_bytes());
    c.extend([0xFF, 0xE0]);
    debug_assert!(c.len() <= CODE, "the code is {} bytes", c.len());
    c.resize(CODE, 0xCC);
    c
}

/// The address the title's import of `dll!name` bound to `address` is given: with the
/// switch, a piece of code that notes the call and goes on to `address` (one per
/// address); else `address`.
pub fn wrap(dll: &str, name: &str, address: usize) -> usize {
    if !asked() || address == 0 || !executable(address) {
        return address;
    }
    let mut wrapped = WRAPPED.lock().unwrap_or_else(PoisonError::into_inner);
    let wrapped = wrapped.get_or_insert_with(HashMap::new);
    if let Some(&w) = wrapped.get(&address) {
        return w;
    }
    let site: &'static Site = Box::leak(Box::new(Site { name: format!("{dll}!{name}") }));
    let Some(at) = emit(&code(site, address)) else { return address };
    wrapped.insert(address, at);
    at
}

/// Whether `address` lies in executable memory (an import of data is not wrapped).
fn executable(address: usize) -> bool {
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, PAGE_EXECUTE, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, PAGE_EXECUTE_WRITECOPY, VirtualQuery};
    let mut info = MEMORY_BASIC_INFORMATION { BaseAddress: std::ptr::null_mut(), AllocationBase: std::ptr::null_mut(), AllocationProtect: 0, PartitionId: 0, RegionSize: 0, State: 0, Protect: 0, Type: 0 };
    // SAFETY: a query of our own process's memory into a structure of its size.
    let n = unsafe { VirtualQuery(address as *const _, &raw mut info, size_of::<MEMORY_BASIC_INFORMATION>()) };
    n != 0 && info.Protect & (PAGE_EXECUTE | PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY) != 0
}

/// Writes `bytes` into executable memory; its address.
fn emit(bytes: &[u8]) -> Option<usize> {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc};
    let mut b = BLOCK.lock().unwrap_or_else(PoisonError::into_inner);
    if b.as_ref().is_none_or(|b| b.used + bytes.len() > b.len) {
        let len = 1 << 20;
        // SAFETY: a fresh anonymous allocation, never freed (the title holds the
        // addresses for the life of the process).
        let base = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE) } as usize;
        if base == 0 {
            return None;
        }
        *b = Some(Block { base, len, used: 0 });
    }
    let b = b.as_mut()?;
    let at = b.base + b.used;
    // SAFETY: within the block, which is ours and writable.
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), at as *mut u8, bytes.len()) };
    b.used += bytes.len();
    Some(at)
}

#[cfg(test)]
mod tests {
    use super::*;

    static SEEN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

    extern "system" fn target(a: u64, x: f64, c: u64, d: u64, e: u64) -> f64 {
        SEEN.fetch_add(1, Ordering::Relaxed);
        (a + c + d + e) as f64 + x
    }

    /// The generated code passes integer, stack and vector arguments on untouched and
    /// returns the import's result; a call made while a trace runs is noted.
    #[test]
    fn traced_calls_reach_their_import_unchanged_and_are_noted() {
        let site: &'static Site = Box::leak(Box::new(Site { name: "test.dll!target".into() }));
        let at = emit(&code(site, target as *const () as usize)).expect("code");
        // SAFETY: the code jumps to `target`, of this type.
        let f: extern "system" fn(u64, f64, u64, u64, u64) -> f64 = unsafe { std::mem::transmute(at) };
        ACTIVE.store(true, Ordering::Release);
        *NOTES.lock().unwrap() = Some((Instant::now(), Vec::new()));
        // The second argument in a vector register, the fifth on the stack.
        let r = f(1, 2.5, 3, 4, 5);
        ACTIVE.store(false, Ordering::Release);
        assert!((r - 15.5).abs() < 1e-9, "{r}");
        assert!(executable(at) && !executable(&raw const SEEN as usize));
        assert_eq!(SEEN.load(Ordering::Relaxed), 1);
        let notes = NOTES.lock().unwrap().take().expect("notes").1;
        assert_eq!(notes.len(), 1);
        assert_eq!(notes[0].site.name, "test.dll!target");
    }
}

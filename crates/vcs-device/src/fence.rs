// Method places follow VIctory (GPL-3.0), crates/victory-gpu/src/fence.rs at 3126bff1;
// the rest is new.
//! Fences. On the console a fence's value lives in GPU-visible memory at an address the
//! title can ask for (`GetGpuAddressX`), write with a list's value writes, wait on with
//! memory waits and read with plain loads. Here the value lives in title memory of the
//! fence type (GPU-uncached, coherent: `mem` lands what the card writes there at once),
//! a queue's signal lands it when the queue passes it, and the CPU reads it from there.
//!
//! Events: a thread looks at the values with waiters every millisecond and sets the
//! events whose value was reached (`SetEventOnCompletion`); without an event the
//! caller's thread waits itself.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

use vcs_graph::FenceId;
use vcs_res::object::{self, E_INVALIDARG, FENCE, HRESULT, Iid, Object, S_OK, Table, This, guid};

use crate::memory::{self, MemType};

pub const FENCE_IIDS: [Iid; 5] = [
    guid(0x0a75_3dcf, 0xc4d8, 0x4b91, [0xad, 0xf6, 0xbe, 0x5a, 0x60, 0xd9, 0x5a, 0x76]),
    // ID3D12Fence1.
    guid(0x4336_85fe, 0xe22b, 0x4ca0, [0xa8, 0xdb, 0xb5, 0xb4, 0xf4, 0xdd, 0x0e, 0x4a]),
    vcs_res::format::PAGEABLE_IIDS[0],
    vcs_res::format::PAGEABLE_IIDS[1],
    vcs_res::format::PAGEABLE_IIDS[2],
];

#[repr(C)]
pub struct Fence {
    object: Object,
    /// Where the value lives (title memory, 8 bytes).
    pub value_at: u64,
    flags: u32,
    pub id: FenceId,
}

impl Drop for Fence {
    fn drop(&mut self) {
        memory::free(self.value_at, MemType::GpuUncached, 3, false, 8);
    }
}

pub fn fence<'a>(this: This) -> &'a Fence {
    // SAFETY: the title passes one of our fences.
    unsafe { &*this.cast::<Fence>() }
}

/// The value at `at`.
#[must_use]
pub fn value_at(at: u64) -> u64 {
    // SAFETY: a fence's value: 8 aligned bytes the fence keeps.
    unsafe { (at as *const u64).read_volatile() }
}

fn set_value(at: u64, value: u64) {
    // SAFETY: as in `value_at`.
    unsafe { (at as *mut u64).write_volatile(value) };
}

/// Device method `CreateFence(initial, flags, iid, out)`.
pub extern "system" fn create(_: This, initial: u64, flags: u32, iid: *const Iid, out: *mut This) -> HRESULT {
    let Some(value_at) = memory::alloc(8, MemType::GpuUncached, 3, false) else {
        return object::E_OUTOFMEMORY;
    };
    set_value(value_at, initial);
    let id = FenceId(crate::layer().registry.object_number(value_at as usize));
    if vcs_mem::traced::hits(value_at, 8) {
        tracing::info!(value_at = format_args!("{value_at:#x}"), ?id, initial, flags, "trace-addr device: a fence's value lives there");
    }
    let fence = Box::new(Fence {
        object: Object::new(&FUNCTIONS),
        value_at,
        flags,
        id,
    });
    object::hand_out(FENCE, fence, iid, &FENCE_IIDS, out)
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(FENCE, iid, object::is(iid, &FENCE_IIDS).then_some(this), out)
}

extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Fence>(this)
}

extern "system" fn completed(this: This) -> u64 {
    value_at(fence(this).value_at)
}

/// An event waiting for a value.
struct Waiter {
    /// Where the value lives.
    at: u64,
    wanted: u64,
    event: usize,
    since: Instant,
    /// When it was last said to be still waiting.
    told: Duration,
}

/// Events waiting for values.
static WAITERS: Mutex<Vec<Waiter>> = Mutex::new(Vec::new());
static WATCHING: AtomicBool = AtomicBool::new(false);

fn set_event(event: usize) {
    // SAFETY: the title passed an event handle.
    unsafe { windows_sys::Win32::System::Threading::SetEvent(event as _) };
}

/// Sets the events whose values were reached.
fn look() -> bool {
    let mut w = WAITERS.lock().unwrap_or_else(PoisonError::into_inner);
    w.retain_mut(|x| {
        let current = value_at(x.at);
        let reached = current >= x.wanted;
        if reached {
            set_event(x.event);
        } else if x.since.elapsed() >= x.told + Duration::from_secs(5) {
            // A title that waits with a time-out may end itself: say what it waited for.
            x.told = x.since.elapsed();
            tracing::warn!(wanted = x.wanted, current, waited = ?x.told, "a fence event is still waiting for its value");
        }
        !reached
    });
    !w.is_empty()
}

fn watch() {
    if WATCHING.swap(true, Ordering::AcqRel) {
        return;
    }
    let started = std::thread::Builder::new().name("vcstore-fence-events".into()).spawn(|| {
        loop {
            look();
            std::thread::sleep(Duration::from_millis(1));
        }
    });
    if let Err(e) = started {
        tracing::error!(%e, "no thread for fence events: they are set only when asked again");
        WATCHING.store(false, Ordering::Release);
    }
}

extern "system" fn set_event_on_completion(this: This, value: u64, event: *mut std::ffi::c_void) -> HRESULT {
    let _timed = crate::timing::Timed::new("fence SetEventOnCompletion");
    let at = fence(this).value_at;
    if value_at(at) >= value {
        if !event.is_null() {
            set_event(event as usize);
        }
        return S_OK;
    }
    if event.is_null() {
        return block_until(at, value);
    }
    WAITERS.lock().unwrap_or_else(PoisonError::into_inner).push(Waiter {
        at,
        wanted: value,
        event: event as usize,
        since: Instant::now(),
        told: Duration::ZERO,
    });
    watch();
    S_OK
}

/// The caller's thread waits for the value, as D3D12 has it (no time-out); it says so
/// every 5 s.
fn block_until(at: u64, value: u64) -> HRESULT {
    let start = Instant::now();
    let mut told = Duration::ZERO;
    while value_at(at) < value {
        std::thread::sleep(Duration::from_millis(1));
        let waited = start.elapsed();
        if waited >= told + Duration::from_secs(5) {
            told = waited;
            tracing::warn!(value, current = value_at(at), ?waited, "a blocking fence wait is still waiting");
        }
    }
    S_OK
}

/// The CPU's signal.
extern "system" fn signal(this: This, value: u64) -> HRESULT {
    if vcs_mem::traced::hits(fence(this).value_at, 8) {
        tracing::info!(value = format_args!("{value:#x}"), "trace-addr device: the CPU signals the traced fence");
    }
    set_value(fence(this).value_at, value);
    look();
    S_OK
}

extern "system" fn creation_flags(this: This) -> u32 {
    fence(this).flags
}

/// `GetGpuAddressX`: GPU addresses are CPU addresses.
extern "system" fn gpu_address(this: This) -> u64 {
    fence(this).value_at
}

/// `IUnknown` 3, object 4, device child 1, fence 3, fence 1 (2, a console one among them).
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<FENCE, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = completed as *const (); // 0x40 GetCompletedValue
    f[9] = set_event_on_completion as *const (); // 0x48
    f[10] = signal as *const (); // 0x50
    f[11] = creation_flags as *const (); // 0x58
    f[12] = gpu_address as *const (); // 0x60 GetGpuAddressX
    Table(f)
};
const _: () = assert!(object::slots(&FUNCTIONS) >= object::console_slots::FENCE);

/// A fence from a pointer the title passed, or `None` for null.
pub fn of(this: This) -> Option<&'static Fence> {
    (!this.is_null()).then(|| fence(this))
}

/// For queue methods given a null fence.
pub const NULL_FENCE: HRESULT = E_INVALIDARG;

#[cfg(test)]
mod tests {
    use super::*;

    fn call<F: Copy>(this: This, offset: usize) -> F {
        // SAFETY: one of our objects; its first field is its table, which has the slot.
        let f = unsafe { *(*this.cast::<*const *const ()>()).add(offset / 8) };
        // SAFETY: the caller names the slot's signature.
        unsafe { std::mem::transmute_copy(&f) }
    }

    /// The value lives at the fence's GPU address; a CPU signal moves it and sets the
    /// events waiting for it.
    #[test]
    fn values_live_at_the_gpu_address_and_set_events() {
        let mut f = std::ptr::null();
        assert_eq!(create(std::ptr::null(), 3, 0, &FENCE_IIDS[1], &mut f), S_OK);
        let at = call::<extern "system" fn(This) -> u64>(f, 0x60)(f);
        assert_eq!(value_at(at), 3);
        assert_eq!(call::<extern "system" fn(This) -> u64>(f, 0x40)(f), 3);
        // SAFETY: a fresh unnamed manual-reset event.
        let event = unsafe { windows_sys::Win32::System::Threading::CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) };
        assert_eq!(set_event_on_completion(f, 5, event), S_OK);
        assert_eq!(call::<extern "system" fn(This, u64) -> HRESULT>(f, 0x50)(f, 5), S_OK);
        // SAFETY: our event.
        let waited = unsafe { windows_sys::Win32::System::Threading::WaitForSingleObject(event, 2000) };
        assert_eq!(waited, 0, "set once the value was reached");
        assert_eq!(value_at(at), 5);
        assert_eq!(release(f), 0);
    }
}

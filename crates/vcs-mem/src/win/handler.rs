//! The fault handler: one vectored exception handler for `mem`'s guards and for the gaps
//! of mapping changes.
//!
//! On an access violation at an address:
//!
//! 1. **A gap** ([`super::gap`]): a change of mapping the HLE is making covers it. The
//!    thread waits until the change has ended, then makes the access again.
//! 2. **A read-only guard, on a write the page's own protection allows**: the handler
//!    gives the page its own protection back itself (from the lock-free table), notes the
//!    fault in [`SharedMem`]'s ring and makes the access again. No lock is taken: the
//!    submitting thread may hold `mem`'s core meanwhile.
//! 3. **A no-access guard** (bytes left on the card): only `mem`'s core can land them, so
//!    the handler waits for it ([`SharedMem::fault_now`]); its holders never wait for a
//!    title thread. A thread that holds the core itself is not made to wait for it.
//! 4. **Anything else**: if the page allows the access now (a change ended between the
//!    fault and this look), the access is made again; otherwise the fault is the title's
//!    own and goes to the next handler (the loader's crash report).

use std::sync::{Arc, Once, OnceLock};

use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
use windows_sys::Win32::System::Diagnostics::Debug::{
    AddVectoredExceptionHandler, EXCEPTION_POINTERS,
};

use super::gap::{self, Seen};
use super::guards::{Access, allows, protect, protection_now};
use super::table::{self, Entry};
use crate::guard::OS_PAGE;
use crate::shared::{SharedMem, held_here};

const CONTINUE_EXECUTION: i32 = -1;
const CONTINUE_SEARCH: i32 = 0;

static SINK: OnceLock<Arc<SharedMem>> = OnceLock::new();

/// Installs the handler, once.
pub fn install() {
    static INSTALL: Once = Once::new();
    // SAFETY: a handler that reads the exception record, the lock-free table, and waits.
    INSTALL.call_once(|| unsafe {
        AddVectoredExceptionHandler(1, Some(handler));
    });
}

/// The front that guard faults go to; once. False if one was set.
pub fn set_sink(shared: Arc<SharedMem>) -> bool {
    install();
    SINK.set(shared).is_ok()
}

/// What a guard of ours says of a fault at `at`: whether it was ours and is answered.
fn guard_fault(at: u64, access: Access) -> bool {
    let page = at & !(OS_PAGE - 1);
    loop {
        match table::get(page) {
            Entry::Free => return false,
            Entry::Opening(_) => std::thread::yield_now(),
            Entry::ReadOnly(own) => {
                if access != Access::Write || !allows(own, Access::Write) {
                    return false;
                }
                if !table::replace(page, Entry::ReadOnly(own), Entry::Opening(own)) {
                    continue;
                }
                protect(page, OS_PAGE, own);
                table::set(page, Entry::Free);
                if let Some(sink) = SINK.get()
                    && !sink.fault_seen(at, true)
                    && !held_here()
                {
                    sink.fault_now(at, true);
                }
                return true;
            }
            Entry::NoAccess(own) => {
                if !allows(own, access) || held_here() {
                    return false;
                }
                return SINK.get().is_some_and(|sink| sink.fault_now(at, access == Access::Write));
            }
        }
    }
}

unsafe extern "system" fn handler(info: *mut EXCEPTION_POINTERS) -> i32 {
    // SAFETY: the system passes a valid record for the exception.
    let record = unsafe { &*(*info).ExceptionRecord };
    if record.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS || record.NumberParameters < 2 {
        return CONTINUE_SEARCH;
    }
    let access = Access::from_code(record.ExceptionInformation[0]);
    let at = record.ExceptionInformation[1];
    if matches!(gap::wait_out(at), Seen::Waited) {
        return CONTINUE_EXECUTION;
    }
    if guard_fault(at as u64, access) {
        return CONTINUE_EXECUTION;
    }
    // A change of mapping, or a guard, may have ended between the fault and this look:
    // the page is there again, and the access is made again.
    if protection_now(at as u64).is_some_and(|p| allows(p, access)) {
        CONTINUE_EXECUTION
    } else {
        CONTINUE_SEARCH
    }
}

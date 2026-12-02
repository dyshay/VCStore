//! The sections' own writable views, for landings: a landing into a section's bytes goes
//! through the view the HLE keeps of the whole section (plain copies), not through the
//! title's view of it (the OS's copy, and our guards opened and put back around it).
//!
//! The window shows the same physical bytes as every title view of the section, so a run
//! written there is seen through all of them at once, with no system call, no change of
//! protection, and no page of the title opened meanwhile: a title store to a byte no run
//! covers stays, and a title write racing the landing still faults on our guard as it
//! would at any other time. Writes through the window are not the title's: no guard of
//! ours takes them, no write-watch reports them.
//!
//! The HLE registers each section's window when it makes the section ([`register`]) and
//! forgets it before it unmaps the window ([`forget`]). A landing holds the registry for
//! its copies ([`hold`]), so a section freed meanwhile waits in [`forget`] until the
//! copies are done: the window is never unmapped under them. The registry's lock is a
//! leaf: nothing else is waited for while it is held.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use crate::iface::SectionId;

/// A section's own writable view, as the HLE keeps it.
pub trait SectionWindow: Send + Sync {
    /// Where `len` bytes from `offset` in the section can be written with plain stores:
    /// all of them committed, in a view that stays mapped while the window is registered.
    /// `None` where it cannot say so (no view, a page not committed, past the end); the
    /// landing then goes through the title's view. Called with `mem`'s lock and the
    /// registry held: it may map the view once, never commit, never wait for `mem`.
    fn at(&self, offset: u64, len: u64) -> Option<usize>;
}

type Windows = BTreeMap<SectionId, Arc<dyn SectionWindow>>;

static WINDOWS: Mutex<Windows> = Mutex::new(BTreeMap::new());

fn lock() -> MutexGuard<'static, Windows> {
    WINDOWS.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Section `section` has `window` (its id as `mem` is told it).
pub fn register(section: SectionId, window: Arc<dyn SectionWindow>) {
    lock().insert(section, window);
}

/// Section `section`'s window is about to go: once this returns, no landing writes
/// through it.
pub fn forget(section: SectionId) {
    let gone = lock().remove(&section);
    // Dropped without the lock (it may be the last owner of the HLE's state).
    drop(gone);
}

/// The registry, held for a landing's copies.
pub struct Held(MutexGuard<'static, Windows>);

/// Holds the registry: no window registered now is unmapped until the result drops.
#[must_use]
pub fn hold() -> Held {
    Held(lock())
}

impl Held {
    /// [`SectionWindow::at`] of `section`'s window, if it has one.
    #[must_use]
    pub fn at(&self, section: SectionId, offset: u64, len: u64) -> Option<usize> {
        self.window(section)?.at(offset, len)
    }

    /// `section`'s window, if it has one: looked up once for a landing's runs into it.
    #[must_use]
    pub fn window(&self, section: SectionId) -> Option<&dyn SectionWindow> {
        self.0.get(&section).map(|w| &**w)
    }
}

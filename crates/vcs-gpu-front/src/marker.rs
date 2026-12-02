//! Draw markers, to name the work a hung card stopped at (`VCSTORE_DRAW_MARKERS=1`, off
//! by default; a diagnostic, read once).
//!
//! When on, every draw, dispatch and indirect execution the encoder records is described
//! in one line: its segment and index, the call with its counts, the title pipeline, the
//! host pipeline's shaders, and where each descriptor table and one-view root table was
//! bound (in place in the direct region, or a run of the ring, with the entries asked
//! and whether that count was exact). The line goes to the list as a marker just before
//! the call (the device-removed report prints the breadcrumb context strings around the
//! operation the card stopped at), the list is named after its segment, and the line is
//! kept by `vcs_gpu_back::removed::note`, which the report prints for each unfinished
//! list of that name. Costs a few string formats and two host calls per work.
//!
//! The note is built on the recording thread ([`start`], [`add`], [`take`]): one work is
//! recorded at a time on a thread.

use std::cell::RefCell;
use std::fmt::Write as _;
use std::sync::OnceLock;

use vcs_graph::SegmentId;

/// Whether `VCSTORE_DRAW_MARKERS` is `1`.
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VCSTORE_DRAW_MARKERS").is_some_and(|v| v == "1");
        if on {
            tracing::warn!("VCSTORE_DRAW_MARKERS: each work recorded is described in a marker for device-removed reports");
        }
        on
    })
}

/// The note of the work being recorded: the list's name and the text so far.
struct Note {
    list: String,
    text: String,
}

thread_local! {
    static NOTE: RefCell<Option<Note>> = const { RefCell::new(None) };
}

/// The name a list recording `segment` takes.
#[must_use]
pub fn list_name(segment: SegmentId) -> String {
    format!("s{}.{}.{}", segment.submission, segment.position, segment.part)
}

/// Starts the note of work `index` of `segment` (nothing when markers are off).
pub(crate) fn start(segment: SegmentId, index: usize) {
    if on() {
        begin(segment, index);
    }
}

/// [`start`] without the switch.
fn begin(segment: SegmentId, index: usize) {
    let list = list_name(segment);
    let text = format!("{list} #{index}");
    NOTE.with(|n| *n.borrow_mut() = Some(Note { list, text }));
}

/// Adds to the note of the work being recorded, if there is one.
pub(crate) fn add(f: impl FnOnce(&mut String)) {
    NOTE.with(|n| {
        if let Some(n) = n.borrow_mut().as_mut() {
            f(&mut n.text);
        }
    });
}

/// Ends the note: the list's name and the text, `op` appended. `None` when markers are
/// off or the note was taken already.
pub(crate) fn take(op: &dyn std::fmt::Debug) -> Option<(String, String)> {
    NOTE.with(|n| n.borrow_mut().take()).map(|mut n| {
        let _ = write!(n.text, " | {op:?}");
        (n.list, n.text)
    })
}

/// Drops the note of a work that was not recorded.
pub(crate) fn drop_note() {
    NOTE.with(|n| n.borrow_mut().take());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_note_names_its_list_and_collects_what_is_added() {
        let seg = SegmentId { submission: 14545, position: 2, part: 0 };
        // Nothing is kept without a note.
        add(|t| t.push_str(" lost"));
        assert!(take(&"op").is_none());
        begin(seg, 6);
        add(|t| t.push_str(" p17"));
        add(|t| t.push_str(" t1 ring@720901 n64~"));
        let (list, text) = take(&"DrawIndexed").expect("started");
        assert_eq!(list, "s14545.2.0");
        assert_eq!(text, "s14545.2.0 #6 p17 t1 ring@720901 n64~ | \"DrawIndexed\"");
        assert!(take(&"again").is_none(), "taken once");
        begin(seg, 7);
        drop_note();
        assert!(take(&"dropped").is_none());
    }
}

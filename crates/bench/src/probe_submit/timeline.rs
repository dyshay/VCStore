//! The card's time per frame, from the timestamps around each list. Pure.
//!
//! Frame `k` ends on the card where the last list tagged `k` ends; its card frame is
//! the time from the end of frame `k - 1` to there. Inside that window, **busy** is the
//! time at least one list (of any frame, on any queue) was running, and **idle** the
//! rest: the card had nothing to run, which here means it waited for the CPU (the
//! submitting thread, a translation, or a memory wait met on the CPU). **Queue time** is
//! the sum of the frame's own lists' durations (queues running at once both count).

/// One list on the card: its frame tag and its start and end, in ticks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub tag: u32,
    pub begin: u64,
    pub end: u64,
}

/// The card's side of one frame, in milliseconds.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CardFrame {
    pub tag: u32,
    pub frame_ms: f64,
    pub busy_ms: f64,
    pub idle_ms: f64,
    pub queue_ms: f64,
    pub lists: u32,
}

/// Merged busy intervals, sorted.
fn union(spans: &[Span]) -> Vec<(u64, u64)> {
    let mut v: Vec<(u64, u64)> = spans.iter().map(|s| (s.begin, s.end)).collect();
    v.sort_unstable();
    let mut out: Vec<(u64, u64)> = Vec::with_capacity(v.len());
    for (b, e) in v {
        match out.last_mut() {
            Some(last) if b <= last.1 => last.1 = last.1.max(e),
            _ => out.push((b, e)),
        }
    }
    out
}

/// Ticks of `merged` inside `[from, to)`.
fn covered(merged: &[(u64, u64)], from: u64, to: u64) -> u64 {
    let start = merged.partition_point(|&(_, e)| e <= from);
    let mut sum = 0;
    for &(b, e) in &merged[start..] {
        if b >= to {
            break;
        }
        sum += e.min(to) - b.max(from);
    }
    sum
}

/// The card's frames, for every tag present after the first (which has no start),
/// in tag order. `ticks_per_s` is the timestamps' frequency. Lists with no valid
/// timestamps (an end before the start, or zero) are left out.
#[must_use]
pub fn frames(spans: &[Span], ticks_per_s: u64) -> Vec<CardFrame> {
    let valid: Vec<Span> = spans.iter().copied().filter(|s| s.begin > 0 && s.end >= s.begin).collect();
    if valid.is_empty() || ticks_per_s == 0 {
        return Vec::new();
    }
    let merged = union(&valid);
    let mut by_tag: std::collections::BTreeMap<u32, Vec<Span>> = std::collections::BTreeMap::new();
    for s in &valid {
        by_tag.entry(s.tag).or_default().push(*s);
    }
    let ms = |t: u64| t as f64 * 1e3 / ticks_per_s as f64;
    let mut out = Vec::with_capacity(by_tag.len());
    let mut prev_end: Option<u64> = None;
    for (tag, own) in by_tag {
        let end = own.iter().map(|s| s.end).max().unwrap_or(0);
        let end = prev_end.map_or(end, |p| end.max(p));
        if let Some(p) = prev_end {
            let busy = covered(&merged, p, end);
            out.push(CardFrame {
                tag,
                frame_ms: ms(end - p),
                busy_ms: ms(busy),
                idle_ms: ms(end - p - busy),
                queue_ms: ms(own.iter().map(|s| s.end - s.begin).sum()),
                lists: own.len() as u32,
            });
        }
        prev_end = Some(end);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(tag: u32, begin: u64, end: u64) -> Span {
        Span { tag, begin, end }
    }

    #[test]
    fn busy_counts_overlapping_queues_once_and_idle_is_the_rest() {
        // 1,000 ticks a millisecond. Frame 0 ends at 10. Frame 1: two queues overlap
        // (12-20, 15-25), a gap, then 30-40: busy 13 + 10, idle 7 of 30.
        let spans = [s(0, 1, 10), s(1, 12, 20), s(1, 15, 25), s(1, 30, 40)];
        let f = frames(&spans, 1000);
        assert_eq!(f.len(), 1);
        let f = f[0];
        assert_eq!(f.tag, 1);
        assert!((f.frame_ms - 30.0).abs() < 1e-9);
        assert!((f.busy_ms - 23.0).abs() < 1e-9);
        assert!((f.idle_ms - 7.0).abs() < 1e-9);
        assert!((f.queue_ms - 28.0).abs() < 1e-9);
        assert_eq!(f.lists, 3);
    }

    #[test]
    fn a_list_of_the_next_frame_running_early_counts_where_it_runs() {
        // Frame 2's first list runs inside frame 1's window: busy there, not idle.
        let spans = [s(0, 1, 10), s(1, 10, 15), s(2, 15, 20), s(1, 20, 30), s(2, 30, 40)];
        let f = frames(&spans, 1000);
        assert_eq!(f.len(), 2);
        assert!((f[0].idle_ms).abs() < 1e-9, "frame 1's window is all busy");
        assert!((f[1].frame_ms - 10.0).abs() < 1e-9);
        assert!((f[1].queue_ms - 15.0).abs() < 1e-9);
    }

    #[test]
    fn invalid_timestamps_are_left_out() {
        assert!(frames(&[s(0, 0, 5)], 1000).is_empty());
        assert!(frames(&[s(0, 5, 4)], 1000).is_empty());
        assert!(frames(&[s(0, 1, 2)], 0).is_empty());
    }
}

//! The view copies' bookkeeping, on the CPU.

use super::*;

fn key(address: u64, width: u64, mips: u16, format: u32) -> Key {
    (address, 3, width, width as u32, 1, mips, format, 0x105)
}

fn never(_: u64) -> bool {
    false
}

fn mapped(spans: &[(u64, u64)]) -> Vec<bool> {
    vec![false; spans.len()]
}

/// A new description over another texture's bytes releases the old copy at the next
/// take, with another generation for its address and a tombstone; the same texture seen
/// another way (fewer mips, another format) keeps both.
#[test]
fn an_overlapping_description_retires_the_old_copy() {
    let now = Instant::now();
    let mut v = ViewCopies::new(None, false);
    let a = v.ask(key(0x10_0000, 256, 9, 28), 0x5_0000, now).id();
    let fewer = v.ask(key(0x10_0000, 256, 1, 28), 0x4_0000, now);
    let other_format = v.ask(key(0x10_0000, 256, 9, 29), 0x5_0000, now);
    assert!(matches!(fewer, Asked::New(_)) && matches!(other_format, Asked::New(_)));
    assert!({ v.settle(&never); v.take_doomed(now) }.is_empty(), "the same texture seen another way");
    assert_eq!(v.ask(key(0x10_0000, 256, 9, 28), 0x5_0000, now), Asked::Made { id: a, woke: false });
    // Another texture, starting inside the first one's bytes.
    assert_eq!(v.generation(0x10_0000), 0);
    let b = v.ask(key(0x12_0000, 128, 1, 28), 0x1_0000, now).id();
    let gone = { v.settle(&never); v.take_doomed(now) };
    let mut ids: Vec<u32> = gone.iter().map(|g| g.0.0).collect();
    ids.sort_unstable();
    assert_eq!(ids, vec![a.0, fewer.id().0, other_format.id().0]);
    assert!(gone.iter().all(|g| g.1 == Why::Overlap && g.2 == 0x10_0000));
    assert_ne!(v.generation(0x10_0000), 0, "views of the address made again");
    assert!(!v.live(&key(0x10_0000, 256, 9, 28)));
    assert!(v.live(&key(0x12_0000, 128, 1, 28)));
    let c = v.counters();
    assert_eq!((c.live, c.live_bytes, c.released), (1, 0x1_0000, [3, 0, 0, 0]));
    // Bytes that do not overlap: nothing released.
    v.ask(key(0x13_0000, 128, 1, 28), 0x1_0000, now);
    assert!({ v.settle(&never); v.take_doomed(now) }.is_empty());
    let _ = b;
}

/// A description released for another texture and asked for again soon is kept with it:
/// no release and remake at every check.
#[test]
fn two_textures_used_together_are_kept_together() {
    let now = Instant::now();
    let mut v = ViewCopies::new(None, false);
    let (large, small) = (key(0x20_0000, 256, 1, 28), key(0x20_0000, 64, 1, 28));
    v.ask(large, 0x4_0000, now);
    v.ask(small, 0x4000, now);
    assert_eq!({ v.settle(&never); v.take_doomed(now) }.len(), 1, "the large one released for the small one");
    let generation = v.generation(0x20_0000);
    v.ask(large, 0x4_0000, now);
    assert!({ v.settle(&never); v.take_doomed(now) }.is_empty(), "the large one again: kept with the small one");
    assert_eq!(v.counters().revived, 1);
    for _ in 0..3 {
        v.ask(small, 0x4000, now);
        v.ask(large, 0x4_0000, now);
        assert!({ v.settle(&never); v.take_doomed(now) }.is_empty());
    }
    assert_eq!(v.generation(0x20_0000), generation);
    // Long after, the tombstone is gone: a release again.
    let (first, second) = (key(0x30_0000, 256, 1, 28), key(0x30_0000, 64, 1, 28));
    v.ask(first, 0x4_0000, now);
    v.ask(second, 0x4000, now);
    assert_eq!({ v.settle(&never); v.take_doomed(now) }.len(), 1);
    v.ask(first, 0x4_0000, now + TOMBSTONE_FOR + Duration::from_secs(1));
    assert_eq!({ v.settle(&never); v.take_doomed(now) }.len(), 1, "the second released for the first");
}

/// A copy another texture's description overlaps is released only once no direct slot
/// names its address: a slot naming it may still be drawn.
#[test]
fn a_superseded_copy_waits_for_no_direct_slot_to_name_it() {
    let now = Instant::now();
    let mut v = ViewCopies::new(None, false);
    let old = v.ask(key(0x70_0000, 256, 1, 28), 0x4_0000, now).id();
    v.ask(key(0x71_0000, 64, 1, 28), 0x4000, now);
    let named = std::cell::Cell::new(true);
    let referenced = |a: u64| a == 0x70_0000 && named.get();
    for _ in 0..3 {
        v.settle(&referenced);
        assert!(v.take_doomed(now).is_empty(), "a direct slot names it");
    }
    assert_eq!(v.counters().superseded_kept, 1);
    named.set(false);
    v.settle(&referenced);
    assert_eq!(v.take_doomed(now).iter().map(|g| (g.0, g.1)).collect::<Vec<_>>(), vec![(old, Why::Overlap)]);
    assert_eq!(v.counters().superseded_kept, 0);
}

/// Superseded copies are looked at a slice at a time, in turn: each is released within a
/// few turns once no slot names it.
#[test]
fn superseded_copies_are_looked_at_a_slice_at_a_time() {
    let now = Instant::now();
    let mut v = ViewCopies::new(None, false);
    let n = SWEEP as u64 + 100;
    for k in 0..n {
        let at = 0x1000_0000 + k * 0x10_0000;
        v.ask(key(at, 256, 1, 28), 0x4_0000, now);
        v.ask(key(at + 0x1_0000, 64, 1, 28), 0x4000, now);
    }
    let named = std::cell::Cell::new(true);
    let referenced = |_: u64| named.get();
    v.settle(&referenced);
    assert_eq!(v.counters().superseded_kept, n);
    named.set(false);
    v.settle(&referenced);
    assert_eq!(v.take_doomed(now).len(), SWEEP, "one slice");
    v.settle(&referenced);
    assert_eq!(v.take_doomed(now).len(), 100, "the rest at the next turn");
    assert_eq!(v.counters().superseded_kept, 0);
}

/// Unmapped copies and copies under a new title texture are released; the sweep goes
/// round all copies, a few at a time.
#[test]
fn unmapped_copies_and_copies_under_a_title_texture_are_released() {
    let now = Instant::now();
    let mut v = ViewCopies::new(None, false);
    let n = SWEEP as u64 * 2 + 7;
    for k in 0..n {
        v.ask(key(0x100_0000 + k * 0x1_0000, 64, 1, 28), 0x4000, now);
    }
    let mut asked = 0usize;
    let mut unmapped = |spans: &[(u64, u64)]| {
        asked += spans.len();
        spans.iter().map(|s| s.0 == 0x100_0000 + 5 * 0x1_0000).collect()
    };
    for _ in 0..3 {
        v.sweep(now, &mut unmapped);
    }
    // Two sweeps and the 7 left, then round from the first again.
    assert_eq!(asked, 3 * SWEEP, "a sweep at a time");
    assert!(n < 3 * SWEEP as u64);
    v.title_textures(&[(0x100_0000 + 9 * 0x1_0000 + 0x100, 0x100_0000 + 9 * 0x1_0000 + 0x200)], &|a| a == 0x100_0000 + 9 * 0x1_0000);
    v.title_textures(&[(0x100_0000 + 10 * 0x1_0000, 0x100_0000 + 11 * 0x1_0000)], &never);
    let gone = { v.settle(&never); v.take_doomed(now) };
    assert_eq!(gone.iter().map(|g| (g.1, g.2)).collect::<Vec<_>>(), vec![(Why::Unmapped, 0x100_0000 + 5 * 0x1_0000), (Why::TitleResource, 0x100_0000 + 9 * 0x1_0000)]);
    assert_eq!(v.counters().released, [0, 1, 1, 0]);
}

/// With idle copies on: a copy no table named lately goes idle, whether a direct slot names
/// it or not; naming it again wakes it.
#[test]
fn copies_named_by_nothing_go_idle_and_wake_when_named() {
    let now = Instant::now();
    let mut v = ViewCopies::new(Some(IDLE_AFTER), false);
    let a = v.ask(key(0x40_0000, 64, 1, 28), 0x4000, now).id();
    let b = v.ask(key(0x50_0000, 64, 1, 28), 0x4000, now).id();
    let (slept, woke) = v.sweep(now + Duration::from_millis(100), &mut mapped);
    assert!(slept.is_empty() && woke.is_empty(), "named lately");
    let later = now + IDLE_AFTER + Duration::from_millis(1);
    let (slept, _) = v.sweep(later, &mut mapped);
    assert_eq!(slept, vec![a, b]);
    assert_eq!(v.counters().idle, 2);
    assert_eq!(v.named(&[0x40_0000, 0x50_0000], later), vec![a, b]);
    assert_eq!(v.counters().idle, 0);
    v.named(&[0x50_0000], later + IDLE_AFTER * 2);
    let (slept, _) = v.sweep(later + IDLE_AFTER * 2, &mut mapped);
    assert_eq!(slept, vec![a]);
    assert_eq!(v.ask(key(0x40_0000, 64, 1, 28), 0x4000, later), Asked::Made { id: a, woke: true });
    assert_eq!(v.counters().woken, 3);
    // Off: nothing goes idle.
    let mut off = ViewCopies::new(None, false);
    off.ask(key(0x40_0000, 64, 1, 28), 0x4000, now);
    assert_eq!(off.sweep(later + IDLE_AFTER * 9, &mut mapped), (vec![], vec![]));
    let _ = b;
}

/// Over the cap, idle copies are released, the longest idle first, until the rest fit;
/// copies in use never are.
#[test]
fn over_the_cap_the_longest_idle_go_first() {
    let now = Instant::now();
    let mut v = ViewCopies::new(Some(IDLE_AFTER), true);
    let mut ids = Vec::new();
    for k in 0..4u64 {
        ids.push(v.ask(key(0x60_0000 + k * 0x10_0000, 64, 1, 28), 1 << 20, now + Duration::from_millis(k)).id());
    }
    let late = now + IDLE_AFTER * 4;
    // The last one is in use.
    v.named(&[0x60_0000 + 3 * 0x10_0000], late);
    v.sweep(late, &mut mapped);
    assert_eq!(v.counters().idle, 3);
    // 4 MiB live, all the card uses: a cap of 2 MiB.
    v.set_budget(HEADROOM + (2 << 20), 4 << 20);
    assert_eq!(v.counters().cap, 2 << 20);
    // The oldest is named by a direct slot since it went idle: never released.
    let oldest = 0x60_0000;
    v.over_cap(&|a| a == oldest);
    let gone = v.take_doomed(late);
    assert_eq!(gone.iter().map(|g| g.0).collect::<Vec<_>>(), vec![ids[1], ids[2]]);
    // Without that slot (a fresh set of copies, same story): the longest idle first.
    let mut v = ViewCopies::new(Some(IDLE_AFTER), true);
    let mut ids = Vec::new();
    for k in 0..4u64 {
        ids.push(v.ask(key(0x60_0000 + k * 0x10_0000, 64, 1, 28), 1 << 20, now + Duration::from_millis(k)).id());
    }
    v.named(&[0x60_0000 + 3 * 0x10_0000], late);
    v.sweep(late, &mut mapped);
    v.set_budget(HEADROOM + (2 << 20), 4 << 20);
    v.over_cap(&never);
    let gone = v.take_doomed(late);
    assert_eq!(gone.iter().map(|g| (g.0, g.1)).collect::<Vec<_>>(), vec![(ids[0], Why::Lru), (ids[1], Why::Lru)]);
    assert_eq!(v.counters().live_bytes, 2 << 20);
    v.over_cap(&never);
    assert!(v.take_doomed(late).is_empty(), "under the cap");
    // Without the LRU, nothing.
    let mut off = ViewCopies::new(Some(IDLE_AFTER), false);
    off.ask(key(0x60_0000, 64, 1, 28), 1 << 30, now);
    off.sweep(late, &mut mapped);
    off.set_budget(HEADROOM + 1, 1 << 30);
    off.over_cap(&never);
    assert!(off.take_doomed(late).is_empty());
}

/// A released host texture is kept while a list opened before the release is not
/// executed (it may hold a table naming it), then until every queue passed the marks
/// taken once it was; dropping a list without executing it counts as done.
#[test]
fn a_release_waits_for_the_open_lists_then_for_the_fences() {
    let lists = Lists::default();
    let completed = std::cell::Cell::new(0u64);
    let signalled = std::cell::Cell::new(5u64);
    let marks = || vec![(HostFenceId(0), signalled.get())];
    let done = |_: HostFenceId| completed.get();
    let mut r: Releases<&str> = Releases::default();
    let recorded = lists.open();
    let other = lists.open();
    r.release("copy", lists.now());
    let after = lists.open();
    assert_eq!(r.pump(lists.oldest(), &marks, &done), 0);
    assert_eq!(r.held(), (1, 0), "a list opened before the release is not executed");
    drop(other);
    completed.set(100);
    assert_eq!(r.pump(lists.oldest(), &marks, &done), 0);
    assert_eq!(r.held(), (1, 0), "still one");
    // The recorded list is executed: its queue signals 6 for it.
    signalled.set(6);
    completed.set(5);
    drop(recorded);
    assert_eq!(r.pump(lists.oldest(), &marks, &done), 0, "the queue has not passed 6");
    assert_eq!(r.held(), (0, 1), "a list opened after the release does not hold it");
    completed.set(6);
    assert_eq!(r.pump(lists.oldest(), &marks, &done), 1);
    assert_eq!(r.held(), (0, 0));
    drop(after);
}

/// What `sweep_spans` says the next sweep asks of is what it asks of, round after round;
/// none while no sweep is due.
#[test]
fn sweep_spans_are_what_the_next_sweep_asks() {
    let now = Instant::now();
    let mut v = ViewCopies::new(None, false);
    for k in 0..SWEEP as u64 * 2 + 7 {
        v.ask(key(0x100_0000 + k * 0x1_0000, 64, 1, 28), 0x4000 + k, now);
    }
    let mut at = now;
    for _ in 0..5 {
        let said = v.sweep_spans(at).expect("a sweep is due");
        assert!(v.sweep_due(at));
        assert_eq!(v.sweep_spans(at), None, "no sweep due right after one");
        let mut asked = Vec::new();
        v.sweep(at, &mut |spans: &[(u64, u64)]| {
            asked.extend_from_slice(spans);
            vec![false; spans.len()]
        });
        assert_eq!(said, asked);
        at += SWEEP_EVERY;
    }
}

use super::*;
use crate::decode::{BufferView, Dim, ImageView, Sel};
use crate::host::{FakeHost, Made};
use crate::interp::{FakeTitle, PAGE};

const BASE: u64 = 0x40_0000;

fn buffer(address: u64) -> [u32; 8] {
    let w = BufferView {
        address,
        stride: 16,
        records: 64,
        swizzle: Sel::XYZW,
        format: 77,
        index_stride: 0,
        add_tid: false,
        swizzle_enable: 0,
        oob_select: 0,
    }
    .encode();
    [w[0], w[1], w[2], w[3], 0, 0, 0, 0]
}

fn image(address: u64) -> [u32; 8] {
    ImageView {
        address,
        dim: Dim::D2,
        width: 256,
        height: 128,
        depth: 1,
        base_array: 0,
        format: 56,
        swizzle: Sel::XYZW,
        base_level: 0,
        last_level: 8,
        tiling: 27,
        min_lod: 0,
        bc_swizzle: 0,
        rest: [0; 3],
    }
    .encode()
}

/// The usage a direct slot of these words is made with: raw for a buffer.
fn direct_usage(words: [u32; 8]) -> Usage {
    if matches!(decode_view(words), Ok(View::Buffer(_))) { Usage::SrvRaw } else { Usage::Srv }
}

/// What a visible slot should show for these words used as `usage`.
fn expected(words: [u32; 8], usage: Usage) -> Option<Made> {
    match decode_view(words) {
        Ok(View::Null) | Err(_) => None,
        Ok(view) => Some(Made {
            view,
            usage,
            generation: 0,
        }),
    }
}

struct World {
    title: FakeTitle,
    host: FakeHost,
    heap: DescHeap,
    id: HeapId,
}

/// A visible heap of 64 views (direct 16, guard 16, ring 17..63, null 63) and a title heap of
/// `slots` slots at `BASE`, bound.
fn world(slots: u32, staging: u32) -> World {
    let mut title = FakeTitle::new();
    title.map(BASE..BASE + u64::from(slots) * VIEW_SLOT_BYTES);
    let mut host = FakeHost::new(64, staging);
    let mut heap = DescHeap::new(Layout::new(64, 16).unwrap(), &mut host);
    let id = heap.register(TitleHeap { base: BASE, slots });
    heap.set_direct(Some(id));
    World {
        title,
        host,
        heap,
        id,
    }
}

impl World {
    fn put(&mut self, slot: u32, words: [u32; 8]) {
        self.title
            .write_words(BASE + u64::from(slot) * VIEW_SLOT_BYTES, &words);
    }

    fn check(&mut self) -> CheckReport {
        self.heap
            .check_at_submission(&mut self.title, &mut self.host)
    }

    fn table(&mut self, first: u32, usages: &[Usage], fence: u64) -> Result<Bound, DescError> {
        let at = BASE + u64::from(first) * VIEW_SLOT_BYTES;
        self.heap
            .table(self.id, at, usages, Fence(fence), &mut self.host)
    }
}

#[test]
fn layout_regions() {
    let l = Layout::new(Layout::NVIDIA_VIEWS, Layout::DIRECT_DEFAULT).unwrap();
    assert_eq!(l.null_slot(), 999_999);
    assert_eq!(l.guard(), 720_896);
    assert_eq!(l.ring(), 720_897..999_999);
    assert_eq!(l.ring().len(), 279_102);
    assert_eq!(Layout::new(10, 8), Err(LayoutError::NoRing));
    assert!(Layout::new(10, 7).is_ok());
    assert!(l.own().is_empty());
}

#[test]
fn own_slots_come_off_the_rings_end_and_keep_null_and_guard() {
    let l = Layout::with_own(Layout::NVIDIA_VIEWS, Layout::DIRECT_DEFAULT, Layout::OWN_DEFAULT).unwrap();
    assert_eq!(l.null_slot(), 999_999);
    assert_eq!(l.guard(), 720_896);
    assert_eq!(l.own(), 999_743..999_999);
    assert_eq!(l.ring(), 720_897..999_743);
    // A ring of one slot at least stays.
    assert!(Layout::with_own(10, 4, 3).is_ok());
    assert_eq!(Layout::with_own(10, 4, 4), Err(LayoutError::NoRing));
}

#[test]
fn null_and_guard_slots_are_written_at_start() {
    let w = world(8, 8);
    assert_eq!(w.host.at(63), Some(None));
    assert_eq!(w.host.at(16), Some(None));
}

#[test]
fn the_guard_is_never_given_to_a_table_and_stays_null() {
    // The translator clamps a computed whole-heap index to the guard: it must read null
    // whatever the ring holds.
    let mut w = world(24, 64);
    for s in 0..24 {
        w.put(s, buffer(0x1000 * u64::from(s + 1)));
    }
    w.check();
    for fence in 1..=40u64 {
        match w.table(fence as u32 % 20, &[Usage::Uav; 5], fence) {
            Ok(Bound::Ring(at)) => assert!(at > 16 && at + 5 <= 63, "{at}"),
            Ok(Bound::Direct(_)) => unreachable!(),
            Err(DescError::RingFull { wait_for }) => w.heap.retire(wait_for),
            Err(e) => panic!("{e:?}"),
        }
        assert_eq!(w.host.at(16), Some(None));
    }
    // A direct heap rebound keeps it null too.
    w.heap.set_direct(None);
    w.check();
    assert_eq!(w.host.at(16), Some(None));
}

#[test]
fn a_resource_placed_again_makes_its_direct_slots_again() {
    let mut w = world(24, 32);
    w.put(1, buffer(0x1_0000));
    w.put(2, image(0x1_0000));
    w.put(3, buffer(0x2_0000));
    w.check();
    assert_eq!(w.host.at(1).unwrap().unwrap().generation, 0);
    let made = w.host.made;
    // The core places a new resource over 0x1_0000..0x1_8000: new generation, then the call.
    w.host.generation = 1;
    assert_eq!(w.heap.resource_moved(0x1_0000..0x1_8000), 2);
    // Nothing happens until the check that precedes the next submission.
    assert_eq!(w.host.at(1).unwrap().unwrap().generation, 0);
    w.check();
    assert_eq!(w.host.at(1).unwrap().unwrap().generation, 1);
    assert_eq!(w.host.at(2).unwrap().unwrap().generation, 1);
    // The slot naming another resource keeps its view.
    assert_eq!(w.host.at(3).unwrap().unwrap().generation, 0);
    assert_eq!(w.host.made, made + 2);
    assert_eq!(w.heap.counters().moved, 2);
    // A slot rewritten to name another address is no longer found by the old one.
    w.put(1, buffer(0x9_0000));
    w.check();
    assert_eq!(w.heap.resource_moved(0x1_0000..0x1_0001), 1);
    assert_eq!(w.heap.resource_moved(0x9_0000..0x9_0001), 1);
    // Nothing names an empty range or a range nothing views.
    assert_eq!(w.heap.resource_moved(0x5_0000..0x6_0000), 0);
    assert_eq!(w.heap.resource_moved(0x1_0000..0x1_0000), 0);
}

#[test]
fn first_check_places_every_direct_slot() {
    let mut w = world(24, 32);
    w.put(0, buffer(0x1000));
    w.put(3, image(0x20_0000));
    let mut bad = buffer(0x2000);
    bad[3] = bad[3] & 0x0FFF_FFFF | 5 << 28;
    w.put(4, bad);
    w.put(20, image(0x30_0000));
    let r = w.check();
    assert_eq!(r.read, 24);
    assert_eq!(r.invalid, 1);
    assert_eq!(w.host.at(0), Some(expected(buffer(0x1000), Usage::SrvRaw)));
    assert_eq!(w.host.at(3), Some(expected(image(0x20_0000), Usage::Srv)));
    assert_eq!(w.host.at(4), Some(None));
    assert_eq!(w.host.at(1), Some(None));
    // Direct slots past the title heap's end are null too.
    assert_eq!(w.host.at(15), Some(None));
    // Slot 20 is past the direct region: counted, never placed.
    assert_eq!(w.heap.counters().beyond_direct, 1);
    assert_eq!(w.host.at(20), None);
}

/// The direct region's buffer slots are raw views (translated shaders read buffers as
/// bytes); image slots are shader-resource views.
#[test]
fn direct_buffer_slots_are_raw_views() {
    let mut w = world(24, 32);
    w.put(0, buffer(0x1000));
    w.put(3, image(0x20_0000));
    w.check();
    assert_eq!(w.host.at(0), Some(expected(buffer(0x1000), Usage::SrvRaw)));
    assert_eq!(w.host.at(3), Some(expected(image(0x20_0000), Usage::Srv)));
}

/// A slot a shader writes through is made again, at the next check, as a read-write view
/// (raw for a buffer), and stays so.
#[test]
fn a_slot_written_through_becomes_a_read_write_view() {
    let mut w = world(24, 32);
    w.put(0, buffer(0x1000));
    w.put(3, image(0x20_0000));
    w.check();
    assert!(w.heap.writable(3) && w.heap.writable(0));
    assert!(!w.heap.writable(3), "once");
    w.check();
    assert_eq!(w.host.at(3), Some(expected(image(0x20_0000), Usage::Uav)));
    assert_eq!(w.host.at(0), Some(expected(buffer(0x1000), Usage::UavRaw)));
}

#[test]
fn only_written_pages_are_read_again() {
    // 4096 slots: two 64 KiB pages.
    let mut w = world(4096, 32);
    w.check();
    let pages = PAGE / VIEW_SLOT_BYTES;
    w.put(2100, buffer(0x5000));
    let r = w.check();
    assert_eq!(r.read, pages);
    assert_eq!(r.changed, 1);
    // Nothing written: nothing read.
    assert_eq!(w.check().read, 0);
    // A direct slot written is placed again.
    w.put(5, image(0x9000_0000));
    w.check();
    assert_eq!(w.host.at(5), Some(expected(image(0x9000_0000), Usage::Srv)));
    w.put(5, [0; 8]);
    w.check();
    assert_eq!(w.host.at(5), Some(None));
}

#[test]
fn unreadable_slots_read_null() {
    let mut w = world(4096, 32);
    w.put(3, buffer(0x1000));
    w.check();
    assert_eq!(w.host.at(3), Some(expected(buffer(0x1000), Usage::SrvRaw)));
    w.title.unmap(BASE..BASE + PAGE);
    w.check();
    assert_eq!(w.host.at(3), Some(None));
    assert_eq!(w.heap.counters().unreadable, PAGE / VIEW_SLOT_BYTES);
}

#[test]
fn tables_of_shader_resources_in_the_direct_region_bind_in_place() {
    let mut w = world(24, 32);
    w.put(2, image(0x1_0000));
    w.check();
    assert_eq!(w.table(2, &[Usage::Srv; 4], 1), Ok(Bound::Direct(2)));
    assert_eq!(w.heap.counters().tables_in_place, 1);
    // Past the direct region, or another usage: the ring.
    assert!(matches!(
        w.table(14, &[Usage::Srv; 4], 1),
        Ok(Bound::Ring(_))
    ));
    assert!(matches!(
        w.table(2, &[Usage::Uav; 1], 1),
        Ok(Bound::Ring(_))
    ));
    // An empty table reads the null slot.
    assert_eq!(w.table(2, &[], 1), Ok(Bound::Direct(63)));
}

#[test]
fn ring_tables_hold_their_entries_and_are_reused() {
    let mut w = world(24, 32);
    w.put(2, image(0x1_0000));
    w.put(3, buffer(0x2000));
    w.check();
    let usages = [Usage::Uav, Usage::UavRaw, Usage::Srv];
    let Ok(Bound::Ring(at)) = w.table(2, &usages, 1) else {
        panic!("not in the ring")
    };
    assert_eq!(w.host.at(at), Some(expected(image(0x1_0000), Usage::Uav)));
    assert_eq!(
        w.host.at(at + 1),
        Some(expected(buffer(0x2000), Usage::UavRaw))
    );
    assert_eq!(w.host.at(at + 2), Some(None));
    // Same entries, same frame: the same run.
    assert_eq!(w.table(2, &usages, 2), Ok(Bound::Ring(at)));
    assert_eq!(w.heap.counters().tables_reused, 1);
    // An entry changed: a new run, and the old one keeps what it had.
    w.put(3, buffer(0x3000));
    w.check();
    let Ok(Bound::Ring(at2)) = w.table(2, &usages, 3) else {
        panic!("not in the ring")
    };
    assert_ne!(at, at2);
    assert_eq!(
        w.host.at(at + 1),
        Some(expected(buffer(0x2000), Usage::UavRaw))
    );
    assert_eq!(
        w.host.at(at2 + 1),
        Some(expected(buffer(0x3000), Usage::UavRaw))
    );
}

#[test]
fn tables_older_than_the_ring_frames_are_made_again() {
    let mut w = world(24, 32);
    w.put(2, image(0x1_0000));
    w.check();
    w.heap.begin_frame(1);
    let first = w.table(2, &[Usage::Uav], 1).unwrap();
    w.heap.begin_frame(1 + RING_FRAMES);
    let again = w.table(2, &[Usage::Uav], 2).unwrap();
    assert_ne!(first, again);
    assert_eq!(w.heap.counters().tables_made, 2);
}

#[test]
fn another_generation_is_another_table() {
    let mut w = world(24, 32);
    w.put(2, image(0x1_0000));
    w.check();
    let a = w.table(2, &[Usage::Uav], 1).unwrap();
    w.host.generation = 1;
    let b = w.table(2, &[Usage::Uav], 1).unwrap();
    assert_ne!(a, b);
    assert_eq!(w.host.at(b.first()).unwrap().unwrap().generation, 1);
}

#[test]
fn entries_past_the_heap_read_null() {
    let mut w = world(24, 32);
    w.put(23, buffer(0x1000));
    w.check();
    let Ok(Bound::Ring(at)) = w.table(23, &[Usage::Cbv; 3], 1) else {
        panic!("not in the ring")
    };
    assert_eq!(w.host.at(at), Some(expected(buffer(0x1000), Usage::Cbv)));
    assert_eq!(w.host.at(at + 1), Some(None));
    assert_eq!(w.heap.counters().entries_past_end, 2);
    assert_eq!(
        w.table(24, &[Usage::Cbv], 1),
        Err(DescError::NotInHeap(BASE + 24 * 32))
    );
    assert_eq!(
        w.heap
            .table(w.id, BASE + 4, &[Usage::Cbv], Fence(1), &mut w.host),
        Err(DescError::Misaligned(BASE + 4))
    );
}

#[test]
fn a_full_ring_says_what_to_wait_for_and_never_overwrites() {
    // 16 direct views and 21 table views in one frame: staging for all of them.
    let mut w = world(24, 64);
    for s in 0..24 {
        w.put(s, buffer(0x1000 * u64::from(s + 1)));
    }
    w.check();
    // The ring has 47 slots: two tables of 20 fit, a third does not.
    let a = w.table(0, &[Usage::Uav; 20], 1).unwrap();
    let b = w.table(1, &[Usage::Uav; 20], 2).unwrap();
    assert_eq!(
        w.table(2, &[Usage::Uav; 20], 3),
        Err(DescError::RingFull { wait_for: Fence(1) })
    );
    assert_eq!(w.heap.counters().ring_stalls, 1);
    for k in 0..20 {
        assert_eq!(
            w.host.at(a.first() + k),
            Some(expected(buffer(0x1000 * u64::from(k + 1)), Usage::Uav))
        );
        assert_eq!(
            w.host.at(b.first() + k),
            Some(expected(buffer(0x1000 * u64::from(k + 2)), Usage::Uav))
        );
    }
    // Waiting for fence 1 frees the first table only.
    let mut waited = Vec::new();
    let c = w
        .heap
        .table_or_wait(
            w.id,
            BASE + 2 * 32,
            &[Usage::Uav; 20],
            Fence(3),
            &mut w.host,
            &mut |f| {
                waited.push(f);
                f
            },
        )
        .unwrap();
    assert_eq!(waited, vec![Fence(1)]);
    assert_eq!(c.first(), a.first());
    for k in 0..20 {
        assert_eq!(
            w.host.at(b.first() + k),
            Some(expected(buffer(0x1000 * u64::from(k + 2)), Usage::Uav))
        );
    }
    // A table longer than the ring is refused outright.
    assert_eq!(
        w.table(0, &[Usage::Uav; 48], 4),
        Err(DescError::TableTooLarge(48))
    );
}

#[test]
fn a_wait_that_falls_short_returns_the_full_ring() {
    let mut w = world(24, 32);
    w.put(0, buffer(0x1000));
    w.check();
    w.table(0, &[Usage::Uav; 40], 5).unwrap();
    let r = w.heap.table_or_wait(
        w.id,
        BASE,
        &[Usage::Uav; 8],
        Fence(6),
        &mut w.host,
        &mut |_| Fence(4),
    );
    assert_eq!(r, Err(DescError::RingFull { wait_for: Fence(5) }));
}

#[test]
fn a_view_that_cannot_be_made_reads_null_and_is_counted() {
    let mut w = world(24, 32);
    w.host.refuse_address = Some(0x7000);
    w.put(1, buffer(0x7000));
    w.check();
    assert_eq!(w.host.at(1), Some(None));
    assert_eq!(w.heap.counters().no_view, 1);
}

#[test]
fn rebinding_the_direct_heap_places_the_other_heap() {
    let mut w = world(24, 32);
    w.put(0, buffer(0x1000));
    w.check();
    let other_base = 0x80_0000;
    w.title.map(other_base..other_base + 8 * 32);
    w.title.write_words(other_base, &image(0x5_0000));
    let other = w.heap.register(TitleHeap {
        base: other_base,
        slots: 8,
    });
    w.heap.set_direct(Some(other));
    w.check();
    assert_eq!(w.host.at(0), Some(expected(image(0x5_0000), Usage::Srv)));
    assert_eq!(w.host.at(9), Some(None));
    // The first heap's tables still come from its own slots, through the ring.
    assert!(matches!(w.table(0, &[Usage::Srv], 1), Ok(Bound::Ring(_))));
}

#[test]
fn random_load_never_shows_a_wrong_view() {
    // Title writes, checks, tables and retirements in a random order; after every step,
    // each live table and each direct slot shows exactly what was checked for it.
    // Staging holds every distinct view of the load (6 buffers and 6 images, 4 usages),
    // so no slot is left null for want of a staging slot.
    let mut w = world(40, 64);
    let mut seed = 7u64;
    let mut rnd = || {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        seed >> 33
    };
    let mut fence = 1u64;
    let mut done = 0u64;
    let mut frame = 0u64;
    // (first slot, expected entries, last fence that used it)
    let mut live: Vec<(u32, Vec<Option<Made>>, u64)> = Vec::new();
    let usages = [Usage::Srv, Usage::Uav, Usage::Cbv, Usage::SrvRaw];
    w.check();
    for _ in 0..5_000 {
        match rnd() % 8 {
            0 | 1 => {
                let slot = (rnd() % 40) as u32;
                let words = match rnd() % 4 {
                    0 => [0; 8],
                    1 => buffer(0x1000 * (rnd() % 6 + 1)),
                    2 => image(0x1_0000 * (rnd() % 6 + 1)),
                    _ => {
                        let mut b = buffer(0x1000);
                        b[3] |= 0x7 << 28; // not a descriptor
                        b
                    }
                };
                w.put(slot, words);
            }
            2 => {
                w.check();
                let reg = w.heap.heaps[0].as_ref().unwrap();
                for i in 0..16u32 {
                    assert_eq!(
                        w.host.at(i),
                        Some(expected(reg.shadow[i as usize], direct_usage(reg.shadow[i as usize]))),
                        "direct slot {i}"
                    );
                }
            }
            3 | 4 => {
                let first = (rnd() % 40) as u32;
                let n = 1 + (rnd() % 10) as usize;
                let u: Vec<Usage> = (0..n).map(|_| usages[(rnd() % 4) as usize]).collect();
                match w.table(first, &u, fence) {
                    Ok(Bound::Ring(at)) => {
                        let reg = w.heap.heaps[0].as_ref().unwrap();
                        let want: Vec<Option<Made>> = (0..n)
                            .map(|k| {
                                reg.shadow
                                    .get(first as usize + k)
                                    .and_then(|s| expected(*s, u[k]))
                            })
                            .collect();
                        live.push((at, want, fence));
                    }
                    Ok(Bound::Direct(_)) => {}
                    Err(DescError::RingFull { wait_for }) => {
                        assert!(wait_for.0 <= fence);
                        done = done.max(wait_for.0);
                        w.heap.retire(Fence(done));
                    }
                    Err(e) => panic!("{e:?}"),
                }
            }
            5 => {
                fence += 1;
            }
            6 => {
                done = done.max(fence.saturating_sub(rnd() % 3));
                w.heap.retire(Fence(done));
            }
            _ => {
                frame += 1;
                w.heap.begin_frame(frame);
            }
        }
        // Tables whose last use has passed may be freed; the rest must hold.
        live.retain(|(_, _, last)| *last > done);
        for (at, want, _) in &live {
            for (k, m) in want.iter().enumerate() {
                assert_eq!(
                    w.host.at(at + k as u32),
                    Some(*m),
                    "ring slot {} of a live table",
                    at + k as u32
                );
            }
        }
    }
    let c = w.heap.counters();
    assert!(c.tables_made > 0 && c.ring_stalls > 0, "{c:?}");
    assert_eq!(c.no_view, 0);
}

/// The words of `n` slots of the world's title heap from `first`.
fn words_at(w: &World, first: u32, n: u32) -> Vec<[u32; 8]> {
    let reg = w.heap.heaps[0].as_ref().unwrap();
    (first..first + n)
        .map(|i| reg.shadow.get(i as usize).copied().unwrap_or([0; 8]))
        .collect()
}

#[test]
fn a_held_table_shows_what_its_words_decode_to() {
    // A table past the direct region (16 slots): its slots in the ring are the views its
    // words decode to, raw for buffers, read-write for the entry written through.
    let mut w = world(40, 32);
    w.put(30, image(0x1_0000));
    w.put(31, buffer(0x2000));
    w.put(33, buffer(0x3000));
    w.check();
    let words = words_at(&w, 30, 4);
    let (run, at, reused) = w.heap.table_held(&words, &[3], &mut w.host).unwrap();
    assert!(!reused);
    assert!(w.heap.layout().ring().contains(&at));
    assert_eq!(w.host.at(at), Some(expected(image(0x1_0000), Usage::Srv)));
    assert_eq!(w.host.at(at + 1), Some(expected(buffer(0x2000), Usage::SrvRaw)));
    assert_eq!(w.host.at(at + 2), Some(None));
    assert_eq!(w.host.at(at + 3), Some(expected(buffer(0x3000), Usage::UavRaw)));
    // The same words again: the same run, held once more.
    let again = w.heap.table_held(&words, &[3], &mut w.host).unwrap();
    assert_eq!(again, (run, at, true));
    // Another usage of the same words is another table.
    let (_, other, _) = w.heap.table_held(&words, &[], &mut w.host).unwrap();
    assert_ne!(other, at);
    let c = w.heap.counters();
    assert_eq!((c.held_made, c.held_reused), (2, 1));
}

#[test]
fn a_held_table_lives_until_every_holder_was_submitted_and_passed() {
    // 47 ring slots: two tables of 20 fit, a third does not.
    let mut w = world(24, 64);
    for s in 0..24 {
        w.put(s, buffer(0x1000 * u64::from(s + 1)));
    }
    w.check();
    let (a, at_a, _) = w.heap.table_held(&words_at(&w, 0, 20), &[], &mut w.host).unwrap();
    // Reused by a second list before the first was submitted.
    assert_eq!(w.heap.table_held(&words_at(&w, 0, 20), &[], &mut w.host).unwrap().0, a);
    let (b, _, _) = w.heap.table_held(&words_at(&w, 1, 20), &[], &mut w.host).unwrap();
    // Nothing submitted yet: no fence frees anything, and a full ring says so.
    w.heap.retire(Fence(1_000));
    assert_eq!(
        w.heap.table_held(&words_at(&w, 2, 20), &[], &mut w.host),
        Err(DescError::RingHeld)
    );
    assert_eq!(w.heap.counters().ring_held, 1);
    // The first list (both tables) goes out with fence 5, the second (a again) with 6.
    w.heap.submitted(&[a, b], Fence(5));
    w.heap.retire(Fence(5));
    assert_eq!(
        w.heap.table_held(&words_at(&w, 2, 20), &[], &mut w.host),
        Err(DescError::RingHeld),
        "a waits for its last holder"
    );
    for k in 0..20 {
        assert_eq!(
            w.host.at(at_a + k),
            Some(expected(buffer(0x1000 * u64::from(k + 1)), Usage::SrvRaw))
        );
    }
    w.heap.submitted(&[a], Fence(6));
    assert_eq!(
        w.heap.table_held(&words_at(&w, 2, 20), &[], &mut w.host),
        Err(DescError::RingFull { wait_for: Fence(6) }),
    );
    w.heap.retire(Fence(6));
    let (_, at_c, _) = w.heap.table_held(&words_at(&w, 2, 20), &[], &mut w.host).unwrap();
    assert_eq!(at_c, at_a, "the freed run's slots are given again");
}

#[test]
fn a_one_view_table_is_the_view_it_was_given() {
    let mut w = world(24, 32);
    let Ok(View::Buffer(mut b)) = decode_view(buffer(0x4000)) else {
        unreachable!()
    };
    b.stride = 0;
    b.records = 4096;
    b.oob_select = 3;
    let (run, at, reused) = w.heap.one_view(View::Buffer(b), Usage::UavRaw, &mut w.host).unwrap();
    assert!(!reused);
    let made = w.host.at(at).unwrap().unwrap();
    assert_eq!((made.view, made.usage), (View::Buffer(b), Usage::UavRaw));
    assert_eq!(w.heap.one_view(View::Buffer(b), Usage::UavRaw, &mut w.host).unwrap(), (run, at, true));
    assert_eq!(
        w.heap.one_view(View::Null, Usage::Srv, &mut w.host),
        Err(DescError::TableTooLarge(0))
    );
    let c = w.heap.counters();
    assert_eq!((c.one_view_made, c.one_view_reused), (1, 1));
}

/// A run of the ring and what each of its slots must show.
type Held = (RunId, u32, Vec<Option<Made>>);

#[test]
fn held_tables_under_a_random_load_never_show_a_wrong_view_and_wrap() {
    // Lists recorded ahead of their submission: each takes tables (made or reused) held
    // until it is submitted with the next fence; the card passes fences in order, late.
    // After every step each table a list not yet passed holds shows exactly its words.
    let mut w = world(40, 128);
    for s in 0..40 {
        let words = if s % 3 == 0 {
            image(0x1_0000 * u64::from(s + 1))
        } else {
            buffer(0x1000 * u64::from(s + 1))
        };
        w.put(s, words);
    }
    w.check();
    let mut seed = 11u64;
    let mut rnd = || {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        seed >> 33
    };
    // Lists recorded, not submitted; lists submitted and not passed, with their fence.
    let mut recording: Vec<Vec<Held>> = vec![Vec::new()];
    let mut flight: Vec<(u64, Vec<Held>)> = Vec::new();
    let mut fence = 0u64;
    let mut done = 0u64;
    let mut made = 0;
    for _ in 0..20_000 {
        match rnd() % 6 {
            0..=2 => {
                let first = (rnd() % 30) as u32;
                let n = 1 + (rnd() % 10) as u32;
                let written: Vec<u32> = if rnd() % 4 == 0 { vec![0] } else { Vec::new() };
                let words = words_at(&w, first, n);
                match w.heap.table_held(&words, &written, &mut w.host) {
                    Ok((run, at, reused)) => {
                        made += usize::from(!reused);
                        let want = words
                            .iter()
                            .enumerate()
                            .map(|(k, wd)| {
                                let v = decode_view(*wd).ok().filter(|v| *v != View::Null)?;
                                expected(
                                    *wd,
                                    DescHeap::entry_usage(&v, written.contains(&(k as u32))),
                                )
                            })
                            .collect();
                        recording.last_mut().unwrap().push((run, at, want));
                    }
                    Err(DescError::RingFull { .. } | DescError::RingHeld) => {}
                    Err(e) => panic!("{e:?}"),
                }
            }
            3 => {
                // The oldest list recorded goes to the card.
                if recording.len() > 1 || rnd() % 2 == 0 {
                    let list = recording.remove(0);
                    fence += 1;
                    let runs: Vec<RunId> = list.iter().map(|r| r.0).collect();
                    w.heap.submitted(&runs, Fence(fence));
                    flight.push((fence, list));
                }
                if recording.is_empty() || rnd() % 2 == 0 {
                    recording.push(Vec::new());
                }
            }
            _ => {
                done = done.max(fence.saturating_sub(rnd() % 3));
                w.heap.retire(Fence(done));
                flight.retain(|(f, _)| *f > done);
            }
        }
        for (_, at, want) in recording
            .iter()
            .flatten()
            .chain(flight.iter().flat_map(|(_, l)| l))
        {
            for (k, m) in want.iter().enumerate() {
                let slot = at + k as u32;
                assert_eq!(w.host.at(slot), Some(*m), "ring slot {slot} of a held table");
            }
        }
    }
    assert!(made > 100, "tables were made: {made}");
    assert!(w.heap.ring_wraps() > 10, "the ring wrapped: {}", w.heap.ring_wraps());
    assert!(w.heap.counters().held_reused > 10, "{:?}", w.heap.counters());
}

/// An image of `dim` at `address`, `layers` layers.
fn image_of(address: u64, dim: Dim, layers: u32) -> [u32; 8] {
    ImageView {
        address,
        dim,
        width: 64,
        height: 64,
        depth: layers,
        base_array: 0,
        format: 56,
        swizzle: Sel::XYZW,
        base_level: 0,
        last_level: 0,
        tiling: 27,
        min_lod: 0,
        bc_swizzle: 0,
        rest: [0; 3],
    }
    .encode()
}

#[test]
fn a_null_takes_the_kind_of_the_view_it_stands_for() {
    use crate::views::{HostDim, null_dim};
    let view = |w| decode_view(w).unwrap();
    assert_eq!(null_dim(&view(buffer(0x1000)), Usage::SrvRaw), HostDim::Buffer);
    assert_eq!(null_dim(&view(image_of(0x1000, Dim::D2Array, 32)), Usage::Srv), HostDim::Tex2dArray);
    assert_eq!(null_dim(&view(image_of(0x1000, Dim::D2, 1)), Usage::Srv), HostDim::Tex2d);
    assert_eq!(null_dim(&view(image_of(0x1000, Dim::D3, 1)), Usage::Uav), HostDim::Tex3d);
    assert_eq!(null_dim(&view(image_of(0x1000, Dim::Cube, 6)), Usage::Srv), HostDim::Cube);
    assert_eq!(null_dim(&view(image_of(0x1000, Dim::Cube, 12)), Usage::Srv), HostDim::CubeArray);
    assert_eq!(null_dim(&view(image_of(0x1000, Dim::Cube, 6)), Usage::Uav), HostDim::Tex2dArray);
    assert_eq!(null_dim(&View::Null, Usage::Srv), HostDim::Tex2d);
}

/// A ring table entry whose view the host cannot make (no host copy) reads a null of its
/// own kind (an array here: a 2D null read as an array hung an NVIDIA card), also in a
/// slot that held a made view before.
#[test]
fn a_ring_entry_with_no_host_view_is_a_null_of_its_kind_in_a_slot_used_before() {
    use crate::views::HostDim;
    let mut w = world(8, 64);
    // A table of made views, then freed: its slots are given again.
    let (run, first, _) = w.heap.table_held(&[image(0x5000), buffer(0x6000)], &[], &mut w.host).unwrap();
    assert!(matches!(w.host.at(first), Some(Some(_))));
    let used: Vec<u32> = vec![first, first + 1];
    w.heap.submitted(&[run], Fence(1));
    w.heap.retire(Fence(1));
    w.host.refuse_address = Some(0x7000);
    let mut again = false;
    for k in 0..200u64 {
        // A frame per table, as a run's checks begin one (staging is taken back by frame).
        w.heap.begin_frame(10 + k);
        let words = [image_of(0x7000, Dim::D2Array, 32), buffer(0x10_0000 + k * 0x100)];
        let (run, slot, _) = w.heap.table_held(&words, &[], &mut w.host).unwrap();
        assert_eq!(w.host.at(slot), Some(None), "the entry reads null");
        assert_eq!(w.host.null_kinds.get(&slot), Some(&(HostDim::Tex2dArray, false)), "a null of the entry's kind");
        assert!(matches!(w.host.at(slot + 1), Some(Some(_))), "the made entry is a view");
        assert_eq!(w.host.null_kinds.get(&(slot + 1)), None);
        again |= used.contains(&slot);
        w.heap.submitted(&[run], Fence(2 + k));
        w.heap.retire(Fence(2 + k));
    }
    assert!(again, "the ring gave a slot used before");
}

/// The same for a direct slot: a made view, then words the host cannot make.
#[test]
fn a_direct_slot_with_no_host_view_is_a_null_of_its_kind() {
    use crate::views::HostDim;
    let mut w = world(8, 64);
    w.put(3, image(0x5000));
    w.check();
    assert!(matches!(w.host.at(3), Some(Some(_))));
    w.host.refuse_address = Some(0x7000);
    w.put(3, image_of(0x7000, Dim::D2Array, 32));
    w.check();
    assert_eq!(w.host.at(3), Some(None));
    assert_eq!(w.host.null_kinds.get(&3), Some(&(HostDim::Tex2dArray, false)));
}

/// The same words naming another resource (a texture placed where a released one was:
/// another generation) make another view, held table or direct slot: the old resource's
/// view is never shown for the new one (its host copy may be gone).
#[test]
fn the_same_words_over_another_resource_make_another_view() {
    let mut w = world(8, 64);
    let (_, first, _) = w.heap.table_held(&[image(0x5000)], &[], &mut w.host).unwrap();
    assert_eq!(w.host.at(first).flatten().map(|m| m.generation), Some(0));
    w.put(2, image(0x5000));
    w.check();
    assert_eq!(w.host.at(2).flatten().map(|m| m.generation), Some(0));
    // Another texture at 0x5000: the resource side answers another generation and says
    // the bytes moved.
    w.host.generation = 7;
    w.heap.resource_moved(0x5000..0x6000);
    let (_, again, reused) = w.heap.table_held(&[image(0x5000)], &[], &mut w.host).unwrap();
    assert!(!reused, "not the old table");
    assert_eq!(w.host.at(again).flatten().map(|m| m.generation), Some(7));
    // The direct slot, whose words did not change, is made again at the next check.
    w.check();
    assert_eq!(w.host.at(2).flatten().map(|m| m.generation), Some(7));
}

/// A host copy released (its view's generation changed first) leaves no direct slot
/// naming it: a slot whose view has no host resource any more reads null at once and its
/// words are forgotten (the title writing the same words again is placed again); a slot at
/// the same address whose view still has one is made again at the next check, with the
/// new generation; the cache never answers the old view.
#[test]
fn a_released_view_copy_leaves_no_direct_slot_naming_it() {
    let mut w = world(8, 64);
    let gone = image_of(0x9000, Dim::D2, 1);
    let kept = image(0x9000);
    w.put(1, gone);
    w.put(2, kept);
    w.put(3, image(0xA000));
    w.check();
    assert!(w.heap.names_address(0x9000));
    assert_eq!(w.host.at(1).flatten().map(|m| m.generation), Some(0));
    // The copy of slot 1's description is released; slot 2's (same address, another
    // description) is not.
    w.host.generation = 3;
    let (nulled, again) = w.heap.views_gone(&[0x9000], &mut |v| *v == decode_view(kept).unwrap(), &mut w.host);
    assert_eq!((nulled, again), (1, 1));
    assert_eq!(w.host.at(1), Some(None), "null at once");
    assert_eq!(w.heap.counters().gone, 1);
    assert_eq!(w.host.at(3).flatten().map(|m| m.generation), Some(0), "another address: untouched");
    w.check();
    assert_eq!(w.host.at(2).flatten().map(|m| m.generation), Some(3), "made again, new generation");
    assert_eq!(w.host.at(1), Some(None), "still null: no write");
    // The title writes slot 1's words again: placed again.
    w.put(1, gone);
    w.check();
    assert_eq!(w.host.at(1).flatten().map(|m| m.generation), Some(3));
    // Nothing named at an address no slot names.
    assert_eq!(w.heap.views_gone(&[0x1234_0000], &mut |_| false, &mut w.host), (0, 0));
}

/// The table of strides follows what each host slot holds: a buffer view's stride, 0 for
/// an image or a null; the direct region's buffer views are listed with a version that
/// moves when they change, and ring tables' slots get their words too.
#[test]
fn strides_and_direct_buffers_follow_the_slots() {
    let mut w = world(32, 64);
    w.put(2, buffer(0x9000));
    w.put(3, image(0xA000));
    w.check();
    assert_eq!(w.heap.strides_mut().get(2), 16);
    assert_eq!(w.heap.strides_mut().get(3), 0);
    let (v1, list) = w.heap.direct_buffers();
    assert_eq!(list.collect::<Vec<_>>(), [(0x9000, 64 * 16)]);
    let given = w.heap.strides_mut().take();
    assert_eq!(given.len(), 1);
    assert_eq!(given[0].1[2], 16);
    // Nothing changed: nothing to give, the version stays.
    w.check();
    assert!(w.heap.strides_mut().take().is_empty());
    assert_eq!(w.heap.direct_buffers().0, v1);
    // The buffer slot made null: its word goes back to 0, the list loses it.
    w.put(2, [0; 8]);
    w.check();
    assert_eq!(w.heap.strides_mut().get(2), 0);
    let (v2, list) = w.heap.direct_buffers();
    assert_ne!(v2, v1);
    assert_eq!(list.count(), 0);
    // A table past the direct region: its ring slots get the words of its entries.
    w.put(20, buffer(0xB000));
    w.check();
    let Ok(Bound::Ring(at)) = w.table(20, &[Usage::SrvRaw], 1) else { panic!("a ring table") };
    assert_eq!(w.heap.strides_mut().get(at), 16);
}

/// A view the host does not make goes to the census (#79, `VCSTORE_VIEW_CENSUS`), from a
/// direct slot and from a table entry. Other tests refuse views too, at the same time,
/// so only growth is checked.
#[test]
fn views_not_made_go_to_the_census_from_direct_slots_and_tables() {
    crate::census::force_on();
    let count = || crate::census::counts().iter().find(|c| c.0 == "refused by the test").map_or(0, |c| c.1);
    let before = count();
    let mut w = world(24, 32);
    w.host.refuse_address = Some(0x7000);
    w.put(1, buffer(0x7000));
    w.check();
    let direct = count();
    assert!(direct > before, "a direct slot");
    w.put(20, image(0x7000));
    w.check();
    let checked = count();
    let _ = w.table(20, &[Usage::Srv], 1);
    assert!(count() > checked, "a table entry");
}

use crate::host::{MakeError, Staged};

/// A [`FakeHost`] that logs every call that writes a slot or makes a view, in order, and
/// the views it was told of before placing (`Host::will_place`).
struct Logged {
    host: FakeHost,
    log: Vec<String>,
    told: Vec<View>,
    /// Every view made must have been told of first.
    checking_told: bool,
}

impl Host for Logged {
    fn views(&self) -> u32 {
        self.host.views()
    }
    fn staging(&self) -> u32 {
        self.host.staging()
    }
    fn null(&mut self, slot: HostSlot) {
        self.log.push(format!("null {slot}"));
        self.host.null(slot);
    }
    fn null_as(&mut self, slot: HostSlot, dim: crate::views::HostDim, uav: bool) {
        self.log.push(format!("null {slot} {dim:?} {uav}"));
        self.host.null_as(slot, dim, uav);
    }
    fn copy(&mut self, slot: HostSlot, from: Staged) {
        self.log.push(format!("copy {slot} {}", from.0));
        self.host.copy(slot, from);
    }
    fn generation(&self, view: &View) -> u32 {
        self.host.generation(view)
    }
    fn make(&mut self, view: &View, usage: Usage, into: Staged) -> Result<(), MakeError> {
        assert!(!self.checking_told || self.told.contains(view), "a view placed in a direct slot is told of before it is made: {view:?}");
        self.log.push(format!("make {view:?} {usage:?} {}", into.0));
        self.host.make(view, usage, into)
    }
    fn will_place(&mut self, views: &[View]) {
        self.told.extend_from_slice(views);
    }
}

/// Placing the changed direct slots after the heap's slots are read gives the host the
/// same calls, in the same order, as placing each as it is read: random writes to a heap
/// of several read chunks, checks, and resources placed again.
#[test]
fn placing_after_reading_makes_the_same_calls_as_placing_at_once() {
    const SLOTS: u32 = 5_000;
    let mk = |at_once: bool| {
        let mut title = FakeTitle::new();
        title.map(BASE..BASE + u64::from(SLOTS) * VIEW_SLOT_BYTES);
        let mut host = Logged { host: FakeHost::new(8_192, 8_192), log: Vec::new(), told: Vec::new(), checking_told: !at_once };
        let mut heap = DescHeap::new(Layout::new(8_192, 4_800).unwrap(), &mut host);
        heap.place_at_once = at_once;
        let id = heap.register(TitleHeap { base: BASE, slots: SLOTS });
        heap.set_direct(Some(id));
        (title, host, heap)
    };
    let (mut ta, mut ha, mut a) = mk(true);
    let (mut tb, mut hb, mut b) = mk(false);
    let mut seed = 11u64;
    let mut rnd = || {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        seed >> 33
    };
    for round in 0..200 {
        for _ in 0..rnd() % 64 {
            let slot = (rnd() % u64::from(SLOTS)) as u32;
            let words = match rnd() % 4 {
                0 => [0; 8],
                1 => buffer(0x1000 * (rnd() % 64 + 1)),
                2 => image(0x1_0000 * (rnd() % 64 + 1)),
                _ => {
                    let mut w = buffer(0x1000);
                    w[3] |= 0x7 << 28;
                    w
                }
            };
            for t in [&mut ta, &mut tb] {
                t.write_words(BASE + u64::from(slot) * VIEW_SLOT_BYTES, &words);
            }
        }
        if round % 7 == 3 {
            let at = 0x1_0000 * (rnd() % 64 + 1);
            a.resource_moved(at..at + 1);
            b.resource_moved(at..at + 1);
        }
        let ra = a.check_at_submission(&mut ta, &mut ha);
        let rb = b.check_at_submission(&mut tb, &mut hb);
        assert_eq!(ra, rb);
        assert_eq!(ha.log, hb.log, "round {round}");
    }
    assert!(hb.log.iter().filter(|l| l.starts_with("make")).count() > 100, "views were made");
    assert_eq!(a.counters(), b.counters());
    assert!(ha.host.visible == hb.host.visible, "the same host slots");
}

/// A check counts the 4 KiB pages it read and those holding a changed slot, each once.
#[test]
fn a_check_counts_pages_read_and_pages_changed() {
    let mut w = world(4096, 32);
    w.check();
    // Slots 2100 and 2101 share a 4 KiB page (128 slots a page); 2300 is in another; all
    // in the second 64 KiB block. Slot 2102 is written with the words it holds.
    w.put(2100, buffer(0x5000));
    w.put(2101, buffer(0x6000));
    w.put(2300, image(0x9000_0000));
    w.put(2102, [0; 8]);
    let r = w.check();
    assert_eq!(r.changed, 3);
    assert_eq!(r.pages_read, PAGE / 4096, "the block given, in 4 KiB pages");
    assert_eq!(r.pages_changed, 2);
    let before = w.heap.counters();
    assert_eq!(w.check(), CheckReport::default(), "nothing written: nothing read or counted");
    assert_eq!(w.heap.counters().pages_changed, before.pages_changed);
}

/// Skipping the pages whose bytes are the shadow's gives the host the same calls, and the
/// heap the same counts but for the pages skipped: random writes (some of the words a
/// slot holds), checks, resources placed again and released views.
#[test]
fn skipping_unchanged_pages_makes_the_same_calls() {
    const SLOTS: u32 = 5_000;
    let mk = |skip: bool| {
        let mut title = FakeTitle::new();
        title.map(BASE..BASE + u64::from(SLOTS) * VIEW_SLOT_BYTES);
        let mut host = Logged { host: FakeHost::new(8_192, 8_192), log: Vec::new(), told: Vec::new(), checking_told: true };
        let mut heap = DescHeap::new(Layout::new(8_192, 4_800).unwrap(), &mut host);
        heap.set_page_skip(skip);
        let id = heap.register(TitleHeap { base: BASE, slots: SLOTS });
        heap.set_direct(Some(id));
        (title, host, heap)
    };
    let (mut ta, mut ha, mut a) = mk(false);
    let (mut tb, mut hb, mut b) = mk(true);
    let mut seed = 23u64;
    let mut rnd = || {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        seed >> 33
    };
    for round in 0..300 {
        for _ in 0..rnd() % 48 {
            let slot = (rnd() % u64::from(SLOTS)) as u32;
            let words = match rnd() % 5 {
                0 => [0; 8],
                1 => buffer(0x1000 * (rnd() % 64 + 1)),
                2 => image(0x1_0000 * (rnd() % 64 + 1)),
                // The words the slot holds: a write that changes nothing.
                3 => a.heaps[0].as_ref().unwrap().shadow[slot as usize],
                _ => {
                    let mut w = buffer(0x1000);
                    w[3] |= 0x7 << 28;
                    w
                }
            };
            for t in [&mut ta, &mut tb] {
                t.write_words(BASE + u64::from(slot) * VIEW_SLOT_BYTES, &words);
            }
        }
        if round % 7 == 3 {
            let at = 0x1_0000 * (rnd() % 64 + 1);
            a.resource_moved(at..at + 1);
            b.resource_moved(at..at + 1);
        }
        if round % 11 == 5 {
            // A released view's slots made null and their words forgotten: written again
            // with the same words, they are placed again.
            let at = [0x1_0000 * (rnd() % 64 + 1)];
            a.views_gone(&at, &mut |_| false, &mut ha);
            b.views_gone(&at, &mut |_| false, &mut hb);
        }
        let ra = a.check_at_submission(&mut ta, &mut ha);
        let rb = b.check_at_submission(&mut tb, &mut hb);
        assert_eq!(ra, rb, "round {round}");
        assert_eq!(ha.log, hb.log, "round {round}");
    }
    let (ca, cb) = (a.counters(), b.counters());
    assert!(cb.pages_skipped > 1_000, "pages were skipped: {}", cb.pages_skipped);
    assert_eq!(ca, Counters { pages_skipped: 0, ..cb });
    assert!(ha.host.visible == hb.host.visible, "the same host slots");
}

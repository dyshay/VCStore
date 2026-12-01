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

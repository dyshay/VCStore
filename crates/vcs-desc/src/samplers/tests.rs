use super::*;
use crate::host::FakeHost;
use crate::interp::FakeTitle;

const BASE: u64 = 0x80_0000;

/// A sampler told apart from others by its LOD bias.
fn sampler(bias: i16) -> Sampler {
    Sampler {
        lod_bias: bias,
        mag: Filter::Linear,
        min: Filter::Linear,
        mip: MipFilter::Linear,
        ..DEFAULT_SAMPLER
    }
}

struct World {
    title: FakeTitle,
    host: FakeHost,
    heap: SamplerHeap,
    id: HeapId,
}

/// A sampler heap with a direct region of 2,000 slots (guard 2,000, a cache of 47) and a
/// title sampler heap of `slots` slots at `BASE`, bound.
fn world(slots: u32) -> World {
    let mut title = FakeTitle::new();
    title.map(BASE..BASE + u64::from(slots) * SAMPLER_SLOT_BYTES);
    let mut host = FakeHost::new(16, 16);
    let mut heap = SamplerHeap::new(SamplerLayout::new(2000).unwrap(), &mut host);
    let id = heap.register(TitleSamplerHeap { base: BASE, slots });
    heap.set_direct(Some(id));
    World {
        title,
        host,
        heap,
        id,
    }
}

impl World {
    fn put(&mut self, slot: u32, words: [u32; 4]) {
        self.title
            .write_words(BASE + u64::from(slot) * SAMPLER_SLOT_BYTES, &words);
    }

    fn check(&mut self) {
        self.heap
            .check_at_submission(&mut self.title, &mut self.host);
    }

    fn table(&mut self, first: u32, n: u32, fence: u64) -> Result<Bound, SamplerError> {
        let at = BASE + u64::from(first) * SAMPLER_SLOT_BYTES;
        self.heap
            .table(self.id, at, n, Fence(fence), &mut self.host)
    }

    fn at(&self, slot: u32) -> Option<Sampler> {
        self.host.sampler_slots[slot as usize]
    }
}

#[test]
fn layout_regions() {
    let l = SamplerLayout::default();
    assert_eq!(l.direct(), 1024);
    assert_eq!(l.guard(), 1024);
    assert_eq!(l.cache(), 1025..2048);
    assert_eq!(SamplerLayout::new(2047), Err(LayoutError::NoRing));
    assert_eq!(SamplerLayout::new(2046).unwrap().cache(), 2047..2048);
}

#[test]
fn the_guard_holds_the_default_sampler() {
    let w = world(8);
    assert_eq!(w.at(2000), Some(DEFAULT_SAMPLER));
}

#[test]
fn direct_slots_take_the_title_heaps_samplers() {
    let mut w = world(2100);
    w.put(0, sampler(5).encode());
    w.put(7, sampler(9).encode());
    // Reduction 3 is reserved: no sampler.
    let mut bad = sampler(1).encode();
    bad[0] |= 3 << 29;
    w.put(8, bad);
    w.put(2050, sampler(3).encode());
    w.check();
    assert_eq!(w.at(0), Some(sampler(5)));
    assert_eq!(w.at(7), Some(sampler(9)));
    assert_eq!(w.at(8), Some(DEFAULT_SAMPLER));
    assert_eq!(w.heap.counters().invalid, 1);
    // Past the direct region: counted, never made.
    assert_eq!(w.heap.counters().beyond_direct, 1);
    // A slot written again is made again.
    w.put(7, sampler(11).encode());
    w.check();
    assert_eq!(w.at(7), Some(sampler(11)));
}

#[test]
fn tables_bind_in_place_in_the_direct_region_else_in_the_cache() {
    let mut w = world(2100);
    w.put(2010, sampler(4).encode());
    w.put(2011, sampler(6).encode());
    w.check();
    assert_eq!(w.table(3, 4, 1), Ok(Bound::Direct(3)));
    let Ok(Bound::Ring(at)) = w.table(2010, 3, 1) else {
        panic!("not in the cache")
    };
    assert!(at > 2000);
    assert_eq!(w.at(at), Some(sampler(4)));
    assert_eq!(w.at(at + 1), Some(sampler(6)));
    // Zero words are a sampler too (point, wrap): made as they are.
    assert_eq!(w.at(at + 2), Sampler::decode([0; 4]).ok());
    // An empty table reads the guard.
    assert_eq!(w.table(3, 0, 1), Ok(Bound::Direct(2000)));
}

#[test]
fn tables_are_found_by_content() {
    let mut w = world(2100);
    for (slot, bias) in [(2010, 4), (2011, 6), (2050, 4), (2051, 6)] {
        w.put(slot, sampler(bias).encode());
    }
    w.check();
    let a = w.table(2010, 2, 1).unwrap();
    // Other title slots, same samplers: the same run, at a later submission too.
    assert_eq!(w.table(2050, 2, 9), Ok(a));
    assert_eq!(w.heap.counters().tables_found, 1);
    assert_eq!(w.heap.counters().tables_made, 1);
    // Other samplers: another run, and the first keeps what it had.
    w.put(2051, sampler(7).encode());
    w.check();
    let b = w.table(2050, 2, 10).unwrap();
    assert_ne!(b, a);
    assert_eq!(w.at(a.first() + 1), Some(sampler(6)));
    assert_eq!(w.at(b.first() + 1), Some(sampler(7)));
}

#[test]
fn runs_out_instead_of_taking_a_table_in_flight() {
    let mut w = world(2100);
    for s in 2001..2100 {
        w.put(s, sampler(s as i16).encode());
    }
    w.check();
    // The cache has 47 slots: two tables of 20 fit, a third does not.
    let a = w.table(2001, 20, 1).unwrap();
    let b = w.table(2021, 20, 2).unwrap();
    assert_eq!(
        w.table(2041, 20, 3),
        Err(SamplerError::RanOut { wait_for: Fence(1) })
    );
    assert_eq!(w.heap.counters().ran_out, 1);
    // Fence 1 passes, but `a` is used again by submission 3: still in flight.
    assert_eq!(w.table(2001, 20, 3), Ok(a));
    w.heap.retire(Fence(1));
    assert_eq!(
        w.table(2041, 20, 3),
        Err(SamplerError::RanOut { wait_for: Fence(2) })
    );
    // Waiting for fence 2 frees `b`, whose room the new table takes.
    let mut waited = Vec::new();
    let c = w
        .heap
        .table_or_wait(
            w.id,
            BASE + 2041 * 16,
            20,
            Fence(4),
            &mut w.host,
            &mut |f| {
                waited.push(f);
                f
            },
        )
        .unwrap();
    assert_eq!(waited, vec![Fence(2)]);
    assert_eq!(c, b);
    assert_eq!(w.heap.counters().tables_evicted, 1);
    for k in 0..20 {
        assert_eq!(w.at(a.first() + k), Some(sampler((2001 + k) as i16)));
        assert_eq!(w.at(c.first() + k), Some(sampler((2041 + k) as i16)));
    }
    // `b` was taken back: asked again once the cache has room, it is made again.
    w.heap.retire(Fence(4));
    let b2 = w.table(2021, 20, 5).unwrap();
    assert_eq!(w.at(b2.first()), Some(sampler(2021)));
    // A table longer than the cache is refused outright.
    assert_eq!(w.table(2001, 48, 6), Err(SamplerError::TableTooLarge(48)));
}

#[test]
fn a_refused_sampler_is_the_default_one_and_counted() {
    let mut w = world(2100);
    w.host.refuse_lod_bias = Some(13);
    w.put(3, sampler(13).encode());
    w.check();
    assert_eq!(w.at(3), Some(DEFAULT_SAMPLER));
    assert_eq!(w.heap.counters().refused, 1);
}

#[test]
fn random_load_never_shows_a_wrong_sampler() {
    // Title writes, checks, tables and retirements in a random order; after every step
    // each table in flight shows exactly the samplers checked for it.
    let mut w = world(2100);
    let mut seed = 11u64;
    let mut rnd = || {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        seed >> 33
    };
    let mut fence = 1u64;
    let mut done = 0u64;
    // (first cache slot, samplers, submission that used it)
    let mut live: Vec<(u32, Vec<Sampler>, u64)> = Vec::new();
    w.check();
    for _ in 0..5_000 {
        match rnd() % 6 {
            0 | 1 => {
                let slot = 2001 + (rnd() % 60) as u32;
                w.put(slot, sampler((rnd() % 8) as i16).encode());
            }
            2 => w.check(),
            3 => {
                let first = 2001 + (rnd() % 60) as u32;
                let n = 1 + (rnd() % 12) as u32;
                match w.table(first, n, fence) {
                    Ok(Bound::Ring(at)) => {
                        let reg = w.heap.heaps[0].as_ref().unwrap();
                        let want = (0..n)
                            .map(|k| {
                                Sampler::decode(reg.shadow[(first + k) as usize])
                                    .unwrap_or(DEFAULT_SAMPLER)
                            })
                            .collect();
                        live.push((at, want, fence));
                    }
                    Ok(Bound::Direct(_)) => unreachable!(),
                    Err(SamplerError::RanOut { wait_for }) => {
                        assert!(wait_for.0 <= fence);
                        done = done.max(wait_for.0);
                        w.heap.retire(Fence(done));
                    }
                    Err(e) => panic!("{e:?}"),
                }
            }
            4 => fence += 1,
            _ => {
                done = done.max(fence.saturating_sub(rnd() % 3));
                w.heap.retire(Fence(done));
            }
        }
        // Tables whose submission has passed may be taken back; the rest must hold.
        live.retain(|(_, _, used)| *used > done);
        for (at, want, _) in &live {
            for (k, s) in want.iter().enumerate() {
                assert_eq!(
                    w.at(at + k as u32),
                    Some(*s),
                    "cache slot {}",
                    at + k as u32
                );
            }
        }
    }
    let c = w.heap.counters();
    assert!(
        c.tables_made > 0 && c.tables_found > 0 && c.ran_out > 0 && c.tables_evicted > 0,
        "{c:?}"
    );
}

#[test]
fn every_slot_holds_the_default_sampler_from_the_start() {
    let w = world(8);
    assert!((0..HOST_SAMPLERS).all(|s| w.at(s) == Some(DEFAULT_SAMPLER)));
}

/// Tables of lists recorded before their submission is known: held (never taken back)
/// until their submission is told, then taken back once its fence has passed; found by
/// content, held once per list.
#[test]
fn held_tables_wait_for_their_submission() {
    let mut w = world(8);
    let words = |first: i16| -> Vec<[u32; 4]> { (0..20).map(|k| sampler(first + k).encode()).collect() };
    let (first, at) = w.heap.table_held(&words(100), &mut w.host).unwrap();
    assert_eq!(at, w.heap.layout().cache().start);
    assert_eq!(w.at(at + 5), Some(sampler(105)));
    let (second, _) = w.heap.table_held(&words(200), &mut w.host).unwrap();
    // The same samplers: the same table, held twice.
    assert_eq!(w.heap.table_held(&words(100), &mut w.host).unwrap(), (first, at));
    assert_eq!(w.heap.counters().tables_found, 1);
    // The cache (47 slots) is full of held tables: nothing frees them yet.
    w.heap.retire(Fence(100));
    assert_eq!(
        w.heap.table_held(&words(300), &mut w.host),
        Err(SamplerError::RanOut { wait_for: Fence(100) })
    );
    let waits = std::cell::Cell::new(0);
    let refused = w.heap.table_or_wait(w.id, BASE, 30, Fence(101), &mut w.host, &mut |f| {
        waits.set(waits.get() + 1);
        f
    });
    // Waiting would free nothing: refused at once, never waited for (nor looped on).
    assert_eq!(refused, Err(SamplerError::RanOut { wait_for: Fence(100) }));
    // `second` goes with submission 101, `first`'s two lists with 102 and 103.
    w.heap.submitted(&[second], Fence(101));
    w.heap.submitted(&[first], Fence(102));
    assert!(w.heap.table_held(&words(300), &mut w.host).is_err(), "101 has not passed");
    w.heap.retire(Fence(101));
    let (third, at_c) = w.heap.table_held(&words(300), &mut w.host).unwrap();
    assert_ne!(third, second);
    assert_eq!(w.at(at_c), Some(sampler(300)));
    assert_eq!(w.heap.counters().tables_evicted, 1);
    // `first` keeps one hold (its second list): not taken back even past its fence.
    w.heap.retire(Fence(200));
    assert!(w.heap.table_held(&words(400), &mut w.host).is_err());
    w.heap.submitted(&[first], Fence(103));
    w.heap.submitted(&[third], Fence(104));
    let (_, at_d) = w.heap.table_held(&words(400), &mut w.host).unwrap();
    assert_eq!(w.at(at_d + 19), Some(sampler(419)));
    assert_eq!(waits.get(), 0);
    assert_eq!(w.heap.table_held(&[], &mut w.host), Err(SamplerError::TableTooLarge(0)));
}

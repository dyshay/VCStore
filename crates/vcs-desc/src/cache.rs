//! Host views made once per distinct content, in the staging heap.
//!
//! The key is the descriptor's words (in their canonical form: the decoded view encoded
//! again, so unused bits do not split one view in two), the generation of the resource
//! it names and its usage (design part 2, 5.3: the same words can need different host
//! views). The map compares whole keys, never a hash alone, so two contents never share
//! a slot.
//!
//! This saves `Create*View` calls only: every place a view shows in the visible heap is
//! still a slot of its own, filled by a copy from here.
//!
//! **Eviction.** Least recently used first, among views not used in the current frame.
//! A slot evicted is unmapped before it is made again for another key; the visible
//! slots copied from it keep their copies, so nothing that was placed changes.
//!
//! **Running out.** When every staging slot holds a view used in the current frame,
//! [`ViewCache::get`] says so ([`CacheError::RanOut`]); it never takes a slot in use.

use std::collections::HashMap;

use crate::decode::{BufferView, View};
use crate::host::{Host, MakeError, Staged, Usage};

/// What a host view is made from.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct ViewKey {
    /// The descriptor's canonical words (a buffer's last four are 0).
    pub words: [u32; 8],
    /// The generation of the resource it names.
    pub generation: u32,
    /// How it is used.
    pub usage: Usage,
}

impl ViewKey {
    /// The key of a decoded view; `None` for a null view, which needs no making.
    #[must_use]
    pub fn of(view: &View, generation: u32, usage: Usage) -> Option<Self> {
        let words = match view {
            View::Null => return None,
            View::Buffer(b) => {
                let w = BufferView::encode(b);
                [w[0], w[1], w[2], w[3], 0, 0, 0, 0]
            }
            View::Image(i) => i.encode(),
        };
        Some(Self {
            words,
            generation,
            usage,
        })
    }
}

/// Why a view has no staging slot.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CacheError {
    /// Every staging slot holds a view used in this frame.
    RanOut,
    /// The host could not make it.
    Make(MakeError),
}

/// Counts since the start.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct CacheCounters {
    /// Found made.
    pub hits: u64,
    /// Made.
    pub made: u64,
    /// Made views evicted to make room.
    pub evicted: u64,
    /// Asked for while every slot was in use this frame.
    pub ran_out: u64,
    /// The host refused to make.
    pub refused: u64,
}

const NIL: u32 = u32::MAX;

/// The staging heap's slots, by content.
pub struct ViewCache {
    map: HashMap<ViewKey, u32>,
    /// Per slot: its key, the frame it was last used in, and its neighbours in the
    /// recency list (most recent at `head`).
    keys: Vec<Option<ViewKey>>,
    used: Vec<u64>,
    prev: Vec<u32>,
    next: Vec<u32>,
    head: u32,
    tail: u32,
    /// Slots never used, or given back after a refused make.
    free: Vec<u32>,
    frame: u64,
    counters: CacheCounters,
}

impl ViewCache {
    /// A cache over `slots` staging slots.
    #[must_use]
    pub fn new(slots: u32) -> Self {
        let n = slots as usize;
        Self {
            map: HashMap::new(),
            keys: vec![None; n],
            used: vec![0; n],
            prev: vec![NIL; n],
            next: vec![NIL; n],
            head: NIL,
            tail: NIL,
            free: (0..slots).rev().collect(),
            frame: 0,
            counters: CacheCounters::default(),
        }
    }

    /// Slots in all.
    #[must_use]
    pub fn capacity(&self) -> u32 {
        self.keys.len() as u32
    }

    /// Views held.
    #[must_use]
    pub fn len(&self) -> usize {
        self.map.len()
    }

    /// Whether it holds no view.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    /// Counts since the start.
    #[must_use]
    pub fn counters(&self) -> CacheCounters {
        self.counters
    }

    /// A new frame begins: views used before it may be evicted again.
    pub fn begin_frame(&mut self, frame: u64) {
        self.frame = frame;
    }

    /// The staging slot holding `key`'s view, made with `host` if it is not held.
    pub fn get(
        &mut self,
        key: &ViewKey,
        view: &View,
        host: &mut dyn Host,
    ) -> Result<Staged, CacheError> {
        if let Some(&slot) = self.map.get(key) {
            self.counters.hits += 1;
            self.touch(slot);
            return Ok(Staged(slot));
        }
        let slot = match self.free.pop() {
            Some(slot) => slot,
            None => self.evict()?,
        };
        if let Err(e) = host.make(view, key.usage, Staged(slot)) {
            self.counters.refused += 1;
            self.free.push(slot);
            return Err(CacheError::Make(e));
        }
        self.counters.made += 1;
        self.keys[slot as usize] = Some(*key);
        self.map.insert(*key, slot);
        self.push_front(slot);
        self.used[slot as usize] = self.frame;
        Ok(Staged(slot))
    }

    /// Takes the least recently used slot, unless it was used this frame.
    fn evict(&mut self) -> Result<u32, CacheError> {
        let slot = self.tail;
        if slot == NIL || self.used[slot as usize] == self.frame {
            self.counters.ran_out += 1;
            return Err(CacheError::RanOut);
        }
        self.unlink(slot);
        if let Some(old) = self.keys[slot as usize].take() {
            self.map.remove(&old);
        }
        self.counters.evicted += 1;
        Ok(slot)
    }

    fn touch(&mut self, slot: u32) {
        self.used[slot as usize] = self.frame;
        if self.head != slot {
            self.unlink(slot);
            self.push_front(slot);
        }
    }

    fn unlink(&mut self, slot: u32) {
        let (p, n) = (self.prev[slot as usize], self.next[slot as usize]);
        if p == NIL {
            self.head = n;
        } else {
            self.next[p as usize] = n;
        }
        if n == NIL {
            self.tail = p;
        } else {
            self.prev[n as usize] = p;
        }
        self.prev[slot as usize] = NIL;
        self.next[slot as usize] = NIL;
    }

    fn push_front(&mut self, slot: u32) {
        self.prev[slot as usize] = NIL;
        self.next[slot as usize] = self.head;
        if self.head == NIL {
            self.tail = slot;
        } else {
            self.prev[self.head as usize] = slot;
        }
        self.head = slot;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decode::Sel;
    use crate::host::FakeHost;

    fn buffer(address: u64) -> View {
        View::Buffer(BufferView {
            address,
            stride: 0,
            records: 256,
            swizzle: Sel::XYZW,
            format: 0,
            index_stride: 0,
            add_tid: false,
            swizzle_enable: 0,
            oob_select: 3,
        })
    }

    fn key(view: &View, usage: Usage) -> ViewKey {
        ViewKey::of(view, 0, usage).unwrap()
    }

    #[test]
    fn one_slot_per_content() {
        let mut host = FakeHost::new(16, 4);
        let mut cache = ViewCache::new(4);
        let a = buffer(0x1000);
        let s1 = cache.get(&key(&a, Usage::Srv), &a, &mut host).unwrap();
        let s2 = cache.get(&key(&a, Usage::Srv), &a, &mut host).unwrap();
        assert_eq!(s1, s2);
        assert_eq!(host.made, 1);
        // Another usage of the same words is another view.
        let s3 = cache.get(&key(&a, Usage::Uav), &a, &mut host).unwrap();
        assert_ne!(s1, s3);
        // So is another generation.
        let k = ViewKey::of(&a, 7, Usage::Srv).unwrap();
        let s4 = cache.get(&k, &a, &mut host).unwrap();
        assert_ne!(s1, s4);
        assert_eq!(cache.counters().hits, 1);
        assert_eq!(cache.counters().made, 3);
    }

    #[test]
    fn evicts_the_least_recent_from_an_earlier_frame() {
        let mut host = FakeHost::new(16, 2);
        let mut cache = ViewCache::new(2);
        let (a, b, c) = (buffer(0x1000), buffer(0x2000), buffer(0x3000));
        cache.begin_frame(1);
        let sa = cache.get(&key(&a, Usage::Srv), &a, &mut host).unwrap();
        let sb = cache.get(&key(&b, Usage::Srv), &b, &mut host).unwrap();
        cache.begin_frame(2);
        // `a` used again: `b` is now the least recent.
        cache.get(&key(&a, Usage::Srv), &a, &mut host).unwrap();
        let sc = cache.get(&key(&c, Usage::Srv), &c, &mut host).unwrap();
        assert_eq!(sc, sb);
        assert_ne!(sc, sa);
        assert_eq!(host.staged[sc.0 as usize].unwrap().view, c);
        assert_eq!(cache.counters().evicted, 1);
        // `b` is made again, into a slot that is not `a`'s.
        cache.begin_frame(3);
        let sb2 = cache.get(&key(&b, Usage::Srv), &b, &mut host).unwrap();
        assert_eq!(host.staged[sb2.0 as usize].unwrap().view, b);
    }

    #[test]
    fn runs_out_instead_of_taking_a_slot_in_use() {
        let mut host = FakeHost::new(16, 2);
        let mut cache = ViewCache::new(2);
        let (a, b, c) = (buffer(0x1000), buffer(0x2000), buffer(0x3000));
        cache.begin_frame(5);
        cache.get(&key(&a, Usage::Srv), &a, &mut host).unwrap();
        cache.get(&key(&b, Usage::Srv), &b, &mut host).unwrap();
        assert_eq!(
            cache.get(&key(&c, Usage::Srv), &c, &mut host),
            Err(CacheError::RanOut)
        );
        assert_eq!(cache.counters().ran_out, 1);
        // Both views still where they were.
        assert_eq!(
            cache
                .get(&key(&a, Usage::Srv), &a, &mut host)
                .map(|s| host.staged[s.0 as usize].unwrap().view),
            Ok(a)
        );
        cache.begin_frame(6);
        assert!(cache.get(&key(&c, Usage::Srv), &c, &mut host).is_ok());
    }

    #[test]
    fn a_refused_make_gives_its_slot_back() {
        let mut host = FakeHost::new(16, 1);
        host.refuse_address = Some(0x1000);
        let mut cache = ViewCache::new(1);
        let (a, b) = (buffer(0x1000), buffer(0x2000));
        assert!(matches!(
            cache.get(&key(&a, Usage::Srv), &a, &mut host),
            Err(CacheError::Make(_))
        ));
        assert!(cache.is_empty());
        assert!(cache.get(&key(&b, Usage::Srv), &b, &mut host).is_ok());
        assert_eq!(cache.counters().refused, 1);
    }

    #[test]
    fn many_frames_never_show_a_slot_holding_another_key() {
        // A small cache under a stream of keys: whatever slot `get` returns holds the
        // view asked for.
        let mut host = FakeHost::new(16, 8);
        let mut cache = ViewCache::new(8);
        let mut x = 12_345u64;
        for frame in 1..200u64 {
            cache.begin_frame(frame);
            for _ in 0..6 {
                x = x
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let v = buffer(0x1000 * (x >> 60));
                let usage = if x >> 59 & 1 == 0 {
                    Usage::Srv
                } else {
                    Usage::Uav
                };
                let s = cache.get(&key(&v, usage), &v, &mut host).unwrap();
                let made = host.staged[s.0 as usize].unwrap();
                assert_eq!((made.view, made.usage), (v, usage));
            }
        }
        assert!(cache.counters().evicted > 0);
    }
}

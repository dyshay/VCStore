//! Resource states: what a segment needs and leaves (worked out on the
//! workers), and the stitch lists the submitting thread puts between
//! segments (design part 2, 4.3).
//!
//! The order of a shared resource's segments is the order in which they
//! are submitted, which respects every edge of the graph and every memory
//! wait met on the CPU. The [`Tracker`] follows that order: before a
//! segment it gives the barriers from the state the resource was left in
//! to the state the segment needs (the stitch list, on the segment's queue,
//! after its waits) and the points of other queues the segment must wait
//! for (the last writer, and the readers if the segment writes or changes
//! the state).

use std::collections::{BTreeMap, HashMap};

use crate::graph::Mark;
use crate::model::{Access, Command, ConsoleActions, Queue, ResourceId, State, Subresource};

/// What a barrier applies to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Target {
    Sub(Subresource),
    /// Every sub-resource of the resource, all in the same state.
    Whole(ResourceId),
}

/// A host state transition.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Barrier {
    pub target: Target,
    pub before: State,
    pub after: State,
}

/// What one segment needs and leaves, in host terms.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SegmentStates {
    /// The state each sub-resource must be in when the segment starts.
    pub entry: Vec<Access>,
    /// The state each sub-resource is left in.
    pub exit: Vec<Access>,
    /// Sub-resources the segment writes or changes the state of.
    pub written: Vec<Subresource>,
    /// Transitions inside the segment, before the command at the index
    /// (into the segment's commands).
    pub internal: Vec<(usize, Barrier)>,
    /// Console barrier actions the segment holds, and how many.
    pub actions: ConsoleActions,
    pub action_count: u32,
}

/// Works out a segment's states from its commands.
#[must_use]
pub fn summarize(commands: &[Command]) -> SegmentStates {
    summarize_accesses(commands.iter().enumerate().filter_map(|(i, c)| match c {
        Command::Work { accesses, .. } => Some(Step::Uses(i, accesses.as_slice())),
        Command::Barrier { actions } => Some(Step::Actions(*actions)),
        _ => None,
    }))
}

enum Step<'a> {
    Uses(usize, &'a [Access]),
    Actions(ConsoleActions),
}

/// The states of a present's composition: it reads its planes.
#[must_use]
pub fn summarize_reads(subs: &[Subresource]) -> SegmentStates {
    let reads: Vec<Access> = subs
        .iter()
        .map(|&s| Access::new(s, State::SHADER_RESOURCE))
        .collect();
    summarize_accesses(std::iter::once(Step::Uses(0, reads.as_slice())))
}

fn summarize_accesses<'a>(steps: impl Iterator<Item = Step<'a>>) -> SegmentStates {
    struct Seen {
        entry: State,
        now: State,
        written: bool,
    }
    let mut out = SegmentStates::default();
    let mut seen: BTreeMap<Subresource, Seen> = BTreeMap::new();
    let mut needs: BTreeMap<Subresource, State> = BTreeMap::new();
    for step in steps {
        let (index, accesses) = match step {
            Step::Uses(i, a) => (i, a),
            Step::Actions(a) => {
                out.actions = out.actions.union(a);
                out.action_count += 1;
                continue;
            }
        };
        needs.clear();
        for a in accesses {
            needs
                .entry(a.sub)
                .and_modify(|s| *s = s.combine(a.state))
                .or_insert(a.state);
        }
        for (&sub, &state) in &needs {
            match seen.get_mut(&sub) {
                None => {
                    seen.insert(
                        sub,
                        Seen {
                            entry: state,
                            now: state,
                            written: state.is_write(),
                        },
                    );
                }
                Some(s) => {
                    if s.now != state {
                        let barrier = Barrier {
                            target: Target::Sub(sub),
                            before: s.now,
                            after: state,
                        };
                        out.internal.push((index, barrier));
                        s.now = state;
                        s.written = true;
                    }
                    s.written |= state.is_write();
                }
            }
        }
    }
    for (sub, s) in seen {
        out.entry.push(Access::new(sub, s.entry));
        out.exit.push(Access::new(sub, s.now));
        if s.written {
            out.written.push(sub);
        }
    }
    out
}

#[derive(Clone, Debug)]
struct Track {
    state: State,
    last_write: Option<Mark>,
    /// The last read on each queue since the last write.
    reads: Vec<Mark>,
}

/// What a segment needs before it runs: barriers on its queue, and points
/// of other queues to wait for.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Entry {
    pub barriers: Vec<Barrier>,
    pub waits: Vec<Mark>,
}

/// The host state of every sub-resource, in submission order.
#[derive(Clone, Debug, Default)]
pub struct Tracker {
    subs: HashMap<Subresource, Track>,
    counts: HashMap<ResourceId, u32>,
}

impl Tracker {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// A resource of `subresources` sub-resources, all in `state`.
    pub fn declare(&mut self, resource: ResourceId, subresources: u32, state: State) {
        self.counts.insert(resource, subresources);
        for index in 0..subresources {
            let track = Track {
                state,
                last_write: None,
                reads: Vec::new(),
            };
            self.subs.insert(Subresource { resource, index }, track);
        }
    }

    /// The state a sub-resource is in now (an undeclared one is common).
    #[must_use]
    pub fn state(&self, sub: Subresource) -> State {
        self.subs.get(&sub).map_or(State::COMMON, |t| t.state)
    }

    /// The stitch list and waits for a segment about to be submitted on
    /// `queue`.
    #[must_use]
    pub fn enter(&self, queue: Queue, states: &SegmentStates) -> Entry {
        let mut entry = Entry::default();
        let mut waits: BTreeMap<Queue, u64> = BTreeMap::new();
        let mut wait = |m: Option<Mark>| {
            if let Some(m) = m
                && m.queue != queue
            {
                let w = waits.entry(m.queue).or_insert(0);
                *w = (*w).max(m.pos);
            }
        };
        let mut barriers = Vec::new();
        for access in &states.entry {
            let Some(track) = self.subs.get(&access.sub) else {
                if access.state != State::COMMON {
                    barriers.push(Barrier {
                        target: Target::Sub(access.sub),
                        before: State::COMMON,
                        after: access.state,
                    });
                }
                continue;
            };
            let changes = track.state != access.state;
            if changes {
                barriers.push(Barrier {
                    target: Target::Sub(access.sub),
                    before: track.state,
                    after: access.state,
                });
            }
            wait(track.last_write);
            if changes || states.written.binary_search(&access.sub).is_ok() {
                for &r in &track.reads {
                    wait(Some(r));
                }
            }
        }
        entry.barriers = self.merge(barriers);
        entry.waits = waits
            .into_iter()
            .map(|(queue, pos)| Mark { queue, pos })
            .collect();
        entry
    }

    /// Records that the segment ran at `mark`.
    pub fn leave(&mut self, mark: Mark, states: &SegmentStates) {
        for (i, access) in states.exit.iter().enumerate() {
            let entry_state = states.entry[i].state;
            let track = self.subs.entry(access.sub).or_insert(Track {
                state: State::COMMON,
                last_write: None,
                reads: Vec::new(),
            });
            let changed = track.state != entry_state;
            if changed || states.written.binary_search(&access.sub).is_ok() {
                track.last_write = Some(mark);
                track.reads.clear();
            } else {
                track.reads.retain(|r| r.queue != mark.queue);
                track.reads.push(mark);
            }
            track.state = access.state;
        }
    }

    /// Barriers of one resource that cover every sub-resource with the same
    /// change become one whole-resource barrier.
    fn merge(&self, barriers: Vec<Barrier>) -> Vec<Barrier> {
        let mut by_resource: BTreeMap<ResourceId, Vec<Barrier>> = BTreeMap::new();
        for b in barriers {
            if let Target::Sub(s) = b.target {
                by_resource.entry(s.resource).or_default().push(b);
            }
        }
        let mut out = Vec::new();
        for (resource, group) in by_resource {
            let count = self.counts.get(&resource).copied().unwrap_or(0);
            let same = group
                .iter()
                .all(|b| b.before == group[0].before && b.after == group[0].after);
            if count > 1 && group.len() == count as usize && same {
                out.push(Barrier {
                    target: Target::Whole(resource),
                    before: group[0].before,
                    after: group[0].after,
                });
            } else {
                out.extend(group);
            }
        }
        out
    }
}

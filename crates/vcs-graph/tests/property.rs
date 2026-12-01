//! Random frames on the fake backend: the submission order respects every
//! edge and each queue's order, and the simulated card, run in a seeded
//! random interleaving, sees no wrong state and no race.

mod common;

use std::time::Duration;

use common::{check_card, check_order, label, list, runner, runner_cpu, wait, work};
use vcs_graph::{
    Command, Compare, FenceId, Frame, LabelOp, List, Placement, Plane, Queue, QueueKind, Rect,
    ResourceId, Scaling, State, Subresource, WaitMemory, Width, WriteLabel,
};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        // splitmix64
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
    fn pick<T: Copy>(&mut self, xs: &[T]) -> T {
        xs[self.below(xs.len() as u64) as usize]
    }
}

const QUEUES: [Queue; 4] = [
    Queue::GRAPHICS,
    Queue::COMPUTE,
    Queue::new(QueueKind::Compute, 1),
    Queue::COPY,
];
const ADDRS: [u64; 3] = [0x100, 0x200, 0x300];
const STATES: [State; 6] = [
    State::RENDER_TARGET,
    State::UNORDERED_ACCESS,
    State::SHADER_RESOURCE,
    State::COPY_SOURCE,
    State::COPY_DEST,
    State::DEPTH_WRITE,
];
const RESOURCES: u32 = 3;
const SUBS: u32 = 2;

fn command(rng: &mut Rng) -> Command {
    match rng.below(10) {
        0..=5 => {
            let n = rng.below(3);
            let accesses: Vec<_> = (0..n)
                .map(|_| {
                    let sub = Subresource::new(
                        rng.below(u64::from(RESOURCES)) as u32,
                        rng.below(u64::from(SUBS)) as u32,
                    );
                    (sub, rng.pick(&STATES))
                })
                .collect();
            work(&accesses)
        }
        6 | 7 => {
            let op = rng.pick(&[
                LabelOp::Set,
                LabelOp::Set,
                LabelOp::SetBits,
                LabelOp::ClearBits,
                LabelOp::Add,
            ]);
            label(WriteLabel::with_op(
                rng.pick(&ADDRS),
                Width::W32,
                op,
                rng.below(4),
            ))
        }
        _ => {
            let addr = rng.pick(&ADDRS);
            let w = match rng.below(3) {
                0 => WaitMemory::bits_set(addr, Width::W32, 1 << rng.below(2)),
                1 => WaitMemory::bits_clear(addr, Width::W32, 1 << rng.below(2)),
                _ => {
                    let c = rng.pick(&[
                        Compare::Equal,
                        Compare::GreaterEqual,
                        Compare::NotEqual,
                        Compare::Less,
                    ]);
                    // Every wait can be met (`Less` than 0 could not): one
                    // that cannot holds its queue for good, as it hangs the
                    // console.
                    WaitMemory::new(addr, Width::W32, c, 1 + rng.below(3))
                }
            };
            wait(w)
        }
    }
}

fn frame(rng: &mut Rng, fences: &mut [u64; 2]) -> Frame {
    let pool: Vec<List> = (0..4)
        .map(|_| list((0..=rng.below(6)).map(|_| command(rng)).collect()))
        .collect();
    let mut f = Frame::new();
    for _ in 0..=rng.below(8) {
        let q = rng.pick(&QUEUES);
        match rng.below(10) {
            0..=5 => {
                // Lists drawn from a small pool, so some are named twice.
                let lists: Vec<List> = (0..=rng.below(3))
                    .map(|_| pool[rng.below(4) as usize].clone())
                    .collect();
                f.execute(q, &lists);
            }
            6 => {
                // One queue signals each fence, so its value only grows on
                // the card too (a fence set lower would leave waits stuck,
                // on the console as here).
                let k = rng.below(2) as usize;
                let q = QUEUES[k];
                fences[k] += 1;
                if rng.below(2) == 0 {
                    f.signal_at(q, FenceId(k as u32), fences[k], 0x400 + 8 * k as u64);
                } else {
                    f.signal(q, FenceId(k as u32), fences[k]);
                }
            }
            7 => {
                // Only for values signalled already, so the card can finish.
                let k = rng.below(2) as usize;
                if fences[k] > 0 {
                    f.wait_fence(q, FenceId(k as u32), 1 + rng.below(fences[k]));
                }
            }
            _ => {
                let planes: Vec<Plane> = (0..rng.below(3))
                    .map(|_| Plane {
                        sub: Subresource::new(rng.below(u64::from(RESOURCES)) as u32, 0),
                        source: Rect {
                            left: 0,
                            top: 0,
                            right: 64,
                            bottom: 64,
                        },
                        placement: Placement::FULL,
                        scaling: Scaling::Default,
                        token: 0,
                    })
                    .collect();
                f.present(Queue::GRAPHICS, &planes);
            }
        }
    }
    f
}

/// A value that meets `w`.
fn meeting(w: &WaitMemory) -> u64 {
    let r = w.reference;
    [r, r + 1, r.wrapping_sub(1), 0, w.mask, 0xFFFF_FFFF]
        .into_iter()
        .find(|&v| w.holds_for(v))
        .expect("the generator makes waits that can be met")
}

#[test]
fn submission_order_respects_every_edge_on_random_frames() {
    let mut released = 0;
    let mut edges = 0;
    let mut evaluable_off = 0;
    for case in 0..300u64 {
        let mut rng = Rng(case);
        // Both modes of `VCSTORE_LABEL_FENCE`, alternately.
        let label_fence = case % 2 == 0;
        let make = if label_fence { runner } else { runner_cpu };
        let (mut r, memory) = make(case + 1, 1 + (case % 3) as usize, 2);
        for res in 0..RESOURCES {
            r.declare(ResourceId(res), SUBS, State::COMMON);
            r.queues_mut().declare(ResourceId(res), SUBS, State::COMMON);
        }
        let mut fences = [0u64; 2];
        for _ in 0..3 {
            let f = frame(&mut rng, &mut fences);
            let id = r.push(&f).expect("a frame the console would run");
            // A wait nothing in the frame meets holds its queue and is
            // never let go; the CPU writes the value, as a title thread
            // would, and the queue moves on.
            let mut spins = 0;
            while !r.finish(Some(Duration::from_millis(2))) {
                spins += 1;
                assert!(spins < 500, "case {case}: {}", r.stuck());
                for h in r.stuck().held {
                    if let Some(w) = h.wait {
                        memory.cpu_write(w.addr, meeting(&w));
                        released += 1;
                    }
                }
            }
            let report = r.report(id);
            check_order(&report);
            edges += report.counters.waits_edge;
            if label_fence {
                assert_eq!(
                    report.counters.waits_evaluable,
                    report.counters.waits_edge + report.counters.waits_met
                );
            } else {
                assert_eq!(report.counters.waits_edge + report.counters.waits_met, 0);
                evaluable_off += report.counters.waits_evaluable;
            }
        }
        check_card(&r);
    }
    // The generator reaches both kinds of waits.
    assert!(
        edges > 0 && released > 0 && evaluable_off > 0,
        "edges {edges}, released by the CPU {released}, evaluable with the switch off {evaluable_off}"
    );
}

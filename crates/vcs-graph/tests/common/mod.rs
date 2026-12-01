//! Helpers shared by the integration tests.
#![allow(dead_code)]

use std::sync::Arc;
use std::time::Duration;

use vcs_graph::fake::{FakeMemory, FakeQueues, FakeTranslator};
use vcs_graph::{
    Access, Command, Config, List, Report, Runner, State, Subresource, WaitMemory, WriteLabel,
};

pub type FakeRunner = Runner<FakeTranslator, FakeQueues, FakeMemory>;

pub fn work(accesses: &[(Subresource, State)]) -> Command {
    Command::Work {
        words: vec![0xC0DE],
        accesses: accesses.iter().map(|&(s, st)| Access::new(s, st)).collect(),
    }
}

pub fn wait(w: WaitMemory) -> Command {
    Command::WaitMemory(w)
}

pub fn label(l: WriteLabel) -> Command {
    Command::WriteLabel(l)
}

pub fn list(commands: Vec<Command>) -> List {
    commands.into()
}

/// A runner with label->fence on (`VCSTORE_LABEL_FENCE=1`).
pub fn runner(seed: u64, workers: usize, stall_ms: u64) -> (FakeRunner, Arc<FakeMemory>) {
    runner_with(FakeTranslator::default(), seed, workers, stall_ms, true)
}

/// A runner as by default: every memory wait goes the CPU path.
pub fn runner_cpu(seed: u64, workers: usize, stall_ms: u64) -> (FakeRunner, Arc<FakeMemory>) {
    runner_with(FakeTranslator::default(), seed, workers, stall_ms, false)
}

pub fn runner_with(
    translator: FakeTranslator,
    seed: u64,
    workers: usize,
    stall_ms: u64,
    label_fence: bool,
) -> (FakeRunner, Arc<FakeMemory>) {
    let memory = Arc::new(FakeMemory::default());
    let queues = FakeQueues::new(Arc::clone(&memory), seed);
    // `stall_ms`: how long a frame may stay held before `run_frame` reports
    // it stuck (the work stays held); the watchdog logs at the same pace.
    let config = Config {
        workers,
        watchdog: Duration::from_millis(stall_ms),
        hang: Some(Duration::from_millis(stall_ms)),
        label_fence,
    };
    (
        Runner::new(Arc::new(translator), queues, Arc::clone(&memory), config),
        memory,
    )
}

/// Every edge of the graph goes forward in the submission order, every
/// node was submitted once, and each queue kept the title's order.
pub fn check_order(report: &Report) {
    let n = report.graph.len();
    let mut at = vec![usize::MAX; n];
    for (i, node) in report.order.iter().enumerate() {
        assert_eq!(at[node.index()], usize::MAX, "{node:?} submitted twice");
        at[node.index()] = i;
    }
    assert!(
        at.iter().all(|&a| a != usize::MAX),
        "a node was not submitted"
    );
    for (from, to, kind) in report.graph.edges() {
        assert!(
            at[from.index()] < at[to.index()],
            "edge {from:?} -> {to:?} ({kind:?}) broken"
        );
    }
    for chain in report.graph.queues().values() {
        assert!(
            chain
                .windows(2)
                .all(|p| at[p[0].index()] < at[p[1].index()])
        );
    }
}

/// The simulated card ran everything with no state or race error.
pub fn check_card(r: &FakeRunner) {
    let q = r.queues();
    assert!(q.errors.is_empty(), "card errors: {:#?}", q.errors);
    assert!(q.idle(), "the card did not run everything: {:?}", q.heads());
}

//! [`HostCommands`] on `vcs-gpu-back`'s fake host, for tests: each work is logged, and
//! its accesses go into the fake list, where the fake host checks that every
//! sub-resource is in the state the work uses it in.

use std::sync::Mutex;

use vcs_gpu_back::fake::{FakeHost, FakeOp, FakeRec};
use vcs_graph::{Access, Plane, Queue, State};

use crate::encode::{HostCommands, Skip};
pub use crate::encode::KeptOnCard as Kept;
use crate::stream::Call;
use crate::work::Work;

/// [`HostCommands::kept_on_card`] as a test gives it.
pub type KeptOnCard = fn(&Work) -> Kept;

/// Logs what it is given.
#[derive(Default)]
pub struct FakeCommands {
    /// Works recorded, in the order the workers recorded them.
    pub log: Mutex<Vec<Work>>,
    /// Refuse works of this kind (to test skips): a call with the kind's shape.
    pub refuse: Option<fn(&Call) -> bool>,
    /// What a work's descriptor tables are taken to show ([`HostCommands::table_reads`]).
    pub table_reads: Option<fn(&Work) -> Vec<vcs_mem::Span>>,
    /// What a work's programs write through its descriptor tables ([`HostCommands::table_writes`]).
    pub table_writes: Option<fn(&Work) -> Vec<vcs_mem::Span>>,
    /// Root read-write views whose writes stay on the card ([`HostCommands::kept_on_card`]).
    pub kept_on_card: Option<KeptOnCard>,
    /// Whether a work's programs pick buffers from the whole heap
    /// ([`HostCommands::whole_heap_reads`]: then the spans of `HEAP_SPANS`).
    pub whole_heap: Option<fn(&Work) -> bool>,
}

/// What a fake heap's buffer views show ([`FakeCommands::whole_heap`]).
pub const HEAP_SPANS: [vcs_mem::Span; 2] = [vcs_mem::Span::new(0x7200_0000, 0x7200_1000), vcs_mem::Span::new(0x7300_0000, 0x7300_0100)];

impl FakeCommands {
    /// The ops of the works recorded.
    #[must_use]
    pub fn ops(&self) -> Vec<Call> {
        self.log
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .map(|w| w.op.clone())
            .collect()
    }
}

impl HostCommands<FakeHost> for FakeCommands {
    fn record(&self, _: &FakeHost, rec: &mut FakeRec, work: &Work, accesses: &[Access], _: &mut Vec<u64>) -> Result<(), Skip> {
        if self.refuse.is_some_and(|f| f(&work.op)) {
            return Err(Skip::Unsupported("refused by the test"));
        }
        rec.ops.push(FakeOp::Work(accesses.to_vec()));
        self.log
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(work.clone());
        Ok(())
    }

    fn table_reads(&self, work: &Work) -> Vec<vcs_mem::Span> {
        self.table_reads.map_or_else(Vec::new, |f| f(work))
    }

    fn table_writes(&self, work: &Work) -> Vec<vcs_mem::Span> {
        self.table_writes.map_or_else(Vec::new, |f| f(work))
    }

    fn whole_heap_reads(&self, work: &Work) -> Option<std::sync::Arc<Vec<vcs_mem::Span>>> {
        self.whole_heap.is_some_and(|f| f(work)).then(|| std::sync::Arc::new(HEAP_SPANS.to_vec()))
    }

    fn kept_on_card(&self, work: &Work) -> Kept {
        self.kept_on_card.map_or_else(Kept::default, |f| f(work))
    }

    fn compose(&self, _: &FakeHost, rec: &mut FakeRec, _: Queue, planes: &[Plane]) {
        rec.ops.push(FakeOp::Work(
            planes
                .iter()
                .map(|p| Access::new(p.sub, State::SHADER_RESOURCE))
                .collect(),
        ));
    }
}

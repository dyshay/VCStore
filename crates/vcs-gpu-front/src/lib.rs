//! `gpu-front`: the title's command lists into `vcs-graph`'s work graph, and the encoder
//! that records the graph's segments as host commands.
//!
//! New code. `VIctory` keeps the console's put limits at zero so that every command
//! reaches a list method as a call (its `victory-gpu/src/list.rs`); it has no decoder of
//! command buffers. `VCStore` does the same, and its list methods only append their
//! arguments to a stream ([`stream`]), by design.
//!
//! - [`stream`]: the call stream a list's methods write, and its reader.
//! - [`build`]: a stream into `vcs_graph`'s commands: works with the sub-resources they
//!   use (the graph derives every transition from them) and their footprint in title
//!   memory, memory waits (where the graph cuts segments), value writes (labels), and
//!   console cache actions. Independent of D3D12; runs on the workers.
//! - [`work`]: a work's words: the state it runs with, so a segment needs nothing from
//!   the segment before it, and what it reads, writes, and writes unnamed.
//! - [`indirect`]: command signatures, the memory indirect execution reads, the host's
//!   layout of a record, and the check of records on the CPU.
//! - [`objects`]: what the front asks the device layer (resources' places in title
//!   memory, signatures, table entries).
//! - [`binding`]: where a host pipeline takes the title's root arguments (the translated
//!   shaders' user data and root views), and the values put there.
//! - [`encode`]: `vcs_gpu_back::Encoder` over a [`encode::HostCommands`], with counts of
//!   what it recorded and of what it skipped, by reason ([`encode::EncodeStats`]);
//!   [`d3d12`] records Direct3D 12 commands (dispatch, draw, indexed draw, indirect
//!   execution, copies, clears); [`fake`] logs them on the CPU.
//! - [`meshclamp`]: which indirect executions of a segment share one normalise pass
//!   (their records bounded on the card).
//! - [`events`]: a census of the GPU events `mem` does not model yet (page remaps on a
//!   queue, labels inside a segment, top-of-pipe writes and clock values), for the log.
//! - [`marker`]: a line per recorded work for device-removed reports
//!   (`VCSTORE_DRAW_MARKERS`, a diagnostic).
//!
//! # What `mem` is told
//!
//! For each work, at recording: what it reads (staged to the card before its segment
//! runs), what it writes at bytes it names (landed after its fence), and what it may
//! write at addresses a shader computes (**unnamed**: read-write views from root
//! arguments and descriptor tables, the view's resource from the view's address on),
//! which `mem` makes class S. A work the host could not record declares its reads only.
//!
//! # Device tests
//!
//! The tests in [`d3d12`] that need a device run only with `VCSTORE_TEST_DEVICE` set
//! (`1`: the default adapter, `warp`: WARP).

pub mod binding;
pub mod build;
pub mod byaddr;
#[cfg(windows)]
pub mod d3d12;
pub mod encode;
pub mod events;
pub mod fake;
pub mod indirect;
pub mod marker;
pub mod meshclamp;
pub mod objects;
pub mod stream;
pub mod words;
pub mod work;

pub use build::{Built, Counters, build, segment_footprint};
pub use encode::{EncodeCounters, EncodeStats, FrontEncoder, HostCommands, Skip};
pub use indirect::{Argument, Signature};
pub use objects::{FakeObjects, Objects, ResourceInfo, TableUsage, TableView};
pub use stream::{Bind, Call, PipelineId, RootSigId, RootValue, SignatureId};
pub use work::{Footprint, Work};

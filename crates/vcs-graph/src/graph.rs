//! The work graph of one frame (design part 2, 4.2).
//!
//! The unit is the **segment**: the commands of one list between two memory
//! waits. Its identity is (submission, position in the submission, part),
//! not the list, since one list may be named twice in a submission.
//!
//! Nodes are made in the title's call order, and each queue's nodes are
//! chained in the order the queue runs them: the call order, except that
//! the commands of a list executed before it was closed (kicked off later)
//! go before the work the title queued behind that list, which waits until
//! the list is closed ([`Slot`]). Edges added on top: a fence wait after the
//! signal that meets it, and a memory wait after the label that meets it
//! when the graph can tell, write by write, which label that is
//! ([`WaitResolution`]). Resource order is not an edge of the graph: it is
//! fixed when segments are submitted (see `states`).

use std::collections::BTreeMap;
use std::ops::Range;

use crate::frame::{Call, Frame};
use crate::model::{
    Command, FenceId, LabelOp, List, MAX_PLANES, OpenId, Plane, PresentFlags, Queue, QueueKind,
    SyncFlags, WaitEngines, WaitMemory, Width, WriteLabel,
};

/// A node of one frame's graph, by its place in the graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct NodeId(pub u32);

impl NodeId {
    #[must_use]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// Which part of which list of which submission a segment is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SegmentId {
    /// Submission number, counted over the runner's life.
    pub submission: u32,
    /// The list's position in its submission.
    pub position: u32,
    /// The part of the list, counted from 0 at each memory wait.
    pub part: u32,
}

/// A point in a queue's host work: after its `pos`-th operation. Position
/// 0 is before anything.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Mark {
    pub queue: Queue,
    pub pos: u64,
}

/// What a memory wait became.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaitResolution {
    /// Met before any label of this graph that is not already before it:
    /// by the value known when the graph was built (written by `prior`, a
    /// host operation of an earlier frame, if any), or by a label the wait
    /// is already ordered after.
    Met { prior: Option<Mark> },
    /// Met by this label (or signal) of the graph: an ordering edge.
    Edge(NodeId),
    /// The graph cannot tell: `mem` says when the value is there.
    Cpu(CpuReason),
}

/// Why a wait goes the CPU path.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CpuReason {
    /// The value before the graph is not known, or the CPU may write it.
    Unknown,
    /// A write to an overlapping address of another width or place.
    Overlap,
    /// The writes that may come before the wait are not in one order.
    Unordered,
    /// A write whose value is not known (a timestamp).
    Opaque,
    /// No write of the graph meets it.
    NotMet,
    /// The graph could follow it (it would be `Met` or `Edge`), but
    /// label->fence is off: counted for open question 3 of the design.
    Evaluable,
}

impl WaitResolution {
    /// Whether the graph could follow the wait write by write.
    #[must_use]
    pub const fn evaluable(self) -> bool {
        !matches!(self, Self::Cpu(r) if !matches!(r, CpuReason::Evaluable))
    }
}

#[derive(Clone, Debug)]
pub enum NodeKind {
    /// Commands `range` of `list`: no memory wait among them. Labels among
    /// them are separate nodes after the segment.
    Segment {
        id: SegmentId,
        list: List,
        range: Range<usize>,
    },
    WaitMemory {
        wait: WaitMemory,
        resolution: WaitResolution,
    },
    Label(WriteLabel),
    Signal {
        fence: FenceId,
        value: u64,
        addr: Option<u64>,
        sync: SyncFlags,
    },
    WaitFence {
        fence: FenceId,
        value: u64,
        signal: Option<NodeId>,
        engines: WaitEngines,
    },
    Present {
        planes: Vec<Plane>,
        flags: PresentFlags,
    },
}

#[derive(Clone, Debug)]
pub struct Node {
    pub queue: Queue,
    pub kind: NodeKind,
}

impl Node {
    /// The write to title memory the node makes, if any.
    #[must_use]
    pub fn write(&self) -> Option<WriteLabel> {
        match self.kind {
            NodeKind::Label(label) => Some(label),
            NodeKind::Signal {
                value,
                addr: Some(addr),
                ..
            } => Some(WriteLabel::set(addr, Width::W64, value)),
            _ => None,
        }
    }

    /// Whether the translator makes a buffer for it.
    #[must_use]
    pub const fn translated(&self) -> bool {
        matches!(
            self.kind,
            NodeKind::Segment { .. } | NodeKind::Present { .. }
        )
    }
}

/// Why an edge is there.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EdgeKind {
    /// The title's call order on one queue.
    Queue,
    /// A memory wait after the label that meets it.
    Label,
    /// A fence wait after the signal that meets it.
    Fence,
}

/// What the graph needs to know of a value before the frame: the value
/// and the host operation of an earlier frame that wrote it, if the graph
/// runner wrote it. `None` when it is not known or the CPU may write it.
pub trait KnownValues {
    fn known(&self, addr: u64, width: Width) -> Option<(u64, Option<Mark>)>;
}

/// Nothing is known: every wait not met by an ancestor goes the CPU path.
pub struct NothingKnown;

impl KnownValues for NothingKnown {
    fn known(&self, _: u64, _: Width) -> Option<(u64, Option<Mark>)> {
        None
    }
}

/// The value a graph leaves at an address it writes, for the next frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FinalValue {
    pub addr: u64,
    pub width: Width,
    /// The value and the last node writing it; `None` if not known.
    pub value: Option<(u64, NodeId)>,
}

/// One place in the order a queue runs things.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Slot {
    Node(NodeId),
    /// A list executed open: what follows waits until it is closed; its
    /// kicked-off commands go before it.
    Open(OpenId),
    /// A list open before these calls and closed by them: where it stood.
    Closed(OpenId),
}

/// A call the console would refuse.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CallError {
    /// A queue the console cannot have (a second graphics queue).
    Queue(Queue),
    /// More planes than a present can show.
    Planes(usize),
    /// A frame token given with lists on a queue that is not the graphics
    /// queue.
    Token(Queue),
    /// A kickoff or close of a list that is not open.
    NotOpen(OpenId),
    /// An open list executed again before it was closed.
    AlreadyOpen(OpenId),
}

impl std::fmt::Display for CallError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Queue(q) => write!(f, "{q:?} cannot exist: one graphics queue only"),
            Self::Planes(n) => write!(f, "{n} planes: a present shows at most {MAX_PLANES}"),
            Self::Token(q) => write!(f, "a frame token with lists on {q:?}: graphics only"),
            Self::NotOpen(l) => write!(f, "{l:?} is not open"),
            Self::AlreadyOpen(l) => write!(f, "{l:?} is open already"),
        }
    }
}

impl std::error::Error for CallError {}

/// Where new nodes go in their queue's order.
#[derive(Clone, Copy)]
enum Place {
    Back,
    Before(OpenId),
}

#[derive(Clone, Debug, Default)]
pub struct Graph {
    nodes: Vec<Node>,
    preds: Vec<Vec<(NodeId, EdgeKind)>>,
    succs: Vec<Vec<NodeId>>,
    queues: BTreeMap<Queue, Vec<NodeId>>,
    lanes: BTreeMap<Queue, Vec<Slot>>,
    open_after: Vec<(OpenId, Queue)>,
    /// The frame token each node's lists were executed with.
    tokens: Vec<Option<u64>>,
    final_values: Vec<FinalValue>,
}

impl Graph {
    /// Builds the graph of `frame`, which opens no list it does not close.
    /// Submissions are numbered from `first_submission`. With `label_fence`
    /// off, every memory wait goes the CPU path; those the graph could
    /// follow are marked [`CpuReason::Evaluable`].
    ///
    /// Panics on a call the console would refuse; the runner uses
    /// [`Graph::try_build`].
    #[must_use]
    pub fn build(
        frame: &Frame,
        first_submission: u32,
        known: &dyn KnownValues,
        label_fence: bool,
    ) -> Self {
        match Self::try_build(frame, first_submission, known, label_fence, &[]) {
            Ok(g) => g,
            Err(e) => panic!("a call the console would refuse: {e}"),
        }
    }

    /// Builds the graph of `frame` with the lists `open` (in the order they
    /// were executed) still open from earlier calls, or refuses it.
    pub fn try_build(
        frame: &Frame,
        first_submission: u32,
        known: &dyn KnownValues,
        label_fence: bool,
        open: &[(OpenId, Queue)],
    ) -> Result<Self, CallError> {
        let mut g = Self::default();
        let mut opened: Vec<(OpenId, Queue)> = open.to_vec();
        for &(id, q) in open {
            g.lanes.entry(q).or_default().push(Slot::Open(id));
        }
        let mut submission = first_submission;
        for call in &frame.calls {
            if let Some(q) = call.queue()
                && !q.possible()
            {
                return Err(CallError::Queue(q));
            }
            match call {
                Call::Execute {
                    queue,
                    lists,
                    token,
                } => {
                    if token.is_some() && queue.kind != QueueKind::Graphics {
                        return Err(CallError::Token(*queue));
                    }
                    for (position, list) in lists.iter().enumerate() {
                        g.cut(
                            *queue,
                            Place::Back,
                            submission,
                            position as u32,
                            list,
                            *token,
                        );
                    }
                    submission = submission.wrapping_add(1);
                }
                Call::ExecuteOpen { queue, list } => {
                    if opened.iter().any(|(l, _)| l == list) {
                        return Err(CallError::AlreadyOpen(*list));
                    }
                    opened.push((*list, *queue));
                    g.lanes.entry(*queue).or_default().push(Slot::Open(*list));
                }
                Call::Kickoff { list, commands } | Call::Close { list, commands } => {
                    let Some(&(_, queue)) = opened.iter().find(|(l, _)| l == list) else {
                        return Err(CallError::NotOpen(*list));
                    };
                    g.cut(queue, Place::Before(*list), submission, 0, commands, None);
                    submission = submission.wrapping_add(1);
                    if matches!(call, Call::Close { .. }) {
                        opened.retain(|(l, _)| l != list);
                        let was_open = open.iter().any(|(l, _)| l == list);
                        let lane = g.lanes.entry(queue).or_default();
                        if let Some(at) = lane.iter().position(|s| *s == Slot::Open(*list)) {
                            if was_open {
                                lane[at] = Slot::Closed(*list);
                            } else {
                                lane.remove(at);
                            }
                        }
                    }
                }
                Call::Signal {
                    queue,
                    fence,
                    value,
                    addr,
                    sync,
                } => {
                    g.push(
                        *queue,
                        Place::Back,
                        NodeKind::Signal {
                            fence: *fence,
                            value: *value,
                            addr: *addr,
                            sync: *sync,
                        },
                        None,
                    );
                }
                Call::WaitFence {
                    queue,
                    fence,
                    value,
                    engines,
                } => {
                    g.push(
                        *queue,
                        Place::Back,
                        NodeKind::WaitFence {
                            fence: *fence,
                            value: *value,
                            signal: None,
                            engines: *engines,
                        },
                        None,
                    );
                }
                Call::Present {
                    queue,
                    planes,
                    flags,
                } => {
                    if planes.len() > MAX_PLANES {
                        return Err(CallError::Planes(planes.len()));
                    }
                    g.push(
                        *queue,
                        Place::Back,
                        NodeKind::Present {
                            planes: planes.clone(),
                            flags: *flags,
                        },
                        None,
                    );
                }
            }
        }
        g.open_after = opened;
        g.chain_lanes();
        g.resolve_fences();
        g.resolve_waits(known, label_fence);
        g.final_values = g.compute_final_values(known);
        Ok(g)
    }

    /// Queue edges between the nodes of each queue, in the order it runs
    /// them.
    fn chain_lanes(&mut self) {
        let lanes: Vec<(Queue, Vec<NodeId>)> = self
            .lanes
            .iter()
            .map(|(q, slots)| {
                let nodes = slots
                    .iter()
                    .filter_map(|s| match s {
                        Slot::Node(n) => Some(*n),
                        _ => None,
                    })
                    .collect();
                (*q, nodes)
            })
            .collect();
        for (q, nodes) in lanes {
            for p in nodes.windows(2) {
                self.edge(p[0], p[1], EdgeKind::Queue);
            }
            if !nodes.is_empty() {
                self.queues.insert(q, nodes);
            }
        }
    }

    /// Cuts one list at its memory waits.
    fn cut(
        &mut self,
        queue: Queue,
        place: Place,
        submission: u32,
        position: u32,
        list: &List,
        token: Option<u64>,
    ) {
        let mut part = 0;
        let mut start = 0;
        let flush = |g: &mut Self, part: u32, range: Range<usize>| {
            let commands = &list[range.clone()];
            if commands
                .iter()
                .any(|c| !matches!(c, Command::WriteLabel(_)))
            {
                let id = SegmentId {
                    submission,
                    position,
                    part,
                };
                g.push(
                    queue,
                    place,
                    NodeKind::Segment {
                        id,
                        list: list.clone(),
                        range,
                    },
                    token,
                );
            }
            for c in commands {
                if let Command::WriteLabel(label) = c {
                    g.push(queue, place, NodeKind::Label(*label), token);
                }
            }
        };
        for (i, command) in list.iter().enumerate() {
            if let Command::WaitMemory(wait) = command {
                flush(self, part, start..i);
                let resolution = WaitResolution::Cpu(CpuReason::Unknown);
                self.push(
                    queue,
                    place,
                    NodeKind::WaitMemory {
                        wait: *wait,
                        resolution,
                    },
                    token,
                );
                part += 1;
                start = i + 1;
            }
        }
        flush(self, part, start..list.len());
    }

    fn push(&mut self, queue: Queue, place: Place, kind: NodeKind, token: Option<u64>) -> NodeId {
        let id = NodeId(self.nodes.len() as u32);
        self.nodes.push(Node { queue, kind });
        self.preds.push(Vec::new());
        self.succs.push(Vec::new());
        self.tokens.push(token);
        let lane = self.lanes.entry(queue).or_default();
        let at = match place {
            Place::Back => None,
            Place::Before(list) => lane.iter().position(|s| *s == Slot::Open(list)),
        };
        match at {
            Some(at) => lane.insert(at, Slot::Node(id)),
            None => lane.push(Slot::Node(id)),
        }
        id
    }

    fn edge(&mut self, from: NodeId, to: NodeId, kind: EdgeKind) {
        self.preds[to.index()].push((from, kind));
        self.succs[from.index()].push(to);
    }

    /// Whether there is a path from `from` to `to` (or they are the same).
    #[must_use]
    pub fn reaches(&self, from: NodeId, to: NodeId) -> bool {
        if from == to {
            return true;
        }
        let mut seen = vec![false; self.nodes.len()];
        let mut stack = vec![from];
        seen[from.index()] = true;
        while let Some(n) = stack.pop() {
            for &s in &self.succs[n.index()] {
                if s == to {
                    return true;
                }
                if !seen[s.index()] {
                    seen[s.index()] = true;
                    stack.push(s);
                }
            }
        }
        false
    }

    /// A fence wait goes after the first signal (in call order) of its fence
    /// to a value at least the one waited for that is not after the wait.
    /// The host fence does the waiting on the card; the edge keeps the
    /// signal submitted first. A wait no signal of the graph meets waits on
    /// the host fence alone.
    fn resolve_fences(&mut self) {
        for w in 0..self.nodes.len() {
            let NodeKind::WaitFence { fence, value, .. } = self.nodes[w].kind else {
                continue;
            };
            let w = NodeId(w as u32);
            let found = (0..self.nodes.len()).map(|s| NodeId(s as u32)).find(|&s| {
                matches!(self.nodes[s.index()].kind,
                    NodeKind::Signal { fence: f, value: v, .. } if f == fence && v >= value)
                    && !self.reaches(w, s)
            });
            if let Some(s) = found {
                self.edge(s, w, EdgeKind::Fence);
                if let NodeKind::WaitFence { signal, .. } = &mut self.nodes[w.index()].kind {
                    *signal = Some(s);
                }
            }
        }
    }

    /// The writes to `(addr, width)` among `nodes`, in one order if they
    /// have one.
    fn chain(&self, mut writes: Vec<NodeId>) -> Option<Vec<NodeId>> {
        // In a chain, the first reaches all the others, the next all but one,
        // and so on: sort by how many each reaches, then check the chain.
        let reached: Vec<usize> = writes
            .iter()
            .map(|&a| {
                writes
                    .iter()
                    .filter(|&&b| b != a && self.reaches(a, b))
                    .count()
            })
            .collect();
        let mut order: Vec<usize> = (0..writes.len()).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(reached[i]));
        writes = order.into_iter().map(|i| writes[i]).collect();
        writes
            .windows(2)
            .all(|p| self.reaches(p[0], p[1]))
            .then_some(writes)
    }

    /// The nodes writing `(addr, width)`, or `Err` when a write overlaps it
    /// at another place or width.
    fn writes_to(&self, addr: u64, width: Width) -> Result<Vec<NodeId>, CpuReason> {
        let mut writes = Vec::new();
        for (i, node) in self.nodes.iter().enumerate() {
            if let Some(label) = node.write()
                && label.overlaps(addr, width)
            {
                if label.addr != addr || label.width != width {
                    return Err(CpuReason::Overlap);
                }
                writes.push(NodeId(i as u32));
            }
        }
        Ok(writes)
    }

    /// Memory waits, in call order: each becomes an edge from the label
    /// that meets it when every write to its address that may come before
    /// it is known and in one order, and the value before the frame is
    /// known; otherwise it goes the CPU path (design part 2, 4.5).
    fn resolve_waits(&mut self, known: &dyn KnownValues, label_fence: bool) {
        for w in 0..self.nodes.len() {
            let NodeKind::WaitMemory { wait, .. } = self.nodes[w].kind else {
                continue;
            };
            let w = NodeId(w as u32);
            let resolution = match self.evaluate(w, &wait, known) {
                Ok(r) if label_fence => r,
                Ok(_) => WaitResolution::Cpu(CpuReason::Evaluable),
                Err(reason) => WaitResolution::Cpu(reason),
            };
            if let WaitResolution::Edge(l) = resolution {
                self.edge(l, w, EdgeKind::Label);
            }
            if let NodeKind::WaitMemory { resolution: r, .. } = &mut self.nodes[w.index()].kind {
                *r = resolution;
            }
        }
    }

    fn evaluate(
        &self,
        w: NodeId,
        wait: &WaitMemory,
        known: &dyn KnownValues,
    ) -> Result<WaitResolution, CpuReason> {
        let writes = self.writes_to(wait.addr, wait.width)?;
        // Writes after the wait cannot meet it.
        let before: Vec<NodeId> = writes
            .into_iter()
            .filter(|&x| !self.reaches(w, x))
            .collect();
        let chain = self.chain(before).ok_or(CpuReason::Unordered)?;
        let (mut value, prior) = known
            .known(wait.addr, wait.width)
            .ok_or(CpuReason::Unknown)?;
        // The writes the wait is already after: it sees at least the last.
        let ancestors = chain
            .iter()
            .rposition(|&x| self.reaches(x, w))
            .map_or(0, |i| i + 1);
        for &x in &chain[..ancestors] {
            value = self.apply(x, value).ok_or(CpuReason::Opaque)?;
        }
        if wait.holds_for(value) {
            let prior = if ancestors == 0 { prior } else { None };
            return Ok(WaitResolution::Met { prior });
        }
        for &x in &chain[ancestors..] {
            value = self.apply(x, value).ok_or(CpuReason::Opaque)?;
            if wait.holds_for(value) {
                return Ok(WaitResolution::Edge(x));
            }
        }
        Err(CpuReason::NotMet)
    }

    fn apply(&self, x: NodeId, value: u64) -> Option<u64> {
        self.nodes[x.index()].write().and_then(|l| l.apply(value))
    }

    fn compute_final_values(&self, known: &dyn KnownValues) -> Vec<FinalValue> {
        let mut places: Vec<(u64, Width)> = Vec::new();
        for node in &self.nodes {
            if let Some(l) = node.write()
                && !places.contains(&(l.addr, l.width))
            {
                places.push((l.addr, l.width));
            }
        }
        places
            .into_iter()
            .map(|(addr, width)| {
                let value = self.final_value(addr, width, known);
                FinalValue { addr, width, value }
            })
            .collect()
    }

    fn final_value(
        &self,
        addr: u64,
        width: Width,
        known: &dyn KnownValues,
    ) -> Option<(u64, NodeId)> {
        let chain = self.chain(self.writes_to(addr, width).ok()?)?;
        let last = *chain.last()?;
        let starts_with_set = matches!(self.nodes[chain[0].index()].write()?.op, LabelOp::Set);
        let mut value = match known.known(addr, width) {
            Some((v, _)) => v,
            None if starts_with_set => 0,
            None => return None,
        };
        for &x in &chain {
            value = self.apply(x, value)?;
        }
        Some((value, last))
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    #[must_use]
    pub fn node(&self, n: NodeId) -> &Node {
        &self.nodes[n.index()]
    }

    #[must_use]
    pub fn nodes(&self) -> &[Node] {
        &self.nodes
    }

    #[must_use]
    pub fn preds(&self, n: NodeId) -> &[(NodeId, EdgeKind)] {
        &self.preds[n.index()]
    }

    /// Every edge, as (from, to, kind).
    pub fn edges(&self) -> impl Iterator<Item = (NodeId, NodeId, EdgeKind)> + '_ {
        self.preds
            .iter()
            .enumerate()
            .flat_map(|(to, p)| p.iter().map(move |&(from, k)| (from, NodeId(to as u32), k)))
    }

    /// Each queue's nodes, in the order the queue runs them.
    #[must_use]
    pub fn queues(&self) -> &BTreeMap<Queue, Vec<NodeId>> {
        &self.queues
    }

    /// Each queue's order with the open lists in it: where kicked-off
    /// commands went, and what waits for a list to be closed.
    #[must_use]
    pub fn lanes(&self) -> &BTreeMap<Queue, Vec<Slot>> {
        &self.lanes
    }

    /// The lists still open after these calls, in the order they were
    /// executed.
    #[must_use]
    pub fn open_after(&self) -> &[(OpenId, Queue)] {
        &self.open_after
    }

    /// The frame token a node's lists were executed with.
    #[must_use]
    pub fn token(&self, n: NodeId) -> Option<u64> {
        self.tokens[n.index()]
    }

    #[must_use]
    pub fn final_values(&self) -> &[FinalValue] {
        &self.final_values
    }

    /// The segments, in call order.
    pub fn segments(&self) -> impl Iterator<Item = (NodeId, SegmentId)> + '_ {
        self.nodes
            .iter()
            .enumerate()
            .filter_map(|(i, n)| match n.kind {
                NodeKind::Segment { id, .. } => Some((NodeId(i as u32), id)),
                _ => None,
            })
    }
}

//! The title's queue calls, in its call order: a frame, or any part of one
//! (the runner takes them a few at a time, so the title can wait on the CPU
//! for work it submitted earlier in the same frame).

use crate::model::{FenceId, List, OpenId, Plane, PresentFlags, Queue, SyncFlags, WaitEngines};

/// One queue call of the title.
#[derive(Clone, Debug)]
pub enum Call {
    /// Closed lists submitted to a queue. One list may be named more than
    /// once. `token` is the frame token given with them (graphics queue
    /// only, as on the console).
    Execute {
        queue: Queue,
        lists: Vec<List>,
        token: Option<u64>,
    },
    /// A list executed before it is closed: its commands come with
    /// [`Call::Kickoff`] and [`Call::Close`], and run as they come. Later
    /// work on the queue waits until it is closed.
    ExecuteOpen { queue: Queue, list: OpenId },
    /// Commands of an open list sent to the card: a segment that filled up,
    /// or the title's kickoff.
    Kickoff { list: OpenId, commands: List },
    /// The open list is closed: its last commands.
    Close { list: OpenId, commands: List },
    /// A fence set to a value when the queue reaches this point. `addr` is
    /// where the fence's value lives in title memory, when the title
    /// placed it there (the title may then wait on it as on a label).
    Signal {
        queue: Queue,
        fence: FenceId,
        value: u64,
        addr: Option<u64>,
        /// Cache actions asked for with it (no host equivalent; carried).
        sync: SyncFlags,
    },
    /// The queue stands until the fence reaches the value.
    WaitFence {
        queue: Queue,
        fence: FenceId,
        value: u64,
        /// The engines that stop (the host stops the whole queue).
        engines: WaitEngines,
    },
    /// Planes shown, back to front (at most [`crate::MAX_PLANES`]). No
    /// plane shows black.
    Present {
        queue: Queue,
        planes: Vec<Plane>,
        flags: PresentFlags,
    },
}

impl Call {
    /// The queue it is made on (`None` for kickoffs and closes, which go to
    /// the queue their list was executed on).
    #[must_use]
    pub const fn queue(&self) -> Option<Queue> {
        match self {
            Self::Execute { queue, .. }
            | Self::ExecuteOpen { queue, .. }
            | Self::Signal { queue, .. }
            | Self::WaitFence { queue, .. }
            | Self::Present { queue, .. } => Some(*queue),
            Self::Kickoff { .. } | Self::Close { .. } => None,
        }
    }
}

/// The calls of one frame, or of part of one.
#[derive(Clone, Debug, Default)]
pub struct Frame {
    pub calls: Vec<Call>,
}

impl Frame {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn execute(&mut self, queue: Queue, lists: &[List]) -> &mut Self {
        self.calls.push(Call::Execute {
            queue,
            lists: lists.to_vec(),
            token: None,
        });
        self
    }

    /// Lists with the frame token they contribute to.
    pub fn execute_for(&mut self, queue: Queue, lists: &[List], token: u64) -> &mut Self {
        self.calls.push(Call::Execute {
            queue,
            lists: lists.to_vec(),
            token: Some(token),
        });
        self
    }

    pub fn execute_open(&mut self, queue: Queue, list: OpenId) -> &mut Self {
        self.calls.push(Call::ExecuteOpen { queue, list });
        self
    }

    pub fn kickoff(&mut self, list: OpenId, commands: List) -> &mut Self {
        self.calls.push(Call::Kickoff { list, commands });
        self
    }

    pub fn close(&mut self, list: OpenId, commands: List) -> &mut Self {
        self.calls.push(Call::Close { list, commands });
        self
    }

    pub fn signal(&mut self, queue: Queue, fence: FenceId, value: u64) -> &mut Self {
        self.calls.push(Call::Signal {
            queue,
            fence,
            value,
            addr: None,
            sync: SyncFlags::NONE,
        });
        self
    }

    /// A signal of a fence whose value the title can read at `addr`.
    pub fn signal_at(&mut self, queue: Queue, fence: FenceId, value: u64, addr: u64) -> &mut Self {
        self.calls.push(Call::Signal {
            queue,
            fence,
            value,
            addr: Some(addr),
            sync: SyncFlags::NONE,
        });
        self
    }

    pub fn wait_fence(&mut self, queue: Queue, fence: FenceId, value: u64) -> &mut Self {
        self.calls.push(Call::WaitFence {
            queue,
            fence,
            value,
            engines: WaitEngines::ALL,
        });
        self
    }

    pub fn present(&mut self, queue: Queue, planes: &[Plane]) -> &mut Self {
        self.present_with(queue, planes, PresentFlags::NONE)
    }

    pub fn present_with(
        &mut self,
        queue: Queue,
        planes: &[Plane],
        flags: PresentFlags,
    ) -> &mut Self {
        self.calls.push(Call::Present {
            queue,
            planes: planes.to_vec(),
            flags,
        });
        self
    }
}

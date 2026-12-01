//! The title's queue calls for one frame, in its call order.

use crate::model::{FenceId, List, Plane, Queue};

/// One queue call of the title.
#[derive(Clone, Debug)]
pub enum Call {
    /// Lists submitted to a queue. One list may be named more than once.
    Execute { queue: Queue, lists: Vec<List> },
    /// A fence set to a value when the queue reaches this point. `addr` is
    /// where the fence's value lives in title memory, when the title
    /// placed it there (the title may then wait on it as on a label).
    Signal {
        queue: Queue,
        fence: FenceId,
        value: u64,
        addr: Option<u64>,
    },
    /// The queue stands until the fence reaches the value.
    WaitFence {
        queue: Queue,
        fence: FenceId,
        value: u64,
    },
    /// Planes shown, back to front. No plane shows black.
    Present { queue: Queue, planes: Vec<Plane> },
}

/// The calls of one frame.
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
        });
        self
    }

    pub fn signal(&mut self, queue: Queue, fence: FenceId, value: u64) -> &mut Self {
        self.calls.push(Call::Signal {
            queue,
            fence,
            value,
            addr: None,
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
        });
        self
    }

    pub fn wait_fence(&mut self, queue: Queue, fence: FenceId, value: u64) -> &mut Self {
        self.calls.push(Call::WaitFence {
            queue,
            fence,
            value,
        });
        self
    }

    pub fn present(&mut self, queue: Queue, planes: &[Plane]) -> &mut Self {
        self.calls.push(Call::Present {
            queue,
            planes: planes.to_vec(),
        });
        self
    }
}

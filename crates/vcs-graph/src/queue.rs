//! The title's queues as the console places them.
//!
//! The console has exactly one graphics queue. Compute queues sit on a
//! hardware pipe (0-3) and a queue slot inside it (pipe 0: 0-5, pipe 1:
//! 0-2, pipes 2 and 3: 0-3), with a 4-bit priority relative to the other
//! queues of the same pipe; pipes 1 and 3 are the higher-priority pipes.
//! One DMA queue per engine. [`QueueSet`] refuses what the console would
//! refuse, so a title's queue layout reaches the backend as it was, and the
//! backend can map each compute queue's priority to the host's.

use std::collections::BTreeMap;
use std::fmt;

use crate::model::{Queue, QueueKind};

/// A queue's priority inside its pipe, as the console encodes it (a 4-bit
/// value: 0 medium, the default; 3, 5, 7 high to highest; 8, 0xA, 0xD
/// lowest to low).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct QueuePriority(pub u8);

impl QueuePriority {
    pub const MEDIUM: Self = Self(0);
    pub const HIGH: Self = Self(3);
    pub const HIGHER: Self = Self(5);
    pub const HIGHEST: Self = Self(7);
    pub const LOWEST: Self = Self(8);
    pub const LOWER: Self = Self(0xA);
    pub const LOW: Self = Self(0xD);

    /// From the console's queue flags (priority in bits 24-27).
    #[must_use]
    pub const fn from_flags(flags: u32) -> Self {
        Self(((flags >> 24) & 0xF) as u8)
    }

    /// Whether it is above the default.
    #[must_use]
    pub const fn above_default(self) -> bool {
        matches!(self.0, 3 | 5 | 7)
    }
}

/// Where a title queue sits on the console.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct QueueDesc {
    pub queue: Queue,
    /// Compute: the hardware pipe (0-3). DMA: the engine. Graphics: 0.
    pub pipe: u8,
    /// Compute: the queue slot inside the pipe. Others: 0.
    pub slot: u8,
    pub priority: QueuePriority,
}

impl QueueDesc {
    /// A queue at pipe 0, slot 0, default priority.
    #[must_use]
    pub const fn plain(queue: Queue) -> Self {
        Self {
            queue,
            pipe: 0,
            slot: 0,
            priority: QueuePriority::MEDIUM,
        }
    }

    /// Whether the console runs it ahead of others: a compute queue on a
    /// high-priority pipe (1 or 3) or with a priority above the default.
    #[must_use]
    pub const fn high_priority(&self) -> bool {
        matches!(self.queue.kind, QueueKind::Compute)
            && (self.pipe == 1 || self.pipe == 3 || self.priority.above_default())
    }
}

/// Why a queue was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QueueError {
    /// The console has one graphics queue only.
    SecondGraphics,
    /// A compute pipe or slot the console does not have.
    BadSlot { pipe: u8, slot: u8 },
    /// The slot is taken by another queue.
    Taken(Queue),
    /// The queue was declared already.
    Exists(Queue),
}

impl fmt::Display for QueueError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SecondGraphics => write!(f, "only one graphics queue can exist"),
            Self::BadSlot { pipe, slot } => {
                write!(f, "no compute queue slot {slot} on pipe {pipe}")
            }
            Self::Taken(q) => write!(f, "the slot is taken by {q:?}"),
            Self::Exists(q) => write!(f, "{q:?} exists already"),
        }
    }
}

impl std::error::Error for QueueError {}

/// The slots of each compute pipe.
const SLOTS: [u8; 4] = [6, 3, 4, 4];

/// The title's queues, checked as the console checks them.
#[derive(Clone, Debug, Default)]
pub struct QueueSet {
    queues: BTreeMap<Queue, QueueDesc>,
}

impl QueueSet {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Declares a queue.
    pub fn declare(&mut self, desc: QueueDesc) -> Result<(), QueueError> {
        let q = desc.queue;
        if !q.possible() {
            return Err(QueueError::SecondGraphics);
        }
        if self.queues.contains_key(&q) {
            return Err(QueueError::Exists(q));
        }
        if q.kind == QueueKind::Compute {
            let ok = SLOTS
                .get(desc.pipe as usize)
                .is_some_and(|&n| desc.slot < n);
            if !ok {
                return Err(QueueError::BadSlot {
                    pipe: desc.pipe,
                    slot: desc.slot,
                });
            }
            if let Some(other) = self.queues.values().find(|d| {
                d.queue.kind == QueueKind::Compute && d.pipe == desc.pipe && d.slot == desc.slot
            }) {
                return Err(QueueError::Taken(other.queue));
            }
        }
        self.queues.insert(q, desc);
        Ok(())
    }

    /// A queue's description: as declared, or the plain one.
    #[must_use]
    pub fn get(&self, queue: Queue) -> QueueDesc {
        self.queues
            .get(&queue)
            .copied()
            .unwrap_or(QueueDesc::plain(queue))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_graphics_queue_and_compute_slots_as_the_console_has_them() {
        let mut s = QueueSet::new();
        s.declare(QueueDesc::plain(Queue::GRAPHICS)).unwrap();
        assert_eq!(
            s.declare(QueueDesc::plain(Queue::new(QueueKind::Graphics, 1))),
            Err(QueueError::SecondGraphics)
        );
        assert_eq!(
            s.declare(QueueDesc::plain(Queue::GRAPHICS)),
            Err(QueueError::Exists(Queue::GRAPHICS))
        );
        let c = |index, pipe, slot, priority| QueueDesc {
            queue: Queue::new(QueueKind::Compute, index),
            pipe,
            slot,
            priority,
        };
        s.declare(c(0, 0, 5, QueuePriority::MEDIUM)).unwrap();
        assert_eq!(
            s.declare(c(1, 1, 3, QueuePriority::MEDIUM)),
            Err(QueueError::BadSlot { pipe: 1, slot: 3 })
        );
        assert_eq!(
            s.declare(c(1, 4, 0, QueuePriority::MEDIUM)),
            Err(QueueError::BadSlot { pipe: 4, slot: 0 })
        );
        assert_eq!(
            s.declare(c(1, 0, 5, QueuePriority::MEDIUM)),
            Err(QueueError::Taken(Queue::new(QueueKind::Compute, 0)))
        );
        s.declare(c(1, 1, 2, QueuePriority::MEDIUM)).unwrap();
        s.declare(c(2, 2, 0, QueuePriority::HIGHEST)).unwrap();
        let get = |i| s.get(Queue::new(QueueKind::Compute, i));
        assert!(!get(0).high_priority());
        assert!(get(1).high_priority(), "pipe 1 is a high-priority pipe");
        assert!(get(2).high_priority(), "a priority above the default");
        assert_eq!(
            QueuePriority::from_flags(0x0700_0000),
            QueuePriority::HIGHEST
        );
    }
}

//! The plan of a segment's normalise passes (`VCSTORE_MESH_INDIRECT`, module notes of
//! [`crate::indirect`]): which indirect mesh executions share one pass, and where it is
//! recorded.
//!
//! A pass reads the executions' records in title memory, so it must run after every
//! work that writes them. A segment is planned before its first work is recorded
//! (`HostCommands::begin`): going in order, an execution joins the open pass when no work
//! since that pass's place may write its records (named writes, writes through views,
//! or a work whose writes are not known: a command the encoder does not see, a program
//! that may write anywhere in the heap); otherwise a new pass opens at it. Writes before
//! the pass's place are ordered by a barrier before the pass when one of its later
//! executions' records may have been written there (the first's are already ordered:
//! the recorder puts a barrier before a work that reads bytes written before it).

use vcs_mem::Span;

/// What a work of the segment may write in title memory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Writes {
    Known(Vec<Span>),
    /// Anything.
    Unknown,
}

/// One work of the segment, in order, as the planner sees it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Item {
    /// Its index in the segment.
    pub index: usize,
    /// For an indirect mesh execution to normalise: the title memory of its records.
    pub records: Option<Span>,
    pub writes: Writes,
}

/// One normalise pass.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Batch {
    /// The work it is recorded before: its first execution.
    pub at: usize,
    /// The executions whose records it copies, `at` first.
    pub members: Vec<usize>,
    /// Whether a barrier on title memory goes before it.
    pub ordered: bool,
}

/// The passes of a segment (module notes).
pub fn plan(items: impl IntoIterator<Item = Item>) -> Vec<Batch> {
    let mut out = Vec::new();
    let mut open: Option<Batch> = None;
    // Writes of every work so far, and of the works since the open pass's place.
    let (mut before, mut before_unknown) = (Vec::<Span>::new(), false);
    let (mut since, mut since_unknown) = (Vec::<Span>::new(), false);
    for item in items {
        if let Some(r) = item.records {
            let joins = open.is_some() && !since_unknown && !since.iter().any(|s| s.overlaps(r));
            if joins {
                let b = open.as_mut().expect("checked");
                b.members.push(item.index);
                b.ordered |= before_unknown || before.iter().any(|s| s.overlaps(r));
            } else {
                out.extend(open.take());
                open = Some(Batch {
                    at: item.index,
                    members: vec![item.index],
                    ordered: false,
                });
                since.clear();
                since_unknown = false;
            }
        }
        match item.writes {
            Writes::Known(w) => {
                before.extend_from_slice(&w);
                since.extend(w);
            }
            Writes::Unknown => {
                before_unknown = true;
                since_unknown = true;
            }
        }
    }
    out.extend(open);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mesh(index: usize, at: u64) -> Item {
        Item {
            index,
            records: Some(Span::new(at, at + 12)),
            writes: Writes::Known(Vec::new()),
        }
    }

    fn writer(index: usize, writes: Writes) -> Item {
        Item { index, records: None, writes }
    }

    #[test]
    fn executions_share_a_pass_until_a_work_may_write_their_records() {
        let w = |a: u64| Writes::Known(vec![Span::new(a, a + 4)]);
        let plan = plan([
            mesh(0, 0x100),
            writer(1, w(0x500)),
            mesh(2, 0x200),
            writer(3, w(0x304)),
            mesh(4, 0x300),
            mesh(5, 0x400),
        ]);
        assert_eq!(
            plan,
            vec![
                Batch { at: 0, members: vec![0, 2], ordered: false },
                Batch { at: 4, members: vec![4, 5], ordered: false },
            ],
            "work 3 writes the records of 4: a new pass at 4"
        );
    }

    #[test]
    fn unknown_writes_close_the_pass_and_earlier_writes_order_it() {
        let plan = plan([
            writer(0, Writes::Known(vec![Span::new(0x200, 0x204)])),
            mesh(1, 0x100),
            mesh(2, 0x200),
            writer(3, Writes::Unknown),
            mesh(4, 0x300),
            mesh(5, 0x400),
        ]);
        assert_eq!(
            plan,
            vec![
                Batch { at: 1, members: vec![1, 2], ordered: true },
                Batch { at: 4, members: vec![4, 5], ordered: true },
            ],
            "2's records were written before the pass at 1; anything may have been before 4"
        );
        assert!(super::plan([writer(0, Writes::Unknown)]).is_empty());
    }

    #[test]
    fn an_execution_whose_own_program_writes_records_closes_the_pass() {
        let plan = plan([
            Item { index: 0, records: Some(Span::new(0x100, 0x10c)), writes: Writes::Known(vec![Span::new(0x200, 0x300)]) },
            mesh(1, 0x200),
        ]);
        assert_eq!(plan.len(), 2);
        assert!(!plan[1].ordered, "the first of a pass is ordered by the recorder");
    }
}

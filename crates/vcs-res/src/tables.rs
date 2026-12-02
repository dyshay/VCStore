// Taken from VIctory (GPL-3.0), crates/victory-gpu/src/draw.rs at 3126bff1, adapted for VCStore.
//! The descriptor tables a translated shader reads, planned once per
//! translation: the part of VIctory's `draw.rs` that describes draw state
//! (its recording onto host lists and its heap passes are replaced by
//! `gpu-front`, `gpu-back` and `desc`, which read this plan).

use vcs_shader::resource::RootIndexedView;
use vcs_shader::{ResourceType, RootType, UsedResource};

/// Shader interface metadata shared by every pipeline variant and draw.
pub struct TablePlan {
    groups: Vec<TableGroup>,
    // Direct entries can interleave slots. Preserve their declaration order
    // when recording resource reads, writes, and transitions.
    direct: Vec<(usize, usize)>,
    /// How many entries of each table the program reads ([`TablePlan::declare`]).
    spans: Vec<TableSpan>,
}

/// The entries of the table at root `slot` (of views, or of samplers) a program reads: the
/// first `entries`, all it reads if `exact` (else a range's count is unknown or
/// unbounded).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TableSpan {
    pub slot: u8,
    pub entries: u32,
    pub exact: bool,
}

/// A range of shader registers the program declares, as its `PSV0` part lists them:
/// the kind of view and registers `lower..=upper` (`upper` is `u32::MAX` when the
/// range is unbounded).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Declared {
    pub kind: ResourceType,
    pub lower: u32,
    pub upper: u32,
}

/// The register ranges a shader container's `PSV0` part declares (pipeline state
/// validation, as DXC writes it: its run-time info, then the resource count and the
/// size of each binding record, whose first four dwords are the resource type, the
/// register space and the lower and upper registers). Empty when there is no such part
/// or it is cut short.
#[must_use]
pub fn declared(container: &[u8]) -> Vec<Declared> {
    let Ok(c) = vcs_shader::Container::parse(container) else {
        return Vec::new();
    };
    let Some(psv) = c.part(vcs_shader::FourCC::PSV0) else {
        return Vec::new();
    };
    declared_in(psv.data).unwrap_or_default()
}

fn declared_in(d: &[u8]) -> Option<Vec<Declared>> {
    let u32_at = |at: usize| -> Option<u32> { Some(u32::from_le_bytes(d.get(at..at + 4)?.try_into().ok()?)) };
    let info = u32_at(0)? as usize;
    let count = u32_at(4 + info)? as usize;
    if count == 0 {
        return Some(Vec::new());
    }
    let size = u32_at(8 + info)? as usize;
    if size < 16 || count > 4096 || d.len() < 12 + info + count * size {
        return None;
    }
    let mut out = Vec::with_capacity(count);
    for k in 0..count {
        let at = 12 + info + k * size;
        let kind = match u32_at(at)? {
            1 => ResourceType::Sampler,
            2 => ResourceType::Cbv,
            // Typed, raw, structured; acceleration structures.
            3..=5 | 10 => ResourceType::Srv,
            // Typed, raw, structured (with a counter); feedback textures.
            6..=9 | 11 => ResourceType::Uav,
            _ => continue,
        };
        out.push(Declared {
            kind,
            lower: u32_at(at + 8)?,
            upper: u32_at(at + 12)?,
        });
    }
    Some(out)
}

pub struct TableGroup {
    slot: u8,
    has_cbv: bool,
    has_uav: bool,
    max_dword: u32,
    entries: Vec<UsedResource>,
    indexed: Vec<RootIndexedView>,
    // Descriptor number -> first declaration, matching the bind-time search.
    by_descriptor: Vec<(u32, usize)>,
}

impl TablePlan {
    pub fn new(used: &[UsedResource], indexed: &[RootIndexedView]) -> Self {
        let mut slots: Vec<_> = used
            .iter()
            .filter(|u| u.root == RootType::Table)
            .map(|u| u.slot)
            .collect();
        slots.sort_unstable();
        slots.dedup();
        let mut groups: Vec<_> = slots
            .iter()
            .map(|&slot| TableGroup {
                slot,
                has_cbv: false,
                has_uav: false,
                max_dword: 0,
                entries: Vec::new(),
                by_descriptor: Vec::new(),
                indexed: indexed.iter().filter(|v| v.table_slot == slot).copied().collect(),
            })
            .collect();
        let mut direct = Vec::new();
        for &u in used.iter().filter(|u| u.root == RootType::Table) {
            let i = slots
                .binary_search(&u.slot)
                .expect("table slot collected from these declarations");
            let group = &mut groups[i];
            group.has_cbv |= u.kind == ResourceType::Cbv;
            group.has_uav |= u.kind == ResourceType::Uav;
            group.max_dword = group.max_dword.max(u.table_offset_dwords);
            direct.push((i, group.entries.len()));
            group
                .by_descriptor
                .push((u.table_offset_dwords / 8, group.entries.len()));
            group.entries.push(u);
        }
        for group in &mut groups {
            group.by_descriptor.sort_unstable();
            group.by_descriptor.dedup_by_key(|item| item.0);
        }
        Self {
            groups,
            direct,
            spans: Vec::new(),
        }
    }

    /// Works out how many entries of each table the program reads, from the ranges its
    /// container declares ([`declared`]): for each range it reads, its first entry in
    /// the table plus the declared registers from the one it starts at. A range the
    /// container does not declare, or declares unbounded, counts one entry and makes
    /// the table's span not exact. A view entry is 8 dwords, a sampler (in a table of
    /// the sampler heap) 4.
    pub fn declare(&mut self, container: &[u8]) {
        self.spans = spans(&self.groups, &declared(container));
    }

    /// [`declare`](Self::declare)'s spans, one per table, in slot order.
    #[must_use]
    pub fn spans(&self) -> &[TableSpan] {
        &self.spans
    }
}

fn spans(groups: &[TableGroup], declared: &[Declared]) -> Vec<TableSpan> {
    let mut out = Vec::new();
    for g in groups {
        let mut span = TableSpan {
            slot: g.slot,
            entries: 0,
            exact: true,
        };
        for u in &g.entries {
            let first = u.table_offset_dwords / if u.kind == ResourceType::Sampler { 4 } else { 8 };
            // Of the declared ranges holding its register (in any space), the longest
            // (`u32::MAX`: unbounded).
            let count = declared
                .iter()
                .filter(|d| d.kind == u.kind && (d.lower..=d.upper).contains(&u.lower_bound))
                .map(|d| if d.upper == u32::MAX { u32::MAX } else { d.upper - u.lower_bound + 1 })
                .max();
            let n = match count {
                Some(n) if n != u32::MAX => n,
                _ => {
                    span.exact = false;
                    1
                }
            };
            span.entries = span.entries.max(first.saturating_add(n));
        }
        if span.entries > 0 {
            out.push(span);
        }
    }
    out
}

impl TableGroup {
    pub fn entry(&self, descriptor: u32) -> Option<&UsedResource> {
        let i = self
            .by_descriptor
            .binary_search_by_key(&descriptor, |item| item.0)
            .ok()?;
        Some(&self.entries[self.by_descriptor[i].1])
    }
}

impl TablePlan {
    /// The tables, one per root slot, in slot order.
    pub fn groups(&self) -> &[TableGroup] {
        &self.groups
    }

    /// The direct entries as (group, entry) in declaration order.
    pub fn direct(&self) -> &[(usize, usize)] {
        &self.direct
    }
}

impl TableGroup {
    /// The root slot of the table.
    pub fn slot(&self) -> u8 {
        self.slot
    }

    /// Whether the table holds a constant-buffer or unordered-access view,
    /// and the highest dword offset any declaration names.
    pub fn kinds(&self) -> (bool, bool, u32) {
        (self.has_cbv, self.has_uav, self.max_dword)
    }

    /// The declarations, and the views indexed from the root.
    pub fn entries(&self) -> (&[UsedResource], &[RootIndexedView]) {
        (&self.entries, &self.indexed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn used(kind: ResourceType, slot: u8, entry: u32, register: u32) -> UsedResource {
        UsedResource {
            kind,
            root: RootType::Table,
            table_offset_dwords: entry * 8,
            lower_bound: register,
            stride: 0,
            dwords: 8,
            user_data: 0,
            slot,
        }
    }

    /// A `PSV0` part's data: an empty run-time info of `info` bytes, then the bindings
    /// as (type, space, lower, upper) in records of 24 bytes.
    fn psv(info: u32, bindings: &[(u32, u32, u32, u32)]) -> Vec<u8> {
        let mut d = info.to_le_bytes().to_vec();
        d.resize(4 + info as usize, 0);
        d.extend((bindings.len() as u32).to_le_bytes());
        if !bindings.is_empty() {
            d.extend(24u32.to_le_bytes());
        }
        for &(t, space, lower, upper) in bindings {
            for v in [t, space, lower, upper, 0, 0] {
                d.extend(v.to_le_bytes());
            }
        }
        d
    }

    #[test]
    fn declared_ranges_are_read_from_psv0() {
        let d = psv(52, &[(3, 0, 2, 5), (7, 1, 0, u32::MAX), (1, 0, 0, 3), (12, 0, 0, 0)]);
        assert_eq!(
            declared_in(&d).unwrap(),
            [
                Declared { kind: ResourceType::Srv, lower: 2, upper: 5 },
                Declared { kind: ResourceType::Uav, lower: 0, upper: u32::MAX },
                Declared { kind: ResourceType::Sampler, lower: 0, upper: 3 },
            ]
        );
        assert_eq!(declared_in(&psv(52, &[])).unwrap(), []);
        assert_eq!(declared_in(&d[..d.len() - 8]), None, "cut short");
        let container = vcs_shader::dxbc::build(&[(vcs_shader::FourCC::PSV0, &d)]);
        assert_eq!(declared(&container).len(), 3);
        assert!(declared(b"not a container").is_empty());
    }

    #[test]
    fn spans_take_the_declared_counts() {
        let declared = [
            Declared { kind: ResourceType::Srv, lower: 2, upper: 5 },
            Declared { kind: ResourceType::Uav, lower: 0, upper: u32::MAX },
            Declared { kind: ResourceType::Cbv, lower: 0, upper: 0 },
            Declared { kind: ResourceType::Sampler, lower: 0, upper: 3 },
        ];
        // A sampler entry is 4 dwords.
        let sampler = |slot: u8, entry: u32, register: u32| UsedResource {
            table_offset_dwords: entry * 4,
            dwords: 4,
            ..used(ResourceType::Sampler, slot, 0, register)
        };
        let mut plan = TablePlan::new(
            &[
                // Table 1: t3..t5 from entry 2 (3 entries), b0 at entry 0: 5, exact.
                used(ResourceType::Srv, 1, 2, 3),
                used(ResourceType::Cbv, 1, 0, 0),
                // Table 2: an unbounded UAV range at entry 1: not exact.
                used(ResourceType::Uav, 2, 1, 0),
                // Table 3: an undeclared SRV at entry 4: 5, not exact.
                used(ResourceType::Srv, 3, 4, 9),
                // Table 4: samplers s1..s3 from entry 2: 5, exact.
                sampler(4, 2, 1),
                // Table 5: an undeclared sampler at entry 6: 7, not exact.
                sampler(5, 6, 9),
            ],
            &[],
        );
        plan.spans = spans(&plan.groups, &declared);
        assert_eq!(
            plan.spans(),
            [
                TableSpan { slot: 1, entries: 5, exact: true },
                TableSpan { slot: 2, entries: 2, exact: false },
                TableSpan { slot: 3, entries: 5, exact: false },
                TableSpan { slot: 4, entries: 5, exact: true },
                TableSpan { slot: 5, entries: 7, exact: false },
            ]
        );
    }
}

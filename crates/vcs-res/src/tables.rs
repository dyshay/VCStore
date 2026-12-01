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
        Self { groups, direct }
    }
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

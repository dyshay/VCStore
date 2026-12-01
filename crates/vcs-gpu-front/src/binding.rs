//! Where a host pipeline takes the title's root arguments: the binding scheme of the
//! translated shaders (`vcs-shader`'s `emit` module notes), as the resource side lays it
//! out in each host root signature, and the values the encoder puts there.
//!
//! On the console the list writes each root argument into the user registers (or the
//! constant engine's memory) of the stages that read it: root constants as their dwords,
//! a root constant, read-only or read-write buffer as its 64-bit address, a descriptor
//! table as the low 32 bits of its descriptor handle (heaps live in the 32-bit window).
//! The console's programs read those registers. Their translations read the same values
//! from a block of root constants (the **user data**), one per stage, at the dwords the
//! translation lists, except for root buffers, which become host root views (or
//! one-view tables), and descriptor tables, whose user-data value is the table's byte
//! offset in its heap (the shaders index the host heap directly, in the title's order).
//!
//! A pipeline with no [`Binding`] (made by the host for itself, or a test's) takes the
//! title's root arguments at the same parameter indices.

use std::collections::BTreeMap;

use crate::encode::Skip;
use crate::stream::RootValue;

/// What a user-data dword holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Word {
    /// Dword `dword` of the root constants at `slot`.
    Constant,
    /// The byte offset in its heap of the descriptor table at `slot`.
    Table,
    /// A value the host fixes for every draw (a sample mask that keeps every pixel, a
    /// dispatch that runs every group in full).
    Fixed(u32),
    /// The title address of the root view at `slot`: its low or high 32 bits.
    RootAddress { high: bool },
    /// The bytes the root view at `slot` starts after the 16-byte boundary below it (the
    /// view is bound from that boundary and the shader adds them).
    ViewBias,
    /// Anything else the parameter does not give (a root view read as data): 0.
    Zero,
    /// A value this encoder cannot give yet: the work is skipped with this reason.
    Unsupported(&'static str),
}

/// One user-data dword.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UserWord {
    /// The dword in the stage's user data.
    pub index: u32,
    /// The title's root parameter.
    pub slot: u32,
    /// The dword within that parameter.
    pub dword: u32,
    pub word: Word,
}

/// The kind of a root view.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViewKind {
    Cbv,
    Srv,
    Uav,
}

/// What a root view of the host root signature is given.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViewUse {
    /// The title's root view at the slot.
    Title,
    /// The resource side's own buffer, at this host address.
    Ours(u64),
    /// Something this encoder cannot give yet: the work is skipped with this reason.
    Unsupported(&'static str),
}

/// One root view of the host root signature.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RootView {
    /// The title's root parameter (or one of the translation's own slots).
    pub slot: u32,
    /// The host root parameter.
    pub param: u32,
    pub kind: ViewKind,
    /// A one-view table (its size bounds the shader's accesses) instead of a root view.
    pub table: bool,
    /// Bound from the 16-byte boundary below the address (the shader adds the rest).
    pub biased: bool,
    pub use_: ViewUse,
}

/// One stage of a host pipeline: its user data and its root views.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StageBinding {
    /// The host root parameter of its user data, and its size in dwords.
    pub user: Option<(u32, u32)>,
    pub words: Vec<UserWord>,
    pub views: Vec<RootView>,
    /// The descriptor-table entries the stage writes through: the title's root parameter
    /// of the table and the entry's index in it.
    pub table_uavs: Vec<(u32, u32)>,
}

/// Where a host pipeline takes the title's root arguments.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Binding {
    pub stages: Vec<StageBinding>,
    /// Draws rectangles through a geometry stage of its own (three vertices each, as the
    /// title gives them, drawn as a triangle list).
    pub rects: bool,
    /// A mesh pipeline (its draws are mesh dispatches).
    pub mesh: bool,
}

/// What the user data needs that only the host knows.
pub trait Values {
    /// The byte offset of descriptor table `handle` in its heap, the heap being on the
    /// host in the title's order.
    fn table_offset(&self, handle: u64) -> Result<u32, Skip>;
    /// The host address of the card's copy of title address `addr`.
    fn gpu_address(&self, addr: u64) -> Result<u64, Skip>;
}

/// The address of the root view at `slot`.
fn root_address(args: &BTreeMap<u32, RootValue>, slot: u32) -> Option<u64> {
    match args.get(&slot)? {
        RootValue::Cbv(a) | RootValue::Srv(a) | RootValue::Uav(a) => Some(*a),
        RootValue::Constants { .. } | RootValue::Table(_) => None,
    }
}

/// The stage's user data from the title's root arguments `args`. A constant or table the
/// title did not set reads 0, as an unset register would hold something undefined.
pub fn user_values(stage: &StageBinding, args: &BTreeMap<u32, RootValue>, host: &dyn Values) -> Result<Vec<u32>, Skip> {
    let Some((_, dwords)) = stage.user else {
        return Ok(Vec::new());
    };
    let mut out = vec![0u32; dwords as usize];
    for w in &stage.words {
        let value = match w.word {
            Word::Constant => match args.get(&w.slot) {
                Some(RootValue::Constants { offset, values }) => {
                    w.dword.checked_sub(*offset).and_then(|i| values.get(i as usize)).copied().unwrap_or(0)
                }
                _ => 0,
            },
            Word::Table => match args.get(&w.slot) {
                Some(RootValue::Table(handle)) => host.table_offset(*handle)?,
                _ => 0,
            },
            Word::Fixed(v) => v,
            Word::RootAddress { high } => root_address(args, w.slot).map_or(0, |a| if high { (a >> 32) as u32 } else { a as u32 }),
            Word::ViewBias => match root_address(args, w.slot) {
                Some(a) => (host.gpu_address(a)? & 15) as u32,
                None => 0,
            },
            Word::Zero => 0,
            Word::Unsupported(what) => return Err(Skip::Unsupported(what)),
        };
        if let Some(slot) = out.get_mut(w.index as usize) {
            *slot = value;
        }
    }
    Ok(out)
}

/// The console's own topologies (the API's values plus its extensions).
pub const TRIANGLE_LIST: u32 = 4;
pub const TRIANGLE_FAN: u32 = 6;
pub const RECTANGLES: u32 = 17;
pub const LINE_LOOP: u32 = 18;
pub const QUADS: u32 = 19;
pub const QUAD_STRIP: u32 = 20;

/// The host topology a console topology draws with: rectangles as triangle lists of
/// their three vertices (the pipeline's geometry stage completes each one); the other
/// console-only topologies as triangle lists too (shortcut: a fan or a loop drawn so is
/// not the console's picture, counted by the caller).
#[must_use]
pub const fn host_topology(topology: u32) -> (u32, bool) {
    match topology {
        RECTANGLES => (TRIANGLE_LIST, true),
        TRIANGLE_FAN | LINE_LOOP | QUADS | QUAD_STRIP => (TRIANGLE_LIST, false),
        t => (t, true),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Host;

    impl Values for Host {
        fn table_offset(&self, handle: u64) -> Result<u32, Skip> {
            (handle >= 0x1000).then(|| (handle - 0x1000) as u32).ok_or(Skip::Missing("heap"))
        }
        fn gpu_address(&self, addr: u64) -> Result<u64, Skip> {
            Ok(0x8000_0000 + addr)
        }
    }

    fn word(index: u32, slot: u32, dword: u32, word: Word) -> UserWord {
        UserWord { index, slot, dword, word }
    }

    #[test]
    fn user_data_takes_constants_tables_and_root_addresses() {
        let stage = StageBinding {
            user: Some((0, 8)),
            words: vec![
                word(0, 0, 0, Word::Constant),
                word(1, 0, 2, Word::Constant),
                word(2, 1, 0, Word::Table),
                word(3, 2, 0, Word::RootAddress { high: false }),
                word(4, 2, 0, Word::RootAddress { high: true }),
                word(5, 2, 0, Word::ViewBias),
                word(6, 9, 0, Word::Fixed(0xf)),
                word(7, 5, 0, Word::Constant),
            ],
            views: Vec::new(),
            table_uavs: Vec::new(),
        };
        let mut args = BTreeMap::new();
        // Constants set from dword 1 on: dword 0 unset reads 0, dword 2 is the second.
        args.insert(0, RootValue::Constants { offset: 1, values: vec![11, 22] });
        args.insert(1, RootValue::Table(0x1000 + 5 * 32));
        args.insert(2, RootValue::Srv(0x1_2345_6789));
        let v = user_values(&stage, &args, &Host).expect("values");
        assert_eq!(v, [0, 22, 160, 0x2345_6789, 1, 9, 0xf, 0]);
    }

    #[test]
    fn a_word_the_encoder_cannot_give_skips_the_work() {
        let stage = StageBinding {
            user: Some((0, 4)),
            words: vec![word(0, 0, 0, Word::Unsupported("title memory by address"))],
            views: Vec::new(),
            table_uavs: Vec::new(),
        };
        assert_eq!(
            user_values(&stage, &BTreeMap::new(), &Host),
            Err(Skip::Unsupported("title memory by address"))
        );
        let table = StageBinding {
            user: Some((0, 4)),
            words: vec![word(0, 0, 0, Word::Table)],
            views: Vec::new(),
            table_uavs: Vec::new(),
        };
        let mut args = BTreeMap::new();
        args.insert(0, RootValue::Table(0x10));
        assert_eq!(user_values(&table, &args, &Host), Err(Skip::Missing("heap")));
    }

    #[test]
    fn console_topologies_become_host_ones() {
        assert_eq!(host_topology(RECTANGLES), (TRIANGLE_LIST, true));
        assert_eq!(host_topology(QUADS), (TRIANGLE_LIST, false));
        assert_eq!(host_topology(5), (5, true));
    }
}

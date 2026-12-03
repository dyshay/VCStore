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
//!
//! **How long a table is.** The console binds a table by its first descriptor; the
//! program reads as far as its descriptor ranges go. The host needs the length when it
//! makes a table of its own for one (a table outside the part of the title's heap it
//! mirrors in place): [`StageBinding::tables`] says how many entries each table's
//! programs read, and whether that is all of it ([`TableSpan::exact`]: every range's
//! count is known), and [`StageBinding::picks`] the entries picked by a root constant,
//! known at the draw ([`TableAsk`]).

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
    /// The title address of the buffer view at dword `dword` of the descriptor table at
    /// `slot`, as its descriptor holds it when the work is recorded: its low or high 32
    /// bits (programs that take a descriptor's address as a pointer). 0 when the entry
    /// is no buffer view ([`null_view_addresses`]).
    ViewAddress { high: bool },
    /// The bytes the root view at `slot` starts after the 16-byte boundary below it (the
    /// view is bound from that boundary and the shader adds them).
    ViewBias,
    /// Anything else the parameter does not give (a root view read as data): 0.
    Zero,
    /// What a compute dispatch adds to the host's group id along dimension `axis` (0:
    /// X, 1: Y, 2: Z): 0, except while the encoder runs one dispatch as several
    /// ([`crate::indirect::dispatch_chunks`]).
    GroupOffset { axis: u8 },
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
    /// How many entries of each table the stage's programs read (module notes).
    pub tables: Vec<TableSpan>,
    /// Entries of a table the programs pick with a root constant.
    pub picks: Vec<TablePick>,
}

/// The entries of the descriptor table at `slot` a stage's programs read: the first
/// `entries`, all of them if `exact` (else more may be read, through a range of unknown
/// or unbounded count).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TableSpan {
    pub slot: u32,
    pub entries: u32,
    pub exact: bool,
}

/// An entry of the table at `slot` a program picks at byte
/// `(constant << shift) + byte_offset` from the table's start, `constant` being dword
/// `constant_dword` of the root constants at `constant_slot`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TablePick {
    pub slot: u32,
    pub constant_slot: u32,
    pub constant_dword: u32,
    pub byte_offset: u32,
    pub shift: u8,
}

/// What the host is told of a table it is asked to bind.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TableAsk {
    /// Entries the programs read at least.
    pub entries: u32,
    /// Whether that is all they read.
    pub exact: bool,
    /// The entries they write through, by index.
    pub written: Vec<u32>,
}

impl StageBinding {
    /// What the stage's programs read and write of the table at `slot`, with the root
    /// arguments `args` (for the entries picked by a root constant). A table the
    /// translation says nothing of: one entry at least, not exact.
    #[must_use]
    pub fn table_ask(&self, slot: u32, args: &BTreeMap<u32, RootValue>) -> TableAsk {
        let span = self.tables.iter().find(|t| t.slot == slot);
        let mut ask = TableAsk {
            entries: span.map_or(1, |t| t.entries.max(1)),
            exact: span.is_some_and(|t| t.exact),
            written: self.table_uavs.iter().filter(|u| u.0 == slot).map(|u| u.1).collect(),
        };
        for p in self.picks.iter().filter(|p| p.slot == slot) {
            let constant = match args.get(&p.constant_slot) {
                Some(RootValue::Constants { offset, values }) => {
                    p.constant_dword.checked_sub(*offset).and_then(|i| values.get(i as usize)).copied()
                }
                _ => None,
            };
            let byte = constant.and_then(|c| c.checked_shl(u32::from(p.shift))).and_then(|b| b.checked_add(p.byte_offset));
            match byte {
                Some(b) => ask.entries = ask.entries.max(b / 32 + 1),
                None => ask.exact = false,
            }
        }
        for &w in &ask.written {
            ask.entries = ask.entries.max(w + 1);
        }
        ask
    }
}

/// Entries of a descriptor table taken as read whatever the translation says (a table it
/// says nothing of, or whose count it does not bound).
pub const TABLE_ENTRIES_AT_LEAST: u32 = 32;

impl Binding {
    /// The descriptor tables in `args` with how many of their entries the pipeline's
    /// programs read: for each table, the most any stage asks ([`StageBinding::table_ask`]:
    /// the entries its programs load descriptors from, those they write through, those a
    /// root constant picks), and [`TABLE_ENTRIES_AT_LEAST`] at least. What the buffer
    /// views there show must be on the card before the work runs: a program that loads a
    /// descriptor from entry 86 of its table reads that buffer as much as one that loads
    /// entry 3.
    #[must_use]
    pub fn tables_read(&self, args: &BTreeMap<u32, RootValue>) -> Vec<(u64, u32)> {
        args.iter()
            .filter_map(|(&slot, v)| match v {
                RootValue::Table(handle) => Some((slot, *handle)),
                _ => None,
            })
            .map(|(slot, handle)| {
                let entries = self.stages.iter().map(|s| s.table_ask(slot, args).entries).max().unwrap_or(0);
                (handle, entries.max(TABLE_ENTRIES_AT_LEAST))
            })
            .collect()
    }
}

/// Where a host pipeline takes the title's root arguments.
// Each flag is an independent fact of the pipeline, read where it matters.
#[allow(clippy::struct_excessive_bools)]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Binding {
    pub stages: Vec<StageBinding>,
    /// Draws rectangles through a geometry stage of its own (three vertices each, as the
    /// title gives them, drawn as a triangle list).
    pub rects: bool,
    /// A mesh pipeline (its draws are mesh dispatches).
    pub mesh: bool,
    /// Its programs pick buffer views from the whole view heap by an index they compute
    /// (they read the heap's table of strides): what every buffer view of the heap shows
    /// is taken as read ([`crate::d3d12::HostObjects::heap_buffers`]).
    pub whole_heap: bool,
    /// Its programs reach title memory by address (they bind the directory).
    pub by_address: bool,
    /// Its shaders, for reports (`crate::marker`).
    pub name: String,
}

/// Where a compute stage takes its group offset ([`Word::GroupOffset`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GroupOffset {
    /// The host root parameter of the stage's user data.
    pub param: u32,
    /// The user-data dword of each axis (X, Y, Z).
    pub words: [u32; 3],
}

impl GroupOffset {
    /// The dword of X when the three are consecutive (one root-constant argument of a
    /// command signature sets them).
    #[must_use]
    pub const fn consecutive(&self) -> Option<u32> {
        let [x, y, z] = self.words;
        if y == x + 1 && z == x + 2 { Some(x) } else { None }
    }
}

/// How a pipeline's programs see their group id, for a dispatch the host runs as several.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GroupIds {
    /// No program reads it: the pieces need no offset.
    Unread,
    /// Read, with the offset at these dwords.
    Offset(GroupOffset),
    /// Read with no offset to give (an axis missing, or no user data): not cut.
    Fixed,
}

impl Binding {
    /// How its programs see their group id ([`GroupIds`]).
    #[must_use]
    pub fn group_ids(&self) -> GroupIds {
        for stage in &self.stages {
            let mut words = [None; 3];
            for w in &stage.words {
                if let Word::GroupOffset { axis } = w.word
                    && let Some(at) = words.get_mut(usize::from(axis))
                {
                    *at = Some(w.index);
                }
            }
            if words.iter().any(Option::is_some) {
                return match (stage.user, words) {
                    (Some((param, _)), [Some(x), Some(y), Some(z)]) => GroupIds::Offset(GroupOffset { param, words: [x, y, z] }),
                    _ => GroupIds::Fixed,
                };
            }
        }
        GroupIds::Unread
    }
}

/// What the user data needs that only the host knows.
pub trait Values {
    /// The byte offset of descriptor table `handle` in the host's view heap, for programs
    /// that read and write it as `ask` says: in the title's order where the host mirrors
    /// the title's heap in place, else a table of the host's own.
    fn table_offset(&self, handle: u64, ask: &TableAsk) -> Result<u32, Skip>;
    /// The host address of the card's copy of title address `addr`.
    fn gpu_address(&self, addr: u64) -> Result<u64, Skip>;
    /// The title address of the buffer view whose descriptor is at title address `at` (a
    /// slot of the title's view heap), as the heap holds it now: `None` for a null view,
    /// an image or invalid words.
    fn view_address(&self, at: u64) -> Result<Option<u64>, Skip>;
}

/// Table entries met for [`Word::ViewAddress`] that held no buffer view, for the run's
/// line ([`null_view_addresses`]).
static NULL_VIEW_ADDRESSES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Table entries whose view address a program asked for and that held no buffer view
/// (it read 0), since the last call.
#[must_use]
pub fn null_view_addresses() -> u64 {
    NULL_VIEW_ADDRESSES.swap(0, std::sync::atomic::Ordering::Relaxed)
}

/// The title address of the buffer view at dword `dword` of descriptor table `handle`
/// (a table's entries are 32-byte view slots from its first): 0 when the entry holds
/// no buffer view, counted once per entry (`count`: its low word).
fn view_address(host: &dyn Values, handle: u64, dword: u32, count: bool) -> Result<u64, Skip> {
    let at = handle.wrapping_add(u64::from(dword) * 4);
    Ok(host.view_address(at)?.unwrap_or_else(|| {
        if count {
            NULL_VIEW_ADDRESSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        0
    }))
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
                Some(RootValue::Table(handle)) => host.table_offset(*handle, &stage.table_ask(w.slot, args))?,
                _ => 0,
            },
            Word::Fixed(v) => v,
            Word::RootAddress { high } => root_address(args, w.slot).map_or(0, |a| if high { (a >> 32) as u32 } else { a as u32 }),
            Word::ViewAddress { high } => match args.get(&w.slot) {
                Some(RootValue::Table(handle)) => {
                    let a = view_address(host, *handle, w.dword, !high)?;
                    if high { (a >> 32) as u32 } else { a as u32 }
                }
                _ => 0,
            },
            Word::ViewBias => match root_address(args, w.slot) {
                Some(a) => (host.gpu_address(a)? & 15) as u32,
                None => 0,
            },
            Word::Zero | Word::GroupOffset { .. } => 0,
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

    /// A work reads the buffer views of every table entry its programs load descriptors
    /// from: a table whose programs reach entry 185 is read that far, not for its first
    /// few entries alone (the views past them were never brought to the card for it).
    #[test]
    fn a_table_is_read_as_far_as_its_programs_reach() {
        let stage = |tables: Vec<TableSpan>, table_uavs: Vec<(u32, u32)>| StageBinding { table_uavs, tables, ..StageBinding::default() };
        let binding = Binding {
            stages: vec![
                // Loads descriptors from the first 90 entries of table 0, writes through 185.
                stage(vec![TableSpan { slot: 0, entries: 90, exact: true }], vec![(0, 185)]),
                // Another stage reads fewer of it, and five of table 1.
                stage(vec![TableSpan { slot: 0, entries: 4, exact: true }, TableSpan { slot: 1, entries: 5, exact: true }], Vec::new()),
            ],
            ..Binding::default()
        };
        let mut args = BTreeMap::new();
        args.insert(0, RootValue::Table(0x8000_0000));
        args.insert(1, RootValue::Table(0x8100_0000));
        args.insert(2, RootValue::Constants { offset: 0, values: vec![0] });
        // A table the translation says nothing of.
        args.insert(3, RootValue::Table(0x8200_0000));
        assert_eq!(
            binding.tables_read(&args),
            [(0x8000_0000, 186), (0x8100_0000, TABLE_ENTRIES_AT_LEAST), (0x8200_0000, TABLE_ENTRIES_AT_LEAST)]
        );
        assert_eq!(Binding::default().tables_read(&args).len(), 3, "no stage: the least of each");
    }

    struct Host;

    impl Values for Host {
        fn table_offset(&self, handle: u64, _: &TableAsk) -> Result<u32, Skip> {
            (handle >= 0x1000).then(|| (handle - 0x1000) as u32).ok_or(Skip::Missing("heap"))
        }
        fn gpu_address(&self, addr: u64) -> Result<u64, Skip> {
            Ok(0x8000_0000 + addr)
        }
        fn view_address(&self, at: u64) -> Result<Option<u64>, Skip> {
            // A table at 0x2000 of two entries: a buffer view, then a null view.
            let mut words = [0u32; 8];
            match at {
                0x2000 => words[..4].copy_from_slice(&[0x5678_9A00, 0x0030_1234, 100, 3 << 28]),
                0x2020 => {}
                _ => return Err(Skip::Missing("heap")),
            }
            Ok(vcs_desc::buffer_address(words))
        }
    }

    /// The view address of a table entry comes from the descriptor there as the heap
    /// holds it: its 48-bit address (not the stride above it) split into two words; an
    /// entry with no buffer view reads 0, counted once; an unset table reads 0.
    #[test]
    fn a_view_address_is_read_from_its_table_entry() {
        let stage = StageBinding {
            user: Some((0, 4)),
            words: vec![
                word(0, 1, 0, Word::ViewAddress { high: false }),
                word(1, 1, 0, Word::ViewAddress { high: true }),
                word(2, 1, 8, Word::ViewAddress { high: false }),
                word(3, 1, 8, Word::ViewAddress { high: true }),
            ],
            ..StageBinding::default()
        };
        let args = BTreeMap::from([(1, RootValue::Table(0x2000))]);
        let before = null_view_addresses();
        assert_eq!(user_values(&stage, &args, &Host), Ok(vec![0x5678_9A00, 0x1234, 0, 0]));
        assert_eq!(null_view_addresses(), 1, "the null entry, once ({before} before)");
        assert_eq!(user_values(&stage, &BTreeMap::new(), &Host), Ok(vec![0; 4]), "no table set");
        let elsewhere = BTreeMap::from([(1, RootValue::Table(0x4000))]);
        assert_eq!(user_values(&stage, &elsewhere, &Host), Err(Skip::Missing("heap")), "a heap it cannot read");
    }

    fn word(index: u32, slot: u32, dword: u32, word: Word) -> UserWord {
        UserWord { index, slot, dword, word }
    }

    /// The group offset reads 0 in the user data (a dispatch the host runs whole), and a
    /// pipeline says where it takes it: nowhere when no program reads its group id, not
    /// at all when an axis is missing.
    #[test]
    fn the_group_offset_is_zero_and_found_by_axis() {
        let offset = |axes: &[u8]| StageBinding {
            user: Some((3, 8)),
            words: std::iter::once(word(0, 0, 0, Word::Constant))
                .chain(axes.iter().map(|&a| word(5 + u32::from(a), 0, u32::from(a), Word::GroupOffset { axis: a })))
                .collect(),
            ..StageBinding::default()
        };
        let pipeline = |stage| Binding { stages: vec![stage], rects: false, mesh: false, whole_heap: false, by_address: false, name: String::new() };
        let args = BTreeMap::from([(0, RootValue::Constants { offset: 0, values: vec![4] })]);
        assert_eq!(user_values(&offset(&[0, 1, 2]), &args, &Host), Ok(vec![4, 0, 0, 0, 0, 0, 0, 0]));
        let found = pipeline(offset(&[2, 0, 1])).group_ids();
        assert_eq!(found, GroupIds::Offset(GroupOffset { param: 3, words: [5, 6, 7] }));
        let GroupIds::Offset(o) = found else { unreachable!() };
        assert_eq!(o.consecutive(), Some(5));
        assert_eq!(GroupOffset { param: 3, words: [5, 7, 6] }.consecutive(), None);
        assert_eq!(pipeline(offset(&[])).group_ids(), GroupIds::Unread);
        assert_eq!(pipeline(offset(&[0, 1])).group_ids(), GroupIds::Fixed);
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
            tables: Vec::new(),
            picks: Vec::new(),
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
            tables: Vec::new(),
            picks: Vec::new(),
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
            tables: Vec::new(),
            picks: Vec::new(),
        };
        let mut args = BTreeMap::new();
        args.insert(0, RootValue::Table(0x10));
        assert_eq!(user_values(&table, &args, &Host), Err(Skip::Missing("heap")));
    }

    #[test]
    fn a_table_ask_takes_its_spans_picks_and_writes() {
        let stage = StageBinding {
            table_uavs: vec![(1, 6), (2, 0)],
            tables: vec![TableSpan { slot: 1, entries: 4, exact: true }, TableSpan { slot: 3, entries: 2, exact: false }],
            picks: vec![TablePick { slot: 3, constant_slot: 0, constant_dword: 1, byte_offset: 64, shift: 5 }],
            ..StageBinding::default()
        };
        let mut args = BTreeMap::new();
        // Written entry 6 lengthens table 1; still all its programs read.
        assert_eq!(stage.table_ask(1, &args), TableAsk { entries: 7, exact: true, written: vec![6] });
        // Nothing known of table 2 but its written entry.
        assert_eq!(stage.table_ask(2, &args), TableAsk { entries: 1, exact: false, written: vec![0] });
        // A pick whose constant is not set: not exact.
        assert_eq!(stage.table_ask(3, &args).entries, 2);
        // Constant 9: byte (9 << 5) + 64 = 352, entry 11.
        args.insert(0, RootValue::Constants { offset: 0, values: vec![0, 9] });
        assert_eq!(stage.table_ask(3, &args), TableAsk { entries: 12, exact: false, written: Vec::new() });
        let exact_pick = StageBinding {
            tables: vec![TableSpan { slot: 3, entries: 2, exact: true }],
            ..stage
        };
        assert!(exact_pick.table_ask(3, &args).exact);
    }

    #[test]
    fn console_topologies_become_host_ones() {
        assert_eq!(host_topology(RECTANGLES), (TRIANGLE_LIST, true));
        assert_eq!(host_topology(QUADS), (TRIANGLE_LIST, false));
        assert_eq!(host_topology(5), (5, true));
    }
}

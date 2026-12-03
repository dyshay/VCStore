// Taken from VIctory (GPL-3.0), crates/victory-gpu/src/object.rs at 3126bff1, adapted for VCStore.
//! What every console graphics object starts with: a function table
//! pointer, bookkeeping bits and a reference count. Tables begin with
//! IUnknown's three slots. Our objects are static and never destroyed.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

pub type HRESULT = i32;
pub const S_OK: HRESULT = 0;
pub const S_FALSE: HRESULT = 1;
pub const E_NOTIMPL: HRESULT = 0x8000_4001_u32 as i32;
pub const E_NOINTERFACE: HRESULT = 0x8000_4002_u32 as i32;
pub const E_POINTER: HRESULT = 0x8000_4003_u32 as i32;
pub const E_INVALIDARG: HRESULT = 0x8007_0057_u32 as i32;
pub const E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;
/// What D3D and DXGI return for a missing item (adapter, output, private
/// data).
pub const NOT_FOUND: HRESULT = 0x887A_0002_u32 as i32;
pub const MORE_DATA: HRESULT = 0x887A_0003_u32 as i32;

pub type Iid = [u8; 16];

/// An interface id from its text form's fields, in memory order.
pub const fn guid(a: u32, b: u16, c: u16, d: [u8; 8]) -> Iid {
    let (a, b, c) = (a.to_le_bytes(), b.to_le_bytes(), c.to_le_bytes());
    [
        a[0], a[1], a[2], a[3], b[0], b[1], c[0], c[1], d[0], d[1], d[2], d[3], d[4], d[5], d[6],
        d[7],
    ]
}

pub fn guid_text(g: &Iid) -> String {
    let a = u32::from_le_bytes([g[0], g[1], g[2], g[3]]);
    let b = u16::from_le_bytes([g[4], g[5]]);
    let c = u16::from_le_bytes([g[6], g[7]]);
    let d: String = g[8..].iter().map(|x| format!("{x:02x}")).collect();
    format!("{a:08x}-{b:04x}-{c:04x}-{}-{}", &d[..4], &d[4..])
}

#[repr(C)]
pub struct Object {
    functions: *const *const (),
    /// Device index (bits 0-2) and bookkeeping bits; all zero.
    bits: u32,
    refs: AtomicU32,
}
// SAFETY: the table is static and immutable; the count is atomic.
unsafe impl Sync for Object {}

impl Object {
    pub const fn new<const N: usize>(table: &'static Table<N>) -> Self {
        Object {
            functions: table.0.as_ptr(),
            bits: 0,
            refs: AtomicU32::new(0),
        }
    }
}

pub type This = *const Object;

#[repr(transparent)]
pub struct Table<const N: usize>(pub [*const (); N]);
// SAFETY: function addresses only.
unsafe impl<const N: usize> Sync for Table<N> {}

/// The number of slots in `table`, for the compile-time checks against
/// [`console_slots`].
pub const fn slots<const N: usize>(_: &Table<N>) -> usize {
    N
}

/// Slots in each object's method table as the console lays it out
/// (its methods and its base interfaces', IUnknown first), at the newest
/// interface level it has.
/// A table of ours that is shorter sends a call to a later method through
/// whatever memory follows it, so each table asserts it is at least this
/// long.
pub mod console_slots {
    /// `ID3D12Device11`.
    pub const DEVICE: usize = 139;
    /// `ID3D12CommandQueue`: `EnableLiveDebuggingX` 0x120 and
    /// `WaitX` 0x128 are the last two.
    pub const QUEUE: usize = 38;
    /// `ID3D12CommandAllocator`.
    pub const ALLOCATOR: usize = 10;
    /// `ID3D12GraphicsCommandList8`.
    pub const LIST: usize = 150;
    /// `ID3D12DescriptorHeap`.
    pub const DESCRIPTOR_HEAP: usize = 12;
    /// `ID3D12Fence1`.
    pub const FENCE: usize = 13;
    /// `ID3D12Heap1`.
    pub const HEAP: usize = 11;
    /// `ID3D12Resource2`.
    pub const RESOURCE: usize = 20;
    /// `ID3D12RootSignature`.
    pub const ROOT_SIGNATURE: usize = 9;
    /// `ID3D12QueryHeap`.
    pub const QUERY_HEAP: usize = 8;
    /// `ID3D12CommandSignature`.
    pub const COMMAND_SIGNATURE: usize = 8;
    /// `ID3D12PipelineState`.
    pub const PIPELINE: usize = 14;
    /// `IDXGIDevice2`.
    pub const DXGI_DEVICE: usize = 17;
    /// `IDXGIAdapter2`.
    pub const ADAPTER: usize = 12;
    /// `IDXGIFactory2`.
    pub const FACTORY: usize = 25;
    /// `IDXGIOutput`.
    pub const OUTPUT: usize = 22;
}

pub extern "system" fn add_ref(this: This) -> u32 {
    // SAFETY: `this` is one of our objects.
    unsafe { &*this }.refs.fetch_add(1, Ordering::Relaxed) + 1
}

/// A reference more to `this` only while it still has one: `false` if it is
/// being released (its count reached 0) or would overflow `u32::MAX`. From
/// CuteBooty/victory-8gb (after fxceless, victory-fork d4a528ba), for
/// VIctory's `resource::alias_of` (`mem` in VCStore).
#[cfg_attr(not(windows), allow(dead_code))]
pub fn add_ref_alive(this: This) -> bool {
    // SAFETY: `this` is one of our objects, not freed yet.
    let refs = &unsafe { &*this }.refs;
    refs.fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| {
        if n > 0 { n.checked_add(1) } else { None }
    })
    .is_ok()
}

/// Whether `this` still has at least one live reference: `false` once its
/// count has reached 0 and it is being released.
#[cfg_attr(not(windows), allow(dead_code))]
pub fn is_alive(this: This) -> bool {
    // SAFETY: `this` is one of our objects, not freed yet.
    unsafe { &*this }.refs.load(Ordering::Acquire) > 0
}

pub extern "system" fn release(this: This) -> u32 {
    // SAFETY: `this` is one of our objects.
    let refs = &unsafe { &*this }.refs;
    let _ = refs.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_sub(1));
    refs.load(Ordering::Relaxed)
}

/// Answers an interface query (or any call handing out an object): a new
/// reference to `found`, or null and `E_NOINTERFACE` (reported once per
/// object kind and id, [`unknown_interface`]).
pub fn answer(kind: usize, iid: *const Iid, found: Option<This>, out: *mut This) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    let hr = match found {
        Some(object) => {
            add_ref(object);
            // SAFETY: checked non-null; the title passes room for a pointer.
            unsafe { out.write(object) };
            return S_OK;
        }
        None => E_NOINTERFACE,
    };
    unknown_interface(kind, iid);
    // SAFETY: checked non-null.
    unsafe { out.write(std::ptr::null()) };
    hr
}

/// Interfaces asked of each kind of object that it does not answer to, with how often.
static UNKNOWN: Mutex<BTreeMap<(usize, Iid), u64>> = Mutex::new(BTreeMap::new());

/// The title asked an object of `kind` for an interface it does not answer to: the
/// first time for each kind and id it is logged, with the interface's name when the
/// console has one by that id; every time it is counted for [`unanswered`].
pub fn unknown_interface(kind: usize, iid: *const Iid) {
    // SAFETY: the title passes an interface id (null is tolerated, counted as zeros).
    let id = unsafe { iid.as_ref() }.copied().unwrap_or_default();
    let mut unknown = UNKNOWN.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let calls = unknown.entry((kind, id)).or_insert(0);
    *calls += 1;
    if *calls == 1 {
        tracing::warn!(
            object = KINDS[kind],
            iid = %guid_text(&id),
            interface = interface_name(&id).unwrap_or("-"),
            "unknown interface"
        );
    }
}

/// The name of the interface `iid`, from the local names file ([`Names`]).
#[must_use]
pub fn interface_name(iid: &Iid) -> Option<&'static str> {
    if *iid == IUNKNOWN {
        return Some("IUnknown");
    }
    names().interface(iid)
}

/// `IUnknown`, which every COM object answers for.
pub const IUNKNOWN: Iid = guid(0, 0, 0, [0xc0, 0, 0, 0, 0, 0, 0, 0x46]);

/// Whether `iid` is one of `known`, or `IUnknown`.
pub fn is(iid: *const Iid, known: &[Iid]) -> bool {
    // SAFETY: the title passes an interface id (null is tolerated).
    unsafe { iid.as_ref() }.is_some_and(|i| *i == IUNKNOWN || known.contains(i))
}

/// Hands a new object to the title as one of `known`, or drops it. `T`
/// starts with its `Object`; its table's release slot is
/// [`release_boxed::<T>`].
pub fn hand_out<T>(
    kind: usize,
    object: Box<T>,
    iid: *const Iid,
    known: &[Iid],
    out: *mut This,
) -> HRESULT {
    if !is(iid, known) {
        return answer(kind, iid, None, out);
    }
    if out.is_null() {
        // Asked only whether creation would succeed.
        return S_FALSE;
    }
    answer(kind, iid, Some(Box::into_raw(object).cast()), out)
}

/// Release for objects made by [`hand_out`]: the last reference frees it.
pub fn release_boxed<T>(this: This) -> u32 {
    // SAFETY: `this` is the header of a boxed `T`.
    let refs = &unsafe { &*this }.refs;
    match refs.fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| n.checked_sub(1)) {
        Ok(1) => {
            let address = this as usize;
            let keys = (address, [u8::MIN; 16])..=(address, [u8::MAX; 16]);
            {
                let mut data = private_data();
                // An object's IDs are contiguous in key order. Seek directly to
                // them so releases don't visit private data held by other objects.
                while let Some((&key, _)) = data.range(keys.clone()).next() {
                    data.remove(&key);
                }
            }
            // SAFETY: that was the last reference to a `Box<T>`.
            drop(unsafe { Box::from_raw(this.cast_mut().cast::<T>()) });
            0
        }
        Ok(n) => n - 1,
        Err(_) => 0,
    }
}

/// Private data of every object, by object address and id.
static PRIVATE: Mutex<BTreeMap<(usize, Iid), Vec<u8>>> = Mutex::new(BTreeMap::new());

fn private_data() -> std::sync::MutexGuard<'static, BTreeMap<(usize, Iid), Vec<u8>>> {
    PRIVATE.lock().unwrap_or_else(|e| e.into_inner())
}

extern "system" fn get_private_data(
    this: This,
    id: *const Iid,
    size: *mut u32,
    data: *mut u8,
) -> HRESULT {
    // SAFETY: the title passes an id and its buffer size (null is tolerated).
    let (Some(id), Some(size)) = (unsafe { (id.as_ref(), size.as_mut()) }) else {
        return E_INVALIDARG;
    };
    let map = private_data();
    let Some(value) = map.get(&(this as usize, *id)) else {
        *size = 0;
        return NOT_FOUND;
    };
    let len = value.len() as u32;
    let room = std::mem::replace(size, len);
    if data.is_null() {
        return S_OK;
    }
    if room < len {
        return MORE_DATA;
    }
    // SAFETY: the buffer holds `room` >= `len` bytes.
    unsafe { data.copy_from_nonoverlapping(value.as_ptr(), value.len()) };
    S_OK
}

/// Null data removes the entry.
extern "system" fn set_private_data(
    this: This,
    id: *const Iid,
    size: u32,
    data: *const u8,
) -> HRESULT {
    // SAFETY: the title passes an id (null is tolerated).
    let Some(&id) = (unsafe { id.as_ref() }) else {
        return E_INVALIDARG;
    };
    let mut map = private_data();
    if data.is_null() {
        map.remove(&(this as usize, id));
    } else {
        // SAFETY: the title passes `size` bytes.
        let value = unsafe { std::slice::from_raw_parts(data, size as usize) };
        map.insert((this as usize, id), value.to_vec());
    }
    S_OK
}

/// Fills a D3D12 table's object methods: private data and name (setting
/// an interface as private data stays unwritten).
pub const fn d3d12_object<const N: usize>(mut f: [*const (); N]) -> [*const (); N] {
    f[3] = get_private_data as *const (); // 0x18
    f[4] = set_private_data as *const (); // 0x20
    f[6] = set_name as *const (); // 0x30
    f
}

/// The object methods' name setter: names only reach our log.
pub extern "system" fn set_name(this: This, name: *const u16) -> HRESULT {
    let name = if name.is_null() {
        String::new()
    } else {
        // SAFETY: a non-null name is NUL-terminated UTF-16.
        let len = (0..).take_while(|&i| unsafe { *name.add(i) } != 0).count();
        // SAFETY: `len` units were just read.
        String::from_utf16_lossy(unsafe { std::slice::from_raw_parts(name, len) })
    };
    tracing::debug!(object = ?this, %name, "named");
    S_OK
}

/// The device-child method: the device that made the object, as any of
/// the interfaces the device itself answers to.
pub extern "system" fn parent_device(_: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let device = crate::seam::device().device();
    answer(
        DEVICE,
        iid,
        crate::seam::device().is_device(iid).then_some(device),
        out,
    )
}

pub const DEVICE: usize = 0;
pub const DXGI_DEVICE: usize = 1;
pub const ADAPTER: usize = 2;
pub const FACTORY: usize = 3;
pub const OUTPUT: usize = 4;
pub const HEAP: usize = 5;
pub const RESOURCE: usize = 6;
pub const FENCE: usize = 7;
pub const QUEUE: usize = 8;
pub const ALLOCATOR: usize = 9;
pub const LIST: usize = 10;
pub const DESCRIPTOR_HEAP: usize = 11;
pub const ROOT_SIGNATURE: usize = 12;
pub const QUERY_HEAP: usize = 13;
pub const COMMAND_SIGNATURE: usize = 14;
pub const PIPELINE: usize = 15;
/// Copy lists, which are the console's DMA lists, with a table of their own.
pub const DMA_LIST: usize = 16;
const KINDS: [&str; 17] = [
    "device",
    "DXGI device",
    "adapter",
    "factory",
    "output",
    "heap",
    "resource",
    "fence",
    "command queue",
    "command allocator",
    "command list",
    "descriptor heap",
    "root signature",
    "query heap",
    "command signature",
    "pipeline state",
    "DMA command list",
];

/// Each kind's section in the names file.
const SECTIONS: [&str; 17] = [
    "device",
    "dxgi_device",
    "adapter",
    "factory",
    "output",
    "heap",
    "resource",
    "fence",
    "queue",
    "allocator",
    "list",
    "descriptor_heap",
    "root_signature",
    "query_heap",
    "command_signature",
    "pipeline",
    "dma_list",
];

/// Names of methods and interfaces, for the reports of what is not answered. They are
/// not part of VCStore: a local file may give them, `names.toml` in VCStore's folder
/// (`VCSTORE_HOME`, else `%LOCALAPPDATA%\vcstore`), made by a tool kept outside the
/// repository. Without it the reports give table offsets and interface ids only.
///
/// ```toml
/// [methods.device]
/// "0x40" = "CreateCommandQueue"
/// [interfaces]
/// "189819f1-1db6-4b57-be54-1821339b85f7" = "ID3D12Device"
/// ```
#[derive(Debug, Default)]
pub struct Names {
    methods: Vec<BTreeMap<usize, String>>,
    interfaces: BTreeMap<String, String>,
}

impl Names {
    /// Reads the file's text; what it cannot read is left out.
    #[must_use]
    pub fn parse(text: &str) -> Names {
        let mut names = Names { methods: vec![BTreeMap::new(); SECTIONS.len()], ..Names::default() };
        let Ok(table) = text.parse::<toml::Table>() else {
            return names;
        };
        if let Some(methods) = table.get("methods").and_then(toml::Value::as_table) {
            for (kind, section) in SECTIONS.iter().enumerate() {
                let Some(slots) = methods.get(*section).and_then(toml::Value::as_table) else {
                    continue;
                };
                for (offset, name) in slots {
                    let offset = offset.strip_prefix("0x").and_then(|o| usize::from_str_radix(o, 16).ok());
                    if let (Some(offset), Some(name)) = (offset, name.as_str()) {
                        names.methods[kind].insert(offset, name.to_owned());
                    }
                }
            }
        }
        if let Some(interfaces) = table.get("interfaces").and_then(toml::Value::as_table) {
            for (iid, name) in interfaces {
                if let Some(name) = name.as_str() {
                    names.interfaces.insert(iid.to_ascii_lowercase(), name.to_owned());
                }
            }
        }
        names
    }

    /// The method at table offset `offset` of an object of `kind`.
    #[must_use]
    pub fn method(&self, kind: usize, offset: usize) -> Option<&str> {
        self.methods.get(kind)?.get(&offset).map(String::as_str)
    }

    /// The interface `iid`.
    #[must_use]
    pub fn interface(&self, iid: &Iid) -> Option<&str> {
        self.interfaces.get(&guid_text(iid)).map(String::as_str)
    }
}

/// The local names file's place.
fn names_file() -> Option<std::path::PathBuf> {
    let home = std::env::var_os("VCSTORE_HOME")
        .filter(|v| !v.is_empty())
        .map(std::path::PathBuf::from)
        .or_else(|| std::env::var_os("LOCALAPPDATA").map(|l| std::path::PathBuf::from(l).join("vcstore")))?;
    Some(home.join("names.toml"))
}

/// The names, read once ([`Names`]); tests never read the file.
fn names() -> &'static Names {
    static NAMES: std::sync::OnceLock<Names> = std::sync::OnceLock::new();
    NAMES.get_or_init(|| {
        if cfg!(test) {
            return Names::default();
        }
        match names_file().and_then(|f| std::fs::read_to_string(f).ok()) {
            Some(text) => Names::parse(&text),
            None => {
                tracing::info!("no local names file: unanswered calls are given by table offset and interface id");
                Names::default()
            }
        }
    })
}

/// The name of the method at table index `slot` (its offset over 8) of an object of
/// `kind`, from the local names file ([`Names`]).
#[must_use]
pub fn method_name(kind: usize, slot: usize) -> Option<&'static str> {
    names().method(kind, slot * 8)
}

const MAX_SLOTS: usize = 160;

/// One count per slot of every kind.
type Counts = [[AtomicU64; MAX_SLOTS]; KINDS.len()];

const fn counts() -> Counts {
    [const { [const { AtomicU64::new(0) }; MAX_SLOTS] }; KINDS.len()]
}

/// Calls to each unwritten slot; the first is logged.
static CALLS: Counts = counts();

/// When each unwritten slot was first and last called: milliseconds since
/// [`start_clock`], plus one (0: never).
static FIRST: Counts = counts();
static LAST: Counts = counts();

/// Calls to each slot answered quietly ([`quiet`]), and when (as [`FIRST`]).
static QUIET_CALLS: Counts = counts();
static QUIET_FIRST: Counts = counts();
static QUIET_LAST: Counts = counts();

/// The time the census of unanswered calls counts from.
static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();

/// Starts the clock of [`unanswered`]'s first and last calls (the run's start);
/// without it the clock starts at the first call counted.
pub fn start_clock() {
    START.get_or_init(std::time::Instant::now);
}

/// Counts a call to slot `[kind][slot]` of `calls`, and notes its time in `first` (if
/// the first) and `last`. Returns the calls before it.
fn note(calls: &Counts, first: &Counts, last: &Counts, kind: usize, slot: usize) -> u64 {
    let ms = u64::try_from(START.get_or_init(std::time::Instant::now).elapsed().as_millis())
        .unwrap_or(u64::MAX - 1)
        + 1;
    let before = calls[kind][slot].fetch_add(1, Ordering::Relaxed);
    if before == 0 {
        first[kind][slot].store(ms, Ordering::Relaxed);
    }
    last[kind][slot].fetch_max(ms, Ordering::Relaxed);
    before
}

/// The four registers a win64 method call carries its first arguments in,
/// as hex. A report of an unexpected slot can then tell a call passing an
/// interface GUID or a module address from one passing flags, a count or an
/// out pointer, without a local patch to this stub.
fn argument_text(args: [usize; 4]) -> String {
    format!(
        "{:#x} {:#x} {:#x} {:#x}",
        args[0], args[1], args[2], args[3]
    )
}

/// Logged once per slot, with the method's name if the local names file has it, the
/// caller's offset in its module (the title image for title calls) and the four
/// argument registers; every call is counted for [`unanswered`]. Wrong for a slot
/// that returns a value instead of an `HRESULT`; and a call made with fewer real
/// arguments shows whatever its registers held (on win64 all four are registers, so
/// reading them never touches the caller's stack).
extern "system" fn missing<const KIND: usize, const SLOT: usize>(
    this: This,
    second: usize,
    third: usize,
    fourth: usize,
) -> HRESULT {
    if note(&CALLS, &FIRST, &LAST, KIND, SLOT) == 0 {
        let args = argument_text([this as usize, second, third, fourth]);
        tracing::warn!(
            object = KINDS[KIND],
            slot = format_args!("{:#x}", SLOT * 8),
            method = method_name(KIND, SLOT).unwrap_or("-"),
            caller = caller(1),
            args = %args,
            "method not implemented"
        );
    }
    E_NOTIMPL
}

/// A call the title made that we do not answer yet, or answer quietly, and how often
/// and when it came.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Unanswered {
    /// The kind of object it was made on.
    pub object: &'static str,
    /// The method (its table offset and name) or the interface (its id and name).
    pub what: String,
    pub calls: u64,
    /// The first and the last call, in milliseconds since [`start_clock`] (methods
    /// only; an interface asked for has no times).
    pub first_ms: Option<u64>,
    pub last_ms: Option<u64>,
    /// Answered with success and nothing done ([`quiet`]), not refused.
    pub quiet: bool,
    /// For a quiet method that keeps its arguments ([`quiet_with`]): each distinct set
    /// with its calls, the most frequent first.
    pub args: Vec<(Vec<u64>, u64)>,
    /// Its calls whose set was not kept (past [`ARGS_KEPT`] distinct sets).
    pub args_dropped: u64,
}

/// The method slots of `calls` that were called, with their times.
fn called(calls: &Counts, first: &Counts, last: &Counts, quiet: bool, all: &mut Vec<Unanswered>) {
    let at = |t: &AtomicU64| t.load(Ordering::Relaxed).checked_sub(1);
    for (kind, slots) in calls.iter().enumerate() {
        for (slot, n) in slots.iter().enumerate() {
            let n = n.load(Ordering::Relaxed);
            if n > 0 {
                let what = match method_name(kind, slot) {
                    Some(name) => format!("method {:#x} {name}", slot * 8),
                    None => format!("method {:#x}", slot * 8),
                };
                let (args, args_dropped) = if quiet { kept_args(kind, slot) } else { (Vec::new(), 0) };
                all.push(Unanswered {
                    object: KINDS[kind],
                    what,
                    calls: n,
                    first_ms: at(&first[kind][slot]),
                    last_ms: at(&last[kind][slot]),
                    quiet,
                    args,
                    args_dropped,
                });
            }
        }
    }
}

/// Every call not answered so far (methods not written and interfaces not answered
/// to), then every call answered quietly; each the most frequent first.
#[must_use]
pub fn unanswered() -> Vec<Unanswered> {
    let mut all = Vec::new();
    called(&CALLS, &FIRST, &LAST, false, &mut all);
    let unknown = UNKNOWN.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    for (&(kind, id), &calls) in unknown.iter() {
        let what = match interface_name(&id) {
            Some(name) => format!("interface {} {name}", guid_text(&id)),
            None => format!("interface {}", guid_text(&id)),
        };
        all.push(Unanswered { object: KINDS[kind], what, calls, first_ms: None, last_ms: None, quiet: false, args: Vec::new(), args_dropped: 0 });
    }
    called(&QUIET_CALLS, &QUIET_FIRST, &QUIET_LAST, true, &mut all);
    all.sort_by(|a, b| {
        a.quiet
            .cmp(&b.quiet)
            .then_with(|| b.calls.cmp(&a.calls))
            .then_with(|| a.object.cmp(b.object))
            .then_with(|| a.what.cmp(&b.what))
    });
    all
}

/// Seconds, to the tenth, of a time in milliseconds; "-" for none.
fn seconds(ms: Option<u64>) -> String {
    ms.map_or_else(|| "-".to_owned(), |ms| format!("{}.{}", ms / 1000, ms % 1000 / 100))
}

/// Logs [`unanswered`], one line per call, at the end of a run: first the calls not
/// answered, then those answered quietly, each with its first and last call (seconds
/// since the run's start).
pub fn log_unanswered() {
    let all = unanswered();
    let (quiet, refused): (Vec<_>, Vec<_>) = all.into_iter().partition(|u| u.quiet);
    if refused.is_empty() {
        tracing::info!("graphics objects: every call the title made was answered");
    } else {
        tracing::warn!(kinds = refused.len(), "graphics objects: calls not answered during the run");
        for u in refused {
            tracing::warn!(object = u.object, what = %u.what, calls = u.calls, first_s = %seconds(u.first_ms), last_s = %seconds(u.last_ms), "not answered");
        }
    }
    if !quiet.is_empty() {
        tracing::info!(kinds = quiet.len(), "graphics objects: calls answered quietly (success, nothing done) during the run");
        for u in quiet {
            tracing::info!(object = u.object, what = %u.what, calls = u.calls, first_s = %seconds(u.first_ms), last_s = %seconds(u.last_ms), "answered quietly");
            if !u.args.is_empty() {
                tracing::info!(
                    object = u.object,
                    what = %u.what,
                    distinct = u.args.len(),
                    not_kept = u.args_dropped,
                    most_frequent = %args_text(&u.args),
                    "answered quietly: its arguments"
                );
            }
        }
    }
}

/// A return address `up` frames above our caller (1: whoever called our
/// caller), as `+offset` into its module.
#[inline(never)]
pub fn caller(up: u32) -> String {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Diagnostics::Debug::RtlCaptureStackBackTrace;
        use windows_sys::Win32::System::LibraryLoader::{
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            GetModuleHandleExW,
        };
        let mut frame = std::ptr::null_mut();
        // SAFETY: room for one frame; skips this function and `up` callers.
        if unsafe { RtlCaptureStackBackTrace(1 + up, 1, &mut frame, std::ptr::null_mut()) } == 1 {
            let mut module = std::ptr::null_mut();
            // SAFETY: looks up the module holding the address, no reference.
            let found = unsafe {
                GetModuleHandleExW(
                    GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS
                        | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                    frame as *const u16,
                    &mut module,
                )
            };
            if found != 0 {
                return format!("+{:#x}", frame as usize - module as usize);
            }
            return format!("{frame:?}");
        }
    }
    String::new()
}

/// Distinct argument sets kept for each quiet method that keeps them ([`quiet_with`]).
pub const ARGS_KEPT: usize = 64;

/// For each (kind, slot) that keeps its arguments: each distinct set with its calls, and
/// the calls whose set was past [`ARGS_KEPT`].
type ArgBook = std::collections::HashMap<(usize, usize), (std::collections::HashMap<Vec<u64>, u64>, u64)>;

static ARGS: std::sync::Mutex<Option<ArgBook>> = std::sync::Mutex::new(None);

/// A call of slot `slot` of a `kind` object answered quietly, as [`quiet`] counts it,
/// whose arguments are worth knowing before it is answered for real (does the title ever
/// switch heaps, set a mask other than all ones, register a callback): `args` is kept
/// among the slot's distinct sets, [`ARGS_KEPT`] at most, with its calls.
pub fn quiet_with(kind: usize, slot: usize, args: &[u64]) {
    note(&QUIET_CALLS, &QUIET_FIRST, &QUIET_LAST, kind, slot);
    let mut book = ARGS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let (sets, dropped) = book.get_or_insert_with(Default::default).entry((kind, slot)).or_default();
    if let Some(n) = sets.get_mut(args) {
        *n += 1;
    } else if sets.len() < ARGS_KEPT {
        sets.insert(args.to_vec(), 1);
    } else {
        *dropped += 1;
    }
}

/// The argument sets kept for `kind`'s slot `slot`, the most frequent first, and the
/// calls not kept.
fn kept_args(kind: usize, slot: usize) -> (Vec<(Vec<u64>, u64)>, u64) {
    let book = ARGS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some((sets, dropped)) = book.as_ref().and_then(|b| b.get(&(kind, slot))) else {
        return (Vec::new(), 0);
    };
    let mut v: Vec<(Vec<u64>, u64)> = sets.iter().map(|(a, n)| (a.clone(), *n)).collect();
    v.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    (v, *dropped)
}

/// The eight most frequent argument sets, as `[a, b]×calls`, in hex.
fn args_text(args: &[(Vec<u64>, u64)]) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    for (set, n) in args.iter().take(8) {
        if !out.is_empty() {
            out.push(' ');
        }
        let words: Vec<String> = set.iter().map(|w| format!("{w:#x}")).collect();
        let _ = write!(out, "[{}]x{n}", words.join(", "));
    }
    out
}

/// Accepts and ignores (markers, hints, debug-only settings): slot `SLOT` of a `KIND`
/// object. Every call is counted for [`unanswered`], as answered quietly.
pub extern "system" fn quiet<const KIND: usize, const SLOT: usize>() -> HRESULT {
    note(&QUIET_CALLS, &QUIET_FIRST, &QUIET_LAST, KIND, SLOT);
    S_OK
}

macro_rules! missing {
    ($kind:ident; $($slot:literal)*) => { [$(missing::<$kind, $slot> as *const ()),*] };
}

macro_rules! quiet {
    ($kind:ident; $($slot:literal)*) => { [$(quiet::<$kind, $slot> as *const ()),*] };
}

/// The [`quiet`] answer of every slot of a `KIND` object, by slot: a table picks the
/// ones it answers quietly.
pub const fn quiet_table<const KIND: usize>() -> [*const (); MAX_SLOTS] {
    quiet!(KIND;
        0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31
        32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59 60
        61 62 63 64 65 66 67 68 69 70 71 72 73 74 75 76 77 78 79 80 81 82 83 84 85 86 87 88 89
        90 91 92 93 94 95 96 97 98 99 100 101 102 103 104 105 106 107 108 109 110 111 112 113
        114 115 116 117 118 119 120 121 122 123 124 125 126 127 128 129 130 131 132 133 134 135
        136 137 138 139 140 141 142 143 144 145 146 147 148 149 150 151 152 153 154 155 156 157
        158 159
    )
}

/// A table of `N` slots that log and fail; callers fill in what they have.
/// Tables are made longer than the interfaces we know, so that a method a
/// newer title adds logs instead of jumping into whatever follows the table.
pub const fn missing_table<const KIND: usize, const N: usize>() -> [*const (); N] {
    let all = missing!(KIND;
        0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31
        32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59 60
        61 62 63 64 65 66 67 68 69 70 71 72 73 74 75 76 77 78 79 80 81 82 83 84 85 86 87 88 89
        90 91 92 93 94 95 96 97 98 99 100 101 102 103 104 105 106 107 108 109 110 111 112 113
        114 115 116 117 118 119 120 121 122 123 124 125 126 127 128 129 130 131 132 133 134 135
        136 137 138 139 140 141 142 143 144 145 146 147 148 149 150 151 152 153 154 155 156 157
        158 159
    );
    assert!(N <= all.len());
    let mut table = [std::ptr::null(); N];
    let mut i = 0;
    while i < N {
        table[i] = all[i];
        i += 1;
    }
    table[1] = add_ref as *const ();
    table[2] = release as *const ();
    table
}

#[cfg(test)]
pub fn slot<F: Copy>(object: This, offset: usize) -> F {
    // SAFETY: `object` is ours and its table has the slot.
    let f = unsafe { *(*object).functions.add(offset / 8) };
    // SAFETY: the caller names the slot's signature.
    unsafe { std::mem::transmute_copy(&f) }
}

/// The eight entries after the table's first `old_len` (what it had before
/// they were added) are there, are all different and are the table's
/// logging, failing ones, [`missing`]. They are compared, not called, so that
/// the slots they stand for are not marked as reported.
#[cfg(test)]
pub fn assert_room<const KIND: usize, const N: usize>(table: &Table<N>, old_len: usize) {
    assert!(N >= old_len + 8, "{N} entries, {old_len} before");
    let all = missing_table::<KIND, N>();
    let spare = &table.0[old_len..old_len + 8];
    for (i, &entry) in spare.iter().enumerate() {
        assert!(!entry.is_null(), "entry {}", old_len + i);
        assert!(entry == all[old_len + i], "entry {}", old_len + i);
        assert!(!spare[..i].contains(&entry), "entry {i} repeats");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TAG: Iid = [1; 16];
    const OTHER_TAG: Iid = [2; 16];

    extern "system" fn release_test_object(this: This) -> u32 {
        release_boxed::<Object>(this)
    }

    fn new_test_object() -> This {
        static TABLE: Table<7> = {
            let mut functions = d3d12_object(missing_table::<DEVICE, 7>());
            functions[2] = release_test_object as *const ();
            Table(functions)
        };
        let mut this = std::ptr::null();
        assert_eq!(
            hand_out(
                DEVICE,
                Box::new(Object::new(&TABLE)),
                &TAG,
                &[TAG],
                &mut this
            ),
            S_OK
        );
        this
    }

    #[test]
    fn private_data_is_scoped_to_object_and_id() {
        let first = new_test_object();
        let second = new_test_object();
        let set =
            slot::<extern "system" fn(This, *const Iid, u32, *const u8) -> HRESULT>(first, 0x20);
        let get =
            slot::<extern "system" fn(This, *const Iid, *mut u32, *mut u8) -> HRESULT>(first, 0x18);
        let release = slot::<extern "system" fn(This) -> u32>(first, 0x10);

        assert_eq!(set(first, &TAG, 1, b"a".as_ptr()), S_OK);
        assert_eq!(set(first, &OTHER_TAG, 0, b"".as_ptr()), S_OK);
        assert_eq!(set(second, &TAG, 2, b"bc".as_ptr()), S_OK);
        assert_eq!(set(first, &TAG, 3, b"def".as_ptr()), S_OK);
        assert_eq!(add_ref(first), 2);
        assert_eq!(release(first), 1);

        let mut size = 0;
        let mut data = [0; 3];
        assert_eq!(get(first, &TAG, &mut size, std::ptr::null_mut()), S_OK);
        assert_eq!(size, 3);
        size = 1;
        assert_eq!(get(first, &TAG, &mut size, data.as_mut_ptr()), MORE_DATA);
        assert_eq!(size, 3);
        assert_eq!(data, [0; 3]);
        assert_eq!(get(first, &TAG, &mut size, data.as_mut_ptr()), S_OK);
        assert_eq!(&data, b"def");

        assert_eq!(set(first, &TAG, 99, std::ptr::null()), S_OK);
        assert_eq!(get(first, &TAG, &mut size, data.as_mut_ptr()), NOT_FOUND);
        assert_eq!(size, 0);
        assert_eq!(get(first, &OTHER_TAG, &mut size, data.as_mut_ptr()), S_OK);
        assert_eq!(size, 0);
        assert_eq!(release(first), 0);
        size = 3;
        assert_eq!(get(second, &TAG, &mut size, data.as_mut_ptr()), S_OK);
        assert_eq!(&data[..size as usize], b"bc");
        assert_eq!(release(second), 0);
    }

    #[test]
    #[ignore = "synthetic release benchmark; run with --release --ignored --nocapture"]
    fn benchmark_private_data_release() {
        use std::hint::black_box;
        use std::time::Instant;

        const RELEASES: usize = 50_000;
        for count in [128, 512, 1024] {
            let live: Vec<_> = (0..count).map(|_| new_test_object()).collect();
            let set = slot::<extern "system" fn(This, *const Iid, u32, *const u8) -> HRESULT>(
                live[0], 0x20,
            );
            let release = slot::<extern "system" fn(This) -> u32>(live[0], 0x10);
            for &object in &live {
                assert_eq!(set(object, &TAG, 1, b"a".as_ptr()), S_OK);
            }
            let mut samples = [0.0; 5];
            for sample in &mut samples {
                let mut retiring: Vec<_> = (0..256).map(|_| new_test_object()).collect();
                let retiring_count = retiring.len();
                let start = Instant::now();
                for index in 0..RELEASES {
                    let object = new_test_object();
                    if index % 4 == 0 {
                        assert_eq!(set(object, &TAG, 1, b"b".as_ptr()), S_OK);
                    }
                    let old = std::mem::replace(&mut retiring[index % retiring_count], object);
                    black_box(release(black_box(old)));
                }
                *sample = start.elapsed().as_secs_f64() * 1e9 / RELEASES as f64;
                for object in retiring {
                    assert_eq!(release(object), 0);
                }
            }
            samples.sort_by(f64::total_cmp);
            println!(
                "{count:4} live entries: {:8.1} ns/object (median)",
                samples[2]
            );
            for object in live {
                assert_eq!(release(object), 0);
            }
        }
    }

    #[test]
    fn final_release_clears_private_data_before_drop() {
        #[repr(C)]
        struct OwnedObject(Object);

        impl Drop for OwnedObject {
            fn drop(&mut self) {
                let address = std::ptr::from_ref(&self.0) as usize;
                let data = private_data();
                assert!(!data.contains_key(&(address, [u8::MIN; 16])));
                assert!(!data.contains_key(&(address, TAG)));
                assert!(!data.contains_key(&(address, [u8::MAX; 16])));
            }
        }

        static TABLE: Table<0> = Table([]);
        let this: This = Box::into_raw(Box::new(OwnedObject(Object::new(&TABLE)))).cast();
        assert_eq!(add_ref(this), 1);
        for id in [[u8::MIN; 16], TAG, [u8::MAX; 16]] {
            assert_eq!(set_private_data(this, &id, 1, b"a".as_ptr()), S_OK);
        }
        assert_eq!(release_boxed::<OwnedObject>(this), 0);
    }

    #[test]
    fn unimplemented_calls_report_their_argument_registers() {
        assert_eq!(
            argument_text([0x1234_0000, 0x0, 0xdead_beef_cafe, 0xffff_ffff_ffff_fff6]),
            "0x12340000 0x0 0xdeadbeefcafe 0xfffffffffffffff6"
        );
    }

    /// The names file gives methods by object and table offset, and interfaces by id;
    /// what it does not give, or cannot be read, is no name.
    #[test]
    fn names_come_from_the_local_file() {
        let names = Names::parse(
            r#"
            [methods.device]
            "0xd0" = "Second"
            "bad" = "Ignored"
            [methods.dma_list]
            "0x8" = "First"
            [interfaces]
            "01020304-0506-0708-090A-0b0c0d0e0f10" = "IExample"
            "#,
        );
        assert_eq!(names.method(DEVICE, 0xd0), Some("Second"));
        assert_eq!(names.method(DMA_LIST, 0x8), Some("First"));
        assert_eq!(names.method(LIST, 0xd0), None);
        assert_eq!(names.method(DEVICE, 0xd8), None);
        let example = guid(0x0102_0304, 0x0506, 0x0708, [9, 10, 11, 12, 13, 14, 15, 16]);
        assert_eq!(names.interface(&example), Some("IExample"));
        assert_eq!(names.interface(&[7; 16]), None);
        assert!(Names::parse("not [ toml").method(DEVICE, 0).is_none());
        // Without the file (tests never read it) only `IUnknown` is named.
        assert_eq!(interface_name(&IUNKNOWN), Some("IUnknown"));
        assert_eq!(method_name(DEVICE, 0xd0 / 8), None);
    }

    /// A method not written and an interface not answered to are each counted on every
    /// call, and the summary names them.
    #[test]
    fn unanswered_calls_are_counted_and_named() {
        const SLOT: usize = 0x30 / 8;
        let m = missing::<COMMAND_SIGNATURE, SLOT>;
        assert_eq!(m(std::ptr::null(), 0, 0, 0), E_NOTIMPL);
        assert_eq!(m(std::ptr::null(), 0, 0, 0), E_NOTIMPL);
        let odd: Iid = [0x5a; 16];
        let mut out: This = std::ptr::dangling();
        for _ in 0..3 {
            assert_eq!(answer(QUERY_HEAP, &odd, None, &mut out), E_NOINTERFACE);
            assert!(out.is_null());
        }
        let all = unanswered();
        let method = all.iter().find(|u| u.object == "command signature" && u.what == "method 0x30");
        assert_eq!(method.map(|u| u.calls), Some(2), "{all:?}");
        let text = format!("interface {}", guid_text(&odd));
        let interface = all.iter().find(|u| u.object == "query heap" && u.what == text);
        assert_eq!(interface.map(|u| u.calls), Some(3), "{all:?}");
        let pos = |what: &str| all.iter().position(|u| u.what == what);
        assert!(pos(&text) < pos("method 0x30"), "the most frequent first");
    }

    /// A method answered quietly is counted on every call, with its first and last
    /// call, and the summary gives it after every call refused, however often it came.
    #[test]
    fn quiet_answers_are_counted_with_their_times() {
        const SLOT: usize = 0x48 / 8;
        start_clock();
        let q: extern "system" fn() -> HRESULT = quiet::<COMMAND_SIGNATURE, SLOT>;
        assert_eq!(quiet_table::<COMMAND_SIGNATURE>()[SLOT], q as *const ());
        for _ in 0..5 {
            assert_eq!(q(), S_OK);
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
        assert_eq!(q(), S_OK);
        let refused = missing::<COMMAND_SIGNATURE, { 0x50 / 8 }>;
        assert_eq!(refused(std::ptr::null(), 0, 0, 0), E_NOTIMPL);
        let all = unanswered();
        let quiet = all.iter().find(|u| u.object == "command signature" && u.what == "method 0x48");
        let quiet = quiet.unwrap_or_else(|| panic!("{all:?}"));
        assert!(quiet.quiet);
        assert_eq!(quiet.calls, 6);
        let (first, last) = (quiet.first_ms.unwrap(), quiet.last_ms.unwrap());
        assert!(last >= first + 5, "{first} {last}");
        let refused = all.iter().position(|u| u.what == "method 0x50").unwrap();
        let quiet = all.iter().position(|u| u.what == "method 0x48").unwrap();
        assert!(refused < quiet, "refused calls first: {all:?}");
        assert!(!all[refused].quiet && all[refused].first_ms.is_some());
        assert_eq!(seconds(Some(12_345)), "12.3");
        assert_eq!(seconds(None), "-");
    }

    /// A quiet method that keeps its arguments lists each distinct set with its calls,
    /// the most frequent first, keeps [`ARGS_KEPT`] sets at most, counts the calls past
    /// that, and is counted as a quiet call each time.
    #[test]
    fn quiet_arguments_are_kept_by_distinct_set() {
        const SLOT: usize = 0x60 / 8;
        for _ in 0..3 {
            quiet_with(COMMAND_SIGNATURE, SLOT, &[2, 0xA0, 0xB0]);
        }
        quiet_with(COMMAND_SIGNATURE, SLOT, &[1, 0xA0]);
        for i in 0..ARGS_KEPT as u64 {
            quiet_with(COMMAND_SIGNATURE, SLOT, &[9, i]);
        }
        let all = unanswered();
        let u = all.iter().find(|u| u.object == "command signature" && u.what == "method 0x60").unwrap_or_else(|| panic!("{all:?}"));
        assert!(u.quiet);
        assert_eq!(u.calls, 4 + ARGS_KEPT as u64);
        assert_eq!(u.args.len(), ARGS_KEPT);
        assert_eq!(u.args[0], (vec![2, 0xA0, 0xB0], 3), "the most frequent first");
        assert_eq!(u.args_dropped, 2, "the sets past the cap");
        assert!(args_text(&u.args).starts_with("[0x2, 0xa0, 0xb0]x3 [0x1, 0xa0]x1"), "{}", args_text(&u.args));
    }

    #[test]
    fn guids_round_trip_through_text() {
        let g = guid(
            0x189819f1,
            0x1db6,
            0x4b57,
            [0xbe, 0x54, 0x18, 0x21, 0x33, 0x9b, 0x85, 0xf7],
        );
        assert_eq!(g[..4], [0xf1, 0x19, 0x98, 0x18]);
        assert_eq!(guid_text(&g), "189819f1-1db6-4b57-be54-1821339b85f7");
    }

    #[test]
    fn add_ref_alive_and_is_alive_check_refcount_bounds() {
        static TABLE: Table<0> = Table([]);
        let object = Object::new(&TABLE);
        let this: This = &object;
        assert!(!is_alive(this));
        assert!(!add_ref_alive(this));
        assert_eq!(object.refs.load(Ordering::Relaxed), 0);

        object.refs.store(1, Ordering::Relaxed);
        assert!(is_alive(this));
        assert!(add_ref_alive(this));
        assert_eq!(object.refs.load(Ordering::Relaxed), 2);

        object.refs.store(u32::MAX, Ordering::Relaxed);
        assert!(is_alive(this));
        assert!(!add_ref_alive(this));
        assert_eq!(object.refs.load(Ordering::Relaxed), u32::MAX);
    }
}

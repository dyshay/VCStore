// Taken from VIctory (GPL-3.0), crates/victory-gpu/src/dxgi.rs at 3126bff1, adapted for VCStore.
//! The DXGI side of the device: one adapter with one output, reached from the device by
//! interface query (the title asks the device for its DXGI device, then the adapter, its
//! description and its first output). Tables follow the interfaces' order: `IUnknown`,
//! the DXGI object methods (private data, parent), then each interface's methods; what
//! is not written logs its table offset once and fails (`vcs-res`'s missing slots).
//!
//! **Layout**: every DXGI object is the object header, then a private-data pointer (null
//! here: private data goes through the table); the DXGI device holds the device after
//! it.

use std::sync::OnceLock;

use vcs_res::object::{self, ADAPTER, DXGI_DEVICE, E_INVALIDARG, FACTORY, HRESULT, Iid, MORE_DATA, NOT_FOUND, OUTPUT, Object, S_OK, Table, This, guid};

/// `IDXGIDevice`, `1` and `2`, base first.
pub const DEVICE_IIDS: [Iid; 3] = [
    guid(0x54ec_77fa, 0x1377, 0x44e6, [0x8c, 0x32, 0x88, 0xfd, 0x5f, 0x44, 0xc8, 0x4c]),
    guid(0x77db_970f, 0x6276, 0x48ba, [0xba, 0x28, 0x07, 0x01, 0x43, 0xb4, 0x39, 0x2c]),
    guid(0x0500_8617, 0xfbfd, 0x4051, [0xa7, 0x90, 0x14, 0x48, 0x84, 0xb4, 0xf6, 0xa9]),
];
/// `IDXGIAdapter`, `1` and `2`.
const ADAPTER_IIDS: [Iid; 3] = [
    guid(0x2411_e7e1, 0x12ac, 0x4ccf, [0xbd, 0x14, 0x97, 0x98, 0xe8, 0x53, 0x4d, 0xc0]),
    guid(0x2903_8f61, 0x3839, 0x4626, [0x91, 0xfd, 0x08, 0x68, 0x79, 0x01, 0x1a, 0x05]),
    guid(0x0aa1_ae0a, 0xfa0e, 0x4b84, [0x86, 0x44, 0xe0, 0x5f, 0xf8, 0xe5, 0xac, 0xb5]),
];
/// `IDXGIFactory`, `1` and `2`.
const FACTORY_IIDS: [Iid; 3] = [
    guid(0x7b71_66ec, 0x21c7, 0x44ae, [0xb2, 0x1a, 0xc9, 0xae, 0x32, 0x1a, 0xe3, 0x69]),
    guid(0x770a_ae78, 0xf26f, 0x4dba, [0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87]),
    guid(0x50c8_3a1c, 0xe072, 0x4c48, [0x87, 0xb0, 0x36, 0x30, 0xfa, 0x36, 0xa6, 0xd0]),
];
/// `IDXGIOutput`.
const OUTPUT_IIDS: [Iid; 1] = [guid(0xae02_eedb, 0xc735, 0x4690, [0x8d, 0x52, 0x5a, 0x8d, 0xc2, 0x02, 0x13, 0xaa])];

/// A DXGI object: the header, then its private-data pointer.
#[repr(C)]
struct DxgiObject {
    object: Object,
    private_data: u64,
}

/// The DXGI device: a DXGI object, then the device.
#[repr(C)]
struct DxgiDevice {
    base: DxgiObject,
    device: u64,
}
const _: () = assert!(std::mem::offset_of!(DxgiDevice, device) == size_of::<Object>() + 8);

// SAFETY: its table is static and immutable, its count atomic, its other fields plain
// numbers.
unsafe impl Send for DxgiDevice {}

static ADAPTER_OBJECT: DxgiObject = DxgiObject { object: Object::new(&ADAPTER_FUNCTIONS), private_data: 0 };
static FACTORY_OBJECT: DxgiObject = DxgiObject { object: Object::new(&FACTORY_FUNCTIONS), private_data: 0 };
static OUTPUT_OBJECT: DxgiObject = DxgiObject { object: Object::new(&OUTPUT_FUNCTIONS), private_data: 0 };

fn this_of<T>(object: &'static T) -> This {
    std::ptr::from_ref(object).cast()
}

/// The device's DXGI device, made the first time it is asked.
pub fn device() -> This {
    static DEVICE: OnceLock<DxgiDevice> = OnceLock::new();
    this_of(DEVICE.get_or_init(|| DxgiDevice {
        base: DxgiObject { object: Object::new(&DEVICE_FUNCTIONS), private_data: 0 },
        device: std::ptr::from_ref(crate::device::device()) as u64,
    }))
}

/// Whether `iid` is one of the DXGI device's (not `IUnknown`, which the device answers).
#[must_use]
pub fn is_device(iid: *const Iid) -> bool {
    // SAFETY: the title passes an interface id (null is tolerated).
    unsafe { iid.as_ref() }.is_some_and(|i| DEVICE_IIDS.contains(i))
}

/// `found` if `iid` is one of `known`.
fn query(kind: usize, iid: *const Iid, known: &[Iid], found: This, out: *mut This) -> HRESULT {
    object::answer(kind, iid, object::is(iid, known).then_some(found), out)
}

fn enumeration_not_found(out: *mut This) -> HRESULT {
    if !out.is_null() {
        // SAFETY: the caller supplies a writable output slot when non-null.
        unsafe { out.write(std::ptr::null()) };
    }
    NOT_FOUND
}

/// The DXGI device also answers for the device.
extern "system" fn device_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    if crate::device::is_device(iid) && !object::is(iid, &[]) {
        return object::answer(DXGI_DEVICE, iid, Some(this_of(crate::device::device())), out);
    }
    query(DXGI_DEVICE, iid, &DEVICE_IIDS, this, out)
}
extern "system" fn device_parent(_: This, iid: *const Iid, out: *mut This) -> HRESULT {
    query(DXGI_DEVICE, iid, &ADAPTER_IIDS, this_of(&ADAPTER_OBJECT), out)
}
extern "system" fn device_adapter(_: This, out: *mut This) -> HRESULT {
    object::answer(DXGI_DEVICE, &ADAPTER_IIDS[0], Some(this_of(&ADAPTER_OBJECT)), out)
}

extern "system" fn adapter_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    query(ADAPTER, iid, &ADAPTER_IIDS, this, out)
}
extern "system" fn adapter_parent(_: This, iid: *const Iid, out: *mut This) -> HRESULT {
    query(ADAPTER, iid, &FACTORY_IIDS, this_of(&FACTORY_OBJECT), out)
}
extern "system" fn adapter_outputs(_: This, index: u32, out: *mut This) -> HRESULT {
    if index != 0 {
        return enumeration_not_found(out);
    }
    object::answer(ADAPTER, &OUTPUT_IIDS[0], Some(this_of(&OUTPUT_OBJECT)), out)
}

/// `DXGI_ADAPTER_DESC`.
#[repr(C)]
struct AdapterDescription {
    name: [u16; 128],
    vendor: u32,
    device: u32,
    subsystem: u32,
    revision: u32,
    dedicated_video_memory: usize,
    dedicated_system_memory: usize,
    shared_system_memory: usize,
    luid: [u32; 2],
}
const _: () = assert!(size_of::<AdapterDescription>() == 0x130);

/// The console GPU's vendor.
const AMD: u32 = 0x1002;

/// `GetDesc`: the console's GPU, with the title's memory split (GPU-optimal as video
/// memory, standard as shared) as the console reports it.
extern "system" fn adapter_description(_: This, out: *mut AdapterDescription) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    let mut name = [0; 128];
    for (slot, unit) in name.iter_mut().zip("VCStore console GPU".encode_utf16()) {
        *slot = unit;
    }
    let (gpu_optimal, standard) = vcs_hle::console::current().title_memory();
    let description = AdapterDescription {
        name,
        vendor: AMD,
        device: 0,
        subsystem: 0,
        revision: 0,
        dedicated_video_memory: gpu_optimal,
        dedicated_system_memory: 0,
        shared_system_memory: standard,
        luid: [1, 0],
    };
    // SAFETY: checked non-null; the title passes room for the description.
    unsafe { out.write(description) };
    S_OK
}

extern "system" fn factory_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    query(FACTORY, iid, &FACTORY_IIDS, this, out)
}
extern "system" fn factory_adapters(_: This, index: u32, out: *mut This) -> HRESULT {
    if index != 0 {
        return enumeration_not_found(out);
    }
    object::answer(FACTORY, &ADAPTER_IIDS[0], Some(this_of(&ADAPTER_OBJECT)), out)
}

extern "system" fn output_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    query(OUTPUT, iid, &OUTPUT_IIDS, this, out)
}
extern "system" fn output_parent(_: This, iid: *const Iid, out: *mut This) -> HRESULT {
    query(OUTPUT, iid, &ADAPTER_IIDS, this_of(&ADAPTER_OBJECT), out)
}

/// `DXGI_MODE_DESC` (7 words) and the console's mode (one more: its flags): size, refresh
/// rate (numerator, denominator), format, scanline order, scaling, flags.
type Mode = [u32; 8];

/// The display the console reports: a 3840x2160 set at 60 Hz, progressive.
/// shortcut: fixed, not the host display's; report the host's if a title sizes its
/// output or paces by the mode list.
const MODE: Mode = [3840, 2160, 60, 1, 0, 1, 0, 0];

/// The mode list, `words` words per mode: the count alone when `out` is null; what fits
/// otherwise, with `MORE_DATA` when the title's room is short.
fn modes(count: *mut u32, out: *mut u32, words: usize) -> HRESULT {
    // SAFETY: the title passes its count (null is tolerated).
    let Some(count) = (unsafe { count.as_mut() }) else {
        return E_INVALIDARG;
    };
    let n = 1;
    if out.is_null() {
        *count = n;
        return S_OK;
    }
    if *count < n {
        return MORE_DATA;
    }
    // SAFETY: checked non-null; room for `count` >= 1 modes of `words` words.
    unsafe { out.copy_from_nonoverlapping(MODE.as_ptr(), words) };
    *count = n;
    S_OK
}

/// `GetDisplayModeList(format, flags, count, modes)`.
extern "system" fn display_modes(_: This, _format: u32, _flags: u32, count: *mut u32, out: *mut u32) -> HRESULT {
    modes(count, out, 7)
}

/// `GetDisplayModeListX(format, flags, count, modes)`: the console's modes, with flags.
extern "system" fn display_modes_x(_: This, _format: u32, _flags: u32, count: *mut u32, out: *mut u32) -> HRESULT {
    modes(count, out, 8)
}

/// `IUnknown` 3, object 4, device 5, then versions 1 (2) and 2 (3).
static DEVICE_FUNCTIONS: Table<32> = {
    let mut f = object::missing_table::<DXGI_DEVICE, 32>();
    f[0] = device_query as *const ();
    f[6] = device_parent as *const (); // 0x30
    f[7] = device_adapter as *const (); // 0x38
    Table(f)
};
const _: () = assert!(object::slots(&DEVICE_FUNCTIONS) >= object::console_slots::DXGI_DEVICE);

/// `IUnknown` 3, object 4, adapter 3, then versions 1 and 2 (1 each).
static ADAPTER_FUNCTIONS: Table<24> = {
    let mut f = object::missing_table::<ADAPTER, 24>();
    f[0] = adapter_query as *const ();
    f[6] = adapter_parent as *const (); // 0x30
    f[7] = adapter_outputs as *const (); // 0x38
    f[8] = adapter_description as *const (); // 0x40
    Table(f)
};
const _: () = assert!(object::slots(&ADAPTER_FUNCTIONS) >= object::console_slots::ADAPTER);

/// `IUnknown` 3, object 4, factory 5, then versions 1 (2) and 2 (11).
static FACTORY_FUNCTIONS: Table<40> = {
    let mut f = object::missing_table::<FACTORY, 40>();
    f[0] = factory_query as *const ();
    f[7] = factory_adapters as *const (); // 0x38
    f[12] = factory_adapters as *const (); // 0x60, the same for version 1
    Table(f)
};
const _: () = assert!(object::slots(&FACTORY_FUNCTIONS) >= object::console_slots::FACTORY);

/// `IUnknown` 3, object 4, output 15 (12 as on PC, then 3 of the console's).
static OUTPUT_FUNCTIONS: Table<32> = {
    let mut f = object::missing_table::<OUTPUT, 32>();
    f[0] = output_query as *const ();
    f[6] = output_parent as *const (); // 0x30
    f[8] = display_modes as *const (); // 0x40
    f[21] = display_modes_x as *const (); // 0xa8
    Table(f)
};
const _: () = assert!(object::slots(&OUTPUT_FUNCTIONS) >= object::console_slots::OUTPUT);

#[cfg(test)]
mod tests {
    use vcs_res::object::E_NOINTERFACE;

    use super::*;

    fn slot<F: Copy>(object: This, offset: usize) -> F {
        // SAFETY: one of our objects; its first field is its table, which has the slot.
        let f = unsafe { *(*object.cast::<*const *const ()>()).add(offset / 8) };
        // SAFETY: the caller names the slot's signature.
        unsafe { std::mem::transmute_copy(&f) }
    }

    type Query = extern "system" fn(This, *const Iid, *mut This) -> HRESULT;
    type Get = extern "system" fn(This, *mut This) -> HRESULT;
    type Indexed = extern "system" fn(This, u32, *mut This) -> HRESULT;
    type Describe = extern "system" fn(This, *mut AdapterDescription) -> HRESULT;
    type Modes = extern "system" fn(This, u32, u32, *mut u32, *mut u32) -> HRESULT;

    /// A title's startup: device, DXGI device, adapter, description, factory, first
    /// output and its modes; the DXGI device holds the device and answers for it.
    #[test]
    fn startup_walks_from_device_to_output() {
        let d3d = this_of(crate::device::device());
        let newest_pc = guid(0x6007_896c, 0x3244, 0x4afd, [0xbf, 0x18, 0xa6, 0xd3, 0xbe, 0xda, 0x50, 0x23]);
        let mut dxgi = std::ptr::null();
        let qi = slot::<Query>(d3d, 0);
        assert_eq!(qi(d3d, &newest_pc, &mut dxgi), E_NOINTERFACE);
        assert!(dxgi.is_null());
        for iid in &DEVICE_IIDS {
            assert_eq!(qi(d3d, iid, &mut dxgi), S_OK);
            assert_eq!(dxgi, device());
        }
        // SAFETY: our DXGI device: the device after the header and the private data.
        assert_eq!(unsafe { dxgi.cast::<u8>().add(size_of::<Object>() + 8).cast::<u64>().read() }, d3d as u64);
        let mut back = std::ptr::null();
        assert_eq!(slot::<Query>(dxgi, 0)(dxgi, &crate::device::DEVICE_IIDS[0], &mut back), S_OK);
        assert_eq!(back, d3d);
        assert_eq!(slot::<Query>(dxgi, 0)(dxgi, &object::IUNKNOWN, &mut back), S_OK);
        assert_eq!(back, dxgi);

        let mut adapter = std::ptr::null();
        assert_eq!(slot::<Get>(dxgi, 0x38)(dxgi, &mut adapter), S_OK);
        let mut description = std::mem::MaybeUninit::<AdapterDescription>::uninit();
        assert_eq!(slot::<Describe>(adapter, 0x40)(adapter, description.as_mut_ptr()), S_OK);
        // SAFETY: written above.
        let description = unsafe { description.assume_init() };
        assert_eq!(description.vendor, AMD);
        assert!(description.dedicated_video_memory > 0);

        let mut factory = std::ptr::null();
        assert_eq!(slot::<Query>(adapter, 0x30)(adapter, &FACTORY_IIDS[2], &mut factory), S_OK);
        let mut again = std::ptr::null();
        assert_eq!(slot::<Indexed>(factory, 0x38)(factory, 0, &mut again), S_OK);
        assert_eq!(again, adapter);

        let mut output = std::ptr::null();
        let outputs = slot::<Indexed>(adapter, 0x38);
        assert_eq!(outputs(adapter, 0, &mut output), S_OK);
        assert!(!output.is_null());
        assert_eq!(outputs(adapter, 1, &mut output), NOT_FOUND);
        assert!(output.is_null(), "an enumeration past the end clears its output");
    }

    /// Both mode lists give the count first, then the mode, with the console's flags
    /// word only in its own list; a short room says so.
    #[test]
    fn outputs_list_one_mode() {
        let output = this_of(&OUTPUT_OBJECT);
        for (offset, words) in [(0x40, 7), (0xa8, 8)] {
            let list = slot::<Modes>(output, offset);
            let mut count = 0;
            assert_eq!(list(output, 0, 0, &mut count, std::ptr::null_mut()), S_OK);
            assert_eq!(count, 1);
            let mut room = [0xFFFF_FFFFu32; 9];
            assert_eq!(list(output, 0, 0, &mut count, room.as_mut_ptr()), S_OK);
            assert_eq!(room[..words], MODE[..words]);
            assert_eq!(room[words], 0xFFFF_FFFF, "nothing past the mode");
            count = 0;
            assert_eq!(list(output, 0, 0, &mut count, room.as_mut_ptr()), MORE_DATA);
        }
    }
}

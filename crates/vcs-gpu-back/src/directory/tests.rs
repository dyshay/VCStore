//! The directory of title memory by address. The CPU tests need no device; the device test
//! runs only with `VCSTORE_TEST_DEVICE` set, one at a time (`--test-threads=1`).

use super::*;

const GIB: u64 = 1 << 30;
/// The run's window: from 1 GiB to the directory's reach.
const RUN: Span = Span::new(GIB, 256 * GIB);

#[test]
fn the_runs_window_takes_a_null_view_and_one_view_per_copy() {
    // Copy 1 (the window buffer) and copies 2..=254 (view buffers), after the null view.
    assert_eq!(Directory::slots(RUN), 255);
    assert!(Directory::slots(RUN) <= vcs_desc::Layout::OWN_DEFAULT);
    assert_eq!(Directory::slots(Span::new(GIB, 5 * GIB)), 4);
    assert_eq!(Directory::slots(Span::new(GIB, 2 * GIB)), 2);
}

#[test]
fn copy_one_comes_first_and_holds_the_windows_first_two_gib() {
    let mut d = Directory::new(RUN);
    assert_eq!(d.entry(GIB), [0, 0], "nothing before the first update");
    let p = d.update([]);
    assert_eq!(p.len(), 1);
    assert_eq!(p[0].copy, 1);
    assert_eq!(p[0].first_page, (GIB / TILE) as u32);
    assert_eq!(p[0].entries.len() as u64, 2 * GIB / TILE);
    assert_eq!(p[0].entries[0], [1, 0]);
    assert_eq!(p[0].entries[3], [1, 3 * TILE as u32]);
    assert_eq!(d.version(), 1);
    assert_eq!(d.entry(GIB + 0x12_3456), [1, 0x12_0000]);
    assert_eq!(d.entry(3 * GIB - 1), [1, (2 * GIB - TILE) as u32]);
    // Past copy 1, before its view buffer: none.
    assert_eq!(d.entry(3 * GIB), [0, 0]);
    // Below the window: none.
    assert_eq!(d.entry(GIB - 1), [0, 0]);
}

#[test]
fn a_view_buffer_gives_its_gib_once_and_only_then() {
    let mut d = Directory::new(RUN);
    d.update([]);
    let v = d.version();
    // View buffers 0 and 1 are inside copy 1: nothing new.
    assert!(d.update([0, 1]).is_empty());
    assert_eq!(d.version(), v);
    // View buffer 5 starts at window offset 5 GiB: title address 6 GiB.
    let p = d.update([0, 1, 5]);
    assert_eq!(p.len(), 1);
    assert_eq!(p[0].copy, 5);
    assert_eq!(p[0].first_page, (6 * GIB / TILE) as u32);
    assert_eq!(p[0].entries.len() as u64, GIB / TILE);
    assert!(p[0].entries.iter().enumerate().all(|(i, e)| *e == [5, i as u32 * TILE as u32]));
    assert_eq!(d.version(), v + 1);
    assert_eq!(d.entry(6 * GIB + 0x3_0010), [5, 0x3_0000]);
    assert_eq!(d.entry(7 * GIB - 1), [5, (GIB - TILE) as u32]);
    // The next GiB is another view buffer's.
    assert_eq!(d.entry(7 * GIB), [0, 0]);
    // Asked again: nothing new, the version stays.
    assert!(d.update([5]).is_empty());
    assert_eq!(d.version(), v + 1);
    assert_eq!(d.copies().iter().copied().collect::<Vec<_>>(), [1, 5]);
}

#[test]
fn a_page_lies_where_the_card_copies_it() {
    // The directory's copy of a window offset is the buffer the card copies it through
    // (`CardShared::target`): the window buffer below 2 GiB, view buffer `off / 1 GiB` past.
    for off in [0, TILE, 2 * GIB - TILE, 2 * GIB, 2 * GIB + 5 * TILE, 17 * GIB + 3 * TILE] {
        let (copy, view, base) = Directory::copy_of(off);
        if off < VIEW_BYTES - VIEW_STEP {
            assert_eq!((copy, view, base), (1, None, 0));
        } else {
            assert_eq!(view, Some(off / VIEW_STEP));
            assert_eq!(u64::from(copy), off / VIEW_STEP);
            assert!(off - base + TILE <= VIEW_BYTES, "a page and the access past it fit its view");
        }
    }
}

#[test]
fn the_directorys_last_entry_is_never_filled() {
    let mut d = Directory::new(RUN);
    let last = Directory::slots(RUN) - 1;
    let p = d.update(0..=u64::from(last) + 3);
    assert_eq!(p.len() as u32, last, "copies 1..=last, none past the window");
    let filled: u64 = p.iter().map(|p| p.entries.len() as u64).sum();
    assert_eq!(filled, RUN.len() / TILE - 1, "every page of the window but the directory's last");
    let end = p.iter().map(|p| p.first_page + p.entries.len() as u32).max().unwrap();
    assert_eq!(end, MEMORY_PAGES - 1);
    assert_eq!(d.entry(256 * GIB - 1), [0, 0]);
    assert_eq!(d.entry(1 << 40), [0, 0], "past the reach");
}

#[test]
fn entries_are_two_dwords_copy_then_byte() {
    // As the shaders read them: dword 0 the copy, dword 1 the page's first byte in it.
    let mut d = Directory::new(Span::new(GIB, 5 * GIB));
    let p = d.update([3]);
    let three = p.iter().find(|p| p.copy == 3).unwrap();
    // SAFETY: plain integers viewed as bytes.
    let bytes = unsafe { std::slice::from_raw_parts(three.entries.as_ptr().cast::<u8>(), 16) };
    assert_eq!(&bytes[..8], &[3, 0, 0, 0, 0, 0, 0, 0]);
    assert_eq!(&bytes[8..], &[3, 0, 0, 0, 0, 0, 1, 0]);
}

/// Pages the title made GPU read-only are closed to stores: their entries carry the
/// read-only bit, rewritten (both ways) as the ranges change; a copy that comes later
/// carries it from the start. Only pages wholly inside a range are closed.
#[test]
fn pages_made_gpu_read_only_are_closed_to_stores() {
    let mut d = Directory::new(RUN);
    d.update([]);
    let v = d.version();
    // Two pages wholly inside, one only partly.
    let ro = [Span::new(GIB + 0x1_0000, GIB + 0x3_0000), Span::new(GIB + 0x5_8000, GIB + 0x6_0000)];
    let p = d.set_read_only(&ro);
    assert_eq!(p.len(), 1, "one run of two pages");
    assert_eq!((p[0].copy, p[0].first_page, p[0].entries.len()), (0, (GIB / TILE) as u32 + 1, 2));
    assert_eq!(p[0].entries[0], [1 | MEMORY_READ_ONLY, 0x1_0000]);
    assert_eq!(d.entry(GIB + 0x2_0000), [1 | MEMORY_READ_ONLY, 0x2_0000]);
    assert_eq!(d.entry(GIB + 0x5_0000), [1, 0x5_0000], "partly read-only: open");
    assert_eq!(d.version(), v + 1);
    // The same ranges again: nothing.
    assert!(d.set_read_only(&ro).is_empty());
    // A copy that comes later carries the bit; reopening rewrites the entry.
    let far = [Span::new(6 * GIB, 6 * GIB + TILE)];
    assert!(!d.set_read_only(&far).is_empty(), "the two pages reopen");
    assert_eq!(d.entry(GIB + 0x1_0000), [1, 0x1_0000]);
    let p = d.update([5]);
    assert_eq!(p[0].entries[0], [5 | MEMORY_READ_ONLY, 0]);
}

/// The pages newly noted are the bits set since the last look, each once.
#[test]
fn newly_noted_pages_are_given_once() {
    let mut seen = vec![0u32; 4];
    assert_eq!(newly_noted(&mut seen, &[0b101, 0, 1 << 31, 0]), [0, 2, 95]);
    assert!(newly_noted(&mut seen, &[0b101, 0, 1 << 31, 0]).is_empty());
    assert_eq!(newly_noted(&mut seen, &[0b111, 0, 1 << 31, 1]), [1, 96]);
}

/// What a translated shader does to read title memory by address (module notes), in the
/// language the system's compiler takes: a dword of each of `words` addresses from `lo`,
/// `hi` into `outb`.
const READ: &str = r#"
#define RS "RootConstants(num32BitConstants=4, b0), SRV(t0), UAV(u0), UAV(u1), DescriptorTable(UAV(u2, numDescriptors=4))"
cbuffer K : register(b0) { uint lo; uint hi; uint words; uint pad; };
ByteAddressBuffer dir : register(t0);
RWByteAddressBuffer outb : register(u0);
RWByteAddressBuffer faults : register(u1);
RWByteAddressBuffer copies[4] : register(u2);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 t : SV_DispatchThreadID) {
    uint i = t.x;
    if (i >= words) return;
    uint a = lo + i * 4;
    uint page = (a >> 16) | ((hi & 0xff) << 16);
    uint2 e = dir.Load2(page * 8);
    if (e.x == 0) faults.Store(((page % 4095) + 1) * 4, page);
    uint v = copies[NonUniformResourceIndex(e.x)].Load(e.y + (a & 0xffff));
    outb.Store(i * 4, v);
}
"#;

/// A dispatch reads title memory through the directory as translated shaders do
/// (`vcs_shader`'s lowering of an access by address): the page's entry, the raw view at
/// `base + copy`, the byte `start + (address & 0xffff)`. One address in copy 1 (the
/// window buffer), one past 2 GiB in a view buffer that the card makes when its tile is
/// first mapped: its entry is sent with that submission's mappings. An address with no
/// copy reads zero and leaves its page in the fault notes. Copy 2's slot, never named,
/// holds a null raw view (the debug layer checks every slot of the kernel's table).
#[test]
fn device_a_dispatch_reads_title_memory_through_the_directory() {
    use crate::card::tests::{Rig, kernel};
    use crate::d3d12::buffer;
    use crate::mem_bridge::MemUse;
    let Some(device) = crate::card::tests::device() else { return };
    // 4 GiB of window: copies 1, 2 and 3; the section shown in copy 1 and in copy 3.
    let window = Span::new(GIB, 5 * GIB);
    let (low, high) = (GIB + 0x40_0000, 4 * GIB + 0x80_0000);
    let rig = Rig::over(device, window, &[low, high]);
    let heap: ID3D12DescriptorHeap =
        // SAFETY: plain heap creation.
        unsafe {
            rig.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 16,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })
        }
        .expect("heap");
    let b = rig.card.attach_directory(&heap, 8..16).expect("directory");
    assert_eq!(b.base, 8);
    let k = kernel(&rig.device, READ);
    let words: Vec<u8> = (0..256u32).flat_map(|i| (i.wrapping_mul(2_654_435_761) ^ 0x5eed).to_le_bytes()).collect();
    rig.title_write(0x100, &words);
    let out = buffer(&rig.device, 3 << 12, D3D12_HEAP_TYPE_DEFAULT).expect("out");
    // SAFETY: a buffer of ours.
    let out_gpu = unsafe { out.GetGPUVirtualAddress() };
    // Reads the 256 dwords at `addr` into the output's `slot`-th KiB.
    let read = |rec: &crate::d3d12::D3d12Rec, addr: u64, slot: u64| {
        // SAFETY: an open list; buffers and a heap of ours.
        unsafe {
            rec.list.SetDescriptorHeaps(&[Some(heap.clone())]);
            rec.list.SetComputeRootSignature(&k.root);
            rec.list.SetPipelineState(&k.pso);
            rec.list.SetComputeRoot32BitConstants(0, 4, [addr as u32, (addr >> 32) as u32, 256, 0].as_ptr().cast(), 0);
            rec.list.SetComputeRootShaderResourceView(1, b.directory);
            rec.list.SetComputeRootUnorderedAccessView(2, out_gpu + slot * 1024);
            rec.list.SetComputeRootUnorderedAccessView(3, b.faults);
            let table = D3D12_GPU_DESCRIPTOR_HANDLE { ptr: heap.GetGPUDescriptorHandleForHeapStart().ptr + 8 * u64::from(rig.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)) };
            rec.list.SetComputeRootDescriptorTable(4, table);
            rec.list.Dispatch(4, 1, 1);
        }
    };
    let used = MemUse {
        reads: vec![Span::new(low + 0x100, low + 0x500), Span::new(high + 0x100, high + 0x500)],
        ..MemUse::default()
    };
    // `high` lies at window offset 3 GiB + 8 MiB: view buffer 3, made with this
    // submission's mappings. `missing` at 2 GiB + 1 MiB: view buffer 2, never made.
    let missing = 3 * GIB + 0x10_0000;
    rig.segment(1, &used, &[], |rec| {
        read(rec, low + 0x100, 0);
        read(rec, high + 0x100, 1);
        read(rec, missing, 2);
    }, || {});
    assert_eq!(rig.card.directory_entry(low), Some([1, 0x40_0000]));
    assert_eq!(rig.card.directory_entry(high), Some([3, 0x80_0000]));
    assert_eq!(rig.card.directory_entry(missing), Some([0, 0]), "view buffer 2 is not made");
    let got = rig.copy_out(&out, 0, 3 << 10);
    assert_eq!(&got[..1024], &words[..], "copy 1");
    assert_eq!(&got[1024..2048], &words[..], "copy 3, sent with the mappings that made it");
    assert!(got[2048..].iter().all(|&b| b == 0), "no copy: zeros");
    let notes = rig.copy_out(&rig.card.directory_faults().expect("notes"), 0, u64::from(MEMORY_FAULTS) * 4);
    let page = (missing / TILE) as u32;
    let at = ((page % 4095 + 1) * 4) as usize;
    assert_eq!(u32::from_le_bytes(notes[at..at + 4].try_into().unwrap()), page, "the page with no copy is noted");
    assert!(rig.errors().is_empty(), "{:#?}", rig.errors());
}

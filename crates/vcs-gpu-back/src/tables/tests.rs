//! The host tables on the card. The device test runs only with `VCSTORE_TEST_DEVICE`
//! set, one at a time (`--test-threads=1`).

use std::sync::Mutex;

use vcs_mem::Span;

use super::*;

/// One take of changes: runs of (first slot, words).
type Changes = Vec<(u32, Vec<u32>)>;

/// Changes handed out once each, as `desc` gives them.
struct Given(Mutex<Vec<Changes>>);

impl StrideSource for Given {
    fn take_strides(&self) -> Changes {
        let mut g = self.0.lock().unwrap();
        if g.is_empty() { Vec::new() } else { g.remove(0) }
    }
}

/// Reads the table's words at `words` slots from `first` into `outb`.
const READ: &str = r#"
#define RS "RootConstants(num32BitConstants=2, b0), SRV(t0), UAV(u0)"
cbuffer K : register(b0) { uint first; uint words; };
ByteAddressBuffer strides : register(t0);
RWByteAddressBuffer outb : register(u0);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 t : SV_DispatchThreadID) {
    if (t.x >= words) return;
    outb.Store(t.x * 4, strides.Load((first + t.x) * 4));
}
"#;

/// The changes `desc` gives reach the card with the next submission's mapping, even one
/// that maps no tile; a second change of the same slots is seen by the submission after.
#[test]
fn device_the_table_of_strides_follows_its_changes() {
    use crate::card::tests::{Rig, device, kernel};
    use crate::d3d12::D3d12Rec;
    use crate::mem_bridge::MemUse;
    let Some(device) = device() else { return };
    let rig = Rig::over(device, Span::new(1 << 30, 2 << 30), &[(1 << 30) + 0x40_0000]);
    let first = 3 * vcs_desc::strides::BLOCK;
    let one: Vec<u32> = (0..vcs_desc::strides::BLOCK).map(|i| if i == 5 { 16 } else { 0 }).collect();
    let two: Vec<u32> = (0..vcs_desc::strides::BLOCK).map(|i| if i == 5 { 4 | vcs_desc::strides::VIEW_INTEGER } else { 1 }).collect();
    let source = Arc::new(Given(Mutex::new(vec![vec![(first, one)], vec![(first, two)]])));
    let at = rig.card.attach_strides(source).expect("strides");
    let k = kernel(&rig.device, READ);
    let out = buffer(&rig.device, 1 << 16, D3D12_HEAP_TYPE_DEFAULT).expect("out");
    // SAFETY: a buffer of ours.
    let out_gpu = unsafe { out.GetGPUVirtualAddress() };
    let read = |rec: &D3d12Rec| {
        // SAFETY: an open list; buffers of ours.
        unsafe {
            rec.list.SetComputeRootSignature(&k.root);
            rec.list.SetPipelineState(&k.pso);
            rec.list.SetComputeRoot32BitConstants(0, 2, [first, 8].as_ptr().cast(), 0);
            rec.list.SetComputeRootShaderResourceView(1, at);
            rec.list.SetComputeRootUnorderedAccessView(2, out_gpu);
            rec.list.Dispatch(1, 1, 1);
        }
    };
    let dwords = |b: Vec<u8>| -> Vec<u32> { b.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect() };
    // No memory used: the mapping has no tile to map, only the table's change.
    rig.segment(1, &MemUse::default(), &[], read, || {});
    assert_eq!(dwords(rig.copy_out(&out, 0, 32)), [0, 0, 0, 0, 0, 16, 0, 0]);
    rig.segment(2, &MemUse::default(), &[], read, || {});
    assert_eq!(dwords(rig.copy_out(&out, 0, 32)), [1, 1, 1, 1, 1, 4 | vcs_desc::strides::VIEW_INTEGER, 1, 1]);
    assert!(rig.errors().is_empty(), "{:#?}", rig.errors());
}

//! A one-time measure of a draw into a presented texture (a present that shows nothing):
//! the card's pipeline statistics for the draw (vertices read, vertex shader runs,
//! primitives the clipper took and passed on, pixel shader runs), and the bytes in the
//! card's copy of title memory that the draw reads: its vertex and index buffers and the
//! buffers its descriptor tables name. Recorded around the draw in its own list, read some
//! compositions later ([`super::compose`]), logged once.

use vcs_gpu_back::d3d12::{D3d12Host, D3d12Rec};
use vcs_gpu_back::{BarrierModel, Host, HostBarrier};
// The D3D12 namespace is used by many names here.
#[allow(clippy::wildcard_imports)]
use windows::Win32::Graphics::Direct3D12::*;

use super::HostObjects;

/// Bytes read back of each buffer at most.
pub const READ_BYTES: u64 = 256;

/// A draw's measure, recorded; read once its list has run.
pub struct DrawProbe {
    pub pipeline: u32,
    _heap: ID3D12QueryHeap,
    stats: ID3D12Resource,
    reads: Vec<(String, ID3D12Resource, u64)>,
    /// The composition at which it is read.
    pub due: u64,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for DrawProbe {}

/// Starts the pipeline statistics query on `rec`, before the draw.
pub fn begin(host: &D3d12Host, rec: &D3d12Rec) -> Option<ID3D12QueryHeap> {
    let desc = D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS, Count: 1, NodeMask: 0 };
    let mut heap: Option<ID3D12QueryHeap> = None;
    // SAFETY: plain object creation; an open list of ours.
    unsafe {
        host.device().CreateQueryHeap(&raw const desc, &raw mut heap).ok()?;
        let heap = heap?;
        rec.list.BeginQuery(&heap, D3D12_QUERY_TYPE_PIPELINE_STATISTICS, 0);
        Some(heap)
    }
}

/// Ends the query after the draw and records the read-backs of its statistics and of
/// `bytes` (label, title address, length) from the card's copy of title memory.
pub fn end<O: HostObjects>(
    host: &D3d12Host,
    rec: &mut D3d12Rec,
    objects: &O,
    heap: ID3D12QueryHeap,
    bytes: &[(String, u64, u64)],
    pipeline: u32,
    due: u64,
) -> Option<DrawProbe> {
    let device = host.device();
    let stats = vcs_gpu_back::d3d12::buffer(device, 256, D3D12_HEAP_TYPE_READBACK).ok()?;
    // SAFETY: an open list of ours; the heap and the buffer are kept in the probe.
    unsafe {
        rec.list.EndQuery(&heap, D3D12_QUERY_TYPE_PIPELINE_STATISTICS, 0);
        rec.list.ResolveQueryData(&heap, D3D12_QUERY_TYPE_PIPELINE_STATISTICS, 0, 1, &stats, 0);
    }
    let mut reads = Vec::new();
    // Title memory on the card is one buffer in one state inside a list: copies out of it
    // between a barrier to the copy and one back (enhanced barriers only).
    if host.model() == BarrierModel::Enhanced {
        use vcs_gpu_back::barrier::{Access, Sync};
        // Whatever a list does with title memory: read it as vertices, indices, constants
        // or a view, write it as a view.
        let any = Access(
            Access::VERTEX_BUFFER.0 | Access::CONSTANT_BUFFER.0 | Access::INDEX_BUFFER.0 | Access::SHADER_RESOURCE.0 | Access::UNORDERED_ACCESS.0,
        );
        let to = HostBarrier::Global {
            sync_before: Sync::ALL,
            sync_after: Sync::COPY,
            access_before: any,
            access_after: Access::COPY_SOURCE,
        };
        let back = HostBarrier::Global {
            sync_before: Sync::COPY,
            sync_after: Sync::ALL,
            access_before: Access::COPY_SOURCE,
            access_after: any,
        };
        host.barriers(rec, &[to]);
        for (label, address, len) in bytes {
            let len = (*len).clamp(4, READ_BYTES);
            let Some((from, at)) = objects.locate(*address, len) else {
                reads.push((format!("{label} at {address:#x}: not on the card"), stats.clone(), 0));
                continue;
            };
            let Ok(out) = vcs_gpu_back::d3d12::buffer(device, len.next_multiple_of(256), D3D12_HEAP_TYPE_READBACK) else { continue };
            // SAFETY: an open list of ours; both ranges lie in their buffers.
            unsafe { rec.list.CopyBufferRegion(&out, 0, &from, at, len) };
            reads.push((format!("{label} at {address:#x}"), out, len));
        }
        host.barriers(rec, &[back]);
    }
    Some(DrawProbe { pipeline, _heap: heap, stats, reads, due })
}

impl DrawProbe {
    /// The draw's pipeline statistics, once its list has run.
    #[must_use]
    pub fn stats(&self) -> Option<D3D12_QUERY_DATA_PIPELINE_STATISTICS> {
        let mut p = std::ptr::null_mut();
        // SAFETY: a read-back buffer of ours whose copy has run.
        unsafe { self.stats.Map(0, None, Some(&raw mut p)) }.ok()?;
        // SAFETY: the mapped buffer holds the resolved statistics.
        let s = unsafe { p.cast::<D3D12_QUERY_DATA_PIPELINE_STATISTICS>().read_unaligned() };
        // SAFETY: mapped above.
        unsafe { self.stats.Unmap(0, None) };
        Some(s)
    }

    /// The bytes read back of the `i`th buffer, once its list has run.
    #[must_use]
    pub fn bytes(&self, i: usize) -> Option<Vec<u8>> {
        let (_, buffer, len) = self.reads.get(i)?;
        let mut p = std::ptr::null_mut();
        // SAFETY: as above.
        unsafe { buffer.Map(0, None, Some(&raw mut p)) }.ok()?;
        // SAFETY: the mapped buffer holds `len` bytes.
        let data = unsafe { std::slice::from_raw_parts(p.cast::<u8>(), *len as usize) }.to_vec();
        // SAFETY: mapped above.
        unsafe { buffer.Unmap(0, None) };
        Some(data)
    }

    /// Logs what was read back.
    pub fn log(&self) {
        let mut p = std::ptr::null_mut();
        // SAFETY: a read-back buffer of ours whose copy has run (compositions later).
        if unsafe { self.stats.Map(0, None, Some(&raw mut p)) }.is_ok() {
            // SAFETY: the mapped buffer holds the resolved statistics.
            let s = unsafe { p.cast::<D3D12_QUERY_DATA_PIPELINE_STATISTICS>().read_unaligned() };
            // SAFETY: mapped above.
            unsafe { self.stats.Unmap(0, None) };
            tracing::info!(
                pipeline = self.pipeline,
                vertices_read = s.IAVertices,
                primitives_read = s.IAPrimitives,
                vertex_shader_runs = s.VSInvocations,
                clipper_in = s.CInvocations,
                clipper_out = s.CPrimitives,
                pixel_shader_runs = s.PSInvocations,
                "a draw into a presented texture, measured on the card"
            );
        }
        for (label, buffer, len) in &self.reads {
            if *len == 0 {
                tracing::info!(pipeline = self.pipeline, "{label}");
                continue;
            }
            let mut p = std::ptr::null_mut();
            // SAFETY: as above.
            if unsafe { buffer.Map(0, None, Some(&raw mut p)) }.is_err() {
                continue;
            }
            // SAFETY: the mapped buffer holds `len` bytes.
            let data = unsafe { std::slice::from_raw_parts(p.cast::<u8>(), *len as usize) };
            let words: Vec<String> = data
                .as_chunks::<4>()
                .0
                .iter()
                .take(24)
                .map(|w| {
                    let v = u32::from_le_bytes(*w);
                    format!("{v:08x}({})", f32::from_bits(v))
                })
                .collect();
            let nonzero = data.iter().filter(|&&b| b != 0).count();
            // SAFETY: mapped above.
            unsafe { buffer.Unmap(0, None) };
            tracing::info!(pipeline = self.pipeline, nonzero_bytes = nonzero, of = len, "{label}: first words (hex, as float) {}", words.join(" "));
        }
    }
}

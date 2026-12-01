//! [`HostCommands`] on Direct3D 12: dispatches, draws (indexed or not), indirect
//! execution, copies, fills and clears, recorded into the segment's list.
//!
//! What the host has made for the title's objects comes through [`HostObjects`]: the
//! pipeline states, root and command signatures (the resource side), where title memory
//! lies on the card (`mem`'s card side), and the host handle of a descriptor table
//! (`desc`). Title resources the graph tracks are `vcs_gpu_back::d3d12::D3d12Host`'s
//! registered resources: their transitions are already recorded before a work runs.
//!
//! Render-target and depth views are made at recording into heaps of this module that
//! the shader never sees: Direct3D 12 reads such views when the command is recorded,
//! so a slot may be used again by the next recording once the call has returned (the
//! heap's lock is held over the call).

use std::sync::Mutex;

use vcs_gpu_back::d3d12::{D3d12Host, D3d12Rec};
use vcs_graph::Access;
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY;
// The D3D12 namespace is used by many names here.
#[allow(clippy::wildcard_imports)]
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_FORMAT_UNKNOWN};
use windows::core::Interface;

use crate::encode::{HostCommands, Skip};
use crate::stream::{Bind, Call, DepthView, PipelineId, RootSigId, RootValue, SignatureId, TargetView};
use crate::work::{State, Work};

/// The host objects made for the title's, and where title memory lies on the card.
pub trait HostObjects: Send + Sync + 'static {
    fn pipeline(&self, id: PipelineId) -> Option<ID3D12PipelineState>;
    fn root_signature(&self, id: RootSigId) -> Option<ID3D12RootSignature>;
    fn command_signature(&self, id: SignatureId) -> Option<ID3D12CommandSignature>;
    /// The card's copy of title bytes `[addr, addr + len)`: a buffer and the offset of
    /// `addr` in it. One range lies within one buffer.
    fn locate(&self, addr: u64, len: u64) -> Option<(ID3D12Resource, u64)>;
    /// The host GPU address of the card's copy of title address `addr`.
    fn gpu_address(&self, addr: u64) -> Option<u64>;
    /// The host handle of the title's descriptor table `handle`, bound at root `slot`.
    fn table(&self, bind: Bind, slot: u32, handle: u64) -> Option<D3D12_GPU_DESCRIPTOR_HANDLE>;
}

/// Render-target views in a heap of this module.
pub const TARGET_VIEWS: u32 = 1024;
/// Depth views likewise.
pub const DEPTH_VIEWS: u32 = 256;
/// Bytes a fill may write (with immediate writes, one per 32-bit word).
pub const FILL_MAX: u64 = 64 * 1024;

struct ViewHeap {
    /// Kept alive: the handles point into it.
    _heap: ID3D12DescriptorHeap,
    start: usize,
    step: usize,
    count: u32,
    next: u32,
}

impl ViewHeap {
    fn new(device: &ID3D12Device, kind: D3D12_DESCRIPTOR_HEAP_TYPE, count: u32) -> Result<Self, Skip> {
        let desc = D3D12_DESCRIPTOR_HEAP_DESC {
            Type: kind,
            NumDescriptors: count,
            ..Default::default()
        };
        // SAFETY: plain object creation; the start and increment are read from it.
        unsafe {
            let heap: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&raw const desc)
                .map_err(|_| Skip::Unsupported("a target view heap"))?;
            let start = heap.GetCPUDescriptorHandleForHeapStart().ptr;
            let step = device.GetDescriptorHandleIncrementSize(kind) as usize;
            Ok(Self {
                _heap: heap,
                start,
                step,
                count,
                next: 0,
            })
        }
    }

    fn take(&mut self) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        let i = self.next;
        self.next = (self.next + 1) % self.count;
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.start + i as usize * self.step,
        }
    }
}

struct Views {
    rtv: ViewHeap,
    dsv: ViewHeap,
}

/// Records works on a [`D3d12Host`].
pub struct D3d12Commands<O> {
    objects: O,
    views: Mutex<Option<Views>>,
}

impl<O: HostObjects> D3d12Commands<O> {
    pub const fn new(objects: O) -> Self {
        Self {
            objects,
            views: Mutex::new(None),
        }
    }

    pub const fn objects(&self) -> &O {
        &self.objects
    }

    fn views<'a>(
        &'a self,
        host: &D3d12Host,
    ) -> Result<std::sync::MutexGuard<'a, Option<Views>>, Skip> {
        let mut v = self.views.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if v.is_none() {
            let d = host.device();
            *v = Some(Views {
                rtv: ViewHeap::new(d, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, TARGET_VIEWS)?,
                dsv: ViewHeap::new(d, D3D12_DESCRIPTOR_HEAP_TYPE_DSV, DEPTH_VIEWS)?,
            });
        }
        Ok(v)
    }

    fn roots(&self, list: &ID3D12GraphicsCommandList, state: &State, bind: Bind) -> Result<(), Skip> {
        let o = &self.objects;
        let root = state
            .root_signature(bind)
            .ok_or(Skip::Missing("root signature"))?;
        let root = o.root_signature(root).ok_or(Skip::Missing("root signature"))?;
        let pipeline = state.pipeline.ok_or(Skip::Missing("pipeline"))?;
        let pipeline = o.pipeline(pipeline).ok_or(Skip::Missing("pipeline"))?;
        let compute = bind == Bind::Compute;
        // SAFETY: an open list of ours; objects the host keeps alive until the list has
        // run (the resource side holds them for the title's lifetime of the object).
        unsafe {
            if compute {
                list.SetComputeRootSignature(&root);
            } else {
                list.SetGraphicsRootSignature(&root);
            }
            list.SetPipelineState(&pipeline);
        }
        for (slot, value) in state.root_args(bind) {
            let slot = *slot;
            let va = |a: u64| o.gpu_address(a).ok_or(Skip::Missing("title memory on the card"));
            // SAFETY: as above; constants are read during the call.
            unsafe {
                match value {
                    RootValue::Constants { offset, values } => {
                        let (n, p) = (values.len() as u32, values.as_ptr().cast());
                        if compute {
                            list.SetComputeRoot32BitConstants(slot, n, p, *offset);
                        } else {
                            list.SetGraphicsRoot32BitConstants(slot, n, p, *offset);
                        }
                    }
                    RootValue::Cbv(a) => {
                        let a = va(*a)?;
                        if compute {
                            list.SetComputeRootConstantBufferView(slot, a);
                        } else {
                            list.SetGraphicsRootConstantBufferView(slot, a);
                        }
                    }
                    RootValue::Srv(a) => {
                        let a = va(*a)?;
                        if compute {
                            list.SetComputeRootShaderResourceView(slot, a);
                        } else {
                            list.SetGraphicsRootShaderResourceView(slot, a);
                        }
                    }
                    RootValue::Uav(a) => {
                        let a = va(*a)?;
                        if compute {
                            list.SetComputeRootUnorderedAccessView(slot, a);
                        } else {
                            list.SetGraphicsRootUnorderedAccessView(slot, a);
                        }
                    }
                    RootValue::Table(h) => {
                        let t = o
                            .table(bind, slot, *h)
                            .ok_or(Skip::Missing("descriptor table"))?;
                        if compute {
                            list.SetComputeRootDescriptorTable(slot, t);
                        } else {
                            list.SetGraphicsRootDescriptorTable(slot, t);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Graphics state, targets included; `then` records the draw while the target heap
    /// is held.
    fn graphics(
        &self,
        host: &D3d12Host,
        list: &ID3D12GraphicsCommandList,
        state: &State,
        indexed: bool,
        then: impl FnOnce(),
    ) -> Result<(), Skip> {
        self.roots(list, state, Bind::Graphics)?;
        let o = &self.objects;
        let va = |a: u64| o.gpu_address(a).ok_or(Skip::Missing("title memory on the card"));
        let ib = match (indexed, state.index) {
            (false, _) => None,
            (true, None) => return Err(Skip::Missing("index buffer")),
            (true, Some(ib)) => Some(D3D12_INDEX_BUFFER_VIEW {
                BufferLocation: va(ib.addr)?,
                SizeInBytes: ib.bytes,
                Format: DXGI_FORMAT(ib.format as i32),
            }),
        };
        let mut vbs = Vec::new();
        for (slot, v) in &state.vertex {
            vbs.push((
                *slot,
                D3D12_VERTEX_BUFFER_VIEW {
                    BufferLocation: va(v.addr)?,
                    SizeInBytes: v.bytes,
                    StrideInBytes: v.stride,
                },
            ));
        }
        let viewports: Vec<D3D12_VIEWPORT> = state
            .viewports
            .iter()
            .map(|v| D3D12_VIEWPORT {
                TopLeftX: v.x,
                TopLeftY: v.y,
                Width: v.width,
                Height: v.height,
                MinDepth: v.min_depth,
                MaxDepth: v.max_depth,
            })
            .collect();
        let scissors: Vec<RECT> = state
            .scissors
            .iter()
            .map(|s| RECT {
                left: s.left,
                top: s.top,
                right: s.right,
                bottom: s.bottom,
            })
            .collect();
        let mut guard = self.views(host)?;
        let views = guard.as_mut().expect("made above");
        let mut colors = Vec::with_capacity(state.colors.len());
        for c in &state.colors {
            colors.push(target_view(host, &mut views.rtv, c)?);
        }
        let depth = match state.depth {
            Some(d) => Some(depth_view(host, &mut views.dsv, &d)?),
            None => None,
        };
        // SAFETY: an open list of ours; the views were written just now and are read by
        // this call, under the heap's lock; arrays outlive the calls.
        unsafe {
            list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(state.topology as i32));
            if let Some(ib) = &ib {
                list.IASetIndexBuffer(Some(std::ptr::from_ref(ib)));
            }
            for (slot, v) in &vbs {
                list.IASetVertexBuffers(*slot, Some(std::slice::from_ref(v)));
            }
            if !viewports.is_empty() {
                list.RSSetViewports(&viewports);
            }
            if !scissors.is_empty() {
                list.RSSetScissorRects(&scissors);
            }
            list.OMSetStencilRef(state.stencil_ref);
            list.OMSetBlendFactor(Some(&state.blend));
            list.OMSetRenderTargets(
                colors.len() as u32,
                (!colors.is_empty()).then_some(colors.as_ptr()),
                false,
                depth.as_ref().map(std::ptr::from_ref),
            );
        }
        then();
        drop(guard);
        Ok(())
    }
}

fn unknown(what: &'static str) -> impl Fn(windows::core::Error) -> Skip {
    move |_| Skip::Unsupported(what)
}

/// The array slice and mip of sub-resource `sub` of a texture of `mips` mips.
const fn mip_slice(sub: u32, mips: u32) -> (u32, u32) {
    let mips = if mips == 0 { 1 } else { mips };
    (sub % mips, sub / mips)
}

fn target_view(host: &D3d12Host, heap: &mut ViewHeap, view: &TargetView) -> Result<D3D12_CPU_DESCRIPTOR_HANDLE, Skip> {
    let res = host
        .resource(view.sub.resource)
        .ok_or(Skip::Missing("render target"))?;
    // SAFETY: a live resource of the host's.
    let d = unsafe { res.GetDesc() };
    if d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D {
        return Err(Skip::Unsupported("a render target that is not a 2-D texture"));
    }
    let (mip, slice) = mip_slice(view.sub.index, u32::from(d.MipLevels));
    let format = if view.format == 0 { d.Format } else { DXGI_FORMAT(view.format as i32) };
    let desc = if d.SampleDesc.Count > 1 {
        D3D12_RENDER_TARGET_VIEW_DESC {
            Format: format,
            ViewDimension: D3D12_RTV_DIMENSION_TEXTURE2DMSARRAY,
            Anonymous: D3D12_RENDER_TARGET_VIEW_DESC_0 {
                Texture2DMSArray: D3D12_TEX2DMS_ARRAY_RTV {
                    FirstArraySlice: slice,
                    ArraySize: 1,
                },
            },
        }
    } else {
        D3D12_RENDER_TARGET_VIEW_DESC {
            Format: format,
            ViewDimension: D3D12_RTV_DIMENSION_TEXTURE2DARRAY,
            Anonymous: D3D12_RENDER_TARGET_VIEW_DESC_0 {
                Texture2DArray: D3D12_TEX2D_ARRAY_RTV {
                    MipSlice: mip,
                    FirstArraySlice: slice,
                    ArraySize: 1,
                    PlaneSlice: 0,
                },
            },
        }
    };
    let at = heap.take();
    // SAFETY: a slot of our heap, written under its lock.
    unsafe { host.device().CreateRenderTargetView(&res, Some(&raw const desc), at) };
    Ok(at)
}

fn depth_view(host: &D3d12Host, heap: &mut ViewHeap, view: &DepthView) -> Result<D3D12_CPU_DESCRIPTOR_HANDLE, Skip> {
    let res = host
        .resource(view.view.sub.resource)
        .ok_or(Skip::Missing("depth target"))?;
    // SAFETY: a live resource of the host's.
    let d = unsafe { res.GetDesc() };
    if d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || d.SampleDesc.Count > 1 {
        return Err(Skip::Unsupported("a depth target that is not a single-sampled 2-D texture"));
    }
    let (mip, slice) = mip_slice(view.view.sub.index, u32::from(d.MipLevels));
    let format = if view.view.format == 0 || view.view.format == DXGI_FORMAT_UNKNOWN.0 as u32 {
        d.Format
    } else {
        DXGI_FORMAT(view.view.format as i32)
    };
    let desc = D3D12_DEPTH_STENCIL_VIEW_DESC {
        Format: format,
        ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2DARRAY,
        Flags: if view.read_only {
            D3D12_DSV_FLAG_READ_ONLY_DEPTH
        } else {
            D3D12_DSV_FLAG_NONE
        },
        Anonymous: D3D12_DEPTH_STENCIL_VIEW_DESC_0 {
            Texture2DArray: D3D12_TEX2D_ARRAY_DSV {
                MipSlice: mip,
                FirstArraySlice: slice,
                ArraySize: 1,
            },
        },
    };
    let at = heap.take();
    // SAFETY: a slot of our heap, written under its lock.
    unsafe { host.device().CreateDepthStencilView(&res, Some(&raw const desc), at) };
    Ok(at)
}

impl<O: HostObjects> HostCommands<D3d12Host> for D3d12Commands<O> {
    #[allow(clippy::too_many_lines)]
    fn record(&self, host: &D3d12Host, rec: &mut D3d12Rec, work: &Work, _: &[Access]) -> Result<(), Skip> {
        let list = &rec.list;
        let o = &self.objects;
        let state = &work.state;
        match work.op {
            Call::Dispatch { x, y, z } | Call::DispatchX { x, y, z, .. } => {
                if [x, y, z].iter().any(|&n| n > D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION) {
                    return Err(Skip::Unsupported("more groups in one dimension than the host runs"));
                }
                self.roots(list, state, Bind::Compute)?;
                // SAFETY: an open list with its compute state set just now.
                unsafe { list.Dispatch(x, y, z) };
            }
            Call::Draw {
                vertices,
                instances,
                first_vertex,
                first_instance,
            } => {
                // SAFETY: as above, with the graphics state set by `graphics`.
                self.graphics(host, list, state, false, || unsafe {
                    list.DrawInstanced(vertices, instances, first_vertex, first_instance);
                })?;
            }
            Call::DrawIndexed {
                indices,
                instances,
                first_index,
                base_vertex,
                first_instance,
            } => {
                // SAFETY: as above.
                self.graphics(host, list, state, true, || unsafe {
                    list.DrawIndexedInstanced(indices, instances, first_index, base_vertex, first_instance);
                })?;
            }
            Call::ExecuteIndirect {
                signature,
                max,
                args,
                count,
            } => {
                let sig = o
                    .command_signature(signature)
                    .ok_or(Skip::Missing("command signature"))?;
                let (a, a_off) = o.locate(args, 4).ok_or(Skip::Missing("indirect arguments on the card"))?;
                let c = match count {
                    Some(c) => Some(o.locate(c, 4).ok_or(Skip::Missing("indirect count on the card"))?),
                    None => None,
                };
                // SAFETY: an open list; objects alive until it has run.
                let run = || unsafe {
                    list.ExecuteIndirect(
                        &sig,
                        crate::indirect::command_count(max, None),
                        &a,
                        a_off,
                        c.as_ref().map(|(r, _)| r),
                        c.as_ref().map_or(0, |(_, off)| *off),
                    );
                };
                match work.bind {
                    Some(Bind::Compute) => {
                        self.roots(list, state, Bind::Compute)?;
                        run();
                    }
                    Some(Bind::Graphics) => {
                        let indexed = state.index.is_some();
                        self.graphics(host, list, state, indexed, run)?;
                    }
                    None => return Err(Skip::Unsupported("an indirect signature with no draw or dispatch")),
                }
            }
            Call::CopyBuffer {
                dst,
                dst_offset,
                src,
                src_offset,
                bytes,
            } => {
                let d = host.resource(dst).ok_or(Skip::Missing("copy destination"))?;
                let s = host.resource(src).ok_or(Skip::Missing("copy source"))?;
                // SAFETY: an open list; resources the host keeps.
                unsafe { list.CopyBufferRegion(&d, dst_offset, &s, src_offset, bytes) };
            }
            Call::CopyResource { dst, src } => {
                let d = host.resource(dst).ok_or(Skip::Missing("copy destination"))?;
                let s = host.resource(src).ok_or(Skip::Missing("copy source"))?;
                // SAFETY: as above.
                unsafe { list.CopyResource(&d, &s) };
            }
            Call::CopyMemory { dst, src, bytes } => {
                if bytes == 0 {
                    return Ok(());
                }
                let (d, d_off) = o.locate(dst, bytes).ok_or(Skip::Missing("title memory on the card"))?;
                let (s, s_off) = o.locate(src, bytes).ok_or(Skip::Missing("title memory on the card"))?;
                // SAFETY: as above.
                unsafe { list.CopyBufferRegion(&d, d_off, &s, s_off, bytes) };
            }
            Call::FillMemory { dst, bytes, value } => {
                if bytes > FILL_MAX {
                    return Err(Skip::Unsupported("a fill larger than immediate writes cover"));
                }
                if !bytes.is_multiple_of(4) || !dst.is_multiple_of(4) {
                    return Err(Skip::Unsupported("a fill not made of whole 32-bit words"));
                }
                let base = o.gpu_address(dst).ok_or(Skip::Missing("title memory on the card"))?;
                let params: Vec<D3D12_WRITEBUFFERIMMEDIATE_PARAMETER> = (0..bytes / 4)
                    .map(|i| D3D12_WRITEBUFFERIMMEDIATE_PARAMETER {
                        Dest: base + 4 * i,
                        Value: value,
                    })
                    .collect();
                let l2: ID3D12GraphicsCommandList2 = list.cast().map_err(unknown("immediate writes"))?;
                // SAFETY: an open list; `params` outlives the call.
                unsafe { l2.WriteBufferImmediate(params.len() as u32, params.as_ptr(), None) };
            }
            Call::ClearTarget { view, color } => {
                let mut guard = self.views(host)?;
                let views = guard.as_mut().expect("made above");
                let at = target_view(host, &mut views.rtv, &view)?;
                // SAFETY: an open list; the view was written just now, under the lock.
                unsafe { list.ClearRenderTargetView(at, &color, None) };
            }
            Call::ClearDepth {
                view,
                flags,
                depth,
                stencil,
            } => {
                let mut guard = self.views(host)?;
                let views = guard.as_mut().expect("made above");
                let at = depth_view(
                    host,
                    &mut views.dsv,
                    &DepthView {
                        view,
                        read_only: false,
                    },
                )?;
                let mut f = D3D12_CLEAR_FLAGS(0);
                if flags & crate::stream::CLEAR_DEPTH != 0 {
                    f |= D3D12_CLEAR_FLAG_DEPTH;
                }
                if flags & crate::stream::CLEAR_STENCIL != 0 {
                    f |= D3D12_CLEAR_FLAG_STENCIL;
                }
                // SAFETY: as above.
                unsafe { list.ClearDepthStencilView(at, f, depth, stencil, None) };
            }
            _ => return Err(Skip::Unsupported("not a work")),
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;

//! The host heaps on D3D12: the shader-visible view heap, the staging heap, the probe
//! of the card's view limit.
//!
//! Making a view from a console description is the resource side's ([`D3d12Maker`]):
//! it knows which host resource an address names and its host format.

use windows::Win32::Graphics::Direct3D12::{
    D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_DESCRIPTOR_HEAP_DESC, D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
    D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    D3D12_FEATURE_D3D12_OPTIONS, D3D12_FEATURE_D3D12_OPTIONS19, D3D12_FEATURE_DATA_D3D12_OPTIONS,
    D3D12_FEATURE_DATA_D3D12_OPTIONS19, D3D12_GPU_DESCRIPTOR_HANDLE, D3D12_RESOURCE_BINDING_TIER_3,
    D3D12_SHADER_RESOURCE_VIEW_DESC, D3D12_SHADER_RESOURCE_VIEW_DESC_0,
    D3D12_SRV_DIMENSION_TEXTURE2D, D3D12_TEX2D_SRV, ID3D12DescriptorHeap, ID3D12Device,
    ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM;

use crate::ViewLimit;
use crate::decode::View;
use crate::host::{Host, HostSlot, MakeError, Staged, Usage};

/// The view limit of resource binding tiers 1 and 2, and NVIDIA's.
pub const PORTABLE_VIEWS: u32 = 1_000_000;

/// The heap taken on a card that allows more than [`PORTABLE_VIEWS`]: the title's heap
/// (a little over 1,000,000 views) and a ring fit with room to spare.
pub const UNCAPPED_VIEWS: u32 = 1 << 21;

/// The identity component mapping of a shader resource view.
const IDENTITY_MAPPING: u32 = 0x1688;

/// The card's limit on shader-visible view heaps: `MaxViewDescriptorHeapSize` where
/// the runtime reports it, [`PORTABLE_VIEWS`] below binding tier 3, else unknown.
#[must_use]
pub fn max_shader_visible_views(device: &ID3D12Device) -> Option<u32> {
    let mut o19 = D3D12_FEATURE_DATA_D3D12_OPTIONS19::default();
    // SAFETY: writes `o19`, of the size given; an older runtime returns an error.
    let has19 = unsafe {
        device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS19,
            (&raw mut o19).cast(),
            size_of_val(&o19) as u32,
        )
    }
    .is_ok();
    if has19 && o19.MaxViewDescriptorHeapSize > 0 {
        return Some(o19.MaxViewDescriptorHeapSize);
    }
    let mut o0 = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
    // SAFETY: writes `o0`, of the size given.
    let has0 = unsafe {
        device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS,
            (&raw mut o0).cast(),
            size_of_val(&o0) as u32,
        )
    }
    .is_ok();
    (has0 && o0.ResourceBindingTier.0 < D3D12_RESOURCE_BINDING_TIER_3.0).then_some(PORTABLE_VIEWS)
}

fn view_heap(
    device: &ID3D12Device,
    count: u32,
    visible: bool,
) -> windows::core::Result<ID3D12DescriptorHeap> {
    // SAFETY: plain heap creation.
    unsafe {
        device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: count,
            Flags: if visible {
                D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE
            } else {
                D3D12_DESCRIPTOR_HEAP_FLAG_NONE
            },
            NodeMask: 0,
        })
    }
}

/// Probes the view heap the card takes: [`UNCAPPED_VIEWS`] if the card allows it and a
/// heap that size can be made, else [`PORTABLE_VIEWS`]. Probe once, at start, before
/// any translation (the limit is part of the translation key; [`crate::ProbedLimit`]).
#[must_use]
pub fn probe_view_limit(device: &ID3D12Device) -> ViewLimit {
    let max = max_shader_visible_views(device);
    let fits =
        |count: u32| max.is_none_or(|m| count <= m) && view_heap(device, count, true).is_ok();
    ViewLimit {
        views: if fits(UNCAPPED_VIEWS) {
            UNCAPPED_VIEWS
        } else {
            PORTABLE_VIEWS
        },
    }
}

/// The resource side's half of [`Host`] on D3D12.
pub trait D3d12Maker {
    /// See [`Host::generation`].
    fn generation(&self, _view: &View) -> u32 {
        0
    }
    /// Makes the host view of `view` used as `usage` at `at`, a slot of the staging
    /// heap.
    fn make(
        &mut self,
        device: &ID3D12Device,
        view: &View,
        usage: Usage,
        at: D3D12_CPU_DESCRIPTOR_HANDLE,
    ) -> Result<(), MakeError>;
}

/// [`Host`] on a D3D12 device.
pub struct D3d12Host<M> {
    device: ID3D12Device,
    visible: ID3D12DescriptorHeap,
    _staging_heap: ID3D12DescriptorHeap,
    step: usize,
    visible_cpu: usize,
    visible_gpu: u64,
    staging_cpu: usize,
    views: u32,
    staging: u32,
    maker: M,
}

impl<M> D3d12Host<M> {
    /// A shader-visible heap of `views` views and a staging heap of `staging`.
    pub fn new(
        device: &ID3D12Device,
        views: u32,
        staging: u32,
        maker: M,
    ) -> windows::core::Result<Self> {
        let visible = view_heap(device, views, true)?;
        let staging_heap = view_heap(device, staging.max(1), false)?;
        // SAFETY: queries of heaps and a device of ours.
        let (step, visible_cpu, visible_gpu, staging_cpu) = unsafe {
            (
                device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
                    as usize,
                visible.GetCPUDescriptorHandleForHeapStart().ptr,
                visible.GetGPUDescriptorHandleForHeapStart().ptr,
                staging_heap.GetCPUDescriptorHandleForHeapStart().ptr,
            )
        };
        Ok(Self {
            device: device.clone(),
            visible,
            _staging_heap: staging_heap,
            step,
            visible_cpu,
            visible_gpu,
            staging_cpu,
            views,
            staging,
            maker,
        })
    }

    /// The shader-visible heap, to bind.
    #[must_use]
    pub fn heap(&self) -> &ID3D12DescriptorHeap {
        &self.visible
    }

    /// The GPU handle of a visible slot, for a root descriptor table.
    #[must_use]
    pub fn gpu(&self, slot: HostSlot) -> D3D12_GPU_DESCRIPTOR_HANDLE {
        D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: self.visible_gpu + u64::from(slot) * self.step as u64,
        }
    }

    fn cpu(&self, slot: HostSlot) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        assert!(
            slot < self.views,
            "visible slot {slot} past the heap's {}",
            self.views
        );
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.visible_cpu + slot as usize * self.step,
        }
    }

    fn staged(&self, s: Staged) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        assert!(
            s.0 < self.staging,
            "staging slot {} past the heap's {}",
            s.0,
            self.staging
        );
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.staging_cpu + s.0 as usize * self.step,
        }
    }
}

impl<M: D3d12Maker> Host for D3d12Host<M> {
    fn views(&self) -> u32 {
        self.views
    }

    fn staging(&self) -> u32 {
        self.staging
    }

    fn null(&mut self, slot: HostSlot) {
        let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: IDENTITY_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV {
                    MipLevels: 1,
                    ..Default::default()
                },
            },
        };
        let at = self.cpu(slot);
        // SAFETY: a null view into a slot of our heap.
        unsafe {
            self.device.CreateShaderResourceView(
                None::<&ID3D12Resource>,
                Some(&raw const desc),
                at,
            );
        }
    }

    fn copy(&mut self, slot: HostSlot, from: Staged) {
        let (dst, src) = (self.cpu(slot), self.staged(from));
        // SAFETY: one slot of each of our heaps, of the same type.
        unsafe {
            self.device
                .CopyDescriptorsSimple(1, dst, src, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        }
    }

    fn generation(&self, view: &View) -> u32 {
        self.maker.generation(view)
    }

    fn make(&mut self, view: &View, usage: Usage, into: Staged) -> Result<(), MakeError> {
        let at = self.staged(into);
        self.maker.make(&self.device, view, usage, at)
    }
}

#[cfg(test)]
mod tests {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_BUFFER_SRV, D3D12_BUFFER_SRV_FLAG_RAW, D3D12_SRV_DIMENSION_BUFFER, D3D12CreateDevice,
    };
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_TYPELESS;

    use super::*;
    use crate::decode::{BufferView, Sel};
    use crate::heap::{Bound, DescHeap, Layout, TitleHeap};
    use crate::interp::FakeTitle;
    use crate::ring::Fence;

    /// A device, only with `VCSTORE_TEST_DEVICE` set (agents never run these).
    fn device() -> Option<ID3D12Device> {
        std::env::var_os("VCSTORE_TEST_DEVICE")?;
        let mut device: Option<ID3D12Device> = None;
        // SAFETY: plain device creation on the default adapter.
        unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &raw mut device) }.ok()?;
        device
    }

    /// Makes every buffer a null raw view (no resource behind it): enough to drive the
    /// heaps without the resource side.
    struct NullBuffers;

    impl D3d12Maker for NullBuffers {
        fn make(
            &mut self,
            device: &ID3D12Device,
            view: &View,
            _usage: Usage,
            at: D3D12_CPU_DESCRIPTOR_HANDLE,
        ) -> Result<(), MakeError> {
            let View::Buffer(b) = view else {
                return Err(MakeError("images need the resource side"));
            };
            let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                Shader4ComponentMapping: IDENTITY_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_SRV {
                        FirstElement: 0,
                        NumElements: (b.bytes() / 4) as u32,
                        StructureByteStride: 0,
                        Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                    },
                },
            };
            // SAFETY: a null view into a slot of the staging heap.
            unsafe {
                device.CreateShaderResourceView(None::<&ID3D12Resource>, Some(&raw const desc), at);
            }
            Ok(())
        }
    }

    #[test]
    fn probes_the_limit_and_drives_the_heaps_on_a_device() {
        let Some(device) = device() else { return };
        let limit = probe_view_limit(&device);
        assert!(
            limit.views == PORTABLE_VIEWS || limit.views == UNCAPPED_VIEWS,
            "{limit:?}"
        );
        let mut host = D3d12Host::new(&device, limit.views, 4096, NullBuffers).expect("heaps");
        let layout = Layout::new(limit.views, Layout::DIRECT_DEFAULT).expect("layout");
        let mut heap = DescHeap::new(layout, &mut host);
        let base = 0x100_0000;
        let mut title = FakeTitle::new();
        title.map(base..base + 4096 * 32);
        for k in 0..64u64 {
            let w = BufferView {
                address: 0x1000 * (k + 1),
                stride: 0,
                records: 256,
                swizzle: Sel::XYZW,
                format: 0,
                index_stride: 0,
                add_tid: false,
                swizzle_enable: 0,
                oob_select: 3,
            }
            .encode();
            title.write_words(base + k * 32, &w);
        }
        let id = heap.register(TitleHeap { base, slots: 4096 });
        heap.set_direct(Some(id));
        let report = heap.check_at_submission(&mut title, &mut host);
        assert_eq!(report.read, 4096);
        assert_eq!(heap.counters().direct_views, 64);
        let bound = heap
            .table(id, base, &[Usage::SrvRaw; 64], Fence(1), &mut host)
            .expect("table");
        assert!(matches!(bound, Bound::Ring(s) if s >= Layout::DIRECT_DEFAULT));
        let _ = host.gpu(bound.first());
    }
}

//! Direct3D 12 side of the probe: the device, one compute pipeline that
//! reads a constant buffer slice per dispatch, timestamps, and helpers to
//! make buffers.

use std::time::Instant;

use windows::Win32::Foundation::CloseHandle;
use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::{D3D_FEATURE_LEVEL_11_0, ID3DBlob};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC, D3D12_COMPUTE_PIPELINE_STATE_DESC,
    D3D12_CPU_PAGE_PROPERTY_UNKNOWN, D3D12_FEATURE_D3D12_OPTIONS16, D3D12_FEATURE_DATA_D3D12_OPTIONS16,
    D3D12_FENCE_FLAG_NONE, D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE,
    D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_READBACK, D3D12_MEMORY_POOL_UNKNOWN, D3D12_QUERY_HEAP_DESC,
    D3D12_QUERY_HEAP_TYPE_TIMESTAMP, D3D12_QUERY_TYPE_TIMESTAMP, D3D12_RANGE, D3D12_RESOURCE_BARRIER,
    D3D12_RESOURCE_BARRIER_0, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_BARRIER_FLAG_NONE,
    D3D12_RESOURCE_BARRIER_TYPE_TRANSITION, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER,
    D3D12_RESOURCE_FLAGS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST,
    D3D12_RESOURCE_STATES, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_TRANSITION_BARRIER,
    D3D12_ROOT_CONSTANTS, D3D12_ROOT_DESCRIPTOR, D3D12_ROOT_PARAMETER, D3D12_ROOT_PARAMETER_0,
    D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS, D3D12_ROOT_PARAMETER_TYPE_CBV,
    D3D12_ROOT_PARAMETER_TYPE_UAV, D3D12_ROOT_SIGNATURE_DESC, D3D12_ROOT_SIGNATURE_FLAG_NONE,
    D3D12_SHADER_BYTECODE, D3D12_SHADER_VISIBILITY_ALL, D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
    D3D12CreateDevice, D3D12SerializeRootSignature, D3D_ROOT_SIGNATURE_VERSION_1, ID3D12CommandAllocator,
    ID3D12CommandQueue, ID3D12Device, ID3D12Fence, ID3D12GraphicsCommandList, ID3D12PipelineState,
    ID3D12QueryHeap, ID3D12Resource, ID3D12RootSignature,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_UNKNOWN;
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory2, DXGI_ADAPTER_DESC1, DXGI_CREATE_FACTORY_FLAGS, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
    IDXGIAdapter1, IDXGIFactory6,
};
use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
use windows::core::{Interface, s};

/// Slots in the output buffer, each 64 `uint` (one per thread).
pub const OUT_SLOTS: u32 = 1024;

/// One thread group of 64 reads `count` `float4` of the slice bound at b0
/// (strided over the threads) and stores one sum per thread, so every read
/// is kept. Root parameters: 0 = constants (b1), 1 = CBV (b0), 2 = UAV (u0).
const SHADER: &str = r"
cbuffer Params : register(b1) { uint count; uint outBase; uint2 pad; };
cbuffer Slice : register(b0) { float4 data[256]; };
RWByteAddressBuffer Out : register(u0);
[numthreads(64, 1, 1)]
void main(uint tid : SV_GroupIndex) {
    float4 acc = 0;
    for (uint i = tid; i < count; i += 64) { acc += data[i]; }
    Out.Store((outBase + tid) * 4, asuint(acc.x + acc.y + acc.z + acc.w));
}
";

/// The device and everything the frames share.
pub struct Gpu {
    pub adapter_name: String,
    pub device: ID3D12Device,
    pub queue: ID3D12CommandQueue,
    pub allocator: ID3D12CommandAllocator,
    pub list: ID3D12GraphicsCommandList,
    pub root: ID3D12RootSignature,
    pub pipeline: ID3D12PipelineState,
    pub out: ID3D12Resource,
    pub queries: ID3D12QueryHeap,
    pub query_count: u32,
    pub readback: ID3D12Resource,
    pub timestamp_hz: u64,
    fence: ID3D12Fence,
    fence_value: u64,
    event: windows::Win32::Foundation::HANDLE,
    pub compile_ms: f64,
    pub compiler: &'static str,
}

/// `D3D12_HEAP_PROPERTIES` of `kind`.
#[must_use]
pub fn heap_props(kind: D3D12_HEAP_TYPE) -> D3D12_HEAP_PROPERTIES {
    D3D12_HEAP_PROPERTIES {
        Type: kind,
        CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_UNKNOWN,
        MemoryPoolPreference: D3D12_MEMORY_POOL_UNKNOWN,
        CreationNodeMask: 0,
        VisibleNodeMask: 0,
    }
}

/// A buffer description of `size` bytes.
#[must_use]
pub fn buffer_desc(size: u64, flags: D3D12_RESOURCE_FLAGS) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Alignment: 0,
        Width: size,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
    }
}

/// A transition barrier of all of `resource`.
#[must_use]
pub fn transition(resource: &ID3D12Resource, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                // SAFETY: a non-owning copy of the pointer; the barrier does not
                // outlive `resource` and is never dropped as an owner.
                pResource: unsafe { std::mem::transmute_copy(resource) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}

fn blob_bytes(b: &ID3DBlob) -> &[u8] {
    // SAFETY: the blob's own buffer and size, borrowed for the blob's lifetime.
    unsafe { std::slice::from_raw_parts(b.GetBufferPointer().cast::<u8>(), b.GetBufferSize()) }
}

/// Compiles [`SHADER`] with the system's compiler (`d3dcompiler_47`, always
/// present on Windows) as `cs_5_1`: no DXC or precompiled code is needed.
fn compile() -> Result<Vec<u8>, String> {
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: the source and names live through the call; out pointers ours.
    let r = unsafe {
        D3DCompile(
            SHADER.as_ptr().cast(),
            SHADER.len(),
            s!("probe-inplace.hlsl"),
            None,
            None,
            s!("main"),
            s!("cs_5_1"),
            0,
            0,
            &raw mut code,
            Some(&raw mut errors),
        )
    };
    let messages = errors.as_ref().map(|b| String::from_utf8_lossy(blob_bytes(b)).into_owned()).unwrap_or_default();
    match (r, code) {
        (Ok(()), Some(c)) => Ok(blob_bytes(&c).to_vec()),
        (r, _) => Err(format!("D3DCompile: {r:?} {messages}")),
    }
}

fn adapter(warp: bool) -> windows::core::Result<IDXGIAdapter1> {
    // SAFETY: plain factory creation and enumeration.
    unsafe {
        let factory: IDXGIFactory6 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0))?;
        if warp {
            factory.EnumWarpAdapter()
        } else {
            factory.EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE)
        }
    }
}

impl Gpu {
    /// The device on the high-performance adapter (or WARP), and a pipeline
    /// and timestamps for up to `frames` frames of three timestamps each.
    pub fn new(warp: bool, frames: u32) -> Result<Self, Box<dyn std::error::Error>> {
        let adapter = adapter(warp)?;
        // SAFETY: the adapter's description, filled by DXGI.
        let desc: DXGI_ADAPTER_DESC1 = unsafe { adapter.GetDesc1()? };
        let end = desc.Description.iter().position(|&c| c == 0).unwrap_or(desc.Description.len());
        let adapter_name = String::from_utf16_lossy(&desc.Description[..end]);
        let start = Instant::now();
        let code = compile()?;
        let compile_ms = start.elapsed().as_secs_f64() * 1e3;
        // SAFETY: Direct3D 12 calls with descriptions and out pointers of ours,
        // all living through each call.
        unsafe {
            let mut device: Option<ID3D12Device> = None;
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &raw mut device)?;
            let device = device.ok_or("D3D12CreateDevice gave no device")?;
            let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            })?;
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            let list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)?;
            list.Close()?;

            let params = [
                D3D12_ROOT_PARAMETER {
                    ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                    Anonymous: D3D12_ROOT_PARAMETER_0 {
                        Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: 1, RegisterSpace: 0, Num32BitValues: 4 },
                    },
                    ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
                },
                D3D12_ROOT_PARAMETER {
                    ParameterType: D3D12_ROOT_PARAMETER_TYPE_CBV,
                    Anonymous: D3D12_ROOT_PARAMETER_0 {
                        Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: 0, RegisterSpace: 0 },
                    },
                    ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
                },
                D3D12_ROOT_PARAMETER {
                    ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
                    Anonymous: D3D12_ROOT_PARAMETER_0 {
                        Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: 0, RegisterSpace: 0 },
                    },
                    ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
                },
            ];
            let rs_desc = D3D12_ROOT_SIGNATURE_DESC {
                NumParameters: params.len() as u32,
                pParameters: params.as_ptr(),
                NumStaticSamplers: 0,
                pStaticSamplers: std::ptr::null(),
                Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
            };
            let mut blob: Option<ID3DBlob> = None;
            let mut err: Option<ID3DBlob> = None;
            if let Err(e) = D3D12SerializeRootSignature(&raw const rs_desc, D3D_ROOT_SIGNATURE_VERSION_1, &raw mut blob, Some(&raw mut err)) {
                let m = err.as_ref().map(|b| String::from_utf8_lossy(blob_bytes(b)).into_owned()).unwrap_or_default();
                return Err(format!("root signature: {e} {m}").into());
            }
            let blob = blob.ok_or("no root signature blob")?;
            let root: ID3D12RootSignature = device.CreateRootSignature(0, blob_bytes(&blob))?;
            let pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                ..Default::default()
            };
            let pipeline: ID3D12PipelineState = device.CreateComputePipelineState(&raw const pso_desc)?;

            let out_size = u64::from(OUT_SLOTS) * 64 * 4;
            let mut out: Option<ID3D12Resource> = None;
            device.CreateCommittedResource(
                &heap_props(D3D12_HEAP_TYPE_DEFAULT),
                D3D12_HEAP_FLAG_NONE,
                &buffer_desc(out_size, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                None,
                &raw mut out,
            )?;
            let out = out.ok_or("no output buffer")?;

            let query_count = frames * 3;
            let mut queries: Option<ID3D12QueryHeap> = None;
            device.CreateQueryHeap(
                &D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: query_count, NodeMask: 0 },
                &raw mut queries,
            )?;
            let queries = queries.ok_or("no query heap")?;
            let mut readback: Option<ID3D12Resource> = None;
            device.CreateCommittedResource(
                &heap_props(D3D12_HEAP_TYPE_READBACK),
                D3D12_HEAP_FLAG_NONE,
                &buffer_desc(u64::from(query_count) * 8, D3D12_RESOURCE_FLAGS(0)),
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &raw mut readback,
            )?;
            let readback = readback.ok_or("no readback buffer")?;
            let timestamp_hz = queue.GetTimestampFrequency()?;
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            let event = CreateEventW(None, false, false, None)?;
            Ok(Self {
                adapter_name,
                device,
                queue,
                allocator,
                list,
                root,
                pipeline,
                out,
                queries,
                query_count,
                readback,
                timestamp_hz,
                fence,
                fence_value: 0,
                event,
                compile_ms,
                compiler: "d3dcompiler_47 cs_5_1",
            })
        }
    }

    /// Whether the device has GPU upload heaps (`D3D12_HEAP_TYPE_GPU_UPLOAD`).
    #[must_use]
    pub fn gpu_upload_supported(&self) -> bool {
        let mut o = D3D12_FEATURE_DATA_D3D12_OPTIONS16::default();
        // SAFETY: the structure the feature asks for, with its size.
        let r = unsafe {
            self.device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS16,
                (&raw mut o).cast(),
                size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS16>() as u32,
            )
        };
        r.is_ok() && o.GPUUploadHeapSupported.as_bool()
    }

    /// Resets the list for recording.
    pub fn begin(&self) -> windows::core::Result<()> {
        // SAFETY: the previous submission has completed (every submit waits).
        unsafe {
            self.allocator.Reset()?;
            self.list.Reset(&self.allocator, &self.pipeline)?;
            self.list.SetComputeRootSignature(&self.root);
            self.list.SetComputeRootUnorderedAccessView(2, self.out.GetGPUVirtualAddress());
        }
        Ok(())
    }

    /// A timestamp into query `index`.
    pub fn timestamp(&self, index: u32) {
        // SAFETY: an index inside the query heap.
        unsafe { self.list.EndQuery(&self.queries, D3D12_QUERY_TYPE_TIMESTAMP, index) };
    }

    /// Resolves queries `first..first + count` into the readback buffer.
    pub fn resolve(&self, first: u32, count: u32) {
        // SAFETY: indices inside the heap; the readback buffer has a slot each.
        unsafe {
            self.list.ResolveQueryData(&self.queries, D3D12_QUERY_TYPE_TIMESTAMP, first, count, &self.readback, u64::from(first) * 8);
        }
    }

    /// Closes and submits the list, signals the fence; returns the value.
    pub fn submit(&mut self) -> windows::core::Result<u64> {
        // SAFETY: a closed list of ours, executed on our queue.
        unsafe {
            self.list.Close()?;
            self.queue.ExecuteCommandLists(&[Some(self.list.cast()?)]);
            self.fence_value += 1;
            self.queue.Signal(&self.fence, self.fence_value)?;
        }
        Ok(self.fence_value)
    }

    /// Waits until the queue has finished everything submitted so far.
    pub fn idle(&mut self) -> windows::core::Result<()> {
        self.fence_value += 1;
        // SAFETY: our queue and fence.
        unsafe { self.queue.Signal(&self.fence, self.fence_value)? };
        self.wait(self.fence_value)
    }

    /// Waits until the card has passed `value`.
    pub fn wait(&self, value: u64) -> windows::core::Result<()> {
        // SAFETY: our fence and event.
        unsafe {
            if self.fence.GetCompletedValue() < value {
                self.fence.SetEventOnCompletion(value, self.event)?;
                WaitForSingleObject(self.event, INFINITE);
            }
            // A removed device reports it here rather than hanging later.
            self.device.GetDeviceRemovedReason()?;
        }
        Ok(())
    }

    /// The resolved timestamps `0..count`, in ticks.
    pub fn timestamps(&self, count: u32) -> windows::core::Result<Vec<u64>> {
        let mut p = std::ptr::null_mut();
        let bytes = count as usize * 8;
        // SAFETY: mapping our readback buffer for reading after the card is done
        // with it; `count` stays inside it.
        unsafe {
            self.readback.Map(0, Some(&D3D12_RANGE { Begin: 0, End: bytes }), Some(&raw mut p))?;
            let v = std::slice::from_raw_parts(p.cast::<u64>(), count as usize).to_vec();
            self.readback.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
            Ok(v)
        }
    }

    /// Creates a committed buffer.
    pub fn committed(
        &self,
        kind: D3D12_HEAP_TYPE,
        size: u64,
        state: D3D12_RESOURCE_STATES,
    ) -> windows::core::Result<ID3D12Resource> {
        let mut r: Option<ID3D12Resource> = None;
        // SAFETY: descriptions of ours; out pointer ours.
        unsafe {
            self.device.CreateCommittedResource(
                &heap_props(kind),
                D3D12_HEAP_FLAG_NONE,
                &buffer_desc(size, D3D12_RESOURCE_FLAGS(0)),
                state,
                None,
                &raw mut r,
            )?;
        }
        r.ok_or_else(|| windows::core::Error::from_hresult(windows::Win32::Foundation::E_FAIL))
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        // SAFETY: our event handle.
        unsafe { CloseHandle(self.event).ok() };
    }
}

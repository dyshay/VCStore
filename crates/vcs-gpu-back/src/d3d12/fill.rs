//! Host copies of the title's textures the card only reads.
//!
//! The textures the card writes get a host copy when the title creates them
//! ([`crate::resources`]); the others hold what the title loaded into its memory, laid out
//! in the console's tiling. A shader reads a texture through a host texture, so each of
//! them gets one too, made when a view first names it (`desc` asks through
//! [`D3d12Host::read_only_copy`]): creating one for every texture the title places would
//! take card memory for textures no view names.
//!
//! **Filling.** Before a submission goes to its queue ([`crate::Host::before_segment`]),
//! the copies not filled yet are filled on that queue: the texture's bytes are read from
//! title memory, detiled on the PC with the console's layout (`vcs_formats::texture`, the
//! layout the title's own layout library computes, with the XOR modes of the console
//! being emulated) into an upload buffer laid out as the host texture's subresources, and
//! copied in. The upload buffer is kept until the queue passes the copy.
//!
//! **Changes.** A copy is filled again when the title's bytes change: each submission
//! reads and hashes, in turn, up to [`REFRESH_BYTES`] of the filled textures and fills
//! again those whose bytes differ from the last fill's, so a texture the title loads or
//! rewrites after its first use is seen within a few frames.
//!
//! **Not filled** (counted by reason): formats the host stands in for with another
//! (other bytes per element), depth and stencil, multisampled textures, layouts the
//! detiling does not address, and bytes the title has not mapped.

use std::collections::HashMap;
use std::sync::Mutex;

use vcs_formats::texture::{Dimension, Texture, TextureDesc, layout_swizzle};
use vcs_graph::ResourceId;
use vcs_mem::{Backing, PhysSpan, Span, TitleMemory};
// The D3D12 namespace is used by many names here.
#[allow(clippy::wildcard_imports)]
use windows::Win32::Graphics::Direct3D12::*;

use crate::barrier::{Access, HostBarrier, Layout, Legacy, Sub, Sync};
use crate::host::{Host, HostKind, HostQueueId};
use crate::mem_bridge::lock;
use crate::resources::TitleResourceDesc;
use crate::BarrierModel;

use super::{D3d12Host, buffer};

/// Bytes of filled textures read and hashed per submission, to find changes.
pub const REFRESH_BYTES: u64 = 64 << 20;
/// Bytes of first fills per submission (the rest go with the next ones).
pub const FILL_BYTES: u64 = 512 << 20;

/// What the fills did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FillCounters {
    /// Copies made (a view named them).
    pub made: u64,
    /// Fills, and the bytes detiled.
    pub fills: u64,
    pub bytes: u64,
    /// Fills again after the title's bytes changed.
    pub refills: u64,
    /// Copies not filled: a format the host stands in for, depth or stencil, multisampled,
    /// a layout the detiling does not address.
    pub unsupported: u64,
    /// Fills put off: the title's bytes could not be read.
    pub unread: u64,
    /// Filled copies checked for changes (hashed), their bytes, and those found changed.
    pub checked: u64,
    pub checked_bytes: u64,
    pub changed: u64,
}

struct Entry {
    desc: TitleResourceDesc,
    made: bool,
    /// Never to be filled (counted once).
    skip: bool,
    /// The hash of the bytes last filled.
    digest: Option<u64>,
    /// Written on the card through a view: filled once (its first contents), never again.
    on_card: bool,
}

#[derive(Default)]
struct State {
    entries: HashMap<ResourceId, Entry>,
    /// Copies made, in the order they are checked for changes.
    order: Vec<ResourceId>,
    next: usize,
    /// Upload buffers until their copies have run: the buffer, the queue's fence, the
    /// value.
    uploads: Vec<(ID3D12Resource, ID3D12Fence, u64)>,
    counters: FillCounters,
    /// Copies not filled, by reason: how many, and the first's description.
    reasons: Vec<(&'static str, u64, String)>,
    /// Copies whose bytes changed lately: checked at every submission, outside the turn,
    /// until [`HOT`] checks find them unchanged (a texture the title writes every frame,
    /// as a video's).
    hot: HashMap<ResourceId, u8>,
}

/// Submissions a changed texture is checked at, unchanged, before it leaves the hot set.
pub const HOT: u8 = 16;

impl State {
    fn unsupported(&mut self, why: &'static str, d: &TitleResourceDesc) {
        self.counters.unsupported += 1;
        match self.reasons.iter_mut().find(|r| r.0 == why) {
            Some(r) => r.1 += 1,
            None => self.reasons.push((why, 1, format!("{d:?}"))),
        }
    }
}

/// The textures the card only reads, and their host copies (module documentation).
#[derive(Default)]
pub struct ReadOnly(Mutex<State>);

// SAFETY: D3D12 objects are free-threaded; the state is used under its mutex.
unsafe impl Send for ReadOnly {}
// SAFETY: as above.
unsafe impl std::marker::Sync for ReadOnly {}

/// 64-bit hash of `bytes` (FNV-1a over 8-byte words; enough to see a change).
#[must_use]
pub fn digest(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let (words, rest) = bytes.as_chunks::<8>();
    for w in words {
        h = (h ^ u64::from_le_bytes(*w)).wrapping_mul(0x0100_0000_01b3);
    }
    for &b in rest {
        h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// The description of the texture an image view names, for a view made from memory with
/// no resource: its dimension, size, layers, mips from 0 to the view's last, the host
/// format that reads the card's, and the view's tiling mode as a layout.
#[must_use]
pub fn desc_of_view(i: &vcs_desc::ImageView) -> Option<TitleResourceDesc> {
    use vcs_desc::Dim;
    let (dimension, layers) = match i.dim {
        Dim::D1 => (2, 1),
        Dim::D1Array => (2, i.depth),
        Dim::D2 => (3, 1),
        Dim::D2Array | Dim::Cube => (3, i.depth),
        Dim::D3 => (4, i.depth),
        Dim::D2Msaa | Dim::D2MsaaArray => return None,
    };
    let format = vcs_desc::formats::host_format(i.format, None)?.format;
    Some(TitleResourceDesc {
        dimension,
        width: u64::from(i.width),
        height: i.height,
        depth_or_array_size: u16::try_from(layers.max(1)).ok()?,
        mip_levels: u16::from(i.last_level) + 1,
        format,
        sample_count: 1,
        flags: 0,
        layout: 0x100 | u32::from(i.tiling),
        address: i.address,
    })
}

/// The console layout of `d`, if the host copy can be filled from it: one data plane of a
/// format the host keeps as it is, single-sampled, addressable; else why not.
fn layout(d: &TitleResourceDesc) -> Result<Texture, &'static str> {
    let dimension = match d.dimension {
        2 => Dimension::Tex1d,
        3 => Dimension::Tex2d,
        4 => Dimension::Tex3d,
        _ => return Err("not a texture"),
    };
    if crate::resources::host_format(d.format) != d.format {
        return Err("a format the host stands in for with another");
    }
    if d.sample_count > 1 {
        return Err("multisampled");
    }
    if d.address == 0 {
        return Err("no title address");
    }
    let swizzle = layout_swizzle(dimension, d.layout, d.flags).ok_or("a layout with no swizzle mode")?;
    let mut t = Texture::new(&TextureDesc {
        dimension,
        width: u32::try_from(d.width).map_err(|_| "too wide")?,
        height: d.height.max(1),
        depth_or_array: u32::from(d.depth_or_array_size.max(1)),
        mips: u32::from(d.mip_levels),
        format: d.format,
        samples: 1,
        swizzle,
    })
    .map_err(|e| match e {
        vcs_formats::texture::Error::Unsupported => "a swizzle mode the layouts do not address",
        _ => "a description the layouts refuse (format, size or mode)",
    })?;
    if t.planes.len() != 1 {
        return Err("depth with stencil");
    }
    t.planes[0].layout.configure_xor(vcs_res::console::current().pipes());
    if t.planes[0].layout.addressable() { Ok(t) } else { Err("a swizzle mode the detiling does not address") }
}

impl ReadOnly {
    /// The title created texture `id`, which the card only reads.
    pub fn told(&self, id: ResourceId, desc: TitleResourceDesc) {
        lock(&self.0).entries.insert(id, Entry { desc, made: false, skip: false, digest: None, on_card: false });
    }

    /// The title released `id`.
    pub fn forget(&self, id: ResourceId) {
        let mut st = lock(&self.0);
        if st.entries.remove(&id).is_some_and(|e| e.made) {
            st.order.retain(|r| *r != id);
        }
    }

    /// Texture `id` is written on the card: not filled again once filled.
    pub fn written_on_card(&self, id: ResourceId) {
        let mut st = lock(&self.0);
        if let Some(e) = st.entries.get_mut(&id) {
            e.on_card = true;
        }
        st.hot.remove(&id);
    }

    /// What the fills did.
    pub fn counters(&self) -> FillCounters {
        lock(&self.0).counters
    }

    /// Copies not filled, by reason: how many, and the first's description.
    pub fn reasons(&self) -> Vec<(&'static str, u64, String)> {
        lock(&self.0).reasons.clone()
    }

    /// The description of a texture the card only reads, whose copy is not made yet.
    pub fn to_make(&self, id: ResourceId) -> Option<TitleResourceDesc> {
        lock(&self.0).entries.get(&id).filter(|e| !e.made).map(|e| e.desc)
    }

    /// Its copy was made: it is filled before the next submission.
    pub fn made(&self, id: ResourceId) {
        let mut st = lock(&self.0);
        if let Some(e) = st.entries.get_mut(&id)
            && !e.made
        {
            e.made = true;
            st.order.push(id);
            st.counters.made += 1;
        }
    }

    /// Fills, on `queue`, the copies not filled yet and those whose bytes changed
    /// (module documentation).
    pub fn fill(&self, host: &D3d12Host, queue: HostQueueId) {
        let mut st = lock(&self.0);
        st.uploads.retain(|(_, f, v)| {
            // SAFETY: a fence of ours.
            let done = unsafe { f.GetCompletedValue() };
            done < *v
        });
        // First fills, then a turn of the change check.
        let mut todo: Vec<(ResourceId, Texture, Vec<u8>, u64, bool)> = Vec::new();
        let mut budget = FILL_BYTES;
        let first: Vec<ResourceId> =
            st.order.iter().copied().filter(|id| st.entries.get(id).is_some_and(|e| !e.skip && e.digest.is_none())).collect();
        for id in first {
            if budget == 0 {
                break;
            }
            if let Some((t, bytes, d)) = read(&mut st, id) {
                budget = budget.saturating_sub(bytes.len() as u64);
                todo.push((id, t, bytes, d, false));
            }
        }
        // The hot ones, every time.
        let hot: Vec<ResourceId> = st.hot.keys().copied().collect();
        for id in hot {
            let Some(old) = st.entries.get(&id).filter(|e| !e.on_card).and_then(|e| e.digest) else {
                st.hot.remove(&id);
                continue;
            };
            if todo.iter().any(|t| t.0 == id) {
                continue;
            }
            if let Some((t, bytes, d)) = read(&mut st, id) {
                st.counters.checked += 1;
                st.counters.checked_bytes += bytes.len() as u64;
                st.counters.changed += u64::from(d != old);
                if d == old {
                    let left = st.hot.get_mut(&id).map_or(0, |n| {
                        *n = n.saturating_sub(1);
                        *n
                    });
                    if left == 0 {
                        st.hot.remove(&id);
                    }
                } else {
                    st.hot.insert(id, HOT);
                    todo.push((id, t, bytes, d, true));
                }
            }
        }
        let mut checked = 0u64;
        let n = st.order.len();
        for _ in 0..n {
            if checked >= REFRESH_BYTES {
                break;
            }
            let i = st.next % n.max(1);
            st.next = i + 1;
            let id = st.order[i];
            let Some(old) = st.entries.get(&id).filter(|e| !e.on_card).and_then(|e| e.digest) else { continue };
            if todo.iter().any(|t| t.0 == id) {
                continue;
            }
            if let Some((t, bytes, d)) = read(&mut st, id) {
                checked += bytes.len() as u64;
                st.counters.checked += 1;
                st.counters.checked_bytes += bytes.len() as u64;
                st.counters.changed += u64::from(d != old);
                if d != old {
                    st.hot.insert(id, HOT);
                    todo.push((id, t, bytes, d, true));
                }
            }
        }
        if todo.is_empty() {
            return;
        }
        // A copy queue takes no texture barrier of these: its segments wait for the next
        // fill on another queue.
        let kind = host.queue_kind(queue);
        if kind == HostKind::Copy {
            return;
        }
        let Ok(mut rec) = host.open(kind) else { return };
        let mut any = false;
        for (id, t, bytes, d, again) in todo {
            let Some(res) = host.resource(id) else { continue };
            match record(host, &mut rec, id, &res, &t, &bytes) {
                Ok(upload) => {
                    any = true;
                    st.uploads.push((upload, host.queue(queue).fence.clone(), 0));
                    if let Some(e) = st.entries.get_mut(&id) {
                        e.digest = Some(d);
                    }
                    st.counters.fills += 1;
                    st.counters.bytes += bytes.len() as u64;
                    st.counters.refills += u64::from(again);
                    // The first fill of a large copy (a frame, a screen) is said, to follow
                    // what a run shows.
                    if !again && bytes.len() >= 1 << 20 {
                        let desc = st.entries.get(&id).map(|e| e.desc);
                        tracing::info!(id = id.0, ?desc, bytes = bytes.len(), "a read-only texture's copy filled first (1 MiB or more)");
                    }
                }
                Err(why) => {
                    if let Some(e) = st.entries.get_mut(&id) {
                        e.skip = true;
                    }
                    let desc = st.entries.get(&id).map(|e| e.desc);
                    if let Some(desc) = desc {
                        st.unsupported(why, &desc);
                    }
                }
            }
        }
        let Ok(list) = host.close(rec) else { return };
        if !any {
            return;
        }
        if let Ok(value) = host.execute(queue, vec![list]) {
            for u in st.uploads.iter_mut().filter(|u| u.2 == 0) {
                u.2 = value;
            }
        }
    }
}

/// Texture `id`'s layout, its title bytes and their hash; `None` (counted) if it cannot
/// be filled or its bytes cannot be read now.
fn read(st: &mut State, id: ResourceId) -> Option<(Texture, Vec<u8>, u64)> {
    let e = st.entries.get_mut(&id)?;
    let t = match layout(&e.desc) {
        Ok(t) => t,
        Err(why) => {
            e.skip = true;
            let desc = e.desc;
            st.unsupported(why, &desc);
            return None;
        }
    };
    let mut bytes = vec![0u8; usize::try_from(t.size).ok()?];
    let none = PhysSpan::new(Backing::Pages, Span::new(0, 0));
    if vcs_mem::win::ProcessTitle.read(e.desc.address, none, &mut bytes).is_err() {
        st.counters.unread += 1;
        return None;
    }
    let d = digest(&bytes);
    Some((t, bytes, d))
}

/// Records the fill of `res` from `bytes` (laid out as `t`); the upload buffer it reads.
fn record(host: &D3d12Host, rec: &mut super::D3d12Rec, id: ResourceId, res: &ID3D12Resource, texture: &Texture, bytes: &[u8]) -> Result<ID3D12Resource, &'static str> {
    let device = host.device();
    // SAFETY: a resource of ours.
    let d = unsafe { res.GetDesc() };
    let layout = &texture.planes[0].layout;
    let mips = u32::from(d.MipLevels.max(1));
    if layout.mips.len() as u32 != mips {
        return Err("a mip count other than the host copy's");
    }
    let slices = if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D { 1 } else { u32::from(d.DepthOrArraySize.max(1)) };
    let n = mips * slices;
    let mut feet = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); n as usize];
    let mut rows = vec![0u32; n as usize];
    let mut total = 0u64;
    // SAFETY: arrays of `n` entries each.
    unsafe {
        device.GetCopyableFootprints(&raw const d, 0, n, 0, Some(feet.as_mut_ptr()), Some(rows.as_mut_ptr()), None, Some(&raw mut total));
    }
    // The total the host gives ends at the last subresource's last row's bytes, not its
    // pitch: the detiling writes whole pitches, so the buffer runs to the last one's end.
    let end = feet
        .iter()
        .zip(&rows)
        .map(|(f, &r)| f.Offset + u64::from(f.Footprint.RowPitch) * u64::from(r) * u64::from(f.Footprint.Depth))
        .max()
        .unwrap_or(0);
    let total = total.max(end);
    let upload = buffer(device, total.max(256), D3D12_HEAP_TYPE_UPLOAD).map_err(|_| "no upload buffer")?;
    let mut p = std::ptr::null_mut();
    // SAFETY: an upload buffer of ours, mapped once and written before the copy runs.
    unsafe { upload.Map(0, None, Some(&raw mut p)) }.map_err(|_| "no upload buffer")?;
    // SAFETY: the mapping is `total` bytes long.
    let out = unsafe { std::slice::from_raw_parts_mut(p.cast::<u8>(), usize::try_from(total).map_err(|_| "too large")?) };
    for i in 0..n {
        let (mip, slice) = (i % mips, i / mips);
        let f = feet[i as usize];
        let pitch = f.Footprint.RowPitch as usize;
        let depth_pitch = pitch * rows[i as usize] as usize;
        let at = usize::try_from(f.Offset).map_err(|_| "too large")?;
        let len = depth_pitch * f.Footprint.Depth as usize;
        let to = out.get_mut(at..at + len).ok_or("a host footprint past the upload")?;
        layout.detile(bytes, mip, slice, to, pitch, depth_pitch).map_err(|_| "a subresource the detiling refuses")?;
    }
    let barrier = |before: bool| match host.model() {
        BarrierModel::Legacy => HostBarrier::Transition {
            resource: id,
            sub: Sub::All,
            before: if before { Legacy::COMMON } else { Legacy::COPY_DEST },
            after: if before { Legacy::COPY_DEST } else { Legacy::COMMON },
        },
        BarrierModel::Enhanced => HostBarrier::Texture {
            resource: id,
            sub: Sub::All,
            sync_before: if before { Sync::NONE } else { Sync::COPY },
            sync_after: if before { Sync::COPY } else { Sync::NONE },
            access_before: if before { Access::NO_ACCESS } else { Access::COPY_DEST },
            access_after: if before { Access::COPY_DEST } else { Access::NO_ACCESS },
            layout_before: if before { Layout::Common } else { Layout::CopyDest },
            layout_after: if before { Layout::CopyDest } else { Layout::Common },
        },
    };
    host.barriers(rec, &[barrier(true)]);
    for (i, f) in feet.iter().enumerate() {
        let dst = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer; the resource outlives the list's run.
            pResource: unsafe { std::mem::transmute_copy(res) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: i as u32 },
        };
        let src = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above, for the upload buffer (kept until the copy has run).
            pResource: unsafe { std::mem::transmute_copy(&upload) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: *f },
        };
        // SAFETY: an open list of ours; both locations are alive.
        unsafe { rec.list.CopyTextureRegion(&raw const dst, 0, 0, 0, &raw const src, None) };
    }
    host.barriers(rec, &[barrier(false)]);
    Ok(upload)
}

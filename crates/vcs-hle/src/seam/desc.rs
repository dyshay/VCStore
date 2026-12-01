//! Hardware descriptors the HLE hands the title.
//!
//! New code for VCStore. On the console a title writes and copies the GPU's own descriptors
//! (the RDNA2 layout `vcs-desc` decodes) into its heaps; whatever the HLE hands it must be
//! the same kind, or `vcs-desc` cannot read it back. `VIctory` had its device write tagged
//! records of its own instead, so its texture layout library refused to make a view
//! descriptor (`GetTextureViewDescriptor`). Here the HLE asks `vcs-desc` for one.
//!
//! **What `vcs-desc` must provide**: an encoder of an image view descriptor (eight dwords)
//! from a texture description and the layout the HLE computed for it (swizzle mode, pitch,
//! mips, plane), with the base address left zero for the title to fill in, as the console's
//! library does. With none installed the HLE refuses as before.

use std::sync::OnceLock;

/// A texture view to describe, in the terms of the console's texture layout library.
#[derive(Clone, Copy, Debug)]
pub struct TextureView {
    /// `XG_RESOURCE_DIMENSION`.
    pub dimension: u32,
    /// Width, height, and depth or array size.
    pub width: u64,
    pub height: u32,
    pub depth_or_array: u16,
    /// Mip levels.
    pub mips: u32,
    /// The format (a DXGI format number).
    pub format: u32,
    /// Samples per pixel.
    pub samples: u32,
    /// The swizzle mode the layout chose.
    pub swizzle_mode: u32,
    /// Row pitch of the top mip, in elements.
    pub pitch: u32,
    /// The plane asked for.
    pub plane: u32,
}

/// The descriptor encoder, as `vcs-desc` provides it.
pub trait Descriptors: Sync {
    /// The hardware image descriptor for `view` (base address zero), or `None` if the
    /// plane has no hardware view.
    fn texture_view(&self, view: &TextureView) -> Option<[u32; 8]>;
}

static DESCRIPTORS: OnceLock<&'static dyn Descriptors> = OnceLock::new();

/// Installs the encoder, once; false if one was there.
pub fn install(descriptors: &'static dyn Descriptors) -> bool {
    DESCRIPTORS.set(descriptors).is_ok()
}

/// The descriptor for `view`, if an encoder is installed and the plane has one.
pub fn texture_view(view: &TextureView) -> Option<[u32; 8]> {
    DESCRIPTORS.get().and_then(|d| d.texture_view(view))
}

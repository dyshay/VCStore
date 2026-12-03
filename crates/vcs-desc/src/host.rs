//! The host side `desc` drives, behind one trait so the model runs on the CPU.
//!
//! Three heaps:
//!
//! - the **shader-visible view heap**, capped by the card (NVIDIA: 1,000,000 views; its
//!   last slot is kept null, and translated shaders read it for any index at or past
//!   it);
//! - a **staging heap**, CPU-only, where views are made once and copied from: the
//!   content cache ([`crate::cache`]) owns its slots;
//! - the **shader-visible sampler heap**, 2,048 samplers on every host
//!   ([`crate::samplers`]), where samplers are made in place.
//!
//! Making a host view from a console description needs the resource side (which host
//! resource an address names, its format, the colour twin of a depth surface read as a
//! UAV), so [`Host::make`] is where the resource side plugs in. On the card it is
//! [`crate::d3d12::D3d12Host`]; in tests, [`FakeHost`].

use crate::decode::{Sampler, View};

/// A slot of the shader-visible view heap.
pub type HostSlot = u32;

/// A slot of the staging heap.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Staged(pub u32);

/// How a shader uses a view. The console's words do not say it (an image descriptor is
/// the same for reading and for writing); the root signature's range and the
/// translated program do.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Usage {
    /// Shader resource (typed or structured as the descriptor says).
    Srv,
    /// Unordered access.
    Uav,
    /// Constant buffer.
    Cbv,
    /// Shader resource read as raw bytes.
    SrvRaw,
    /// Unordered access as raw bytes.
    UavRaw,
}

/// Why the host could not make a view (the slot then reads null, and it is counted).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct MakeError(pub &'static str);

/// The host's heaps and the resource side's view making.
pub trait Host {
    /// Views the shader-visible heap holds; its last slot is the null slot.
    fn views(&self) -> u32;
    /// Slots the staging heap holds.
    fn staging(&self) -> u32;
    /// Writes a null view at `slot` of the shader-visible heap.
    fn null(&mut self, slot: HostSlot);
    /// Writes at `slot` a null view of dimension `dim`, read-write if `uav`: the null a
    /// view that could not be made takes ([`crate::views::null_dim`]), so the shader
    /// reads it through a view of its own kind. Default: [`null`](Self::null).
    fn null_as(&mut self, slot: HostSlot, dim: crate::views::HostDim, uav: bool) {
        let _ = (dim, uav);
        self.null(slot);
    }
    /// Copies staged view `from` to `slot` of the shader-visible heap.
    fn copy(&mut self, slot: HostSlot, from: Staged);
    /// Copies staged views to consecutive slots from `first`.
    fn copy_run(&mut self, first: HostSlot, from: &[Staged]) {
        for (k, s) in from.iter().enumerate() {
            self.copy(first + k as u32, *s);
        }
    }
    /// The generation of the resource `view` names: the same words naming a resource
    /// placed again at the same address need another host view. 0 when unknown.
    fn generation(&self, _view: &View) -> u32 {
        0
    }
    /// Makes the host view of `view` used as `usage` into staging slot `into`.
    fn make(&mut self, view: &View, usage: Usage, into: Staged) -> Result<(), MakeError>;
    /// The views a check is about to place in direct slots, in order, before any of them
    /// is made: a host that asks something of each view's address may ask for all of them
    /// at once here. Asks nothing of the placing itself. Default: nothing.
    fn will_place(&mut self, views: &[View]) {
        let _ = views;
    }
    /// Samplers the shader-visible sampler heap holds (0: none).
    fn samplers(&self) -> u32 {
        0
    }
    /// Makes `sampler` at `slot` of the shader-visible sampler heap.
    fn make_sampler(&mut self, _slot: HostSlot, _sampler: &Sampler) -> Result<(), MakeError> {
        Err(MakeError("no sampler heap"))
    }
}

/// What a fake slot holds.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Made {
    /// The description it was made from.
    pub view: View,
    /// Its usage.
    pub usage: Usage,
    /// The generation it was made at.
    pub generation: u32,
}

/// [`Host`] on the CPU: every slot remembers what it holds, so tests can check that no
/// slot ever shows a view other than the one it should.
pub struct FakeHost {
    /// The shader-visible heap: `None` never written, `Some(None)` null.
    pub visible: Vec<Option<Option<Made>>>,
    /// The staging heap.
    pub staged: Vec<Option<Made>>,
    /// Views made (calls to [`Host::make`] that succeeded).
    pub made: u64,
    /// Copies.
    pub copies: u64,
    /// Generation answered for every view.
    pub generation: u32,
    /// [`Host::make`] fails for views at this address.
    pub refuse_address: Option<u64>,
    /// The sampler heap ([`crate::samplers::HOST_SAMPLERS`] slots): what each holds.
    pub sampler_slots: Vec<Option<Sampler>>,
    /// Samplers made.
    pub samplers_made: u64,
    /// [`Host::make_sampler`] fails for samplers with this LOD bias.
    pub refuse_lod_bias: Option<i16>,
    /// The kind of each null written by [`Host::null_as`] (dimension, read-write), by
    /// slot; a slot written since by anything else has none.
    pub null_kinds: std::collections::HashMap<HostSlot, (crate::views::HostDim, bool)>,
}

impl FakeHost {
    /// A host with `views` visible slots and `staging` staging slots.
    #[must_use]
    pub fn new(views: u32, staging: u32) -> Self {
        Self {
            visible: vec![None; views as usize],
            staged: vec![None; staging as usize],
            made: 0,
            copies: 0,
            generation: 0,
            refuse_address: None,
            sampler_slots: vec![None; crate::samplers::HOST_SAMPLERS as usize],
            samplers_made: 0,
            refuse_lod_bias: None,
            null_kinds: std::collections::HashMap::new(),
        }
    }

    /// What visible slot `slot` shows: `None` never written, `Some(None)` null.
    #[must_use]
    pub fn at(&self, slot: HostSlot) -> Option<Option<Made>> {
        self.visible[slot as usize]
    }
}

fn address(view: &View) -> Option<u64> {
    match view {
        View::Null => None,
        View::Buffer(b) => Some(b.address),
        View::Image(i) => Some(i.address),
    }
}

impl Host for FakeHost {
    fn views(&self) -> u32 {
        self.visible.len() as u32
    }

    fn staging(&self) -> u32 {
        self.staged.len() as u32
    }

    fn null(&mut self, slot: HostSlot) {
        self.visible[slot as usize] = Some(None);
        self.null_kinds.remove(&slot);
    }

    fn null_as(&mut self, slot: HostSlot, dim: crate::views::HostDim, uav: bool) {
        self.visible[slot as usize] = Some(None);
        self.null_kinds.insert(slot, (dim, uav));
    }

    fn copy(&mut self, slot: HostSlot, from: Staged) {
        let made = self.staged[from.0 as usize];
        assert!(
            made.is_some(),
            "copy from staging slot {} that holds nothing",
            from.0
        );
        self.visible[slot as usize] = Some(made);
        self.null_kinds.remove(&slot);
        self.copies += 1;
    }

    fn generation(&self, _view: &View) -> u32 {
        self.generation
    }

    fn make(&mut self, view: &View, usage: Usage, into: Staged) -> Result<(), MakeError> {
        if self.refuse_address.is_some() && address(view) == self.refuse_address {
            return Err(MakeError("refused by the test"));
        }
        self.staged[into.0 as usize] = Some(Made {
            view: *view,
            usage,
            generation: self.generation,
        });
        self.made += 1;
        Ok(())
    }

    fn samplers(&self) -> u32 {
        self.sampler_slots.len() as u32
    }

    fn make_sampler(&mut self, slot: HostSlot, sampler: &Sampler) -> Result<(), MakeError> {
        if self.refuse_lod_bias == Some(sampler.lod_bias) {
            return Err(MakeError("refused by the test"));
        }
        self.sampler_slots[slot as usize] = Some(*sampler);
        self.samplers_made += 1;
        Ok(())
    }
}

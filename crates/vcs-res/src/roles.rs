//! The parts some title programs play in the stand-ins for traced light,
//! which VIctory's `ambient.rs` and `mirror.rs` (render side, after
//! milestone A) recognise by the names their containers carry. VIctory had
//! those names in its source; here they come from the title profile
//! ([`crate::profile`]), so without one no program plays a part.

use crate::profile::profile;

/// A compute program's part in the stand-in for the indirect light.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    /// Resolves the diffuse light.
    Resolve,
    /// Keeps the light visible surfaces send out.
    Radiance,
    /// Adds the lamps' light to what the air scatters.
    Air,
    /// Gives the reflection rays that found nothing the sky's light.
    Miss,
}

/// A pixel program's part in a mirror's view.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    /// Makes the view's material mask from its colour and depth.
    Mask,
    /// Draws the sky into the view's lit image.
    Sky,
}

/// The compute program's part, by the profile's `ambient-*` names.
pub(crate) fn role(container: &[u8]) -> Option<Role> {
    let p = profile();
    [
        ("ambient-resolve", Role::Resolve),
        ("ambient-radiance", Role::Radiance),
        ("ambient-air", Role::Air),
        ("ambient-miss", Role::Miss),
    ]
    .into_iter()
    .find_map(|(name, role)| p.named(name, container).then_some(role))
}

/// The pixel program's part, by the profile's `mirror-*` names.
pub(crate) fn part(container: &[u8]) -> Option<Part> {
    let p = profile();
    [("mirror-sky", Part::Sky), ("mirror-mask", Part::Mask)]
        .into_iter()
        .find_map(|(name, part)| p.named(name, container).then_some(part))
}

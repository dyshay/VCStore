//! What the title's own screens show, for the mouse and keyboard layer.
//!
//! New code for VCStore. `VIctory` read this by hooking the title's code at fixed places
//! of one title's executable (its `mousehook.rs`), which is not taken: places in a title's
//! code are title data (`docs/asset-policy.md`). A title profile kept outside the
//! repository may install a [`TitleUi`]; with none, the title is taken to show none of
//! these screens, and the input layer maps keys and mouse as for plain play.

use std::sync::OnceLock;

/// Where the player sits in a vehicle, as the title says.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum VehicleSeat {
    /// On foot, or the title does not say.
    #[default]
    None,
    /// Driving a land or sea vehicle.
    Driver,
    /// Flying.
    AircraftPilot,
    /// A passenger.
    Passenger,
}

/// The title's screens, as a title profile reads them.
pub trait TitleUi: Sync {
    /// The title's own clock, in milliseconds, if it can be read.
    fn engine_time_ms(&self) -> Option<u32> {
        None
    }
    /// The title's map is on screen.
    fn is_map_active(&self) -> bool {
        false
    }
    /// A menu is open or the title is paused.
    fn is_menu_or_paused(&self) -> bool {
        false
    }
    /// A radial selection wheel is open.
    fn is_radial_wheel_active(&self) -> bool {
        false
    }
    /// The map is dragged by the mouse natively (else by a stick).
    fn map_drag_hook_active(&self) -> bool {
        false
    }
    /// The map is zoomed by the wheel natively.
    fn map_zoom_hook_active(&self) -> bool {
        false
    }
    /// Reads whether vehicle cameras centre themselves from the environment again.
    fn sync_vehicle_auto_center_from_env(&self) {}
    /// Turns vehicle camera centring on or off; whether it is now on.
    fn toggle_vehicle_auto_center(&self) -> bool {
        false
    }
    /// Where the player sits.
    fn vehicle_seat(&self) -> VehicleSeat {
        VehicleSeat::None
    }
}

struct Plain;

impl TitleUi for Plain {}

static TITLE_UI: OnceLock<&'static dyn TitleUi> = OnceLock::new();

/// Installs a title profile's reader, once; false if one was there.
pub fn install(ui: &'static dyn TitleUi) -> bool {
    TITLE_UI.set(ui).is_ok()
}

fn ui() -> &'static dyn TitleUi {
    TITLE_UI.get().copied().unwrap_or(&Plain)
}

/// [`TitleUi::engine_time_ms`].
pub fn engine_time_ms() -> Option<u32> {
    ui().engine_time_ms()
}
/// [`TitleUi::is_map_active`].
pub fn is_map_active() -> bool {
    ui().is_map_active()
}
/// [`TitleUi::is_menu_or_paused`].
pub fn is_menu_or_paused() -> bool {
    ui().is_menu_or_paused()
}
/// [`TitleUi::is_radial_wheel_active`].
pub fn is_radial_wheel_active() -> bool {
    ui().is_radial_wheel_active()
}
/// [`TitleUi::map_drag_hook_active`].
pub fn map_drag_hook_active() -> bool {
    ui().map_drag_hook_active()
}
/// [`TitleUi::map_zoom_hook_active`].
pub fn map_zoom_hook_active() -> bool {
    ui().map_zoom_hook_active()
}
/// [`TitleUi::sync_vehicle_auto_center_from_env`].
pub fn sync_vehicle_auto_center_from_env() {
    ui().sync_vehicle_auto_center_from_env();
}
/// [`TitleUi::toggle_vehicle_auto_center`].
pub fn toggle_vehicle_auto_center() -> bool {
    ui().toggle_vehicle_auto_center()
}
/// [`TitleUi::vehicle_seat`].
pub fn vehicle_seat() -> VehicleSeat {
    ui().vehicle_seat()
}

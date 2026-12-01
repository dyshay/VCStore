//! The host's own interface over the title's window: the F1 settings menu.
//!
//! New code for VCStore, with the state `VIctory` kept in its GPU crate beside the menu
//! it drew there. While the menu is open the title gets no keyboard, mouse or pad (the
//! input modules read [`SETTINGS_MENU_OPEN`]). The menu itself comes with the host side; it
//! installs a [`Menu`] to take the pad's keys.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, Ordering};

/// The F1 settings menu is shown: the title gets no keyboard meanwhile.
pub static SETTINGS_MENU_OPEN: AtomicBool = AtomicBool::new(false);

/// Counts the times the menu wrote the mouse and keyboard bindings file: the input module
/// reads the file again when it changes.
pub static MNK_BINDINGS_CHANGED: AtomicU32 = AtomicU32::new(0);

/// Wheel movement (`WHEEL_DELTA = 120` per notch) for the menu while it is open.
pub static SETTINGS_MENU_WHEEL: AtomicI32 = AtomicI32::new(0);

/// Adds a `WM_MOUSEWHEEL` delta for the menu, when it is open.
pub fn push_settings_menu_wheel(delta: i16) {
    if SETTINGS_MENU_OPEN.load(Ordering::Relaxed) {
        SETTINGS_MENU_WHEEL.fetch_add(i32::from(delta), Ordering::Relaxed);
    }
}

/// Controller access to the settings menu.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SettingsPadMode {
    /// The pad never reaches the menu.
    Off,
    /// The pad drives the menu once it is open.
    MenuOnly,
    /// The pad drives the menu, and a stick press opens it.
    StickShortcut,
}

/// `VCSTORE_MENU_PAD`: `menu` (the pad drives an open menu), `1` (and opens it with a
/// stick press); off by default.
pub fn settings_pad_mode() -> SettingsPadMode {
    static MODE: OnceLock<SettingsPadMode> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VCSTORE_MENU_PAD").as_deref() {
        Ok("menu") => SettingsPadMode::MenuOnly,
        Ok("1") => SettingsPadMode::StickShortcut,
        _ => SettingsPadMode::Off,
    })
}

/// The menu, as the host side provides it.
#[allow(unused_variables)]
pub trait Menu: Sync {
    /// A key from the pad (a virtual key), or `None` when the pad went away and its
    /// queued keys must be dropped.
    fn pad_key(&self, key: Option<u16>) {}

    /// Whether a toggle of the menu from the pad is queued or being applied.
    fn pad_toggle_pending(&self) -> bool {
        false
    }
}

static MENU: OnceLock<&'static dyn Menu> = OnceLock::new();

/// Installs the menu, once; false if one was there.
pub fn install(menu: &'static dyn Menu) -> bool {
    MENU.set(menu).is_ok()
}

/// Hands the menu a key from the pad ([`Menu::pad_key`]).
pub fn settings_pad_key(key: Option<u16>) {
    if let Some(menu) = MENU.get() {
        menu.pad_key(key);
    }
}

/// Whether the menu is open, and whether a pad toggle of it is pending.
pub fn settings_pad_capture() -> (bool, bool) {
    (
        SETTINGS_MENU_OPEN.load(Ordering::Relaxed),
        MENU.get().is_some_and(|menu| menu.pad_toggle_pending()),
    )
}

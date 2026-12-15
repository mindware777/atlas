//! OS abstraction: fullscreen window, keyboard/mouse events, surface handles.
//!
//! The window is always borderless fullscreen and never resized by the game.
//! The internal render resolution is chosen at startup (see `atlas::Settings`)
//! and is independent of the window size.

mod event;
mod key;

pub use event::{Event, MouseButton};
pub use key::Key;

#[cfg(target_os = "linux")]
mod x11;
#[cfg(target_os = "linux")]
pub use x11::Window;

#[cfg(windows)]
compile_error!("atlas-platform: the Win32 backend is not implemented yet");

use std::ffi::c_void;
use std::fmt;

pub struct WindowDesc<'a> {
    pub title: &'a str,
    /// X11 `WM_CLASS` / Win32 class name.
    pub class: &'a str,
}

/// Native handles needed to create a Vulkan surface.
#[derive(Clone, Copy, Debug)]
pub enum SurfaceHandle {
    Xcb { connection: *mut c_void, window: u32, visual: u32 },
    Win32 { hinstance: *mut c_void, hwnd: *mut c_void },
}

#[derive(Debug)]
pub struct PlatformError(pub String);

impl fmt::Display for PlatformError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for PlatformError {}

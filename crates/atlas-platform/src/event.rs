use crate::Key;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MouseButton {
    Left,
    Middle,
    Right,
    Back,
    Forward,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Event {
    /// The user or window manager asked the game to close.
    CloseRequested,
    FocusGained,
    /// All held keys receive a `KeyUp` right before this event.
    FocusLost,
    /// A physical key went down. Auto-repeat is filtered out.
    KeyDown(Key),
    KeyUp(Key),
    MouseDown(MouseButton),
    MouseUp(MouseButton),
    /// Relative mouse movement in pixels (pointer is captured while focused).
    MouseMotion { dx: f32, dy: f32 },
    /// Wheel steps; positive = away from the user.
    MouseWheel(f32),
    /// The *presentation surface* changed size (e.g. the window manager moved
    /// the fullscreen window to another monitor). The game's render
    /// resolution never changes; only the swapchain is rebuilt.
    SurfaceResized { width: u32, height: u32 },
}

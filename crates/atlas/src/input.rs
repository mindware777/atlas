use atlas_platform::{Key, MouseButton};

/// Per-frame keyboard state.
///
/// This is the raw layer. Action mapping with input contexts (on foot,
/// in vehicle, menu, ...) will be built on top of it.
pub struct Input {
    down: [bool; Key::COUNT],
    pressed: [bool; Key::COUNT],
    released: [bool; Key::COUNT],
    mouse_down: [bool; 5],
    mouse_pressed: [bool; 5],
    mouse_delta: (f32, f32),
    wheel: f32,
}

fn button_index(b: MouseButton) -> usize {
    match b {
        MouseButton::Left => 0,
        MouseButton::Middle => 1,
        MouseButton::Right => 2,
        MouseButton::Back => 3,
        MouseButton::Forward => 4,
    }
}

impl Input {
    pub(crate) fn new() -> Self {
        Self {
            down: [false; Key::COUNT],
            pressed: [false; Key::COUNT],
            released: [false; Key::COUNT],
            mouse_down: [false; 5],
            mouse_pressed: [false; 5],
            mouse_delta: (0.0, 0.0),
            wheel: 0.0,
        }
    }

    pub(crate) fn begin_frame(&mut self) {
        self.pressed = [false; Key::COUNT];
        self.released = [false; Key::COUNT];
        self.mouse_pressed = [false; 5];
        self.mouse_delta = (0.0, 0.0);
        self.wheel = 0.0;
    }

    pub(crate) fn mouse_button(&mut self, b: MouseButton, down: bool) {
        self.mouse_down[button_index(b)] = down;
        if down {
            self.mouse_pressed[button_index(b)] = true;
        }
    }

    pub(crate) fn mouse_motion(&mut self, dx: f32, dy: f32) {
        self.mouse_delta.0 += dx;
        self.mouse_delta.1 += dy;
    }

    pub(crate) fn mouse_wheel(&mut self, steps: f32) {
        self.wheel += steps;
    }

    pub(crate) fn release_all(&mut self) {
        self.down = [false; Key::COUNT];
        self.mouse_down = [false; 5];
    }

    pub fn is_mouse_down(&self, b: MouseButton) -> bool {
        self.mouse_down[button_index(b)]
    }

    pub fn was_mouse_pressed(&self, b: MouseButton) -> bool {
        self.mouse_pressed[button_index(b)]
    }

    /// Relative mouse motion this frame, in pixels (x right, y down).
    pub fn mouse_delta(&self) -> (f32, f32) {
        self.mouse_delta
    }

    /// Wheel steps this frame (positive = away from the user).
    pub fn wheel(&self) -> f32 {
        self.wheel
    }

    /// -1, 0 or 1 from a pair of keys.
    pub fn axis(&self, negative: Key, positive: Key) -> f32 {
        (self.is_down(positive) as i32 - self.is_down(negative) as i32) as f32
    }

    pub(crate) fn key_down(&mut self, key: Key) {
        self.down[key.index()] = true;
        self.pressed[key.index()] = true;
    }

    pub(crate) fn key_up(&mut self, key: Key) {
        self.down[key.index()] = false;
        self.released[key.index()] = true;
    }

    /// Held right now.
    pub fn is_down(&self, key: Key) -> bool {
        self.down[key.index()]
    }

    /// Went down this frame.
    pub fn was_pressed(&self, key: Key) -> bool {
        self.pressed[key.index()]
    }

    /// Went up this frame.
    pub fn was_released(&self, key: Key) -> bool {
        self.released[key.index()]
    }
}

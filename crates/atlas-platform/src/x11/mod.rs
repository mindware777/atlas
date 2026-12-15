//! X11 backend over XCB (libxcb loaded at runtime).
//!
//! The window is created at root-window size and marked
//! `_NET_WM_STATE_FULLSCREEN` before mapping, so the window manager shows it
//! as a borderless fullscreen window on the current monitor.

use std::ffi::c_void;
use std::ptr;

use atlas_sys::linux::libc::free;
use atlas_sys::linux::xcb::*;

use crate::{Event, Key, MouseButton, PlatformError, SurfaceHandle, WindowDesc};

struct Atoms {
    wm_protocols: xcb_atom_t,
    wm_delete_window: xcb_atom_t,
    net_wm_state: xcb_atom_t,
    net_wm_state_fullscreen: xcb_atom_t,
    net_wm_name: xcb_atom_t,
    net_wm_bypass_compositor: xcb_atom_t,
    utf8_string: xcb_atom_t,
}

pub struct Window {
    xcb: Xcb,
    conn: *mut xcb_connection_t,
    screen: xcb_screen_t,
    window: xcb_window_t,
    cursor: xcb_cursor_t,
    atoms: Atoms,
    width: u32,
    height: u32,
    /// Indexed by X keycode; used to drop auto-repeat and release keys on focus loss.
    keys_down: [bool; 256],
    raw: Vec<xcb_generic_event_t>,
    connection_lost: bool,
    focused: bool,
    /// The game wants relative mouse input (pointer hidden, grabbed, recentered).
    capture_mouse: bool,
    pointer_grabbed: bool,
}

impl Window {
    pub fn new(desc: &WindowDesc<'_>) -> Result<Self, PlatformError> {
        let xcb = Xcb::load().map_err(PlatformError)?;

        let mut screen_num = 0;
        let conn = unsafe { (xcb.xcb_connect)(ptr::null(), &mut screen_num) };
        if conn.is_null() || unsafe { (xcb.xcb_connection_has_error)(conn) } != 0 {
            if !conn.is_null() {
                unsafe { (xcb.xcb_disconnect)(conn) };
            }
            return Err(PlatformError("cannot connect to the X server (is DISPLAY set?)".into()));
        }

        let screen = unsafe {
            let mut it = (xcb.xcb_setup_roots_iterator)((xcb.xcb_get_setup)(conn));
            for _ in 0..screen_num {
                (xcb.xcb_screen_next)(&mut it);
            }
            if it.data.is_null() {
                (xcb.xcb_disconnect)(conn);
                return Err(PlatformError(format!("X screen {screen_num} not found")));
            }
            *it.data
        };

        // From here on `Drop` cleans up whatever was created.
        let mut this = Self {
            xcb,
            conn,
            screen,
            window: 0,
            cursor: 0,
            atoms: Atoms {
                wm_protocols: 0,
                wm_delete_window: 0,
                net_wm_state: 0,
                net_wm_state_fullscreen: 0,
                net_wm_name: 0,
                net_wm_bypass_compositor: 0,
                utf8_string: 0,
            },
            width: screen.width_in_pixels as u32,
            height: screen.height_in_pixels as u32,
            keys_down: [false; 256],
            raw: Vec::with_capacity(64),
            connection_lost: false,
            // Without a window manager there are no focus events; assume focus.
            focused: true,
            capture_mouse: true,
            pointer_grabbed: false,
        };

        let a = this.intern_atoms(&[
            "WM_PROTOCOLS",
            "WM_DELETE_WINDOW",
            "_NET_WM_STATE",
            "_NET_WM_STATE_FULLSCREEN",
            "_NET_WM_NAME",
            "_NET_WM_BYPASS_COMPOSITOR",
            "UTF8_STRING",
        ])?;
        this.atoms = Atoms {
            wm_protocols: a[0],
            wm_delete_window: a[1],
            net_wm_state: a[2],
            net_wm_state_fullscreen: a[3],
            net_wm_name: a[4],
            net_wm_bypass_compositor: a[5],
            utf8_string: a[6],
        };

        this.cursor = this.create_invisible_cursor();
        this.create_window(desc);
        Ok(this)
    }

    /// Size of the presentation surface (the monitor, since we are fullscreen).
    pub fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Relative mouse mode: while focused, the pointer is confined to the
    /// window and re-centered every frame, and only motion deltas are reported.
    pub fn set_mouse_captured(&mut self, captured: bool) {
        self.capture_mouse = captured;
        if !captured {
            self.ungrab_pointer();
        }
    }

    fn center(&self) -> (i16, i16) {
        ((self.width / 2) as i16, (self.height / 2) as i16)
    }

    fn try_grab_pointer(&mut self) {
        let x = &self.xcb;
        let mask = (XCB_EVENT_MASK_BUTTON_PRESS | XCB_EVENT_MASK_BUTTON_RELEASE | XCB_EVENT_MASK_POINTER_MOTION) as u16;
        unsafe {
            let cookie = (x.xcb_grab_pointer)(
                self.conn,
                1,
                self.window,
                mask,
                XCB_GRAB_MODE_ASYNC,
                XCB_GRAB_MODE_ASYNC,
                self.window,
                self.cursor,
                XCB_CURRENT_TIME,
            );
            let reply = (x.xcb_grab_pointer_reply)(self.conn, cookie, ptr::null_mut());
            if !reply.is_null() {
                self.pointer_grabbed = (*reply).status == XCB_GRAB_STATUS_SUCCESS;
                free(reply.cast());
            }
            if self.pointer_grabbed {
                let (cx, cy) = self.center();
                (x.xcb_warp_pointer)(self.conn, 0, self.window, 0, 0, 0, 0, cx, cy);
                (x.xcb_flush)(self.conn);
            }
        }
    }

    fn ungrab_pointer(&mut self) {
        if self.pointer_grabbed {
            unsafe {
                (self.xcb.xcb_ungrab_pointer)(self.conn, XCB_CURRENT_TIME);
                (self.xcb.xcb_flush)(self.conn);
            }
            self.pointer_grabbed = false;
        }
    }

    pub fn surface_handle(&self) -> SurfaceHandle {
        SurfaceHandle::Xcb {
            connection: self.conn.cast::<c_void>(),
            window: self.window,
            visual: self.screen.root_visual,
        }
    }

    /// Drains pending X events and appends translated events to `out`.
    pub fn poll_events(&mut self, out: &mut Vec<Event>) {
        self.raw.clear();
        loop {
            let e = unsafe { (self.xcb.xcb_poll_for_event)(self.conn) };
            if e.is_null() {
                break;
            }
            unsafe {
                self.raw.push(*e);
                free(e.cast());
            }
        }

        if !self.connection_lost && unsafe { (self.xcb.xcb_connection_has_error)(self.conn) } != 0 {
            self.connection_lost = true;
            atlas_core::error!("lost connection to the X server");
            out.push(Event::CloseRequested);
        }

        let (mut mdx, mut mdy) = (0i32, 0i32);
        let mut i = 0;
        while i < self.raw.len() {
            let ev = self.raw[i];
            i += 1;
            match ev.response_type & 0x7f {
                0 => {
                    let err: xcb_generic_error_t = unsafe { cast_event(&ev) };
                    atlas_core::warn!(
                        "X error {} (major {}, minor {}, resource {:#x})",
                        err.error_code,
                        err.major_code,
                        err.minor_code,
                        err.resource_id
                    );
                }
                XCB_KEY_PRESS => {
                    let k: xcb_key_press_event_t = unsafe { cast_event(&ev) };
                    let down = &mut self.keys_down[k.detail as usize];
                    if !*down {
                        *down = true;
                        if let Some(key) = keycode_to_key(k.detail) {
                            out.push(Event::KeyDown(key));
                        }
                    }
                }
                XCB_KEY_RELEASE => {
                    let k: xcb_key_release_event_t = unsafe { cast_event(&ev) };
                    // X reports auto-repeat as a release immediately followed by
                    // a press with the same keycode and timestamp. Drop both.
                    if let Some(next) = self.raw.get(i)
                        && next.response_type & 0x7f == XCB_KEY_PRESS
                    {
                        let n: xcb_key_press_event_t = unsafe { cast_event(next) };
                        if n.detail == k.detail && n.time == k.time {
                            i += 1;
                            continue;
                        }
                    }
                    let down = &mut self.keys_down[k.detail as usize];
                    if *down {
                        *down = false;
                        if let Some(key) = keycode_to_key(k.detail) {
                            out.push(Event::KeyUp(key));
                        }
                    }
                }
                XCB_MOTION_NOTIFY => {
                    let m: xcb_motion_notify_event_t = unsafe { cast_event(&ev) };
                    if self.pointer_grabbed {
                        let (cx, cy) = self.center();
                        mdx += (m.event_x - cx) as i32;
                        mdy += (m.event_y - cy) as i32;
                    }
                }
                XCB_BUTTON_PRESS | XCB_BUTTON_RELEASE => {
                    let b: xcb_button_press_event_t = unsafe { cast_event(&ev) };
                    let down = ev.response_type & 0x7f == XCB_BUTTON_PRESS;
                    match b.detail {
                        4 | 5 if down => out.push(Event::MouseWheel(if b.detail == 4 { 1.0 } else { -1.0 })),
                        4..=7 => {} // wheel release / horizontal scroll
                        n => {
                            let button = match n {
                                1 => MouseButton::Left,
                                2 => MouseButton::Middle,
                                3 => MouseButton::Right,
                                8 => MouseButton::Back,
                                9 => MouseButton::Forward,
                                _ => continue,
                            };
                            out.push(if down { Event::MouseDown(button) } else { Event::MouseUp(button) });
                        }
                    }
                }
                XCB_FOCUS_IN => {
                    let f: xcb_focus_in_event_t = unsafe { cast_event(&ev) };
                    if f.mode != XCB_NOTIFY_MODE_GRAB && f.mode != XCB_NOTIFY_MODE_UNGRAB {
                        self.focused = true;
                        out.push(Event::FocusGained);
                    }
                }
                XCB_FOCUS_OUT => {
                    let f: xcb_focus_out_event_t = unsafe { cast_event(&ev) };
                    if f.mode != XCB_NOTIFY_MODE_GRAB && f.mode != XCB_NOTIFY_MODE_UNGRAB {
                        self.focused = false;
                        self.ungrab_pointer();
                        self.release_all_keys(out);
                        out.push(Event::FocusLost);
                    }
                }
                XCB_CONFIGURE_NOTIFY => {
                    let c: xcb_configure_notify_event_t = unsafe { cast_event(&ev) };
                    let (w, h) = (c.width as u32, c.height as u32);
                    if c.window == self.window && (w, h) != (self.width, self.height) {
                        self.width = w;
                        self.height = h;
                        out.push(Event::SurfaceResized { width: w, height: h });
                    }
                }
                XCB_CLIENT_MESSAGE => {
                    let m: xcb_client_message_event_t = unsafe { cast_event(&ev) };
                    if m.type_ == self.atoms.wm_protocols && m.data32[0] == self.atoms.wm_delete_window {
                        out.push(Event::CloseRequested);
                    }
                }
                _ => {}
            }
        }

        if self.capture_mouse && self.focused && !self.pointer_grabbed && !self.connection_lost {
            self.try_grab_pointer();
        }
        if mdx != 0 || mdy != 0 {
            out.push(Event::MouseMotion { dx: mdx as f32, dy: mdy as f32 });
            let (cx, cy) = self.center();
            unsafe {
                (self.xcb.xcb_warp_pointer)(self.conn, 0, self.window, 0, 0, 0, 0, cx, cy);
                (self.xcb.xcb_flush)(self.conn);
            }
        }
    }

    fn release_all_keys(&mut self, out: &mut Vec<Event>) {
        for (code, down) in self.keys_down.iter_mut().enumerate() {
            if std::mem::take(down)
                && let Some(key) = keycode_to_key(code as u8)
            {
                out.push(Event::KeyUp(key));
            }
        }
    }

    fn intern_atoms(&self, names: &[&str]) -> Result<Vec<xcb_atom_t>, PlatformError> {
        let x = &self.xcb;
        // Send every request first, then collect replies: one round trip total.
        let cookies: Vec<_> = names
            .iter()
            .map(|n| unsafe { (x.xcb_intern_atom)(self.conn, 0, n.len() as u16, n.as_ptr().cast()) })
            .collect();
        let mut atoms = Vec::with_capacity(names.len());
        for (cookie, name) in cookies.into_iter().zip(names) {
            let reply = unsafe { (x.xcb_intern_atom_reply)(self.conn, cookie, ptr::null_mut()) };
            if reply.is_null() {
                return Err(PlatformError(format!("failed to intern X atom {name}")));
            }
            unsafe {
                atoms.push((*reply).atom);
                free(reply.cast());
            }
        }
        Ok(atoms)
    }

    /// A 1x1 cursor whose mask is fully transparent.
    fn create_invisible_cursor(&self) -> xcb_cursor_t {
        let x = &self.xcb;
        unsafe {
            let pixmap = (x.xcb_generate_id)(self.conn);
            (x.xcb_create_pixmap)(self.conn, 1, pixmap, self.screen.root, 1, 1);
            // Pixmap contents are undefined after creation; clear to 0.
            let gc = (x.xcb_generate_id)(self.conn);
            let values = [0u32];
            (x.xcb_create_gc)(self.conn, gc, pixmap, XCB_GC_FOREGROUND, values.as_ptr().cast());
            let rect = xcb_rectangle_t { x: 0, y: 0, width: 1, height: 1 };
            (x.xcb_poly_fill_rectangle)(self.conn, pixmap, gc, 1, &rect);
            (x.xcb_free_gc)(self.conn, gc);

            let cursor = (x.xcb_generate_id)(self.conn);
            (x.xcb_create_cursor)(self.conn, cursor, pixmap, pixmap, 0, 0, 0, 0, 0, 0, 0, 0);
            (x.xcb_free_pixmap)(self.conn, pixmap);
            cursor
        }
    }

    fn create_window(&mut self, desc: &WindowDesc<'_>) {
        let x = &self.xcb;
        let c = self.conn;
        let s = &self.screen;
        unsafe {
            self.window = (x.xcb_generate_id)(c);
            // Values must be in ascending order of their mask bits.
            let values = [
                s.black_pixel,
                XCB_EVENT_MASK_KEY_PRESS
                    | XCB_EVENT_MASK_KEY_RELEASE
                    | XCB_EVENT_MASK_BUTTON_PRESS
                    | XCB_EVENT_MASK_BUTTON_RELEASE
                    | XCB_EVENT_MASK_POINTER_MOTION
                    | XCB_EVENT_MASK_STRUCTURE_NOTIFY
                    | XCB_EVENT_MASK_FOCUS_CHANGE,
                self.cursor,
            ];
            (x.xcb_create_window)(
                c,
                XCB_COPY_FROM_PARENT,
                self.window,
                s.root,
                0,
                0,
                s.width_in_pixels,
                s.height_in_pixels,
                0,
                XCB_WINDOW_CLASS_INPUT_OUTPUT,
                s.root_visual,
                XCB_CW_BACK_PIXEL | XCB_CW_EVENT_MASK | XCB_CW_CURSOR,
                values.as_ptr().cast(),
            );

            let w = self.window;
            let a = &self.atoms;
            let set = |prop, ty, format: u8, len: usize, data: *const c_void| {
                (x.xcb_change_property)(c, XCB_PROP_MODE_REPLACE, w, prop, ty, format, len as u32, data);
            };

            set(XCB_ATOM_WM_NAME, XCB_ATOM_STRING, 8, desc.title.len(), desc.title.as_ptr().cast());
            set(a.net_wm_name, a.utf8_string, 8, desc.title.len(), desc.title.as_ptr().cast());
            // WM_CLASS is "instance\0class\0".
            let class = format!("{0}\0{0}\0", desc.class);
            set(XCB_ATOM_WM_CLASS, XCB_ATOM_STRING, 8, class.len(), class.as_ptr().cast());

            let protocols = [a.wm_delete_window];
            set(a.wm_protocols, XCB_ATOM_ATOM, 32, 1, protocols.as_ptr().cast());

            // Setting _NET_WM_STATE before mapping is how EWMH requests initial state.
            let state = [a.net_wm_state_fullscreen];
            set(a.net_wm_state, XCB_ATOM_ATOM, 32, 1, state.as_ptr().cast());

            // Ask compositors to unredirect us (direct scanout, less latency).
            let bypass = [1u32];
            set(a.net_wm_bypass_compositor, XCB_ATOM_CARDINAL, 32, 1, bypass.as_ptr().cast());

            (x.xcb_map_window)(c, w);
            (x.xcb_flush)(c);
        }
    }
}

impl Drop for Window {
    fn drop(&mut self) {
        let x = &self.xcb;
        unsafe {
            if self.window != 0 {
                (x.xcb_destroy_window)(self.conn, self.window);
            }
            if self.cursor != 0 {
                (x.xcb_free_cursor)(self.conn, self.cursor);
            }
            (x.xcb_flush)(self.conn);
            (x.xcb_disconnect)(self.conn);
        }
    }
}

/// X keycodes are evdev codes offset by 8.
fn keycode_to_key(keycode: u8) -> Option<Key> {
    keycode.checked_sub(8).and_then(|c| Key::from_evdev(c as u16))
}

/// Reinterprets a generic event as a specific event struct.
///
/// # Safety
/// `T` must be one of the XCB core event structs (all ≤ 32 bytes, POD).
unsafe fn cast_event<T: Copy>(ev: &xcb_generic_event_t) -> T {
    const { assert!(size_of::<T>() <= size_of::<xcb_generic_event_t>()) };
    unsafe { std::mem::transmute_copy(ev) }
}

//! XCB core protocol subset, transcribed from `xcb/xproto.h`.
//!
//! libxcb is loaded at runtime via [`Xcb::load`]; struct layouts must match
//! the C headers exactly.

#![allow(non_camel_case_types)]

use std::ffi::{c_char, c_int, c_uint, c_void};

#[repr(C)]
pub struct xcb_connection_t {
    _opaque: [u8; 0],
}

#[repr(C)]
pub struct xcb_setup_t {
    _opaque: [u8; 0],
}

pub type xcb_window_t = u32;
pub type xcb_atom_t = u32;
pub type xcb_visualid_t = u32;
pub type xcb_pixmap_t = u32;
pub type xcb_cursor_t = u32;
pub type xcb_timestamp_t = u32;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct xcb_screen_t {
    pub root: xcb_window_t,
    pub default_colormap: u32,
    pub white_pixel: u32,
    pub black_pixel: u32,
    pub current_input_masks: u32,
    pub width_in_pixels: u16,
    pub height_in_pixels: u16,
    pub width_in_millimeters: u16,
    pub height_in_millimeters: u16,
    pub min_installed_maps: u16,
    pub max_installed_maps: u16,
    pub root_visual: xcb_visualid_t,
    pub backing_stores: u8,
    pub save_unders: u8,
    pub root_depth: u8,
    pub allowed_depths_len: u8,
}

#[repr(C)]
pub struct xcb_screen_iterator_t {
    pub data: *mut xcb_screen_t,
    pub rem: c_int,
    pub index: c_int,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct xcb_void_cookie_t {
    pub sequence: c_uint,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct xcb_intern_atom_cookie_t {
    pub sequence: c_uint,
}

#[repr(C)]
pub struct xcb_intern_atom_reply_t {
    pub response_type: u8,
    pub pad0: u8,
    pub sequence: u16,
    pub length: u32,
    pub atom: xcb_atom_t,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct xcb_generic_error_t {
    pub response_type: u8,
    pub error_code: u8,
    pub sequence: u16,
    pub resource_id: u32,
    pub minor_code: u16,
    pub major_code: u8,
    pub pad0: u8,
    pub pad: [u32; 5],
    pub full_sequence: u32,
}

/// Every core event is 32 bytes on the wire; libxcb appends `full_sequence`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct xcb_generic_event_t {
    pub response_type: u8,
    pub pad0: u8,
    pub sequence: u16,
    pub pad: [u32; 7],
    pub full_sequence: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct xcb_key_press_event_t {
    pub response_type: u8,
    pub detail: u8, // keycode
    pub sequence: u16,
    pub time: xcb_timestamp_t,
    pub root: xcb_window_t,
    pub event: xcb_window_t,
    pub child: xcb_window_t,
    pub root_x: i16,
    pub root_y: i16,
    pub event_x: i16,
    pub event_y: i16,
    pub state: u16,
    pub same_screen: u8,
    pub pad0: u8,
}
pub type xcb_key_release_event_t = xcb_key_press_event_t;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct xcb_configure_notify_event_t {
    pub response_type: u8,
    pub pad0: u8,
    pub sequence: u16,
    pub event: xcb_window_t,
    pub window: xcb_window_t,
    pub above_sibling: xcb_window_t,
    pub x: i16,
    pub y: i16,
    pub width: u16,
    pub height: u16,
    pub border_width: u16,
    pub override_redirect: u8,
    pub pad1: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct xcb_client_message_event_t {
    pub response_type: u8,
    pub format: u8,
    pub sequence: u16,
    pub window: xcb_window_t,
    pub type_: xcb_atom_t,
    pub data32: [u32; 5],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct xcb_focus_in_event_t {
    pub response_type: u8,
    pub detail: u8,
    pub sequence: u16,
    pub event: xcb_window_t,
    pub mode: u8,
    pub pad0: [u8; 3],
}
pub type xcb_focus_out_event_t = xcb_focus_in_event_t;

pub const XCB_NOTIFY_MODE_GRAB: u8 = 1;
pub const XCB_NOTIFY_MODE_UNGRAB: u8 = 2;

pub type xcb_button_press_event_t = xcb_key_press_event_t;
pub type xcb_motion_notify_event_t = xcb_key_press_event_t;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct xcb_grab_pointer_cookie_t {
    pub sequence: c_uint,
}

#[repr(C)]
pub struct xcb_grab_pointer_reply_t {
    pub response_type: u8,
    pub status: u8,
    pub sequence: u16,
    pub length: u32,
}

pub const XCB_GRAB_MODE_ASYNC: u8 = 1;
pub const XCB_GRAB_STATUS_SUCCESS: u8 = 0;
pub const XCB_CURRENT_TIME: u32 = 0;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct xcb_rectangle_t {
    pub x: i16,
    pub y: i16,
    pub width: u16,
    pub height: u16,
}

pub type xcb_gcontext_t = u32;
pub const XCB_GC_FOREGROUND: u32 = 1 << 2;

// Event codes (response_type & 0x7f).
pub const XCB_KEY_PRESS: u8 = 2;
pub const XCB_KEY_RELEASE: u8 = 3;
pub const XCB_BUTTON_PRESS: u8 = 4;
pub const XCB_BUTTON_RELEASE: u8 = 5;
pub const XCB_MOTION_NOTIFY: u8 = 6;
pub const XCB_FOCUS_IN: u8 = 9;
pub const XCB_FOCUS_OUT: u8 = 10;
pub const XCB_EXPOSE: u8 = 12;
pub const XCB_DESTROY_NOTIFY: u8 = 17;
pub const XCB_UNMAP_NOTIFY: u8 = 18;
pub const XCB_MAP_NOTIFY: u8 = 19;
pub const XCB_CONFIGURE_NOTIFY: u8 = 22;
pub const XCB_CLIENT_MESSAGE: u8 = 33;

// Window class / attributes.
pub const XCB_COPY_FROM_PARENT: u8 = 0;
pub const XCB_WINDOW_CLASS_INPUT_OUTPUT: u16 = 1;
pub const XCB_CW_BACK_PIXEL: u32 = 1 << 1;
pub const XCB_CW_EVENT_MASK: u32 = 1 << 11;
pub const XCB_CW_CURSOR: u32 = 1 << 14;

pub const XCB_EVENT_MASK_KEY_PRESS: u32 = 1 << 0;
pub const XCB_EVENT_MASK_KEY_RELEASE: u32 = 1 << 1;
pub const XCB_EVENT_MASK_BUTTON_PRESS: u32 = 1 << 2;
pub const XCB_EVENT_MASK_BUTTON_RELEASE: u32 = 1 << 3;
pub const XCB_EVENT_MASK_POINTER_MOTION: u32 = 1 << 6;
pub const XCB_EVENT_MASK_EXPOSURE: u32 = 1 << 15;
pub const XCB_EVENT_MASK_STRUCTURE_NOTIFY: u32 = 1 << 17;
pub const XCB_EVENT_MASK_FOCUS_CHANGE: u32 = 1 << 21;

pub const XCB_PROP_MODE_REPLACE: u8 = 0;

// Predefined atoms.
pub const XCB_ATOM_ATOM: xcb_atom_t = 4;
pub const XCB_ATOM_CARDINAL: xcb_atom_t = 6;
pub const XCB_ATOM_STRING: xcb_atom_t = 31;
pub const XCB_ATOM_WM_NAME: xcb_atom_t = 39;
pub const XCB_ATOM_WM_CLASS: xcb_atom_t = 67;

crate::dyn_api! {
    /// Function table for `libxcb.so.1`.
    pub struct Xcb from ["libxcb.so.1", "libxcb.so"] {
        fn xcb_connect(displayname: *const c_char, screenp: *mut c_int) -> *mut xcb_connection_t;
        fn xcb_disconnect(c: *mut xcb_connection_t);
        fn xcb_connection_has_error(c: *mut xcb_connection_t) -> c_int;
        fn xcb_get_setup(c: *mut xcb_connection_t) -> *const xcb_setup_t;
        fn xcb_setup_roots_iterator(r: *const xcb_setup_t) -> xcb_screen_iterator_t;
        fn xcb_screen_next(i: *mut xcb_screen_iterator_t);
        fn xcb_generate_id(c: *mut xcb_connection_t) -> u32;
        fn xcb_flush(c: *mut xcb_connection_t) -> c_int;
        fn xcb_poll_for_event(c: *mut xcb_connection_t) -> *mut xcb_generic_event_t;
        fn xcb_create_window(
            c: *mut xcb_connection_t,
            depth: u8,
            wid: xcb_window_t,
            parent: xcb_window_t,
            x: i16,
            y: i16,
            width: u16,
            height: u16,
            border_width: u16,
            class: u16,
            visual: xcb_visualid_t,
            value_mask: u32,
            value_list: *const c_void,
        ) -> xcb_void_cookie_t;
        fn xcb_destroy_window(c: *mut xcb_connection_t, window: xcb_window_t) -> xcb_void_cookie_t;
        fn xcb_map_window(c: *mut xcb_connection_t, window: xcb_window_t) -> xcb_void_cookie_t;
        fn xcb_change_property(
            c: *mut xcb_connection_t,
            mode: u8,
            window: xcb_window_t,
            property: xcb_atom_t,
            type_: xcb_atom_t,
            format: u8,
            data_len: u32,
            data: *const c_void,
        ) -> xcb_void_cookie_t;
        fn xcb_intern_atom(
            c: *mut xcb_connection_t,
            only_if_exists: u8,
            name_len: u16,
            name: *const c_char,
        ) -> xcb_intern_atom_cookie_t;
        fn xcb_intern_atom_reply(
            c: *mut xcb_connection_t,
            cookie: xcb_intern_atom_cookie_t,
            e: *mut *mut xcb_generic_error_t,
        ) -> *mut xcb_intern_atom_reply_t;
        fn xcb_create_pixmap(
            c: *mut xcb_connection_t,
            depth: u8,
            pid: xcb_pixmap_t,
            drawable: u32,
            width: u16,
            height: u16,
        ) -> xcb_void_cookie_t;
        fn xcb_free_pixmap(c: *mut xcb_connection_t, pixmap: xcb_pixmap_t) -> xcb_void_cookie_t;
        fn xcb_create_cursor(
            c: *mut xcb_connection_t,
            cid: xcb_cursor_t,
            source: xcb_pixmap_t,
            mask: xcb_pixmap_t,
            fore_red: u16,
            fore_green: u16,
            fore_blue: u16,
            back_red: u16,
            back_green: u16,
            back_blue: u16,
            x: u16,
            y: u16,
        ) -> xcb_void_cookie_t;
        fn xcb_create_gc(
            c: *mut xcb_connection_t,
            cid: xcb_gcontext_t,
            drawable: u32,
            value_mask: u32,
            value_list: *const c_void,
        ) -> xcb_void_cookie_t;
        fn xcb_free_gc(c: *mut xcb_connection_t, gc: xcb_gcontext_t) -> xcb_void_cookie_t;
        fn xcb_poly_fill_rectangle(
            c: *mut xcb_connection_t,
            drawable: u32,
            gc: xcb_gcontext_t,
            rectangles_len: u32,
            rectangles: *const xcb_rectangle_t,
        ) -> xcb_void_cookie_t;
        fn xcb_grab_pointer(
            c: *mut xcb_connection_t,
            owner_events: u8,
            grab_window: xcb_window_t,
            event_mask: u16,
            pointer_mode: u8,
            keyboard_mode: u8,
            confine_to: xcb_window_t,
            cursor: xcb_cursor_t,
            time: xcb_timestamp_t,
        ) -> xcb_grab_pointer_cookie_t;
        fn xcb_grab_pointer_reply(
            c: *mut xcb_connection_t,
            cookie: xcb_grab_pointer_cookie_t,
            e: *mut *mut xcb_generic_error_t,
        ) -> *mut xcb_grab_pointer_reply_t;
        fn xcb_ungrab_pointer(c: *mut xcb_connection_t, time: xcb_timestamp_t) -> xcb_void_cookie_t;
        fn xcb_warp_pointer(
            c: *mut xcb_connection_t,
            src_window: xcb_window_t,
            dst_window: xcb_window_t,
            src_x: i16,
            src_y: i16,
            src_width: u16,
            src_height: u16,
            dst_x: i16,
            dst_y: i16,
        ) -> xcb_void_cookie_t;
        fn xcb_free_cursor(c: *mut xcb_connection_t, cursor: xcb_cursor_t) -> xcb_void_cookie_t;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Sizes from the C headers (x86_64).
    #[test]
    fn layouts_match_c() {
        assert_eq!(size_of::<xcb_screen_t>(), 40);
        assert_eq!(size_of::<xcb_generic_event_t>(), 36);
        assert_eq!(size_of::<xcb_key_press_event_t>(), 32);
        assert_eq!(size_of::<xcb_configure_notify_event_t>(), 28);
        assert_eq!(size_of::<xcb_client_message_event_t>(), 32);
        assert_eq!(size_of::<xcb_intern_atom_reply_t>(), 12);
        assert_eq!(size_of::<xcb_generic_error_t>(), 36);
        assert_eq!(size_of::<xcb_focus_in_event_t>(), 12);
        assert_eq!(size_of::<xcb_rectangle_t>(), 8);
    }
}

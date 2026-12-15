//! Win32 declarations. Only what DynLib needs so far; the Win32 window
//! backend will add user32 here.

#![allow(non_snake_case)]

pub mod kernel32 {
    use std::ffi::{c_char, c_int, c_void};

    #[link(name = "kernel32")]
    unsafe extern "system" {
        pub fn LoadLibraryW(name: *const u16) -> *mut c_void;
        pub fn GetProcAddress(module: *mut c_void, name: *const c_char) -> *mut c_void;
        pub fn FreeLibrary(module: *mut c_void) -> c_int;
        pub fn GetLastError() -> u32;
    }
}

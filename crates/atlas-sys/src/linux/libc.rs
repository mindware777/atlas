//! The handful of libc symbols we need. std already links libc, so these are
//! plain `extern` declarations — no `libc` crate.

use std::ffi::{c_char, c_int, c_void};

pub const RTLD_NOW: c_int = 2;
pub const RTLD_LOCAL: c_int = 0;

unsafe extern "C" {
    pub fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    pub fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    pub fn dlclose(handle: *mut c_void) -> c_int;
    pub fn dlerror() -> *mut c_char;
    pub fn free(ptr: *mut c_void);
}

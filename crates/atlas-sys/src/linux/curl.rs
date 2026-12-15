//! libcurl (`libcurl.so.4`), loaded at runtime, for HTTP(S) downloads.
//! Only the "easy" interface. `curl_easy_setopt` / `curl_easy_getinfo`
//! are C variadics, so this table is written out by hand rather than with
//! `dyn_api!`.

use std::ffi::{c_char, c_int, c_long, c_void};

use crate::DynLib;

/// Opaque `CURL`.
pub type Curl = c_void;
pub type CurlCode = c_int;

pub const CURLE_OK: CurlCode = 0;
pub const CURL_GLOBAL_DEFAULT: c_long = 3;

// Option ids (`CURLOPTTYPE_*` base + number), from curl.h.
pub const CURLOPT_WRITEDATA: c_int = 10001;
pub const CURLOPT_URL: c_int = 10002;
pub const CURLOPT_ERRORBUFFER: c_int = 10010;
pub const CURLOPT_USERAGENT: c_int = 10018;
pub const CURLOPT_XFERINFODATA: c_int = 10057;
pub const CURLOPT_WRITEFUNCTION: c_int = 20011;
pub const CURLOPT_XFERINFOFUNCTION: c_int = 20219;
pub const CURLOPT_LOW_SPEED_LIMIT: c_int = 19;
pub const CURLOPT_LOW_SPEED_TIME: c_int = 20;
pub const CURLOPT_NOPROGRESS: c_int = 43;
pub const CURLOPT_FAILONERROR: c_int = 45;
pub const CURLOPT_FOLLOWLOCATION: c_int = 52;
pub const CURLOPT_MAXREDIRS: c_int = 68;
pub const CURLOPT_CONNECTTIMEOUT: c_int = 78;
pub const CURLOPT_NOSIGNAL: c_int = 99;
pub const CURLINFO_RESPONSE_CODE: c_int = 0x20_0000 + 2;
pub const CURL_ERROR_SIZE: usize = 256;

/// `size_t write(char *ptr, size_t size, size_t nmemb, void *userdata)`
pub type WriteFn = unsafe extern "C" fn(*const c_char, usize, usize, *mut c_void) -> usize;
/// `int xferinfo(void *p, curl_off_t dltotal, curl_off_t dlnow, curl_off_t ultotal, curl_off_t ulnow)`
pub type XferInfoFn = unsafe extern "C" fn(*mut c_void, i64, i64, i64, i64) -> c_int;

#[allow(non_snake_case)]
pub struct LibCurl {
    pub curl_global_init: unsafe extern "C" fn(c_long) -> CurlCode,
    pub curl_easy_init: unsafe extern "C" fn() -> *mut Curl,
    pub curl_easy_setopt: unsafe extern "C" fn(*mut Curl, c_int, ...) -> CurlCode,
    pub curl_easy_getinfo: unsafe extern "C" fn(*mut Curl, c_int, ...) -> CurlCode,
    pub curl_easy_perform: unsafe extern "C" fn(*mut Curl) -> CurlCode,
    pub curl_easy_cleanup: unsafe extern "C" fn(*mut Curl),
    pub curl_easy_strerror: unsafe extern "C" fn(CurlCode) -> *const c_char,
    _lib: DynLib,
}

impl LibCurl {
    pub fn load() -> Result<Self, String> {
        let lib = DynLib::open(&["libcurl.so.4", "libcurl-gnutls.so.4", "libcurl.so"])?;
        let missing = |n: &str| format!("{}: missing symbol `{n}`", lib.name());
        // SAFETY: signatures transcribed from curl/curl.h and curl/easy.h.
        unsafe {
            Ok(Self {
                curl_global_init: lib.sym("curl_global_init\0").ok_or_else(|| missing("curl_global_init"))?,
                curl_easy_init: lib.sym("curl_easy_init\0").ok_or_else(|| missing("curl_easy_init"))?,
                curl_easy_setopt: lib.sym("curl_easy_setopt\0").ok_or_else(|| missing("curl_easy_setopt"))?,
                curl_easy_getinfo: lib.sym("curl_easy_getinfo\0").ok_or_else(|| missing("curl_easy_getinfo"))?,
                curl_easy_perform: lib.sym("curl_easy_perform\0").ok_or_else(|| missing("curl_easy_perform"))?,
                curl_easy_cleanup: lib.sym("curl_easy_cleanup\0").ok_or_else(|| missing("curl_easy_cleanup"))?,
                curl_easy_strerror: lib.sym("curl_easy_strerror\0").ok_or_else(|| missing("curl_easy_strerror"))?,
                _lib: lib,
            })
        }
    }
}

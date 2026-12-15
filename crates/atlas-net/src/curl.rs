//! HTTP(S) through libcurl's easy interface.

use std::ffi::{CStr, c_char, c_int, c_long, c_void};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

use atlas_sys::linux::curl::*;

use crate::{MAX_SIZE, USER_AGENT};

fn lib() -> Result<&'static LibCurl, String> {
    static LIB: OnceLock<Result<LibCurl, String>> = OnceLock::new();
    LIB.get_or_init(|| {
        let l = LibCurl::load()?;
        // SAFETY: called once, before any other curl call.
        let rc = unsafe { (l.curl_global_init)(CURL_GLOBAL_DEFAULT) };
        if rc != CURLE_OK {
            return Err(format!("curl_global_init failed ({rc})"));
        }
        Ok(l)
    })
    .as_ref()
    .map_err(|e| format!("libcurl unavailable: {e}"))
}

struct Sink<'a> {
    data: Vec<u8>,
    total: Option<u64>,
    cancel: &'a AtomicBool,
    progress: &'a mut dyn FnMut(u64, Option<u64>),
    too_big: bool,
}

unsafe extern "C" fn write_cb(ptr: *const c_char, size: usize, n: usize, user: *mut c_void) -> usize {
    // SAFETY: `user` is the `Sink` passed as CURLOPT_WRITEDATA, alive for
    // the whole perform; `ptr` holds `size * n` bytes.
    let sink = unsafe { &mut *(user as *mut Sink) };
    let len = size * n;
    if sink.cancel.load(Ordering::Relaxed) {
        return 0;
    }
    if (sink.data.len() + len) as u64 > MAX_SIZE {
        sink.too_big = true;
        return 0;
    }
    sink.data.extend_from_slice(unsafe { std::slice::from_raw_parts(ptr as *const u8, len) });
    (sink.progress)(sink.data.len() as u64, sink.total);
    len
}

unsafe extern "C" fn xfer_cb(user: *mut c_void, dltotal: i64, _dlnow: i64, _: i64, _: i64) -> c_int {
    // SAFETY: as above (CURLOPT_XFERINFODATA).
    let sink = unsafe { &mut *(user as *mut Sink) };
    if dltotal > 0 {
        sink.total = Some(dltotal as u64);
    }
    sink.cancel.load(Ordering::Relaxed) as c_int
}

pub fn fetch(url: &str, cancel: &AtomicBool, progress: &mut dyn FnMut(u64, Option<u64>)) -> Result<Vec<u8>, String> {
    let l = lib()?;
    let url_c = std::ffi::CString::new(url).map_err(|_| "URL contains NUL".to_string())?;
    let agent = std::ffi::CString::new(USER_AGENT).expect("agent");
    let mut errbuf = [0 as c_char; CURL_ERROR_SIZE];
    let mut sink = Sink { data: Vec::new(), total: None, cancel, progress, too_big: false };
    // SAFETY: standard easy-handle lifecycle; every pointer passed to curl
    // (strings, buffer, sink) outlives `curl_easy_perform`, and the option
    // value types match curl.h (long / pointer / function pointer).
    unsafe {
        let h = (l.curl_easy_init)();
        if h.is_null() {
            return Err("curl_easy_init failed".into());
        }
        let set = l.curl_easy_setopt;
        set(h, CURLOPT_URL, url_c.as_ptr());
        set(h, CURLOPT_USERAGENT, agent.as_ptr());
        set(h, CURLOPT_ERRORBUFFER, errbuf.as_mut_ptr());
        set(h, CURLOPT_FOLLOWLOCATION, 1 as c_long);
        set(h, CURLOPT_MAXREDIRS, 5 as c_long);
        set(h, CURLOPT_FAILONERROR, 1 as c_long);
        set(h, CURLOPT_NOSIGNAL, 1 as c_long);
        set(h, CURLOPT_CONNECTTIMEOUT, 15 as c_long);
        set(h, CURLOPT_LOW_SPEED_LIMIT, 1 as c_long);
        set(h, CURLOPT_LOW_SPEED_TIME, 30 as c_long);
        set(h, CURLOPT_WRITEFUNCTION, write_cb as WriteFn);
        set(h, CURLOPT_WRITEDATA, &mut sink as *mut Sink as *mut c_void);
        set(h, CURLOPT_NOPROGRESS, 0 as c_long);
        set(h, CURLOPT_XFERINFOFUNCTION, xfer_cb as XferInfoFn);
        set(h, CURLOPT_XFERINFODATA, &mut sink as *mut Sink as *mut c_void);
        let rc = (l.curl_easy_perform)(h);
        let mut status: c_long = 0;
        (l.curl_easy_getinfo)(h, CURLINFO_RESPONSE_CODE, &mut status as *mut c_long);
        (l.curl_easy_cleanup)(h);
        if rc != CURLE_OK {
            if sink.too_big {
                return Err(format!("larger than {} MiB", MAX_SIZE >> 20));
            }
            if cancel.load(Ordering::Relaxed) {
                return Err("cancelled".into());
            }
            let detail = CStr::from_ptr(errbuf.as_ptr()).to_string_lossy().into_owned();
            let detail = if detail.is_empty() { CStr::from_ptr((l.curl_easy_strerror)(rc)).to_string_lossy().into_owned() } else { detail };
            return Err(if status >= 400 { format!("HTTP {status}: {detail}") } else { detail });
        }
    }
    Ok(sink.data)
}

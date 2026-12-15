//! HTTP(S) through WinHTTP (synchronous mode, on the download thread).

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};

use windows::Win32::Networking::WinHttp::*;
use windows::core::PCWSTR;

use crate::{MAX_SIZE, USER_AGENT};

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(Some(0)).collect()
}

struct Handle(*mut c_void);

impl Drop for Handle {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: a handle returned by WinHttpOpen/Connect/OpenRequest.
            unsafe {
                let _ = WinHttpCloseHandle(self.0);
            }
        }
    }
}

fn check(h: *mut c_void, what: &str) -> Result<Handle, String> {
    if h.is_null() { Err(format!("{what} failed: {}", windows::core::Error::from_thread())) } else { Ok(Handle(h)) }
}

pub fn fetch(url: &str, cancel: &AtomicBool, progress: &mut dyn FnMut(u64, Option<u64>)) -> Result<Vec<u8>, String> {
    let wurl = wide(url);
    let mut host = vec![0u16; 256];
    let mut path = vec![0u16; 2048];
    let mut parts = URL_COMPONENTS {
        dwStructSize: size_of::<URL_COMPONENTS>() as u32,
        lpszHostName: windows::core::PWSTR(host.as_mut_ptr()),
        dwHostNameLength: host.len() as u32,
        lpszUrlPath: windows::core::PWSTR(path.as_mut_ptr()),
        dwUrlPathLength: path.len() as u32,
        ..Default::default()
    };
    // SAFETY: the buffers outlive the calls; every handle is closed by
    // `Handle` on all paths.
    unsafe {
        WinHttpCrackUrl(&wurl[..wurl.len() - 1], 0, &mut parts).map_err(|e| format!("bad URL `{url}`: {e}"))?;
        let secure = parts.nScheme == WINHTTP_INTERNET_SCHEME_HTTPS;
        let agent = wide(USER_AGENT);
        let session = check(WinHttpOpen(PCWSTR(agent.as_ptr()), WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY, PCWSTR::null(), PCWSTR::null(), 0), "WinHttpOpen")?;
        let connect = check(WinHttpConnect(session.0, PCWSTR(host.as_ptr()), parts.nPort, 0), "WinHttpConnect")?;
        let verb = wide("GET");
        let flags = if secure { WINHTTP_FLAG_SECURE } else { WINHTTP_OPEN_REQUEST_FLAGS(0) };
        let request = check(WinHttpOpenRequest(connect.0, PCWSTR(verb.as_ptr()), PCWSTR(path.as_ptr()), PCWSTR::null(), PCWSTR::null(), std::ptr::null(), flags), "WinHttpOpenRequest")?;
        WinHttpSendRequest(request.0, None, None, 0, 0, 0).map_err(|e| format!("send: {e}"))?;
        WinHttpReceiveResponse(request.0, std::ptr::null_mut()).map_err(|e| format!("response: {e}"))?;
        let query_u32 = |level: u32| -> Option<u32> {
            let mut v = 0u32;
            let mut len = 4u32;
            WinHttpQueryHeaders(request.0, level | WINHTTP_QUERY_FLAG_NUMBER, PCWSTR::null(), Some(&mut v as *mut u32 as *mut c_void), &mut len, std::ptr::null_mut()).ok().map(|_| v)
        };
        let status = query_u32(WINHTTP_QUERY_STATUS_CODE).unwrap_or(0);
        if status >= 400 {
            return Err(format!("HTTP {status}"));
        }
        let total = query_u32(WINHTTP_QUERY_CONTENT_LENGTH).map(u64::from);
        let mut data = Vec::new();
        let mut buf = vec![0u8; 64 * 1024];
        loop {
            if cancel.load(Ordering::Relaxed) {
                return Err("cancelled".into());
            }
            let mut read = 0u32;
            WinHttpReadData(request.0, buf.as_mut_ptr() as *mut c_void, buf.len() as u32, &mut read).map_err(|e| format!("read: {e}"))?;
            if read == 0 {
                break;
            }
            data.extend_from_slice(&buf[..read as usize]);
            if data.len() as u64 > MAX_SIZE {
                return Err(format!("larger than {} MiB", MAX_SIZE >> 20));
            }
            progress(data.len() as u64, total);
        }
        Ok(data)
    }
}

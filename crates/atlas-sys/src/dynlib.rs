use std::ffi::{CStr, c_void};
use std::ptr::NonNull;

/// A shared library loaded at runtime. Closed on drop.
pub struct DynLib {
    handle: NonNull<c_void>,
    name: String,
}

// SAFETY: library handles are process-global; dlsym/GetProcAddress are thread-safe.
unsafe impl Send for DynLib {}
unsafe impl Sync for DynLib {}

impl DynLib {
    /// Tries each candidate name in order and returns the first that loads.
    pub fn open(candidates: &[&str]) -> Result<Self, String> {
        let mut errors = Vec::new();
        for &name in candidates {
            match imp::open(name) {
                Ok(handle) => return Ok(Self { handle, name: name.to_owned() }),
                Err(e) => errors.push(e),
            }
        }
        Err(format!("could not load any of {candidates:?}: {}", errors.join("; ")))
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn raw_sym(&self, name: &CStr) -> Option<NonNull<c_void>> {
        imp::sym(self.handle, name)
    }

    /// Resolves `name` (which must be NUL-terminated) as a value of type `T`.
    ///
    /// # Safety
    /// `T` must be a function pointer (or pointer) type matching the symbol.
    pub unsafe fn sym<T: Copy>(&self, name: &str) -> Option<T> {
        assert_eq!(size_of::<T>(), size_of::<*mut c_void>(), "DynLib::sym: T must be pointer-sized");
        let name = CStr::from_bytes_with_nul(name.as_bytes()).expect("symbol name must be NUL-terminated");
        let p = self.raw_sym(name)?;
        Some(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&p.as_ptr()) })
    }
}

impl Drop for DynLib {
    fn drop(&mut self) {
        imp::close(self.handle);
    }
}

#[cfg(target_os = "linux")]
mod imp {
    use crate::linux::libc::{RTLD_LOCAL, RTLD_NOW, dlclose, dlerror, dlopen, dlsym};
    use std::ffi::{CStr, CString, c_void};
    use std::ptr::NonNull;

    pub fn open(name: &str) -> Result<NonNull<c_void>, String> {
        let c = CString::new(name).map_err(|_| format!("{name}: invalid name"))?;
        let h = unsafe { dlopen(c.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
        NonNull::new(h).ok_or_else(|| {
            let e = unsafe { dlerror() };
            if e.is_null() { name.to_owned() } else { unsafe { CStr::from_ptr(e) }.to_string_lossy().into_owned() }
        })
    }

    pub fn sym(h: NonNull<c_void>, name: &CStr) -> Option<NonNull<c_void>> {
        NonNull::new(unsafe { dlsym(h.as_ptr(), name.as_ptr()) })
    }

    pub fn close(h: NonNull<c_void>) {
        unsafe { dlclose(h.as_ptr()) };
    }
}

#[cfg(windows)]
mod imp {
    use std::ffi::{CStr, c_void};
    use std::ptr::NonNull;
    use windows::Win32::Foundation::{FreeLibrary, HMODULE};
    use windows::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
    use windows::core::{PCSTR, PCWSTR};

    pub fn open(name: &str) -> Result<NonNull<c_void>, String> {
        let wide: Vec<u16> = name.encode_utf16().chain(Some(0)).collect();
        let h = unsafe { LoadLibraryW(PCWSTR(wide.as_ptr())) }.map_err(|e| format!("{name}: {e}"))?;
        NonNull::new(h.0).ok_or_else(|| format!("{name}: null module handle"))
    }

    pub fn sym(h: NonNull<c_void>, name: &CStr) -> Option<NonNull<c_void>> {
        let f = unsafe { GetProcAddress(HMODULE(h.as_ptr()), PCSTR(name.as_ptr().cast())) }?;
        NonNull::new(f as *mut c_void)
    }

    pub fn close(h: NonNull<c_void>) {
        let _ = unsafe { FreeLibrary(HMODULE(h.as_ptr())) };
    }
}

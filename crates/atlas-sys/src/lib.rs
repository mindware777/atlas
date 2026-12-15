//! The OS libraries atlas talks to.
//!
//! - Linux: hand-written FFI declarations. The libraries (libxcb, libvulkan,
//!   libasound...) are the ones installed with the package manager and are
//!   loaded at runtime with `dlopen`, so building needs no `-dev` packages.
//! - Windows: Microsoft's `windows` crate, re-exported here so the crates
//!   above use one version of it.
//!
//! Everything `unsafe` about talking to the operating system lives here, so
//! the crates above only deal with safe wrappers. [`DynLib`] loads shared
//! libraries at runtime on both (`dlopen` / `LoadLibraryW`).

mod dynlib;
pub use dynlib::DynLib;

#[cfg(target_os = "linux")]
pub mod linux;

#[cfg(windows)]
pub use windows;

/// Declares a table of C functions resolved from a shared library at runtime.
///
/// ```ignore
/// dyn_api! {
///     pub struct Foo from ["libfoo.so.1"] {
///         fn foo_init(flags: u32) -> i32;
///     }
/// }
/// let foo = Foo::load()?;
/// unsafe { (foo.foo_init)(0) };
/// ```
#[macro_export]
macro_rules! dyn_api {
    (
        $(#[$meta:meta])*
        pub struct $name:ident from [$($lib:literal),+ $(,)?] {
            $( fn $f:ident($($arg:ident: $ty:ty),* $(,)?) $(-> $ret:ty)?; )*
        }
    ) => {
        $(#[$meta])*
        #[allow(non_snake_case)]
        pub struct $name {
            $( pub $f: unsafe extern "C" fn($($ty),*) $(-> $ret)?, )*
            _lib: $crate::DynLib,
        }

        impl $name {
            pub fn load() -> ::std::result::Result<Self, ::std::string::String> {
                let lib = $crate::DynLib::open(&[$($lib),+])?;
                // SAFETY: the signatures above are transcribed from the C headers.
                unsafe {
                    Ok(Self {
                        $( $f: lib.sym(concat!(stringify!($f), "\0")).ok_or_else(|| {
                            format!("{}: missing symbol `{}`", lib.name(), stringify!($f))
                        })?, )*
                        _lib: lib,
                    })
                }
            }
        }
    };
}

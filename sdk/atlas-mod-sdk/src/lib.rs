//! Write mod scripts for atlas-engine games in Rust.
//!
//! A mod script is a `cdylib` crate built for `wasm32-unknown-unknown`. It
//! runs sandboxed inside the game: it only sees its own memory and the
//! functions the engine and the game offer. Games publish their own crate
//! on top of this one (e.g. `libreworld-mod`) with their gameplay API.
//!
//! ```ignore
//! use atlas_mod_sdk::{Mod, info};
//!
//! struct Hello { t: f32 }
//!
//! impl Mod for Hello {
//!     fn init() -> Result<Self, String> {
//!         info!("hello from {}", atlas_mod_sdk::mod_id());
//!         Ok(Hello { t: 0.0 })
//!     }
//!     fn update(&mut self, dt: f32) {
//!         self.t += dt;
//!     }
//! }
//!
//! atlas_mod_sdk::export_mod!(Hello);
//! ```
//!
//! Build: `cargo build --release --target wasm32-unknown-unknown`, then
//! point `script = ...` in the mod's `mod.cfg` at the `.wasm` file.
//! Recommended release profile: `panic = "abort"`, `opt-level = "s"`,
//! `lto = true`.
//!
//! Every call into the script has an instruction budget (per frame for
//! `update`); a script that panics, traps or runs out of budget is switched
//! off by the game, which keeps running.

/// Raw engine imports (module `atlas`, script ABI v1). Prefer the safe
/// wrappers at the crate root.
pub mod sys {
    #[cfg_attr(target_arch = "wasm32", link(wasm_import_module = "atlas"))]
    unsafe extern "C" {
        pub fn log(level: i32, ptr: *const u8, len: usize);
        pub fn api_version() -> i32;
        pub fn time() -> f64;
        pub fn mod_id(buf: *mut u8, cap: usize) -> i32;
        pub fn file_size(path: *const u8, len: usize) -> i64;
        pub fn file_read(path: *const u8, len: usize, buf: *mut u8, cap: usize) -> i64;
        pub fn event_read(buf: *mut u8, cap: usize) -> i32;
    }
}

/// The script ABI version this crate was written for (`api = ^1`).
pub const API_VERSION: (u32, u32, u32) = (1, 0, 0);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Level {
    Debug = 0,
    Info = 1,
    Warn = 2,
    Error = 3,
}

/// Writes to the game's log, prefixed with the mod id.
pub fn log(level: Level, msg: &str) {
    unsafe { sys::log(level as i32, msg.as_ptr(), msg.len()) }
}

#[macro_export]
macro_rules! debug {
    ($($t:tt)*) => { $crate::log($crate::Level::Debug, &format!($($t)*)) };
}
#[macro_export]
macro_rules! info {
    ($($t:tt)*) => { $crate::log($crate::Level::Info, &format!($($t)*)) };
}
#[macro_export]
macro_rules! warn {
    ($($t:tt)*) => { $crate::log($crate::Level::Warn, &format!($($t)*)) };
}
#[macro_export]
macro_rules! error {
    ($($t:tt)*) => { $crate::log($crate::Level::Error, &format!($($t)*)) };
}

/// The engine's script ABI version.
pub fn api_version() -> (u32, u32, u32) {
    let v = unsafe { sys::api_version() } as u32;
    (v >> 16, (v >> 8) & 0xFF, v & 0xFF)
}

/// Seconds since scripts started.
pub fn time() -> f64 {
    unsafe { sys::time() }
}

/// This mod's id (its `mod.cfg` id, also its content namespace).
pub fn mod_id() -> String {
    let mut buf = [0u8; 64];
    let n = unsafe { sys::mod_id(buf.as_mut_ptr(), buf.len()) } as usize;
    String::from_utf8_lossy(&buf[..n.min(buf.len())]).into_owned()
}

/// Reads a file of the game's virtual file system (base game + all active
/// mods, read-only). `None` if it does not exist.
pub fn read_file(path: &str) -> Option<Vec<u8>> {
    let size = unsafe { sys::file_size(path.as_ptr(), path.len()) };
    if size < 0 {
        return None;
    }
    let mut buf = vec![0u8; size as usize];
    let n = unsafe { sys::file_read(path.as_ptr(), path.len(), buf.as_mut_ptr(), buf.len()) };
    if n < 0 {
        return None;
    }
    buf.truncate(n as usize);
    Some(buf)
}

pub fn read_to_string(path: &str) -> Option<String> {
    read_file(path).and_then(|b| String::from_utf8(b).ok())
}

/// A mod script. Implement it and register the type with [`export_mod!`].
pub trait Mod: Sized + 'static {
    /// Called once when the game loads the mod. An `Err` disables it.
    fn init() -> Result<Self, String>;
    /// Called every frame with the frame time in seconds.
    fn update(&mut self, _dt: f32) {}
    /// Called when the game broadcasts an event (topics are game-defined).
    fn event(&mut self, _topic: i32, _payload: &[u8]) {}
}

#[doc(hidden)]
pub fn __event_payload(len: i32) -> Vec<u8> {
    let mut buf = vec![0u8; len.max(0) as usize];
    let n = unsafe { sys::event_read(buf.as_mut_ptr(), buf.len()) };
    buf.truncate(n.max(0) as usize);
    buf
}

#[doc(hidden)]
pub fn __install_panic_hook() {
    std::panic::set_hook(Box::new(|info| log(Level::Error, &format!("panic: {info}"))));
}

/// Exports the script entry points (`atlas_init`, `atlas_update`,
/// `atlas_event`) for a type implementing [`Mod`].
#[macro_export]
macro_rules! export_mod {
    ($t:ty) => {
        const _: () = {
            use ::std::cell::RefCell;

            ::std::thread_local! {
                static STATE: RefCell<Option<$t>> = const { RefCell::new(None) };
            }

            #[unsafe(no_mangle)]
            pub extern "C" fn atlas_init() -> i32 {
                $crate::__install_panic_hook();
                match <$t as $crate::Mod>::init() {
                    Ok(m) => {
                        STATE.with(|s| *s.borrow_mut() = Some(m));
                        0
                    }
                    Err(e) => {
                        $crate::log($crate::Level::Error, &e);
                        1
                    }
                }
            }

            #[unsafe(no_mangle)]
            pub extern "C" fn atlas_update(dt: f32) {
                STATE.with(|s| {
                    if let Some(m) = s.borrow_mut().as_mut() {
                        $crate::Mod::update(m, dt);
                    }
                });
            }

            #[unsafe(no_mangle)]
            pub extern "C" fn atlas_event(topic: i32, len: i32) {
                let payload = $crate::__event_payload(len);
                STATE.with(|s| {
                    if let Some(m) = s.borrow_mut().as_mut() {
                        $crate::Mod::event(m, topic, &payload);
                    }
                });
            }
        };
    };
}

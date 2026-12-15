//! Well-known per-user directories.

use std::path::PathBuf;

/// Per-user writable data directory for an application (saves, mods,
/// caches): `$XDG_DATA_HOME/<app>` or `~/.local/share/<app>` on Linux,
/// `%APPDATA%\<app>` on Windows. `None` if the environment gives no home.
pub fn user_data_dir(app: &str) -> Option<PathBuf> {
    let base = if cfg!(windows) {
        std::env::var_os("APPDATA").map(PathBuf::from)
    } else {
        std::env::var_os("XDG_DATA_HOME")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local/share")))
    };
    base.map(|b| b.join(app))
}

/// Per-user configuration directory for an application (settings):
/// `$XDG_CONFIG_HOME/<app>` or `~/.config/<app>` on Linux, `%APPDATA%\<app>`
/// on Windows. `None` if the environment gives no home.
pub fn user_config_dir(app: &str) -> Option<PathBuf> {
    let base = if cfg!(windows) {
        std::env::var_os("APPDATA").map(PathBuf::from)
    } else {
        std::env::var_os("XDG_CONFIG_HOME")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config")))
    };
    base.map(|b| b.join(app))
}

/// Directory of the running executable (symlinks resolved): where a
/// shipped game finds its data, wherever it is started from.
pub fn exe_dir() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    let exe = exe.canonicalize().unwrap_or(exe);
    exe.parent().map(PathBuf::from)
}

//! Downloads over HTTP(S) for content the game fetches on demand
//! (language packs, later patches and mods). Uses the system's HTTP stack:
//! libcurl on Linux (loaded at runtime), WinHTTP on Windows. `file://`
//! URLs are read directly, which is handy for testing and offline mirrors.
//!
//! Requests carry only a generic user agent — nothing about the player.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use atlas_core::info;

#[cfg(target_os = "linux")]
mod curl;
#[cfg(windows)]
mod winhttp;

/// Refuse bodies larger than this (downloads are held in memory).
pub const MAX_SIZE: u64 = 256 << 20;
pub const USER_AGENT: &str = "atlas-engine/0.1";

#[derive(Clone, Debug, PartialEq)]
pub enum Progress {
    Connecting,
    Receiving { received: u64, total: Option<u64> },
    /// Saved to the destination.
    Done,
    Failed(String),
}

impl Progress {
    pub fn is_finished(&self) -> bool {
        matches!(self, Progress::Done | Progress::Failed(_))
    }

    /// 0..1 when the size is known.
    pub fn fraction(&self) -> Option<f32> {
        match self {
            Progress::Receiving { received, total: Some(t) } if *t > 0 => Some((*received as f32 / *t as f32).min(1.0)),
            Progress::Done => Some(1.0),
            _ => None,
        }
    }
}

/// Fetches `url` into memory, reporting `(received, total)` as it goes.
/// Stops early with an error once `cancel` is set.
pub fn fetch(url: &str, cancel: &AtomicBool, progress: &mut dyn FnMut(u64, Option<u64>)) -> Result<Vec<u8>, String> {
    if let Some(path) = url.strip_prefix("file://") {
        let data = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
        progress(data.len() as u64, Some(data.len() as u64));
        return Ok(data);
    }
    if !(url.starts_with("https://") || url.starts_with("http://")) {
        return Err(format!("unsupported URL `{url}`"));
    }
    imp_fetch(url, cancel, progress)
}

#[cfg(target_os = "linux")]
fn imp_fetch(url: &str, cancel: &AtomicBool, progress: &mut dyn FnMut(u64, Option<u64>)) -> Result<Vec<u8>, String> {
    curl::fetch(url, cancel, progress)
}

#[cfg(windows)]
fn imp_fetch(url: &str, cancel: &AtomicBool, progress: &mut dyn FnMut(u64, Option<u64>)) -> Result<Vec<u8>, String> {
    winhttp::fetch(url, cancel, progress)
}

#[cfg(not(any(target_os = "linux", windows)))]
fn imp_fetch(_: &str, _: &AtomicBool, _: &mut dyn FnMut(u64, Option<u64>)) -> Result<Vec<u8>, String> {
    Err("HTTP is not supported on this platform".into())
}

/// A download running on its own thread, written atomically to `dest`
/// (to `<dest>.part` first, then renamed) once complete and accepted by
/// `check`.
pub struct Download {
    state: Arc<Mutex<Progress>>,
    cancel: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
    pub url: String,
    pub dest: PathBuf,
}

/// Validates downloaded bytes before they are saved (e.g. parse a pack).
pub type Check = Box<dyn FnOnce(&[u8]) -> Result<(), String> + Send>;

impl Download {
    pub fn start(url: &str, dest: &Path, check: Option<Check>) -> Self {
        let state = Arc::new(Mutex::new(Progress::Connecting));
        let cancel = Arc::new(AtomicBool::new(false));
        let (s, c, u, d) = (state.clone(), cancel.clone(), url.to_owned(), dest.to_owned());
        let thread = std::thread::Builder::new()
            .name("atlas-download".into())
            .spawn(move || {
                let set = |p: Progress| *s.lock().unwrap_or_else(|e| e.into_inner()) = p;
                let result = fetch(&u, &c, &mut |received, total| set(Progress::Receiving { received, total })).and_then(|data| {
                    if let Some(check) = check {
                        check(&data)?;
                    }
                    save(&d, &data)
                });
                match result {
                    Ok(()) => {
                        info!("downloaded {u} → {}", d.display());
                        set(Progress::Done)
                    }
                    Err(e) => {
                        atlas_core::warn!("download {u}: {e}");
                        set(Progress::Failed(e))
                    }
                }
            })
            .expect("spawn download thread");
        Self { state, cancel, thread: Some(thread), url: url.to_owned(), dest: dest.to_owned() }
    }

    pub fn progress(&self) -> Progress {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}

impl Drop for Download {
    fn drop(&mut self) {
        self.cancel();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

fn save(dest: &Path, data: &[u8]) -> Result<(), String> {
    if let Some(dir) = dest.parent() {
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    }
    let mut part = dest.as_os_str().to_owned();
    part.push(".part");
    let part = PathBuf::from(part);
    std::fs::write(&part, data).map_err(|e| format!("{}: {e}", part.display()))?;
    std::fs::rename(&part, dest).map_err(|e| format!("{}: {e}", dest.display()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};

    fn wait(d: &Download) -> Progress {
        for _ in 0..500 {
            let p = d.progress();
            if p.is_finished() {
                return p;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        panic!("download did not finish");
    }

    #[test]
    fn file_url_with_check() {
        let dir = std::env::temp_dir().join(format!("atlas-net-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let src = dir.join("src.txt");
        std::fs::write(&src, b"hello").unwrap();
        let dest = dir.join("out/dest.txt");
        let d = Download::start(&format!("file://{}", src.display()), &dest, None);
        assert_eq!(wait(&d), Progress::Done);
        assert_eq!(std::fs::read(&dest).unwrap(), b"hello");
        let bad = dir.join("bad.txt");
        let d = Download::start(&format!("file://{}", src.display()), &bad, Some(Box::new(|_| Err("nope".into()))));
        assert_eq!(wait(&d), Progress::Failed("nope".into()));
        assert!(!bad.exists());
        std::fs::remove_dir_all(&dir).ok();
    }

    /// One-shot HTTP server on localhost.
    fn serve(status: &str, body: &'static [u8]) -> String {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        let status = status.to_owned();
        std::thread::spawn(move || {
            let (mut s, _) = l.accept().unwrap();
            let mut buf = [0u8; 2048];
            let _ = s.read(&mut buf);
            let head = format!("HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len());
            let _ = s.write_all(head.as_bytes());
            let _ = s.write_all(body);
        });
        format!("http://127.0.0.1:{port}/pack.lang")
    }

    #[test]
    #[cfg(any(target_os = "linux", windows))]
    fn http_download_and_errors() {
        let cancel = AtomicBool::new(false);
        let mut last = (0, None);
        match fetch(&serve("200 OK", b"@language = ko\n"), &cancel, &mut |r, t| last = (r, t)) {
            Ok(data) => {
                assert_eq!(data, b"@language = ko\n");
                assert_eq!(last.0, 15);
            }
            // No libcurl on this machine: nothing to test.
            Err(e) if e.contains("libcurl") => return,
            Err(e) => panic!("{e}"),
        }
        let e = fetch(&serve("404 Not Found", b"missing"), &cancel, &mut |_, _| {}).unwrap_err();
        assert!(e.contains("404"), "{e}");
    }
}

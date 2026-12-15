//! Language packs on top of `i18n` and `net`: what is installed, and
//! fetching one. A pack is downloaded from `<base_url>/<language>.lang`,
//! checked (it must parse and declare that language) and only then saved
//! into the game's language directory, so a broken or wrong file never
//! replaces a working one. Packs take effect at the next start (the text
//! catalog is fixed for a run, like the resolution).

use std::path::Path;

use atlas_core::i18n::{self, Pack};
use atlas_net::Download;

/// The base language is always installed (built in); others are files.
pub fn is_installed(dir: Option<&Path>, base: &str, language: &str) -> bool {
    language == base || dir.is_some_and(|d| installed_pack(d, language).is_some())
}

/// The pack installed for `language`, if it loads.
pub fn installed_pack(dir: &Path, language: &str) -> Option<Pack> {
    Pack::load(&i18n::pack_path(dir, language)).ok().filter(|p| p.language == language)
}

/// URL of `language`'s pack under `base_url` (with or without a trailing `/`).
pub fn pack_url(base_url: &str, language: &str) -> String {
    format!("{}/{language}.{}", base_url.trim_end_matches('/'), i18n::EXTENSION)
}

/// Starts downloading `language`'s pack into `dir`.
pub fn download(base_url: &str, dir: &Path, language: &str) -> Download {
    let want = language.to_owned();
    let check: atlas_net::Check = Box::new(move |data: &[u8]| {
        let text = std::str::from_utf8(data).map_err(|_| "pack is not UTF-8".to_owned())?;
        let pack = Pack::parse(text)?;
        if pack.language != want {
            return Err(format!("pack is for `{}`, not `{want}`", pack.language));
        }
        if pack.is_empty() {
            return Err("pack is empty".into());
        }
        Ok(())
    });
    Download::start(&pack_url(base_url, language), &i18n::pack_path(dir, language), Some(check))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn download_validates_and_installs() {
        let tmp = std::env::temp_dir().join(format!("atlas-lang-{}", std::process::id()));
        let src = tmp.join("src");
        let dst = tmp.join("dst");
        std::fs::create_dir_all(&src).unwrap();
        std::fs::write(src.join("ko.lang"), "@language = ko\n@name = 한국어\na = 가\n").unwrap();
        std::fs::write(src.join("xx.lang"), "@language = ko\na = 가\n").unwrap();
        let base = format!("file://{}", src.display());
        assert!(!is_installed(Some(&dst), "en", "ko"));
        assert!(is_installed(None, "en", "en"));
        let wait = |d: Download| loop {
            let p = d.progress();
            if p.is_finished() {
                break p;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        };
        assert_eq!(wait(download(&base, &dst, "ko")), atlas_net::Progress::Done);
        assert!(is_installed(Some(&dst), "en", "ko"));
        // Declares the wrong language: rejected, nothing written.
        assert!(matches!(wait(download(&base, &dst, "xx")), atlas_net::Progress::Failed(_)));
        assert!(!dst.join("xx.lang").exists());
        assert_eq!(pack_url("https://x/lang/", "ko"), "https://x/lang/ko.lang");
        let _ = std::fs::remove_dir_all(&tmp);
    }
}

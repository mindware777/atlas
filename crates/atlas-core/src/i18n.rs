//! Localization: string catalogs keyed by id.
//!
//! A game ships one complete *base* pack (usually English) and may offer
//! more as separate *language packs* (downloaded or installed into the
//! user data directory). The active language is chosen in the settings
//! and, like the resolution, takes effect at the next start. That makes
//! the catalog immutable for the whole run: it is installed once and
//! lookups hand out `&'static str` without locks.
//!
//! Pack format (UTF-8 text):
//!
//! ```text
//! # comment
//! @language = en          # required header lines start with '@'
//! @name = English
//! @version = 3
//! menu.start = Start Game
//! line.greet = Hello, {name}.   # {name} is filled by `trf`
//! long.text = first line\nsecond line
//! ```
//!
//! Missing keys fall back to the base pack, then to the key itself.

use std::collections::HashMap;
use std::fmt::Display;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// File extension of language packs.
pub const EXTENSION: &str = "lang";

#[derive(Clone, Debug, Default)]
pub struct Pack {
    pub language: String,
    pub name: String,
    pub version: u32,
    entries: HashMap<String, String>,
}

impl Pack {
    pub fn parse(text: &str) -> Result<Self, String> {
        let mut p = Pack::default();
        let text = text.strip_prefix('\u{feff}').unwrap_or(text);
        for (n, raw) in text.lines().enumerate() {
            let line = raw.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let Some((k, v)) = line.split_once('=') else {
                return Err(format!("line {}: expected `key = text`", n + 1));
            };
            let (k, v) = (k.trim(), unescape(v.trim()));
            if let Some(h) = k.strip_prefix('@') {
                match h {
                    "language" => p.language = v,
                    "name" => p.name = v,
                    "version" => p.version = v.parse().map_err(|_| format!("line {}: version must be a number", n + 1))?,
                    _ => {}
                }
            } else if k.is_empty() {
                return Err(format!("line {}: empty key", n + 1));
            } else if p.entries.insert(k.to_owned(), v).is_some() {
                return Err(format!("line {}: duplicate key `{k}`", n + 1));
            }
        }
        if p.language.is_empty() {
            return Err("missing `@language` header".into());
        }
        Ok(p)
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Self::parse(&text).map_err(|e| format!("{}: {e}", path.display()))
    }

    pub fn get(&self, key: &str) -> Option<&str> {
        self.entries.get(key).map(String::as_str)
    }

    /// Every key in the pack (unordered).
    pub fn keys(&self) -> impl Iterator<Item = &str> {
        self.entries.keys().map(String::as_str)
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Keys of `base` this pack does not translate.
    pub fn missing<'a>(&self, base: &'a Pack) -> Vec<&'a str> {
        let mut m: Vec<&str> = base.entries.keys().filter(|k| !self.entries.contains_key(*k)).map(String::as_str).collect();
        m.sort_unstable();
        m
    }
}

fn unescape(v: &str) -> String {
    let mut out = String::with_capacity(v.len());
    let mut it = v.chars();
    while let Some(c) = it.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        match it.next() {
            Some('n') => out.push('\n'),
            Some('t') => out.push('\t'),
            Some('\\') => out.push('\\'),
            Some('#') => out.push('#'),
            Some(o) => {
                out.push('\\');
                out.push(o);
            }
            None => out.push('\\'),
        }
    }
    out
}

/// Base pack plus the active one.
#[derive(Debug)]
pub struct Catalog {
    base: Pack,
    active: Option<Pack>,
}

impl Catalog {
    pub fn new(base: Pack) -> Self {
        Self { base, active: None }
    }

    /// The base pack with `language` on top, read from `dir/<language>.lang`.
    /// When the pack is missing or broken the base language is used and the
    /// reason is returned alongside.
    pub fn with_language(base: Pack, language: &str, dir: Option<&Path>) -> (Self, Option<String>) {
        let mut c = Self::new(base);
        if language.is_empty() || language == c.base.language {
            return (c, None);
        }
        let Some(dir) = dir else { return (c, Some(format!("no data directory for language `{language}`"))) };
        match Pack::load(&pack_path(dir, language)) {
            Ok(p) if p.language == language => {
                c.active = Some(p);
                (c, None)
            }
            Ok(p) => (c, Some(format!("pack for `{language}` declares `{}`", p.language))),
            Err(e) => (c, Some(e)),
        }
    }

    pub fn language(&self) -> &str {
        self.active.as_ref().unwrap_or(&self.base).language.as_str()
    }

    pub fn get(&self, key: &str) -> Option<&str> {
        self.active.as_ref().and_then(|p| p.get(key)).or_else(|| self.base.get(key))
    }

    pub fn active(&self) -> Option<&Pack> {
        self.active.as_ref()
    }
}

/// Where the pack for `language` lives inside a packs directory.
pub fn pack_path(dir: &Path, language: &str) -> PathBuf {
    dir.join(format!("{language}.{EXTENSION}"))
}

static CATALOG: OnceLock<Catalog> = OnceLock::new();

/// Makes `c` the catalog for the rest of the run. Later calls are ignored
/// (returns false).
pub fn install(c: Catalog) -> bool {
    CATALOG.set(c).is_ok()
}

pub fn installed() -> Option<&'static Catalog> {
    CATALOG.get()
}

/// Active language id (`""` before `install`).
pub fn language() -> &'static str {
    CATALOG.get().map_or("", |c| c.language())
}

/// The text for `key`; the key itself if no pack has it.
pub fn tr(key: &str) -> &'static str {
    match CATALOG.get().and_then(|c| c.get(key)) {
        Some(s) => s,
        None => leak_key(key),
    }
}

/// Unknown keys are returned as themselves; keep one copy per key.
fn leak_key(key: &str) -> &'static str {
    static UNKNOWN: OnceLock<std::sync::Mutex<HashMap<String, &'static str>>> = OnceLock::new();
    let mut m = UNKNOWN.get_or_init(Default::default).lock().unwrap_or_else(|e| e.into_inner());
    if let Some(s) = m.get(key) {
        return s;
    }
    if CATALOG.get().is_some() {
        crate::warn!("i18n: no text for `{key}`");
    }
    let s: &'static str = Box::leak(key.to_owned().into_boxed_str());
    m.insert(key.to_owned(), s);
    s
}

/// `tr` with `{name}` placeholders filled in.
pub fn trf(key: &str, args: &[(&str, &dyn Display)]) -> String {
    format(tr(key), args)
}

pub fn format(template: &str, args: &[(&str, &dyn Display)]) -> String {
    let mut out = template.to_owned();
    for (name, value) in args {
        out = out.replace(&format!("{{{name}}}"), &value.to_string());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const EN: &str = "@language = en\n@name = English\nhello = Hello, {who}.\nbye = Bye\\nnow\n";

    #[test]
    fn parse_and_fallback() {
        let en = Pack::parse(EN).unwrap();
        assert_eq!(en.get("bye"), Some("Bye\nnow"));
        let ko = Pack::parse("# x\n@language = ko\n@version = 2\nhello = 안녕, {who}.\n").unwrap();
        assert_eq!(ko.version, 2);
        assert_eq!(ko.missing(&en), vec!["bye"]);
        let dir = std::env::temp_dir().join(format!("atlas-i18n-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(pack_path(&dir, "ko"), "@language = ko\nhello = 안녕, {who}.\n").unwrap();
        let (c, err) = Catalog::with_language(en.clone(), "ko", Some(&dir));
        assert!(err.is_none());
        assert_eq!(c.language(), "ko");
        assert_eq!(format(c.get("hello").unwrap(), &[("who", &"철수")]), "안녕, 철수.");
        assert_eq!(c.get("bye"), Some("Bye\nnow"));
        let (c, err) = Catalog::with_language(en, "fr", Some(&dir));
        assert!(err.is_some());
        assert_eq!(c.language(), "en");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn errors() {
        assert!(Pack::parse("hello = x").is_err());
        assert!(Pack::parse("@language = en\nnokey").is_err());
        assert!(Pack::parse("@language = en\na = 1\na = 2").is_err());
    }
}

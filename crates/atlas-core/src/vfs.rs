//! Virtual file system: a stack of mounts (directories or `.apak` packs)
//! seen as one read-only tree.
//!
//! Later mounts override earlier ones file by file, which is how a published
//! game's data (`base.apak`) is extended and patched by mods mounted on top.
//!
//! Virtual paths are `/`-separated, relative, and case-insensitive (ASCII),
//! so a mod made on Windows behaves the same on Linux. Every mount is
//! indexed when it is mounted: only files that exist under a mount's root
//! can ever be reached, so a virtual path can never escape it (`..` is
//! rejected outright).

use std::collections::HashMap;
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// File extension of pack archives.
pub const PACK_EXT: &str = "apak";
const PACK_MAGIC: &[u8; 4] = b"APAK";
const PACK_VERSION: u32 = 1;
const PACK_HEADER: u64 = 24;

/// 64-bit FNV-1a. Stable across platforms and versions; used for content
/// hashes (cache keys, pack integrity), never for security.
pub fn fnv1a64(data: &[u8]) -> u64 {
    fnv1a64_with(0xcbf2_9ce4_8422_2325, data)
}

/// Continues an FNV-1a hash (`seed` is a previous result).
pub fn fnv1a64_with(seed: u64, data: &[u8]) -> u64 {
    data.iter().fold(seed, |h, &b| (h ^ b as u64).wrapping_mul(0x0100_0000_01b3))
}

/// Normalizes a virtual path: `\` → `/`, no leading/trailing or doubled
/// separators, `.` segments dropped, ASCII lowercase. `None` for empty
/// paths and paths containing `..`.
pub fn normalize(path: &str) -> Option<String> {
    let mut out = String::with_capacity(path.len());
    for seg in path.split(['/', '\\']) {
        match seg {
            "" | "." => continue,
            ".." => return None,
            _ => {}
        }
        if !out.is_empty() {
            out.push('/');
        }
        out.extend(seg.chars().map(|c| c.to_ascii_lowercase()));
    }
    (!out.is_empty()).then_some(out)
}

/// Resolves `rel` against the directory `dir` (both virtual paths), as a
/// relative reference inside a file would be (glTF image URIs...). `..`
/// climbs out of `dir` but never above the virtual root: `None` then.
pub fn join(dir: &str, rel: &str) -> Option<String> {
    let mut segs: Vec<&str> = Vec::new();
    for seg in dir.split(['/', '\\']).chain(rel.split(['/', '\\'])) {
        match seg {
            "" | "." => {}
            ".." => {
                segs.pop()?;
            }
            s => segs.push(s),
        }
    }
    normalize(&segs.join("/"))
}

fn not_found(path: &str) -> io::Error {
    io::Error::new(io::ErrorKind::NotFound, format!("vfs: `{path}` not found"))
}

fn invalid(msg: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

/// A read-only pack archive.
///
/// Layout (little endian): header `APAK`, u32 version, u64 index offset,
/// u32 entry count, u32 reserved; then file data; then the index — per
/// entry u32 path length, path (UTF-8, normalized), u64 offset, u64 size,
/// u64 FNV-1a of the content.
pub struct Pack {
    file: Mutex<File>,
    entries: Vec<PackEntry>,
}

#[derive(Clone, Debug)]
pub struct PackEntry {
    pub path: String,
    pub offset: u64,
    pub size: u64,
    pub hash: u64,
}

impl Pack {
    pub fn open(path: &Path) -> io::Result<Self> {
        let mut file = File::open(path)?;
        let len = file.metadata()?.len();
        let mut head = [0u8; PACK_HEADER as usize];
        file.read_exact(&mut head)?;
        let bad = |m: &str| invalid(format!("{}: {m}", path.display()));
        if &head[0..4] != PACK_MAGIC {
            return Err(bad("not an .apak archive"));
        }
        let version = u32::from_le_bytes(head[4..8].try_into().unwrap());
        if version != PACK_VERSION {
            return Err(bad(&format!("pack version {version}, expected {PACK_VERSION}")));
        }
        let index_at = u64::from_le_bytes(head[8..16].try_into().unwrap());
        let count = u32::from_le_bytes(head[16..20].try_into().unwrap()) as usize;
        if index_at < PACK_HEADER || index_at > len {
            return Err(bad("corrupt index offset"));
        }
        let mut index = Vec::new();
        file.seek(SeekFrom::Start(index_at))?;
        Read::by_ref(&mut file).take(len - index_at).read_to_end(&mut index)?;

        let mut entries = Vec::with_capacity(count.min(1 << 20));
        let mut r = &index[..];
        let mut take = |n: usize| -> io::Result<&[u8]> {
            if r.len() < n {
                return Err(bad("truncated index"));
            }
            let (a, b) = r.split_at(n);
            r = b;
            Ok(a)
        };
        for _ in 0..count {
            let n = u32::from_le_bytes(take(4)?.try_into().unwrap()) as usize;
            let raw = std::str::from_utf8(take(n)?).map_err(|_| bad("entry path is not UTF-8"))?;
            let path = normalize(raw).ok_or_else(|| bad(&format!("invalid entry path `{raw}`")))?;
            let offset = u64::from_le_bytes(take(8)?.try_into().unwrap());
            let size = u64::from_le_bytes(take(8)?.try_into().unwrap());
            let hash = u64::from_le_bytes(take(8)?.try_into().unwrap());
            if offset < PACK_HEADER || offset.checked_add(size).is_none_or(|end| end > index_at) {
                return Err(bad(&format!("entry `{path}` lies outside the data area")));
            }
            entries.push(PackEntry { path, offset, size, hash });
        }
        Ok(Self { file: Mutex::new(file), entries })
    }

    pub fn entries(&self) -> &[PackEntry] {
        &self.entries
    }

    /// Reads entry `i` and verifies its content hash.
    pub fn read(&self, i: usize) -> io::Result<Vec<u8>> {
        let e = &self.entries[i];
        let mut buf = vec![0u8; e.size as usize];
        {
            let mut f = self.file.lock().unwrap_or_else(|p| p.into_inner());
            f.seek(SeekFrom::Start(e.offset))?;
            f.read_exact(&mut buf)?;
        }
        if fnv1a64(&buf) != e.hash {
            return Err(invalid(format!("pack entry `{}` is corrupt (hash mismatch)", e.path)));
        }
        Ok(buf)
    }
}

#[derive(Debug, Default)]
pub struct PackStats {
    pub files: usize,
    pub bytes: u64,
}

/// Packs every file under `src` (hidden files and directories — names
/// starting with `.` — are skipped) into `out`.
pub fn write_pack(src: &Path, out: &Path) -> io::Result<PackStats> {
    let mut files = Vec::new();
    walk(src, src, &mut files)?;
    files.sort();
    let mut seen = std::collections::HashSet::new();
    for (virt, _) in &files {
        if !seen.insert(virt.as_str()) {
            return Err(invalid(format!("{}: two files map to `{virt}` (paths are case-insensitive)", src.display())));
        }
    }

    let tmp = out.with_extension("apak.tmp");
    let mut w = io::BufWriter::new(File::create(&tmp)?);
    w.write_all(&[0u8; PACK_HEADER as usize])?;
    let mut index = Vec::new();
    let mut pos = PACK_HEADER;
    let mut stats = PackStats::default();
    for (virt, real) in &files {
        let data = std::fs::read(real)?;
        w.write_all(&data)?;
        index.extend_from_slice(&(virt.len() as u32).to_le_bytes());
        index.extend_from_slice(virt.as_bytes());
        index.extend_from_slice(&pos.to_le_bytes());
        index.extend_from_slice(&(data.len() as u64).to_le_bytes());
        index.extend_from_slice(&fnv1a64(&data).to_le_bytes());
        pos += data.len() as u64;
        stats.files += 1;
        stats.bytes += data.len() as u64;
    }
    w.write_all(&index)?;
    let mut f = w.into_inner().map_err(|e| e.into_error())?;
    let mut head = Vec::with_capacity(PACK_HEADER as usize);
    head.extend_from_slice(PACK_MAGIC);
    head.extend_from_slice(&PACK_VERSION.to_le_bytes());
    head.extend_from_slice(&pos.to_le_bytes());
    head.extend_from_slice(&(files.len() as u32).to_le_bytes());
    head.extend_from_slice(&0u32.to_le_bytes());
    f.seek(SeekFrom::Start(0))?;
    f.write_all(&head)?;
    f.sync_all()?;
    drop(f);
    std::fs::rename(&tmp, out)?;
    Ok(stats)
}

/// Collects `(virtual path, real path)` for every non-hidden file under `dir`.
fn walk(root: &Path, dir: &Path, out: &mut Vec<(String, PathBuf)>) -> io::Result<()> {
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        if name.starts_with('.') {
            continue;
        }
        let path = entry.path();
        if path.is_dir() {
            walk(root, &path, out)?;
        } else if let Some(rel) = path.strip_prefix(root).ok().and_then(|r| r.to_str()).and_then(normalize) {
            out.push((rel, path));
        }
    }
    Ok(())
}

enum Source {
    Dir { root: PathBuf, files: Vec<PathBuf> },
    Pack(Pack),
}

struct Mount {
    name: String,
    source: Source,
}

/// One file in one mount.
#[derive(Clone, Copy)]
struct Loc {
    mount: u32,
    entry: u32,
}

/// The layered virtual file system. Cheap to share behind an `Arc`; all
/// reads take `&self`.
#[derive(Default)]
pub struct Vfs {
    mounts: Vec<Mount>,
    /// Virtual path → every mount providing it, bottom to top.
    index: HashMap<String, Vec<Loc>>,
}

impl Vfs {
    pub fn new() -> Self {
        Self::default()
    }

    /// Mounts a directory on top of the stack. Returns the number of files.
    pub fn mount_dir(&mut self, name: &str, root: &Path) -> io::Result<usize> {
        let mut found = Vec::new();
        walk(root, root, &mut found)?;
        found.sort();
        let m = self.mounts.len() as u32;
        let mut files = Vec::with_capacity(found.len());
        for (virt, real) in found {
            let loc = Loc { mount: m, entry: files.len() as u32 };
            let layers = self.index.entry(virt).or_default();
            // Two files differing only in case inside one directory: keep the first.
            if layers.last().is_some_and(|l| l.mount == m) {
                continue;
            }
            layers.push(loc);
            files.push(real);
        }
        let n = files.len();
        self.mounts.push(Mount { name: name.to_owned(), source: Source::Dir { root: root.to_owned(), files } });
        Ok(n)
    }

    /// Mounts a pack archive on top of the stack. Returns the number of files.
    pub fn mount_pack(&mut self, name: &str, path: &Path) -> io::Result<usize> {
        let pack = Pack::open(path)?;
        let m = self.mounts.len() as u32;
        for (i, e) in pack.entries().iter().enumerate() {
            let layers = self.index.entry(e.path.clone()).or_default();
            if !layers.last().is_some_and(|l| l.mount == m) {
                layers.push(Loc { mount: m, entry: i as u32 });
            }
        }
        let n = pack.entries().len();
        self.mounts.push(Mount { name: name.to_owned(), source: Source::Pack(pack) });
        Ok(n)
    }

    /// Mounts `path` as a pack if it is a file, else as a directory.
    pub fn mount(&mut self, name: &str, path: &Path) -> io::Result<usize> {
        if path.is_file() { self.mount_pack(name, path) } else { self.mount_dir(name, path) }
    }

    /// Mount names, bottom to top.
    pub fn mounts(&self) -> impl Iterator<Item = &str> {
        self.mounts.iter().map(|m| m.name.as_str())
    }

    /// Number of distinct virtual files.
    pub fn len(&self) -> usize {
        self.index.len()
    }

    pub fn is_empty(&self) -> bool {
        self.index.is_empty()
    }

    fn top(&self, path: &str) -> Option<Loc> {
        self.index.get(&normalize(path)?)?.last().copied()
    }

    fn read_loc(&self, loc: Loc) -> io::Result<Vec<u8>> {
        match &self.mounts[loc.mount as usize].source {
            Source::Dir { files, .. } => std::fs::read(&files[loc.entry as usize]),
            Source::Pack(p) => p.read(loc.entry as usize),
        }
    }

    pub fn exists(&self, path: &str) -> bool {
        self.top(path).is_some()
    }

    /// Name of the mount that provides `path` (the topmost one).
    pub fn origin(&self, path: &str) -> Option<&str> {
        self.top(path).map(|l| self.mounts[l.mount as usize].name.as_str())
    }

    /// Reads the topmost version of `path`.
    pub fn read(&self, path: &str) -> io::Result<Vec<u8>> {
        self.read_loc(self.top(path).ok_or_else(|| not_found(path))?)
    }

    pub fn read_string(&self, path: &str) -> io::Result<String> {
        String::from_utf8(self.read(path)?).map_err(|_| invalid(format!("vfs: `{path}` is not UTF-8")))
    }

    /// Reads `path` from one specific mount, ignoring overrides.
    pub fn read_from(&self, mount: &str, path: &str) -> io::Result<Vec<u8>> {
        let key = normalize(path).ok_or_else(|| not_found(path))?;
        let loc = self
            .index
            .get(&key)
            .and_then(|ls| ls.iter().rev().find(|l| self.mounts[l.mount as usize].name == mount))
            .ok_or_else(|| not_found(path))?;
        self.read_loc(*loc)
    }

    /// Every mount providing `path`, bottom to top. Data files that should
    /// merge rather than override (e.g. lists every mod appends to) read
    /// all layers.
    pub fn layers(&self, path: &str) -> Vec<&str> {
        normalize(path)
            .and_then(|k| self.index.get(&k))
            .map(|ls| ls.iter().map(|l| self.mounts[l.mount as usize].name.as_str()).collect())
            .unwrap_or_default()
    }

    /// All virtual files under `dir` (recursively; `""` for everything),
    /// optionally filtered by extension, sorted.
    pub fn list(&self, dir: &str, ext: Option<&str>) -> Vec<String> {
        self.list_filtered(dir, ext, |_| true)
    }

    /// Like [`Vfs::list`], but only files the given mount provides.
    pub fn list_in(&self, mount: &str, dir: &str, ext: Option<&str>) -> Vec<String> {
        self.list_filtered(dir, ext, |ls| ls.iter().any(|l| self.mounts[l.mount as usize].name == mount))
    }

    fn list_filtered(&self, dir: &str, ext: Option<&str>, keep: impl Fn(&[Loc]) -> bool) -> Vec<String> {
        let prefix = normalize(dir).map(|d| d + "/").unwrap_or_default();
        let ext = ext.map(|e| format!(".{}", e.trim_start_matches('.').to_ascii_lowercase()));
        let mut out: Vec<String> = self
            .index
            .iter()
            .filter(|(k, ls)| {
                k.starts_with(&prefix) && ext.as_ref().is_none_or(|e| k.ends_with(e.as_str())) && keep(ls)
            })
            .map(|(k, _)| k.clone())
            .collect();
        out.sort();
        out
    }

    /// Cheap change detector for the topmost version of `path`: content hash
    /// for packs, modification time and size for directories.
    pub fn stamp(&self, path: &str) -> Option<u64> {
        let loc = self.top(path)?;
        match &self.mounts[loc.mount as usize].source {
            Source::Pack(p) => Some(p.entries()[loc.entry as usize].hash),
            Source::Dir { files, .. } => {
                let md = std::fs::metadata(&files[loc.entry as usize]).ok()?;
                let t = md.modified().ok()?.duration_since(std::time::UNIX_EPOCH).ok()?.as_nanos() as u64;
                Some(t ^ md.len().rotate_left(32))
            }
        }
    }

    /// The real file behind `path`, when it comes from a directory mount.
    pub fn real_path(&self, path: &str) -> Option<PathBuf> {
        let loc = self.top(path)?;
        match &self.mounts[loc.mount as usize].source {
            Source::Dir { files, .. } => Some(files[loc.entry as usize].clone()),
            Source::Pack(_) => None,
        }
    }

    /// Root directory or pack file of a mount.
    pub fn mount_root(&self, mount: &str) -> Option<&Path> {
        self.mounts.iter().rev().find(|m| m.name == mount).map(|m| match &m.source {
            Source::Dir { root, .. } => root.as_path(),
            Source::Pack(_) => Path::new(""),
        })
    }

    /// Virtual files provided by more than one mount, with their providers
    /// (bottom to top). Useful for "mod X overrides Y" reports.
    pub fn overrides(&self) -> Vec<(String, Vec<&str>)> {
        let mut out: Vec<_> = self
            .index
            .iter()
            .filter(|(_, ls)| ls.len() > 1)
            .map(|(k, ls)| (k.clone(), ls.iter().map(|l| self.mounts[l.mount as usize].name.as_str()).collect()))
            .collect();
        out.sort();
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmpdir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("atlas-vfs-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn put(root: &Path, rel: &str, data: &str) {
        let p = root.join(rel);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, data).unwrap();
    }

    #[test]
    fn normalizes_paths() {
        assert_eq!(normalize("/Models\\Trees//./Oak.GLB").as_deref(), Some("models/trees/oak.glb"));
        assert_eq!(normalize("a/../b"), None);
        assert_eq!(normalize("//"), None);
        assert_eq!(join("fab/cell/glb", "../textures/A.png").as_deref(), Some("fab/cell/textures/a.png"));
        assert_eq!(join("", "x/./y.png").as_deref(), Some("x/y.png"));
        assert_eq!(join("a", "../../b"), None);
    }

    #[test]
    fn layers_override_and_list() {
        let base = tmpdir("base");
        let modd = tmpdir("mod");
        put(&base, "data/a.cfg", "base a");
        put(&base, "data/b.cfg", "base b");
        put(&base, ".git/ignored", "x");
        put(&modd, "Data/A.cfg", "mod a");
        put(&modd, "data/c.cfg", "mod c");

        let mut vfs = Vfs::new();
        assert_eq!(vfs.mount_dir("base", &base).unwrap(), 2);
        vfs.mount_dir("cool_mod", &modd).unwrap();
        assert_eq!(vfs.read_string("data/a.cfg").unwrap(), "mod a");
        assert_eq!(vfs.read_from("base", "DATA/a.cfg").unwrap(), b"base a");
        assert_eq!(vfs.origin("data/b.cfg"), Some("base"));
        assert_eq!(vfs.layers("data/a.cfg"), ["base", "cool_mod"]);
        assert_eq!(vfs.list("data", Some("cfg")), ["data/a.cfg", "data/b.cfg", "data/c.cfg"]);
        assert_eq!(vfs.list_in("cool_mod", "", None), ["data/a.cfg", "data/c.cfg"]);
        assert!(!vfs.exists(".git/ignored"));
        assert!(vfs.read("../etc/passwd").is_err());
        assert_eq!(vfs.overrides().len(), 1);
    }

    #[test]
    fn pack_roundtrip() {
        let src = tmpdir("packsrc");
        put(&src, "models/Car.glb", "car bytes");
        put(&src, "readme.txt", "hello");
        let out = tmpdir("packout").join("test.apak");
        let stats = write_pack(&src, &out).unwrap();
        assert_eq!(stats.files, 2);

        let mut vfs = Vfs::new();
        vfs.mount("base", &out).unwrap();
        assert_eq!(vfs.read_string("models/car.glb").unwrap(), "car bytes");
        assert_eq!(vfs.stamp("readme.txt"), Some(fnv1a64(b"hello")));

        // Corruption is detected.
        let mut bytes = std::fs::read(&out).unwrap();
        bytes[PACK_HEADER as usize] ^= 0xFF;
        std::fs::write(&out, bytes).unwrap();
        let mut vfs = Vfs::new();
        vfs.mount("base", &out).unwrap();
        assert!(vfs.read("models/car.glb").is_err() || vfs.read("readme.txt").is_err());
    }
}

//! Finding installed mods and deciding which ones run, in what order.
//!
//! 1. [`discover`] scans mod directories: each sub-directory with a
//!    `mod.cfg`, or each `.apak` pack containing one, is a mod.
//! 2. A [`LoadOrder`] (the player's `load_order.txt`) enables/disables mods
//!    and gives their preferred order.
//! 3. [`resolve`] checks every enabled mod against the game ([`Target`]),
//!    its dependencies and conflicts — cascading: a mod whose dependency was
//!    turned off is turned off too — then sorts the survivors so that every
//!    mod comes after what it requires (`requires`, `optional`,
//!    `load_after`) and before `load_before`, keeping the player's order
//!    wherever the constraints allow.
//!
//! Nothing here is fatal: problems become [`Diagnostic`]s and the game
//! starts with whatever set of mods is consistent.

use std::collections::{BTreeSet, HashMap};
use std::fmt;
use std::path::{Path, PathBuf};

use atlas_core::vfs::{PACK_EXT, Pack};

use crate::manifest::{MANIFEST_FILE, Manifest};
use crate::version::Version;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ModSource {
    Dir(PathBuf),
    Pack(PathBuf),
}

/// An installed mod.
#[derive(Clone, Debug)]
pub struct ModInfo {
    pub manifest: Manifest,
    pub source: ModSource,
}

impl ModInfo {
    pub fn id(&self) -> &str {
        &self.manifest.id
    }

    pub fn path(&self) -> &Path {
        match &self.source {
            ModSource::Dir(p) | ModSource::Pack(p) => p,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Level {
    Info,
    Warning,
    Error,
}

#[derive(Clone, Debug)]
pub struct Diagnostic {
    pub level: Level,
    /// The mod concerned, if any.
    pub mod_id: Option<String>,
    pub message: String,
}

impl fmt::Display for Diagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.mod_id {
            Some(id) => write!(f, "[{id}] {}", self.message),
            None => f.write_str(&self.message),
        }
    }
}

fn diag(level: Level, id: Option<&str>, message: String) -> Diagnostic {
    Diagnostic { level, mod_id: id.map(str::to_owned), message }
}

fn read_manifest(path: &Path) -> Result<ModInfo, String> {
    if path.is_dir() {
        let text = std::fs::read_to_string(path.join(MANIFEST_FILE)).map_err(|e| e.to_string())?;
        let manifest = Manifest::parse(&text).map_err(|e| format!("{MANIFEST_FILE}: {e}"))?;
        Ok(ModInfo { manifest, source: ModSource::Dir(path.to_owned()) })
    } else {
        let pack = Pack::open(path).map_err(|e| e.to_string())?;
        let i = pack.entries().iter().position(|e| e.path == MANIFEST_FILE).ok_or(format!("no {MANIFEST_FILE} in pack"))?;
        let bytes = pack.read(i).map_err(|e| e.to_string())?;
        let text = String::from_utf8(bytes).map_err(|_| format!("{MANIFEST_FILE} is not UTF-8"))?;
        let manifest = Manifest::parse(&text).map_err(|e| format!("{MANIFEST_FILE}: {e}"))?;
        Ok(ModInfo { manifest, source: ModSource::Pack(path.to_owned()) })
    }
}

/// Scans `dirs` (missing ones are skipped) for mods. When two copies of the
/// same id are installed, the higher version wins (on a tie, the later
/// directory).
pub fn discover(dirs: &[PathBuf]) -> (Vec<ModInfo>, Vec<Diagnostic>) {
    let mut found: Vec<ModInfo> = Vec::new();
    let mut diags = Vec::new();
    for dir in dirs {
        let Ok(rd) = std::fs::read_dir(dir) else { continue };
        let mut paths: Vec<PathBuf> = rd.filter_map(|e| e.ok().map(|e| e.path())).collect();
        paths.sort();
        for path in paths {
            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if name.starts_with('.') {
                continue;
            }
            let candidate = if path.is_dir() {
                path.join(MANIFEST_FILE).is_file()
            } else {
                path.extension().is_some_and(|e| e.eq_ignore_ascii_case(PACK_EXT))
            };
            if !candidate {
                continue;
            }
            match read_manifest(&path) {
                Ok(info) => {
                    if let Some(prev) = found.iter_mut().find(|m| m.id() == info.id()) {
                        let (keep, drop) = if info.manifest.version >= prev.manifest.version {
                            (info.clone(), prev.clone())
                        } else {
                            (prev.clone(), info.clone())
                        };
                        diags.push(diag(
                            Level::Warning,
                            Some(keep.id()),
                            format!(
                                "installed twice: using {} ({}), ignoring {} ({})",
                                keep.manifest.version,
                                keep.path().display(),
                                drop.manifest.version,
                                drop.path().display()
                            ),
                        ));
                        *prev = keep;
                    } else {
                        found.push(info);
                    }
                }
                Err(e) => diags.push(diag(Level::Error, None, format!("{}: {e}", path.display()))),
            }
        }
    }
    (found, diags)
}

/// The player's mod list: order and on/off state, one mod per line.
///
/// ```text
/// # comments are fine
/// better_roads
/// -monster_trucks      # leading `-` = installed but disabled
/// ```
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LoadOrder {
    entries: Vec<(String, bool)>,
}

impl LoadOrder {
    pub fn parse(text: &str) -> Self {
        let mut entries: Vec<(String, bool)> = Vec::new();
        for line in text.lines() {
            let line = line.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            let (id, on) = match line.strip_prefix('-') {
                Some(rest) => (rest.trim(), false),
                None => (line, true),
            };
            if !entries.iter().any(|(e, _)| e == id) {
                entries.push((id.to_owned(), on));
            }
        }
        Self { entries }
    }

    /// Reads a load order file; a missing file is an empty order.
    pub fn load(path: &Path) -> std::io::Result<Self> {
        match std::fs::read_to_string(path) {
            Ok(t) => Ok(Self::parse(&t)),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Self::default()),
            Err(e) => Err(e),
        }
    }

    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        std::fs::write(path, self.to_text())
    }

    pub fn to_text(&self) -> String {
        let mut s = String::from("# Mod load order: top loads first, later mods override earlier ones.\n# Prefix a line with `-` to disable that mod.\n");
        for (id, on) in &self.entries {
            if !on {
                s.push('-');
            }
            s.push_str(id);
            s.push('\n');
        }
        s
    }

    pub fn entries(&self) -> &[(String, bool)] {
        &self.entries
    }

    pub fn position(&self, id: &str) -> Option<usize> {
        self.entries.iter().position(|(e, _)| e == id)
    }

    pub fn is_enabled(&self, id: &str) -> Option<bool> {
        self.entries.iter().find(|(e, _)| e == id).map(|(_, on)| *on)
    }

    pub fn set_enabled(&mut self, id: &str, on: bool) {
        match self.entries.iter_mut().find(|(e, _)| e == id) {
            Some(e) => e.1 = on,
            None => self.entries.push((id.to_owned(), on)),
        }
    }

    /// Moves a mod to `index` (clamped).
    pub fn move_to(&mut self, id: &str, index: usize) {
        if let Some(i) = self.position(id) {
            let e = self.entries.remove(i);
            self.entries.insert(index.min(self.entries.len()), e);
        }
    }

    /// Appends installed mods the list doesn't know yet (sorted by id).
    /// Returns whether anything changed. Entries of uninstalled mods are
    /// kept, so a re-installed mod gets its old place and state back.
    pub fn sync(&mut self, found: &[ModInfo], new_mods_enabled: bool) -> bool {
        let mut new: Vec<&str> = found.iter().map(ModInfo::id).filter(|id| self.position(id).is_none()).collect();
        new.sort();
        for id in &new {
            self.entries.push(((*id).to_owned(), new_mods_enabled));
        }
        !new.is_empty()
    }
}

/// What mods are checked against.
#[derive(Clone, Debug)]
pub struct Target {
    /// The game's id (`game = ...` in manifests).
    pub game: String,
    /// The game's content/API version (`game_version = ...`).
    pub game_version: Version,
    /// The engine's script ABI version (`api = ...`), see [`crate::API_VERSION`].
    pub api_version: Version,
}

#[derive(Debug, Default)]
pub struct Resolution {
    /// Mods to load, in load order.
    pub active: Vec<ModInfo>,
    /// Installed mods that won't load, with the reason.
    pub inactive: Vec<(ModInfo, String)>,
    pub diagnostics: Vec<Diagnostic>,
}

pub fn resolve(mut found: Vec<ModInfo>, order: &LoadOrder, target: &Target) -> Resolution {
    let rank = |m: &ModInfo| (order.position(m.id()).unwrap_or(usize::MAX), m.id().to_owned());
    found.sort_by_key(rank);

    let mut res = Resolution::default();
    let mut active: Vec<ModInfo> = Vec::new();
    for m in found {
        let man = &m.manifest;
        let reason = if order.is_enabled(m.id()) == Some(false) {
            Some("disabled in the load order".to_owned())
        } else if man.id == target.game {
            Some(format!("the id `{}` is reserved for the game's own content", man.id))
        } else if man.game != target.game {
            Some(format!("made for `{}`, not `{}`", man.game, target.game))
        } else if !man.game_version.matches(&target.game_version) {
            Some(format!("needs game version {}, this is {}", man.game_version, target.game_version))
        } else if man.script.is_some() && !man.api.matches(&target.api_version) {
            Some(format!("built for script API {}, the engine provides {}", man.api, target.api_version))
        } else {
            None
        };
        match reason {
            Some(r) => {
                if order.is_enabled(m.id()) != Some(false) {
                    res.diagnostics.push(diag(Level::Error, Some(m.id()), format!("not loaded: {r}")));
                }
                res.inactive.push((m, r));
            }
            None => active.push(m),
        }
    }

    // Conflicts: the later mod in the order gives way.
    let mut i = 0;
    while i < active.len() {
        let conflict = active[..i].iter().find_map(|earlier| {
            let clash = |a: &ModInfo, b: &ModInfo| {
                a.manifest.conflicts.iter().any(|c| c.id == b.id() && c.req.matches(&b.manifest.version))
            };
            (clash(&active[i], earlier) || clash(earlier, &active[i])).then(|| earlier.id().to_owned())
        });
        match conflict {
            Some(other) => {
                let m = active.remove(i);
                let r = format!("conflicts with `{other}`, which loads earlier");
                res.diagnostics.push(diag(Level::Error, Some(m.id()), format!("not loaded: {r}")));
                res.inactive.push((m, r));
            }
            None => i += 1,
        }
    }

    // Required dependencies, until nothing changes (turning one mod off can
    // break the mods that need it).
    loop {
        let versions: HashMap<String, Version> = active.iter().map(|m| (m.id().to_owned(), m.manifest.version)).collect();
        let broken = active.iter().position(|m| {
            m.manifest.requires.iter().any(|d| versions.get(&d.id).is_none_or(|v| !d.req.matches(v)))
        });
        let Some(i) = broken else { break };
        let m = active.remove(i);
        let d = m.manifest.requires.iter().find(|d| versions.get(&d.id).is_none_or(|v| !d.req.matches(v))).unwrap();
        let r = match versions.get(&d.id) {
            Some(v) => format!("requires `{}` {}, but {v} is installed", d.id, d.req),
            None if res.inactive.iter().any(|(x, _)| x.id() == d.id) => format!("requires `{}`, which is not loaded", d.id),
            None => format!("requires `{}` {}, which is not installed", d.id, d.req),
        };
        res.diagnostics.push(diag(Level::Error, Some(m.id()), format!("not loaded: {r}")));
        res.inactive.push((m, r));
    }
    for m in &active {
        for d in &m.manifest.optional {
            if let Some(o) = active.iter().find(|o| o.id() == d.id)
                && !d.req.matches(&o.manifest.version)
            {
                res.diagnostics.push(diag(
                    Level::Warning,
                    Some(m.id()),
                    format!("works with `{}` {}, but {} is installed", d.id, d.req, o.manifest.version),
                ));
            }
        }
    }

    // Topological sort (Kahn), always taking the ready mod that comes first
    // in the player's order.
    let n = active.len();
    let idx: HashMap<&str, usize> = active.iter().enumerate().map(|(i, m)| (m.id(), i)).collect();
    let mut edges: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n];
    for (i, m) in active.iter().enumerate() {
        let man = &m.manifest;
        let before_me = man.requires.iter().chain(&man.optional).map(|d| d.id.as_str()).chain(man.load_after.iter().map(String::as_str));
        for id in before_me {
            if let Some(&j) = idx.get(id) {
                edges[j].insert(i);
            }
        }
        for id in &man.load_before {
            if let Some(&j) = idx.get(id.as_str()) {
                edges[i].insert(j);
            }
        }
    }
    let mut indegree = vec![0usize; n];
    for e in &edges {
        for &j in e {
            indegree[j] += 1;
        }
    }
    let mut ready: BTreeSet<usize> = (0..n).filter(|&i| indegree[i] == 0).collect();
    let mut sorted = Vec::with_capacity(n);
    while let Some(i) = ready.pop_first() {
        sorted.push(i);
        for &j in &edges[i] {
            indegree[j] -= 1;
            if indegree[j] == 0 {
                ready.insert(j);
            }
        }
    }
    if sorted.len() < n {
        let stuck: Vec<usize> = (0..n).filter(|i| !sorted.contains(i)).collect();
        let names: Vec<&str> = stuck.iter().map(|&i| active[i].id()).collect();
        res.diagnostics.push(diag(
            Level::Warning,
            None,
            format!("ordering cycle between {}; they load in load-order instead", names.join(", ")),
        ));
        sorted.extend(stuck);
    }
    let mut slots: Vec<Option<ModInfo>> = active.into_iter().map(Some).collect();
    res.active = sorted.into_iter().map(|i| slots[i].take().unwrap()).collect();
    res
}

#[cfg(test)]
mod tests {
    use super::*;

    fn m(text: &str) -> ModInfo {
        let manifest = Manifest::parse(&format!("game = g\nversion = 1.0.0\n{text}")).unwrap();
        ModInfo { source: ModSource::Dir(PathBuf::from(&manifest.id)), manifest }
    }

    fn target() -> Target {
        Target { game: "g".into(), game_version: Version::new(0, 1, 0), api_version: Version::new(1, 0, 0) }
    }

    fn ids(r: &Resolution) -> Vec<&str> {
        r.active.iter().map(ModInfo::id).collect()
    }

    #[test]
    fn orders_by_dependencies_then_player_order() {
        let found = vec![
            m("id = c\nrequires.a = ^1"),
            m("id = a"),
            m("id = b\nload_before = a"),
            m("id = d\noptional.c = *"),
        ];
        let order = LoadOrder::parse("d\nc\na\nb\n");
        let r = resolve(found, &order, &target());
        assert_eq!(ids(&r), ["b", "a", "c", "d"]);
        assert!(r.diagnostics.is_empty(), "{:?}", r.diagnostics);
    }

    #[test]
    fn cascades_missing_and_disabled_dependencies() {
        let found = vec![
            m("id = base_mod"),
            m("id = needs_base\nrequires.base_mod = *"),
            m("id = needs_needs\nrequires.needs_base = *"),
            m("id = needs_v2\nrequires.base_mod = ^2"),
            m("id = ghost_fan\nrequires.ghost = *"),
            m("id = wrong_game\ngame = other"),
            m("id = g"),
        ];
        let r = resolve(found, &LoadOrder::parse("-base_mod"), &target());
        assert!(r.active.is_empty(), "{:?}", ids(&r));
        assert_eq!(r.inactive.len(), 7);
        let reason = |id: &str| r.inactive.iter().find(|(m, _)| m.id() == id).unwrap().1.clone();
        assert!(reason("needs_needs").contains("needs_base"));
        assert!(reason("ghost_fan").contains("not installed"));
    }

    #[test]
    fn conflicts_drop_the_later_mod() {
        let found = vec![m("id = x\nconflicts.y = *"), m("id = y"), m("id = z\nrequires.y = *")];
        let r = resolve(found, &LoadOrder::parse("y\nx\nz"), &target());
        assert_eq!(ids(&r), ["y", "z"]);
    }

    #[test]
    fn cycles_fall_back_to_player_order() {
        let found = vec![m("id = p\nload_after = q"), m("id = q\nload_after = p")];
        let r = resolve(found, &LoadOrder::parse("q\np"), &target());
        assert_eq!(ids(&r), ["q", "p"]);
        assert_eq!(r.diagnostics.len(), 1);
    }

    #[test]
    fn load_order_text_roundtrip() {
        let mut o = LoadOrder::parse("a\n-b # off\n\na\n");
        assert_eq!(o.entries().len(), 2);
        assert!(o.sync(&[m("id = c")], false));
        o.move_to("c", 0);
        let o2 = LoadOrder::parse(&o.to_text());
        assert_eq!(o2, o);
        assert_eq!(o2.is_enabled("c"), Some(false));
    }
}

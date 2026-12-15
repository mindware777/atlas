//! `mod.cfg`: what a mod is, what it needs, and how it is ordered.
//!
//! ```text
//! id          = monster_trucks          # [a-z0-9_], unique, also its namespace
//! name        = Monster Trucks
//! version     = 1.2.0
//! authors     = Alice, Bob
//! description = Big wheels.
//!
//! game         = libreworld             # which game this mod is for
//! game_version = ^0.1                   # game data/API versions it supports
//!
//! script = scripts/main.wasm            # optional code (sandboxed WebAssembly)
//! api    = ^1                           # atlas script ABI it was built against
//!
//! requires.better_roads = ^1.0          # must be active, at a matching version
//! optional.weather      = >=0.3         # ordered before us if present
//! conflicts.old_trucks  = *             # never together
//! load_after  = some_mod, other_mod     # ordering hints only
//! load_before = late_mod
//! ```

use std::fmt;

use atlas_core::config::Config;

use crate::version::{Version, VersionReq};

pub const MANIFEST_FILE: &str = "mod.cfg";

#[derive(Clone, Debug)]
pub struct Dependency {
    pub id: String,
    pub req: VersionReq,
}

#[derive(Clone, Debug)]
pub struct Manifest {
    pub id: String,
    pub name: String,
    pub version: Version,
    pub authors: Vec<String>,
    pub description: String,
    pub game: String,
    pub game_version: VersionReq,
    /// Virtual path (inside the mod) of its WebAssembly module.
    pub script: Option<String>,
    pub api: VersionReq,
    pub requires: Vec<Dependency>,
    pub optional: Vec<Dependency>,
    pub conflicts: Vec<Dependency>,
    pub load_after: Vec<String>,
    pub load_before: Vec<String>,
}

#[derive(Debug)]
pub struct ManifestError(pub String);

impl fmt::Display for ManifestError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ManifestError {}

/// Mod ids double as content namespaces (`monster_trucks:truck`) and file
/// names, so they are kept boring: lowercase ASCII, digits and `_`,
/// starting with a letter, at most 48 characters.
pub fn is_valid_id(id: &str) -> bool {
    (1..=48).contains(&id.len())
        && id.as_bytes()[0].is_ascii_lowercase()
        && id.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
}

fn list(v: Option<&str>) -> Vec<String> {
    v.map(|s| s.split(',').map(str::trim).filter(|x| !x.is_empty()).map(str::to_owned).collect()).unwrap_or_default()
}

impl Manifest {
    pub fn parse(text: &str) -> Result<Self, ManifestError> {
        let cfg = Config::parse(text).map_err(|e| ManifestError(e.to_string()))?;
        let req_str = |k: &str| cfg.get_str(k).filter(|s| !s.is_empty());
        let need = |k: &str| req_str(k).ok_or_else(|| ManifestError(format!("missing `{k}`")));
        let ver_req = |k: &str, v: &str| v.parse::<VersionReq>().map_err(|e| ManifestError(format!("`{k}`: {e}")));

        let id = need("id")?.to_owned();
        if !is_valid_id(&id) {
            return Err(ManifestError(format!("`id = {id}`: use 1-48 of [a-z0-9_], starting with a letter")));
        }
        let version = need("version")?.parse().map_err(|e| ManifestError(format!("`version`: {e}")))?;

        let deps = |prefix: &str| -> Result<Vec<Dependency>, ManifestError> {
            let mut out = Vec::new();
            for key in cfg.keys().filter(|k| k.starts_with(prefix)) {
                let dep = &key[prefix.len()..];
                if !is_valid_id(dep) {
                    return Err(ManifestError(format!("`{key}`: `{dep}` is not a valid mod id")));
                }
                if dep == id {
                    return Err(ManifestError(format!("`{key}`: a mod cannot refer to itself")));
                }
                let req = match req_str(key) {
                    Some(v) => ver_req(key, v)?,
                    None => VersionReq::any(),
                };
                out.push(Dependency { id: dep.to_owned(), req });
            }
            Ok(out)
        };
        let requires = deps("requires.")?;
        let optional = deps("optional.")?;
        let conflicts = deps("conflicts.")?;

        for key in cfg.keys() {
            let known = matches!(
                key,
                "id" | "name"
                    | "version"
                    | "authors"
                    | "description"
                    | "game"
                    | "game_version"
                    | "script"
                    | "api"
                    | "load_after"
                    | "load_before"
            ) || ["requires.", "optional.", "conflicts."].iter().any(|p| key.starts_with(p));
            if !known {
                return Err(ManifestError(format!("unknown key `{key}`")));
            }
        }

        let script = match req_str("script") {
            Some(s) => Some(
                atlas_core::vfs::normalize(s).ok_or_else(|| ManifestError(format!("`script = {s}`: invalid path")))?,
            ),
            None => None,
        };
        Ok(Self {
            name: req_str("name").unwrap_or(&id).to_owned(),
            version,
            authors: list(cfg.get_str("authors")),
            description: cfg.get_str("description").unwrap_or("").to_owned(),
            game: need("game")?.to_owned(),
            game_version: match req_str("game_version") {
                Some(v) => ver_req("game_version", v)?,
                None => VersionReq::any(),
            },
            script,
            api: match req_str("api") {
                Some(v) => ver_req("api", v)?,
                None => VersionReq::any(),
            },
            requires,
            optional,
            conflicts,
            load_after: list(cfg.get_str("load_after")),
            load_before: list(cfg.get_str("load_before")),
            id,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_full_manifest() {
        let m = Manifest::parse(
            "id = trucks\nversion = 1.2\ngame = demo\nrequires.roads = ^1\noptional.weather =\n\
             conflicts.old = *\nload_after = a, b\nscript = Scripts/Main.wasm\nauthors = A, B\n",
        )
        .unwrap();
        assert_eq!(m.id, "trucks");
        assert_eq!(m.name, "trucks");
        assert_eq!(m.version, Version::new(1, 2, 0));
        assert_eq!(m.requires[0].id, "roads");
        assert!(m.optional[0].req.matches(&Version::new(9, 0, 0)));
        assert_eq!(m.load_after, ["a", "b"]);
        assert_eq!(m.script.as_deref(), Some("scripts/main.wasm"));
        assert_eq!(m.authors.len(), 2);
    }

    #[test]
    fn rejects_bad_manifests() {
        assert!(Manifest::parse("version = 1\ngame = g").is_err());
        assert!(Manifest::parse("id = Bad-Id\nversion = 1\ngame = g").is_err());
        assert!(Manifest::parse("id = a\nversion = 1\ngame = g\nrequires.a = *").is_err());
        assert!(Manifest::parse("id = a\nversion = 1\ngame = g\ncolour = red").is_err());
        assert!(Manifest::parse("id = a\nversion = 1\ngame = g\nscript = ../x.wasm").is_err());
    }
}

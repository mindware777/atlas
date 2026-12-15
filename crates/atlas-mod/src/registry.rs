//! Typed content registries with namespaced ids.
//!
//! Games keep their moddable content — vehicles, items, NPC types, ... — in
//! registries instead of hard-coded tables. Every entry has a stable string
//! id `namespace:name`, where the namespace is the game's id for base
//! content and the mod's id for mod content. Mods then add entries, replace
//! entries of others (`libreworld:sedan` re-tuned by a mod), or remove them.
//!
//! * [`Handle`]s are dense indices, fast to store and compare, but valid
//!   only for this session: the set of mods decides the numbering.
//! * Save files must store ids ([`Registry::id`]) and resolve them again on
//!   load ([`Registry::lookup`]); content from a mod that was uninstalled
//!   then simply fails to resolve and the game can drop or replace it.
//!
//! Every change records which mod made it, for error messages and a
//! "who changed what" report.

use std::collections::HashMap;
use std::fmt;
use std::marker::PhantomData;

use crate::manifest::is_valid_id;

/// Session-local index of a registry entry.
pub struct Handle<T> {
    index: u32,
    _t: PhantomData<fn() -> T>,
}

impl<T> Handle<T> {
    pub fn index(self) -> usize {
        self.index as usize
    }
}

impl<T> Clone for Handle<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for Handle<T> {}
impl<T> PartialEq for Handle<T> {
    fn eq(&self, o: &Self) -> bool {
        self.index == o.index
    }
}
impl<T> Eq for Handle<T> {}
impl<T> std::hash::Hash for Handle<T> {
    fn hash<H: std::hash::Hasher>(&self, h: &mut H) {
        self.index.hash(h);
    }
}
impl<T> fmt::Debug for Handle<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Handle({})", self.index)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RegistryError {
    InvalidId(String),
    Duplicate { id: String, defined_by: String },
    Missing(String),
    Frozen,
}

impl fmt::Display for RegistryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RegistryError::InvalidId(id) => write!(f, "`{id}` is not a valid id (expected `namespace:name`, [a-z0-9_/.])"),
            RegistryError::Duplicate { id, defined_by } => {
                write!(f, "`{id}` already exists (defined by `{defined_by}`); use replace to override it")
            }
            RegistryError::Missing(id) => write!(f, "`{id}` does not exist"),
            RegistryError::Frozen => f.write_str("registry is frozen"),
        }
    }
}

impl std::error::Error for RegistryError {}

/// Expands a possibly short id: `truck` written by mod `monster_trucks`
/// becomes `monster_trucks:truck`; `libreworld:sedan` stays as is.
pub fn qualify(namespace: &str, id: &str) -> Result<String, RegistryError> {
    let full = if id.contains(':') { id.to_owned() } else { format!("{namespace}:{id}") };
    let (ns, name) = full.split_once(':').unwrap();
    let name_ok = !name.is_empty()
        && name.len() <= 128
        && name.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'_' | b'/' | b'.'));
    if is_valid_id(ns) && name_ok { Ok(full) } else { Err(RegistryError::InvalidId(full)) }
}

struct Entry<T> {
    id: String,
    value: T,
    defined_by: String,
    /// Mods that replaced the value, in order.
    changed_by: Vec<String>,
    removed: bool,
}

/// What happened to one entry, for reports.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Provenance<'a> {
    pub id: &'a str,
    pub defined_by: &'a str,
    pub changed_by: &'a [String],
    pub removed: bool,
}

pub struct Registry<T> {
    kind: &'static str,
    entries: Vec<Entry<T>>,
    by_id: HashMap<String, u32>,
    frozen: bool,
}

impl<T> Registry<T> {
    /// `kind` names the content for messages ("vehicle", "item").
    pub fn new(kind: &'static str) -> Self {
        Self { kind, entries: Vec::new(), by_id: HashMap::new(), frozen: false }
    }

    pub fn kind(&self) -> &'static str {
        self.kind
    }

    fn check(&self) -> Result<(), RegistryError> {
        if self.frozen { Err(RegistryError::Frozen) } else { Ok(()) }
    }

    /// Adds a new entry. `owner` is the namespace of whoever adds it (game
    /// or mod id); short ids are qualified with it.
    pub fn register(&mut self, owner: &str, id: &str, value: T) -> Result<Handle<T>, RegistryError> {
        self.check()?;
        let id = qualify(owner, id)?;
        if let Some(&i) = self.by_id.get(&id) {
            let e = &self.entries[i as usize];
            if !e.removed {
                return Err(RegistryError::Duplicate { id, defined_by: e.defined_by.clone() });
            }
            // Re-adding a removed entry revives its slot.
            let e = &mut self.entries[i as usize];
            e.value = value;
            e.removed = false;
            e.changed_by.push(owner.to_owned());
            return Ok(Handle { index: i, _t: PhantomData });
        }
        let index = self.entries.len() as u32;
        self.entries.push(Entry { id: id.clone(), value, defined_by: owner.to_owned(), changed_by: Vec::new(), removed: false });
        self.by_id.insert(id, index);
        Ok(Handle { index, _t: PhantomData })
    }

    /// Replaces the value of an existing entry (a mod re-tuning base
    /// content). The handle stays the same.
    pub fn replace(&mut self, owner: &str, id: &str, value: T) -> Result<Handle<T>, RegistryError> {
        self.check()?;
        let id = qualify(owner, id)?;
        let i = *self.by_id.get(&id).ok_or_else(|| RegistryError::Missing(id.clone()))?;
        let e = &mut self.entries[i as usize];
        if e.removed {
            return Err(RegistryError::Missing(id));
        }
        e.value = value;
        e.changed_by.push(owner.to_owned());
        Ok(Handle { index: i, _t: PhantomData })
    }

    /// Adds or replaces.
    pub fn insert(&mut self, owner: &str, id: &str, value: T) -> Result<Handle<T>, RegistryError> {
        let full = qualify(owner, id)?;
        if self.lookup(&full).is_some() { self.replace(owner, &full, value) } else { self.register(owner, &full, value) }
    }

    /// Edits an entry in place.
    pub fn modify(&mut self, owner: &str, id: &str, f: impl FnOnce(&mut T)) -> Result<Handle<T>, RegistryError> {
        self.check()?;
        let id = qualify(owner, id)?;
        let h = self.lookup(&id).ok_or(RegistryError::Missing(id))?;
        let e = &mut self.entries[h.index()];
        f(&mut e.value);
        e.changed_by.push(owner.to_owned());
        Ok(h)
    }

    /// Removes an entry (it no longer resolves or iterates; its slot is kept
    /// so other handles stay valid).
    pub fn remove(&mut self, owner: &str, id: &str) -> Result<(), RegistryError> {
        self.check()?;
        let id = qualify(owner, id)?;
        let h = self.lookup(&id).ok_or(RegistryError::Missing(id))?;
        let e = &mut self.entries[h.index()];
        e.removed = true;
        e.changed_by.push(owner.to_owned());
        Ok(())
    }

    /// Ends the loading phase: further changes are errors. Gameplay code
    /// can then rely on handles and contents being fixed.
    pub fn freeze(&mut self) {
        self.frozen = true;
    }

    pub fn is_frozen(&self) -> bool {
        self.frozen
    }

    /// Resolves a full id (`ns:name`).
    pub fn lookup(&self, id: &str) -> Option<Handle<T>> {
        let &i = self.by_id.get(id)?;
        (!self.entries[i as usize].removed).then_some(Handle { index: i, _t: PhantomData })
    }

    /// Resolves an id that may be short, relative to `namespace`.
    pub fn lookup_in(&self, namespace: &str, id: &str) -> Option<Handle<T>> {
        self.lookup(&qualify(namespace, id).ok()?)
    }

    pub fn get(&self, h: Handle<T>) -> &T {
        &self.entries[h.index()].value
    }

    pub fn id(&self, h: Handle<T>) -> &str {
        &self.entries[h.index()].id
    }

    /// Live entries in registration order.
    pub fn iter(&self) -> impl Iterator<Item = (Handle<T>, &str, &T)> {
        self.entries
            .iter()
            .enumerate()
            .filter(|(_, e)| !e.removed)
            .map(|(i, e)| (Handle { index: i as u32, _t: PhantomData }, e.id.as_str(), &e.value))
    }

    /// Number of live entries.
    pub fn len(&self) -> usize {
        self.entries.iter().filter(|e| !e.removed).count()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Who defined and changed each entry (including removed ones).
    pub fn provenance(&self) -> impl Iterator<Item = Provenance<'_>> {
        self.entries.iter().map(|e| Provenance {
            id: &e.id,
            defined_by: &e.defined_by,
            changed_by: &e.changed_by,
            removed: e.removed,
        })
    }
}

impl<T> std::ops::Index<Handle<T>> for Registry<T> {
    type Output = T;
    fn index(&self, h: Handle<T>) -> &T {
        self.get(h)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn register_replace_remove() {
        let mut r: Registry<u32> = Registry::new("vehicle");
        let sedan = r.register("game", "sedan", 1).unwrap();
        assert!(matches!(r.register("game", "sedan", 2), Err(RegistryError::Duplicate { .. })));
        let truck = r.register("trucks", "truck", 10).unwrap();
        assert_eq!(r.id(truck), "trucks:truck");
        assert_eq!(r.replace("tuning", "game:sedan", 5).unwrap(), sedan);
        assert_eq!(r[sedan], 5);
        assert_eq!(r.lookup_in("trucks", "truck"), Some(truck));
        r.remove("purist", "trucks:truck").unwrap();
        assert_eq!(r.lookup("trucks:truck"), None);
        assert_eq!(r.len(), 1);
        let p: Vec<_> = r.provenance().collect();
        assert_eq!(p[0].changed_by, ["tuning"]);
        assert!(p[1].removed);
        r.freeze();
        assert_eq!(r.register("x", "y", 0), Err(RegistryError::Frozen));
        assert!(qualify("ok", "Bad Name").is_err());
        assert!(qualify("ok", "Nope:x").is_err());
    }
}

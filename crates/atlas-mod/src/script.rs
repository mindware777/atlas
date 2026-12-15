//! Running mod code: one sandboxed WebAssembly instance per mod.
//!
//! # The script ABI (version [`API_VERSION`])
//!
//! A mod's module may export (all optional):
//!
//! | export | called |
//! |---|---|
//! | `atlas_init() -> i32` | once after loading; non-zero = failed to start |
//! | `atlas_update(dt: f32)` | every frame |
//! | `atlas_event(topic: i32, len: i32)` | when the game broadcasts an event; read the payload with `atlas.event_read` |
//!
//! The engine provides these imports in module `atlas` (games add their own
//! modules, e.g. `game`, through the [`Linker`]):
//!
//! | import | does |
//! |---|---|
//! | `log(level: i32, ptr: i32, len: i32)` | log a UTF-8 message (0 debug, 1 info, 2 warn, 3 error) |
//! | `api_version() -> i32` | `major << 16 \| minor << 8 \| patch` |
//! | `time() -> f64` | seconds since scripts started |
//! | `mod_id(ptr: i32, cap: i32) -> i32` | copy own id, returns its length |
//! | `file_size(ptr: i32, len: i32) -> i64` | size of a virtual file, -1 if missing |
//! | `file_read(ptr: i32, len: i32, buf: i32, cap: i32) -> i64` | copy up to `cap` bytes of a virtual file, returns its size or -1 |
//! | `event_read(buf: i32, cap: i32) -> i32` | copy the current event payload, returns its length |
//!
//! # Interaction model
//!
//! Scripts never hold references into the game. The game *writes* what
//! scripts may know into each mod's context before calling them (a
//! snapshot) and *drains* what they asked for afterwards (a command queue),
//! see [`Scripts::for_each`]. That keeps the game in charge of when and
//! whether a request happens, makes scripts unable to break invariants, and
//! keeps borrowing simple.
//!
//! Every call runs with an instruction budget; a script that traps or runs
//! out of budget is switched off with a diagnostic, and the game goes on.

use std::sync::Arc;
use std::time::Instant;

use atlas_core::vfs::Vfs;
use atlas_core::{debug, error, info, warn};

use crate::resolve::{Diagnostic, Level, ModInfo};
use crate::version::Version;
use crate::wasm::{Caller, Instance, Limits, Linker, Module, Trap, Val};

/// Version of the script ABI described above. Mods state the versions they
/// work with (`api = ^1`). Bump the minor version when adding imports, the
/// major version when changing or removing them.
pub const API_VERSION: Version = Version::new(1, 0, 0);

/// Host-side state of one mod's instance.
pub struct ScriptCtx<T> {
    mod_id: String,
    vfs: Arc<Vfs>,
    time: f64,
    event: Vec<u8>,
    /// Game-defined state: snapshot for the script, queued commands, ...
    pub user: T,
}

impl<T> ScriptCtx<T> {
    pub fn mod_id(&self) -> &str {
        &self.mod_id
    }

    pub fn vfs(&self) -> &Vfs {
        &self.vfs
    }
}

/// Instruction budgets per call kind.
#[derive(Clone, Copy, Debug)]
pub struct Budget {
    pub init: u64,
    pub update: u64,
    pub event: u64,
}

impl Default for Budget {
    fn default() -> Self {
        // Roughly 0.5 s, 5 ms and 2 ms of interpretation on a desktop CPU.
        Self { init: 50_000_000, update: 500_000, event: 200_000 }
    }
}

pub struct Script<T> {
    mod_id: String,
    instance: Instance<ScriptCtx<T>>,
    update: Option<u32>,
    event: Option<u32>,
    failed: Option<String>,
    /// Smoothed wall time spent in this script per frame, milliseconds.
    cost_ms: f32,
}

impl<T> Script<T> {
    pub fn mod_id(&self) -> &str {
        &self.mod_id
    }

    /// Why the script was switched off, if it was.
    pub fn failure(&self) -> Option<&str> {
        self.failed.as_deref()
    }

    pub fn cost_ms(&self) -> f32 {
        self.cost_ms
    }

    pub fn memory_bytes(&self) -> usize {
        self.instance.memory().len()
    }
}

pub struct Scripts<T> {
    scripts: Vec<Script<T>>,
    pub budget: Budget,
    started: Instant,
}

fn level_log(id: &str, level: i32, msg: &str) {
    match level {
        i32::MIN..=0 => debug!("[mod {id}] {msg}"),
        1 => info!("[mod {id}] {msg}"),
        2 => warn!("[mod {id}] {msg}"),
        _ => error!("[mod {id}] {msg}"),
    }
}

impl<T: 'static> Scripts<T> {
    /// A linker with the engine's `atlas` imports. Add the game's own
    /// functions to it, then pass it to [`Scripts::load`].
    pub fn linker() -> Linker<ScriptCtx<T>> {
        let mut l = Linker::new();
        l.func("atlas", "log", |c: &mut Caller<ScriptCtx<T>>, level: i32, ptr: u32, len: u32| -> Result<(), Trap> {
            let msg = c.read_str(ptr, len.min(4096))?;
            level_log(&c.data_ref().mod_id, level, msg);
            Ok(())
        });
        l.func("atlas", "api_version", |_: &mut Caller<ScriptCtx<T>>| -> i32 {
            (API_VERSION.major << 16 | API_VERSION.minor << 8 | API_VERSION.patch) as i32
        });
        l.func("atlas", "time", |c: &mut Caller<ScriptCtx<T>>| -> f64 { c.data_ref().time });
        l.func("atlas", "mod_id", |c: &mut Caller<ScriptCtx<T>>, buf: u32, cap: u32| -> Result<i32, Trap> {
            let id = c.data_ref().mod_id.clone();
            let n = id.len().min(cap as usize);
            c.write(buf, &id.as_bytes()[..n])?;
            Ok(id.len() as i32)
        });
        l.func("atlas", "file_size", |c: &mut Caller<ScriptCtx<T>>, ptr: u32, len: u32| -> Result<i64, Trap> {
            let path = c.read_string(ptr, len)?;
            Ok(c.data_ref().vfs.read(&path).map_or(-1, |b| b.len() as i64))
        });
        l.func(
            "atlas",
            "file_read",
            |c: &mut Caller<ScriptCtx<T>>, ptr: u32, len: u32, buf: u32, cap: u32| -> Result<i64, Trap> {
                let path = c.read_string(ptr, len)?;
                let Ok(bytes) = c.data_ref().vfs.read(&path) else { return Ok(-1) };
                let n = bytes.len().min(cap as usize);
                c.write(buf, &bytes[..n])?;
                Ok(bytes.len() as i64)
            },
        );
        l.func("atlas", "event_read", |c: &mut Caller<ScriptCtx<T>>, buf: u32, cap: u32| -> Result<i32, Trap> {
            let (ctx, mem) = c.parts();
            let n = ctx.event.len().min(cap as usize);
            let dst = mem.get_mut(buf as usize..buf as usize + n).ok_or(Trap::MemoryOutOfBounds)?;
            dst.copy_from_slice(&ctx.event[..n]);
            Ok(ctx.event.len() as i32)
        });
        l
    }

    /// Instantiates the script of every mod in `mods` that has one (in load
    /// order) and runs `atlas_init`. The script file is read from the mod's
    /// own files, so other mods cannot replace it. `make` creates each
    /// mod's game state.
    pub fn load(
        mods: &[ModInfo],
        vfs: &Arc<Vfs>,
        linker: &Linker<ScriptCtx<T>>,
        limits: Limits,
        budget: Budget,
        mut make: impl FnMut(&ModInfo) -> T,
    ) -> (Self, Vec<Diagnostic>) {
        let mut this = Self { scripts: Vec::new(), budget, started: Instant::now() };
        let mut diags = Vec::new();
        for m in mods {
            let Some(path) = &m.manifest.script else { continue };
            let fail = |msg: String| Diagnostic { level: Level::Error, mod_id: Some(m.id().to_owned()), message: msg };
            let t = Instant::now();
            let bytes = match vfs.read_from(m.id(), path) {
                Ok(b) => b,
                Err(e) => {
                    diags.push(fail(format!("script `{path}`: {e}")));
                    continue;
                }
            };
            let module = match Module::parse(&bytes) {
                Ok(m) => Arc::new(m),
                Err(e) => {
                    diags.push(fail(format!("script `{path}` is not a usable WebAssembly module: {e}")));
                    continue;
                }
            };
            let ctx = ScriptCtx { mod_id: m.id().to_owned(), vfs: vfs.clone(), time: 0.0, event: Vec::new(), user: make(m) };
            let mut instance = match Instance::new(module, linker, ctx, limits) {
                Ok(i) => i,
                Err(e) => {
                    diags.push(fail(format!("script `{path}`: {e}")));
                    continue;
                }
            };
            let typed = |inst: &Instance<ScriptCtx<T>>, name: &str, params: &[crate::wasm::ValType]| -> Result<Option<u32>, String> {
                match inst.func(name) {
                    None => Ok(None),
                    Some(f) if inst.func_type(f).params == params => Ok(Some(f)),
                    Some(f) => Err(format!("export `{name}` has type {}, expected {params:?}", inst.func_type(f))),
                }
            };
            use crate::wasm::ValType::{F32, I32};
            let exports = (|| Ok::<_, String>((typed(&instance, "atlas_update", &[F32])?, typed(&instance, "atlas_event", &[I32, I32])?, typed(&instance, "atlas_init", &[])?)))();
            let (update, event, init) = match exports {
                Ok(e) => e,
                Err(e) => {
                    diags.push(fail(format!("script `{path}`: {e}")));
                    continue;
                }
            };
            if let Some(init) = init {
                instance.set_fuel(budget.init);
                match instance.call_func(init, &[]) {
                    Ok(r) if r.first().and_then(Val::as_i32).unwrap_or(0) != 0 => {
                        diags.push(fail(format!("atlas_init returned {:?}; script disabled", r[0])));
                        continue;
                    }
                    Ok(_) => {}
                    Err(t) => {
                        diags.push(fail(format!("atlas_init trapped: {t}; script disabled")));
                        continue;
                    }
                }
            }
            info!(
                "mod {}: script loaded ({} KiB, {:.1} ms)",
                m.id(),
                bytes.len() / 1024,
                t.elapsed().as_secs_f64() * 1000.0
            );
            this.scripts.push(Script { mod_id: m.id().to_owned(), instance, update, event, failed: None, cost_ms: 0.0 });
        }
        (this, diags)
    }

    fn disable(s: &mut Script<T>, what: &str, t: Trap) -> Diagnostic {
        let msg = format!("{what} trapped: {t}; script disabled");
        error!("[mod {}] {msg}", s.mod_id);
        s.failed = Some(msg.clone());
        Diagnostic { level: Level::Error, mod_id: Some(s.mod_id.clone()), message: msg }
    }

    /// Calls `atlas_update(dt)` on every running script. Returns new failures.
    pub fn update(&mut self, dt: f32) -> Vec<Diagnostic> {
        let now = self.started.elapsed().as_secs_f64();
        let mut out = Vec::new();
        for s in self.scripts.iter_mut().filter(|s| s.failed.is_none()) {
            s.instance.data_mut().time = now;
            let Some(f) = s.update else { continue };
            let t = Instant::now();
            s.instance.set_fuel(self.budget.update);
            if let Err(e) = s.instance.call_func(f, &[Val::F32(dt)]) {
                out.push(Self::disable(s, "atlas_update", e));
            }
            let ms = t.elapsed().as_secs_f32() * 1000.0;
            s.cost_ms += (ms - s.cost_ms) * 0.05;
        }
        out
    }

    /// Broadcasts an event to every running script exporting `atlas_event`.
    pub fn event(&mut self, topic: i32, payload: &[u8]) -> Vec<Diagnostic> {
        let mut out = Vec::new();
        for s in self.scripts.iter_mut().filter(|s| s.failed.is_none()) {
            let Some(f) = s.event else { continue };
            s.instance.data_mut().event = payload.to_vec();
            s.instance.set_fuel(self.budget.event);
            if let Err(e) = s.instance.call_func(f, &[Val::I32(topic), Val::I32(payload.len() as i32)]) {
                out.push(Self::disable(s, "atlas_event", e));
            }
            s.instance.data_mut().event.clear();
        }
        out
    }

    /// Visits every running script's game state (to write snapshots before
    /// calls and drain command queues after).
    pub fn for_each(&mut self, mut f: impl FnMut(&str, &mut T)) {
        for s in self.scripts.iter_mut().filter(|s| s.failed.is_none()) {
            let ctx = s.instance.data_mut();
            f(&ctx.mod_id, &mut ctx.user);
        }
    }

    pub fn scripts(&self) -> &[Script<T>] {
        &self.scripts
    }

    pub fn running(&self) -> usize {
        self.scripts.iter().filter(|s| s.failed.is_none()).count()
    }

    /// Total smoothed script time per frame, milliseconds.
    pub fn cost_ms(&self) -> f32 {
        self.scripts.iter().filter(|s| s.failed.is_none()).map(|s| s.cost_ms).sum()
    }
}

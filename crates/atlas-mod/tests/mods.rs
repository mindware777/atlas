//! End to end: base content + mod folders → resolved mod set → VFS with
//! overrides → scripts talking to a game through snapshot/command queues.

use std::path::{Path, PathBuf};

use atlas_mod::wasm::{Caller, Limits};
use atlas_mod::{Budget, LoadOrder, Mods, ModsDesc, ScriptCtx, Scripts, Version};

fn put(root: &Path, rel: &str, data: &[u8]) {
    let p = root.join(rel);
    std::fs::create_dir_all(p.parent().unwrap()).unwrap();
    std::fs::write(p, data).unwrap();
}

fn setup(tag: &str) -> (PathBuf, ModsDesc<'static>) {
    let root = std::env::temp_dir().join(format!("atlas-mods-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let base = root.join("base");
    let mods = root.join("mods");
    put(&base, "data/greeting.txt", b"base hello");
    put(&base, "models/car.glb", b"base car");

    put(&mods, "hello/mod.cfg", b"id = hello\nversion = 1.0.0\ngame = demo\ngame_version = ^0.3\nscript = hello.wasm\napi = ^1\n");
    put(&mods, "hello/hello.wasm", include_bytes!("fixtures/hello_mod.wasm"));
    put(&mods, "hello/data/greeting.txt", b"modded hello");

    put(&mods, "spin/mod.cfg", b"id = spin\nversion = 0.1.0\ngame = demo\nscript = spin.wasm\nload_after = hello\n");
    put(&mods, "spin/spin.wasm", include_bytes!("fixtures/spin_mod.wasm"));

    put(&mods, "cars/mod.cfg", b"id = cars\nversion = 2.0.0\ngame = demo\nrequires.hello = ^1\n");
    put(&mods, "cars/models/Car.GLB", b"modded car");

    put(&mods, "orphan/mod.cfg", b"id = orphan\nversion = 1.0.0\ngame = demo\nrequires.missing = *\n");
    put(&mods, "future/mod.cfg", b"id = future\nversion = 1.0.0\ngame = demo\ngame_version = ^2\n");
    put(&mods, "broken/mod.cfg", b"this is not a manifest\n");

    let desc = ModsDesc {
        game: "demo",
        game_version: Version::new(0, 3, 1),
        base: vec![("demo".into(), base)],
        mod_dirs: vec![mods, root.join("does-not-exist")],
        load_order: Some(root.join("load_order.txt")),
        new_mods_enabled: true,
    };
    (root, desc)
}

#[derive(Default)]
struct Game {
    notices: Vec<String>,
    spawns: Vec<(f32, f32)>,
}

#[test]
fn mods_end_to_end() {
    let (root, desc) = setup("e2e");
    let mods = Mods::load(&desc).unwrap();

    let active: Vec<&str> = mods.active.iter().map(|m| m.id()).collect();
    assert_eq!(active, ["hello", "cars", "spin"]);
    let inactive: Vec<&str> = mods.inactive.iter().map(|(m, _)| m.id()).collect();
    assert_eq!(inactive.len(), 2, "{inactive:?}");
    assert!(mods.diagnostics.iter().any(|d| d.message.contains("broken") || d.message.contains("mod.cfg")));
    assert_eq!(mods.fingerprint(), ["hello@1.0.0", "cars@2.0.0", "spin@0.1.0"]);

    // Overrides through the VFS.
    assert_eq!(mods.vfs.read_string("data/greeting.txt").unwrap(), "modded hello");
    assert_eq!(mods.vfs.read_string("models/car.glb").unwrap(), "modded car");
    assert_eq!(mods.vfs.origin("models/car.glb"), Some("cars"));

    // The player's load order was written with the newly found mods.
    let order = LoadOrder::load(&root.join("load_order.txt")).unwrap();
    assert!(order.position("hello").is_some() && order.position("future").is_some());

    // Scripts.
    let mut linker = Scripts::<Game>::linker();
    linker.func("game", "notify", |c: &mut Caller<ScriptCtx<Game>>, p: u32, n: u32| -> Result<(), atlas_mod::wasm::Trap> {
        let s = c.read_string(p, n)?;
        c.data().user.notices.push(s);
        Ok(())
    });
    linker.func("game", "spawn", |c: &mut Caller<ScriptCtx<Game>>, x: f32, z: f32| {
        c.data().user.spawns.push((x, z));
    });
    let (mut scripts, diags) = Scripts::load(&mods.active, &mods.vfs, &linker, Limits::default(), Budget::default(), |_| Game::default());
    assert!(diags.is_empty(), "{diags:?}");
    assert_eq!(scripts.running(), 2);

    let mut notices = Vec::new();
    let mut spawns = Vec::new();
    for frame in 0..4 {
        let failures = scripts.update(0.02);
        if frame == 0 {
            // The spinning mod runs out of budget and is switched off.
            assert_eq!(failures.len(), 1);
            assert_eq!(failures[0].mod_id.as_deref(), Some("spin"));
        } else {
            assert!(failures.is_empty());
        }
        scripts.for_each(|_, g| {
            notices.append(&mut g.notices);
            spawns.append(&mut g.spawns);
        });
    }
    assert_eq!(scripts.running(), 1);
    assert_eq!(notices, ["modded hello"]);
    assert_eq!(spawns, [(1.5, 2.0)]);

    assert!(scripts.event(7, b"payload!").is_empty());
    scripts.for_each(|id, g| {
        assert_eq!(id, "hello");
        assert_eq!(g.notices, ["payload!"]);
    });
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn disabled_dependency_cascades() {
    let (root, desc) = setup("cascade");
    std::fs::write(root.join("load_order.txt"), "-hello\n").unwrap();
    let mods = Mods::load(&desc).unwrap();
    let active: Vec<&str> = mods.active.iter().map(|m| m.id()).collect();
    assert_eq!(active, ["spin"]);
    assert_eq!(mods.vfs.read_string("data/greeting.txt").unwrap(), "base hello");
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn packed_mods_load_like_folders() {
    let (root, desc) = setup("packed");
    let mods_dir = desc.mod_dirs[0].clone();
    // Ship `cars` as a single pack file instead of a folder.
    atlas_core::vfs::write_pack(&mods_dir.join("cars"), &mods_dir.join("cars.apak")).unwrap();
    std::fs::remove_dir_all(mods_dir.join("cars")).unwrap();
    let mods = Mods::load(&desc).unwrap();
    let cars = mods.active.iter().find(|m| m.id() == "cars").expect("packed mod is active");
    assert!(matches!(cars.source, atlas_mod::resolve::ModSource::Pack(_)));
    assert_eq!(mods.vfs.read_string("models/car.glb").unwrap(), "modded car");
    let _ = std::fs::remove_dir_all(&root);
}

//! atlas-cook: offline asset converter.
//!
//!   atlas-cook [--srgb-factors] <assets-dir> <cooked-dir>
//!                                          cook everything that changed
//!   atlas-cook --info <file.amdl>          print a cooked model summary
//!   atlas-cook --pack <dir> <out.apak>     pack a directory (game data or a mod)

use std::path::Path;
use std::process::ExitCode;

use atlas_asset::{ModelData, cook};

fn main() -> ExitCode {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let mut settings = cook::ImportSettings::default();
    args.retain(|a| match a.as_str() {
        "--srgb-factors" => {
            settings.srgb_color_factors = true;
            false
        }
        _ => true,
    });
    match args.iter().map(String::as_str).collect::<Vec<_>>().as_slice() {
        ["--info", file] => info(Path::new(file)),
        ["--pack", src, out] => match atlas_core::vfs::write_pack(Path::new(src), Path::new(out)) {
            Ok(s) => {
                println!("packed {} files ({} KiB) into {out}", s.files, s.bytes / 1024);
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("error: {e}");
                ExitCode::FAILURE
            }
        },
        [src, dst] if !src.starts_with('-') => match cook::cook_dir(Path::new(src), Path::new(dst), &settings) {
            Ok(s) => {
                println!("cooked {}, up to date {}, failed {}", s.cooked, s.up_to_date, s.failed.len());
                if s.failed.is_empty() { ExitCode::SUCCESS } else { ExitCode::FAILURE }
            }
            Err(e) => {
                eprintln!("error: {e}");
                ExitCode::FAILURE
            }
        },
        _ => {
            eprintln!("usage: atlas-cook [--srgb-factors] <assets-dir> <cooked-dir>\n       atlas-cook --info <file.amdl>\n       atlas-cook --pack <dir> <out.apak>");
            ExitCode::FAILURE
        }
    }
}

fn info(path: &Path) -> ExitCode {
    let m = match ModelData::load(path) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let verts: usize = m.meshes.iter().map(|x| x.vertices.len()).sum();
    let tris: usize = m.meshes.iter().map(|x| x.indices.len() / 3).sum();
    println!("{}: {} meshes, {verts} vertices, {tris} triangles", path.display(), m.meshes.len());
    println!("bounds {:?} .. {:?}", m.bounds_min, m.bounds_max);
    for t in &m.textures {
        // FNV-1a, to compare decoders.
        let h = t.rgba.iter().fold(0xcbf29ce484222325u64, |h, &b| (h ^ b as u64).wrapping_mul(0x100000001b3));
        println!("texture {} {}x{} fnv={h:016x}", t.name, t.width, t.height);
    }
    for (i, mat) in m.materials.iter().enumerate() {
        println!("material {i}: color {:?} texture {:?} flags {}", mat.base_color, mat.texture, mat.flags);
    }
    for (i, n) in m.nodes.iter().enumerate() {
        println!("node {i} {:?} parent {:?} meshes {:?}", n.name, n.parent, n.meshes);
    }
    for a in &m.animations {
        println!("animation {:?} {:.3}s, {} channels", a.name, a.duration, a.channels.len());
    }
    ExitCode::SUCCESS
}

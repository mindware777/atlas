//! Compiles `shaders/*.{vert,frag}` to SPIR-V with an external glslc
//! (override with the GLSLC environment variable). Shaders are a build
//! tool step, not a Rust dependency.

use std::path::Path;
use std::process::Command;

fn main() {
    let out = std::env::var("OUT_DIR").unwrap();
    let glslc = std::env::var("GLSLC").unwrap_or_else(|_| "glslc".into());
    println!("cargo:rerun-if-env-changed=GLSLC");
    println!("cargo:rerun-if-changed=shaders");

    let mut failed = false;
    for entry in std::fs::read_dir("shaders").expect("shaders directory") {
        let path = entry.unwrap().path();
        println!("cargo:rerun-if-changed={}", path.display());
        let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
        if !matches!(ext, "vert" | "frag" | "comp") {
            continue;
        }
        let name = path.file_name().unwrap().to_str().unwrap();
        let dst = Path::new(&out).join(format!("{name}.spv"));
        let status = Command::new(&glslc)
            .args(["--target-env=vulkan1.3", "-O", "-Werror", "-I", "shaders"])
            .arg(&path)
            .arg("-o")
            .arg(&dst)
            .status();
        match status {
            Ok(s) if s.success() => {}
            Ok(_) => failed = true,
            Err(e) => panic!("could not run `{glslc}` ({e}). Install glslc (shaderc) or set GLSLC=/path/to/glslc"),
        }
    }
    if failed {
        panic!("shader compilation failed");
    }
}

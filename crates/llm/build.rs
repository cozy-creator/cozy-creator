use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MtmdLinkKind {
    Dylib,
    Static,
}

fn main() {
    println!("cargo::rustc-check-cfg=cfg(cozy_llama_shim)");
    println!("cargo::rustc-check-cfg=cfg(cozy_llama_mtmd)");
    println!("cargo:rerun-if-env-changed=LLAMA_LIB_DIR");
    println!("cargo:rerun-if-env-changed=LLAMA_SRC_DIR");
    println!("cargo:rerun-if-env-changed=LLAMA_MTMD");
    println!("cargo:rerun-if-env-changed=VARENA_LIB_DIR");
    println!("cargo:rerun-if-env-changed=CXX");
    println!("cargo:rerun-if-changed=csrc/llama_shim.cpp");

    let llama_lib_dir = std::env::var_os("LLAMA_LIB_DIR").map(PathBuf::from);
    if let Some(dir) = &llama_lib_dir {
        println!("cargo:rustc-link-search=native={}", dir.to_string_lossy());
    }
    if let Some(dir) = std::env::var_os("VARENA_LIB_DIR") {
        println!("cargo:rustc-link-search=native={}", dir.to_string_lossy());
    }

    if std::env::var_os("CARGO_FEATURE_LLAMA").is_some() {
        let mtmd_link = detect_libmtmd(llama_lib_dir.as_deref());
        if let Some(src_dir) = std::env::var_os("LLAMA_SRC_DIR") {
            compile_llama_shim(PathBuf::from(src_dir), mtmd_link.is_some());
        }

        println!("cargo:rustc-link-lib=dylib=llama");
        println!("cargo:rustc-link-lib=dylib=ggml");
        println!("cargo:rustc-link-lib=dylib=ggml-base");
        if let Some(kind) = mtmd_link {
            match kind {
                MtmdLinkKind::Dylib => println!("cargo:rustc-link-lib=dylib=mtmd"),
                MtmdLinkKind::Static => println!("cargo:rustc-link-lib=static=mtmd"),
            }
            println!("cargo:rustc-cfg=cozy_llama_mtmd");
        }
        if std::env::var_os("CARGO_FEATURE_CUDA").is_some() {
            println!("cargo:rustc-link-lib=dylib=ggml-cuda");
        }
        if std::env::var_os("CARGO_FEATURE_METAL").is_some()
            && std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos")
        {
            println!("cargo:rustc-link-lib=dylib=ggml-metal");
            println!("cargo:rustc-link-lib=dylib=ggml-blas");
            println!("cargo:rustc-link-lib=framework=Metal");
            println!("cargo:rustc-link-lib=framework=Foundation");
            println!("cargo:rustc-link-lib=framework=Accelerate");
            println!("cargo:rustc-link-lib=framework=MetalKit");
        }
    }
}

/// Probe for `libmtmd` in `LLAMA_LIB_DIR` unless explicitly overridden via `LLAMA_MTMD=0|1|static`.
///
/// Emits `static=mtmd` when only `libmtmd.a` is present and `dylib=mtmd` when a shared library
/// (`.so`/`.dylib`/`.dll`/`.lib`) is found, keeping `--features llama` builds compiling cleanly
/// even when `libmtmd` is absent.
fn detect_libmtmd(llama_lib_dir: Option<&Path>) -> Option<MtmdLinkKind> {
    if let Some(raw) = std::env::var_os("LLAMA_MTMD") {
        let val = raw.to_string_lossy();
        match val.trim() {
            "0" | "false" | "FALSE" | "off" | "OFF" => return None,
            "static" | "STATIC" => return Some(MtmdLinkKind::Static),
            "1" | "true" | "TRUE" | "on" | "ON" => {
                // Respect static archive if that is the only library present in LLAMA_LIB_DIR.
                if let Some(dir) = llama_lib_dir
                    && !has_shared_mtmd(dir)
                    && dir.join("libmtmd.a").exists()
                {
                    return Some(MtmdLinkKind::Static);
                }
                return Some(MtmdLinkKind::Dylib);
            }
            _ => {}
        }
    }
    let dir = llama_lib_dir?;
    if has_shared_mtmd(dir) {
        Some(MtmdLinkKind::Dylib)
    } else if dir.join("libmtmd.a").exists() {
        Some(MtmdLinkKind::Static)
    } else {
        None
    }
}

fn has_shared_mtmd(dir: &Path) -> bool {
    const SHARED_CANDIDATES: &[&str] = &["libmtmd.so", "libmtmd.dylib", "mtmd.dll", "mtmd.lib"];
    SHARED_CANDIDATES.iter().any(|name| dir.join(name).exists())
}

fn compile_llama_shim(llama_src: PathBuf, has_mtmd: bool) {
    let out_dir = PathBuf::from(std::env::var_os("OUT_DIR").expect("OUT_DIR set by cargo"));
    let manifest_dir =
        PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR set"));
    let shim_src = manifest_dir.join("csrc").join("llama_shim.cpp");
    let obj_path = out_dir.join("llama_shim.o");
    let lib_path = out_dir.join("libcozy_llama_shim.a");

    let cxx = std::env::var_os("CXX").unwrap_or_else(|| "c++".into());
    let mut cmd = Command::new(&cxx);
    cmd.arg("-std=c++17")
        .arg("-O2")
        .arg("-fPIC")
        .arg("-c")
        .arg(&shim_src)
        .arg("-I")
        .arg(llama_src.join("include"))
        .arg("-I")
        .arg(llama_src.join("src"))
        .arg("-I")
        .arg(llama_src.join("ggml").join("include"));

    let mtmd_inc = llama_src.join("tools").join("mtmd");
    if has_mtmd && mtmd_inc.join("mtmd.h").exists() {
        cmd.arg("-I").arg(&mtmd_inc).arg("-DCOZY_HAS_MTMD=1");
    }

    let status = cmd
        .arg("-o")
        .arg(&obj_path)
        .status()
        .unwrap_or_else(|e| panic!("failed to invoke C++ compiler {:?} for llama_shim.cpp: {e}", cxx));
    assert!(
        status.success(),
        "compiling {} against {} failed (check static_assert ABI layout errors above)",
        shim_src.display(),
        llama_src.display()
    );

    let ar = std::env::var_os("AR").unwrap_or_else(|| "ar".into());
    let ar_status = Command::new(&ar)
        .arg("rcs")
        .arg(&lib_path)
        .arg(&obj_path)
        .status()
        .unwrap_or_else(|e| panic!("failed to invoke archiver {:?}: {e}", ar));
    assert!(ar_status.success(), "archiving {} failed", lib_path.display());

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=cozy_llama_shim");
    match std::env::var("CARGO_CFG_TARGET_OS").as_deref() {
        Ok("macos") => println!("cargo:rustc-link-lib=dylib=c++"),
        Ok("linux") => println!("cargo:rustc-link-lib=dylib=stdc++"),
        _ => {}
    }
    println!("cargo:rustc-cfg=cozy_llama_shim");
}

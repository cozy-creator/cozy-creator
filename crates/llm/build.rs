use std::ffi::OsString;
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
    println!("cargo:rerun-if-env-changed=AR");
    println!("cargo:rerun-if-changed=csrc/llama_shim.cpp");

    let is_msvc = std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc");
    let llama_lib_dir = std::env::var_os("LLAMA_LIB_DIR").map(PathBuf::from);
    if let Some(dir) = &llama_lib_dir {
        println!("cargo:rustc-link-search=native={}", dir.to_string_lossy());
        let sub_lib = dir.join("lib");
        if sub_lib.is_dir() {
            println!("cargo:rustc-link-search=native={}", sub_lib.to_string_lossy());
        }
    }
    if let Some(dir) = std::env::var_os("VARENA_LIB_DIR").map(PathBuf::from) {
        println!("cargo:rustc-link-search=native={}", dir.to_string_lossy());
        if is_msvc && std::env::var_os("CARGO_FEATURE_CUDA").is_some() {
            stage_msvc_varena_import_lib(&dir);
        }
    }

    if std::env::var_os("CARGO_FEATURE_LLAMA").is_some() {
        let mtmd_link = detect_libmtmd(llama_lib_dir.as_deref());
        if let Some(src_dir) = std::env::var_os("LLAMA_SRC_DIR") {
            compile_llama_shim(PathBuf::from(src_dir), mtmd_link.is_some());
        }

        println!("cargo:rustc-link-lib=dylib=llama");
        println!("cargo:rustc-link-lib=dylib=ggml");
        println!("cargo:rustc-link-lib=dylib=ggml-base");
        if is_msvc && has_msvc_lib(llama_lib_dir.as_deref(), "ggml-cpu.lib") {
            println!("cargo:rustc-link-lib=dylib=ggml-cpu");
        }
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

/// On MSVC, `cargo rustc -p varena --crate-type cdylib` emits `varena.dll` + `varena.dll.lib`,
/// whereas `varena-client` links `#[link(name = "varena")]` (`varena.lib`). When `varena.lib`
/// is absent in `varena_dir` but `varena.dll.lib` is present, stage a copy in `OUT_DIR` so the
/// MSVC linker resolves `varena.lib` without mutating `VARENA_LIB_DIR`.
fn stage_msvc_varena_import_lib(varena_dir: &Path) {
    if varena_dir.join("varena.lib").exists() {
        return;
    }
    let dll_lib = varena_dir.join("varena.dll.lib");
    if !dll_lib.exists() {
        return;
    }
    let out_dir = PathBuf::from(std::env::var_os("OUT_DIR").expect("OUT_DIR set by cargo"));
    let staged = out_dir.join("varena.lib");
    std::fs::copy(&dll_lib, &staged).unwrap_or_else(|e| {
        panic!(
            "failed to stage MSVC import library {} -> {}: {e}",
            dll_lib.display(),
            staged.display()
        )
    });
    println!("cargo:rerun-if-changed={}", dll_lib.display());
    println!("cargo:rustc-link-search=native={}", out_dir.display());
}

fn llama_lib_search_dirs(dir: &Path) -> [PathBuf; 2] {
    [dir.to_path_buf(), dir.join("lib")]
}

fn has_msvc_lib(llama_lib_dir: Option<&Path>, filename: &str) -> bool {
    let Some(dir) = llama_lib_dir else {
        return false;
    };
    llama_lib_search_dirs(dir)
        .iter()
        .any(|candidate_dir| candidate_dir.join(filename).exists())
}

/// Probe for `libmtmd` in `LLAMA_LIB_DIR` (or `LLAMA_LIB_DIR/lib`) unless explicitly overridden via `LLAMA_MTMD=0|1|static`.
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
                    && has_static_mtmd(dir)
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
    } else if has_static_mtmd(dir) {
        Some(MtmdLinkKind::Static)
    } else {
        None
    }
}

fn has_shared_mtmd(dir: &Path) -> bool {
    const SHARED_CANDIDATES: &[&str] = &["libmtmd.so", "libmtmd.dylib", "mtmd.dll", "mtmd.lib"];
    llama_lib_search_dirs(dir).iter().any(|candidate_dir| {
        SHARED_CANDIDATES
            .iter()
            .any(|name| candidate_dir.join(name).exists())
    })
}

fn has_static_mtmd(dir: &Path) -> bool {
    llama_lib_search_dirs(dir)
        .iter()
        .any(|candidate_dir| candidate_dir.join("libmtmd.a").exists())
}

fn compile_llama_shim(llama_src: PathBuf, has_mtmd: bool) {
    let out_dir = PathBuf::from(std::env::var_os("OUT_DIR").expect("OUT_DIR set by cargo"));
    let manifest_dir =
        PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR set"));
    let shim_src = manifest_dir.join("csrc").join("llama_shim.cpp");
    let is_msvc = std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc");
    let mtmd_inc = llama_src.join("tools").join("mtmd");
    let mtmd_in_include = llama_src.join("include").join("mtmd.h").exists();
    let use_mtmd = has_mtmd && (mtmd_inc.join("mtmd.h").exists() || mtmd_in_include);

    if is_msvc {
        let obj_path = out_dir.join("llama_shim.obj");
        let lib_path = out_dir.join("cozy_llama_shim.lib");
        let crt_flag = if std::env::var("CARGO_CFG_TARGET_FEATURE")
            .is_ok_and(|features| features.split(',').any(|feat| feat == "crt-static"))
        {
            "/MT"
        } else {
            "/MD"
        };

        let cxx = std::env::var_os("CXX").unwrap_or_else(|| "cl.exe".into());
        let mut cmd = Command::new(&cxx);
        cmd.arg("/nologo")
            .arg("/std:c++17")
            .arg("/O2")
            .arg("/EHsc")
            .arg(crt_flag)
            .arg("/c")
            .arg("/DLLAMA_SHARED")
            .arg("/DGGML_SHARED")
            .arg("/I")
            .arg(llama_src.join("include"));

        for extra_inc in [
            llama_src.join("src"),
            llama_src.join("ggml").join("include"),
            llama_src.join("ggml").join("src"),
        ] {
            if extra_inc.is_dir() {
                cmd.arg("/I").arg(extra_inc);
            }
        }

        if use_mtmd {
            if mtmd_inc.is_dir() {
                cmd.arg("/I").arg(&mtmd_inc);
            }
            cmd.arg("/DCOZY_HAS_MTMD=1");
        }

        let mut fo = OsString::from("/Fo");
        fo.push(&obj_path);
        let status = cmd
            .arg(fo)
            .arg(&shim_src)
            .status()
            .unwrap_or_else(|e| {
                panic!(
                    "failed to invoke MSVC C++ compiler {:?} for llama_shim.cpp: {e}",
                    cxx
                )
            });
        assert!(
            status.success(),
            "compiling {} against {} failed (check static_assert ABI layout errors above)",
            shim_src.display(),
            llama_src.display()
        );

        let ar = std::env::var_os("AR").unwrap_or_else(|| "lib.exe".into());
        let mut out_flag = OsString::from("/OUT:");
        out_flag.push(&lib_path);
        let ar_status = Command::new(&ar)
            .arg("/nologo")
            .arg(out_flag)
            .arg(&obj_path)
            .status()
            .unwrap_or_else(|e| panic!("failed to invoke MSVC archiver {:?}: {e}", ar));
        assert!(
            ar_status.success(),
            "archiving {} failed",
            lib_path.display()
        );
    } else {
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
            .arg(llama_src.join("include"));

        for extra_inc in [
            llama_src.join("src"),
            llama_src.join("ggml").join("include"),
            llama_src.join("ggml").join("src"),
        ] {
            if extra_inc.is_dir() {
                cmd.arg("-I").arg(extra_inc);
            }
        }

        if use_mtmd {
            if mtmd_inc.is_dir() {
                cmd.arg("-I").arg(&mtmd_inc);
            }
            cmd.arg("-DCOZY_HAS_MTMD=1");
        }

        let status = cmd
            .arg("-o")
            .arg(&obj_path)
            .status()
            .unwrap_or_else(|e| {
                panic!(
                    "failed to invoke C++ compiler {:?} for llama_shim.cpp: {e}",
                    cxx
                )
            });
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
        assert!(
            ar_status.success(),
            "archiving {} failed",
            lib_path.display()
        );
    }

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=cozy_llama_shim");
    match std::env::var("CARGO_CFG_TARGET_OS").as_deref() {
        Ok("macos") => println!("cargo:rustc-link-lib=dylib=c++"),
        Ok("linux") => println!("cargo:rustc-link-lib=dylib=stdc++"),
        _ => {}
    }
    println!("cargo:rustc-cfg=cozy_llama_shim");
}

use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo::rustc-check-cfg=cfg(cozy_llama_shim)");
    println!("cargo:rerun-if-env-changed=LLAMA_LIB_DIR");
    println!("cargo:rerun-if-env-changed=LLAMA_SRC_DIR");
    println!("cargo:rerun-if-env-changed=VARENA_LIB_DIR");
    println!("cargo:rerun-if-env-changed=CXX");
    println!("cargo:rerun-if-changed=csrc/llama_shim.cpp");

    if let Some(dir) = std::env::var_os("LLAMA_LIB_DIR") {
        println!("cargo:rustc-link-search=native={}", dir.to_string_lossy());
    }
    if let Some(dir) = std::env::var_os("VARENA_LIB_DIR") {
        println!("cargo:rustc-link-search=native={}", dir.to_string_lossy());
    }

    if std::env::var_os("CARGO_FEATURE_LLAMA").is_some() {
        if let Some(src_dir) = std::env::var_os("LLAMA_SRC_DIR") {
            compile_llama_shim(PathBuf::from(src_dir));
        }

        println!("cargo:rustc-link-lib=dylib=llama");
        println!("cargo:rustc-link-lib=dylib=ggml");
        println!("cargo:rustc-link-lib=dylib=ggml-base");
        if std::env::var_os("CARGO_FEATURE_CUDA").is_some() {
            println!("cargo:rustc-link-lib=dylib=ggml-cuda");
        }
    }
}

fn compile_llama_shim(llama_src: PathBuf) {
    let out_dir = PathBuf::from(std::env::var_os("OUT_DIR").expect("OUT_DIR set by cargo"));
    let manifest_dir =
        PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR set"));
    let shim_src = manifest_dir.join("csrc").join("llama_shim.cpp");
    let obj_path = out_dir.join("llama_shim.o");
    let lib_path = out_dir.join("libcozy_llama_shim.a");

    let cxx = std::env::var_os("CXX").unwrap_or_else(|| "c++".into());
    let status = Command::new(&cxx)
        .arg("-std=c++17")
        .arg("-O2")
        .arg("-fPIC")
        .arg("-c")
        .arg(&shim_src)
        .arg("-I")
        .arg(llama_src.join("include"))
        .arg("-I")
        .arg(llama_src.join("src"))
        .arg("-I")
        .arg(llama_src.join("ggml").join("include"))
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

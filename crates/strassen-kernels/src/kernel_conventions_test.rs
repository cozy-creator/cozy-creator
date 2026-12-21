//! Static kernel convention guards for `05 P0.38` (zero float/double `atomicAdd` and removal of
//! dead uncalled `group_norm_stats_int8` in `conv3d_int8_mma`) and `05 P0.39` (module-load
//! `cudaFuncSetAttribute` / occupancy setup).

use std::path::{Path, PathBuf};

fn csrc_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("csrc")
}

/// Strip C/C++ `//` and `/* ... */` comments while respecting string/char literals.
fn strip_cpp_comments(src: &str) -> String {
    let b = src.as_bytes();
    let mut out = String::with_capacity(b.len());
    let (mut i, mut in_blk, mut in_str, mut in_chr) = (0, false, false, false);
    while i < b.len() {
        let (c, next) = (b[i], b.get(i + 1).copied());
        if in_blk {
            if c == b'*' && next == Some(b'/') {
                in_blk = false;
                out.push(' ');
                i += 2;
            } else {
                if c == b'\n' {
                    out.push('\n');
                }
                i += 1;
            }
        } else if in_str || in_chr {
            out.push(c as char);
            if c == b'\\' && i + 1 < b.len() {
                out.push(b[i + 1] as char);
                i += 2;
            } else {
                if (in_str && c == b'"') || (in_chr && c == b'\'') {
                    in_str = false;
                    in_chr = false;
                }
                i += 1;
            }
        } else if c == b'/' && next == Some(b'/') {
            while i < b.len() && b[i] != b'\n' {
                i += 1;
            }
        } else if c == b'/' && next == Some(b'*') {
            in_blk = true;
            out.push(' ');
            i += 2;
        } else {
            in_str = c == b'"';
            in_chr = c == b'\'';
            out.push(c as char);
            i += 1;
        }
    }
    out
}

fn collect_csrc_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).unwrap_or_else(|e| panic!("read {}: {e}", dir.display())) {
        let path = entry.expect("dir entry").path();
        if path.is_dir() {
            collect_csrc_files(&path, out);
        } else if path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| matches!(e, "cu" | "cuh" | "c" | "cc" | "cpp" | "h" | "hpp"))
        {
            out.push(path);
        }
    }
}

#[test]
fn p038_conv3d_int8_mma_forbids_atomic_add_and_dead_gn_stats() {
    let csrc = csrc_root();
    let cuh_code = strip_cpp_comments(
        &std::fs::read_to_string(csrc.join("custom/conv3d_int8_mma.cuh")).unwrap(),
    );
    let cu_code = strip_cpp_comments(
        &std::fs::read_to_string(csrc.join("custom/conv3d_int8_mma.cu")).unwrap(),
    );

    assert!(!cuh_code.contains("atomicAdd"), "conv3d_int8_mma.cuh must not use atomicAdd (05 P0.38)");
    assert!(!cu_code.contains("atomicAdd"), "conv3d_int8_mma.cu must not use atomicAdd (05 P0.38)");
    // Production GroupNorm uses `comfy-kitchen` `group_norm_silu_pad3d` / `group_norm_stats_3d`
    // and `custom/norm.cu` `group_norm_{bf16,f16}`; dead unexported `group_norm_stats_int8` code
    // has no ABI slot in `kernels.toml` and must not linger in `conv3d_int8_mma.{cu,cuh}`.
    for dead_sym in [
        "group_norm_stats_int8",
        "group_norm_stats_int8_workspace_bytes",
        "group_norm_stats_pass1_kernel",
        "group_norm_stats_pass2_kernel",
        "gn_stats_workspace_bytes",
        "launch_gn_stats",
    ] {
        assert!(!cuh_code.contains(dead_sym), "conv3d_int8_mma.cuh must not define dead `{dead_sym}`");
        assert!(!cu_code.contains(dead_sym), "conv3d_int8_mma.cu must not define dead `{dead_sym}`");
    }

    // Only integer atomics are allowed in Cozy custom/adapted kernels (02 §2b rule 5).
    let integer_atomic_allowlist = ["custom/attention_quantize.cu", "custom/moe.cu"];
    for subdir in ["custom", "adapted"] {
        let mut files = Vec::new();
        collect_csrc_files(&csrc.join(subdir), &mut files);
        files.sort();
        for path in files {
            let rel = path.strip_prefix(&csrc).unwrap().to_string_lossy().replace('\\', "/");
            let code = strip_cpp_comments(&std::fs::read_to_string(&path).unwrap());
            if code.contains("atomicAdd") {
                assert!(
                    integer_atomic_allowlist.contains(&rel.as_str()),
                    "{rel} introduces unallowlisted atomicAdd (forbids order-dependent float atomics)"
                );
            }
        }
    }
}

#[test]
fn p039_zero_launch_path_cuda_func_set_attribute_calls() {
    let csrc = csrc_root();

    for subdir in ["custom", "adapted", "shims"] {
        let mut files = Vec::new();
        collect_csrc_files(&csrc.join(subdir), &mut files);
        files.sort();
        for path in files {
            let rel = path.strip_prefix(&csrc).unwrap().to_string_lossy().replace('\\', "/");
            let code = strip_cpp_comments(&std::fs::read_to_string(&path).unwrap());
            assert!(
                !code.contains("cudaFuncSetAttribute"),
                "{rel} calls cudaFuncSetAttribute outside module-load init (05 P0.39)"
            );
        }
    }

    let migrated_files = [
        "custom/conv3d_int8_mma.cuh",
        "custom/gemm_w4a8_mma.cu",
        "custom/attention_fp8_tcgen05.cu",
        "custom/attention_int8_fp8_wgmma.cu",
        "custom/gemm_fp8_gated_residual_tma.cu",
        "custom/gemm_nvfp4_tcgen05.cu",
        "adapted/gemm_tma.cuh",
        "adapted/gemm_int8_mma.cu",
        "adapted/gemm_fp8_tma_windows.cu",
    ];
    for rel in migrated_files {
        let code = strip_cpp_comments(&std::fs::read_to_string(csrc.join(rel)).unwrap());
        assert!(code.contains("KernelAttrRegistrar"), "{rel} missing KernelAttrRegistrar");
        assert!(
            code.contains("ensure_kernel_attrs_for_current_device"),
            "{rel} missing ensure_kernel_attrs_for_current_device"
        );
    }

    let attrs_code = strip_cpp_comments(
        &std::fs::read_to_string(csrc.join("include/kernel_attrs.cuh")).unwrap(),
    );
    assert_eq!(attrs_code.matches("cudaFuncSetAttribute").count(), 1);
    assert!(attrs_code.contains("cudaStreamIsCapturing"));
    assert!(attrs_code.contains("init_registered_kernel_attrs_for_current_context"));
    assert!(
        attrs_code.contains("if (!all_ok)"),
        "kernel_attrs.cuh must not mark device configured after per-entry failures"
    );
    assert!(
        attrs_code.contains("if (cap_err != cudaSuccess)"),
        "kernel_attrs.cuh must refuse attribute mutation when capture-state probing fails"
    );
    assert!(
        attrs_code.contains("cuCtxGetId"),
        "kernel_attrs.cuh must track CUDA context identity across context recreation"
    );

    let spec = strassen_kernels_codegen::load_spec_from_path(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels.toml"),
    )
    .expect("parse kernels.toml");
    for (sm, os) in [("sm89", "linux"), ("sm100", "linux"), ("sm120", "windows")] {
        let cu = strassen_kernels_codegen::generate_cpp_source(&spec, sm, os).unwrap();
        assert!(
            cu.contains("#define STRASSEN_KERNEL_ATTRS_IMPL 1")
                && cu.contains("#include \"kernel_attrs.cuh\"")
                && cu.contains("init_registered_kernel_attrs_for_current_context();"),
            "generated kernel_table.cu ({sm}, {os}) must run module-load kernel attr init"
        );
    }
}

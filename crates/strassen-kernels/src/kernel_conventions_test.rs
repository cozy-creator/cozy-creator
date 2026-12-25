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
    // has no ABI slot in `strassen_kernels_abi.h` and must not linger in `conv3d_int8_mma.{cu,cuh}`.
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
        attrs_code.contains("ready_ctx_token")
            && attrs_code.contains("failed_ctx_token")
            && !attrs_code.contains("if (!all_ok)"),
        "kernel_attrs.cuh must gate readiness and failure state per entry, never device-wide"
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
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("csrc/include/strassen_kernels_abi.h"),
    )
    .expect("parse strassen_kernels_abi.h");
    for (sm, os) in [("sm89", "linux"), ("sm100", "linux"), ("sm120", "windows")] {
        let cu = strassen_kernels_codegen::generate_cpp_source(&spec, sm, os).unwrap();
        assert!(
            cu.contains("#include \"strassen_kernels_abi.h\"")
                && cu.contains("#define STRASSEN_KERNEL_ATTRS_IMPL 1")
                && cu.contains("#include \"kernel_attrs.cuh\"")
                && cu.contains("init_registered_kernel_attrs_for_current_context();")
                && cu.contains("strassen_kernel_manifest(void)")
                && cu.contains(".manifest = strassen_kernel_manifest(),"),
            "generated kernel_table.cu ({sm}, {os}) must include strassen_kernels_abi.h, wire manifest into KernelTable, and run module-load kernel attr init"
        );
    }
}

#[cfg(target_os = "linux")]
#[test]
fn p039_kernel_attrs_per_entry_isolation_and_capture_host_mock() {
    let dir = tempfile::tempdir().expect("create tempdir");
    let mock_hdr = concat!(
        "#pragma once\n#include <stddef.h>\n",
        "enum cudaError_t { cudaSuccess = 0, cudaErrorInvalidValue = 1, cudaErrorInvalidConfiguration = 9, ",
        "cudaErrorInvalidDevice = 10, cudaErrorInvalidResourceHandle = 33, cudaErrorStreamCaptureUnsupported = 900, cudaErrorUnknown = 999 };\n",
        "enum cudaStreamCaptureStatus { cudaStreamCaptureStatusNone = 0, cudaStreamCaptureStatusActive = 1 };\n",
        "enum cudaDeviceAttr { cudaDevAttrMaxSharedMemoryPerBlockOptin = 97 };\n",
        "enum cudaFuncAttribute { cudaFuncAttributeMaxDynamicSharedMemorySize = 8 };\n",
        "constexpr unsigned int cudaOccupancyDisableCachingOverride = 1u;\n",
        "struct CUstream_st; using cudaStream_t = CUstream_st*;\n",
        "cudaError_t cudaGetDevice(int*); cudaError_t cudaGetLastError();\n",
        "cudaError_t cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus*);\n",
        "cudaError_t cudaDeviceGetAttribute(int*, cudaDeviceAttr, int);\n",
        "cudaError_t cudaFuncSetAttribute(const void*, cudaFuncAttribute, int);\n",
        "cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(int*, const void*, int, size_t, unsigned int);\n",
    );
    let driver_cpp = r#"#define STRASSEN_KERNEL_ATTRS_IMPL 1
#include "kernel_attrs.cuh"
#include <cassert>
namespace {
int g_dev = 0, g_optin = 100 << 10, g_fail_dev = -1, g_ctx_obj = 0;
void* g_ctx = nullptr; unsigned long long g_ctx_id = 101;
cudaStreamCaptureStatus g_cap = cudaStreamCaptureStatusNone;
cudaError_t g_cap_err = cudaSuccess; const void* g_fail_fn = nullptr;
int g_get_attr = 0, g_is_cap = 0, g_set_a = 0, g_set_b = 0, g_set_c = 0;
int kFnA = 0, kFnB = 0, kFnBig = 0, kFnC = 0, kFnOcc0 = 0;
int mock_get_ctx(void** out) { *out = g_ctx; return 0; }
int mock_get_id(void*, unsigned long long* out) { *out = g_ctx_id; return 0; }
}  // namespace
cudaError_t cudaGetDevice(int* d) { *d = g_dev; return cudaSuccess; }
cudaError_t cudaGetLastError() { return cudaSuccess; }
cudaError_t cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus* s) {
    ++g_is_cap; if (g_cap_err != cudaSuccess) return g_cap_err; *s = g_cap; return cudaSuccess;
}
cudaError_t cudaDeviceGetAttribute(int* v, cudaDeviceAttr, int) { ++g_get_attr; *v = g_optin; return cudaSuccess; }
cudaError_t cudaFuncSetAttribute(const void* fn, cudaFuncAttribute, int) {
    if (fn == &kFnA) ++g_set_a; else if (fn == &kFnB) ++g_set_b; else if (fn == &kFnC) ++g_set_c;
    return (fn == g_fail_fn && (g_fail_dev < 0 || g_fail_dev == g_dev)) ? cudaErrorInvalidValue : cudaSuccess;
}
cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(int* b, const void* fn, int, size_t, unsigned int) {
    *b = (fn == &kFnOcc0) ? 0 : 2; return cudaSuccess;
}
int main() {
    using namespace strassen::kernels;
    int occ_b[kMaxAttrDevices] = {}, occ_zero[kMaxAttrDevices] = {}, dev = -1;
    KernelAttrRegistrar regA(&kFnA, 64 << 10), regB(&kFnB, 64 << 10, 256, &occ_b);
    KernelAttrRegistrar regBig(&kFnBig, 132 << 10), regOcc0(&kFnOcc0, 32 << 10, 256, &occ_zero);
    init_registered_kernel_attrs_for_current_context();
    assert(g_get_attr == 0 && g_set_a == 0 && g_set_b == 0);
    g_cu_ctx_get_id.store(&mock_get_id, std::memory_order_relaxed);
    g_cu_ctx_get_current.store(&mock_get_ctx, std::memory_order_release);
    g_ctx = &g_ctx_obj; g_fail_fn = &kFnA; g_fail_dev = 0;
    init_registered_kernel_attrs_for_current_context();
    assert(!regA.is_configured(0) && regB.is_configured(0) && occ_b[0] == 2 && !regBig.is_configured(0) && !regOcc0.is_configured(0));
    assert(device_max_optin_smem(0) == g_optin && g_get_attr == 1 && g_set_a == 1 && g_set_b == 1);
    int cap0 = g_is_cap;
    assert(ensure_kernel_attrs_for_current_device(regB, nullptr, &dev) == cudaSuccess && dev == 0);
    assert(ensure_kernel_attrs_for_current_device(regBig, nullptr, &dev) == cudaSuccess && !regBig.is_configured(0));
    assert(g_get_attr == 1 && g_set_a == 1 && g_set_b == 1 && g_is_cap == cap0);
    assert(ensure_kernel_attrs_for_current_device(regA, nullptr, &dev) == cudaErrorInvalidValue && g_get_attr == 1 && g_set_a == 2 && g_set_b == 1);
    assert(ensure_kernel_attrs_for_current_device(regOcc0, nullptr, &dev) == cudaErrorInvalidConfiguration);
    g_cap = cudaStreamCaptureStatusActive; int cap1 = g_is_cap;
    assert(ensure_kernel_attrs_for_current_device(regB, nullptr, &dev) == cudaSuccess && g_is_cap == cap1 && g_set_a == 2 && g_set_b == 1);
    assert(ensure_kernel_attrs_for_current_device(regA, nullptr, &dev) == cudaErrorInvalidValue && g_set_a == 2);
    assert(ensure_kernel_attrs_for_current_device(regOcc0, nullptr, &dev) == cudaErrorInvalidConfiguration);
    KernelAttrRegistrar regC(&kFnC, 64 << 10);
    assert(ensure_kernel_attrs_for_current_device(regC, nullptr, &dev) == cudaErrorStreamCaptureUnsupported && g_set_c == 0);
    g_cap_err = cudaErrorInvalidResourceHandle;
    assert(ensure_kernel_attrs_for_current_device(regC, nullptr, &dev) == cudaErrorInvalidResourceHandle && g_set_c == 0);
    g_cap_err = cudaSuccess; g_cap = cudaStreamCaptureStatusNone; g_fail_dev = 99;
    assert(ensure_kernel_attrs_for_current_device(regA, nullptr, &dev) == cudaSuccess && regA.is_configured(0) && g_get_attr == 1 && g_set_a == 3 && g_set_b == 1);
    g_dev = 1;
    assert(ensure_kernel_attrs_for_current_device(regA, nullptr, &dev) == cudaSuccess && dev == 1 && regA.is_configured(1));
    g_dev = 0; g_ctx_id = 202; g_cap = cudaStreamCaptureStatusActive;
    assert(ensure_kernel_attrs_for_current_device(regB, nullptr, &dev) == cudaErrorStreamCaptureUnsupported);
    g_cap = cudaStreamCaptureStatusNone;
    assert(ensure_kernel_attrs_for_current_device(regB, nullptr, &dev) == cudaSuccess && regB.is_configured(0) && g_get_attr == 3 && g_set_b == 3);
    return 0;
}
"#;
    let (src, bin) = (dir.path().join("t.cpp"), dir.path().join("t"));
    std::fs::write(dir.path().join("cuda_runtime.h"), mock_hdr).expect("write mock header");
    std::fs::write(&src, driver_cpp).expect("write mock driver");
    let cc = std::process::Command::new("c++")
        .args(["-std=c++20", "-Wall", "-Wextra", "-Werror", "-O2", "-I"])
        .arg(dir.path()).arg("-I").arg(csrc_root().join("include")).arg(&src)
        .arg("-o").arg(&bin).args(["-ldl", "-pthread"]).output().expect("run c++");
    assert!(cc.status.success(), "c++ failed:\n{}", String::from_utf8_lossy(&cc.stderr));
    let out = std::process::Command::new(&bin).output().expect("run host mock");
    assert!(out.status.success(), "host mock failed:\n{}", String::from_utf8_lossy(&out.stderr));
}

#[cfg(target_os = "linux")]
#[test]
fn cr440_c_header_abi_and_generated_table_compile_under_c11_and_cpp20() {
    let dir = tempfile::tempdir().expect("create tempdir");
    let spec_path = csrc_root().join("include/strassen_kernels_abi.h");
    let spec = strassen_kernels_codegen::load_spec_from_path(&spec_path)
        .expect("parse strassen_kernels_abi.h");
    let hpp = strassen_kernels_codegen::generate_cpp_header(&spec).expect("generate kernel_table.hpp");

    let sig_assert_count = hpp
        .lines()
        .filter(|l| l.starts_with("static_assert(std::is_same_v<decltype(&::"))
        .count();
    assert_eq!(
        sig_assert_count, 252,
        "generated kernel_table.hpp must emit 252 per-kernel signature static_asserts"
    );

    let mock_cuda = concat!(
        "#pragma once\n#include <stddef.h>\n",
        "enum cudaError_t { cudaSuccess = 0, cudaErrorInvalidValue = 1, cudaErrorInvalidConfiguration = 9, ",
        "cudaErrorInvalidDevice = 10, cudaErrorInvalidResourceHandle = 33, cudaErrorStreamCaptureUnsupported = 900, cudaErrorUnknown = 999 };\n",
        "enum cudaStreamCaptureStatus { cudaStreamCaptureStatusNone = 0, cudaStreamCaptureStatusActive = 1 };\n",
        "enum cudaDeviceAttr { cudaDevAttrMaxSharedMemoryPerBlockOptin = 97 };\n",
        "enum cudaFuncAttribute { cudaFuncAttributeMaxDynamicSharedMemorySize = 8 };\n",
        "constexpr unsigned int cudaOccupancyDisableCachingOverride = 1u;\n",
        "struct CUstream_st; typedef struct CUstream_st* cudaStream_t;\n",
        "cudaError_t cudaGetDevice(int*); cudaError_t cudaGetLastError(void);\n",
        "cudaError_t cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus*);\n",
        "cudaError_t cudaDeviceGetAttribute(int*, cudaDeviceAttr, int);\n",
        "cudaError_t cudaFuncSetAttribute(const void*, cudaFuncAttribute, int);\n",
        "cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(int*, const void*, int, size_t, unsigned int);\n",
    );
    let check_c = dir.path().join("check_abi.c");
    let kt_hpp = dir.path().join("kernel_table.hpp");
    std::fs::write(&check_c, "#include \"strassen_kernels_abi.h\"\n").expect("write check_abi.c");
    std::fs::write(&kt_hpp, hpp).expect("write kernel_table.hpp");

    // 1. Pure C11 pedantic check of `strassen_kernels_abi.h` (using non-CUDA cudaStream_t fallback).
    let cc = std::process::Command::new("cc")
        .args(["-std=c11", "-Wall", "-Wextra", "-Werror", "-pedantic", "-fsyntax-only", "-I"])
        .arg(csrc_root().join("include"))
        .arg(&check_c)
        .output()
        .expect("run cc");
    assert!(
        cc.status.success(),
        "C11 compile of strassen_kernels_abi.h failed:\n{}",
        String::from_utf8_lossy(&cc.stderr)
    );

    // 2. C++20 compile of generated `kernel_table.cu` + `kernel_table.hpp` + `strassen_kernels_abi.h`
    //    across representative SM targets (sm89, sm90, sm100, sm120), evaluating all 13 struct layout
    //    `static_assert`s, all 252 per-kernel signature `static_assert`s, and `strassen_kernel_manifest()`.
    std::fs::write(dir.path().join("cuda_runtime.h"), mock_cuda).expect("write mock cuda_runtime.h");
    for (sm_label, sm_num) in [("sm89", 89u32), ("sm90", 90u32), ("sm100", 100u32), ("sm120", 120u32)] {
        let cu = strassen_kernels_codegen::generate_cpp_source(&spec, sm_label, "linux")
            .expect("generate kernel_table.cu");
        let kt_cu = dir.path().join(format!("kernel_table_{sm_label}.cu"));
        let kt_obj = dir.path().join(format!("kernel_table_{sm_label}.o"));
        std::fs::write(&kt_cu, cu).expect("write kernel_table.cu");
        let cxx = std::process::Command::new("c++")
            .args([
                "-std=c++20",
                "-Wall",
                "-Wextra",
                "-Werror",
                &format!("-DSTRASSEN_BUILT_SM={sm_num}"),
                "-x",
                "c++",
                "-c",
                "-I",
            ])
            .arg(dir.path())
            .arg("-I")
            .arg(csrc_root().join("include"))
            .arg(&kt_cu)
            .arg("-o")
            .arg(&kt_obj)
            .output()
            .expect("run c++");
        assert!(
            cxx.status.success(),
            "C++20 compile of generated kernel_table.cu ({sm_label}) failed:\n{}",
            String::from_utf8_lossy(&cxx.stderr)
        );
    }

    // 3. Preprocess `sm89` and `sm100` `kernel_table.cu` and confirm all 6 sm100+ NVFP4 kernels
    //    expand to `nullptr` + inactive manifest entries on `sm89`, and to `&fn` + active on `sm100`.
    let preprocess_cu = |cu_path: &Path, sm_num: u32| -> String {
        let pp = std::process::Command::new("c++")
            .args([
                "-std=c++20",
                &format!("-DSTRASSEN_BUILT_SM={sm_num}"),
                "-x",
                "c++",
                "-E",
                "-P",
                "-I",
            ])
            .arg(dir.path())
            .arg("-I")
            .arg(csrc_root().join("include"))
            .arg(cu_path)
            .output()
            .expect("run c++ -E on kernel_table.cu");
        assert!(
            pp.status.success(),
            "c++ -E failed on sm{sm_num} kernel_table.cu:\n{}",
            String::from_utf8_lossy(&pp.stderr)
        );
        String::from_utf8_lossy(&pp.stdout).into_owned()
    };
    let pp_sm89 = preprocess_cu(&dir.path().join("kernel_table_sm89.cu"), 89);
    let pp_sm100 = preprocess_cu(&dir.path().join("kernel_table_sm100.cu"), 100);
    for nvfp4_sym in [
        "gemm_nvfp4",
        "gemm_nvfp4_tcgen05",
        "gemm_nvfp4_tcgen05_available",
        "gemm_nvfp4_tcgen05_swizzle_scales",
        "gemm_nvfp4_tcgen05_swizzled_scale_bytes",
        "gemm_nvfp4_tcgen05_workspace_bytes",
    ] {
        assert!(
            pp_sm89.contains(&format!(".{nvfp4_sym} = nullptr,")),
            "preprocessed sm89 kernel_table.cu must set .{nvfp4_sym} = nullptr"
        );
        assert!(
            !pp_sm89.contains(&format!(".{nvfp4_sym} = &{nvfp4_sym},")),
            "preprocessed sm89 kernel_table.cu must NOT bind &{nvfp4_sym}"
        );
        let entry_sm89 = pp_sm89
            .lines()
            .find(|l| l.contains(&format!("\"{nvfp4_sym}\",")))
            .unwrap_or_else(|| panic!("sm89 manifest entry missing for {nvfp4_sym}"));
        assert!(
            !entry_sm89.contains("(1u << 0)"),
            "preprocessed sm89 manifest entry for {nvfp4_sym} must NOT set STRASSEN_MANIFEST_FLAG_ACTIVE: {entry_sm89}"
        );

        assert!(
            pp_sm100.contains(&format!(".{nvfp4_sym} = &{nvfp4_sym},")),
            "preprocessed sm100 kernel_table.cu must bind &{nvfp4_sym}"
        );
        let entry_sm100 = pp_sm100
            .lines()
            .find(|l| l.contains(&format!("\"{nvfp4_sym}\",")))
            .unwrap_or_else(|| panic!("sm100 manifest entry missing for {nvfp4_sym}"));
        assert!(
            entry_sm100.contains("(1u << 0)"),
            "preprocessed sm100 manifest entry for {nvfp4_sym} must set STRASSEN_MANIFEST_FLAG_ACTIVE: {entry_sm100}"
        );
    }
}

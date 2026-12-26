//! Human-readable translations for NVIDIA CUDA Driver (`CUresult`) and `cuBLAS` (`cublasStatus_t`)
//! error codes, plus byte-size formatting for VRAM diagnostics.
//!
//! Kept unconditional (not gated on `--features cuda`) and `#![forbid(unsafe_code)]` so unit tests
//! and non-CUDA builds always validate error translation without requiring an NVIDIA driver.

#![forbid(unsafe_code)]

use crate::{Error, OutOfMemory, Result};

/// Translate a CUDA Driver API `CUresult` numeric code into `(symbol_name, plain_english_hint)`.
///
/// Covers the common runtime, memory, device, kernel-module, and driver-compatibility codes
/// defined in NVIDIA `cuda.h`.
pub const fn describe_cu_result(code: i32) -> Option<(&'static str, &'static str)> {
    match code {
        0 => Some(("CUDA_SUCCESS", "success")),
        1 => Some(("CUDA_ERROR_INVALID_VALUE", "invalid argument passed to CUDA driver")),
        2 => Some(("CUDA_ERROR_OUT_OF_MEMORY", "GPU ran out of VRAM")),
        3 => Some(("CUDA_ERROR_NOT_INITIALIZED", "CUDA driver not initialized")),
        4 => Some(("CUDA_ERROR_DEINITIALIZED", "CUDA driver is shutting down")),
        100 => Some(("CUDA_ERROR_NO_DEVICE", "no CUDA GPU detected")),
        101 => Some((
            "CUDA_ERROR_INVALID_DEVICE",
            "invalid CUDA device ordinal — check CUDA_VISIBLE_DEVICES",
        )),
        200 => Some(("CUDA_ERROR_INVALID_IMAGE", "corrupted or incompatible CUDA kernel image")),
        201 => Some(("CUDA_ERROR_INVALID_CONTEXT", "no valid CUDA context bound on this thread")),
        209 => Some((
            "CUDA_ERROR_NO_BINARY_FOR_GPU",
            "no precompiled kernel for this GPU SM architecture",
        )),
        214 => Some((
            "CUDA_ERROR_ECC_UNCORRECTABLE",
            "uncorrectable ECC memory error detected on GPU",
        )),
        218 => Some(("CUDA_ERROR_INVALID_PTX", "invalid PTX kernel image")),
        222 => Some((
            "CUDA_ERROR_UNSUPPORTED_PTX_VERSION",
            "PTX version unsupported by installed NVIDIA driver — update the driver",
        )),
        301 => Some(("CUDA_ERROR_FILE_NOT_FOUND", "CUDA kernel module file not found")),
        500 => Some(("CUDA_ERROR_NOT_FOUND", "named CUDA kernel symbol not found in module")),
        600 => Some(("CUDA_ERROR_NOT_READY", "asynchronous GPU operation still in flight")),
        700 => Some(("CUDA_ERROR_ILLEGAL_ADDRESS", "GPU illegal memory access")),
        701 => Some((
            "CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES",
            "kernel launch exceeded GPU register/shared-memory/block limits",
        )),
        702 => Some(("CUDA_ERROR_LAUNCH_TIMEOUT", "GPU kernel execution timed out")),
        709 => Some((
            "CUDA_ERROR_CONTEXT_IS_DESTROYED",
            "CUDA context has been destroyed",
        )),
        710 => Some((
            "CUDA_ERROR_ASSERT",
            "GPU kernel triggered a device-side assert",
        )),
        714 => Some((
            "CUDA_ERROR_HARDWARE_STACK_ERROR",
            "GPU kernel hardware stack error",
        )),
        715 => Some((
            "CUDA_ERROR_ILLEGAL_INSTRUCTION",
            "GPU kernel encountered an illegal instruction",
        )),
        716 => Some(("CUDA_ERROR_MISALIGNED_ADDRESS", "GPU misaligned memory access")),
        717 => Some((
            "CUDA_ERROR_INVALID_ADDRESS_SPACE",
            "GPU kernel performed an operation on an invalid address space",
        )),
        718 => Some((
            "CUDA_ERROR_INVALID_PC",
            "GPU kernel encountered an invalid program counter",
        )),
        719 => Some((
            "CUDA_ERROR_LAUNCH_FAILED",
            "GPU kernel launch failed (sticky fault from this or an earlier kernel)",
        )),
        800 => Some(("CUDA_ERROR_NOT_PERMITTED", "CUDA operation not permitted")),
        801 => Some(("CUDA_ERROR_NOT_SUPPORTED", "CUDA operation not supported on this GPU/driver")),
        803 => Some((
            "CUDA_ERROR_SYSTEM_DRIVER_MISMATCH",
            "NVIDIA driver/runtime version mismatch — update or restart the NVIDIA driver",
        )),
        804 => Some((
            "CUDA_ERROR_COMPAT_NOT_SUPPORTED_ON_DEVICE",
            "CUDA forward compatibility not supported on this GPU — update the NVIDIA driver",
        )),
        900 => Some((
            "CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED",
            "operation is not permitted during CUDA graph capture",
        )),
        901 => Some((
            "CUDA_ERROR_STREAM_CAPTURE_INVALIDATED",
            "CUDA graph capture was invalidated by an earlier error",
        )),
        902 => Some((
            "CUDA_ERROR_STREAM_CAPTURE_MERGE",
            "operation would merge two independent CUDA stream capture sequences",
        )),
        903 => Some((
            "CUDA_ERROR_STREAM_CAPTURE_UNMATCHED",
            "CUDA stream capture was not initiated on this stream",
        )),
        904 => Some((
            "CUDA_ERROR_STREAM_CAPTURE_UNJOINED",
            "CUDA stream capture contains an unjoined fork on another stream",
        )),
        905 => Some((
            "CUDA_ERROR_STREAM_CAPTURE_ISOLATION",
            "operation would create an illegal dependency across CUDA stream capture boundaries",
        )),
        906 => Some((
            "CUDA_ERROR_STREAM_CAPTURE_IMPLICIT",
            "disallowed implicit dependency on legacy/default stream during CUDA graph capture",
        )),
        999 => Some(("CUDA_ERROR_UNKNOWN", "unknown CUDA driver error")),
        _ => None,
    }
}

/// Format a CUDA Driver API error with its symbolic name, numeric `CUresult`, and actionable hint.
pub fn format_cu_error(op: &str, code: i32) -> String {
    match describe_cu_result(code) {
        Some((name, hint)) => format!("{op} failed: {name} (CUresult {code}) — {hint}"),
        None => format!("{op} failed: unknown CUDA error (CUresult {code})"),
    }
}

/// Convert a non-zero `CUresult` into a typed [`Error`] (`Error::OutOfMemory` for
/// `CUDA_ERROR_OUT_OF_MEMORY`, `Error::Kernel` otherwise).
pub fn check_cu(op: &str, code: i32) -> Result<()> {
    if code == 0 {
        Ok(())
    } else if code == 2 {
        Err(Error::OutOfMemory(OutOfMemory::gpu(format_cu_error(op, code))))
    } else {
        Err(Error::Kernel(format_cu_error(op, code)))
    }
}

/// Translate a `cublasStatus_t` numeric code into `(symbol_name, plain_english_hint)`.
pub const fn describe_cublas_status(code: i32) -> Option<(&'static str, &'static str)> {
    match code {
        0 => Some(("CUBLAS_STATUS_SUCCESS", "success")),
        1 => Some(("CUBLAS_STATUS_NOT_INITIALIZED", "cuBLAS library not initialized")),
        3 => Some(("CUBLAS_STATUS_ALLOC_FAILED", "GPU memory allocation failed inside cuBLAS")),
        7 => Some((
            "CUBLAS_STATUS_INVALID_VALUE",
            "invalid argument, matrix shape, or dtype passed to cuBLAS",
        )),
        8 => Some((
            "CUBLAS_STATUS_ARCH_MISMATCH",
            "cuBLAS operation requires a newer GPU SM architecture",
        )),
        11 => Some(("CUBLAS_STATUS_MAPPING_ERROR", "GPU memory access error inside cuBLAS")),
        13 => Some(("CUBLAS_STATUS_EXECUTION_FAILED", "cuBLAS GPU kernel execution failed")),
        14 => Some(("CUBLAS_STATUS_INTERNAL_ERROR", "internal cuBLAS error")),
        15 => Some((
            "CUBLAS_STATUS_NOT_SUPPORTED",
            "cuBLAS operation or dtype combination is not supported on this GPU",
        )),
        _ => None,
    }
}

/// Format a `cuBLAS` / `cuBLASLt` status code with its symbolic name, numeric code, and hint.
pub fn format_cublas_error(op: &str, code: i32) -> String {
    match describe_cublas_status(code) {
        Some((name, hint)) => format!("{op} failed: {name} (cublasStatus {code}) — {hint}"),
        None => format!("{op} failed: unknown cuBLAS error (cublasStatus {code})"),
    }
}

/// Convert a non-zero `cublasStatus_t` into a typed [`Error`] (`Error::OutOfMemory` for
/// `CUBLAS_STATUS_ALLOC_FAILED`, `Error::Kernel` otherwise).
pub fn check_cublas(op: &str, code: i32) -> Result<()> {
    if code == 0 {
        Ok(())
    } else if code == 3 {
        Err(Error::OutOfMemory(OutOfMemory::gpu(format_cublas_error(op, code))))
    } else {
        Err(Error::Kernel(format_cublas_error(op, code)))
    }
}

/// Returns `true` when `code` is a sticky fatal CUDA Driver API `CUresult` after which the
/// current process's CUDA context cannot safely execute further GPU work until process exit.
///
/// Transient / recoverable errors such as `CUDA_ERROR_OUT_OF_MEMORY` (`2`),
/// `CUDA_ERROR_INVALID_VALUE` (`1`), `CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES` (`701`), and
/// `CUDA_ERROR_NOT_READY` (`600`) intentionally return `false`.
pub const fn is_sticky_cu_result(code: i32) -> bool {
    matches!(
        code,
        214 | 700 | 702 | 709 | 710 | 714 | 715 | 716 | 717 | 718 | 719 | 999
    )
}

/// Translate a CUDA 12+ `CUgraphInstantiateResult` enum value from
/// `CUDA_GRAPH_INSTANTIATE_PARAMS::result_out` into its symbolic NVIDIA `cuda.h` name.
pub const fn describe_cu_graph_instantiate_result(code: i32) -> Option<&'static str> {
    match code {
        0 => Some("CUDA_GRAPH_INSTANTIATE_SUCCESS"),
        1 => Some("CUDA_GRAPH_INSTANTIATE_ERROR"),
        2 => Some("CUDA_GRAPH_INSTANTIATE_INVALID_STRUCTURE"),
        3 => Some("CUDA_GRAPH_INSTANTIATE_NODE_OPERATION_NOT_SUPPORTED"),
        4 => Some("CUDA_GRAPH_INSTANTIATE_MULTIPLE_CTXS_NOT_SUPPORTED"),
        5 => Some("CUDA_GRAPH_INSTANTIATE_CONDITIONAL_HANDLE_UNUSED"),
        _ => None,
    }
}

/// Translate a CUDA Driver API `CUgraphNodeType` enum value (returned by `cuGraphNodeGetType`)
/// into its symbolic NVIDIA `cuda.h` name.
pub const fn describe_cu_graph_node_type(code: i32) -> Option<&'static str> {
    match code {
        0 => Some("CU_GRAPH_NODE_TYPE_KERNEL"),
        1 => Some("CU_GRAPH_NODE_TYPE_MEMCPY"),
        2 => Some("CU_GRAPH_NODE_TYPE_MEMSET"),
        3 => Some("CU_GRAPH_NODE_TYPE_HOST"),
        4 => Some("CU_GRAPH_NODE_TYPE_GRAPH"),
        5 => Some("CU_GRAPH_NODE_TYPE_EMPTY"),
        6 => Some("CU_GRAPH_NODE_TYPE_WAIT_EVENT"),
        7 => Some("CU_GRAPH_NODE_TYPE_EVENT_RECORD"),
        8 => Some("CU_GRAPH_NODE_TYPE_EXT_SEMAS_SIGNAL"),
        9 => Some("CU_GRAPH_NODE_TYPE_EXT_SEMAS_WAIT"),
        10 => Some("CU_GRAPH_NODE_TYPE_MEM_ALLOC"),
        11 => Some("CU_GRAPH_NODE_TYPE_MEM_FREE"),
        12 => Some("CU_GRAPH_NODE_TYPE_BATCH_MEM_OP"),
        13 => Some("CU_GRAPH_NODE_TYPE_CONDITIONAL"),
        14 => Some("CU_GRAPH_NODE_TYPE_MEMCPY_BATCH"),
        17 => Some("CU_GRAPH_NODE_TYPE_EXTERNAL_ENGINE"),
        18 => Some("CU_GRAPH_NODE_TYPE_FABRIC_CPY_BATCH"),
        _ => None,
    }
}

/// Returns `true` when `rc` returned by an INT8 dense attention workspace/launch C-ABI entrypoint
/// should be treated as an unsupported shape/sidecar capability (falling back cleanly to cuDNN 9 /
/// BF16 Flash) rather than a hard CUDA failure (`cr-397`).
///
/// - `801` (`cudaErrorNotSupported`) is always treated as unsupported.
/// - `1` (`cudaErrorInvalidValue`) on a validated positive shape with `head_dim ∈ {64, 256}` is
///   also treated as unsupported so older or comfy-kitchen-less sidecars that only implement
///   `D=128` never crash Ideogram 4.6 (`D=256`) or Kandinsky-6 audio (`D=64`).
pub const fn is_int8_attn_unsupported_rc(rc: i32, head_dim: i32, valid_shape: bool) -> bool {
    rc == 801 || (rc == 1 && valid_shape && matches!(head_dim, 64 | 256))
}

/// Format a byte count into a human-readable string (e.g., `1.50 GiB`, `256.0 MiB`).
pub fn format_bytes_human(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    let b = bytes as f64;
    if b >= GIB {
        format!("{:.2} GiB", b / GIB)
    } else if b >= MIB {
        format!("{:.1} MiB", b / MIB)
    } else if b >= KIB {
        format!("{:.1} KiB", b / KIB)
    } else {
        format!("{bytes} B")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn check_cu_translates_common_cuda_error_codes_with_names_hints_and_numbers() {
        assert!(check_cu("cuInit", 0).is_ok());

        let oom = check_cu("cuMemAlloc_v2", 2).unwrap_err();
        assert!(
            matches!(oom, Error::OutOfMemory(_)),
            "CUresult 2 must classify as Error::OutOfMemory, got: {oom:?}"
        );
        let oom_msg = oom.to_string();
        assert!(oom_msg.contains("cuMemAlloc_v2"), "{oom_msg}");
        assert!(oom_msg.contains("CUDA_ERROR_OUT_OF_MEMORY"), "{oom_msg}");
        assert!(oom_msg.contains("CUresult 2"), "{oom_msg}");
        assert!(oom_msg.contains("VRAM"), "{oom_msg}");

        let no_dev = check_cu("cuInit", 100).unwrap_err().to_string();
        assert!(no_dev.contains("CUDA_ERROR_NO_DEVICE"), "{no_dev}");
        assert!(no_dev.contains("CUresult 100"), "{no_dev}");

        let bad_dev = check_cu("cuDeviceGet", 101).unwrap_err().to_string();
        assert!(bad_dev.contains("CUDA_ERROR_INVALID_DEVICE"), "{bad_dev}");
        assert!(bad_dev.contains("CUDA_VISIBLE_DEVICES"), "{bad_dev}");
        assert!(bad_dev.contains("CUresult 101"), "{bad_dev}");

        let bad_ctx = check_cu("cuCtxSetCurrent", 201).unwrap_err().to_string();
        assert!(bad_ctx.contains("CUDA_ERROR_INVALID_CONTEXT"), "{bad_ctx}");
        assert!(bad_ctx.contains("CUresult 201"), "{bad_ctx}");

        let no_bin = check_cu("cuModuleLoadData", 209).unwrap_err().to_string();
        assert!(no_bin.contains("CUDA_ERROR_NO_BINARY_FOR_GPU"), "{no_bin}");
        assert!(no_bin.contains("SM"), "{no_bin}");
        assert!(no_bin.contains("CUresult 209"), "{no_bin}");

        let illegal = check_cu("cuStreamSynchronize", 700).unwrap_err().to_string();
        assert!(illegal.contains("CUDA_ERROR_ILLEGAL_ADDRESS"), "{illegal}");
        assert!(illegal.contains("CUresult 700"), "{illegal}");

        let launch_fail = check_cu("cuLaunchKernel", 719).unwrap_err().to_string();
        assert!(launch_fail.contains("CUDA_ERROR_LAUNCH_FAILED"), "{launch_fail}");
        assert!(launch_fail.contains("CUresult 719"), "{launch_fail}");

        let mismatch = check_cu("cuInit", 803).unwrap_err().to_string();
        assert!(mismatch.contains("CUDA_ERROR_SYSTEM_DRIVER_MISMATCH"), "{mismatch}");
        assert!(mismatch.contains("CUresult 803"), "{mismatch}");

        let compat = check_cu("cuInit", 804).unwrap_err().to_string();
        assert!(compat.contains("CUDA_ERROR_COMPAT_NOT_SUPPORTED_ON_DEVICE"), "{compat}");
        assert!(compat.contains("CUresult 804"), "{compat}");

        let unknown = check_cu("cuFoo", 12345).unwrap_err().to_string();
        assert!(unknown.contains("CUresult 12345"), "{unknown}");
        assert!(unknown.contains("cuFoo"), "{unknown}");
    }

    #[test]
    fn check_cublas_translates_status_codes_and_classifies_alloc_failure() {
        assert!(check_cublas("cublasLtMatmul", 0).is_ok());

        let alloc = check_cublas("cublasLtCreate", 3).unwrap_err();
        assert!(
            matches!(alloc, Error::OutOfMemory(_)),
            "cublasStatus 3 must classify as Error::OutOfMemory, got: {alloc:?}"
        );
        let msg = alloc.to_string();
        assert!(msg.contains("CUBLAS_STATUS_ALLOC_FAILED"), "{msg}");
        assert!(msg.contains("cublasStatus 3"), "{msg}");

        let unsup = check_cublas("cublasLtMatmul", 15).unwrap_err().to_string();
        assert!(unsup.contains("CUBLAS_STATUS_NOT_SUPPORTED"), "{unsup}");
        assert!(unsup.contains("cublasStatus 15"), "{unsup}");
    }

    #[test]
    fn sticky_cu_result_codes_and_descriptions_cover_fatal_faults_and_exclude_oom() {
        for code in [214, 700, 702, 709, 710, 714, 715, 716, 717, 718, 719, 999] {
            assert!(is_sticky_cu_result(code), "CUresult {code} must be sticky");
            let (name, _hint) = describe_cu_result(code)
                .unwrap_or_else(|| panic!("missing description for sticky CUresult {code}"));
            assert!(name.starts_with("CUDA_ERROR_"), "{name}");
        }
        for code in [
            0, 1, 2, 3, 100, 101, 200, 201, 209, 301, 500, 600, 701, 800, 801, 900, 901, 902, 903,
            904, 905, 906,
        ] {
            assert!(
                !is_sticky_cu_result(code),
                "CUresult {code} must NOT be sticky"
            );
        }
    }

    #[test]
    fn graph_instantiate_result_and_node_type_descriptions_match_cuda_h() {
        assert_eq!(
            describe_cu_graph_instantiate_result(0),
            Some("CUDA_GRAPH_INSTANTIATE_SUCCESS")
        );
        assert_eq!(
            describe_cu_graph_instantiate_result(2),
            Some("CUDA_GRAPH_INSTANTIATE_INVALID_STRUCTURE")
        );
        assert_eq!(
            describe_cu_graph_instantiate_result(3),
            Some("CUDA_GRAPH_INSTANTIATE_NODE_OPERATION_NOT_SUPPORTED")
        );
        assert_eq!(
            describe_cu_graph_instantiate_result(4),
            Some("CUDA_GRAPH_INSTANTIATE_MULTIPLE_CTXS_NOT_SUPPORTED")
        );
        assert_eq!(
            describe_cu_graph_instantiate_result(5),
            Some("CUDA_GRAPH_INSTANTIATE_CONDITIONAL_HANDLE_UNUSED")
        );
        assert_eq!(describe_cu_graph_instantiate_result(99), None);

        assert_eq!(describe_cu_graph_node_type(0), Some("CU_GRAPH_NODE_TYPE_KERNEL"));
        assert_eq!(describe_cu_graph_node_type(1), Some("CU_GRAPH_NODE_TYPE_MEMCPY"));
        assert_eq!(describe_cu_graph_node_type(6), Some("CU_GRAPH_NODE_TYPE_WAIT_EVENT"));
        assert_eq!(describe_cu_graph_node_type(10), Some("CU_GRAPH_NODE_TYPE_MEM_ALLOC"));
        assert_eq!(describe_cu_graph_node_type(13), Some("CU_GRAPH_NODE_TYPE_CONDITIONAL"));
        assert_eq!(describe_cu_graph_node_type(14), Some("CU_GRAPH_NODE_TYPE_MEMCPY_BATCH"));
        assert_eq!(describe_cu_graph_node_type(17), Some("CU_GRAPH_NODE_TYPE_EXTERNAL_ENGINE"));
        assert_eq!(describe_cu_graph_node_type(18), Some("CU_GRAPH_NODE_TYPE_FABRIC_CPY_BATCH"));
        assert_eq!(describe_cu_graph_node_type(99), None);

        for code in 900..=906 {
            let (name, _hint) = describe_cu_result(code)
                .unwrap_or_else(|| panic!("missing stream capture description for CUresult {code}"));
            assert!(name.starts_with("CUDA_ERROR_STREAM_CAPTURE_"), "{name}");
        }
    }

    #[test]
    fn int8_attn_unsupported_rc_handles_not_supported_and_sidecar_head_dim_skew() {
        // cudaErrorNotSupported (801) is always a clean fallback signal.
        for d in [64, 128, 256] {
            assert!(is_int8_attn_unsupported_rc(801, d, true));
            assert!(is_int8_attn_unsupported_rc(801, d, false));
        }
        // cr-397: cudaErrorInvalidValue (1) on valid D=64/256 shapes (older D=128-only sidecars)
        // falls back cleanly instead of crashing Ideogram 4.6 (D=256) or Kandinsky-6 (D=64).
        assert!(is_int8_attn_unsupported_rc(1, 64, true));
        assert!(is_int8_attn_unsupported_rc(1, 256, true));
        // Invalid shapes, D=128, OOM, and sticky GPU faults must remain hard errors.
        assert!(!is_int8_attn_unsupported_rc(1, 64, false));
        assert!(!is_int8_attn_unsupported_rc(1, 256, false));
        assert!(!is_int8_attn_unsupported_rc(1, 128, true));
        assert!(!is_int8_attn_unsupported_rc(2, 256, true));
        assert!(!is_int8_attn_unsupported_rc(700, 256, true));
        assert!(!is_int8_attn_unsupported_rc(0, 256, true));
    }
}

//! Shared sticky fatal CUDA context fault classifier for the `Engine <-> executor` seam.
//!
//! Once a CUDA context hits a sticky fatal fault (`CUDA_ERROR_ILLEGAL_ADDRESS`,
//! `CUDA_ERROR_LAUNCH_FAILED`, `CUDA_ERROR_ECC_UNCORRECTABLE`, `CUDA_ERROR_LAUNCH_TIMEOUT`,
//! `CUDA_ERROR_INVALID_ADDRESS_SPACE`, NVIDIA `Xid`, etc.), every subsequent CUDA driver call in
//! that OS process fails permanently until process exit. Both `cozy-runtime` and `engine` share
//! this single source of truth so error classification and worker/daemon recycling stay strictly
//! consistent.

#![forbid(unsafe_code)]

use crate::Frame;

/// Shared wire error code emitted when a sticky fatal CUDA driver fault poisons a process's
/// CUDA context and requires worker / `NodeDaemon` recycling before serving any subsequent job.
pub const CUDA_CONTEXT_POISONED_CODE: &str = "cuda_context_poisoned";

/// Returns `true` when `code` is a sticky fatal CUDA Driver API `CUresult` after which the
/// current process's CUDA context cannot safely execute further GPU work until process exit.
///
/// Transient / recoverable errors such as `CUDA_ERROR_OUT_OF_MEMORY` (`2`),
/// `CUDA_ERROR_INVALID_VALUE` (`1`), `CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES` (`701`), and
/// `CUDA_ERROR_NOT_READY` (`600`) intentionally return `false`.
pub const fn is_sticky_cu_result(code: i32) -> bool {
    matches!(
        code,
        214 | 700 | 702 | 709 | 710 | 714 | 715 | 716 | 717 | 718 | 719 | 721 | 999
    )
}

fn contains_word_ascii_lower(haystack_lower: &str, needle_lower: &str) -> bool {
    let h = haystack_lower.as_bytes();
    let n = needle_lower.as_bytes();
    if n.is_empty() || h.len() < n.len() {
        return false;
    }
    let is_word = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let mut start = 0;
    while let Some(pos) = haystack_lower[start..].find(needle_lower) {
        let idx = start + pos;
        let left_ok = idx == 0 || !is_word(h[idx - 1]);
        let right = idx + n.len();
        let right_ok = right == h.len() || !is_word(h[right]);
        if left_ok && right_ok {
            return true;
        }
        start = idx + 1;
    }
    false
}

fn contains_anchored_sticky_cu_code(haystack_lower: &str) -> bool {
    const PREFIXES: &[&str] = &[
        "curesult",
        "cu_result",
        "cuda_error",
        "cudaerror",
        "cuda error",
        "cuda status",
    ];
    let bytes = haystack_lower.as_bytes();
    let is_word = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    for &prefix in PREFIXES {
        let mut search_from = 0;
        while let Some(rel) = haystack_lower[search_from..].find(prefix) {
            let idx = search_from + rel;
            search_from = idx + 1;
            if idx > 0 && is_word(bytes[idx - 1]) {
                continue;
            }
            let mut cursor = idx + prefix.len();
            while cursor < bytes.len()
                && matches!(bytes[cursor], b' ' | b'\t' | b':' | b'=' | b'(' | b'#' | b'[')
            {
                cursor += 1;
            }
            let num_start = cursor;
            while cursor < bytes.len() && bytes[cursor].is_ascii_digit() {
                cursor += 1;
            }
            if cursor == num_start {
                continue;
            }
            if cursor < bytes.len() && is_word(bytes[cursor]) {
                continue;
            }
            if let Ok(code) = haystack_lower[num_start..cursor].parse::<i32>() {
                if is_sticky_cu_result(code) {
                    return true;
                }
            }
        }
    }
    false
}

fn contains_nvidia_xid_fault(haystack_lower: &str) -> bool {
    let has_nvidia_context = contains_word_ascii_lower(haystack_lower, "nvrm")
        || contains_word_ascii_lower(haystack_lower, "nvidia")
        || contains_word_ascii_lower(haystack_lower, "gpu")
        || contains_word_ascii_lower(haystack_lower, "cuda")
        || contains_word_ascii_lower(haystack_lower, "pci");
    if !has_nvidia_context {
        return false;
    }

    let bytes = haystack_lower.as_bytes();
    let is_word = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let mut search_from = 0;
    while let Some(rel) = haystack_lower[search_from..].find("xid") {
        let idx = search_from + rel;
        search_from = idx + 1;
        let left_ok = idx == 0 || !is_word(bytes[idx - 1]);
        let right = idx + 3;
        let right_ok = right == bytes.len() || !is_word(bytes[right]);
        if !left_ok || !right_ok {
            continue;
        }
        if contains_word_ascii_lower(&haystack_lower[..idx], "nvrm") {
            return true;
        }
        let mut cursor = right;
        while cursor < bytes.len() && matches!(bytes[cursor], b' ' | b'\t' | b':' | b'=' | b'#') {
            cursor += 1;
        }
        if cursor < bytes.len() && bytes[cursor] == b'(' {
            if let Some(close_rel) = haystack_lower[cursor..].find(')') {
                cursor += close_rel + 1;
                while cursor < bytes.len()
                    && matches!(bytes[cursor], b' ' | b'\t' | b':' | b'=' | b'#')
                {
                    cursor += 1;
                }
            }
        }
        let num_start = cursor;
        while cursor < bytes.len() && bytes[cursor].is_ascii_digit() {
            cursor += 1;
        }
        if cursor > num_start && (cursor == bytes.len() || !is_word(bytes[cursor])) {
            return true;
        }
    }
    false
}

/// Classify whether an error string describes a sticky fatal CUDA context fault after which
/// every subsequent CUDA call in that OS process will fail until the process exits.
///
/// Explicitly returns `false` for non-sticky / recoverable errors like `CUDA_ERROR_OUT_OF_MEMORY`
/// (`CUresult 2`), invalid arguments (`CUresult 1`), or unrelated strings containing digits or
/// substrings like `"oxide"`, `"width=700"`, or arbitrary `"xid=42"` without GPU/NVIDIA context.
pub fn is_sticky_cuda_fault(err_msg: &str) -> bool {
    if err_msg.is_empty() {
        return false;
    }
    let lower = err_msg.to_ascii_lowercase();

    const SYMBOLIC_TOKENS: &[&str] = &[
        "cuda_context_poisoned",
        "cuda_error_illegal_address",
        "cuda_error_illegal_instruction",
        "cuda_error_misaligned_address",
        "cuda_error_invalid_address_space",
        "cuda_error_hardware_stack_error",
        "cuda_error_launch_timeout",
        "cuda_error_launch_failed",
        "cuda_error_ecc_uncorrectable",
        "cuda_error_context_is_destroyed",
        "cuda_error_assert",
        "cuda_error_invalid_pc",
        "cuda_error_unknown",
        "cudaerrorillegaladdress",
        "cudaerrorillegalinstruction",
        "cudaerrormisalignedaddress",
        "cudaerrorinvalidaddressspace",
        "cudaerrorhardwarestackerror",
        "cudaerrorlaunchtimeout",
        "cudaerrorlaunchfailure",
        "cudaerroreccuncorrectable",
        "cudaerrorcontextisdestroyed",
        "cudaerrorassert",
        "cudaerrorinvalidpc",
        "cudaerrorunknown",
    ];
    if SYMBOLIC_TOKENS
        .iter()
        .any(|tok| contains_word_ascii_lower(&lower, tok))
    {
        return true;
    }

    if contains_anchored_sticky_cu_code(&lower) || contains_nvidia_xid_fault(&lower) {
        return true;
    }

    const UNCONDITIONAL_PHRASES: &[&str] = &[
        "illegal memory access",
        "an illegal instruction was encountered",
        "gpu kernel encountered an illegal instruction",
        "misaligned memory access",
        "hardware stack error",
        "unspecified launch failure",
        "device-side assert triggered",
        "uncorrectable ecc",
        "ecc uncorrectable",
        "cuda context has been destroyed",
        "device poisoned; reservations retained",
        "varena gpu memory manager poisoned",
    ];
    if UNCONDITIONAL_PHRASES.iter().any(|p| lower.contains(p)) {
        return true;
    }

    let mentions_gpu_cuda = contains_word_ascii_lower(&lower, "cuda")
        || contains_word_ascii_lower(&lower, "gpu")
        || contains_word_ascii_lower(&lower, "kernel")
        || contains_word_ascii_lower(&lower, "driver");
    if mentions_gpu_cuda
        && (lower.contains("misaligned address")
            || lower.contains("illegal instruction")
            || lower.contains("invalid address space")
            || lower.contains("context is destroyed"))
    {
        return true;
    }

    false
}

/// Only runtime-fault error codes may be inspected for sticky CUDA fault strings in their detail
/// or outcome message. User-input, request-validation, missing-weight, cancellation, OOM, and
/// out-of-process sidecar (`text_encoder_failed`) codes MUST NEVER trigger CUDA context poisoning.
fn code_may_carry_sticky_cuda_fault(code: &str) -> bool {
    matches!(
        code,
        "" | CUDA_CONTEXT_POISONED_CODE
            | "execution_failed"
            | "internal_error"
            | "runtime_error"
            | "kernel_failed"
            | "quantize_failed"
    )
}

/// If `frame` reports a sticky fatal CUDA context fault, returns the human-readable fault reason.
///
/// Guards against multi-tenant DoS by refusing to inspect `detail`/`message` on non-runtime
/// error codes (such as `invalid_input`, `invalid_request`, `missing_weights`, `unsupported`,
/// `canceled`, `device_out_of_memory`, or `text_encoder_failed`) or on succeeded/canceled
/// outcomes.
pub fn frame_cuda_poisoned_reason(frame: &Frame) -> Option<String> {
    if frame.code == CUDA_CONTEXT_POISONED_CODE {
        return Some(if !frame.detail.is_empty() {
            frame.detail.clone()
        } else if !frame.poisoned.is_empty() {
            frame.poisoned.clone()
        } else {
            "CUDA context poisoned".into()
        });
    }
    if !frame.poisoned.is_empty() && is_sticky_cuda_fault(&frame.poisoned) {
        return Some(frame.poisoned.clone());
    }
    if !frame.ok
        && code_may_carry_sticky_cuda_fault(&frame.code)
        && is_sticky_cuda_fault(&frame.detail)
    {
        return Some(frame.detail.clone());
    }
    if let Some(outcome) = &frame.outcome {
        if matches!(
            outcome.terminal.as_str(),
            "succeeded" | "completed" | "canceled"
        ) {
            return None;
        }
        if outcome.code == CUDA_CONTEXT_POISONED_CODE {
            return Some(if outcome.message.is_empty() {
                "CUDA context poisoned".into()
            } else {
                outcome.message.clone()
            });
        }
        if code_may_carry_sticky_cuda_fault(&outcome.code)
            && is_sticky_cuda_fault(&outcome.message)
        {
            return Some(outcome.message.clone());
        }
    }
    None
}

/// Returns `true` when an executor reply [`Frame`] indicates a sticky fatal CUDA context fault.
pub fn is_frame_cuda_poisoned(frame: &Frame) -> bool {
    frame_cuda_poisoned_reason(frame).is_some()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Outcome;

    #[test]
    fn sticky_cuda_fault_classifier_matches_fatal_errors_and_rejects_false_positives() {
        for code in [214, 700, 702, 709, 710, 714, 715, 716, 717, 718, 719, 999] {
            assert!(is_sticky_cu_result(code), "CUresult {code} must be sticky");
            let msg = format!("cuStreamSynchronize failed (CUresult {code})");
            assert!(is_sticky_cuda_fault(&msg), "expected sticky for: {msg}");
        }

        for msg in [
            "cuStreamSynchronize failed: CUDA_ERROR_ILLEGAL_ADDRESS (CUresult 700)",
            "cuLaunchKernel failed: CUDA_ERROR_ILLEGAL_INSTRUCTION (CUresult 715)",
            "cuCtxSynchronize failed: CUDA_ERROR_MISALIGNED_ADDRESS (CUresult 716)",
            "cuLaunchKernel failed: CUDA_ERROR_INVALID_ADDRESS_SPACE (CUresult 717)",
            "cuLaunchKernel failed: CUDA_ERROR_HARDWARE_STACK_ERROR (CUresult 714)",
            "cuStreamSynchronize failed: CUDA_ERROR_LAUNCH_TIMEOUT (CUresult 702)",
            "cuLaunchKernel failed: CUDA_ERROR_LAUNCH_FAILED (CUresult 719)",
            "cuMemcpyDtoH failed: CUDA_ERROR_ECC_UNCORRECTABLE (CUresult 214)",
            "cuCtxSetCurrent failed: CUDA_ERROR_CONTEXT_IS_DESTROYED (CUresult 709)",
            "cuStreamSynchronize failed: CUDA_ERROR_UNKNOWN (CUresult 999)",
            "cudaErrorContextIsDestroyed: context invalidated",
            "cudaErrorIllegalAddress: kernel fault",
            "GPU hit ECC uncorrectable error during matmul",
            "uncorrectable ECC memory error on device 0",
            "CUDA error: an illegal memory access was encountered",
            "NVRM: Xid (PCI:0000:01:00): 31, pid=1234",
            "GPU fault Xid 79 fallen off the bus",
            "NVIDIA Xid: 48 double bit ECC error",
            "device-side assert triggered in attention kernel",
            "cuda_context_poisoned: prior fault",
        ] {
            assert!(is_sticky_cuda_fault(msg), "expected sticky fault for: {msg}");
        }

        for code in [0, 1, 2, 3, 100, 101, 200, 201, 209, 301, 500, 600, 701, 800, 801, 901] {
            assert!(
                !is_sticky_cu_result(code),
                "CUresult {code} must NOT be sticky"
            );
            let msg = format!("cuMemAlloc_v2 failed (CUresult {code})");
            assert!(!is_sticky_cuda_fault(&msg), "unexpected sticky for: {msg}");
        }

        for msg in [
            "",
            "cuMemAlloc_v2 failed: CUDA_ERROR_OUT_OF_MEMORY (CUresult 2) — GPU ran out of VRAM",
            "CUDA_ERROR_INVALID_VALUE (CUresult 1)",
            "CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES (CUresult 701)",
            "CUresult 7000 is not a sticky code",
            "prompt contains iron oxide and hydrogen peroxide",
            "rendered 700x700 image with seed=999 on port 7190",
            "HTTP 214 Transformation Applied",
            "request xid=42 failed validation",
            "transaction xid 7 timed out",
            "epoxide resin shader xid_cache miss",
            "missing weight chunk for component transformer (not downloaded locally)",
        ] {
            assert!(
                !is_sticky_cuda_fault(msg),
                "innocent/non-sticky string must NOT match: {msg}"
            );
        }
    }

    #[test]
    fn frame_cuda_poisoned_reason_blocks_user_input_and_non_runtime_dos() {
        let make_outcome_frame = |terminal: &str, code: &str, message: &str| Frame {
            reply: "invoke".into(),
            ok: true,
            quiescent: true,
            outcome: Some(Outcome {
                terminal: terminal.into(),
                origin: "runtime".into(),
                code: code.into(),
                message: message.into(),
                traceback: String::new(),
                paused_checkpoint: None,
            }),
            ..Frame::default()
        };

        // Positive runtime faults:
        assert!(is_frame_cuda_poisoned(&make_outcome_frame(
            "failed",
            CUDA_CONTEXT_POISONED_CODE,
            "verbatim sticky error",
        )));
        assert!(is_frame_cuda_poisoned(&make_outcome_frame(
            "failed",
            "execution_failed",
            "cuStreamSynchronize failed: CUDA_ERROR_ILLEGAL_ADDRESS (CUresult 700)",
        )));
        assert!(is_frame_cuda_poisoned(&make_outcome_frame(
            "failed",
            "internal_error",
            "GPU hit ECC uncorrectable error",
        )));

        // Negative: user-controlled / non-runtime error codes echoing sticky CUDA tokens MUST NOT
        // poison the shared daemon!
        for code in [
            "invalid_input",
            "invalid_request",
            "missing_weights",
            "unsupported",
            "canceled",
            "device_out_of_memory",
            "text_encoder_failed",
            "media_failed",
        ] {
            let f = make_outcome_frame(
                "failed",
                code,
                "invalid prompt: CUDA_ERROR_ILLEGAL_ADDRESS (CUresult 700)",
            );
            assert!(
                !is_frame_cuda_poisoned(&f),
                "error code `{code}` must NEVER trigger CUDA context poisoning"
            );

            let refusal = Frame {
                reply: "prepare_request".into(),
                ok: false,
                code: code.into(),
                detail: "bad input: CUDA_ERROR_ILLEGAL_ADDRESS (CUresult 700)".into(),
                ..Frame::default()
            };
            assert!(
                !is_frame_cuda_poisoned(&refusal),
                "refusal code `{code}` must NEVER trigger CUDA context poisoning"
            );
        }

        // Negative: succeeded/canceled outcomes never poison even if message/code is unusual.
        assert!(!is_frame_cuda_poisoned(&make_outcome_frame(
            "succeeded",
            "",
            "CUDA_ERROR_ILLEGAL_ADDRESS",
        )));
        assert!(!is_frame_cuda_poisoned(&make_outcome_frame(
            "canceled",
            "execution_failed",
            "CUDA_ERROR_ILLEGAL_ADDRESS",
        )));
    }

    #[test]
    fn varena_poisoned_error_maps_to_sticky_cuda_fault_for_worker_recycling() {
        assert!(is_sticky_cu_result(721));
        for msg in [
            "device poisoned; reservations retained: varena weight_resident_bytes accounting underflow",
            "varena VMM error: device poisoned; reservations retained: sticky GPU memory manager fault",
            "cuda_context_poisoned: varena GPU memory manager poisoned: cuEventSynchronize failed",
            "varena GPU memory manager poisoned: sticky fault",
        ] {
            assert!(
                is_sticky_cuda_fault(msg),
                "poisoned varena error MUST trigger sticky worker recycling: {msg}"
            );
        }

        let frame = Frame {
            reply: "invoke".into(),
            ok: true,
            quiescent: true,
            outcome: Some(Outcome {
                terminal: "failed".into(),
                origin: "runtime".into(),
                code: "execution_failed".into(),
                message: "device poisoned; reservations retained: sticky GPU fault".into(),
                traceback: String::new(),
                paused_checkpoint: None,
            }),
            ..Frame::default()
        };
        assert!(is_frame_cuda_poisoned(&frame));
    }
}

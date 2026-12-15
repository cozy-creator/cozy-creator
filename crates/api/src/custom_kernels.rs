//! Custom GPU kernel manifest declarations and trust-tier classification for `.wasm` packages
//! (`#4591`, `#4577` Phase 5).
//!
//! Owner decision (2026-12-15):
//! - Pure-Strassen `.wasm` packages (`uses_custom_gpu_kernels: false`) run in-process inside
//!   Wasmtime over Strassen's shared CUDA/Metal context (0 extra VRAM overhead).
//! - `.wasm` packages bundling custom `.fatbin` / `.ptx` / `.metallib` GPU kernels
//!   (`uses_custom_gpu_kernels: true`) MUST run in their own isolated child OS process
//!   (`cozy __cozy_wasm_gpu_worker`) with a dedicated CUDA/Metal context, budgeted ~400 MiB base
//!   context VRAM overhead, and a hard `SIGKILL` execution watchdog.

#![forbid(unsafe_code)]

use std::collections::HashSet;

use serde::{Deserialize, Serialize};

/// Maximum number of parameters declared on one custom GPU kernel function signature.
pub const MAX_CUSTOM_KERNEL_PARAMS: usize = 64;
/// Maximum byte length of a declared custom GPU kernel function name.
pub const MAX_CUSTOM_KERNEL_NAME_BYTES: usize = 256;

/// Execution trust tier for a `.wasm` package.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WasmTrustTier {
    /// Pure-Strassen `.wasm` package: runs in-process over Strassen's shared CUDA/Metal context
    /// with zero extra VRAM overhead.
    #[default]
    PureStrassen,
    /// Custom-GPU-kernel `.wasm` package: runs in an isolated child OS process
    /// (`cozy __cozy_wasm_gpu_worker`) with a dedicated CUDA/Metal context and hard `SIGKILL`
    /// watchdog.
    IsolatedCustomGpuKernel,
}

impl WasmTrustTier {
    /// Stable machine-readable trust tier identifier.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PureStrassen => "pure_strassen",
            Self::IsolatedCustomGpuKernel => "isolated_custom_gpu_kernel",
        }
    }

    /// Whether packages in this trust tier require a dedicated child OS process + GPU context.
    #[inline]
    pub const fn requires_isolated_gpu_worker(self) -> bool {
        matches!(self, Self::IsolatedCustomGpuKernel)
    }
}

/// Binary or intermediate format of a declared custom GPU kernel bundle.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CustomKernelFormat {
    /// NVIDIA fatbin container (prebuilt CUBINs + optional PTX driver-JIT fallback).
    Fatbin,
    /// Single-architecture NVIDIA ELF cubin binary.
    Cubin,
    /// NVIDIA PTX intermediate assembly (driver-JIT compiled).
    Ptx,
    /// Precompiled Apple Silicon Metal library (`.metallib`).
    Metallib,
}

impl CustomKernelFormat {
    /// Canonical lowercase format name.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fatbin => "fatbin",
            Self::Cubin => "cubin",
            Self::Ptx => "ptx",
            Self::Metallib => "metallib",
        }
    }

    /// Whether this bundle targets NVIDIA CUDA.
    #[inline]
    pub const fn is_cuda(self) -> bool {
        matches!(self, Self::Fatbin | Self::Cubin | Self::Ptx)
    }

    /// Whether this bundle targets Apple Metal.
    #[inline]
    pub const fn is_metal(self) -> bool {
        matches!(self, Self::Metallib)
    }
}

/// Declared parameter type in a custom GPU kernel function signature.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CustomKernelParamType {
    /// Read-only Strassen tensor handle (unpacked to validated device pointer/buffer).
    Tensor,
    /// Mutable output Strassen tensor handle (rejects immutable weights and host buffers).
    TensorMut,
    I32,
    U32,
    I64,
    U64,
    F32,
    F64,
}

/// Declared entrypoint signature for one kernel exported by a [`CustomKernelBundle`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CustomKernelFunctionSignature {
    /// Exported kernel symbol name inside the `.fatbin`, `.ptx`, or `.metallib` module.
    pub name: String,
    /// Ordered kernel parameter types (tensors + scalars).
    #[serde(default)]
    pub params: Vec<CustomKernelParamType>,
    /// Optional declared dynamic shared-memory / threadgroup-memory ceiling in bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_shared_mem_bytes: Option<u32>,
}

impl CustomKernelFunctionSignature {
    /// Validate this kernel function signature.
    pub fn validate(&self) -> Result<(), String> {
        if self.name.is_empty() || self.name.len() > MAX_CUSTOM_KERNEL_NAME_BYTES {
            return Err(format!(
                "custom kernel function name length {} must be in 1..={MAX_CUSTOM_KERNEL_NAME_BYTES}",
                self.name.len()
            ));
        }
        if !self
            .name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'$'))
        {
            return Err(format!(
                "custom kernel function name {:?} contains disallowed characters",
                self.name
            ));
        }
        if self.params.len() > MAX_CUSTOM_KERNEL_PARAMS {
            return Err(format!(
                "custom kernel function {:?} declares {} params (max {MAX_CUSTOM_KERNEL_PARAMS})",
                self.name,
                self.params.len()
            ));
        }
        Ok(())
    }
}

/// Declared data-only custom GPU kernel bundle attached to a `.wasm` package manifest.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CustomKernelBundle {
    /// Kernel payload format (`fatbin | ptx | metallib`).
    pub format: CustomKernelFormat,
    /// Lowercase 64-hex SHA-256 digest of the kernel bundle payload.
    pub sha256: String,
    /// Optional byte length of the bundle payload.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub length: Option<u64>,
    /// Optional download URL (empty when pushed directly via objects).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub url: String,
    /// Declared kernel function signatures exposed by this bundle.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub kernels: Vec<CustomKernelFunctionSignature>,
}

impl CustomKernelBundle {
    /// Normalized lowercase 64-hex SHA-256 digest (stripping an optional `sha256:` prefix).
    pub fn normalized_sha256(&self) -> Result<String, String> {
        let trimmed = self.sha256.trim();
        let hex = trimmed
            .strip_prefix("sha256:")
            .unwrap_or(trimmed)
            .to_ascii_lowercase();
        if hex.len() != 64 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(format!(
                "invalid custom kernel bundle sha256 digest: {:?}",
                self.sha256
            ));
        }
        Ok(hex)
    }

    /// Validate bundle digest and declared kernel function signatures.
    pub fn validate(&self) -> Result<(), String> {
        let _ = self.normalized_sha256()?;
        if self.kernels.is_empty() {
            return Err(format!(
                "custom kernel bundle ({}) must declare at least one kernel signature",
                self.format.as_str()
            ));
        }
        let mut seen = HashSet::with_capacity(self.kernels.len());
        for kernel in &self.kernels {
            kernel.validate()?;
            if !seen.insert(kernel.name.as_str()) {
                return Err(format!(
                    "duplicate custom kernel function signature {:?}",
                    kernel.name
                ));
            }
        }
        Ok(())
    }
}

/// Validate manifest trust-tier consistency (`uses_custom_gpu_kernels` vs `custom_kernel_bundles`)
/// and return the resulting [`WasmTrustTier`].
///
/// Fails closed if custom kernel bundles are declared while `uses_custom_gpu_kernels` is `false`,
/// or if `uses_custom_gpu_kernels` is `true` with invalid bundle metadata.
pub fn validate_custom_kernel_declaration(
    uses_custom_gpu_kernels: bool,
    bundles: &[CustomKernelBundle],
) -> Result<WasmTrustTier, String> {
    if !uses_custom_gpu_kernels && !bundles.is_empty() {
        return Err(
            "custom_kernel_bundles declared while uses_custom_gpu_kernels is false; set uses_custom_gpu_kernels: true explicitly"
                .into(),
        );
    }
    if !uses_custom_gpu_kernels {
        return Ok(WasmTrustTier::PureStrassen);
    }
    for bundle in bundles {
        bundle.validate()?;
    }
    Ok(WasmTrustTier::IsolatedCustomGpuKernel)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_bundle(format: CustomKernelFormat) -> CustomKernelBundle {
        CustomKernelBundle {
            format,
            sha256: "a".repeat(64),
            length: Some(4096),
            url: String::new(),
            kernels: vec![CustomKernelFunctionSignature {
                name: "fused_custom_op".into(),
                params: vec![
                    CustomKernelParamType::Tensor,
                    CustomKernelParamType::TensorMut,
                    CustomKernelParamType::U32,
                ],
                max_shared_mem_bytes: Some(8192),
            }],
        }
    }

    #[test]
    fn custom_kernel_bundle_serde_round_trip() {
        for fmt in [
            CustomKernelFormat::Fatbin,
            CustomKernelFormat::Cubin,
            CustomKernelFormat::Ptx,
            CustomKernelFormat::Metallib,
        ] {
            let bundle = sample_bundle(fmt);
            let json = serde_json::to_string(&bundle).expect("serialize");
            let parsed: CustomKernelBundle = serde_json::from_str(&json).expect("deserialize");
            assert_eq!(parsed, bundle);
            assert!(parsed.validate().is_ok());
        }
    }

    #[test]
    fn trust_tier_validation_fails_closed_on_undeclared_or_malformed_bundles() {
        // Pure Strassen package
        assert_eq!(
            validate_custom_kernel_declaration(false, &[]).unwrap(),
            WasmTrustTier::PureStrassen
        );
        // Valid isolated custom kernel package
        let valid = vec![sample_bundle(CustomKernelFormat::Fatbin)];
        assert_eq!(
            validate_custom_kernel_declaration(true, &valid).unwrap(),
            WasmTrustTier::IsolatedCustomGpuKernel
        );
        // Undeclared bundles with uses_custom_gpu_kernels=false MUST fail loudly
        assert!(validate_custom_kernel_declaration(false, &valid).is_err());

        // Bad sha256 fails
        let mut bad_sha = sample_bundle(CustomKernelFormat::Ptx);
        bad_sha.sha256 = "not-a-sha".into();
        assert!(validate_custom_kernel_declaration(true, &[bad_sha]).is_err());

        // Empty kernels list fails
        let mut no_kernels = sample_bundle(CustomKernelFormat::Metallib);
        no_kernels.kernels.clear();
        assert!(validate_custom_kernel_declaration(true, &[no_kernels]).is_err());

        // Duplicate kernel function name fails
        let mut dup = sample_bundle(CustomKernelFormat::Fatbin);
        dup.kernels.push(dup.kernels[0].clone());
        assert!(validate_custom_kernel_declaration(true, &[dup]).is_err());

        // Invalid kernel name fails
        let mut bad_name = sample_bundle(CustomKernelFormat::Fatbin);
        bad_name.kernels[0].name = "bad name; rm -rf".into();
        assert!(validate_custom_kernel_declaration(true, &[bad_name]).is_err());
    }

    #[test]
    fn interface_parse_distinguishes_pure_strassen_from_custom_gpu_kernels() {
        let pure_doc = serde_json::json!({
            "format": "cozy.package.interface/1",
            "application": "pkg:app",
            "entrypoints": []
        });
        assert!(!crate::interface::uses_custom_gpu_kernels(&pure_doc));
        let pure_iface = crate::interface::Interface::parse(&pure_doc).expect("parse pure");
        assert!(!pure_iface.uses_custom_gpu_kernels);
        assert!(pure_iface.custom_kernel_bundles.is_empty());
        assert_eq!(pure_iface.trust_tier(), WasmTrustTier::PureStrassen);

        let custom_doc = serde_json::json!({
            "format": "cozy.package.interface/1",
            "application": "pkg:custom",
            "uses_custom_gpu_kernels": true,
            "custom_kernel_bundles": [sample_bundle(CustomKernelFormat::Fatbin)],
            "entrypoints": []
        });
        assert!(crate::interface::uses_custom_gpu_kernels(&custom_doc));
        let custom_iface = crate::interface::Interface::parse(&custom_doc).expect("parse custom");
        assert!(custom_iface.uses_custom_gpu_kernels);
        assert_eq!(custom_iface.custom_kernel_bundles.len(), 1);
        assert_eq!(
            custom_iface.trust_tier(),
            WasmTrustTier::IsolatedCustomGpuKernel
        );

        // Fail-closed checks: malformed or contradictory custom_kernel_bundles MUST fail
        // `Interface::parse` AND fail closed to `uses_custom_gpu_kernels == true`!
        let malformed_bundles = serde_json::json!({
            "format": "cozy.package.interface/1",
            "application": "pkg:malformed",
            "custom_kernel_bundles": [{"format": "fatbin", "sha256": 12345}],
            "entrypoints": []
        });
        assert!(crate::interface::uses_custom_gpu_kernels(
            &malformed_bundles
        ));
        assert!(crate::interface::Interface::parse(&malformed_bundles).is_err());

        let contradictory = serde_json::json!({
            "format": "cozy.package.interface/1",
            "application": "pkg:contradictory",
            "uses_custom_gpu_kernels": false,
            "custom_kernel_bundles": [sample_bundle(CustomKernelFormat::Cubin)],
            "entrypoints": []
        });
        assert!(crate::interface::uses_custom_gpu_kernels(&contradictory));
        assert!(crate::interface::Interface::parse(&contradictory).is_err());

        let wrong_type_flag = serde_json::json!({
            "format": "cozy.package.interface/1",
            "application": "pkg:wrong_flag",
            "uses_custom_gpu_kernels": "true",
            "entrypoints": []
        });
        assert!(crate::interface::uses_custom_gpu_kernels(&wrong_type_flag));
        assert!(crate::interface::Interface::parse(&wrong_type_flag).is_err());
    }
}

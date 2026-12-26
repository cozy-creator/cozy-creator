//! Native CUDA kernel registry & inventory for `crates/strassen-kernels/`.
//!
//! `strassen-kernels` never embeds kernel blobs via `include_bytes!` and never requires Python,
//! PyTorch, Triton, or `uv`. Instead, it loads Cozy's precompiled CUDA kernels as **per-SM C-ABI
//! sidecar shared libraries** via `libloading` (`libstrassen_kernels_sm86.so`,
//! `libstrassen_kernels_sm89.so`, `libstrassen_kernels_sm90.so`, `libstrassen_kernels_sm100.so`,
//! `libstrassen_kernels_sm120.so`; ~40–60 MiB per user GPU, ~150–250 MiB total across all SM
//! targets), exporting a single versioned `kernel_table()` C-ABI struct per sidecar:
//!
//! - Linear / GEMM (`csrc/adapted/`, `csrc/custom/`): `int8.convrot` (`quantize_activations.cu`,
//!   `gemm_int8_mma.cu`, `gemm_int8_tma.cu`), `fp8.rowwise` (`gemm_fp8_tma.cu`,
//!   `gemm_fp8_gated_residual_tma.cu`), `w4a8.convrot` (`gemm_w4a8_mma.cu`), `svdq.nvfp4`
//!   (`svdquant.cu`), `nvfp4` (`gemm_nvfp4.cu`, `gemm_nvfp4_tcgen05.cu`), MoE grouped GEMM
//!   (`moe.cu`), and fused activation-quantization prologues (`gemm_int8.h`).
//! - Attention (`csrc/shims/cudnn_fe.cpp`, `csrc/custom/`): lossless cuDNN 9 SDPA & FlashAttention-2
//!   (`flash_attention.cu`, `flash_attention_fp16acc.cu`), `mma.sync` INT8 dense & block-sparse
//!   (`attention_int8_mma.cu`), Hopper `sm_90a` WGMMA INT8+FP8 (`attention_int8_fp8_wgmma.cu`),
//!   Blackwell `sm_100a`/`sm_103a` `tcgen05` FP8 (`attention_fp8_tcgen05.cu`), and 3D window /
//!   neighborhood attention (`shims/comfy_kitchen.cu`).
//! - Norms, modulation, RoPE, residuals, activations, sampling, and LoRA baking
//!   (`csrc/custom/{norm,adaln,rope,residual,activation,sampling,qkv_norm_rope_quantize,residual_rms_norm_adaln_quantize,lora_bake}.cu`).
//! - 1D/2D/3D Conv & VAE ops (`csrc/custom/{conv1d,conv2d,conv3d,conv3d_int8_mma,resample,elementwise,layout}.cu`).

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::QuantLane;
use crate::{Error, Result};

/// Target footprint for the complete multi-SM precompiled sidecar catalog (~150–250 MiB total).
pub const TARGET_BUNDLE_FOOTPRINT_MIN_MIB: u64 = 150;
pub const TARGET_BUNDLE_FOOTPRINT_MAX_MIB: u64 = 250;
/// Target footprint for a single user GPU's per-SM C-ABI sidecar shared library loaded via
/// `libloading` (owner decision 2026-12-06: ~40–60 MiB per SM, never baked via `include_bytes!`).
pub const TARGET_PER_SM_SIDECAR_MIN_MIB: u64 = 40;
pub const TARGET_PER_SM_SIDECAR_MAX_MIB: u64 = 60;

/// Supported NVIDIA SM target families compiled by `crates/strassen-kernels/CMakeLists.txt`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SmArch {
    Sm80,
    Sm86,
    Sm89,
    Sm90,
    Sm100,
    Sm103,
    Sm120,
    Sm121,
}

/// Hardware INT8 GEMM execution strategy for an NVIDIA [`SmArch`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Int8GemmStrategy {
    /// Hardware lacks INT8 Tensor Cores (Blackwell B300 `sm_103`).
    Unsupported,
    /// SM80+ `mma.sync` (`gemm_int8_mma.cu`), with single-launch GEMV for `M <= 4`.
    MmaSync,
    /// Hopper `sm_90a` WGMMA TMA (`gemm_int8_tma.cu`), falling back to `MmaSync`.
    TmaWgmma,
    /// Datacenter Blackwell `sm_100a` `tcgen05` TMA (`gemm_int8_tma.cu`), falling back to `MmaSync`.
    TmaTcgen05,
    /// Consumer Blackwell `sm_120a`/`sm_121a` TMA INT8 (falling back to `MmaSync`).
    TmaSm120,
}

/// Hardware FP8 E4M3 GEMM execution strategy for an NVIDIA [`SmArch`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Fp8GemmStrategy {
    /// Ampere `sm_80`/`sm_86`: no hardware FP8 Tensor Cores.
    FusedDequantBf16,
    /// Ada `sm_89`: cuBLASLt `OUTER_VEC_32F` rowwise (with exact per-row/per-col dequantization
    /// + cuBLASLt BF16/FP16 fallback when cuBLASLt declines `OUTER_VEC_32F`) / `SCALAR_32F` tensorwise.
    CublasLtOnly,
    /// Hopper `sm_90a`: cuBLASLt for `M >= cublas_min_m && N >= cublas_min_n`, else CUTLASS WGMMA (`gemm_fp8_tma.cu`).
    WgmmaHybridCublasLt {
        cublas_min_m: usize,
        cublas_min_n: usize,
    },
    /// Datacenter Blackwell `sm_100a`/`sm_103a`: CUTLASS `tcgen05` FP8 (`gemm_fp8_tma.cu`), fallback cuBLASLt.
    Tcgen05,
    /// Consumer Blackwell `sm_120a`/`sm_121a`: CUTLASS TMA `mma.sync` FP8 (`gemm_fp8_tma.cu`), fallback cuBLASLt.
    MmaSyncSm120,
}

/// Hardware NVFP4 / SVDQuant execution strategy for an NVIDIA [`SmArch`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Nvfp4Strategy {
    /// Ampere/Ada/Hopper: no hardware FP4 Tensor Cores.
    FusedDequantBf16,
    /// Datacenter Blackwell `sm_100a`/`sm_103a`: `tcgen05` block-scaled FP4 / cuBLASLt NVFP4.
    Tcgen05BlockScaled,
    /// Consumer Blackwell `sm_120a`/`sm_121a`: `mma.sync.kind::mxf4nvf4` (`svdquant.cu`) / cuBLASLt NVFP4.
    MmaSyncBlockScaled,
}

/// Declarative per-SM hardware capability & dispatch specification (single source of truth
/// replacing scattered `SmArch` / `QuantLane` match ladders across `catalog.rs`, `ops.rs`,
/// and `adapter.rs`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArchSpec {
    pub arch: SmArch,
    pub sm_code: u32,
    /// Whether architecture-accelerated `sm_XXa` SASS targets are compiled (`sm_90a`, `sm_100a`, `sm_103a`, `sm_120a`, `sm_121a`).
    pub uses_arch_accelerated_suffix: bool,

    // Hardware tensor-core primitives
    pub has_int8_tc: bool,
    pub has_fp8_tc: bool,
    pub has_nvfp4_tc: bool,
    pub has_wgmma: bool,
    pub has_tcgen05: bool,

    // Linear / Quantization strategies
    /// Ordered preference list for `--lane auto` (`SmArch::preferred_auto_lane`), eliminating
    /// any contradiction between hardware peak lane and runtime auto-lane fallback.
    pub auto_lane_priority: &'static [QuantLane],
    /// Top-throughput hardware quantization lane for automatic lane selection.
    pub default_quant_lane: QuantLane,
    pub prefers_tma_int8: bool,
    pub int8_gemm_strategy: Int8GemmStrategy,
    pub fp8_gemm_strategy: Fp8GemmStrategy,
    pub nvfp4_strategy: Nvfp4Strategy,
    pub w4a8_unpack_min_m: Option<usize>,

    // Attention & Conv strategies
    pub prefers_cudnn_sdpa: bool,
    /// Whether automatic `Fast`/`Aggressive` profiles engage native Sol block-sparse attention
    /// (`BlockSparseInt8Mma` on `MmaSync`, `BlockSparseInt8Fp8Wgmma` on Hopper `sm_90a`,
    /// `BlockSparseFp8Tcgen05` on Blackwell `sm_100a/103a`).
    pub supports_auto_sol_sparse: bool,
    /// Preferred `conv3d_int8_mma.cu` tile config (`None` => cuDNN 9 BF16 3D Conv wins or INT8 unsupported).
    pub conv8_tile_config: Option<i32>,

    // Packaging contract (checked against `.github/workflows/strassen-publish.yaml`)
    pub ship_linux_x86_64: bool,
    pub ship_linux_aarch64: bool,
    pub ship_windows_x86_64: bool,
}

impl ArchSpec {
    /// Canonical required C-ABI symbols exported by the per-SM sidecar library for `(self, is_windows)`.
    ///
    /// Derived directly from `crates/strassen-kernels/csrc/include/strassen_kernels_abi.h` predicates (`cr-403`, `cr-440`),
    /// matching the generated `required_symbols.cmake` verified by CI.
    pub fn required_sidecar_symbols(self, is_windows: bool) -> Vec<&'static str> {
        crate::abi::required_sidecar_symbols_for(self.arch, is_windows)
    }
}

/// Canonical declarative hardware capability table across all 8 supported NVIDIA SM architectures.
///
/// Indexed directly by `arch as usize` (verified at compile time against [`SmArch::ALL`]).
pub const ARCH_SPECS: [ArchSpec; 8] = [
    // Sm80 (Ampere A100)
    ArchSpec {
        arch: SmArch::Sm80,
        sm_code: 80,
        uses_arch_accelerated_suffix: false,
        has_int8_tc: true,
        has_fp8_tc: false,
        has_nvfp4_tc: false,
        has_wgmma: false,
        has_tcgen05: false,
        auto_lane_priority: &[QuantLane::Int8ConvRot, QuantLane::Bf16],
        default_quant_lane: QuantLane::Int8ConvRot,
        prefers_tma_int8: false,
        int8_gemm_strategy: Int8GemmStrategy::MmaSync,
        fp8_gemm_strategy: Fp8GemmStrategy::FusedDequantBf16,
        nvfp4_strategy: Nvfp4Strategy::FusedDequantBf16,
        w4a8_unpack_min_m: Some(2048),
        prefers_cudnn_sdpa: false,
        supports_auto_sol_sparse: true,
        conv8_tile_config: Some(2),
        ship_linux_x86_64: true,
        ship_linux_aarch64: true,
        ship_windows_x86_64: false,
    },
    // Sm86 (Ampere RTX 30)
    ArchSpec {
        arch: SmArch::Sm86,
        sm_code: 86,
        uses_arch_accelerated_suffix: false,
        has_int8_tc: true,
        has_fp8_tc: false,
        has_nvfp4_tc: false,
        has_wgmma: false,
        has_tcgen05: false,
        auto_lane_priority: &[QuantLane::Int8ConvRot, QuantLane::Bf16],
        default_quant_lane: QuantLane::Int8ConvRot,
        prefers_tma_int8: false,
        int8_gemm_strategy: Int8GemmStrategy::MmaSync,
        fp8_gemm_strategy: Fp8GemmStrategy::FusedDequantBf16,
        nvfp4_strategy: Nvfp4Strategy::FusedDequantBf16,
        w4a8_unpack_min_m: Some(2048),
        prefers_cudnn_sdpa: false,
        supports_auto_sol_sparse: true,
        conv8_tile_config: Some(0),
        ship_linux_x86_64: true,
        ship_linux_aarch64: true,
        ship_windows_x86_64: true,
    },
    // Sm89 (Ada RTX 40 / L40S)
    ArchSpec {
        arch: SmArch::Sm89,
        sm_code: 89,
        uses_arch_accelerated_suffix: false,
        has_int8_tc: true,
        has_fp8_tc: true,
        has_nvfp4_tc: false,
        has_wgmma: false,
        has_tcgen05: false,
        auto_lane_priority: &[QuantLane::Int8ConvRot, QuantLane::Bf16],
        default_quant_lane: QuantLane::Int8ConvRot,
        prefers_tma_int8: false,
        int8_gemm_strategy: Int8GemmStrategy::MmaSync,
        fp8_gemm_strategy: Fp8GemmStrategy::CublasLtOnly,
        nvfp4_strategy: Nvfp4Strategy::FusedDequantBf16,
        w4a8_unpack_min_m: Some(2048),
        prefers_cudnn_sdpa: true,
        supports_auto_sol_sparse: true,
        conv8_tile_config: Some(0),
        ship_linux_x86_64: true,
        ship_linux_aarch64: true,
        ship_windows_x86_64: true,
    },
    // Sm90 (Hopper H100 / H200)
    ArchSpec {
        arch: SmArch::Sm90,
        sm_code: 90,
        uses_arch_accelerated_suffix: true,
        has_int8_tc: true,
        has_fp8_tc: true,
        has_nvfp4_tc: false,
        has_wgmma: true,
        has_tcgen05: false,
        auto_lane_priority: &[QuantLane::Int8ConvRot, QuantLane::Bf16],
        default_quant_lane: QuantLane::Fp8Rowwise,
        prefers_tma_int8: true,
        int8_gemm_strategy: Int8GemmStrategy::TmaWgmma,
        fp8_gemm_strategy: Fp8GemmStrategy::WgmmaHybridCublasLt {
            cublas_min_m: 4096,
            cublas_min_n: 2048,
        },
        nvfp4_strategy: Nvfp4Strategy::FusedDequantBf16,
        w4a8_unpack_min_m: Some(32),
        prefers_cudnn_sdpa: true,
        supports_auto_sol_sparse: true,
        conv8_tile_config: None,
        ship_linux_x86_64: true,
        ship_linux_aarch64: true,
        ship_windows_x86_64: false,
    },
    // Sm100 (Datacenter Blackwell B200)
    ArchSpec {
        arch: SmArch::Sm100,
        sm_code: 100,
        uses_arch_accelerated_suffix: true,
        has_int8_tc: true,
        has_fp8_tc: true,
        has_nvfp4_tc: true,
        has_wgmma: false,
        has_tcgen05: true,
        auto_lane_priority: &[QuantLane::Int8ConvRot, QuantLane::Bf16],
        default_quant_lane: QuantLane::Fp8Rowwise,
        prefers_tma_int8: true,
        int8_gemm_strategy: Int8GemmStrategy::TmaTcgen05,
        fp8_gemm_strategy: Fp8GemmStrategy::Tcgen05,
        nvfp4_strategy: Nvfp4Strategy::Tcgen05BlockScaled,
        w4a8_unpack_min_m: Some(32),
        prefers_cudnn_sdpa: true,
        supports_auto_sol_sparse: true,
        conv8_tile_config: None,
        ship_linux_x86_64: true,
        ship_linux_aarch64: true,
        ship_windows_x86_64: false,
    },
    // Sm103 (Datacenter Blackwell B300 — lacks hardware INT8 Tensor Cores)
    ArchSpec {
        arch: SmArch::Sm103,
        sm_code: 103,
        uses_arch_accelerated_suffix: true,
        has_int8_tc: false,
        has_fp8_tc: true,
        has_nvfp4_tc: true,
        has_wgmma: false,
        has_tcgen05: true,
        auto_lane_priority: &[QuantLane::Fp8Rowwise, QuantLane::Bf16],
        default_quant_lane: QuantLane::Fp8Rowwise,
        prefers_tma_int8: false,
        int8_gemm_strategy: Int8GemmStrategy::Unsupported,
        fp8_gemm_strategy: Fp8GemmStrategy::Tcgen05,
        nvfp4_strategy: Nvfp4Strategy::Tcgen05BlockScaled,
        w4a8_unpack_min_m: None,
        prefers_cudnn_sdpa: true,
        supports_auto_sol_sparse: true,
        conv8_tile_config: None,
        ship_linux_x86_64: true,
        ship_linux_aarch64: true,
        ship_windows_x86_64: false,
    },
    // Sm120 (Consumer / Prosumer Blackwell RTX 50 / PRO 6000)
    ArchSpec {
        arch: SmArch::Sm120,
        sm_code: 120,
        uses_arch_accelerated_suffix: true,
        has_int8_tc: true,
        has_fp8_tc: true,
        has_nvfp4_tc: true,
        has_wgmma: false,
        has_tcgen05: false,
        auto_lane_priority: &[QuantLane::Int8ConvRot, QuantLane::Bf16],
        default_quant_lane: QuantLane::SvdqNvfp4,
        prefers_tma_int8: false,
        int8_gemm_strategy: Int8GemmStrategy::TmaSm120,
        fp8_gemm_strategy: Fp8GemmStrategy::MmaSyncSm120,
        nvfp4_strategy: Nvfp4Strategy::MmaSyncBlockScaled,
        w4a8_unpack_min_m: Some(2048),
        prefers_cudnn_sdpa: true,
        supports_auto_sol_sparse: true,
        conv8_tile_config: Some(0),
        ship_linux_x86_64: true,
        ship_linux_aarch64: true,
        ship_windows_x86_64: true,
    },
    // Sm121 (Blackwell DGX Spark)
    ArchSpec {
        arch: SmArch::Sm121,
        sm_code: 121,
        uses_arch_accelerated_suffix: true,
        has_int8_tc: true,
        has_fp8_tc: true,
        has_nvfp4_tc: true,
        has_wgmma: false,
        has_tcgen05: false,
        auto_lane_priority: &[QuantLane::Int8ConvRot, QuantLane::Bf16],
        default_quant_lane: QuantLane::SvdqNvfp4,
        prefers_tma_int8: false,
        int8_gemm_strategy: Int8GemmStrategy::TmaSm120,
        fp8_gemm_strategy: Fp8GemmStrategy::MmaSyncSm120,
        nvfp4_strategy: Nvfp4Strategy::MmaSyncBlockScaled,
        w4a8_unpack_min_m: Some(2048),
        prefers_cudnn_sdpa: true,
        supports_auto_sol_sparse: true,
        conv8_tile_config: Some(0),
        ship_linux_x86_64: true,
        ship_linux_aarch64: true,
        ship_windows_x86_64: false,
    },
];

// Compile-time invariants verifying `ARCH_SPECS` matches `SmArch::ALL` in canonical index order
// and obeys hardware tensor-core self-consistency rules across every SM target.
const _: () = {
    assert!(ARCH_SPECS.len() == SmArch::ALL.len());
    let mut i = 0;
    while i < ARCH_SPECS.len() {
        let spec = &ARCH_SPECS[i];
        assert!(spec.arch as usize == i);
        assert!(SmArch::ALL[i] as usize == i);
        if !spec.has_int8_tc {
            assert!(matches!(
                spec.int8_gemm_strategy,
                Int8GemmStrategy::Unsupported
            ));
            assert!(!spec.prefers_tma_int8);
            assert!(spec.w4a8_unpack_min_m.is_none());
            assert!(spec.conv8_tile_config.is_none());
        }
        if !spec.has_fp8_tc {
            assert!(matches!(
                spec.fp8_gemm_strategy,
                Fp8GemmStrategy::FusedDequantBf16
            ));
        }
        if !spec.has_nvfp4_tc {
            assert!(matches!(
                spec.nvfp4_strategy,
                Nvfp4Strategy::FusedDequantBf16
            ));
        }
        assert!(!(spec.has_wgmma && spec.has_tcgen05));
        assert!(!spec.auto_lane_priority.is_empty());
        assert!(matches!(
            spec.auto_lane_priority[spec.auto_lane_priority.len() - 1],
            QuantLane::Bf16
        ));
        let mut j = 0;
        while j < spec.auto_lane_priority.len() {
            let lane = spec.auto_lane_priority[j];
            if !spec.has_int8_tc {
                assert!(!matches!(lane, QuantLane::Int8ConvRot));
            }
            if !spec.has_fp8_tc {
                assert!(!matches!(lane, QuantLane::Fp8Rowwise | QuantLane::Fp8Tensorwise));
            }
            j += 1;
        }
        i += 1;
    }
};

impl SmArch {
    /// All supported NVIDIA SM architectures in canonical order.
    pub const ALL: &'static [Self] = &[
        Self::Sm80,
        Self::Sm86,
        Self::Sm89,
        Self::Sm90,
        Self::Sm100,
        Self::Sm103,
        Self::Sm120,
        Self::Sm121,
    ];

    /// Declarative hardware capability & dispatch specification for this SM architecture.
    #[inline]
    pub const fn spec(self) -> &'static ArchSpec {
        &ARCH_SPECS[self as usize]
    }

    /// Numeric compute capability (`major * 10 + minor`).
    #[inline]
    pub const fn sm_code(self) -> u32 {
        self.spec().sm_code
    }

    /// Canonical lowercase SM label (`"sm80"`, `"sm86"`, `"sm89"`, `"sm90"`, `"sm100"`, `"sm103"`, `"sm120"`, `"sm121"`).
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Sm80 => "sm80",
            Self::Sm86 => "sm86",
            Self::Sm89 => "sm89",
            Self::Sm90 => "sm90",
            Self::Sm100 => "sm100",
            Self::Sm103 => "sm103",
            Self::Sm120 => "sm120",
            Self::Sm121 => "sm121",
        }
    }

    /// Parse `sm80`, `sm86`, `sm89`, `sm90`, `sm100`, `sm103`, `sm120`, `sm121`.
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "sm80" | "80" | "ampere" => Ok(Self::Sm80),
            "sm86" | "86" => Ok(Self::Sm86),
            "sm89" | "89" | "ada" => Ok(Self::Sm89),
            "sm90" | "90" | "hopper" | "h100" | "h200" => Ok(Self::Sm90),
            "sm100" | "100" | "b200" => Ok(Self::Sm100),
            "sm103" | "103" | "b300" => Ok(Self::Sm103),
            "sm120" | "120" | "blackwell" | "rtx5090" => Ok(Self::Sm120),
            "sm121" | "121" => Ok(Self::Sm121),
            other => Err(Error::Config(format!(
                "unsupported SM arch {other:?}; expected sm80|sm86|sm89|sm90|sm100|sm103|sm120|sm121"
            ))),
        }
    }

    /// Map a numeric CUDA compute capability (`major * 10 + minor`) to [`SmArch`].
    pub const fn from_sm_code(code: u32) -> Option<Self> {
        let mut i = 0;
        while i < ARCH_SPECS.len() {
            if ARCH_SPECS[i].sm_code == code {
                return Some(ARCH_SPECS[i].arch);
            }
            i += 1;
        }
        None
    }

    #[inline]
    pub const fn supports_wgmma(self) -> bool {
        self.spec().has_wgmma
    }

    #[inline]
    pub const fn supports_tcgen05(self) -> bool {
        self.spec().has_tcgen05
    }

    #[inline]
    pub const fn supports_fp8(self) -> bool {
        self.spec().has_fp8_tc
    }

    #[inline]
    pub const fn supports_blackwell_fp4(self) -> bool {
        self.spec().has_nvfp4_tc
    }

    /// Whether `--attn-backend auto` should prefer runtime-loaded cuDNN 9 Flash SDPA
    /// (Ada `sm_89`, Hopper `sm_90` WGMMA, and Blackwell `sm_100`/`sm_103`/`sm_120`/`sm_121`)
    /// over Strassen's portable SM80 PTX MMA FA2 kernel (retained as the fallback on Ampere
    /// `sm_80`/`sm_86` or whenever `libcudnn.so.9` is unavailable at runtime).
    #[inline]
    pub const fn prefers_cudnn_sdpa(self) -> bool {
        self.spec().prefers_cudnn_sdpa
    }

    /// Whether `--lane auto` should enable native `int8.convrot` linear GEMMs on this GPU
    /// (`mma.sync` on `sm_80`/`sm_86`/`sm_89`/`sm_120`/`sm_121`, WGMMA TMA on `sm_90`, and
    /// `tcgen05` TMA on `sm_100`; disabled only on `sm_103` B300 which lacks INT8 Tensor Cores).
    #[inline]
    pub const fn prefers_sm80_int8_convrot(self) -> bool {
        self.spec().has_int8_tc
    }

    /// Preferred default quantization lane for `--lane auto` on this GPU architecture,
    /// reading directly from [`ArchSpec::auto_lane_priority`] (zero contradiction with `ARCH_SPECS`).
    #[inline]
    pub const fn preferred_auto_lane(self, int8_available: bool) -> QuantLane {
        let priority = self.spec().auto_lane_priority;
        let mut i = 0;
        while i < priority.len() {
            let lane = priority[i];
            match lane {
                QuantLane::Int8ConvRot if !int8_available => {}
                _ => return lane,
            }
            i += 1;
        }
        QuantLane::Bf16
    }

    /// Canonical per-SM C-ABI sidecar shared library file name for an explicit target OS
    /// (`strassen_kernels_sm{code}.dll` on Windows, `libstrassen_kernels_sm{code}.so` on Unix).
    pub fn sidecar_filename_for_os(self, is_windows: bool) -> String {
        if is_windows {
            format!("strassen_kernels_sm{}.dll", self.sm_code())
        } else {
            format!("libstrassen_kernels_sm{}.so", self.sm_code())
        }
    }

    /// Canonical per-SM C-ABI sidecar shared library file name loaded at runtime via `libloading`
    /// (`libstrassen_kernels_sm{86,89,90,120}.so` on Unix, `strassen_kernels_sm{...}.dll` on Windows).
    pub fn sidecar_filename(self) -> String {
        #[cfg(target_os = "windows")]
        {
            self.sidecar_filename_for_os(true)
        }
        #[cfg(not(target_os = "windows"))]
        {
            self.sidecar_filename_for_os(false)
        }
    }

    /// Optional pure-device elementwise `.fatbin` module file name loaded via `cuModuleLoad`.
    pub fn elementwise_fatbin_filename(self) -> String {
        format!("strassen_elementwise_sm{}.fatbin", self.sm_code())
    }
}

/// Ordered CUDA Driver dynamic library candidates for an explicit target OS.
///
/// - Windows: `["nvcuda.dll"]`
/// - Linux / Unix: `["libcuda.so.1", "libcuda.so"]`
pub const fn cuda_driver_library_candidates_for_os(is_windows: bool) -> &'static [&'static str] {
    if is_windows {
        &["nvcuda.dll"]
    } else {
        &["libcuda.so.1", "libcuda.so"]
    }
}

/// Ordered CUDA Driver dynamic library candidates for the current target OS.
pub const fn cuda_driver_library_candidates() -> &'static [&'static str] {
    #[cfg(target_os = "windows")]
    {
        cuda_driver_library_candidates_for_os(true)
    }
    #[cfg(not(target_os = "windows"))]
    {
        cuda_driver_library_candidates_for_os(false)
    }
}

/// Ordered CUDA Runtime (`cudart`) dynamic library candidates for an explicit target OS.
///
/// - Windows: `["cudart64_13.dll", "cudart64_12.dll"]`
/// - Linux / Unix: `["libcudart.so.13", "libcudart.so.12", "libcudart.so"]`
pub const fn cudart_library_candidates_for_os(is_windows: bool) -> &'static [&'static str] {
    if is_windows {
        &["cudart64_13.dll", "cudart64_12.dll"]
    } else {
        &["libcudart.so.13", "libcudart.so.12", "libcudart.so"]
    }
}

/// Ordered CUDA Runtime (`cudart`) dynamic library candidates for the current target OS.
pub const fn cudart_library_candidates() -> &'static [&'static str] {
    #[cfg(target_os = "windows")]
    {
        cudart_library_candidates_for_os(true)
    }
    #[cfg(not(target_os = "windows"))]
    {
        cudart_library_candidates_for_os(false)
    }
}

/// Ordered cuBLAS dynamic library candidates for an explicit target OS.
///
/// - Windows: `["cublas64_13.dll", "cublas64_12.dll"]`
/// - Linux / Unix: `["libcublas.so.13", "libcublas.so.12", "libcublas.so"]`
pub const fn cublas_library_candidates_for_os(is_windows: bool) -> &'static [&'static str] {
    if is_windows {
        &["cublas64_13.dll", "cublas64_12.dll"]
    } else {
        &["libcublas.so.13", "libcublas.so.12", "libcublas.so"]
    }
}

/// Ordered cuBLAS dynamic library candidates for the current target OS.
pub const fn cublas_library_candidates() -> &'static [&'static str] {
    #[cfg(target_os = "windows")]
    {
        cublas_library_candidates_for_os(true)
    }
    #[cfg(not(target_os = "windows"))]
    {
        cublas_library_candidates_for_os(false)
    }
}

/// Ordered cuBLASLt dynamic library candidates for an explicit target OS.
///
/// - Windows: `["cublasLt64_13.dll", "cublasLt64_12.dll"]`
/// - Linux / Unix: `["libcublasLt.so.13", "libcublasLt.so.12", "libcublasLt.so"]`
pub const fn cublaslt_library_candidates_for_os(is_windows: bool) -> &'static [&'static str] {
    if is_windows {
        &["cublasLt64_13.dll", "cublasLt64_12.dll"]
    } else {
        &["libcublasLt.so.13", "libcublasLt.so.12", "libcublasLt.so"]
    }
}

/// Ordered cuBLASLt dynamic library candidates for the current target OS.
pub const fn cublaslt_library_candidates() -> &'static [&'static str] {
    #[cfg(target_os = "windows")]
    {
        cublaslt_library_candidates_for_os(true)
    }
    #[cfg(not(target_os = "windows"))]
    {
        cublaslt_library_candidates_for_os(false)
    }
}

/// Ordered cuDNN 9 dynamic library candidates for an explicit target OS.
///
/// - Windows: `["cudnn64_9.dll", "cudnn_graph64_9.dll", "cudnn_ops64_9.dll", "cudnn_cnn64_9.dll"]`
/// - Linux / Unix: `["libcudnn.so.9", "libcudnn.so", "libcudnn_graph.so.9", "libcudnn_cnn.so.9", "libcudnn_ops.so.9"]`
pub const fn cudnn_library_candidates_for_os(is_windows: bool) -> &'static [&'static str] {
    if is_windows {
        &[
            "cudnn64_9.dll",
            "cudnn_graph64_9.dll",
            "cudnn_ops64_9.dll",
            "cudnn_cnn64_9.dll",
        ]
    } else {
        &[
            "libcudnn.so.9",
            "libcudnn.so",
            "libcudnn_graph.so.9",
            "libcudnn_cnn.so.9",
            "libcudnn_ops.so.9",
        ]
    }
}

/// Ordered cuDNN 9 dynamic library candidates for the current target OS.
pub const fn cudnn_library_candidates() -> &'static [&'static str] {
    #[cfg(target_os = "windows")]
    {
        cudnn_library_candidates_for_os(true)
    }
    #[cfg(not(target_os = "windows"))]
    {
        cudnn_library_candidates_for_os(false)
    }
}

/// Ordered NVIDIA NVRTC runtime library candidates bundled beside cuDNN 9 for `is_windows`.
pub const fn nvrtc_library_candidates_for_os(is_windows: bool) -> &'static [&'static str] {
    if is_windows {
        &["nvrtc64_130_0.dll", "nvrtc-builtins64_132.dll"]
    } else {
        &["libnvrtc.so.13", "libnvrtc-builtins.so.13.2", "libnvrtc.so"]
    }
}

/// Ordered NVIDIA NVRTC runtime library candidates for the current target OS.
pub const fn nvrtc_library_candidates() -> &'static [&'static str] {
    nvrtc_library_candidates_for_os(cfg!(target_os = "windows"))
}

/// Ordered Windows search directories for CUDA / cuBLASLt / cuDNN runtime DLLs using explicit
/// inputs (testable across OSes without mutating process environment variables):
///
/// 1. Executable directory (`<exe_dir>`)
/// 2. Adjacent library directory (`<exe_dir>/../lib/cozy/strassen`)
/// 3. CUDA Toolkit `bin` directory (`<cuda_path>/bin`, CUDA 12.x & legacy layout)
/// 4. CUDA Toolkit `bin/x64` directory (`<cuda_path>/bin/x64`, CUDA 13.x layout)
pub fn windows_cuda_dll_search_dirs(
    exe_dir: Option<&Path>,
    cuda_path: Option<&Path>,
) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    let mut push_unique = |dir: PathBuf| {
        if !dir.as_os_str().is_empty() && !dirs.contains(&dir) {
            dirs.push(dir);
        }
    };
    if let Some(dir) = exe_dir
        && !dir.as_os_str().is_empty()
    {
        push_unique(dir.to_path_buf());
        let prefix = match dir.parent() {
            Some(parent) if !parent.as_os_str().is_empty() => parent.to_path_buf(),
            _ => dir.join(".."),
        };
        push_unique(prefix.join("lib").join("cozy").join("strassen"));
    }
    if let Some(cuda) = cuda_path
        && !cuda.as_os_str().is_empty()
    {
        push_unique(cuda.join("bin"));
        push_unique(cuda.join("bin").join("x64"));
    }
    dirs
}

/// Ordered candidate DLL paths for Windows dynamic loading, probing each explicit directory from
/// [`windows_cuda_dll_search_dirs`] before falling back to bare DLL filenames for standard OS
/// loader search (`PATH` / System32).
pub fn windows_dll_candidates_with(
    dll_names: &[&str],
    exe_dir: Option<&Path>,
    cuda_path: Option<&Path>,
) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut push_unique = |path: PathBuf| {
        if !path.as_os_str().is_empty() && !out.contains(&path) {
            out.push(path);
        }
    };
    for dir in windows_cuda_dll_search_dirs(exe_dir, cuda_path) {
        for &dll in dll_names {
            push_unique(dir.join(dll));
        }
    }
    for &dll in dll_names {
        push_unique(PathBuf::from(dll));
    }
    out
}

/// Ordered Windows cuBLASLt DLL candidate paths for the current host process (`<current_exe_dir>`,
/// `<current_exe_dir>/../lib/cozy/strassen`, `%CUDA_PATH%\bin`, `%CUDA_PATH%\bin\x64`, and bare
/// fallback names).
pub fn windows_cublaslt_library_candidates() -> Vec<PathBuf> {
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf));
    let cuda_path = std::env::var_os("CUDA_PATH")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    windows_dll_candidates_with(
        cublaslt_library_candidates_for_os(true),
        exe_dir.as_deref(),
        cuda_path.as_deref(),
    )
}

static CUDA_RUNTIME: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();

/// This process takes NVIDIA's libraries from `dir`, Cozy's own package of them, before any the computer has.
pub fn use_cuda_runtime(dir: PathBuf) {
    let _ = CUDA_RUNTIME.set(dir);
}

/// Ordered search directories for bundled NVIDIA runtime libraries (`cudart`, `cuBLAS`,
/// `cuBLASLt`, `cuDNN 9`), checking Cozy's sidecar directories FIRST so driver-only hosts
/// without a system CUDA Toolkit load bundled libraries cleanly:
///
/// 0. The folder of Cozy's package ([`use_cuda_runtime`])
/// 1. Explicit `sidecar_dir` (directory beside the loaded per-SM sidecar, if known)
/// 2. Versioned user sidecar dir (`<home>/.cozy/sidecars/v<CARGO_PKG_VERSION>`)
/// 3. User Cozy lib dir (`<home>/.cozy/lib`)
/// 4. User runtime cache (`<home>/.cozy/runtime/strassen`)
/// 5. Executable dir (`<exe_dir>`), `<exe_dir>/../lib/cozy/strassen`, `<exe_dir>/../lib`
/// 6. System Cozy dir (`/usr/local/lib/cozy/strassen` on Unix) or `%CUDA_PATH%\bin[\x64]` (Windows)
pub fn cuda_runtime_lib_search_dirs(sidecar_dir: Option<&Path>) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    let mut push_unique = |dir: PathBuf| {
        if !dir.as_os_str().is_empty() && !dirs.contains(&dir) {
            dirs.push(dir);
        }
    };
    if let Some(dir) = CUDA_RUNTIME.get() {
        push_unique(dir.clone());
    }
    if let Some(dir) = sidecar_dir {
        push_unique(dir.to_path_buf());
    }
    if let Some(home) = std::env::home_dir() {
        push_unique(
            home.join(".cozy")
                .join("sidecars")
                .join(format!("v{}", env!("CARGO_PKG_VERSION"))),
        );
        push_unique(home.join(".cozy").join("lib"));
        push_unique(home.join(".cozy").join("runtime").join("strassen"));
    }
    if let Some(exe_dir) = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf))
    {
        push_unique(exe_dir.clone());
        let prefix = match exe_dir.parent() {
            Some(parent) if !parent.as_os_str().is_empty() => parent.to_path_buf(),
            _ => exe_dir.join(".."),
        };
        push_unique(prefix.join("lib").join("cozy").join("strassen"));
        push_unique(prefix.join("lib"));
    }
    #[cfg(not(target_os = "windows"))]
    {
        push_unique(PathBuf::from("/usr/local/lib").join("cozy").join("strassen"));
    }
    #[cfg(target_os = "windows")]
    if let Some(cuda) = std::env::var_os("CUDA_PATH")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
    {
        push_unique(cuda.join("bin").join("x64"));
        push_unique(cuda.join("bin"));
    }
    dirs
}

/// Ordered dynamic library candidate paths for `lib_names` across Linux and Windows,
/// probing [`cuda_runtime_lib_search_dirs`] first, then bare library names (OS loader search),
/// and finally `/usr/local/cuda/lib64` on Unix.
pub fn cuda_runtime_library_candidates(
    lib_names: &[&str],
    sidecar_dir: Option<&Path>,
) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut push_unique = |path: PathBuf| {
        if !path.as_os_str().is_empty() && !out.contains(&path) {
            out.push(path);
        }
    };
    for dir in cuda_runtime_lib_search_dirs(sidecar_dir) {
        for &name in lib_names {
            push_unique(dir.join(name));
        }
    }
    for &name in lib_names {
        push_unique(PathBuf::from(name));
    }
    #[cfg(not(target_os = "windows"))]
    {
        let cuda_lib64 = Path::new("/usr/local/cuda/lib64");
        for &name in lib_names {
            push_unique(cuda_lib64.join(name));
        }
    }
    out
}

/// Build the ordered list of Strassen kernel sidecar search paths for `arch` using explicit
/// inputs (for deterministic cross-OS testing without mutating process environment variables):
///
/// 1. `STRASSEN_SIDECAR_PATH` (`env_override`, file path or directory containing the sidecar)
/// 2. Executable directory (`<exe_dir>/<sidecar_filename>`)
/// 3. Adjacent library directory (`<exe_dir>/../lib/cozy/strassen/<sidecar_filename>`)
/// 4. System library directory on Unix (`/usr/local/lib/cozy/strassen/<sidecar_filename>`)
/// 5. Versioned Cozy user sidecar directory (`<home>/.cozy/sidecars/v<CARGO_PKG_VERSION>/<sidecar_filename>`)
/// 6. User runtime cache (`<home>/.cozy/runtime/strassen/<sidecar_filename>`)
///
/// Never appends CWD-relative paths (`ST-10`).
pub fn sidecar_search_candidates_with(
    arch: SmArch,
    is_windows: bool,
    env_override: Option<&Path>,
    exe_dir: Option<&Path>,
    home_dir: Option<&Path>,
) -> Vec<PathBuf> {
    let filename = arch.sidecar_filename_for_os(is_windows);
    let mut out = Vec::new();
    let mut push_unique = |path: PathBuf| {
        if !path.as_os_str().is_empty() && !out.contains(&path) {
            out.push(path);
        }
    };

    if let Some(override_path) = env_override
        && !override_path.as_os_str().is_empty()
    {
        if override_path.is_dir() {
            push_unique(override_path.join(&filename));
        } else {
            push_unique(override_path.to_path_buf());
        }
    }

    if let Some(dir) = exe_dir {
        push_unique(dir.join(&filename));
        let prefix = match dir.parent() {
            Some(parent) if !parent.as_os_str().is_empty() => parent.to_path_buf(),
            _ => dir.join(".."),
        };
        push_unique(
            prefix
                .join("lib")
                .join("cozy")
                .join("strassen")
                .join(&filename),
        );
    }

    if !is_windows {
        push_unique(
            PathBuf::from("/usr/local/lib")
                .join("cozy")
                .join("strassen")
                .join(&filename),
        );
    }

    if let Some(home) = home_dir {
        push_unique(
            home.join(".cozy")
                .join("sidecars")
                .join(format!("v{}", env!("CARGO_PKG_VERSION")))
                .join(&filename),
        );
        push_unique(
            home.join(".cozy")
                .join("runtime")
                .join("strassen")
                .join(&filename),
        );
    }

    out
}

/// Ordered candidate filesystem paths for locating `arch`'s Strassen kernel sidecar on the
/// current host (exe directory, `<exe_dir>/../lib/cozy/strassen/`, `/usr/local/lib/cozy/strassen/`
/// on Unix, `~/.cozy/sidecars/v<version>/`, and `~/.cozy/runtime/strassen/`). Never reads
/// `STRASSEN_SIDECAR_PATH` from env (`cl-1379`) and never falls back to CWD-relative paths
/// (`ST-10`); callers pass explicit paths via `--sidecar` argv.
pub fn sidecar_search_candidates(arch: SmArch) -> Vec<PathBuf> {
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf));
    let home_dir = std::env::home_dir();
    #[cfg(target_os = "windows")]
    let is_windows = true;
    #[cfg(not(target_os = "windows"))]
    let is_windows = false;

    sidecar_search_candidates_with(
        arch,
        is_windows,
        None,
        exe_dir.as_deref(),
        home_dir.as_deref(),
    )
}

/// Return the first existing Strassen kernel sidecar file on disk for `arch` that satisfies
/// the active compiled-in `KERNEL_PINS` SHA-256 contract (`cl-1446`).
///
/// In strict builds (when no explicit `--allow-unpinned-kernels` dev override is active),
/// candidates whose SHA-256 digest does not match [`crate::pins::expected_sha256_for_arch`] are
/// skipped and never silently returned; if no valid pin exists for `arch`, returns `None`.
pub fn discover_sidecar_path(arch: SmArch) -> Option<PathBuf> {
    discover_sidecar_path_from_candidates(
        sidecar_search_candidates(arch),
        arch,
        crate::pins::strict_kernel_pins_enabled(),
        crate::pins::allow_unpinned_kernels_active(),
        crate::pins::expected_sha256_for_arch,
    )
}

fn discover_sidecar_path_from_candidates(
    candidates: impl IntoIterator<Item = PathBuf>,
    arch: SmArch,
    strict_pins: bool,
    allow_unpinned: bool,
    expected_sha_lookup: impl Fn(SmArch) -> Option<&'static str>,
) -> Option<PathBuf> {
    let required_sha = if allow_unpinned {
        None
    } else {
        match expected_sha_lookup(arch) {
            Some(sha) => Some(sha),
            None if strict_pins => return None,
            None => None,
        }
    };
    candidates.into_iter().find(|p| {
        if !p.is_file() {
            return false;
        }
        let Some(expected_sha) = required_sha else {
            return true;
        };
        match crate::pins::sha256_file(p) {
            Ok(actual_sha) if actual_sha.eq_ignore_ascii_case(expected_sha) => true,
            Ok(actual_sha) => {
                tracing::warn!(
                    path = %p.display(),
                    sm = arch.as_str(),
                    expected = expected_sha,
                    actual = %actual_sha,
                    "skipping unverified kernel sidecar candidate with mismatched SHA-256 digest"
                );
                false
            }
            Err(err) => {
                tracing::warn!(
                    path = %p.display(),
                    sm = arch.as_str(),
                    "skipping unreadable kernel sidecar candidate: {err}"
                );
                false
            }
        }
    })
}

/// Functional category of a native CUDA kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KernelCategory {
    LinearGemm,
    Attention,
    NormRope,
    ConvVae,
}

/// Metadata for one precompiled native kernel family in `crates/strassen-kernels/csrc/`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct KernelDescriptor {
    pub id: &'static str,
    pub category: KernelCategory,
    /// Source files under `crates/strassen-kernels/csrc/` (or runtime NVIDIA shared lib).
    pub csrc_files: &'static [&'static str],
    /// Exported C-ABI entrypoint symbol(s) called by `strassen`.
    pub entrypoints: &'static [&'static str],
    /// Supported SM compute capabilities.
    pub supported_arches: &'static [SmArch],
    /// Quantization lanes served by this kernel.
    pub lanes: &'static [QuantLane],
    /// Estimated multi-SM sidecar catalog contribution in MiB across all compiled SM targets.
    pub estimated_fatbin_mib: u32,
    /// Estimated single-SM C-ABI sidecar `.so` contribution in MiB for one user GPU.
    pub estimated_per_sm_mib: u32,
    pub notes: &'static str,
}

impl KernelDescriptor {
    pub fn supports_arch(&self, arch: SmArch) -> bool {
        self.supported_arches.contains(&arch)
    }

    pub fn supports_lane(&self, lane: QuantLane) -> bool {
        self.lanes.contains(&lane)
    }
}

const ALL_ARCHES: &[SmArch] = SmArch::ALL;

const INT8_CAPABLE_ARCHES: &[SmArch] = &[
    SmArch::Sm80,
    SmArch::Sm86,
    SmArch::Sm89,
    SmArch::Sm90,
    SmArch::Sm100,
    SmArch::Sm120,
    SmArch::Sm121,
];

const MMA_SYNC_INT8_ARCHES: &[SmArch] = &[
    SmArch::Sm80,
    SmArch::Sm86,
    SmArch::Sm89,
    SmArch::Sm120,
    SmArch::Sm121,
];

const TMA_ARCHES: &[SmArch] = &[
    SmArch::Sm90,
    SmArch::Sm100,
    SmArch::Sm103,
    SmArch::Sm120,
    SmArch::Sm121,
];

const BLACKWELL_FP4_ARCHES: &[SmArch] = &[SmArch::Sm120, SmArch::Sm121];
const HOPPER_ARCHES: &[SmArch] = &[SmArch::Sm90];

/// Complete inventory of high-efficiency native CUDA kernels reused from
/// `crates/strassen-kernels/csrc/` (zero Python/PyTorch/Triton dependencies).
pub const NATIVE_KERNEL_INVENTORY: &[KernelDescriptor] = &[
    KernelDescriptor {
        id: "gemm_int8_mma",
        category: KernelCategory::LinearGemm,
        csrc_files: &[
            "csrc/custom/quantize_activations.cu",
            "csrc/adapted/gemm_int8_mma.cu",
            "csrc/adapted/gemm_int8.h",
        ],
        entrypoints: &[
            "quantize_int8_hadamard",
            "gemm_int8_mma",
            "gemv_int8_hadamard",
        ],
        supported_arches: MMA_SYNC_INT8_ARCHES,
        lanes: &[QuantLane::Int8ConvRot],
        estimated_fatbin_mib: 34,
        estimated_per_sm_mib: 9,
        notes: "W8A8 ConvRot-256 Hadamard linear with fused AdaLN/LayerNorm/RMSNorm/SwiGLU/SiTU prologue",
    },
    KernelDescriptor {
        id: "gemm_int8_tma",
        category: KernelCategory::LinearGemm,
        csrc_files: &[
            "csrc/custom/quantize_activations.cu",
            "csrc/adapted/gemm_int8_tma.cu",
            "csrc/adapted/gemm_tma.cuh",
            "csrc/adapted/gemm_int8.h",
        ],
        entrypoints: &[
            "quantize_int8_hadamard",
            "gemm_int8_tma",
        ],
        supported_arches: &[SmArch::Sm90, SmArch::Sm100],
        lanes: &[QuantLane::Int8ConvRot],
        estimated_fatbin_mib: 38,
        estimated_per_sm_mib: 12,
        notes: "Hopper WGMMA & B200 tcgen05 TMA int8.convrot GEMM, launch overlap on Hopper only (not Sm103)",
    },
    KernelDescriptor {
        id: "gemm_fp8_tma",
        category: KernelCategory::LinearGemm,
        csrc_files: &[
            "csrc/custom/quantize_activations.cu",
            "csrc/adapted/gemm_fp8_tma.cu",
            "csrc/adapted/gemm_int8.h",
        ],
        entrypoints: &["quantize_fp8_rowwise", "gemm_fp8_tma"],
        supported_arches: TMA_ARCHES,
        lanes: &[QuantLane::Fp8Rowwise, QuantLane::Fp8Tensorwise],
        estimated_fatbin_mib: 28,
        estimated_per_sm_mib: 8,
        notes: "Rowwise E4M3 FP8 GEMM with fused norm/activation prologue (Hopper/Blackwell/RTX 50)",
    },
    KernelDescriptor {
        id: "svdquant_gemm",
        category: KernelCategory::LinearGemm,
        csrc_files: &["csrc/custom/svdquant.cu", "csrc/custom/svdquant.h"],
        entrypoints: &["svdquant_quantize", "svdquant_gemm"],
        supported_arches: BLACKWELL_FP4_ARCHES,
        lanes: &[QuantLane::Nvfp4, QuantLane::SvdqNvfp4],
        estimated_fatbin_mib: 18,
        estimated_per_sm_mib: 9,
        notes: "Blackwell SM120/SM121 block-scaled FP4 MMA + low-rank R=32/64/128 SVDQ residual fusion",
    },
    KernelDescriptor {
        id: "gemm_w4a8_mma",
        category: KernelCategory::LinearGemm,
        csrc_files: &["csrc/custom/gemm_w4a8_mma.cu", "csrc/adapted/gemm_int8.h"],
        entrypoints: &["quantize_int8_hadamard", "gemm_w4a8_mma", "w4a8_unpack"],
        supported_arches: INT8_CAPABLE_ARCHES,
        lanes: &[QuantLane::W4A8ConvRot, QuantLane::Nvfp4],
        estimated_fatbin_mib: 14,
        estimated_per_sm_mib: 4,
        notes: "Group-16 W4A8 ConvRot-256 mma.sync GEMM on INT8-capable SM80–SM121 GPUs (excluding Sm103)",
    },
    KernelDescriptor {
        id: "gemm_cublaslt_dense",
        category: KernelCategory::LinearGemm,
        csrc_files: &["libcublasLt (runtime dynamic load)"],
        entrypoints: &["cublasLtMatmul"],
        supported_arches: ALL_ARCHES,
        lanes: &[
            QuantLane::Bf16,
            QuantLane::Fp16,
            QuantLane::Fp8Rowwise,
            QuantLane::Fp8Tensorwise,
        ],
        estimated_fatbin_mib: 0,
        estimated_per_sm_mib: 0,
        notes: "Dense BF16/FP16/FP8 (rowwise & tensorwise) cuBLASLt GEMM for unquantized heads, BF16 lane, and SM89 FP8",
    },
    KernelDescriptor {
        id: "attention_int8_fp8_wgmma",
        category: KernelCategory::Attention,
        csrc_files: &["csrc/custom/attention_int8_fp8_wgmma.cu"],
        entrypoints: &["attention_forward"],
        supported_arches: HOPPER_ARCHES,
        lanes: &[
            QuantLane::Bf16,
            QuantLane::Fp16,
            QuantLane::Fp8Rowwise,
            QuantLane::Int8ConvRot,
        ],
        estimated_fatbin_mib: 20,
        estimated_per_sm_mib: 12,
        notes: "Hopper WGMMA INT8 QK^T + FP8 PV attention (head_dim 128)",
    },
    KernelDescriptor {
        id: "attention_cudnn",
        category: KernelCategory::Attention,
        csrc_files: &["csrc/shims/cudnn_fe.cpp", "csrc/custom/flash_attention.cu"],
        entrypoints: &["cudnn_sdpa_bf16", "flash_attention_d128", "flash_attention_d128_causal"],
        supported_arches: ALL_ARCHES,
        lanes: &[
            QuantLane::Bf16,
            QuantLane::Fp16,
            QuantLane::Fp8Rowwise,
            QuantLane::Fp8Tensorwise,
            QuantLane::Int8ConvRot,
            QuantLane::Nvfp4,
            QuantLane::SvdqNvfp4,
            QuantLane::W4A8ConvRot,
        ],
        estimated_fatbin_mib: 12,
        estimated_per_sm_mib: 4,
        notes: "Lossless BF16/FP16 cuDNN 9 SDPA and FlashAttention fallback across all SMs",
    },
    KernelDescriptor {
        id: "attention_int8_mma",
        category: KernelCategory::Attention,
        csrc_files: &[
            "csrc/custom/attention_int8_mma.cu",
            "csrc/custom/attention_quantize.cu",
            "csrc/custom/block_sparse_select.cu",
            "csrc/custom/block_sparse_merge.cu",
        ],
        entrypoints: &[
            "attention_forward",
            "attention_int8_mma",
            "block_sparse_attention_int8_mma",
        ],
        supported_arches: MMA_SYNC_INT8_ARCHES,
        lanes: &[
            QuantLane::Bf16,
            QuantLane::Fp16,
            QuantLane::Fp8Rowwise,
            QuantLane::Int8ConvRot,
            QuantLane::Nvfp4,
            QuantLane::SvdqNvfp4,
            QuantLane::W4A8ConvRot,
        ],
        estimated_fatbin_mib: 16,
        estimated_per_sm_mib: 6,
        notes: "INT8 QK^T + INT8 PV dense & 64x64 block-sparse mma.sync attention on SM80/86/89/120/121 (head_dim 128)",
    },
    KernelDescriptor {
        id: "attention_fp8_tcgen05",
        category: KernelCategory::Attention,
        csrc_files: &["csrc/custom/attention_fp8_tcgen05.cu"],
        entrypoints: &["attention_forward"],
        supported_arches: &[SmArch::Sm100, SmArch::Sm103],
        lanes: &[
            QuantLane::Bf16,
            QuantLane::Fp16,
            QuantLane::Fp8Rowwise,
            QuantLane::Fp8Tensorwise,
            QuantLane::Int8ConvRot,
            QuantLane::Nvfp4,
            QuantLane::SvdqNvfp4,
        ],
        estimated_fatbin_mib: 14,
        estimated_per_sm_mib: 8,
        notes: "Datacenter Blackwell sm_100a/sm_103a tcgen05 Hadamard-FP8 dense & block-sparse attention (head_dim 128)",
    },
    KernelDescriptor {
        id: "conv3d_int8_mma",
        category: KernelCategory::ConvVae,
        csrc_files: &[
            "csrc/custom/conv3d_int8_mma.cu",
            "csrc/custom/conv3d_int8_mma.cuh",
        ],
        entrypoints: &[
            "conv3d_int8_mma",
            "group_norm_silu_quantize_int8",
        ],
        supported_arches: MMA_SYNC_INT8_ARCHES,
        lanes: &[QuantLane::Bf16, QuantLane::Fp16, QuantLane::Int8ConvRot],
        estimated_fatbin_mib: 10,
        estimated_per_sm_mib: 5,
        notes: "2D/3D VAE GroupNorm+SiLU+Pad, Conv2d/3d, and INT8 ConvRot-256 VAE convolutions (SM80/86/89/120/121)",
    },
];

/// Registry of native CUDA kernels with architecture/lane selection and footprint accounting.
#[derive(Debug, Clone)]
pub struct KernelRegistry {
    descriptors: &'static [KernelDescriptor],
}

impl KernelRegistry {
    /// Default registry backed by the `crates/strassen-kernels/csrc/` inventory.
    pub fn native_inventory() -> Self {
        Self {
            descriptors: NATIVE_KERNEL_INVENTORY,
        }
    }

    pub fn descriptors(&self) -> &'static [KernelDescriptor] {
        self.descriptors
    }

    /// Total estimated multi-SM precompiled sidecar catalog size in MiB (target: 150–250 MiB).
    pub fn total_estimated_fatbin_mib(&self) -> u64 {
        self.descriptors
            .iter()
            .map(|d| u64::from(d.estimated_fatbin_mib))
            .sum()
    }

    /// Estimated single-GPU per-SM C-ABI sidecar `.so` size in MiB loaded via `libloading`
    /// (target: ~40–60 MiB per user GPU, never baked via `include_bytes!`).
    pub fn estimated_sidecar_mib(&self, arch: SmArch) -> u64 {
        self.descriptors
            .iter()
            .filter(|d| d.supports_arch(arch))
            .map(|d| u64::from(d.estimated_per_sm_mib))
            .sum()
    }

    /// Select the fastest supported linear GEMM kernel for `(arch, lane)`.
    ///
    /// Matches runtime `Linear` dispatch:
    /// - `Sm103` (B300, no hardware INT8 Tensor Cores): falls back from `Int8ConvRot` to dense
    ///   `gemm.cublaslt_dense`.
    /// - `Sm90` / `Sm100`: `Int8ConvRot` selects TMA WGMMA / `tcgen05` (`gemm.int8_convrot_tma`).
    /// - `Sm80`/`Sm86`/`Sm89`/`Sm120`/`Sm121`: `Int8ConvRot` selects `gemm.int8_convrot_mma_sync`.
    pub fn select_linear(&self, arch: SmArch, lane: QuantLane) -> Result<&'static KernelDescriptor> {
        let spec = arch.spec();
        if !spec.has_int8_tc
            && lane == QuantLane::Int8ConvRot
            && let Some(desc) = self
                .descriptors
                .iter()
                .find(|d| d.id == "gemm_cublaslt_dense" && d.supports_arch(arch))
        {
            return Ok(desc);
        }
        let preferred_ids: &[&str] = match lane {
            QuantLane::Int8ConvRot => {
                if spec.prefers_tma_int8 {
                    &["gemm_int8_tma", "gemm_int8_mma"]
                } else {
                    &["gemm_int8_mma", "gemm_int8_tma"]
                }
            }
            QuantLane::Fp8Rowwise | QuantLane::Fp8Tensorwise => {
                &["gemm_fp8_tma", "gemm_cublaslt_dense"]
            }
            QuantLane::Nvfp4 | QuantLane::SvdqNvfp4 => {
                if spec.has_nvfp4_tc {
                    &["svdquant_gemm", "gemm_w4a8_mma"]
                } else {
                    &["gemm_w4a8_mma"]
                }
            }
            QuantLane::W4A8ConvRot => &["gemm_w4a8_mma"],
            QuantLane::Bf16 | QuantLane::Fp16 => &["gemm_cublaslt_dense"],
        };
        for id in preferred_ids {
            if let Some(desc) = self
                .descriptors
                .iter()
                .find(|d| d.id == *id && d.supports_arch(arch) && d.supports_lane(lane))
            {
                return Ok(desc);
            }
        }
        Err(Error::Kernel(format!(
            "no linear kernel for arch {arch:?} and lane {lane:?}"
        )))
    }

    /// Select the fastest supported attention kernel for `(arch, lane)`.
    pub fn select_attention(
        &self,
        arch: SmArch,
        lane: QuantLane,
    ) -> Result<&'static KernelDescriptor> {
        let spec = arch.spec();
        let preferred_ids: &[&str] = if spec.has_tcgen05 || spec.has_nvfp4_tc {
            // Blackwell (B200/B300/RTX 50/Spark): cuDNN 9 SDPA by default.
            &["attention_cudnn", "attention_fp8_tcgen05", "attention_int8_mma"]
        } else if spec.has_wgmma {
            &["attention_int8_fp8_wgmma", "attention_cudnn"]
        } else if matches!(
            lane,
            QuantLane::Bf16 | QuantLane::Fp16 | QuantLane::Fp8Tensorwise
        ) {
            // Lossless BF16/FP16 FlashAttention-2 / cuDNN SDPA on Ampere/Ada (SM80/SM86/SM89).
            &["attention_cudnn"]
        } else {
            &["attention_int8_mma", "attention_cudnn"]
        };
        for id in preferred_ids {
            if let Some(desc) = self
                .descriptors
                .iter()
                .find(|d| d.id == *id && d.supports_arch(arch) && d.supports_lane(lane))
            {
                return Ok(desc);
            }
        }
        Err(Error::Kernel(format!(
            "no attention kernel for arch {arch:?} and lane {lane:?}"
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bundle_and_per_sm_sidecar_footprints_stay_within_target_envelope() {
        let reg = KernelRegistry::native_inventory();
        let total_mib = reg.total_estimated_fatbin_mib();
        assert!(
            (TARGET_BUNDLE_FOOTPRINT_MIN_MIB..=TARGET_BUNDLE_FOOTPRINT_MAX_MIB)
                .contains(&total_mib),
            "expected multi-SM fatbin catalog in {TARGET_BUNDLE_FOOTPRINT_MIN_MIB}..={TARGET_BUNDLE_FOOTPRINT_MAX_MIB} MiB, got {total_mib} MiB"
        );
        for arch in [SmArch::Sm86, SmArch::Sm89, SmArch::Sm90, SmArch::Sm120] {
            let sidecar_mib = reg.estimated_sidecar_mib(arch);
            assert!(
                sidecar_mib <= TARGET_PER_SM_SIDECAR_MAX_MIB,
                "per-SM sidecar {} ({sidecar_mib} MiB) exceeds {TARGET_PER_SM_SIDECAR_MAX_MIB} MiB cap",
                arch.sidecar_filename()
            );
            assert!(
                sidecar_mib >= 25,
                "per-SM sidecar {} unexpectedly small ({sidecar_mib} MiB)",
                arch.sidecar_filename()
            );
        }
        let expected_sm120 = if cfg!(target_os = "windows") {
            "strassen_kernels_sm120.dll"
        } else {
            "libstrassen_kernels_sm120.so"
        };
        let expected_sm89 = if cfg!(target_os = "windows") {
            "strassen_kernels_sm89.dll"
        } else {
            "libstrassen_kernels_sm89.so"
        };
        assert_eq!(SmArch::Sm120.sidecar_filename(), expected_sm120);
        assert_eq!(SmArch::Sm89.sidecar_filename(), expected_sm89);
        assert_eq!(
            SmArch::Sm89.elementwise_fatbin_filename(),
            "strassen_elementwise_sm89.fatbin"
        );
    }

    #[test]
    fn arch_specific_dispatch_picks_top_tier_kernels() {
        let reg = KernelRegistry::native_inventory();
        assert_eq!(
            reg.select_linear(SmArch::Sm120, QuantLane::Nvfp4)
                .unwrap()
                .id,
            "svdquant_gemm"
        );
        assert_eq!(
            reg.select_attention(SmArch::Sm120, QuantLane::Nvfp4)
                .unwrap()
                .id,
            "attention_cudnn"
        );
        assert_eq!(
            reg.select_linear(SmArch::Sm90, QuantLane::Int8ConvRot)
                .unwrap()
                .id,
            "gemm_int8_tma"
        );
        assert_eq!(
            reg.select_attention(SmArch::Sm90, QuantLane::Bf16)
                .unwrap()
                .id,
            "attention_int8_fp8_wgmma"
        );
        assert_eq!(
            reg.select_linear(SmArch::Sm89, QuantLane::Int8ConvRot)
                .unwrap()
                .id,
            "gemm_int8_mma"
        );
        assert_eq!(
            reg.select_attention(SmArch::Sm86, QuantLane::Int8ConvRot)
                .unwrap()
                .id,
            "attention_int8_mma"
        );
    }

    #[test]
    fn sm89_rtx4090_selects_cublaslt_fp8_tensorwise_and_lossless_bf16_attention() {
        let reg = KernelRegistry::native_inventory();
        assert_eq!(
            reg.select_linear(SmArch::Sm89, QuantLane::Fp8Tensorwise)
                .unwrap()
                .id,
            "gemm_cublaslt_dense"
        );
        assert_eq!(
            reg.select_attention(SmArch::Sm89, QuantLane::Bf16)
                .unwrap()
                .id,
            "attention_cudnn"
        );
        assert_eq!(
            reg.select_attention(SmArch::Sm89, QuantLane::Fp16)
                .unwrap()
                .id,
            "attention_cudnn"
        );
    }

    #[test]
    fn multi_tier_sm_arches_parse_and_resolve_cleanly() {
        let reg = KernelRegistry::native_inventory();
        for (raw, expected) in [
            ("sm86", SmArch::Sm86),
            ("sm89", SmArch::Sm89),
            ("sm90", SmArch::Sm90),
            ("sm100", SmArch::Sm100),
            ("b200", SmArch::Sm100),
            ("sm103", SmArch::Sm103),
            ("b300", SmArch::Sm103),
            ("sm120", SmArch::Sm120),
        ] {
            let parsed = SmArch::parse(raw).unwrap();
            assert_eq!(parsed, expected);
            assert!(reg.select_linear(parsed, QuantLane::Bf16).is_ok());
            assert!(reg.select_linear(parsed, QuantLane::Int8ConvRot).is_ok());
            assert!(reg.select_attention(parsed, QuantLane::Bf16).is_ok());
        }
        assert!(SmArch::Sm100.supports_tcgen05());
        assert!(SmArch::Sm103.supports_tcgen05());
    }

    #[test]
    fn sm100_b200_vs_sm120_rtx5090_lane_and_attention_preferences() {
        let reg = KernelRegistry::native_inventory();

        // B200 (Sm100) has native tcgen05 TMA INT8 (`gemm.int8_convrot_tma`, `has_int8_tc=true`),
        // while B300 (Sm103) lacks hardware INT8 Tensor Cores and falls back to `gemm.cublaslt_dense`
        // (with auto-lane selecting `Fp8Rowwise`). Both prefer cuDNN 9 tcgen05 UMMA SDPA.
        for arch in [SmArch::Sm100, SmArch::Sm103] {
            assert_eq!(arch.prefers_sm80_int8_convrot(), arch == SmArch::Sm100);
            assert!(arch.supports_blackwell_fp4());
            assert!(arch.supports_fp8());
            assert!(arch.prefers_cudnn_sdpa());
            let expected_int8_linear = if arch == SmArch::Sm100 {
                "gemm_int8_tma"
            } else {
                "gemm_cublaslt_dense"
            };
            assert_eq!(
                reg.select_linear(arch, QuantLane::Int8ConvRot).unwrap().id,
                expected_int8_linear
            );
            assert_eq!(
                reg.select_linear(arch, QuantLane::Fp8Rowwise).unwrap().id,
                "gemm_fp8_tma"
            );
            assert_eq!(
                reg.select_attention(arch, QuantLane::Bf16).unwrap().id,
                "attention_cudnn"
            );
        }
        assert_eq!(SmArch::Sm100.preferred_auto_lane(true), QuantLane::Int8ConvRot);
        assert_eq!(SmArch::Sm100.preferred_auto_lane(false), QuantLane::Bf16);
        assert_eq!(SmArch::Sm103.preferred_auto_lane(true), QuantLane::Fp8Rowwise);
        assert_eq!(SmArch::Sm103.preferred_auto_lane(false), QuantLane::Fp8Rowwise);

        // Ada (sm_89) & Consumer Blackwell (sm_120/sm_121): prefer int8.convrot / NVFP4 and
        // cuDNN 9 Flash SDPA in auto mode (verified on live RTX 5090 / 4090 / PRO 6000
        // benchmarks against ComfyUI HEAD; Ampere sm_80/sm_86 remain on SM80 PTX MMA FA2).
        for arch in [SmArch::Sm89, SmArch::Sm120, SmArch::Sm121] {
            assert!(arch.prefers_sm80_int8_convrot());
            assert_eq!(arch.preferred_auto_lane(true), QuantLane::Int8ConvRot);
            assert!(arch.prefers_cudnn_sdpa());
            assert_eq!(
                reg.select_linear(arch, QuantLane::Int8ConvRot).unwrap().id,
                "gemm_int8_mma"
            );
        }
        assert!(!SmArch::Sm80.prefers_cudnn_sdpa());
        assert!(!SmArch::Sm86.prefers_cudnn_sdpa());
        assert_eq!(
            reg.select_linear(SmArch::Sm120, QuantLane::Nvfp4)
                .unwrap()
                .id,
            "svdquant_gemm"
        );
        // Hopper H200 (sm_90): prefers cuDNN 9 WGMMA SDPA.
        assert!(SmArch::Sm90.prefers_cudnn_sdpa());
        assert_eq!(SmArch::from_sm_code(100), Some(SmArch::Sm100));
        assert_eq!(SmArch::from_sm_code(120), Some(SmArch::Sm120));
    }

    #[test]
    fn os_aware_cuda_cublas_cudnn_library_candidates() {
        assert_eq!(cuda_driver_library_candidates_for_os(true), &["nvcuda.dll"]);
        assert_eq!(
            cuda_driver_library_candidates_for_os(false),
            &["libcuda.so.1", "libcuda.so"]
        );

        assert_eq!(
            cublaslt_library_candidates_for_os(true),
            &["cublasLt64_13.dll", "cublasLt64_12.dll"]
        );
        assert_eq!(
            cublaslt_library_candidates_for_os(false),
            &["libcublasLt.so.13", "libcublasLt.so.12", "libcublasLt.so"]
        );

        assert_eq!(
            cudnn_library_candidates_for_os(true),
            &[
                "cudnn64_9.dll",
                "cudnn_graph64_9.dll",
                "cudnn_ops64_9.dll",
                "cudnn_cnn64_9.dll",
            ]
        );
        assert_eq!(
            cudnn_library_candidates_for_os(false),
            &[
                "libcudnn.so.9",
                "libcudnn.so",
                "libcudnn_graph.so.9",
                "libcudnn_cnn.so.9",
                "libcudnn_ops.so.9",
            ]
        );

        // Verify current-OS wrappers agree with `cfg!(target_os = "windows")`.
        assert_eq!(
            cuda_driver_library_candidates(),
            cuda_driver_library_candidates_for_os(cfg!(target_os = "windows"))
        );
        assert_eq!(
            cublaslt_library_candidates(),
            cublaslt_library_candidates_for_os(cfg!(target_os = "windows"))
        );
        assert_eq!(
            cudnn_library_candidates(),
            cudnn_library_candidates_for_os(cfg!(target_os = "windows"))
        );

        assert_eq!(nvrtc_library_candidates_for_os(true), &["nvrtc64_130_0.dll", "nvrtc-builtins64_132.dll"]);
        assert_eq!(nvrtc_library_candidates_for_os(false), &["libnvrtc.so.13", "libnvrtc-builtins.so.13.2", "libnvrtc.so"]);
        assert_eq!(nvrtc_library_candidates(), nvrtc_library_candidates_for_os(cfg!(target_os = "windows")));
    }

    #[test]
    fn sidecar_filename_and_search_candidates_cover_windows_and_linux() {
        assert_eq!(
            SmArch::Sm89.sidecar_filename_for_os(true),
            "strassen_kernels_sm89.dll"
        );
        assert_eq!(
            SmArch::Sm89.sidecar_filename_for_os(false),
            "libstrassen_kernels_sm89.so"
        );
        assert_eq!(
            SmArch::Sm120.sidecar_filename_for_os(true),
            "strassen_kernels_sm120.dll"
        );
        assert_eq!(
            SmArch::Sm120.sidecar_filename_for_os(false),
            "libstrassen_kernels_sm120.so"
        );

        let win_override = Path::new("C:/custom/strassen_kernels_sm89.dll");
        let win_exe = Path::new("C:/Program Files/Cozy/bin");
        let win_home = Path::new("C:/Users/alice");
        let win_paths = sidecar_search_candidates_with(
            SmArch::Sm89,
            true,
            Some(win_override),
            Some(win_exe),
            Some(win_home),
        );
        assert_eq!(
            win_paths,
            vec![
                win_override.to_path_buf(),
                win_exe.join("strassen_kernels_sm89.dll"),
                Path::new("C:/Program Files/Cozy")
                    .join("lib")
                    .join("cozy")
                    .join("strassen")
                    .join("strassen_kernels_sm89.dll"),
                win_home
                    .join(".cozy")
                    .join("sidecars")
                    .join(format!("v{}", env!("CARGO_PKG_VERSION")))
                    .join("strassen_kernels_sm89.dll"),
                win_home
                    .join(".cozy")
                    .join("runtime")
                    .join("strassen")
                    .join("strassen_kernels_sm89.dll"),
            ]
        );

        let linux_override = Path::new("/opt/strassen/libstrassen_kernels_sm90.so");
        let linux_exe = Path::new("/usr/local/bin");
        let linux_home = Path::new("/home/alice");
        let linux_paths = sidecar_search_candidates_with(
            SmArch::Sm90,
            false,
            Some(linux_override),
            Some(linux_exe),
            Some(linux_home),
        );
        // When `exe_dir` is `/usr/local/bin`, `<exe_dir>/../lib/cozy/strassen/` and
        // `/usr/local/lib/cozy/strassen/` resolve to the same path and are deduplicated.
        assert_eq!(
            linux_paths,
            vec![
                linux_override.to_path_buf(),
                linux_exe.join("libstrassen_kernels_sm90.so"),
                PathBuf::from("/usr/local/lib/cozy/strassen/libstrassen_kernels_sm90.so"),
                linux_home
                    .join(".cozy")
                    .join("sidecars")
                    .join(format!("v{}", env!("CARGO_PKG_VERSION")))
                    .join("libstrassen_kernels_sm90.so"),
                linux_home
                    .join(".cozy")
                    .join("runtime")
                    .join("strassen")
                    .join("libstrassen_kernels_sm90.so"),
            ]
        );

        // Standalone binary (exe_dir outside ~/.cozy) discovers ~/.cozy/sidecars/v<version>
        // without requiring STRASSEN_SIDECAR_PATH.
        let standalone_paths = sidecar_search_candidates_with(
            SmArch::Sm120,
            false,
            None,
            Some(Path::new("/tmp/my-rust-app/target/release")),
            Some(linux_home),
        );
        assert!(!standalone_paths.contains(&linux_home.join(".cozy/bin/libstrassen_kernels_sm120.so")));
        assert!(standalone_paths.contains(
            &linux_home
                .join(".cozy")
                .join("sidecars")
                .join(format!("v{}", env!("CARGO_PKG_VERSION")))
                .join("libstrassen_kernels_sm120.so")
        ));

        // Directory override appends the target OS sidecar filename.
        let dir = tempfile::tempdir().unwrap();
        let dir_paths =
            sidecar_search_candidates_with(SmArch::Sm86, true, Some(dir.path()), None, None);
        assert_eq!(dir_paths[0], dir.path().join("strassen_kernels_sm86.dll"));
    }

    #[test]
    fn sidecar_search_fallback_covers_container_lib_paths_without_env_vars() {
        // Non-/usr/local prefix includes BOTH `<exe_dir>/../lib/cozy/strassen/` and
        // `/usr/local/lib/cozy/strassen/` right after `<exe_dir>`, with no env override.
        let opt_exe = Path::new("/opt/cozy/bin");
        let paths = sidecar_search_candidates_with(SmArch::Sm120, false, None, Some(opt_exe), None);
        assert_eq!(
            paths,
            vec![
                PathBuf::from("/opt/cozy/bin/libstrassen_kernels_sm120.so"),
                PathBuf::from("/opt/cozy/lib/cozy/strassen/libstrassen_kernels_sm120.so"),
                PathBuf::from("/usr/local/lib/cozy/strassen/libstrassen_kernels_sm120.so"),
            ]
        );

        // Even if `exe_dir` is unknown on Linux, `/usr/local/lib/cozy/strassen/` is searched.
        let no_exe_paths = sidecar_search_candidates_with(SmArch::Sm89, false, None, None, None);
        assert_eq!(
            no_exe_paths,
            vec![
                PathBuf::from("/usr/local/lib/cozy/strassen/libstrassen_kernels_sm89.so"),
            ]
        );
    }

    #[test]
    fn all_sm_arches_capabilities_and_auto_lane_matrix() {
        let reg = KernelRegistry::native_inventory();

        for arch in [
            SmArch::Sm80,
            SmArch::Sm86,
            SmArch::Sm89,
            SmArch::Sm90,
            SmArch::Sm100,
            SmArch::Sm103,
            SmArch::Sm120,
            SmArch::Sm121,
        ] {
            let expected_fp8 = !matches!(arch, SmArch::Sm80 | SmArch::Sm86);
            let expected_fp4 = matches!(
                arch,
                SmArch::Sm100 | SmArch::Sm103 | SmArch::Sm120 | SmArch::Sm121
            );
            // Live RTX 5090 / 4090 / PRO 6000 + H200 / B200 benchmarks show cuDNN 9 Flash SDPA
            // beats SM80 PTX MMA FA2 across Ada, Hopper, and Blackwell (Ampere remains FA2).
            let expected_cudnn_sdpa = matches!(
                arch,
                SmArch::Sm89
                    | SmArch::Sm90
                    | SmArch::Sm100
                    | SmArch::Sm103
                    | SmArch::Sm120
                    | SmArch::Sm121
            );
            let expected_auto_with_int8 = if arch == SmArch::Sm103 {
                QuantLane::Fp8Rowwise
            } else {
                QuantLane::Int8ConvRot
            };
            let expected_auto_no_int8 = if arch == SmArch::Sm103 {
                QuantLane::Fp8Rowwise
            } else {
                QuantLane::Bf16
            };

            assert_eq!(arch.supports_fp8(), expected_fp8, "supports_fp8({arch:?})");
            assert_eq!(
                arch.supports_blackwell_fp4(),
                expected_fp4,
                "supports_blackwell_fp4({arch:?})"
            );
            assert_eq!(
                arch.prefers_cudnn_sdpa(),
                expected_cudnn_sdpa,
                "prefers_cudnn_sdpa({arch:?})"
            );
            assert_eq!(
                arch.preferred_auto_lane(true),
                expected_auto_with_int8,
                "preferred_auto_lane({arch:?}, true)"
            );
            assert_eq!(
                arch.preferred_auto_lane(false),
                expected_auto_no_int8,
                "preferred_auto_lane({arch:?}, false)"
            );
            assert!(reg.select_linear(arch, QuantLane::Bf16).is_ok());
            assert!(reg.select_attention(arch, QuantLane::Bf16).is_ok());
        }

        // Datacenter Blackwell must resolve attention to cuDNN 9 SDPA by default.
        assert_eq!(
            reg.select_attention(SmArch::Sm100, QuantLane::Nvfp4)
                .unwrap()
                .id,
            "attention_cudnn"
        );
        assert_eq!(
            reg.select_attention(SmArch::Sm103, QuantLane::Bf16)
                .unwrap()
                .id,
            "attention_cudnn"
        );
        assert_eq!(
            reg.select_attention(SmArch::Sm121, QuantLane::Nvfp4)
                .unwrap()
                .id,
            "attention_cudnn"
        );
    }

    #[test]
    fn arch_specs_table_packaging_and_required_sidecar_symbols_invariants() {
        assert_eq!(ARCH_SPECS.len(), SmArch::ALL.len());
        for (i, &arch) in SmArch::ALL.iter().enumerate() {
            let spec = arch.spec();
            assert_eq!(spec.arch, arch);
            assert_eq!(ARCH_SPECS[i].arch, arch);
            assert_eq!(SmArch::from_sm_code(spec.sm_code), Some(arch));
            assert!(spec.ship_linux_x86_64, "{arch:?} must ship on linux-x86_64");
            assert!(
                spec.ship_linux_aarch64,
                "{arch:?} must ship on linux-aarch64"
            );

            let linux_syms = spec.required_sidecar_symbols(false);
            let win_syms = spec.required_sidecar_symbols(true);
            assert!(linux_syms.contains(&"quantize_fp8_rowwise"));
            assert!(win_syms.contains(&"quantize_fp8_rowwise"));
            assert!(linux_syms.contains(&"window_attention_3d"));
            assert!(win_syms.contains(&"window_attention_3d"));
            assert!(linux_syms.contains(&"neighborhood_attention_3d"));
            assert!(win_syms.contains(&"neighborhood_attention_3d"));
            assert!(linux_syms.contains(&"ck_adaln_layer_norm_bf16"));
            assert!(win_syms.contains(&"ck_adaln_layer_norm_bf16"));
            assert!(linux_syms.contains(&"ck_adaln_rms_norm_bf16"));
            assert!(win_syms.contains(&"ck_adaln_rms_norm_bf16"));
            assert!(linux_syms.contains(&"group_norm_silu_pad3d"));
            assert!(win_syms.contains(&"group_norm_silu_pad3d"));
            assert!(linux_syms.contains(&"residual_rms_norm_adaln_quantize_int8"));
            assert!(win_syms.contains(&"residual_rms_norm_adaln_quantize_int8"));
            assert!(linux_syms.contains(&"rms_norm_adaln_quantize_int8"));
            assert!(win_syms.contains(&"rms_norm_adaln_quantize_int8"));
            // cr-403 / audit-kernels.md: 0-caller dead kernels are omitted from required symbols.
            assert!(!linux_syms.contains(&"ck_conv3d_fp16"));
            assert!(!win_syms.contains(&"ck_conv3d_fp16"));
            assert!(!linux_syms.contains(&"ck_gemm_int8_mma"));
            assert!(!win_syms.contains(&"ck_gemm_int8_mma"));
            assert!(!linux_syms.contains(&"gemm_nvfp4_tcgen05"));
            assert!(!linux_syms.contains(&"flux2_vae_unpatchify_bf16"));

            if spec.has_int8_tc {
                assert!(linux_syms.contains(&"gemm_int8_mma"));
                assert!(linux_syms.contains(&"block_sparse_attention_int8_mma"));
                assert!(linux_syms.contains(&"attention_int8_mma"));
                assert!(linux_syms.contains(&"ck_block_sparse_attention_int8_mma"));
                assert!(linux_syms.contains(&"ck_block_sparse_attention_workspace_bytes"));
                assert!(linux_syms.contains(&"ck_attention_int8_mma"));
                assert!(win_syms.contains(&"block_sparse_attention_workspace_bytes"));
                assert!(win_syms.contains(&"block_sparse_attention_int8_mma"));
                assert!(win_syms.contains(&"attention_int8_mma"));
                assert!(win_syms.contains(&"ck_block_sparse_attention_int8_mma"));
                assert!(win_syms.contains(&"ck_block_sparse_attention_workspace_bytes"));
                assert!(win_syms.contains(&"ck_attention_int8_mma"));
            } else {
                assert!(!linux_syms.contains(&"gemm_int8_mma"));
                assert!(!linux_syms.contains(&"gemm_w4a8_mma"));
                assert!(!linux_syms.contains(&"conv3d_int8_mma"));
                assert!(!linux_syms.contains(&"block_sparse_attention_int8_mma"));
                assert!(!linux_syms.contains(&"ck_block_sparse_attention_int8_mma"));
                assert!(!linux_syms.contains(&"ck_block_sparse_attention_workspace_bytes"));
                assert!(!linux_syms.contains(&"ck_attention_int8_mma"));
            }

            // cr-363: deleted unused wrappers are never required in per-SM sidecars.
            assert!(!linux_syms.contains(&"strassen_rms_rope"));
            assert!(!win_syms.contains(&"strassen_rms_rope"));
            assert!(!linux_syms.contains(&"strassen_attn_fp8_hadamard_quant_bf16"));
            assert!(!win_syms.contains(&"strassen_attn_fp8_hadamard_quant_bf16"));

            if spec.prefers_tma_int8 {
                assert!(linux_syms.contains(&"gemm_int8_tma"));
            } else {
                assert!(!linux_syms.contains(&"gemm_int8_tma"));
            }
            // INT8 TMA (`gemm_int8_tma.cu`) remains Linux-only; FP8 TMA (`gemm_fp8_tma_windows.cu`)
            // and plain NVFP4 (`gemm_nvfp4.cu`) are exported on both Linux and Windows.
            assert!(!win_syms.contains(&"gemm_int8_tma"));
            if matches!(
                spec.fp8_gemm_strategy,
                Fp8GemmStrategy::WgmmaHybridCublasLt { .. }
                    | Fp8GemmStrategy::Tcgen05
                    | Fp8GemmStrategy::MmaSyncSm120
            ) {
                assert!(linux_syms.contains(&"gemm_fp8_tma"));
                assert!(win_syms.contains(&"gemm_fp8_tma"));
            } else {
                assert!(!linux_syms.contains(&"gemm_fp8_tma"));
                assert!(!win_syms.contains(&"gemm_fp8_tma"));
            }
            if spec.has_nvfp4_tc {
                assert!(linux_syms.contains(&"gemm_nvfp4"));
                assert!(win_syms.contains(&"gemm_nvfp4"));
            } else {
                assert!(!linux_syms.contains(&"gemm_nvfp4"));
                assert!(!win_syms.contains(&"gemm_nvfp4"));
            }
        }

        // cr-403: `ARCH_SPECS` is the single source of truth for shipped SM matrices
        // (retiring duplicated `linux-sm.txt` / `windows-sm.txt` files).
        let shipped = |ship: fn(&ArchSpec) -> bool| {
            ARCH_SPECS
                .iter()
                .filter(|s| ship(s))
                .map(|s| s.sm_code)
                .collect::<Vec<_>>()
        };
        assert_eq!(
            shipped(|s| s.ship_linux_x86_64),
            vec![80, 86, 89, 90, 100, 103, 120, 121]
        );
        assert_eq!(
            shipped(|s| s.ship_linux_aarch64),
            vec![80, 86, 89, 90, 100, 103, 120, 121]
        );
        assert_eq!(shipped(|s| s.ship_windows_x86_64), vec![86, 89, 120]);
    }

    #[test]
    fn windows_cublaslt_dll_candidates_probe_exe_strassen_cuda_path_and_bare_fallback() {
        let exe_dir = Path::new("/opt/cozy/bin");
        let cuda_path = Path::new("/opt/cuda/v13.0");
        let candidates = windows_dll_candidates_with(
            cublaslt_library_candidates_for_os(true),
            Some(exe_dir),
            Some(cuda_path),
        );
        assert_eq!(
            candidates,
            vec![
                PathBuf::from("/opt/cozy/bin/cublasLt64_13.dll"),
                PathBuf::from("/opt/cozy/bin/cublasLt64_12.dll"),
                PathBuf::from("/opt/cozy/lib/cozy/strassen/cublasLt64_13.dll"),
                PathBuf::from("/opt/cozy/lib/cozy/strassen/cublasLt64_12.dll"),
                PathBuf::from("/opt/cuda/v13.0/bin/cublasLt64_13.dll"),
                PathBuf::from("/opt/cuda/v13.0/bin/cublasLt64_12.dll"),
                PathBuf::from("/opt/cuda/v13.0/bin/x64/cublasLt64_13.dll"),
                PathBuf::from("/opt/cuda/v13.0/bin/x64/cublasLt64_12.dll"),
                PathBuf::from("cublasLt64_13.dll"),
                PathBuf::from("cublasLt64_12.dll"),
            ]
        );

        // Missing exe_dir and CUDA_PATH still falls back cleanly to bare DLL names.
        let bare_only = windows_dll_candidates_with(
            cublaslt_library_candidates_for_os(true),
            None,
            None,
        );
        assert_eq!(
            bare_only,
            vec![
                PathBuf::from("cublasLt64_13.dll"),
                PathBuf::from("cublasLt64_12.dll"),
            ]
        );
    }

    #[test]
    fn discover_sidecar_path_fails_closed_on_mismatched_sha256_in_strict_mode() {
        let dir = tempfile::tempdir().unwrap();
        let stale = dir.path().join("stale_sm120.so");
        let good = dir.path().join("good_sm120.so");
        std::fs::write(&stale, b"stale-unverified-blob").unwrap();
        std::fs::write(&good, b"verified-pinned-blob").unwrap();
        let good_sha = crate::pins::sha256_file(&good).unwrap();
        let good_sha_static: &'static str = Box::leak(good_sha.into_boxed_str());

        // Strict mode skips stale blob and finds the verified blob.
        let found = discover_sidecar_path_from_candidates(
            vec![stale.clone(), good.clone()],
            SmArch::Sm120,
            true,
            false,
            |_| Some(good_sha_static),
        );
        assert_eq!(found, Some(good.clone()));

        // Strict mode with ONLY a stale blob returns None (never returns unverified blob!).
        let none = discover_sidecar_path_from_candidates(
            vec![stale.clone()],
            SmArch::Sm120,
            true,
            false,
            |_| Some(good_sha_static),
        );
        assert_eq!(none, None);

        // Strict mode with missing pin returns None even when files exist.
        let missing_pin = discover_sidecar_path_from_candidates(
            vec![good.clone()],
            SmArch::Sm120,
            true,
            false,
            |_| None,
        );
        assert_eq!(missing_pin, None);

        // Explicit dev-only allow_unpinned permits the first existing file.
        let override_found = discover_sidecar_path_from_candidates(
            vec![stale.clone(), good],
            SmArch::Sm120,
            true,
            true,
            |_| Some(good_sha_static),
        );
        assert_eq!(override_found, Some(stale));
    }

    /// A cuBLASLt of the computer's, as in `CUDA_PATH` or beside `cozy`, comes after the package's.
    #[test]
    fn cozys_package_of_nvidias_libraries_comes_first() {
        use_cuda_runtime("/package".into());
        let found = cuda_runtime_library_candidates(&["libcublasLt.so.13"], Some(Path::new("/kernels")));
        assert_eq!(found[..2], [PathBuf::from("/package/libcublasLt.so.13"), PathBuf::from("/kernels/libcublasLt.so.13")]);
    }
}

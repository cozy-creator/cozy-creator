//! Static model specifications and canonical `cozy.package/1` manifest JSON emission.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::error::SchemaError;
use crate::output::OutputKind;
use crate::prompt_form::PromptForm;
use crate::traits::ModelInputs;
use crate::types::MediaKind;

/// Canonical manifest schema/format identifier emitted by [`ModelSpec::to_package_manifest_json`].
pub const PACKAGE_FORMAT: &str = "cozy.package/1";

/// Minimum Cozy runtime SemVer requirement emitted into generated `cozy.package/1` manifests.
pub const DEFAULT_COZY_REQ: &str = ">=0.29.0";

/// Native runtime executing a built-in Cozy model plugin.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RuntimeKind {
    /// Native Strassen diffusion / video DiT / vision worker (`gpu-worker`).
    Strassen,
    /// Native language / vision-language model (no runtime until cr-445; refused `llm_unavailable`).
    NativeLlm,
}

impl RuntimeKind {
    /// Canonical lowercase runtime name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Strassen => "strassen",
            Self::NativeLlm => "native_llm",
        }
    }
}

/// Execution concurrency mode for an entrypoint or package (`cl-1499`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConcurrencyMode {
    /// One invoke owns the GPU lane exclusively (standard DiT / vision / utility models).
    #[default]
    Exclusive,
    /// Multiple invokes for the same loaded construction multiplex cooperatively atop one shared
    /// worker instance without a request-wide lock (e.g. shared-weight native LLMs).
    Multiplexed,
}

impl ConcurrencyMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Exclusive => "exclusive",
            Self::Multiplexed => "multiplexed",
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "exclusive" => Some(Self::Exclusive),
            "multiplexed" => Some(Self::Multiplexed),
            _ => None,
        }
    }
}

/// Accelerator backend supported for native execution (`cl-1499`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AcceleratorBackend {
    Cuda,
    Metal,
    Cpu,
}

impl AcceleratorBackend {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cuda => "cuda",
            Self::Metal => "metal",
            Self::Cpu => "cpu",
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "cuda" => Some(Self::Cuda),
            "metal" => Some(Self::Metal),
            "cpu" => Some(Self::Cpu),
            _ => None,
        }
    }
}

/// Empty backend slice (fail closed).
pub const BACKENDS_NONE: &[AcceleratorBackend] = &[];
/// CUDA-only native execution backend slice (default for GPU models).
pub const BACKENDS_CUDA: &[AcceleratorBackend] = &[AcceleratorBackend::Cuda];
/// Metal-only native execution backend slice.
pub const BACKENDS_METAL: &[AcceleratorBackend] = &[AcceleratorBackend::Metal];
/// CPU-only native execution backend slice.
pub const BACKENDS_CPU: &[AcceleratorBackend] = &[AcceleratorBackend::Cpu];
/// CUDA + Apple Metal native execution backend slice.
pub const BACKENDS_CUDA_METAL: &[AcceleratorBackend] =
    &[AcceleratorBackend::Cuda, AcceleratorBackend::Metal];
/// CUDA + CPU native execution backend slice.
pub const BACKENDS_CUDA_CPU: &[AcceleratorBackend] =
    &[AcceleratorBackend::Cuda, AcceleratorBackend::Cpu];
/// Metal + CPU native execution backend slice.
pub const BACKENDS_METAL_CPU: &[AcceleratorBackend] =
    &[AcceleratorBackend::Metal, AcceleratorBackend::Cpu];
/// All native execution backends (`cuda`, `metal`, `cpu`).
pub const BACKENDS_ALL: &[AcceleratorBackend] = &[
    AcceleratorBackend::Cuda,
    AcceleratorBackend::Metal,
    AcceleratorBackend::Cpu,
];

fn canonical_backends_slice(cuda: bool, metal: bool, cpu: bool) -> &'static [AcceleratorBackend] {
    match (cuda, metal, cpu) {
        (false, false, false) => BACKENDS_NONE,
        (true, false, false) => BACKENDS_CUDA,
        (false, true, false) => BACKENDS_METAL,
        (false, false, true) => BACKENDS_CPU,
        (true, true, false) => BACKENDS_CUDA_METAL,
        (true, false, true) => BACKENDS_CUDA_CPU,
        (false, true, true) => BACKENDS_METAL_CPU,
        (true, true, true) => BACKENDS_ALL,
    }
}

/// Declarative runtime & scheduling capabilities for a package or entrypoint (`cl-1499`).
///
/// Consolidates concurrency multiplexing, ephemeral output
/// lifecycle, host-RAM weight demotion, cooperative step-boundary yield, and supported backends
/// into one declarative contract shared across `cozy-plugin-spec`, `api`, `cozy-runtime`, and
/// `gpu-worker`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct EntrypointCapabilities {
    /// Whether invokes execute exclusively on a GPU lane or multiplex concurrently on one shared
    /// worker instance.
    pub concurrency: ConcurrencyMode,
    /// When `true`, completed outputs are ephemeral/internal and never block `cozy machine end`
    /// (`cl-1374`).
    pub ephemeral_outputs: bool,
    /// When `true`, the GPU runner uses VMM weight paging and can cleanly demote GPU weights to
    /// warm host RAM (`Map(Level::Ram)`); when `false`, demotion drops to `Cold`.
    pub supports_host_ram_demotion: bool,
    /// When `true`, the entrypoint supports cooperative between-step checkpoint yield
    /// (`Command::Yield` -> `terminal == "paused"` -> `Invoke.resume_checkpoint`, `cr-497`).
    pub step_yieldable: bool,
    /// Native accelerator backends enabled for this model/entrypoint.
    pub backends: &'static [AcceleratorBackend],
    /// Minimum activation + workspace VRAM overhead (MiB) above GPU-resident weights (`0`: use
    /// Engine's default floor). Set by small-weight / high-resolution models whose activation
    /// working set exceeds the generic 512 MiB floor (e.g. `_/birefnet` at `1024×1024`).
    pub min_activation_vram_mib: u32,
}

impl Default for EntrypointCapabilities {
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl EntrypointCapabilities {
    /// Default capabilities for VMM-backed CUDA diffusion / video models.
    pub const DEFAULT: Self = Self {
        concurrency: ConcurrencyMode::Exclusive,
        ephemeral_outputs: false,
        supports_host_ram_demotion: true,
        step_yieldable: false,
        backends: BACKENDS_CUDA,
        min_activation_vram_mib: 0,
    };

    /// Default capabilities for non-VMM utility/vision models (`birefnet`,
    /// `face-identity`) that drop cleanly to `Cold` on demotion instead of staging host-RAM snapshots.
    pub const UTILITY: Self = Self {
        supports_host_ram_demotion: false,
        ..Self::DEFAULT
    };

    /// Default capabilities for multiplexed native LLM/VLM packages (`qwen3`, `qwen3.5`,
    /// `qwen3.6`, `qwen4`): shared-worker multiplexing + CUDA & Metal backends + VMM demotion.
    pub const MULTIPLEXED_LLM: Self = Self {
        concurrency: ConcurrencyMode::Multiplexed,
        backends: BACKENDS_CUDA_METAL,
        ..Self::DEFAULT
    };

    pub const fn with_concurrency(mut self, concurrency: ConcurrencyMode) -> Self {
        self.concurrency = concurrency;
        self
    }

    pub const fn with_ephemeral_outputs(mut self, ephemeral_outputs: bool) -> Self {
        self.ephemeral_outputs = ephemeral_outputs;
        self
    }

    pub const fn with_supports_host_ram_demotion(mut self, supports: bool) -> Self {
        self.supports_host_ram_demotion = supports;
        self
    }

    pub const fn with_step_yieldable(mut self, step_yieldable: bool) -> Self {
        self.step_yieldable = step_yieldable;
        self
    }

    pub const fn with_backends(mut self, backends: &'static [AcceleratorBackend]) -> Self {
        self.backends = backends;
        self
    }

    pub const fn with_min_activation_vram_mib(mut self, mib: u32) -> Self {
        self.min_activation_vram_mib = mib;
        self
    }

    #[inline]
    pub const fn is_multiplexed(self) -> bool {
        matches!(self.concurrency, ConcurrencyMode::Multiplexed)
    }

    pub fn supports_backend(self, backend: AcceleratorBackend) -> bool {
        self.backends.contains(&backend)
    }

    /// Serialize into a `cozy.package/1` function `"capabilities"` JSON object.
    pub fn to_json(self) -> Value {
        let mut obj = Map::new();
        obj.insert(
            "concurrency".into(),
            Value::String(self.concurrency.as_str().to_owned()),
        );
        obj.insert(
            "ephemeral_outputs".into(),
            Value::Bool(self.ephemeral_outputs),
        );
        obj.insert(
            "supports_host_ram_demotion".into(),
            Value::Bool(self.supports_host_ram_demotion),
        );
        obj.insert("step_yieldable".into(), Value::Bool(self.step_yieldable));
        let backends: Vec<Value> = self
            .backends
            .iter()
            .map(|b| Value::String(b.as_str().to_owned()))
            .collect();
        obj.insert("backends".into(), Value::Array(backends));
        if self.min_activation_vram_mib > 0 {
            obj.insert(
                "min_activation_vram_mib".into(),
                Value::from(self.min_activation_vram_mib),
            );
        }
        Value::Object(obj)
    }

    /// Parse a `cozy.package/1` `"capabilities"` JSON object overlaid onto `base`.
    pub fn from_json(value: &Value, mut base: Self) -> Option<Self> {
        let obj = value.as_object()?;
        if let Some(raw) = obj.get("concurrency").and_then(Value::as_str)
            && let Some(mode) = ConcurrencyMode::parse(raw)
        {
            base.concurrency = mode;
        }
        if let Some(b) = obj.get("ephemeral_outputs").and_then(Value::as_bool) {
            base.ephemeral_outputs = b;
        }
        if let Some(b) = obj
            .get("supports_host_ram_demotion")
            .and_then(Value::as_bool)
        {
            base.supports_host_ram_demotion = b;
        }
        if let Some(b) = obj.get("step_yieldable").and_then(Value::as_bool) {
            base.step_yieldable = b;
        }
        if let Some(arr) = obj.get("backends").and_then(Value::as_array) {
            let (mut cuda, mut metal, mut cpu) = (false, false, false);
            for item in arr {
                if let Some(b) = item.as_str().and_then(AcceleratorBackend::parse) {
                    match b {
                        AcceleratorBackend::Cuda => cuda = true,
                        AcceleratorBackend::Metal => metal = true,
                        AcceleratorBackend::Cpu => cpu = true,
                    }
                }
            }
            base.backends = canonical_backends_slice(cuda, metal, cpu);
        }
        if let Some(mib) = obj
            .get("min_activation_vram_mib")
            .and_then(Value::as_u64)
            .and_then(|v| u32::try_from(v).ok())
        {
            base.min_activation_vram_mib = mib;
        }
        Some(base)
    }
}

/// Optional per-entrypoint capability overrides merged atop [`ModelSpec::capabilities`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct EntrypointCapabilityOverrides {
    pub concurrency: Option<ConcurrencyMode>,
    pub ephemeral_outputs: Option<bool>,
    pub supports_host_ram_demotion: Option<bool>,
    pub step_yieldable: Option<bool>,
    pub backends: Option<&'static [AcceleratorBackend]>,
    pub min_activation_vram_mib: Option<u32>,
}

impl EntrypointCapabilityOverrides {
    pub const NONE: Self = Self {
        concurrency: None,
        ephemeral_outputs: None,
        supports_host_ram_demotion: None,
        step_yieldable: None,
        backends: None,
        min_activation_vram_mib: None,
    };

    pub const fn apply_to(self, mut base: EntrypointCapabilities) -> EntrypointCapabilities {
        if let Some(v) = self.concurrency {
            base.concurrency = v;
        }
        if let Some(v) = self.ephemeral_outputs {
            base.ephemeral_outputs = v;
        }
        if let Some(v) = self.supports_host_ram_demotion {
            base.supports_host_ram_demotion = v;
        }
        if let Some(v) = self.step_yieldable {
            base.step_yieldable = v;
        }
        if let Some(v) = self.backends {
            base.backends = v;
        }
        if let Some(v) = self.min_activation_vram_mib {
            base.min_activation_vram_mib = v;
        }
        base
    }
}

/// Resolution grid and megapixel bounds for a model or entrypoint canvas.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CanvasPolicy {
    pub grid: u32,
    pub min_side: u32,
    pub max_side: u32,
    pub max_mp: f64,
    pub default_mp: f64,
}

/// Declarative functional role of a callable / canvas tool in `cozy.package/1`.
///
/// Drives Auto routing exclusions, prompt-enhancement eligibility, and Canvas palette grouping
/// without hardcoded package-name or function-name switchboards.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolRole {
    /// Primary generative model / creator (default when omitted).
    #[default]
    Generate,
    /// In-place editor / plate editor tool.
    Edit,
    /// Resolution upscaler / super-resolution post-processor.
    Upscale,
    /// Background removal / alpha matting post-processor.
    RemoveBackground,
    /// Face extraction / refinement / identity-swap utility.
    Face,
    /// Specialized 360-degree orbit / turntable post-processor.
    Orbit,
    /// General post-processor (e.g. video retake) excluded from Auto unless requested.
    PostProcess,
    /// Quantization, thinking, or non-generative internal/helper utility.
    Utility,
    /// Language / vision-language model (never recursively prompt-enhanced).
    Llm,
}

impl ToolRole {
    /// Canonical lowercase `snake_case` role name emitted into `cozy.package/1`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Generate => "generate",
            Self::Edit => "edit",
            Self::Upscale => "upscale",
            Self::RemoveBackground => "remove_background",
            Self::Face => "face",
            Self::Orbit => "orbit",
            Self::PostProcess => "post_process",
            Self::Utility => "utility",
            Self::Llm => "llm",
        }
    }
}

/// Role of a declared model weight slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SlotKind {
    Checkpoint,
    Transformer,
    TextEncoder,
    Vae,
    AudioVae,
    Vocoder,
    Upsampler,
    Lora,
    ControlNet,
    VisionEncoder,
    Weights,
}

impl SlotKind {
    /// Canonical lowercase slot kind name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Checkpoint => "checkpoint",
            Self::Transformer => "transformer",
            Self::TextEncoder => "text_encoder",
            Self::Vae => "vae",
            Self::AudioVae => "audio_vae",
            Self::Vocoder => "vocoder",
            Self::Upsampler => "upsampler",
            Self::Lora => "lora",
            Self::ControlNet => "control_net",
            Self::VisionEncoder => "vision_encoder",
            Self::Weights => "weights",
        }
    }
}

/// One weight slot required or optionally loaded by a model plugin.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotSpec {
    pub name: &'static str,
    pub kind: SlotKind,
    pub required: bool,
    pub lora_target: Option<&'static str>,
    pub default_ref: Option<&'static str>,
    /// Optional explicit model class name (`"Flux2"`, `"VisionLM"`, `"Ltx25"`).
    /// When `None`, falls back to `kind.as_str()`.
    pub class: Option<&'static str>,
    /// Checkpoint components fetched for this slot (`["text_encoder", "transformer", "vae"]`).
    pub components: &'static [&'static str],
    /// Method-to-component usage map for component fetching & recipe compatibility.
    pub component_use: &'static [(&'static str, &'static [&'static str])],
    /// Optional explicit list of LoRA target components (overrides `lora_target` when `Some`).
    pub loras: Option<&'static [&'static str]>,
    /// Optional CEL boolean expression gating on-demand loading (`"request.turbo"`, `"false"`).
    pub needs: Option<&'static str>,
    /// Whether this slot receives raw checkpoint weights (`Weights[M]`) rather than a built model.
    pub weights: bool,
    /// Optional execution phase (`"decode"` for LLM slots).
    pub phase: Option<&'static str>,
    /// Optional minimum bit width constraint (`16`, `4`, ...).
    pub min_bits: Option<u8>,
    /// Optional encoded-leaves policy (`"accept"`, `"refuse"`).
    pub encoded_leaves: Option<&'static str>,
    /// Optional: the architectures its loader runs, by component (`&[("model", &["cozy.qwen3.lm/1"])]`), or under `*` when it takes any
    /// component that is one of them. A model of another one is refused before its weights are downloaded; a component not named here can
    /// be anything.
    pub archs: &'static [(&'static str, &'static [&'static str])],
    /// Optional placeable component list (`["text_encoder"]`).
    pub placeable: &'static [&'static str],
    /// Optional human-readable slot label for Canvas `ModelPicker` (e.g. `"Speed-up LoRA"`).
    pub label: Option<&'static str>,
    /// Marks a main model: the one `--lane` names, and which Canvas `ModelPicker` and Auto routing show first (`Some(true)`
    /// promotes out of "More components"). Marked on none, the main model is the first slot that always loads. A LoRA
    /// never is one, marked or not.
    pub primary: Option<bool>,
    /// Hide this slot from the Canvas `ModelPicker` UI (e.g. internal detector/embedder slots).
    pub hidden: bool,
    /// Checkpoint / LoRA model identities (`org/name`) incompatible with this slot in Canvas UI.
    pub incompatible_models: &'static [&'static str],
    /// Declarative visibility predicate for Canvas `ModelPicker` (e.g. `"has_image_refs"`, `"!has_image_refs"`).
    pub visible_when: Option<&'static str>,
}

impl SlotSpec {
    /// Primary network selected by a native transformer loader. A checkpoint
    /// used only as an applied adapter can carry the same component name.
    pub fn primary_transformer_component(&self) -> Option<&'static str> {
        if self.kind != SlotKind::Checkpoint || self.weights {
            return None;
        }
        let used = |component: &str| {
            self.component_use.iter().any(|(role, names)| {
                *role != "applied" && names.contains(&component)
            })
        };
        ["transformer", "transformer_ref", "model"].into_iter().find(|&component| {
            (self.components.is_empty() || self.components.contains(&component)) && used(component)
        })
    }

    /// Default empty slot template for struct-update syntax (`SlotSpec { name: ..., ..SlotSpec::EMPTY }`).
    pub const EMPTY: Self = Self {
        name: "",
        kind: SlotKind::Checkpoint,
        required: true,
        lora_target: None,
        default_ref: None,
        class: None,
        components: &[],
        component_use: &[],
        loras: None,
        needs: None,
        weights: false,
        phase: None,
        min_bits: None,
        encoded_leaves: None,
        archs: &[],
        placeable: &[],
        label: None,
        primary: None,
        hidden: false,
        incompatible_models: &[],
        visible_when: None,
    };
}

/// System prompt selection for a native prompt rewriter.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NativeSystemPrompt {
    /// Inherit the compiled default dialect system prompt.
    #[default]
    Default,
    /// Fixed verbatim system prompt (empty string lets the checkpoint use its embedded prompt).
    Static(&'static str),
}

/// User-turn formatting strategy for a native prompt rewriter.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NativeUserFormat {
    /// Inherit the compiled default user prompt.
    #[default]
    Default,
    /// Send the mention-translated draft verbatim.
    PlainDraft,
    /// Substitute `{draft}` (and optional `{aspect_ratio}` using `default_aspect_ratio`).
    Template {
        template: &'static str,
        default_aspect_ratio: Option<&'static str>,
    },
    /// Prepend `"{prefix}{aspect_ratio}{sep}"` when `aspect_ratio` is set, else send `{draft}`.
    OptionalAspectPrefix {
        prefix: &'static str,
        sep: &'static str,
    },
    /// Prepend one `item_template` (`{n}` = 1..=image_count) per attached image inline before
    /// `{draft}` (matching `p-h3-image/upsampler.py:84-87`), with `draft_prefix` between them if it edits a picture.
    MediaHeaderPrefix {
        item_template: &'static str,
        draft_prefix: Option<&'static str>,
    },
}

/// Post-processing strategy to unwrap structured envelope responses emitted by a native rewriter.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NativeOutputUnwrapSpec {
    /// Pass output straight through cleanly.
    #[default]
    None,
    /// Unwrap the first non-empty JSON string field matching any key in `keys`.
    JsonField(&'static [&'static str]),
    /// Scan balanced JSON objects in reverse (lenient trailing commas), extracting the first
    /// matching prompt key plus `aspect_key` taking precedence over `ratio_follow_key`.
    LastJsonObject {
        prompt_keys: &'static [&'static str],
        aspect_key: Option<&'static str>,
        ratio_follow_key: Option<&'static str>,
    },
    /// Validate and unwrap Pruna AI P-H3-Image prompt upsampler output via
    /// [`crate::ph3_upsampler::validate_ph3_upsampler_output`].
    Ph3Upsampler,
}

/// Native in-runtime prompt rewriter / upsampler configuration declared on a [`ModelSpec`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NativeRewriterSpec {
    /// Human-readable enhancer badge label (e.g. `"MiniMax-H3-Image PE"`, `"FLUX.3 Klein Upsampler"`).
    pub label: &'static str,
    /// One-line description surfaced in tool metadata.
    pub description: &'static str,
    /// Built-in callable target invoked to execute this rewriter (`"qwen3.5/ask"`).
    pub target: &'static str,
    /// Ordered candidate slot leaf names for T2I/T2V checkpoint resolution (first match wins).
    pub t2i_slots: &'static [&'static str],
    /// Ordered candidate slot leaf names for I2I/I2V checkpoint resolution (falls back to `t2i_slots` when empty).
    pub i2i_slots: &'static [&'static str],
    /// Entrypoint names excluded from advertising/running this native rewriter (e.g. `"upscale"`).
    pub excluded_entrypoints: &'static [&'static str],
    /// System prompt for text-only (no attached images) calls.
    pub system_t2i: NativeSystemPrompt,
    /// System prompt for image-conditioned calls.
    pub system_i2i: NativeSystemPrompt,
    /// User prompt format for text-only calls.
    pub user_t2i: NativeUserFormat,
    /// User prompt format for image-conditioned calls.
    pub user_i2i: NativeUserFormat,
    /// Sampling temperature for text-only calls.
    pub temperature: f32,
    /// Optional sampling temperature override for image-conditioned calls.
    pub edit_temperature: Option<f32>,
    /// Maximum tokens to decode for text-only calls.
    pub max_tokens: u32,
    /// Optional max tokens override for image-conditioned calls.
    pub edit_max_tokens: Option<u32>,
    /// Optional nucleus sampling `top_p`.
    pub top_p: Option<f32>,
    /// Optional top-k truncation.
    pub top_k: Option<u32>,
    /// Optional presence penalty for text-only calls.
    pub presence_penalty: Option<f32>,
    /// Optional presence penalty override for image-conditioned calls.
    pub edit_presence_penalty: Option<f32>,
    /// Whether to enable model thinking (`<think>...</think>`).
    pub thinking: Option<bool>,
    /// Optional extra stop tokens.
    pub stop: &'static [&'static str],
    /// Response unwrapper applied on completion.
    pub unwrap: NativeOutputUnwrapSpec,
}

impl NativeRewriterSpec {
    /// Baseline defaults for struct-update syntax (`NativeRewriterSpec { ..NativeRewriterSpec::DEFAULT }`).
    pub const DEFAULT: Self = Self {
        label: "",
        description: "",
        target: "qwen3.5/ask",
        t2i_slots: &["expander"],
        i2i_slots: &[],
        excluded_entrypoints: &[],
        system_t2i: NativeSystemPrompt::Default,
        system_i2i: NativeSystemPrompt::Default,
        user_t2i: NativeUserFormat::Default,
        user_i2i: NativeUserFormat::Default,
        temperature: 0.45,
        edit_temperature: None,
        max_tokens: 1024,
        edit_max_tokens: None,
        top_p: None,
        top_k: None,
        presence_penalty: None,
        edit_presence_penalty: None,
        thinking: Some(false),
        stop: &[],
        unwrap: NativeOutputUnwrapSpec::None,
    };

    /// Whether this native rewriter applies to `entrypoint` (not listed in `excluded_entrypoints`).
    pub fn applies_to_entrypoint(&self, entrypoint: &str) -> bool {
        !self
            .excluded_entrypoints
            .iter()
            .any(|e| e.eq_ignore_ascii_case(entrypoint))
    }

    /// Ordered candidate slot leaf names for checkpoint resolution in text-only vs image-conditioned mode.
    pub fn slots_for(&self, has_images: bool) -> &'static [&'static str] {
        if has_images && !self.i2i_slots.is_empty() {
            self.i2i_slots
        } else {
            self.t2i_slots
        }
    }

    /// Deduplicated list of all slot leaf names involved in this native rewriter (`t2i_slots`, then `i2i_slots`).
    pub fn candidate_slots(&self) -> Vec<&'static str> {
        let mut out = Vec::new();
        for slot in self
            .t2i_slots
            .iter()
            .copied()
            .chain(self.i2i_slots.iter().copied())
        {
            if !out.contains(&slot) {
                out.push(slot);
            }
        }
        out
    }

    /// Whether a callable exposing slots satisfying `has_slot` qualifies for this native rewriter.
    pub fn matches_slots<F: Fn(&str) -> bool>(&self, has_slot: F) -> bool {
        self.t2i_slots
            .iter()
            .chain(self.i2i_slots.iter())
            .any(|slot| has_slot(slot))
    }

    /// Serialize this native rewriter spec into its canonical JSON representation for `cozy.package/1`.
    pub fn to_json(&self) -> Value {
        let mut rw = Map::new();
        if !self.label.is_empty() {
            rw.insert("label".into(), Value::String(self.label.to_owned()));
        }
        if !self.description.is_empty() {
            rw.insert(
                "description".into(),
                Value::String(self.description.to_owned()),
            );
        }
        if !self.target.is_empty() {
            rw.insert("target".into(), Value::String(self.target.to_owned()));
        }
        if !self.t2i_slots.is_empty() {
            rw.insert("t2i_slots".into(), json!(self.t2i_slots));
        }
        if !self.i2i_slots.is_empty() {
            rw.insert("i2i_slots".into(), json!(self.i2i_slots));
        }
        if !self.excluded_entrypoints.is_empty() {
            rw.insert(
                "excluded_entrypoints".into(),
                json!(self.excluded_entrypoints),
            );
        }
        if let NativeSystemPrompt::Static(s) = self.system_t2i {
            rw.insert("system_t2i".into(), Value::String(s.to_owned()));
        }
        if let NativeSystemPrompt::Static(s) = self.system_i2i {
            rw.insert("system_i2i".into(), Value::String(s.to_owned()));
        }
        if let Some(v) = emit_native_user_format_json(self.user_t2i) {
            rw.insert("user_t2i".into(), v);
        }
        if let Some(v) = emit_native_user_format_json(self.user_i2i) {
            rw.insert("user_i2i".into(), v);
        }
        rw.insert("temperature".into(), json!(self.temperature));
        if let Some(et) = self.edit_temperature {
            rw.insert("edit_temperature".into(), json!(et));
        }
        rw.insert("max_tokens".into(), json!(self.max_tokens));
        if let Some(emt) = self.edit_max_tokens {
            rw.insert("edit_max_tokens".into(), json!(emt));
        }
        if let Some(top_p) = self.top_p {
            rw.insert("top_p".into(), json!(top_p));
        }
        if let Some(top_k) = self.top_k {
            rw.insert("top_k".into(), json!(top_k));
        }
        if let Some(pp) = self.presence_penalty {
            rw.insert("presence_penalty".into(), json!(pp));
        }
        if let Some(epp) = self.edit_presence_penalty {
            rw.insert("edit_presence_penalty".into(), json!(epp));
        }
        if let Some(thinking) = self.thinking {
            rw.insert("thinking".into(), json!(thinking));
        }
        if !self.stop.is_empty() {
            rw.insert("stop".into(), json!(self.stop));
        }
        if let Some(unwrap) = emit_native_unwrap_json(self.unwrap) {
            rw.insert("unwrap".into(), unwrap);
        }
        Value::Object(rw)
    }
}

fn emit_native_user_format_json(fmt: NativeUserFormat) -> Option<Value> {
    match fmt {
        NativeUserFormat::Default => None,
        NativeUserFormat::PlainDraft => Some(json!({ "kind": "plain_draft" })),
        NativeUserFormat::Template {
            template,
            default_aspect_ratio,
        } => {
            let mut m = Map::new();
            m.insert("kind".into(), Value::String("template".into()));
            m.insert("template".into(), Value::String(template.to_owned()));
            if let Some(ar) = default_aspect_ratio {
                m.insert("default_aspect_ratio".into(), Value::String(ar.to_owned()));
            }
            Some(Value::Object(m))
        }
        NativeUserFormat::OptionalAspectPrefix { prefix, sep } => Some(json!({
            "kind": "optional_aspect_prefix",
            "prefix": prefix,
            "sep": sep,
        })),
        NativeUserFormat::MediaHeaderPrefix {
            item_template,
            draft_prefix,
        } => {
            let mut m = Map::new();
            m.insert("kind".into(), Value::String("media_header_prefix".into()));
            m.insert(
                "item_template".into(),
                Value::String(item_template.to_owned()),
            );
            if let Some(prefix) = draft_prefix {
                m.insert("draft_prefix".into(), Value::String(prefix.to_owned()));
            }
            Some(Value::Object(m))
        }
    }
}

fn emit_native_unwrap_json(unwrap: NativeOutputUnwrapSpec) -> Option<Value> {
    match unwrap {
        NativeOutputUnwrapSpec::None => None,
        NativeOutputUnwrapSpec::JsonField(keys) => Some(json!({
            "kind": "json_field",
            "keys": keys,
        })),
        NativeOutputUnwrapSpec::LastJsonObject {
            prompt_keys,
            aspect_key,
            ratio_follow_key,
        } => {
            let mut m = Map::new();
            m.insert("kind".into(), Value::String("last_json_object".into()));
            m.insert("prompt_keys".into(), json!(prompt_keys));
            if let Some(k) = aspect_key {
                m.insert("aspect_key".into(), Value::String(k.to_owned()));
            }
            if let Some(k) = ratio_follow_key {
                m.insert("ratio_follow_key".into(), Value::String(k.to_owned()));
            }
            Some(Value::Object(m))
        }
        NativeOutputUnwrapSpec::Ph3Upsampler => Some(json!({
            "kind": "ph3_upsampler",
        })),
    }
}

/// Recommended inference defaults projected into `GET /v1/guides`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RecommendedDefaultsSpec {
    pub cfg: Option<f64>,
    pub steps: Option<u32>,
    pub megapixels: Option<f64>,
    pub aspect_ratios: &'static [&'static str],
}

/// Prompting discovery metadata and optional native prompt enhancer declared by a model plugin.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PromptingSpec {
    /// The form it reads its prompt in. None: it reads no prompt a person writes.
    pub form: Option<PromptForm>,
    pub edit_first: bool,
    pub capabilities: &'static [&'static str],
    pub styles: &'static [&'static str],
    pub supports_negative: bool,
    pub recommended: Option<RecommendedDefaultsSpec>,
    pub native_rewriter: Option<NativeRewriterSpec>,
}

impl PromptingSpec {
    /// Empty prompting spec for non-prompted utility/vision/LLM packages.
    pub const NONE: Self = Self {
        form: None,
        edit_first: true,
        capabilities: &[],
        styles: &[],
        supports_negative: false,
        recommended: None,
        native_rewriter: None,
    };
}

/// Quantization plan declared on a [`RecipeSpec`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QuantizePlanSpec {
    pub kind: &'static str,
    pub encoding: &'static str,
    pub components: &'static [&'static str],
    pub include: &'static [&'static str],
    pub exclude: &'static [&'static str],
    pub encodings: &'static [(&'static str, &'static str)],
    pub output_precision: Option<&'static str>,
    pub hook: Option<&'static str>,
}

/// One declarative quantization recipe emitted into `recipes[]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecipeSpec {
    pub name: &'static str,
    pub lane: &'static str,
    pub export: &'static str,
    pub fingerprint: &'static str,
    pub calibrate: Option<&'static str>,
    pub model_class: &'static str,
    pub component_use: &'static [(&'static str, &'static [&'static str])],
    pub plan: QuantizePlanSpec,
}

/// Canvas tool declaration (`@app.tool`) for an entrypoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ToolDeclSpec {
    pub label: &'static str,
    pub named: &'static str,
    pub reserved: &'static [&'static str],
    /// Optional explicit Canvas palette category (`"image"`, `"upscale_image"`, `"video"`,
    /// `"upscale_video"`, `"audio"`, `"chat"`, `"text_tool"`, `"timeline"`).
    pub category: Option<&'static str>,
    /// When `true`, omit this tool from the Canvas palette and node switcher (e.g. workflow utilities).
    pub hidden_in_palette: bool,
    /// Relative deterministic fallback priority for `cozy/auto` routing (higher wins ties).
    pub router_priority: i32,
}

/// Weights output declared by a `quantize` entrypoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WeightsOutputSpec {
    pub output_id: &'static str,
    pub max_bytes: Option<u64>,
    pub mime_type: Option<&'static str>,
}

/// Child function call declared by a composed orchestrator entrypoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CallSpec {
    pub package: &'static str,
    pub function: &'static str,
    pub accelerator: Option<bool>,
    pub needs: Option<&'static str>,
    pub gpus: &'static [u32],
    pub models: &'static [SlotSpec],
}

/// Cost estimation formulas (CEL over `request` and `measured(machine)`). `size`: what its time scales with, each in proportion. One
/// named `work` is what a step takes, for a time that grows faster than its pixels. `ms` empty: timed by its runs and rows alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EstimateSpec {
    pub size: &'static [(&'static str, &'static str)],
    pub ms: &'static str,
}

/// Retired wire field that fails loudly with an explicit refusal message.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RetiredFieldSpec {
    pub name: &'static str,
    pub reason: &'static str,
}

impl RetiredFieldSpec {
    #[doc(hidden)]
    pub const __PLACEHOLDER: Self = Self {
        name: "",
        reason: "",
    };
}

/// Wire presence contract for an input field.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum FieldWire {
    #[default]
    Required,
    Optional,
    /// Optional on the wire; omitted means the model chooses its own default.
    Omissible,
}

/// Static wire type of one input field.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FieldType {
    String,
    Bool,
    I64,
    U64,
    F64,
    Prompt,
    AspectRatio,
    ImageFormat,
    Seed,
    StagedMedia(MediaKind),
    List(&'static FieldType),
    MapStringToF64List,
    Json,
}

/// Static validation constraint attached to one input field.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FieldConstraint {
    RangeF64 {
        min: f64,
        max: f64,
    },
    RangeI64 {
        min: i64,
        max: i64,
    },
    GtF64(f64),
    GeF64(f64),
    LeF64(f64),
    GeI64(i64),
    LeI64(i64),
    ChoicesStr(&'static [&'static str]),
    ChoicesI64(&'static [i64]),
    StagedMedia {
        kind: MediaKind,
        max_items: Option<usize>,
    },
    MinLength(usize),
    MaxItems(usize),
}

/// Compile-time representable default value for an input field.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DefaultValue {
    Null,
    Bool(bool),
    I64(i64),
    U64(u64),
    F64(f64),
    Str(&'static str),
    EmptyList,
    EmptyObject,
    EmptyPrompt,
}

impl DefaultValue {
    /// Convert this static default into its canonical JSON wire representation.
    pub fn to_json(self) -> Value {
        match self {
            Self::Null => Value::Null,
            Self::Bool(b) => Value::Bool(b),
            Self::I64(i) => json!(i),
            Self::U64(u) => json!(u),
            Self::F64(f) => json!(f),
            Self::Str(s) => Value::String(s.to_owned()),
            Self::EmptyList => Value::Array(Vec::new()),
            Self::EmptyObject => Value::Object(Map::new()),
            Self::EmptyPrompt => json!({ "text": "", "references": [] }),
        }
    }
}

/// Optional per-variant UI display metadata for a [`crate::ModelChoice`] enum, projected into
/// `cozy.package/1` `extra.options.<value>` (`xs-292`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChoiceOptionSpec {
    pub value: &'static str,
    pub label: Option<&'static str>,
    pub description: Option<&'static str>,
}

/// Static schema descriptor for a single model input field.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InputFieldSpec {
    pub name: &'static str,
    pub aliases: &'static [&'static str],
    pub doc: &'static str,
    pub ty: FieldType,
    pub required: bool,
    pub wire: FieldWire,
    pub default: Option<DefaultValue>,
    pub constraints: &'static [FieldConstraint],
    pub advanced: bool,
    /// Words that a person writes: two changes of them merge by character, where any other string is one of the two.
    pub prose: bool,
    pub hidden: bool,
    /// Pure boolean opt-in for LLM invocation-parameter inference (`#[cozy(inferable)]`, emitted
    /// as `extra.inferable = true` in `cozy.package/1`). Model-specific inference guidance lives
    /// in the model's `PROMPT_GUIDE.md`, never in Rust attributes (`xs-291`).
    pub inferable: bool,
    /// Optional canonical JSON schema override for structured wire types (`EditFrame`, `Control`,
    /// `PromptSpec` with `labels`, `Beat`, `Pickup`, `AskPrompt`, etc.).
    pub type_json: Option<&'static str>,
    /// Optional JSON object fragment merged into `"extra"` (`ratios`, `unit`, `step`, `options`,
    /// `placeholder`, `label`, `spans`, `description`).
    pub extra_json: Option<&'static str>,
    /// Optional per-variant UI display metadata emitted by `#[derive(ModelChoice)]`
    /// (`label` -> `extra.options.<v>.words`, `description` -> `extra.options.<v>.description`).
    pub choice_options: &'static [ChoiceOptionSpec],
}

impl InputFieldSpec {
    #[doc(hidden)]
    pub const __PLACEHOLDER: Self = Self {
        name: "",
        aliases: &[],
        doc: "",
        ty: FieldType::Json,
        required: false,
        wire: FieldWire::Optional,
        default: None,
        constraints: &[],
        advanced: false,
        prose: false,
        hidden: false,
        inferable: false,
        type_json: None,
        extra_json: None,
        choice_options: &[],
    };
}

/// How a function goes on from its own take, so that several goes make a take of any length (`cl-1580`). Without it, a take
/// is as long as one go makes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GoesOnSpec {
    /// The field that says how long, in seconds. Its bounds are what one go makes.
    pub length: &'static str,
    /// The field that takes the take a go goes on from.
    pub pickup: &'static str,
    /// Fields that mean one go's own time: a call with one of them filled in isn't made in several.
    pub alone: &'static [&'static str],
    pub fps: u32,
    /// A go makes `every * n + offset` frames, `least` to `most` of them, those carried into it included.
    pub every: u32,
    pub offset: u32,
    pub least: u32,
    pub most: u32,
    /// The frames carried in from the go before.
    pub carries: u32,
    /// How a go's words are put together from a divided description: `{on}` (how the go before ended, empty in the first), `{look}`,
    /// `{people}`, `{place}`, `{light}`, `{camera}`, `{sound}`, `{music}`, `{happens}` and `{ends}`, each a sentence or empty. A line
    /// whose names all come to nothing gets "N/A".
    pub words: &'static str,
}

/// What a word before a mention asks for (`cl-1912`): in `<Motion:Video1>`, that somebody else makes this clip's movements. A box holds a
/// model, and its words say which function runs: the one that declares this.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorkflowSpec {
    /// As it's shown and written, in any case: `Motion`.
    pub keyword: &'static str,
    /// What comes of it, for a person who hasn't used it and for a language model that chooses.
    pub does: &'static str,
    /// The field that the mentioned file goes into.
    pub field: &'static str,
    /// What may be mentioned with it: `video`, `image`, `character`.
    pub kinds: &'static [&'static str],
    /// The words have to mention one of these beside it. Empty: nothing.
    pub beside: &'static [&'static str],
    /// The settings that come with it, each value as JSON.
    pub sets: &'static [(&'static str, &'static str)],
    /// What the function is told where no language model writes it: `{words}` is what the person wrote, `{on}` what the function calls the
    /// mentioned file (`called`), `{beside}` the pictures and characters beside it. A line whose names come to nothing is left out. Empty:
    /// the person's words as they are.
    pub text: &'static str,
    /// The mentioned file in the words, where the function has it in a field and not by name: `the guide video`.
    pub called: &'static str,
    /// The words of a file of `kinds` begin with it as this model is put on it.
    pub bare: bool,
    /// Works on something finished, whatever model made it: a button there too, and a keyword in any model's box. It's asked for, never guessed.
    pub on_take: bool,
}

impl WorkflowSpec {
    pub const fn new(keyword: &'static str, field: &'static str, kinds: &'static [&'static str], does: &'static str) -> Self {
        Self { keyword, does, field, kinds, beside: &[], sets: &[], text: "", called: "", bare: false, on_take: false }
    }
}

/// Static descriptor for one callable entrypoint exposed by a model plugin.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EntrypointSpec {
    pub name: &'static str,
    pub summary: &'static str,
    pub fields: &'static [InputFieldSpec],
    pub output: OutputKind,
    pub retired_fields: &'static [RetiredFieldSpec],
    pub canvas: Option<CanvasPolicy>,
    /// Optional per-entrypoint slot override; when `None`, inherits `ModelSpec::slots`.
    pub slots: Option<&'static [SlotSpec]>,
    /// Canvas tool declaration (`@app.tool`); `None` for CLI/programmatic-only or internal functions.
    pub tool: Option<ToolDeclSpec>,
    /// Whether this function is internal (callable only by the package's own code).
    pub internal: bool,
    /// Optional accelerator declaration (`Some(false)` for CPU-only orchestrators and `quantize`).
    pub accelerator: Option<bool>,
    /// Callable module name (emitted flat on `cozy.package/1` function object, never inside legacy `invocable`).
    pub module: Option<&'static str>,
    /// Callable export name when different from `name` (e.g. `"quantize_calibrated"`).
    pub export: Option<&'static str>,
    /// Whether calls to this entrypoint are memoizable.
    pub memoize: Option<bool>,
    /// Request keys required for memoization (e.g. `&["seed"]`).
    pub memo_requires: &'static [&'static str],
    /// Optional exact JSON override for `"result"` (for custom result structs or `{"input": "model"}`).
    pub result_json: Option<&'static str>,
    /// Child calls made by a composed entrypoint.
    pub calls: &'static [CallSpec],
    /// Optional CEL cost estimation spec.
    pub estimate: Option<EstimateSpec>,
    /// Optional JSON `"assets"` slot declaration.
    pub assets_json: Option<&'static str>,
    /// Declared weights outputs (for `quantize` entrypoints).
    pub weights_outputs: &'static [WeightsOutputSpec],
    /// Whether to emit `"weights_outputs": []` even when empty (e.g. `qwen4/quantize`).
    pub emit_empty_weights_outputs: bool,
    /// Optional per-entrypoint capability overrides merged over [`ModelSpec::capabilities`].
    pub capabilities: EntrypointCapabilityOverrides,
    /// Optional declarative functional role (`generate`, `edit`, `upscale`, `remove_background`, `face`, `orbit`, `post_process`, `utility`, `llm`).
    pub role: Option<ToolRole>,
    /// Explicitly disable automatic prompt enhancement for this entrypoint.
    pub no_enhance: bool,
    /// Mark this entrypoint as ephemeral / lightweight (e.g. prompt-enhancer/router LLM calls).
    pub ephemeral: bool,
    /// Optional explicit declaration of whether this entrypoint supports instruction-based `<edit:...>` editing.
    pub supports_edit: Option<bool>,
    /// How it makes a take longer than one go.
    pub goes_on: Option<GoesOnSpec>,
    /// Runs for a box of this model whose words ask for nothing else. One function for each kind a package makes.
    pub ordinary: bool,
    pub workflows: &'static [WorkflowSpec],
}

impl EntrypointSpec {
    /// Override the model slots declared by this entrypoint.
    pub const fn with_slots(mut self, slots: &'static [SlotSpec]) -> Self {
        self.slots = Some(slots);
        self
    }

    /// Declare this entrypoint as a canvas tool (`@app.tool`).
    pub const fn with_tool(mut self, label: &'static str, named: &'static str) -> Self {
        self.tool = Some(ToolDeclSpec {
            label,
            named,
            reserved: &[],
            category: None,
            hidden_in_palette: false,
            router_priority: 0,
        });
        self
    }

    /// Declare this entrypoint as a canvas tool with reserved model tags.
    pub const fn with_tool_reserved(
        mut self,
        label: &'static str,
        named: &'static str,
        reserved: &'static [&'static str],
    ) -> Self {
        self.tool = Some(ToolDeclSpec {
            label,
            named,
            reserved,
            category: None,
            hidden_in_palette: false,
            router_priority: 0,
        });
        self
    }

    /// Declare the functional role of this entrypoint (`upscale`, `remove_background`, `edit`, etc.).
    pub const fn with_role(mut self, role: ToolRole) -> Self {
        self.role = Some(role);
        self
    }

    /// Disable automatic prompt enhancement for this entrypoint.
    pub const fn with_no_enhance(mut self, no_enhance: bool) -> Self {
        self.no_enhance = no_enhance;
        self
    }

    /// Mark this entrypoint as ephemeral.
    pub const fn with_ephemeral(mut self, ephemeral: bool) -> Self {
        self.ephemeral = ephemeral;
        self
    }

    /// Explicitly declare whether this entrypoint supports instruction-based `<edit:...>` editing.
    pub const fn with_supports_edit(mut self, supports_edit: bool) -> Self {
        self.supports_edit = Some(supports_edit);
        self
    }

    /// Hide this tool from the Canvas palette and node switcher.
    pub const fn with_hidden_in_palette(mut self, hidden: bool) -> Self {
        if let Some(mut tool) = self.tool {
            tool.hidden_in_palette = hidden;
            self.tool = Some(tool);
        }
        self
    }

    /// Set an explicit Canvas palette category on this tool.
    pub const fn with_tool_category(mut self, category: &'static str) -> Self {
        if let Some(mut tool) = self.tool {
            tool.category = Some(category);
            self.tool = Some(tool);
        }
        self
    }

    /// Set deterministic `cozy/auto` fallback priority on this tool (higher wins ties).
    pub const fn with_router_priority(mut self, priority: i32) -> Self {
        if let Some(mut tool) = self.tool {
            tool.router_priority = priority;
            self.tool = Some(tool);
        }
        self
    }

    /// Mark this entrypoint as internal.
    pub const fn with_internal(mut self, internal: bool) -> Self {
        self.internal = internal;
        self
    }

    /// Set the `accelerator` flag (`false` for CPU-only orchestrators and `quantize`).
    pub const fn with_accelerator(mut self, accelerator: bool) -> Self {
        self.accelerator = Some(accelerator);
        self
    }

    /// Set the callable module name.
    pub const fn with_module(mut self, module: &'static str) -> Self {
        self.module = Some(module);
        self
    }

    /// Set an explicit export name differing from `name`.
    pub const fn with_export(mut self, export: &'static str) -> Self {
        self.export = Some(export);
        self
    }

    /// Set memoization metadata.
    pub const fn with_memoize(mut self, memoize: bool, requires: &'static [&'static str]) -> Self {
        self.memoize = Some(memoize);
        self.memo_requires = requires;
        self
    }

    /// Override the emitted `"result"` JSON object.
    pub const fn with_result_json(mut self, result_json: &'static str) -> Self {
        self.result_json = Some(result_json);
        self
    }

    /// Declare that it goes on from its own take.
    pub const fn with_goes_on(mut self, goes_on: GoesOnSpec) -> Self {
        self.goes_on = Some(goes_on);
        self
    }

    /// Declare that it runs where a box's words ask for nothing else.
    pub const fn with_ordinary(mut self) -> Self {
        self.ordinary = true;
        self
    }

    /// Declare the words before a mention that ask for it.
    pub const fn with_workflows(mut self, workflows: &'static [WorkflowSpec]) -> Self {
        self.workflows = workflows;
        self
    }

    /// Attach composed child calls.
    pub const fn with_calls(mut self, calls: &'static [CallSpec]) -> Self {
        self.calls = calls;
        self
    }

    /// Attach a CEL cost estimate specification.
    pub const fn with_estimate(mut self, estimate: EstimateSpec) -> Self {
        self.estimate = Some(estimate);
        self
    }

    /// Attach an `"assets"` collection schema JSON object.
    pub const fn with_assets_json(mut self, assets_json: &'static str) -> Self {
        self.assets_json = Some(assets_json);
        self
    }

    /// Attach declared `weights_outputs` for a `quantize` entrypoint.
    pub const fn with_weights_outputs(mut self, outputs: &'static [WeightsOutputSpec]) -> Self {
        self.weights_outputs = outputs;
        self.emit_empty_weights_outputs = true;
        self
    }

    /// Override concurrency mode (`Exclusive` vs `Multiplexed`) for this entrypoint.
    pub const fn with_concurrency(mut self, concurrency: ConcurrencyMode) -> Self {
        self.capabilities.concurrency = Some(concurrency);
        self
    }

    /// Mark whether completed outputs of this entrypoint are ephemeral/internal (`cl-1374`).
    pub const fn with_ephemeral_outputs(mut self, ephemeral_outputs: bool) -> Self {
        self.capabilities.ephemeral_outputs = Some(ephemeral_outputs);
        self
    }

    /// Override host-RAM weight demotion support for this entrypoint.
    pub const fn with_supports_host_ram_demotion(mut self, supports: bool) -> Self {
        self.capabilities.supports_host_ram_demotion = Some(supports);
        self
    }

    /// Mark whether this entrypoint supports between-step checkpoint yielding (`cr-497`).
    pub const fn with_step_yieldable(mut self, step_yieldable: bool) -> Self {
        self.capabilities.step_yieldable = Some(step_yieldable);
        self
    }

    /// Override native accelerator backends supported by this entrypoint.
    pub const fn with_backends(mut self, backends: &'static [AcceleratorBackend]) -> Self {
        self.capabilities.backends = Some(backends);
        self
    }

    /// Override minimum activation + workspace VRAM overhead (MiB) above GPU weights.
    pub const fn with_min_activation_vram_mib(mut self, mib: u32) -> Self {
        self.capabilities.min_activation_vram_mib = Some(mib);
        self
    }
}

/// Construct an [`EntrypointSpec`] directly from any `#[derive(ModelInputs)]` type so input
/// schemas are declared once and never duplicated across model crates and manifests.
pub const fn entrypoint_spec<T: ModelInputs>(output: OutputKind) -> EntrypointSpec {
    EntrypointSpec {
        name: T::ENTRYPOINT,
        summary: T::SUMMARY,
        fields: T::FIELDS,
        output,
        retired_fields: T::RETIRED_FIELDS,
        canvas: T::CANVAS,
        slots: None,
        tool: None,
        internal: false,
        accelerator: None,
        module: None,
        export: None,
        memoize: None,
        memo_requires: &[],
        result_json: None,
        calls: &[],
        estimate: None,
        assets_json: None,
        weights_outputs: &[],
        emit_empty_weights_outputs: false,
        capabilities: EntrypointCapabilityOverrides::NONE,
        role: None,
        no_enhance: false,
        ephemeral: false,
        supports_edit: None,
        goes_on: None,
        ordinary: false,
        workflows: &[],
    }
}

/// Single-source-of-truth specification for a Cozy model plugin.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ModelSpec {
    pub id: &'static str,
    pub aliases: &'static [&'static str],
    pub title: &'static str,
    pub summary: &'static str,
    pub runtime: RuntimeKind,
    /// Optional explicit runtime family name (`"flux2"`, `"llm"`, `"fibo-2"`, `"bi-ref-net"`).
    /// When empty, [`Self::family_name`] falls back to `id` without any `org/` prefix.
    pub family: &'static str,
    /// Executor application entrypoint (`"flux_2:app"`, `"h3:app"`, `"qwen4:app"`).
    pub application: &'static str,
    pub entrypoints: &'static [EntrypointSpec],
    pub slots: &'static [SlotSpec],
    pub parallel_degrees: &'static [usize],
    pub canvas: Option<CanvasPolicy>,
    pub prompting: PromptingSpec,
    /// Plain-text Markdown prompting style guide (`PROMPT_GUIDE.md`) emitted into `cozy.package/1`
    /// JSON (`prompt_guide`) for Qwen-4 prompt enhancement (`cl-1454`).
    pub prompt_guide: Option<&'static str>,
    /// Declarative quantization recipes emitted into `cozy.package/1` JSON.
    pub recipes: &'static [RecipeSpec],
    pub retired_fields: &'static [RetiredFieldSpec],
    /// Package-level runtime & scheduling capabilities inherited by all entrypoints unless
    /// overridden on [`EntrypointSpec::capabilities`].
    pub capabilities: EntrypointCapabilities,
}

impl ModelSpec {
    /// Canonical `org/name` package identifier (`_/...` when `id` omits an org prefix).
    pub fn canonical_package_name(&self) -> String {
        if self.id.contains('/') {
            self.id.to_owned()
        } else {
            format!("_/{}", self.id)
        }
    }

    /// Short builtin family identifier without any `org/` prefix.
    pub fn family_name(&self) -> &str {
        if !self.family.is_empty() {
            self.family
        } else {
            self.id.split_once('/').map_or(self.id, |(_, name)| name)
        }
    }

    /// Look up an entrypoint specification by name.
    pub fn entrypoint(&self, name: &str) -> Option<&EntrypointSpec> {
        self.entrypoints.iter().find(|ep| ep.name == name)
    }

    /// Resolve the merged [`EntrypointCapabilities`] for `entrypoint_name` (or package defaults
    /// when `entrypoint_name` is empty or unlisted).
    pub fn entrypoint_capabilities(&self, entrypoint_name: &str) -> EntrypointCapabilities {
        let ep_name = entrypoint_name.trim();
        let resolved = if ep_name.is_empty() {
            self.entrypoints.first()
        } else {
            self.entrypoint(ep_name)
        };
        match resolved {
            Some(ep) => ep.capabilities.apply_to(self.capabilities),
            None => self.capabilities,
        }
    }

    /// Whether this model declares an LLM text-encoder slot or bundled `"text_encoder"` component
    /// (excluding standalone `RuntimeKind::NativeLlm` packages and dual-CLIP UNet packages).
    pub fn uses_llm_text_encoder(&self) -> bool {
        if self.runtime == RuntimeKind::NativeLlm {
            return false;
        }
        let check_slot = |s: &SlotSpec| {
            if s.kind == SlotKind::TextEncoder {
                return true;
            }
            let has_te_comp = s.components.contains(&"text_encoder")
                || s.component_use
                    .iter()
                    .any(|(_, comps)| comps.contains(&"text_encoder"));
            let is_clip_unet = s.components.contains(&"unet")
                || s.component_use
                    .iter()
                    .any(|(_, comps)| comps.contains(&"unet"));
            has_te_comp && !is_clip_unet
        };
        self.slots.iter().any(check_slot)
            || self
                .entrypoints
                .iter()
                .filter_map(|ep| ep.slots)
                .any(|slots| slots.iter().any(check_slot))
    }

    /// Whether `query` matches this model's canonical `id` (with or without `_/`) or any alias.
    pub fn matches_id(&self, query: &str) -> bool {
        let q = query.trim();
        let q = q.split('@').next().unwrap_or(q).trim();
        if q.is_empty() {
            return false;
        }
        let q_short = q.strip_prefix("_/").unwrap_or(q);
        let id_short = self.id.strip_prefix("_/").unwrap_or(self.id);
        if q.eq_ignore_ascii_case(self.id) || q_short.eq_ignore_ascii_case(id_short) {
            return true;
        }
        self.aliases.iter().any(|&alias| {
            let alias_short = alias.strip_prefix("_/").unwrap_or(alias);
            q.eq_ignore_ascii_case(alias) || q_short.eq_ignore_ascii_case(alias_short)
        })
    }

    /// Fail loudly if `field` is retired at either package scope or entrypoint scope.
    pub fn check_retired_field(
        &self,
        entrypoint: Option<&str>,
        field: &str,
    ) -> Result<(), SchemaError> {
        if let Some(ep) = entrypoint.and_then(|name| self.entrypoint(name))
            && let Some(ret) = ep.retired_fields.iter().find(|r| r.name == field)
        {
            return Err(SchemaError::RetiredField {
                entrypoint: ep.name,
                field: ret.name.to_owned(),
                reason: ret.reason.to_owned(),
            });
        }
        if let Some(ret) = self.retired_fields.iter().find(|r| r.name == field) {
            return Err(SchemaError::RetiredField {
                entrypoint: entrypoint
                    .and_then(|n| self.entrypoint(n).map(|ep| ep.name))
                    .unwrap_or(self.id),
                field: ret.name.to_owned(),
                reason: ret.reason.to_owned(),
            });
        }
        Ok(())
    }

    /// Emit a canonical `cozy.package/1` manifest JSON document (zero legacy
    /// `cozy.package.interface/1` keys or `invocable` blocks), without a `release`: a built-in has
    /// Cozy's, which `api::builtins` adds.
    pub fn to_package_manifest_json(&self) -> Value {
        let mut root = Map::new();
        root.insert("format".into(), Value::String(PACKAGE_FORMAT.to_owned()));
        root.insert(
            "package".into(),
            Value::String(self.canonical_package_name()),
        );
        root.insert("cozy".into(), Value::String(DEFAULT_COZY_REQ.to_owned()));
        root.insert(
            "family".into(),
            Value::String(self.family_name().to_owned()),
        );
        root.insert("summary".into(), Value::String(self.summary.to_owned()));

        let functions: Vec<Value> = self
            .entrypoints
            .iter()
            .map(|ep| self.emit_function_json(ep))
            .collect();
        root.insert("functions".into(), Value::Array(functions));

        if let Some(prompting) = self.emit_prompting_json() {
            root.insert("prompting".into(), prompting);
        }

        if let Some(guide) = self.prompt_guide.map(str::trim).filter(|g| !g.is_empty()) {
            root.insert("prompt_guide".into(), Value::String(guide.to_owned()));
        }

        if !self.recipes.is_empty() {
            let recipes: Vec<Value> = self.recipes.iter().map(emit_recipe_json).collect();
            root.insert("recipes".into(), Value::Array(recipes));
        }

        if !self.retired_fields.is_empty() {
            let mut retired = Map::new();
            for item in self.retired_fields {
                retired.insert(item.name.to_owned(), Value::String(item.reason.to_owned()));
            }
            root.insert("retired_fields".into(), Value::Object(retired));
        }

        Value::Object(root)
    }

    fn emit_function_json(&self, ep: &EntrypointSpec) -> Value {
        let mut func = Map::new();
        func.insert("name".into(), Value::String(ep.name.to_owned()));
        if !ep.summary.is_empty() {
            func.insert("description".into(), Value::String(ep.summary.to_owned()));
        }
        if ep.internal {
            func.insert("internal".into(), Value::Bool(true));
        }
        if let Some(acc) = ep.accelerator {
            func.insert("accelerator".into(), Value::Bool(acc));
        }
        if let Some(module) = ep.module {
            func.insert("module".into(), Value::String(module.to_owned()));
            func.insert(
                "export".into(),
                Value::String(ep.export.unwrap_or(ep.name).to_owned()),
            );
        } else if let Some(export) = ep.export {
            func.insert("export".into(), Value::String(export.to_owned()));
        }
        if let Some(memoize) = ep.memoize {
            func.insert("memoize".into(), Value::Bool(memoize));
        }
        if !ep.memo_requires.is_empty() {
            func.insert("memo_requires".into(), json!(ep.memo_requires));
        }

        let is_quantize = !ep.weights_outputs.is_empty() || ep.emit_empty_weights_outputs;
        let effective_role = ep
            .role
            .or_else(|| is_quantize.then_some(ToolRole::Utility))
            .or_else(|| (self.runtime == RuntimeKind::NativeLlm).then_some(ToolRole::Llm));
        if let Some(role) = effective_role {
            func.insert("role".into(), Value::String(role.as_str().to_owned()));
        }
        let no_enhance = ep.no_enhance
            || self.runtime == RuntimeKind::NativeLlm
            || matches!(
                effective_role,
                Some(
                    ToolRole::Llm
                        | ToolRole::Utility
                        | ToolRole::Upscale
                        | ToolRole::RemoveBackground
                        | ToolRole::Face
                        | ToolRole::Orbit
                        | ToolRole::PostProcess
                )
            );
        if no_enhance {
            func.insert("no_enhance".into(), Value::Bool(true));
        }
        if ep.ephemeral {
            func.insert("ephemeral".into(), Value::Bool(true));
        }
        if let Some(supports_edit) = ep.supports_edit {
            func.insert("supports_edit".into(), Value::Bool(supports_edit));
        }

        if let Some(goes) = ep.goes_on {
            func.insert("goes_on".into(), json!({
                "length": goes.length, "pickup": goes.pickup, "alone": goes.alone, "fps": goes.fps, "every": goes.every,
                "offset": goes.offset, "least": goes.least, "most": goes.most, "carries": goes.carries, "words": goes.words,
            }));
        }

        if ep.ordinary {
            func.insert("ordinary".into(), Value::Bool(true));
        }
        if !ep.workflows.is_empty() {
            let workflows = ep.workflows.iter().map(|flow| {
                let sets: Map<String, Value> = flow.sets.iter()
                    .map(|(field, value)| ((*field).to_owned(), serde_json::from_str(value).expect("a workflow's setting is JSON")))
                    .collect();
                let mut said = json!({"keyword": flow.keyword, "does": flow.does, "field": flow.field, "kinds": flow.kinds});
                let more = said.as_object_mut().expect("an object");
                if !flow.beside.is_empty() { more.insert("beside".into(), json!(flow.beside)); }
                if !sets.is_empty() { more.insert("sets".into(), Value::Object(sets)); }
                for (name, said) in [("text", flow.text), ("called", flow.called)] {
                    if !said.is_empty() { more.insert(name.into(), json!(said)); }
                }
                for (name, said) in [("bare", flow.bare), ("on_take", flow.on_take)] {
                    if said { more.insert(name.into(), json!(true)); }
                }
                said
            });
            func.insert("workflows".into(), workflows.collect());
        }

        let slots = ep.slots.unwrap_or(self.slots);
        let models: Vec<Value> = slots
            .iter()
            .map(|slot| emit_slot_json(ep.name, slot))
            .collect();
        func.insert("models".into(), Value::Array(models));

        let has_prompt_field = ep
            .fields
            .iter()
            .any(|f| matches!(f.ty, FieldType::Prompt { .. }) || f.name == "prompt");
        if !ep.internal
            && has_prompt_field
            && (self.prompting.form.is_some()
                || self.prompting.native_rewriter.is_some()
                || !self.prompting.capabilities.is_empty())
        {
            func.insert("prompting".into(), Value::String("default".to_owned()));
        }

        let req_fields: Vec<Value> = ep.fields.iter().map(|f| self.emit_field_json(f)).collect();
        func.insert("request".into(), json!({ "fields": req_fields }));

        let result = match ep.result_json {
            Some(raw) => serde_json::from_str(raw).expect("valid static result_json"),
            None => emit_result_json(ep.output),
        };
        func.insert("result".into(), result);

        if !ep.retired_fields.is_empty() {
            let mut retired = Map::new();
            for item in ep.retired_fields {
                retired.insert(item.name.to_owned(), Value::String(item.reason.to_owned()));
            }
            func.insert("retired_fields".into(), Value::Object(retired));
        }

        if ep.accelerator != Some(false)
            && let Some(canvas) = ep.canvas.or(self.canvas)
        {
            func.insert(
                "canvas".into(),
                json!({
                    "grid": canvas.grid,
                    "min_side": canvas.min_side,
                    "max_side": canvas.max_side,
                    "max_mp": canvas.max_mp,
                    "default_mp": canvas.default_mp,
                }),
            );
        }

        if ep.accelerator != Some(false) && !self.parallel_degrees.is_empty() {
            func.insert("parallel_degrees".into(), json!(self.parallel_degrees));
        }

        let effective_caps = ep.capabilities.apply_to(self.capabilities);
        if effective_caps != EntrypointCapabilities::DEFAULT {
            func.insert("capabilities".into(), effective_caps.to_json());
        }

        if let Some(tool) = ep.tool {
            let mut t = Map::new();
            t.insert("label".into(), Value::String(tool.label.to_owned()));
            t.insert("named".into(), Value::String(tool.named.to_owned()));
            if !tool.reserved.is_empty() {
                t.insert("reserved".into(), json!(tool.reserved));
            }
            if let Some(category) = tool.category {
                t.insert("category".into(), Value::String(category.to_owned()));
            }
            if tool.hidden_in_palette {
                t.insert("hidden_in_palette".into(), Value::Bool(true));
            }
            if tool.router_priority != 0 {
                t.insert("router_priority".into(), json!(tool.router_priority));
            }
            func.insert("tool".into(), Value::Object(t));
        }

        if !ep.calls.is_empty() {
            let calls: Vec<Value> = ep.calls.iter().map(emit_call_json).collect();
            func.insert("calls".into(), Value::Array(calls));
        }

        if let Some(est) = ep.estimate {
            let mut size = Map::new();
            for &(k, v) in est.size {
                size.insert(k.to_owned(), Value::String(v.to_owned()));
            }
            let mut estimate = Map::from_iter([("size".to_owned(), Value::Object(size))]);
            if !est.ms.is_empty() {
                estimate.insert("ms".into(), est.ms.into());
            }
            func.insert("estimate".into(), Value::Object(estimate));
        }

        if let Some(raw_assets) = ep.assets_json {
            let assets: Value = serde_json::from_str(raw_assets).expect("valid static assets_json");
            func.insert("assets".into(), assets);
        }

        if !ep.weights_outputs.is_empty() || ep.emit_empty_weights_outputs {
            let outputs: Vec<Value> = ep
                .weights_outputs
                .iter()
                .map(|w| {
                    let mut m = Map::new();
                    m.insert("output_id".into(), Value::String(w.output_id.to_owned()));
                    if let Some(max_bytes) = w.max_bytes {
                        m.insert("max_bytes".into(), json!(max_bytes));
                    }
                    if let Some(mime_type) = w.mime_type {
                        m.insert("mime_type".into(), Value::String(mime_type.to_owned()));
                    }
                    Value::Object(m)
                })
                .collect();
            func.insert("weights_outputs".into(), Value::Array(outputs));
        }

        Value::Object(func)
    }

    fn emit_field_json(&self, f: &InputFieldSpec) -> Value {
        let mut obj = Map::new();
        obj.insert("name".into(), Value::String(f.name.to_owned()));

        let wire_type = if let Some(raw_ty) = f.type_json {
            serde_json::from_str(raw_ty).expect("valid static type_json")
        } else {
            let base_type = emit_field_type_json(f, self.prompting.edit_first);
            let nullable = f.wire == FieldWire::Omissible
                || (!f.required && matches!(f.default, Some(DefaultValue::Null)));
            if nullable {
                json!({ "union": ["null", base_type] })
            } else {
                base_type
            }
        };
        obj.insert("type".into(), wire_type);

        match f.wire {
            FieldWire::Omissible => {
                obj.insert("wire".into(), Value::String("omissible".to_owned()));
            }
            FieldWire::Optional => {
                obj.insert("wire".into(), Value::String("optional".to_owned()));
                if let Some(default) = f.default {
                    obj.insert("default".into(), default.to_json());
                }
            }
            FieldWire::Required => {
                if !f.required {
                    obj.insert("wire".into(), Value::String("optional".to_owned()));
                }
                if let Some(default) = f.default {
                    obj.insert("default".into(), default.to_json());
                }
            }
        }

        let mut constraints = Map::new();
        for c in f.constraints {
            match *c {
                FieldConstraint::RangeF64 { min, max } => {
                    constraints.insert("ge".into(), json!(min));
                    constraints.insert("le".into(), json!(max));
                }
                FieldConstraint::RangeI64 { min, max } => {
                    constraints.insert("ge".into(), json!(min));
                    constraints.insert("le".into(), json!(max));
                }
                FieldConstraint::GtF64(v) => {
                    constraints.insert("gt".into(), json!(v));
                }
                FieldConstraint::GeF64(v) => {
                    constraints.insert("ge".into(), json!(v));
                }
                FieldConstraint::LeF64(v) => {
                    constraints.insert("le".into(), json!(v));
                }
                FieldConstraint::GeI64(v) => {
                    constraints.insert("ge".into(), json!(v));
                }
                FieldConstraint::LeI64(v) => {
                    constraints.insert("le".into(), json!(v));
                }
                FieldConstraint::MinLength(n) => {
                    constraints.insert("min_length".into(), json!(n));
                }
                FieldConstraint::MaxItems(n) => {
                    constraints.insert("max_length".into(), json!(n));
                }
                FieldConstraint::StagedMedia {
                    max_items: Some(n), ..
                } => {
                    constraints.insert("max_length".into(), json!(n));
                }
                FieldConstraint::StagedMedia {
                    max_items: None, ..
                }
                | FieldConstraint::ChoicesStr(_)
                | FieldConstraint::ChoicesI64(_) => {}
            }
        }
        if !constraints.is_empty() {
            obj.insert("constraints".into(), Value::Object(constraints));
        }

        let mut extra = Map::new();
        if !f.choice_options.is_empty() {
            let mut opts = Map::new();
            for opt in f.choice_options {
                let mut entry = Map::new();
                if let Some(label) = opt.label {
                    entry.insert("words".into(), Value::String(label.to_owned()));
                }
                if let Some(desc) = opt.description {
                    entry.insert("description".into(), Value::String(desc.to_owned()));
                }
                if !entry.is_empty() {
                    opts.insert(opt.value.to_owned(), Value::Object(entry));
                }
            }
            if !opts.is_empty() {
                extra.insert("options".into(), Value::Object(opts));
            }
        }
        if let Some(raw_extra) = f.extra_json {
            let parsed: Value = serde_json::from_str(raw_extra).expect("valid static extra_json");
            if let Value::Object(map) = parsed {
                for (k, v) in map {
                    if k == "options"
                        && let Some(Value::Object(existing_opts)) = extra.get_mut("options")
                        && let Value::Object(override_opts) = v
                    {
                        for (opt_key, opt_val) in override_opts {
                            match (existing_opts.get_mut(&opt_key), opt_val) {
                                (
                                    Some(Value::Object(existing_entry)),
                                    Value::Object(override_entry),
                                ) => {
                                    for (sub_k, sub_v) in override_entry {
                                        existing_entry.insert(sub_k, sub_v);
                                    }
                                }
                                (_, other) => {
                                    existing_opts.insert(opt_key, other);
                                }
                            }
                        }
                    } else {
                        extra.insert(k, v);
                    }
                }
            }
        }
        if f.advanced {
            extra.insert("advanced".into(), Value::Bool(true));
        }
        if f.prose {
            extra.insert("prose".into(), Value::Bool(true));
        }
        if f.hidden {
            extra.insert("hidden".into(), Value::Bool(true));
        }
        if f.inferable {
            extra.insert("inferable".into(), Value::Bool(true));
        }
        if !f.doc.is_empty() {
            extra.insert("doc".into(), Value::String(f.doc.to_owned()));
        }
        if !f.aliases.is_empty() {
            extra.insert("aliases".into(), json!(f.aliases));
        }
        if !extra.is_empty() {
            obj.insert("extra".into(), Value::Object(extra));
        }

        Value::Object(obj)
    }

    fn emit_prompting_json(&self) -> Option<Value> {
        if self.prompting.form.is_none()
            && self.prompting.native_rewriter.is_none()
            && self.prompting.capabilities.is_empty()
        {
            return None;
        }

        let dialect = self.prompting.form.unwrap_or(PromptForm::Words).dialect();
        // Keep `rules` as a concise single-line summary for catalog/discovery listings (`cozy explain
        // --catalog`); the full Markdown prompting guide lives solely in top-level `prompt_guide`
        // (`PROMPT_GUIDE.md`) without duplicating 4–5 KiB per package manifest.
        let rules = if !self.summary.trim().is_empty() {
            self.summary.trim().to_owned()
        } else {
            format!("Follow the {dialect} prompting dialect for {}.", self.title)
        };

        let mut profile = Map::new();
        profile.insert("dialect".into(), Value::String(dialect.to_owned()));
        if !self.summary.trim().is_empty() {
            profile.insert("summary".into(), Value::String(self.summary.to_owned()));
        }
        if !self.prompting.capabilities.is_empty() {
            profile.insert("capabilities".into(), json!(self.prompting.capabilities));
        }
        if !self.prompting.styles.is_empty() {
            profile.insert("styles".into(), json!(self.prompting.styles));
        }
        profile.insert("rules".into(), Value::String(rules));
        profile.insert(
            "supports_negative_prompt".into(),
            Value::Bool(self.prompting.supports_negative),
        );

        if let Some(rec) = self.prompting.recommended {
            let mut r = Map::new();
            if let Some(cfg) = rec.cfg {
                r.insert("cfg".into(), json!(cfg));
            }
            if let Some(steps) = rec.steps {
                r.insert("steps".into(), json!(steps));
            }
            if let Some(mp) = rec.megapixels {
                r.insert("megapixels".into(), json!(mp));
            }
            if !rec.aspect_ratios.is_empty() {
                r.insert("aspect_ratios".into(), json!(rec.aspect_ratios));
            }
            profile.insert("recommended".into(), Value::Object(r));
        }

        if let Some(rewriter) = self.prompting.native_rewriter {
            profile.insert("native_rewriter".into(), rewriter.to_json());
        }

        Some(json!({
            "default": {
                "default": Value::Object(profile),
            }
        }))
    }
}

fn emit_slot_json(fn_name: &str, slot: &SlotSpec) -> Value {
    let mut m = Map::new();
    m.insert("slot".into(), Value::String(slot.name.to_owned()));
    m.insert(
        "path".into(),
        Value::String(format!("{fn_name}.models.{}", slot.name)),
    );
    m.insert(
        "class".into(),
        Value::String(slot.class.unwrap_or(slot.kind.as_str()).to_owned()),
    );
    m.insert("required".into(), Value::Bool(slot.required));
    if !slot.required {
        m.insert("on_demand".into(), Value::Bool(true));
    }
    if let Some(default_ref) = slot.default_ref {
        m.insert("default".into(), Value::String(default_ref.to_owned()));
    }
    if !slot.components.is_empty() {
        m.insert("components".into(), json!(slot.components));
    }
    if !slot.component_use.is_empty() {
        let mut cu = Map::new();
        for &(method, comps) in slot.component_use {
            cu.insert(method.to_owned(), json!(comps));
        }
        m.insert("component_use".into(), Value::Object(cu));
    }
    if let Some(loras) = slot.loras {
        m.insert("loras".into(), json!(loras));
    } else if !slot.weights {
        let loras = match slot.lora_target {
            Some(target) => vec![Value::String(target.to_owned())],
            None => Vec::new(),
        };
        m.insert("loras".into(), Value::Array(loras));
    }
    if let Some(needs) = slot.needs {
        m.insert("needs".into(), Value::String(needs.to_owned()));
    }
    if slot.weights {
        m.insert("weights".into(), Value::Bool(true));
    }
    if let Some(phase) = slot.phase {
        m.insert("phase".into(), Value::String(phase.to_owned()));
    }
    if let Some(min_bits) = slot.min_bits {
        m.insert("min_bits".into(), json!(min_bits));
    }
    if let Some(encoded_leaves) = slot.encoded_leaves {
        m.insert(
            "encoded_leaves".into(),
            Value::String(encoded_leaves.to_owned()),
        );
    }
    if !slot.archs.is_empty() {
        let archs = slot.archs.iter().map(|&(component, archs)| (component.to_owned(), json!(archs)));
        m.insert("archs".into(), Value::Object(archs.collect()));
    }
    if !slot.placeable.is_empty() {
        m.insert("placeable".into(), json!(slot.placeable));
    }
    if let Some(label) = slot.label {
        m.insert("label".into(), Value::String(label.to_owned()));
    }
    if let Some(primary) = slot.primary {
        m.insert("primary".into(), Value::Bool(primary));
    }
    if slot.hidden {
        m.insert("hidden".into(), Value::Bool(true));
    }
    if !slot.incompatible_models.is_empty() {
        m.insert(
            "incompatible_models".into(),
            json!(slot.incompatible_models),
        );
    }
    if let Some(visible_when) = slot.visible_when {
        m.insert(
            "visible_when".into(),
            Value::String(visible_when.to_owned()),
        );
    }
    Value::Object(m)
}

fn emit_call_json(call: &CallSpec) -> Value {
    let mut m = Map::new();
    m.insert("package".into(), Value::String(call.package.to_owned()));
    m.insert("function".into(), Value::String(call.function.to_owned()));
    if let Some(acc) = call.accelerator {
        m.insert("accelerator".into(), Value::Bool(acc));
    }
    if let Some(needs) = call.needs {
        m.insert("needs".into(), Value::String(needs.to_owned()));
    }
    if !call.gpus.is_empty() {
        m.insert("gpus".into(), json!(call.gpus));
    }
    if !call.models.is_empty() {
        let models: Vec<Value> = call
            .models
            .iter()
            .map(|slot| emit_slot_json(call.function, slot))
            .collect();
        m.insert("models".into(), Value::Array(models));
    }
    Value::Object(m)
}

fn emit_recipe_json(recipe: &RecipeSpec) -> Value {
    let mut m = Map::new();
    m.insert("name".into(), Value::String(recipe.name.to_owned()));
    m.insert("lane".into(), Value::String(recipe.lane.to_owned()));
    m.insert("export".into(), Value::String(recipe.export.to_owned()));
    m.insert(
        "fingerprint".into(),
        Value::String(recipe.fingerprint.to_owned()),
    );
    if let Some(cal) = recipe.calibrate {
        m.insert("calibrate".into(), Value::String(cal.to_owned()));
    }

    let mut cu = Map::new();
    for &(method, comps) in recipe.component_use {
        cu.insert(method.to_owned(), json!(comps));
    }
    m.insert(
        "model".into(),
        json!({
            "class": recipe.model_class,
            "component_use": Value::Object(cu),
        }),
    );

    let mut plan = Map::new();
    plan.insert("kind".into(), Value::String(recipe.plan.kind.to_owned()));
    plan.insert(
        "encoding".into(),
        Value::String(recipe.plan.encoding.to_owned()),
    );
    plan.insert("components".into(), json!(recipe.plan.components));
    if !recipe.plan.include.is_empty() {
        plan.insert("include".into(), json!(recipe.plan.include));
    }
    if !recipe.plan.exclude.is_empty() {
        plan.insert("exclude".into(), json!(recipe.plan.exclude));
    }
    if !recipe.plan.encodings.is_empty() {
        let encs: Vec<Value> = recipe
            .plan
            .encodings
            .iter()
            .map(|&(pattern, encoding)| {
                json!({
                    "pattern": pattern,
                    "encoding": encoding,
                })
            })
            .collect();
        plan.insert("encodings".into(), Value::Array(encs));
    }
    if let Some(op) = recipe.plan.output_precision {
        plan.insert("output_precision".into(), Value::String(op.to_owned()));
    }
    if let Some(hook) = recipe.plan.hook {
        plan.insert("hook".into(), Value::String(hook.to_owned()));
    }
    m.insert("plan".into(), Value::Object(plan));
    Value::Object(m)
}

fn emit_field_type_json(f: &InputFieldSpec, edit_first: bool) -> Value {
    for c in f.constraints {
        match (*c, f.ty) {
            (FieldConstraint::ChoicesStr(choices), FieldType::String) => {
                return json!({ "literal": choices });
            }
            (FieldConstraint::ChoicesStr(choices), FieldType::List(inner))
                if matches!(*inner, FieldType::String) =>
            {
                return json!({ "list": { "literal": choices } });
            }
            (FieldConstraint::ChoicesI64(choices), FieldType::I64 | FieldType::U64) => {
                return json!({ "literal": choices });
            }
            (FieldConstraint::ChoicesI64(choices), FieldType::List(inner))
                if matches!(*inner, FieldType::I64 | FieldType::U64) =>
            {
                return json!({ "list": { "literal": choices } });
            }
            _ => {}
        }
    }

    if f.name == "seed" && matches!(f.ty, FieldType::I64 | FieldType::U64) {
        return json!({ "input": "seed" });
    }

    emit_raw_field_type(f.ty, f.constraints, edit_first)
}

fn emit_raw_field_type(ty: FieldType, constraints: &[FieldConstraint], edit_first: bool) -> Value {
    match ty {
        FieldType::String => Value::String("str".to_owned()),
        FieldType::Bool => Value::String("bool".to_owned()),
        FieldType::I64 | FieldType::U64 => Value::String("int".to_owned()),
        FieldType::F64 => Value::String("float".to_owned()),
        FieldType::Prompt => {
            let mut kinds = Vec::new();
            let mut max_items = None;
            for c in constraints {
                match *c {
                    FieldConstraint::StagedMedia { kind, max_items: m } => {
                        let s = kind.as_str();
                        if !kinds.contains(&s) {
                            kinds.push(s);
                        }
                        if m.is_some() {
                            max_items = m;
                        }
                    }
                    FieldConstraint::MaxItems(n) => max_items = Some(n),
                    _ => {}
                }
            }
            let mut prompt_obj = Map::new();
            prompt_obj.insert("kinds".into(), json!(kinds));
            if let Some(m) = max_items {
                prompt_obj.insert("max".into(), json!(m));
            }
            prompt_obj.insert("promote_edit_to_front".into(), Value::Bool(edit_first));
            json!({ "prompt": Value::Object(prompt_obj) })
        }
        FieldType::AspectRatio => json!({ "input": "aspect_ratio" }),
        FieldType::ImageFormat => json!({ "literal": ["png", "webp", "jpeg"] }),
        FieldType::Seed => json!({ "input": "seed" }),
        FieldType::StagedMedia(kind) => json!({ "asset": kind.as_str() }),
        FieldType::List(inner) => {
            json!({ "list": emit_raw_field_type(*inner, &[], edit_first) })
        }
        FieldType::MapStringToF64List => {
            json!({ "map": { "key": "str", "value": { "list": "float" } } })
        }
        FieldType::Json => Value::String("json".to_owned()),
    }
}

fn emit_result_json(output: OutputKind) -> Value {
    match output {
        OutputKind::Image => json!({
            "fields": [
                {
                    "asset_bound": {
                        "max_bytes": 1_099_511_627_776u64,
                        "max_decoded_bytes": 268_435_456u64,
                        "media_types": ["image/png", "image/webp"]
                    },
                    "name": "image",
                    "type": { "asset": "image" }
                },
                { "name": "width", "type": "int" },
                { "name": "height", "type": "int" },
                { "name": "seed", "type": "int" },
                { "name": "prompt", "type": "str" }
            ]
        }),
        OutputKind::Video => json!({
            "fields": [
                {
                    "asset_bound": {
                        "max_bytes": 1_099_511_627_776u64,
                        "media_types": ["video/mp4"]
                    },
                    "name": "video",
                    "type": { "asset": "video" }
                },
                { "name": "width", "type": "int" },
                { "name": "height", "type": "int" },
                { "name": "fps", "type": "float" },
                { "name": "frame_count", "type": "int" },
                { "name": "seed", "type": "int" },
                { "name": "prompt", "type": "str" }
            ]
        }),
        OutputKind::Audio => json!({
            "fields": [
                { "name": "audio", "type": { "asset": "audio" } },
                { "name": "sample_rate", "type": "int" },
                { "name": "channels", "type": "int" },
                { "name": "duration_s", "type": "float" },
                { "name": "seed", "type": "int" },
                { "name": "prompt", "type": "str" }
            ]
        }),
        OutputKind::Text => json!({
            "fields": [
                { "name": "text", "type": "str" }
            ]
        }),
        OutputKind::Multi => json!({
            "fields": [
                { "name": "artifacts", "type": { "list": { "asset": "file" } } }
            ]
        }),
    }
}

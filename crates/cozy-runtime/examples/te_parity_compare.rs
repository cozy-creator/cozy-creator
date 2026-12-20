//! Real-GPU (or CPU) side-by-side text-encoder parity CLI comparing native in-process
//! [`qwen_lm::NativeTextEncoderService`] against [`cozy_runtime::plugin_host::LlmClientTextEncoder`]
//! (`cozy-llama`) sequentially on the exact same [`strassen_model::TextEncodeRequest`] (`cr-418`).

#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use clap::Parser;
use cozy_runtime::llm_client::LlmClientConfig;
use cozy_runtime::plugin_host::LlmClientTextEncoder;
use cozy_runtime::plugin_host::native_te_adapter::{
    normalize_native_output_for_plugin, te_parity_diff,
};
use qwen_lm::te_service::DEFAULT_MEDIA_MARKER;
use qwen_lm::{ChatTemplateMode, NativeTextEncoderConfig, NativeTextEncoderService};
#[cfg(not(feature = "cuda"))]
use strassen::SmArch;
use strassen::engine::Engine;
#[cfg(feature = "cuda")]
use strassen::engine::EngineConfig;
use strassen_model::{
    TextEncodeRefMedia, TextEncodeRequest, TextEncodeRgbImage, TextEncoderService,
};
use tensorfs::store::{Checkpoint, ReadOnlyStore};

#[derive(Debug, Parser)]
#[command(name = "te_parity_compare", about = "Side-by-side native TE vs cozy-llama parity CLI")]
struct Args {
    /// TensorFS checkpoint dir/file or `<store_root>::<sha256|ref[@ver][:lane]>` spec.
    #[arg(long)] checkpoint: Option<String>,
    /// Standalone `.gguf` text-encoder file path.
    #[arg(long)] gguf: Option<PathBuf>,
    /// Optional component name inside a `.cozytensors` checkpoint (e.g. `text_encoder`).
    #[arg(long)] component: Option<String>,
    /// Path to the `cozy-llama` binary.
    #[arg(long, default_value = "/usr/local/bin/cozy-llama")] llm_bin: PathBuf,
    /// Path to the Strassen CUDA kernel sidecar shared library.
    #[arg(long, default_value = "/usr/local/lib/cozy/strassen/libstrassen_kernels_sm120.so")] sidecar: PathBuf,
    /// Prompt text to encode.
    #[arg(long)] prompt: String,
    /// Optional comma-separated layer indices (e.g. `-2,-1` or `10,20,30`).
    #[arg(long, allow_hyphen_values = true)] layer_indices: Option<String>,
    /// Optional all-layers count (e.g. `48` for Gemma-4 LTX-2.5).
    #[arg(long)] all_layers_count: Option<usize>,
    /// Optional hidden-state packing mode (e.g. `gemma_interleaved`).
    #[arg(long)] packing: Option<String>,
    /// Optional Qwen3-VL prompt mode (`qwen_image_2`, `t2va`, `fl2va`, `ref2va`, `minimax_h3_image`).
    #[arg(long)] qwen3vl_mode: Option<String>,
    /// Number of leading prefix tokens to drop.
    #[arg(long, default_value_t = 0)] drop_idx: usize,
    /// Optional system prompt prepended ahead of `--prompt`.
    #[arg(long)] system_prompt: Option<String>,
    /// Append post-final-RMSNorm hidden states.
    #[arg(long, default_value_t = false)] include_final_norm: bool,
    /// Capture last transformer layer raw pre-final-RMSNorm hidden states.
    #[arg(long, default_value_t = false)] pre_final_norm: bool,
    /// Optional right-padding multiple (`pad_multiple`).
    #[arg(long)] pad_to: Option<usize>,
    /// Optional maximum token length (`0` = unbounded).
    #[arg(long, default_value_t = 0)] max_length: usize,
    /// Optional repeatable RGB image path(s) to test multimodal parity + `encode_with_tags`.
    #[arg(long = "image")] images: Vec<PathBuf>,
}

enum WeightSource {
    Checkpoint { ckpt: Box<Checkpoint>, component: Option<String>, llm_snapshot: PathBuf, llm_store: Option<PathBuf> },
    Gguf { path: PathBuf },
}

impl WeightSource {
    fn resolve(args: &Args) -> Result<Self, String> {
        match (&args.checkpoint, &args.gguf) {
            (Some(_), Some(_)) => Err("pass either --checkpoint or --gguf, not both".into()),
            (None, None) => Err("one of --checkpoint or --gguf is required".into()),
            (None, Some(path)) => Ok(Self::Gguf { path: path.clone() }),
            (Some(spec), None) => {
                if let Some((root, target)) = spec.split_once("::") {
                    let store = ReadOnlyStore::open(root).map_err(|e| format!("open store `{root}`: {e}"))?;
                    let ckpt = Box::new(open_store_target(&store, target)?);
                    let llm_snapshot = PathBuf::from(format!("sha256:{}", ckpt.id().sha256));
                    return Ok(Self::Checkpoint { ckpt, component: args.component.clone(), llm_snapshot, llm_store: Some(PathBuf::from(root)) });
                }
                let path = Path::new(spec);
                if path.join("blobs").is_dir() && !path.join("header.cozytensors").is_file() {
                    return Err(format!("`{spec}` is a TensorFS store root; pass `{spec}::<sha256|ref[@ver][:lane]>`"));
                }
                let ckpt = Box::new(Checkpoint::folder(path, None).map_err(|e| format!("open checkpoint `{spec}`: {e}"))?);
                Ok(Self::Checkpoint { ckpt, component: args.component.clone(), llm_snapshot: path.to_path_buf(), llm_store: None })
            }
        }
    }

    fn load_native(&self, engine: Arc<Engine>, cfg: NativeTextEncoderConfig) -> Result<NativeTextEncoderService, String> {
        match self {
            Self::Checkpoint { ckpt, component, .. } => NativeTextEncoderService::from_cozytensors_checkpoint(
                engine, ckpt, component.as_deref(), cfg,
            ).map_err(|e| format!("load native TE from checkpoint: {e}")),
            Self::Gguf { path } => NativeTextEncoderService::from_gguf_file(engine, path, cfg)
                .map_err(|e| format!("load native TE from GGUF `{}`: {e}", path.display())),
        }
    }

    fn llm_snapshot(&self) -> PathBuf {
        match self { Self::Checkpoint { llm_snapshot, .. } => llm_snapshot.clone(), Self::Gguf { path } => path.clone() }
    }

    fn llm_store(&self) -> Option<PathBuf> {
        match self { Self::Checkpoint { llm_store, .. } => llm_store.clone(), Self::Gguf { .. } => None }
    }
}

fn open_store_target(store: &ReadOnlyStore, target: &str) -> Result<Checkpoint, String> {
    let hex = target.strip_prefix("sha256:").unwrap_or(target);
    if hex.len() == 64 && hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return store.checkpoint_by_digest(&hex.to_ascii_lowercase()).map_err(|e| format!("lookup digest `{target}`: {e}"));
    }
    let (nv, lane) = target.split_once(':').map_or((target, None), |(a, b)| (a, Some(b)));
    let (name, ver) = nv.split_once('@').map_or((nv, None), |(a, b)| (a, Some(b)));
    let manifest = store.get_ref(name).map_err(|e| format!("read ref `{name}`: {e}"))?
        .ok_or_else(|| format!("ref `{name}` not found in TensorFS store"))?;
    let rel = ver.and_then(|v| manifest.releases.iter().find(|r| r.version == v))
        .or_else(|| manifest.releases.last())
        .ok_or_else(|| format!("ref `{name}` has no matching release"))?;
    let obj = lane.and_then(|l| rel.lanes.get(l)).or_else(|| rel.lanes.values().next())
        .ok_or_else(|| format!("ref `{name}` release `{}` has no matching lane", rel.version))?;
    store.checkpoint(obj).map_err(|e| format!("open checkpoint for `{target}`: {e}"))
}

fn build_engine(sidecar: &Path) -> Result<Arc<Engine>, String> {
    #[cfg(feature = "cuda")]
    { Engine::cuda(EngineConfig::new().with_sidecar_path(sidecar)).map_err(|e| format!("init CUDA engine: {e}")) }
    #[cfg(not(feature = "cuda"))]
    { let _ = sidecar; Ok(Engine::cpu(SmArch::Sm120)) }
}

fn parse_and_resolve_layer_indices(raw: &str, n_layers: usize) -> Result<Vec<i32>, String> {
    raw.split(',').map(str::trim).filter(|s| !s.is_empty()).map(|item| {
        let idx: i32 = item.parse().map_err(|e| format!("invalid layer index `{item}`: {e}"))?;
        let resolved = if idx < 0 { n_layers.checked_sub(idx.unsigned_abs() as usize) }
            else { usize::try_from(idx).ok().filter(|&u| u < n_layers) };
        resolved.map(|u| u as i32).ok_or_else(|| format!("layer index {idx} out of range for {n_layers} layers"))
    }).collect()
}

fn build_request(args: &Args, n_layers: usize) -> Result<TextEncodeRequest, String> {
    let mut prompt = args.prompt.clone();
    if let Some(sys) = args.system_prompt.as_deref().filter(|s| !s.is_empty()) {
        if args.qwen3vl_mode.is_some() { return Err("--system-prompt cannot be combined with --qwen3vl-mode".into()); }
        prompt = format!("{sys}\n{prompt}");
    }
    let decoded_images: Vec<TextEncodeRgbImage> = args.images.iter().map(|path| {
        let (w, h, rgb) = strassen_media::decode_image_file_rgb(path)
            .map_err(|e| format!("decode image `{}`: {e}", path.display()))?;
        TextEncodeRgbImage::validated(w, h, rgb).map_err(|e| format!("validate `{}`: {e}", path.display()))
    }).collect::<Result<_, _>>()?;

    let mut req = TextEncodeRequest::new(prompt, args.max_length);
    if let Some(ref csv) = args.layer_indices { req.layer_indices = parse_and_resolve_layer_indices(csv, n_layers)?; }
    req.all_layers_count = args.all_layers_count;
    req.packing = args.packing.clone();
    req.drop_idx = args.drop_idx;
    req.include_final_norm = args.include_final_norm;
    req.pre_final_norm = args.pre_final_norm;
    req.pad_multiple = args.pad_to;
    if let Some(ref mode) = args.qwen3vl_mode {
        req.qwen3vl_mode = Some(mode.clone());
        req.add_special_tokens = false;
        req.parse_special = true;
    }
    if !decoded_images.is_empty() {
        req.return_image_pad_mask = true;
        if req.qwen3vl_mode.is_some() {
            req.references = decoded_images.into_iter().map(TextEncodeRefMedia::Image).collect();
        } else {
            if !req.prompt.contains(DEFAULT_MEDIA_MARKER) {
                req.prompt = format!("{} {}", vec![DEFAULT_MEDIA_MARKER; decoded_images.len()].join(" "), req.prompt);
            }
            req.images = decoded_images;
        }
    }
    Ok(req)
}

fn run() -> Result<(), String> {
    let args = Args::parse();
    let source = WeightSource::resolve(&args)?;

    // 1. Run NativeTextEncoderService, then drop BOTH service & Engine before spawning `cozy-llama`
    //    so GPU VRAM never collides between the two backends.
    let (arch, native_out, native_tags, native_ms, req) = {
        let engine = build_engine(&args.sidecar)?;
        let te_cfg = NativeTextEncoderConfig {
            chat_template: ChatTemplateMode::Raw,
            include_pooled_last_token: false,
            scratch_capacity_bytes: 32 * 1024 * 1024,
            ..NativeTextEncoderConfig::default()
        };
        let svc = source.load_native(Arc::clone(&engine), te_cfg)?;
        let arch = svc.arch().as_str().to_owned();
        let req = build_request(&args, svc.model().config.num_hidden_layers)?;
        let t0 = Instant::now();
        let (raw_out, tags) = svc.encode_with_tags(&req).map_err(|e| format!("native TE encode failed: {e}"))?;
        let native_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let norm_out = normalize_native_output_for_plugin(raw_out, &req)
            .map_err(|e| format!("normalize native TE output: {e}"))?;
        drop(svc);
        drop(engine);
        (arch, norm_out, tags, native_ms, req)
    };

    // 2. Spawn `cozy-llama` sequentially via LlmClientTextEncoder on the exact same request.
    let spool_dir = tempfile::tempdir().map_err(|e| format!("create temp spool dir: {e}"))?;
    let llm_cfg = LlmClientConfig {
        auto_spawn: true,
        shared_daemon: false,
        companion_bin: Some(args.llm_bin.clone()),
        devices: if cfg!(feature = "cuda") { "cuda:0" } else { "cpu" }.into(),
        model_snapshot: Some(source.llm_snapshot()),
        model_store: source.llm_store(),
        model_component: args.component.clone(),
        spool_root: Some(spool_dir.path().to_path_buf()),
        ..LlmClientConfig::default()
    };
    let ref_encoder = LlmClientTextEncoder::new(llm_cfg, None, None, "te-parity-compare");
    let t1 = Instant::now();
    let (ref_out, ref_tags) = ref_encoder.encode_with_tags(&req).map_err(|e| format!("cozy-llama encode failed: {e}"))?;
    let llama_ms = t1.elapsed().as_secs_f64() * 1000.0;

    let metrics = te_parity_diff(&native_out, &ref_out);
    println!("{}", serde_json::json!({
        "arch": arch, "shape_match": metrics.shape_match, "mask_match": metrics.mask_match,
        "tags_match": native_tags == ref_tags, "cosine_similarity": metrics.cosine_similarity,
        "max_abs_diff": metrics.max_abs_diff, "mean_abs_diff": metrics.mean_abs_diff,
        "native_shape": metrics.native_shape, "ref_shape": metrics.ref_shape,
        "native_ms": native_ms, "llama_ms": llama_ms, "compared_elements": metrics.compared_elements,
    }));
    Ok(())
}

fn main() {
    if let Err(err) = run() {
        eprintln!("te_parity_compare error: {err}");
        std::process::exit(1);
    }
}

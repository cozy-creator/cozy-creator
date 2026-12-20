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
    TeParityQualifyConfig, normalize_native_output_for_plugin, te_parity_qualify,
};
use cozy_runtime::stage_memo::StageMemoHandle;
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
use tensorfs::store::{Checkpoint, ReadOnlyStore, StoreWriter};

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
    /// Fail closed (exit non-zero) on any parity, finiteness, shape, mask, tag, or per-layer failure.
    #[arg(long, default_value_t = false)] qualify: bool,
    /// Minimum cosine similarity required in `--qualify` mode (overall and per layer).
    #[arg(long, default_value_t = 0.9995)] min_cosine: f64,
    /// Optional maximum absolute element difference allowed in `--qualify` mode.
    #[arg(long)] max_abs_diff: Option<f32>,
    /// Optional concatenated layer count along last dim for per-layer parity slicing.
    #[arg(long)] num_layers: Option<usize>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct WeightIdentity {
    release: Option<String>, lane: Option<String>, component: Option<String>,
    manifest_digest: Option<String>, checkpoint_digest: Option<String>, gguf_sha256: Option<String>,
}

struct StoreTargetResolution { ckpt: Checkpoint, identity: WeightIdentity, llm_snapshot: PathBuf }
struct StagedGgufStore { _tempdir: tempfile::TempDir, store_root: PathBuf, snapshot: PathBuf, component: Option<String> }
struct CozyLlamaBinding { snapshot: PathBuf, store: Option<PathBuf>, component: Option<String>, _staged: Option<StagedGgufStore> }

enum WeightSource {
    Checkpoint { ckpt: Box<Checkpoint>, component: Option<String>, llm_snapshot: PathBuf, llm_store: Option<PathBuf>, identity: WeightIdentity },
    Gguf { path: PathBuf, identity: WeightIdentity },
}

impl WeightSource {
    fn resolve(args: &Args) -> Result<Self, String> {
        match (&args.checkpoint, &args.gguf) {
            (Some(_), Some(_)) => Err("pass either --checkpoint or --gguf, not both".into()),
            (None, None) => Err("one of --checkpoint or --gguf is required".into()),
            (None, Some(path)) => {
                let canonical = std::fs::canonicalize(path).map_err(|e| format!("canonicalize GGUF `{}`: {e}", path.display()))?;
                let gguf_sha256 = hash_file_sha256(&canonical)?;
                Ok(Self::Gguf { path: canonical, identity: WeightIdentity { gguf_sha256: Some(gguf_sha256), ..Default::default() } })
            }
            (Some(spec), None) => {
                if let Some((root, target)) = spec.split_once("::") {
                    let store = ReadOnlyStore::open(root).map_err(|e| format!("open store `{root}`: {e}"))?;
                    let mut res = open_store_target(&store, target)?;
                    res.identity.component = resolve_checkpoint_component(&res.ckpt, args.component.as_deref())?;
                    return Ok(Self::Checkpoint {
                        ckpt: Box::new(res.ckpt), component: args.component.clone(),
                        llm_snapshot: res.llm_snapshot, llm_store: Some(PathBuf::from(root)), identity: res.identity,
                    });
                }
                let path = Path::new(spec);
                if path.join("blobs").is_dir() && !path.join("header.cozytensors").is_file() {
                    return Err(format!("`{spec}` is a TensorFS store root; pass `{spec}::<sha256|ref[@ver][:lane]>`"));
                }
                let ckpt = Box::new(Checkpoint::folder(path, None).map_err(|e| format!("open checkpoint `{spec}`: {e}"))?);
                let component = resolve_checkpoint_component(&ckpt, args.component.as_deref())?;
                let digest = ckpt.id().sha256.clone();
                Ok(Self::Checkpoint {
                    ckpt, component: args.component.clone(), llm_snapshot: path.to_path_buf(), llm_store: None,
                    identity: WeightIdentity {
                        component, manifest_digest: Some(digest.clone()), checkpoint_digest: Some(digest), ..Default::default()
                    },
                })
            }
        }
    }

    fn identity(&self) -> &WeightIdentity {
        match self { Self::Checkpoint { identity, .. } | Self::Gguf { identity, .. } => identity }
    }

    fn load_native(&self, engine: Arc<Engine>, cfg: NativeTextEncoderConfig) -> Result<NativeTextEncoderService, String> {
        match self {
            Self::Checkpoint { ckpt, component, .. } => NativeTextEncoderService::from_cozytensors_checkpoint(
                engine, ckpt, component.as_deref(), cfg,
            ).map_err(|e| format!("load native TE from checkpoint: {e}")),
            Self::Gguf { path, .. } => NativeTextEncoderService::from_gguf_file(engine, path, cfg)
                .map_err(|e| format!("load native TE from GGUF `{}`: {e}", path.display())),
        }
    }

    fn prepare_cozy_llama_binding(&self) -> Result<CozyLlamaBinding, String> {
        match self {
            Self::Checkpoint { llm_snapshot, llm_store, component, .. } => {
                Ok(CozyLlamaBinding { snapshot: llm_snapshot.clone(), store: llm_store.clone(), component: component.clone(), _staged: None })
            }
            Self::Gguf { path, .. } => {
                let staged = stage_gguf_for_cozy_llama(path)?;
                Ok(CozyLlamaBinding { snapshot: staged.snapshot.clone(), store: Some(staged.store_root.clone()), component: staged.component.clone(), _staged: Some(staged) })
            }
        }
    }
}

fn hash_file_sha256(path: &Path) -> Result<String, String> {
    let mut file = std::fs::File::open(path).map_err(|e| format!("open `{}` for sha256: {e}", path.display()))?;
    let mut hasher = tensorfs::sha256::Sha256::new();
    std::io::copy(&mut file, &mut hasher).map_err(|e| format!("read `{}` for sha256: {e}", path.display()))?;
    Ok(tensorfs::sha256::hex(&hasher.finish()))
}

fn resolve_checkpoint_component(ckpt: &Checkpoint, requested: Option<&str>) -> Result<Option<String>, String> {
    let header = ckpt.header();
    if let Some(name) = requested.map(str::trim).filter(|s| !s.is_empty()) {
        if header.component(name).is_none() {
            let avail: Vec<&str> = header.components().iter().map(|c| c.name.as_str()).collect();
            return Err(format!("checkpoint missing requested component `{name}` (available: {avail:?})"));
        }
        return Ok(Some(name.to_owned()));
    }
    Ok(header.components().iter()
        .find(|c| c.tensors.iter().any(|t| matches!(t.key.as_str(), "token_embd.weight" | "model.embed_tokens.weight" | "model.language_model.embed_tokens.weight")))
        .or_else(|| header.components().iter().find(|c| {
            let n = c.name.to_ascii_lowercase();
            n.contains("text_encoder") || n.contains("llm") || n.contains("language") || n == "model"
        }))
        .or_else(|| header.components().first())
        .map(|c| c.name.clone()))
}

fn stage_gguf_for_cozy_llama(gguf_path: &Path) -> Result<StagedGgufStore, String> {
    let tempdir = tempfile::tempdir().map_err(|e| format!("create temp GGUF store dir: {e}"))?;
    let (store_root, staging_dir) = (tempdir.path().join("store"), tempdir.path().join("staging"));
    let mut writer = StoreWriter::open_exclusive(&store_root).map_err(|e| format!("open temp TensorFS store for GGUF: {e}"))?;
    writer.complete_reconciliation(&Default::default(), &Default::default()).map_err(|e| format!("reconcile temp TensorFS store: {e}"))?;
    let sources = [gguf_path.display().to_string()];
    let access = tensorfs_tools::import::Access::default();
    let req = tensorfs_tools::import::Request {
        sources: &sources, converter: Some("as-is"), source_variant: None, trained_on: None,
        access: &access, tmp: &staging_dir, progress: &|_, _, _| {}, stop: None,
    };
    let (header_ref, _) = tensorfs_tools::import::into_store(writer.store(), &req, None)
        .map_err(|e| format!("stage GGUF `{}` into temp TensorFS store: {e}", gguf_path.display()))?;
    let component = writer.store().checkpoint(&header_ref).ok().and_then(|ck| ck.header().components().first().map(|c| c.name.clone()));
    drop(writer);
    Ok(StagedGgufStore { _tempdir: tempdir, store_root, snapshot: PathBuf::from(format!("sha256:{}", header_ref.sha256)), component })
}

fn open_store_target(store: &ReadOnlyStore, target: &str) -> Result<StoreTargetResolution, String> {
    let raw_digest = match target.strip_prefix("sha256:") {
        Some(hex) if hex.len() == 64 && hex.bytes().all(|b| b.is_ascii_hexdigit()) => Some(hex),
        Some(_) => return Err(format!("invalid sha256 digest `{target}`: expected 64 hex characters")),
        None if target.len() == 64 && target.bytes().all(|b| b.is_ascii_hexdigit()) => Some(target),
        None => None,
    };
    if let Some(hex) = raw_digest {
        let digest = hex.to_ascii_lowercase();
        let ckpt = store.checkpoint_by_digest(&digest).map_err(|e| format!("lookup digest `{target}`: {e}"))?;
        let checkpoint_digest = ckpt.id().sha256.clone();
        return Ok(StoreTargetResolution {
            ckpt, llm_snapshot: PathBuf::from(format!("sha256:{digest}")),
            identity: WeightIdentity { manifest_digest: Some(digest), checkpoint_digest: Some(checkpoint_digest), ..Default::default() },
        });
    }

    let (nv, explicit_lane) = match target.split_once(':') {
        Some((_, "")) => return Err(format!("explicit lane selector in `{target}` is empty")),
        Some((a, b)) => (a, Some(b)),
        None => (target, None),
    };
    let (name, explicit_ver) = match nv.split_once('@') {
        Some((_, "")) => return Err(format!("explicit release selector in `{target}` is empty")),
        Some((a, b)) => (a, Some(b)),
        None => (nv, None),
    };
    if name.is_empty() { return Err(format!("empty TensorFS ref name in `{target}`")); }
    let manifest = store.get_ref(name).map_err(|e| format!("read ref `{name}`: {e}"))?
        .ok_or_else(|| format!("ref `{name}` not found in TensorFS store"))?;

    let (release, lane, obj) = if manifest.releases.is_empty() && explicit_ver.is_none() && explicit_lane.is_none() {
        (None, None, manifest.checkpoints.last().ok_or_else(|| format!("ref `{name}` has no releases or checkpoints"))?)
    } else {
        let rel = match explicit_ver {
            Some(v) => manifest.releases.iter().find(|r| r.version == v).ok_or_else(|| {
                let avail: Vec<&str> = manifest.releases.iter().map(|r| r.version.as_str()).collect();
                format!("explicit release `{v}` not found in ref `{name}` (available releases: {avail:?})")
            })?,
            None => manifest.releases.last().ok_or_else(|| format!("ref `{name}` has no releases"))?,
        };
        let (resolved_lane, obj) = match explicit_lane {
            Some(l) => rel.lanes.get(l).map(|o| (l.to_owned(), o)).ok_or_else(|| {
                let avail: Vec<&str> = rel.lanes.keys().map(String::as_str).collect();
                format!("explicit lane `{l}` not found in ref `{name}@{}` (available lanes: {avail:?})", rel.version)
            })?,
            None => rel.lanes.iter().next().map(|(k, o)| (k.clone(), o)).ok_or_else(|| format!("ref `{name}@{}` has no lanes", rel.version))?,
        };
        (Some(rel.version.clone()), Some(resolved_lane), obj)
    };

    // Release lanes in `cozytensors.model/1` point to `cozytensors.tree/1` manifests wrapping the
    // `.cozytensors` header (`store.at_checkpoint`); fall back to raw header digest lookup.
    let ckpt = store.at_checkpoint(obj)
        .or_else(|tree_err| store.checkpoint_by_digest(&obj.sha256).map_err(|_| tree_err))
        .map_err(|e| format!("open checkpoint for `{target}` ({}): {e}", obj.sha256))?;
    let checkpoint_digest = ckpt.id().sha256.clone();
    Ok(StoreTargetResolution {
        ckpt, llm_snapshot: PathBuf::from(format!("sha256:{}", obj.sha256)),
        identity: WeightIdentity {
            release, lane, manifest_digest: Some(obj.sha256.clone()), checkpoint_digest: Some(checkpoint_digest), ..Default::default()
        },
    })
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

    // 2. Spawn `cozy-llama` sequentially and strictly uncached (`stage_memo: None`,
    //    `shared_daemon: false`, `cache: None`) on the exact same request.
    let spool_dir = tempfile::tempdir().map_err(|e| format!("create temp spool dir: {e}"))?;
    let binding = source.prepare_cozy_llama_binding()?;
    let llm_cfg = LlmClientConfig {
        auto_spawn: true,
        shared_daemon: false,
        companion_bin: Some(args.llm_bin.clone()),
        devices: if cfg!(feature = "cuda") { "cuda:0" } else { "cpu" }.into(),
        model_snapshot: Some(binding.snapshot.clone()),
        model_store: binding.store.clone(),
        model_component: binding.component.clone(),
        spool_root: Some(spool_dir.path().to_path_buf()),
        stage_memo: StageMemoHandle(None),
        ..LlmClientConfig::default()
    };
    let (ref_out, ref_tags, llama_ms) = {
        let ref_encoder = LlmClientTextEncoder::new(llm_cfg, None, None, "te-parity-compare");
        let t1 = Instant::now();
        let (out, tags) = ref_encoder.encode_with_tags(&req).map_err(|e| format!("cozy-llama encode failed: {e}"))?;
        (out, tags, t1.elapsed().as_secs_f64() * 1000.0)
    };

    let num_layers = args.num_layers.unwrap_or_else(|| {
        if req.packing.as_deref() == Some("gemma_interleaved") { 1 }
        else if let Some(all) = req.all_layers_count { all + 1 }
        else { (req.layer_indices.len() + usize::from(req.include_final_norm)).max(1) }
    });
    let qualify_cfg = TeParityQualifyConfig { min_cosine: args.min_cosine, max_abs_diff: args.max_abs_diff, num_layers };
    let report = te_parity_qualify(&native_out, &native_tags, &ref_out, &ref_tags, &qualify_cfg);
    let (m, id) = (&report.metrics, source.identity());
    println!("{}", serde_json::json!({
        "arch": arch, "uncached": true, "release": id.release, "lane": id.lane,
        "component": id.component, "manifest_digest": id.manifest_digest,
        "checkpoint_digest": id.checkpoint_digest, "gguf_sha256": id.gguf_sha256,
        "qualified": report.passed, "shape_match": m.shape_match,
        "element_count_match": m.element_count_match, "attention_mask_match": m.attention_mask_match,
        "image_pad_mask_match": m.image_pad_mask_match, "mask_match": m.mask_match,
        "tags_match": report.tags_match, "cosine_similarity": m.cosine_similarity,
        "max_abs_diff": m.max_abs_diff, "mean_abs_diff": m.mean_abs_diff,
        "native_nonfinite_count": m.native_nonfinite_count, "ref_nonfinite_count": m.ref_nonfinite_count,
        "native_elements": m.native_elements, "ref_elements": m.ref_elements,
        "compared_elements": m.compared_elements, "num_layers": report.num_layers,
        "first_failing_layer": report.first_failing_layer, "first_failing_token": report.first_failing_token,
        "failure_reasons": report.failure_reasons, "native_shape": m.native_shape,
        "ref_shape": m.ref_shape, "native_ms": native_ms, "llama_ms": llama_ms,
    }));
    if args.qualify && !report.passed {
        return Err(format!("qualification failed: {}", report.failure_reasons.join("; ")));
    }
    Ok(())
}

fn main() {
    if let Err(err) = run() {
        eprintln!("te_parity_compare error: {err}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use std::io::{Cursor, Write as _};

    use tensorfs::format::{ClassRef, Config, Dtype, Model, Tree};
    use tensorfs_tools::writer::{Data, Source, Writer};

    use super::*;

    fn write_tiny_ckpt(store: &tensorfs::store::Store, comp_name: &str, fill: f32) -> tensorfs::format::ObjectRef {
        let mut writer = Writer::open(store, None, None).unwrap();
        let mut comp = writer.component(comp_name, ClassRef::default(), Config::default(), None).unwrap();
        let bytes: Vec<u8> = [fill; 4].into_iter().flat_map(f32::to_le_bytes).collect();
        let mut cursor = Cursor::new(bytes);
        comp.put("token_embd.weight", &Dtype::F32, &[2, 2], Data::Plain(Source::Read(&mut cursor))).unwrap();
        drop(comp);
        writer.commit().unwrap()
    }

    #[test]
    fn open_store_target_resolves_tree_manifest_and_refuses_missing_explicit_selectors() {
        let dir = tempfile::tempdir().unwrap();
        let mut sw = StoreWriter::open_exclusive(dir.path()).unwrap();
        sw.complete_reconciliation(&Default::default(), &Default::default()).unwrap();
        let store = sw.store().clone();

        let (h1, h2, h2q) = (
            write_tiny_ckpt(&store, "text_encoder", 1.0),
            write_tiny_ckpt(&store, "text_encoder", 2.0),
            write_tiny_ckpt(&store, "text_encoder", 3.0),
        );
        let t1 = store.put_tree(&Tree::of("bf16", h1.clone(), &Default::default()).unwrap()).unwrap();
        let t2 = store.put_tree(&Tree::of("bf16", h2.clone(), &Default::default()).unwrap()).unwrap();
        let t2q = store.put_tree(&Tree::of("q8_0", h2q.clone(), &Default::default()).unwrap()).unwrap();

        let ref_name = "atomicchat/qwen-image-2.1-text-encoder-abliterated";
        let mut model = Model::new(ref_name);
        model.set_lane("0.1.0", "bf16", t1.clone());
        model.set_lane("0.2.0", "bf16", t2.clone());
        model.set_lane("0.2.0", "q8_0", t2q.clone());
        model.add_checkpoint(t2.clone());
        store.update_ref(ref_name, |_| Some(model)).unwrap();
        drop((store, sw));

        let ro = ReadOnlyStore::open(dir.path()).unwrap();
        let def = open_store_target(&ro, ref_name).unwrap();
        assert_eq!((def.identity.release.as_deref(), def.identity.lane.as_deref()), (Some("0.2.0"), Some("bf16")));
        assert_eq!((def.identity.manifest_digest.as_deref(), def.identity.checkpoint_digest.as_deref()), (Some(t2.sha256.as_str()), Some(h2.sha256.as_str())));
        assert_eq!(def.llm_snapshot, PathBuf::from(format!("sha256:{}", t2.sha256)));
        assert_eq!(resolve_checkpoint_component(&def.ckpt, None).unwrap().as_deref(), Some("text_encoder"));

        let v1 = open_store_target(&ro, &format!("{ref_name}@0.1.0:bf16")).unwrap();
        assert_eq!((v1.identity.release.as_deref(), v1.identity.checkpoint_digest.as_deref()), (Some("0.1.0"), Some(h1.sha256.as_str())));
        let q8 = open_store_target(&ro, &format!("{ref_name}@0.2.0:q8_0")).unwrap();
        assert_eq!((q8.identity.lane.as_deref(), q8.identity.checkpoint_digest.as_deref()), (Some("q8_0"), Some(h2q.sha256.as_str())));

        assert!(open_store_target(&ro, &format!("{ref_name}@9.9.9")).err().unwrap().contains("explicit release `9.9.9` not found"));
        assert!(open_store_target(&ro, &format!("{ref_name}@0.2.0:fp4")).err().unwrap().contains("explicit lane `fp4` not found"));
        assert!(open_store_target(&ro, &format!("{ref_name}:fp4")).err().unwrap().contains("explicit lane `fp4` not found"));
        assert!(open_store_target(&ro, &format!("{ref_name}@")).is_err());
        assert!(open_store_target(&ro, &format!("{ref_name}:")).is_err());
        assert!(open_store_target(&ro, "sha256:not-a-digest").is_err());
    }

    #[test]
    fn stage_gguf_for_cozy_llama_builds_valid_tensorfs_store_and_exact_sha256() {
        let dir = tempfile::tempdir().unwrap();
        let gguf_path = dir.path().join("small.gguf");
        let mut buf = Vec::new();
        let write_str = |b: &mut Vec<u8>, s: &str| { b.extend_from_slice(&(s.len() as u64).to_le_bytes()); b.extend_from_slice(s.as_bytes()); };
        // Build minimal GGUF v3 (1 KV, 1 F32 tensor [2, 2]).
        buf.extend_from_slice(b"GGUF");
        for b in [&3u32.to_le_bytes()[..], &1u64.to_le_bytes(), &1u64.to_le_bytes()] { buf.extend_from_slice(b); }
        write_str(&mut buf, "general.architecture");
        buf.extend_from_slice(&8u32.to_le_bytes());
        write_str(&mut buf, "custom_tiny");
        write_str(&mut buf, "token_embd.weight");
        for b in [&2u32.to_le_bytes()[..], &2u64.to_le_bytes(), &2u64.to_le_bytes(), &0u32.to_le_bytes(), &0u64.to_le_bytes()] {
            buf.extend_from_slice(b);
        }
        while !buf.len().is_multiple_of(32) { buf.push(0); }
        for v in [1.0_f32, 2.0, 3.0, 4.0] { buf.extend_from_slice(&v.to_le_bytes()); }
        std::fs::File::create(&gguf_path).unwrap().write_all(&buf).unwrap();

        assert_eq!(hash_file_sha256(&gguf_path).unwrap(), tensorfs::sha256::hex_digest(&buf));
        let staged = stage_gguf_for_cozy_llama(&gguf_path).unwrap();
        let hex = staged.snapshot.to_string_lossy().strip_prefix("sha256:").expect("sha256").to_owned();
        let ckpt = ReadOnlyStore::open(&staged.store_root).unwrap().checkpoint_by_digest(&hex).unwrap();
        assert!(ckpt.header().components()[0].assets.keys().any(|k| k.ends_with(".gguf.json")));
    }
}

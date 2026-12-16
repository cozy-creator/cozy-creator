//! Subcommand handler modules and shared `clap::Args` groups for `cozy-eval`.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use clap::Args;
use serde::Serialize;
use strassen::SmArch;
use strassen::engine::Engine;
#[cfg(feature = "cuda")]
use strassen::engine::EngineConfig;

use cozy_eval::manifest::{BenchmarkSuite, EvalTrack, resolve_hub_dataset};
use cozy_eval::metrics::clip::NativeClipScorer;
use cozy_eval::metrics::dinov2::NativeDinov2Scorer;
use cozy_eval::metrics::face_id::{NativeFaceIdScorer, discover_face_id_weights};
use cozy_eval::metrics::vlm_judge::{
    CozyLlamaJudge, DEFAULT_COZY_VLM_BATCH_SIZE, DEFAULT_COZY_VLM_TARGET, MAX_COZY_RUN_BATCH_SIZE,
    VlmRubricPreset, validate_vlm_machine, validate_vlm_target,
};
use cozy_eval::{EvalError, Result};

pub(crate) mod arena;
pub(crate) mod compare;
pub(crate) mod distribution;
pub(crate) mod list_models;
pub(crate) mod null_control;
pub(crate) mod prompt_expander;
pub(crate) mod run;
pub(crate) mod score;
pub(crate) mod sheet;
pub(crate) mod trajectory;

/// Shared dataset / manifest arguments used by `run`, `score`, `sheet`, and `arena`.
#[derive(Debug, Args)]
pub(crate) struct SuiteArgs {
    /// Path to a local benchmark manifest JSON (for local development; prefer `--dataset <org/name[@rev]>` from TensorHub).
    #[arg(long)]
    pub(crate) manifest: Option<PathBuf>,
    /// Base directory for resolving relative dataset reference paths.
    #[arg(long, conflicts_with = "dataset")]
    pub(crate) datasets_dir: Option<PathBuf>,
    /// TensorHub dataset reference (`<org>/<name>[@<release|sha256:...>]`) to pull, verify, and materialize into the local cache.
    #[arg(long, value_name = "ORG/NAME[@REV]", conflicts_with = "datasets_dir")]
    pub(crate) dataset: Option<String>,
}

impl SuiteArgs {
    pub(crate) fn load(&self) -> Result<(BenchmarkSuite, PathBuf)> {
        if let Some(spec) = self.dataset.as_deref() {
            let (suite, dir, pulled) = resolve_hub_dataset(spec, self.manifest.as_deref())?;
            eprintln!(
                "Dataset {}{} ({}) materialized at {} ({} files, {} downloaded, {} cached)",
                pulled.dataset,
                pulled
                    .release
                    .as_deref()
                    .map(|r| format!("@{r}"))
                    .unwrap_or_default(),
                pulled.snapshot,
                dir.display(),
                pulled.total_files,
                pulled.downloaded_objects,
                pulled.cached_objects,
            );
            return Ok((suite, dir));
        }
        match self.manifest.as_deref() {
            Some(path) => {
                let suite = BenchmarkSuite::load_from_path(path)?;
                let dir = self
                    .datasets_dir
                    .as_deref()
                    .map(Path::to_path_buf)
                    .unwrap_or_else(|| {
                        path.parent()
                            .filter(|p| !p.as_os_str().is_empty())
                            .map(Path::to_path_buf)
                            .unwrap_or_else(|| PathBuf::from("."))
                    });
                Ok((suite, dir))
            }
            None => Err(EvalError::Config(
                "a benchmark dataset is required: pass `--dataset <org/name[@rev]>` from TensorHub (e.g. `--dataset fidika/dpg-bench@1.0.0` or `--dataset fidika/kontext-bench@1.0.0`), or `--manifest <path.json>` for local development"
                    .into(),
            )),
        }
    }
}

/// Shared VLM judge backend arguments used by `score`, `arena`, and `prompt-expander`.
#[derive(Debug, Args)]
pub(crate) struct VlmBackendArgs {
    /// Target Cozy machine for native batched `cozy run qwen3.6/ask` VLM judging (e.g. `kakeru`, `local`).
    #[arg(long)]
    pub(crate) vlm_machine: Option<String>,
    /// Built-in Cozy VLM entrypoint used with `--vlm-machine` (`qwen3.6/ask`, `qwen3.5/ask`, `qwen3/ask`, or future `qwen4/ask`).
    #[arg(long, default_value = DEFAULT_COZY_VLM_TARGET)]
    pub(crate) vlm_target: String,
    /// VLM evaluation rubric preset (`viescore`, `unified-reward`, `hpsv3`).
    #[arg(long, default_value = "viescore")]
    pub(crate) vlm_preset: String,
    /// Prompts packed per `cozy run <vlm-target>` call when using `--vlm-machine` (clamped `1..=16`).
    #[arg(long, default_value_t = DEFAULT_COZY_VLM_BATCH_SIZE)]
    pub(crate) vlm_batch_size: usize,
    /// Native `cozy-llama` IPC socket path for VIEScore VLM judging (e.g. Qwen3.5-9B / Qwen2.5-VL-7B).
    #[arg(long)]
    pub(crate) vlm_socket: Option<PathBuf>,
    /// Checkpoint snapshot path or TensorFS digest (`sha256:...`) loaded onto `--vlm-socket` (`cozy-llama` IPC).
    #[arg(long, value_name = "PATH_OR_DIGEST")]
    pub(crate) vlm_snapshot: Option<PathBuf>,
    /// Optional TensorFS store directory (e.g. `/var/lib/tensorfs`) used with `--vlm-snapshot`.
    #[arg(long, value_name = "PATH")]
    pub(crate) vlm_store: Option<PathBuf>,
    /// Optional checkpoint component name (e.g. `model`) used with `--vlm-snapshot`.
    #[arg(long, value_name = "NAME")]
    pub(crate) vlm_component: Option<String>,
    /// Device spec passed to `cozy-llama` IPC (`cuda:0` or `cpu`).
    #[arg(long, default_value = "cuda:0")]
    pub(crate) vlm_devices: String,
    /// OpenAI-compatible HTTP base URL for VIEScore VLM judging (e.g. `http://127.0.0.1:8080/v1`).
    #[arg(long)]
    pub(crate) vlm_url: Option<String>,
    /// Optional API key for `--vlm-url` (falls back to `COZY_EVAL_VLM_API_KEY`).
    #[arg(long)]
    pub(crate) vlm_api_key: Option<String>,
}

impl VlmBackendArgs {
    pub(crate) fn parse_preset(&self) -> Result<VlmRubricPreset> {
        self.vlm_preset.parse()
    }

    pub(crate) fn clamped_batch_size(&self) -> usize {
        self.vlm_batch_size.clamp(1, MAX_COZY_RUN_BATCH_SIZE)
    }

    pub(crate) fn connect(
        self,
        cozy_bin: PathBuf,
        project_dir: Option<PathBuf>,
        vlm_model: String,
        fallback_machine: Option<String>,
    ) -> Result<Option<CozyLlamaJudge>> {
        let vlm_machine =
            if self.vlm_machine.is_none() && self.vlm_socket.is_none() && self.vlm_url.is_none() {
                fallback_machine
            } else {
                self.vlm_machine
            };
        let vlm_backend_count = usize::from(vlm_machine.is_some())
            + usize::from(self.vlm_socket.is_some())
            + usize::from(self.vlm_url.is_some());
        if vlm_backend_count > 1 {
            return Err(EvalError::Config(
                "specify at most one of --vlm-machine, --vlm-socket, or --vlm-url".into(),
            ));
        }
        if self.vlm_socket.is_none()
            && (self.vlm_snapshot.is_some()
                || self.vlm_store.is_some()
                || self.vlm_component.is_some())
        {
            return Err(EvalError::Config(
                "--vlm-snapshot, --vlm-store, and --vlm-component require --vlm-socket".into(),
            ));
        }
        if self.vlm_snapshot.is_none() && (self.vlm_store.is_some() || self.vlm_component.is_some())
        {
            return Err(EvalError::Config(
                "--vlm-store and --vlm-component require --vlm-snapshot".into(),
            ));
        }
        if let Some(ref snap) = self.vlm_snapshot
            && snap.as_os_str().to_string_lossy().trim().is_empty()
        {
            return Err(EvalError::Config("--vlm-snapshot must not be empty".into()));
        }

        let clamped_vlm_batch = self.vlm_batch_size.clamp(1, MAX_COZY_RUN_BATCH_SIZE);
        if let Some(vlm_mach) = vlm_machine {
            validate_vlm_machine(&vlm_mach)?;
            validate_vlm_target(&self.vlm_target)?;
            let proj_dir =
                project_dir.unwrap_or_else(|| std::env::temp_dir().join("cozy_eval_vlm_proj"));
            Ok(Some(
                CozyLlamaJudge::from_cozy_run(cozy_bin, vlm_mach, self.vlm_target, proj_dir)
                    .with_batch_size(clamped_vlm_batch),
            ))
        } else if let Some(sock) = self.vlm_socket {
            Ok(Some(
                CozyLlamaJudge::from_ipc(sock, self.vlm_devices).with_ipc_model(
                    self.vlm_snapshot,
                    self.vlm_store,
                    self.vlm_component,
                ),
            ))
        } else if let Some(url) = self.vlm_url {
            let key = self
                .vlm_api_key
                .or_else(|| std::env::var("COZY_EVAL_VLM_API_KEY").ok());
            Ok(Some(CozyLlamaJudge::from_openai_http(url, vlm_model, key)))
        } else {
            Ok(None)
        }
    }
}

/// Shared native Strassen CLIP / PickScore / DINOv2 scorer weights used by `score` and `prompt-expander`.
#[derive(Debug, Args)]
pub(crate) struct NativeScorerArgs {
    /// Path to native Strassen CLIP vision `.safetensors` weights (enables CLIP-I, and CLIP-T with text+tokenizer).
    #[arg(long)]
    pub(crate) clip_vision_model: Option<PathBuf>,
    /// Optional path to separate CLIP text `.safetensors` weights (omit if combined in `--clip-vision-model`).
    #[arg(long)]
    pub(crate) clip_text_model: Option<PathBuf>,
    /// Path to CLIP tokenizer (`tokenizer.json` file, or directory with `tokenizer.json` or `vocab.json` + `merges.txt`).
    #[arg(long)]
    pub(crate) clip_tokenizer: Option<PathBuf>,
    /// Path to native Strassen PickScore_v1 (CLIP-ViT-H/14) `.safetensors` weights.
    #[arg(long)]
    pub(crate) pickscore_model: Option<PathBuf>,
    /// Optional path to PickScore tokenizer (falls back to sibling tokenizer or `--clip-tokenizer`).
    #[arg(long)]
    pub(crate) pickscore_tokenizer: Option<PathBuf>,
    /// Path to native Strassen DINOv2 `.safetensors` weights (enables DINOv2-I subject similarity and video subject consistency).
    #[arg(long)]
    pub(crate) dinov2_weights: Option<PathBuf>,
}

pub(crate) struct LoadedNativeScorers {
    pub(crate) clip: Option<NativeClipScorer>,
    pub(crate) pickscore: Option<NativeClipScorer>,
    pub(crate) dinov2: Option<NativeDinov2Scorer>,
}

impl NativeScorerArgs {
    pub(crate) fn load(
        &self,
        shared_engine: &mut Option<Arc<Engine>>,
    ) -> Result<LoadedNativeScorers> {
        let clip = load_optional_clip_scorer(
            self.clip_vision_model.as_deref(),
            self.clip_text_model.as_deref(),
            self.clip_tokenizer.as_deref(),
            shared_engine,
        )?;
        let pickscore = load_optional_pickscore_scorer(
            self.pickscore_model.as_deref(),
            self.pickscore_tokenizer.as_deref(),
            self.clip_tokenizer.as_deref(),
            shared_engine,
        )?;
        let dinov2 = load_optional_dinov2_scorer(self.dinov2_weights.as_deref(), shared_engine)?;
        Ok(LoadedNativeScorers {
            clip,
            pickscore,
            dinov2,
        })
    }
}

/// Shared Markdown + JSON output file paths for `compare`, `null-control`, and `trajectory`.
#[derive(Debug, Args)]
pub(crate) struct ReportOutArgs {
    /// Optional output path for Markdown report.
    #[arg(long)]
    pub(crate) out_md: Option<PathBuf>,
    /// Optional output path for JSON report.
    #[arg(long)]
    pub(crate) out_json: Option<PathBuf>,
}

impl ReportOutArgs {
    pub(crate) fn write<T: Serialize>(&self, md: &str, json_value: &T) -> Result<()> {
        if let Some(p) = &self.out_md {
            write_with_parents(p, md)?;
        }
        if let Some(p) = &self.out_json {
            let pretty = serde_json::to_string_pretty(json_value)? + "\n";
            write_with_parents(p, &pretty)?;
        }
        Ok(())
    }
}

pub(crate) fn write_with_parents(path: &Path, content: &str) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    fs::write(path, content)?;
    Ok(())
}

pub(crate) fn resolve_tracks_for_suite(
    tracks: Option<&str>,
    suite: &BenchmarkSuite,
) -> Result<Vec<EvalTrack>> {
    match tracks {
        Some(csv) => parse_tracks(csv),
        None => {
            let present: Vec<EvalTrack> = suite.counts_by_track().keys().copied().collect();
            if present.is_empty() {
                Ok(EvalTrack::image_tracks().to_vec())
            } else {
                Ok(present)
            }
        }
    }
}

pub(crate) fn default_strassen_engine() -> Arc<Engine> {
    #[cfg(feature = "cuda")]
    {
        let cfg = EngineConfig::new().with_device(0).with_vmm_streaming(false);
        match Engine::cuda(cfg) {
            Ok(engine) => return engine,
            Err(err) => {
                eprintln!(
                    "warning: failed to initialize CUDA Strassen engine on device 0 ({err}); falling back to CPU"
                );
            }
        }
    }
    Engine::cpu(SmArch::Sm89)
}

pub(crate) fn load_optional_face_id_scorer(
    yunet_model: Option<&Path>,
    arcface_model: Option<&Path>,
    face_id_dir: Option<&Path>,
    shared_engine: &mut Option<Arc<Engine>>,
) -> Result<Option<NativeFaceIdScorer>> {
    let (yunet_path, arcface_path) = match (yunet_model, arcface_model, face_id_dir) {
        (None, None, None) => return Ok(None),
        (Some(y), Some(a), _) => (y.to_path_buf(), a.to_path_buf()),
        (y_opt, a_opt, Some(dir)) => {
            let (disc_y, disc_a) = discover_face_id_weights(dir)?;
            (
                y_opt.map(Path::to_path_buf).unwrap_or(disc_y),
                a_opt.map(Path::to_path_buf).unwrap_or(disc_a),
            )
        }
        (Some(_), None, None) => {
            return Err(EvalError::Config(
                "--yunet-model requires --arcface-model (or --face-id-dir)".into(),
            ));
        }
        (None, Some(_), None) => {
            return Err(EvalError::Config(
                "--arcface-model requires --yunet-model (or --face-id-dir)".into(),
            ));
        }
    };
    let engine = shared_engine
        .get_or_insert_with(default_strassen_engine)
        .clone();
    let scorer = NativeFaceIdScorer::from_safetensors_files(&yunet_path, &arcface_path, engine)?;
    Ok(Some(scorer))
}

fn load_optional_clip_scorer(
    clip_vision_model: Option<&Path>,
    clip_text_model: Option<&Path>,
    clip_tokenizer: Option<&Path>,
    shared_engine: &mut Option<Arc<Engine>>,
) -> Result<Option<NativeClipScorer>> {
    match (clip_vision_model, clip_text_model, clip_tokenizer) {
        (None, None, None) => Ok(None),
        (None, Some(_), _) | (None, _, Some(_)) => Err(EvalError::Config(
            "--clip-text-model and --clip-tokenizer require --clip-vision-model".into(),
        )),
        (Some(vision_path), text_opt, tok_opt) => {
            let engine = shared_engine
                .get_or_insert_with(default_strassen_engine)
                .clone();
            let scorer =
                NativeClipScorer::from_safetensors_files(vision_path, text_opt, tok_opt, engine)?;
            Ok(Some(scorer))
        }
    }
}

fn load_optional_pickscore_scorer(
    pickscore_model: Option<&Path>,
    pickscore_tokenizer: Option<&Path>,
    fallback_clip_tokenizer: Option<&Path>,
    shared_engine: &mut Option<Arc<Engine>>,
) -> Result<Option<NativeClipScorer>> {
    let Some(model_path) = pickscore_model else {
        if pickscore_tokenizer.is_some() {
            return Err(EvalError::Config(
                "--pickscore-tokenizer requires --pickscore-model".into(),
            ));
        }
        return Ok(None);
    };
    let tok_path = if let Some(tp) = pickscore_tokenizer {
        tp.to_path_buf()
    } else if let Some(parent) = model_path.parent()
        && (parent.join("tokenizer.json").is_file()
            || (parent.join("vocab.json").is_file() && parent.join("merges.txt").is_file()))
    {
        parent.to_path_buf()
    } else if let Some(fallback) = fallback_clip_tokenizer {
        fallback.to_path_buf()
    } else {
        return Err(EvalError::Config(
            "--pickscore-model requires --pickscore-tokenizer (or a sibling tokenizer.json / vocab.json+merges.txt)".into(),
        ));
    };
    let engine = shared_engine
        .get_or_insert_with(default_strassen_engine)
        .clone();
    let scorer = NativeClipScorer::from_pickscore_files(model_path, &tok_path, engine)?;
    Ok(Some(scorer))
}

fn load_optional_dinov2_scorer(
    dinov2_weights: Option<&Path>,
    shared_engine: &mut Option<Arc<Engine>>,
) -> Result<Option<NativeDinov2Scorer>> {
    let Some(weights_path) = dinov2_weights else {
        return Ok(None);
    };
    let engine = shared_engine
        .get_or_insert_with(default_strassen_engine)
        .clone();
    let scorer = NativeDinov2Scorer::from_safetensors_file(weights_path, engine)?;
    Ok(Some(scorer))
}

pub(crate) fn parse_tracks(csv: &str) -> Result<Vec<EvalTrack>> {
    let mut out = Vec::new();
    for part in csv.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let track: EvalTrack = part.parse()?;
        if !out.contains(&track) {
            out.push(track);
        }
    }
    if out.is_empty() {
        return Err(EvalError::Config(
            "at least one track must be specified".into(),
        ));
    }
    Ok(out)
}

pub(crate) fn parse_csv_list(csv: &str) -> Vec<String> {
    csv.split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .collect()
}

pub(crate) fn parse_model_overrides(raw: &[String]) -> Result<BTreeMap<String, String>> {
    let mut map = BTreeMap::new();
    for entry in raw {
        let Some((k, v)) = entry.split_once('=') else {
            return Err(EvalError::Config(format!(
                "invalid --model-override `{entry}` (expected `slot=ref`)"
            )));
        };
        map.insert(k.trim().to_owned(), v.trim().to_owned());
    }
    Ok(map)
}

pub(crate) fn discover_models(results_dir: &Path) -> Vec<String> {
    let Ok(entries) = fs::read_dir(results_dir) else {
        return Vec::new();
    };
    let mut names: Vec<String> = entries
        .flatten()
        .filter(|e| e.path().is_dir())
        .filter_map(|e| e.file_name().into_string().ok())
        .collect();
    names.sort();
    names
}

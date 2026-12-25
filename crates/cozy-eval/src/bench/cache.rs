//! Persistent content-addressed benchmark cache (`blobs/`, `fal/`, `cozy/`, `comfyui/`, `eval/`)
//! and idempotent importer (`seed_from_v010`) for verified v0.1.0 live & perf runs.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use jiff::Timestamp;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest as _, Sha256};

use super::schema::{
    BenchEvalScore, CacheRecord, KernelRefComparison, KernelTelemetry, TARGET_GPU_IDS,
    compare_semver_versions, normalize_gpu_id, normalize_kernel_setting_id,
};
use crate::Result;

/// The rubric, preprocessing and metric code that decides a saved score.
const METRIC_SOURCES: &[&str] = &[
    include_str!("report.rs"),
    include_str!("../protocols.rs"),
    include_str!("../metrics/clip.rs"),
    include_str!("../metrics/dinov2.rs"),
    include_str!("../metrics/edit_probe.rs"),
    include_str!("../metrics/face_id.rs"),
    include_str!("../metrics/face_models/align.rs"),
    include_str!("../metrics/face_models/arcface.rs"),
    include_str!("../metrics/face_models/matcher.rs"),
    include_str!("../metrics/face_models/mod.rs"),
    include_str!("../metrics/face_models/yunet.rs"),
    include_str!("../metrics/similarity.rs"),
    include_str!("../metrics/ssim.rs"),
    include_str!("../metrics/video.rs"),
    include_str!("../metrics/vit.rs"),
    include_str!("../metrics/vlm_judge.rs"),
];

// The dev RC version can stay fixed across scorer changes. Bind local
// measurements to the exact rubric, preprocessing and metric implementation.
static METRIC_REVISION: std::sync::LazyLock<String> = std::sync::LazyLock::new(|| {
    let mut hash = Sha256::new();
    for source in METRIC_SOURCES {
        hash.update(source.as_bytes());
    }
    hex::encode(hash.finalize())
});

/// Summary counts for each bucket in [`BenchCache`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CacheCounts {
    pub fal: usize,
    pub cozy: usize,
    pub comfyui: usize,
    pub eval: usize,
    pub blobs: usize,
}

/// Snapshot of cache contents returned by [`BenchCache::status`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CacheStatus {
    pub cache_dir: String,
    pub counts: CacheCounts,
    pub cozy_versions: Vec<String>,
    pub comfy_shas: Vec<String>,
    pub gpu_skus: Vec<String>,
    #[serde(default)]
    pub target_gpus: Vec<String>,
    pub models: Vec<String>,
    #[serde(default)]
    pub kernel_settings: Vec<String>,
}

/// Summary of a [`BenchCache::seed_from_v010`] import operation.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SeedSummary {
    pub fal_added: usize,
    pub cozy_added: usize,
    pub comfyui_added: usize,
    pub blobs_written: usize,
    pub skipped_existing: usize,
    #[serde(default)]
    pub updated_existing: usize,
}

/// Content-addressed persistent benchmark cache.
#[derive(Debug, Clone)]
pub struct BenchCache {
    root: PathBuf,
}

impl BenchCache {
    /// Open (and create subdirectories for) a benchmark cache rooted at `root`.
    pub fn open(root: impl Into<PathBuf>) -> Result<Self> {
        let root = root.into();
        for sub in ["blobs", "fal", "cozy", "comfyui", "eval", "kernel_ref"] {
            fs::create_dir_all(root.join(sub))?;
        }
        Ok(Self { root })
    }

    /// Root path of this cache.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Directory for a given track (`"fal"`, `"cozy"`, `"comfyui"`, `"eval"`, `"blobs"`).
    pub fn track_dir(&self, track: &str) -> PathBuf {
        self.root.join(track)
    }

    /// Resolve a relative blob path (e.g. `"blobs/<sha>.png"`) to an absolute path.
    pub fn blob_abs_path(&self, rel: &str) -> PathBuf {
        let p = Path::new(rel);
        if p.is_absolute() {
            p.to_path_buf()
        } else {
            self.root.join(p)
        }
    }

    /// Store raw media bytes into `blobs/<sha256>.<ext>` and return `(sha256, rel_path)`.
    pub fn store_blob(&self, bytes: &[u8], ext: &str) -> Result<(String, String)> {
        self.put_blob_bytes(bytes, ext)
    }

    /// Store raw media bytes into `blobs/<sha256>.<ext>` and return `(sha256, rel_path)`.
    pub fn put_blob_bytes(&self, bytes: &[u8], ext: &str) -> Result<(String, String)> {
        let sha = hex::encode(Sha256::digest(bytes));
        let clean_ext = ext.trim_start_matches('.').to_ascii_lowercase();
        let ext_final = if clean_ext.is_empty() {
            "bin"
        } else {
            clean_ext.as_str()
        };
        let rel = format!("blobs/{sha}.{ext_final}");
        let abs = self.root.join(&rel);
        if !abs.is_file() {
            fs::create_dir_all(self.root.join("blobs"))?;
            fs::write(&abs, bytes)?;
        }
        Ok((sha, rel))
    }

    /// Store an existing file on disk into `blobs/<sha256>.<ext>` and return `(sha256, rel_path)`.
    pub fn put_blob_file(&self, path: &Path) -> Result<(String, String)> {
        let bytes = fs::read(path)?;
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("png");
        self.put_blob_bytes(&bytes, ext)
    }

    /// Bound memory when identifying multi-GB scorer weights and video inputs.
    pub fn input_digest(path: &Path) -> Result<String> {
        use std::io::Read;
        let mut f = fs::File::open(path)?;
        let mut h = Sha256::new();
        let mut buf = [0u8; 65536];
        loop {
            let n = f.read(&mut buf)?;
            if n == 0 {
                return Ok(hex::encode(h.finalize()));
            }
            h.update(&buf[..n]);
        }
    }

    /// Compute a file's SHA-256 hex digest, or `"missing:<filename>"` if the file is absent.
    pub fn file_sha256(path: &Path) -> String {
        match Self::input_digest(path) {
            Ok(sha) => sha,
            Err(_) => {
                let name = path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("unknown");
                format!("missing:{name}")
            }
        }
    }

    /// Look up a cached [`CacheRecord`] by track and key.
    pub fn get_record(&self, track: &str, key: &str) -> Result<Option<CacheRecord>> {
        let path = self.track_dir(track).join(format!("{key}.json"));
        if !path.is_file() {
            return Ok(None);
        }
        let raw = fs::read_to_string(&path)?;
        let rec: CacheRecord = serde_json::from_str(&raw)?;
        Ok(Some(rec))
    }

    /// Persist a [`CacheRecord`] into `<root>/<track>/<cache_key>.json`.
    pub fn put_record(&self, record: &CacheRecord) -> Result<PathBuf> {
        let dir = self.track_dir(&record.track);
        fs::create_dir_all(&dir)?;
        let path = dir.join(format!("{}.json", record.cache_key));
        let body = serde_json::to_string_pretty(record)? + "\n";
        fs::write(&path, body)?;
        Ok(path)
    }

    /// List all [`CacheRecord`] entries for a given track (`"fal"`, `"cozy"`, `"comfyui"`).
    pub fn list_records(&self, track: &str) -> Result<Vec<CacheRecord>> {
        let dir = self.track_dir(track);
        if !dir.is_dir() {
            return Ok(Vec::new());
        }
        let mut out = Vec::new();
        for entry in fs::read_dir(&dir)?.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            if let Ok(raw) = fs::read_to_string(&path)
                && let Ok(rec) = serde_json::from_str::<CacheRecord>(&raw)
            {
                out.push(rec);
            }
        }
        out.sort_by(|a, b| a.cache_key.cmp(&b.cache_key));
        Ok(out)
    }

    /// Look up a cached [`BenchEvalScore`] by eval cache key.
    pub fn get_eval(&self, key: &str) -> Result<Option<BenchEvalScore>> {
        let path = self.track_dir("eval").join(format!("{key}.json"));
        if !path.is_file() {
            return Ok(None);
        }
        let raw = fs::read_to_string(&path)?;
        let score: BenchEvalScore = serde_json::from_str(&raw)?;
        Ok(Some(score))
    }

    /// Persist a [`BenchEvalScore`] into `eval/<key>.json`.
    pub fn put_eval(&self, key: &str, score: &BenchEvalScore) -> Result<PathBuf> {
        let dir = self.track_dir("eval");
        fs::create_dir_all(&dir)?;
        let path = dir.join(format!("{key}.json"));
        let body = serde_json::to_string_pretty(score)? + "\n";
        fs::write(&path, body)?;
        Ok(path)
    }

    /// Load all cached [`BenchEvalScore`] entries keyed by filename stem (eval cache key).
    pub fn list_evals(&self) -> Result<BTreeMap<String, BenchEvalScore>> {
        let dir = self.track_dir("eval");
        let mut map = BTreeMap::new();
        if !dir.is_dir() {
            return Ok(map);
        }
        for entry in fs::read_dir(&dir)?.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
                continue;
            };
            if let Ok(raw) = fs::read_to_string(&path)
                && let Ok(score) = serde_json::from_str::<BenchEvalScore>(&raw)
            {
                map.insert(stem.to_owned(), score);
            }
        }
        Ok(map)
    }

    /// Look up a cached paired [`KernelRefComparison`] (`kernel_ref/<key>.json`).
    pub fn get_kernel_ref(&self, key: &str) -> Result<Option<KernelRefComparison>> {
        let path = self.track_dir("kernel_ref").join(format!("{key}.json"));
        if !path.is_file() {
            return Ok(None);
        }
        let raw = fs::read_to_string(&path)?;
        let cmp: KernelRefComparison = serde_json::from_str(&raw)?;
        Ok(Some(cmp))
    }

    /// Persist a paired [`KernelRefComparison`] into `kernel_ref/<key>.json`.
    pub fn put_kernel_ref(&self, key: &str, cmp: &KernelRefComparison) -> Result<PathBuf> {
        let dir = self.track_dir("kernel_ref");
        fs::create_dir_all(&dir)?;
        let path = dir.join(format!("{key}.json"));
        let body = serde_json::to_string_pretty(cmp)? + "\n";
        fs::write(&path, body)?;
        Ok(path)
    }

    /// Summarize cache occupancy, Cozy versions, ComfyUI SHAs, GPU SKUs, and models.
    pub fn status(&self) -> Result<CacheStatus> {
        let fal = self.list_records("fal")?;
        let cozy = self.list_records("cozy")?;
        let comfyui = self.list_records("comfyui")?;
        let evals = self.list_evals()?;
        let blobs = fs::read_dir(self.track_dir("blobs"))
            .map(|rd| rd.flatten().filter(|e| e.path().is_file()).count())
            .unwrap_or(0);

        let mut cozy_versions = BTreeSet::new();
        let mut comfy_shas = BTreeSet::new();
        let mut gpu_skus = BTreeSet::new();
        let mut models = BTreeSet::new();
        let mut kernel_settings = BTreeSet::new();

        for r in fal.iter().chain(cozy.iter()).chain(comfyui.iter()) {
            models.insert(r.model.clone());
            if let Some(ref v) = r.cozy_version
                && !v.is_empty()
            {
                cozy_versions.insert(v.clone());
            }
            if let Some(ref g) = r.gpu_sku
                && !g.is_empty()
            {
                gpu_skus.insert(normalize_gpu_id(g));
            }
            if let Some(ref ks) = r.kernel_setting
                && !ks.is_empty()
            {
                kernel_settings.insert(normalize_kernel_setting_id(ks));
            }
            if let Some(sha) = r
                .comfy_fingerprint
                .get("comfyui_sha")
                .and_then(Value::as_str)
                && !sha.is_empty()
            {
                comfy_shas.insert(sha.to_owned());
            }
        }

        let mut cozy_versions: Vec<String> = cozy_versions.into_iter().collect();
        cozy_versions.sort_by(|a, b| compare_semver_versions(a, b));

        Ok(CacheStatus {
            cache_dir: self.root.to_string_lossy().into_owned(),
            counts: CacheCounts {
                fal: fal.len(),
                cozy: cozy.len(),
                comfyui: comfyui.len(),
                eval: evals.len(),
                blobs,
            },
            cozy_versions,
            comfy_shas: comfy_shas.into_iter().collect(),
            gpu_skus: gpu_skus.into_iter().collect(),
            target_gpus: TARGET_GPU_IDS.iter().map(|s| (*s).to_owned()).collect(),
            models: models.into_iter().collect(),
            kernel_settings: kernel_settings.into_iter().collect(),
        })
    }

    /// Import existing verified v0.1.0 outputs from `<v010_dir>/live/{contract.json,ocr.json}` into
    /// this cache, copying reference images into `blobs/` so `cozy-eval bench report` can compute
    /// real SSIM, MS-SSIM, PSNR, copy-paste guard, and OCR scores automatically.
    ///
    /// Text-only `NO_BLOB` rows from `perf/live-tables.md` (and any `live/contract.json` row
    /// missing its media blob) are skipped unless `include_text_only_perf` is explicitly `true`.
    ///
    /// Idempotent: skips already-complete entries and repairs stale records whose `ref_sha256s`
    /// contain `"missing:..."` or lack reference blobs / precision / OCR metadata.
    pub fn seed_from_v010(
        &self,
        v010_dir: &Path,
        include_text_only_perf: bool,
    ) -> Result<SeedSummary> {
        let mut summary = SeedSummary::default();
        let mut existing_by_logical: BTreeMap<String, CacheRecord> = BTreeMap::new();
        for track in ["fal", "cozy", "comfyui"] {
            for rec in self.list_records(track)? {
                existing_by_logical.insert(logical_identity(&rec), rec);
            }
        }

        let now = Timestamp::now().to_string();

        // Load pre-extracted v0.1.0 OCR strings (`live/ocr.json`) keyed by relative path
        // (e.g. `"live/fibo-2/poster_cozy.png"` -> extracted text).
        let live_dir = v010_dir.join("live");
        let ocr_by_rel: BTreeMap<String, String> = fs::read_to_string(live_dir.join("ocr.json"))
            .ok()
            .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
            .and_then(|v| v.as_object().cloned())
            .map(|obj| {
                obj.into_iter()
                    .filter_map(|(k, v)| {
                        v.get("text")
                            .and_then(Value::as_str)
                            .map(|t| (k, t.to_owned()))
                    })
                    .collect()
            })
            .unwrap_or_default();

        // 1. Seed live/contract.json (fal.ai, Cozy v0.1.0 raw, Cozy v0.1.0 qwen4 rewritten).
        let contract_path = live_dir.join("contract.json");
        if contract_path.is_file() {
            let raw = fs::read_to_string(&contract_path)?;
            let doc: Value = serde_json::from_str(&raw)?;
            if let Some(rows) = doc.get("rows").and_then(Value::as_array) {
                for row in rows {
                    let Some(model) = row.get("model").and_then(Value::as_str) else {
                        continue;
                    };
                    let Some(case_id) = row.get("case").and_then(Value::as_str) else {
                        continue;
                    };
                    let Some(raw_arm) = row.get("arm").and_then(Value::as_str) else {
                        continue;
                    };
                    let (track, arm, cozy_version, gpu_sku, file_suffix) = match raw_arm {
                        "fal" => ("fal", "fal", None, None, "fal"),
                        "cozy" => (
                            "cozy",
                            "raw",
                            Some("v0.1.0".to_owned()),
                            Some("h100-sxm5-80gb".to_owned()),
                            "cozy",
                        ),
                        "rewritten_cozy" => (
                            "cozy",
                            "qwen4",
                            Some("v0.1.0".to_owned()),
                            Some("h100-sxm5-80gb".to_owned()),
                            "rewritten_cozy",
                        ),
                        _ => continue,
                    };

                    let model_dir = live_dir.join(model);
                    let meta_json_path = model_dir.join(format!("{case_id}_{file_suffix}.json"));
                    let detail: Option<Value> = fs::read_to_string(&meta_json_path)
                        .ok()
                        .and_then(|s| serde_json::from_str(&s).ok());

                    let png_path = model_dir.join(format!("{case_id}_{file_suffix}.png"));
                    let (output_sha256, output_blob) = if png_path.is_file() {
                        let existed_before = row
                            .get("sha256")
                            .and_then(Value::as_str)
                            .is_some_and(|h| self.root.join(format!("blobs/{h}.png")).is_file());
                        let (sha, rel) = self.put_blob_file(&png_path)?;
                        if !existed_before {
                            summary.blobs_written += 1;
                        }
                        (Some(sha), Some(rel))
                    } else if include_text_only_perf {
                        (
                            row.get("sha256").and_then(Value::as_str).map(str::to_owned),
                            None,
                        )
                    } else {
                        continue;
                    };

                    let (width, height) = parse_resolution_pair(
                        row.get("resolution").and_then(Value::as_str),
                        detail.as_ref(),
                    );
                    let prompt_sent = detail
                        .as_ref()
                        .and_then(|d| d.get("prompt").and_then(Value::as_str))
                        .or_else(|| row.get("prompt").and_then(Value::as_str))
                        .unwrap_or_default()
                        .to_owned();
                    let prompt_original = detail
                        .as_ref()
                        .and_then(|d| d.get("prompt_original").and_then(Value::as_str))
                        .map(str::to_owned)
                        .unwrap_or_else(|| prompt_sent.clone());

                    let raw_refs: Vec<String> = detail
                        .as_ref()
                        .and_then(|d| d.get("refs").and_then(Value::as_array))
                        .map(|arr| {
                            arr.iter()
                                .filter_map(Value::as_str)
                                .map(str::to_owned)
                                .collect()
                        })
                        .unwrap_or_default();
                    let (ref_paths, ref_sha256s) =
                        self.import_ref_blobs(&raw_refs, v010_dir, &[], &mut summary)?;

                    let wall_s = row.get("seconds").and_then(Value::as_f64);
                    let execution_s = row.get("execution_s").and_then(Value::as_f64);
                    let steps = row.get("steps").and_then(Value::as_u64).map(|n| n as u32);
                    let precision = row
                        .get("precision")
                        .and_then(Value::as_str)
                        .map(str::to_owned);
                    let lane = detail
                        .as_ref()
                        .and_then(|d| d.get("models").and_then(Value::as_array))
                        .and_then(|arr| {
                            arr.iter()
                                .find(|m| m.get("slot").and_then(Value::as_str) == Some("model"))
                                .or_else(|| arr.first())
                        })
                        .and_then(|m| m.get("lane").and_then(Value::as_str))
                        .map(str::to_owned);
                    let worker_sha = row
                        .get("worker")
                        .and_then(Value::as_str)
                        .map(str::to_owned);
                    let run_id = row.get("run").and_then(Value::as_str).map(str::to_owned);
                    let fal_endpoint = row
                        .get("endpoint")
                        .and_then(Value::as_str)
                        .map(str::to_owned);
                    let seed = detail
                        .as_ref()
                        .and_then(|d| d.get("seed").and_then(Value::as_u64))
                        .or(Some(42));
                    let rewrite_s = if arm == "qwen4" {
                        let rw_path = model_dir.join(format!("{case_id}_rewritten_prompt.json"));
                        fs::read_to_string(&rw_path)
                            .ok()
                            .and_then(|s| serde_json::from_str::<Value>(&s).ok())
                            .and_then(|v| v.get("sec").and_then(Value::as_f64))
                            .or_else(|| {
                                detail
                                    .as_ref()
                                    .and_then(|d| d.get("rewrite"))
                                    .and_then(|rw| rw.get("sec"))
                                    .and_then(Value::as_f64)
                            })
                    } else {
                        None
                    };

                    let mut metadata = BTreeMap::new();
                    let ocr_rel_key = format!("live/{model}/{case_id}_{file_suffix}.png");
                    if let Some(ocr_text) = ocr_by_rel.get(&ocr_rel_key) {
                        metadata.insert(
                            "v010_ocr_text".to_owned(),
                            Value::String(ocr_text.clone()),
                        );
                    }

                    let cache_key = if track == "fal" {
                        fal_cache_key(
                            model,
                            case_id,
                            fal_endpoint.as_deref().unwrap_or(""),
                            &prompt_sent,
                            &ref_sha256s,
                            seed,
                            width,
                            height,
                        )?
                    } else {
                        cozy_cache_key(
                            cozy_version.as_deref().unwrap_or("v0.1.0"),
                            worker_sha.as_deref(),
                            model,
                            case_id,
                            arm,
                            gpu_sku.as_deref(),
                            lane.as_deref(),
                            precision.as_deref(),
                            &prompt_sent,
                            &ref_sha256s,
                            seed,
                            steps,
                            width,
                            height,
                        )?
                    };

                    let notes = if track == "cozy" {
                        let machine = row
                            .get("machine")
                            .and_then(Value::as_str)
                            .unwrap_or("moritaka");
                        format!("Seeded from v0.1.0 live run on {machine}")
                    } else {
                        String::new()
                    };

                    let rec = CacheRecord {
                        arm: arm.to_owned(),
                        cache_key,
                        case_id: case_id.to_owned(),
                        cold_s: None,
                        comfy_fingerprint: BTreeMap::new(),
                        cozy_version,
                        created_at: now.clone(),
                        error: None,
                        execution_s,
                        fal_endpoint,
                        gpu_sku,
                        height,
                        kernel_setting: None,
                        lane,
                        media_kind: "image".to_owned(),
                        metadata,
                        model: model.to_owned(),
                        notes,
                        output_blob,
                        output_sha256,
                        precision,
                        prompt_original,
                        prompt_sent,
                        ref_paths,
                        ref_sha256s,
                        rewrite_s,
                        run_id,
                        seed,
                        source: "seed:v010".to_owned(),
                        status: "ok".to_owned(),
                        steps,
                        telemetry: KernelTelemetry::default(),
                        track: track.to_owned(),
                        wall_s,
                        warm_median_s: None,
                        warm_times_s: Vec::new(),
                        width,
                        worker_sha,
                    };

                    upsert_seeded_record(self, rec, &mut existing_by_logical, &mut summary)?;
                }
            }
        }

        // 2. Optionally seed text-only perf/live-tables.md rows (`NO_BLOB`) only when explicitly requested.
        if include_text_only_perf {
            let tables_path = v010_dir.join("perf").join("live-tables.md");
            if tables_path.is_file() {
                let md = fs::read_to_string(&tables_path)?;
                seed_perf_tables_md(
                    self,
                    &md,
                    &now,
                    &mut existing_by_logical,
                    &mut summary,
                )?;
            }
        }

        Ok(summary)
    }

    /// Resolve reference image paths (from live metadata, `<v010_dir>/perf/fixtures/`, or canonical
    /// fallback paths), copy each existing image into `cache/blobs/`, and return
    /// `(blob_rel_paths, sha256s)`.
    fn import_ref_blobs(
        &self,
        raw_refs: &[String],
        v010_dir: &Path,
        fallback_refs: &[String],
        summary: &mut SeedSummary,
    ) -> Result<(Vec<String>, Vec<String>)> {
        let resolve_one = |rp: &str| -> Option<PathBuf> {
            let p = Path::new(rp);
            if p.is_file() {
                return Some(p.to_path_buf());
            }
            let in_cache = self.blob_abs_path(rp);
            if in_cache.is_file() {
                return Some(in_cache);
            }
            let in_v010 = v010_dir.join(rp);
            if in_v010.is_file() {
                return Some(in_v010);
            }
            let in_perf = v010_dir.join("perf").join(rp);
            if in_perf.is_file() {
                return Some(in_perf);
            }
            None
        };

        let resolved_raw: Vec<Option<PathBuf>> = raw_refs.iter().map(|r| resolve_one(r)).collect();
        let chosen: Vec<PathBuf> =
            if !resolved_raw.is_empty() && resolved_raw.iter().all(Option::is_some) {
                resolved_raw.into_iter().flatten().collect()
            } else {
                let resolved_fb: Vec<PathBuf> =
                    fallback_refs.iter().filter_map(|r| resolve_one(r)).collect();
                if !resolved_fb.is_empty() {
                    resolved_fb
                } else {
                    resolved_raw.into_iter().flatten().collect()
                }
            };

        let mut blob_paths = Vec::with_capacity(chosen.len());
        let mut shas = Vec::with_capacity(chosen.len());
        for abs in chosen {
            let ext = abs
                .extension()
                .and_then(|s| s.to_str())
                .unwrap_or("jpg")
                .to_ascii_lowercase();
            let bytes = fs::read(&abs)?;
            let sha = hex::encode(Sha256::digest(&bytes));
            let rel = format!("blobs/{sha}.{ext}");
            let dst = self.root.join(&rel);
            if !dst.is_file() {
                fs::create_dir_all(self.root.join("blobs"))?;
                fs::write(&dst, &bytes)?;
                summary.blobs_written += 1;
            }
            blob_paths.push(rel);
            shas.push(sha);
        }
        Ok((blob_paths, shas))
    }
}

/// Canonical SHA-256 key (`fal-<24hex>`) for a fal.ai benchmark request.
#[allow(clippy::too_many_arguments)]
pub fn fal_cache_key(
    model: &str,
    case_id: &str,
    endpoint: &str,
    prompt_sent: &str,
    ref_sha256s: &[String],
    seed: Option<u64>,
    width: Option<u32>,
    height: Option<u32>,
) -> Result<String> {
    canonical_prefixed_key(
        "fal",
        &json!({
            "track": "fal",
            "model": model,
            "case_id": case_id,
            "endpoint": endpoint,
            "prompt_sent": prompt_sent,
            "ref_sha256s": ref_sha256s,
            "seed": seed,
            "width": width,
            "height": height,
        }),
    )
}

/// Canonical SHA-256 key (`cozy-<24hex>`) for a Cozy benchmark run.
#[allow(clippy::too_many_arguments)]
pub fn cozy_cache_key(
    cozy_version: &str,
    worker_sha: Option<&str>,
    model: &str,
    case_id: &str,
    arm: &str,
    gpu_sku: Option<&str>,
    lane: Option<&str>,
    precision: Option<&str>,
    prompt_sent: &str,
    ref_sha256s: &[String],
    seed: Option<u64>,
    steps: Option<u32>,
    width: Option<u32>,
    height: Option<u32>,
) -> Result<String> {
    canonical_prefixed_key(
        "cozy",
        &json!({
            "track": "cozy",
            "cozy_version": cozy_version,
            "worker_sha": worker_sha,
            "model": model,
            "case_id": case_id,
            "arm": arm,
            "gpu_sku": gpu_sku.map(normalize_gpu_id),
            "lane": lane,
            "precision": precision,
            "prompt_sent": prompt_sent,
            "ref_sha256s": ref_sha256s,
            "seed": seed,
            "steps": steps,
            "width": width,
            "height": height,
        }),
    )
}

/// Canonical SHA-256 key (`cozy-<24hex>`) for a Cozy benchmark run with an optional explicit
/// kernel setting pin.
///
/// When `kernel_setting` is `None`, delegates identically to [`cozy_cache_key`] so default
/// unpinned cache keys remain 100% backward-compatible. When `Some(setting)`, hashes
/// `"kernel_setting"` into the canonical payload so kernel-sweep runs are keyed by
/// `(cozy_version, worker_sha, gpu_sku, model, case_id, kernel_setting, ...)` and NEVER
/// overwrite default runs.
#[allow(clippy::too_many_arguments)]
pub fn cozy_kernel_cache_key(
    cozy_version: &str,
    worker_sha: Option<&str>,
    model: &str,
    case_id: &str,
    arm: &str,
    gpu_sku: Option<&str>,
    lane: Option<&str>,
    precision: Option<&str>,
    kernel_setting: Option<&str>,
    prompt_sent: &str,
    ref_sha256s: &[String],
    seed: Option<u64>,
    steps: Option<u32>,
    width: Option<u32>,
    height: Option<u32>,
) -> Result<String> {
    let Some(raw_ks) = kernel_setting.filter(|s| !s.trim().is_empty()) else {
        return cozy_cache_key(
            cozy_version,
            worker_sha,
            model,
            case_id,
            arm,
            gpu_sku,
            lane,
            precision,
            prompt_sent,
            ref_sha256s,
            seed,
            steps,
            width,
            height,
        );
    };
    let norm_ks = normalize_kernel_setting_id(raw_ks);
    canonical_prefixed_key(
        "cozy",
        &json!({
            "track": "cozy",
            "cozy_version": cozy_version,
            "worker_sha": worker_sha,
            "model": model,
            "case_id": case_id,
            "arm": arm,
            "gpu_sku": gpu_sku.map(normalize_gpu_id),
            "lane": lane,
            "precision": precision,
            "kernel_setting": norm_ks,
            "prompt_sent": prompt_sent,
            "ref_sha256s": ref_sha256s,
            "seed": seed,
            "steps": steps,
            "width": width,
            "height": height,
        }),
    )
}

/// Canonical SHA-256 key (`kref-<24hex>`) for a cached paired structural quality comparison
/// between a candidate kernel output and the exact `cudnn9` reference output.
pub fn kernel_ref_cache_key(
    ref_output_sha256: &str,
    cand_output_sha256: &str,
    ref_kernel: &str,
    cand_kernel: &str,
) -> Result<String> {
    canonical_prefixed_key(
        "kref",
        &json!({
            "implementation": METRIC_REVISION.as_str(),
            "frames": crate::metrics::video::DEFAULT_VIDEO_KEYFRAMES,
            "ref_output_sha256": ref_output_sha256,
            "cand_output_sha256": cand_output_sha256,
            "ref_kernel": normalize_kernel_setting_id(ref_kernel),
            "cand_kernel": normalize_kernel_setting_id(cand_kernel),
        }),
    )
}

/// Canonical SHA-256 key (`comfy-<24hex>`) for a ComfyUI benchmark cell, fingerprinted by
/// `comfyui_sha`, `custom_nodes`, `comfy_kitchen`, `torch`, `gpu_sku`, and runtime `flags`.
#[allow(clippy::too_many_arguments)]
pub fn comfy_cache_key(
    model: &str,
    case_id: &str,
    gpu_sku: &str,
    comfy_fingerprint: &BTreeMap<String, Value>,
    prompt_sent: &str,
    ref_sha256s: &[String],
    seed: Option<u64>,
    steps: Option<u32>,
    width: Option<u32>,
    height: Option<u32>,
) -> Result<String> {
    canonical_prefixed_key(
        "comfy",
        &json!({
            "track": "comfyui",
            "model": model,
            "case_id": case_id,
            "gpu_sku": normalize_gpu_id(gpu_sku),
            "comfy_fingerprint": comfy_fingerprint,
            "prompt_sent": prompt_sent,
            "ref_sha256s": ref_sha256s,
            "seed": seed,
            "steps": steps,
            "width": width,
            "height": height,
        }),
    )
}

/// Canonical SHA-256 key (`eval-<24hex>`) for a cached `cozy-eval` quality score.
pub fn eval_cache_key(
    output_sha256: &str,
    case_id: &str,
    prompt_original: &str,
    ref_sha256s: &[String],
    judge_tag: &str,
) -> Result<String> {
    canonical_prefixed_key(
        "eval",
        &json!({
            "output_sha256": output_sha256,
            "case_id": case_id,
            "prompt_original": prompt_original,
            "ref_sha256s": ref_sha256s,
            "implementation": METRIC_REVISION.as_str(),
            "judge_tag": judge_tag,
        }),
    )
}

/// Preserve existing keys for reference-free runs. A role change can change
/// the bytes sent to the model even when every reference digest is identical.
pub(crate) fn with_edit_roles(key: String, roles: &[bool]) -> Result<String> {
    if roles.is_empty() {
        return Ok(key);
    }
    canonical_prefixed_key("cozy", &json!({"render": key, "edit_roles": roles}))
}

fn canonical_prefixed_key(prefix: &str, payload: &Value) -> Result<String> {
    let bytes = serde_json_canonicalizer::to_vec(payload)?;
    let full = hex::encode(Sha256::digest(&bytes));
    Ok(format!("{prefix}-{}", &full[..24]))
}

fn logical_identity(rec: &CacheRecord) -> String {
    format!(
        "{}::{}::{}::{}::{}::{}::{}",
        rec.track,
        rec.model,
        rec.case_id,
        rec.arm,
        rec.cozy_version.as_deref().unwrap_or(""),
        rec.gpu_sku
            .as_deref()
            .map(normalize_gpu_id)
            .unwrap_or_default(),
        rec.kernel_setting
            .as_deref()
            .map(normalize_kernel_setting_id)
            .unwrap_or_default(),
    )
}

fn parse_resolution_pair(
    resolution: Option<&str>,
    detail: Option<&Value>,
) -> (Option<u32>, Option<u32>) {
    if let Some(res) = resolution
        && let Some((w_s, h_s)) = res.split_once('x').or_else(|| res.split_once('×'))
        && let (Ok(w), Ok(h)) = (w_s.trim().parse::<u32>(), h_s.trim().parse::<u32>())
    {
        return (Some(w), Some(h));
    }
    let w = detail
        .and_then(|d| d.get("w").and_then(Value::as_u64))
        .map(|n| n as u32);
    let h = detail
        .and_then(|d| d.get("h").and_then(Value::as_u64))
        .map(|n| n as u32);
    (w, h)
}

/// Map a workload row name from `perf/live-tables.md` to `(model_id, case_id, media_kind)`.
fn map_perf_workload(name: &str) -> Option<(&'static str, &'static str, &'static str)> {
    match name.trim() {
        "FLUX.2 Dev Turbo" => Some(("flux-2", "perf_flux2_dev_turbo", "image")),
        "Fibo-2 Turbo Ref Edit" => Some(("fibo-2-turbo", "perf_fibo2_turbo_ref_edit", "image")),
        "Fibo-2 Turbo T2I" => Some(("fibo-2-turbo", "perf_fibo2_turbo_t2i", "image")),
        "Ideogram 4.6" => Some(("ideogram-4-6", "perf_ideogram_4_6", "image")),
        "MOSS-Image SFT" => Some(("moss-image", "perf_moss_image_sft", "image")),
        "MiniMax H3 Turbo 15s" => Some(("minimax-h3", "perf_minimax_h3_turbo_15s", "video")),
        "P-H3-Image" => Some(("p-h3-image", "perf_p_h3_image", "image")),
        "RelayVSR INT8" => Some(("relay-vsr", "perf_relay_vsr", "video")),
        "SDXL 4096² HiDiffusion" | "SDXL 4096^2 HiDiffusion" => {
            Some(("sdxl", "perf_sdxl_4k_hidiffusion", "image"))
        }
        _ => None,
    }
}

fn parse_pair_seconds(cell: &str) -> (Option<f64>, Option<f64>) {
    let Some((left, right)) = cell.split_once('/') else {
        return (None, None);
    };
    let parse_one = |s: &str| -> Option<f64> {
        let t = s.trim().trim_end_matches('s');
        if t.is_empty() || t == "—" || t == "-" || t == "N/A" {
            None
        } else {
            t.parse::<f64>().ok()
        }
    };
    (parse_one(left), parse_one(right))
}

fn upsert_seeded_record(
    cache: &BenchCache,
    rec: CacheRecord,
    existing_by_logical: &mut BTreeMap<String, CacheRecord>,
    summary: &mut SeedSummary,
) -> Result<()> {
    let logical = logical_identity(&rec);
    if let Some(existing) = existing_by_logical.get(&logical) {
        let existing_has_missing_ref = existing
            .ref_sha256s
            .iter()
            .any(|s| s.starts_with("missing:"))
            || existing
                .ref_paths
                .iter()
                .any(|p| !cache.blob_abs_path(p).is_file());
        let needs_repair = (existing_has_missing_ref && !rec.ref_paths.is_empty())
            || (existing.ref_paths.is_empty() && !rec.ref_paths.is_empty())
            || (existing.precision.is_none() && rec.precision.is_some())
            || (existing.lane.is_none() && rec.lane.is_some())
            || (existing.rewrite_s.is_none() && rec.rewrite_s.is_some())
            || (!existing.metadata.contains_key("v010_ocr_text")
                && rec.metadata.contains_key("v010_ocr_text"))
            || (!existing.metadata.contains_key("precision_mismatch")
                && rec.metadata.contains_key("precision_mismatch"))
            || (!existing.metadata.contains_key("hidiffusion_recipe")
                && rec.metadata.contains_key("hidiffusion_recipe"));

        if !needs_repair {
            summary.skipped_existing += 1;
            return Ok(());
        }

        if existing.cache_key != rec.cache_key {
            let old_path = cache
                .track_dir(&existing.track)
                .join(format!("{}.json", existing.cache_key));
            let _ = fs::remove_file(old_path);
        }
        cache.put_record(&rec)?;
        existing_by_logical.insert(logical, rec);
        summary.updated_existing += 1;
        return Ok(());
    }

    if cache.get_record(&rec.track, &rec.cache_key)?.is_some() {
        summary.skipped_existing += 1;
        return Ok(());
    }

    let track = rec.track.clone();
    cache.put_record(&rec)?;
    existing_by_logical.insert(logical, rec);
    match track.as_str() {
        "fal" => summary.fal_added += 1,
        "comfyui" => summary.comfyui_added += 1,
        _ => summary.cozy_added += 1,
    }
    Ok(())
}

fn historical_perf_precision(
    case_id: &str,
    track: &str,
) -> (Option<String>, Option<String>, BTreeMap<String, Value>) {
    let mut meta = BTreeMap::new();
    match (case_id, track) {
        ("perf_flux2_dev_turbo", "cozy") => {
            meta.insert("precision_mismatch".to_owned(), Value::Bool(true));
            meta.insert(
                "precision_mismatch_reason".to_owned(),
                Value::String(
                    "v0.1.0 ran Cozy black-forest-labs/flux-2-dev@0.1.0 int8_conv_rot vs ComfyUI flux2_dev_fp8mixed.safetensors"
                        .to_owned(),
                ),
            );
            (Some("int8".to_owned()), Some("int8_conv_rot".to_owned()), meta)
        }
        ("perf_flux2_dev_turbo", "comfyui") => {
            meta.insert("precision_mismatch".to_owned(), Value::Bool(true));
            meta.insert(
                "precision_mismatch_reason".to_owned(),
                Value::String(
                    "v0.1.0 ran ComfyUI flux2_dev_fp8mixed.safetensors (--fast fp8_matrix_mult) vs Cozy int8_conv_rot"
                        .to_owned(),
                ),
            );
            (Some("fp8".to_owned()), Some("fp8mixed".to_owned()), meta)
        }
        ("perf_sdxl_4k_hidiffusion", "cozy") => {
            meta.insert(
                "hidiffusion_recipe".to_owned(),
                Value::String("official-hidiffusion-0.1.10".to_owned()),
            );
            (Some("bf16".to_owned()), Some("bf16".to_owned()), meta)
        }
        ("perf_sdxl_4k_hidiffusion", "comfyui") => {
            meta.insert(
                "hidiffusion_recipe".to_owned(),
                Value::String("jankhidiffusion-sdxl-ultra-broken".to_owned()),
            );
            meta.insert(
                "visual_qualification".to_owned(),
                Value::String("failed_repetitive_golden_textures".to_owned()),
            );
            (Some("fp8".to_owned()), Some("fp8_e4m3fn".to_owned()), meta)
        }
        _ => (None, None, meta),
    }
}

fn seed_perf_tables_md(
    cache: &BenchCache,
    md: &str,
    now: &str,
    existing_by_logical: &mut BTreeMap<String, CacheRecord>,
    summary: &mut SeedSummary,
) -> Result<()> {
    let mut section = 0usize; // 1 = Cozy vs ComfyUI, 2 = first vs updated integration
    let mut header_gpus: Vec<String> = Vec::new();

    for raw_line in md.lines() {
        let line = raw_line.trim();
        if line.starts_with("## ") {
            header_gpus.clear();
            let lower = line.to_ascii_lowercase();
            if lower.contains("comfyui") {
                section = 1;
            } else if lower.contains("first integration") {
                section = 2;
            } else {
                section = 0;
            }
            continue;
        }
        if section == 0 || !line.starts_with('|') {
            continue;
        }
        let cells: Vec<&str> = line
            .trim_matches('|')
            .split('|')
            .map(str::trim)
            .collect();
        if cells.len() < 2 {
            continue;
        }
        if cells[0].eq_ignore_ascii_case("workload") {
            header_gpus = cells[1..].iter().map(|c| normalize_gpu_id(c)).collect();
            continue;
        }
        if cells[0].starts_with("---") || header_gpus.is_empty() {
            continue;
        }
        let Some((model_id, case_id, media_kind)) = map_perf_workload(cells[0]) else {
            continue;
        };

        let (perf_ref_paths, perf_ref_shas): (Vec<String>, Vec<String>) = (Vec::new(), Vec::new());

        for (idx, gpu_sku) in header_gpus.iter().enumerate() {
            let Some(cell) = cells.get(idx + 1) else {
                continue;
            };
            let (first_s, second_s) = parse_pair_seconds(cell);

            if section == 1 {
                if let Some(cozy_s) = first_s {
                    let (lane, precision, metadata) = historical_perf_precision(case_id, "cozy");
                    let key = cozy_cache_key(
                        "v0.1.0-perf",
                        Some("3b0449c4"),
                        model_id,
                        case_id,
                        "raw",
                        Some(gpu_sku),
                        lane.as_deref(),
                        precision.as_deref(),
                        "",
                        &perf_ref_shas,
                        None,
                        None,
                        None,
                        None,
                    )?;
                    let rec = CacheRecord {
                        arm: "raw".to_owned(),
                        cache_key: key,
                        case_id: case_id.to_owned(),
                        cold_s: None,
                        comfy_fingerprint: BTreeMap::new(),
                        cozy_version: Some("v0.1.0-perf".to_owned()),
                        created_at: now.to_owned(),
                        error: None,
                        execution_s: None,
                        fal_endpoint: None,
                        gpu_sku: Some(gpu_sku.clone()),
                        height: None,
                        kernel_setting: None,
                        lane,
                        media_kind: media_kind.to_owned(),
                        metadata,
                        model: model_id.to_owned(),
                        notes: "Seeded from v0.1.0 Dec 17 live-tables.md (Cozy worker 3b0449c4)"
                            .to_owned(),
                        output_blob: None,
                        output_sha256: None,
                        precision,
                        prompt_original: String::new(),
                        prompt_sent: String::new(),
                        ref_paths: perf_ref_paths.clone(),
                        ref_sha256s: perf_ref_shas.clone(),
                        rewrite_s: None,
                        run_id: None,
                        seed: None,
                        source: "seed:v010".to_owned(),
                        status: "ok".to_owned(),
                        steps: None,
                        telemetry: KernelTelemetry::default(),
                        track: "cozy".to_owned(),
                        wall_s: Some(cozy_s),
                        warm_median_s: Some(cozy_s),
                        warm_times_s: Vec::new(),
                        width: None,
                        worker_sha: Some("3b0449c4".to_owned()),
                    };
                    upsert_seeded_record(cache, rec, existing_by_logical, summary)?;
                }

                if let Some(comfy_s) = second_s {
                    let (lane, precision, metadata) = historical_perf_precision(case_id, "comfyui");
                    let mut fp = BTreeMap::new();
                    fp.insert("comfyui_sha".to_owned(), json!("08915eed"));
                    fp.insert("comfy_kitchen".to_owned(), json!("0.2.44"));
                    fp.insert("source".to_owned(), json!("v0.1.0-xs256"));
                    if let Some(ref p) = precision {
                        fp.insert("weight_dtype".to_owned(), Value::String(p.clone()));
                    }
                    let key = comfy_cache_key(
                        model_id,
                        case_id,
                        gpu_sku,
                        &fp,
                        "",
                        &perf_ref_shas,
                        None,
                        None,
                        None,
                        None,
                    )?;
                    let rec = CacheRecord {
                        arm: "comfyui".to_owned(),
                        cache_key: key,
                        case_id: case_id.to_owned(),
                        cold_s: None,
                        comfy_fingerprint: fp,
                        cozy_version: None,
                        created_at: now.to_owned(),
                        error: None,
                        execution_s: None,
                        fal_endpoint: None,
                        gpu_sku: Some(gpu_sku.clone()),
                        height: None,
                        kernel_setting: None,
                        lane,
                        media_kind: media_kind.to_owned(),
                        metadata,
                        model: model_id.to_owned(),
                        notes: "Seeded from v0.1.0 Dec 17 live-tables.md (ComfyUI 08915eed, comfy-kitchen 0.2.44)"
                            .to_owned(),
                        output_blob: None,
                        output_sha256: None,
                        precision,
                        prompt_original: String::new(),
                        prompt_sent: String::new(),
                        ref_paths: perf_ref_paths.clone(),
                        ref_sha256s: perf_ref_shas.clone(),
                        rewrite_s: None,
                        run_id: None,
                        seed: None,
                        source: "seed:v010".to_owned(),
                        status: "ok".to_owned(),
                        steps: None,
                        telemetry: KernelTelemetry::default(),
                        track: "comfyui".to_owned(),
                        wall_s: Some(comfy_s),
                        warm_median_s: Some(comfy_s),
                        warm_times_s: Vec::new(),
                        width: None,
                        worker_sha: None,
                    };
                    upsert_seeded_record(cache, rec, existing_by_logical, summary)?;
                }
            } else if section == 2
                && let Some(first_cozy_s) = first_s
            {
                let (lane, precision, metadata) = historical_perf_precision(case_id, "cozy");
                let key = cozy_cache_key(
                    "v0.1.0-first",
                    Some("9beccee0"),
                    model_id,
                    case_id,
                    "raw",
                    Some(gpu_sku),
                    lane.as_deref(),
                    precision.as_deref(),
                    "",
                    &perf_ref_shas,
                    None,
                    None,
                    None,
                    None,
                )?;
                let rec = CacheRecord {
                    arm: "raw".to_owned(),
                    cache_key: key,
                    case_id: case_id.to_owned(),
                    cold_s: None,
                    comfy_fingerprint: BTreeMap::new(),
                    cozy_version: Some("v0.1.0-first".to_owned()),
                    created_at: now.to_owned(),
                    error: None,
                    execution_s: None,
                    fal_endpoint: None,
                    gpu_sku: Some(gpu_sku.clone()),
                    height: None,
                    kernel_setting: None,
                    lane,
                    media_kind: media_kind.to_owned(),
                    metadata,
                    model: model_id.to_owned(),
                    notes: "Seeded from v0.1.0 Dec 17 live-tables.md (first integration 9beccee0)"
                        .to_owned(),
                    output_blob: None,
                    output_sha256: None,
                    precision,
                    prompt_original: String::new(),
                    prompt_sent: String::new(),
                    ref_paths: perf_ref_paths.clone(),
                    ref_sha256s: perf_ref_shas.clone(),
                    rewrite_s: None,
                    run_id: None,
                    seed: None,
                    source: "seed:v010".to_owned(),
                    status: "ok".to_owned(),
                    steps: None,
                    telemetry: KernelTelemetry::default(),
                    track: "cozy".to_owned(),
                    wall_s: Some(first_cozy_s),
                    warm_median_s: Some(first_cozy_s),
                    warm_times_s: Vec::new(),
                    width: None,
                    worker_sha: Some("9beccee0".to_owned()),
                };
                upsert_seeded_record(cache, rec, existing_by_logical, summary)?;
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_metric_file_invalidates_saved_scores() {
        let metrics_root = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/metrics"));
        let mut stack = vec![metrics_root.to_path_buf()];
        while let Some(dir) = stack.pop() {
            for entry in fs::read_dir(&dir).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    stack.push(path);
                } else if path.extension().and_then(|s| s.to_str()) == Some("rs")
                    && path != metrics_root.join("mod.rs")
                {
                    let source = fs::read_to_string(&path).unwrap();
                    assert!(
                        METRIC_SOURCES.contains(&source.as_str()),
                        "{path:?} is not in METRIC_SOURCES"
                    );
                }
            }
        }
    }

    #[test]
    fn seed_from_v010_skips_text_only_no_blob_rows_by_default() {
        let tmp = tempfile::tempdir().unwrap();
        let v010_dir = tmp.path().join("v010");
        let live_model = v010_dir.join("live/flux-2");
        let perf_dir = v010_dir.join("perf");
        fs::create_dir_all(&live_model).unwrap();
        fs::create_dir_all(&perf_dir).unwrap();

        let png = strassen_media::encode_png_rgb(&vec![128u8; 16 * 16 * 3], 16, 16).unwrap();
        fs::write(live_model.join("t2i_cozy.png"), &png).unwrap();
        fs::write(
            live_model.join("t2i_cozy.json"),
            r#"{"prompt":"synthetic live prompt","seed":42}"#,
        )
        .unwrap();

        fs::write(
            v010_dir.join("live/contract.json"),
            serde_json::to_string_pretty(&json!({
                "rows": [
                    { "model": "flux-2", "case": "t2i", "arm": "cozy", "seconds": 1.25 },
                    { "model": "flux-2", "case": "poster", "arm": "cozy", "seconds": 2.50 }
                ]
            }))
            .unwrap(),
        )
        .unwrap();

        fs::write(
            perf_dir.join("live-tables.md"),
            "## Cozy vs ComfyUI\n| Workload | H100 |\n| --- | --- |\n| FLUX.2 Dev Turbo | 1.2s / 2.4s |\n",
        )
        .unwrap();

        // Default (`include_text_only_perf = false`): only blob-backed live row is seeded.
        let cache_default = BenchCache::open(tmp.path().join("cache_default")).unwrap();
        let summary = cache_default.seed_from_v010(&v010_dir, false).unwrap();
        assert_eq!(summary.cozy_added, 1);
        assert_eq!(summary.comfyui_added, 0);
        let cozy_recs = cache_default.list_records("cozy").unwrap();
        assert_eq!(cozy_recs.len(), 1);
        assert!(cozy_recs[0].output_blob.is_some());
        assert_eq!(cozy_recs[0].case_id, "t2i");
        assert!(cache_default.list_records("comfyui").unwrap().is_empty());

        // Opt-in (`include_text_only_perf = true`): also seeds text-only perf rows.
        let cache_full = BenchCache::open(tmp.path().join("cache_full")).unwrap();
        let summary_full = cache_full.seed_from_v010(&v010_dir, true).unwrap();
        assert_eq!(summary_full.cozy_added, 3); // live t2i + live poster (no blob) + perf flux-2
        assert_eq!(summary_full.comfyui_added, 1);
    }
}

//! Persistent content-addressed benchmark cache (`blobs/`, `fal/`, `cozy/`, `comfyui/`, `eval/`).

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest as _, Sha256};

use super::schema::{
    BenchEvalScore, CacheRecord, KernelRefComparison, TARGET_GPU_IDS, compare_semver_versions,
    normalize_gpu_id, normalize_kernel_setting_id,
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
    /// Cozy rows that a report sets beside no other, as nobody knows what their model read.
    #[serde(default)]
    pub apart: usize,
}

/// In a row's metadata: the key it was asked for with, if its words gave it another.
pub(crate) const ASKED: &str = "asked_key";

/// Content-addressed persistent benchmark cache.
#[derive(Debug, Clone)]
pub struct BenchCache {
    root: PathBuf,
}

impl BenchCache {
    /// Open (and create subdirectories for) a benchmark cache rooted at `root`.
    pub fn open(root: impl Into<PathBuf>) -> Result<Self> {
        // `cozy` runs in a folder of its own and is given pictures from here.
        let root = std::path::absolute(root.into())?;
        for sub in ["blobs", "fal", "cozy", "comfyui", "eval", "kernel_ref"] {
            fs::create_dir_all(root.join(sub))?;
        }
        Ok(Self { root })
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

    /// The newest Cozy row that `fits`, by `key` or, where its model read other words than were sent, by the key it was asked for with.
    pub(crate) fn find_cozy(&self, key: &str, fits: impl Fn(&CacheRecord) -> bool) -> Result<Option<CacheRecord>> {
        if let Some(row) = self.get_record("cozy", key)?.filter(&fits) {
            return Ok(Some(row));
        }
        let rows = self.list_records("cozy")?.into_iter();
        Ok(rows.filter(|row| row.metadata.get(ASKED) == Some(&json!(key)) && fits(row)).max_by(|a, b| a.created_at.cmp(&b.created_at)))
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
            apart: cozy.iter().filter(|row| super::words::of(row).is_none()).count(),
        })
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

/// A row whose model read other words than were sent has a key with those `read`, so it takes no other's place.
pub(crate) fn with_words(key: String, read: &str) -> Result<String> {
    canonical_prefixed_key("cozy", &json!({"render": key, "prompt_read": read}))
}

/// A run with less of the GPU's memory has a key of its own; one with all of it keeps the key it always had.
pub(crate) fn with_gpu_memory_limit(key: String, limit: Option<u64>) -> Result<String> {
    let (Some(limit), Some((track, _))) = (limit, key.split_once('-')) else {
        return Ok(key);
    };
    canonical_prefixed_key(track, &json!({"render": key, "gpu_memory_limit": limit}))
}

fn canonical_prefixed_key(prefix: &str, payload: &Value) -> Result<String> {
    let bytes = serde_json_canonicalizer::to_vec(payload)?;
    let full = hex::encode(Sha256::digest(&bytes));
    Ok(format!("{prefix}-{}", &full[..24]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_memory_limit_has_a_record_of_its_own() {
        for key in ["cozy-0123456789abcdef01234567", "comfy-0123456789abcdef01234567"] {
            let keys = [None, Some(8 << 30), Some(6 << 30)].map(|limit| with_gpu_memory_limit(key.to_owned(), limit).unwrap());
            assert_eq!(keys[0], key, "runs saved so far are still found");
            assert_eq!(BTreeSet::from(keys.clone()).len(), 3);
            assert!(keys.iter().all(|k| k.split_once('-').unwrap().0 == key.split_once('-').unwrap().0));
        }
    }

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
}

//! Content-addressed disk cache (`<root>/gguf-cache/<cache_key>_v1.gguf`) for transcoded
//! TensorFS → GGUF v3 LLM checkpoints.
//!
//! Eliminates repeated 50–65 s CPU decode / Hadamard inverse rotation / `Q8_0` transcoding
//! walls on warm reloads (e.g. after consumer-GPU VRAM eviction via `Map(Level::Ram)`):
//! - **Cold load (cache miss):** Streams transcoded tensor bytes directly to a unique temp
//!   file during `llama_model_init_from_user` (zero duplicate transcoding, zero extra peak
//!   RAM beyond the existing single-tensor staging buffer) and atomically renames it into
//!   `<root>/gguf-cache/<cache_key>_v1.gguf`.
//! - **Warm reload (cache hit):** Validates header + exact file size and loads via
//!   `llama_model_load_from_file` with `LlamaLoadMode::Mmap` and identical VRAM-aware layer
//!   budgeting + `mmproj` attachment.
//! - **Safety guarantees:** 100% safe Rust (zero `unsafe`), bounded LRU cache eviction,
//!   available-disk headroom guard (`platform::durable::space`), atomic temp-file + rename
//!   with `O_NOFOLLOW`, symlink refusal, and corrupt-file cleanup + seamless fallback. A
//!   cache failure or full disk NEVER fails a model load.

use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime};

use tensorfs::format::{Dtype, Header, Location};
use tensorfs::sha256::{Sha256, hex as sha256_hex};
use tensorfs::store::Checkpoint;

use crate::disk_cache::{
    self, DiskCacheConfig, DiskCachePruneResult, cleanup_stale_temp_files_at,
    default_free_space_bytes, list_cache_entries_lru,
};
use crate::loader::{
    F32ElementTransform, GgufFileLayout, GgufMetadataPlan, MappedTensor, Qwen35VReorder,
    TensorReadMode,
};

/// Subdirectory under the executor root storing content-addressed transcoded `.gguf` files.
pub const GGUF_CACHE_DIR: &str = "gguf-cache";

/// On-disk cache schema version embedded in both the SHA-256 key and filename suffix (`_v1.gguf`).
pub const GGUF_CACHE_SCHEMA_VERSION: u32 = 1;

/// Digest of the code that writes transcoded `.gguf` and `mmproj` bytes (`build.rs`): part of
/// every disk-cache key, so a transcoder fix reaches machines that cached the old bytes.
pub const TRANSCODER_VERSION: &str = env!("COZY_LLM_TRANSCODER");

/// Default minimum free disk headroom preserved after writing a cached `.gguf` (8 GiB).
///
/// By default, `<root>/gguf-cache/` has no arbitrary fixed GiB ceiling and is governed dynamically
/// by real free disk headroom (`platform::durable::space`): older `.gguf` files are LRU-evicted
/// only when needed to keep at least this much free disk space.
pub const DEFAULT_MIN_FREE_HEADROOM_BYTES: u64 = disk_cache::DEFAULT_MIN_FREE_HEADROOM_BYTES;

/// Orphaned `.tmp.*` files older than this age (15 minutes) are cleaned up during cache maintenance.
const STALE_TMP_AGE: Duration = disk_cache::STALE_TMP_AGE;

/// Threshold above which standalone staging buffers use `reserve_exact` to avoid 2× growth.
const EXACT_STAGING_THRESHOLD: usize = 16 * 1024 * 1024;

static TMP_NONCE_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Configuration governing `<root>/gguf-cache/` disk headroom guards and optional byte ceiling.
///
/// By default (`max_cache_bytes: None`), there is no arbitrary hardcoded GiB cap: `<root>/gguf-cache/`
/// grows freely while preserving at least `min_free_headroom_bytes` of free filesystem space and
/// LRU-evicts oldest entries only when free disk headroom requires it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GgufCacheConfig {
    pub enabled: bool,
    pub max_cache_bytes: Option<u64>,
    pub min_free_headroom_bytes: u64,
}

impl Default for GgufCacheConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            max_cache_bytes: None,
            min_free_headroom_bytes: DEFAULT_MIN_FREE_HEADROOM_BYTES,
        }
    }
}

impl GgufCacheConfig {
    fn disk_config(&self) -> DiskCacheConfig {
        DiskCacheConfig {
            max_cache_bytes: self.max_cache_bytes,
            min_free_headroom_bytes: self.min_free_headroom_bytes,
        }
    }
}

/// Summary returned when a cached `.gguf` file is successfully written and atomically committed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GgufCacheWriteResult {
    pub path: PathBuf,
    pub bytes_on_disk: u64,
    pub tensor_count: usize,
    pub write_through_tensors: usize,
    pub fallback_streamed_tensors: usize,
    pub cache_write_ms: u64,
}

/// Outcome of [`prepare_cache_space_with_free`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CacheSpaceOutcome {
    Ready {
        evicted_files: usize,
        evicted_bytes: u64,
    },
    Skipped {
        reason: &'static str,
    },
}

/// Summary returned by [`prune_gguf_cache`].
pub type GgufCachePruneResult = DiskCachePruneResult;

// --------------------------------------------------------------------------- Cache key & paths

fn hash_bytes(hasher: &mut Sha256, bytes: &[u8]) {
    hasher.update(&(bytes.len() as u64).to_le_bytes());
    hasher.update(bytes);
}

fn hash_dtype(hasher: &mut Sha256, dtype: &Dtype) {
    hash_bytes(hasher, dtype.to_string().as_bytes());
}

/// Compute a deterministic, collision-resistant SHA-256 hex cache key from:
/// - cache schema version (`v1`) and [`TRANSCODER_VERSION`]
/// - `weights_fingerprint` (hashes component weights / chunks / LoRA overrides)
/// - exact encoded GGUF header bytes (GGUF version, all KVs, `max_layer`/`skip_lm_head`
///   truncation, tensor names, shapes, target ggml types/quantization, and aligned offsets)
/// - per-tensor read/transcode/transform plan descriptors (`permute_heads`, `f32_transform`,
///   `qwen35_v_reorder`, `read_mode`)
pub fn gguf_cache_key(
    weights_fingerprint: &str,
    plan: &GgufMetadataPlan,
    layout: &GgufFileLayout,
) -> String {
    gguf_cache_key_with_schema(weights_fingerprint, plan, layout, GGUF_CACHE_SCHEMA_VERSION)
}

pub(crate) fn gguf_cache_key_with_schema(
    weights_fingerprint: &str,
    plan: &GgufMetadataPlan,
    layout: &GgufFileLayout,
    schema_version: u32,
) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"cozy-llm-gguf-cache\0");
    hasher.update(&schema_version.to_le_bytes());
    hash_bytes(&mut hasher, TRANSCODER_VERSION.as_bytes());
    hash_bytes(&mut hasher, weights_fingerprint.as_bytes());
    hasher.update(&layout.alignment.to_le_bytes());
    hasher.update(&layout.expected_total_len.to_le_bytes());
    hash_bytes(&mut hasher, &layout.header_bytes);
    hash_tensor_plan(hasher, plan.tensors.iter(), None)
}

/// Bind the model, vocabulary and adapter digest to the effective tensor projection.
/// Resident and pinned weights are addressed by target name, so descriptor order
/// and unrelated GGUF header fields (such as the chat template) can vary.
pub(crate) fn resident_weights_fingerprint(
    base: &str,
    plan: &GgufMetadataPlan,
    header: &Header,
) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"cozy-llm-resident-tensor-plan-v1\0");
    hash_bytes(&mut hasher, base.as_bytes());
    let mut tensors: Vec<_> = plan.tensors.iter().collect();
    tensors.sort_by_key(|t| &t.llama_name);
    hash_tensor_plan(hasher, tensors.into_iter(), Some(header))
}

fn hash_sources(hasher: &mut Sha256, sources: &[Location], resident_header: Option<&Header>) {
    hasher.update(&(sources.len() as u64).to_le_bytes());
    for loc in sources {
        if let Some(header) = resident_header {
            // GGUF imports can redirect a target or concatenate several parts.
            // Resolve each in read order. Chunk numbers are local to a header.
            let spans = header.spans(loc);
            hasher.update(&(spans.len() as u64).to_le_bytes());
            for span in spans {
                hash_bytes(hasher, header.chunks[span.chunk].sha256.as_bytes());
                hasher.update(&span.start.to_le_bytes());
                hasher.update(&span.length.to_le_bytes());
            }
        } else {
            // Preserve the on-disk schema's ordered location encoding.
            hasher.update(&loc.chunk.to_le_bytes());
            hasher.update(&loc.offset.to_le_bytes());
            hasher.update(&loc.length.to_le_bytes());
        }
    }
}

/// Share the exhaustive transform and read-mode encoding across both caches.
fn hash_tensor_plan<'a>(
    mut hasher: Sha256,
    tensors: impl ExactSizeIterator<Item = &'a MappedTensor>,
    resident_header: Option<&Header>,
) -> String {
    hasher.update(&(tensors.len() as u64).to_le_bytes());
    for t in tensors {
        hash_bytes(&mut hasher, t.llama_name.as_bytes());
        if resident_header.is_some() {
            // Source keys select LoRA deltas even when two tensors alias storage.
            hasher.update(&[u8::from(t.source_key.is_some())]);
            if let Some(key) = &t.source_key {
                hash_bytes(&mut hasher, key.as_bytes());
            }
        }
        hasher.update(&t.ggml_type_id.to_le_bytes());
        hasher.update(&t.nbytes.to_le_bytes());
        hasher.update(&(t.ne.len() as u32).to_le_bytes());
        for &d in &t.ne {
            hasher.update(&d.to_le_bytes());
        }
        match t.permute_heads {
            Some(heads) => {
                hasher.update(&[1u8]);
                hasher.update(&heads.to_le_bytes());
            }
            None => hasher.update(&[0u8]),
        }
        let transform_tag = match t.f32_transform {
            F32ElementTransform::None => 0u8,
            F32ElementTransform::NegExp => 1u8,
            F32ElementTransform::AddOne => 2u8,
        };
        hasher.update(&[transform_tag]);
        match t.qwen35_v_reorder {
            None => hasher.update(&[0u8]),
            Some(Qwen35VReorder::Rows {
                row_offset,
                num_k_heads,
                num_v_per_k,
                head_dim,
            }) => {
                hasher.update(&[1u8]);
                hasher.update(&row_offset.to_le_bytes());
                hasher.update(&num_k_heads.to_le_bytes());
                hasher.update(&num_v_per_k.to_le_bytes());
                hasher.update(&head_dim.to_le_bytes());
            }
            Some(Qwen35VReorder::Cols {
                num_k_heads,
                num_v_per_k,
                head_dim,
            }) => {
                hasher.update(&[2u8]);
                hasher.update(&num_k_heads.to_le_bytes());
                hasher.update(&num_v_per_k.to_le_bytes());
                hasher.update(&head_dim.to_le_bytes());
            }
        }
        match &t.read_mode {
            TensorReadMode::Direct => {
                hasher.update(&[0u8]);
                hash_sources(&mut hasher, &t.sources, resident_header);
            }
            TensorReadMode::TranscodeEncodedToQ8_0 {
                component,
                cozy_key,
                logical_dtype,
            } => {
                hasher.update(&[1u8]);
                hash_bytes(&mut hasher, component.as_bytes());
                hash_bytes(&mut hasher, cozy_key.as_bytes());
                hash_dtype(&mut hasher, logical_dtype);
            }
            TensorReadMode::DecodeEncodedLogical {
                component,
                cozy_key,
                logical_dtype,
            } => {
                hasher.update(&[2u8]);
                hash_bytes(&mut hasher, component.as_bytes());
                hash_bytes(&mut hasher, cozy_key.as_bytes());
                hash_dtype(&mut hasher, logical_dtype);
            }
            TensorReadMode::PromoteDirectToF32 { source_dtype } => {
                hasher.update(&[3u8]);
                hash_dtype(&mut hasher, source_dtype);
                hash_sources(&mut hasher, &t.sources, resident_header);
            }
            TensorReadMode::PromoteEncodedToF32 {
                component,
                cozy_key,
                logical_dtype,
            } => {
                hasher.update(&[4u8]);
                hash_bytes(&mut hasher, component.as_bytes());
                hash_bytes(&mut hasher, cozy_key.as_bytes());
                hash_dtype(&mut hasher, logical_dtype);
            }
            TensorReadMode::SyntheticOnesF32 => {
                hasher.update(&[5u8]);
            }
            TensorReadMode::SyntheticF32Bits(bits) => {
                hasher.update(&[6u8]);
                hasher.update(&(bits.len() as u64).to_le_bytes());
                for &w in bits {
                    hasher.update(&w.to_le_bytes());
                }
            }
            TensorReadMode::TranscodeStackedEncodedToQ8_0 {
                component,
                cozy_keys,
                logical_dtype,
            } => {
                hasher.update(&[7u8]);
                hash_bytes(&mut hasher, component.as_bytes());
                hasher.update(&(cozy_keys.len() as u64).to_le_bytes());
                for key in cozy_keys {
                    hash_bytes(&mut hasher, key.as_bytes());
                }
                hash_dtype(&mut hasher, logical_dtype);
            }
            TensorReadMode::DecodeStackedEncodedLogical {
                component,
                cozy_keys,
                logical_dtype,
            } => {
                hasher.update(&[8u8]);
                hash_bytes(&mut hasher, component.as_bytes());
                hasher.update(&(cozy_keys.len() as u64).to_le_bytes());
                for key in cozy_keys {
                    hash_bytes(&mut hasher, key.as_bytes());
                }
                hash_dtype(&mut hasher, logical_dtype);
            }
        }
    }

    sha256_hex(&hasher.finish())
}

/// Returns `true` when `root` resides on an in-memory temporary filesystem (`tmpfs`/`ramfs`,
/// e.g. `/dev/shm`) or inside an ephemeral per-executor scratch directory (`cozy-run-*` /
/// `.../executors/<id>`) where writing a multi-GiB `.gguf` disk cache burns host RAM and is
/// discarded on executor exit.
pub fn is_ephemeral_cache_root(root: &Path) -> bool {
    is_ephemeral_cache_root_with_fs_kind(root, |path| {
        #[cfg(test)]
        {
            let _ = path;
            "ext4"
        }
        #[cfg(not(test))]
        {
            platform::durable::filesystem(path).kind
        }
    })
}

fn is_ephemeral_cache_root_with_fs_kind(
    root: &Path,
    fs_kind: impl Fn(&Path) -> &'static str,
) -> bool {
    if root.starts_with(Path::new("/dev/shm")) {
        return true;
    }
    let mut prev_was_executors = false;
    for comp in root.components() {
        if let Component::Normal(seg) = comp {
            if let Some(s) = seg.to_str() {
                if s.starts_with("cozy-run-") {
                    return true;
                }
                if prev_was_executors {
                    return true;
                }
                prev_was_executors = s == "executors";
            } else {
                prev_was_executors = false;
            }
        } else {
            prev_was_executors = false;
        }
    }
    let mut probe = Some(root);
    while let Some(dir) = probe {
        if dir.exists() {
            return matches!(fs_kind(dir), "tmpfs" | "ramfs");
        }
        probe = dir.parent();
    }
    false
}

/// Validate `root` and `cache_key` and return `<root>/gguf-cache/<cache_key>_v1.gguf`.
pub fn gguf_cache_path(root: &Path, cache_key: &str) -> io::Result<PathBuf> {
    if root.as_os_str().is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "executor root path must not be empty",
        ));
    }
    if root
        .components()
        .any(|c| matches!(c, Component::ParentDir))
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "executor root must not contain `..` components: {}",
                root.display()
            ),
        ));
    }
    if cache_key.is_empty() || !cache_key.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("GGUF cache key `{cache_key}` must be non-empty hexadecimal"),
        ));
    }
    Ok(root
        .join(GGUF_CACHE_DIR)
        .join(format!("{cache_key}_v{GGUF_CACHE_SCHEMA_VERSION}.gguf")))
}

// --------------------------------------------------------------------------- Lookup & validation

/// Look up and validate a cached `.gguf` entry at `<root>/gguf-cache/<cache_key>_v1.gguf`.
///
/// Validates:
/// 1. Non-symlink regular file.
/// 2. Exact byte length matching `layout.expected_total_len`.
/// 3. GGUF header magic, version, tensor count, KV count, and byte-for-byte equality with
///    `layout.header_bytes`.
///
/// On corruption or truncation, logs a warning, deletes the bad file, and returns `None` so
/// the caller seamlessly falls back to loading from the TensorFS checkpoint.
/// On a valid hit, refreshes the entry's mtime for LRU tracking and returns `Some(path)`.
pub fn lookup_cached_gguf(
    root: &Path,
    cache_key: &str,
    plan: &GgufMetadataPlan,
    layout: &GgufFileLayout,
) -> Option<PathBuf> {
    let dest = gguf_cache_path(root, cache_key).ok()?;
    let meta = match fs::symlink_metadata(&dest) {
        Ok(m) => m,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return None,
        Err(e) => {
            tracing::warn!(
                path = %dest.display(),
                error = %e,
                "failed to stat cached GGUF entry; treating as cache miss"
            );
            return None;
        }
    };
    if meta.file_type().is_symlink() || !meta.file_type().is_file() {
        tracing::warn!(
            path = %dest.display(),
            "refusing non-regular or symlinked GGUF cache entry"
        );
        return None;
    }

    if meta.len() != layout.expected_total_len {
        tracing::warn!(
            path = %dest.display(),
            found_bytes = meta.len(),
            expected_bytes = layout.expected_total_len,
            "cached GGUF size mismatch (truncated or stale); removing corrupt entry"
        );
        let _ = fs::remove_file(&dest);
        return None;
    }

    let valid = match validate_cached_header(&dest, plan, layout) {
        Ok(()) => true,
        Err(reason) => {
            tracing::warn!(
                path = %dest.display(),
                reason = %reason,
                "cached GGUF failed header validation; removing corrupt entry"
            );
            false
        }
    };

    if !valid {
        let _ = fs::remove_file(&dest);
        return None;
    }

    touch_lru_mtime(&dest);
    Some(dest)
}

fn validate_cached_header(
    dest: &Path,
    plan: &GgufMetadataPlan,
    layout: &GgufFileLayout,
) -> std::result::Result<(), String> {
    let mut file = File::open(dest).map_err(|e| format!("open failed: {e}"))?;
    let hdr_len = layout.header_bytes.len();
    if hdr_len < 24 {
        return Err("expected GGUF header shorter than 24 bytes".into());
    }
    let mut buf = vec![0u8; hdr_len];
    file.read_exact(&mut buf)
        .map_err(|e| format!("read header ({hdr_len} bytes) failed: {e}"))?;
    if &buf[0..4] != b"GGUF" {
        return Err("invalid GGUF magic".into());
    }
    let version = u32::from_le_bytes(buf[4..8].try_into().expect("4 bytes"));
    let n_tensors = u64::from_le_bytes(buf[8..16].try_into().expect("8 bytes"));
    let n_kv = u64::from_le_bytes(buf[16..24].try_into().expect("8 bytes"));
    if version != plan.version || n_tensors != plan.tensors.len() as u64 || n_kv != layout.kv_count
    {
        return Err(format!(
            "GGUF header counts mismatch: got v{version} tensors={n_tensors} kv={n_kv}, expected v{} tensors={} kv={}",
            plan.version,
            plan.tensors.len(),
            layout.kv_count
        ));
    }
    if buf != layout.header_bytes {
        return Err("GGUF header bytes differ from current plan layout".into());
    }
    Ok(())
}

fn touch_lru_mtime(path: &Path) {
    let times = fs::FileTimes::new().set_modified(SystemTime::now());
    let _ = platform::durable::set_times(path, times);
}

// --------------------------------------------------------------------------- Disk space & LRU

/// Enforce `config.max_cache_bytes` and `config.min_free_headroom_bytes` over `<root>/gguf-cache/`
/// via LRU eviction (oldest `mtime` first), cleaning stale `.tmp*` files while NEVER evicting
/// `protect` (the active or newly committed `.gguf` entry).
pub fn prune_gguf_cache(
    cache_dir: &Path,
    protect: Option<&Path>,
    config: &GgufCacheConfig,
) -> GgufCachePruneResult {
    disk_cache::prune_disk_cache(cache_dir, protect, &config.disk_config(), "GGUF")
}

#[cfg(test)]
fn prune_gguf_cache_with_free_at(
    cache_dir: &Path,
    protect: Option<&Path>,
    config: &GgufCacheConfig,
    now: SystemTime,
    stale_tmp_age: Duration,
    free_bytes_fn: impl FnOnce(&Path) -> Option<u64>,
) -> GgufCachePruneResult {
    disk_cache::prune_disk_cache_with_free_at(
        cache_dir,
        protect,
        &config.disk_config(),
        now,
        stale_tmp_age,
        "GGUF",
        free_bytes_fn,
    )
}

/// Enforce `config.max_cache_bytes` (via LRU eviction) and `config.min_free_headroom_bytes`
/// before creating a new `needed_bytes` cache entry.
///
/// Allows a single active entry with `needed_bytes > config.max_cache_bytes` (when
/// `config.max_cache_bytes > 0`) to still be cached by evicting all older sibling entries first,
/// matching [`prune_gguf_cache`]'s single-active-entry protection — provided disk headroom
/// `free + evictable >= needed_bytes + min_free_headroom_bytes` is satisfied. Never evicts
/// healthy existing entries if evicting everything still wouldn't leave enough free space.
pub fn prepare_cache_space_with_free(
    cache_dir: &Path,
    dest: &Path,
    needed_bytes: u64,
    config: &GgufCacheConfig,
    free_bytes_fn: impl FnOnce(&Path) -> Option<u64>,
) -> CacheSpaceOutcome {
    if !config.enabled {
        return CacheSpaceOutcome::Skipped { reason: "disabled" };
    }
    if needed_bytes == 0 {
        return CacheSpaceOutcome::Skipped {
            reason: "empty_entry",
        };
    }
    if config.max_cache_bytes == Some(0) {
        tracing::info!(
            needed_mib = needed_bytes / (1024 * 1024),
            "skipping GGUF disk cache: configured cache budget is 0 bytes"
        );
        return CacheSpaceOutcome::Skipped {
            reason: "entry_exceeds_budget",
        };
    }

    if cache_dir.exists() {
        let _ = cleanup_stale_temp_files_at(cache_dir, SystemTime::now(), STALE_TMP_AGE);
    }

    let (entries, _) = list_cache_entries_lru(cache_dir, Some(dest));
    let current_cache_bytes: u64 = entries.iter().map(|e| e.bytes).sum();
    let free_bytes = free_bytes_fn(cache_dir);
    let required_free = needed_bytes.saturating_add(config.min_free_headroom_bytes);

    // Pre-check feasibility before deleting any existing cached model.
    if let Some(free) = free_bytes
        && free.saturating_add(current_cache_bytes) < required_free
    {
        tracing::warn!(
            free_mib = free / (1024 * 1024),
            evictable_mib = current_cache_bytes / (1024 * 1024),
            needed_mib = needed_bytes / (1024 * 1024),
            headroom_mib = config.min_free_headroom_bytes / (1024 * 1024),
            "skipping GGUF disk cache: insufficient free disk space even after full LRU eviction"
        );
        return CacheSpaceOutcome::Skipped {
            reason: "insufficient_disk_space",
        };
    }

    let mut remaining_cache_bytes = current_cache_bytes;
    let mut effective_free = free_bytes;
    let mut evicted_files = 0usize;
    let mut evicted_bytes = 0u64;

    // Permit a single active entry even when `needed_bytes > cap` once every older sibling has
    // been evicted (`cache_bytes == 0`), matching `prune_gguf_cache`.
    let constraints_met = |cache_bytes: u64, free: Option<u64>| -> bool {
        let within_budget = config
            .max_cache_bytes
            .is_none_or(|cap| cache_bytes == 0 || cache_bytes.saturating_add(needed_bytes) <= cap);
        let enough_disk = free.is_none_or(|f| f >= required_free);
        within_budget && enough_disk
    };

    for entry in entries {
        if constraints_met(remaining_cache_bytes, effective_free) {
            break;
        }
        match fs::remove_file(&entry.path) {
            Ok(()) => {
                remaining_cache_bytes = remaining_cache_bytes.saturating_sub(entry.bytes);
                if let Some(ref mut f) = effective_free {
                    *f = f.saturating_add(entry.bytes);
                }
                evicted_files += 1;
                evicted_bytes = evicted_bytes.saturating_add(entry.bytes);
                tracing::info!(
                    evicted_path = %entry.path.display(),
                    evicted_mib = entry.bytes / (1024 * 1024),
                    "evicted LRU GGUF cache entry to stay within disk/cache budget"
                );
            }
            Err(err) => {
                tracing::warn!(
                    path = %entry.path.display(),
                    error = %err,
                    "failed to remove LRU GGUF cache entry; continuing"
                );
            }
        }
    }

    if !constraints_met(remaining_cache_bytes, effective_free) {
        return CacheSpaceOutcome::Skipped {
            reason: "eviction_insufficient",
        };
    }

    CacheSpaceOutcome::Ready {
        evicted_files,
        evicted_bytes,
    }
}

// --------------------------------------------------------------------------- Atomic temp file & zero padding

fn create_unique_temp_file_no_symlink(dest: &Path) -> io::Result<(PathBuf, File)> {
    let parent = dest.parent().ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("GGUF cache destination has no parent dir: {}", dest.display()),
        )
    })?;
    let file_name = dest
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("GGUF cache destination has non-UTF-8 name: {}", dest.display()),
            )
        })?;
    let pid = std::process::id();

    for _ in 0..64 {
        let nonce = TMP_NONCE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let tmp_path = parent.join(format!("{file_name}.tmp.{pid}.{nonce}"));

        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            opts.custom_flags(rustix::fs::OFlags::NOFOLLOW.bits() as i32);
        }

        match opts.open(&tmp_path) {
            Ok(file) => return Ok((tmp_path, file)),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    }

    Err(io::Error::new(
        io::ErrorKind::AlreadyExists,
        format!(
            "failed to allocate unique temp file in `{}` after 64 attempts",
            parent.display()
        ),
    ))
}

fn write_zeros(file: &mut File, mut count: u64) -> io::Result<()> {
    const ZEROS: [u8; 4096] = [0u8; 4096];
    while count > 0 {
        let chunk = (count as usize).min(ZEROS.len());
        file.write_all(&ZEROS[..chunk])?;
        count -= chunk as u64;
    }
    Ok(())
}

// --------------------------------------------------------------------------- Write-through session

/// Streaming write-through builder that captures transcoded tensor payloads during a cold
/// `llama_model_init_from_user` pass (zero extra RAM, zero duplicate transcoding) and
/// atomically commits `<root>/gguf-cache/<cache_key>_v1.gguf`.
///
/// Any I/O error (e.g. `ENOSPC`) cleanly disables the session and deletes the temp file on
/// drop — it NEVER fails the caller's model load.
pub struct GgufWriteThroughSession {
    dest: PathBuf,
    tmp_path: PathBuf,
    config: GgufCacheConfig,
    file: Option<File>,
    layout: GgufFileLayout,
    tensor_index: BTreeMap<String, usize>,
    tensor_nbytes: Vec<u64>,
    written: Vec<bool>,
    written_count: usize,
    current_pos: u64,
    write_ns: u64,
    failed: Option<String>,
    disarmed: bool,
}

impl GgufWriteThroughSession {
    /// Prepare disk space (with LRU eviction + OS free-space guard) and open an atomic temp
    /// file pre-populated with `layout.header_bytes`.
    ///
    /// Returns `None` if caching is disabled, the plan has no CPU-transcoded tensors, `root` is an
    /// ephemeral/tmpfs directory, disk space is insufficient, or setup fails (all non-fatal).
    pub fn begin(
        root: &Path,
        cache_key: &str,
        plan: &GgufMetadataPlan,
        layout: &GgufFileLayout,
        config: &GgufCacheConfig,
    ) -> Option<Self> {
        Self::begin_with_lora_and_free_probe(
            root,
            cache_key,
            plan,
            layout,
            config,
            false,
            default_free_space_bytes,
        )
    }

    /// Variant of [`Self::begin`] allowing write-through caching when a PEFT LoRA overlay requires
    /// CPU FP32 baking on top of an otherwise native GGML checkpoint.
    pub fn begin_with_lora(
        root: &Path,
        cache_key: &str,
        plan: &GgufMetadataPlan,
        layout: &GgufFileLayout,
        config: &GgufCacheConfig,
        has_lora_overlay: bool,
    ) -> Option<Self> {
        Self::begin_with_lora_and_free_probe(
            root,
            cache_key,
            plan,
            layout,
            config,
            has_lora_overlay,
            default_free_space_bytes,
        )
    }

    /// Variant of [`Self::begin`] accepting an injectable free-space probe for deterministic
    /// unit tests.
    pub fn begin_with_free_probe(
        root: &Path,
        cache_key: &str,
        plan: &GgufMetadataPlan,
        layout: &GgufFileLayout,
        config: &GgufCacheConfig,
        free_probe: impl FnOnce(&Path) -> Option<u64>,
    ) -> Option<Self> {
        Self::begin_with_lora_and_free_probe(
            root, cache_key, plan, layout, config, false, free_probe,
        )
    }

    fn begin_with_lora_and_free_probe(
        root: &Path,
        cache_key: &str,
        plan: &GgufMetadataPlan,
        layout: &GgufFileLayout,
        config: &GgufCacheConfig,
        has_lora_overlay: bool,
        free_probe: impl FnOnce(&Path) -> Option<u64>,
    ) -> Option<Self> {
        if plan.tensors.is_empty() || (plan.version != 2 && plan.version != 3) {
            return None;
        }
        if !plan.has_transcoded_tensors() && !has_lora_overlay {
            tracing::debug!(
                "skipping GGUF disk cache: checkpoint has no CPU-transcoded tensors"
            );
            return None;
        }
        if is_ephemeral_cache_root(root) {
            tracing::debug!(
                root = %root.display(),
                "skipping GGUF disk cache: refusing tmpfs or ephemeral per-executor root"
            );
            return None;
        }
        let dest = match gguf_cache_path(root, cache_key) {
            Ok(p) => p,
            Err(err) => {
                tracing::warn!(error = %err, "skipping GGUF disk cache: invalid cache path");
                return None;
            }
        };
        let parent = dest.parent()?;

        if let Ok(meta) = fs::symlink_metadata(parent)
            && meta.file_type().is_symlink()
        {
            tracing::warn!(
                dir = %parent.display(),
                "skipping GGUF disk cache: refusing symlinked cache directory"
            );
            return None;
        }
        if let Ok(meta) = fs::symlink_metadata(&dest)
            && meta.file_type().is_symlink()
        {
            tracing::warn!(
                path = %dest.display(),
                "skipping GGUF disk cache: refusing symlinked destination file"
            );
            return None;
        }

        match prepare_cache_space_with_free(
            parent,
            &dest,
            layout.expected_total_len,
            config,
            free_probe,
        ) {
            CacheSpaceOutcome::Ready { .. } => {}
            CacheSpaceOutcome::Skipped { .. } => return None,
        }

        if let Err(err) = fs::create_dir_all(parent) {
            tracing::warn!(
                dir = %parent.display(),
                error = %err,
                "skipping GGUF disk cache: failed to create cache directory"
            );
            return None;
        }
        if let Ok(meta) = fs::symlink_metadata(parent)
            && meta.file_type().is_symlink()
        {
            tracing::warn!(
                dir = %parent.display(),
                "skipping GGUF disk cache: cache directory became a symlink"
            );
            return None;
        }

        let (tmp_path, mut file) = match create_unique_temp_file_no_symlink(&dest) {
            Ok(pair) => pair,
            Err(err) => {
                tracing::warn!(
                    dir = %parent.display(),
                    error = %err,
                    "skipping GGUF disk cache: failed to create temp file"
                );
                return None;
            }
        };

        let t0 = Instant::now();
        if let Err(err) = file.write_all(&layout.header_bytes) {
            tracing::warn!(
                path = %tmp_path.display(),
                error = %err,
                "skipping GGUF disk cache: failed to write GGUF header"
            );
            drop(file);
            let _ = fs::remove_file(&tmp_path);
            return None;
        }
        let header_ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);

        let mut tensor_index = BTreeMap::new();
        let mut tensor_nbytes = Vec::with_capacity(plan.tensors.len());
        for (idx, t) in plan.tensors.iter().enumerate() {
            tensor_index.insert(t.llama_name.clone(), idx);
            tensor_nbytes.push(t.nbytes);
        }

        Some(Self {
            dest,
            tmp_path,
            config: config.clone(),
            file: Some(file),
            layout: layout.clone(),
            tensor_index,
            tensor_nbytes,
            written: vec![false; plan.tensors.len()],
            written_count: 0,
            current_pos: layout.header_bytes.len() as u64,
            write_ns: header_ns,
            failed: None,
            disarmed: false,
        })
    }

    /// Destination path that will be published on [`Self::finish`].
    pub fn dest_path(&self) -> &Path {
        &self.dest
    }

    /// Temporary file path currently being written.
    pub fn temp_path(&self) -> &Path {
        &self.tmp_path
    }

    /// Total time spent writing to the cache file so far, in milliseconds.
    pub fn write_ms(&self) -> f64 {
        (self.write_ns as f64) / 1_000_000.0
    }

    /// Record one already-transcoded tensor payload into the temp `.gguf` file at its exact
    /// aligned offset.
    ///
    /// Safe to call in any tensor order and idempotent across retry attempts (already-written
    /// tensors are skipped). Any I/O error disables caching cleanly without failing the caller.
    pub fn write_tensor(&mut self, llama_name: &str, data: &[u8]) {
        if self.failed.is_some() {
            return;
        }
        let Some(&idx) = self.tensor_index.get(llama_name) else {
            return;
        };
        if self.written[idx] {
            return;
        }
        let expected_nbytes = self.tensor_nbytes[idx];
        if data.len() as u64 != expected_nbytes {
            self.failed = Some(format!(
                "tensor `{llama_name}` byte length {} != planned {expected_nbytes}",
                data.len()
            ));
            return;
        }
        if let Err(err) = self.write_tensor_at_index(idx, data) {
            tracing::warn!(
                tensor = %llama_name,
                tmp_path = %self.tmp_path.display(),
                error = %err,
                "GGUF write-through failed; aborting disk cache without failing model load"
            );
            self.failed = Some(err.to_string());
        }
    }

    fn write_tensor_at_index(&mut self, idx: usize, data: &[u8]) -> io::Result<()> {
        let t0 = Instant::now();
        let header_len = self.layout.header_bytes.len() as u64;
        let data_offset = self.layout.tensor_offsets[idx];
        let file_offset = header_len.checked_add(data_offset).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "GGUF file offset overflow")
        })?;
        let nbytes = data.len() as u64;
        let data_end = data_offset.checked_add(nbytes).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "GGUF data end overflow")
        })?;
        let aligned_end = data_end
            .checked_next_multiple_of(self.layout.alignment)
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "GGUF data end alignment overflow",
                )
            })?;
        let next_pos = header_len.checked_add(aligned_end).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "GGUF cursor overflow")
        })?;

        let file = self.file.as_mut().ok_or_else(|| {
            io::Error::new(io::ErrorKind::BrokenPipe, "GGUF cache file already closed")
        })?;

        if self.current_pos != file_offset {
            file.seek(SeekFrom::Start(file_offset))?;
            self.current_pos = file_offset;
        }

        file.write_all(data)?;
        let pad_len = aligned_end - data_end;
        if pad_len > 0 {
            write_zeros(file, pad_len)?;
        }

        self.current_pos = next_pos;
        self.written[idx] = true;
        self.written_count += 1;
        let elapsed_ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
        self.write_ns = self.write_ns.saturating_add(elapsed_ns);
        Ok(())
    }

    /// Stream any tensors not yet visited during write-through, verify the complete file
    /// length, sync if on persistent/network storage, and atomically rename into place.
    ///
    /// Any error logs a warning, removes the temp file on drop, and returns `None`.
    pub fn finish(
        self,
        checkpoint: &Checkpoint,
        plan: &GgufMetadataPlan,
    ) -> Option<GgufCacheWriteResult> {
        self.finish_with_lora(checkpoint, plan, None)
    }

    pub fn finish_with_lora(
        mut self,
        checkpoint: &Checkpoint,
        plan: &GgufMetadataPlan,
        lora: Option<&crate::lora::LoraOverlay>,
    ) -> Option<GgufCacheWriteResult> {
        if let Some(ref reason) = self.failed {
            tracing::warn!(
                dest = %self.dest.display(),
                reason = %reason,
                "discarding incomplete GGUF cache temp file"
            );
            return None;
        }

        let write_through_tensors = self.written_count;
        let mut fallback_streamed_tensors = 0usize;

        if self.written_count < plan.tensors.len() {
            let mut staging: Vec<u8> = Vec::new();
            for (idx, spec) in plan.tensors.iter().enumerate() {
                if self.written[idx] {
                    continue;
                }
                let Ok(nbytes) = usize::try_from(spec.nbytes) else {
                    tracing::warn!(
                        tensor = %spec.llama_name,
                        "skipping GGUF cache commit: tensor size overflows usize"
                    );
                    return None;
                };
                if staging.len() < nbytes {
                    if staging.capacity() < nbytes {
                        staging = Vec::new();
                        if nbytes >= EXACT_STAGING_THRESHOLD {
                            staging.reserve_exact(nbytes);
                        } else {
                            staging.reserve(nbytes);
                        }
                    }
                    staging.resize(nbytes, 0);
                }
                if let Err(err) = plan.read_tensor_bytes_with_lora(
                    checkpoint,
                    lora,
                    &spec.llama_name,
                    &mut staging[..nbytes],
                ) {
                    tracing::warn!(
                        tensor = %spec.llama_name,
                        error = %err,
                        "skipping GGUF cache commit: failed to stream unwritten tensor"
                    );
                    return None;
                }
                if let Err(err) = self.write_tensor_at_index(idx, &staging[..nbytes]) {
                    tracing::warn!(
                        tensor = %spec.llama_name,
                        error = %err,
                        "skipping GGUF cache commit: failed to write tensor payload"
                    );
                    return None;
                }
                fallback_streamed_tensors += 1;
            }
        }

        let mut file = self.file.take()?;
        if let Err(err) = file.flush() {
            tracing::warn!(
                path = %self.tmp_path.display(),
                error = %err,
                "skipping GGUF cache commit: flush failed"
            );
            return None;
        }

        let actual_len = match file.metadata() {
            Ok(meta) => meta.len(),
            Err(err) => {
                tracing::warn!(
                    path = %self.tmp_path.display(),
                    error = %err,
                    "skipping GGUF cache commit: stat temp file failed"
                );
                return None;
            }
        };
        if actual_len != self.layout.expected_total_len {
            tracing::warn!(
                path = %self.tmp_path.display(),
                actual_len,
                expected_len = self.layout.expected_total_len,
                "skipping GGUF cache commit: final size mismatch"
            );
            return None;
        }

        // Durability rule matching `platform::durable::DiskClass`: sync on Persistent/Network
        // filesystems before atomic rename; skip fsync on Ephemeral (tmpfs/overlayfs) mounts.
        if platform::durable::DiskClass::of(&self.tmp_path) != platform::durable::DiskClass::Ephemeral
            && let Err(err) = file.sync_data()
        {
            tracing::warn!(
                path = %self.tmp_path.display(),
                error = %err,
                "skipping GGUF cache commit: sync_data failed"
            );
            return None;
        }

        // Close the handle BEFORE renaming so Windows does not refuse rename with an open handle.
        drop(file);

        // Re-check destination is not a symlink immediately before rename.
        if let Ok(meta) = fs::symlink_metadata(&self.dest)
            && meta.file_type().is_symlink()
        {
            tracing::warn!(
                path = %self.dest.display(),
                "skipping GGUF cache commit: refusing to overwrite symlink"
            );
            return None;
        }

        if let Err(err) = platform::durable::rename_over(&self.tmp_path, &self.dest) {
            tracing::warn!(
                tmp = %self.tmp_path.display(),
                dest = %self.dest.display(),
                error = %err,
                "skipping GGUF cache commit: atomic rename failed"
            );
            return None;
        }

        self.disarmed = true;
        touch_lru_mtime(&self.dest);
        if let Some(parent) = self.dest.parent() {
            let _ = prune_gguf_cache(parent, Some(&self.dest), &self.config);
        }
        let cache_write_ms = self.write_ns / 1_000_000;
        tracing::info!(
            path = %self.dest.display(),
            bytes = actual_len,
            tensors = plan.tensors.len(),
            write_through_tensors,
            fallback_streamed_tensors,
            cache_write_ms,
            "committed transcoded LLM GGUF cache entry"
        );

        Some(GgufCacheWriteResult {
            path: self.dest.clone(),
            bytes_on_disk: actual_len,
            tensor_count: plan.tensors.len(),
            write_through_tensors,
            fallback_streamed_tensors,
            cache_write_ms,
        })
    }
}

impl Drop for GgufWriteThroughSession {
    fn drop(&mut self) {
        // Close the open file handle BEFORE deleting the temp file (required on Windows).
        drop(self.file.take());
        if !self.disarmed {
            let _ = fs::remove_file(&self.tmp_path);
        }
    }
}

/// Standalone streaming `.gguf` cache writer: writes `plan` tensor-by-tensor into
/// `<root>/gguf-cache/<cache_key>_v1.gguf` using a single reused staging buffer and atomic
/// rename.
///
/// Never fails the caller; returns `None` if skipped or on non-fatal I/O error.
pub fn write_gguf_cache_atomic(
    checkpoint: &Checkpoint,
    plan: &GgufMetadataPlan,
    root: &Path,
    weights_fingerprint: &str,
    config: &GgufCacheConfig,
) -> Option<GgufCacheWriteResult> {
    let layout = plan.encode_gguf_header_and_layout().ok()?;
    let key = gguf_cache_key(weights_fingerprint, plan, &layout);
    let session = GgufWriteThroughSession::begin(root, &key, plan, &layout, config)?;
    session.finish(checkpoint, plan)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::time::Duration;
    use tensorfs::format::{
        Body, ClassRef, Component, Config, Encoding, Header, Location, ObjectRef, Part, Tensor,
        Value as TfsValue,
    };
    use tensorfs::store::Store;

    use crate::loader::{GgufValue, LoadPlanOptions};

    /// Build a realistic quantized checkpoint containing `int8.rowwise`, `int8.convrot`,
    /// `fp8.rowwise`, and plain F32 norm tensors so unit tests exercise real CPU transcoding
    /// and verify bit-exact GGUF payloads.
    fn make_transcoded_fixture_checkpoint() -> (tempfile::TempDir, Checkpoint) {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = Store::shared(dir.path()).expect("open store");

        let mut chunk = Vec::<u8>::new();
        let align4k = |buf: &mut Vec<u8>| {
            let rem = buf.len() % 4096;
            if rem != 0 {
                buf.resize(buf.len() + (4096 - rem), 0);
            }
        };

        // 1. `blk.0.attn_q.weight`: int8.rowwise [4, 64] -> Q8_0 (4 * 2 * 34 = 272 bytes)
        let q_w_off = chunk.len() as u64;
        for r in 0..4usize {
            for c in 0..64usize {
                let code = (((r * 37 + c * 11) % 200) as i32 - 100) as i8;
                chunk.push(code as u8);
            }
        }
        let q_w_len = (4 * 64) as u64;
        align4k(&mut chunk);
        let q_s_off = chunk.len() as u64;
        for r in 0..4usize {
            chunk.extend_from_slice(&(0.015f32 * (r as f32 + 1.0)).to_le_bytes());
        }
        let q_s_len = (4 * 4) as u64;
        align4k(&mut chunk);

        // 2. `blk.0.ffn_down.weight`: int8.convrot [2, 64] (kron_regular_h4, rotation_size=16)
        let cr_w_off = chunk.len() as u64;
        for r in 0..2usize {
            for c in 0..64usize {
                let code = (((r * 53 + c * 7) % 180) as i32 - 90) as i8;
                chunk.push(code as u8);
            }
        }
        let cr_w_len = (2 * 64) as u64;
        align4k(&mut chunk);
        let cr_s_off = chunk.len() as u64;
        for r in 0..2usize {
            chunk.extend_from_slice(&(0.02f32 * (r as f32 + 1.0)).to_le_bytes());
        }
        let cr_s_len = (2 * 4) as u64;
        align4k(&mut chunk);

        // 3. `blk.1.attn_k.weight`: fp8.rowwise [2, 32] -> Q8_0 (2 * 1 * 34 = 68 bytes)
        let fp8_w_off = chunk.len() as u64;
        for i in 0..64usize {
            // Safe finite E4M3 codes (0x20..=0x5F)
            chunk.push(0x20 + ((i * 3) % 48) as u8);
        }
        let fp8_w_len = 64u64;
        align4k(&mut chunk);
        let fp8_s_off = chunk.len() as u64;
        chunk.extend_from_slice(&0.125f32.to_le_bytes());
        chunk.extend_from_slice(&0.25f32.to_le_bytes());
        let fp8_s_len = 8u64;
        align4k(&mut chunk);

        // 4. `blk.0.attn_norm.weight`: plain F32 [32] -> 128 bytes (non-multiple of 32? 128 is,
        //    add an extra 1D F32 [7] = 28 bytes to explicitly exercise 32-byte alignment padding!)
        let norm0_off = chunk.len() as u64;
        for i in 0..7usize {
            chunk.extend_from_slice(&((i as f32) * 0.5 + 1.0).to_le_bytes());
        }
        let norm0_len = (7 * 4) as u64;
        align4k(&mut chunk);

        // 5. `output_norm.weight`: plain F32 [5] -> 20 bytes (tests trailing padding!)
        let out_norm_off = chunk.len() as u64;
        for i in 0..5usize {
            chunk.extend_from_slice(&(1.0f32 + i as f32 * 0.1).to_le_bytes());
        }
        let out_norm_len = (5 * 4) as u64;
        align4k(&mut chunk);

        let chunk_ref = store.put_bytes(&chunk).expect("put chunk");

        let mut gguf_kv = serde_json::Map::new();
        gguf_kv.insert(
            "general.architecture".into(),
            json!({"type": "STRING", "value": "qwen3"}),
        );
        gguf_kv.insert(
            "qwen3.block_count".into(),
            json!({"type": "UINT32", "value": 2}),
        );
        gguf_kv.insert(
            "tokenizer.ggml.tokens".into(),
            json!({"type": "array", "sub": "STRING", "value": ["<bos>", "hello", "world"]}),
        );
        let mut config = Config::new();
        config.insert("gguf".into(), serde_json::Value::Object(gguf_kv));

        let tensors = vec![
            Tensor {
                key: "blk.0.attn_q.weight".into(),
                dtype: Dtype::BF16,
                shape: vec![4, 64],
                body: Body::Encoded {
                    encoding: Encoding {
                        scheme: "int8.rowwise".into(),
                        params: BTreeMap::new(),
                    },
                    parts: vec![
                        Part {
                            role: "weight".into(),
                            dtype: Dtype::I8,
                            shape: vec![4, 64],
                            chunk: 0,
                            offset: q_w_off,
                            length: q_w_len,
                        },
                        Part {
                            role: "scale".into(),
                            dtype: Dtype::F32,
                            shape: vec![4],
                            chunk: 0,
                            offset: q_s_off,
                            length: q_s_len,
                        },
                    ],
                },
            },
            Tensor {
                key: "blk.0.ffn_down.weight".into(),
                dtype: Dtype::BF16,
                shape: vec![2, 64],
                body: Body::Encoded {
                    encoding: Encoding {
                        scheme: "int8.convrot".into(),
                        params: BTreeMap::from([
                            ("rotation".into(), TfsValue::Str("kron_regular_h4".into())),
                            ("rotation_size".into(), TfsValue::Int(16)),
                        ]),
                    },
                    parts: vec![
                        Part {
                            role: "weight".into(),
                            dtype: Dtype::I8,
                            shape: vec![2, 64],
                            chunk: 0,
                            offset: cr_w_off,
                            length: cr_w_len,
                        },
                        Part {
                            role: "scale".into(),
                            dtype: Dtype::F32,
                            shape: vec![2],
                            chunk: 0,
                            offset: cr_s_off,
                            length: cr_s_len,
                        },
                    ],
                },
            },
            Tensor {
                key: "blk.1.attn_k.weight".into(),
                dtype: Dtype::BF16,
                shape: vec![2, 32],
                body: Body::Encoded {
                    encoding: Encoding {
                        scheme: "fp8.rowwise".into(),
                        params: BTreeMap::new(),
                    },
                    parts: vec![
                        Part {
                            role: "weight".into(),
                            dtype: Dtype::F8_E4M3,
                            shape: vec![2, 32],
                            chunk: 0,
                            offset: fp8_w_off,
                            length: fp8_w_len,
                        },
                        Part {
                            role: "scale".into(),
                            dtype: Dtype::F32,
                            shape: vec![2],
                            chunk: 0,
                            offset: fp8_s_off,
                            length: fp8_s_len,
                        },
                    ],
                },
            },
            Tensor {
                key: "blk.0.attn_norm.weight".into(),
                dtype: Dtype::F32,
                shape: vec![7],
                body: Body::Data(Location {
                    chunk: 0,
                    offset: norm0_off,
                    length: norm0_len,
                }),
            },
            Tensor {
                key: "output_norm.weight".into(),
                dtype: Dtype::F32,
                shape: vec![5],
                body: Body::Data(Location {
                    chunk: 0,
                    offset: out_norm_off,
                    length: out_norm_len,
                }),
            },
        ];

        let header = Header::new(
            vec![chunk_ref],
            None,
            vec![Component {
                name: "model".into(),
                class: ClassRef::new("cozy", "0", "ggml"),
                config,
                tensors,
                assets: BTreeMap::new(),
                config_file: None,
            }],
            BTreeMap::new(),
        )
        .expect("valid header");
        let header_ref: ObjectRef = store
            .put_bytes(&header.to_cbor().expect("cbor"))
            .expect("put header");
        let ck = store.checkpoint(&header_ref).expect("open checkpoint");
        (dir, ck)
    }

    #[test]
    fn cache_key_is_deterministic_and_invalidates_on_fingerprint_plan_quant_and_schema() {
        let (_dir, ck) = make_transcoded_fixture_checkpoint();
        let plan = GgufMetadataPlan::from_checkpoint(&ck, Some("model")).expect("plan");
        assert!(plan.has_transcoded_tensors());
        let layout = plan.encode_gguf_header_and_layout().expect("layout");

        let fp = "a".repeat(64);
        let k1 = gguf_cache_key(&fp, &plan, &layout);
        let k2 = gguf_cache_key(&fp, &plan, &layout);
        assert_eq!(k1, k2, "identical inputs must produce identical cache keys");
        assert_eq!(k1.len(), 64);

        // 1. Fingerprint change (e.g., weight update / LoRA / override)
        let k_fp = gguf_cache_key(&"b".repeat(64), &plan, &layout);
        assert_ne!(k1, k_fp);

        // 2. Plan truncation option change (`max_layer = Some(1)`)
        let plan_trunc = GgufMetadataPlan::from_checkpoint_with_options(
            &ck,
            Some("model"),
            &LoadPlanOptions {
                max_layer: Some(1),
                skip_lm_head: false,
            },
        )
        .expect("truncated plan");
        let layout_trunc = plan_trunc.encode_gguf_header_and_layout().expect("layout");
        let k_trunc = gguf_cache_key(&fp, &plan_trunc, &layout_trunc);
        assert_ne!(k1, k_trunc);

        // 3. Target quantization / ggml_type_id change
        let mut plan_quant = plan.clone();
        plan_quant.tensors[0].ggml_type_id = 12; // e.g., q4_k instead of q8_0
        let layout_quant = plan_quant.encode_gguf_header_and_layout().expect("layout");
        let k_quant = gguf_cache_key(&fp, &plan_quant, &layout_quant);
        assert_ne!(k1, k_quant);

        // 4. Plan transform metadata change (`permute_heads` / `f32_transform`)
        let mut plan_perm = plan.clone();
        plan_perm.tensors[0].permute_heads = Some(4);
        let layout_perm = plan_perm.encode_gguf_header_and_layout().expect("layout");
        let k_perm = gguf_cache_key(&fp, &plan_perm, &layout_perm);
        assert_ne!(k1, k_perm);

        // 5. KV metadata change (e.g., tokenizer or alignment)
        let mut plan_kv = plan.clone();
        plan_kv
            .kv
            .push(("general.alignment".into(), GgufValue::Uint32(64)));
        let layout_kv = plan_kv.encode_gguf_header_and_layout().expect("layout");
        let k_kv = gguf_cache_key(&fp, &plan_kv, &layout_kv);
        assert_ne!(k1, k_kv);

        // 6. Schema version bump
        let k_v2 = gguf_cache_key_with_schema(&fp, &plan, &layout, GGUF_CACHE_SCHEMA_VERSION + 1);
        assert_ne!(k1, k_v2);
    }

    #[test]
    fn resident_identity_tracks_tensor_transforms_and_lora_targets() {
        let (_dir, ck) = make_transcoded_fixture_checkpoint();
        let plan = GgufMetadataPlan::from_checkpoint(&ck, Some("model")).unwrap();
        let q = plan.tensor_index["blk.0.attn_q.weight"];
        let key = |alter: fn(&mut MappedTensor)| {
            let mut variant = plan.clone();
            alter(&mut variant.tensors[q]);
            resident_weights_fingerprint("base", &variant, ck.header())
        };
        let original = key(|_| {});
        assert_ne!(original, key(|t| t.source_key = Some("other".into())));
        assert_ne!(original, key(|t| t.ne.reverse()));
        assert_ne!(original, key(|t| t.ggml_type_id = 12));
        assert_ne!(
            original,
            key(|t| t.f32_transform = F32ElementTransform::AddOne)
        );
        assert_ne!(
            original,
            key(|t| t.qwen35_v_reorder = Some(Qwen35VReorder::Rows {
                row_offset: 0,
                num_k_heads: 2,
                num_v_per_k: 2,
                head_dim: 1,
            }))
        );
        assert_ne!(
            key(|t| t.read_mode = TensorReadMode::SyntheticF32Bits(vec![0])),
            key(|t| t.read_mode = TensorReadMode::SyntheticF32Bits(vec![1])),
        );
    }

    #[test]
    fn write_through_out_of_order_and_partial_commit_matches_read_tensor_bytes_bit_for_bit() {
        let (dir, ck) = make_transcoded_fixture_checkpoint();
        let plan = GgufMetadataPlan::from_checkpoint(&ck, Some("model")).expect("plan");
        let layout = plan.encode_gguf_header_and_layout().expect("layout");
        let fp = "1".repeat(64);
        let key = gguf_cache_key(&fp, &plan, &layout);
        let cfg = GgufCacheConfig {
            enabled: true,
            max_cache_bytes: Some(64 * 1024 * 1024),
            min_free_headroom_bytes: 0,
        };

        assert!(
            lookup_cached_gguf(dir.path(), &key, &plan, &layout).is_none(),
            "cold lookup must miss"
        );

        let mut session =
            GgufWriteThroughSession::begin_with_free_probe(dir.path(), &key, &plan, &layout, &cfg, |_| Some(1024 * 1024 * 1024))
                .expect("session must open");
        assert!(session.temp_path().exists());
        assert!(!session.dest_path().exists());

        // Write a subset of tensors OUT OF ORDER (last tensor first, then index 1, plus duplicate
        // call simulating an OOM retry) and let `finish()` stream the remaining tensors!
        for idx in [4usize, 1, 1, 3] {
            let spec = &plan.tensors[idx];
            let mut buf = vec![0u8; spec.nbytes as usize];
            plan.read_tensor_bytes(&ck, &spec.llama_name, &mut buf)
                .expect("read tensor");
            session.write_tensor(&spec.llama_name, &buf);
        }

        let res = session.finish(&ck, &plan).expect("commit must succeed");
        assert_eq!(res.tensor_count, 5);
        assert_eq!(res.write_through_tensors, 3);
        assert_eq!(res.fallback_streamed_tensors, 2);
        assert_eq!(res.bytes_on_disk, layout.expected_total_len);

        // Cache hit must succeed and return the exact committed path.
        let hit = lookup_cached_gguf(dir.path(), &key, &plan, &layout).expect("cache hit");
        assert_eq!(hit, res.path);

        // Verify raw file bytes: exact GGUF v3 header + 32-byte-aligned tensor payloads matching
        // `plan.read_tensor_bytes` bit-for-bit, with zeroed alignment padding!
        let file_bytes = fs::read(&hit).expect("read cached gguf");
        assert_eq!(file_bytes.len() as u64, layout.expected_total_len);
        assert_eq!(&file_bytes[..layout.header_bytes.len()], &layout.header_bytes[..]);
        assert_eq!(layout.header_bytes.len() as u64 % layout.alignment, 0);

        let data_section = &file_bytes[layout.header_bytes.len()..];
        for (idx, spec) in plan.tensors.iter().enumerate() {
            let off = layout.tensor_offsets[idx] as usize;
            assert_eq!(off as u64 % layout.alignment, 0);
            let nbytes = spec.nbytes as usize;
            let mut expected = vec![0u8; nbytes];
            plan.read_tensor_bytes(&ck, &spec.llama_name, &mut expected)
                .expect("read expected bytes");
            assert_eq!(
                &data_section[off..off + nbytes],
                &expected[..],
                "tensor `{}` payload in cached GGUF must be bit-identical to read_tensor_bytes",
                spec.llama_name
            );
            let aligned_end = ((off + nbytes) as u64).next_multiple_of(layout.alignment) as usize;
            assert!(
                data_section[off + nbytes..aligned_end]
                    .iter()
                    .all(|&b| b == 0),
                "alignment padding after `{}` must be zeroed",
                spec.llama_name
            );
        }

        // No temp files left behind.
        let leftovers: Vec<_> = fs::read_dir(dir.path().join(GGUF_CACHE_DIR))
            .unwrap()
            .flatten()
            .filter(|e| e.file_name().to_string_lossy().contains(".tmp."))
            .collect();
        assert!(leftovers.is_empty(), "temp file must be cleaned up after rename");
    }

    #[test]
    fn corrupt_or_truncated_cached_gguf_is_deleted_and_falls_back_cleanly() {
        let (dir, ck) = make_transcoded_fixture_checkpoint();
        let plan = GgufMetadataPlan::from_checkpoint(&ck, Some("model")).expect("plan");
        let layout = plan.encode_gguf_header_and_layout().expect("layout");
        let fp = "2".repeat(64);
        let key = gguf_cache_key(&fp, &plan, &layout);
        let cfg = GgufCacheConfig {
            enabled: true,
            max_cache_bytes: Some(64 * 1024 * 1024),
            min_free_headroom_bytes: 0,
        };

        let res = write_gguf_cache_atomic(&ck, &plan, dir.path(), &fp, &cfg).expect("write cache");
        assert!(lookup_cached_gguf(dir.path(), &key, &plan, &layout).is_some());

        // Case 1: Truncate the file by 17 bytes.
        let mut bytes = fs::read(&res.path).unwrap();
        bytes.truncate(bytes.len() - 17);
        fs::write(&res.path, &bytes).unwrap();
        assert!(
            lookup_cached_gguf(dir.path(), &key, &plan, &layout).is_none(),
            "truncated file must miss"
        );
        assert!(
            !res.path.exists(),
            "truncated corrupt file must be deleted automatically"
        );

        // Rebuild cache, then corrupt GGUF magic bytes while preserving exact file size.
        let res2 = write_gguf_cache_atomic(&ck, &plan, dir.path(), &fp, &cfg).expect("rewrite");
        let mut bytes2 = fs::read(&res2.path).unwrap();
        bytes2[0..4].copy_from_slice(b"BAD!");
        fs::write(&res2.path, &bytes2).unwrap();
        assert!(
            lookup_cached_gguf(dir.path(), &key, &plan, &layout).is_none(),
            "bad-magic file must miss"
        );
        assert!(
            !res2.path.exists(),
            "bad-magic corrupt file must be deleted automatically"
        );

        // Rebuild cache, then flip a byte inside the header payload (past the 24-byte prefix).
        let res3 = write_gguf_cache_atomic(&ck, &plan, dir.path(), &fp, &cfg).expect("rewrite");
        let mut bytes3 = fs::read(&res3.path).unwrap();
        let flip_idx = layout.header_bytes.len() / 2;
        bytes3[flip_idx] ^= 0xFF;
        fs::write(&res3.path, &bytes3).unwrap();
        assert!(
            lookup_cached_gguf(dir.path(), &key, &plan, &layout).is_none(),
            "header-corrupted file must miss"
        );
        assert!(
            !res3.path.exists(),
            "header-corrupted file must be deleted automatically"
        );
    }

    #[test]
    fn bounded_lru_eviction_removes_oldest_first_and_insufficient_disk_skips_gracefully() {
        let dir = tempfile::tempdir().expect("tempdir");
        let cache_dir = dir.path().join(GGUF_CACHE_DIR);
        fs::create_dir_all(&cache_dir).unwrap();

        let make_entry = |name: &str, size: usize, age_secs: u64| -> PathBuf {
            let p = cache_dir.join(name);
            let f = File::create(&p).unwrap();
            f.set_len(size as u64).unwrap();
            let t = SystemTime::now() - Duration::from_secs(age_secs);
            f.set_modified(t).unwrap();
            p
        };

        let oldest = make_entry("aaaa_v1.gguf", 4000, 300);
        let middle = make_entry("bbbb_v1.gguf", 4000, 200);
        let newest = make_entry("cccc_v1.gguf", 4000, 100);
        let dest = cache_dir.join("dddd_v1.gguf");

        // Case 1: Insufficient disk space EVEN AFTER evicting everything -> MUST skip without
        // deleting any healthy existing entry!
        let cfg_tight_disk = GgufCacheConfig {
            enabled: true,
            max_cache_bytes: Some(20_000),
            min_free_headroom_bytes: 10_000,
        };
        let skip = prepare_cache_space_with_free(
            &cache_dir,
            &dest,
            5_000,
            &cfg_tight_disk,
            |_| Some(2_000), // 2_000 free + 12_000 evictable = 14_000 < 5_000 + 10_000
        );
        assert_eq!(
            skip,
            CacheSpaceOutcome::Skipped {
                reason: "insufficient_disk_space"
            }
        );
        assert!(oldest.exists(), "must not evict when eviction cannot satisfy headroom");
        assert!(middle.exists());
        assert!(newest.exists());

        // Case 2: Cache budget (10_000 B) requires evicting oldest TWO entries (4k + 4k) to fit
        // a 5_000 B new entry alongside newest (4_000 + 5_000 = 9_000 <= 10_000).
        let cfg_budget = GgufCacheConfig {
            enabled: true,
            max_cache_bytes: Some(10_000),
            min_free_headroom_bytes: 1_000,
        };
        let ready = prepare_cache_space_with_free(
            &cache_dir,
            &dest,
            5_000,
            &cfg_budget,
            |_| Some(100_000),
        );
        assert_eq!(
            ready,
            CacheSpaceOutcome::Ready {
                evicted_files: 2,
                evicted_bytes: 8_000,
            }
        );
        assert!(!oldest.exists(), "oldest entry must be evicted first");
        assert!(!middle.exists(), "second-oldest entry must be evicted next");
        assert!(newest.exists(), "newest entry must be preserved");

        // Case 3: Zero budget (`max_cache_bytes == Some(0)`) skips cleanly without evicting `newest`.
        let cfg_zero = GgufCacheConfig {
            enabled: true,
            max_cache_bytes: Some(0),
            min_free_headroom_bytes: 1_000,
        };
        let zero_budget = prepare_cache_space_with_free(
            &cache_dir,
            &dest,
            15_000,
            &cfg_zero,
            |_| Some(100_000),
        );
        assert_eq!(
            zero_budget,
            CacheSpaceOutcome::Skipped {
                reason: "entry_exceeds_budget"
            }
        );
        assert!(newest.exists());

        // Case 4: Single active entry larger than `max_cache_bytes` (e.g. a 33 GiB Qwen3-VL-32B
        // checkpoint under a tighter custom cap) is STILL allowed when disk headroom permits,
        // evicting all older sibling entries first (matching `prune_gguf_cache` protection)!
        let single_oversized = prepare_cache_space_with_free(
            &cache_dir,
            &dest,
            15_000,
            &cfg_budget,
            |_| Some(100_000),
        );
        assert_eq!(
            single_oversized,
            CacheSpaceOutcome::Ready {
                evicted_files: 1,
                evicted_bytes: 4_000,
            }
        );
        assert!(
            !newest.exists(),
            "older sibling must be evicted to make room for single oversized active entry"
        );
    }

    #[test]
    fn default_disk_headroom_governed_cache_holds_large_pe_te_pair_and_evicts_only_under_disk_pressure()
    {
        const GIB: u64 = 1024 * 1024 * 1024;
        let cfg = GgufCacheConfig::default();
        assert_eq!(
            cfg.max_cache_bytes, None,
            "default gguf-cache must have no arbitrary hardcoded GiB cap"
        );
        assert_eq!(cfg.min_free_headroom_bytes, DEFAULT_MIN_FREE_HEADROOM_BYTES);

        let dir = tempfile::tempdir().expect("tempdir");
        let cache_dir = dir.path().join(GGUF_CACHE_DIR);
        fs::create_dir_all(&cache_dir).unwrap();

        let make_sparse = |name: &str, size_bytes: u64, age_secs: u64| -> PathBuf {
            let p = cache_dir.join(name);
            let f = File::create(&p).unwrap();
            f.set_len(size_bytes).unwrap();
            f.set_modified(SystemTime::now() - Duration::from_secs(age_secs))
                .unwrap();
            p
        };
        let older_mistral = make_sparse("aaaa_mistral24b_v1.gguf", 24 * GIB, 300);
        let h3_pe = make_sparse("bbbb_h3_image_pe_v1.gguf", 29 * GIB, 100);
        let qwen32b_dest = cache_dir.join("cccc_qwen3vl32b_v1.gguf");

        // 1. Ample free disk (80 GiB free >= 33 GiB incoming + 8 GiB headroom):
        //    `minimax-h3-image-pe` (29 GiB) + `qwen3-vl-32b` TE (33 GiB) + `mistral-24b` (24 GiB)
        //    = 86 GiB ALL stay cached with ZERO eviction!
        let ample = prepare_cache_space_with_free(
            &cache_dir,
            &qwen32b_dest,
            33 * GIB,
            &cfg,
            |_| Some(80 * GIB),
        );
        assert_eq!(
            ample,
            CacheSpaceOutcome::Ready {
                evicted_files: 0,
                evicted_bytes: 0,
            }
        );
        assert!(older_mistral.exists());
        assert!(h3_pe.exists());

        // 2. Tight free disk (20 GiB free < 33 GiB incoming + 8 GiB headroom = 41 GiB):
        //    LRU evicts ONLY the oldest 24 GiB Mistral (20 + 24 = 44 GiB >= 41 GiB), preserving
        //    the 29 GiB `minimax-h3-image-pe` alongside the incoming 33 GiB TE!
        let tight = prepare_cache_space_with_free(
            &cache_dir,
            &qwen32b_dest,
            33 * GIB,
            &cfg,
            |_| Some(20 * GIB),
        );
        assert_eq!(
            tight,
            CacheSpaceOutcome::Ready {
                evicted_files: 1,
                evicted_bytes: 24 * GIB,
            }
        );
        assert!(!older_mistral.exists(), "oldest 24 GiB model must be evicted under disk pressure");
        assert!(h3_pe.exists(), "newer 29 GiB PE must survive once disk headroom is restored");

        // 3. Explicit optional cap (`Some(24 GiB)`) still enforces the cap and allows a single
        //    oversized 33 GiB active entry by evicting older siblings when disk headroom permits.
        let custom_24gib = GgufCacheConfig {
            enabled: true,
            max_cache_bytes: Some(24 * GIB),
            min_free_headroom_bytes: 8 * GIB,
        };
        let oversized_ready = prepare_cache_space_with_free(
            &cache_dir,
            &qwen32b_dest,
            33 * GIB,
            &custom_24gib,
            |_| Some(50 * GIB),
        );
        assert_eq!(
            oversized_ready,
            CacheSpaceOutcome::Ready {
                evicted_files: 1,
                evicted_bytes: 29 * GIB,
            }
        );
        assert!(!h3_pe.exists(), "older sibling evicted under explicit optional 24 GiB cap");
    }

    #[test]
    fn cleans_up_aborted_temp_file_on_drop_and_refuses_invalid_roots() {
        let (dir, ck) = make_transcoded_fixture_checkpoint();
        let plan = GgufMetadataPlan::from_checkpoint(&ck, Some("model")).expect("plan");
        let layout = plan.encode_gguf_header_and_layout().expect("layout");
        let fp = "3".repeat(64);
        let key = gguf_cache_key(&fp, &plan, &layout);

        // Empty root & `..` traversal must be refused cleanly.
        assert!(gguf_cache_path(Path::new(""), &key).is_err());
        assert!(gguf_cache_path(Path::new("/tmp/../etc"), &key).is_err());
        assert!(gguf_cache_path(dir.path(), "not-hex!").is_err());

        // Dropping an unfinished session removes the temp file immediately.
        let cfg = GgufCacheConfig {
            enabled: true,
            max_cache_bytes: Some(64 * 1024 * 1024),
            min_free_headroom_bytes: 0,
        };
        let tmp_path = {
            let session = GgufWriteThroughSession::begin_with_free_probe(
                dir.path(),
                &key,
                &plan,
                &layout,
                &cfg,
                |_| Some(1024 * 1024 * 1024),
            )
            .expect("session");
            let p = session.temp_path().to_path_buf();
            assert!(p.exists());
            p
        };
        assert!(
            !tmp_path.exists(),
            "dropping unfinished session must remove temp file"
        );
    }

    #[test]
    fn custom_alignment_and_duplicate_kv_deduplication_encode_cleanly() {
        let (dir, ck) = make_transcoded_fixture_checkpoint();
        let mut plan = GgufMetadataPlan::from_checkpoint(&ck, Some("model")).expect("plan");
        // Push duplicate KV + custom 64-byte alignment.
        plan.kv
            .push(("general.alignment".into(), GgufValue::Uint32(32)));
        plan.kv
            .push(("general.alignment".into(), GgufValue::Uint32(64)));
        let layout = plan.encode_gguf_header_and_layout().expect("layout");
        assert_eq!(layout.alignment, 64);
        // 3 original KVs + 1 deduplicated `general.alignment` = 4 KVs (not 5!).
        assert_eq!(layout.kv_count, 4);
        assert_eq!(layout.header_bytes.len() as u64 % 64, 0);
        assert_eq!(layout.total_data_bytes % 64, 0);

        let fp = "4".repeat(64);
        let cfg = GgufCacheConfig {
            enabled: true,
            max_cache_bytes: Some(64 * 1024 * 1024),
            min_free_headroom_bytes: 0,
        };
        let res = write_gguf_cache_atomic(&ck, &plan, dir.path(), &fp, &cfg).expect("write");
        let key = gguf_cache_key(&fp, &plan, &layout);
        assert_eq!(
            lookup_cached_gguf(dir.path(), &key, &plan, &layout),
            Some(res.path)
        );
    }

    #[test]
    fn malformed_huge_alignment_returns_error_instead_of_panicking_and_promote_direct_hashes_sources()
    {
        let (_dir, ck) = make_transcoded_fixture_checkpoint();
        let mut plan = GgufMetadataPlan::from_checkpoint(&ck, Some("model")).expect("plan");

        // `general.alignment = 1 << 63` with >= 2 tensors overflows `checked_next_multiple_of`
        // cleanly into `LoadError::Metadata` instead of panicking.
        let mut bad_align = plan.clone();
        bad_align
            .kv
            .push(("general.alignment".into(), GgufValue::Uint64(1u64 << 63)));
        let err = bad_align
            .encode_gguf_header_and_layout()
            .expect_err("huge alignment must return Metadata error instead of panicking");
        assert!(
            err.to_string().contains("alignment overflow"),
            "unexpected error: {err}"
        );

        // `PromoteDirectToF32` must hash `t.sources` just like `Direct`.
        let fp = "5".repeat(64);
        let norm_idx = plan
            .tensors
            .iter()
            .position(|t| t.llama_name == "blk.0.attn_norm.weight")
            .unwrap();
        plan.tensors[norm_idx].read_mode = TensorReadMode::PromoteDirectToF32 {
            source_dtype: Dtype::BF16,
        };
        let layout_a = plan.encode_gguf_header_and_layout().expect("layout a");
        let key_a = gguf_cache_key(&fp, &plan, &layout_a);

        plan.tensors[norm_idx].sources[0].offset += 4096;
        let layout_b = plan.encode_gguf_header_and_layout().expect("layout b");
        let key_b = gguf_cache_key(&fp, &plan, &layout_b);
        assert_ne!(
            key_a, key_b,
            "mutating sources on PromoteDirectToF32 must invalidate cache key"
        );
    }

    #[test]
    fn prune_gguf_cache_enforces_lru_protects_active_entry_touches_mtime_and_cleans_stale_tmps() {
        assert_eq!(
            GgufCacheConfig::default().max_cache_bytes,
            None,
            "default gguf-cache must have no arbitrary hardcoded GiB cap"
        );

        let (dir, ck) = make_transcoded_fixture_checkpoint();
        let plan = GgufMetadataPlan::from_checkpoint(&ck, Some("model")).expect("plan");
        let layout = plan.encode_gguf_header_and_layout().expect("layout");
        let cache_dir = dir.path().join(GGUF_CACHE_DIR);
        let cfg_big = GgufCacheConfig {
            enabled: true,
            max_cache_bytes: Some(64 * 1024 * 1024),
            min_free_headroom_bytes: 0,
        };

        // Write a real valid entry (`hit_entry`) and backdate its mtime to 600s ago.
        let fp_hit = "a".repeat(64);
        let key_hit = gguf_cache_key(&fp_hit, &plan, &layout);
        let hit_res =
            write_gguf_cache_atomic(&ck, &plan, dir.path(), &fp_hit, &cfg_big).expect("write hit");
        let hit_size = hit_res.bytes_on_disk;
        let old_time = SystemTime::now() - Duration::from_secs(600);
        platform::durable::set_times(&hit_res.path, fs::FileTimes::new().set_modified(old_time))
            .unwrap();

        // Create two sibling entries that are NEWER than `old_time` (300s and 200s ago), plus
        // one orphaned `.tmp.<dead-pid>.*` file (dead owner PID, cleaned by cr-364 PID liveness)
        // and one active `.tmp.<live-pid>.*` file (live owner PID, preserved while the writer is alive).
        let make_sized = |name: &str, size: u64, age_secs: u64| -> PathBuf {
            let p = cache_dir.join(name);
            let f = File::create(&p).unwrap();
            f.set_len(size).unwrap();
            f.set_modified(SystemTime::now() - Duration::from_secs(age_secs))
                .unwrap();
            p
        };
        let older_unused = make_sized("1111_v1.gguf", 4000, 300);
        let newer_unused = make_sized("2222_v1.gguf", 4000, 200);
        let live_pid = std::process::id();
        let dead_pid = (999_999u32..u32::MAX)
            .find(|&pid| !platform::liveness::pid_is_live(pid))
            .expect("must find a non-existent PID");
        let stale_tmp = make_sized(&format!("3333_v1.gguf.tmp.{dead_pid}.0"), 2048, 2000);
        let fresh_tmp = make_sized(&format!("4444_v1.gguf.tmp.{live_pid}.1"), 2048, 5);

        // Cache hit on `hit_entry` MUST refresh its mtime to now -> now `older_unused` is LRU!
        let looked_up = lookup_cached_gguf(dir.path(), &key_hit, &plan, &layout)
            .expect("valid cached gguf must hit");
        assert_eq!(looked_up, hit_res.path);

        // Prune with a cap that fits `hit_entry` + `newer_unused` (but NOT `older_unused`).
        let cap_two = hit_size + 4000;
        let prune_cfg = GgufCacheConfig {
            enabled: true,
            max_cache_bytes: Some(cap_two),
            min_free_headroom_bytes: 0,
        };
        let summary = prune_gguf_cache_with_free_at(
            &cache_dir,
            None,
            &prune_cfg,
            SystemTime::now(),
            STALE_TMP_AGE,
            |_| Some(100 * 1024 * 1024),
        );
        assert_eq!(summary.removed_stale_tmps, 1, "stale .tmp file must be cleaned");
        assert!(!stale_tmp.exists(), "stale .tmp must be deleted");
        assert!(fresh_tmp.exists(), "in-flight fresh .tmp must be preserved");
        assert_eq!(summary.evicted_files, 1);
        assert!(!older_unused.exists(), "oldest unhit entry must be evicted first");
        assert!(newer_unused.exists(), "newer entry must survive");
        assert!(
            hit_res.path.exists(),
            "cache-hit entry whose mtime was touched must survive LRU eviction"
        );

        // Protecting an active entry MUST preserve it even when its own size exceeds `max_cache_bytes`,
        // while still evicting every non-protected sibling.
        let tiny_cfg = GgufCacheConfig {
            enabled: true,
            max_cache_bytes: Some(1),
            min_free_headroom_bytes: 0,
        };
        let protected_summary = prune_gguf_cache_with_free_at(
            &cache_dir,
            Some(&hit_res.path),
            &tiny_cfg,
            SystemTime::now(),
            STALE_TMP_AGE,
            |_| Some(100 * 1024 * 1024),
        );
        assert_eq!(protected_summary.evicted_files, 1);
        assert!(!newer_unused.exists(), "unprotected sibling must be evicted");
        assert!(
            hit_res.path.exists(),
            "protected active entry must NEVER be evicted even when larger than max_cache_bytes"
        );
    }

    #[test]
    fn write_through_finish_prunes_concurrent_overshoot_while_protecting_new_entry() {
        let (dir, ck) = make_transcoded_fixture_checkpoint();
        let plan = GgufMetadataPlan::from_checkpoint(&ck, Some("model")).expect("plan");
        let layout = plan.encode_gguf_header_and_layout().expect("layout");
        let fp = "9".repeat(64);
        let key = gguf_cache_key(&fp, &plan, &layout);
        let cache_dir = dir.path().join(GGUF_CACHE_DIR);

        let entry_len = layout.expected_total_len;
        let cfg = GgufCacheConfig {
            enabled: true,
            max_cache_bytes: Some(entry_len + 1024),
            min_free_headroom_bytes: 0,
        };

        let session = GgufWriteThroughSession::begin_with_free_probe(
            dir.path(),
            &key,
            &plan,
            &layout,
            &cfg,
            |_| Some(1024 * 1024 * 1024),
        )
        .expect("begin session");

        // Simulate a concurrent peer committing an older entry AFTER `begin()` checked space!
        let concurrent_peer = cache_dir.join("deadbeef_v1.gguf");
        let f = File::create(&concurrent_peer).unwrap();
        f.set_len(2048).unwrap();
        f.set_modified(SystemTime::now() - Duration::from_secs(120))
            .unwrap();

        let res = session.finish(&ck, &plan).expect("commit must succeed");
        assert!(
            res.path.exists(),
            "newly committed entry must be preserved after post-commit prune"
        );
        assert!(
            !concurrent_peer.exists(),
            "post-commit prune must evict concurrent overshoot entry to enforce max_cache_bytes"
        );
    }

    #[test]
    fn write_through_skips_non_transcoded_plans_and_ephemeral_tmpfs_roots() {
        let (dir, ck) = make_transcoded_fixture_checkpoint();
        let transcoded_plan = GgufMetadataPlan::from_checkpoint(&ck, Some("model")).expect("plan");
        assert!(transcoded_plan.has_transcoded_tensors());
        let layout = transcoded_plan
            .encode_gguf_header_and_layout()
            .expect("layout");
        let fp = "7".repeat(64);
        let key = gguf_cache_key(&fp, &transcoded_plan, &layout);
        let cfg = GgufCacheConfig {
            enabled: true,
            max_cache_bytes: Some(64 * 1024 * 1024),
            min_free_headroom_bytes: 0,
        };

        // 1. Ephemeral / tmpfs / `/dev/shm` roots must always be detected and refused.
        assert!(is_ephemeral_cache_root(Path::new(
            "/dev/shm/cozy-run-123/executors/exec-1"
        )));
        assert!(is_ephemeral_cache_root(Path::new(
            "/var/tmp/cozy-run-999/work"
        )));
        assert!(is_ephemeral_cache_root(Path::new(
            "/var/lib/cozy/executors/exec-7"
        )));
        assert!(is_ephemeral_cache_root_with_fs_kind(dir.path(), |_| {
            "tmpfs"
        }));
        assert!(is_ephemeral_cache_root_with_fs_kind(dir.path(), |_| {
            "ramfs"
        }));
        assert!(!is_ephemeral_cache_root_with_fs_kind(dir.path(), |_| {
            "ext4"
        }));
        assert!(!is_ephemeral_cache_root_with_fs_kind(dir.path(), |_| {
            "overlayfs"
        }));

        // `GgufWriteThroughSession::begin` refuses ephemeral per-executor roots even for
        // transcoded checkpoints.
        let ephem_root = dir.path().join("executors").join("exec-42");
        fs::create_dir_all(&ephem_root).unwrap();
        assert!(
            GgufWriteThroughSession::begin_with_free_probe(
                &ephem_root,
                &key,
                &transcoded_plan,
                &layout,
                &cfg,
                |_| Some(1024 * 1024 * 1024),
            )
            .is_none(),
            "ephemeral per-executor root must never open a GGUF write-through session"
        );
        assert!(
            !ephem_root.join(GGUF_CACHE_DIR).exists(),
            "refused ephemeral root must not create gguf-cache directory"
        );

        // 2. Native GGML plans (`!has_transcoded_tensors()`) must never write-through.
        let mut direct_plan = transcoded_plan.clone();
        for t in &mut direct_plan.tensors {
            t.read_mode = TensorReadMode::Direct;
        }
        assert!(!direct_plan.has_transcoded_tensors());
        let direct_layout = direct_plan
            .encode_gguf_header_and_layout()
            .expect("direct layout");
        let direct_key = gguf_cache_key(&fp, &direct_plan, &direct_layout);
        assert!(
            GgufWriteThroughSession::begin_with_free_probe(
                dir.path(),
                &direct_key,
                &direct_plan,
                &direct_layout,
                &cfg,
                |_| Some(1024 * 1024 * 1024),
            )
            .is_none(),
            "native direct GGML plan must never write-through a duplicate .gguf file"
        );
        assert!(
            !dir.path().join(GGUF_CACHE_DIR).exists(),
            "refused direct plan must not create gguf-cache directory"
        );
    }
}

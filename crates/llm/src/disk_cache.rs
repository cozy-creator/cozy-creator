//! Shared disk-headroom budget configuration and LRU cache pruning for on-disk `.gguf` caches
//! (`<root>/gguf-cache/` and `<root>/mmproj-cache/`).
//!
//! 100% safe Rust (`#![forbid(unsafe_code)]`), symlink-refusing, and governed by real free disk
//! headroom (`platform::durable::space`) with optional operator byte ceilings.

#![forbid(unsafe_code)]

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

/// Default minimum free disk headroom preserved after writing a cached `.gguf` (8 GiB).
///
/// By default, disk caches have no arbitrary fixed GiB ceiling and are governed dynamically by
/// real free disk headroom (`platform::durable::space`): older `.gguf` files are LRU-evicted only
/// when needed to preserve at least this much free disk space (or when an operator sets an
/// explicit `*_MAX_BYTES` / `*_MAX_GIB` cap).
pub const DEFAULT_MIN_FREE_HEADROOM_BYTES: u64 = 8 * 1024 * 1024 * 1024;

/// Orphaned `.tmp*` files older than this age (15 minutes) are cleaned up during cache maintenance.
pub const STALE_TMP_AGE: Duration = Duration::from_secs(900);

/// Shared budget configuration governing disk headroom guards and optional byte ceiling.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiskCacheConfig {
    pub max_cache_bytes: Option<u64>,
    pub min_free_headroom_bytes: u64,
}

impl Default for DiskCacheConfig {
    fn default() -> Self {
        Self {
            max_cache_bytes: None,
            min_free_headroom_bytes: DEFAULT_MIN_FREE_HEADROOM_BYTES,
        }
    }
}

impl DiskCacheConfig {
    /// Load configuration from defaults plus `<prefix>_MAX_BYTES`, `<prefix>_MAX_GIB`,
    /// `<prefix>_MIN_FREE_BYTES`, and `<prefix>_MIN_FREE_GIB` environment variables.
    pub fn from_env_prefix(prefix: &str) -> Self {
        Self::from_env_values(
            std::env::var(format!("{prefix}_MAX_BYTES")).ok().as_deref(),
            std::env::var(format!("{prefix}_MAX_GIB")).ok().as_deref(),
            std::env::var(format!("{prefix}_MIN_FREE_BYTES"))
                .ok()
                .as_deref(),
            std::env::var(format!("{prefix}_MIN_FREE_GIB"))
                .ok()
                .as_deref(),
        )
    }

    /// Parse explicit optional env-var strings into a [`DiskCacheConfig`].
    pub fn from_env_values(
        max_bytes_raw: Option<&str>,
        max_gib_raw: Option<&str>,
        min_free_bytes_raw: Option<&str>,
        min_free_gib_raw: Option<&str>,
    ) -> Self {
        let mut cfg = Self::default();
        if let Some(raw) = max_bytes_raw
            && let Ok(bytes) = raw.trim().parse::<u64>()
        {
            cfg.max_cache_bytes = Some(bytes);
        } else if let Some(raw) = max_gib_raw
            && let Ok(gib) = raw.trim().parse::<u64>()
        {
            cfg.max_cache_bytes = Some(gib.saturating_mul(1024 * 1024 * 1024));
        }
        if let Some(raw) = min_free_bytes_raw
            && let Ok(bytes) = raw.trim().parse::<u64>()
        {
            cfg.min_free_headroom_bytes = bytes;
        } else if let Some(raw) = min_free_gib_raw
            && let Ok(gib) = raw.trim().parse::<u64>()
        {
            cfg.min_free_headroom_bytes = gib.saturating_mul(1024 * 1024 * 1024);
        }
        cfg
    }
}

/// Summary returned by [`prune_disk_cache`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DiskCachePruneResult {
    pub evicted_files: usize,
    pub evicted_bytes: u64,
    pub removed_stale_tmps: usize,
    pub remaining_bytes: u64,
}

#[derive(Debug)]
pub(crate) struct CacheEntryInfo {
    pub(crate) path: PathBuf,
    pub(crate) bytes: u64,
    mtime: SystemTime,
}

fn nearest_existing_ancestor(path: &Path) -> Option<&Path> {
    let mut cur = Some(path);
    while let Some(p) = cur {
        if p.exists() {
            return Some(p);
        }
        cur = p.parent();
    }
    None
}

pub(crate) fn default_free_space_bytes(path: &Path) -> Option<u64> {
    let probe = nearest_existing_ancestor(path)?;
    platform::durable::space(probe).ok().map(|s| s.free)
}

fn is_temp_cache_filename(name: &str) -> bool {
    name.starts_with(".tmp") || name.contains(".tmp.") || name.ends_with(".tmp")
}

fn temp_file_owner_pid(name: &str) -> Option<u32> {
    let rest = name
        .split_once(".tmp.")
        .map(|(_, after)| after)
        .or_else(|| name.strip_prefix(".tmp."))?;
    let digits = rest.split('.').next()?;
    digits.parse::<u32>().ok().filter(|&pid| pid > 0)
}

pub(crate) fn cleanup_stale_temp_files_at(
    cache_dir: &Path,
    now: SystemTime,
    max_age: Duration,
) -> usize {
    let Ok(entries) = fs::read_dir(cache_dir) else {
        return 0;
    };
    let mut removed = 0usize;
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        if !is_temp_cache_filename(name_str) {
            continue;
        }
        let path = entry.path();
        let Ok(meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        if meta.file_type().is_symlink() || !meta.file_type().is_file() {
            continue;
        }
        // Cr-364: never unlink a sibling process's `.tmp.<pid>.*` temp while that PID is live.
        if let Some(pid) = temp_file_owner_pid(name_str) {
            if platform::liveness::pid_is_live(pid) {
                continue;
            }
            if fs::remove_file(&path).is_ok() {
                removed += 1;
            }
            continue;
        }
        let Ok(mtime) = meta.modified() else {
            continue;
        };
        if now.duration_since(mtime).unwrap_or_default() >= max_age
            && fs::remove_file(&path).is_ok()
        {
            removed += 1;
        }
    }
    removed
}

fn paths_match_in_dir(entry_path: &Path, protect: &Path, protect_canonical: Option<&Path>) -> bool {
    if entry_path == protect {
        return true;
    }
    if let Some(canon) = protect_canonical
        && fs::canonicalize(entry_path).ok().as_deref() == Some(canon)
    {
        return true;
    }
    false
}

pub(crate) fn list_cache_entries_lru(
    cache_dir: &Path,
    exclude: Option<&Path>,
) -> (Vec<CacheEntryInfo>, u64) {
    let Ok(entries) = fs::read_dir(cache_dir) else {
        return (Vec::new(), 0);
    };
    let protect_canonical = exclude.and_then(|p| fs::canonicalize(p).ok());
    let mut out = Vec::new();
    let mut protected_bytes = 0u64;
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        if !name_str.ends_with(".gguf") || is_temp_cache_filename(name_str) {
            continue;
        }
        let Ok(meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        if meta.file_type().is_symlink() || !meta.file_type().is_file() {
            continue;
        }
        if exclude.is_some_and(|p| paths_match_in_dir(&path, p, protect_canonical.as_deref())) {
            protected_bytes = protected_bytes.saturating_add(meta.len());
            continue;
        }
        let mtime = meta.modified().unwrap_or(SystemTime::UNIX_EPOCH);
        out.push(CacheEntryInfo {
            path,
            bytes: meta.len(),
            mtime,
        });
    }
    out.sort_by(|a, b| a.mtime.cmp(&b.mtime).then_with(|| a.path.cmp(&b.path)));
    (out, protected_bytes)
}

/// Enforce `config.max_cache_bytes` (when set) and `config.min_free_headroom_bytes` over
/// `cache_dir` via LRU eviction (oldest `mtime` first), cleaning stale temp files while NEVER
/// evicting `protect`.
pub fn prune_disk_cache(
    cache_dir: &Path,
    protect: Option<&Path>,
    config: &DiskCacheConfig,
    label: &str,
) -> DiskCachePruneResult {
    prune_disk_cache_with_free_at(
        cache_dir,
        protect,
        config,
        SystemTime::now(),
        STALE_TMP_AGE,
        label,
        default_free_space_bytes,
    )
}

pub(crate) fn prune_disk_cache_with_free_at(
    cache_dir: &Path,
    protect: Option<&Path>,
    config: &DiskCacheConfig,
    now: SystemTime,
    stale_tmp_age: Duration,
    label: &str,
    free_bytes_fn: impl FnOnce(&Path) -> Option<u64>,
) -> DiskCachePruneResult {
    let Ok(dir_meta) = fs::symlink_metadata(cache_dir) else {
        return DiskCachePruneResult::default();
    };
    if dir_meta.file_type().is_symlink() || !dir_meta.file_type().is_dir() {
        return DiskCachePruneResult::default();
    }

    let removed_stale_tmps = cleanup_stale_temp_files_at(cache_dir, now, stale_tmp_age);
    let (entries, protected_bytes) = list_cache_entries_lru(cache_dir, protect);
    let mut total_bytes: u64 =
        protected_bytes.saturating_add(entries.iter().map(|e| e.bytes).sum::<u64>());
    let mut effective_free = free_bytes_fn(cache_dir);
    let mut evicted_files = 0usize;
    let mut evicted_bytes = 0u64;

    let constraints_met = |bytes: u64, free: Option<u64>| -> bool {
        let within_budget = config.max_cache_bytes.is_none_or(|cap| bytes <= cap);
        let enough_disk = free.is_none_or(|f| f >= config.min_free_headroom_bytes);
        within_budget && enough_disk
    };

    for entry in entries {
        if constraints_met(total_bytes, effective_free) {
            break;
        }
        match fs::remove_file(&entry.path) {
            Ok(()) => {
                total_bytes = total_bytes.saturating_sub(entry.bytes);
                if let Some(ref mut f) = effective_free {
                    *f = f.saturating_add(entry.bytes);
                }
                evicted_files += 1;
                evicted_bytes = evicted_bytes.saturating_add(entry.bytes);
                tracing::info!(
                    cache = label,
                    evicted_path = %entry.path.display(),
                    evicted_mib = entry.bytes / (1024 * 1024),
                    remaining_mib = total_bytes / (1024 * 1024),
                    max_cache_mib = ?config.max_cache_bytes.map(|b| b / (1024 * 1024)),
                    min_free_headroom_mib = config.min_free_headroom_bytes / (1024 * 1024),
                    "evicted LRU cache entry to stay within disk/cache budget"
                );
            }
            Err(err) => {
                tracing::warn!(
                    cache = label,
                    path = %entry.path.display(),
                    error = %err,
                    "failed to remove LRU cache entry; continuing"
                );
            }
        }
    }

    DiskCachePruneResult {
        evicted_files,
        evicted_bytes,
        removed_stale_tmps,
        remaining_bytes: total_bytes,
    }
}

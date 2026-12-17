//! Pipelined `PreEncodeText` overlap & bounded single-flight in-memory cache
//! (Disaggregated Serving Phase 2b).
//!
//! Owner decision (2026-12-13):
//! - Strictly intra-node across GPUs owned by the local `cozy-runtime` daemon.
//! - Zero `.safetensors` temp files anywhere: stashes raw in-memory [`ExtractedHiddenStates`]
//!   BF16 tensor buffers inside a bounded, TTL-evicted, panic-safe LRU cache (`MAX_ENTRIES = 16`,
//!   `MAX_TOTAL_BYTES = 256 MiB`, `TTL = 120s`).
//! - On multi-GPU hosts with a dedicated or idle peer TE GPU ([`TePlacementRouter`]), when request
//!   `R_{i+1}` arrives for a busy `dit_gpu` currently denoising `R_i`, `R_{i+1}` runs its TE RPC
//!   ahead of time on `te_gpu` and stashes the raw hidden states in [`PreEncodeCache`]. When
//!   `R_{i+1}` acquires `dit_gpu` and enters `resolve_*_hidden_states_cached`,
//!   [`PreEncodeCache::take_or_await`] delivers an instant 0 ms hit (consuming and removing the
//!   transient buffer immediately so RAM never leaks).
//! - Single-flight deduplication ensures that if `R_{i+1}` enters its TE phase while its
//!   pre-encode is still finishing on `te_gpu`, the consumer awaits the in-flight result instead
//!   of encoding twice — and producer errors, cancellations, or panics wake waiters cleanly.
//! - Single-GPU hosts and busy-peer hosts bypass [`PreEncodeCache`] with a single atomic load
//!   (strict zero-regression fallback).

use std::collections::HashMap;
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use tensorfs::sha256::{Sha256, hex as sha256_hex};

use crate::llm_client::{
    CancelFlag, CozyLlamaClient, ExtractedHiddenStates, LlmClientConfig, LlmHiddenStateQuery,
    LlmRefMedia, LlmRgbImage, LlmVideoClip, ModelNeedRelay, SharedLlmClientCache,
    estimate_config_llm_weight_bytes, required_llm_vram_bytes,
};
use crate::te_placement::{TeModelKey, TePlacementRequest, TePlacementRouter, TeRpcGrant};

/// Environment variable controlling opportunistic pipelined `PreEncodeText` overlap.
///
/// - Unset / `"auto"` / `"1"` / `"true"` / `"on"` / `"yes"` (default): enabled on multi-GPU
///   hosts whenever `TePlacementRouter` is in `Opportunistic` mode.
/// - `"0"` / `"false"` / `"off"` / `"no"` / `"disabled"`: disabled cleanly.
pub const ENV_COZY_PRE_ENCODE: &str = "COZY_PRE_ENCODE";

/// Default maximum number of ready hidden-state entries kept in [`PreEncodeCache`].
pub const DEFAULT_MAX_ENTRIES: usize = 16;

/// Default maximum cumulative raw tensor bytes kept in [`PreEncodeCache`] (`256 MiB`).
/// Cr-364: entries are freed on consumer `take`, request cancel, or LRU byte/count eviction —
/// never evicted by an arbitrary 120 s wall-clock TTL while a long video renders.
pub const DEFAULT_MAX_TOTAL_BYTES: usize = 256 * 1024 * 1024;

/// Feature toggle parsed from [`ENV_COZY_PRE_ENCODE`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PreEncodeMode {
    /// Default: opportunistically overlap `R_{i+1}` text encoding on an idle peer / dedicated TE
    /// GPU while `R_i` denoises on `dit_gpu`.
    #[default]
    Enabled,
    /// Explicit opt-out (`COZY_PRE_ENCODE=0` / `off` / `false` / `disabled`).
    Disabled,
}

impl PreEncodeMode {
    /// Parse an optional raw environment string into a [`PreEncodeMode`].
    pub fn parse(raw: Option<&str>) -> Option<Self> {
        let Some(s) = raw else {
            return Some(Self::Enabled);
        };
        let norm = s.trim().to_ascii_lowercase();
        match norm.as_str() {
            "" | "auto" | "1" | "true" | "on" | "yes" | "enabled" => Some(Self::Enabled),
            "0" | "false" | "off" | "no" | "disabled" => Some(Self::Disabled),
            _ => None,
        }
    }

    /// Resolve a [`PreEncodeMode`] from an optional raw env value, warning and defaulting to
    /// [`Self::Enabled`] if unrecognized.
    pub fn from_env_str(raw: Option<&str>) -> Self {
        match Self::parse(raw) {
            Some(mode) => mode,
            None => {
                tracing::warn!(
                    env = ENV_COZY_PRE_ENCODE,
                    value = raw.unwrap_or(""),
                    "unrecognized COZY_PRE_ENCODE value; defaulting to enabled (valid: 1 | 0 | on | off)"
                );
                Self::Enabled
            }
        }
    }

    /// Read [`ENV_COZY_PRE_ENCODE`] from the process environment.
    pub fn from_env() -> Self {
        let raw = std::env::var(ENV_COZY_PRE_ENCODE).ok();
        Self::from_env_str(raw.as_deref())
    }

    /// Returns `true` when pipelined pre-encoding is enabled.
    pub const fn is_enabled(self) -> bool {
        matches!(self, Self::Enabled)
    }
}

/// Capacity and TTL configuration for [`PreEncodeCache`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PreEncodeCacheConfig {
    /// Maximum number of ready entries retained simultaneously.
    pub max_entries: usize,
    /// Maximum cumulative payload bytes retained across all ready entries.
    pub max_total_bytes: usize,
    /// Maximum age of an unconsumed ready entry before TTL eviction.
    pub ttl: Option<Duration>,
}

impl Default for PreEncodeCacheConfig {
    fn default() -> Self {
        Self {
            max_entries: DEFAULT_MAX_ENTRIES,
            max_total_bytes: DEFAULT_MAX_TOTAL_BYTES,
            ttl: None,
        }
    }
}

/// Canonical 256-bit SHA-256 digest keying a pre-encoded hidden-state tensor in [`PreEncodeCache`].
///
/// Deterministically commits to the exact TE model identity (`model_snapshot`, `model_store`,
/// `model_component`, `weights_fingerprint`, `lora_snapshot`, `lora_store`, `lora_component`,
/// `construction`, `endpoint`) AND every wire parameter of [`LlmHiddenStateQuery`] (prompt,
/// layers, packing, flags, mode, reference images/videos/audio bytes, inline images, `max_length`,
/// `drop_idx`, `dtype`, etc.), while strictly excluding placement/transport fields (`devices`,
/// `shared_daemon_*`, `cancel_flag`, `expected_hidden_dim`) so pre-encode on `te_gpu` and
/// consumption on `dit_gpu` always produce bit-identical keys.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PreEncodeKey([u8; 32]);

impl PreEncodeKey {
    /// Compute the canonical [`PreEncodeKey`] for an `(LlmClientConfig, LlmHiddenStateQuery)` pair.
    pub fn from_llm_query(config: &LlmClientConfig, query: &LlmHiddenStateQuery) -> Self {
        let mut h = Sha256::new();
        h.update(b"cozy-pre-encode-v1\0llm-query\0");

        // Model / checkpoint identity (strictly excluding `devices`, `cancel_flag`, `spool_root`,
        // `model_need_relay`, and shared-daemon residency knobs so `te_gpu` == `dit_gpu`).
        hash_opt_str(
            &mut h,
            config
                .model_snapshot
                .as_ref()
                .map(|p| p.to_string_lossy())
                .as_deref(),
        );
        hash_opt_str(
            &mut h,
            config
                .model_store
                .as_ref()
                .map(|p| p.to_string_lossy())
                .as_deref(),
        );
        hash_opt_str(&mut h, config.model_component.as_deref());
        hash_opt_str(&mut h, config.weights_fingerprint.as_deref());
        hash_opt_str(
            &mut h,
            config
                .lora_snapshot
                .as_ref()
                .map(|p| p.to_string_lossy())
                .as_deref(),
        );
        hash_opt_str(
            &mut h,
            config
                .lora_store
                .as_ref()
                .map(|p| p.to_string_lossy())
                .as_deref(),
        );
        hash_opt_str(&mut h, config.lora_component.as_deref());
        hash_str(&mut h, &config.construction);
        hash_opt_str(
            &mut h,
            config
                .endpoint
                .as_ref()
                .map(|p| p.to_string_lossy())
                .as_deref(),
        );

        // Full wire-affecting query fields (strictly excluding client-side `expected_hidden_dim`).
        hash_str(&mut h, &query.prompt);
        hash_u64(&mut h, query.layers.len() as u64);
        for &layer in &query.layers {
            hash_u64(&mut h, layer as u64);
        }
        hash_opt_u64(&mut h, query.gemma4_all_layers.map(|v| v as u64));
        hash_opt_str(&mut h, query.packing.as_deref());
        hash_bool(&mut h, query.hf_hidden_state_index);
        hash_bool(&mut h, query.include_final_norm);
        hash_bool(&mut h, query.pre_final_norm);
        hash_bool(&mut h, query.concat_layers);
        hash_bool(&mut h, query.add_special_tokens);
        hash_bool(&mut h, query.parse_special);
        hash_opt_str(&mut h, query.qwen3vl_mode.map(|m| m.as_str()));

        hash_u64(&mut h, query.references.len() as u64);
        for r in &query.references {
            hash_ref_media(&mut h, r);
        }

        hash_opt_u64(&mut h, query.pad_multiple.map(|v| v as u64));
        hash_opt_u64(&mut h, query.max_length.map(|v| v as u64));
        hash_u64(&mut h, query.drop_idx as u64);
        hash_bool(&mut h, query.return_image_pad_mask);
        hash_opt_str(&mut h, query.dtype.as_deref());
        hash_opt_u64(&mut h, query.max_layer.map(|v| v as u64));

        hash_u64(&mut h, query.images.len() as u64);
        for img in &query.images {
            hash_rgb_image(&mut h, img);
        }

        Self(h.finish())
    }

    /// Compute a canonical [`PreEncodeKey`] directly from `(model, prompt, seed, refs)` digests
    /// (convenient for tests and non-`LlmHiddenStateQuery` callers).
    pub fn from_request_digest(
        model: &str,
        prompt: &str,
        seed: Option<u64>,
        refs: &[&[u8]],
    ) -> Self {
        let mut h = Sha256::new();
        h.update(b"cozy-pre-encode-v1\0request-digest\0");
        hash_str(&mut h, model);
        hash_str(&mut h, prompt);
        hash_opt_u64(&mut h, seed);
        hash_u64(&mut h, refs.len() as u64);
        for r in refs {
            hash_bytes(&mut h, r);
        }
        Self(h.finish())
    }

    /// Derive a domain-separated child key scoped to an explicit identifier (e.g. a seed or
    /// request ID when distinct callers intentionally avoid sharing).
    pub fn with_scope(self, scope: &str) -> Self {
        let mut h = Sha256::new();
        h.update(b"cozy-pre-encode-v1\0scoped\0");
        h.update(&self.0);
        hash_str(&mut h, scope);
        Self(h.finish())
    }

    /// Raw 32-byte SHA-256 digest.
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    /// Full 64-character lowercase hexadecimal representation.
    pub fn to_hex(&self) -> String {
        sha256_hex(&self.0)
    }
}

impl fmt::Debug for PreEncodeKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "PreEncodeKey({})", &self.to_hex()[..16])
    }
}

impl fmt::Display for PreEncodeKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_hex()[..16])
    }
}

fn hash_u64(h: &mut Sha256, v: u64) {
    h.update(&v.to_le_bytes());
}

fn hash_bool(h: &mut Sha256, v: bool) {
    h.update(&[u8::from(v)]);
}

fn hash_bytes(h: &mut Sha256, bytes: &[u8]) {
    hash_u64(h, bytes.len() as u64);
    h.update(bytes);
}

fn hash_str(h: &mut Sha256, s: &str) {
    hash_bytes(h, s.as_bytes());
}

fn hash_opt_str(h: &mut Sha256, opt: Option<&str>) {
    match opt {
        Some(s) => {
            h.update(&[1u8]);
            hash_str(h, s);
        }
        None => h.update(&[0u8]),
    }
}

fn hash_opt_u64(h: &mut Sha256, opt: Option<u64>) {
    match opt {
        Some(v) => {
            h.update(&[1u8]);
            hash_u64(h, v);
        }
        None => h.update(&[0u8]),
    }
}

fn hash_f64(h: &mut Sha256, v: f64) {
    let bits = if v == 0.0 {
        0.0f64.to_bits()
    } else {
        v.to_bits()
    };
    hash_u64(h, bits);
}

fn hash_rgb_image(h: &mut Sha256, img: &LlmRgbImage) {
    hash_u64(h, u64::from(img.width));
    hash_u64(h, u64::from(img.height));
    hash_opt_str(h, img.id.as_deref());
    hash_bytes(h, &img.rgb);
}

fn hash_video_clip(h: &mut Sha256, vid: &LlmVideoClip) {
    hash_u64(h, vid.frames.len() as u64);
    for frame in &vid.frames {
        hash_rgb_image(h, frame);
    }
    hash_bool(h, vid.has_audio);
    match vid.source_fps {
        Some(fps) => {
            h.update(&[1u8]);
            hash_f64(h, fps);
        }
        None => h.update(&[0u8]),
    }
    hash_f64(h, vid.sample_fps);
    hash_u64(h, vid.temporal_patch as u64);
    match vid.timestamps_sec.as_ref() {
        Some(ts) => {
            h.update(&[1u8]);
            hash_u64(h, ts.len() as u64);
            for &t in ts {
                hash_f64(h, t);
            }
        }
        None => h.update(&[0u8]),
    }
}

fn hash_ref_media(h: &mut Sha256, media: &LlmRefMedia) {
    match media {
        LlmRefMedia::Audio => h.update(&[0u8]),
        LlmRefMedia::Image(img) => {
            h.update(&[1u8]);
            hash_rgb_image(h, img);
        }
        LlmRefMedia::Video(vid) => {
            h.update(&[2u8]);
            hash_video_clip(h, vid);
        }
    }
}

/// Approximate heap footprint (bytes) of an [`ExtractedHiddenStates`] payload.
pub fn estimated_hidden_states_bytes(hs: &ExtractedHiddenStates) -> usize {
    hs.hidden_states_bf16
        .len()
        .saturating_add(hs.token_tags.len())
        .saturating_add(hs.attention_mask.as_ref().map_or(0, Vec::len))
        .saturating_add(hs.image_pad_mask.as_ref().map_or(0, Vec::len))
        .saturating_add(hs.captured_layers.iter().map(String::len).sum::<usize>())
}

/// Cumulative and point-in-time observability metrics for [`PreEncodeCache`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PreEncodeStats {
    pub puts: u64,
    pub hits: u64,
    pub misses: u64,
    pub in_flight_awaits: u64,
    pub dedup_skips: u64,
    pub lru_evictions: u64,
    pub ttl_evictions: u64,
    pub oversized_skips: u64,
    pub cancellations: u64,
    pub current_entries: usize,
    pub current_bytes: usize,
    pub current_in_flight: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InFlightOutcome {
    Pending,
    Ready,
    Failed,
    Cancelled,
}

struct InFlightSlot {
    flight_id: u64,
    request_id: Option<String>,
    te_gpu: Option<i32>,
    cancel_flag: Arc<AtomicBool>,
    cancelled: bool,
    done: Arc<(Mutex<InFlightOutcome>, Condvar)>,
}

struct CachedEntry {
    value: ExtractedHiddenStates,
    bytes: usize,
    request_id: Option<String>,
    inserted_at: Instant,
    last_used_seq: u64,
}

struct CacheState {
    entries: HashMap<PreEncodeKey, CachedEntry>,
    in_flight: HashMap<PreEncodeKey, InFlightSlot>,
    total_bytes: usize,
    next_seq: u64,
    next_flight_id: u64,
    stats: PreEncodeStats,
}

impl CacheState {
    fn new() -> Self {
        Self {
            entries: HashMap::new(),
            in_flight: HashMap::new(),
            total_bytes: 0,
            next_seq: 1,
            next_flight_id: 1,
            stats: PreEncodeStats::default(),
        }
    }

    fn evict_expired(&mut self, ttl: Option<Duration>, now: Instant) -> usize {
        let Some(ttl) = ttl else {
            return 0;
        };
        if self.entries.is_empty() {
            return 0;
        }
        let expired_keys: Vec<PreEncodeKey> = self
            .entries
            .iter()
            .filter_map(|(&k, entry)| {
                (now.saturating_duration_since(entry.inserted_at) >= ttl).then_some(k)
            })
            .collect();
        let mut evicted = 0usize;
        for k in expired_keys {
            if let Some(entry) = self.entries.remove(&k) {
                self.total_bytes = self.total_bytes.saturating_sub(entry.bytes);
                self.stats.ttl_evictions = self.stats.ttl_evictions.saturating_add(1);
                evicted += 1;
            }
        }
        evicted
    }

    fn insert_entry(
        &mut self,
        cfg: &PreEncodeCacheConfig,
        key: PreEncodeKey,
        value: ExtractedHiddenStates,
        request_id: Option<String>,
        now: Instant,
    ) -> bool {
        self.evict_expired(cfg.ttl, now);
        let bytes = estimated_hidden_states_bytes(&value);
        if cfg.max_entries == 0 || bytes > cfg.max_total_bytes {
            self.stats.oversized_skips = self.stats.oversized_skips.saturating_add(1);
            return false;
        }
        if let Some(prev) = self.entries.remove(&key) {
            self.total_bytes = self.total_bytes.saturating_sub(prev.bytes);
        }
        while self.entries.len() >= cfg.max_entries
            || self.total_bytes.saturating_add(bytes) > cfg.max_total_bytes
        {
            let Some((&lru_key, _)) = self.entries.iter().min_by_key(|(_, e)| e.last_used_seq)
            else {
                break;
            };
            if let Some(evicted) = self.entries.remove(&lru_key) {
                self.total_bytes = self.total_bytes.saturating_sub(evicted.bytes);
                self.stats.lru_evictions = self.stats.lru_evictions.saturating_add(1);
            }
        }
        let seq = self.next_seq;
        self.next_seq = self.next_seq.saturating_add(1);
        self.entries.insert(
            key,
            CachedEntry {
                value,
                bytes,
                request_id,
                inserted_at: now,
                last_used_seq: seq,
            },
        );
        self.total_bytes = self.total_bytes.saturating_add(bytes);
        self.stats.puts = self.stats.puts.saturating_add(1);
        true
    }
}

/// Result of attempting to register as the single-flight producer for a [`PreEncodeKey`].
pub enum PreEncodeStart {
    /// Caller owns the single-flight slot and should run the TE RPC, finishing via
    /// [`PreEncodeFlightGuard::finish_ok`] or [`PreEncodeFlightGuard::finish_err`].
    Leader(PreEncodeFlightGuard),
    /// An entry for `key` is already cached or another producer is already encoding `key`.
    AlreadyPresentOrInFlight,
}

/// Result of [`PreEncodeCache::take_or_await`].
#[derive(Debug)]
pub enum PreEncodeTakeOutcome {
    /// Cache hit (instant or after awaiting an in-flight pre-encode). The entry has been removed
    /// immediately from the cache so transient hidden states never leak RAM.
    Hit(ExtractedHiddenStates),
    /// Cache miss (or the in-flight pre-encode failed, was cancelled, or exceeded the byte cap).
    /// Caller should fall back to normal TE encoding.
    Miss,
    /// Caller's `cancel_flag` flipped while awaiting an in-flight pre-encode.
    Cancelled,
}

/// Panic-safe RAII single-flight producer guard returned by [`PreEncodeCache::begin_in_flight`].
///
/// If dropped without calling [`Self::finish_ok`], [`Self::finish_err`], or
/// [`Self::finish_cancelled`] (e.g. on panic/unwind), automatically removes the in-flight slot
/// and wakes every awaiting consumer cleanly so consumers can never hang.
pub struct PreEncodeFlightGuard {
    cache: Arc<PreEncodeCache>,
    key: PreEncodeKey,
    flight_id: u64,
    request_id: Option<String>,
    cancel_flag: Arc<AtomicBool>,
    done: Arc<(Mutex<InFlightOutcome>, Condvar)>,
    completed: bool,
}

impl PreEncodeFlightGuard {
    /// Key owned by this in-flight slot.
    pub const fn key(&self) -> PreEncodeKey {
        self.key
    }

    /// Cooperative cancellation flag owned by this pre-encode flight.
    ///
    /// Flipped by [`PreEncodeCache::cancel_request`], [`PreEncodeCache::cancel_in_flight_on_gpu`],
    /// and [`PreEncodeCache::cancel_all`], without mutating the parent invoke's user cancel flag.
    pub fn cancel_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.cancel_flag)
    }

    /// Returns `true` if this pre-encode flight has been cancelled.
    pub fn is_cancelled(&self) -> bool {
        self.cancel_flag.load(Ordering::Acquire)
    }

    /// Complete the in-flight pre-encode with `value`, publishing it into [`PreEncodeCache`]
    /// unless this flight was cancelled or `value` exceeds the configured byte cap, and wake all
    /// awaiting consumers.
    ///
    /// Returns `true` if `value` was stored in the cache.
    pub fn finish_ok(mut self, value: ExtractedHiddenStates) -> bool {
        let mut stored = false;
        let outcome = {
            let mut st = self.cache.state.lock().unwrap_or_else(|e| e.into_inner());
            let slot_cancelled = self.remove_matching_in_flight(&mut st);
            let cancelled = slot_cancelled || self.cancel_flag.load(Ordering::Acquire);
            let out = if cancelled {
                st.stats.cancellations = st.stats.cancellations.saturating_add(1);
                InFlightOutcome::Cancelled
            } else {
                let inserted = st.insert_entry(
                    &self.cache.config,
                    self.key,
                    value,
                    self.request_id.take(),
                    Instant::now(),
                );
                stored = inserted;
                if inserted {
                    InFlightOutcome::Ready
                } else {
                    InFlightOutcome::Failed
                }
            };
            self.cache.sync_active_count(&st);
            out
        };
        self.completed = true;
        self.notify_outcome(outcome);
        stored
    }

    /// Complete the in-flight pre-encode with an error, removing the slot without caching and
    /// waking all awaiting consumers cleanly so they fall back to normal TE encoding.
    pub fn finish_err(mut self, reason: impl Into<String>) {
        let reason = reason.into();
        tracing::debug!(
            key = %self.key,
            reason = %reason,
            "PreEncodeCache: in-flight pre-encode failed; waking waiters for fallback"
        );
        let outcome = {
            let mut st = self.cache.state.lock().unwrap_or_else(|e| e.into_inner());
            let slot_cancelled = self.remove_matching_in_flight(&mut st);
            self.cache.sync_active_count(&st);
            if slot_cancelled || self.cancel_flag.load(Ordering::Acquire) {
                InFlightOutcome::Cancelled
            } else {
                InFlightOutcome::Failed
            }
        };
        self.completed = true;
        self.notify_outcome(outcome);
    }

    /// Complete the in-flight pre-encode as cancelled, removing the slot without caching and
    /// waking all awaiting consumers cleanly.
    pub fn finish_cancelled(mut self) {
        {
            let mut st = self.cache.state.lock().unwrap_or_else(|e| e.into_inner());
            let _ = self.remove_matching_in_flight(&mut st);
            st.stats.cancellations = st.stats.cancellations.saturating_add(1);
            self.cache.sync_active_count(&st);
        }
        self.completed = true;
        self.notify_outcome(InFlightOutcome::Cancelled);
    }

    fn remove_matching_in_flight(&self, st: &mut CacheState) -> bool {
        if st
            .in_flight
            .get(&self.key)
            .is_some_and(|slot| slot.flight_id == self.flight_id)
        {
            st.in_flight
                .remove(&self.key)
                .is_some_and(|slot| slot.cancelled)
        } else {
            false
        }
    }

    fn notify_outcome(&self, outcome: InFlightOutcome) {
        let (lock, cv) = &*self.done;
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        *guard = outcome;
        drop(guard);
        cv.notify_all();
    }
}

impl Drop for PreEncodeFlightGuard {
    fn drop(&mut self) {
        if self.completed {
            return;
        }
        let outcome = {
            let mut st = self.cache.state.lock().unwrap_or_else(|e| e.into_inner());
            let slot_cancelled = self.remove_matching_in_flight(&mut st);
            self.cache.sync_active_count(&st);
            if slot_cancelled || self.cancel_flag.load(Ordering::Acquire) {
                InFlightOutcome::Cancelled
            } else {
                InFlightOutcome::Failed
            }
        };
        self.completed = true;
        self.notify_outcome(outcome);
    }
}

/// Bounded, TTL-evicted, panic-safe, single-flight in-memory cache of raw pre-encoded hidden
/// states (`ExtractedHiddenStates`), owned once per [`crate::node_daemon::NodeDaemonState`].
pub struct PreEncodeCache {
    config: PreEncodeCacheConfig,
    /// Lock-free count of `entries.len() + in_flight.len()` so single-GPU and non-pipelined
    /// requests bypass key hashing with a single `Acquire` load.
    active_count: AtomicUsize,
    state: Mutex<CacheState>,
}

impl PreEncodeCache {
    /// Create a [`PreEncodeCache`] with default limits (`16` entries, `256 MiB`, `120 s` TTL).
    pub fn new() -> Arc<Self> {
        Self::with_config(PreEncodeCacheConfig::default())
    }

    /// Create a [`PreEncodeCache`] with explicit capacity and TTL limits.
    pub fn with_config(config: PreEncodeCacheConfig) -> Arc<Self> {
        Arc::new(Self {
            config,
            active_count: AtomicUsize::new(0),
            state: Mutex::new(CacheState::new()),
        })
    }

    /// Active capacity and TTL configuration.
    pub const fn config(&self) -> PreEncodeCacheConfig {
        self.config
    }

    /// Lock-free fast-path check returning `true` when zero entries are cached AND zero
    /// pre-encodes are currently in flight.
    pub fn is_empty(&self) -> bool {
        self.active_count.load(Ordering::Acquire) == 0
    }

    fn sync_active_count(&self, st: &CacheState) {
        self.active_count.store(
            st.entries.len().saturating_add(st.in_flight.len()),
            Ordering::Release,
        );
    }

    /// Snapshot cumulative and point-in-time metrics.
    pub fn stats(&self) -> PreEncodeStats {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.evict_expired(self.config.ttl, Instant::now());
        self.sync_active_count(&st);
        let mut out = st.stats.clone();
        out.current_entries = st.entries.len();
        out.current_bytes = st.total_bytes;
        out.current_in_flight = st.in_flight.len();
        out
    }

    /// Insert a ready [`ExtractedHiddenStates`] tensor directly into the bounded LRU cache.
    ///
    /// Returns `false` if the entry exceeds `max_total_bytes` or `max_entries == 0`.
    pub fn put(
        &self,
        key: PreEncodeKey,
        value: ExtractedHiddenStates,
        request_id: Option<String>,
    ) -> bool {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let inserted = st.insert_entry(&self.config, key, value, request_id, Instant::now());
        self.sync_active_count(&st);
        inserted
    }

    /// Non-blocking consume: removes and returns a ready entry immediately if present and
    /// unexpired (never leaves transient hidden states behind in RAM).
    pub fn try_take(&self, key: PreEncodeKey) -> Option<ExtractedHiddenStates> {
        if self.is_empty() {
            return None;
        }
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.evict_expired(self.config.ttl, Instant::now());
        let taken = st.entries.remove(&key).map(|entry| {
            st.total_bytes = st.total_bytes.saturating_sub(entry.bytes);
            st.stats.hits = st.stats.hits.saturating_add(1);
            entry.value
        });
        if taken.is_none() {
            st.stats.misses = st.stats.misses.saturating_add(1);
        }
        self.sync_active_count(&st);
        taken
    }

    /// Register a single-flight in-flight pre-encode slot for `key`.
    ///
    /// Returns [`PreEncodeStart::AlreadyPresentOrInFlight`] if `key` is already cached (and
    /// unexpired) or another producer is already encoding `key`, preventing duplicate TE work.
    pub fn begin_in_flight(
        self: &Arc<Self>,
        key: PreEncodeKey,
        request_id: Option<String>,
        te_gpu: Option<i32>,
        cancel_flag: Option<Arc<AtomicBool>>,
    ) -> PreEncodeStart {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.evict_expired(self.config.ttl, Instant::now());
        if st.entries.contains_key(&key) || st.in_flight.contains_key(&key) {
            st.stats.dedup_skips = st.stats.dedup_skips.saturating_add(1);
            self.sync_active_count(&st);
            return PreEncodeStart::AlreadyPresentOrInFlight;
        }
        let flight_id = st.next_flight_id;
        st.next_flight_id = st.next_flight_id.saturating_add(1);
        let cancel_flag = cancel_flag.unwrap_or_else(|| Arc::new(AtomicBool::new(false)));
        let done = Arc::new((Mutex::new(InFlightOutcome::Pending), Condvar::new()));
        st.in_flight.insert(
            key,
            InFlightSlot {
                flight_id,
                request_id: request_id.clone(),
                te_gpu,
                cancel_flag: Arc::clone(&cancel_flag),
                cancelled: false,
                done: Arc::clone(&done),
            },
        );
        self.sync_active_count(&st);
        drop(st);
        PreEncodeStart::Leader(PreEncodeFlightGuard {
            cache: Arc::clone(self),
            key,
            flight_id,
            request_id,
            cancel_flag,
            done,
            completed: false,
        })
    }

    /// Consume a ready pre-encoded tensor for `key`, OR cleanly await an in-flight pre-encode for
    /// `key` (single-flight deduplication) without encoding twice.
    ///
    /// - Instant hit removes the transient buffer immediately (zero RAM leak).
    /// - If the in-flight producer fails, cancels, panics, or exceeds the byte cap, returns
    ///   [`PreEncodeTakeOutcome::Miss`] immediately so the caller falls back to normal TE RPC.
    /// - Honors `cancel_flag` while awaiting an in-flight producer (`< 10 ms` wakeup).
    pub fn take_or_await(
        &self,
        key: PreEncodeKey,
        cancel_flag: Option<&AtomicBool>,
    ) -> PreEncodeTakeOutcome {
        let mut awaited_flight_id: Option<u64> = None;
        loop {
            if cancel_flag.is_some_and(|f| f.load(Ordering::Acquire)) {
                return PreEncodeTakeOutcome::Cancelled;
            }
            if self.is_empty() {
                return PreEncodeTakeOutcome::Miss;
            }
            let (flight_id, done) = {
                let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                st.evict_expired(self.config.ttl, Instant::now());
                if let Some(entry) = st.entries.remove(&key) {
                    st.total_bytes = st.total_bytes.saturating_sub(entry.bytes);
                    st.stats.hits = st.stats.hits.saturating_add(1);
                    self.sync_active_count(&st);
                    return PreEncodeTakeOutcome::Hit(entry.value);
                }
                if let Some(slot) = st.in_flight.get(&key)
                    && awaited_flight_id != Some(slot.flight_id)
                {
                    let awaited = (slot.flight_id, Arc::clone(&slot.done));
                    st.stats.in_flight_awaits = st.stats.in_flight_awaits.saturating_add(1);
                    awaited
                } else {
                    st.stats.misses = st.stats.misses.saturating_add(1);
                    self.sync_active_count(&st);
                    return PreEncodeTakeOutcome::Miss;
                }
            };

            awaited_flight_id = Some(flight_id);

            let (lock, cv) = &*done;
            let mut outcome = lock.lock().unwrap_or_else(|e| e.into_inner());
            while matches!(*outcome, InFlightOutcome::Pending) {
                if cancel_flag.is_some_and(|f| f.load(Ordering::Acquire)) {
                    return PreEncodeTakeOutcome::Cancelled;
                }
                outcome = if cancel_flag.is_some() {
                    let (guard, _) = cv
                        .wait_timeout(outcome, Duration::from_millis(10))
                        .unwrap_or_else(|e| e.into_inner());
                    guard
                } else {
                    cv.wait(outcome).unwrap_or_else(|e| e.into_inner())
                };
            }
            match *outcome {
                InFlightOutcome::Ready => {
                    // Loop once to take the newly inserted entry under `self.state`.
                    continue;
                }
                InFlightOutcome::Failed | InFlightOutcome::Cancelled => {
                    return PreEncodeTakeOutcome::Miss;
                }
                InFlightOutcome::Pending => unreachable!(),
            }
        }
    }

    /// Cancel any in-flight pre-encode AND evict any cached ready entry owned by `request_id`.
    ///
    /// Returns the total number of in-flight + ready entries affected.
    pub fn cancel_request(&self, request_id: &str) -> usize {
        if request_id.is_empty() || self.is_empty() {
            return 0;
        }
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut affected = 0usize;

        let doomed_keys: Vec<PreEncodeKey> = st
            .entries
            .iter()
            .filter_map(|(&k, e)| (e.request_id.as_deref() == Some(request_id)).then_some(k))
            .collect();
        for k in doomed_keys {
            if let Some(entry) = st.entries.remove(&k) {
                st.total_bytes = st.total_bytes.saturating_sub(entry.bytes);
                affected += 1;
            }
        }

        for slot in st.in_flight.values_mut() {
            if slot.request_id.as_deref() == Some(request_id) {
                slot.cancelled = true;
                slot.cancel_flag.store(true, Ordering::Release);
                affected += 1;
            }
        }

        if affected > 0 {
            st.stats.cancellations = st.stats.cancellations.saturating_add(affected as u64);
        }
        self.sync_active_count(&st);
        affected
    }

    /// Alias for [`Self::cancel_request`] used on RAII invoke exit cleanup so early invoke errors
    /// or cancellations never leave unconsumed tensors behind in RAM.
    pub fn evict_request(&self, request_id: &str) -> usize {
        self.cancel_request(request_id)
    }

    /// Cancel any in-flight speculative pre-encode currently running on `gpu_ordinal` (called by
    /// `TePlacementRouter::reclaim_gpu` and arriving DiT / Ulysses gang lanes before acquiring
    /// `gpu_ordinal`).
    ///
    /// Leaves already-completed host-RAM entries untouched and never flips the owning invoke's
    /// user cancel flag — the owning invoke simply falls back to normal TE encoding when it
    /// enters its DiT lane.
    pub fn cancel_in_flight_on_gpu(&self, gpu_ordinal: i32) -> usize {
        if self.is_empty() {
            return 0;
        }
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut cancelled = 0usize;
        for slot in st.in_flight.values_mut() {
            if slot.te_gpu == Some(gpu_ordinal) && !slot.cancelled {
                slot.cancelled = true;
                slot.cancel_flag.store(true, Ordering::Release);
                cancelled += 1;
            }
        }
        if cancelled > 0 {
            st.stats.cancellations = st.stats.cancellations.saturating_add(cancelled as u64);
        }
        cancelled
    }

    /// Cancel every in-flight pre-encode and clear all cached ready entries (called on daemon
    /// shutdown).
    pub fn cancel_all(&self) -> usize {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut affected = st.entries.len();
        st.entries.clear();
        st.total_bytes = 0;
        for slot in st.in_flight.values_mut() {
            slot.cancelled = true;
            slot.cancel_flag.store(true, Ordering::Release);
            affected += 1;
        }
        if affected > 0 {
            st.stats.cancellations = st.stats.cancellations.saturating_add(affected as u64);
        }
        self.sync_active_count(&st);
        affected
    }

    /// Explicitly evict expired ready entries and return how many were removed.
    pub fn evict_expired(&self) -> usize {
        if self.is_empty() {
            return 0;
        }
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let evicted = st.evict_expired(self.config.ttl, Instant::now());
        self.sync_active_count(&st);
        evicted
    }

    /// Remove all cached ready entries (leaves in-flight flights running).
    pub fn clear(&self) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.entries.clear();
        st.total_bytes = 0;
        self.sync_active_count(&st);
    }
}

/// RAII cleanup guard scoped to an `on_invoke` call so any unconsumed pre-encoded tensor or
/// still-running speculative pre-encode owned by `request_id` is immediately evicted/cancelled if
/// the invoke exits early due to error, cancellation, or panic.
pub struct PreEncodeRequestGuard {
    cache: Arc<PreEncodeCache>,
    request_id: String,
}

impl PreEncodeRequestGuard {
    pub fn new(cache: Arc<PreEncodeCache>, request_id: impl Into<String>) -> Self {
        Self {
            cache,
            request_id: request_id.into(),
        }
    }
}

impl Drop for PreEncodeRequestGuard {
    fn drop(&mut self) {
        self.cache.evict_request(&self.request_id);
    }
}

/// Outcome returned by [`execute_pre_encode_with`] and [`spawn_opportunistic_pre_encode`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreEncodeAttempt {
    /// Pre-encode acquired an idle peer/dedicated TE GPU and ran (or was spawned cleanly).
    Started { te_gpu: i32, key: PreEncodeKey },
    /// `key` was already cached or being pre-encoded by another flight.
    AlreadyInFlight { key: PreEncodeKey },
    /// Pre-encode skipped (single GPU, `dit_gpu` idle, no idle peer, gang pending, or cancelled).
    Skipped,
}

/// Synchronously attempt an opportunistic pre-encode on an idle peer/dedicated TE GPU using a
/// caller-supplied `encode_fn(te_gpu, pre_encode_cancel_flag)`.
///
/// Acquires a strictly non-blocking [`TeRpcGrant`] via [`TePlacementRouter::try_acquire_for_pre_encode`],
/// registers a panic-safe single-flight slot in `cache`, executes `encode_fn`, publishes the
/// result (unless cancelled), and drops the peer GPU stage lease immediately on return.
pub fn execute_pre_encode_with<F>(
    cache: &Arc<PreEncodeCache>,
    router: &Arc<TePlacementRouter>,
    placement_req: &TePlacementRequest,
    request_id: &str,
    key: PreEncodeKey,
    request_cancel_flag: Option<&AtomicBool>,
    encode_fn: F,
) -> PreEncodeAttempt
where
    F: FnOnce(i32, Arc<AtomicBool>) -> strassen::Result<ExtractedHiddenStates>,
{
    if request_cancel_flag.is_some_and(|f| f.load(Ordering::Acquire)) {
        return PreEncodeAttempt::Skipped;
    }
    let Some(grant) = router.try_acquire_for_pre_encode(placement_req, request_id) else {
        return PreEncodeAttempt::Skipped;
    };
    let te_gpu = grant.decision().te_gpu;
    let pre_encode_cancel = Arc::new(AtomicBool::new(false));
    let flight_guard = match cache.begin_in_flight(
        key,
        Some(request_id.to_owned()),
        Some(te_gpu),
        Some(Arc::clone(&pre_encode_cancel)),
    ) {
        PreEncodeStart::Leader(g) => g,
        PreEncodeStart::AlreadyPresentOrInFlight => {
            drop(grant);
            return PreEncodeAttempt::AlreadyInFlight { key };
        }
    };
    if request_cancel_flag.is_some_and(|f| f.load(Ordering::Acquire))
        || router.is_gpu_reclaimed(te_gpu)
    {
        flight_guard.finish_cancelled();
        drop(grant);
        return PreEncodeAttempt::Skipped;
    }
    match encode_fn(te_gpu, Arc::clone(&pre_encode_cancel)) {
        Ok(hs) => {
            if request_cancel_flag.is_some_and(|f| f.load(Ordering::Acquire))
                || flight_guard.is_cancelled()
            {
                flight_guard.finish_cancelled();
            } else {
                let _ = flight_guard.finish_ok(hs);
            }
        }
        Err(strassen::Error::Cancelled) => {
            flight_guard.finish_cancelled();
        }
        Err(err) => {
            flight_guard.finish_err(err.to_string());
        }
    }
    drop(grant);
    PreEncodeAttempt::Started { te_gpu, key }
}

/// Opportunistically spawn a pipelined background `PreEncodeText` RPC on an idle peer or
/// dedicated TE GPU while `dit_gpu` is busy denoising `R_i`.
///
/// - Acquires the non-blocking [`TeRpcGrant`] AND single-flight [`PreEncodeFlightGuard`]
///   synchronously before spawning (bounding background pre-encode threads to at most 1 per idle
///   peer GPU).
/// - Never blocks `R_i`, never blocks a Ulysses gang, and never mutates `dit_gpu`.
/// - Disables `model_need_relay` on the speculative RPC so background threads never emit
///   unsolicited parent IPC frames (if a cold TE needs on-demand Hub fetch, the pre-encode misses
///   cleanly and the main lane handles fetch + encode transparently).
/// - Cancels cleanly if `request_cancel_flag` flips, `Command::Cancel` calls
///   `PreEncodeCache::cancel_request`, or `TePlacementRouter::reclaim_gpu(te_gpu)` needs `te_gpu`.
#[allow(clippy::too_many_arguments)]
pub fn spawn_opportunistic_pre_encode(
    cache: &Arc<PreEncodeCache>,
    router: &Arc<TePlacementRouter>,
    dit_gpu: i32,
    dit_required_vram_bytes: u64,
    dit_warm_vram_bytes: u64,
    request_id: &str,
    llm_cfg: &LlmClientConfig,
    query: LlmHiddenStateQuery,
    request_cancel_flag: Arc<AtomicBool>,
) -> PreEncodeAttempt {
    if request_cancel_flag.load(Ordering::Acquire) {
        return PreEncodeAttempt::Skipped;
    }
    let eff = llm_cfg.with_env_defaults();
    if eff.precomputed_safetensors.is_some() || (eff.endpoint.is_none() && !eff.auto_spawn) {
        return PreEncodeAttempt::Skipped;
    }
    let te_vram = estimate_config_llm_weight_bytes(&eff)
        .map_or(0, |stored| required_llm_vram_bytes(stored, 0));
    let placement_req = TePlacementRequest {
        dit_gpu,
        active_dit_gpus: vec![dit_gpu],
        dit_required_vram_bytes,
        dit_warm_vram_bytes,
        te_estimated_vram_bytes: te_vram,
        te_model: TeModelKey::from_config(&eff),
        explicit_endpoint: eff.endpoint.is_some(),
    };
    let Some(grant) = router.try_acquire_for_pre_encode(&placement_req, request_id) else {
        return PreEncodeAttempt::Skipped;
    };
    let te_gpu = grant.decision().te_gpu;
    let Some(peer_cache) = router.llm_client_for_gpu(te_gpu) else {
        drop(grant);
        return PreEncodeAttempt::Skipped;
    };

    let key = PreEncodeKey::from_llm_query(&eff, &query);
    let pre_encode_cancel = Arc::new(AtomicBool::new(false));
    let flight_guard = match cache.begin_in_flight(
        key,
        Some(request_id.to_owned()),
        Some(te_gpu),
        Some(Arc::clone(&pre_encode_cancel)),
    ) {
        PreEncodeStart::Leader(g) => g,
        PreEncodeStart::AlreadyPresentOrInFlight => {
            drop(grant);
            return PreEncodeAttempt::AlreadyInFlight { key };
        }
    };
    if request_cancel_flag.load(Ordering::Acquire) || router.is_gpu_reclaimed(te_gpu) {
        flight_guard.finish_cancelled();
        drop(grant);
        return PreEncodeAttempt::Skipped;
    }

    let peer_total_vram = router.total_vram_bytes(te_gpu);
    if peer_total_vram > 0 {
        peer_cache.set_gpu_vram_context(te_gpu, peer_total_vram);
    }
    let residency_policy = router.sidecar_residency_policy(te_gpu, true);
    let mut routed_cfg = eff;
    routed_cfg.devices = format!("cuda:{te_gpu}");
    routed_cfg.cancel_flag = CancelFlag(Some(Arc::clone(&pre_encode_cancel)));
    routed_cfg.model_need_relay = ModelNeedRelay(None);
    if routed_cfg.shared_daemon
        && residency_policy.is_multi_te()
        && routed_cfg.shared_daemon_max_vram_bytes.is_none()
        && routed_cfg.shared_daemon_max_loaded.is_none()
    {
        routed_cfg.shared_daemon_max_loaded = Some(residency_policy.max_loaded);
        routed_cfg.shared_daemon_max_vram_bytes = residency_policy.max_vram_bytes;
    }

    let req_id_owned = request_id.to_owned();
    let decision_reason = grant.decision().reason;
    let spawn_res = std::thread::Builder::new()
        .name(format!("cozy-pre-encode-gpu{te_gpu}"))
        .spawn(move || {
            // Strict LIFO drop order on every exit path (normal return, Err, or panic/unwind):
            // 1. `flight_guard` drops FIRST (wakes any awaiting consumer immediately).
            // 2. `_record_guard` drops SECOND (records warm TE on `te_gpu` for reclaim tracking).
            // 3. `grant` drops LAST (releases `StageLease(te_gpu)` and notifies `reclaim_gpu`).
            let grant = grant;
            struct RecordPeerTeOnExit<'a> {
                grant: &'a TeRpcGrant,
                peer_cache: &'a SharedLlmClientCache,
            }
            impl Drop for RecordPeerTeOnExit<'_> {
                fn drop(&mut self) {
                    if self.peer_cache.has_loaded_client()
                        || self.peer_cache.live_vram_bytes() > 0
                        || self.peer_cache.shared_daemon_target().is_some()
                    {
                        self.grant.record_post_rpc_state(
                            self.peer_cache.live_vram_bytes(),
                            self.peer_cache.last_memory_snapshot(),
                        );
                    }
                }
            }
            let _record_guard = RecordPeerTeOnExit {
                grant: &grant,
                peer_cache: &peer_cache,
            };
            let flight_guard = flight_guard;

            let t0 = Instant::now();
            tracing::info!(
                request_id = %req_id_owned,
                dit_gpu,
                te_gpu,
                reason = ?decision_reason,
                key = %key,
                construction = %routed_cfg.construction,
                "PreEncodeText: starting pipelined background TE RPC on idle peer GPU while dit_gpu denoises"
            );
            let res = peer_cache.with_checked_out_for(&routed_cfg, |slot| {
                CozyLlamaClient::extract_reusing(slot, &routed_cfg, &query)
            });
            match res {
                Ok(hs) => {
                    if request_cancel_flag.load(Ordering::Acquire) || flight_guard.is_cancelled() {
                        tracing::debug!(
                            request_id = %req_id_owned,
                            te_gpu,
                            key = %key,
                            "PreEncodeText: discarding completed hidden states because pre-encode was cancelled"
                        );
                        flight_guard.finish_cancelled();
                    } else {
                        let bytes = hs.hidden_states_bf16.len();
                        let seq_len = hs.seq_len;
                        let hidden_dim = hs.hidden_dim;
                        let stored = flight_guard.finish_ok(hs);
                        tracing::info!(
                            request_id = %req_id_owned,
                            dit_gpu,
                            te_gpu,
                            key = %key,
                            seq_len,
                            hidden_dim,
                            bytes,
                            stored,
                            elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0,
                            "PreEncodeText: completed pipelined TE RPC on peer GPU"
                        );
                    }
                }
                Err(strassen::Error::Cancelled) => {
                    tracing::debug!(
                        request_id = %req_id_owned,
                        te_gpu,
                        key = %key,
                        "PreEncodeText: peer TE RPC cancelled cleanly (request cancel or GPU reclaim)"
                    );
                    flight_guard.finish_cancelled();
                }
                Err(err) => {
                    tracing::warn!(
                        request_id = %req_id_owned,
                        dit_gpu,
                        te_gpu,
                        key = %key,
                        error = %err,
                        "PreEncodeText: speculative peer TE RPC failed; main lane will encode normally"
                    );
                    flight_guard.finish_err(err.to_string());
                }
            }
        });

    if let Err(err) = spawn_res {
        tracing::warn!(
            request_id,
            te_gpu,
            error = %err,
            "PreEncodeText: failed to spawn background thread; falling back to main lane TE"
        );
        return PreEncodeAttempt::Skipped;
    }

    PreEncodeAttempt::Started { te_gpu, key }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::node_daemon::NodeDaemonState;
    use crate::te_placement::TePlacementMode;
    use crate::vram_authority::{GpuMemoryAuthority, ModelResidencyTier, ModelVramRecord};
    use std::path::PathBuf;
    use std::sync::Barrier;
    use std::sync::atomic::AtomicU64;

    const GIB: u64 = 1024 * 1024 * 1024;

    fn sample_hs(seq_len: usize, hidden_dim: usize, fill: u8) -> ExtractedHiddenStates {
        ExtractedHiddenStates {
            hidden_states_bf16: vec![fill; seq_len * hidden_dim * 2],
            seq_len,
            hidden_dim,
            token_tags: vec![1u8; seq_len],
            attention_mask: Some(vec![1u8; seq_len]),
            image_pad_mask: None,
            captured_layers: vec!["l_out-49".into()],
        }
    }

    fn make_two_gpu_node() -> Arc<NodeDaemonState> {
        let authority = Arc::new(GpuMemoryAuthority::with_host_ram_budget_bytes(64 * GIB));
        authority.get_or_create_device(0, 32 * GIB);
        authority.get_or_create_device(1, 32 * GIB);
        let node = NodeDaemonState::with_authority(authority, &[0, 1]);
        node.te_placement_router()
            .set_mode(TePlacementMode::Opportunistic);
        node
    }

    fn seed_warm_dit(node: &NodeDaemonState, gpu: i32, name: &str, vram_gib: u64) {
        let ctx = node
            .vram_authority()
            .device(gpu)
            .expect("gpu context exists");
        ctx.upsert_model(ModelVramRecord {
            name: name.into(),
            residency: ModelResidencyTier::Gpu,
            weight_vram_bytes: vram_gib * GIB,
            verified_peak_vram_bytes: (vram_gib + 2) * GIB,
            host_ram_bytes: vram_gib * GIB,
            last_used_seq: 1,
            active_leases: 0,
        });
    }

    #[test]
    fn put_and_consume_removes_entry_immediately_without_leaking_ram() {
        let cache = PreEncodeCache::new();
        assert!(cache.is_empty());

        let key =
            PreEncodeKey::from_request_digest("flux2-dev", "a golden retriever", Some(42), &[]);
        let hs = sample_hs(512, 128, 0xAB);
        let expected_bytes = estimated_hidden_states_bytes(&hs);

        assert!(cache.put(key, hs.clone(), Some("req-1".into())));
        assert!(!cache.is_empty());
        let st = cache.stats();
        assert_eq!(st.current_entries, 1);
        assert_eq!(st.current_bytes, expected_bytes);
        assert_eq!(st.puts, 1);

        // First consume is an instant Hit and IMMEDIATELY frees the transient entry.
        match cache.take_or_await(key, None) {
            PreEncodeTakeOutcome::Hit(got) => assert_eq!(got, hs),
            other => panic!("expected Hit, got {other:?}"),
        }
        assert!(cache.is_empty());
        let st2 = cache.stats();
        assert_eq!(st2.current_entries, 0);
        assert_eq!(st2.current_bytes, 0);
        assert_eq!(st2.hits, 1);

        // Second consume is a Miss (transient buffer was removed on consume).
        assert!(matches!(
            cache.take_or_await(key, None),
            PreEncodeTakeOutcome::Miss
        ));
    }

    #[test]
    fn single_flight_dedup_awaits_in_flight_producer_and_delivers_exact_tensor() {
        let cache = PreEncodeCache::new();
        let key = PreEncodeKey::from_request_digest("qwen-image-2", "mountain lake", Some(7), &[]);
        let hs = sample_hs(64, 256, 0x5E);

        let guard = match cache.begin_in_flight(key, Some("req-sf".into()), Some(1), None) {
            PreEncodeStart::Leader(g) => g,
            PreEncodeStart::AlreadyPresentOrInFlight => panic!("expected Leader"),
        };
        // Second producer for the exact same key deduplicates cleanly.
        assert!(matches!(
            cache.begin_in_flight(key, Some("req-sf-2".into()), Some(1), None),
            PreEncodeStart::AlreadyPresentOrInFlight
        ));
        assert_eq!(cache.stats().dedup_skips, 1);

        let started = Arc::new(Barrier::new(2));
        let consumer_cache = Arc::clone(&cache);
        let consumer_started = Arc::clone(&started);
        let expected = hs.clone();
        let consumer = std::thread::spawn(move || {
            consumer_started.wait();
            match consumer_cache.take_or_await(key, None) {
                PreEncodeTakeOutcome::Hit(got) => {
                    assert_eq!(got, expected);
                    true
                }
                other => panic!("expected awaited Hit, got {other:?}"),
            }
        });

        started.wait();
        std::thread::sleep(Duration::from_millis(25));
        assert!(guard.finish_ok(hs));

        assert!(consumer.join().unwrap());
        assert!(cache.is_empty());
        let st = cache.stats();
        assert_eq!(st.hits, 1);
        assert_eq!(st.in_flight_awaits, 1);
        assert_eq!(st.current_entries, 0);
        assert_eq!(st.current_in_flight, 0);
    }

    #[test]
    fn single_flight_producer_error_and_panic_wake_consumer_cleanly_without_hanging() {
        let cache = PreEncodeCache::new();

        // Case 1: explicit producer error wakes awaiting consumer cleanly with Miss.
        let key_err = PreEncodeKey::from_request_digest("minimax-h3", "error prompt", None, &[]);
        let guard_err = match cache.begin_in_flight(key_err, Some("req-err".into()), Some(1), None)
        {
            PreEncodeStart::Leader(g) => g,
            PreEncodeStart::AlreadyPresentOrInFlight => panic!("expected Leader"),
        };
        let barrier = Arc::new(Barrier::new(2));
        let c_cache = Arc::clone(&cache);
        let c_bar = Arc::clone(&barrier);
        let consumer1 = std::thread::spawn(move || {
            c_bar.wait();
            c_cache.take_or_await(key_err, None)
        });
        barrier.wait();
        std::thread::sleep(Duration::from_millis(20));
        guard_err.finish_err("simulated cozy-llama timeout");
        assert!(matches!(
            consumer1.join().unwrap(),
            PreEncodeTakeOutcome::Miss
        ));
        assert!(cache.is_empty());

        // Case 2: producer thread PANICS while holding `PreEncodeFlightGuard` -> Drop cleans up
        // slot and wakes consumer cleanly with Miss (zero deadlock / hang!).
        let key_panic =
            PreEncodeKey::from_request_digest("ideogram-4-6", "panic prompt", None, &[]);
        let guard_panic =
            match cache.begin_in_flight(key_panic, Some("req-panic".into()), Some(1), None) {
                PreEncodeStart::Leader(g) => g,
                PreEncodeStart::AlreadyPresentOrInFlight => panic!("expected Leader"),
            };
        let barrier2 = Arc::new(Barrier::new(2));
        let c_cache2 = Arc::clone(&cache);
        let c_bar2 = Arc::clone(&barrier2);
        let consumer2 = std::thread::spawn(move || {
            c_bar2.wait();
            c_cache2.take_or_await(key_panic, None)
        });
        let producer = std::thread::spawn(move || {
            let _guard = guard_panic;
            barrier2.wait();
            std::thread::sleep(Duration::from_millis(20));
            panic!("simulated producer panic");
        });
        assert!(producer.join().is_err());
        assert!(matches!(
            consumer2.join().unwrap(),
            PreEncodeTakeOutcome::Miss
        ));
        assert!(cache.is_empty());
        assert_eq!(cache.stats().current_in_flight, 0);
    }

    #[test]
    fn bounded_byte_cap_entry_cap_and_ttl_eviction() {
        // 1. Entry cap & byte cap LRU eviction.
        let one_hs = sample_hs(16, 32, 1); // 16*32*2 = 1024 BF16 bytes + small metadata (~1064 B)
        let one_bytes = estimated_hidden_states_bytes(&one_hs);
        let cache = PreEncodeCache::with_config(PreEncodeCacheConfig {
            max_entries: 3,
            max_total_bytes: one_bytes * 2,
            ttl: None,
        });

        let k1 = PreEncodeKey::from_request_digest("m", "p1", None, &[]);
        let k2 = PreEncodeKey::from_request_digest("m", "p2", None, &[]);
        let k3 = PreEncodeKey::from_request_digest("m", "p3", None, &[]);

        assert!(cache.put(k1, sample_hs(16, 32, 1), None));
        assert!(cache.put(k2, sample_hs(16, 32, 2), None));
        assert_eq!(cache.stats().current_entries, 2);
        assert_eq!(cache.stats().current_bytes, one_bytes * 2);

        // Inserting k3 exceeds `max_total_bytes` (2 * one_bytes), evicting oldest LRU entry k1!
        assert!(cache.put(k3, sample_hs(16, 32, 3), None));
        let st = cache.stats();
        assert_eq!(st.current_entries, 2);
        assert_eq!(st.current_bytes, one_bytes * 2);
        assert_eq!(st.lru_evictions, 1);
        assert!(cache.try_take(k1).is_none());
        assert!(cache.try_take(k2).is_some());
        assert!(cache.try_take(k3).is_some());

        // Oversized entry (> max_total_bytes) is rejected cleanly without corrupting cache.
        let huge = sample_hs(128, 128, 9);
        assert!(estimated_hidden_states_bytes(&huge) > one_bytes * 2);
        assert!(!cache.put(k1, huge, None));
        assert_eq!(cache.stats().oversized_skips, 1);
        assert!(cache.is_empty());

        // 2. Entry-count cap even when bytes fit easily.
        let cap_cache = PreEncodeCache::with_config(PreEncodeCacheConfig {
            max_entries: 2,
            max_total_bytes: 1024 * 1024,
            ttl: None,
        });
        assert!(cap_cache.put(k1, sample_hs(4, 4, 1), None));
        assert!(cap_cache.put(k2, sample_hs(4, 4, 2), None));
        assert!(cap_cache.put(k3, sample_hs(4, 4, 3), None));
        assert_eq!(cap_cache.stats().current_entries, 2);
        assert_eq!(cap_cache.stats().lru_evictions, 1);
        assert!(cap_cache.try_take(k1).is_none());

        // 3. Explicit optional TTL eviction (when caller configures one) expires stale entries.
        let ttl_cache = PreEncodeCache::with_config(PreEncodeCacheConfig {
            max_entries: 16,
            max_total_bytes: 1024 * 1024,
            ttl: Some(Duration::from_millis(25)),
        });
        assert!(ttl_cache.put(k1, sample_hs(8, 8, 7), Some("req-ttl".into())));
        assert_eq!(ttl_cache.stats().current_entries, 1);
        std::thread::sleep(Duration::from_millis(45));
        assert_eq!(ttl_cache.evict_expired(), 1);
        let st_ttl = ttl_cache.stats();
        assert_eq!(st_ttl.current_entries, 0);
        assert_eq!(st_ttl.current_bytes, 0);
        assert_eq!(st_ttl.ttl_evictions, 1);
        assert!(ttl_cache.is_empty());
    }

    #[test]
    fn cancellation_while_pre_encoding_on_te_gpu_does_not_leak_cache_slots() {
        let node = make_two_gpu_node();
        seed_warm_dit(&node, 0, "minimax-h3-image", 18);

        let scheduler = node.scheduler();
        let router = node.te_placement_router();
        let cache = node.pre_encode_cache();

        // Hold GPU 0 busy running R_1.
        let _r1_dit_lease = scheduler.acquire(&[0], "r1-dit");

        let req = TePlacementRequest {
            dit_gpu: 0,
            active_dit_gpus: vec![0],
            dit_required_vram_bytes: 20 * GIB,
            dit_warm_vram_bytes: 18 * GIB,
            te_estimated_vram_bytes: 16 * GIB,
            te_model: TeModelKey::named("qwen3-vl-8b"),
            explicit_endpoint: false,
        };
        let key = PreEncodeKey::from_request_digest("minimax-h3-image", "cancel me", Some(1), &[]);

        let entered = Arc::new(Barrier::new(2));
        let entered_bg = Arc::clone(&entered);
        let cache_bg = Arc::clone(&cache);
        let router_bg = Arc::clone(&router);
        let req_bg = req.clone();

        let producer = std::thread::spawn(move || {
            execute_pre_encode_with(
                &cache_bg,
                &router_bg,
                &req_bg,
                "req-cancel-2",
                key,
                None,
                |te_gpu, pre_cancel| {
                    assert_eq!(te_gpu, 1);
                    entered_bg.wait();
                    while !pre_cancel.load(Ordering::Acquire) {
                        std::thread::sleep(Duration::from_millis(5));
                    }
                    Err(strassen::Error::Cancelled)
                },
            )
        });

        entered.wait();
        // Cancel R_2 while its pre-encode is mid-flight on GPU 1!
        assert_eq!(cache.cancel_request("req-cancel-2"), 1);

        let attempt = producer.join().unwrap();
        assert_eq!(attempt, PreEncodeAttempt::Started { te_gpu: 1, key });

        // Zero leaked cache entries, zero in-flight slots, and GPU 1 is completely idle again!
        assert!(cache.is_empty());
        let st = cache.stats();
        assert_eq!(st.current_entries, 0);
        assert_eq!(st.current_bytes, 0);
        assert_eq!(st.current_in_flight, 0);
        assert!(!scheduler.is_gpu_busy(1));
        assert!(matches!(
            cache.take_or_await(key, None),
            PreEncodeTakeOutcome::Miss
        ));
    }

    #[test]
    fn reclaim_gpu_cancels_in_flight_pre_encode_without_cancelling_owner_request() {
        let node = make_two_gpu_node();
        seed_warm_dit(&node, 0, "flux2-dev", 20);

        let scheduler = node.scheduler();
        let router = node.te_placement_router();
        let cache = node.pre_encode_cache();

        // GPU 0 busy running R_1.
        let _r1_lease = scheduler.acquire(&[0], "r1-dit");

        let req = TePlacementRequest {
            dit_gpu: 0,
            active_dit_gpus: vec![0],
            dit_required_vram_bytes: 24 * GIB,
            dit_warm_vram_bytes: 20 * GIB,
            te_estimated_vram_bytes: 16 * GIB,
            te_model: TeModelKey::named("mistral-24b"),
            explicit_endpoint: false,
        };
        let key = PreEncodeKey::from_request_digest("flux2-dev", "reclaim test", Some(9), &[]);
        let owner_cancel = Arc::new(AtomicBool::new(false));
        let entered = Arc::new(Barrier::new(2));

        let entered_bg = Arc::clone(&entered);
        let owner_cancel_bg = Arc::clone(&owner_cancel);
        let cache_bg = Arc::clone(&cache);
        let router_bg = Arc::clone(&router);

        let producer = std::thread::spawn(move || {
            execute_pre_encode_with(
                &cache_bg,
                &router_bg,
                &req,
                "req-owner-2",
                key,
                Some(owner_cancel_bg.as_ref()),
                |te_gpu, pre_cancel| {
                    assert_eq!(te_gpu, 1);
                    entered_bg.wait();
                    while !pre_cancel.load(Ordering::Acquire) {
                        std::thread::sleep(Duration::from_millis(5));
                    }
                    Err(strassen::Error::Cancelled)
                },
            )
        });

        entered.wait();

        // Arriving DiT/gang reclaims GPU 1 -> automatically cancels the speculative pre-encode on
        // GPU 1 and drains cleanly WITHOUT flipping `owner_cancel`!
        let (report, _reclaim_guard) = router.reclaim_gpu_scoped(1);
        assert!(report.drained_in_flight_rpcs);
        let _ = producer.join().unwrap();

        assert!(
            !owner_cancel.load(Ordering::Acquire),
            "reclaim_gpu must NEVER cancel the owning invoke's user cancel_flag"
        );
        assert!(cache.is_empty());
        assert!(!scheduler.is_gpu_busy(1));
    }

    #[test]
    fn overlapping_r1_denoising_on_gpu0_while_r2_pre_encodes_on_gpu1_gives_zero_extra_te_rpcs() {
        let node = make_two_gpu_node();
        seed_warm_dit(&node, 0, "qwen-image-2", 18);

        let scheduler = node.scheduler();
        let router = node.te_placement_router();
        let cache = node.pre_encode_cache();

        let llm_cfg = LlmClientConfig {
            devices: "cuda:0".into(),
            construction: "qwen3-vl-8b".into(),
            model_snapshot: Some(PathBuf::from("sha256:qwen3vl8b")),
            model_component: Some("text_encoder".into()),
            ..LlmClientConfig::default()
        };
        let r2_query =
            LlmHiddenStateQuery::qwen_image_2("a cinematic neon alley", Vec::new(), 0, Some(64));
        let r2_key = PreEncodeKey::from_llm_query(&llm_cfg, &r2_query);
        let expected_hs = sample_hs(32, 64, 0x42);

        let r1_denoising_started = Arc::new(Barrier::new(2));
        let r2_pre_encode_done = Arc::new(Barrier::new(2));
        let te_rpc_count = Arc::new(AtomicU64::new(0));
        let observed_overlap = Arc::new(AtomicBool::new(false));

        // Thread 1: R_1 holds GPU 0 denoising while R_2 pre-encodes on GPU 1.
        let sched_r1 = Arc::clone(&scheduler);
        let bar_start_r1 = Arc::clone(&r1_denoising_started);
        let bar_done_r1 = Arc::clone(&r2_pre_encode_done);
        let t_r1 = std::thread::spawn(move || {
            let _dit_lease = sched_r1.acquire(&[0], "r1-dit-gpu0");
            bar_start_r1.wait();
            // Simulate R_1 denoising on GPU 0 while R_2 pre-encodes on GPU 1.
            bar_done_r1.wait();
            // Drop `_dit_lease` -> GPU 0 is now free for R_2!
        });

        // Thread 2: R_2 arrives targeting GPU 0 while R_1 is denoising -> pre-encodes on GPU 1,
        // then acquires GPU 0 and consumes its hidden states via `PreEncodeCache::take_or_await`
        // with 0 extra TE RPCs!
        let sched_r2 = Arc::clone(&scheduler);
        let router_r2 = Arc::clone(&router);
        let cache_r2 = Arc::clone(&cache);
        let bar_start_r2 = Arc::clone(&r1_denoising_started);
        let bar_done_r2 = Arc::clone(&r2_pre_encode_done);
        let rpc_counter_r2 = Arc::clone(&te_rpc_count);
        let overlap_r2 = Arc::clone(&observed_overlap);
        let expected_hs_r2 = expected_hs.clone();
        let llm_cfg_r2 = llm_cfg.clone();
        let r2_query_clone = r2_query.clone();

        let t_r2 = std::thread::spawn(move || {
            // Wait until R_1 is actively denoising on GPU 0.
            bar_start_r2.wait();
            assert!(sched_r2.is_gpu_busy(0));

            let placement_req = TePlacementRequest {
                dit_gpu: 0,
                active_dit_gpus: vec![0],
                dit_required_vram_bytes: 20 * GIB,
                dit_warm_vram_bytes: 18 * GIB,
                te_estimated_vram_bytes: 16 * GIB,
                te_model: TeModelKey::from_config(&llm_cfg_r2),
                explicit_endpoint: false,
            };

            let attempt = execute_pre_encode_with(
                &cache_r2,
                &router_r2,
                &placement_req,
                "req-r2",
                r2_key,
                None,
                |te_gpu, _cancel| {
                    assert_eq!(te_gpu, 1, "R_2 must pre-encode on idle peer GPU 1");
                    // Prove true overlap: GPU 0 is STILL busy running R_1 while GPU 1 encodes R_2!
                    assert!(sched_r2.is_gpu_busy(0));
                    assert!(sched_r2.is_gpu_busy(1));
                    overlap_r2.store(true, Ordering::Release);
                    rpc_counter_r2.fetch_add(1, Ordering::AcqRel);
                    Ok(expected_hs_r2.clone())
                },
            );
            assert_eq!(
                attempt,
                PreEncodeAttempt::Started {
                    te_gpu: 1,
                    key: r2_key
                }
            );
            // Signal R_1 to finish denoising on GPU 0.
            bar_done_r2.wait();

            // Now R_2 acquires GPU 0's DiT lane and enters `resolve_*_hidden_states_cached` ->
            // `SharedLlmClientCache::extract_hidden_states_routed` -> 0 ms cache hit, 0 extra RPCs!
            let _r2_dit_lease = sched_r2.acquire(&[0], "r2-dit-gpu0");
            let gpu0_llm_cache = node.llm_client_for_gpu(0);
            let got = gpu0_llm_cache
                .extract_hidden_states_routed(&llm_cfg_r2, &r2_query_clone)
                .expect("R_2 must get instant 0 ms hit from PreEncodeCache without live socket");
            assert_eq!(got, expected_hs_r2);
        });

        t_r1.join().unwrap();
        t_r2.join().unwrap();

        assert!(observed_overlap.load(Ordering::Acquire));
        assert_eq!(
            te_rpc_count.load(Ordering::Acquire),
            1,
            "R_2 must execute exactly 1 TE RPC (during overlap on GPU 1) and 0 extra TE RPCs on GPU 0"
        );
        assert!(cache.is_empty());
        assert_eq!(cache.stats().hits, 1);
    }

    #[test]
    fn single_gpu_and_busy_peer_hosts_bypass_pre_encode_with_zero_overhead() {
        // Single-GPU host: `try_acquire_for_pre_encode` always returns None -> Skipped.
        let auth1 = Arc::new(GpuMemoryAuthority::with_host_ram_budget_bytes(32 * GIB));
        auth1.get_or_create_device(0, 24 * GIB);
        let node1 = NodeDaemonState::with_authority(auth1, &[0]);
        node1
            .te_placement_router()
            .set_mode(TePlacementMode::Opportunistic);
        let _busy0 = node1.scheduler().acquire(&[0], "r1");
        let req = TePlacementRequest {
            dit_gpu: 0,
            active_dit_gpus: vec![0],
            dit_required_vram_bytes: 18 * GIB,
            dit_warm_vram_bytes: 18 * GIB,
            te_estimated_vram_bytes: 16 * GIB,
            te_model: TeModelKey::named("qwen3-vl"),
            explicit_endpoint: false,
        };
        let key = PreEncodeKey::from_request_digest("flux2", "single gpu", None, &[]);
        let called = Arc::new(AtomicBool::new(false));
        let called_c = Arc::clone(&called);
        let attempt = execute_pre_encode_with(
            &node1.pre_encode_cache(),
            &node1.te_placement_router(),
            &req,
            "req-1gpu",
            key,
            None,
            |_, _| {
                called_c.store(true, Ordering::Release);
                Ok(sample_hs(8, 8, 1))
            },
        );
        assert_eq!(attempt, PreEncodeAttempt::Skipped);
        assert!(!called.load(Ordering::Acquire));
        assert!(node1.pre_encode_cache().is_empty());

        // 2-GPU host where BOTH GPU 0 and GPU 1 are busy -> Skipped cleanly.
        let node2 = make_two_gpu_node();
        let _b0 = node2.scheduler().acquire(&[0], "r1");
        let _b1 = node2.scheduler().acquire(&[1], "r2-other");
        let attempt2 = execute_pre_encode_with(
            &node2.pre_encode_cache(),
            &node2.te_placement_router(),
            &req,
            "req-busy",
            key,
            None,
            |_, _| panic!("must not encode when all peers are busy"),
        );
        assert_eq!(attempt2, PreEncodeAttempt::Skipped);
        assert!(node2.pre_encode_cache().is_empty());
    }

    #[test]
    fn pre_encode_key_distinguishes_prompt_model_seed_and_refs_while_ignoring_device() {
        let mut cfg_gpu0 = LlmClientConfig {
            devices: "cuda:0".into(),
            construction: "qwen3-vl".into(),
            model_snapshot: Some(PathBuf::from("sha256:aaa")),
            model_component: Some("text_encoder".into()),
            shared_daemon_max_loaded: Some(1),
            ..LlmClientConfig::default()
        };
        let mut cfg_gpu1 = cfg_gpu0.clone();
        cfg_gpu1.devices = "cuda:1".into();
        cfg_gpu1.shared_daemon_max_loaded = Some(8);
        cfg_gpu1.shared_daemon_max_vram_bytes = Some(68 * GIB);

        let q_a = LlmHiddenStateQuery::flux2(
            "sunset over ocean",
            crate::llm_client::Flux2EncoderProfile::Dev,
        );
        let q_b = LlmHiddenStateQuery::flux2(
            "sunrise over ocean",
            crate::llm_client::Flux2EncoderProfile::Dev,
        );

        // Placement/device differences MUST produce the EXACT same key!
        assert_eq!(
            PreEncodeKey::from_llm_query(&cfg_gpu0, &q_a),
            PreEncodeKey::from_llm_query(&cfg_gpu1, &q_a)
        );
        // Different prompts MUST produce different keys!
        assert_ne!(
            PreEncodeKey::from_llm_query(&cfg_gpu0, &q_a),
            PreEncodeKey::from_llm_query(&cfg_gpu0, &q_b)
        );
        // Different model snapshots MUST produce different keys!
        cfg_gpu0.model_snapshot = Some(PathBuf::from("sha256:bbb"));
        assert_ne!(
            PreEncodeKey::from_llm_query(&cfg_gpu0, &q_a),
            PreEncodeKey::from_llm_query(&cfg_gpu1, &q_a)
        );
        // Different `model_store` or `lora_store` paths MUST produce different keys!
        let mut cfg_store_a = cfg_gpu1.clone();
        cfg_store_a.model_store = Some(PathBuf::from("/store-a"));
        let mut cfg_store_b = cfg_gpu1.clone();
        cfg_store_b.model_store = Some(PathBuf::from("/store-b"));
        assert_ne!(
            PreEncodeKey::from_llm_query(&cfg_store_a, &q_a),
            PreEncodeKey::from_llm_query(&cfg_store_b, &q_a)
        );
        let mut cfg_lora_a = cfg_store_a.clone();
        cfg_lora_a.lora_store = Some(PathBuf::from("/lora-store-a"));
        let mut cfg_lora_b = cfg_store_a.clone();
        cfg_lora_b.lora_store = Some(PathBuf::from("/lora-store-b"));
        assert_ne!(
            PreEncodeKey::from_llm_query(&cfg_lora_a, &q_a),
            PreEncodeKey::from_llm_query(&cfg_lora_b, &q_a)
        );

        // `from_request_digest` distinguishes model, prompt, seed, and refs.
        let k_base = PreEncodeKey::from_request_digest("flux2", "cat", Some(1), &[b"refA"]);
        assert_ne!(
            k_base,
            PreEncodeKey::from_request_digest("flux2", "cat", Some(2), &[b"refA"])
        );
        assert_ne!(
            k_base,
            PreEncodeKey::from_request_digest("flux2", "cat", Some(1), &[b"refB"])
        );
        assert_ne!(
            k_base,
            PreEncodeKey::from_request_digest("h3", "cat", Some(1), &[b"refA"])
        );
    }

    #[test]
    fn pre_encode_mode_env_parsing() {
        assert_eq!(PreEncodeMode::parse(None), Some(PreEncodeMode::Enabled));
        assert_eq!(PreEncodeMode::parse(Some("")), Some(PreEncodeMode::Enabled));
        assert_eq!(
            PreEncodeMode::parse(Some("auto")),
            Some(PreEncodeMode::Enabled)
        );
        assert_eq!(
            PreEncodeMode::parse(Some("1")),
            Some(PreEncodeMode::Enabled)
        );
        assert_eq!(
            PreEncodeMode::parse(Some("0")),
            Some(PreEncodeMode::Disabled)
        );
        assert_eq!(
            PreEncodeMode::parse(Some("off")),
            Some(PreEncodeMode::Disabled)
        );
        assert_eq!(
            PreEncodeMode::parse(Some("disabled")),
            Some(PreEncodeMode::Disabled)
        );
        assert_eq!(PreEncodeMode::parse(Some("bogus")), None);
        assert_eq!(
            PreEncodeMode::from_env_str(Some("bogus")),
            PreEncodeMode::Enabled
        );
    }

    #[test]
    fn unknown_te_footprint_protects_warm_dit_on_non_dedicated_peer_and_reclaim_check_works() {
        let node = make_two_gpu_node();
        seed_warm_dit(&node, 0, "flux2-dev", 18);
        seed_warm_dit(&node, 1, "qwen-image-2", 18);

        let scheduler = node.scheduler();
        let router = node.te_placement_router();
        let _r1 = scheduler.acquire(&[0], "r1-dit");

        // Unknown TE footprint (`te_estimated_vram_bytes = 0`) MUST conservatively protect the
        // warm DiT on non-dedicated peer GPU 1 rather than risking eviction.
        let unknown_te_req = TePlacementRequest {
            dit_gpu: 0,
            active_dit_gpus: vec![0],
            dit_required_vram_bytes: 20 * GIB,
            dit_warm_vram_bytes: 18 * GIB,
            te_estimated_vram_bytes: 0,
            te_model: TeModelKey::named("unknown-te"),
            explicit_endpoint: false,
        };
        assert!(
            router
                .try_acquire_for_pre_encode(&unknown_te_req, "req-unknown")
                .is_none()
        );

        // `is_gpu_reclaimed` accurately tracks `reclaim_gpu_scoped` reservations.
        assert!(!router.is_gpu_reclaimed(1));
        {
            let (_rep, _guard) = router.reclaim_gpu_scoped(1);
            assert!(router.is_gpu_reclaimed(1));
        }
        assert!(!router.is_gpu_reclaimed(1));
    }
}

//! Pipelined `PreEncodeText` overlap & bounded single-flight in-memory cache
//! (Disaggregated Serving Phase 2b).
//!
//! Owner decision (2026-12-13):
//! - Strictly intra-node across GPUs owned by the local `cozy-runtime` daemon.
//! - Zero `.safetensors` temp files anywhere: stashes raw in-memory [`ExtractedHiddenStates`]
//!   BF16 tensor buffers inside a bounded, panic-safe LRU cache (`MAX_ENTRIES = 64`,
//!   `MAX_TOTAL_BYTES = 1 GiB`).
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

use crate::llm_client::{ExtractedHiddenStates, LlmClientConfig, LlmHiddenStateQuery};
use crate::stage_memo::{hash_bytes, hash_llm_query_key, hash_opt_u64, hash_str, hash_u64};

/// Default maximum number of ready hidden-state entries kept in [`PreEncodeCache`].
pub const DEFAULT_MAX_ENTRIES: usize = 64;

/// Default maximum cumulative raw tensor bytes kept in [`PreEncodeCache`] (`1 GiB`).
/// Cr-364: entries are freed on consumer `take`, request cancel, or LRU byte/count eviction —
/// never evicted by an arbitrary 120 s wall-clock TTL while a long video renders.
pub const DEFAULT_MAX_TOTAL_BYTES: usize = 1024 * 1024 * 1024;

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
        hash_llm_query_key(&mut h, config, query, true);
        let base = Self(h.finish());
        match config.project_scope.as_deref() {
            Some(scope) if !scope.is_empty() => base.with_scope(scope),
            _ => base,
        }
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
    project_scope: Option<String>,
    te_gpu: Option<i32>,
    cancel_flag: Arc<AtomicBool>,
    cancelled: bool,
    done: Arc<(Mutex<InFlightOutcome>, Condvar)>,
}

struct CachedEntry {
    value: ExtractedHiddenStates,
    bytes: usize,
    request_id: Option<String>,
    project_scope: Option<String>,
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
        project_scope: Option<String>,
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
                project_scope,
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
    project_scope: Option<String>,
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
                    self.project_scope.take(),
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
        let inserted = st.insert_entry(&self.config, key, value, request_id, None, Instant::now());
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
        self.begin_in_flight_scoped(key, request_id, None, te_gpu, cancel_flag)
    }

    /// Scoped variant of [`Self::begin_in_flight`] tagging the flight and resulting cached entry
    /// with an optional encrypted/private project identifier (`cl-1416` / RB-3).
    pub fn begin_in_flight_scoped(
        self: &Arc<Self>,
        key: PreEncodeKey,
        request_id: Option<String>,
        project_scope: Option<String>,
        te_gpu: Option<i32>,
        cancel_flag: Option<Arc<AtomicBool>>,
    ) -> PreEncodeStart {
        let project_scope = project_scope.filter(|s| !s.is_empty());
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
                project_scope: project_scope.clone(),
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
            project_scope,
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

    /// Cancel any in-flight pre-encode AND evict any cached ready entry tagged with `project`
    /// (`cl-1416` / RB-3). Returns the total number of in-flight + ready entries affected.
    pub fn forget_project(&self, project: &str) -> usize {
        if project.is_empty() || self.is_empty() {
            return 0;
        }
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut affected = 0usize;

        let doomed_keys: Vec<PreEncodeKey> = st
            .entries
            .iter()
            .filter_map(|(&k, e)| (e.project_scope.as_deref() == Some(project)).then_some(k))
            .collect();
        for k in doomed_keys {
            if let Some(entry) = st.entries.remove(&k) {
                st.total_bytes = st.total_bytes.saturating_sub(entry.bytes);
                affected += 1;
            }
        }

        for slot in st.in_flight.values_mut() {
            if slot.project_scope.as_deref() == Some(project) {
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
    /// Pre-encode skipped.
    Skipped,
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::Barrier;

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
        cfg_gpu1.shared_daemon_max_vram_bytes = Some(68 * (1024 * 1024 * 1024));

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

}

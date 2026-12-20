//! Cross-run & in-process stage memoization client (`stage/1`) for `cozy-runtime`.
//!
//! Wires `crates/engine/src/memo.rs` (`Request::StageMemoLookup` / `Request::StageMemoStore` over
//! `executor-api`) alongside a bounded process-wide host-RAM LRU (Tier 0), mirroring Python's
//! `cozy_runtime/internal/stage_memo.py`:
//!
//! - **Tier 0 (in-process host-RAM LRU):** Shared across all lanes on [`crate::node_daemon::NodeDaemonState`],
//!   bounded by `Start.memo.process_bytes` (default `1 GiB`, disabled when `0`). Eliminates
//!   repeated text encoding AND DiT↔TE VRAM eviction on repeated prompts / seed sweeps / edits
//!   even for large multi-layer concat embeddings (`FLUX.2`, `FLUX.3`, `Fibo 2.0`, `Krea 2`,
//!   `Ideogram 4.6`).
//! - **Tier 1 (Engine machine disk store):** Reached via `Request::StageMemoLookup` /
//!   `Request::StageMemoStore` over the parent IPC channel whenever `Start.memo.entry_bytes > 0`
//!   and an active invoke spool is attached. Shares compact text-encoder embeddings across
//!   independent runs and worker restarts.
//! - **Strict claim settlement:** Whenever Engine answers a `StageMemoLookup` miss (claiming the
//!   key for this run), [`StageMemoPendingStore`] guarantees a matching `StageMemoStore` (either
//!   with the verified spool file or with `local = ""` + reason `"too_large"` / `"non_finite"` /
//!   `"failed"`) even on error, cancellation, or early drop so Engine never leaves a waiting run
//!   blocked on an unsettled claim.
//! - **Zero silent corruption:** Keys deterministically commit via SHA-256 to stage kind, runtime
//!   numerics, full TE checkpoint/component/weights-fingerprint/LoRA identity, formatted prompt
//!   text (including any upsampled caption), every wire query parameter, and full raw bytes of
//!   every reference/inline image or video clip. Non-finite (NaN/Inf) tensors are never stored.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

use executor_api::{Answer, MemoSettings};
use serde_json::{Value, json};
use strassen::diffusion::bf16_bits_to_f32;
use strassen::{Error, Result};
use tensorfs::sha256::{
    Sha256, digest as sha256_digest, hex as sha256_hex, hex_digest as sha256_hex_digest,
};

use crate::llm_client::{
    ExtractedHiddenStates, ExtractedHiddenStatesF32, LlmClientConfig, LlmHiddenStateQuery,
    LlmRefMedia, LlmRgbImage, LlmVideoClip,
};
use crate::model_need::{AnswerDemux, FrameSink};

/// Canonical stage identifier for BF16 `cozy-llama` hidden-state extraction.
pub const STAGE_LLM_HIDDEN_STATES_BF16: &str = "cozy_runtime.llm_hidden_states_bf16/1";
/// Canonical stage identifier for F32 `cozy-llama` hidden-state extraction (e.g. Fibo 2.0).
pub const STAGE_LLM_HIDDEN_STATES_F32: &str = "cozy_runtime.llm_hidden_states_f32/1";

/// Default Tier 0 in-process host-RAM LRU budget (`1 GiB`) when `Start.memo.process_bytes < 0`.
pub const DEFAULT_STAGE_MEMO_PROCESS_BYTES: usize = 1024 * 1024 * 1024;
/// Upper bound on Tier 0 in-process host-RAM LRU budget (`4 GiB`).
pub const MAX_STAGE_MEMO_PROCESS_BYTES: usize = 4 * 1024 * 1024 * 1024;

const ENTRY_MAGIC: [u8; 4] = *b"CZSM";
const ENTRY_VERSION: u8 = 1;
const ENTRY_KIND_BF16: u8 = 1;
const ENTRY_KIND_F32: u8 = 2;
/// Fixed header size: 4B magic + 1B version + 1B kind + 32B key + 32B body SHA-256 = 70 bytes.
const ENTRY_HEADER_BYTES: usize = 4 + 1 + 1 + 32 + 32;

const IPC_POLL_INTERVAL: Duration = Duration::from_millis(15);

/// Deterministic 256-bit SHA-256 key identifying a memoizable stage invocation.
///
/// Formatted as 64 lowercase hex characters (`0-9a-f`), satisfying `crates/engine/src/memo.rs`'s
/// `16..=128` ASCII alphanumeric key rule.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StageMemoKey([u8; 32]);

impl StageMemoKey {
    /// Compute the deterministic [`StageMemoKey`] for an LLM hidden-state extraction stage.
    ///
    /// Commits strictly to:
    /// - `stage` (e.g. [`STAGE_LLM_HIDDEN_STATES_BF16`] vs [`STAGE_LLM_HIDDEN_STATES_F32`])
    /// - `numerics` (backend/architecture precision scope)
    /// - model checkpoint/store/component/weights-fingerprint/LoRA/construction identity
    ///   (and `endpoint` when `model_snapshot` is absent)
    /// - every wire-affecting field of [`LlmHiddenStateQuery`] including formatted/upsampled
    ///   `prompt`, tapped `layers`, `max_layer`, `dtype`, `drop_idx`, `max_length`,
    ///   `pad_multiple`, `qwen3vl_mode`, `packing`, flags, and full raw bytes of all `references`
    ///   and inline `images`.
    ///
    /// Strictly excludes transport/residency-only fields (`devices`, `cancel_flag`,
    /// `expected_hidden_dim`, `shared_daemon_*`, `estimated_weight_bytes`) so identical work
    /// across lanes/GPUs of the same architecture shares cache entries cleanly.
    pub fn for_llm_hidden_states(
        stage: &str,
        numerics: &str,
        config: &LlmClientConfig,
        query: &LlmHiddenStateQuery,
    ) -> Self {
        let mut h = Sha256::new();
        h.update(b"cozy-stage-memo-v1\0llm-hidden-states\0");

        hash_str(&mut h, stage);
        hash_str(&mut h, numerics);
        hash_llm_query_key(&mut h, config, query, false);

        Self(h.finish())
    }

    /// Raw 32-byte SHA-256 digest.
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    /// Full 64-character lowercase hex key (`0-9a-f`).
    pub fn to_hex(&self) -> String {
        sha256_hex(&self.0)
    }
}

impl fmt::Debug for StageMemoKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "StageMemoKey({})", &self.to_hex()[..16])
    }
}

impl fmt::Display for StageMemoKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_hex()[..16])
    }
}

// ============================================================================
// Compact Self-Verifying Binary Serialization
// ============================================================================

/// Serialize BF16 [`ExtractedHiddenStates`] into a compact, self-verifying binary blob bound to
/// `key`. Refuses shape mismatches or non-finite (`NaN`/`Inf`) activations.
pub fn encode_hidden_states_bf16(
    key: &StageMemoKey,
    hs: &ExtractedHiddenStates,
) -> Result<Vec<u8>> {
    let expected_bytes = hs
        .seq_len
        .checked_mul(hs.hidden_dim)
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(|| Error::Config("stage memo BF16 tensor byte length overflow".into()))?;
    if hs.hidden_states_bf16.len() != expected_bytes {
        return Err(Error::Config(format!(
            "stage memo BF16 payload len {} != {}x{}x2 ({expected_bytes})",
            hs.hidden_states_bf16.len(),
            hs.seq_len,
            hs.hidden_dim
        )));
    }
    if hs.token_tags.len() != hs.seq_len {
        return Err(Error::Config(format!(
            "stage memo token_tags len {} != seq_len {}",
            hs.token_tags.len(),
            hs.seq_len
        )));
    }
    for chunk in hs.hidden_states_bf16.chunks_exact(2) {
        let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
        if !bf16_bits_to_f32(bits).is_finite() {
            return Err(Error::Config(
                "stage memo refuses non-finite BF16 hidden state".into(),
            ));
        }
    }

    let mut body = Vec::with_capacity(64 + hs.token_tags.len() + hs.hidden_states_bf16.len());
    push_u64(&mut body, hs.seq_len as u64);
    push_u64(&mut body, hs.hidden_dim as u64);
    push_u32(
        &mut body,
        u32::try_from(hs.captured_layers.len())
            .map_err(|_| Error::Config("stage memo captured_layers count overflow".into()))?,
    );
    for layer in &hs.captured_layers {
        push_str(&mut body, layer)?;
    }
    push_bytes(&mut body, &hs.token_tags);
    match hs.attention_mask.as_ref() {
        Some(mask) => {
            body.push(1);
            push_bytes(&mut body, mask);
        }
        None => body.push(0),
    }
    match hs.image_pad_mask.as_ref() {
        Some(mask) => {
            body.push(1);
            push_u64(&mut body, mask.len() as u64);
            for &b in mask {
                body.push(u8::from(b));
            }
        }
        None => body.push(0),
    }
    push_bytes(&mut body, &hs.hidden_states_bf16);

    Ok(wrap_entry(ENTRY_KIND_BF16, key, &body))
}

/// Deserialize and cryptographically verify BF16 [`ExtractedHiddenStates`] for `expected_key`.
pub fn decode_hidden_states_bf16(
    expected_key: &StageMemoKey,
    raw: &[u8],
) -> Result<ExtractedHiddenStates> {
    let body = unwrap_entry(ENTRY_KIND_BF16, expected_key, raw)?;
    let mut cur = ByteCursor::new(body);
    let seq_len = cur.read_usize()?;
    let hidden_dim = cur.read_usize()?;
    let layer_count = cur.read_u32()? as usize;
    let mut captured_layers = Vec::with_capacity(layer_count.min(256));
    for _ in 0..layer_count {
        captured_layers.push(cur.read_str()?);
    }
    let token_tags = cur.read_bytes()?.to_vec();
    let attention_mask = match cur.read_u8()? {
        0 => None,
        1 => Some(cur.read_bytes()?.to_vec()),
        other => {
            return Err(Error::Config(format!(
                "stage memo invalid attention_mask tag {other}"
            )));
        }
    };
    let image_pad_mask = match cur.read_u8()? {
        0 => None,
        1 => {
            let n = cur.read_usize()?;
            let raw_mask = cur.read_exact(n)?;
            let mut out = Vec::with_capacity(n);
            for &b in raw_mask {
                match b {
                    0 => out.push(false),
                    1 => out.push(true),
                    _ => {
                        return Err(Error::Config(format!(
                            "stage memo invalid image_pad_mask byte {b}"
                        )));
                    }
                }
            }
            Some(out)
        }
        other => {
            return Err(Error::Config(format!(
                "stage memo invalid image_pad_mask tag {other}"
            )));
        }
    };
    let hidden_states_bf16 = cur.read_bytes()?.to_vec();
    cur.finish()?;

    let expected_bytes = seq_len
        .checked_mul(hidden_dim)
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(|| Error::Config("stage memo BF16 decoded shape overflow".into()))?;
    if hidden_states_bf16.len() != expected_bytes || token_tags.len() != seq_len {
        return Err(Error::Config(
            "stage memo BF16 decoded payload disagrees with shape metadata".into(),
        ));
    }
    Ok(ExtractedHiddenStates {
        hidden_states_bf16,
        seq_len,
        hidden_dim,
        token_tags,
        attention_mask,
        image_pad_mask,
        captured_layers,
    })
}

/// Serialize F32 [`ExtractedHiddenStatesF32`] into a compact, self-verifying binary blob bound to
/// `key`. Refuses shape mismatches or non-finite (`NaN`/`Inf`) activations.
pub fn encode_hidden_states_f32(
    key: &StageMemoKey,
    hs: &ExtractedHiddenStatesF32,
) -> Result<Vec<u8>> {
    let expected_elems = hs
        .seq_len
        .checked_mul(hs.hidden_dim)
        .ok_or_else(|| Error::Config("stage memo F32 tensor elem count overflow".into()))?;
    if hs.data_f32.len() != expected_elems {
        return Err(Error::Config(format!(
            "stage memo F32 payload len {} != {}x{} ({expected_elems})",
            hs.data_f32.len(),
            hs.seq_len,
            hs.hidden_dim
        )));
    }
    if !hs.data_f32.iter().all(|v| v.is_finite()) {
        return Err(Error::Config(
            "stage memo refuses non-finite F32 hidden state".into(),
        ));
    }

    let mut body = Vec::with_capacity(64 + hs.data_f32.len() * 4);
    push_u64(&mut body, hs.seq_len as u64);
    push_u64(&mut body, hs.hidden_dim as u64);
    push_u32(
        &mut body,
        u32::try_from(hs.captured_layers.len())
            .map_err(|_| Error::Config("stage memo captured_layers count overflow".into()))?,
    );
    for layer in &hs.captured_layers {
        push_str(&mut body, layer)?;
    }
    push_u64(&mut body, hs.data_f32.len() as u64);
    for &v in &hs.data_f32 {
        body.extend_from_slice(&v.to_le_bytes());
    }

    Ok(wrap_entry(ENTRY_KIND_F32, key, &body))
}

/// Deserialize and cryptographically verify F32 [`ExtractedHiddenStatesF32`] for `expected_key`.
pub fn decode_hidden_states_f32(
    expected_key: &StageMemoKey,
    raw: &[u8],
) -> Result<ExtractedHiddenStatesF32> {
    let body = unwrap_entry(ENTRY_KIND_F32, expected_key, raw)?;
    let mut cur = ByteCursor::new(body);
    let seq_len = cur.read_usize()?;
    let hidden_dim = cur.read_usize()?;
    let layer_count = cur.read_u32()? as usize;
    let mut captured_layers = Vec::with_capacity(layer_count.min(256));
    for _ in 0..layer_count {
        captured_layers.push(cur.read_str()?);
    }
    let elem_count = cur.read_usize()?;
    let expected_elems = seq_len
        .checked_mul(hidden_dim)
        .ok_or_else(|| Error::Config("stage memo F32 decoded shape overflow".into()))?;
    if elem_count != expected_elems {
        return Err(Error::Config(
            "stage memo F32 decoded elem count disagrees with shape metadata".into(),
        ));
    }
    let byte_len = elem_count
        .checked_mul(4)
        .ok_or_else(|| Error::Config("stage memo F32 decoded byte length overflow".into()))?;
    let raw_f32 = cur.read_exact(byte_len)?;
    cur.finish()?;

    let mut data_f32 = Vec::with_capacity(elem_count);
    for chunk in raw_f32.chunks_exact(4) {
        data_f32.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(ExtractedHiddenStatesF32 {
        data_f32,
        seq_len,
        hidden_dim,
        captured_layers,
    })
}

fn wrap_entry(kind: u8, key: &StageMemoKey, body: &[u8]) -> Vec<u8> {
    let body_hash = sha256_digest(body);
    let mut out = Vec::with_capacity(ENTRY_HEADER_BYTES + body.len());
    out.extend_from_slice(&ENTRY_MAGIC);
    out.push(ENTRY_VERSION);
    out.push(kind);
    out.extend_from_slice(key.as_bytes());
    out.extend_from_slice(&body_hash);
    out.extend_from_slice(body);
    out
}

fn unwrap_entry<'a>(
    expected_kind: u8,
    expected_key: &StageMemoKey,
    raw: &'a [u8],
) -> Result<&'a [u8]> {
    if raw.len() < ENTRY_HEADER_BYTES {
        return Err(Error::Config("stage memo entry truncated header".into()));
    }
    if raw[0..4] != ENTRY_MAGIC {
        return Err(Error::Config("stage memo entry invalid magic".into()));
    }
    if raw[4] != ENTRY_VERSION {
        return Err(Error::Config(format!(
            "stage memo entry unsupported version {}",
            raw[4]
        )));
    }
    if raw[5] != expected_kind {
        return Err(Error::Config(format!(
            "stage memo entry kind mismatch (got {}, expected {expected_kind})",
            raw[5]
        )));
    }
    if &raw[6..38] != expected_key.as_bytes() {
        return Err(Error::Config(
            "stage memo entry key mismatch".into(),
        ));
    }
    let body = &raw[ENTRY_HEADER_BYTES..];
    let body_hash = sha256_digest(body);
    if &raw[38..70] != body_hash.as_slice() {
        return Err(Error::Config(
            "stage memo entry payload checksum mismatch".into(),
        ));
    }
    Ok(body)
}

// ============================================================================
// Tier 0 Process-Wide Bounded Host-RAM LRU Cache
// ============================================================================

#[derive(Clone, PartialEq, Eq, Hash)]
struct Tier0Key {
    project_scope: Option<String>,
    key: StageMemoKey,
}

struct LruEntry {
    bytes: Arc<Vec<u8>>,
    last_used: u64,
}

#[derive(Default)]
struct LruInner {
    entries: HashMap<Tier0Key, LruEntry>,
    total_bytes: usize,
    clock: u64,
    disputed: HashSet<(String, String)>,
}

/// Process-wide Tier 0 host-RAM LRU cache shared across lanes on [`crate::node_daemon::NodeDaemonState`].
pub struct StageMemoCache {
    inner: Mutex<LruInner>,
    max_bytes: AtomicUsize,
}

impl StageMemoCache {
    /// Create a new Tier 0 cache with [`DEFAULT_STAGE_MEMO_PROCESS_BYTES`] capacity.
    pub fn new() -> Arc<Self> {
        Self::with_max_bytes(DEFAULT_STAGE_MEMO_PROCESS_BYTES)
    }

    /// Create a new Tier 0 cache with an explicit byte ceiling (`0` disables Tier 0).
    pub fn with_max_bytes(max_bytes: usize) -> Arc<Self> {
        Arc::new(Self {
            inner: Mutex::new(LruInner::default()),
            max_bytes: AtomicUsize::new(max_bytes.min(MAX_STAGE_MEMO_PROCESS_BYTES)),
        })
    }

    /// Apply `Start.memo` process-memory settings (`process_bytes < 0` -> default `256 MiB`,
    /// `0` -> disable & clear, `> 0` -> clamp to `MAX_STAGE_MEMO_PROCESS_BYTES`).
    pub fn configure(&self, settings: Option<MemoSettings>) {
        let cap = match settings {
            None => DEFAULT_STAGE_MEMO_PROCESS_BYTES,
            Some(s) if s.process_bytes < 0 => DEFAULT_STAGE_MEMO_PROCESS_BYTES,
            Some(s) => usize::try_from(s.process_bytes)
                .unwrap_or(MAX_STAGE_MEMO_PROCESS_BYTES)
                .min(MAX_STAGE_MEMO_PROCESS_BYTES),
        };
        self.max_bytes.store(cap, Ordering::Release);
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        evict_to_cap(&mut guard, cap);
    }

    /// Look up a cached binary entry by `key` in the public (`None`) scope, refreshing its LRU
    /// timestamp on hit.
    pub fn get(&self, key: &StageMemoKey) -> Option<Arc<Vec<u8>>> {
        self.get_scoped(None, key)
    }

    /// Look up a cached binary entry by `(project_scope, key)`, isolating encrypted/private
    /// project embeddings from public and other-project runs (`cl-1416` / RB-3).
    pub fn get_scoped(
        &self,
        project_scope: Option<&str>,
        key: &StageMemoKey,
    ) -> Option<Arc<Vec<u8>>> {
        if self.max_bytes.load(Ordering::Acquire) == 0 {
            return None;
        }
        let lookup = Tier0Key {
            project_scope: project_scope.map(str::to_owned),
            key: *key,
        };
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.clock = guard.clock.saturating_add(1);
        let tick = guard.clock;
        if let Some(entry) = guard.entries.get_mut(&lookup) {
            entry.last_used = tick;
            return Some(Arc::clone(&entry.bytes));
        }
        None
    }

    /// Insert a verified binary entry into Tier 0 in the public (`None`) scope, evicting LRU
    /// entries as needed.
    pub fn put(&self, key: StageMemoKey, bytes: Arc<Vec<u8>>) {
        self.put_scoped(None, key, bytes);
    }

    /// Insert a verified binary entry into Tier 0 keyed by `(project_scope, key)`, evicting LRU
    /// entries as needed (`cl-1416` / RB-3).
    pub fn put_scoped(
        &self,
        project_scope: Option<&str>,
        key: StageMemoKey,
        bytes: Arc<Vec<u8>>,
    ) {
        let cap = self.max_bytes.load(Ordering::Acquire);
        if cap == 0 || bytes.len() > cap {
            return;
        }
        let scoped_key = Tier0Key {
            project_scope: project_scope.map(str::to_owned),
            key,
        };
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.clock = guard.clock.saturating_add(1);
        let tick = guard.clock;
        let len = bytes.len();
        if let Some(prev) = guard.entries.insert(
            scoped_key,
            LruEntry {
                bytes,
                last_used: tick,
            },
        ) {
            guard.total_bytes = guard.total_bytes.saturating_sub(prev.bytes.len());
        }
        guard.total_bytes = guard.total_bytes.saturating_add(len);
        evict_to_cap(&mut guard, cap);
    }

    /// Evict every Tier-0 entry belonging to `project` (`cl-1416` / RB-3), returning the number of
    /// dropped entries.
    pub fn forget_project(&self, project: &str) -> usize {
        if project.is_empty() {
            return 0;
        }
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let doomed: Vec<Tier0Key> = guard
            .entries
            .keys()
            .filter(|k| k.project_scope.as_deref() == Some(project))
            .cloned()
            .collect();
        let mut dropped = 0usize;
        for k in doomed {
            if let Some(removed) = guard.entries.remove(&k) {
                guard.total_bytes = guard.total_bytes.saturating_sub(removed.bytes.len());
                dropped += 1;
            }
        }
        dropped
    }

    /// Returns `true` if Engine previously marked `(stage, numerics)` disputed.
    pub fn is_disputed(&self, stage: &str, numerics: &str) -> bool {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .disputed
            .contains(&(stage.to_owned(), numerics.to_owned()))
    }

    /// Record that Engine marked `(stage, numerics)` disputed; reuse stops for that scope.
    pub fn mark_disputed(&self, stage: &str, numerics: &str) {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.disputed.insert((stage.to_owned(), numerics.to_owned()));
    }

    /// Current cumulative bytes held in Tier 0 (primarily for tests & telemetry).
    pub fn total_bytes(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .total_bytes
    }

    /// Current entry count held in Tier 0 (primarily for tests & telemetry).
    pub fn len(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entries
            .len()
    }

    /// Returns `true` when Tier 0 holds zero entries.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

fn evict_to_cap(inner: &mut LruInner, cap: usize) {
    while inner.total_bytes > cap {
        let Some(victim) = inner
            .entries
            .iter()
            .min_by_key(|(_, entry)| entry.last_used)
            .map(|(k, _)| k.clone())
        else {
            inner.total_bytes = 0;
            break;
        };
        if let Some(removed) = inner.entries.remove(&victim) {
            inner.total_bytes = inner.total_bytes.saturating_sub(removed.bytes.len());
        }
    }
}

// ============================================================================
// Tier 1 Parent-IPC Transport (`StageMemoLookup` / `StageMemoStore`)
// ============================================================================

/// Parent-IPC transport sending `Request::StageMemoLookup` and `Request::StageMemoStore` frames
/// over `cozy-runtime`'s split IPC stream and awaiting demuxed `Answer` frames by `seq`.
pub(crate) struct StageMemoIpcTransport {
    sink: Arc<dyn FrameSink>,
    demux: Arc<AnswerDemux>,
    request_seq: Arc<AtomicU64>,
}

impl StageMemoIpcTransport {
    pub(crate) fn new(
        sink: Arc<dyn FrameSink>,
        demux: Arc<AnswerDemux>,
        request_seq: Arc<AtomicU64>,
    ) -> Self {
        Self {
            sink,
            demux,
            request_seq,
        }
    }

    fn next_seq(&self) -> u64 {
        self.request_seq.fetch_add(1, Ordering::Relaxed)
    }

    fn send_request(
        &self,
        mut req: serde_json::Map<String, Value>,
        cancel_flag: Option<&AtomicBool>,
    ) -> Option<Answer> {
        if cancel_flag.is_some_and(|f| f.load(Ordering::Acquire)) {
            return None;
        }
        let seq = self.next_seq();
        let rx = self.demux.register(seq)?;
        req.insert("event".into(), json!("request"));
        req.insert("seq".into(), json!(seq));
        if let Err(err) = self.sink.send_frame(&Value::Object(req)) {
            self.demux.cancel_waiter(seq);
            tracing::debug!(error = %err, "stage memo IPC frame send failed; continuing as miss");
            return None;
        }
        loop {
            if cancel_flag.is_some_and(|f| f.load(Ordering::Acquire)) {
                self.demux.cancel_waiter(seq);
                return None;
            }
            match rx.recv_timeout(IPC_POLL_INTERVAL) {
                Ok(ans) => return Some(ans),
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => return None,
            }
        }
    }

    fn lookup(
        &self,
        key_hex: &str,
        stage: &str,
        numerics: &str,
        cancel_flag: Option<&AtomicBool>,
    ) -> Option<Answer> {
        let mut req = serde_json::Map::new();
        req.insert("kind".into(), json!("stage_memo_lookup"));
        req.insert("key".into(), json!(key_hex));
        req.insert("stage".into(), json!(stage));
        req.insert("numerics".into(), json!(numerics));
        self.send_request(req, cancel_flag)
    }

    #[allow(clippy::too_many_arguments)]
    fn store(
        &self,
        key_hex: &str,
        stage: &str,
        numerics: &str,
        local: &str,
        sha256: &str,
        length: u64,
        cost_ms: f64,
        reason: &str,
        cancel_flag: Option<&AtomicBool>,
    ) -> Option<Answer> {
        let mut req = serde_json::Map::new();
        req.insert("kind".into(), json!("stage_memo_store"));
        req.insert("key".into(), json!(key_hex));
        req.insert("stage".into(), json!(stage));
        req.insert("numerics".into(), json!(numerics));
        if !local.is_empty() {
            req.insert("local".into(), json!(local));
        }
        if !sha256.is_empty() {
            req.insert("sha256".into(), json!(sha256));
        }
        if length > 0 {
            req.insert("length".into(), json!(length));
        }
        if cost_ms > 0.0 {
            req.insert("cost_ms".into(), json!(cost_ms));
        }
        if !reason.is_empty() {
            req.insert("reason".into(), json!(reason));
        }
        self.send_request(req, cancel_flag)
    }
}

// ============================================================================
// Per-Invoke StageMemoClient & RAII Claim Settlement Guard
// ============================================================================

/// Per-invoke stage memoization client combining Tier 0 (process-wide host-RAM LRU) and Tier 1
/// (Engine machine disk store via `StageMemoLookup` / `StageMemoStore`).
pub struct StageMemoClient {
    cache: Arc<StageMemoCache>,
    ipc: Option<Arc<StageMemoIpcTransport>>,
    spool_dir: Option<PathBuf>,
    entry_bytes: u64,
    numerics: String,
    project_scope: Option<String>,
    cancel_flag: Option<Arc<AtomicBool>>,
    spool_file_seq: AtomicU64,
}

impl StageMemoClient {
    /// Construct a per-invoke [`StageMemoClient`] attached to the process Tier 0 cache and
    /// optionally to Engine's Tier 1 IPC transport + invoke spool directory.
    pub(crate) fn for_invoke(
        cache: Arc<StageMemoCache>,
        ipc: Option<Arc<StageMemoIpcTransport>>,
        spool_dir: Option<PathBuf>,
        settings: Option<MemoSettings>,
        numerics: String,
        cancel_flag: Option<Arc<AtomicBool>>,
    ) -> Self {
        let entry_bytes = settings.map_or(0, |s| s.entry_bytes);
        Self {
            cache,
            ipc,
            spool_dir,
            entry_bytes,
            numerics,
            project_scope: None,
            cancel_flag,
            spool_file_seq: AtomicU64::new(1),
        }
    }

    /// Scope Tier-0 lookups and inserts to an encrypted/private project (`cl-1416` / RB-3).
    pub(crate) fn with_project_scope(mut self, project_scope: Option<String>) -> Self {
        self.project_scope = project_scope.filter(|s| !s.is_empty());
        self
    }

    /// Construct a Tier 0–only client (no Engine IPC) useful in standalone/unit tests.
    pub fn tier0_only(cache: Arc<StageMemoCache>, numerics: impl Into<String>) -> Self {
        Self {
            cache,
            ipc: None,
            spool_dir: None,
            entry_bytes: 0,
            numerics: numerics.into(),
            project_scope: None,
            cancel_flag: None,
            spool_file_seq: AtomicU64::new(1),
        }
    }

    /// Look up BF16 hidden states in Tier 0 -> Tier 1 before invoking `cozy-llama`.
    ///
    /// On a hit, returns `(Some(hs), noop_guard)` without touching VRAM or `cozy-llama`.
    /// On a miss, returns `(None, pending_guard)` which MUST be committed via
    /// [`StageMemoPendingStore::commit_bf16`] (or dropped to release any Engine claim cleanly).
    pub fn lookup_or_claim_bf16(
        self: &Arc<Self>,
        config: &LlmClientConfig,
        query: &LlmHiddenStateQuery,
    ) -> (Option<ExtractedHiddenStates>, StageMemoPendingStore) {
        let stage = STAGE_LLM_HIDDEN_STATES_BF16;
        let (raw, pending) = self.lookup_or_claim_raw(stage, config, query);
        let Some(bytes) = raw else {
            return (None, pending);
        };
        match decode_hidden_states_bf16(&pending.key, &bytes) {
            Ok(hs) => (Some(hs), StageMemoPendingStore::noop(pending.key)),
            Err(err) => {
                tracing::warn!(
                    key = %pending.key,
                    error = %err,
                    "ignoring corrupted stage memo BF16 entry"
                );
                (None, pending)
            }
        }
    }

    /// Look up F32 hidden states in Tier 0 -> Tier 1 before invoking `cozy-llama`.
    pub fn lookup_or_claim_f32(
        self: &Arc<Self>,
        config: &LlmClientConfig,
        query: &LlmHiddenStateQuery,
    ) -> (Option<ExtractedHiddenStatesF32>, StageMemoPendingStore) {
        let stage = STAGE_LLM_HIDDEN_STATES_F32;
        let (raw, pending) = self.lookup_or_claim_raw(stage, config, query);
        let Some(bytes) = raw else {
            return (None, pending);
        };
        match decode_hidden_states_f32(&pending.key, &bytes) {
            Ok(hs) => (Some(hs), StageMemoPendingStore::noop(pending.key)),
            Err(err) => {
                tracing::warn!(
                    key = %pending.key,
                    error = %err,
                    "ignoring corrupted stage memo F32 entry"
                );
                (None, pending)
            }
        }
    }

    fn lookup_or_claim_raw(
        self: &Arc<Self>,
        stage: &'static str,
        config: &LlmClientConfig,
        query: &LlmHiddenStateQuery,
    ) -> (Option<Arc<Vec<u8>>>, StageMemoPendingStore) {
        let key = StageMemoKey::for_llm_hidden_states(stage, &self.numerics, config, query);
        if self.cache.is_disputed(stage, &self.numerics) {
            return (None, StageMemoPendingStore::noop(key));
        }

        // Tier 0: in-process host-RAM LRU (0 ms, zero IPC), isolated by `project_scope`.
        if let Some(bytes) = self.cache.get_scoped(self.project_scope.as_deref(), &key) {
            tracing::info!(
                key = %key,
                stage,
                bytes = bytes.len(),
                "stage memo hit (tier0): skipping text-encoder VRAM relief and cozy-llama RPC"
            );
            return (Some(bytes), StageMemoPendingStore::noop(key));
        }

        let started_at = Instant::now();

        // Tier 1: Engine machine disk store via `StageMemoLookup`.
        let mut claimed = false;
        if self.entry_bytes > 0
            && self.spool_dir.is_some()
            && let Some(ipc) = self.ipc.as_ref()
        {
            let key_hex = key.to_hex();
            if let Some(answer) =
                ipc.lookup(&key_hex, stage, &self.numerics, self.cancel_flag.as_deref())
                && answer.ok
            {
                if answer.disputed {
                    self.cache.mark_disputed(stage, &self.numerics);
                    return (None, StageMemoPendingStore::noop(key));
                }
                if !answer.local.is_empty() {
                    let local_path = PathBuf::from(&answer.local);
                    let read_res = fs::read(&local_path);
                    let _ = fs::remove_file(&local_path);
                    if let Ok(raw) = read_res {
                        let arc = Arc::new(raw);
                        self.cache
                            .put_scoped(self.project_scope.as_deref(), key, Arc::clone(&arc));
                        tracing::info!(
                            key = %key,
                            stage,
                            bytes = arc.len(),
                            saved_cost_ms = answer.cost_ms,
                            "stage memo hit (tier1): skipping text-encoder VRAM relief and cozy-llama RPC"
                        );
                        return (Some(arc), StageMemoPendingStore::noop(key));
                    }
                } else {
                    // Engine recorded a miss and claimed `key` for this run.
                    claimed = true;
                }
            }
        }

        (
            None,
            StageMemoPendingStore {
                client: Some(Arc::clone(self)),
                key,
                stage,
                claimed,
                settled: false,
                started_at,
            },
        )
    }

    fn settle_store(
        &self,
        key: &StageMemoKey,
        stage: &'static str,
        raw: Option<&[u8]>,
        cost_ms: f64,
        reason: &str,
    ) {
        let Some(ipc) = self.ipc.as_ref() else {
            return;
        };
        let key_hex = key.to_hex();
        if let (Some(bytes), Some(spool_dir)) = (raw, self.spool_dir.as_ref())
            && !bytes.is_empty()
            && (bytes.len() as u64) <= self.entry_bytes
        {
            if !spool_dir.exists() {
                let _ = fs::create_dir_all(spool_dir);
            }
            let file_seq = self.spool_file_seq.fetch_add(1, Ordering::Relaxed);
            let temp_path = spool_dir.join(format!(
                "stage-memo-{}-{}-{file_seq}.bin",
                &key_hex[..16],
                std::process::id()
            ));
            if fs::write(&temp_path, bytes).is_ok() {
                let sha = sha256_hex_digest(bytes);
                let local_str = temp_path.to_string_lossy().into_owned();
                let answer = ipc.store(
                    &key_hex,
                    stage,
                    &self.numerics,
                    &local_str,
                    &sha,
                    bytes.len() as u64,
                    cost_ms,
                    "",
                    self.cancel_flag.as_deref(),
                );
                let _ = fs::remove_file(&temp_path);
                if let Some(ans) = answer {
                    if ans.disputed {
                        self.cache.mark_disputed(stage, &self.numerics);
                    }
                    tracing::debug!(
                        key = %key,
                        stage,
                        bytes = bytes.len(),
                        stored = ans.stored,
                        reason = %ans.reason,
                        "stage memo tier1 store settled"
                    );
                }
                return;
            }
        }

        // Release any Engine claim without writing an entry (too large, non-finite, or failed).
        let effective_reason = if !reason.is_empty() {
            reason
        } else if raw.is_some_and(|b| (b.len() as u64) > self.entry_bytes) {
            "too_large"
        } else {
            "declined"
        };
        if let Some(ans) = ipc.store(
            &key_hex,
            stage,
            &self.numerics,
            "",
            "",
            0,
            0.0,
            effective_reason,
            // Always allow claim settlement even if the invoke was cancelled.
            None,
        ) && ans.disputed
        {
            self.cache.mark_disputed(stage, &self.numerics);
        }
    }
}

/// RAII handle returned on a stage memo miss; commits the computed hidden states to Tier 0 + Tier 1
/// or automatically releases Engine's in-flight claim on drop (error / cancel / panic).
pub struct StageMemoPendingStore {
    client: Option<Arc<StageMemoClient>>,
    key: StageMemoKey,
    stage: &'static str,
    claimed: bool,
    settled: bool,
    started_at: Instant,
}

impl StageMemoPendingStore {
    fn noop(key: StageMemoKey) -> Self {
        Self {
            client: None,
            key,
            stage: "",
            claimed: false,
            settled: true,
            started_at: Instant::now(),
        }
    }

    /// Store computed BF16 hidden states into Tier 0 and (if within `entry_bytes`) Engine Tier 1.
    pub fn commit_bf16(mut self, hs: &ExtractedHiddenStates) {
        let Some(client) = self.client.take() else {
            self.settled = true;
            return;
        };
        let cost_ms = self.started_at.elapsed().as_secs_f64() * 1000.0;
        match encode_hidden_states_bf16(&self.key, hs) {
            Ok(bytes) => {
                let arc = Arc::new(bytes);
                client.cache.put_scoped(
                    client.project_scope.as_deref(),
                    self.key,
                    Arc::clone(&arc),
                );
                if self.claimed || (client.entry_bytes > 0 && (arc.len() as u64) <= client.entry_bytes)
                {
                    client.settle_store(&self.key, self.stage, Some(arc.as_slice()), cost_ms, "");
                }
            }
            Err(err) => {
                tracing::debug!(
                    key = %self.key,
                    error = %err,
                    "skipping stage memo store for BF16 hidden states"
                );
                if self.claimed {
                    client.settle_store(&self.key, self.stage, None, 0.0, "non_finite");
                }
            }
        }
        self.settled = true;
    }

    /// Store computed F32 hidden states into Tier 0 and (if within `entry_bytes`) Engine Tier 1.
    pub fn commit_f32(mut self, hs: &ExtractedHiddenStatesF32) {
        let Some(client) = self.client.take() else {
            self.settled = true;
            return;
        };
        let cost_ms = self.started_at.elapsed().as_secs_f64() * 1000.0;
        match encode_hidden_states_f32(&self.key, hs) {
            Ok(bytes) => {
                let arc = Arc::new(bytes);
                client.cache.put_scoped(
                    client.project_scope.as_deref(),
                    self.key,
                    Arc::clone(&arc),
                );
                if self.claimed || (client.entry_bytes > 0 && (arc.len() as u64) <= client.entry_bytes)
                {
                    client.settle_store(&self.key, self.stage, Some(arc.as_slice()), cost_ms, "");
                }
            }
            Err(err) => {
                tracing::debug!(
                    key = %self.key,
                    error = %err,
                    "skipping stage memo store for F32 hidden states"
                );
                if self.claimed {
                    client.settle_store(&self.key, self.stage, None, 0.0, "non_finite");
                }
            }
        }
        self.settled = true;
    }
}

impl Drop for StageMemoPendingStore {
    fn drop(&mut self) {
        if self.claimed
            && !self.settled
            && let Some(client) = self.client.take()
        {
            client.settle_store(&self.key, self.stage, None, 0.0, "failed");
        }
    }
}

/// Optional per-invoke [`StageMemoClient`] carried on [`LlmClientConfig`] (mirrors [`crate::llm_client::CancelFlag`]
/// and [`crate::llm_client::ModelNeedRelay`]).
#[derive(Clone, Default)]
pub struct StageMemoHandle(pub Option<Arc<StageMemoClient>>);

impl fmt::Debug for StageMemoHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.0 {
            Some(_) => f.write_str("StageMemoHandle(Some(..))"),
            None => f.write_str("StageMemoHandle(None)"),
        }
    }
}

impl PartialEq for StageMemoHandle {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

impl Eq for StageMemoHandle {}

// ============================================================================
// Hashing & Binary Cursor Helpers
// ============================================================================

/// Shared canonical LLM query hasher used by both [`StageMemoKey`] and [`crate::pre_encode::PreEncodeKey`]
/// (`cr-378` RT-14).
///
/// Deterministically commits to the exact TE model identity (`model_snapshot`, `model_store`,
/// `model_component`, `weights_fingerprint`, `lora_snapshot`, `lora_store`, `lora_component`,
/// `construction`, and `endpoint`) AND every wire-affecting field of [`LlmHiddenStateQuery`],
/// while excluding transport/placement fields (`devices`, `cancel_flag`, `expected_hidden_dim`,
/// `shared_daemon_*`).
pub(crate) fn hash_llm_query_key(
    h: &mut Sha256,
    config: &LlmClientConfig,
    query: &LlmHiddenStateQuery,
    always_hash_endpoint: bool,
) {
    // Model / revision / component / weights / LoRA identity.
    hash_opt_str(
        h,
        config
            .model_snapshot
            .as_ref()
            .map(|p| p.to_string_lossy())
            .as_deref(),
    );
    hash_opt_str(
        h,
        config
            .model_store
            .as_ref()
            .map(|p| p.to_string_lossy())
            .as_deref(),
    );
    hash_opt_str(h, config.model_component.as_deref());
    hash_opt_str(h, config.weights_fingerprint.as_deref());
    hash_opt_str(
        h,
        config
            .lora_snapshot
            .as_ref()
            .map(|p| p.to_string_lossy())
            .as_deref(),
    );
    hash_opt_str(
        h,
        config
            .lora_store
            .as_ref()
            .map(|p| p.to_string_lossy())
            .as_deref(),
    );
    hash_opt_str(h, config.lora_component.as_deref());
    hash_str(h, &config.construction);
    if always_hash_endpoint || config.model_snapshot.is_none() {
        hash_opt_str(
            h,
            config
                .endpoint
                .as_ref()
                .map(|p| p.to_string_lossy())
                .as_deref(),
        );
    } else {
        hash_opt_str(h, None);
    }

    // Full wire-affecting query parameters.
    hash_str(h, &query.prompt);
    hash_u64(h, query.layers.len() as u64);
    for &layer in &query.layers {
        hash_u64(h, layer as u64);
    }
    hash_opt_u64(h, query.gemma4_all_layers.map(|v| v as u64));
    hash_opt_str(h, query.packing.as_deref());
    hash_bool(h, query.hf_hidden_state_index);
    hash_bool(h, query.include_final_norm);
    hash_bool(h, query.pre_final_norm);
    hash_bool(h, query.concat_layers);
    hash_bool(h, query.add_special_tokens);
    hash_bool(h, query.parse_special);
    hash_opt_str(h, query.qwen3vl_mode.map(|m| m.as_str()));

    hash_u64(h, query.references.len() as u64);
    for r in &query.references {
        hash_ref_media(h, r);
    }

    hash_opt_u64(h, query.pad_multiple.map(|v| v as u64));
    hash_opt_u64(h, query.max_length.map(|v| v as u64));
    hash_u64(h, query.drop_idx as u64);
    hash_bool(h, query.return_image_pad_mask);
    hash_opt_str(h, query.dtype.as_deref());
    hash_opt_u64(h, query.max_layer.map(|v| v as u64));

    hash_u64(h, query.images.len() as u64);
    for img in &query.images {
        hash_rgb_image(h, img);
    }
}

pub(crate) fn hash_u64(h: &mut Sha256, v: u64) {
    h.update(&v.to_le_bytes());
}

fn hash_bool(h: &mut Sha256, v: bool) {
    h.update(&[u8::from(v)]);
}

pub(crate) fn hash_bytes(h: &mut Sha256, bytes: &[u8]) {
    hash_u64(h, bytes.len() as u64);
    h.update(bytes);
}

pub(crate) fn hash_str(h: &mut Sha256, s: &str) {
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

pub(crate) fn hash_opt_u64(h: &mut Sha256, opt: Option<u64>) {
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

fn push_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn push_u64(buf: &mut Vec<u8>, v: u64) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn push_str(buf: &mut Vec<u8>, s: &str) -> Result<()> {
    let len = u32::try_from(s.len())
        .map_err(|_| Error::Config("stage memo string length overflow".into()))?;
    push_u32(buf, len);
    buf.extend_from_slice(s.as_bytes());
    Ok(())
}

fn push_bytes(buf: &mut Vec<u8>, bytes: &[u8]) {
    push_u64(buf, bytes.len() as u64);
    buf.extend_from_slice(bytes);
}

struct ByteCursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteCursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn read_exact(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| Error::Config("stage memo cursor overflow".into()))?;
        if end > self.data.len() {
            return Err(Error::Config("stage memo entry truncated body".into()));
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8> {
        Ok(self.read_exact(1)?[0])
    }

    fn read_u32(&mut self) -> Result<u32> {
        let b = self.read_exact(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64(&mut self) -> Result<u64> {
        let b = self.read_exact(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_usize(&mut self) -> Result<usize> {
        let v = self.read_u64()?;
        usize::try_from(v).map_err(|_| Error::Config("stage memo usize overflow".into()))
    }

    fn read_str(&mut self) -> Result<String> {
        let len = self.read_u32()? as usize;
        let bytes = self.read_exact(len)?;
        std::str::from_utf8(bytes)
            .map(str::to_owned)
            .map_err(|_| Error::Config("stage memo invalid UTF-8 string".into()))
    }

    fn read_bytes(&mut self) -> Result<&'a [u8]> {
        let len = self.read_usize()?;
        self.read_exact(len)
    }

    fn finish(self) -> Result<()> {
        if self.pos != self.data.len() {
            return Err(Error::Config("stage memo trailing garbage bytes".into()));
        }
        Ok(())
    }
}

/// Derive a deterministic runtime numerics tag for `cozy-llama` hidden-state extraction so entries
/// are never shared across different backend families (CUDA vs Metal vs CPU), GPU SM targets, or
/// Cozy/cozy-llama builds (`cr-378` RT-14).
pub fn llm_numerics_tag(devices: &str, target_arch: &str) -> String {
    let lower = devices.trim().to_ascii_lowercase();
    let backend = if lower.is_empty() || lower == "cpu" {
        "cpu"
    } else if lower.starts_with("metal") {
        "metal"
    } else {
        "cuda"
    };
    format!("cozy-llama:{backend}:{target_arch}:{}", api::VERSION)
}

/// Verify an optional `expected_hidden_dim` on a memoized [`ExtractedHiddenStates`] hit.
pub(crate) fn check_memo_hidden_dim(
    hs: &ExtractedHiddenStates,
    expected_hidden_dim: Option<usize>,
) -> Result<()> {
    if let Some(expected) = expected_hidden_dim
        && hs.hidden_dim != expected
    {
        return Err(Error::Config(format!(
            "memoized hidden_states hidden_dim ({}) != expected ({expected})",
            hs.hidden_dim
        )));
    }
    Ok(())
}

/// Verify an optional `expected_hidden_dim` on a memoized [`ExtractedHiddenStatesF32`] hit.
pub(crate) fn check_memo_hidden_dim_f32(
    hs: &ExtractedHiddenStatesF32,
    expected_hidden_dim: Option<usize>,
) -> Result<()> {
    if let Some(expected) = expected_hidden_dim
        && hs.hidden_dim != expected
    {
        return Err(Error::Config(format!(
            "memoized F32 hidden_states hidden_dim ({}) != expected ({expected})",
            hs.hidden_dim
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm_client::{Flux2EncoderProfile, Qwen3VlMode};
    use strassen::diffusion::f32_to_bf16_bits;

    fn sample_bf16_hs(seq_len: usize, hidden_dim: usize, offset: f32) -> ExtractedHiddenStates {
        let mut hidden_states_bf16 = Vec::with_capacity(seq_len * hidden_dim * 2);
        for i in 0..(seq_len * hidden_dim) {
            let v = offset + (i as f32) * 0.0625;
            hidden_states_bf16.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
        }
        ExtractedHiddenStates {
            hidden_states_bf16,
            seq_len,
            hidden_dim,
            token_tags: (0..seq_len).map(|i| u8::from(i % 2 == 0)).collect(),
            attention_mask: Some((0..seq_len).map(|i| u8::from(i < seq_len - 1)).collect()),
            image_pad_mask: Some((0..seq_len).map(|i| i == 1).collect()),
            captured_layers: vec!["l_out-9".into(), "l_out-19".into(), "l_out-29".into()],
        }
    }

    fn sample_f32_hs(seq_len: usize, hidden_dim: usize, offset: f32) -> ExtractedHiddenStatesF32 {
        ExtractedHiddenStatesF32 {
            data_f32: (0..(seq_len * hidden_dim))
                .map(|i| offset + (i as f32) * 0.125)
                .collect(),
            seq_len,
            hidden_dim,
            captured_layers: vec!["l_out-4".into(), "l_out-34".into()],
        }
    }

    #[test]
    fn stage_memo_key_is_sensitive_to_every_prompt_model_reference_and_param_axis() {
        let base_cfg = LlmClientConfig {
            model_snapshot: Some(PathBuf::from("sha256:aaaa1111")),
            model_store: Some(PathBuf::from("/store")),
            model_component: Some("text_encoder".into()),
            weights_fingerprint: Some("fp-v1".into()),
            construction: "llm-w-aaaa".into(),
            devices: "cuda:0".into(),
            ..LlmClientConfig::default()
        };
        let base_q = LlmHiddenStateQuery::flux2("red fox in snow", Flux2EncoderProfile::Dev);
        let base_key = StageMemoKey::for_llm_hidden_states(
            STAGE_LLM_HIDDEN_STATES_BF16,
            "cozy-llama:cuda:sm_120",
            &base_cfg,
            &base_q,
        );

        // Key hex satisfies Engine's `16..=128` ASCII alphanumeric constraint.
        let hex = base_key.to_hex();
        assert_eq!(hex.len(), 64);
        assert!(hex.bytes().all(|b| b.is_ascii_alphanumeric()));

        // Transport-only differences (GPU ordinal, expected_hidden_dim) MUST produce the same key.
        let mut same_cfg = base_cfg.clone();
        same_cfg.devices = "cuda:1".into();
        same_cfg.shared_daemon_max_loaded = Some(4);
        let mut same_q = base_q.clone();
        same_q.expected_hidden_dim = None;
        assert_eq!(
            base_key,
            StageMemoKey::for_llm_hidden_states(
                STAGE_LLM_HIDDEN_STATES_BF16,
                "cozy-llama:cuda:sm_120",
                &same_cfg,
                &same_q,
            )
        );

        // 1. Different prompt.
        let q_upsampled = LlmHiddenStateQuery::flux2(
            "A vivid close-up of a red fox standing in fresh powder snow at dawn",
            Flux2EncoderProfile::Dev,
        );
        assert_ne!(
            base_key,
            StageMemoKey::for_llm_hidden_states(
                STAGE_LLM_HIDDEN_STATES_BF16,
                "cozy-llama:cuda:sm_120",
                &base_cfg,
                &q_upsampled,
            )
        );

        // 2. Different model snapshot / revision / weights fingerprint / LoRA.
        let mut cfg_rev = base_cfg.clone();
        cfg_rev.model_snapshot = Some(PathBuf::from("sha256:bbbb2222"));
        assert_ne!(
            base_key,
            StageMemoKey::for_llm_hidden_states(
                STAGE_LLM_HIDDEN_STATES_BF16,
                "cozy-llama:cuda:sm_120",
                &cfg_rev,
                &base_q,
            )
        );
        let mut cfg_lora = base_cfg.clone();
        cfg_lora.lora_snapshot = Some(PathBuf::from("sha256:lora9999"));
        assert_ne!(
            base_key,
            StageMemoKey::for_llm_hidden_states(
                STAGE_LLM_HIDDEN_STATES_BF16,
                "cozy-llama:cuda:sm_120",
                &cfg_lora,
                &base_q,
            )
        );

        // 3. Different stage kind or numerics scope.
        assert_ne!(
            base_key,
            StageMemoKey::for_llm_hidden_states(
                STAGE_LLM_HIDDEN_STATES_F32,
                "cozy-llama:cuda:sm_120",
                &base_cfg,
                &base_q,
            )
        );
        assert_ne!(
            base_key,
            StageMemoKey::for_llm_hidden_states(
                STAGE_LLM_HIDDEN_STATES_BF16,
                "cozy-llama:cuda:sm_90",
                &base_cfg,
                &base_q,
            )
        );

        // 4. Different reference image bytes / dimensions / inline images.
        let img_a = LlmRgbImage::new(2, 2, vec![10; 12]).unwrap();
        let img_b = LlmRgbImage::new(2, 2, vec![11; 12]).unwrap();
        let q_ref_a = LlmHiddenStateQuery::minimax_h3_qwen3_vl(
            "edit sky",
            Qwen3VlMode::Ref2va,
            vec![LlmRefMedia::Image(img_a.clone())],
            Some(5120),
        );
        let q_ref_b = LlmHiddenStateQuery::minimax_h3_qwen3_vl(
            "edit sky",
            Qwen3VlMode::Ref2va,
            vec![LlmRefMedia::Image(img_b.clone())],
            Some(5120),
        );
        assert_ne!(
            StageMemoKey::for_llm_hidden_states(
                STAGE_LLM_HIDDEN_STATES_BF16,
                "cozy-llama:cuda:sm_120",
                &base_cfg,
                &q_ref_a,
            ),
            StageMemoKey::for_llm_hidden_states(
                STAGE_LLM_HIDDEN_STATES_BF16,
                "cozy-llama:cuda:sm_120",
                &base_cfg,
                &q_ref_b,
            )
        );

        let q_inline_a = LlmHiddenStateQuery::fibo2("portrait", vec![img_a], Some(15 * 2560));
        let q_inline_b = LlmHiddenStateQuery::fibo2("portrait", vec![img_b], Some(15 * 2560));
        assert_ne!(
            StageMemoKey::for_llm_hidden_states(
                STAGE_LLM_HIDDEN_STATES_F32,
                "cozy-llama:cuda:sm_120",
                &base_cfg,
                &q_inline_a,
            ),
            StageMemoKey::for_llm_hidden_states(
                STAGE_LLM_HIDDEN_STATES_F32,
                "cozy-llama:cuda:sm_120",
                &base_cfg,
                &q_inline_b,
            )
        );

        // 5. Different max_layer / layers / drop_idx.
        let mut q_ml = base_q.clone();
        q_ml.max_layer = Some(29);
        assert_ne!(
            base_key,
            StageMemoKey::for_llm_hidden_states(
                STAGE_LLM_HIDDEN_STATES_BF16,
                "cozy-llama:cuda:sm_120",
                &base_cfg,
                &q_ml,
            )
        );
    }

    #[test]
    fn binary_round_trip_verifies_key_checksum_and_finiteness() {
        let cfg = LlmClientConfig::default();
        let q1 = LlmHiddenStateQuery::flux2("sunset", Flux2EncoderProfile::Klein4B);
        let q2 = LlmHiddenStateQuery::flux2("sunrise", Flux2EncoderProfile::Klein4B);
        let k1 = StageMemoKey::for_llm_hidden_states(STAGE_LLM_HIDDEN_STATES_BF16, "n", &cfg, &q1);
        let k2 = StageMemoKey::for_llm_hidden_states(STAGE_LLM_HIDDEN_STATES_BF16, "n", &cfg, &q2);

        let hs = sample_bf16_hs(4, 8, -1.5);
        let raw = encode_hidden_states_bf16(&k1, &hs).expect("encode bf16");
        let decoded = decode_hidden_states_bf16(&k1, &raw).expect("decode bf16");
        assert_eq!(decoded, hs);

        // Wrong key or flipped bit or truncated buffer must fail loudly.
        assert!(decode_hidden_states_bf16(&k2, &raw).is_err());
        let mut corrupted = raw.clone();
        *corrupted.last_mut().unwrap() ^= 0x01;
        assert!(decode_hidden_states_bf16(&k1, &corrupted).is_err());
        assert!(decode_hidden_states_bf16(&k1, &raw[..raw.len() - 3]).is_err());

        // Non-finite BF16 (NaN) must be refused on encode.
        let mut nan_hs = hs.clone();
        let nan_bits = 0x7fc0u16.to_le_bytes();
        nan_hs.hidden_states_bf16[0] = nan_bits[0];
        nan_hs.hidden_states_bf16[1] = nan_bits[1];
        assert!(encode_hidden_states_bf16(&k1, &nan_hs).is_err());

        // F32 round-trip + Inf refusal.
        let kf = StageMemoKey::for_llm_hidden_states(STAGE_LLM_HIDDEN_STATES_F32, "n", &cfg, &q1);
        let f32_hs = sample_f32_hs(3, 6, 0.25);
        let raw_f32 = encode_hidden_states_f32(&kf, &f32_hs).expect("encode f32");
        let dec_f32 = decode_hidden_states_f32(&kf, &raw_f32).expect("decode f32");
        assert_eq!(dec_f32, f32_hs);
        assert!(decode_hidden_states_bf16(&kf, &raw_f32).is_err());

        let mut inf_hs = f32_hs.clone();
        inf_hs.data_f32[2] = f32::INFINITY;
        assert!(encode_hidden_states_f32(&kf, &inf_hs).is_err());
    }

    #[test]
    fn tier0_lru_evicts_oldest_entries_and_honors_zero_cap() {
        let cfg = LlmClientConfig::default();
        let hs = sample_bf16_hs(4, 16, 0.0);
        let k1 = StageMemoKey::for_llm_hidden_states(
            STAGE_LLM_HIDDEN_STATES_BF16,
            "n",
            &cfg,
            &LlmHiddenStateQuery::anima_qwen3("a", Some(16)),
        );
        let k2 = StageMemoKey::for_llm_hidden_states(
            STAGE_LLM_HIDDEN_STATES_BF16,
            "n",
            &cfg,
            &LlmHiddenStateQuery::anima_qwen3("b", Some(16)),
        );
        let k3 = StageMemoKey::for_llm_hidden_states(
            STAGE_LLM_HIDDEN_STATES_BF16,
            "n",
            &cfg,
            &LlmHiddenStateQuery::anima_qwen3("c", Some(16)),
        );
        let b1 = Arc::new(encode_hidden_states_bf16(&k1, &hs).unwrap());
        let b2 = Arc::new(encode_hidden_states_bf16(&k2, &hs).unwrap());
        let b3 = Arc::new(encode_hidden_states_bf16(&k3, &hs).unwrap());

        let cache = StageMemoCache::with_max_bytes(b1.len() * 2 + 16);
        cache.put(k1, Arc::clone(&b1));
        cache.put(k2, Arc::clone(&b2));
        // Touch k1 so k2 becomes the LRU victim.
        assert!(cache.get(&k1).is_some());
        cache.put(k3, Arc::clone(&b3));

        assert!(cache.get(&k1).is_some());
        assert!(cache.get(&k2).is_none(), "LRU entry k2 must be evicted");
        assert!(cache.get(&k3).is_some());

        // `process_bytes = 0` disables Tier 0 and evicts all retained entries.
        cache.configure(Some(MemoSettings {
            process_bytes: 0,
            entry_bytes: 0,
        }));
        assert!(cache.is_empty());
        cache.put(k1, b1);
        assert!(cache.is_empty());
    }

    struct MockMemoEngineSink {
        demux: Arc<AnswerDemux>,
        spool_dir: PathBuf,
        entry_bytes: u64,
        store: Mutex<HashMap<String, Vec<u8>>>,
        recorded: Mutex<Vec<Value>>,
    }

    impl FrameSink for MockMemoEngineSink {
        fn send_frame(&self, value: &Value) -> std::io::Result<()> {
            self.recorded.lock().unwrap().push(value.clone());
            let seq = value["seq"].as_u64().unwrap();
            let kind = value["kind"].as_str().unwrap_or("");
            let key = value["key"].as_str().unwrap_or("").to_owned();
            let mut ans = Answer {
                event: "answer".into(),
                seq,
                ok: true,
                ..Answer::default()
            };
            match kind {
                "stage_memo_lookup" => {
                    if let Some(bytes) = self.store.lock().unwrap().get(&key).cloned() {
                        let out = self.spool_dir.join(format!("engine-hit-{seq}.bin"));
                        fs::write(&out, &bytes)?;
                        ans.local = out.to_string_lossy().into_owned();
                        ans.cost_ms = 42.5;
                    }
                }
                "stage_memo_store" => {
                    let local = value.get("local").and_then(Value::as_str).unwrap_or("");
                    let len = value.get("length").and_then(Value::as_u64).unwrap_or(0);
                    if local.is_empty() {
                        ans.stored = false;
                        ans.reason = "declined".into();
                    } else if len > self.entry_bytes {
                        ans.stored = false;
                        ans.reason = "too_large".into();
                    } else {
                        let bytes = fs::read(local)?;
                        self.store.lock().unwrap().insert(key, bytes);
                        ans.stored = true;
                    }
                }
                _ => {
                    ans.ok = false;
                }
            }
            self.demux.deliver(ans);
            Ok(())
        }
    }

    #[test]
    fn tier1_ipc_round_trip_persists_across_fresh_tier0_and_settles_claims_on_drop() {
        let dir = tempfile::tempdir().unwrap();
        let demux = Arc::new(AnswerDemux::new(None));
        let seq = Arc::new(AtomicU64::new(1));
        let mock = Arc::new(MockMemoEngineSink {
            demux: Arc::clone(&demux),
            spool_dir: dir.path().to_path_buf(),
            entry_bytes: 512 * 1024,
            store: Mutex::new(HashMap::new()),
            recorded: Mutex::new(Vec::new()),
        });
        let ipc = Arc::new(StageMemoIpcTransport::new(
            Arc::clone(&mock) as Arc<dyn FrameSink>,
            Arc::clone(&demux),
            Arc::clone(&seq),
        ));
        let settings = Some(MemoSettings {
            process_bytes: -1,
            entry_bytes: 512 * 1024,
        });

        let cfg = LlmClientConfig {
            model_snapshot: Some(PathBuf::from("sha256:1234abcd")),
            model_component: Some("text_encoder".into()),
            ..LlmClientConfig::default()
        };
        let q = LlmHiddenStateQuery::anima_qwen3("lantern glow", Some(8));
        let hs = sample_bf16_hs(4, 8, 1.0);

        // Run 1: Tier 0 + Tier 1 miss -> commit stores into both Tier 0 and Engine Tier 1.
        let client1 = Arc::new(StageMemoClient::for_invoke(
            StageMemoCache::new(),
            Some(Arc::clone(&ipc)),
            Some(dir.path().to_path_buf()),
            settings,
            "cozy-llama:cuda:sm_120".into(),
            None,
        ));
        let (hit1, pending1) = client1.lookup_or_claim_bf16(&cfg, &q);
        assert!(hit1.is_none());
        pending1.commit_bf16(&hs);

        // Run 2 (fresh Tier 0 cache, simulating a new worker process): Tier 1 HIT over IPC!
        let client2 = Arc::new(StageMemoClient::for_invoke(
            StageMemoCache::new(),
            Some(Arc::clone(&ipc)),
            Some(dir.path().to_path_buf()),
            settings,
            "cozy-llama:cuda:sm_120".into(),
            None,
        ));
        let (hit2, _pending2) = client2.lookup_or_claim_bf16(&cfg, &q);
        assert_eq!(hit2.as_ref(), Some(&hs));

        // Run 3: Uncommitted miss dropped (simulating compute error/cancel) MUST send
        // `stage_memo_store` with `reason = "failed"` to settle Engine's claim!
        let q_fail = LlmHiddenStateQuery::anima_qwen3("will fail", Some(8));
        let (hit3, pending3) = client2.lookup_or_claim_bf16(&cfg, &q_fail);
        assert!(hit3.is_none());
        drop(pending3);

        let frames = mock.recorded.lock().unwrap();
        let last = frames.last().unwrap();
        assert_eq!(last["kind"], json!("stage_memo_store"));
        assert_eq!(last["reason"], json!("failed"));
        assert!(last.get("local").is_none());

        // No temporary stage-memo files left behind in spool directory.
        let leftover: Vec<_> = fs::read_dir(dir.path()).unwrap().flatten().collect();
        assert!(leftover.is_empty(), "spool dir should be clean, got {leftover:?}");
    }

    #[test]
    fn routed_llm_extract_returns_stage_memo_hit_before_waking_cozy_llama() {
        let cache = StageMemoCache::new();
        let memo = Arc::new(StageMemoClient::tier0_only(
            Arc::clone(&cache),
            "cozy-llama:cuda:sm_120",
        ));
        // Point `endpoint` at a non-existent path: any attempt to connect or wake `cozy-llama`
        // would fail immediately with an IO error.
        let cfg = LlmClientConfig {
            endpoint: Some(PathBuf::from("/nonexistent/cozy-llama-must-not-be-touched.sock")),
            model_snapshot: Some(PathBuf::from("sha256:deadbeef0011")),
            model_component: Some("text_encoder".into()),
            stage_memo: StageMemoHandle(Some(Arc::clone(&memo))),
            ..LlmClientConfig::default()
        };
        let q = LlmHiddenStateQuery::flux2("golden hour mountain lake", Flux2EncoderProfile::Dev);
        let expected = sample_bf16_hs(4, Flux2EncoderProfile::Dev.hidden_dim(), 0.5);

        // Pre-populate Tier 0 via the miss->commit flow.
        let (miss, pending) = memo.lookup_or_claim_bf16(&cfg, &q);
        assert!(miss.is_none());
        pending.commit_bf16(&expected);

        // Routed extraction through `SharedLlmClientCache` MUST hit stage memo and return
        // `expected` without ever touching the bogus socket or waking `cozy-llama`.
        let llm_cache = crate::llm_client::SharedLlmClientCache::new();
        let got = llm_cache
            .extract_hidden_states_routed(&cfg, &q)
            .expect("stage memo hit must bypass cozy-llama connection");
        assert_eq!(got, expected);
    }
}

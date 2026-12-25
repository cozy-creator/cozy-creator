//! Persistent per-GPU measured cost feedback for the 4-regime planner (`cr-431`).
//!
//! Strictly `#![forbid(unsafe_code)]`, zero hidden env-var gates, atomic temp+rename JSON
//! persistence, bounded 256-fingerprint LRU per GPU SKU, and corruption-tolerant loading.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::exec::graph::GraphFingerprint;
use crate::exec::planner::HardwareBudget;
use crate::kernels::{SIDECAR_SCHEMA_HASH, SmArch};

pub const COST_PROFILE_SCHEMA_VERSION: u32 = 1;
pub const DEFAULT_BLOCK_GROUP: &str = "default";
pub const DEFAULT_EMA_ALPHA: f64 = 0.25;
pub const MIN_H2D_GBPS: f64 = 1.0;
pub const MAX_H2D_GBPS: f64 = 128.0;
pub const MIN_BLOCK_COMPUTE_MS: f64 = 0.01;
pub const MAX_BLOCK_COMPUTE_MS: f64 = 60_000.0;
pub const MAX_CACHED_FINGERPRINTS: usize = 256;

static TMP_NONCE: AtomicU64 = AtomicU64::new(0);

/// Explicit default cache path (`~/.cozy/cache/gpu_cost_profiles.json`), zero custom env vars.
pub fn default_cost_profile_path() -> Option<PathBuf> {
    std::env::home_dir().map(|h| h.join(".cozy").join("cache").join("gpu_cost_profiles.json"))
}

/// Canonicalized GPU SKU + SM arch + optional driver/PCIe/sidecar qualifiers
/// (e.g. `"nvidia-geforce-rtx-5090@sm120"`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct GpuSkuKey {
    pub sku: String,
    pub arch: SmArch,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub driver_version: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pcie_class: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sidecar_schema_hash: Option<String>,
}

impl GpuSkuKey {
    pub fn new(raw_sku: &str, arch: SmArch) -> Self {
        Self {
            sku: opt_canon(raw_sku, false).unwrap_or_else(|| "unknown-gpu".into()),
            arch,
            driver_version: None,
            pcie_class: None,
            sidecar_schema_hash: None,
        }
    }

    pub fn with_driver_version(mut self, v: impl AsRef<str>) -> Self {
        self.driver_version = opt_canon(v.as_ref(), true);
        self
    }

    pub fn with_pcie_class(mut self, v: impl AsRef<str>) -> Self {
        self.pcie_class = opt_canon(v.as_ref(), false);
        self
    }

    pub fn with_sidecar_schema_hash(mut self, v: impl AsRef<str>) -> Self {
        self.sidecar_schema_hash = opt_canon(v.as_ref(), true);
        self
    }

    pub fn with_current_sidecar_schema(self) -> Self {
        self.with_sidecar_schema_hash(format!("0x{SIDECAR_SCHEMA_HASH:016x}"))
    }

    pub fn canonical_id(&self) -> String {
        let mut out = format!("{}@{}", self.sku, self.arch.as_str());
        for (k, v) in [
            ("drv", &self.driver_version),
            ("pcie", &self.pcie_class),
            ("sidecar", &self.sidecar_schema_hash),
        ] {
            if let Some(s) = v {
                out.push_str(&format!("|{k}={s}"));
            }
        }
        out
    }
}

impl std::fmt::Display for GpuSkuKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.canonical_id())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum H2dTransferKind {
    #[default]
    Unknown,
    Pinned,
    Pageable,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CostProfileSource {
    Default,
    Measured,
}

/// Per-`(GraphFingerprint, block_group)` EMA-smoothed block compute timing entry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BlockCostEntry {
    pub graph_fingerprint: GraphFingerprint,
    pub block_group: String,
    pub block_compute_ms: f64,
    pub samples: u64,
    pub last_used_seq: u64,
}

/// Per-GPU measured H2D bandwidth (overall, pinned, pageable) and 256-fingerprint LRU block map.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GpuCostProfile {
    pub sku: GpuSkuKey,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub h2d_gbps: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pinned_h2d_gbps: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pageable_h2d_gbps: Option<f64>,
    #[serde(default)]
    pub h2d_samples: u64,
    #[serde(default)]
    pub blocks: BTreeMap<String, BTreeMap<String, BlockCostEntry>>,
    #[serde(default)]
    next_lru_seq: u64,
}

impl GpuCostProfile {
    pub fn new(sku: GpuSkuKey) -> Self {
        Self {
            sku,
            h2d_gbps: None,
            pinned_h2d_gbps: None,
            pageable_h2d_gbps: None,
            h2d_samples: 0,
            blocks: BTreeMap::new(),
            next_lru_seq: 1,
        }
    }

    pub fn effective_h2d_gbps(&self) -> Option<f64> {
        self.pinned_h2d_gbps
            .or(self.h2d_gbps)
            .or(self.pageable_h2d_gbps)
    }

    pub fn block_entry(&self, fp: GraphFingerprint, group: &str) -> Option<&BlockCostEntry> {
        self.blocks.get(&fp.to_string())?.get(norm_group(group))
    }

    pub fn block_compute_ms(&self, fp: GraphFingerprint) -> Option<f64> {
        let gs = self.blocks.get(&fp.to_string())?;
        if let Some(e) = gs.get(DEFAULT_BLOCK_GROUP) {
            return clamp_ms(e.block_compute_ms);
        }
        let (sum, n) = gs
            .values()
            .filter_map(|e| clamp_ms(e.block_compute_ms))
            .fold((0.0, 0usize), |(s, c), v| (s + v, c + 1));
        (n > 0).then(|| sum / n as f64)
    }

    pub fn fingerprint_count(&self) -> usize {
        self.blocks.len()
    }

    fn sanitize(&mut self) {
        self.sku.sku = opt_canon(&self.sku.sku, false).unwrap_or_else(|| "unknown-gpu".into());
        self.h2d_gbps = self.h2d_gbps.and_then(clamp_bw);
        self.pinned_h2d_gbps = self.pinned_h2d_gbps.and_then(clamp_bw);
        self.pageable_h2d_gbps = self.pageable_h2d_gbps.and_then(clamp_bw);
        let mut max_seq = 0u64;
        self.blocks.retain(|_, gs| {
            gs.retain(|_, e| {
                clamp_ms(e.block_compute_ms).is_some_and(|ms| {
                    e.block_compute_ms = ms;
                    max_seq = max_seq.max(e.last_used_seq);
                    true
                })
            });
            !gs.is_empty()
        });
        evict_lru(&mut self.blocks, MAX_CACHED_FINGERPRINTS);
        self.next_lru_seq = self.next_lru_seq.max(max_seq.saturating_add(1)).max(1);
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct PersistedProfiles {
    schema_version: u32,
    profiles: BTreeMap<String, GpuCostProfile>,
}

/// Persistent per-GPU calibration store with atomic JSON persistence and corruption tolerance.
#[derive(Debug, Clone, Default)]
pub struct CostProfileStore {
    path: Option<PathBuf>,
    profiles: BTreeMap<String, GpuCostProfile>,
}

impl CostProfileStore {
    pub fn load_default() -> Self {
        default_cost_profile_path().map_or_else(Self::default, Self::load)
    }

    /// Load from `path`; missing, corrupt, or wrong-schema files warn and start fresh.
    pub fn load(path: impl Into<PathBuf>) -> Self {
        let path = path.into();
        let mut profiles = BTreeMap::new();
        match std::fs::read(&path) {
            Ok(b) => match serde_json::from_slice::<PersistedProfiles>(&b) {
                Ok(p) if p.schema_version == COST_PROFILE_SCHEMA_VERSION => {
                    for (_, mut prof) in p.profiles {
                        prof.sanitize();
                        profiles.insert(prof.sku.canonical_id(), prof);
                    }
                }
                Ok(p) => tracing::warn!(found = p.schema_version, "cost profile schema mismatch"),
                Err(e) => tracing::warn!(error = %e, "corrupt GPU cost profile; starting fresh"),
            },
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => tracing::warn!(error = %e, "unreadable GPU cost profile; starting fresh"),
        }
        Self {
            path: Some(path),
            profiles,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.profiles.is_empty()
    }

    pub fn get(&self, sku: &GpuSkuKey) -> Option<&GpuCostProfile> {
        self.profiles.get(&sku.canonical_id())
    }

    fn entry_mut(&mut self, sku: &GpuSkuKey) -> &mut GpuCostProfile {
        self.profiles
            .entry(sku.canonical_id())
            .or_insert_with(|| GpuCostProfile::new(sku.clone()))
    }

    pub fn record_h2d_sample(&mut self, sku: &GpuSkuKey, bytes: u64, ns: u64) -> Option<f64> {
        self.record_h2d_sample_with_kind(sku, bytes, ns, H2dTransferKind::Unknown)
    }

    pub fn record_h2d_sample_with_kind(
        &mut self,
        sku: &GpuSkuKey,
        bytes: u64,
        ns: u64,
        kind: H2dTransferKind,
    ) -> Option<f64> {
        let s = (bytes > 0 && ns > 0).then(|| clamp_bw(bytes as f64 / ns as f64))??;
        let p = self.entry_mut(sku);
        let all = ema(p.h2d_gbps, s);
        p.h2d_gbps = Some(all);
        p.h2d_samples = p.h2d_samples.saturating_add(1);
        let slot = match kind {
            H2dTransferKind::Pinned => &mut p.pinned_h2d_gbps,
            H2dTransferKind::Pageable => &mut p.pageable_h2d_gbps,
            H2dTransferKind::Unknown => return Some(all),
        };
        *slot = Some(ema(*slot, s));
        *slot
    }

    pub fn record_block_compute_sample(
        &mut self,
        sku: &GpuSkuKey,
        fp: GraphFingerprint,
        blocks: usize,
        ns: u64,
    ) -> Option<f64> {
        self.record_block_group_compute_sample(sku, fp, DEFAULT_BLOCK_GROUP, blocks, ns)
    }

    pub fn record_block_group_compute_sample(
        &mut self,
        sku: &GpuSkuKey,
        fp: GraphFingerprint,
        grp: &str,
        blocks: usize,
        ns: u64,
    ) -> Option<f64> {
        let ms = (blocks > 0 && ns > 0).then(|| clamp_ms(ns as f64 / 1e6 / blocks as f64))??;
        let p = self.entry_mut(sku);
        let grp = norm_group(grp);
        let seq = p.next_lru_seq.max(1);
        p.next_lru_seq = seq.saturating_add(1);
        let gs = p.blocks.entry(fp.to_string()).or_default();
        let out = if let Some(e) = gs.get_mut(grp) {
            e.block_compute_ms = ema(Some(e.block_compute_ms), ms);
            e.samples = e.samples.saturating_add(1);
            e.last_used_seq = seq;
            e.block_compute_ms
        } else {
            let e = BlockCostEntry {
                graph_fingerprint: fp,
                block_group: grp.into(),
                block_compute_ms: ms,
                samples: 1,
                last_used_seq: seq,
            };
            gs.insert(grp.into(), e);
            ms
        };
        evict_lru(&mut p.blocks, MAX_CACHED_FINGERPRINTS);
        Some(out)
    }

    pub fn calibrate_budget(
        &self,
        sku: &GpuSkuKey,
        fp: Option<GraphFingerprint>,
        base: HardwareBudget,
    ) -> HardwareBudget {
        self.calibrate_budget_with_source(sku, fp, base).0
    }

    pub fn calibrate_budget_with_source(
        &self,
        sku: &GpuSkuKey,
        fp: Option<GraphFingerprint>,
        mut base: HardwareBudget,
    ) -> (HardwareBudget, CostProfileSource) {
        let Some(p) = self.get(sku) else {
            return (base, CostProfileSource::Default);
        };
        let mut src = CostProfileSource::Default;
        if let Some(gbps) = p.effective_h2d_gbps().and_then(clamp_bw) {
            base.pcie_h2d_gbps = gbps;
            src = CostProfileSource::Measured;
        }
        if let Some(ms) = fp.and_then(|g| p.block_compute_ms(g)) {
            base.block_compute_ms_hint = ms;
            src = CostProfileSource::Measured;
        }
        (base, src)
    }
    pub fn save(&self) -> std::io::Result<()> {
        self.path.as_deref().map_or(Ok(()), |p| self.save_to(p))
    }

    /// Atomically persist to `path` via sibling temp file + `sync_all` + `rename`.
    pub fn save_to(&self, path: &Path) -> std::io::Result<()> {
        let dir = path.parent().filter(|p| !p.as_os_str().is_empty());
        if let Some(d) = dir {
            std::fs::create_dir_all(d)?;
        }
        let payload = PersistedProfiles {
            schema_version: COST_PROFILE_SCHEMA_VERSION,
            profiles: self.profiles.clone(),
        };
        let bytes = serde_json::to_vec_pretty(&payload)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("profiles.json");
        let tmp = format!(
            ".{name}.tmp.{}.{}",
            std::process::id(),
            TMP_NONCE.fetch_add(1, Ordering::Relaxed)
        );
        let tp = dir.map_or_else(|| PathBuf::from(&tmp), |d| d.join(&tmp));
        let write = || -> std::io::Result<()> {
            let mut f = std::fs::File::create_new(&tp)?;
            f.write_all(&bytes)?;
            f.sync_all()?;
            drop(f);
            std::fs::rename(&tp, path)
        };
        write().inspect_err(|_| drop(std::fs::remove_file(&tp)))
    }
}

/// Per-backend timing accumulator & persistent [`CostProfileStore`] hook (`LiveExecBackend`).
#[derive(Debug, Default)]
pub(crate) struct RunCostTracker {
    pub(crate) bound: Option<(GpuSkuKey, Arc<Mutex<CostProfileStore>>)>,
    pub(crate) last_run_compute_ms: Option<f64>,
    measured_h2d_gbps: Option<f64>,
    fp: Option<GraphFingerprint>,
    blocks: usize,
    h2d: (u64, u64, H2dTransferKind),
    in_flight_h2d_ns: u64,
    compute_start: Option<Instant>,
}

impl RunCostTracker {
    /// Returns `true` only when a caller explicitly opted into `cr-431` cost-profile tracking
    /// via `LiveExecBackend::apply_cost_profile` (`review-5400-delta` §5).
    #[inline]
    pub(crate) fn is_enabled(&self) -> bool {
        self.bound.is_some()
    }

    pub(crate) fn measured_h2d_gbps(&self) -> Option<f64> {
        if !self.is_enabled() {
            return None;
        }
        let s = self
            .bound
            .as_ref()
            .and_then(|(k, st)| lock_store(st).get(k)?.effective_h2d_gbps());
        s.or(self.measured_h2d_gbps)
    }

    pub(crate) fn calibrate(
        &self,
        fp: Option<GraphFingerprint>,
        mut b: HardwareBudget,
    ) -> HardwareBudget {
        if let Some((sku, st)) = &self.bound {
            let (cal, src) = lock_store(st).calibrate_budget_with_source(sku, fp, b);
            if src == CostProfileSource::Measured {
                return cal;
            }
            if let Some(gbps) = self.measured_h2d_gbps {
                b.pcie_h2d_gbps = gbps;
            }
        }
        b
    }

    pub(crate) fn flush(&self) -> std::io::Result<()> {
        self.bound
            .as_ref()
            .map_or(Ok(()), |(_, s)| lock_store(s).save())
    }

    pub(crate) fn begin_plan(&mut self, fp: GraphFingerprint, blocks: usize) {
        if !self.is_enabled() {
            return;
        }
        self.clear_in_flight();
        (self.fp, self.blocks) = (Some(fp), blocks);
    }

    pub(crate) fn clear_in_flight(&mut self) {
        (self.fp, self.blocks, self.in_flight_h2d_ns) = (None, 0, 0);
        (self.h2d, self.compute_start) = ((0, 0, H2dTransferKind::Unknown), None);
    }

    pub(crate) fn mark_compute_start(&mut self) {
        if !self.is_enabled() {
            return;
        }
        self.compute_start.get_or_insert_with(Instant::now);
    }

    pub(crate) fn record_h2d(&mut self, bytes: u64, elapsed: Duration, kind: H2dTransferKind) {
        if !self.is_enabled() {
            return;
        }
        let ns = nanos(elapsed);
        if bytes == 0 || ns == 0 {
            return;
        }
        self.h2d.0 = self.h2d.0.saturating_add(bytes);
        self.h2d.1 = self.h2d.1.saturating_add(ns);
        if kind != H2dTransferKind::Unknown {
            self.h2d.2 = kind;
        }
        if self.compute_start.is_some() {
            self.in_flight_h2d_ns = self.in_flight_h2d_ns.saturating_add(ns);
        }
    }

    pub(crate) fn finish_run(&mut self, elapsed: Option<Duration>) {
        if !self.is_enabled() {
            return;
        }
        let compute_ns = match elapsed {
            Some(d) => nanos(d),
            None => self.compute_start.take().map_or(0, |s| {
                nanos(s.elapsed()).saturating_sub(self.in_flight_h2d_ns)
            }),
        };
        self.last_run_compute_ms = Some(compute_ns as f64 / 1e6);
        let (fp, blocks, (hb, hns, kind)) = (self.fp, self.blocks, self.h2d);
        self.clear_in_flight();
        if hb > 0
            && hns > 0
            && let Some(gbps) = clamp_bw(hb as f64 / hns as f64)
        {
            self.measured_h2d_gbps = Some(ema(self.measured_h2d_gbps, gbps));
        }
        if let Some((sku, store)) = &self.bound {
            let mut g = lock_store(store);
            g.record_h2d_sample_with_kind(sku, hb, hns, kind);
            if let Some(fp) = fp {
                g.record_block_compute_sample(sku, fp, blocks, compute_ns);
            }
        }
    }
}

fn lock_store(s: &Mutex<CostProfileStore>) -> std::sync::MutexGuard<'_, CostProfileStore> {
    s.lock().unwrap_or_else(|e| e.into_inner())
}
fn nanos(d: Duration) -> u64 {
    u64::try_from(d.as_nanos()).unwrap_or(u64::MAX)
}
fn clamp_bw(v: f64) -> Option<f64> {
    (v.is_finite() && v > 0.0).then(|| v.clamp(MIN_H2D_GBPS, MAX_H2D_GBPS))
}
fn clamp_ms(v: f64) -> Option<f64> {
    (v.is_finite() && v > 0.0).then(|| v.clamp(MIN_BLOCK_COMPUTE_MS, MAX_BLOCK_COMPUTE_MS))
}
fn opt_canon(raw: &str, punct: bool) -> Option<String> {
    let s = canonicalize(raw, punct);
    (!s.is_empty()).then_some(s)
}
fn ema(prev: Option<f64>, sample: f64) -> f64 {
    match prev {
        Some(p) if p.is_finite() => DEFAULT_EMA_ALPHA * sample + (1.0 - DEFAULT_EMA_ALPHA) * p,
        _ => sample,
    }
}
fn evict_lru(map: &mut BTreeMap<String, BTreeMap<String, BlockCostEntry>>, max_len: usize) {
    while map.len() > max_len {
        let k = map
            .iter()
            .min_by_key(|(_, gs)| gs.values().map(|e| e.last_used_seq).max().unwrap_or(0))
            .map(|(k, _)| k.clone());
        let Some(k) = k else { break };
        map.remove(&k);
    }
}
fn norm_group(raw: &str) -> &str {
    let t = raw.trim();
    if t.is_empty() { DEFAULT_BLOCK_GROUP } else { t }
}
fn canonicalize(raw: &str, keep_punct: bool) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut dash = false;
    for ch in raw.trim().chars() {
        if ch.is_ascii_alphanumeric() || (keep_punct && matches!(ch, '.' | '_')) {
            out.push(ch.to_ascii_lowercase());
            dash = false;
        } else if !dash && !out.is_empty() {
            out.push('-');
            dash = true;
        }
    }
    while out.ends_with('-') {
        out.pop();
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::author::compile_plan_for;
    use crate::exec::{
        cuda_backend::LiveExecBackend,
        executor::execute_plan,
        graph::*,
        kernels::ExecTarget,
        planner::{ResidencyMode::PartialResidentPin, compile_plan_ladder},
    };
    use crate::engine::Engine;

    fn block_graph(blocks: usize, w_bytes: u64, dim: usize) -> OpGraph {
        let mut gb = GraphBuilder::new();
        let mut cur = gb.input("x", TensorDesc::contiguous(vec![1, dim], DType::F32));
        let pr = PrecisionReq::strict_f32();
        for i in 0..blocks {
            let b = gb.block_enter(format!("b{i}"));
            let w = WeightRef::new("model", format!("b{i}.w"), w_bytes, WeightEncoding::F32);
            cur = gb.linear(format!("b{i}.p"), cur, dim, dim, w, None, pr);
            gb.block_exit(b);
        }
        gb.mark_output(cur);
        gb.finish().unwrap()
    }

    #[test]
    fn ema_update_bounds_lru_and_atomic_json_roundtrip() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("cache").join("gpu_cost_profiles.json");
        let sku = GpuSkuKey::new("NVIDIA GeForce RTX 5090", SmArch::Sm120);
        assert_eq!(sku.canonical_id(), "nvidia-geforce-rtx-5090@sm120");
        let q = sku
            .clone()
            .with_driver_version("570.86")
            .with_pcie_class("Gen5 x16");
        assert!(q.canonical_id().ends_with("|drv=570.86|pcie=gen5-x16"));
        let (mut st, t) = (CostProfileStore::load(&path), 10_000_000u64);
        let (pin, pag) = (H2dTransferKind::Pinned, H2dTransferKind::Pageable);
        assert!(st.record_h2d_sample(&sku, 0, 100).is_none());
        let a = st
            .record_h2d_sample_with_kind(&sku, 400_000_000, t, pin)
            .unwrap();
        let b = st
            .record_h2d_sample_with_kind(&sku, 600_000_000, t, pin)
            .unwrap();
        let lo = st
            .record_h2d_sample_with_kind(&sku, 100, 1_000_000, pag)
            .unwrap();
        assert!((a - 40.0).abs() < 1e-9 && (b - 45.0).abs() < 1e-9 && (lo - 1.0).abs() < 1e-9);

        let fp0 = GraphFingerprint([1, 2, 3, 4]);
        let m1 = st
            .record_block_group_compute_sample(&sku, fp0, "d", 4, 2 * t)
            .unwrap();
        let m2 = st
            .record_block_group_compute_sample(&sku, fp0, "d", 4, 36_000_000)
            .unwrap();
        assert!((m1 - 5.0).abs() < 1e-9 && (m2 - 6.0).abs() < 1e-9);
        for i in 1..=(MAX_CACHED_FINGERPRINTS as u64 + 8) {
            st.record_block_compute_sample(&sku, GraphFingerprint([i + 10, 0, 0, 0]), 1, t);
            if i == 100 {
                st.record_block_group_compute_sample(&sku, fp0, "d", 4, 24_000_000);
            }
        }
        let prof = st.get(&sku).unwrap();
        let ev = prof.block_entry(GraphFingerprint([11, 0, 0, 0]), DEFAULT_BLOCK_GROUP);
        assert!(
            prof.fingerprint_count() == MAX_CACHED_FINGERPRINTS
                && prof.block_entry(fp0, "d").is_some()
                && ev.is_none()
        );

        st.save().unwrap();
        st.save().unwrap();
        assert!(std::fs::read_dir(path.parent().unwrap()).unwrap().count() == 1 && path.is_file());
        let rel = CostProfileStore::load(&path);
        let rp = rel.get(&sku).unwrap();
        let e = rp.block_entry(fp0, "d").unwrap();
        assert!(
            rp.sku == sku && rp.fingerprint_count() == MAX_CACHED_FINGERPRINTS && e.samples == 3
        );
        assert!(
            (rp.pinned_h2d_gbps.unwrap() - 45.0).abs() < 1e-9
                && (e.block_compute_ms - 6.0).abs() < 1e-9
        );
    }

    #[test]
    fn measured_bandwidth_feedback_shifts_budget_and_tolerates_corrupt_or_missing_cache() {
        let dir = tempfile::tempdir().unwrap();
        let base = HardwareBudget {
            usable_vram_bytes: 600 << 20,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0,
            steps: 10,
            block_compute_ms_hint: 5.0,
        };
        let mk = |n, a, p| {
            GpuSkuKey::new(n, a)
                .with_driver_version("570.86")
                .with_pcie_class(p)
                .with_current_sidecar_schema()
        };
        let fast = mk("NVIDIA GeForce RTX 5090", SmArch::Sm120, "gen5x16");
        let slow = mk("NVIDIA GeForce RTX 4060", SmArch::Sm89, "gen3x8");

        let miss = CostProfileStore::load(dir.path().join("no.json"));
        assert_eq!(miss.calibrate_budget(&fast, None, base), base);
        for (n, raw) in [
            ("c.json", &b"{bad"[..]),
            ("v.json", br#"{"schema_version":99,"profiles":{}}"#),
        ] {
            let p = dir.path().join(n);
            std::fs::write(&p, raw).unwrap();
            assert!(CostProfileStore::load(&p).is_empty());
        }

        let g = block_graph(4, 200_000_000, 16);
        let mut st = CostProfileStore::load(dir.path().join("p.json"));
        for (sku, bytes) in [(&fast, 500_000_000), (&slow, 50_000_000)] {
            st.record_h2d_sample_with_kind(sku, bytes, 10_000_000, H2dTransferKind::Pinned);
            st.record_block_compute_sample(sku, g.fingerprint, 4, 16_000_000);
        }

        let fp = Some(g.fingerprint);
        let (fb, fs) = st.calibrate_budget_with_source(&fast, fp, base);
        let (sb, ss) = st.calibrate_budget_with_source(&slow, fp, base);
        assert!(fs == CostProfileSource::Measured && ss == CostProfileSource::Measured);
        assert!((fb.pcie_h2d_gbps - 50.0).abs() < 1e-6 && (sb.pcie_h2d_gbps - 5.0).abs() < 1e-6);
        assert!((fb.block_compute_ms_hint - 4.0).abs() < 1e-6);
        let bump = fast.clone().with_driver_version("575.10");
        assert_eq!(st.calibrate_budget(&bump, fp, base), base);

        let fp_p = compile_plan_ladder(&g, ExecTarget::CpuRef, &fb)
            .unwrap()
            .primary()
            .unwrap()
            .clone();
        let sp_p = compile_plan_ladder(&g, ExecTarget::CpuRef, &sb)
            .unwrap()
            .primary()
            .unwrap()
            .clone();
        let want = PartialResidentPin {
            resident_blocks: 1,
            ring_slots: 2,
        };
        assert_eq!(fp_p.residency_mode, want);
        assert!(
            fp_p.estimated_transfer_stall_ms < 1e-6
                && (sp_p.estimated_transfer_stall_ms - 104.0).abs() < 1e-3
        );

        let shared = Arc::new(Mutex::new(st));
        let mut be = LiveExecBackend::new(Engine::cpu(SmArch::Sm120));
        assert!(be.measured_h2d_gbps().is_none() && be.last_run_compute_ms().is_none());

        // Without explicit opt-in via `apply_cost_profile`, prepare/execute MUST NOT record into
        // `cost_tracker` (`review-5400-delta` §5).
        let tg = block_graph(1, 64, 4);
        be.insert_weight_f32("model", "b0.w", &[1.0; 16]);
        let ladder = compile_plan_for(&tg, &be, &base).unwrap();
        let in_map = BTreeMap::from([(tg.inputs[0], vec![0u8; 16])]);
        execute_plan(&tg, ladder.primary().unwrap(), &mut be, &in_map).unwrap();
        assert!(
            be.measured_h2d_gbps().is_none() && be.last_run_compute_ms().is_none(),
            "prepare/execute must not record into cost_profile unless explicitly opted in"
        );
        assert_eq!(be.calibrate_budget(fp, base), base);

        // Explicit opt-in enables calibration and run recording.
        be.apply_cost_profile(fast, Arc::clone(&shared));
        assert!((be.measured_h2d_gbps().unwrap() - 50.0).abs() < 1e-6);
        assert_eq!(be.calibrate_budget(fp, base), fb);
        execute_plan(&tg, ladder.primary().unwrap(), &mut be, &in_map).unwrap();
        assert!(be.last_run_compute_ms().is_some());
        be.flush_cost_profile().unwrap();
    }
}

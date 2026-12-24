//! The weights a model declares: what a checkpoint must hold and what to fetch from it
//! (`strassen::manifest`).

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use tensorfs::Selection;
use tensorfs::format::TableEntry;
use tensorfs::store::Checkpoint;

use crate::kernels::QuantLane;
use crate::models::{BlockGroupKind, BlockGroupSpec, ExpectedTensor};
use crate::shape::DimVec;
use crate::{DType, Error, Result};

fn default_bf16_lane() -> QuantLane {
    QuantLane::Bf16
}

/// One declared weight entry emitted by [`WeightLoader`] (Single Source of Truth).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpectedWeight {
    pub key: String,
    pub shape: DimVec,
    pub dtype: DType,
    pub quantizable: bool,
    pub optional: bool,
    pub group: String,
    pub sub_phase: Option<String>,
    pub logical_bytes: u64,
    pub lora_target: Option<String>,
    #[serde(default = "default_bf16_lane")]
    pub lane: QuantLane,
}

/// One logical weight group (pinned shared, stage-scoped, or streamed block) emitted by
/// [`WeightLoader::pinned_group`] / [`WeightLoader::stage_group`] / [`WeightLoader::streamed_blocks`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlockGroupManifest {
    pub name: String,
    pub kind: BlockGroupKind,
    pub weights: Vec<String>,
    pub sub_phases: Vec<String>,
    pub logical_bytes: u64,
    pub aligned_bytes: u64,
    /// `true` for lazy, stage-scoped groups loaded via [`WeightLoader::stage_group`] that are NOT
    /// eagerly uploaded, NOT marked `high` residency, and NOT counted in permanently pinned VRAM.
    #[serde(default)]
    pub stage_only: bool,
}

/// Complete single-source-of-truth manifest collected during a [`WeightLoader`] run.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WeightManifest {
    pub weights: Vec<ExpectedWeight>,
    pub groups: Vec<BlockGroupManifest>,
}

impl WeightManifest {
    /// Convert into legacy [`ExpectedTensor`] entries for `inspect_checkpoint` interop.
    pub fn to_expected_tensors(&self) -> Vec<ExpectedTensor> {
        self.weights
            .iter()
            .map(|w| ExpectedTensor {
                key: w.key.clone(),
                shape: w.shape.to_u64_vec(),
                quantizable: w.quantizable,
                optional: w.optional,
            })
            .collect()
    }

    /// Convert into legacy [`BlockGroupSpec`] entries for `DitArchitecture` interop.
    pub fn to_block_group_specs(&self) -> Vec<BlockGroupSpec> {
        self.groups
            .iter()
            .map(|g| BlockGroupSpec {
                name: g.name.clone(),
                kind: g.kind,
                tensor_keys: g.weights.clone(),
                stage_only: g.stage_only,
            })
            .collect()
    }

    /// Total aligned bytes of all permanently pinned shared groups (excluding lazy `stage_only`
    /// stage groups that are only mapped on demand and evicted immediately after use).
    pub fn pinned_bytes(&self) -> u64 {
        self.groups
            .iter()
            .filter(|g| g.kind == BlockGroupKind::PinnedShared && !g.stage_only)
            .map(|g| g.aligned_bytes)
            .sum()
    }

    /// Largest aligned byte size among streamed blocks.
    pub fn max_block_bytes(&self) -> u64 {
        self.groups
            .iter()
            .filter(|g| g.kind == BlockGroupKind::StreamedBlock)
            .map(|g| g.aligned_bytes)
            .max()
            .unwrap_or(0)
    }

    /// Total logical bytes across every declared weight.
    pub fn total_logical_bytes(&self) -> u64 {
        self.weights.iter().map(|w| w.logical_bytes).sum()
    }

    /// Dominant execution [`QuantLane`] across quantizable weights (by logical byte share),
    /// defaulting to [`QuantLane::Bf16`] when no quantized lane is active.
    pub fn dominant_lane(&self) -> QuantLane {
        let mut counts: BTreeMap<QuantLane, u64> = BTreeMap::new();
        for w in &self.weights {
            if !w.quantizable {
                continue;
            }
            *counts.entry(w.lane).or_insert(0) = counts
                .get(&w.lane)
                .copied()
                .unwrap_or(0)
                .saturating_add(w.logical_bytes);
        }
        counts
            .into_iter()
            .max_by_key(|&(_, bytes)| bytes)
            .map_or(QuantLane::Bf16, |(lane, _)| lane)
    }

    /// Verify an exact 1-to-1 bijection (unique keys AND exact shapes) between this manifest
    /// and a canonical `(key, shape)` reference iterable (e.g., from a TensorFS family JSON).
    /// Returns the number of verified tensors on success.
    pub fn verify_bijection<'a>(
        &self,
        label: &str,
        canonical: impl IntoIterator<Item = (&'a str, &'a [u64])>,
    ) -> Result<usize> {
        verify_manifest_bijection(label, &self.to_expected_tensors(), canonical)
    }

    /// Collect the exact tensor keys discovered during a dry-run [`WeightLoader::manifest`]
    /// traversal into a declarative [`TensorNeedSet`] for selective download before `varena`
    /// binding.
    pub fn to_need_set(&self, component: &str) -> TensorNeedSet {
        let include_keys = self.weights.iter().map(|w| w.key.clone()).collect();
        TensorNeedSet {
            component: component.to_owned(),
            include_keys,
            exclude_patterns: Vec::new(),
            include_assets: false,
            repo_files: BTreeSet::new(),
        }
    }
}

/// Caller-declared set of tensors, exclude patterns, and repository side-files required from a
/// TensorFS [`Checkpoint`] before `varena` binding or weight reads.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TensorNeedSet {
    pub component: String,
    pub include_keys: BTreeSet<String>,
    pub exclude_patterns: Vec<String>,
    pub include_assets: bool,
    pub repo_files: BTreeSet<String>,
}

impl TensorNeedSet {
    /// Start an empty need set for `component`.
    pub fn new(component: impl Into<String>) -> Self {
        Self {
            component: component.into(),
            include_keys: BTreeSet::new(),
            exclude_patterns: Vec::new(),
            include_assets: false,
            repo_files: BTreeSet::new(),
        }
    }

    /// Append tensor-key glob/range patterns to exclude from download.
    pub fn with_exclude_patterns(
        mut self,
        patterns: impl IntoIterator<Item = impl Into<String>>,
    ) -> Self {
        self.exclude_patterns
            .extend(patterns.into_iter().map(Into::into));
        self
    }

    /// Append commit repository side-file paths (e.g. `"tables/index.json"`) to include.
    pub fn with_repo_files(mut self, paths: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.repo_files.extend(paths.into_iter().map(Into::into));
        self
    }

    /// Toggle whether `component`'s companion assets are also required.
    pub fn with_include_assets(mut self, include_assets: bool) -> Self {
        self.include_assets = include_assets;
        self
    }

    /// Translate this need set into TensorFS [`Selection`] entries:
    /// - `Selection::ComponentFilter` for `self.component` (when non-empty)
    /// - optional `Selection::RepoFiles` (when `self.repo_files` is non-empty).
    pub fn to_selections(&self) -> Vec<Selection> {
        let mut selections = Vec::new();
        if !self.component.is_empty() {
            let include = (!self.include_keys.is_empty())
                .then(|| self.include_keys.iter().cloned().collect::<Vec<_>>());
            selections.push(Selection::ComponentFilter {
                component: self.component.clone(),
                include,
                exclude: self.exclude_patterns.clone(),
                include_assets: self.include_assets,
            });
        }
        if !self.repo_files.is_empty() {
            selections.push(Selection::RepoFiles {
                paths: self.repo_files.iter().cloned().collect(),
            });
        }
        selections
    }
}

/// Precomputed side-file table loaded from a commit's `tables/index.json` (`cozy.tables/1`).
#[derive(Debug, Clone)]
pub struct SideFileTable {
    pub id: String,
    pub entry: TableEntry,
    pub safetensors_bytes: Vec<u8>,
    pub meta_bytes: Option<Vec<u8>>,
}

impl SideFileTable {
    /// Load table `table_id` from `checkpoint`'s `tables/index.json` side-file index.
    ///
    /// Returns `Ok(None)` when `checkpoint` has no `tables/index.json` or no entry named
    /// `table_id`; returns `Err` on format, integrity, or read failures.
    pub fn load(checkpoint: &Checkpoint, table_id: &str) -> Result<Option<Self>> {
        let Some(index) = checkpoint.table_index()? else {
            return Ok(None);
        };
        if index.find(table_id).is_none() {
            return Ok(None);
        }
        let (entry, safetensors_bytes, meta_bytes) = checkpoint.read_table_side_file(table_id)?;
        Ok(Some(Self {
            id: table_id.to_owned(),
            entry,
            safetensors_bytes,
            meta_bytes,
        }))
    }

    /// Parse optional JSON metadata (`entry.meta`) if attached.
    pub fn meta_json(&self) -> Result<Option<serde_json::Value>> {
        match &self.meta_bytes {
            Some(bytes) => Ok(Some(serde_json::from_slice(bytes)?)),
            None => Ok(None),
        }
    }

    /// Tensor-key glob patterns in `entry.component` replaced by this precomputed table.
    pub fn replaced_patterns(&self) -> &[String] {
        self.entry.replaced_patterns()
    }
}

/// Verify an exact 1-to-1 bijection (unique keys AND exact shapes) between `expected` tensors
/// (from [`DitArchitecture::expected_tensors`](crate::DitArchitecture::expected_tensors) or
/// [`WeightManifest::to_expected_tensors`]) and a canonical `(key, shape)` reference iterable.
/// Returns the number of verified tensors on success.
pub fn verify_manifest_bijection<'a>(
    label: &str,
    expected: &[ExpectedTensor],
    canonical: impl IntoIterator<Item = (&'a str, &'a [u64])>,
) -> Result<usize> {
    let mut expected_map: BTreeMap<&str, &[u64]> = BTreeMap::new();
    for t in expected {
        if expected_map
            .insert(t.key.as_str(), t.shape.as_slice())
            .is_some()
        {
            return Err(Error::Weights(format!(
                "{label} manifest has duplicate expected tensor key: {:?}",
                t.key
            )));
        }
    }

    let mut canonical_map: BTreeMap<&str, &[u64]> = BTreeMap::new();
    for (k, shape) in canonical {
        if canonical_map.insert(k, shape).is_some() {
            return Err(Error::Weights(format!(
                "{label} canonical manifest has duplicate tensor key: {k:?}"
            )));
        }
    }

    let missing: Vec<&str> = canonical_map
        .keys()
        .copied()
        .filter(|k| !expected_map.contains_key(k))
        .collect();
    let extra: Vec<&str> = expected_map
        .keys()
        .copied()
        .filter(|k| !canonical_map.contains_key(k))
        .collect();
    let mismatched: Vec<String> = canonical_map
        .iter()
        .filter_map(|(k, c_shape)| {
            expected_map
                .get(k)
                .filter(|e_shape| *e_shape != c_shape)
                .map(|e_shape| format!("{k}: expected={e_shape:?} != canonical={c_shape:?}"))
        })
        .collect();

    if !missing.is_empty() || !extra.is_empty() || !mismatched.is_empty() {
        return Err(Error::Weights(format!(
            "{label} manifest bijection failed (expected={}, canonical={}): missing={} ({:?}), extra={} ({:?}), mismatched={} ({:?})",
            expected_map.len(),
            canonical_map.len(),
            missing.len(),
            &missing[..missing.len().min(5)],
            extra.len(),
            &extra[..extra.len().min(5)],
            mismatched.len(),
            &mismatched[..mismatched.len().min(5)],
        )));
    }
    Ok(expected_map.len())
}

//! `tfs migrate-v2`: Streaming `cozytensors/1` -> `cozytensors/2` canonical checkpoint migrator,
//! CPU per-tensor numerical parity verifier, and TensorHub catalog inventory generator (`tfs-325`).
//!
//! Opens any `cozytensors/1` checkpoint unvalidated (handling legacy ComfyUI / third-party
//! carriers), classifies components to open namespaced `arch` tags, synthesizes complete canonical
//! typed `config` maps once, applies static execution-ready transforms, packs contiguous
//! 256B-aligned / 4 KiB-bounded group slabs into `cozytensors/2`, and optionally verifies
//! per-tensor CPU numerical parity (`0.0` exact diff for renames/repacks/widening/untiling;
//! `max_abs <= 1e-6` for F32 `weight_norm` / `ssm_a_log` / reciprocal global-scale folds).

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value as Json};

use crate::canonical::config::synthesize_config_for_arch;
use crate::canonical::detect::detect;
use crate::canonical::keys::is_depthwise_conv1d_key;
use crate::canonical::plan::{
    self, f32_slice_to_bf16_le_bytes, f32_slice_to_le_bytes, fold_weight_norm_dim0, As, Bytes, Make,
};
use crate::canonical::{self, *};
use crate::format::decode::elem;
use crate::format::{
    self, is_header, Body, Component, Config, Dtype, GroupKind, Header, Location, Metadata, Model,
    ObjectRef, PartBytes, Provenance, Tensor, Tree, Value, HEADER_FORMAT, HEADER_FORMAT_V2,
};
use crate::store::{Checkpoint, Error, ReadOnlyStore, Result, Store, StoreWriter};
use crate::writer::{Data, Writer};
use crate::ExecLayout;

/// Maximum permitted absolute error for F32 mathematical folds (`weight_norm`, `a_log`,
/// reciprocal global scale inversion). Exact renames, repacks, reshapes, nibble/cublas transcodes,
/// and scale widening require `0.0` exact bit parity.
pub const MAX_FOLD_ABS_DIFF: f32 = 1e-6;

/// Format tag for `tfs migrate-v2 inventory` manifests.
pub const INVENTORY_FORMAT: &str = "cozytensors.migrate_v2_inventory/1";

/// Options controlling `tfs migrate-v2`.
#[derive(Debug, Clone, Default)]
pub struct MigrateOptions {
    /// Independently decode and compare every logical tensor v1 vs v2 after writing.
    pub verify_parity: bool,
    /// Classify, synthesize canonical configs, and plan transforms without writing any blobs.
    pub dry_run: bool,
    /// Optional open namespaced `arch` override(s): `component_name -> arch`, or `"*"` as default
    /// fallback for unrecognized custom components (e.g. `"alice/my_dit/1"`).
    pub arch_overrides: BTreeMap<String, String>,
    /// When `true`, legacy non-canonical schemes with no direct canonical encoded equivalent
    /// (e.g. `fp8.blockwise`, `int8.rowwise`) are decoded into their plain logical dtype instead
    /// of refusing.
    pub dequantize_legacy: bool,
    /// Optional lane label to wrap the committed v2 header in a `cozytensors.tree/1` commit.
    pub lane: Option<String>,
}

/// Per-component migration statistics.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ComponentMigrationSummary {
    pub name: String,
    pub arch: String,
    pub input_tensors: usize,
    pub output_tensors: usize,
    pub dropped_training_tensors: Vec<String>,
    pub folded_weight_norm: usize,
    pub folded_a_log: usize,
    pub widened_scales: usize,
    pub reshaped_conv1d: usize,
    pub transcoded_layouts: usize,
    pub aligned_norm_bias: usize,
    pub groups: usize,
}

/// Numerical parity verification result for one migrated checkpoint.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParitySummary {
    pub verified_tensors: usize,
    pub exact_zero_diff_tensors: usize,
    pub folded_tensors: usize,
    pub verified_assets: usize,
    pub verified_ggml_tails: usize,
    pub max_fold_abs_diff: f32,
}

/// Result of migrating one `cozytensors/1` checkpoint to `cozytensors/2`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MigrationReport {
    pub source_header: ObjectRef,
    pub output_header: Option<ObjectRef>,
    pub output_tree: Option<ObjectRef>,
    pub dry_run: bool,
    pub components: Vec<ComponentMigrationSummary>,
    pub parity: Option<ParitySummary>,
}

/// Result of migrating a single checkpoint or an entire store of checkpoints.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BatchMigrationReport {
    pub migrated: Vec<MigrationReport>,
    pub skipped_already_v2: Vec<ObjectRef>,
}

/// One model release entry in a `tfs migrate-v2 inventory` manifest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InventoryEntry {
    pub model_ref: String,
    pub model_id: String,
    pub release: String,
    pub packages: Vec<String>,
    pub target_arches: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub lanes: Vec<InventoryLane>,
}

/// One concrete lane commitment from a Hub index JSON (`refs/**/*.json`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InventoryLane {
    pub lane: String,
    pub tree_sha256: String,
    pub tree_length: u64,
}

/// Structured manifest emitted by `tfs migrate-v2 inventory`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InventoryManifest {
    pub format: String,
    pub source: String,
    pub total_refs: usize,
    pub entries: Vec<InventoryEntry>,
}

// ============================================================================
// Unvalidated v1 Source Abstraction (Store, Portable File, Plain Folder)
// ============================================================================

trait V1Source {
    fn header_id(&self) -> &ObjectRef;
    fn header(&self) -> &Header;
    fn repo_files(&self) -> &BTreeMap<String, ObjectRef>;
    fn read_location(&self, loc: &Location) -> Result<Vec<u8>>;
    fn read_asset(&self, comp: &str, name: &str) -> Result<Vec<u8>>;
    fn read_repo_file(&self, path: &str) -> Result<Vec<u8>>;

    fn decode_tensor(&self, comp: &str, key: &str) -> Result<Vec<u8>> {
        let t = self
            .header()
            .tensor(comp, key)
            .ok_or_else(|| bad(format!("missing tensor {comp}/{key} in v1 source")))?;
        match &t.body {
            Body::Data(loc) => self.read_location(loc),
            Body::Encoded { encoding, parts } => {
                let mut owned: Vec<(&str, &Dtype, &[u64], Vec<u8>)> =
                    Vec::with_capacity(parts.len());
                for p in parts {
                    let bytes = self.read_location(&p.at())?;
                    owned.push((p.role.as_str(), &p.dtype, p.shape.as_slice(), bytes));
                }
                let mut map: BTreeMap<&str, PartBytes<'_>> = BTreeMap::new();
                for (role, dtype, shape, bytes) in &owned {
                    map.insert(
                        *role,
                        PartBytes {
                            dtype,
                            shape,
                            bytes: bytes.as_slice(),
                        },
                    );
                }
                Ok(format::decode(&t.dtype, &t.shape, encoding, &map)?)
            }
        }
    }
}

struct StoreCheckpointSource {
    ck: Checkpoint,
}

impl V1Source for StoreCheckpointSource {
    fn header_id(&self) -> &ObjectRef {
        self.ck.id()
    }
    fn header(&self) -> &Header {
        self.ck.header()
    }
    fn repo_files(&self) -> &BTreeMap<String, ObjectRef> {
        self.ck.repo_files()
    }
    fn read_location(&self, loc: &Location) -> Result<Vec<u8>> {
        let len = usize::try_from(loc.length)
            .map_err(|_| bad(format!("location length {} overflows usize", loc.length)))?;
        let mut buf = vec![0u8; len];
        if len > 0 {
            self.ck.bytes_into(loc, &mut buf)?;
        }
        Ok(buf)
    }
    fn read_asset(&self, comp: &str, name: &str) -> Result<Vec<u8>> {
        self.ck.asset(comp, name)
    }
    fn read_repo_file(&self, path: &str) -> Result<Vec<u8>> {
        self.ck.read_repo_file(path)
    }
}

struct PortableFileSource {
    path: PathBuf,
    id: ObjectRef,
    header: Header,
    offsets: BTreeMap<String, (u64, u64)>,
    empty_repo: BTreeMap<String, ObjectRef>,
}

impl PortableFileSource {
    fn open(path: &Path) -> Result<Self> {
        let (file, bytes, header) = cozytensors::store::file::header(path).map_err(map_ct_err)?;
        let actual_len = file
            .metadata()
            .map_err(|e| Error::Io {
                op: "stat",
                path: path.to_path_buf(),
                source: e,
            })?
            .len();
        let (entries, expected_len) =
            cozytensors::store::file::layout(&header, bytes.len() as u64)?;
        if actual_len != expected_len {
            return Err(bad(format!(
                "{}: complete portable checkpoint needs {expected_len} bytes, has {actual_len}",
                path.display()
            )));
        }
        let mut offsets = BTreeMap::new();
        for (start, obj) in entries {
            offsets.entry(obj.sha256).or_insert((start, obj.length));
        }
        Ok(Self {
            path: path.to_path_buf(),
            id: ObjectRef::of(&bytes),
            header,
            offsets,
            empty_repo: BTreeMap::new(),
        })
    }

    fn read_object_range(&self, obj: &ObjectRef, offset: u64, dst: &mut [u8]) -> Result<()> {
        let Some(&(base, len)) = self.offsets.get(&obj.sha256) else {
            return Err(Error::Absent(obj.sha256.clone()));
        };
        if offset.saturating_add(dst.len() as u64) > len {
            return Err(bad(format!(
                "{}: range {}+{} exceeds object length {len}",
                self.path.display(),
                offset,
                dst.len()
            )));
        }
        let mut f = File::open(&self.path).map_err(|e| Error::Io {
            op: "open",
            path: self.path.clone(),
            source: e,
        })?;
        f.seek(SeekFrom::Start(base + offset))
            .map_err(|e| Error::Io {
                op: "seek",
                path: self.path.clone(),
                source: e,
            })?;
        f.read_exact(dst).map_err(|e| Error::Io {
            op: "read",
            path: self.path.clone(),
            source: e,
        })?;
        Ok(())
    }
}

impl V1Source for PortableFileSource {
    fn header_id(&self) -> &ObjectRef {
        &self.id
    }
    fn header(&self) -> &Header {
        &self.header
    }
    fn repo_files(&self) -> &BTreeMap<String, ObjectRef> {
        &self.empty_repo
    }
    fn read_location(&self, loc: &Location) -> Result<Vec<u8>> {
        let len = usize::try_from(loc.length)
            .map_err(|_| bad(format!("location length {} overflows usize", loc.length)))?;
        let mut buf = vec![0u8; len];
        let mut pos = 0usize;
        for span in self.header.spans(loc) {
            let take = span.length as usize;
            let obj = &self.header.chunks[span.chunk];
            self.read_object_range(obj, span.start, &mut buf[pos..pos + take])?;
            pos += take;
        }
        Ok(buf)
    }
    fn read_asset(&self, comp: &str, name: &str) -> Result<Vec<u8>> {
        let c = self
            .header
            .component(comp)
            .ok_or_else(|| bad(format!("no component {comp:?}")))?;
        let obj = c
            .assets
            .get(name)
            .ok_or_else(|| bad(format!("no asset {comp}/{name}")))?;
        let len = usize::try_from(obj.length)
            .map_err(|_| bad(format!("asset {comp}/{name} length overflows usize")))?;
        let mut buf = vec![0u8; len];
        self.read_object_range(obj, 0, &mut buf)?;
        Ok(buf)
    }
    fn read_repo_file(&self, path: &str) -> Result<Vec<u8>> {
        Err(bad(format!("portable file has no repo file {path:?}")))
    }
}

struct FolderSource {
    dir: PathBuf,
    id: ObjectRef,
    header: Header,
    empty_repo: BTreeMap<String, ObjectRef>,
}

impl FolderSource {
    fn open(dir: &Path) -> Result<Self> {
        let (folder_dir, header_path) = if dir.is_file() {
            let parent = dir
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."))
                .to_path_buf();
            (parent, dir.to_path_buf())
        } else {
            let mut headers: Vec<String> = cozytensors::store::folder::files(dir, "")
                .map_err(map_ct_err)?
                .into_iter()
                .filter(|p| is_header(p))
                .collect();
            headers.sort();
            match headers.as_slice() {
                [one] => (dir.to_path_buf(), dir.join(one)),
                [] => {
                    return Err(bad(format!(
                        "{}: folder holds no .cozytensors header",
                        dir.display()
                    )));
                }
                _ => {
                    return Err(bad(format!(
                        "{}: folder holds multiple .cozytensors headers",
                        dir.display()
                    )));
                }
            }
        };
        let (file, bytes, header) =
            cozytensors::store::file::header(&header_path).map_err(map_ct_err)?;
        let file_len = file
            .metadata()
            .map_err(|e| Error::Io {
                op: "stat",
                path: header_path.clone(),
                source: e,
            })?
            .len();
        if file_len > bytes.len() as u64 {
            return Err(bad(format!(
                "{}: complete portable file passed to folder opener",
                header_path.display()
            )));
        }
        Ok(Self {
            dir: folder_dir,
            id: ObjectRef::of(&bytes),
            header,
            empty_repo: BTreeMap::new(),
        })
    }

    fn read_object(&self, obj: &ObjectRef, offset: u64, dst: &mut [u8]) -> Result<()> {
        let path = self.dir.join(format::CHUNKS_DIR).join(&obj.sha256);
        let mut f = File::open(&path).map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                Error::Absent(obj.sha256.clone())
            } else {
                Error::Io {
                    op: "open",
                    path: path.clone(),
                    source: e,
                }
            }
        })?;
        f.seek(SeekFrom::Start(offset)).map_err(|e| Error::Io {
            op: "seek",
            path: path.clone(),
            source: e,
        })?;
        f.read_exact(dst).map_err(|e| Error::Io {
            op: "read",
            path,
            source: e,
        })?;
        Ok(())
    }
}

impl V1Source for FolderSource {
    fn header_id(&self) -> &ObjectRef {
        &self.id
    }
    fn header(&self) -> &Header {
        &self.header
    }
    fn repo_files(&self) -> &BTreeMap<String, ObjectRef> {
        &self.empty_repo
    }
    fn read_location(&self, loc: &Location) -> Result<Vec<u8>> {
        let len = usize::try_from(loc.length)
            .map_err(|_| bad(format!("location length {} overflows usize", loc.length)))?;
        let mut buf = vec![0u8; len];
        let mut pos = 0usize;
        for span in self.header.spans(loc) {
            let take = span.length as usize;
            let obj = &self.header.chunks[span.chunk];
            self.read_object(obj, span.start, &mut buf[pos..pos + take])?;
            pos += take;
        }
        Ok(buf)
    }
    fn read_asset(&self, comp: &str, name: &str) -> Result<Vec<u8>> {
        let c = self
            .header
            .component(comp)
            .ok_or_else(|| bad(format!("no component {comp:?}")))?;
        let obj = c
            .assets
            .get(name)
            .ok_or_else(|| bad(format!("no asset {comp}/{name}")))?;
        let len = usize::try_from(obj.length)
            .map_err(|_| bad(format!("asset {comp}/{name} length overflows usize")))?;
        let mut buf = vec![0u8; len];
        self.read_object(obj, 0, &mut buf)?;
        Ok(buf)
    }
    fn read_repo_file(&self, path: &str) -> Result<Vec<u8>> {
        Err(bad(format!("folder source has no repo file {path:?}")))
    }
}

// ============================================================================
// Public Entrypoints
// ============================================================================

/// Migrate one opened `cozytensors/1` [`Checkpoint`] into a `cozytensors/2` checkpoint in
/// `dst_store`, optionally verifying CPU per-tensor numerical parity.
pub fn migrate_checkpoint(
    src: &Checkpoint,
    dst_store: &Store,
    opts: &MigrateOptions,
) -> Result<MigrationReport> {
    let source = StoreCheckpointSource { ck: src.clone() };
    migrate_source(&source, Some(dst_store), opts)
}

/// Migrate a `cozytensors/1` checkpoint file, plain folder, or entire local TensorFS store
/// (`--in`) into an output TensorFS store (`--out`).
///
/// When `in_path` is a TensorFS store directory:
/// - If `ref_filter` is `Some(target)` (a 64-hex digest, `sha256:<hex>`, or `org/name` ref),
///   migrates only the matching checkpoint(s).
/// - Otherwise migrates every distinct checkpoint referenced by `refs/` in the store.
pub fn migrate_path(
    in_path: &Path,
    out_store_root: Option<&Path>,
    ref_filter: Option<&str>,
    opts: &MigrateOptions,
) -> Result<BatchMigrationReport> {
    let out_writer = match (opts.dry_run, out_store_root) {
        (true, _) => None,
        (false, Some(root)) => {
            let mut w = StoreWriter::open_exclusive(root)?;
            w.complete_reconciliation(&Default::default(), &Default::default())?;
            Some(w)
        }
        (false, None) => {
            return Err(bad(
                "migrate-v2 requires --out <v2-store> unless --dry-run is set",
            ));
        }
    };
    let dst_store = out_writer.as_ref().map(|w| w.store().clone());

    let mut report = BatchMigrationReport {
        migrated: Vec::new(),
        skipped_already_v2: Vec::new(),
    };

    if is_store_dir(in_path) {
        let ro = ReadOnlyStore::open(in_path)?;
        let targets = collect_store_checkpoints(&ro, ref_filter)?;
        if targets.is_empty() {
            return Err(bad(format!(
                "no checkpoints found in store {}",
                in_path.display()
            )));
        }
        for (ck, default_lane) in targets {
            if ck.header().is_v2() {
                report.skipped_already_v2.push(ck.id().clone());
                continue;
            }
            let mut per_opts = opts.clone();
            if per_opts.lane.is_none() {
                per_opts.lane = default_lane;
            }
            let src = StoreCheckpointSource { ck };
            report
                .migrated
                .push(migrate_source(&src, dst_store.as_ref(), &per_opts)?);
        }
        return Ok(report);
    }

    if in_path.is_file() {
        let file = File::open(in_path).map_err(|e| Error::Io {
            op: "open",
            path: in_path.to_path_buf(),
            source: e,
        })?;
        let file_len = file
            .metadata()
            .map_err(|e| Error::Io {
                op: "stat",
                path: in_path.to_path_buf(),
                source: e,
            })?
            .len();
        drop(file);
        let (_, hdr_bytes, _) =
            cozytensors::store::file::header(in_path).map_err(map_ct_err)?;
        if file_len > hdr_bytes.len() as u64 {
            let src = PortableFileSource::open(in_path)?;
            if src.header().is_v2() {
                report.skipped_already_v2.push(src.header_id().clone());
            } else {
                report
                    .migrated
                    .push(migrate_source(&src, dst_store.as_ref(), opts)?);
            }
        } else {
            let src = FolderSource::open(in_path)?;
            if src.header().is_v2() {
                report.skipped_already_v2.push(src.header_id().clone());
            } else {
                report
                    .migrated
                    .push(migrate_source(&src, dst_store.as_ref(), opts)?);
            }
        }
        return Ok(report);
    }

    let src = FolderSource::open(in_path)?;
    if src.header().is_v2() {
        report.skipped_already_v2.push(src.header_id().clone());
    } else {
        report
            .migrated
            .push(migrate_source(&src, dst_store.as_ref(), opts)?);
    }
    Ok(report)
}

fn is_store_dir(path: &Path) -> bool {
    path.is_dir() && (path.join("blobs").is_dir() || path.join("refs").is_dir())
}

fn collect_store_checkpoints(
    ro: &ReadOnlyStore,
    ref_filter: Option<&str>,
) -> Result<Vec<(Checkpoint, Option<String>)>> {
    if let Some(filter) = ref_filter {
        let stripped = filter.strip_prefix("sha256:").unwrap_or(filter);
        if format::is_digest(stripped) {
            let ck = ro.checkpoint_by_digest_unvalidated(stripped)?;
            return Ok(vec![(ck, None)]);
        }
        let model_id = filter.split('@').next().unwrap_or(filter);
        let Some(model) = ro.get_ref(model_id)? else {
            return Err(bad(format!("ref {filter:?} not found in store")));
        };
        return checkpoints_from_models(ro, &[model]);
    }
    let models = ro.refs_best_effort()?;
    checkpoints_from_models(ro, &models)
}

fn checkpoints_from_models(
    ro: &ReadOnlyStore,
    models: &[Model],
) -> Result<Vec<(Checkpoint, Option<String>)>> {
    let mut seen: BTreeSet<String> = BTreeSet::new();
    let mut out = Vec::new();
    for m in models {
        for rel in &m.releases {
            for (lane, tree_ref) in &rel.lanes {
                if seen.insert(tree_ref.sha256.clone()) {
                    let ck = ro.at_checkpoint_unvalidated(tree_ref)?;
                    out.push((ck, Some(lane.clone())));
                }
            }
        }
        for tree_ref in &m.checkpoints {
            if seen.insert(tree_ref.sha256.clone()) {
                let ck = ro.at_checkpoint_unvalidated(tree_ref)?;
                out.push((ck, None));
            }
        }
    }
    Ok(out)
}

// ============================================================================
// Core Streaming Migration Pipeline + Parity Verification
// ============================================================================

#[derive(Debug, Clone)]
enum TransformOrigin {
    /// Identical logical value (rename, repack, 2D->3D reshape, scale F32 widening,
    /// `high_first`/`cublas_128x4` NVFP4 transcode, `comfy.asym_w4a8_int8`->`w4a8.convrot`,
    /// or exact dequantization): `0.0` exact bit diff.
    ExactFromV1 { v1_key: String },
    /// Deliberate 1D norm/bias cast to BF16: exact bit equality against `round_bf16(v1)`.
    Bf16AlignedFromV1 { v1_key: String },
    /// Pre-folded `weight_norm` (`weight_g`, `weight_v` -> F32 `weight`): `max_abs <= 1e-6`.
    WeightNormFold { v1_g_key: String, v1_v_key: String },
    /// Pre-folded `ssm_a` -> F32 `ssm_a_log = ln(-ssm_a)`: `max_abs <= 1e-6`.
    SsmALogFold { v1_key: String },
    /// Pre-concatenated F32 tensors (`audio_vae` QKV bias): `0.0` exact bit diff.
    ConcatF32FromV1 { v1_keys: Vec<String> },
    /// NVFP4 reciprocal `global_scale="divide"` -> `"multiply"` (`1.0 / g`): `max_abs <= 1e-6`.
    ReciprocalScaleTranscode { v1_key: String },
}

#[derive(Debug, Clone)]
struct PlannedTensor {
    v2_key: String,
    group_id: u32,
    group_kind: GroupKind,
    origin: TransformOrigin,
}

#[derive(Debug, Clone)]
struct PlannedComponent {
    name: String,
    arch: String,
    summary: ComponentMigrationSummary,
    tensors: Vec<PlannedTensor>,
}

fn migrate_source(
    src: &dyn V1Source,
    dst_store: Option<&Store>,
    opts: &MigrateOptions,
) -> Result<MigrationReport> {
    let v1_header = src.header();
    if v1_header.is_v2() {
        return Err(bad("source checkpoint is already cozytensors/2"));
    }

    let mut planned_components: Vec<PlannedComponent> =
        Vec::with_capacity(v1_header.components().len());

    let mut writer_opt = match (opts.dry_run, dst_store) {
        (true, _) => None,
        (false, Some(store)) => {
            let mut w = Writer::open(store, None, None)?;
            if let Some(p) = v1_header.pipeline() {
                w.pipeline(p.class.clone(), p.config.clone());
            }
            Some(w)
        }
        (false, None) => {
            return Err(bad("dst_store is required when dry_run is false"));
        }
    };

    for comp in v1_header.components() {
        let (arch, canonical_config) = classify(src, comp, v1_header, &opts.arch_overrides)?;
        let planned = migrate_component(
            src,
            comp,
            &arch,
            canonical_config,
            writer_opt.as_mut(),
            opts,
        )?;
        planned_components.push(planned);
    }

    let summaries: Vec<ComponentMigrationSummary> = planned_components
        .iter()
        .map(|p| p.summary.clone())
        .collect();

    if opts.dry_run {
        return Ok(MigrationReport {
            source_header: src.header_id().clone(),
            output_header: None,
            output_tree: None,
            dry_run: true,
            components: summaries,
            parity: None,
        });
    }

    let mut writer = writer_opt.expect("writer present when !dry_run");
    // Copy metadata, retiring legacy `native_quantization` and unifying under `provenance`.
    for (k, v) in &v1_header.metadata {
        if k == "native_quantization" || k == Provenance::KEY {
            continue;
        }
        writer.set_metadata(k, v.clone());
    }
    let provenance = build_v2_provenance(src.header_id(), &v1_header.metadata, &summaries);
    writer.set_metadata(Provenance::KEY, provenance);

    // Carry over repo files (README, LICENSE, side-file tables) when present.
    for repo_path in src.repo_files().keys() {
        let bytes = src.read_repo_file(repo_path)?;
        writer.repo_file(repo_path, &bytes)?;
    }

    let output_header = writer.commit()?;
    let store = dst_store.expect("dst_store present when !dry_run");

    let output_tree = if let Some(lane) = opts.lane.as_deref() {
        let tree = Tree::of(lane, output_header.clone(), writer.repo_files())?;
        Some(store.put_tree(&tree)?)
    } else {
        None
    };

    let parity = if opts.verify_parity {
        let v2_ck = store.checkpoint(&output_header)?;
        Some(verify_parity(src, &v2_ck, store, &planned_components)?)
    } else {
        None
    };

    Ok(MigrationReport {
        source_header: src.header_id().clone(),
        output_header: Some(output_header),
        output_tree,
        dry_run: false,
        components: summaries,
        parity,
    })
}

fn build_v2_provenance(
    source_header: &ObjectRef,
    v1_meta: &Metadata,
    summaries: &[ComponentMigrationSummary],
) -> Value {
    let mut arches_map = BTreeMap::new();
    for s in summaries {
        arches_map.insert(s.name.clone(), Value::Str(s.arch.clone()));
    }
    let mut plan = BTreeMap::new();
    plan.insert("from_format".into(), Value::Str(HEADER_FORMAT.into()));
    plan.insert("to_format".into(), Value::Str(HEADER_FORMAT_V2.into()));
    plan.insert("component_arches".into(), Value::Map(arches_map));
    if let Some(legacy_nq) = v1_meta.get("native_quantization") {
        plan.insert("migrated_native_quantization".into(), legacy_nq.clone());
    }
    if let Some(prev_prov) = v1_meta.get(Provenance::KEY) {
        plan.insert("previous_provenance".into(), prev_prov.clone());
    }
    let mut prov = BTreeMap::new();
    prov.insert("package".into(), Value::Str("tensorfs-tools".into()));
    prov.insert("release".into(), Value::Str(crate::VERSION.into()));
    prov.insert("recipe".into(), Value::Str("migrate-v2".into()));
    prov.insert("fingerprint".into(), Value::Str("cozytensors-v2/1".into()));
    prov.insert("source".into(), Value::Str(source_header.id()));
    prov.insert("plan".into(), Value::Map(plan));
    Value::Map(prov)
}

impl Bytes for (&dyn V1Source, &Component) {
    fn open(&self, tensor: usize, part: usize) -> Result<Box<dyn Read + '_>> {
        let at = self.1.tensors[tensor].locations()[part].1;
        Ok(Box::new(std::io::Cursor::new(self.0.read_location(&at)?)))
    }
}

fn migrate_component(
    src: &dyn V1Source,
    comp: &Component,
    arch: &str,
    config: Config,
    mut writer: Option<&mut Writer>,
    opts: &MigrateOptions,
) -> Result<PlannedComponent> {
    let foreign = if opts.dequantize_legacy { plan::Foreign::Decode } else { plan::Foreign::Refuse };
    let planned = plan::plan(comp, arch, foreign)?;
    if let Some(w) = writer.as_deref_mut() {
        let mut cw = w.component(&comp.name, comp.class.clone(), config, comp.config_file.as_deref())?;
        cw.set_arch(arch)?;
        for name in comp.assets.keys() {
            cw.asset(name, &src.read_asset(&comp.name, name)?)?;
        }
    }
    let mut summary = ComponentMigrationSummary {
        name: comp.name.clone(),
        arch: arch.to_owned(),
        input_tensors: comp.tensors.len(),
        output_tensors: planned.tensors.len(),
        dropped_training_tensors: planned.dropped,
        folded_weight_norm: 0,
        folded_a_log: 0,
        widened_scales: 0,
        reshaped_conv1d: 0,
        transcoded_layouts: 0,
        aligned_norm_bias: 0,
        groups: planned.tensors.iter().map(|o| o.group.0).collect::<BTreeSet<_>>().len(),
    };
    let mut tensors = Vec::with_capacity(planned.tensors.len());
    for out in &planned.tensors {
        // Which of a decay's two forms was written; a dry run reads no values and plans the first.
        let mut written: Option<PlannedTensor> = None;
        let mut put = |out: &plan::Out, data: Option<Data<'_>>| -> Result<()> {
            if let (Some(w), Some(data)) = (writer.as_deref_mut(), data) {
                w.get(&comp.name).with_group(out.group.0, out.group.1)?.put(&out.key, &out.dtype, &out.shape, data)?;
            }
            written = Some(PlannedTensor {
                v2_key: out.key.clone(),
                group_id: out.group.0,
                group_kind: out.group.1,
                origin: origin(comp, &out.make, &mut summary),
            });
            Ok(())
        };
        match opts.dry_run {
            true => put(out, None)?,
            false => plan::make(comp, out, &(src, comp), &mut |out, data| put(out, Some(data)))?,
        }
        summary.reshaped_conv1d += usize::from(is_depthwise_conv1d_key(&out.key) && source_rank(comp, &out.make) == Some(2));
        tensors.extend(written);
    }
    Ok(PlannedComponent { name: comp.name.clone(), arch: arch.to_owned(), summary, tensors })
}

/// The rank of the one tensor an unfolded one is made from.
fn source_rank(comp: &Component, make: &Make) -> Option<usize> {
    match make {
        Make::Copy(i) | Make::Parts(i, ..) | Make::Bf16(i) | Make::Decode(i) => Some(comp.tensors[*i].shape.len()),
        _ => None,
    }
}

/// What the parity check holds a tensor made by `make` to, counted in `summary`.
fn origin(comp: &Component, make: &Make, summary: &mut ComponentMigrationSummary) -> TransformOrigin {
    let key = |i: &usize| comp.tensors[*i].key.clone();
    match make {
        Make::Copy(i) => TransformOrigin::ExactFromV1 { v1_key: key(i) },
        Make::Parts(i, encoding, parts) => {
            let Body::Encoded { encoding: was, .. } = &comp.tensors[*i].body else { unreachable!("planned from parts") };
            let widened = parts.iter().any(|p| p.read == As::F32);
            summary.widened_scales += usize::from(widened);
            summary.transcoded_layouts += usize::from(!widened && was != encoding);
            match parts.iter().any(|p| p.read == As::Reciprocal) {
                true => TransformOrigin::ReciprocalScaleTranscode { v1_key: key(i) },
                false => TransformOrigin::ExactFromV1 { v1_key: key(i) },
            }
        }
        Make::Bf16(i) => {
            summary.aligned_norm_bias += 1;
            TransformOrigin::Bf16AlignedFromV1 { v1_key: key(i) }
        }
        Make::Decode(i) => {
            summary.transcoded_layouts += 1;
            TransformOrigin::ExactFromV1 { v1_key: key(i) }
        }
        Make::WeightNorm { g, v } => {
            summary.folded_weight_norm += 1;
            TransformOrigin::WeightNormFold { v1_g_key: key(g), v1_v_key: key(v) }
        }
        Make::Join(pieces) => TransformOrigin::ConcatF32FromV1 { v1_keys: pieces.iter().map(key).collect() },
        Make::DecayLog(i, _) => {
            summary.folded_a_log += 1;
            TransformOrigin::SsmALogFold { v1_key: key(i) }
        }
    }
}

// ============================================================================
// Built-in CPU Per-Tensor Numerical Parity Verifier
// ============================================================================

/// Returns `true` when `v1` and `v2` are both `Body::Encoded` with identical logical `dtype`,
/// `shape`, `encoding` (scheme + params), and ordered part `(role, dtype, shape, length)` metadata.
///
/// When this holds for a canonical `cozytensors/2` tensor and `check_tensor_metadata(v2)` passes,
/// every part's raw stored bytes can be compared byte-for-byte (`v1_part == v2_part`). Because
/// `format::decode` is a pure deterministic function of `(dtype, shape, encoding, parts)`, raw
/// part byte equality proves exact `0.0` bit-identical parity without running slow single-threaded
/// software dequantization / Hadamard inverse rotations twice per tensor.
fn can_verify_verbatim_encoded(v1: &Tensor, v2: &Tensor) -> bool {
    if v1.dtype != v2.dtype || v1.shape != v2.shape {
        return false;
    }
    let (
        Body::Encoded {
            encoding: v1_enc,
            parts: v1_parts,
        },
        Body::Encoded {
            encoding: v2_enc,
            parts: v2_parts,
        },
    ) = (&v1.body, &v2.body)
    else {
        return false;
    };
    if v1_enc != v2_enc || v1_parts.len() != v2_parts.len() {
        return false;
    }
    v1_parts.iter().zip(v2_parts.iter()).all(|(p1, p2)| {
        p1.role == p2.role
            && p1.dtype == p2.dtype
            && p1.shape == p2.shape
            && p1.length == p2.length
    })
}

fn verify_parity(
    v1: &dyn V1Source,
    v2: &Checkpoint,
    dst_store: &Store,
    planned: &[PlannedComponent],
) -> Result<ParitySummary> {
    let v2_hdr = v2.header();
    if !v2_hdr.is_v2() {
        return Err(bad("parity check failed: output header is not cozytensors/2"));
    }
    if v2_hdr.components().len() != planned.len() {
        return Err(bad(format!(
            "parity check failed: output component count {} != expected {}",
            v2_hdr.components().len(),
            planned.len()
        )));
    }

    let mut summary = ParitySummary {
        verified_tensors: 0,
        exact_zero_diff_tensors: 0,
        folded_tensors: 0,
        verified_assets: 0,
        verified_ggml_tails: 0,
        max_fold_abs_diff: 0.0,
    };
    let mut cached_v2_chunk: Option<(usize, Vec<u8>)> = None;

    for comp_plan in planned {
        let name = &comp_plan.name;
        let v1_comp = v1
            .header()
            .component(name)
            .ok_or_else(|| bad(format!("parity: missing v1 component {name:?}")))?;
        let v2_comp = v2.component(name)?;
        if v2_hdr.component_arch(name) != Some(comp_plan.arch.as_str()) {
            return Err(bad(format!(
                "parity: component {name:?} arch {:?} != expected {:?}",
                v2_hdr.component_arch(name),
                comp_plan.arch
            )));
        }
        if v2_comp.tensors.len() != comp_plan.tensors.len() {
            return Err(bad(format!(
                "parity: component {name:?} tensor count {} != expected {}",
                v2_comp.tensors.len(),
                comp_plan.tensors.len()
            )));
        }

        // Verify companion assets byte-for-byte.
        for asset_name in v1_comp.assets.keys() {
            let a1 = v1.read_asset(name, asset_name)?;
            let a2 = v2.asset(name, asset_name)?;
            if a1 != a2 {
                return Err(bad(format!(
                    "parity mismatch on asset {name}/{asset_name}: {} bytes vs {} bytes",
                    a1.len(),
                    a2.len()
                )));
            }
            summary.verified_assets += 1;
        }

        // Verify every output tensor against its v1 source lineage.
        for tp in &comp_plan.tensors {
            let v2_tensor = v2.tensor(name, &tp.v2_key)?;
            if v2_hdr.tensor_group_id(name, &tp.v2_key) != Some(tp.group_id) {
                return Err(bad(format!(
                    "parity: {name}/{} group_id {:?} != expected {}",
                    tp.v2_key,
                    v2_hdr.tensor_group_id(name, &tp.v2_key),
                    tp.group_id
                )));
            }
            let declared_kind = v2_hdr
                .component_groups(name)
                .and_then(|g| g.get(&tp.group_id))
                .map(|m| m.kind);
            if declared_kind != Some(tp.group_kind) {
                return Err(bad(format!(
                    "parity: {name}/{} group {} kind {:?} != expected {:?}",
                    tp.v2_key, tp.group_id, declared_kind, tp.group_kind
                )));
            }
            // Verify physical GGML 512-element zeroed row tail in the committed v2 chunk bytes.
            let v2_layout = ExecLayout::validate_canonical_v2(v2_tensor);
            if let Ok(ExecLayout::Ggml(_)) = v2_layout {
                let placement = ExecLayout::ggml_placement(v2_tensor)?;
                if placement.zeroed_tail_bytes > 0 {
                    let loc = v2_tensor.locations()[0].1;
                    let total = usize::try_from(placement.alloc_bytes)
                        .map_err(|_| bad("ggml alloc_bytes overflows usize"))?;
                    let mut backing = vec![0u8; total];
                    let mut pos = 0usize;
                    let mut c = loc.chunk as usize;
                    let mut off = loc.offset;
                    while pos < total {
                        let chunk_ref = v2_hdr.chunks.get(c).ok_or_else(|| {
                            bad(format!(
                                "parity: {name}/{} GGML tail references out-of-range chunk {c}",
                                tp.v2_key
                            ))
                        })?;
                        if cached_v2_chunk.as_ref().is_none_or(|(idx, _)| *idx != c) {
                            let bytes = dst_store.read(chunk_ref)?;
                            cached_v2_chunk = Some((c, bytes));
                        }
                        let chunk_bytes = &cached_v2_chunk.as_ref().expect("chunk cache populated").1;
                        let off_usize = usize::try_from(off).map_err(|_| {
                            bad(format!(
                                "parity: {name}/{} GGML tail offset {off} overflows usize",
                                tp.v2_key
                            ))
                        })?;
                        let avail = chunk_bytes.len().saturating_sub(off_usize);
                        if avail == 0 {
                            return Err(bad(format!(
                                "parity: {name}/{} GGML tail offset {off} exceeds chunk {c} length {}",
                                tp.v2_key,
                                chunk_bytes.len()
                            )));
                        }
                        let take = (total - pos).min(avail);
                        backing[pos..pos + take]
                            .copy_from_slice(&chunk_bytes[off_usize..off_usize + take]);
                        pos += take;
                        c += 1;
                        off = 0;
                    }
                    cozytensors::validate_ggml_row_tail_zeroed(&placement, &backing)?;
                }
                summary.verified_ggml_tails += 1;
            }

            match &tp.origin {
                TransformOrigin::ExactFromV1 { v1_key } => {
                    let v1_t = v1
                        .header()
                        .tensor(name, v1_key)
                        .ok_or_else(|| bad(format!("parity: missing v1 {name}/{v1_key}")))?;
                    if v1_t.dtype != v2_tensor.dtype {
                        return Err(bad(format!(
                            "parity failure on {name}/{} (from v1 {v1_key}): dtype mismatch (v1={}, v2={})",
                            tp.v2_key, v1_t.dtype, v2_tensor.dtype
                        )));
                    }
                    if can_verify_verbatim_encoded(v1_t, v2_tensor) && v2_layout.is_ok() {
                        format::decode::check_tensor_metadata(v2_tensor)?;
                        let (
                            Body::Encoded { parts: v1_parts, .. },
                            Body::Encoded { parts: v2_parts, .. },
                        ) = (&v1_t.body, &v2_tensor.body)
                        else {
                            unreachable!("can_verify_verbatim_encoded requires both Body::Encoded");
                        };
                        for (p1, p2) in v1_parts.iter().zip(v2_parts.iter()) {
                            let v1_part = v1.read_location(&p1.at())?;
                            let v2_len = usize::try_from(p2.length).map_err(|_| {
                                bad(format!(
                                    "parity: {name}/{} part {:?} length {} overflows usize",
                                    tp.v2_key, p2.role, p2.length
                                ))
                            })?;
                            let mut v2_part = vec![0u8; v2_len];
                            if v2_len > 0 {
                                v2.bytes_into(&p2.at(), &mut v2_part)?;
                            }
                            if v1_part != v2_part {
                                return Err(bad(format!(
                                    "parity failure on {name}/{} part {:?} (from v1 {v1_key}): expected 0.0 exact diff, raw part bytes differ (v1={} B, v2={} B)",
                                    tp.v2_key,
                                    p2.role,
                                    v1_part.len(),
                                    v2_part.len()
                                )));
                            }
                        }
                    } else {
                        let v2_bytes = v2.read(name, &tp.v2_key)?;
                        let v1_bytes = v1.decode_tensor(name, v1_key)?;
                        if v1_bytes != v2_bytes {
                            return Err(bad(format!(
                                "parity failure on {name}/{} (from v1 {v1_key}): expected 0.0 exact diff, bytes differ (v1={} B, v2={} B)",
                                tp.v2_key,
                                v1_bytes.len(),
                                v2_bytes.len()
                            )));
                        }
                    }
                    summary.exact_zero_diff_tensors += 1;
                }
                TransformOrigin::Bf16AlignedFromV1 { v1_key } => {
                    let v2_bytes = v2.read(name, &tp.v2_key)?;
                    let v1_t = v1
                        .header()
                        .tensor(name, v1_key)
                        .ok_or_else(|| bad(format!("parity: missing v1 {name}/{v1_key}")))?;
                    let v1_bytes = v1.decode_tensor(name, v1_key)?;
                    let expected = f32_slice_to_bf16_le_bytes(&elem::floats(&v1_t.dtype, &v1_bytes));
                    if expected != v2_bytes {
                        return Err(bad(format!(
                            "parity failure on BF16-aligned {name}/{} (from v1 {v1_key}): bytes differ from round_bf16(v1)",
                            tp.v2_key
                        )));
                    }
                    summary.exact_zero_diff_tensors += 1;
                }
                TransformOrigin::ConcatF32FromV1 { v1_keys } => {
                    let v2_bytes = v2.read(name, &tp.v2_key)?;
                    let mut expected_f32 = Vec::new();
                    for k in v1_keys {
                        let t_piece = v1
                            .header()
                            .tensor(name, k)
                            .ok_or_else(|| bad(format!("parity: missing v1 {name}/{k}")))?;
                        let raw = v1.decode_tensor(name, k)?;
                        expected_f32.extend(elem::floats(&t_piece.dtype, &raw));
                    }
                    let expected = f32_slice_to_le_bytes(&expected_f32);
                    if expected != v2_bytes {
                        return Err(bad(format!(
                            "parity failure on concatenated {name}/{}: expected 0.0 exact diff",
                            tp.v2_key
                        )));
                    }
                    summary.exact_zero_diff_tensors += 1;
                }
                TransformOrigin::WeightNormFold { v1_g_key, v1_v_key } => {
                    let v2_bytes = v2.read(name, &tp.v2_key)?;
                    let g_t = v1
                        .header()
                        .tensor(name, v1_g_key)
                        .ok_or_else(|| bad(format!("parity: missing v1 {name}/{v1_g_key}")))?;
                    let v_t = v1
                        .header()
                        .tensor(name, v1_v_key)
                        .ok_or_else(|| bad(format!("parity: missing v1 {name}/{v1_v_key}")))?;
                    let g_f32 = elem::floats(&g_t.dtype, &v1.decode_tensor(name, v1_g_key)?);
                    let v_f32 = elem::floats(&v_t.dtype, &v1.decode_tensor(name, v1_v_key)?);
                    let dim0 = v_t.shape[0] as usize;
                    let inner: usize = v_t.shape[1..].iter().map(|&d| d as usize).product();
                    let expected = fold_weight_norm_dim0(&g_f32, &v_f32, dim0, inner)?;
                    let actual = elem::floats(&v2_tensor.dtype, &v2_bytes);
                    let max_abs = max_abs_diff(&expected, &actual, name, &tp.v2_key)?;
                    if max_abs > MAX_FOLD_ABS_DIFF {
                        return Err(bad(format!(
                            "parity failure on weight_norm {name}/{}: max_abs={max_abs:e} > {MAX_FOLD_ABS_DIFF:e}",
                            tp.v2_key
                        )));
                    }
                    summary.max_fold_abs_diff = summary.max_fold_abs_diff.max(max_abs);
                    summary.folded_tensors += 1;
                }
                TransformOrigin::SsmALogFold { v1_key } => {
                    let v2_bytes = v2.read(name, &tp.v2_key)?;
                    let a_t = v1
                        .header()
                        .tensor(name, v1_key)
                        .ok_or_else(|| bad(format!("parity: missing v1 {name}/{v1_key}")))?;
                    let a_f32 = elem::floats(&a_t.dtype, &v1.decode_tensor(name, v1_key)?);
                    let expected: Vec<f32> = a_f32.iter().map(|&v| (-v).ln()).collect();
                    let actual = elem::floats(&v2_tensor.dtype, &v2_bytes);
                    let max_abs = max_abs_diff(&expected, &actual, name, &tp.v2_key)?;
                    if max_abs > MAX_FOLD_ABS_DIFF {
                        return Err(bad(format!(
                            "parity failure on ssm_a_log {name}/{}: max_abs={max_abs:e} > {MAX_FOLD_ABS_DIFF:e}",
                            tp.v2_key
                        )));
                    }
                    summary.max_fold_abs_diff = summary.max_fold_abs_diff.max(max_abs);
                    summary.folded_tensors += 1;
                }
                TransformOrigin::ReciprocalScaleTranscode { v1_key } => {
                    let v2_bytes = v2.read(name, &tp.v2_key)?;
                    let v1_t = v1
                        .header()
                        .tensor(name, v1_key)
                        .ok_or_else(|| bad(format!("parity: missing v1 {name}/{v1_key}")))?;
                    let expected = elem::floats(&v1_t.dtype, &v1.decode_tensor(name, v1_key)?);
                    let actual = elem::floats(&v2_tensor.dtype, &v2_bytes);
                    let max_abs = max_abs_diff(&expected, &actual, name, &tp.v2_key)?;
                    if max_abs > MAX_FOLD_ABS_DIFF {
                        return Err(bad(format!(
                            "parity failure on reciprocal NVFP4 {name}/{}: max_abs={max_abs:e} > {MAX_FOLD_ABS_DIFF:e}",
                            tp.v2_key
                        )));
                    }
                    summary.max_fold_abs_diff = summary.max_fold_abs_diff.max(max_abs);
                    summary.folded_tensors += 1;
                }
            }
            summary.verified_tensors += 1;
        }
    }

    Ok(summary)
}

fn max_abs_diff(expected: &[f32], actual: &[f32], comp: &str, key: &str) -> Result<f32> {
    if expected.len() != actual.len() {
        return Err(bad(format!(
            "parity failure on {comp}/{key}: element count {} != {}",
            actual.len(),
            expected.len()
        )));
    }
    let mut max_abs = 0.0f32;
    for (i, (&e, &a)) in expected.iter().zip(actual.iter()).enumerate() {
        if e.is_nan() && a.is_nan() {
            continue;
        }
        if !e.is_finite() || !a.is_finite() {
            return Err(bad(format!(
                "parity failure on {comp}/{key}[{i}]: non-finite value (expected={e}, actual={a})"
            )));
        }
        let d = (e - a).abs();
        if d > max_abs {
            max_abs = d;
        }
    }
    Ok(max_abs)
}

/// `comp`'s architecture, as `overrides` name it or as it is detected, and its complete config. An unrecognized one is
/// refused: a migration's caller names it.
fn classify(
    src: &dyn V1Source,
    comp: &Component,
    header: &Header,
    overrides: &BTreeMap<String, String>,
) -> Result<(String, Config)> {
    let stated = canonical::stated(comp, &|name| src.read_asset(&comp.name, name).ok());
    let arch = match canonical::named(overrides, comp)? {
        Some(arch) => arch.to_owned(),
        None => detect(comp, &stated, header.components(), &header.metadata)
            .ok_or_else(|| {
                bad(format!(
                    "component {:?} ({}): architecture not recognized; name it with --arch {}=<namespace>/<major>, or \
                     keep it as it is with --arch {}={COZY_ARCH_UNRECOGNIZED}",
                    comp.name, comp.class.name, comp.name, comp.name
                ))
            })?
            .to_owned(),
    };
    let config = synthesize_config_for_arch(&arch, comp, &stated)?;
    Ok((arch, config))
}

// ============================================================================
// Hub Catalog Inventory Generator (`tfs migrate-v2 inventory`)
// ============================================================================

/// Built-in snapshot of `cozy-model-catalog` external model refs (`org/name@version`,
/// owning package slug, target `cozytensors/2` arch hints) so `tfs migrate-v2 inventory`
/// produces a complete manifest even outside a git checkout.
const BUILTIN_CATALOG_REFS: &[(&str, &str)] = &[
    ("alibaba-pai/minimax-h3-turbo-lora@1.0.1", "minimax-h3"),
    ("alibaba-pai/qwen-image-2.1-fun-acc@0.1.1", "qwen-image-2"),
    ("alissonerdx/minimax-h3-character-swap@0.1.0", "minimax-h3"),
    ("alissonerdx/minimax-h3-head-swap@0.1.0", "minimax-h3"),
    ("alissonerdx/minimax-h3-motion-transfer@0.1.0", "minimax-h3"),
    ("alissonerdx/minimax-h3-style-transfer@0.1.0", "minimax-h3"),
    ("alissonerdx/minimax-h3-vfx-edit@0.1.0", "minimax-h3"),
    ("atomicchat/qwen-image-2.1-text-encoder-abliterated@0.2.1", "qwen-image-2"),
    ("ausboss/restore@0.1.0", "qwen-image-2"),
    ("black-forest-labs/flux-2-klein-9b@0.1.0", "flux-2"),
    ("black-forest-labs/flux-3-klein@0.1.0", "flux.3-klein"),
    ("black-forest-labs/flux-3-klein-base@0.1.0", "flux.3-klein"),
    ("black-forest-labs/flux-3-klein-upsampler@0.2.0", "flux.3-klein"),
    ("briaai/fibo-2-dev@0.1.1", "fibo-2"),
    ("briaai/fibo-2-edit-turbo@0.2.0", "fibo-2"),
    ("briaai/fibo-edit-vlm@0.1.0", "fibo-2"),
    ("briaai/fibo-vlm@0.1.0", "fibo-2"),
    ("briaai/rmbg-3.0@0.1.0", "rmbg-3"),
    ("bytedance-seed/seedvr2-7b@0.1.1", "seedvr2"),
    ("chinoll/moss-image-edit@0.1.0", "moss-image"),
    ("cierpliwy/inpaint-edit@0.1.0", "krea-2"),
    ("cierpliwy/lineart-edit@0.1.0", "krea-2"),
    ("circlestone-labs/anima@1.0.0", "anima"),
    ("conradlocke/identity-edit@0.1.0", "krea-2"),
    ("darrellbest/qwen-image-2.1-pe-i2i-abliterated@0.1.0", "qwen-image-2"),
    ("deepinsight/buffalo-l@0.1.1", "sdxl"),
    ("dreamfast/qwen3-vl-4b-heretic@0.1.2", "krea-2"),
    ("dreamfast/qwen3-vl-4b-heretic-fibo@0.2.0", "fibo-2"),
    ("dreamfast/qwen3-vl-4b-heretic-klein@0.2.0", "flux.3-klein"),
    ("efficient-large-model/open-h3-regenerate-2k@0.1.0", "minimax-h3"),
    ("fal/auraface@0.1.1", "face-identity"),
    ("fal/flux-2-dev-turbo@0.2.0", "flux-2"),
    ("facebook/sam-3.1@0.1.0", "sam3"),
    ("google/gemma-4-e2b-it@0.2.0", "ltx-2.5"),
    ("h94/ip-adapter-faceid-plusv2-sdxl@0.1.1", "sdxl"),
    ("h94/ip-adapter-faceid-plusv2-sdxl-lora@0.1.1", "sdxl"),
    ("h94/ip-adapter-plus-sdxl-vit-h@0.1.0", "sdxl"),
    ("hidream-ai/hidream-o1@0.1.0", "hidream-o1"),
    ("hidream-ai/hidream-o1-dev@0.1.0", "hidream-o1"),
    ("ideogram-ai/ideogram-4-6-dev@0.1.0", "ideogram-4-6"),
    ("ideogram-ai/ideogram-4-6-magic-prompt-lora@0.1.0", "ideogram-4-6"),
    ("igorls/gemma-4-12b-it-heretic-v1-ltx-2.5@0.1.0", "ltx-2.5"),
    ("kandinskylab/kandinsky-6.0-pro-distill-5s@0.1.0", "kandinsky-6"),
    ("kandinskylab/kandinsky-6.0-vsr-2.0-distilled2steps@0.1.0", "kandinsky-6"),
    ("kohya-ss/lllite-inpainting@0.1.0", "anima"),
    ("kopper/relayvsr@0.2.1", "relayvsr"),
    ("krea/krea-2@0.1.0", "krea-2"),
    ("krea/krea-2-turbo@0.1.0", "krea-2"),
    ("laion/clip-vit-h-14-laion2b-s32b-b79k@0.1.0", "sdxl"),
    ("lbh-123-ai/h3-latent-upscaler@0.1.2", "minimax-h3"),
    ("lightricks/ltx-2.5@0.2.0", "ltx-2.5"),
    ("llmfan46/qwen3.8-27b-uncensored-heretic-native-mtp-preserved@0.1.0", "qwen3"),
    ("llmfan46/qwen3-vl-32b-instruct-ultra-uncensored-heretic@0.1.1", "minimax-h3"),
    ("madebyollin/texture-fix-vae@0.3.0", "qwen-image-2"),
    ("matlowai/orb360@0.1.1", "orbit"),
    ("minimaxai/minimax-h3@1.0.0-rc.8", "minimax-h3"),
    ("minimaxai/minimax-h3-image@0.1.1", "minimax-h3-image"),
    ("minimaxai/minimax-h3-image-pe@0.1.0", "minimax-h3-image"),
    ("opencv/yunet-2023mar@0.1.1", "face-identity"),
    ("openmoss-team/moss-image@0.1.1", "moss-image"),
    ("openuncensored/qwen4-35b-a3b-uncensored@0.4.0-rc.1", "qwen4"),
    ("patil/depth-control@0.1.0", "krea-2"),
    ("pottokao/moss-image-text-encoder-heretic@0.2.0", "moss-image"),
    ("pottokao/qwen-image-2.1-pe-t2i-abliterated@0.1.0", "qwen-image-2"),
    ("prunaai/p-h3-image@0.2.1", "p-h3-image"),
    ("qwen/qwen3.5-9b@0.2.0", "qwen3.5"),
    ("qwen/qwen3.6-35b-a3b@0.1.0", "qwen3.6"),
    ("qwen/qwen3-vl-8b-instruct@0.1.1", "ideogram-4-6"),
    ("qwen/qwen-image-2.1@0.1.0", "qwen-image-2"),
    ("stabilityai/sdxl@1.0.0", "sdxl"),
    ("tencent/hunyuan-image-3-instruct@0.1.1", "hunyuan-image-3"),
    ("tencent/hunyuan-image-3-instruct-distil@0.1.1", "hunyuan-image-3"),
    ("tencent/hy-nomas@0.1.0", "hy-nomas"),
    ("tencent/hy-nomas-qwen2-5-vl-7b@0.1.0", "hy-nomas"),
    ("thedeoxen/moss-image-canny-controlnet@0.1.0", "moss-image"),
    ("thedeoxen/moss-image-depth-controlnet@0.1.0", "moss-image"),
    ("thedeoxen/moss-image-lineart-controlnet@0.1.0", "moss-image"),
    ("thedeoxen/moss-image-pose-controlnet@0.1.0", "moss-image"),
    ("thedeoxen/moss-image-scribble-controlnet@0.1.0", "moss-image"),
    ("thedeoxen/pose-control@0.1.0", "krea-2"),
    ("xinsir/controlnet-union-sdxl-promax@0.1.0", "sdxl"),
    ("zhengpeng7/birefnet@0.1.0", "birefnet"),
];

/// Generate a structured batch-migration inventory from `crates/cozy-model-catalog/src`
/// (scanning live source files when `catalog_root` is given or auto-discovered, else using
/// [`BUILTIN_CATALOG_REFS`]).
pub fn generate_catalog_inventory(catalog_root: Option<&Path>) -> Result<InventoryManifest> {
    let mut by_ref: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut scanned = false;

    if let Some(root) = catalog_root {
        scan_catalog_dir(root, &mut by_ref)?;
        scanned = true;
    } else {
        let default_catalog = Path::new("crates/cozy-model-catalog/src");
        if default_catalog.is_dir() {
            scan_catalog_dir(default_catalog, &mut by_ref)?;
            let models_dir = Path::new("crates/models");
            if models_dir.is_dir() {
                scan_catalog_dir(models_dir, &mut by_ref)?;
            }
            scanned = !by_ref.is_empty();
        }
    }

    if !scanned {
        for &(model_ref, pkg) in BUILTIN_CATALOG_REFS {
            by_ref
                .entry(model_ref.to_owned())
                .or_default()
                .insert(pkg.to_owned());
        }
    }

    let entries: Vec<InventoryEntry> = by_ref
        .into_iter()
        .map(|(model_ref, pkgs)| {
            let (model_id, release) = model_ref
                .split_once('@')
                .map(|(m, r)| (m.to_owned(), r.to_owned()))
                .unwrap_or_else(|| (model_ref.clone(), String::new()));
            let target_arches = target_arch_hints(&model_id);
            InventoryEntry {
                model_ref,
                model_id,
                release,
                packages: pkgs.into_iter().collect(),
                target_arches,
                lanes: Vec::new(),
            }
        })
        .collect();

    Ok(InventoryManifest {
        format: INVENTORY_FORMAT.to_owned(),
        source: if scanned {
            "cozy-model-catalog".to_owned()
        } else {
            "builtin-catalog".to_owned()
        },
        total_refs: entries.len(),
        entries,
    })
}

/// Generate a structured batch-migration inventory from a TensorHub index JSON file or a
/// `refs/` directory containing `cozytensors.model/1` JSON files.
pub fn generate_hub_index_inventory(hub_index: &Path) -> Result<InventoryManifest> {
    let mut models: Vec<Model> = Vec::new();
    if hub_index.is_dir() {
        let mut stack = vec![hub_index.to_path_buf()];
        while let Some(dir) = stack.pop() {
            let entries = fs::read_dir(&dir).map_err(|e| Error::Io {
                op: "list",
                path: dir.clone(),
                source: e,
            })?;
            for entry in entries.flatten() {
                let p = entry.path();
                if p.is_dir() {
                    stack.push(p);
                } else if p.extension().and_then(|e| e.to_str()) == Some("json") {
                    let bytes = fs::read(&p).map_err(|e| Error::Io {
                        op: "read",
                        path: p.clone(),
                        source: e,
                    })?;
                    models.push(Model::from_json(&bytes)?);
                }
            }
        }
    } else {
        let bytes = fs::read(hub_index).map_err(|e| Error::Io {
            op: "read",
            path: hub_index.to_path_buf(),
            source: e,
        })?;
        let doc: Json = serde_json::from_slice(&bytes)
            .map_err(|e| bad(format!("{}: invalid JSON: {e}", hub_index.display())))?;
        let list = if let Some(arr) = doc.as_array() {
            arr
        } else if let Some(arr) = doc.get("models").and_then(Json::as_array) {
            arr
        } else {
            return Err(bad(format!(
                "{}: expected a JSON array of cozytensors.model/1 documents or {{\"models\": [...]}}",
                hub_index.display()
            )));
        };
        for item in list {
            let item_bytes = serde_json::to_vec(item)
                .map_err(|e| bad(format!("serialize model entry: {e}")))?;
            models.push(Model::from_json(&item_bytes)?);
        }
    }

    models.sort_by(|a, b| a.name.cmp(&b.name));
    let mut entries = Vec::new();
    for m in models {
        let target_arches = target_arch_hints(&m.name);
        for rel in m.releases {
            let lanes = rel
                .lanes
                .into_iter()
                .map(|(lane, obj)| InventoryLane {
                    lane,
                    tree_sha256: obj.sha256,
                    tree_length: obj.length,
                })
                .collect();
            entries.push(InventoryEntry {
                model_ref: format!("{}@{}", m.name, rel.version),
                model_id: m.name.clone(),
                release: rel.version,
                packages: Vec::new(),
                target_arches: target_arches.clone(),
                lanes,
            });
        }
    }

    Ok(InventoryManifest {
        format: INVENTORY_FORMAT.to_owned(),
        source: format!("hub-index:{}", hub_index.display()),
        total_refs: entries.len(),
        entries,
    })
}

fn scan_catalog_dir(root: &Path, out: &mut BTreeMap<String, BTreeSet<String>>) -> Result<()> {
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let rd = fs::read_dir(&dir).map_err(|e| Error::Io {
            op: "list",
            path: dir.clone(),
            source: e,
        })?;
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_dir() {
                stack.push(p);
                continue;
            }
            if p.extension().and_then(|e| e.to_str()) != Some("rs") {
                continue;
            }
            let file_name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if file_name == "lib.rs" || file_name == "mod.rs" || file_name == "targets.gen.rs" {
                continue;
            }
            // Only read `catalog.rs` when scanning `crates/models/`.
            if root.ends_with("models") && file_name != "catalog.rs" {
                continue;
            }
            let text = fs::read_to_string(&p).map_err(|e| Error::Io {
                op: "read",
                path: p.clone(),
                source: e,
            })?;
            let pkg = p
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("unknown")
                .replace('_', "-");
            for literal in extract_quoted_model_refs(&text) {
                out.entry(literal).or_default().insert(pkg.clone());
            }
        }
    }
    Ok(())
}

fn extract_quoted_model_refs(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'"' {
            let start = i + 1;
            let mut j = start;
            while j < bytes.len() && bytes[j] != b'"' {
                if bytes[j] == b'\\' {
                    j += 2;
                    continue;
                }
                j += 1;
            }
            if j < bytes.len() {
                let candidate = &text[start..j];
                if is_catalog_model_ref(candidate) {
                    out.push(candidate.to_owned());
                }
            }
            i = j + 1;
        } else {
            i += 1;
        }
    }
    out
}

fn is_catalog_model_ref(s: &str) -> bool {
    let Some((model_id, ver)) = s.split_once('@') else {
        return false;
    };
    let Some((org, name)) = model_id.split_once('/') else {
        return false;
    };
    if org.is_empty() || org == "_" || name.is_empty() || name.contains('/') || ver.is_empty() {
        return false;
    }
    if !ver.as_bytes()[0].is_ascii_digit() {
        return false;
    }
    let ok_id = |seg: &str| {
        seg.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
    };
    ok_id(org) && ok_id(name) && ok_id(ver)
}

fn target_arch_hints(model_id: &str) -> Vec<String> {
    let m = model_id.to_ascii_lowercase();
    if m.contains("birefnet") {
        return vec![COZY_ARCH_BIREFNET.into()];
    }
    if m.contains("relayvsr") {
        return vec![
            COZY_ARCH_RELAYVSR_WAN.into(),
            COZY_ARCH_RELAYVSR_FLASH.into(),
            COZY_ARCH_METADATA.into(),
        ];
    }
    if m.contains("seedvr2") {
        return vec![
            COZY_ARCH_SEEDVR2_DIT.into(),
            COZY_ARCH_SEEDVR2_VAE.into(),
            COZY_ARCH_SEEDVR2_CONDITIONING.into(),
            COZY_ARCH_METADATA.into(),
        ];
    }
    if m.contains("h3-latent-upscaler") {
        return vec![
            COZY_ARCH_MINIMAX_H3_LATENT_UPSCALER.into(),
            COZY_ARCH_METADATA.into(),
        ];
    }
    if m.contains("open-h3-regenerate") {
        return vec![COZY_ARCH_LORA.into()];
    }
    if m.contains("flux-3-klein-upsampler") || m.contains("minimax-h3-image-pe") {
        return vec![COZY_ARCH_QWEN3_5_LM.into()];
    }
    if m.contains("flux-3-klein") {
        return vec![
            COZY_ARCH_FLUX3_KLEIN_DIT.into(),
            COZY_ARCH_AUTOENCODER_KL.into(),
        ];
    }
    if m.contains("qwen-image-2.1") && !m.contains("text-encoder") && !m.contains("pe-") && !m.contains("fun-acc") {
        return vec![
            COZY_ARCH_QWEN_IMAGE_2_DIT.into(),
            COZY_ARCH_AUTOENCODER_KL.into(),
        ];
    }
    if m.contains("minimax-h3-image") && !m.contains("-pe") {
        return vec![
            COZY_ARCH_MINIMAX_H3_IMAGE_DIT.into(),
            COZY_ARCH_MINIMAX_H3_VIDEO_VAE.into(),
            COZY_ARCH_MINIMAX_H3_VAE_ENCODER.into(),
        ];
    }
    if m.contains("p-h3-image") {
        return vec![
            COZY_ARCH_P_H3_IMAGE_DIT.into(),
            COZY_ARCH_P_H3_TEXT_CONNECTOR.into(),
            COZY_ARCH_MINIMAX_H3_VIDEO_VAE.into(),
        ];
    }
    if m == "minimaxai/minimax-h3" {
        return vec![
            COZY_ARCH_MINIMAX_H3_DIT.into(),
            COZY_ARCH_MINIMAX_H3_VIDEO_VAE.into(),
            COZY_ARCH_MINIMAX_H3_AUDIO_VAE.into(),
        ];
    }
    if m.contains("qwen4") {
        return vec![COZY_ARCH_QWEN4_LM.into()];
    }
    if m.contains("qwen3.5")
        || m.contains("qwen3.6")
        || m.contains("qwen3.8")
        || m.contains("moss-image-text-encoder")
    {
        return vec![COZY_ARCH_QWEN3_5_LM.into()];
    }
    if m.contains("qwen3-vl") || m.contains("qwen-image-2.1-text-encoder") || m.contains("qwen-image-2.1-pe") {
        return vec![COZY_ARCH_QWEN3_VL_LM.into()];
    }
    if m.contains("lora")
        || m.contains("turbo")
        || m.contains("swap")
        || m.contains("transfer")
        || m.contains("edit")
        || m.contains("control")
        || m.contains("fun-acc")
        || m.contains("restore")
    {
        return vec![COZY_ARCH_LORA.into()];
    }
    if m.contains("vae") {
        return vec![COZY_ARCH_AUTOENCODER_KL.into()];
    }
    vec![]
}

fn map_ct_err(e: cozytensors::store::Error) -> Error {
    Error::Format(format::Error::Invalid(e.to_string()))
}

/// Format an [`InventoryManifest`] as a pretty JSON value for CLI output.
pub fn manifest_to_json(manifest: &InventoryManifest) -> Json {
    serde_json::to_value(manifest).unwrap_or_else(|_| Json::Object(Map::new()))
}

// ============================================================================
// Unit Tests: Synthetic v1 -> v2 Migration, Parity, Open Arch & Inventory
// ============================================================================

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::format::{ClassRef, Encoding, GlobalScale, NibbleOrder, Part, ScaleLayout, ALIGN, GGUF_VALUES};
    use crate::GgmlQuant;

    fn open_store(path: &Path) -> (StoreWriter, Store) {
        let mut hold = StoreWriter::open_exclusive(path).unwrap();
        hold.complete_reconciliation(&Default::default(), &Default::default())
            .unwrap();
        let store = hold.store().clone();
        (hold, store)
    }

    /// Build a raw v1 checkpoint directly in `store` (bypassing `ExecLayout::validate_header`
    /// so we can test legacy non-canonical carriers like ComfyUI NVFP4 and BF16 scales).
    fn write_raw_v1_checkpoint(
        store: &Store,
        components: Vec<Component>,
        chunk_blobs: Vec<Vec<u8>>,
        metadata: Metadata,
    ) -> ObjectRef {
        let chunks: Vec<ObjectRef> = chunk_blobs
            .into_iter()
            .map(|b| store.put_bytes(&b).unwrap())
            .collect();
        let header = Header::new(chunks, None, components, metadata).unwrap();
        store.put_bytes(&header.to_cbor().unwrap()).unwrap()
    }

    fn pad_4k(buf: &mut Vec<u8>) -> u64 {
        let rem = buf.len() % (ALIGN as usize);
        if rem != 0 {
            buf.resize(buf.len() + (ALIGN as usize - rem), 0);
        }
        buf.len() as u64
    }

    #[test]
    fn migrate_v1_audio_vae_folds_weight_norm_and_qkv_bias_with_parity() {
        let src_dir = tempfile::tempdir().unwrap();
        let dst_dir = tempfile::tempdir().unwrap();
        let (_sh, src_store) = open_store(src_dir.path());
        let (_dh, dst_store) = open_store(dst_dir.path());

        let mut blob = Vec::new();
        let mut tensors = Vec::new();
        let mut push_f32 = |key: &str, shape: Vec<u64>, vals: &[f32]| {
            let offset = pad_4k(&mut blob);
            let bytes = f32_slice_to_le_bytes(vals);
            let length = bytes.len() as u64;
            blob.extend_from_slice(&bytes);
            tensors.push(Tensor {
                key: key.into(),
                dtype: Dtype::F32,
                shape,
                body: Body::Data(Location {
                    chunk: 0,
                    offset,
                    length,
                }),
            });
        };

        // encoder.block.0 weight_g [2, 1, 1] + weight_v [2, 1, 3]
        push_f32("encoder.block.0.weight_g", vec![2, 1, 1], &[2.0, 5.0]);
        push_f32(
            "encoder.block.0.weight_v",
            vec![2, 1, 3],
            &[3.0, 4.0, 0.0, 0.0, 3.0, 4.0],
        );
        push_f32("decoder.conv_pre.weight_g", vec![2, 1, 1], &[1.0, 1.0]);
        push_f32(
            "decoder.conv_pre.weight_v",
            vec![2, 1, 2],
            &[1.0, 0.0, 0.0, 1.0],
        );
        push_f32("pre_block.norm1.weight", vec![4], &[1.0, 1.0, 1.0, 1.0]);
        push_f32("pre_block.attn.q_bias", vec![2], &[0.25, -0.5]);
        push_f32("pre_block.attn.zero_k_bias", vec![2], &[0.0, 0.0]);
        push_f32("pre_block.attn.v_bias", vec![2], &[0.75, 1.25]);
        // Training-only tensor that must be stripped
        push_f32("encoder.bn.num_batches_tracked", vec![1], &[42.0]);

        let comp = Component {
            name: "audio_vae".into(),
            class: ClassRef::new("minimax_h3", "1.0", "AutoencoderKLMiniMaxH3Audio"),
            config: Config::new(),
            tensors,
            assets: BTreeMap::new(),
            config_file: None,
        };
        let mut meta = Metadata::new();
        meta.insert("native_quantization".into(), Value::Str("legacy".into()));
        let v1_id = write_raw_v1_checkpoint(&src_store, vec![comp], vec![blob], meta);

        let ro = ReadOnlyStore::open(src_dir.path()).unwrap();
        let v1_ck = ro.checkpoint_unvalidated(&v1_id).unwrap();
        let report = migrate_checkpoint(
            &v1_ck,
            &dst_store,
            &MigrateOptions {
                verify_parity: true,
                ..Default::default()
            },
        )
        .unwrap();

        let v2_id = report.output_header.as_ref().unwrap();
        let v2_ck = dst_store.checkpoint(v2_id).unwrap();
        assert!(v2_ck.header().is_v2());
        assert_eq!(
            v2_ck.header().component_arch("audio_vae"),
            Some(COZY_ARCH_MINIMAX_H3_AUDIO_VAE)
        );
        assert!(!v2_ck.header().metadata.contains_key("native_quantization"));
        assert!(v2_ck.header().metadata.contains_key(Provenance::KEY));

        // Folded weights exist, raw weight_g/weight_v and num_batches_tracked are gone!
        assert!(v2_ck.tensor("audio_vae", "encoder.block.0.weight").is_ok());
        assert!(v2_ck.tensor("audio_vae", "encoder.block.0.weight_g").is_err());
        assert!(v2_ck.tensor("audio_vae", "pre_block.attn.qkv.bias").is_ok());
        assert!(v2_ck.tensor("audio_vae", "encoder.bn.num_batches_tracked").is_err());

        // Check exact folded value: [3, 4, 0] / 5 * 2 = [1.2, 1.6, 0.0]
        let folded = elem::floats(
            &Dtype::F32,
            &v2_ck.read("audio_vae", "encoder.block.0.weight").unwrap(),
        );
        assert!((folded[0] - 1.2).abs() < 1e-6);
        assert!((folded[1] - 1.6).abs() < 1e-6);
        assert!((folded[5] - 4.0).abs() < 1e-6);

        let parity = report.parity.unwrap();
        assert_eq!(parity.folded_tensors, 2);
        assert!(parity.max_fold_abs_diff <= MAX_FOLD_ABS_DIFF);
        assert_eq!(report.components[0].dropped_training_tensors.len(), 1);
    }

    #[test]
    fn migrate_v1_qwen35_llm_normalizes_keys_conv1d_alog_scales_and_ggml_tail() {
        let src_dir = tempfile::tempdir().unwrap();
        let dst_dir = tempfile::tempdir().unwrap();
        let (_sh, src_store) = open_store(src_dir.path());
        let (_dh, dst_store) = open_store(dst_dir.path());

        let mut blob = Vec::new();
        let mut tensors = Vec::new();

        // 1. model.embed_tokens.weight [16, 64] BF16 -> token_embd.weight
        let off_emb = pad_4k(&mut blob);
        let emb_bytes: Vec<u8> = (0..(16 * 64))
            .flat_map(|i| format::decode::bf16((i as f32) * 0.01).to_le_bytes())
            .collect();
        blob.extend_from_slice(&emb_bytes);
        tensors.push(Tensor {
            key: "model.embed_tokens.weight".into(),
            dtype: Dtype::BF16,
            shape: vec![16, 64],
            body: Body::Data(Location {
                chunk: 0,
                offset: off_emb,
                length: emb_bytes.len() as u64,
            }),
        });

        // 2. model.layers.0.linear_attn.conv1d.weight [8, 4] F32 -> blk.0.ssm_conv1d.weight [8, 1, 4]
        let off_conv = pad_4k(&mut blob);
        let conv_vals: Vec<f32> = (0..32).map(|i| i as f32 * 0.25).collect();
        let conv_bytes = f32_slice_to_le_bytes(&conv_vals);
        blob.extend_from_slice(&conv_bytes);
        tensors.push(Tensor {
            key: "model.layers.0.linear_attn.conv1d.weight".into(),
            dtype: Dtype::F32,
            shape: vec![8, 4],
            body: Body::Data(Location {
                chunk: 0,
                offset: off_conv,
                length: conv_bytes.len() as u64,
            }),
        });

        // 3. blk.0.ssm_a [4] F32 negative decays -> blk.0.ssm_a_log F32 = ln(-ssm_a)
        let off_a = pad_4k(&mut blob);
        let a_vals = [-0.5f32, -1.0, -2.0, -4.0];
        let a_bytes = f32_slice_to_le_bytes(&a_vals);
        blob.extend_from_slice(&a_bytes);
        tensors.push(Tensor {
            key: "blk.0.ssm_a".into(),
            dtype: Dtype::F32,
            shape: vec![4],
            body: Body::Data(Location {
                chunk: 0,
                offset: off_a,
                length: a_bytes.len() as u64,
            }),
        });

        // 4. model.layers.0.mlp.gate_proj.weight encoded fp8.rowwise with BF16 scale -> scale widened to F32!
        let off_fp8_w = pad_4k(&mut blob);
        let fp8_w = vec![0x38u8; 4 * 64]; // E4M3 1.0
        blob.extend_from_slice(&fp8_w);
        let off_fp8_s = pad_4k(&mut blob);
        let fp8_s: Vec<u8> = [1.5f32, 2.0, 0.5, 4.0]
            .iter()
            .flat_map(|&v| format::decode::bf16(v).to_le_bytes())
            .collect();
        blob.extend_from_slice(&fp8_s);
        tensors.push(Tensor {
            key: "model.layers.0.mlp.gate_proj.weight".into(),
            dtype: Dtype::BF16,
            shape: vec![4, 64],
            body: Body::Encoded {
                encoding: Encoding::fp8_rowwise(),
                parts: vec![
                    Part {
                        role: "weight".into(),
                        dtype: Dtype::F8_E4M3,
                        shape: vec![4, 64],
                        chunk: 0,
                        offset: off_fp8_w,
                        length: fp8_w.len() as u64,
                    },
                    Part {
                        role: "scale".into(),
                        dtype: Dtype::BF16,
                        shape: vec![4],
                        chunk: 0,
                        offset: off_fp8_s,
                        length: fp8_s.len() as u64,
                    },
                ],
            },
        });

        // 5. model.layers.0.self_attn.q_proj.weight encoded ggml.q8_0 [2, 256] (needs 272B zeroed tail!)
        let off_ggml = pad_4k(&mut blob);
        let ggml_blocks = vec![0u8; 2 * 8 * 34];
        blob.extend_from_slice(&ggml_blocks);
        tensors.push(Tensor {
            key: "model.layers.0.self_attn.q_proj.weight".into(),
            dtype: Dtype::BF16,
            shape: vec![2, 256],
            body: Body::Encoded {
                encoding: Encoding::ggml(GgmlQuant::Q8_0),
                parts: vec![Part {
                    role: "blocks".into(),
                    dtype: Dtype::U8,
                    shape: vec![2, 8, 34],
                    chunk: 0,
                    offset: off_ggml,
                    length: ggml_blocks.len() as u64,
                }],
            },
        });

        // 6. GGUF KV config in v1 -> complete canonical cozy config in v2
        let mut cfg = Config::new();
        cfg.insert("general.architecture".into(), json!("qwen35"));
        cfg.insert("qwen35.block_count".into(), json!(2));
        cfg.insert("qwen35.nextn_predict_layers".into(), json!(1));
        cfg.insert("qwen35.embedding_length".into(), json!(64));
        cfg.insert("qwen35.attention.head_count".into(), json!(2));
        cfg.insert("qwen35.attention.key_length".into(), json!(32));
        cfg.insert("qwen35.ssm.conv_kernel".into(), json!(4));

        let comp = Component {
            name: "model".into(),
            class: ClassRef::new("transformers", "4.57.0", "Qwen3_5ForCausalLM"),
            config: cfg,
            tensors,
            assets: BTreeMap::new(),
            config_file: None,
        };
        let v1_id = write_raw_v1_checkpoint(&src_store, vec![comp], vec![blob], Metadata::new());

        let ro = ReadOnlyStore::open(src_dir.path()).unwrap();
        let v1_ck = ro.checkpoint_unvalidated(&v1_id).unwrap();
        let report = migrate_checkpoint(
            &v1_ck,
            &dst_store,
            &MigrateOptions {
                verify_parity: true,
                lane: Some("q8_0".into()),
                ..Default::default()
            },
        )
        .unwrap();

        let v2_ck = dst_store
            .checkpoint(report.output_header.as_ref().unwrap())
            .unwrap();
        assert_eq!(
            v2_ck.header().component_arch("model"),
            Some(COZY_ARCH_QWEN3_5_LM)
        );
        // Canonical keys & shapes
        assert!(v2_ck.tensor("model", "token_embd.weight").is_ok());
        assert_eq!(
            v2_ck.tensor("model", "blk.0.ssm_conv1d.weight").unwrap().shape,
            vec![8, 1, 4]
        );
        assert!(v2_ck.tensor("model", "blk.0.ssm_a_log").is_ok());
        // Scale widened to F32
        assert_eq!(
            v2_ck
                .tensor("model", "blk.0.ffn_gate.weight")
                .unwrap()
                .part("scale")
                .unwrap()
                .dtype,
            Dtype::F32
        );
        // Canonical synthesized config has standard fields directly deserializable
        let out_cfg = &v2_ck.component("model").unwrap().config;
        assert_eq!(out_cfg.get("hidden_size"), Some(&json!(64)));
        assert_eq!(out_cfg.get("num_hidden_layers"), Some(&json!(1)));
        assert_eq!(out_cfg.get("mtp_num_hidden_layers"), Some(&json!(1)));
        assert_eq!(out_cfg.get("linear_conv_kernel_dim"), Some(&json!(4)));

        let parity = report.parity.unwrap();
        assert_eq!(parity.verified_tensors, 5);
        assert_eq!(parity.exact_zero_diff_tensors, 4);
        assert_eq!(parity.folded_tensors, 1);
        assert_eq!(parity.verified_ggml_tails, 1);
        assert!(report.output_tree.is_some());
    }

    #[test]
    fn migrate_v1_comfy_nvfp4_and_custom_open_arch_transcode_with_exact_parity() {
        let src_dir = tempfile::tempdir().unwrap();
        let dst_dir = tempfile::tempdir().unwrap();
        let (_sh, src_store) = open_store(src_dir.path());
        let (_dh, dst_store) = open_store(dst_dir.path());

        let mut blob = Vec::new();
        // Shape [16, 32] NVFP4 stored in ComfyUI non-canonical packing: high_first + cublas_128x4!
        let off_w = pad_4k(&mut blob);
        let weight_bytes: Vec<u8> = (0..(16 * 16)).map(|i| ((i * 17 + 3) & 0xff) as u8).collect();
        blob.extend_from_slice(&weight_bytes);

        // cublas_128x4 tiled scale shape: [128, 4] = 512 bytes
        let off_s = pad_4k(&mut blob);
        let mut tiled_scale = vec![0x38u8; 128 * 4]; // E4M3 1.0 everywhere
        tiled_scale[0] = 0x40; // E4M3 2.0 at row 0, block 0
        tiled_scale[1] = 0x30; // E4M3 0.5 at row 0, block 1
        blob.extend_from_slice(&tiled_scale);

        let off_s2 = pad_4k(&mut blob);
        blob.extend_from_slice(&0.5f32.to_le_bytes());

        let comp = Component {
            name: "custom_dit".into(),
            class: ClassRef::default(),
            config: Config::from_iter([("dim".into(), json!(32))]),
            tensors: vec![Tensor {
                key: "blocks.0.proj.weight".into(),
                dtype: Dtype::BF16,
                shape: vec![16, 32],
                body: Body::Encoded {
                    encoding: Encoding::nvfp4(
                        GlobalScale::Multiply,
                        NibbleOrder::HighFirst,
                        ScaleLayout::Cublas128x4,
                    ),
                    parts: vec![
                        Part {
                            role: "weight".into(),
                            dtype: Dtype::F4,
                            shape: vec![16, 32],
                            chunk: 0,
                            offset: off_w,
                            length: weight_bytes.len() as u64,
                        },
                        Part {
                            role: "scale".into(),
                            dtype: Dtype::F8_E4M3,
                            shape: vec![128, 4],
                            chunk: 0,
                            offset: off_s,
                            length: tiled_scale.len() as u64,
                        },
                        Part {
                            role: "scale_2".into(),
                            dtype: Dtype::F32,
                            shape: vec![1],
                            chunk: 0,
                            offset: off_s2,
                            length: 4,
                        },
                    ],
                },
            }],
            assets: BTreeMap::new(),
            config_file: None,
        };
        let v1_id = write_raw_v1_checkpoint(&src_store, vec![comp], vec![blob], Metadata::new());

        let ro = ReadOnlyStore::open(src_dir.path()).unwrap();
        let v1_ck = ro.checkpoint_unvalidated(&v1_id).unwrap();

        // Without --arch override, unrecognized component MUST be refused explicitly!
        let err = migrate_checkpoint(&v1_ck, &dst_store, &MigrateOptions::default()).unwrap_err();
        assert!(err.to_string().contains("--arch"), "got: {err}");

        // With open third-party --arch override ("alice/my_dit/1"), migrates cleanly and
        // transcodes ComfyUI NVFP4 -> canonical NVFP4 with 0.0 exact bit parity!
        let mut overrides = BTreeMap::new();
        overrides.insert("custom_dit".into(), "alice/my_dit/1".into());
        let report = migrate_checkpoint(
            &v1_ck,
            &dst_store,
            &MigrateOptions {
                verify_parity: true,
                arch_overrides: overrides,
                ..Default::default()
            },
        )
        .unwrap();

        let v2_ck = dst_store
            .checkpoint(report.output_header.as_ref().unwrap())
            .unwrap();
        assert_eq!(
            v2_ck.header().component_arch("custom_dit"),
            Some("alice/my_dit/1")
        );
        let t = v2_ck.tensor("custom_dit", "blocks.0.proj.weight").unwrap();
        assert_eq!(ExecLayout::validate_canonical_v2(t).unwrap(), ExecLayout::Nvfp4);
        let parity = report.parity.unwrap();
        assert_eq!(parity.exact_zero_diff_tensors, 1);
        assert_eq!(parity.folded_tensors, 0);
    }

    #[test]
    fn migrate_v1_birefnet_strips_training_heads_and_synthesizes_config() {
        let src_dir = tempfile::tempdir().unwrap();
        let dst_dir = tempfile::tempdir().unwrap();
        let (_sh, src_store) = open_store(src_dir.path());
        let (_dh, dst_store) = open_store(dst_dir.path());

        let mut blob = Vec::new();
        let mut tensors = Vec::new();
        let mut push = |key: &str, dtype: Dtype, shape: Vec<u64>| {
            let offset = pad_4k(&mut blob);
            let len = dtype.byte_len(&shape).unwrap();
            blob.resize(blob.len() + len as usize, 0x3c);
            tensors.push(Tensor {
                key: key.into(),
                dtype,
                shape,
                body: Body::Data(Location {
                    chunk: 0,
                    offset,
                    length: len,
                }),
            });
        };
        push("model.bb.patch_embed.proj.weight", Dtype::BF16, vec![32, 3, 4, 4]);
        push("model.bb.layers.0.blocks.0.norm1.weight", Dtype::BF16, vec![32]);
        push(
            "model.bb.layers.0.blocks.0.attn.relative_position_bias_table",
            Dtype::F32,
            vec![25, 4], // (2*3 - 1)^2 = 25 -> window_size = 3
        );
        push(
            "model.bb.layers.0.blocks.0.attn.relative_position_index",
            Dtype::I64,
            vec![9, 9],
        );
        push("model.decoder.decoder_block4.conv_in.weight", Dtype::BF16, vec![16, 32, 3, 3]);
        push("model.decoder.conv_out1.0.weight", Dtype::BF16, vec![1, 16, 1, 1]);
        push("model.decoder.conv_ms_spvn_4.weight", Dtype::BF16, vec![1, 16, 1, 1]);
        push("model.decoder.gdt_convs_pred_4.0.weight", Dtype::BF16, vec![1, 16, 1, 1]);

        let comp = Component {
            name: "model".into(),
            class: ClassRef::default(),
            config: Config::new(),
            tensors,
            assets: BTreeMap::new(),
            config_file: None,
        };
        let v1_id = write_raw_v1_checkpoint(&src_store, vec![comp], vec![blob], Metadata::new());

        let ro = ReadOnlyStore::open(src_dir.path()).unwrap();
        let v1_ck = ro.checkpoint_unvalidated(&v1_id).unwrap();
        let report = migrate_checkpoint(
            &v1_ck,
            &dst_store,
            &MigrateOptions {
                verify_parity: true,
                ..Default::default()
            },
        )
        .unwrap();

        let v2_ck = dst_store
            .checkpoint(report.output_header.as_ref().unwrap())
            .unwrap();
        assert_eq!(
            v2_ck.header().component_arch("model"),
            Some(COZY_ARCH_BIREFNET)
        );
        let cfg = &v2_ck.component("model").unwrap().config;
        assert_eq!(cfg.get("embed_dim"), Some(&json!(32)));
        assert_eq!(cfg.get("window_size"), Some(&json!(3)));
        assert_eq!(report.components[0].dropped_training_tensors.len(), 3);
        assert!(v2_ck.tensor("model", "bb.patch_embed.proj.weight").is_ok());
        assert!(v2_ck.tensor("model", "decoder.conv_ms_spvn_4.weight").is_err());
        assert_eq!(report.parity.unwrap().exact_zero_diff_tensors, 5);
    }

    #[test]
    fn inventory_generator_reads_builtin_catalog_and_hub_index_json() {
        let cat = generate_catalog_inventory(None).unwrap();
        assert_eq!(cat.format, INVENTORY_FORMAT);
        assert!(
            cat.total_refs >= 80,
            "expected >= 80 catalog refs, got {}",
            cat.total_refs
        );
        assert!(cat
            .entries
            .iter()
            .any(|e| e.model_id == "minimaxai/minimax-h3"
                && e.target_arches.contains(&COZY_ARCH_MINIMAX_H3_DIT.to_owned())));

        // Hub index JSON mode
        let tmp = tempfile::tempdir().unwrap();
        let index_path = tmp.path().join("hub_index.json");
        let mut model = Model::new("zhengpeng7/birefnet");
        let mut lanes = BTreeMap::new();
        lanes.insert(
            "bf16".to_owned(),
            ObjectRef::new("a".repeat(64), 1234).unwrap(),
        );
        model.releases.push(format::Release {
            version: "0.1.0".into(),
            lanes,
            visibility: format::ReleaseVisibility::Public,
        });
        let model_json: Json = serde_json::from_slice(&model.to_json().unwrap()).unwrap();
        fs::write(&index_path, serde_json::to_vec(&json!([model_json])).unwrap()).unwrap();

        let hub_inv = generate_hub_index_inventory(&index_path).unwrap();
        assert_eq!(hub_inv.total_refs, 1);
        assert_eq!(hub_inv.entries[0].model_ref, "zhengpeng7/birefnet@0.1.0");
        assert_eq!(hub_inv.entries[0].lanes.len(), 1);
        assert_eq!(hub_inv.entries[0].lanes[0].lane, "bf16");
        assert_eq!(
            hub_inv.entries[0].target_arches,
            vec![COZY_ARCH_BIREFNET.to_owned()]
        );
    }

    #[test]
    fn migrate_v1_flux3_klein_assigns_non_colliding_streamed_block_groups() {
        let src_dir = tempfile::tempdir().unwrap();
        let dst_dir = tempfile::tempdir().unwrap();
        let (_sh, src_store) = open_store(src_dir.path());
        let (_dh, dst_store) = open_store(dst_dir.path());

        let mut blob = Vec::new();
        let mut tensors = Vec::new();
        let mut push = |key: &str, dtype: Dtype, shape: Vec<u64>| {
            let offset = pad_4k(&mut blob);
            let len = dtype.byte_len(&shape).unwrap();
            blob.resize(blob.len() + len as usize, 0x3c);
            tensors.push(Tensor {
                key: key.into(),
                dtype,
                shape,
                body: Body::Data(Location {
                    chunk: 0,
                    offset,
                    length: len,
                }),
            });
        };
        push("x_embedders.image.weight", Dtype::BF16, vec![256, 16]);
        push("mode_blocks.image.0.attn.to_q.weight", Dtype::BF16, vec![256, 256]);
        push("mode_blocks.image.0.attn.norm_q.weight", Dtype::BF16, vec![64]);
        push("mode_blocks.image.1.attn.to_q.weight", Dtype::BF16, vec![256, 256]);
        push("txt_mode_blocks.0.attn.to_q.weight", Dtype::BF16, vec![256, 256]);
        push("single_transformer_blocks.0.attn.to_q.weight", Dtype::BF16, vec![256, 256]);
        push("single_transformer_blocks.1.attn.to_q.weight", Dtype::BF16, vec![256, 256]);

        let comp = Component {
            name: "transformer".into(),
            class: ClassRef::default(),
            config: Config::new(),
            tensors,
            assets: BTreeMap::new(),
            config_file: None,
        };
        let v1_id = write_raw_v1_checkpoint(&src_store, vec![comp], vec![blob], Metadata::new());

        let ro = ReadOnlyStore::open(src_dir.path()).unwrap();
        let v1_ck = ro.checkpoint_unvalidated(&v1_id).unwrap();
        let report = migrate_checkpoint(
            &v1_ck,
            &dst_store,
            &MigrateOptions {
                verify_parity: true,
                ..Default::default()
            },
        )
        .unwrap();

        let v2_ck = dst_store
            .checkpoint(report.output_header.as_ref().unwrap())
            .unwrap();
        let h = v2_ck.header();
        assert_eq!(h.component_arch("transformer"), Some(COZY_ARCH_FLUX3_KLEIN_DIT));
        // mode_blocks 0 & 1 get group_ids 1 & 2; single_transformer_blocks 0 & 1 get 3 & 4!
        assert_eq!(h.tensor_group_id("transformer", "x_embedders.image.weight"), Some(0));
        assert_eq!(h.tensor_group_id("transformer", "mode_blocks.image.0.attn.to_q.weight"), Some(1));
        assert_eq!(h.tensor_group_id("transformer", "txt_mode_blocks.0.attn.to_q.weight"), Some(1));
        assert_eq!(h.tensor_group_id("transformer", "mode_blocks.image.1.attn.to_q.weight"), Some(2));
        assert_eq!(
            h.tensor_group_id("transformer", "single_transformer_blocks.0.attn.to_q.weight"),
            Some(3)
        );
        assert_eq!(
            h.tensor_group_id("transformer", "single_transformer_blocks.1.attn.to_q.weight"),
            Some(4)
        );
        let cfg = &v2_ck.component("transformer").unwrap().config;
        assert_eq!(cfg.get("dim"), Some(&json!(256)));
        assert_eq!(cfg.get("head_dim"), Some(&json!(64)));
        assert_eq!(cfg.get("num_heads"), Some(&json!(4)));
        assert_eq!(cfg.get("num_mode_blocks"), Some(&json!(2)));
        assert_eq!(cfg.get("num_single_blocks"), Some(&json!(2)));
        assert_eq!(report.parity.unwrap().exact_zero_diff_tensors, 7);
    }

    #[test]
    fn migrate_v1_comfy_asym_w4a8_transcodes_to_w4a8_convrot_with_zero_diff() {
        let src_dir = tempfile::tempdir().unwrap();
        let dst_dir = tempfile::tempdir().unwrap();
        let (_sh, src_store) = open_store(src_dir.path());
        let (_dh, dst_store) = open_store(dst_dir.path());

        let mut blob = Vec::new();
        // Shape [2, 16]: weight I8 [2, 8], group_scale F8_E4M3 [2, 1], scale F32 [2]
        let off_w = pad_4k(&mut blob);
        let w_bytes: Vec<u8> = (0..16u8).map(|i| (i * 0x11) ^ 0x5a).collect();
        blob.extend_from_slice(&w_bytes);
        let off_gs = pad_4k(&mut blob);
        let gs_bytes = vec![0x38u8; 2]; // 1.0
        blob.extend_from_slice(&gs_bytes);
        let off_s = pad_4k(&mut blob);
        let s_bytes = f32_slice_to_le_bytes(&[0.5, 1.25]);
        blob.extend_from_slice(&s_bytes);

        let mut params = Metadata::new();
        params.insert("group_size".into(), Value::Int(16));
        params.insert("rotation".into(), Value::Str("kron_regular_h4".into()));
        params.insert("rotation_size".into(), Value::Int(16));

        let comp = Component {
            name: "dit".into(),
            class: ClassRef::default(),
            config: Config::new(),
            tensors: vec![Tensor {
                key: "blocks.0.lin.weight".into(),
                dtype: Dtype::BF16,
                shape: vec![2, 16],
                body: Body::Encoded {
                    encoding: Encoding {
                        scheme: "comfy.asym_w4a8_int8".into(),
                        params,
                    },
                    parts: vec![
                        Part {
                            role: "weight".into(),
                            dtype: Dtype::I8,
                            shape: vec![2, 8],
                            chunk: 0,
                            offset: off_w,
                            length: w_bytes.len() as u64,
                        },
                        Part {
                            role: "group_scale".into(),
                            dtype: Dtype::F8_E4M3,
                            shape: vec![2, 1],
                            chunk: 0,
                            offset: off_gs,
                            length: gs_bytes.len() as u64,
                        },
                        Part {
                            role: "scale".into(),
                            dtype: Dtype::F32,
                            shape: vec![2],
                            chunk: 0,
                            offset: off_s,
                            length: s_bytes.len() as u64,
                        },
                    ],
                },
            }],
            assets: BTreeMap::new(),
            config_file: None,
        };
        let v1_id = write_raw_v1_checkpoint(&src_store, vec![comp], vec![blob], Metadata::new());

        let ro = ReadOnlyStore::open(src_dir.path()).unwrap();
        let v1_ck = ro.checkpoint_unvalidated(&v1_id).unwrap();
        let mut overrides = BTreeMap::new();
        overrides.insert("dit".into(), "org.example.custom_dit/1".into());
        let report = migrate_checkpoint(
            &v1_ck,
            &dst_store,
            &MigrateOptions {
                verify_parity: true,
                arch_overrides: overrides,
                ..Default::default()
            },
        )
        .unwrap();

        let v2_ck = dst_store
            .checkpoint(report.output_header.as_ref().unwrap())
            .unwrap();
        let t = v2_ck.tensor("dit", "blocks.0.lin.weight").unwrap();
        assert_eq!(
            ExecLayout::validate_canonical_v2(t).unwrap(),
            ExecLayout::W4a8ConvRot
        );
        assert_eq!(report.parity.unwrap().exact_zero_diff_tensors, 1);
    }

    #[test]
    fn migrate_v1_qwen4_gguf_kv_carries_ple_qsa_compress_ratios_hc_lowrank_and_mtp() {
        let src_dir = tempfile::tempdir().unwrap();
        let dst_dir = tempfile::tempdir().unwrap();
        let (_sh, src_store) = open_store(src_dir.path());
        let (_dh, dst_store) = open_store(dst_dir.path());

        let mut blob = Vec::new();
        let mut tensors = Vec::new();
        let mut push_f32 = |key: &str, shape: Vec<u64>, val: f32| {
            let offset = pad_4k(&mut blob);
            let n: usize = shape.iter().map(|&d| d as usize).product();
            let bytes = f32_slice_to_le_bytes(&vec![val; n]);
            let length = bytes.len() as u64;
            blob.extend_from_slice(&bytes);
            tensors.push(Tensor {
                key: key.into(),
                dtype: Dtype::F32,
                shape,
                body: Body::Data(Location {
                    chunk: 0,
                    offset,
                    length,
                }),
            });
        };

        push_f32("token_embd.weight", vec![128, 32], 0.1);
        push_f32("per_layer_token_embd.weight", vec![32, 8], 0.05);
        push_f32("per_layer_token_embd.scale", vec![1], 0.75);
        for i in 0..4 {
            push_f32(&format!("blk.{i}.hc_attn_norm.weight"), vec![128], 1.0);
        }
        push_f32("blk.1.ple_key.weight", vec![128, 32], 0.02);
        push_f32("blk.1.ple_conv1d.weight", vec![128, 4], 0.02);
        push_f32("blk.3.indexer.q_proj.weight", vec![32, 32], 0.02);
        push_f32("blk.3.indexer.k_proj.weight", vec![8, 32], 0.02);
        push_f32("blk.4.nextn.enorm.weight", vec![32], 1.0);
        push_f32("blk.4.nextn.eh_proj.weight", vec![32, 64], 0.02);
        push_f32("blk.4.indexer.q_proj.weight", vec![32, 32], 0.02);
        push_f32("output_hc_norm.weight", vec![128], 1.0);
        push_f32("output.weight", vec![128, 32], 0.1);

        let mult = [23_703_573_157_769u64, 20_109_073_645_365, 8_052_911_324_071];
        let offsets = [0u64, 8, 16, 24];
        let vocabs = [8u64, 8, 8, 8];
        let gguf_json = serde_json::to_vec(&json!({
            "version": 3,
            "kv": [
                ["general.architecture", "string", "qwen4exp"],
                ["qwen4exp.vocab_size", "u32", 128],
                ["qwen4exp.embedding_length", "u32", 32],
                ["qwen4exp.block_count", "u32", 5],
                ["qwen4exp.nextn_predict_layers", "u32", 1],
                ["qwen4exp.full_attention_interval", "u32", 4],
                ["qwen4exp.attention.head_count", "u32", 4],
                ["qwen4exp.attention.head_count_kv", "u32", 2],
                ["qwen4exp.attention.key_length", "u32", 16],
                ["qwen4exp.rope.dimension_count", "u32", 8],
                ["qwen4exp.rope.dimension_sections", "array", ["i32", [11, 11, 10, 0]]],
                ["qwen4exp.rope.freq_base", "f32", 10000000.0],
                ["qwen4exp.attention.layer_norm_rms_epsilon", "f32", 1e-6],
                ["qwen4exp.ssm.conv_kernel", "u32", 4],
                ["qwen4exp.ssm.state_size", "u32", 8],
                ["qwen4exp.ssm.group_count", "u32", 4],
                ["qwen4exp.ssm.time_step_rank", "u32", 8],
                ["qwen4exp.hyper_connection.count", "u32", 4],
                ["qwen4exp.hyper_connection.low_rank", "u32", 16],
                ["qwen4exp.expert_count", "u32", 8],
                ["qwen4exp.expert_used_count", "u32", 2],
                ["qwen4exp.expert_feed_forward_length", "u32", 32],
                ["qwen4exp.expert_shared_feed_forward_length", "u32", 32],
                ["qwen4exp.attention.compress_ratios", "array", ["u32", [0, 0, 0, 4, 4]]],
                ["qwen4exp.attention.indexer.head_count", "u32", 4],
                ["qwen4exp.attention.indexer.key_length", "u32", 8],
                ["qwen4exp.attention.indexer.top_k", "u32", 2048],
                ["qwen4exp.attention.indexer.rotary_dim", "u32", 8],
                ["qwen4exp.ple.layers", "array", ["u32", [1]]],
                ["qwen4exp.ple.ngram_size", "u32", 3],
                ["qwen4exp.ple.heads_per_ngram", "u32", 2],
                ["qwen4exp.embedding_length_per_layer_input", "u32", 8],
                ["qwen4exp.ple.conv_kernel", "u32", 4],
                ["qwen4exp.ple.dilation", "u32", 3],
                ["qwen4exp.ple.image_token_id", "u32", 248056],
                ["qwen4exp.ple.layer_multipliers", "array", ["u64", mult]],
                ["qwen4exp.ple.head_offsets", "array", ["u64", offsets]],
                ["qwen4exp.ple.head_vocab_sizes", "array", ["u64", vocabs]],
                ["tokenizer.ggml.eos_token_id", "u32", 248044],
                ["qwen4exp.context_length", "u32", 262144]
            ]
        }))
        .unwrap();
        let gguf_ref = src_store.put_bytes(&gguf_json).unwrap();

        let comp = Component {
            name: "model".into(),
            class: ClassRef::default(),
            config: Config::new(),
            tensors,
            assets: BTreeMap::from([("qwen4.gguf.json".into(), gguf_ref)]),
            config_file: None,
        };
        let v1_id = write_raw_v1_checkpoint(&src_store, vec![comp], vec![blob], Metadata::new());

        let ro = ReadOnlyStore::open(src_dir.path()).unwrap();
        let v1_ck = ro.checkpoint_unvalidated(&v1_id).unwrap();
        let report = migrate_checkpoint(
            &v1_ck,
            &dst_store,
            &MigrateOptions {
                verify_parity: true,
                ..Default::default()
            },
        )
        .unwrap();

        let v2_ck = dst_store
            .checkpoint(report.output_header.as_ref().unwrap())
            .unwrap();
        assert_eq!(
            v2_ck.header().component_arch("model"),
            Some(COZY_ARCH_QWEN4_LM)
        );
        assert_eq!(
            v2_ck.tensor("model", "blk.1.ple_conv1d.weight").unwrap().shape,
            vec![128, 1, 4]
        );

        let cfg = &v2_ck.component("model").unwrap().config;
        assert_eq!(cfg.get("model_type"), Some(&json!("qwen4")));
        assert_eq!(cfg.get(GGUF_VALUES), Some(&json!(true)));
        assert_eq!(cfg.get("num_hidden_layers"), Some(&json!(4)));
        assert_eq!(cfg.get("mtp_num_hidden_layers"), Some(&json!(1)));
        assert_eq!(cfg.get("has_mtp_draft"), Some(&json!(true)));
        assert_eq!(cfg.get("hc_count"), Some(&json!(4)));
        assert_eq!(cfg.get("hc_lowrank"), Some(&json!(16)));
        assert_eq!(
            cfg.get("layer_is_recurrent"),
            Some(&json!([true, true, true, false]))
        );
        assert_eq!(
            cfg.get("qsa"),
            Some(&json!({
                "indexer_heads": 4,
                "indexer_dim": 8,
                "kpool": 4,
                "top_k_tokens": 2048,
                "rotary_dim": 8
            }))
        );
        assert_eq!(
            cfg.get("ple"),
            Some(&json!({
                "layers": [1],
                "ngram_size": 3,
                "heads_per_ngram": 2,
                "embd_dim": 8,
                "conv_kernel": 4,
                "dilation": 3,
                "eos_token_id": 248044,
                "image_token_id": 248056,
                "layer_multipliers": mult,
                "head_offsets": offsets,
                "head_vocab_sizes": vocabs
            }))
        );
    }

    #[test]
    fn verify_parity_verbatim_encoded_fast_path_passes_and_catches_tamper() {
        let src_dir = tempfile::tempdir().unwrap();
        let dst_dir = tempfile::tempdir().unwrap();
        let (_sh, src_store) = open_store(src_dir.path());
        let (_dh, dst_store) = open_store(dst_dir.path());

        let mut blob = Vec::new();
        let mut tensors = Vec::new();

        // 1. Canonical int8.convrot tensor with F32 scale (verbatim in v2 -> raw-part fast path).
        let off_w = pad_4k(&mut blob);
        let w_bytes: Vec<u8> = (0..(4 * 16)).map(|i| (i as i8).wrapping_mul(3) as u8).collect();
        blob.extend_from_slice(&w_bytes);
        let off_s = pad_4k(&mut blob);
        let s_bytes = f32_slice_to_le_bytes(&[0.5, 1.25, 0.75, 2.0]);
        blob.extend_from_slice(&s_bytes);
        tensors.push(Tensor {
            key: "model.layers.0.mlp.up_proj.weight".into(),
            dtype: Dtype::BF16,
            shape: vec![4, 16],
            body: Body::Encoded {
                encoding: Encoding::int8_convrot(16),
                parts: vec![
                    Part {
                        role: "weight".into(),
                        dtype: Dtype::I8,
                        shape: vec![4, 16],
                        chunk: 0,
                        offset: off_w,
                        length: w_bytes.len() as u64,
                    },
                    Part {
                        role: "scale".into(),
                        dtype: Dtype::F32,
                        shape: vec![4],
                        chunk: 0,
                        offset: off_s,
                        length: s_bytes.len() as u64,
                    },
                ],
            },
        });

        // 2 & 3. Two canonical ggml.q8_0 tensors [2, 256] (share same chunk; exercise chunk cache + GGML tail).
        for k in [
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.self_attn.k_proj.weight",
        ] {
            let off_q = pad_4k(&mut blob);
            let q_bytes = vec![0x11u8; 2 * 8 * 34];
            blob.extend_from_slice(&q_bytes);
            tensors.push(Tensor {
                key: k.into(),
                dtype: Dtype::BF16,
                shape: vec![2, 256],
                body: Body::Encoded {
                    encoding: Encoding::ggml(GgmlQuant::Q8_0),
                    parts: vec![Part {
                        role: "blocks".into(),
                        dtype: Dtype::U8,
                        shape: vec![2, 8, 34],
                        chunk: 0,
                        offset: off_q,
                        length: q_bytes.len() as u64,
                    }],
                },
            });
        }

        let mut cfg = Config::new();
        cfg.insert("general.architecture".into(), json!("qwen35"));
        cfg.insert("qwen35.block_count".into(), json!(1));
        cfg.insert("qwen35.embedding_length".into(), json!(64));
        cfg.insert("qwen35.attention.head_count".into(), json!(2));
        cfg.insert("qwen35.attention.key_length".into(), json!(32));

        let comp = Component {
            name: "model".into(),
            class: ClassRef::new("transformers", "4.57.0", "Qwen3_5ForCausalLM"),
            config: cfg,
            tensors,
            assets: BTreeMap::new(),
            config_file: None,
        };
        let v1_id = write_raw_v1_checkpoint(&src_store, vec![comp], vec![blob], Metadata::new());

        let ro = ReadOnlyStore::open(src_dir.path()).unwrap();
        let v1_ck = ro.checkpoint_unvalidated(&v1_id).unwrap();
        let report = migrate_checkpoint(
            &v1_ck,
            &dst_store,
            &MigrateOptions {
                verify_parity: true,
                ..Default::default()
            },
        )
        .unwrap();

        let v2_id = report.output_header.as_ref().unwrap();
        let v2_ck = dst_store.checkpoint(v2_id).unwrap();
        let parity = report.parity.unwrap();
        assert_eq!(parity.verified_tensors, 3);
        assert_eq!(parity.exact_zero_diff_tensors, 3);
        assert_eq!(parity.verified_ggml_tails, 2);
        assert_eq!(parity.max_fold_abs_diff, 0.0);

        // Confirm every verbatim encoded tensor qualifies for the fast path.
        let v1_up = v1_ck.header().tensor("model", "model.layers.0.mlp.up_proj.weight").unwrap();
        let v2_up = v2_ck.tensor("model", "blk.0.ffn_up.weight").unwrap();
        assert!(can_verify_verbatim_encoded(v1_up, v2_up));
        let v1_q = v1_ck.header().tensor("model", "model.layers.0.self_attn.q_proj.weight").unwrap();
        let v2_q = v2_ck.tensor("model", "blk.0.attn_q.weight").unwrap();
        assert!(can_verify_verbatim_encoded(v1_q, v2_q));

        // Build PlannedComponent matching v2 layout to directly test 1-byte tamper detection on both parts.
        let planned = vec![PlannedComponent {
            name: "model".into(),
            arch: COZY_ARCH_QWEN3_5_LM.into(),
            summary: report.components[0].clone(),
            tensors: vec![
                PlannedTensor {
                    v2_key: "blk.0.ffn_up.weight".into(),
                    group_id: v2_ck.header().tensor_group_id("model", "blk.0.ffn_up.weight").unwrap(),
                    group_kind: GroupKind::StreamedBlock { index: 0 },
                    origin: TransformOrigin::ExactFromV1 {
                        v1_key: "model.layers.0.mlp.up_proj.weight".into(),
                    },
                },
                PlannedTensor {
                    v2_key: "blk.0.attn_q.weight".into(),
                    group_id: v2_ck.header().tensor_group_id("model", "blk.0.attn_q.weight").unwrap(),
                    group_kind: GroupKind::StreamedBlock { index: 0 },
                    origin: TransformOrigin::ExactFromV1 {
                        v1_key: "model.layers.0.self_attn.q_proj.weight".into(),
                    },
                },
                PlannedTensor {
                    v2_key: "blk.0.attn_k.weight".into(),
                    group_id: v2_ck.header().tensor_group_id("model", "blk.0.attn_k.weight").unwrap(),
                    group_kind: GroupKind::StreamedBlock { index: 0 },
                    origin: TransformOrigin::ExactFromV1 {
                        v1_key: "model.layers.0.self_attn.k_proj.weight".into(),
                    },
                },
            ],
        }];

        let v1_src = StoreCheckpointSource { ck: v1_ck };

        // Flip 1 byte in `weight` part and separately in `scale` part: fast path must catch both loudly!
        for tamper_role in ["weight", "scale"] {
            let part = v2_up.part(tamper_role).unwrap();
            let mut hdr = v2_ck.header().clone();
            let chunk_idx = part.chunk as usize;
            let mut chunk_bytes = dst_store.read(&hdr.chunks[chunk_idx]).unwrap();
            chunk_bytes[part.offset as usize] ^= 0x01;
            hdr.chunks[chunk_idx] = dst_store.put_bytes(&chunk_bytes).unwrap();
            let tampered_id = dst_store.put_bytes(&hdr.to_cbor().unwrap()).unwrap();
            let tampered_ck = dst_store.checkpoint(&tampered_id).unwrap();

            let err = verify_parity(&v1_src, &tampered_ck, &dst_store, &planned)
                .unwrap_err()
                .to_string();
            assert!(
                err.contains("raw part bytes differ") && err.contains(tamper_role),
                "expected fast-path raw-part tamper error for role {tamper_role}, got: {err}"
            );
        }
    }

    #[test]
    fn verify_parity_non_verbatim_scale_widened_falls_back_to_full_decode() {
        let src_dir = tempfile::tempdir().unwrap();
        let dst_dir = tempfile::tempdir().unwrap();
        let (_sh, src_store) = open_store(src_dir.path());
        let (_dh, dst_store) = open_store(dst_dir.path());

        let mut blob = Vec::new();
        let off_w = pad_4k(&mut blob);
        let w_bytes: Vec<u8> = (0..(4 * 16)).map(|i| ((i as i8).wrapping_mul(5)) as u8).collect();
        blob.extend_from_slice(&w_bytes);
        let off_s = pad_4k(&mut blob);
        let s_bf16: Vec<u8> = [0.5f32, 1.0, 2.0, 4.0]
            .iter()
            .flat_map(|&v| format::decode::bf16(v).to_le_bytes())
            .collect();
        blob.extend_from_slice(&s_bf16);

        let tensor = Tensor {
            key: "model.layers.0.mlp.up_proj.weight".into(),
            dtype: Dtype::BF16,
            shape: vec![4, 16],
            body: Body::Encoded {
                encoding: Encoding::int8_convrot(16),
                parts: vec![
                    Part {
                        role: "weight".into(),
                        dtype: Dtype::I8,
                        shape: vec![4, 16],
                        chunk: 0,
                        offset: off_w,
                        length: w_bytes.len() as u64,
                    },
                    Part {
                        role: "scale".into(),
                        dtype: Dtype::BF16,
                        shape: vec![4],
                        chunk: 0,
                        offset: off_s,
                        length: s_bf16.len() as u64,
                    },
                ],
            },
        };

        let mut cfg = Config::new();
        cfg.insert("general.architecture".into(), json!("qwen35"));
        cfg.insert("qwen35.block_count".into(), json!(1));
        cfg.insert("qwen35.embedding_length".into(), json!(64));
        cfg.insert("qwen35.attention.head_count".into(), json!(2));
        cfg.insert("qwen35.attention.key_length".into(), json!(32));

        let comp = Component {
            name: "model".into(),
            class: ClassRef::new("transformers", "4.57.0", "Qwen3_5ForCausalLM"),
            config: cfg,
            tensors: vec![tensor],
            assets: BTreeMap::new(),
            config_file: None,
        };
        let v1_id = write_raw_v1_checkpoint(&src_store, vec![comp], vec![blob], Metadata::new());

        let ro = ReadOnlyStore::open(src_dir.path()).unwrap();
        let v1_ck = ro.checkpoint_unvalidated(&v1_id).unwrap();
        let report = migrate_checkpoint(
            &v1_ck,
            &dst_store,
            &MigrateOptions {
                verify_parity: true,
                ..Default::default()
            },
        )
        .unwrap();

        assert_eq!(report.components[0].widened_scales, 1);
        let parity = report.parity.unwrap();
        assert_eq!(parity.verified_tensors, 1);
        assert_eq!(parity.exact_zero_diff_tensors, 1);
        assert_eq!(parity.max_fold_abs_diff, 0.0);

        let v2_ck = dst_store
            .checkpoint(report.output_header.as_ref().unwrap())
            .unwrap();
        let v1_t = v1_ck
            .header()
            .tensor("model", "model.layers.0.mlp.up_proj.weight")
            .unwrap();
        let v2_t = v2_ck.tensor("model", "blk.0.ffn_up.weight").unwrap();
        // Widened BF16 -> F32 scale MUST NOT take the verbatim fast path; must fall back to full decode!
        assert!(!can_verify_verbatim_encoded(v1_t, v2_t));

        // Flip 1 byte in the widened F32 scale and confirm full decode parity catches it loudly.
        let scale_part = v2_t.part("scale").unwrap();
        let mut hdr = v2_ck.header().clone();
        let chunk_idx = scale_part.chunk as usize;
        let mut chunk_bytes = dst_store.read(&hdr.chunks[chunk_idx]).unwrap();
        chunk_bytes[scale_part.offset as usize + 3] ^= 0x04;
        hdr.chunks[chunk_idx] = dst_store.put_bytes(&chunk_bytes).unwrap();
        let tampered_id = dst_store.put_bytes(&hdr.to_cbor().unwrap()).unwrap();
        let tampered_ck = dst_store.checkpoint(&tampered_id).unwrap();

        let planned = vec![PlannedComponent {
            name: "model".into(),
            arch: COZY_ARCH_QWEN3_5_LM.into(),
            summary: report.components[0].clone(),
            tensors: vec![PlannedTensor {
                v2_key: "blk.0.ffn_up.weight".into(),
                group_id: v2_ck.header().tensor_group_id("model", "blk.0.ffn_up.weight").unwrap(),
                group_kind: GroupKind::StreamedBlock { index: 0 },
                origin: TransformOrigin::ExactFromV1 {
                    v1_key: "model.layers.0.mlp.up_proj.weight".into(),
                },
            }],
        }];
        let v1_src = StoreCheckpointSource { ck: v1_ck };
        let err = verify_parity(&v1_src, &tampered_ck, &dst_store, &planned)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("bytes differ") && !err.contains("raw part bytes differ"),
            "expected full-decode parity failure for widened scale tamper, got: {err}"
        );
    }
}

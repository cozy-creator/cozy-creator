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
use serde_json::{json, Map, Value as Json};

use crate::format::decode::elem;
use crate::format::layout::{
    self, GROUP_STAGE_ADALN, GROUP_STAGE_AUDIO, GROUP_STAGE_DECODER, GROUP_STAGE_ENCODER,
    GROUP_STAGE_LM_HEAD, GROUP_STAGE_MTP, GROUP_STAGE_REFINER, GROUP_STAGE_VISION,
};
use crate::format::{
    self, is_header, is_valid_arch, Body, Component, Config, Dtype, Encoding, GlobalScale,
    GroupKind, Header, HeaderVersion, Location, Metadata, Model, NibbleOrder, ObjectRef, PartBytes,
    Provenance, ScaleLayout, Tensor, Tree, Value, GGUF_VALUES, GROUP_PINNED_SHARED, GROUP_STAGE_ONLY_BASE,
    HEADER_FORMAT, HEADER_FORMAT_V2,
};
use crate::store::{Checkpoint, Error, ReadOnlyStore, Result, Store, StoreWriter};
use crate::writer::{Data, PartData, Source, Writer};
use crate::ExecLayout;

/// Built-in Cozy architecture tags (`cozy.*` namespace; `cozytensors/2` remains open to any
/// valid third-party `<namespace>/<major>` tag such as `"alice/my_dit/1"`).
pub const COZY_ARCH_FLUX3_KLEIN_DIT: &str = "cozy.flux_3_klein.dit/1";
pub const COZY_ARCH_QWEN_IMAGE_2_DIT: &str = "cozy.qwen_image_2.dit/1";
pub const COZY_ARCH_MINIMAX_H3_DIT: &str = "cozy.minimax_h3.dit/1";
pub const COZY_ARCH_MINIMAX_H3_IMAGE_DIT: &str = "cozy.minimax_h3_image.dit/1";
pub const COZY_ARCH_P_H3_IMAGE_DIT: &str = "cozy.p_h3_image.dit/1";
pub const COZY_ARCH_P_H3_TEXT_CONNECTOR: &str = "cozy.p_h3_image.text_connector/1";
pub const COZY_ARCH_MINIMAX_H3_VIDEO_VAE: &str = "cozy.minimax_h3.video_vae/1";
pub const COZY_ARCH_MINIMAX_H3_VAE_ENCODER: &str = "cozy.minimax_h3.vae_encoder/1";
pub const COZY_ARCH_MINIMAX_H3_AUDIO_VAE: &str = "cozy.minimax_h3.audio_vae/1";
pub const COZY_ARCH_MINIMAX_H3_LATENT_UPSCALER: &str = "cozy.minimax_h3.latent_upscaler/1";
pub const COZY_ARCH_AUTOENCODER_KL: &str = "cozy.autoencoder_kl.vae/1";
pub const COZY_ARCH_BIREFNET: &str = "cozy.birefnet/1";
pub const COZY_ARCH_RELAYVSR_WAN: &str = "cozy.relayvsr.wan/1";
pub const COZY_ARCH_RELAYVSR_FLASH: &str = "cozy.relayvsr.flash/1";
pub const COZY_ARCH_SEEDVR2_DIT: &str = "cozy.seedvr2.dit/1";
pub const COZY_ARCH_SEEDVR2_VAE: &str = "cozy.seedvr2.vae/1";
pub const COZY_ARCH_SEEDVR2_CONDITIONING: &str = "cozy.seedvr2.conditioning/1";
pub const COZY_ARCH_QWEN3_LM: &str = "cozy.qwen3.lm/1";
pub const COZY_ARCH_QWEN3_VL_LM: &str = "cozy.qwen3_vl.lm/1";
pub const COZY_ARCH_QWEN3_VL_VISION: &str = "cozy.qwen3_vl.vision/1";
pub const COZY_ARCH_QWEN3_5_LM: &str = "cozy.qwen3_5.lm/1";
pub const COZY_ARCH_QWEN4_LM: &str = "cozy.qwen4.lm/1";
pub const COZY_ARCH_LORA: &str = "cozy.lora/1";
pub const COZY_ARCH_TOKENIZER: &str = "cozy.tokenizer/1";
pub const COZY_ARCH_SCHEDULER: &str = "cozy.scheduler/1";
pub const COZY_ARCH_PROCESSOR: &str = "cozy.processor/1";
pub const COZY_ARCH_METADATA: &str = "cozy.metadata/1";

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
            w.set_format_version(HeaderVersion::V2);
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
        let (arch, canonical_config) = classify_and_synthesize_config_with_source(
            src,
            comp,
            v1_header,
            &opts.arch_overrides,
        )?;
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

fn migrate_component(
    src: &dyn V1Source,
    comp: &Component,
    arch: &str,
    canonical_config: Config,
    mut writer: Option<&mut Writer>,
    opts: &MigrateOptions,
) -> Result<PlannedComponent> {
    let has_decoder = comp
        .tensors
        .iter()
        .any(|t| strip_wrapper_prefixes(&t.key).starts_with("decoder."));

    // Pre-scan normalized keys to detect weight_norm pairs, audio_vae QKV bias parts,
    // and FLUX.3 mode block count (for non-colliding single_transformer_blocks group_ids).
    let mut norm_map: BTreeMap<String, usize> = BTreeMap::new();
    let mut normalized_keys: Vec<String> = Vec::with_capacity(comp.tensors.len());
    let mut max_mode_block: Option<u32> = None;
    for (idx, t) in comp.tensors.iter().enumerate() {
        let mut norm = normalize_key_for_arch(arch, &t.key);
        // `tfs import` calls a GGUF's `ssm_a`, which is `-exp(A_log)`, `A_log`: it is folded below like any `ssm_a`.
        if t.key.ends_with(".linear_attn.A_log") && comp.gguf_values() {
            norm.truncate(norm.len() - "_log".len());
        }
        if arch == COZY_ARCH_FLUX3_KLEIN_DIT {
            if let Some(bi) = flux3_mode_block_index(&norm) {
                max_mode_block = Some(max_mode_block.map_or(bi, |m| m.max(bi)));
            }
        }
        norm_map.insert(norm.clone(), idx);
        normalized_keys.push(norm);
    }
    let num_mode_blocks = max_mode_block.map_or(0, |m| m + 1);

    // Detect `(<prefix>.weight_g, <prefix>.weight_v)` pairs to pre-fold into `<prefix>.weight`.
    let mut weight_norm_v_to_g: BTreeMap<usize, usize> = BTreeMap::new();
    let mut weight_norm_g_indices: BTreeSet<usize> = BTreeSet::new();
    for (idx, norm) in normalized_keys.iter().enumerate() {
        if let Some(stem) = norm.strip_suffix(".weight_v") {
            let g_key = format!("{stem}.weight_g");
            if let Some(&g_idx) = norm_map.get(&g_key) {
                weight_norm_v_to_g.insert(idx, g_idx);
                weight_norm_g_indices.insert(g_idx);
            }
        }
    }

    // Detect MiniMax-H3 Audio VAE pre_block QKV bias pieces to pre-concat into `pre_block.attn.qkv.bias`.
    let mut concat_qkv_indices: Option<[usize; 3]> = None;
    if arch == COZY_ARCH_MINIMAX_H3_AUDIO_VAE && !norm_map.contains_key("pre_block.attn.qkv.bias") {
        if let (Some(&qi), Some(&ki), Some(&vi)) = (
            norm_map.get("pre_block.attn.q_bias"),
            norm_map.get("pre_block.attn.zero_k_bias"),
            norm_map.get("pre_block.attn.v_bias"),
        ) {
            concat_qkv_indices = Some([qi, ki, vi]);
        }
    }

    if let Some(w) = writer.as_deref_mut() {
        let mut cw = w.component(
            &comp.name,
            comp.class.clone(),
            canonical_config.clone(),
            comp.config_file.as_deref(),
        )?;
        cw.set_arch(arch)?;
        for asset_name in comp.assets.keys() {
            let bytes = src.read_asset(&comp.name, asset_name)?;
            cw.asset(asset_name, &bytes)?;
        }
    }

    let mut summary = ComponentMigrationSummary {
        name: comp.name.clone(),
        arch: arch.to_owned(),
        input_tensors: comp.tensors.len(),
        output_tensors: 0,
        dropped_training_tensors: Vec::new(),
        folded_weight_norm: 0,
        folded_a_log: 0,
        widened_scales: 0,
        reshaped_conv1d: 0,
        transcoded_layouts: 0,
        aligned_norm_bias: 0,
        groups: 0,
    };
    let mut planned_tensors: Vec<PlannedTensor> = Vec::new();
    let mut seen_out_keys: BTreeSet<String> = BTreeSet::new();
    let mut used_groups: BTreeSet<u32> = BTreeSet::new();

    for (idx, tensor) in comp.tensors.iter().enumerate() {
        let norm_key = &normalized_keys[idx];

        // 1. Drop training-only / eval-unused tensors.
        if is_training_only_tensor(arch, norm_key, has_decoder) {
            summary.dropped_training_tensors.push(tensor.key.clone());
            continue;
        }

        // 2. Skip `weight_g` (emitted together with `weight_v` as folded `.weight`).
        if weight_norm_g_indices.contains(&idx) {
            continue;
        }

        // 3. Skip separate audio_vae QKV bias pieces (emitted at `q_bias` position as `pre_block.attn.qkv.bias`).
        if let Some([qi, ki, vi]) = concat_qkv_indices {
            if idx == ki || idx == vi {
                continue;
            }
            if idx == qi {
                let v2_key = "pre_block.attn.qkv.bias".to_owned();
                let (gid, gkind) = assign_group_for_arch(arch, &v2_key, num_mode_blocks);
                if !seen_out_keys.insert(v2_key.clone()) {
                    return Err(bad(format!(
                        "{}: duplicate canonical tensor key {v2_key:?}",
                        comp.name
                    )));
                }
                let q_key = comp.tensors[qi].key.clone();
                let k_key = comp.tensors[ki].key.clone();
                let v_key = comp.tensors[vi].key.clone();
                if let Some(w) = writer.as_deref_mut() {
                    let mut cat: Vec<f32> = Vec::new();
                    for k in [&q_key, &k_key, &v_key] {
                        let t_piece = comp.tensors.iter().find(|t| &t.key == k).unwrap();
                        let raw = src.decode_tensor(&comp.name, k)?;
                        cat.extend(elem::floats(&t_piece.dtype, &raw));
                    }
                    let out_bytes = f32_slice_to_le_bytes(&cat);
                    let shape = [cat.len() as u64];
                    w.get(&comp.name)
                        .with_group(gid, gkind)?
                        .put(
                            &v2_key,
                            &Dtype::F32,
                            &shape,
                            Data::Plain(Source::Read(&mut out_bytes.as_slice())),
                        )?;
                }
                used_groups.insert(gid);
                planned_tensors.push(PlannedTensor {
                    v2_key,
                    group_id: gid,
                    group_kind: gkind,
                    origin: TransformOrigin::ConcatF32FromV1 {
                        v1_keys: vec![q_key, k_key, v_key],
                    },
                });
                continue;
            }
        }

        // 4. Fold `weight_norm` (`weight_g` + `weight_v` -> F32 `weight`).
        if let Some(&g_idx) = weight_norm_v_to_g.get(&idx) {
            let stem = norm_key
                .strip_suffix(".weight_v")
                .expect("checked when building map");
            let v2_key = format!("{stem}.weight");
            let (gid, gkind) = assign_group_for_arch(arch, &v2_key, num_mode_blocks);
            if !seen_out_keys.insert(v2_key.clone()) {
                return Err(bad(format!(
                    "{}: duplicate canonical tensor key {v2_key:?}",
                    comp.name
                )));
            }
            let g_tensor = &comp.tensors[g_idx];
            if tensor.shape.is_empty() {
                return Err(bad(format!(
                    "{}/{}: cannot fold weight_norm on scalar tensor",
                    comp.name, tensor.key
                )));
            }
            let dim0 = usize::try_from(tensor.shape[0])
                .map_err(|_| bad("weight_norm dim0 overflows usize"))?;
            let inner: usize = tensor.shape[1..]
                .iter()
                .try_fold(1usize, |acc, &d| {
                    acc.checked_mul(usize::try_from(d).ok()?)
                })
                .ok_or_else(|| bad("weight_norm inner stride overflows usize"))?;
            if let Some(w) = writer.as_deref_mut() {
                let g_raw = src.decode_tensor(&comp.name, &g_tensor.key)?;
                let v_raw = src.decode_tensor(&comp.name, &tensor.key)?;
                let g_f32 = elem::floats(&g_tensor.dtype, &g_raw);
                let v_f32 = elem::floats(&tensor.dtype, &v_raw);
                let folded = fold_weight_norm_dim0(&g_f32, &v_f32, dim0, inner)?;
                let out_bytes = f32_slice_to_le_bytes(&folded);
                w.get(&comp.name)
                    .with_group(gid, gkind)?
                    .put(
                        &v2_key,
                        &Dtype::F32,
                        &tensor.shape,
                        Data::Plain(Source::Read(&mut out_bytes.as_slice())),
                    )?;
            }
            summary.folded_weight_norm += 1;
            used_groups.insert(gid);
            planned_tensors.push(PlannedTensor {
                v2_key,
                group_id: gid,
                group_kind: gkind,
                origin: TransformOrigin::WeightNormFold {
                    v1_g_key: g_tensor.key.clone(),
                    v1_v_key: tensor.key.clone(),
                },
            });
            continue;
        }

        // 5. Fold GDN `ssm_a` -> `ssm_a_log = ln(-ssm_a)` (`F32`) when negative decay values present.
        if (norm_key.ends_with(".ssm_a") || norm_key == "ssm_a")
            && matches!(tensor.dtype, Dtype::F32 | Dtype::BF16 | Dtype::F16)
        {
            let v2_key = format!("{norm_key}_log");
            if !norm_map.contains_key(&v2_key) {
                let folded_vals: Option<Vec<f32>> = if opts.dry_run {
                    // Header-only dry-run plans the fold without requiring chunk payload blobs.
                    Some(Vec::new())
                } else {
                    let raw = src.decode_tensor(&comp.name, &tensor.key)?;
                    let vals = elem::floats(&tensor.dtype, &raw);
                    if !vals.is_empty()
                        && vals
                            .iter()
                            .all(|&v| v < 0.0 && (-v).ln().is_finite() && (-v).ln().abs() <= 19.9)
                    {
                        Some(vals.iter().map(|&v| (-v).ln()).collect())
                    } else {
                        None
                    }
                };
                if let Some(a_log) = folded_vals {
                    let (gid, gkind) = assign_group_for_arch(arch, &v2_key, num_mode_blocks);
                    if !seen_out_keys.insert(v2_key.clone()) {
                        return Err(bad(format!(
                            "{}: duplicate canonical tensor key {v2_key:?}",
                            comp.name
                        )));
                    }
                    if let Some(w) = writer.as_deref_mut() {
                        let out_bytes = f32_slice_to_le_bytes(&a_log);
                        w.get(&comp.name)
                            .with_group(gid, gkind)?
                            .put(
                                &v2_key,
                                &Dtype::F32,
                                &tensor.shape,
                                Data::Plain(Source::Read(&mut out_bytes.as_slice())),
                            )?;
                    }
                    summary.folded_a_log += 1;
                    used_groups.insert(gid);
                    planned_tensors.push(PlannedTensor {
                        v2_key,
                        group_id: gid,
                        group_kind: gkind,
                        origin: TransformOrigin::SsmALogFold {
                            v1_key: tensor.key.clone(),
                        },
                    });
                    continue;
                }
            }
        }

        // 6. Standard tensor path: canonical key, optional 2D->3D conv1d reshape, optional 1D
        //    norm/bias BF16 alignment, scale F32 widening, canonical ExecLayout transcode.
        let v2_key = norm_key.clone();
        if !seen_out_keys.insert(v2_key.clone()) {
            return Err(bad(format!(
                "{}: duplicate canonical tensor key {v2_key:?} (from v1 {:?})",
                comp.name, tensor.key
            )));
        }
        let (gid, gkind) = assign_group_for_arch(arch, &v2_key, num_mode_blocks);

        // Compute target shape (2D -> 3D depthwise conv1d `[C, K]` -> `[C, 1, K]`,
        // or DoRA magnitude `[out, 1]` -> `[out]`).
        let mut target_shape = tensor.shape.clone();
        if is_depthwise_conv1d_key(&v2_key) && target_shape.len() == 2 {
            target_shape = vec![target_shape[0], 1, target_shape[1]];
            summary.reshaped_conv1d += 1;
        } else if arch == COZY_ARCH_LORA
            && v2_key.ends_with(".lora_magnitude_vector")
            && target_shape.len() == 2
            && target_shape[1] == 1
        {
            target_shape = vec![target_shape[0]];
        }

        let origin = write_or_plan_tensor(
            src,
            &comp.name,
            arch,
            tensor,
            &v2_key,
            &target_shape,
            gid,
            gkind,
            writer.as_deref_mut(),
            opts,
            &mut summary,
        )?;
        used_groups.insert(gid);
        planned_tensors.push(PlannedTensor {
            v2_key,
            group_id: gid,
            group_kind: gkind,
            origin,
        });
    }

    summary.output_tensors = planned_tensors.len();
    summary.groups = used_groups.len();

    Ok(PlannedComponent {
        name: comp.name.clone(),
        arch: arch.to_owned(),
        summary,
        tensors: planned_tensors,
    })
}

#[allow(clippy::too_many_arguments)]
fn write_or_plan_tensor(
    src: &dyn V1Source,
    comp_name: &str,
    arch: &str,
    tensor: &Tensor,
    v2_key: &str,
    target_shape: &[u64],
    gid: u32,
    gkind: GroupKind,
    writer: Option<&mut Writer>,
    opts: &MigrateOptions,
    summary: &mut ComponentMigrationSummary,
) -> Result<TransformOrigin> {
    match &tensor.body {
        Body::Data(loc) => {
            if let Dtype::Other(name) = &tensor.dtype {
                return Err(bad(format!(
                    "{comp_name}/{}: unknown plain dtype {name:?} is not allowed in cozytensors/2",
                    tensor.key
                )));
            }
            // Align 1D H3 DiT block/refiner norms & biases from F32/F16 -> BF16 to match kernels.
            let align_h3_bf16 = matches!(
                arch,
                COZY_ARCH_MINIMAX_H3_DIT
                    | COZY_ARCH_MINIMAX_H3_IMAGE_DIT
                    | COZY_ARCH_P_H3_IMAGE_DIT
            ) && target_shape.len() == 1
                && matches!(tensor.dtype, Dtype::F32 | Dtype::F16)
                && (v2_key.starts_with("transformer_blocks.")
                    || v2_key.starts_with("token_refiner."));

            if align_h3_bf16 {
                summary.aligned_norm_bias += 1;
                if let Some(w) = writer {
                    let raw = src.read_location(loc)?;
                    let vals = elem::floats(&tensor.dtype, &raw);
                    let bf16_bytes = f32_slice_to_bf16_le_bytes(&vals);
                    w.get(comp_name)
                        .with_group(gid, gkind)?
                        .put(
                            v2_key,
                            &Dtype::BF16,
                            target_shape,
                            Data::Plain(Source::Read(&mut bf16_bytes.as_slice())),
                        )?;
                }
                return Ok(TransformOrigin::Bf16AlignedFromV1 {
                    v1_key: tensor.key.clone(),
                });
            }

            if let Some(w) = writer {
                let raw = src.read_location(loc)?;
                w.get(comp_name)
                    .with_group(gid, gkind)?
                    .put(
                        v2_key,
                        &tensor.dtype,
                        target_shape,
                        Data::Plain(Source::Read(&mut raw.as_slice())),
                    )?;
            }
            Ok(TransformOrigin::ExactFromV1 {
                v1_key: tensor.key.clone(),
            })
        }
        Body::Encoded { encoding, parts } => {
            // Fast path: already canonical v2 layout (just copy raw parts).
            if ExecLayout::validate_canonical_v2(tensor).is_ok() {
                if let Some(w) = writer {
                    let mut owned: Vec<(String, Dtype, Vec<u64>, Vec<u8>)> =
                        Vec::with_capacity(parts.len());
                    for p in parts {
                        let bytes = src.read_location(&p.at())?;
                        owned.push((p.role.clone(), p.dtype.clone(), p.shape.clone(), bytes));
                    }
                    put_owned_encoded(
                        w,
                        comp_name,
                        v2_key,
                        &tensor.dtype,
                        target_shape,
                        encoding.clone(),
                        &owned,
                        gid,
                        gkind,
                    )?;
                }
                return Ok(TransformOrigin::ExactFromV1 {
                    v1_key: tensor.key.clone(),
                });
            }

            // Case A: Canonical FP-scale scheme with BF16/F16 `scale` -> widen scale to F32!
            if matches!(
                encoding.scheme.as_str(),
                "int8.convrot" | "fp8.rowwise" | "fp8.tensorwise" | "w4a8.convrot"
            ) && ExecLayout::validate_canonical(tensor).is_ok()
            {
                summary.widened_scales += 1;
                if let Some(w) = writer {
                    let mut owned: Vec<(String, Dtype, Vec<u64>, Vec<u8>)> =
                        Vec::with_capacity(parts.len());
                    for p in parts {
                        let bytes = src.read_location(&p.at())?;
                        if p.role == "scale" && p.dtype != Dtype::F32 {
                            let vals = elem::floats(&p.dtype, &bytes);
                            owned.push((
                                p.role.clone(),
                                Dtype::F32,
                                p.shape.clone(),
                                f32_slice_to_le_bytes(&vals),
                            ));
                        } else {
                            owned.push((p.role.clone(), p.dtype.clone(), p.shape.clone(), bytes));
                        }
                    }
                    put_owned_encoded(
                        w,
                        comp_name,
                        v2_key,
                        &tensor.dtype,
                        target_shape,
                        encoding.clone(),
                        &owned,
                        gid,
                        gkind,
                    )?;
                }
                return Ok(TransformOrigin::ExactFromV1 {
                    v1_key: tensor.key.clone(),
                });
            }

            // Case B: Non-canonical NVFP4 / SVDQ-NVFP4 (`high_first`, `cublas_128x4`, `divide`)
            // -> transcode directly to canonical `low_first` + `row_major` + `multiply`!
            if matches!(encoding.scheme.as_str(), "nvfp4" | "svdq.nvfp4") {
                let is_divide = encoding
                    .params
                    .get("global_scale")
                    .and_then(Value::as_str)
                    == Some("divide");
                let is_high_first = encoding
                    .params
                    .get("nibble_order")
                    .and_then(Value::as_str)
                    == Some("high_first");
                let is_cublas = encoding
                    .params
                    .get("scale_layout")
                    .and_then(Value::as_str)
                    == Some("cublas_128x4");

                summary.transcoded_layouts += 1;
                if let Some(w) = writer {
                    let mut new_enc = Encoding::nvfp4(
                        GlobalScale::Multiply,
                        NibbleOrder::LowFirst,
                        ScaleLayout::RowMajor,
                    );
                    if encoding.scheme == "svdq.nvfp4" {
                        new_enc.scheme = "svdq.nvfp4".into();
                    }
                    let mut owned: Vec<(String, Dtype, Vec<u64>, Vec<u8>)> =
                        Vec::with_capacity(parts.len());
                    for p in parts {
                        let mut bytes = src.read_location(&p.at())?;
                        let mut p_shape = p.shape.clone();
                        if p.role == "weight" && is_high_first {
                            for b in &mut bytes {
                                *b = (*b << 4) | (*b >> 4);
                            }
                        } else if p.role == "scale" && is_cublas {
                            let (untiled, new_shape) =
                                untile_cublas_128x4(&bytes, &tensor.shape, 16)?;
                            bytes = untiled;
                            p_shape = new_shape;
                        } else if (p.role == "scale_2" || p.role == "input_scale") && is_divide {
                            let vals = elem::floats(&p.dtype, &bytes);
                            let inv: Vec<f32> = vals
                                .into_iter()
                                .map(|g| if g == 0.0 { 0.0 } else { 1.0f32 / g })
                                .collect();
                            bytes = f32_slice_to_le_bytes(&inv);
                        }
                        owned.push((p.role.clone(), p.dtype.clone(), p_shape, bytes));
                    }
                    put_owned_encoded(
                        w,
                        comp_name,
                        v2_key,
                        &tensor.dtype,
                        target_shape,
                        new_enc,
                        &owned,
                        gid,
                        gkind,
                    )?;
                }
                return Ok(if is_divide {
                    TransformOrigin::ReciprocalScaleTranscode {
                        v1_key: tensor.key.clone(),
                    }
                } else {
                    TransformOrigin::ExactFromV1 {
                        v1_key: tensor.key.clone(),
                    }
                });
            }

            // Case C: `comfy.asym_w4a8_int8` matching Cozy's `w4a8.convrot` profile
            // (`group_size == 16`, `group_scale` F8_E4M3, no `correction`) -> re-tag cleanly!
            if encoding.scheme == "comfy.asym_w4a8_int8" {
                let group_16 = encoding
                    .params
                    .get("group_size")
                    .and_then(Value::as_u64)
                    == Some(16);
                let rot_size = encoding
                    .params
                    .get("rotation_size")
                    .and_then(Value::as_u64);
                let rot_h4 = encoding
                    .params
                    .get("rotation")
                    .and_then(Value::as_str)
                    == Some("kron_regular_h4");
                let has_corr = parts.iter().any(|p| p.role == "correction");
                let gs_e4m3 = parts
                    .iter()
                    .find(|p| p.role == "group_scale")
                    .map_or(false, |p| p.dtype == Dtype::F8_E4M3);
                if group_16 && rot_h4 && !has_corr && gs_e4m3 {
                    if let Some(rs) = rot_size {
                        summary.transcoded_layouts += 1;
                        if let Some(w) = writer {
                            let new_enc = Encoding::w4a8_convrot(rs);
                            let mut owned: Vec<(String, Dtype, Vec<u64>, Vec<u8>)> =
                                Vec::with_capacity(parts.len());
                            for p in parts {
                                let bytes = src.read_location(&p.at())?;
                                owned.push((p.role.clone(), p.dtype.clone(), p.shape.clone(), bytes));
                            }
                            put_owned_encoded(
                                w,
                                comp_name,
                                v2_key,
                                &tensor.dtype,
                                target_shape,
                                new_enc,
                                &owned,
                                gid,
                                gkind,
                            )?;
                        }
                        return Ok(TransformOrigin::ExactFromV1 {
                            v1_key: tensor.key.clone(),
                        });
                    }
                }
            }

            // Case D: Remaining non-canonical legacy schemes (`fp8.blockwise`, `int8.rowwise`,
            // `mxfp8`, `bnb.*`, etc.): refuse loudly unless `--dequantize-legacy` is explicitly set.
            if opts.dequantize_legacy {
                summary.transcoded_layouts += 1;
                if let Some(w) = writer {
                    let decoded = src.decode_tensor(comp_name, &tensor.key)?;
                    w.get(comp_name)
                        .with_group(gid, gkind)?
                        .put(
                            v2_key,
                            &tensor.dtype,
                            target_shape,
                            Data::Plain(Source::Read(&mut decoded.as_slice())),
                        )?;
                }
                return Ok(TransformOrigin::ExactFromV1 {
                    v1_key: tensor.key.clone(),
                });
            }

            Err(bad(format!(
                "{comp_name}/{}: non-canonical encoding {} cannot be represented directly in cozytensors/2 \
                 (pass --dequantize-legacy to decode to plain {}, or re-quantize into a canonical ExecLayout)",
                tensor.key, encoding, tensor.dtype
            )))
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn put_owned_encoded(
    w: &mut Writer,
    comp_name: &str,
    v2_key: &str,
    dtype: &Dtype,
    shape: &[u64],
    encoding: Encoding,
    owned: &[(String, Dtype, Vec<u64>, Vec<u8>)],
    gid: u32,
    gkind: GroupKind,
) -> Result<()> {
    let mut slices: Vec<&[u8]> = owned.iter().map(|(_, _, _, b)| b.as_slice()).collect();
    let mut parts_data: Vec<PartData<'_>> = Vec::with_capacity(owned.len());
    for ((role, p_dtype, p_shape, _), slice) in owned.iter().zip(slices.iter_mut()) {
        parts_data.push(PartData {
            role: role.clone(),
            dtype: p_dtype.clone(),
            shape: p_shape.clone(),
            data: Source::Read(slice),
        });
    }
    w.get(comp_name)
        .with_group(gid, gkind)?
        .put(
            v2_key,
            dtype,
            shape,
            Data::Encoded {
                encoding,
                parts: parts_data,
            },
        )
}

/// Untile ComfyUI `cublas_128x4` NVFP4 E4M3 scales into canonical `row_major` `[lead..., C/block]`.
/// Matches the exact tile formula in `cozytensors/src/format/decode/grid.rs`.
fn untile_cublas_128x4(
    tiled: &[u8],
    logical_shape: &[u64],
    block_size: usize,
) -> Result<(Vec<u8>, Vec<u64>)> {
    if logical_shape.len() < 2 {
        return Err(bad(format!(
            "cublas_128x4 requires rank >= 2, got {logical_shape:?}"
        )));
    }
    let cols = usize::try_from(*logical_shape.last().unwrap())
        .map_err(|_| bad("cublas_128x4 cols overflows usize"))?;
    let height = usize::try_from(logical_shape[logical_shape.len() - 2])
        .map_err(|_| bad("cublas_128x4 height overflows usize"))?;
    let rows: usize = logical_shape[..logical_shape.len() - 1]
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(usize::try_from(d).ok()?))
        .ok_or_else(|| bad("cublas_128x4 rows overflows usize"))?;
    let w = cols.div_ceil(block_size);
    let matrix = height.div_ceil(128) * 128 * w.div_ceil(4) * 4;

    let mut out = vec![0u8; rows * w];
    for i in 0..rows {
        let m = i / height;
        let r = i % height;
        for b in 0..w {
            let tile = (r / 128) * w.div_ceil(4) + (b / 4);
            let src_idx =
                m * matrix + tile * 512 + (r % 32) * 16 + ((r % 128) / 32) * 4 + (b % 4);
            let Some(&val) = tiled.get(src_idx) else {
                return Err(bad(format!(
                    "cublas_128x4 scale index {src_idx} out of range (len {})",
                    tiled.len()
                )));
            };
            out[i * w + b] = val;
        }
    }
    let mut new_shape = logical_shape[..logical_shape.len() - 1].to_vec();
    new_shape.push(w as u64);
    Ok((out, new_shape))
}

/// Fold PyTorch `weight_norm` along dim 0 using f64 accumulation (matching
/// `minimax_h3::audio_vae::fold_weight_norm_dim0`).
pub fn fold_weight_norm_dim0(
    weight_g: &[f32],
    weight_v: &[f32],
    dim0: usize,
    inner_stride: usize,
) -> Result<Vec<f32>> {
    let expected_v = dim0
        .checked_mul(inner_stride)
        .ok_or_else(|| bad("fold_weight_norm_dim0 size overflow"))?;
    if weight_g.len() != dim0 || weight_v.len() != expected_v {
        return Err(bad(format!(
            "fold_weight_norm_dim0 len mismatch: g={} (expected {dim0}), v={} (expected {expected_v})",
            weight_g.len(),
            weight_v.len()
        )));
    }
    let mut folded = vec![0.0f32; expected_v];
    for i in 0..dim0 {
        let row = &weight_v[i * inner_stride..(i + 1) * inner_stride];
        let norm = row
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            .sqrt();
        let scale = if norm > 0.0 {
            f64::from(weight_g[i]) / norm
        } else {
            0.0
        };
        for (dst, &v) in folded[i * inner_stride..(i + 1) * inner_stride]
            .iter_mut()
            .zip(row)
        {
            *dst = (f64::from(v) * scale) as f32;
        }
    }
    Ok(folded)
}

fn f32_slice_to_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn f32_slice_to_bf16_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&format::decode::bf16(v).to_le_bytes());
    }
    out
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

// ============================================================================
// Component Classifier & Complete Canonical Cozy Config Synthesizer
// ============================================================================

/// Classify a `cozytensors/1` component into its open namespaced `arch` tag and synthesize its
/// complete canonical typed `config` map.
///
/// Explicitly refuses unrecognized components unless an `--arch` override is supplied.
pub fn classify_and_synthesize_config(
    comp: &Component,
    header_meta: &Metadata,
    overrides: &BTreeMap<String, String>,
) -> Result<(String, Config)> {
    let explicit_arch = overrides
        .get(&comp.name)
        .or_else(|| overrides.get("*"))
        .map(String::as_str);

    if let Some(arch) = explicit_arch {
        if !is_valid_arch(arch) {
            return Err(bad(format!(
                "component {:?}: invalid --arch override {arch:?} (expected <namespace>/<major>, e.g. \"alice/my_dit/1\")",
                comp.name
            )));
        }
        let cfg = synthesize_config_for_arch(arch, comp, &comp.config, header_meta)?;
        return Ok((arch.to_owned(), cfg));
    }

    let arch = detect_cozy_arch(comp, &[], header_meta)?;
    let cfg = synthesize_config_for_arch(arch, comp, &comp.config, header_meta)?;
    Ok((arch.to_owned(), cfg))
}

fn classify_and_synthesize_config_with_source(
    src: &dyn V1Source,
    comp: &Component,
    header: &Header,
    overrides: &BTreeMap<String, String>,
) -> Result<(String, Config)> {
    let effective_cfg = load_effective_component_config(src, comp);
    let explicit_arch = overrides
        .get(&comp.name)
        .or_else(|| overrides.get("*"))
        .map(String::as_str);

    if let Some(arch) = explicit_arch {
        if !is_valid_arch(arch) {
            return Err(bad(format!(
                "component {:?}: invalid --arch override {arch:?} (expected <namespace>/<major>, e.g. \"alice/my_dit/1\")",
                comp.name
            )));
        }
        let cfg = synthesize_config_for_arch(arch, comp, &effective_cfg, &header.metadata)?;
        return Ok((arch.to_owned(), cfg));
    }

    let arch = detect_cozy_arch_with_config(comp, &effective_cfg, header.components(), &header.metadata)?;
    let cfg = synthesize_config_for_arch(arch, comp, &effective_cfg, &header.metadata)?;
    Ok((arch.to_owned(), cfg))
}

/// Flatten TensorFS v3 GGUF metadata JSON (`{"version": 3, "kv": [[key, type_tag, value], ...]}`)
/// into a flat `{ key: value }` [`Config`] map when a component stores GGUF metadata in an asset
/// (such as `openuncensored/qwen4-35b-a3b-uncensored@0.4.0-rc.1`'s `*.gguf.json`).
fn load_effective_component_config(src: &dyn V1Source, comp: &Component) -> Config {
    if comp.config.keys().any(|key| key != GGUF_VALUES) {
        return flatten_gguf_kv_config(comp.config.clone());
    }
    let mut direct_names = vec!["config.json"];
    if comp.config_name() != "config.json" {
        direct_names.push(comp.config_name());
    }
    for name in direct_names {
        if comp.assets.contains_key(name) {
            if let Ok(bytes) = src.read_asset(&comp.name, name) {
                if let Ok(Json::Object(obj)) = serde_json::from_slice::<Json>(&bytes) {
                    return flatten_gguf_kv_config(obj);
                }
            }
        }
    }
    for asset_name in comp.assets.keys() {
        let lower = asset_name.to_ascii_lowercase();
        let is_gguf_json = matches!(
            lower.as_str(),
            "gguf_kv.json" | "gguf_metadata.json" | "metadata.json"
        ) || (lower.contains("gguf") && lower.ends_with(".json"));
        if !is_gguf_json {
            continue;
        }
        let Ok(bytes) = src.read_asset(&comp.name, asset_name) else {
            continue;
        };
        if let Ok(Json::Object(obj)) = serde_json::from_slice::<Json>(&bytes) {
            return flatten_gguf_kv_config(obj);
        }
    }
    Config::new()
}

fn flatten_gguf_kv_config(mut obj: Config) -> Config {
    let Some(Json::Array(kv_entries)) = obj.get("kv") else {
        return obj;
    };
    let mut flat = Config::with_capacity(kv_entries.len());
    for entry in kv_entries {
        let Some(tuple) = entry.as_array() else {
            continue;
        };
        if tuple.len() < 3 {
            continue;
        }
        let Some(key) = tuple[0].as_str() else {
            continue;
        };
        let ty = tuple[1].as_str().unwrap_or("");
        let raw_val = &tuple[2];
        let unpacked = if ty == "array" {
            if let Some(arr_pair) = raw_val.as_array() {
                if arr_pair.len() == 2 && arr_pair[0].is_string() && arr_pair[1].is_array() {
                    arr_pair[1].clone()
                } else {
                    raw_val.clone()
                }
            } else {
                raw_val.clone()
            }
        } else {
            raw_val.clone()
        };
        flat.insert(key.to_owned(), unpacked);
    }
    if flat.is_empty() {
        return obj;
    }
    obj.remove("kv");
    for (k, v) in obj {
        flat.entry(k).or_insert(v);
    }
    flat
}

fn detect_cozy_arch(
    comp: &Component,
    sibling_components: &[Component],
    header_meta: &Metadata,
) -> Result<&'static str> {
    detect_cozy_arch_with_config(comp, &comp.config, sibling_components, header_meta)
}

fn detect_cozy_arch_with_config(
    comp: &Component,
    effective_cfg: &Config,
    sibling_components: &[Component],
    header_meta: &Metadata,
) -> Result<&'static str> {
    if comp.tensors.is_empty() {
        let lower_name = comp.name.to_ascii_lowercase();
        let lower_cls = comp.class.name.to_ascii_lowercase();
        if lower_name.contains("tokenizer") || lower_cls.contains("tokenizer") {
            return Ok(COZY_ARCH_TOKENIZER);
        }
        if lower_name.contains("scheduler") || lower_cls.contains("scheduler") {
            return Ok(COZY_ARCH_SCHEDULER);
        }
        if lower_name.contains("processor")
            || lower_name.contains("extractor")
            || lower_cls.contains("processor")
            || lower_cls.contains("extractor")
        {
            return Ok(COZY_ARCH_PROCESSOR);
        }
        if lower_name == "model" || lower_name == "metadata" || !comp.config.is_empty() {
            return Ok(COZY_ARCH_METADATA);
        }
        return Err(bad(format!(
            "unrecognized asset-only component {:?} (class {:?}); pass --arch {}=<ns/major>",
            comp.name, comp.class.name, comp.name
        )));
    }

    let bare_keys: BTreeSet<String> = comp
        .tensors
        .iter()
        .map(|t| strip_wrapper_prefixes(&t.key))
        .collect();
    let has = |k: &str| bare_keys.contains(k);
    let has_prefix = |p: &str| bare_keys.iter().any(|k| k.starts_with(p));
    let has_substr = |s: &str| bare_keys.iter().any(|k| k.contains(s));

    // 1. LoRA / DoRA adapters (including H3 Turbo / Regenerate bare `.lora_down` / `.lora_up`).
    let is_lora_cfg = comp
        .config
        .get("peft_type")
        .and_then(Json::as_str)
        .map_or(false, |s| s.eq_ignore_ascii_case("lora"));
    let is_lora_meta = match header_meta.get("adapter") {
        Some(Value::Map(m)) => m.contains_key(&comp.name),
        _ => false,
    };
    let has_bare_lora_suffix = bare_keys.iter().any(|k| {
        k.ends_with(".lora_down")
            || k.ends_with(".lora_up")
            || k.ends_with(".lora_A")
            || k.ends_with(".lora_B")
    });
    if is_lora_cfg
        || is_lora_meta
        || has_substr(".lora_A.")
        || has_substr(".lora_B.")
        || has_substr(".lora_down.")
        || has_substr(".lora_up.")
        || has_bare_lora_suffix
    {
        return Ok(COZY_ARCH_LORA);
    }

    // 2. FLUX.3 Klein DiT
    if has_prefix("mode_blocks.image.0.")
        && has_prefix("txt_mode_blocks.0.")
        && has_prefix("single_transformer_blocks.0.")
    {
        return Ok(COZY_ARCH_FLUX3_KLEIN_DIT);
    }

    // 3. Qwen-Image 2.1 DiT
    if has("img_in.weight")
        && has("modulation.1.weight")
        && has("txt_in.text_norm.weight")
        && has("transformer_blocks.0.img_mlp.gate_layer.weight")
    {
        return Ok(COZY_ARCH_QWEN_IMAGE_2_DIT);
    }

    // 4. MiniMax-H3 Audio VAE
    if (has("encoder.block.0.weight_g") || has("encoder.block.0.weight"))
        && (has("decoder.conv_pre.weight_g") || has("decoder.conv_pre.weight"))
        && (has("pre_block.attn.qkv.weight") || has("pre_block.norm1.weight"))
    {
        return Ok(COZY_ARCH_MINIMAX_H3_AUDIO_VAE);
    }

    // 5. MiniMax-H3 Video / Image ViT VAE (bundled or standalone `vae_decoder`)
    if has("decoder.proj_in.weight")
        && (has_prefix("decoder.transformer_blocks.0.") || has("decoder.register_tokens"))
    {
        return Ok(COZY_ARCH_MINIMAX_H3_VIDEO_VAE);
    }

    // 5b. MiniMax-H3 standalone Causal 3D CNN `vae_encoder` (`minimax-h3-image@0.1.1`)
    if has("encoder.conv_in.weight")
        && has_prefix("encoder.down_blocks.0.")
        && !has("decoder.conv_out.weight")
        && !has("decoder.proj_in.weight")
    {
        return Ok(COZY_ARCH_MINIMAX_H3_VAE_ENCODER);
    }

    // 5c. MiniMax-H3 Latent Upscaler (`LatentResizer3D`, `lbh-123-ai/h3-latent-upscaler`)
    if has("conv_in.weight") && has("embed.0.weight") && has_substr(".dwconv.weight") {
        return Ok(COZY_ARCH_MINIMAX_H3_LATENT_UPSCALER);
    }

    // 6. P-H3 Image TextConnector
    if comp.name == "text_connector"
        || (comp.config.contains_key("text_layers") && comp.config.contains_key("text_hidden_size"))
        || (has("input_mean") && has("proj.weight") && has("sink_embedding"))
    {
        return Ok(COZY_ARCH_P_H3_TEXT_CONNECTOR);
    }

    // 7. MiniMax-H3 / MiniMax-H3-Image / P-H3-Image DiT
    //    NOTE: `norm_out.table` appears on ALL AdaLN-pruned H3 DiTs (including video `minimax-h3`
    //    and `p-h3-image`), so never use `norm_out.table` to distinguish image-only DiTs!
    if has("token_refiner.final_norm.weight")
        && (has("transformer_blocks.0.adaln_proj.linear.weight")
            || has("transformer_blocks.0.adaln_proj.table"))
    {
        let fam_name = match header_meta.get("family") {
            Some(Value::Map(m)) => m.get("name").and_then(Value::as_str).unwrap_or(""),
            _ => "",
        };
        if !has("audio_proj_in.weight")
            || has_prefix("pdd_proj_out.")
            || comp.class.name == "MiniMaxH3ImageTransformer2DModel"
            || fam_name.contains("minimax-h3-image")
        {
            return Ok(COZY_ARCH_MINIMAX_H3_IMAGE_DIT);
        }
        let has_ph3_sibling = sibling_components.iter().any(|s| {
            s.name == "text_connector"
                || s.class.name == "PH3ImageTextConnector"
                || s.class.name == "AutoencoderKLPH3Image"
        });
        if has_ph3_sibling
            || fam_name.contains("p-h3")
            || fam_name.contains("p_h3")
            || comp.config.contains_key("p_h3")
        {
            return Ok(COZY_ARCH_P_H3_IMAGE_DIT);
        }
        return Ok(COZY_ARCH_MINIMAX_H3_DIT);
    }

    // 8. BiRefNet
    if has("bb.patch_embed.proj.weight")
        && has("decoder.conv_out1.0.weight")
        && has("decoder.decoder_block4.conv_in.weight")
    {
        return Ok(COZY_ARCH_BIREFNET);
    }

    // 8b. RelayVSR (`kopper/relayvsr@0.2.1` — `wan` keyframe denoiser + `flash` streaming decoder)
    if has("patch_embedding.weight")
        && has("lq_proj.conv1.weight")
        && has("lq_proj.out_proj.weight")
        && has("prompt_embeds")
        && has("blocks.0.scale_shift_table")
    {
        return Ok(COZY_ARCH_RELAYVSR_WAN);
    }
    if has("lr_encoder.layers.0.weight")
        && has("condition_encoder.projection.weight")
        && has("video_type_embedding")
        && has("residual_projection.weight")
    {
        return Ok(COZY_ARCH_RELAYVSR_FLASH);
    }

    // 8c. SeedVR2 7B (`bytedance-seed/seedvr2-7b@0.1.1` — `dit` NaDiT + `vae` 3D Causal VAE + `conditioning`)
    if has("vid_in.proj.weight")
        && has("txt_in.weight")
        && has("emb_in.proj_out.weight")
        && has("blocks.0.attn.proj_qkv.vid.weight")
        && has("blocks.0.ada.vid.attn_shift")
        && has("vid_out.proj.weight")
    {
        return Ok(COZY_ARCH_SEEDVR2_DIT);
    }
    if has("encoder.conv_in.weight")
        && has("encoder.down_blocks.0.downsamplers.0.conv.weight")
        && has("decoder.up_blocks.0.upsamplers.0.upscale_conv.weight")
        && has("decoder.conv_out.weight")
    {
        return Ok(COZY_ARCH_SEEDVR2_VAE);
    }
    if comp.name == "conditioning" && has("positive") && comp.tensors.len() <= 4 {
        return Ok(COZY_ARCH_SEEDVR2_CONDITIONING);
    }

    // 9. Qwen4 / Qwen3.5 / Qwen3-VL / Qwen3 LLMs & Vision
    let cfg_arch = effective_cfg
        .get("general.architecture")
        .or_else(|| effective_cfg.get("model_type"))
        .or_else(|| comp.config.get("general.architecture"))
        .or_else(|| comp.config.get("model_type"))
        .and_then(Json::as_str)
        .unwrap_or("")
        .to_ascii_lowercase();
    let arch_list_has = |needle: &str| {
        effective_cfg
            .get("architectures")
            .or_else(|| comp.config.get("architectures"))
            .and_then(Json::as_array)
            .is_some_and(|arr| {
                arr.iter()
                    .filter_map(Json::as_str)
                    .any(|s| s.to_ascii_lowercase().contains(needle))
            })
    };
    let cls_lower = comp.class.name.to_ascii_lowercase();
    let has_text_layers = has_prefix("layers.0.")
        || has_prefix("language_model.layers.0.")
        || has_prefix("text_encoder.layers.0.")
        || has_prefix("blk.0.");
    let has_vision = has_prefix("visual.")
        || has_prefix("v.blk.")
        || has("v.patch_embd.weight")
        || has("v.patch_embd.0.weight");

    if cfg_arch.starts_with("qwen4")
        || arch_list_has("qwen4")
        || cls_lower.contains("qwen4")
        || has_substr("hc_attn")
        || has_substr("ple_key")
        || has_substr("ple.key")
        || has("output_hc_norm.weight")
        || has("output_hc.norm.weight")
    {
        return Ok(COZY_ARCH_QWEN4_LM);
    }
    if cfg_arch.starts_with("qwen35")
        || cfg_arch.starts_with("qwen3_5")
        || cfg_arch.starts_with("qwen3_6")
        || cfg_arch.starts_with("qwen36")
        || cls_lower.contains("qwen3_5")
        || cls_lower.contains("qwen35")
        || has_substr("linear_attn.")
        || has_substr("ssm_conv1d")
        || has_substr("ssm_a")
    {
        return Ok(COZY_ARCH_QWEN3_5_LM);
    }
    if has_vision && !has_text_layers {
        return Ok(COZY_ARCH_QWEN3_VL_VISION);
    }
    if cfg_arch.contains("qwen3vl")
        || cfg_arch.contains("qwen3_vl")
        || cls_lower.contains("qwen3vl")
        || (has_vision && has_text_layers)
    {
        return Ok(COZY_ARCH_QWEN3_VL_LM);
    }
    if cfg_arch.starts_with("qwen3")
        || cls_lower.contains("qwen3")
        || (has_text_layers
            && (has("embed_tokens.weight")
                || has("language_model.embed_tokens.weight")
                || has("token_embd.weight"))
            && (has("layers.0.self_attn.q_norm.weight")
                || has("language_model.layers.0.self_attn.q_norm.weight")
                || has("blk.0.attn_q_norm.weight")))
    {
        return Ok(COZY_ARCH_QWEN3_LM);
    }

    // 10. Generic AutoencoderKL / Diffusers VAE
    if cls_lower.contains("autoencoderkl")
        || (has("encoder.conv_in.weight")
            && has("decoder.conv_out.weight")
            && has_prefix("decoder.up_blocks.0."))
    {
        return Ok(COZY_ARCH_AUTOENCODER_KL);
    }

    let sample: Vec<&str> = comp.tensors.iter().take(4).map(|t| t.key.as_str()).collect();
    Err(bad(format!(
        "unrecognized component {:?} (class {:?}, sample keys {:?}): pass --arch {}=<namespace/major> for custom architectures",
        comp.name, comp.class.name, sample, comp.name
    )))
}

fn synthesize_config_for_arch(
    arch: &str,
    comp: &Component,
    effective_cfg: &Config,
    _header_meta: &Metadata,
) -> Result<Config> {
    match arch {
        COZY_ARCH_FLUX3_KLEIN_DIT => Ok(synth_flux3_klein_config(comp)),
        COZY_ARCH_QWEN_IMAGE_2_DIT => Ok(synth_qwen_image_2_config(comp)),
        COZY_ARCH_MINIMAX_H3_DIT => Ok(synth_minimax_h3_dit_config(comp, false)),
        COZY_ARCH_MINIMAX_H3_IMAGE_DIT => Ok(synth_minimax_h3_dit_config(comp, true)),
        COZY_ARCH_P_H3_IMAGE_DIT => Ok(synth_minimax_h3_dit_config(comp, false)),
        COZY_ARCH_P_H3_TEXT_CONNECTOR => Ok(synth_p_h3_text_connector_config(comp)),
        COZY_ARCH_MINIMAX_H3_VIDEO_VAE => Ok(synth_h3_video_vae_config(comp)),
        COZY_ARCH_MINIMAX_H3_VAE_ENCODER => Ok(synth_h3_vae_encoder_config(comp)),
        COZY_ARCH_MINIMAX_H3_AUDIO_VAE => Ok(synth_h3_audio_vae_config(comp)),
        COZY_ARCH_MINIMAX_H3_LATENT_UPSCALER => Ok(synth_h3_latent_upscaler_config(comp)),
        COZY_ARCH_BIREFNET => Ok(synth_birefnet_config(comp)),
        COZY_ARCH_RELAYVSR_WAN => synth_relayvsr_wan_config(comp, effective_cfg),
        COZY_ARCH_RELAYVSR_FLASH => synth_relayvsr_flash_config(comp, effective_cfg),
        COZY_ARCH_SEEDVR2_DIT => synth_seedvr2_dit_config(comp, effective_cfg),
        COZY_ARCH_SEEDVR2_VAE => synth_seedvr2_vae_config(comp, effective_cfg),
        COZY_ARCH_QWEN3_LM
        | COZY_ARCH_QWEN3_VL_LM
        | COZY_ARCH_QWEN3_5_LM
        | COZY_ARCH_QWEN4_LM => synth_qwen_lm_config(arch, comp, effective_cfg),
        COZY_ARCH_QWEN3_VL_VISION => Ok(synth_qwen3_vl_vision_config(comp, effective_cfg)),
        COZY_ARCH_LORA => Ok(synth_lora_config(comp)),
        COZY_ARCH_AUTOENCODER_KL => Ok(synth_autoencoder_kl_config(comp)),
        // Asset-only built-ins AND open third-party custom namespaces pass through their config map.
        _ => Ok(effective_cfg.clone()),
    }
}

fn shape_map(comp: &Component) -> BTreeMap<String, Vec<u64>> {
    comp.tensors
        .iter()
        .map(|t| (strip_wrapper_prefixes(&t.key), t.shape.clone()))
        .collect()
}

fn json_u64(v: &Json) -> Option<u64> {
    v.as_u64()
        .or_else(|| v.as_i64().and_then(|i| u64::try_from(i).ok()))
}

fn cfg_u64(cfg: &Config, keys: &[&str]) -> Option<u64> {
    for &k in keys {
        if let Some(v) = cfg.get(k).and_then(json_u64) {
            return Some(v);
        }
    }
    None
}

fn cfg_u64_or_first(cfg: &Config, keys: &[&str]) -> Option<u64> {
    for &k in keys {
        if let Some(v) = cfg.get(k) {
            if let Some(u) = json_u64(v) {
                return Some(u);
            }
            if let Some(u) = v.as_array().and_then(|arr| arr.iter().find_map(json_u64)) {
                return Some(u);
            }
        }
    }
    None
}

fn cfg_u64_vec(cfg: &Config, keys: &[&str]) -> Option<Vec<u64>> {
    for &k in keys {
        if let Some(arr) = cfg.get(k).and_then(Json::as_array) {
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                out.push(json_u64(item)?);
            }
            return Some(out);
        }
    }
    None
}

fn cfg_f64(cfg: &Config, keys: &[&str]) -> Option<f64> {
    for &k in keys {
        if let Some(v) = cfg.get(k).and_then(Json::as_f64) {
            if v.is_finite() {
                return Some(v);
            }
        }
    }
    None
}

fn count_indexed(shapes: &BTreeMap<String, Vec<u64>>, prefix: &str) -> Option<u64> {
    let mut max_idx: Option<u64> = None;
    for k in shapes.keys() {
        if let Some(rest) = k.strip_prefix(prefix) {
            if let Some((idx_s, _)) = rest.split_once('.') {
                if let Ok(idx) = idx_s.parse::<u64>() {
                    max_idx = Some(max_idx.map_or(idx, |m| m.max(idx)));
                }
            }
        }
    }
    max_idx.map(|m| m + 1)
}

fn synth_flux3_klein_config(comp: &Component) -> Config {
    let shapes = shape_map(comp);
    let mut dim = 3072u64;
    let mut in_channels = 128u64;
    let mut cond_in_channels = 128u64;
    let mut out_channels = 128u64;
    let mut joint_attention_dim = 20_480u64;
    let mut timestep_channels = 256u64;
    let mut head_dim = 128u64;

    if let Some(s) = shapes.get("x_embedders.image.weight") {
        if s.len() == 2 {
            dim = s[0];
            in_channels = s[1];
        }
    }
    if let Some(s) = shapes.get("x_embedders.image_cond.weight") {
        if s.len() == 2 {
            cond_in_channels = s[1];
        }
    }
    if let Some(s) = shapes.get("proj_out.weight") {
        if s.len() == 2 {
            out_channels = s[0];
        }
    }
    if let Some(s) = shapes.get("context_embedder.weight") {
        if s.len() == 2 {
            joint_attention_dim = s[1];
        }
    }
    if let Some(s) = shapes.get("timestep_embedder.linear_1.weight") {
        if s.len() == 2 {
            timestep_channels = s[1];
        }
    }
    if let Some(s) = shapes
        .get("mode_blocks.image.0.attn.norm_q.weight")
        .or_else(|| shapes.get("single_transformer_blocks.0.attn.norm_q.weight"))
    {
        if s.len() == 1 && s[0] > 0 {
            head_dim = s[0];
        }
    }

    dim = cfg_u64(&comp.config, &["dim"]).unwrap_or(dim);
    head_dim = cfg_u64(&comp.config, &["head_dim", "attention_head_dim"]).unwrap_or(head_dim);
    let num_heads = cfg_u64(&comp.config, &["num_heads", "num_attention_heads"])
        .unwrap_or_else(|| if head_dim > 0 { dim / head_dim } else { 24 });
    let mlp_ratio = cfg_f64(&comp.config, &["mlp_ratio"]).unwrap_or_else(|| {
        shapes
            .get("mode_blocks.image.0.ff.linear_out.weight")
            .or_else(|| shapes.get("single_transformer_blocks.0.ff.linear_out.weight"))
            .filter(|s| s.len() == 2 && dim > 0)
            .map_or(3.0, |s| s[1] as f64 / dim as f64)
    });
    let num_mode_blocks = cfg_u64(&comp.config, &["num_mode_blocks", "num_layers"])
        .or_else(|| count_indexed(&shapes, "mode_blocks.image."))
        .or_else(|| count_indexed(&shapes, "txt_mode_blocks."))
        .unwrap_or(5);
    let num_single_blocks = cfg_u64(&comp.config, &["num_single_blocks", "num_single_layers"])
        .or_else(|| count_indexed(&shapes, "single_transformer_blocks."))
        .unwrap_or(28);
    let eps = cfg_f64(&comp.config, &["eps"]).unwrap_or(1e-6);
    let rope_theta = cfg_f64(&comp.config, &["rope_theta"]).unwrap_or(10_000.0);
    let axes_dims_rope = comp
        .config
        .get("axes_dims_rope")
        .cloned()
        .unwrap_or_else(|| {
            let per = (head_dim / 4) & !1;
            json!([per, per, per, head_dim.saturating_sub(per * 3)])
        });
    let flow_map = comp
        .config
        .get("flow_map")
        .and_then(Json::as_bool)
        .unwrap_or_else(|| {
            shapes
                .keys()
                .any(|k| k.starts_with("target_timestep_embedder."))
        });

    let mut out = Config::new();
    out.insert("dim".into(), json!(dim));
    out.insert("num_heads".into(), json!(num_heads));
    out.insert("head_dim".into(), json!(head_dim));
    out.insert("mlp_ratio".into(), json!(mlp_ratio));
    out.insert(
        "in_channels".into(),
        json!(cfg_u64(&comp.config, &["in_channels"]).unwrap_or(in_channels)),
    );
    out.insert(
        "cond_in_channels".into(),
        json!(cfg_u64(&comp.config, &["cond_in_channels"]).unwrap_or(cond_in_channels)),
    );
    out.insert(
        "out_channels".into(),
        json!(cfg_u64(&comp.config, &["out_channels"]).unwrap_or(out_channels)),
    );
    out.insert(
        "joint_attention_dim".into(),
        json!(cfg_u64(&comp.config, &["joint_attention_dim"]).unwrap_or(joint_attention_dim)),
    );
    out.insert(
        "timestep_channels".into(),
        json!(cfg_u64(&comp.config, &["timestep_channels", "timestep_embed_dim"]).unwrap_or(timestep_channels)),
    );
    out.insert("num_mode_blocks".into(), json!(num_mode_blocks));
    out.insert("num_single_blocks".into(), json!(num_single_blocks));
    out.insert("eps".into(), json!(eps));
    out.insert("rope_theta".into(), json!(rope_theta));
    out.insert("axes_dims_rope".into(), axes_dims_rope);
    out.insert("flow_map".into(), json!(flow_map));
    out
}

fn synth_qwen_image_2_config(comp: &Component) -> Config {
    let shapes = shape_map(comp);
    let patch_size = cfg_u64(&comp.config, &["patch_size"]).unwrap_or(2);
    let p2 = patch_size.saturating_mul(patch_size).max(1);
    let img_shape = shapes.get("img_in.weight").filter(|s| s.len() == 2);
    let in_channels = cfg_u64(&comp.config, &["in_channels"])
        .or_else(|| img_shape.map(|s| s[1] / p2))
        .unwrap_or(16);
    let out_channels = cfg_u64(&comp.config, &["out_channels"])
        .or_else(|| {
            shapes
                .get("proj_out.weight")
                .filter(|s| s.len() == 2)
                .map(|s| s[0] / p2)
        })
        .unwrap_or(in_channels);
    let head_dim = cfg_u64(&comp.config, &["attention_head_dim"])
        .or_else(|| {
            shapes
                .get("transformer_blocks.0.attn.norm_q.weight")
                .filter(|s| s.len() == 1)
                .map(|s| s[0])
        })
        .unwrap_or(128);
    let num_heads = cfg_u64(&comp.config, &["num_attention_heads"])
        .or_else(|| img_shape.map(|s| if head_dim > 0 { s[0] / head_dim } else { 32 }))
        .unwrap_or(32);
    let num_layers = cfg_u64(&comp.config, &["num_layers"])
        .or_else(|| count_indexed(&shapes, "transformer_blocks."))
        .unwrap_or(60);
    let context_in_dim = cfg_u64(&comp.config, &["context_in_dim"])
        .or_else(|| {
            shapes
                .get("txt_in.in_layer.weight")
                .filter(|s| s.len() == 2)
                .map(|s| s[1])
        })
        .unwrap_or(4096);
    let timestep_embed_dim = cfg_u64(&comp.config, &["timestep_embed_dim"])
        .or_else(|| {
            shapes
                .get("time_text_embed.timestep_embedder.linear_1.weight")
                .filter(|s| s.len() == 2)
                .map(|s| s[1])
        })
        .unwrap_or(256);
    let mlp_ratio = cfg_u64(&comp.config, &["mlp_ratio"])
        .or_else(|| {
            shapes
                .get("transformer_blocks.0.img_mlp.out.weight")
                .filter(|s| s.len() == 2 && s[0] > 0 && s[1] % s[0] == 0)
                .map(|s| s[1] / s[0])
        })
        .unwrap_or(3);
    let axes_dims_rope = comp
        .config
        .get("axes_dims_rope")
        .cloned()
        .unwrap_or_else(|| {
            if head_dim == 128 {
                json!([16, 56, 56])
            } else {
                let f = ((head_dim / 8) & !1).max(2);
                let rem = head_dim.saturating_sub(f);
                let h = (rem / 2) & !1;
                json!([f, h, rem.saturating_sub(h)])
            }
        });
    let eps = cfg_f64(&comp.config, &["eps"]).unwrap_or(1e-6);
    let causal_condition = comp
        .config
        .get("causal_condition")
        .and_then(Json::as_bool)
        .unwrap_or(true);

    let mut out = Config::new();
    out.insert("patch_size".into(), json!(patch_size));
    out.insert("in_channels".into(), json!(in_channels));
    out.insert("out_channels".into(), json!(out_channels));
    out.insert("num_layers".into(), json!(num_layers));
    out.insert("num_attention_heads".into(), json!(num_heads));
    out.insert("attention_head_dim".into(), json!(head_dim));
    out.insert("context_in_dim".into(), json!(context_in_dim));
    out.insert("timestep_embed_dim".into(), json!(timestep_embed_dim));
    out.insert("mlp_ratio".into(), json!(mlp_ratio));
    out.insert("axes_dims_rope".into(), axes_dims_rope);
    out.insert("eps".into(), json!(eps));
    out.insert("causal_condition".into(), json!(causal_condition));
    out
}

fn synth_minimax_h3_dit_config(comp: &Component, is_image_only: bool) -> Config {
    let shapes = shape_map(comp);
    let mut patch_size = [1u64, 2, 2];
    if let Some(arr) = comp.config.get("patch_size").and_then(Json::as_array) {
        if arr.len() == 3 {
            if let (Some(a), Some(b), Some(c)) = (arr[0].as_u64(), arr[1].as_u64(), arr[2].as_u64())
            {
                patch_size = [a, b, c];
            }
        }
    }
    let patch_prod = (patch_size[0] * patch_size[1] * patch_size[2]).max(1);
    let hidden_size = cfg_u64(&comp.config, &["hidden_size"])
        .or_else(|| shapes.get("proj_in.weight").filter(|s| s.len() == 2).map(|s| s[0]))
        .or_else(|| {
            shapes
                .get("transformer_blocks.0.attn.to_q.weight")
                .filter(|s| s.len() == 2)
                .map(|s| s[1])
        })
        .unwrap_or(5376);
    let head_dim = cfg_u64(&comp.config, &["attention_head_dim"])
        .or_else(|| {
            shapes
                .get("transformer_blocks.0.attn.norm_q.weight")
                .filter(|s| s.len() == 1)
                .map(|s| s[0])
        })
        .unwrap_or(128);
    let num_heads = cfg_u64(&comp.config, &["num_attention_heads"])
        .or_else(|| {
            shapes
                .get("transformer_blocks.0.attn.to_q.weight")
                .filter(|s| s.len() == 2 && head_dim > 0)
                .map(|s| s[0] / head_dim)
        })
        .unwrap_or(56);
    let num_layers = cfg_u64(&comp.config, &["num_layers"])
        .or_else(|| count_indexed(&shapes, "transformer_blocks."))
        .unwrap_or(50);
    let num_refiner_layers = cfg_u64(&comp.config, &["num_refiner_layers"])
        .or_else(|| count_indexed(&shapes, "token_refiner.refiner_blocks."))
        .unwrap_or(2);
    let ffn_dim = cfg_u64(&comp.config, &["ffn_dim"])
        .or_else(|| {
            shapes
                .get("transformer_blocks.0.ff.net.2.weight")
                .filter(|s| s.len() == 2)
                .map(|s| s[1])
        })
        .unwrap_or(14_336);
    let in_channels = cfg_u64(&comp.config, &["in_channels"])
        .or_else(|| {
            shapes
                .get("proj_in.weight")
                .filter(|s| s.len() == 2)
                .map(|s| s[1] / patch_prod)
        })
        .unwrap_or(24);
    let audio_in_channels = if is_image_only {
        0
    } else {
        cfg_u64(&comp.config, &["audio_in_channels"])
            .or_else(|| {
                shapes
                    .get("audio_proj_in.weight")
                    .filter(|s| s.len() == 2)
                    .map(|s| s[1])
            })
            .unwrap_or(32)
    };
    let text_dim = cfg_u64(&comp.config, &["text_dim"])
        .or_else(|| {
            shapes
                .get("context_embedder.weight")
                .filter(|s| s.len() == 2)
                .map(|s| s[1])
        })
        .unwrap_or(5120);
    let freq_dim = cfg_u64(&comp.config, &["freq_dim"])
        .or_else(|| {
            shapes
                .get("time_embedder.linear_1.weight")
                .filter(|s| s.len() == 2)
                .map(|s| s[1])
        })
        .unwrap_or(256);
    let time_embed_hidden_dim = cfg_u64(&comp.config, &["time_embed_hidden_dim"])
        .or_else(|| {
            shapes
                .get("time_embedder.linear_1.weight")
                .filter(|s| s.len() == 2)
                .map(|s| s[0])
        })
        .unwrap_or(5376);
    let time_embed_dim = cfg_u64(&comp.config, &["time_embed_dim"])
        .or_else(|| {
            shapes
                .get("time_embedder.linear_2.weight")
                .filter(|s| s.len() == 2)
                .map(|s| s[0])
        })
        .or_else(|| {
            shapes
                .get("transformer_blocks.0.adaln_proj.linear.weight")
                .filter(|s| s.len() == 2)
                .map(|s| s[1])
        })
        .unwrap_or(2688);
    let has_table = shapes.contains_key("transformer_blocks.0.adaln_proj.table")
        || shapes.contains_key("norm_out.table");
    let has_linear = shapes.contains_key("transformer_blocks.0.adaln_proj.linear.weight");
    let modulation = if has_table && !has_linear {
        "adaln-pruned"
    } else {
        "full"
    };

    // Preserve extra AdaLN layout metadata (`cozy_h3`, `table_keys`, `adaln_tables`,
    // `final_normalization`) if present in the source component config.
    let mut out = comp.config.clone();
    out.insert("patch_size".into(), json!(patch_size));
    out.insert("hidden_size".into(), json!(hidden_size));
    out.insert("num_attention_heads".into(), json!(num_heads));
    out.insert("attention_head_dim".into(), json!(head_dim));
    out.insert("num_layers".into(), json!(num_layers));
    out.insert("num_refiner_layers".into(), json!(num_refiner_layers));
    out.insert("ffn_dim".into(), json!(ffn_dim));
    out.insert("in_channels".into(), json!(in_channels));
    out.insert("audio_in_channels".into(), json!(audio_in_channels));
    out.insert("text_dim".into(), json!(text_dim));
    out.insert("freq_dim".into(), json!(freq_dim));
    out.insert("time_embed_hidden_dim".into(), json!(time_embed_hidden_dim));
    out.insert("time_embed_dim".into(), json!(time_embed_dim));
    out.insert(
        "rope_freq_dim".into(),
        json!(cfg_u64(&comp.config, &["rope_freq_dim"]).unwrap_or(16)),
    );
    out.insert(
        "rope_theta".into(),
        json!(cfg_f64(&comp.config, &["rope_theta"]).unwrap_or(10_000.0)),
    );
    out.insert(
        "norm_eps".into(),
        json!(cfg_f64(&comp.config, &["norm_eps"]).unwrap_or(1e-5)),
    );
    out.insert(
        "qk_norm_eps".into(),
        json!(cfg_f64(&comp.config, &["qk_norm_eps"]).unwrap_or(1e-5)),
    );
    out.insert(
        "final_norm_eps".into(),
        json!(cfg_f64(&comp.config, &["final_norm_eps"]).unwrap_or(1e-5)),
    );
    out.insert("modulation".into(), json!(modulation));
    if is_image_only {
        out.insert(
            "num_pdd_heads".into(),
            json!(
                cfg_u64(&comp.config, &["num_pdd_heads"])
                    .or_else(|| count_indexed(&shapes, "pdd_proj_out."))
                    .unwrap_or(6)
            ),
        );
    }
    out
}

fn synth_p_h3_text_connector_config(comp: &Component) -> Config {
    let mut out = comp.config.clone();
    out.entry("text_layers")
        .or_insert_with(|| json!([12, 18, 24, 30, 35]));
    out.entry("text_hidden_size")
        .or_insert_with(|| json!(2560));
    out.entry("out_channels")
        .or_insert_with(|| json!(5120));
    out
}

fn synth_h3_video_vae_config(comp: &Component) -> Config {
    let shapes = shape_map(comp);
    let head_dim =
        cfg_u64(&comp.config, &["decoder_attention_head_dim", "attention_head_dim"]).unwrap_or(64);
    let proj_in = shapes.get("decoder.proj_in.weight").filter(|s| s.len() == 2);
    let latent_channels = cfg_u64(&comp.config, &["latent_channels"])
        .or_else(|| proj_in.map(|s| s[1]))
        .unwrap_or(24);
    let num_heads = cfg_u64(
        &comp.config,
        &["decoder_num_attention_heads", "num_attention_heads"],
    )
    .or_else(|| proj_in.map(|s| if head_dim > 0 { s[0] / head_dim } else { 32 }))
    .unwrap_or(32);
    let out_channels = cfg_u64(&comp.config, &["out_channels"]).unwrap_or(3);
    let patch_size_s =
        cfg_u64(&comp.config, &["spatial_compression_ratio", "patch_size_s"]).unwrap_or(16);
    let patch_size_t = cfg_u64(&comp.config, &["patch_size_t"]).unwrap_or_else(|| {
        let per_frame = out_channels * patch_size_s * patch_size_s;
        shapes
            .get("decoder.proj_out.weight")
            .filter(|s| s.len() == 2 && per_frame > 0 && s[0] % per_frame == 0)
            .map_or(4, |s| s[0] / per_frame)
    });
    let num_layers = cfg_u64(&comp.config, &["decoder_num_layers", "num_layers"])
        .or_else(|| count_indexed(&shapes, "decoder.transformer_blocks."))
        .unwrap_or(if patch_size_t == 1 { 24 } else { 36 });
    let is_image_2d = patch_size_t == 1
        && shapes
            .get("post_quant_conv.weight")
            .or_else(|| shapes.get("decoder.post_quant_conv.weight"))
            .map_or(num_layers <= 24, |s| s.len() == 4);
    let ffn_mult = cfg_u64(&comp.config, &["decoder_ffn_mult", "ffn_mult"])
        .or_else(|| {
            shapes
                .get("decoder.transformer_blocks.0.ff.net.2.weight")
                .filter(|s| s.len() == 2 && s[0] > 0 && s[1] % s[0] == 0)
                .map(|s| s[1] / s[0])
        })
        .unwrap_or(4);
    let num_register_tokens = cfg_u64(
        &comp.config,
        &["decoder_num_register_tokens", "num_register_tokens"],
    )
    .or_else(|| {
        shapes.get("decoder.register_tokens").and_then(|s| match s.len() {
            3 => Some(s[1]),
            2 => Some(s[0]),
            _ => None,
        })
    })
    .unwrap_or(4);

    let mut out = comp.config.clone();
    out.insert("latent_channels".into(), json!(latent_channels));
    out.insert("out_channels".into(), json!(out_channels));
    out.insert("num_layers".into(), json!(num_layers));
    out.insert("num_attention_heads".into(), json!(num_heads));
    out.insert("attention_head_dim".into(), json!(head_dim));
    out.insert("ffn_mult".into(), json!(ffn_mult));
    out.insert("num_register_tokens".into(), json!(num_register_tokens));
    out.insert("patch_size_s".into(), json!(patch_size_s));
    out.insert("patch_size_t".into(), json!(patch_size_t));
    out.insert(
        "rope_theta".into(),
        json!(cfg_f64(&comp.config, &["decoder_rope_theta", "rope_theta"]).unwrap_or(100.0)),
    );
    out.insert(
        "rope_dim_ratio".into(),
        json!(
            cfg_f64(&comp.config, &["decoder_rope_dim_ratio", "rope_dim_ratio"])
                .unwrap_or(if is_image_2d { 0.5 } else { 0.75 })
        ),
    );
    out.insert(
        "norm_eps".into(),
        json!(cfg_f64(&comp.config, &["decoder_norm_eps", "norm_eps"]).unwrap_or(1e-5)),
    );
    out
}

fn synth_h3_audio_vae_config(comp: &Component) -> Config {
    let mut out = comp.config.clone();
    out.entry("sampling_rate").or_insert_with(|| json!(32000));
    out.entry("encoder_dim").or_insert_with(|| json!(64));
    out.entry("encoder_rates")
        .or_insert_with(|| json!([2, 4, 4, 5, 5]));
    out.entry("latent_dim").or_insert_with(|| json!(2048));
    out.entry("latent_channels").or_insert_with(|| json!(32));
    out.entry("num_attention_heads")
        .or_insert_with(|| json!(8));
    out.entry("mlp_ratio").or_insert_with(|| json!(2));
    out.entry("decoder_dim").or_insert_with(|| json!(1024));
    out.entry("decoder_rates")
        .or_insert_with(|| json!([5, 5, 2, 2, 2, 2, 2]));
    out.entry("decoder_kernel_sizes")
        .or_insert_with(|| json!([9, 9, 4, 4, 4, 4, 4]));
    out.entry("resblock_kernel_sizes")
        .or_insert_with(|| json!([3, 7, 11]));
    out.entry("resblock_dilation_sizes")
        .or_insert_with(|| json!([[1, 3, 5], [1, 3, 5], [1, 3, 5]]));
    out.entry("activation_upsample_ratio")
        .or_insert_with(|| json!(2));
    out.entry("activation_kernel_size")
        .or_insert_with(|| json!(12));
    out
}

fn synth_birefnet_config(comp: &Component) -> Config {
    let shapes = shape_map(comp);
    let mut embed_dim = 192u64;
    let mut in_channels = 3u64;
    let mut patch_size = 4u64;
    if let Some(pe) = shapes.get("bb.patch_embed.proj.weight") {
        if pe.len() == 4 {
            embed_dim = pe[0];
            in_channels = pe[1];
            patch_size = pe[2];
        }
    }
    let mlp_ratio = shapes
        .get("bb.layers.0.blocks.0.mlp.fc1.weight")
        .filter(|s| s.len() == 2 && embed_dim > 0)
        .map_or(4.0, |s| s[0] as f64 / embed_dim as f64);

    let mut depths = [2u64, 2, 18, 2];
    let mut num_heads = [6u64, 12, 24, 48];
    let mut window_size = 12u64;
    for stage in 0..4usize {
        if let Some(d) = count_indexed(&shapes, &format!("bb.layers.{stage}.blocks.")) {
            depths[stage] = d;
        }
        if let Some(rpb) =
            shapes.get(&format!("bb.layers.{stage}.blocks.0.attn.relative_position_bias_table"))
        {
            if rpb.len() == 2 {
                num_heads[stage] = rpb[1];
                if stage == 0 {
                    let side = (rpb[0] as f64).sqrt().round() as u64;
                    if side * side == rpb[0] && side >= 1 && (side + 1) % 2 == 0 {
                        window_size = (side + 1) / 2;
                    }
                }
            }
        }
    }
    let dec_inter_channels = shapes
        .get("decoder.decoder_block4.conv_in.weight")
        .filter(|s| s.len() == 4)
        .map_or(64, |s| s[0]);
    let aspp_mid_channels = shapes
        .get("decoder.decoder_block4.dec_att.aspp1.atrous_conv.regular_conv.weight")
        .filter(|s| s.len() == 4)
        .map_or(256, |s| s[0]);
    let ipt_inter_channels = shapes
        .get("decoder.ipt_blk1.conv1.weight")
        .filter(|s| s.len() == 4)
        .map_or(64, |s| s[0]);
    let gdt_channels = shapes
        .get("decoder.gdt_convs_4.0.weight")
        .filter(|s| s.len() == 4)
        .map_or(16, |s| s[0]);
    let input_size = if embed_dim < 64 { 32u64 } else { 1024u64 };
    let use_batch_norm = shapes.keys().any(|k| k.ends_with(".running_mean"));

    let mut out = Config::new();
    out.insert("in_channels".into(), json!(in_channels));
    out.insert("patch_size".into(), json!(patch_size));
    out.insert("embed_dim".into(), json!(embed_dim));
    out.insert("depths".into(), json!(depths));
    out.insert("num_heads".into(), json!(num_heads));
    out.insert("window_size".into(), json!(window_size));
    out.insert("mlp_ratio".into(), json!(mlp_ratio));
    out.insert("qkv_bias".into(), json!(true));
    out.insert("patch_norm".into(), json!(true));
    out.insert("cxt_num".into(), json!(3));
    out.insert("mul_scl_ipt".into(), json!("cat"));
    out.insert("dec_channels_inter".into(), json!("fixed"));
    out.insert("dec_inter_channels".into(), json!(dec_inter_channels));
    out.insert("lat_blk".into(), json!("basic_lat_blk"));
    out.insert("dec_att".into(), json!("aspp_deformable"));
    out.insert("aspp_mid_channels".into(), json!(aspp_mid_channels));
    out.insert("aspp_parallel_block_sizes".into(), json!([1, 3, 7]));
    out.insert("squeeze_block".into(), json!({ "basic_dec_blk": 1 }));
    out.insert("dec_ipt".into(), json!(shapes.contains_key("decoder.ipt_blk1.conv1.weight")));
    out.insert("dec_ipt_split".into(), json!(true));
    out.insert("ipt_inter_channels".into(), json!(ipt_inter_channels));
    let out_ref = shapes.contains_key("decoder.gdt_convs_4.0.weight");
    out.insert("ms_supervision".into(), json!(out_ref));
    out.insert("out_ref".into(), json!(out_ref));
    out.insert("gdt_channels".into(), json!(gdt_channels));
    out.insert("use_batch_norm".into(), json!(use_batch_norm));
    out.insert("input_size".into(), json!(input_size));
    out.insert("imagenet_mean".into(), json!([0.485, 0.456, 0.406]));
    out.insert("imagenet_std".into(), json!([0.229, 0.224, 0.225]));
    out
}

fn synth_h3_vae_encoder_config(comp: &Component) -> Config {
    let shapes = shape_map(comp);
    let mut out = comp.config.clone();
    if let Some(s) = shapes.get("encoder.conv_in.weight").filter(|s| s.len() >= 2) {
        out.entry("in_channels").or_insert_with(|| json!(s[1]));
    }
    out.entry("in_channels").or_insert_with(|| json!(3));
    out.entry("latent_channels").or_insert_with(|| json!(24));
    out.entry("block_out_channels")
        .or_insert_with(|| json!([128, 256, 256, 512, 512, 1024]));
    out.entry("layers_per_block").or_insert_with(|| json!(2));
    out.entry("spatial_downsample_factors")
        .or_insert_with(|| json!([2, 2, 2, 2, 1, 1]));
    out.entry("temporal_downsample_factors")
        .or_insert_with(|| json!([1, 2, 2, 1, 1, 1]));
    out.entry("norm_num_groups").or_insert_with(|| json!(32));
    out.entry("norm_eps").or_insert_with(|| json!(1e-6));
    out.entry("clip_length").or_insert_with(|| json!(4));
    out.entry("token_drop").or_insert_with(|| json!(3));
    out.entry("tile_size").or_insert_with(|| json!(256));
    out.entry("min_overlap").or_insert_with(|| json!(32));
    out.entry("tile_batch_size").or_insert_with(|| json!(4));
    out
}

fn synth_h3_latent_upscaler_config(comp: &Component) -> Config {
    let shapes = shape_map(comp);
    let mut in_channels = cfg_u64(&comp.config, &["in_channels"]).unwrap_or(24);
    let mut channels = cfg_u64(&comp.config, &["channels"]).unwrap_or(512);
    if let Some(s) = shapes.get("conv_in.weight").filter(|s| s.len() == 5) {
        channels = s[0];
        in_channels = s[1];
    }
    let embed_dim = cfg_u64(&comp.config, &["embed_dim"])
        .or_else(|| shapes.get("embed.0.weight").filter(|s| s.len() == 2).map(|s| s[0]))
        .unwrap_or(64);
    let in_blocks = cfg_u64(&comp.config, &["in_blocks"])
        .or_else(|| count_indexed(&shapes, "in_blocks."))
        .unwrap_or(12);
    let out_blocks = cfg_u64(&comp.config, &["out_blocks"])
        .or_else(|| count_indexed(&shapes, "out_blocks."))
        .unwrap_or(12);
    let temporal_kernel = cfg_u64(&comp.config, &["temporal_kernel"])
        .or_else(|| {
            shapes
                .iter()
                .find(|(k, s)| k.ends_with(".dwconv.weight") && s.len() == 5)
                .map(|(_, s)| s[2])
        })
        .unwrap_or(5);
    let mut out = comp.config.clone();
    out.insert("in_channels".into(), json!(in_channels));
    out.insert("channels".into(), json!(channels));
    out.insert("in_blocks".into(), json!(in_blocks));
    out.insert("out_blocks".into(), json!(out_blocks));
    out.insert("embed_dim".into(), json!(embed_dim));
    out.insert(
        "norm_num_groups".into(),
        json!(cfg_u64(&comp.config, &["norm_num_groups"]).unwrap_or(32)),
    );
    out.insert(
        "norm_eps".into(),
        json!(cfg_f64(&comp.config, &["norm_eps"]).unwrap_or(1e-5)),
    );
    out.insert(
        "temporal_every".into(),
        json!(cfg_u64(&comp.config, &["temporal_every"]).unwrap_or(2)),
    );
    out.insert("temporal_kernel".into(), json!(temporal_kernel));
    out
}

fn synth_relayvsr_wan_config(comp: &Component, effective_cfg: &Config) -> Result<Config> {
    let shapes = shape_map(comp);
    let patch_w = shapes
        .get("patch_embedding.weight")
        .filter(|s| s.len() == 5)
        .ok_or_else(|| bad("RelayVSR Wan component missing 5D patch_embedding.weight"))?;
    let dim = patch_w[0];
    let in_channels = patch_w[1];
    let patch_size = vec![patch_w[2], patch_w[3], patch_w[4]];
    let head_dim = if dim.is_multiple_of(128) { 128 } else { 64 };
    let num_heads = dim / head_dim;
    let num_layers = count_indexed(&shapes, "blocks.")
        .ok_or_else(|| bad("RelayVSR Wan component missing blocks.<i/> tensors"))?;
    let ffn_dim = shapes
        .get("blocks.0.ffn.net.0.proj.weight")
        .filter(|s| s.len() == 2)
        .map_or(14336, |s| s[0]);
    let (text_tokens, text_dim) = shapes
        .get("prompt_embeds")
        .filter(|s| s.len() == 3)
        .map_or((512, 4096), |s| (s[1], s[2]));
    let freq_dim = shapes
        .get("condition_embedder.time_embedder.linear_1.weight")
        .filter(|s| s.len() == 2)
        .map_or(256, |s| s[1]);
    let lq_proj_hidden_dim1 = shapes
        .get("lq_proj.conv1.weight")
        .filter(|s| s.len() == 4)
        .map_or(768, |s| s[0]);
    let lq_proj_hidden_dim2 = shapes
        .get("lq_proj.conv2.weight")
        .filter(|s| s.len() == 4)
        .map_or(3072, |s| s[0]);
    let patch_prod = patch_w[2] * patch_w[3] * patch_w[4];
    let out_channels = shapes
        .get("proj_out.weight")
        .filter(|s| s.len() == 2 && patch_prod > 0)
        .map_or(in_channels, |s| s[0] / patch_prod);

    let mut cfg = effective_cfg.clone();
    cfg.insert("architecture".into(), json!("RelayVSR"));
    cfg.insert("dim".into(), json!(dim));
    cfg.insert("num_heads".into(), json!(num_heads));
    cfg.insert("head_dim".into(), json!(head_dim));
    cfg.insert("ffn_dim".into(), json!(ffn_dim));
    cfg.insert("num_layers".into(), json!(num_layers));
    cfg.insert("in_channels".into(), json!(in_channels));
    cfg.insert("out_channels".into(), json!(out_channels));
    cfg.insert("text_dim".into(), json!(text_dim));
    cfg.insert("text_tokens".into(), json!(text_tokens));
    cfg.insert("freq_dim".into(), json!(freq_dim));
    cfg.insert("patch_size".into(), json!(patch_size));
    cfg.insert("lq_proj_hidden_dim1".into(), json!(lq_proj_hidden_dim1));
    cfg.insert("lq_proj_hidden_dim2".into(), json!(lq_proj_hidden_dim2));
    Ok(cfg)
}

fn synth_relayvsr_flash_config(comp: &Component, effective_cfg: &Config) -> Result<Config> {
    let shapes = shape_map(comp);
    let cond_w = shapes
        .get("condition_encoder.projection.weight")
        .filter(|s| s.len() == 4)
        .ok_or_else(|| bad("RelayVSR Flash component missing 4D condition_encoder.projection.weight"))?;
    let dim = cond_w[0];
    let condition_channels = cond_w[1];
    let depth = count_indexed(&shapes, "backbone.blocks.")
        .ok_or_else(|| bad("RelayVSR Flash component missing backbone.blocks.<i/> tensors"))?;
    let head_dim = shapes
        .get("backbone.blocks.0.attention.key_norm.weight")
        .filter(|s| s.len() == 1 && s[0] > 0)
        .map_or(64, |s| s[0]);
    let heads = if head_dim > 0 { dim / head_dim } else { 8 };
    let kv_dim = shapes
        .get("backbone.blocks.0.attention.key.weight")
        .filter(|s| s.len() == 2)
        .map_or(head_dim * 2, |s| s[0]);
    let kv_heads = if head_dim > 0 { kv_dim / head_dim } else { 2 };
    let hidden = shapes
        .get("backbone.blocks.0.feed_forward.down.weight")
        .filter(|s| s.len() == 2)
        .map_or(1408, |s| s[1]);
    let enc0 = shapes.get("lr_encoder.layers.0.weight").filter(|s| s.len() == 4).map_or(64, |s| s[0]);
    let enc1 = shapes.get("lr_encoder.layers.2.weight").filter(|s| s.len() == 4).map_or(128, |s| s[0]);
    let enc2 = shapes.get("lr_encoder.layers.4.weight").filter(|s| s.len() == 4).map_or(128, |s| s[0]);
    let spatial_head_dim = shapes
        .get("spatial_head.0.weight")
        .filter(|s| s.len() == 2)
        .map_or(1024, |s| s[0]);
    let res_out = shapes
        .get("residual_projection.weight")
        .filter(|s| s.len() == 2)
        .map_or(768, |s| s[0]);
    let shuffle_factor = ((res_out / 3) as f64).sqrt().round() as u64;
    let upscale_factor = (shuffle_factor / 4).max(1);

    let mut cfg = effective_cfg.clone();
    cfg.insert("architecture".into(), json!("RelayVSR"));
    cfg.insert("depth".into(), json!(depth));
    cfg.insert("dim".into(), json!(dim));
    cfg.insert("heads".into(), json!(heads));
    cfg.insert("kv_heads".into(), json!(kv_heads));
    cfg.insert("head_dim".into(), json!(head_dim));
    cfg.insert("hidden".into(), json!(hidden));
    cfg.insert("condition_channels".into(), json!(condition_channels));
    cfg.insert("encoder_channels".into(), json!([enc0, enc1, enc2]));
    cfg.insert("spatial_head_dim".into(), json!(spatial_head_dim));
    cfg.insert("upscale_factor".into(), json!(upscale_factor));
    Ok(cfg)
}

fn synth_seedvr2_dit_config(comp: &Component, effective_cfg: &Config) -> Result<Config> {
    let shapes = shape_map(comp);
    let vid_in = shapes
        .get("vid_in.proj.weight")
        .filter(|s| s.len() == 2)
        .ok_or_else(|| bad("SeedVR2 DiT missing 2D vid_in.proj.weight"))?;
    let txt_in = shapes
        .get("txt_in.weight")
        .filter(|s| s.len() == 2)
        .ok_or_else(|| bad("SeedVR2 DiT missing 2D txt_in.weight"))?;
    let vid_out = shapes
        .get("vid_out.proj.weight")
        .filter(|s| s.len() == 2)
        .ok_or_else(|| bad("SeedVR2 DiT missing 2D vid_out.proj.weight"))?;
    let num_layers = count_indexed(&shapes, "blocks.")
        .ok_or_else(|| bad("SeedVR2 DiT missing blocks.<i/> tensors"))?;
    let vid_dim = vid_in[0];
    let head_dim = shapes
        .get("blocks.0.attn.norm_q.vid.weight")
        .filter(|s| s.len() == 1 && s[0] > 0)
        .map_or(128, |s| s[0]);
    let heads = if head_dim > 0 { vid_dim / head_dim } else { 24 };
    let mlp_h = shapes
        .get("blocks.0.mlp.vid.proj_in.weight")
        .filter(|s| s.len() == 2)
        .map_or(vid_dim * 4, |s| s[0]);
    let sinusoidal_dim = shapes
        .get("emb_in.proj_in.weight")
        .filter(|s| s.len() == 2)
        .map_or(256, |s| s[1]);
    let emb_dim = shapes
        .get("emb_in.proj_out.weight")
        .filter(|s| s.len() == 2)
        .map_or(6 * vid_dim, |s| s[0]);
    let rope_freq_count = shapes
        .get("blocks.0.attn.rope.rope.freqs")
        .filter(|s| s.len() == 1)
        .map_or((head_dim / 2) / 6, |s| s[0]);
    let mut cfg = effective_cfg.clone();
    cfg.insert("architecture".into(), json!("SeedVR2-7B"));
    cfg.insert("vid_in_channels".into(), json!(vid_in[1] / 4));
    cfg.insert("vid_out_channels".into(), json!(vid_out[0] / 4));
    cfg.insert("vid_dim".into(), json!(vid_dim));
    cfg.insert("txt_in_dim".into(), json!(txt_in[1]));
    cfg.insert("txt_dim".into(), json!(txt_in[0]));
    cfg.insert("sinusoidal_dim".into(), json!(sinusoidal_dim));
    cfg.insert("emb_dim".into(), json!(emb_dim));
    cfg.insert("heads".into(), json!(heads));
    cfg.insert("head_dim".into(), json!(head_dim));
    cfg.insert("expand_ratio".into(), json!(mlp_h / vid_dim.max(1)));
    cfg.insert("norm_eps".into(), json!(1e-5_f32));
    cfg.insert("patch_size".into(), json!([1, 2, 2]));
    cfg.insert("num_layers".into(), json!(num_layers));
    cfg.insert("window".into(), json!([4, 3, 3]));
    cfg.insert("text_tokens".into(), json!(58));
    cfg.insert("rope_freq_count".into(), json!(rope_freq_count));
    cfg.insert("rope_max_freq".into(), json!(256.0_f32));
    Ok(cfg)
}

fn synth_seedvr2_vae_config(comp: &Component, effective_cfg: &Config) -> Result<Config> {
    let shapes = shape_map(comp);
    let enc_in = shapes
        .get("encoder.conv_in.weight")
        .filter(|s| s.len() == 5)
        .ok_or_else(|| bad("SeedVR2 VAE missing 5D encoder.conv_in.weight"))?;
    let dec_in = shapes
        .get("decoder.conv_in.weight")
        .filter(|s| s.len() == 5)
        .ok_or_else(|| bad("SeedVR2 VAE missing 5D decoder.conv_in.weight"))?;
    let dec_out = shapes
        .get("decoder.conv_out.weight")
        .filter(|s| s.len() == 5)
        .ok_or_else(|| bad("SeedVR2 VAE missing 5D decoder.conv_out.weight"))?;
    let latent_channels = dec_in[1];
    let mut block_out_channels = Vec::with_capacity(4);
    for i in 0..4usize {
        let w = shapes
            .get(&format!("encoder.down_blocks.{i}.resnets.0.conv1.weight"))
            .filter(|s| s.len() == 5)
            .ok_or_else(|| bad(format!("SeedVR2 VAE missing down_blocks.{i}.resnets.0.conv1.weight")))?;
        block_out_channels.push(w[0]);
    }
    let layers_per_block = count_indexed(&shapes, "encoder.down_blocks.0.resnets.").unwrap_or(2);
    let mut cfg = effective_cfg.clone();
    cfg.insert("in_channels".into(), json!(enc_in[1]));
    cfg.insert("out_channels".into(), json!(dec_out[0]));
    cfg.insert("latent_channels".into(), json!(latent_channels));
    cfg.insert("block_out_channels".into(), json!(block_out_channels));
    cfg.insert("layers_per_block".into(), json!(layers_per_block));
    cfg.insert("norm_num_groups".into(), json!(32));
    cfg.insert("norm_eps".into(), json!(1e-6_f32));
    cfg.insert("temporal_scale_num".into(), json!(2));
    cfg.insert("spatial_downsample_factor".into(), json!(8));
    cfg.insert("temporal_downsample_factor".into(), json!(4));
    cfg.insert("slicing_sample_min_size".into(), json!(4));
    cfg.insert("slicing_latent_min_size".into(), json!(1));
    cfg.insert("scaling_factor".into(), json!(0.9152));
    Ok(cfg)
}

fn blk_index_and_sub(key: &str) -> Option<(usize, &str)> {
    let rest = key.strip_prefix("blk.")?;
    let (idx_s, sub) = rest.split_once('.')?;
    let idx = idx_s.parse::<usize>().ok()?;
    Some((idx, sub))
}

fn is_qwen4_ple_block_sub(sub: &str) -> bool {
    sub.starts_with("ple_key.")
        || sub.starts_with("ple_value.")
        || sub.starts_with("ple_norm_")
        || sub.starts_with("ple_conv1d.")
}

fn is_qwen4_indexer_block_sub(sub: &str) -> bool {
    sub.starts_with("indexer.")
}

fn validate_qwen4_weights_against_config(
    comp_name: &str,
    shapes: &BTreeMap<String, Vec<u64>>,
    out: &Config,
    num_hidden_layers: u64,
) -> Result<()> {
    let has_ple_table = shapes.keys().any(|k| {
        k == "per_layer_token_embd"
            || k.starts_with("per_layer_token_embd.")
            || k == "embed_tokens_per_layer"
            || k.starts_with("embed_tokens_per_layer.")
            || k.contains(".embed_tokens_per_layer.")
            || k.ends_with(".embed_tokens_per_layer")
    });
    let mut ple_weight_layers = BTreeSet::new();
    let mut non_blk_ple_keys = Vec::new();
    let mut indexer_weight_layers = BTreeSet::new();
    let mut non_blk_indexer_keys = Vec::new();
    for key in shapes.keys() {
        if let Some((idx, sub)) = blk_index_and_sub(key) {
            if is_qwen4_ple_block_sub(sub) {
                ple_weight_layers.insert(idx);
            }
            if is_qwen4_indexer_block_sub(sub) {
                indexer_weight_layers.insert(idx);
            }
            continue;
        }
        if key.contains(".ple_key.")
            || key.contains(".ple_value.")
            || key.contains(".ple_norm_")
            || key.contains(".ple_conv1d.")
            || key.contains(".ple.")
        {
            non_blk_ple_keys.push(key.as_str());
        } else if key.contains(".indexer.")
            || key.contains(".indexer_q_proj")
            || key.contains(".indexer_k_proj")
            || key.contains(".indexer_q_norm")
            || key.contains(".indexer_k_norm")
        {
            non_blk_indexer_keys.push(key.as_str());
        }
    }

    if has_ple_table || !ple_weight_layers.is_empty() || !non_blk_ple_keys.is_empty() {
        let Some(ple) = out.get("ple").and_then(Json::as_object) else {
            return Err(bad(format!(
                "{comp_name}: Qwen4 weights contain per-layer embedding tensors \
                 (table={has_ple_table}, blocks={ple_weight_layers:?}, extra={non_blk_ple_keys:?}), \
                 but config does not declare `ple` settings"
            )));
        };
        let layers = cfg_u64_vec(ple, &["layers"]).unwrap_or_default();
        let ngram_size = cfg_u64(ple, &["ngram_size"]).unwrap_or(0);
        let heads_per_ngram = cfg_u64(ple, &["heads_per_ngram"]).unwrap_or(0);
        let embd_dim = cfg_u64(ple, &["embd_dim"]).unwrap_or(0);
        let conv_kernel = cfg_u64(ple, &["conv_kernel"]).unwrap_or(0);
        let layer_multipliers = cfg_u64_vec(ple, &["layer_multipliers"]).unwrap_or_default();
        let head_offsets = cfg_u64_vec(ple, &["head_offsets"]).unwrap_or_default();
        let head_vocab_sizes = cfg_u64_vec(ple, &["head_vocab_sizes"]).unwrap_or_default();
        let nh = ngram_size.saturating_sub(1).saturating_mul(heads_per_ngram) as usize;
        if ngram_size < 2 || heads_per_ngram == 0 || embd_dim == 0 || conv_kernel == 0 {
            return Err(bad(format!(
                "{comp_name}: Qwen4 `ple` config has invalid geometry \
                 ngram_size={ngram_size}, heads_per_ngram={heads_per_ngram}, \
                 embd_dim={embd_dim}, conv_kernel={conv_kernel}"
            )));
        }
        if layer_multipliers.len() < ngram_size as usize
            || head_offsets.len() != nh
            || head_vocab_sizes.len() != nh
        {
            return Err(bad(format!(
                "{comp_name}: Qwen4 weights contain per-layer embedding tensors, \
                 but `ple` hash tables are incomplete \
                 (layer_multipliers={}, need >={ngram_size}; head_offsets={}, head_vocab_sizes={}, need {nh})",
                layer_multipliers.len(),
                head_offsets.len(),
                head_vocab_sizes.len()
            )));
        }
        if layers.is_empty() {
            return Err(bad(format!(
                "{comp_name}: Qwen4 weights contain per-layer embedding tensors, \
                 but config `ple.layers` is empty"
            )));
        }
        for &idx in &ple_weight_layers {
            if !layers.contains(&(idx as u64)) {
                return Err(bad(format!(
                    "{comp_name}: Qwen4 weights have per-layer embedding tensors on blk.{idx}, \
                     but config `ple.layers` ({layers:?}) does not declare layer {idx}"
                )));
            }
        }
    }

    if !indexer_weight_layers.is_empty() || !non_blk_indexer_keys.is_empty() {
        let Some(qsa) = out.get("qsa").and_then(Json::as_object) else {
            return Err(bad(format!(
                "{comp_name}: Qwen4 weights contain QSA sparse-attention indexer tensors \
                 (blocks={indexer_weight_layers:?}, extra={non_blk_indexer_keys:?}), \
                 but config does not declare `qsa` settings"
            )));
        };
        let indexer_heads = cfg_u64(qsa, &["indexer_heads"]).unwrap_or(0);
        let indexer_dim = cfg_u64(qsa, &["indexer_dim"]).unwrap_or(0);
        let kpool = cfg_u64(qsa, &["kpool"]).unwrap_or(0);
        if indexer_heads == 0 || indexer_dim == 0 || kpool == 0 {
            return Err(bad(format!(
                "{comp_name}: Qwen4 `qsa` config has invalid geometry \
                 indexer_heads={indexer_heads}, indexer_dim={indexer_dim}, kpool={kpool}"
            )));
        }

        let layer_is_recurrent: Vec<bool> = out
            .get("layer_is_recurrent")
            .and_then(Json::as_array)
            .filter(|a| !a.is_empty())
            .map(|arr| arr.iter().map(|v| v.as_bool() == Some(true)).collect())
            .or_else(|| {
                out.get("layer_types")
                    .and_then(Json::as_array)
                    .filter(|a| !a.is_empty())
                    .map(|arr| {
                        arr.iter()
                            .map(|v| {
                                matches!(
                                    v.as_str(),
                                    Some("linear_attention" | "gated_delta_net" | "recurrent")
                                )
                            })
                            .collect()
                    })
            })
            .unwrap_or_default();
        let full_attn_interval = cfg_u64(out, &["full_attention_interval"])
            .and_then(|v| usize::try_from(v).ok())
            .unwrap_or(4)
            .max(1);
        for &idx in &indexer_weight_layers {
            if (idx as u64) < num_hidden_layers {
                let is_recurrent = layer_is_recurrent
                    .get(idx)
                    .copied()
                    .unwrap_or_else(|| !(idx + 1).is_multiple_of(full_attn_interval));
                if is_recurrent {
                    return Err(bad(format!(
                        "{comp_name}: Qwen4 blk.{idx} has QSA indexer tensors, \
                         but config marks layer {idx} as recurrent"
                    )));
                }
            }
        }
    }

    Ok(())
}

fn synth_qwen_lm_config(arch: &str, comp: &Component, raw: &Config) -> Result<Config> {
    let shapes: BTreeMap<String, Vec<u64>> = comp
        .tensors
        .iter()
        .map(|t| (normalize_key_for_arch(arch, &t.key), t.shape.clone()))
        .collect();
    let gguf_arch = raw
        .get("general.architecture")
        .and_then(Json::as_str)
        .unwrap_or("");
    let text_cfg = raw
        .get("text_config")
        .and_then(Json::as_object)
        .unwrap_or(raw);

    let gguf_u64 = |suffix: &str| -> Option<u64> {
        if gguf_arch.is_empty() {
            return None;
        }
        let v = raw.get(&format!("{gguf_arch}.{suffix}"))?;
        if let Some(u) = json_u64(v) {
            return Some(u);
        }
        if let Some(arr) = v.as_array() {
            return arr.iter().find_map(|e| json_u64(e).filter(|&n| n > 0));
        }
        None
    };
    let gguf_f64 = |suffix: &str| -> Option<f64> {
        if gguf_arch.is_empty() {
            return None;
        }
        raw.get(&format!("{gguf_arch}.{suffix}")).and_then(Json::as_f64)
    };
    // Prefix search order for GGUF-namespaced keys when `general.architecture` was stripped
    // (e.g. `openuncensored/qwen4-35b-a3b-uncensored@0.3.0` carries `model_type: "qwen4exp"`
    // and `qwen4exp.ple.eos_token_id` without `general.architecture`).
    let qwen4_gguf_prefixes: Vec<&str> = {
        let mut p = Vec::new();
        if !gguf_arch.is_empty() {
            p.push(gguf_arch);
        } else {
            if let Some(mt) = raw
                .get("model_type")
                .or_else(|| text_cfg.get("model_type"))
                .and_then(Json::as_str)
            {
                if !mt.is_empty() {
                    p.push(mt);
                }
            }
            if arch == COZY_ARCH_QWEN4_LM && !p.contains(&"qwen4exp") {
                p.push("qwen4exp");
            }
        }
        p
    };
    let prefixed_raw = |suffix: &str| -> Option<&Json> {
        qwen4_gguf_prefixes
            .iter()
            .find_map(|pfx| raw.get(&format!("{pfx}.{suffix}")).filter(|v| !v.is_null()))
    };
    let prefixed_u64 = |suffix: &str| -> Option<u64> {
        let v = prefixed_raw(suffix)?;
        if let Some(u) = json_u64(v) {
            return Some(u);
        }
        if let Some(arr) = v.as_array() {
            return arr.iter().find_map(|e| json_u64(e).filter(|&n| n > 0));
        }
        None
    };
    let prefixed_u64_vec = |suffix: &str| -> Option<Vec<u64>> {
        let arr = prefixed_raw(suffix)?.as_array()?;
        let mut out = Vec::with_capacity(arr.len());
        for item in arr {
            out.push(json_u64(item)?);
        }
        Some(out)
    };
    let prefixed_bool_vec = |suffix: &str| -> Option<Vec<bool>> {
        let arr = prefixed_raw(suffix)?.as_array()?;
        let mut out = Vec::with_capacity(arr.len());
        for item in arr {
            if let Some(b) = item.as_bool() {
                out.push(b);
            } else if let Some(u) = json_u64(item) {
                out.push(u != 0);
            } else {
                return None;
            }
        }
        (!out.is_empty()).then_some(out)
    };
    let prefixed_has = |suffix: &str| -> bool { prefixed_raw(suffix).is_some() };
    let has_non_null = |key: &str| {
        text_cfg.get(key).is_some_and(|v| !v.is_null())
            || raw.get(key).is_some_and(|v| !v.is_null())
    };

    let emb = shapes.get("token_embd.weight").filter(|s| s.len() == 2);
    let vocab_size = cfg_u64(text_cfg, &["vocab_size"])
        .or_else(|| {
            raw.get("tokenizer.ggml.tokens")
                .and_then(Json::as_array)
                .map(|a| a.len() as u64)
        })
        .or_else(|| gguf_u64("vocab_size"))
        .or_else(|| emb.map(|s| s[0]))
        .unwrap_or(151_936);
    let hidden_size = cfg_u64(text_cfg, &["hidden_size"])
        .or_else(|| gguf_u64("embedding_length"))
        .or_else(|| emb.map(|s| s[1]))
        .or_else(|| {
            shapes
                .get("output_norm.weight")
                .filter(|s| s.len() == 1)
                .map(|s| s[0])
        })
        .unwrap_or(2048);
    // `block_count` counts the MTP head's layers too.
    let mtp_layers = gguf_u64("nextn_predict_layers");
    let hf_mtp_layers = cfg_u64(text_cfg, &["mtp_num_hidden_layers"])
        .or_else(|| cfg_u64(raw, &["mtp_num_hidden_layers"]));
    let num_hidden_layers = cfg_u64(text_cfg, &["num_hidden_layers", "trunk_layers"])
        .or_else(|| gguf_u64("block_count").map(|all| all.saturating_sub(mtp_layers.unwrap_or(0))))
        .or_else(|| count_indexed(&shapes, "blk."))
        .unwrap_or(1);
    let default_head_dim = if arch == COZY_ARCH_QWEN4_LM { 256 } else { 128 };
    let head_dim = cfg_u64(text_cfg, &["head_dim"])
        .or_else(|| gguf_u64("attention.key_length"))
        .or_else(|| {
            shapes
                .iter()
                .find(|(k, s)| {
                    blk_index_and_sub(k).is_some_and(|(_, sub)| sub == "attn_q_norm.weight")
                        && s.len() == 1
                })
                .map(|(_, s)| s[0])
        })
        .unwrap_or(default_head_dim);
    let num_attention_heads = cfg_u64(text_cfg, &["num_attention_heads", "heads"])
        .or_else(|| gguf_u64("attention.head_count"))
        .or_else(|| {
            shapes
                .get("blk.0.attn_q.weight")
                .filter(|s| s.len() == 2 && head_dim > 0)
                .map(|s| s[0] / head_dim)
        })
        .unwrap_or_else(|| (hidden_size / head_dim.max(1)).max(1));
    let num_key_value_heads = cfg_u64(text_cfg, &["num_key_value_heads", "kv_heads"])
        .or_else(|| gguf_u64("attention.head_count_kv"))
        .or_else(|| {
            shapes
                .get("blk.0.attn_k.weight")
                .filter(|s| s.len() == 2 && head_dim > 0)
                .map(|s| s[0] / head_dim)
        })
        .unwrap_or(num_attention_heads);
    let moe_intermediate_size = cfg_u64(text_cfg, &["moe_intermediate_size"])
        .or_else(|| gguf_u64("expert_feed_forward_length"));
    let intermediate_size = cfg_u64(text_cfg, &["intermediate_size"])
        .or_else(|| gguf_u64("feed_forward_length"))
        .or_else(|| {
            shapes
                .get("blk.0.ffn_gate.weight")
                .filter(|s| s.len() == 2)
                .map(|s| s[0])
        })
        .or(moe_intermediate_size)
        .unwrap_or(hidden_size * 4);
    let max_position_embeddings = cfg_u64(text_cfg, &["max_position_embeddings"])
        .or_else(|| gguf_u64("context_length"))
        .unwrap_or(32_768);
    let rms_norm_eps = cfg_f64(text_cfg, &["rms_norm_eps"])
        .or_else(|| gguf_f64("attention.layer_norm_rms_epsilon"))
        .unwrap_or(1e-6);
    let default_rope_theta = if arch == COZY_ARCH_QWEN4_LM {
        10_000_000.0
    } else {
        1_000_000.0
    };
    let rope_theta = cfg_f64(text_cfg, &["rope_theta"])
        .or_else(|| cfg_f64(text_cfg.get("rope_parameters")?.as_object()?, &["rope_theta"]))
        .or_else(|| cfg_f64(text_cfg.get("rope_scaling")?.as_object()?, &["rope_theta"]))
        .or_else(|| cfg_f64(raw, &["rope_theta"]))
        .or_else(|| gguf_f64("rope.freq_base"))
        .unwrap_or(default_rope_theta);
    let tie_word_embeddings = text_cfg
        .get("tie_word_embeddings")
        .or_else(|| raw.get("tie_word_embeddings"))
        .and_then(Json::as_bool)
        .unwrap_or_else(|| !shapes.contains_key("output.weight"));
    let num_experts = cfg_u64(text_cfg, &["num_experts"]).or_else(|| gguf_u64("expert_count"));

    let model_type = match arch {
        COZY_ARCH_QWEN4_LM => "qwen4",
        COZY_ARCH_QWEN3_5_LM => {
            if num_experts.is_some() {
                "qwen3_5_moe"
            } else {
                "qwen3_5"
            }
        }
        COZY_ARCH_QWEN3_VL_LM => "qwen3_vl",
        _ => "qwen3",
    };

    let mut out = Config::new();
    out.insert("cozy_canonical".into(), json!(true));
    // Explicitly record whether this checkpoint holds llama.cpp's converter values (`true`) vs
    // Hugging Face's (`false`), per `Component::gguf_values()` (`cr-526`). An explicit
    // `cozy_gguf_canonical` on `comp.config` (e.g. `--base` composition or v2 re-migration)
    // always wins, followed by `comp.gguf_values()` (`.gguf.json` record / GGUF KV in
    // `comp.config`), falling back to `raw` metadata (`!gguf_arch.is_empty()`) without ever
    // sniffing tensor names (`blk.*`) — so pre-#5609 v2 HF headers also stay `false`.
    let is_gguf_canonical = comp
        .config
        .get(GGUF_VALUES)
        .and_then(Json::as_bool)
        .unwrap_or_else(|| {
            comp.gguf_values()
                || raw
                    .get(GGUF_VALUES)
                    .and_then(Json::as_bool)
                    .unwrap_or(!gguf_arch.is_empty())
        });
    out.insert(GGUF_VALUES.into(), json!(is_gguf_canonical));
    out.insert("model_type".into(), json!(model_type));
    if let Some(arches) = raw.get("architectures") {
        out.insert("architectures".into(), arches.clone());
    }
    out.insert("vocab_size".into(), json!(vocab_size));
    out.insert("hidden_size".into(), json!(hidden_size));
    out.insert("num_hidden_layers".into(), json!(num_hidden_layers));
    out.insert("num_attention_heads".into(), json!(num_attention_heads));
    out.insert("num_key_value_heads".into(), json!(num_key_value_heads));
    out.insert("head_dim".into(), json!(head_dim));
    out.insert("intermediate_size".into(), json!(intermediate_size));
    out.insert("max_position_embeddings".into(), json!(max_position_embeddings));
    out.insert("rms_norm_eps".into(), json!(rms_norm_eps));
    out.insert("rope_theta".into(), json!(rope_theta));
    out.insert("tie_word_embeddings".into(), json!(tie_word_embeddings));

    // Hybrid GDN / MoE / Hyper-Connection / PLE / QSA / Vision fields when present.
    if let Some(v) = cfg_u64(text_cfg, &["full_attention_interval"])
        .or_else(|| gguf_u64("full_attention_interval"))
    {
        out.insert("full_attention_interval".into(), json!(v));
    }
    if let Some(v) = cfg_u64(text_cfg, &["linear_conv_kernel_dim", "conv_kernel"])
        .or_else(|| gguf_u64("ssm.conv_kernel"))
    {
        out.insert("linear_conv_kernel_dim".into(), json!(v));
    }
    if let Some(v) = cfg_u64(text_cfg, &["linear_num_key_heads", "delta_net_k_heads"])
        .or_else(|| gguf_u64("ssm.group_count"))
    {
        out.insert("linear_num_key_heads".into(), json!(v));
    }
    if let Some(v) = cfg_u64(text_cfg, &["linear_num_value_heads", "delta_net_v_heads"])
        .or_else(|| gguf_u64("ssm.time_step_rank"))
    {
        out.insert("linear_num_value_heads".into(), json!(v));
    }
    if let Some(v) = cfg_u64(
        text_cfg,
        &[
            "linear_key_head_dim",
            "linear_value_head_dim",
            "delta_net_head_dim",
        ],
    )
    .or_else(|| gguf_u64("ssm.state_size"))
    {
        out.insert("linear_key_head_dim".into(), json!(v));
    }
    if let Some(v) = cfg_f64(text_cfg, &["partial_rotary_factor"]) {
        out.insert("partial_rotary_factor".into(), json!(v));
    }
    if let Some(v) = cfg_u64(text_cfg, &["partial_rotary_dim"]) {
        out.insert("partial_rotary_dim".into(), json!(v));
    } else if !out.contains_key("partial_rotary_factor") {
        if let Some(rot_dim) = gguf_u64("rope.dimension_count") {
            if head_dim > 0 {
                out.insert(
                    "partial_rotary_factor".into(),
                    json!((rot_dim as f64) / (head_dim as f64)),
                );
                out.insert("partial_rotary_dim".into(), json!(rot_dim));
            }
        }
    }
    if let Some(v) = num_experts {
        out.insert("num_experts".into(), json!(v));
    }
    if let Some(v) =
        cfg_u64(text_cfg, &["num_experts_per_tok"]).or_else(|| gguf_u64("expert_used_count"))
    {
        out.insert("num_experts_per_tok".into(), json!(v));
    }
    if let Some(v) = moe_intermediate_size {
        out.insert("moe_intermediate_size".into(), json!(v));
    }
    if let Some(v) = cfg_u64(text_cfg, &["shared_expert_intermediate_size"])
        .or_else(|| gguf_u64("expert_shared_feed_forward_length"))
    {
        out.insert("shared_expert_intermediate_size".into(), json!(v));
    }
    if let Some(v) = cfg_u64(
        text_cfg,
        &["hc_count", "hyper_connection_count", "num_residual_streams"],
    )
    .or_else(|| gguf_u64("hyper_connection.count"))
    {
        out.insert("hc_count".into(), json!(v));
    }
    if let Some(v) = cfg_u64(
        text_cfg,
        &["hc_lowrank", "hyper_connection_lowrank", "hc_bottleneck_dim"],
    )
    .or_else(|| gguf_u64("hyper_connection.low_rank"))
    .or_else(|| gguf_u64("hyper_connection.lowrank"))
    {
        out.insert("hc_lowrank".into(), json!(v));
    }
    // Qwen4 recurrence & sparse attention (`attention.recurrent_layers` / `compress_ratios` ->
    // `layer_is_recurrent` + `qsa` lightning indexer).
    let has_explicit_layer_is_recurrent = text_cfg
        .get("layer_is_recurrent")
        .or_else(|| raw.get("layer_is_recurrent"))
        .and_then(Json::as_array)
        .is_some_and(|a| !a.is_empty());
    let compress_ratios = cfg_u64_vec(text_cfg, &["compress_ratios", "attention_compress_ratios"])
        .or_else(|| cfg_u64_vec(raw, &["compress_ratios", "attention_compress_ratios"]))
        .or_else(|| prefixed_u64_vec("attention.compress_ratios"));
    if !has_explicit_layer_is_recurrent {
        if let Some(rec_arr) = prefixed_bool_vec("attention.recurrent_layers") {
            let own = usize::try_from(num_hidden_layers).unwrap_or(rec_arr.len());
            let rec: Vec<Json> = rec_arr.into_iter().take(own).map(Json::Bool).collect();
            if !rec.is_empty() && rec.len() == own {
                out.insert("layer_is_recurrent".into(), Json::Array(rec));
            }
        }
    }
    let compress_kpool = compress_ratios.as_ref().and_then(|arr| {
        if !has_explicit_layer_is_recurrent && !out.contains_key("layer_is_recurrent") {
            let own = usize::try_from(num_hidden_layers).unwrap_or(arr.len());
            let rec: Vec<Json> = arr.iter().take(own).map(|&r| Json::Bool(r == 0)).collect();
            if !rec.is_empty() && rec.len() == own {
                out.insert("layer_is_recurrent".into(), Json::Array(rec));
            }
        }
        arr.iter().copied().find(|&r| r > 0)
    });

    let qsa_src = text_cfg
        .get("qsa")
        .or_else(|| raw.get("qsa"))
        .and_then(Json::as_object);
    let has_hf_flat_qsa = [
        "qsa_kpool",
        "indexer_pool_size",
        "indexer_head_dim",
        "qsa_indexer_dim",
        "indexer_num_heads",
        "qsa_indexer_heads",
        "sparse_attention_top_k",
        "qsa_top_k_tokens",
        "indexer_rotary_dim",
        "qsa_rotary_dim",
    ]
    .iter()
    .any(|k| has_non_null(k));
    let has_gguf_qsa = compress_kpool.is_some()
        || prefixed_has("attention.indexer.head_count")
        || prefixed_has("attention.indexer.key_length")
        || prefixed_has("attention.indexer.top_k")
        || prefixed_has("attention.indexer.rotary_dim")
        || prefixed_has("qsa.pool_size");

    if let Some(qsa_obj) = qsa_src {
        let mut qsa = Config::new();
        qsa.insert(
            "indexer_heads".into(),
            json!(cfg_u64(qsa_obj, &["indexer_heads"]).unwrap_or(4)),
        );
        qsa.insert(
            "indexer_dim".into(),
            json!(cfg_u64(qsa_obj, &["indexer_dim"]).unwrap_or(128)),
        );
        qsa.insert(
            "kpool".into(),
            json!(cfg_u64(qsa_obj, &["kpool"]).or(compress_kpool).unwrap_or(4)),
        );
        qsa.insert(
            "top_k_tokens".into(),
            json!(cfg_u64(qsa_obj, &["top_k_tokens"]).unwrap_or(2048)),
        );
        qsa.insert(
            "rotary_dim".into(),
            json!(cfg_u64(qsa_obj, &["rotary_dim"]).unwrap_or(64)),
        );
        out.insert("qsa".into(), Json::Object(qsa));
    } else if has_hf_flat_qsa || has_gguf_qsa {
        let flat_u64 = |keys: &[&str]| cfg_u64(text_cfg, keys).or_else(|| cfg_u64(raw, keys));
        let mut qsa = Config::new();
        qsa.insert(
            "indexer_heads".into(),
            json!(
                flat_u64(&["indexer_num_heads", "qsa_indexer_heads"])
                    .or_else(|| prefixed_u64("attention.indexer.head_count"))
                    .unwrap_or(4)
            ),
        );
        qsa.insert(
            "indexer_dim".into(),
            json!(
                flat_u64(&["indexer_head_dim", "qsa_indexer_dim"])
                    .or_else(|| prefixed_u64("attention.indexer.key_length"))
                    .unwrap_or(128)
            ),
        );
        qsa.insert(
            "kpool".into(),
            json!(
                flat_u64(&["qsa_kpool", "indexer_pool_size"])
                    .or(compress_kpool)
                    .or_else(|| prefixed_u64("qsa.pool_size"))
                    .unwrap_or(4)
            ),
        );
        qsa.insert(
            "top_k_tokens".into(),
            json!(
                flat_u64(&["sparse_attention_top_k", "qsa_top_k_tokens"])
                    .or_else(|| prefixed_u64("attention.indexer.top_k"))
                    .unwrap_or(2048)
            ),
        );
        qsa.insert(
            "rotary_dim".into(),
            json!(
                flat_u64(&["indexer_rotary_dim", "qsa_rotary_dim"])
                    .or_else(|| prefixed_u64("attention.indexer.rotary_dim"))
                    .or_else(|| prefixed_u64("rope.dimension_count"))
                    .unwrap_or(64)
            ),
        );
        out.insert("qsa".into(), Json::Object(qsa));
    }

    // Qwen4 Per-Layer Embedding (`ple` nested object, flat HF `ple_*`, or GGUF `<arch>.ple.*`).
    let ple_src = text_cfg
        .get("ple")
        .or_else(|| raw.get("ple"))
        .and_then(Json::as_object);
    let has_hf_flat_ple = [
        "ple_layer_ids",
        "ple_ngram_size",
        "ple_heads_per_ngram",
        "ple_embd_dim",
        "ple_conv_kernel",
        "ple_dilation",
        "ple_layer_multipliers",
        "ple_head_offsets",
        "ple_head_vocab_sizes",
    ]
    .iter()
    .any(|k| has_non_null(k));
    let has_gguf_ple = prefixed_has("ple.layers")
        || prefixed_has("ple.ngram_size")
        || prefixed_has("ple.layer_multipliers")
        || prefixed_has("ple.head_offsets")
        || prefixed_has("ple.head_vocab_sizes");

    if let Some(ple_obj) = ple_src {
        let raw_layers = cfg_u64_vec(ple_obj, &["layers"]);
        let layer_multipliers = cfg_u64_vec(ple_obj, &["layer_multipliers"]).unwrap_or_default();
        let head_offsets = cfg_u64_vec(ple_obj, &["head_offsets"]).unwrap_or_default();
        let head_vocab_sizes = cfg_u64_vec(ple_obj, &["head_vocab_sizes"]).unwrap_or_default();
        let has_real_ple = raw_layers.as_ref().is_some_and(|l| !l.is_empty())
            || !layer_multipliers.is_empty()
            || !head_offsets.is_empty()
            || !head_vocab_sizes.is_empty();
        if has_real_ple {
            let layers = raw_layers.unwrap_or_else(|| vec![1]);
            let mut ple = Config::new();
            ple.insert("layers".into(), json!(layers));
            ple.insert(
                "ngram_size".into(),
                json!(cfg_u64(ple_obj, &["ngram_size"]).unwrap_or(3)),
            );
            ple.insert(
                "heads_per_ngram".into(),
                json!(cfg_u64(ple_obj, &["heads_per_ngram"]).unwrap_or(8)),
            );
            ple.insert(
                "embd_dim".into(),
                json!(cfg_u64(ple_obj, &["embd_dim"]).unwrap_or(128)),
            );
            ple.insert(
                "conv_kernel".into(),
                json!(cfg_u64(ple_obj, &["conv_kernel"]).unwrap_or(4)),
            );
            if let Some(d) = cfg_u64(ple_obj, &["dilation"]) {
                ple.insert("dilation".into(), json!(d));
            }
            ple.insert(
                "eos_token_id".into(),
                json!(
                    cfg_u64_or_first(ple_obj, &["eos_token_id"])
                        .or_else(|| prefixed_u64("ple.eos_token_id"))
                        .or_else(|| cfg_u64_or_first(text_cfg, &["eos_token_id"]))
                        .or_else(|| cfg_u64_or_first(raw, &["eos_token_id"]))
                        .unwrap_or(248_044)
                ),
            );
            if let Some(img) = cfg_u64(ple_obj, &["image_token_id"]) {
                ple.insert("image_token_id".into(), json!(img));
            }
            ple.insert("layer_multipliers".into(), json!(layer_multipliers));
            ple.insert("head_offsets".into(), json!(head_offsets));
            ple.insert("head_vocab_sizes".into(), json!(head_vocab_sizes));
            out.insert("ple".into(), Json::Object(ple));
        }
    } else if has_hf_flat_ple || has_gguf_ple {
        let flat_u64 = |keys: &[&str]| cfg_u64(text_cfg, keys).or_else(|| cfg_u64(raw, keys));
        let flat_vec =
            |keys: &[&str]| cfg_u64_vec(text_cfg, keys).or_else(|| cfg_u64_vec(raw, keys));
        let raw_layers =
            flat_vec(&["ple_layer_ids"]).or_else(|| prefixed_u64_vec("ple.layers"));
        let layer_multipliers = flat_vec(&["ple_layer_multipliers"])
            .or_else(|| prefixed_u64_vec("ple.layer_multipliers"))
            .unwrap_or_default();
        let head_offsets = flat_vec(&["ple_head_offsets"])
            .or_else(|| prefixed_u64_vec("ple.head_offsets"))
            .unwrap_or_default();
        let head_vocab_sizes = flat_vec(&["ple_head_vocab_sizes"])
            .or_else(|| prefixed_u64_vec("ple.head_vocab_sizes"))
            .unwrap_or_default();
        let has_real_ple = raw_layers.as_ref().is_some_and(|l| !l.is_empty())
            || !layer_multipliers.is_empty()
            || !head_offsets.is_empty()
            || !head_vocab_sizes.is_empty();
        if has_real_ple {
            let layers = raw_layers.unwrap_or_else(|| vec![1]);
            let mut ple = Config::new();
            ple.insert("layers".into(), json!(layers));
            ple.insert(
                "ngram_size".into(),
                json!(
                    flat_u64(&["ple_ngram_size"])
                        .or_else(|| prefixed_u64("ple.ngram_size"))
                        .unwrap_or(3)
                ),
            );
            ple.insert(
                "heads_per_ngram".into(),
                json!(
                    flat_u64(&["ple_heads_per_ngram"])
                        .or_else(|| prefixed_u64("ple.heads_per_ngram"))
                        .unwrap_or(8)
                ),
            );
            ple.insert(
                "embd_dim".into(),
                json!(
                    flat_u64(&["ple_embd_dim"])
                        .or_else(|| prefixed_u64("embedding_length_per_layer_input"))
                        .or_else(|| prefixed_u64("ple.embd_dim"))
                        .unwrap_or(128)
                ),
            );
            ple.insert(
                "conv_kernel".into(),
                json!(
                    flat_u64(&["ple_conv_kernel"])
                        .or_else(|| prefixed_u64("ple.conv_kernel"))
                        .unwrap_or(4)
                ),
            );
            if let Some(d) = flat_u64(&["ple_dilation"]).or_else(|| prefixed_u64("ple.dilation")) {
                ple.insert("dilation".into(), json!(d));
            }
            ple.insert(
                "eos_token_id".into(),
                json!(
                    flat_u64(&["ple_eos_token_id"])
                        .or_else(|| prefixed_u64("ple.eos_token_id"))
                        .or_else(|| cfg_u64_or_first(text_cfg, &["eos_token_id"]))
                        .or_else(|| cfg_u64_or_first(raw, &["eos_token_id"]))
                        .or_else(|| {
                            (!has_hf_flat_ple)
                                .then(|| raw.get("tokenizer.ggml.eos_token_id").and_then(json_u64))
                                .flatten()
                        })
                        .unwrap_or(248_044)
                ),
            );
            let img = if has_hf_flat_ple {
                flat_u64(&["ple_image_token_id", "image_token_id"])
            } else {
                prefixed_u64("ple.image_token_id")
            };
            if let Some(img) = img {
                ple.insert("image_token_id".into(), json!(img));
            }
            ple.insert("layer_multipliers".into(), json!(layer_multipliers));
            ple.insert("head_offsets".into(), json!(head_offsets));
            ple.insert("head_vocab_sizes".into(), json!(head_vocab_sizes));
            out.insert("ple".into(), Json::Object(ple));
        }
    }

    // MTP draft head settings (`has_mtp_draft` / `mtp_num_hidden_layers` / `nextn_predict_layers`).
    let explicit_has_mtp = text_cfg
        .get("has_mtp_draft")
        .or_else(|| raw.get("has_mtp_draft"))
        .and_then(Json::as_bool);
    let declared_mtp_layers = hf_mtp_layers.or(mtp_layers);
    if let Some(v) = declared_mtp_layers {
        out.insert("mtp_num_hidden_layers".into(), json!(v));
    }
    let has_mtp_tensors = (shapes
        .contains_key(&format!("blk.{num_hidden_layers}.nextn.enorm.weight"))
        && shapes.contains_key(&format!("blk.{num_hidden_layers}.nextn.eh_proj.weight")))
        || (shapes.contains_key("mtp.enorm.weight") && shapes.contains_key("mtp.eh_proj.weight"));
    if let Some(flag) = explicit_has_mtp {
        out.insert("has_mtp_draft".into(), json!(flag));
    } else if let Some(n) = declared_mtp_layers {
        if n > 0 {
            out.insert("has_mtp_draft".into(), json!(true));
        }
    } else if has_mtp_tensors {
        out.insert("has_mtp_draft".into(), json!(true));
    }

    if has_explicit_layer_is_recurrent {
        if let Some(v) = text_cfg
            .get("layer_is_recurrent")
            .or_else(|| raw.get("layer_is_recurrent"))
        {
            out.insert("layer_is_recurrent".into(), v.clone());
        }
    }
    for passthrough in [
        "layer_types",
        "mrope_sections",
        "norm_topk_prob",
        "rope_parameters",
        "bos_token_id",
        "eos_token_id",
        "pad_token_id",
        "image_token_id",
        "video_token_id",
        "vision_start_token_id",
        "vision_end_token_id",
    ] {
        if !out.contains_key(passthrough) {
            if let Some(v) = text_cfg.get(passthrough).or_else(|| raw.get(passthrough)) {
                out.insert(passthrough.into(), v.clone());
            }
        }
    }
    if !out.contains_key("eos_token_id") {
        if let Some(eos) = raw.get("tokenizer.ggml.eos_token_id").and_then(json_u64) {
            out.insert("eos_token_id".into(), json!(eos));
        }
    }
    if let Some(vis) = raw.get("vision_config") {
        out.insert("vision_config".into(), vis.clone());
    }
    if let Some(rope_scaling) = text_cfg.get("rope_scaling") {
        out.insert("rope_scaling".into(), rope_scaling.clone());
    } else if !gguf_arch.is_empty() {
        if let Some(sections) = raw.get(&format!("{gguf_arch}.rope.dimension_sections")) {
            out.insert("rope_scaling".into(), json!({ "mrope_section": sections }));
        }
    }

    if arch == COZY_ARCH_QWEN4_LM {
        validate_qwen4_weights_against_config(&comp.name, &shapes, &out, num_hidden_layers)?;
    }
    Ok(out)
}

fn synth_qwen3_vl_vision_config(comp: &Component, effective_cfg: &Config) -> Config {
    let mut out = effective_cfg.clone();
    let shapes: BTreeMap<String, Vec<u64>> = comp
        .tensors
        .iter()
        .map(|t| (normalize_key_for_arch(COZY_ARCH_QWEN3_VL_VISION, &t.key), t.shape.clone()))
        .collect();
    if let Some(d) = count_indexed(&shapes, "v.blk.") {
        out.entry("depth").or_insert_with(|| json!(d));
    }
    if let Some(s) = shapes.get("v.post_ln.weight").filter(|s| s.len() == 1) {
        out.entry("hidden_size")
            .or_insert_with(|| json!(s[0]));
    }
    out
}

fn synth_lora_config(comp: &Component) -> Config {
    let mut out = comp.config.clone();
    let mut rank: Option<u64> = cfg_u64(&comp.config, &["r"]);
    let mut use_dora = comp
        .config
        .get("use_dora")
        .and_then(Json::as_bool)
        .unwrap_or(false);
    let mut targets: BTreeSet<String> = BTreeSet::new();
    for t in &comp.tensors {
        let norm = normalize_key_for_arch(COZY_ARCH_LORA, &t.key);
        if let Some(module) = norm.strip_suffix(".lora_A.weight") {
            if rank.is_none() && t.shape.len() >= 2 {
                rank = Some(t.shape[0]);
            }
            if let Some(leaf) = module.rsplit('.').next() {
                targets.insert(leaf.to_owned());
            }
        }
        if norm.ends_with(".lora_magnitude_vector") {
            use_dora = true;
        }
    }
    let r = rank.unwrap_or(16);
    let lora_alpha = cfg_f64(&comp.config, &["lora_alpha"]).unwrap_or(r as f64);
    out.insert("peft_type".into(), json!("LORA"));
    out.insert("r".into(), json!(r));
    out.insert("lora_alpha".into(), json!(lora_alpha));
    out.insert("use_dora".into(), json!(use_dora));
    if !out.contains_key("target_modules") {
        out.insert(
            "target_modules".into(),
            json!(targets.into_iter().collect::<Vec<_>>()),
        );
    }
    out
}

fn synth_autoencoder_kl_config(comp: &Component) -> Config {
    let shapes = shape_map(comp);
    let mut out = comp.config.clone();
    if let Some(s) = shapes.get("encoder.conv_in.weight").filter(|s| s.len() >= 2) {
        out.insert("in_channels".into(), json!(s[1]));
    }
    if let Some(s) = shapes.get("decoder.conv_out.weight").filter(|s| s.len() >= 2) {
        out.insert("out_channels".into(), json!(s[0]));
    }
    if let Some(s) = shapes.get("decoder.conv_in.weight").filter(|s| s.len() >= 2) {
        out.insert("latent_channels".into(), json!(s[1]));
    }
    let mut enc_down_ch: BTreeMap<usize, u64> = BTreeMap::new();
    let mut dec_up_ch: BTreeMap<usize, u64> = BTreeMap::new();
    for (key, shape) in &shapes {
        if shape.len() != 4 {
            continue;
        }
        if let Some(rest) = key.strip_prefix("encoder.down_blocks.") {
            if let Some((stage_s, tail)) = rest.split_once(".resnets.0.") {
                if tail == "conv1.weight" {
                    if let Ok(stage) = stage_s.parse::<usize>() {
                        enc_down_ch.insert(stage, shape[0]);
                    }
                }
            }
        } else if let Some(rest) = key.strip_prefix("decoder.up_blocks.") {
            if let Some((stage_s, tail)) = rest.split_once(".resnets.0.") {
                if tail == "conv1.weight" {
                    if let Ok(stage) = stage_s.parse::<usize>() {
                        dec_up_ch.insert(stage, shape[0]);
                    }
                }
            }
        }
    }
    let has_enc_blocks = !enc_down_ch.is_empty();
    if has_enc_blocks {
        let enc: Vec<u64> = enc_down_ch.into_values().collect();
        out.insert("block_out_channels".into(), json!(enc));
    }
    if !dec_up_ch.is_empty() {
        let dec: Vec<u64> = dec_up_ch.into_values().rev().collect();
        if !has_enc_blocks || out.get("block_out_channels") != Some(&json!(dec)) {
            out.insert("decoder_block_out_channels".into(), json!(dec));
        } else {
            out.remove("decoder_block_out_channels");
        }
        if !has_enc_blocks && !out.contains_key("block_out_channels") {
            out.insert("block_out_channels".into(), json!(dec));
        }
    }
    let has_bn = shapes.contains_key("bn.running_mean") || shapes.contains_key("bn.running_var");
    out.insert("has_batch_norm".into(), json!(has_bn));
    let has_quant_conv = shapes.contains_key("quant_conv.weight");
    out.insert("has_quant_conv".into(), json!(has_quant_conv));
    let has_post_quant_conv = shapes.contains_key("post_quant_conv.weight");
    out.insert("has_post_quant_conv".into(), json!(has_post_quant_conv));
    out
}

// ============================================================================
// Canonical Key Normalization, Training Stripping & Group Assignment
// ============================================================================

fn strip_wrapper_prefixes(raw: &str) -> String {
    let mut s = raw;
    loop {
        if let Some(rest) = s.strip_prefix("base_model.model.") {
            s = rest;
        } else if let Some(rest) = s.strip_prefix("diffusion_model.") {
            s = rest;
        } else if let Some(rest) = s.strip_prefix("fl2va_turbo.") {
            s = rest;
        } else if let Some(rest) = s.strip_prefix("fl2va_regenerate.") {
            s = rest;
        } else if let Some(rest) = s.strip_prefix("model.") {
            s = rest;
        } else {
            break;
        }
    }
    s.replace(".base_layer.", ".")
}

/// Normalize a tensor key into its single canonical `cozytensors/2` key for `arch`.
pub fn normalize_key_for_arch(arch: &str, raw: &str) -> String {
    match arch {
        COZY_ARCH_QWEN3_LM
        | COZY_ARCH_QWEN3_VL_LM
        | COZY_ARCH_QWEN3_VL_VISION
        | COZY_ARCH_QWEN3_5_LM
        | COZY_ARCH_QWEN4_LM => canonicalize_llm_key(raw),
        COZY_ARCH_LORA => {
            let mut key = strip_wrapper_prefixes(raw);
            if let Some(stem) = key
                .strip_suffix(".lora_down.weight")
                .or_else(|| key.strip_suffix(".lora_down"))
            {
                key = format!("{stem}.lora_A.weight");
            } else if let Some(stem) = key
                .strip_suffix(".lora_up.weight")
                .or_else(|| key.strip_suffix(".lora_up"))
            {
                key = format!("{stem}.lora_B.weight");
            } else if let Some(stem) = key.strip_suffix(".lora_A") {
                key = format!("{stem}.lora_A.weight");
            } else if let Some(stem) = key.strip_suffix(".lora_B") {
                key = format!("{stem}.lora_B.weight");
            } else if let Some(stem) = key.strip_suffix(".dora_scale") {
                key = format!("{stem}.lora_magnitude_vector");
            }
            key
        }
        _ => strip_wrapper_prefixes(raw),
    }
}

/// Map HF or GGUF LLM/VLM keys into ONE canonical Cozy/GGUF namespace (`token_embd`, `blk.{i}.*`,
/// `output_norm`, `output`, `v.*`, `mm.*`, `mtp.*`), retiring runtime `hf_llm_to_gguf_key`.
pub fn canonicalize_llm_key(raw: &str) -> String {
    if raw == "v.patch_embd.weight.1" {
        return "v.patch_embd.1.weight".to_owned();
    }
    if raw == "v.patch_embd.weight.0" {
        return "v.patch_embd.0.weight".to_owned();
    }
    let (stem, suffix) = split_weight_suffix(raw);
    let mut core = stem;
    loop {
        if let Some(r) = core.strip_prefix("text_encoder.") {
            core = r;
        } else if let Some(r) = core.strip_prefix("language_model.") {
            core = r;
        } else if let Some(r) = core.strip_prefix("model.") {
            core = r;
        } else {
            break;
        }
    }

    if let Some(vis) = core.strip_prefix("visual.") {
        let mapped = match vis {
            "patch_embed.proj" => Some("v.patch_embd".to_owned()),
            "pos_embed" => Some("v.position_embd".to_owned()),
            "merger.norm" | "merger.ln_q" => Some("v.post_ln".to_owned()),
            "merger.linear_fc1" | "merger.mlp.0" => Some("mm.fc1".to_owned()),
            "merger.linear_fc2" | "merger.mlp.2" => Some("mm.fc2".to_owned()),
            _ => {
                if let Some(after_blk) = vis.strip_prefix("blocks.") {
                    after_blk.split_once('.').and_then(|(idx, sub)| {
                        if idx.is_empty() || !idx.bytes().all(|b| b.is_ascii_digit()) {
                            return None;
                        }
                        let m = match sub {
                            "norm1" => "ln1",
                            "norm2" => "ln2",
                            "attn.qkv" => "attn_qkv",
                            "attn.proj" => "attn_out",
                            "mlp.linear_fc1" | "mlp.fc1" => "ffn_up",
                            "mlp.linear_fc2" | "mlp.fc2" => "ffn_down",
                            _ => return None,
                        };
                        Some(format!("v.blk.{idx}.{m}"))
                    })
                } else if let Some(after_ds) = vis.strip_prefix("deepstack_merger_list.") {
                    after_ds.split_once('.').and_then(|(idx, sub)| {
                        if idx.is_empty() || !idx.bytes().all(|b| b.is_ascii_digit()) {
                            return None;
                        }
                        let m = match sub {
                            "norm" => "norm",
                            "linear_fc1" | "mlp.0" => "fc1",
                            "linear_fc2" | "mlp.2" => "fc2",
                            _ => return None,
                        };
                        Some(format!("v.deepstack.{idx}.{m}"))
                    })
                } else {
                    None
                }
            }
        };
        if let Some(m) = mapped {
            return format!("{m}{suffix}");
        }
    }

    if let Some(mtp) = core.strip_prefix("mtp.") {
        let mapped = match mtp {
            "pre_fc_norm_embedding" => Some("mtp.enorm"),
            "pre_fc_norm_hidden" => Some("mtp.hnorm"),
            "fc" => Some("mtp.eh_proj"),
            "norm" => Some("mtp.shared_head_norm"),
            "layers.0.input_layernorm" => Some("mtp.attn_norm"),
            "layers.0.self_attn.q_proj" => Some("mtp.attn_q"),
            "layers.0.self_attn.k_proj" => Some("mtp.attn_k"),
            "layers.0.self_attn.v_proj" => Some("mtp.attn_v"),
            "layers.0.self_attn.qkv_proj" => Some("mtp.attn_qkv"),
            "layers.0.self_attn.q_norm" => Some("mtp.attn_q_norm"),
            "layers.0.self_attn.k_norm" => Some("mtp.attn_k_norm"),
            "layers.0.self_attn.o_proj" => Some("mtp.attn_output"),
            "layers.0.post_attention_layernorm" => Some("mtp.ffn_norm"),
            "layers.0.mlp.gate_proj" => Some("mtp.ffn_gate"),
            "layers.0.mlp.up_proj" => Some("mtp.ffn_up"),
            "layers.0.mlp.down_proj" => Some("mtp.ffn_down"),
            _ => None,
        };
        if let Some(m) = mapped {
            return format!("{m}{suffix}");
        }
    }

    match core {
        "embed_tokens" => return format!("token_embd{suffix}"),
        "embed_tokens_per_layer" | "engram_embd" | "ple_embed" => {
            return format!("per_layer_token_embd{suffix}");
        }
        "per_layer_token_embd_scale" => return "per_layer_token_embd.scale".to_owned(),
        "norm" => return format!("output_norm{suffix}"),
        "output_hc.norm" => return format!("output_hc_norm{suffix}"),
        "output_hc.down" => return format!("output_hc_down{suffix}"),
        "output_hc.up" => return format!("output_hc_up{suffix}"),
        "lm_head" => return format!("output{suffix}"),
        _ => {}
    }

    if let Some(after_layers) = core.strip_prefix("layers.") {
        if let Some((layer_idx, sub)) = after_layers.split_once('.') {
            if !layer_idx.is_empty() && layer_idx.bytes().all(|b| b.is_ascii_digit()) {
                let mapped_sub = match sub {
                    "input_layernorm" => Some("attn_norm"),
                    "self_attn.q_proj" => Some("attn_q"),
                    "self_attn.k_proj" => Some("attn_k"),
                    "self_attn.v_proj" => Some("attn_v"),
                    "self_attn.qkv_proj" => Some("attn_qkv"),
                    "self_attn.q_norm" => Some("attn_q_norm"),
                    "self_attn.k_norm" => Some("attn_k_norm"),
                    "self_attn.o_proj" => Some("attn_output"),
                    "post_attention_layernorm" => Some("ffn_norm"),
                    "mlp.gate_proj" => Some("ffn_gate"),
                    "mlp.up_proj" => Some("ffn_up"),
                    "mlp.down_proj" => Some("ffn_down"),
                    "mlp.gate_up_proj" => Some("ffn_gate_up"),
                    "mlp.gate" => Some("ffn_gate_inp"),
                    "mlp.experts.gate_proj" => Some("ffn_gate_exps"),
                    "mlp.experts.up_proj" => Some("ffn_up_exps"),
                    "mlp.experts.down_proj" => Some("ffn_down_exps"),
                    "mlp.shared_expert.gate_proj" => Some("ffn_gate_shexp"),
                    "mlp.shared_expert.up_proj" => Some("ffn_up_shexp"),
                    "mlp.shared_expert.down_proj" => Some("ffn_down_shexp"),
                    "mlp.shared_expert_gate" => Some("ffn_gate_inp_shexp"),
                    "hc_attn.norm" => Some("hc_attn_norm"),
                    "hc_attn.down_inject" => Some("hc_attn_down_inject"),
                    "hc_attn.down" => Some("hc_attn_down"),
                    "hc_attn.inject" => Some("hc_attn_inject"),
                    "hc_attn.up" => Some("hc_attn_up"),
                    "hc_ffn.norm" => Some("hc_ffn_norm"),
                    "hc_ffn.down_inject" => Some("hc_ffn_down_inject"),
                    "hc_ffn.down" => Some("hc_ffn_down"),
                    "hc_ffn.inject" => Some("hc_ffn_inject"),
                    "hc_ffn.up" => Some("hc_ffn_up"),
                    "self_attn.indexer_q_proj" | "self_attn.indexer.q_proj" => {
                        Some("indexer.q_proj")
                    }
                    "self_attn.indexer_k_proj" | "self_attn.indexer.k_proj" => {
                        Some("indexer.k_proj")
                    }
                    "self_attn.indexer_q_norm" | "self_attn.indexer.q_norm" => {
                        Some("indexer.q_norm")
                    }
                    "self_attn.indexer_k_norm" | "self_attn.indexer.k_norm" => {
                        Some("indexer.k_norm")
                    }
                    "ple.key" => Some("ple_key"),
                    "ple.value" => Some("ple_value"),
                    "ple.norm_key" => Some("ple_norm_key"),
                    "ple.norm_query" => Some("ple_norm_query"),
                    "ple.norm_conv" => Some("ple_norm_conv"),
                    "ple.conv1d" => Some("ple_conv1d"),
                    "linear_attn.in_proj_qkv" => Some("attn_qkv"),
                    "linear_attn.in_proj_z" => Some("attn_gate"),
                    "linear_attn.in_proj_qkvz" => Some("attn_qkvz"),
                    "linear_attn.in_proj_b" => Some("ssm_beta"),
                    "linear_attn.in_proj_a" => Some("ssm_alpha"),
                    "linear_attn.in_proj_ba" => Some("ssm_ba"),
                    "linear_attn.conv1d" => Some("ssm_conv1d"),
                    "linear_attn.dt_bias" => Some("ssm_dt.bias"),
                    "linear_attn.A_log" => Some("ssm_a_log"),
                    "linear_attn.norm" => Some("ssm_norm"),
                    "linear_attn.out_proj" => Some("ssm_out"),
                    _ => None,
                };
                if let Some(m) = mapped_sub {
                    return format!("blk.{layer_idx}.{m}{suffix}");
                }
            }
        }
    }

    format!("{core}{suffix}")
}

fn split_weight_suffix(key: &str) -> (&str, &str) {
    for suffix in [
        ".weight.scale_2",
        ".weight.scale",
        ".weight",
        ".bias",
        ".scale_2",
        ".scale",
    ] {
        if let Some(stem) = key.strip_suffix(suffix) {
            return (stem, suffix);
        }
    }
    (key, "")
}

fn is_training_only_tensor(arch: &str, canonical_key: &str, has_decoder: bool) -> bool {
    if canonical_key.ends_with(".num_batches_tracked")
        || canonical_key.ends_with(".relative_position_index")
    {
        return true;
    }
    if arch == COZY_ARCH_BIREFNET
        && (canonical_key.starts_with("decoder.conv_ms_spvn_")
            || canonical_key.starts_with("decoder.gdt_convs_pred_"))
    {
        return true;
    }
    if has_decoder && canonical_key.starts_with("vocoder.") {
        return true;
    }
    false
}

fn is_depthwise_conv1d_key(key: &str) -> bool {
    key.ends_with(".ssm_conv1d.weight")
        || key.ends_with(".ple_conv1d.weight")
        || key.ends_with(".linear_attn.conv1d.weight")
}

fn flux3_mode_block_index(key: &str) -> Option<u32> {
    for prefix in [
        "mode_blocks.image.",
        "mode_blocks.image_cond.",
        "txt_mode_blocks.",
    ] {
        if let Some(rest) = key.strip_prefix(prefix) {
            if let Some((idx_s, _)) = rest.split_once('.') {
                if let Ok(idx) = idx_s.parse::<u32>() {
                    return Some(idx);
                }
            }
        }
    }
    None
}

fn assign_group_for_arch(arch: &str, canonical_key: &str, num_mode_blocks: u32) -> (u32, GroupKind) {
    if arch == COZY_ARCH_FLUX3_KLEIN_DIT {
        if let Some(idx) = flux3_mode_block_index(canonical_key) {
            return (idx + 1, GroupKind::StreamedBlock { index: idx });
        }
        if let Some(rest) = canonical_key.strip_prefix("single_transformer_blocks.") {
            if let Some((idx_s, _)) = rest.split_once('.') {
                if let Ok(idx) = idx_s.parse::<u32>() {
                    let combined = num_mode_blocks.saturating_add(idx);
                    if combined < GROUP_STAGE_ONLY_BASE - 1 {
                        return (combined + 1, GroupKind::StreamedBlock { index: combined });
                    }
                }
            }
        }
        if layout::isolation_group(canonical_key) == Some("adaln") {
            return (GROUP_STAGE_ADALN, GroupKind::StageOnly);
        }
        return (GROUP_PINNED_SHARED, GroupKind::PinnedShared);
    }

    // For Audio VAE keep encoder & decoder separated cleanly as StageOnly groups.
    if arch == COZY_ARCH_MINIMAX_H3_AUDIO_VAE {
        if canonical_key.starts_with("encoder.") {
            return (GROUP_STAGE_ENCODER, GroupKind::StageOnly);
        }
        if canonical_key.starts_with("decoder.") {
            return (GROUP_STAGE_DECODER, GroupKind::StageOnly);
        }
        return (GROUP_PINNED_SHARED, GroupKind::PinnedShared);
    }

    // Standard canonical group assignment (`default_group_for_key` covers AdaLN, lm_head, vision,
    // MTP, audio, refiner, numbered blocks, and pinned shared weights).
    let _ = (
        GROUP_STAGE_LM_HEAD,
        GROUP_STAGE_VISION,
        GROUP_STAGE_MTP,
        GROUP_STAGE_AUDIO,
        GROUP_STAGE_REFINER,
    );
    layout::default_group_for_key(canonical_key)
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

fn bad(detail: impl Into<String>) -> Error {
    format::Error::Invalid(detail.into()).into()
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
    use super::*;
    use crate::format::{Body, ClassRef, Component, Header, Location, Part, Tensor, ALIGN};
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
        assert!(err.to_string().contains("unrecognized component"), "got: {err}");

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
    fn migrate_v1_h3_dit_distinguishes_video_ph3_and_image_with_norm_out_table() {
        let make_tensor = |key: &str, shape: Vec<u64>| Tensor {
            key: key.into(),
            dtype: Dtype::BF16,
            shape,
            body: Body::Data(Location {
                chunk: 0,
                offset: 0,
                length: 0,
            }),
        };
        // AdaLN-pruned video MiniMax-H3 has BOTH `audio_proj_in.weight` and `norm_out.table`.
        let h3_video = Component {
            name: "transformer".into(),
            class: ClassRef::new("diffusers", "0.36.0.dev0", "MiniMaxH3Transformer3DModel"),
            config: Config::new(),
            tensors: vec![
                make_tensor("token_refiner.final_norm.weight", vec![128]),
                make_tensor("transformer_blocks.0.adaln_proj.table", vec![8, 6, 128]),
                make_tensor("norm_out.table", vec![8, 2, 128]),
                make_tensor("audio_proj_in.weight", vec![128, 32]),
            ],
            assets: BTreeMap::new(),
            config_file: None,
        };
        assert_eq!(
            detect_cozy_arch(&h3_video, std::slice::from_ref(&h3_video), &Metadata::new()).unwrap(),
            COZY_ARCH_MINIMAX_H3_DIT
        );

        // P-H3-Image has a sibling `text_connector` component alongside the H3 DiT.
        let text_conn = Component {
            name: "text_connector".into(),
            class: ClassRef::new("diffusers", "0.42.0.dev0", "PH3ImageTextConnector"),
            config: Config::new(),
            tensors: vec![
                make_tensor("input_mean", vec![128]),
                make_tensor("proj.weight", vec![128, 128]),
                make_tensor("sink_embedding", vec![1, 128]),
            ],
            assets: BTreeMap::new(),
            config_file: None,
        };
        assert_eq!(
            detect_cozy_arch(
                &h3_video,
                &[h3_video.clone(), text_conn.clone()],
                &Metadata::new()
            )
            .unwrap(),
            COZY_ARCH_P_H3_IMAGE_DIT
        );
        assert_eq!(
            detect_cozy_arch(&text_conn, &[text_conn.clone()], &Metadata::new()).unwrap(),
            COZY_ARCH_P_H3_TEXT_CONNECTOR
        );

        // MiniMax-H3-Image omits `audio_proj_in.weight` and carries `pdd_proj_out.*`.
        let h3_image = Component {
            name: "transformer".into(),
            class: ClassRef::new("diffusers", "0.42.0.dev0", "MiniMaxH3ImageTransformer2DModel"),
            config: Config::new(),
            tensors: vec![
                make_tensor("token_refiner.final_norm.weight", vec![128]),
                make_tensor("transformer_blocks.0.adaln_proj.table", vec![8, 6, 128]),
                make_tensor("norm_out.table", vec![8, 2, 128]),
                make_tensor("pdd_proj_out.0.weight", vec![128, 128]),
            ],
            assets: BTreeMap::new(),
            config_file: None,
        };
        assert_eq!(
            detect_cozy_arch(&h3_image, std::slice::from_ref(&h3_image), &Metadata::new()).unwrap(),
            COZY_ARCH_MINIMAX_H3_IMAGE_DIT
        );
    }

    #[test]
    fn migrate_v1_hf_qwen3_vl_and_bare_lora_and_h3_companions_classify_cleanly() {
        let make_tensor = |key: &str, shape: Vec<u64>| Tensor {
            key: key.into(),
            dtype: Dtype::BF16,
            shape,
            body: Body::Data(Location {
                chunk: 0,
                offset: 0,
                length: 0,
            }),
        };

        // 1. HF Qwen3-VL multimodal (`model.visual.*` + `model.language_model.layers.0.*`)
        //    MUST classify as `cozy.qwen3_vl.lm/1` (NOT `cozy.qwen3_vl.vision/1`).
        let qwen3_vl = Component {
            name: "text_encoder".into(),
            class: ClassRef::new("transformers", "4.57.0", "Qwen3VLForConditionalGeneration"),
            config: Config::from_iter([("model_type".into(), json!("qwen3_vl"))]),
            tensors: vec![
                make_tensor("model.visual.patch_embed.proj.weight", vec![128, 3, 2, 14, 14]),
                make_tensor("model.language_model.embed_tokens.weight", vec![1000, 128]),
                make_tensor("model.language_model.layers.0.self_attn.q_proj.weight", vec![128, 128]),
            ],
            assets: BTreeMap::new(),
            config_file: None,
        };
        assert_eq!(
            detect_cozy_arch(&qwen3_vl, &[], &Metadata::new()).unwrap(),
            COZY_ARCH_QWEN3_VL_LM
        );
        let qwen3_vl_cfg = synth_qwen_lm_config(COZY_ARCH_QWEN3_VL_LM, &qwen3_vl, &qwen3_vl.config).unwrap();
        assert_eq!(qwen3_vl_cfg.get("model_type"), Some(&json!("qwen3_vl")));

        // 2. Bare `.lora_down` / `.lora_up` (H3 Turbo / Open-H3-Regenerate-2K)
        let h3_turbo = Component {
            name: "fl2va_turbo".into(),
            class: ClassRef::default(),
            config: Config::new(),
            tensors: vec![
                make_tensor("token_refiner.refiner_blocks.0.attn.to_q.lora_down", vec![16, 128]),
                make_tensor("token_refiner.refiner_blocks.0.attn.to_q.lora_up", vec![128, 16]),
            ],
            assets: BTreeMap::new(),
            config_file: None,
        };
        assert_eq!(
            detect_cozy_arch(&h3_turbo, &[], &Metadata::new()).unwrap(),
            COZY_ARCH_LORA
        );
        assert_eq!(
            normalize_key_for_arch(COZY_ARCH_LORA, "token_refiner.refiner_blocks.0.attn.to_q.lora_down"),
            "token_refiner.refiner_blocks.0.attn.to_q.lora_A.weight"
        );

        // 3. Standalone H3 `vae_encoder` (`minimax-h3-image@0.1.1`)
        let h3_enc = Component {
            name: "vae_encoder".into(),
            class: ClassRef::default(),
            config: Config::new(),
            tensors: vec![
                make_tensor("encoder.conv_in.weight", vec![128, 3, 3, 3, 3]),
                make_tensor("encoder.down_blocks.0.resnets.0.norm1.weight", vec![128]),
            ],
            assets: BTreeMap::new(),
            config_file: None,
        };
        assert_eq!(
            detect_cozy_arch(&h3_enc, &[], &Metadata::new()).unwrap(),
            COZY_ARCH_MINIMAX_H3_VAE_ENCODER
        );

        // 4. H3 `LatentResizer3D` upscaler + asset-only `model` metadata container
        let upscaler = Component {
            name: "upscaler".into(),
            class: ClassRef::default(),
            config: Config::new(),
            tensors: vec![
                make_tensor("conv_in.weight", vec![512, 24, 3, 3, 3]),
                make_tensor("embed.0.weight", vec![64, 64]),
                make_tensor("in_blocks.1.dwconv.weight", vec![512, 1, 5, 1, 1]),
            ],
            assets: BTreeMap::new(),
            config_file: None,
        };
        let meta_comp = Component {
            name: "model".into(),
            class: ClassRef::default(),
            config: Config::from_iter([("architecture".into(), json!("LatentResizer3D"))]),
            tensors: vec![],
            assets: BTreeMap::new(),
            config_file: None,
        };
        assert_eq!(
            detect_cozy_arch(&upscaler, &[], &Metadata::new()).unwrap(),
            COZY_ARCH_MINIMAX_H3_LATENT_UPSCALER
        );
        assert_eq!(
            detect_cozy_arch(&meta_comp, &[], &Metadata::new()).unwrap(),
            COZY_ARCH_METADATA
        );

        // RelayVSR Wan & Flash components with non-default dimensions (ensuring no silent fallback).
        let relay_wan = Component {
            name: "wan".into(),
            class: ClassRef::default(),
            config: Config::new(),
            tensors: vec![
                make_tensor("patch_embedding.weight", vec![768, 32, 1, 2, 2]),
                make_tensor("lq_proj.conv1.weight", vec![192, 768, 1, 1]),
                make_tensor("lq_proj.conv2.weight", vec![768, 192, 3, 3]),
                make_tensor("lq_proj.out_proj.weight", vec![768, 768]),
                make_tensor("prompt_embeds", vec![1, 256, 2048]),
                make_tensor("condition_embedder.time_embedder.linear_1.weight", vec![768, 128]),
                make_tensor("blocks.0.scale_shift_table", vec![1, 6, 768]),
                make_tensor("blocks.0.ffn.net.0.proj.weight", vec![3072, 768]),
                make_tensor("blocks.1.ffn.net.0.proj.weight", vec![3072, 768]),
                make_tensor("proj_out.weight", vec![128, 768]),
            ],
            assets: BTreeMap::new(),
            config_file: None,
        };
        assert_eq!(
            detect_cozy_arch(&relay_wan, &[], &Metadata::new()).unwrap(),
            COZY_ARCH_RELAYVSR_WAN
        );
        let wan_cfg = synth_relayvsr_wan_config(&relay_wan, &Config::new()).unwrap();
        assert_eq!(wan_cfg.get("dim"), Some(&json!(768)));
        assert_eq!(wan_cfg.get("num_layers"), Some(&json!(2)));
        assert_eq!(wan_cfg.get("ffn_dim"), Some(&json!(3072)));
        assert_eq!(wan_cfg.get("out_channels"), Some(&json!(32)));

        let relay_flash = Component {
            name: "flash".into(),
            class: ClassRef::default(),
            config: Config::new(),
            tensors: vec![
                make_tensor("condition_encoder.projection.weight", vec![768, 32, 1, 1]),
                make_tensor("video_type_embedding", vec![1, 1, 768]),
                make_tensor("lr_encoder.layers.0.weight", vec![32, 3, 3, 3]),
                make_tensor("lr_encoder.layers.2.weight", vec![64, 32, 3, 3]),
                make_tensor("lr_encoder.layers.4.weight", vec![96, 64, 3, 3]),
                make_tensor("backbone.blocks.0.attention.key_norm.weight", vec![64]),
                make_tensor("backbone.blocks.0.attention.key.weight", vec![192, 768]),
                make_tensor("backbone.blocks.0.feed_forward.down.weight", vec![768, 2048]),
                make_tensor("backbone.blocks.1.attention.key_norm.weight", vec![64]),
                make_tensor("spatial_head.0.weight", vec![1536, 768]),
                // 3 * (4 * upscale=2)^2 = 3 * 64 = 192
                make_tensor("residual_projection.weight", vec![192, 1536]),
            ],
            assets: BTreeMap::new(),
            config_file: None,
        };
        assert_eq!(
            detect_cozy_arch(&relay_flash, &[], &Metadata::new()).unwrap(),
            COZY_ARCH_RELAYVSR_FLASH
        );
        let flash_cfg = synth_relayvsr_flash_config(&relay_flash, &Config::new()).unwrap();
        assert_eq!(flash_cfg.get("dim"), Some(&json!(768)));
        assert_eq!(flash_cfg.get("depth"), Some(&json!(2)));
        assert_eq!(flash_cfg.get("heads"), Some(&json!(12)));
        assert_eq!(flash_cfg.get("kv_heads"), Some(&json!(3)));
        assert_eq!(flash_cfg.get("hidden"), Some(&json!(2048)));
        assert_eq!(flash_cfg.get("spatial_head_dim"), Some(&json!(1536)));
        assert_eq!(flash_cfg.get("upscale_factor"), Some(&json!(2)));
        assert_eq!(flash_cfg.get("encoder_channels"), Some(&json!([32, 64, 96])));

        // SeedVR2 7B DiT, VAE & Conditioning components with non-default dimensions.
        let seedvr2_dit = Component {
            name: "dit".into(),
            class: ClassRef::default(),
            config: Config::new(),
            tensors: vec![
                make_tensor("vid_in.proj.weight", vec![128, 36]),
                make_tensor("txt_in.weight", vec![128, 64]),
                make_tensor("emb_in.proj_in.weight", vec![128, 32]),
                make_tensor("emb_in.proj_out.weight", vec![768, 128]),
                make_tensor("blocks.0.attn.proj_qkv.vid.weight", vec![384, 128]),
                make_tensor("blocks.0.ada.vid.attn_shift", vec![128]),
                make_tensor("blocks.0.attn.norm_q.vid.weight", vec![64]),
                make_tensor("blocks.0.attn.rope.rope.freqs", vec![5]),
                make_tensor("blocks.0.mlp.vid.proj_in.weight", vec![256, 128]),
                make_tensor("blocks.1.mlp.vid.proj_in.weight", vec![256, 128]),
                make_tensor("vid_out.proj.weight", vec![16, 128]),
            ],
            assets: BTreeMap::new(),
            config_file: None,
        };
        assert_eq!(
            detect_cozy_arch(&seedvr2_dit, &[], &Metadata::new()).unwrap(),
            COZY_ARCH_SEEDVR2_DIT
        );
        let dit_cfg = synth_seedvr2_dit_config(&seedvr2_dit, &Config::new()).unwrap();
        assert_eq!(dit_cfg.get("vid_in_channels"), Some(&json!(9)));
        assert_eq!(dit_cfg.get("vid_out_channels"), Some(&json!(4)));
        assert_eq!(dit_cfg.get("vid_dim"), Some(&json!(128)));
        assert_eq!(dit_cfg.get("txt_in_dim"), Some(&json!(64)));
        assert_eq!(dit_cfg.get("sinusoidal_dim"), Some(&json!(32)));
        assert_eq!(dit_cfg.get("emb_dim"), Some(&json!(768)));
        assert_eq!(dit_cfg.get("heads"), Some(&json!(2)));
        assert_eq!(dit_cfg.get("head_dim"), Some(&json!(64)));
        assert_eq!(dit_cfg.get("expand_ratio"), Some(&json!(2)));
        assert_eq!(dit_cfg.get("num_layers"), Some(&json!(2)));
        assert_eq!(dit_cfg.get("rope_freq_count"), Some(&json!(5)));
        assert_eq!(dit_cfg.get("patch_size"), Some(&json!([1, 2, 2])));
        assert_eq!(dit_cfg.get("window"), Some(&json!([4, 3, 3])));
        assert_eq!(dit_cfg.get("text_tokens"), Some(&json!(58)));

        let seedvr2_vae = Component {
            name: "vae".into(),
            class: ClassRef::default(),
            config: Config::new(),
            tensors: vec![
                make_tensor("encoder.conv_in.weight", vec![32, 3, 3, 3, 3]),
                make_tensor("encoder.down_blocks.0.resnets.0.conv1.weight", vec![32, 32, 3, 3, 3]),
                make_tensor("encoder.down_blocks.0.downsamplers.0.conv.weight", vec![32, 32, 1, 3, 3]),
                make_tensor("encoder.down_blocks.1.resnets.0.conv1.weight", vec![64, 32, 3, 3, 3]),
                make_tensor("encoder.down_blocks.2.resnets.0.conv1.weight", vec![128, 64, 3, 3, 3]),
                make_tensor("encoder.down_blocks.3.resnets.0.conv1.weight", vec![128, 128, 3, 3, 3]),
                make_tensor("encoder.down_blocks.0.resnets.1.conv1.weight", vec![32, 32, 3, 3, 3]),
                make_tensor("decoder.conv_in.weight", vec![128, 4, 3, 3, 3]),
                make_tensor("decoder.up_blocks.0.upsamplers.0.upscale_conv.weight", vec![512, 128, 1, 1, 1]),
                make_tensor("decoder.conv_out.weight", vec![3, 32, 3, 3, 3]),
            ],
            assets: BTreeMap::new(),
            config_file: None,
        };
        assert_eq!(
            detect_cozy_arch(&seedvr2_vae, &[], &Metadata::new()).unwrap(),
            COZY_ARCH_SEEDVR2_VAE
        );
        let vae_cfg = synth_seedvr2_vae_config(&seedvr2_vae, &Config::new()).unwrap();
        assert_eq!(vae_cfg.get("in_channels"), Some(&json!(3)));
        assert_eq!(vae_cfg.get("out_channels"), Some(&json!(3)));
        assert_eq!(vae_cfg.get("latent_channels"), Some(&json!(4)));
        assert_eq!(vae_cfg.get("block_out_channels"), Some(&json!([32, 64, 128, 128])));
        assert_eq!(vae_cfg.get("layers_per_block"), Some(&json!(2)));
        assert_eq!(vae_cfg.get("norm_num_groups"), Some(&json!(32)));
        assert_eq!(vae_cfg.get("spatial_downsample_factor"), Some(&json!(8)));
        assert_eq!(vae_cfg.get("temporal_downsample_factor"), Some(&json!(4)));

        let seedvr2_cond = Component {
            name: "conditioning".into(),
            class: ClassRef::default(),
            config: Config::new(),
            tensors: vec![
                make_tensor("positive", vec![58, 5120]),
                make_tensor("negative", vec![64, 5120]),
            ],
            assets: BTreeMap::new(),
            config_file: None,
        };
        assert_eq!(
            detect_cozy_arch(&seedvr2_cond, &[], &Metadata::new()).unwrap(),
            COZY_ARCH_SEEDVR2_CONDITIONING
        );
    }

    #[test]
    fn synth_qwen4_gguf_and_hf_qwen35_configs_preserve_canonical_fields_and_gguf_flag() {
        let make_tensor = |key: &str, shape: Vec<u64>| Tensor {
            key: key.into(),
            dtype: Dtype::BF16,
            shape,
            body: Body::Data(Location {
                chunk: 0,
                offset: 0,
                length: 0,
            }),
        };

        // 1. Qwen4 GGUF KV (`qwen4exp`) must emit `cozy_gguf_canonical: true` plus full
        //    Hyper-Connections (`hc_count`, `hc_lowrank`), `layer_is_recurrent`, `qsa`, and `ple`.
        let raw_qwen4: Config = serde_json::from_str(
            r#"{
                "general.architecture": "qwen4exp",
                "qwen4exp.block_count": 4,
                "qwen4exp.embedding_length": 2048,
                "qwen4exp.attention.head_count": 16,
                "qwen4exp.attention.head_count_kv": 2,
                "qwen4exp.attention.key_length": 256,
                "qwen4exp.rope.dimension_count": 64,
                "qwen4exp.rope.freq_base": 10000000.0,
                "qwen4exp.attention.layer_norm_rms_epsilon": 1e-6,
                "qwen4exp.expert_count": 256,
                "qwen4exp.expert_used_count": 8,
                "qwen4exp.expert_feed_forward_length": 512,
                "qwen4exp.expert_shared_feed_forward_length": 512,
                "qwen4exp.hyper_connection.count": 4,
                "qwen4exp.hyper_connection.low_rank": 64,
                "qwen4exp.attention.compress_ratios": [0, 0, 0, 16],
                "qwen4exp.attention.indexer.head_count": 32,
                "qwen4exp.attention.indexer.key_length": 128,
                "qwen4exp.attention.indexer.top_k": 2048,
                "qwen4exp.attention.indexer.rotary_dim": 64,
                "qwen4exp.ple.layers": [1, 3],
                "qwen4exp.ple.ngram_size": 3,
                "qwen4exp.ple.heads_per_ngram": 8,
                "qwen4exp.embedding_length_per_layer_input": 1280,
                "qwen4exp.ple.conv_kernel": 4,
                "qwen4exp.ple.image_token_id": 248056,
                "qwen4exp.ple.layer_multipliers": [101, 203],
                "qwen4exp.ple.head_offsets": [0, 1000],
                "qwen4exp.ple.head_vocab_sizes": [1000, 1000],
                "tokenizer.ggml.eos_token_id": 248044
            }"#,
        )
        .unwrap();
        let qwen4_comp = Component {
            name: "model".into(),
            class: ClassRef::default(),
            config: Config::new(),
            tensors: vec![
                make_tensor("token_embd.weight", vec![248320, 2048]),
                make_tensor("blk.0.attn_norm.weight", vec![2048]),
            ],
            assets: BTreeMap::new(),
            config_file: None,
        };
        let q4_cfg = synth_qwen_lm_config(COZY_ARCH_QWEN4_LM, &qwen4_comp, &raw_qwen4).unwrap();
        assert_eq!(q4_cfg.get("cozy_gguf_canonical"), Some(&json!(true)));
        assert_eq!(q4_cfg.get("hc_count"), Some(&json!(4)));
        assert_eq!(q4_cfg.get("hc_lowrank"), Some(&json!(64)));
        assert_eq!(
            q4_cfg.get("layer_is_recurrent"),
            Some(&json!([true, true, true, false]))
        );
        assert_eq!(
            q4_cfg.get("qsa"),
            Some(&json!({
                "indexer_heads": 32,
                "indexer_dim": 128,
                "kpool": 16,
                "top_k_tokens": 2048,
                "rotary_dim": 64
            }))
        );
        assert_eq!(
            q4_cfg.get("ple"),
            Some(&json!({
                "layers": [1, 3],
                "ngram_size": 3,
                "heads_per_ngram": 8,
                "embd_dim": 1280,
                "conv_kernel": 4,
                "eos_token_id": 248044,
                "image_token_id": 248056,
                "layer_multipliers": [101, 203],
                "head_offsets": [0, 1000],
                "head_vocab_sizes": [1000, 1000]
            }))
        );
        assert_eq!(q4_cfg.get("eos_token_id"), Some(&json!(248044)));

        // 1b. Qwen4 GGUF with an MTP head (`block_count = 5`, `nextn_predict_layers = 1`,
        //     5-entry `compress_ratios`) trims `layer_is_recurrent` to the 4 trunk layers (#5666).
        let mut raw_qwen4_mtp = raw_qwen4.clone();
        raw_qwen4_mtp.insert("qwen4exp.block_count".into(), json!(5));
        raw_qwen4_mtp.insert("qwen4exp.nextn_predict_layers".into(), json!(1));
        raw_qwen4_mtp.insert("qwen4exp.attention.compress_ratios".into(), json!([0, 0, 0, 16, 16]));
        let q4_mtp_cfg =
            synth_qwen_lm_config(COZY_ARCH_QWEN4_LM, &qwen4_comp, &raw_qwen4_mtp).unwrap();
        assert_eq!(q4_mtp_cfg.get("num_hidden_layers"), Some(&json!(4)));
        assert_eq!(q4_mtp_cfg.get("mtp_num_hidden_layers"), Some(&json!(1)));
        assert_eq!(q4_mtp_cfg.get("has_mtp_draft"), Some(&json!(true)));
        assert_eq!(
            q4_mtp_cfg.get("layer_is_recurrent"),
            Some(&json!([true, true, true, false]))
        );

        // 2. HF Qwen3.5 emits `cozy_gguf_canonical: false`, preserves `rope_parameters.rope_theta`
        //    (10_000_000.0 per cr-526), and re-synthesizing after tensor keys have been
        //    canonicalized to `blk.*` keeps `cozy_gguf_canonical: false` (idempotent).
        let raw_hf_qwen35: Config = serde_json::from_value(json!({
            "model_type": "qwen3_5",
            "vocab_size": 248320,
            "hidden_size": 4096,
            "num_hidden_layers": 2,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "intermediate_size": 12288,
            "rope_parameters": { "rope_theta": 10000000.0 }
        }))
        .unwrap();
        let hf_comp = Component {
            name: "model".into(),
            class: ClassRef::default(),
            config: raw_hf_qwen35.clone(),
            tensors: vec![
                make_tensor("model.embed_tokens.weight", vec![248320, 4096]),
                make_tensor("model.layers.0.input_layernorm.weight", vec![4096]),
            ],
            assets: BTreeMap::new(),
            config_file: None,
        };
        let q35_cfg =
            synth_qwen_lm_config(COZY_ARCH_QWEN3_5_LM, &hf_comp, &raw_hf_qwen35).unwrap();
        assert_eq!(q35_cfg.get("cozy_gguf_canonical"), Some(&json!(false)));
        assert_eq!(q35_cfg.get("rope_theta"), Some(&json!(10_000_000.0)));

        let canonicalized_hf_comp = Component {
            name: "model".into(),
            class: ClassRef::default(),
            config: q35_cfg.clone(),
            tensors: vec![
                make_tensor("token_embd.weight", vec![248320, 4096]),
                make_tensor("blk.0.attn_norm.weight", vec![4096]),
            ],
            assets: BTreeMap::new(),
            config_file: None,
        };
        let q35_cfg_resynth =
            synth_qwen_lm_config(COZY_ARCH_QWEN3_5_LM, &canonicalized_hf_comp, &q35_cfg).unwrap();
        assert_eq!(
            q35_cfg_resynth.get("cozy_gguf_canonical"),
            Some(&json!(false))
        );

        // 3. Pre-#5609 v2 HF checkpoint (`cozy_canonical: true`, `blk.*` keys, no
        //    `cozy_gguf_canonical`) must ALSO stay `cozy_gguf_canonical: false`, `--base`
        //    overrides on `comp.config` always win (cr-526), and flat HF Qwen4 keys
        //    (`ple_layer_ids`, `qsa_kpool`, etc.) canonicalize into nested `ple` / `qsa`.
        let mut pre5609_v2_cfg = q35_cfg.clone();
        pre5609_v2_cfg.remove("cozy_gguf_canonical");
        let pre5609_comp = Component {
            config: pre5609_v2_cfg.clone(),
            ..canonicalized_hf_comp.clone()
        };
        let pre5609_resynth =
            synth_qwen_lm_config(COZY_ARCH_QWEN3_5_LM, &pre5609_comp, &pre5609_v2_cfg).unwrap();
        assert_eq!(
            pre5609_resynth.get("cozy_gguf_canonical"),
            Some(&json!(false))
        );

        // `--base` composition overrides: HF tensors on GGUF base -> false; GGUF tensors on HF base -> true.
        let hf_on_gguf_base = Component {
            config: Config::from_iter([(GGUF_VALUES.into(), json!(false))]),
            ..qwen4_comp.clone()
        };
        assert_eq!(
            synth_qwen_lm_config(COZY_ARCH_QWEN4_LM, &hf_on_gguf_base, &raw_qwen4)
                .unwrap()
                .get(GGUF_VALUES),
            Some(&json!(false))
        );
        let gguf_on_hf_base = Component {
            config: Config::from_iter([(GGUF_VALUES.into(), json!(true))]),
            ..hf_comp.clone()
        };
        assert_eq!(
            synth_qwen_lm_config(COZY_ARCH_QWEN3_5_LM, &gguf_on_hf_base, &raw_hf_qwen35)
                .unwrap()
                .get(GGUF_VALUES),
            Some(&json!(true))
        );

        let flat_hf_qwen4: Config = serde_json::from_str(
            r#"{
                "model_type": "qwen4",
                "vocab_size": 248320,
                "hidden_size": 2048,
                "num_hidden_layers": 4,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "ple_layer_ids": [1, 3],
                "ple_layer_multipliers": [101, 203],
                "ple_head_offsets": [0, 1000],
                "ple_head_vocab_sizes": [1000, 1000],
                "qsa_kpool": 16,
                "indexer_num_heads": 32,
                "indexer_head_dim": 128,
                "sparse_attention_top_k": 2048,
                "indexer_rotary_dim": 64
            }"#,
        )
        .unwrap();
        let flat_q4_comp = Component {
            name: "model".into(),
            class: ClassRef::default(),
            config: flat_hf_qwen4.clone(),
            tensors: vec![make_tensor("model.embed_tokens.weight", vec![248320, 2048])],
            assets: BTreeMap::new(),
            config_file: None,
        };
        let flat_q4_out =
            synth_qwen_lm_config(COZY_ARCH_QWEN4_LM, &flat_q4_comp, &flat_hf_qwen4).unwrap();
        assert_eq!(flat_q4_out.get("cozy_gguf_canonical"), Some(&json!(false)));
        assert_eq!(flat_q4_out["ple"]["layers"], json!([1, 3]));
        assert_eq!(flat_q4_out["ple"]["layer_multipliers"], json!([101, 203]));
        assert_eq!(flat_q4_out["ple"]["head_offsets"], json!([0, 1000]));
        assert_eq!(flat_q4_out["ple"]["head_vocab_sizes"], json!([1000, 1000]));
        assert_eq!(
            flat_q4_out.get("qsa"),
            Some(&json!({
                "indexer_heads": 32,
                "indexer_dim": 128,
                "kpool": 16,
                "top_k_tokens": 2048,
                "rotary_dim": 64
            }))
        );
    }

    #[test]
    fn synth_minimax_h3_dit_and_video_vae_configs_emit_valid_canonical_defaults() {
        let make_tensor = |key: &str, shape: Vec<u64>| Tensor {
            key: key.into(),
            dtype: Dtype::BF16,
            shape,
            body: Body::Data(Location {
                chunk: 0,
                offset: 0,
                length: 0,
            }),
        };

        // MiniMax-H3 DiT defaults + AdaLN metadata preservation.
        let dit_src_cfg: Config = serde_json::from_value(json!({
            "cozy_h3": { "variant": "fl2va-turbo" },
            "table_keys": ["t_0", "t_1"],
            "adaln_tables": { "rows": 24 },
            "final_normalization": "rms"
        }))
        .unwrap();
        let dit_comp = Component {
            name: "transformer".into(),
            class: ClassRef::default(),
            config: dit_src_cfg,
            tensors: vec![
                make_tensor("transformer_blocks.0.adaln_proj.table", vec![24, 6, 5376]),
                make_tensor("norm_out.table", vec![24, 2, 5376]),
            ],
            assets: BTreeMap::new(),
            config_file: None,
        };
        let dit_cfg = synth_minimax_h3_dit_config(&dit_comp, false);
        assert_eq!(dit_cfg.get("hidden_size"), Some(&json!(5376)));
        assert_eq!(dit_cfg.get("num_attention_heads"), Some(&json!(56)));
        assert_eq!(dit_cfg.get("attention_head_dim"), Some(&json!(128)));
        assert_eq!(dit_cfg.get("ffn_dim"), Some(&json!(14336)));
        assert_eq!(dit_cfg.get("time_embed_hidden_dim"), Some(&json!(5376)));
        assert_eq!(dit_cfg.get("time_embed_dim"), Some(&json!(2688)));
        assert_eq!(dit_cfg.get("rope_freq_dim"), Some(&json!(16)));
        assert_eq!(dit_cfg.get("norm_eps"), Some(&json!(1e-5)));
        assert_eq!(dit_cfg.get("qk_norm_eps"), Some(&json!(1e-5)));
        assert_eq!(dit_cfg.get("final_norm_eps"), Some(&json!(1e-5)));
        assert_eq!(dit_cfg.get("modulation"), Some(&json!("adaln-pruned")));
        assert_eq!(
            dit_cfg.get("cozy_h3"),
            Some(&json!({ "variant": "fl2va-turbo" }))
        );
        assert_eq!(dit_cfg.get("table_keys"), Some(&json!(["t_0", "t_1"])));
        assert_eq!(dit_cfg.get("adaln_tables"), Some(&json!({ "rows": 24 })));
        assert_eq!(dit_cfg.get("final_normalization"), Some(&json!("rms")));

        // MiniMax-H3-Image (`is_image_only = true`): num_pdd_heads defaults to 6 (H3_IMAGE_STEPS),
        // and infers from `pdd_proj_out.*` when present.
        let h3_img_default = synth_minimax_h3_dit_config(&dit_comp, true);
        assert_eq!(h3_img_default.get("audio_in_channels"), Some(&json!(0)));
        assert_eq!(h3_img_default.get("num_pdd_heads"), Some(&json!(6)));
        let h3_img_6pdd = Component {
            name: "transformer".into(),
            class: ClassRef::default(),
            config: Config::new(),
            tensors: (0..6)
                .map(|i| make_tensor(&format!("pdd_proj_out.{i}.weight"), vec![96, 5376]))
                .collect(),
            assets: BTreeMap::new(),
            config_file: None,
        };
        let h3_img_inferred = synth_minimax_h3_dit_config(&h3_img_6pdd, true);
        assert_eq!(h3_img_inferred.get("num_pdd_heads"), Some(&json!(6)));

        // H3 Video VAE 3D (36L, head_dim=64, num_heads=32, rope_theta=100.0, rope_dim_ratio=0.75)
        let vae_3d = Component {
            name: "vae".into(),
            class: ClassRef::default(),
            config: Config::new(),
            tensors: vec![
                make_tensor("decoder.proj_in.weight", vec![2048, 24]),
                make_tensor("decoder.proj_out.weight", vec![3072, 2048]),
                make_tensor("post_quant_conv.weight", vec![24, 24, 1, 1, 1]),
            ],
            assets: BTreeMap::new(),
            config_file: None,
        };
        let vae_3d_cfg = synth_h3_video_vae_config(&vae_3d);
        assert_eq!(vae_3d_cfg.get("attention_head_dim"), Some(&json!(64)));
        assert_eq!(vae_3d_cfg.get("num_attention_heads"), Some(&json!(32)));
        assert_eq!(vae_3d_cfg.get("patch_size_t"), Some(&json!(4)));
        assert_eq!(vae_3d_cfg.get("num_layers"), Some(&json!(36)));
        assert_eq!(vae_3d_cfg.get("rope_theta"), Some(&json!(100.0)));
        assert_eq!(vae_3d_cfg.get("rope_dim_ratio"), Some(&json!(0.75)));
        assert_eq!(vae_3d_cfg.get("norm_eps"), Some(&json!(1e-5)));

        // H3 Image VAE 2D (24L, patch_size_t=1, 4D post_quant_conv, rope_dim_ratio=0.5)
        let vae_2d = Component {
            name: "vae".into(),
            class: ClassRef::default(),
            config: Config::new(),
            tensors: vec![
                make_tensor("decoder.proj_in.weight", vec![2048, 24]),
                make_tensor("decoder.proj_out.weight", vec![768, 2048]),
                make_tensor("post_quant_conv.weight", vec![24, 24, 1, 1]),
            ],
            assets: BTreeMap::new(),
            config_file: None,
        };
        let vae_2d_cfg = synth_h3_video_vae_config(&vae_2d);
        assert_eq!(vae_2d_cfg.get("attention_head_dim"), Some(&json!(64)));
        assert_eq!(vae_2d_cfg.get("num_attention_heads"), Some(&json!(32)));
        assert_eq!(vae_2d_cfg.get("patch_size_t"), Some(&json!(1)));
        assert_eq!(vae_2d_cfg.get("num_layers"), Some(&json!(24)));
        assert_eq!(vae_2d_cfg.get("rope_theta"), Some(&json!(100.0)));
        assert_eq!(vae_2d_cfg.get("rope_dim_ratio"), Some(&json!(0.5)));
        assert_eq!(vae_2d_cfg.get("norm_eps"), Some(&json!(1e-5)));
    }

    #[test]
    fn synth_birefnet_and_autoencoder_kl_configs_emit_authoritative_fields() {
        let make_tensor = |key: &str, shape: Vec<u64>| Tensor {
            key: key.into(),
            dtype: Dtype::BF16,
            shape,
            body: Body::Data(Location {
                chunk: 0,
                offset: 0,
                length: 0,
            }),
        };

        // BiRefNet: out_ref=true requires ms_supervision=true; out_ref=false sets both false.
        let biref_ref = Component {
            name: "model".into(),
            class: ClassRef::default(),
            config: Config::new(),
            tensors: vec![
                make_tensor("bb.patch_embed.proj.weight", vec![192, 3, 4, 4]),
                make_tensor("decoder.gdt_convs_4.0.weight", vec![16, 64, 3, 3]),
            ],
            assets: BTreeMap::new(),
            config_file: None,
        };
        let biref_ref_cfg = synth_birefnet_config(&biref_ref);
        assert_eq!(biref_ref_cfg.get("out_ref"), Some(&json!(true)));
        assert_eq!(biref_ref_cfg.get("ms_supervision"), Some(&json!(true)));

        let biref_plain = Component {
            name: "model".into(),
            class: ClassRef::default(),
            config: Config::new(),
            tensors: vec![make_tensor("bb.patch_embed.proj.weight", vec![192, 3, 4, 4])],
            assets: BTreeMap::new(),
            config_file: None,
        };
        let biref_plain_cfg = synth_birefnet_config(&biref_plain);
        assert_eq!(biref_plain_cfg.get("out_ref"), Some(&json!(false)));
        assert_eq!(biref_plain_cfg.get("ms_supervision"), Some(&json!(false)));

        // AutoencoderKL: authoritative channel widths (overwriting stale block_out_channels),
        // asymmetric decoder blocks, and explicit true/false bn & quant flags.
        let aekl = Component {
            name: "vae".into(),
            class: ClassRef::default(),
            config: Config::from_iter([
                ("in_channels".into(), json!(99)),
                ("block_out_channels".into(), json!([999])),
            ]),
            tensors: vec![
                make_tensor("encoder.conv_in.weight", vec![128, 3, 3, 3]),
                make_tensor("encoder.down_blocks.0.resnets.0.conv1.weight", vec![128, 128, 3, 3]),
                make_tensor("encoder.down_blocks.1.resnets.0.conv1.weight", vec![256, 128, 3, 3]),
                make_tensor("decoder.conv_in.weight", vec![512, 32, 3, 3]),
                make_tensor("decoder.up_blocks.0.resnets.0.conv1.weight", vec![512, 512, 3, 3]),
                make_tensor("decoder.up_blocks.1.resnets.0.conv1.weight", vec![128, 512, 3, 3]),
                make_tensor("decoder.conv_out.weight", vec![3, 128, 3, 3]),
                make_tensor("bn.running_mean", vec![128]),
                make_tensor("post_quant_conv.weight", vec![32, 32, 1, 1]),
            ],
            assets: BTreeMap::new(),
            config_file: None,
        };
        let aekl_cfg = synth_autoencoder_kl_config(&aekl);
        assert_eq!(aekl_cfg.get("in_channels"), Some(&json!(3)));
        assert_eq!(aekl_cfg.get("out_channels"), Some(&json!(3)));
        assert_eq!(aekl_cfg.get("latent_channels"), Some(&json!(32)));
        assert_eq!(aekl_cfg.get("block_out_channels"), Some(&json!([128, 256])));
        assert_eq!(
            aekl_cfg.get("decoder_block_out_channels"),
            Some(&json!([128, 512]))
        );
        assert_eq!(aekl_cfg.get("has_batch_norm"), Some(&json!(true)));
        assert_eq!(aekl_cfg.get("has_quant_conv"), Some(&json!(false)));
        assert_eq!(aekl_cfg.get("has_post_quant_conv"), Some(&json!(true)));

        // Decoder-only AutoencoderKL without bn / quant_conv / post_quant_conv must emit
        // explicit `false` booleans (overwriting stale `true`) and `decoder_block_out_channels`.
        let dec_only = Component {
            name: "vae".into(),
            class: ClassRef::default(),
            config: Config::from_iter([
                ("has_batch_norm".into(), json!(true)),
                ("has_post_quant_conv".into(), json!(true)),
            ]),
            tensors: vec![
                make_tensor("decoder.conv_in.weight", vec![512, 4, 3, 3]),
                make_tensor("decoder.up_blocks.0.resnets.0.conv1.weight", vec![512, 512, 3, 3]),
                make_tensor("decoder.up_blocks.1.resnets.0.conv1.weight", vec![128, 512, 3, 3]),
                make_tensor("decoder.conv_out.weight", vec![3, 128, 3, 3]),
            ],
            assets: BTreeMap::new(),
            config_file: None,
        };
        let dec_only_cfg = synth_autoencoder_kl_config(&dec_only);
        assert_eq!(
            dec_only_cfg.get("decoder_block_out_channels"),
            Some(&json!([128, 512]))
        );
        assert_eq!(
            dec_only_cfg.get("block_out_channels"),
            Some(&json!([128, 512]))
        );
        assert_eq!(dec_only_cfg.get("has_batch_norm"), Some(&json!(false)));
        assert_eq!(dec_only_cfg.get("has_quant_conv"), Some(&json!(false)));
        assert_eq!(dec_only_cfg.get("has_post_quant_conv"), Some(&json!(false)));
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
    fn migrate_v1_qwen4_hf_config_carries_ple_qsa_and_has_mtp_draft() {
        let make_tensor = |key: &str, shape: Vec<u64>| Tensor {
            key: key.into(),
            dtype: Dtype::BF16,
            shape,
            body: Body::Data(Location {
                chunk: 0,
                offset: 0,
                length: 0,
            }),
        };

        let mult = [11u64, 17, 29];
        let offsets = [0u64, 10, 20, 30];
        let vocabs = [10u64, 10, 10, 10];

        // 1. Flat HF `config.json` with `text_config`, `ple_*`, `indexer_*`, `qsa_kpool`,
        //    `sparse_attention_top_k`, and explicit `has_mtp_draft: true` (no `mtp_num_hidden_layers`).
        let hf_flat_cfg: Config = json!({
            "architectures": ["Qwen4ExpForCausalLM"],
            "model_type": "qwen4exp",
            "image_token_id": 248056,
            "text_config": {
                "vocab_size": 256,
                "hidden_size": 32,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 16,
                "full_attention_interval": 4,
                "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
                "linear_conv_kernel_dim": 4,
                "linear_num_key_heads": 4,
                "linear_num_value_heads": 8,
                "linear_key_head_dim": 8,
                "hc_count": 4,
                "hc_lowrank": 16,
                "num_experts": 8,
                "num_experts_per_tok": 2,
                "moe_intermediate_size": 32,
                "shared_expert_intermediate_size": 32,
                "norm_topk_prob": true,
                "ple_layer_ids": [1],
                "ple_ngram_size": 3,
                "ple_heads_per_ngram": 2,
                "ple_embd_dim": 8,
                "ple_conv_kernel": 4,
                "ple_dilation": 3,
                "ple_layer_multipliers": mult,
                "ple_head_offsets": offsets,
                "ple_head_vocab_sizes": vocabs,
                "eos_token_id": [248044, 248046],
                "indexer_num_heads": 4,
                "indexer_head_dim": 16,
                "qsa_kpool": 4,
                "sparse_attention_top_k": 1024,
                "indexer_rotary_dim": 8,
                "has_mtp_draft": true
            }
        })
        .as_object()
        .unwrap()
        .clone();

        let hf_comp = Component {
            name: "model".into(),
            class: ClassRef::new("transformers", "5.0", "Qwen4ExpForCausalLM"),
            config: hf_flat_cfg,
            tensors: vec![
                make_tensor("model.language_model.embed_tokens.weight", vec![256, 32]),
                make_tensor("model.language_model.embed_tokens_per_layer.weight", vec![40, 8]),
                make_tensor("model.language_model.layers.1.ple.key.weight", vec![128, 32]),
                make_tensor("model.language_model.layers.3.self_attn.indexer.q_proj.weight", vec![64, 32]),
                make_tensor("mtp.pre_fc_norm_embedding.weight", vec![32]),
                make_tensor("mtp.fc.weight", vec![32, 64]),
                make_tensor("lm_head.weight", vec![256, 32]),
            ],
            assets: BTreeMap::new(),
            config_file: None,
        };
        assert_eq!(
            detect_cozy_arch(&hf_comp, &[], &Metadata::new()).unwrap(),
            COZY_ARCH_QWEN4_LM
        );
        let out = synth_qwen_lm_config(COZY_ARCH_QWEN4_LM, &hf_comp, &hf_comp.config).unwrap();
        assert_eq!(out.get(GGUF_VALUES), Some(&json!(false)));
        assert_eq!(out.get("hc_count"), Some(&json!(4)));
        assert_eq!(out.get("hc_lowrank"), Some(&json!(16)));
        assert_eq!(out.get("has_mtp_draft"), Some(&json!(true)));
        assert_eq!(out.get("rope_theta"), Some(&json!(10_000_000.0)));
        assert_eq!(
            out.get("qsa"),
            Some(&json!({
                "indexer_heads": 4,
                "indexer_dim": 16,
                "kpool": 4,
                "top_k_tokens": 1024,
                "rotary_dim": 8
            }))
        );
        assert_eq!(
            out.get("ple"),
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

        // 2. Nested `ple`/`qsa` with explicit `has_mtp_draft: false` preserves `false` verbatim.
        let mut nested_cfg = out.clone();
        nested_cfg.insert("has_mtp_draft".into(), json!(false));
        nested_cfg.insert("mtp_num_hidden_layers".into(), json!(1));
        let out_nested =
            synth_qwen_lm_config(COZY_ARCH_QWEN4_LM, &hf_comp, &nested_cfg).unwrap();
        assert_eq!(out_nested.get("ple"), out.get("ple"));
        assert_eq!(out_nested.get("qsa"), out.get("qsa"));
        assert_eq!(out_nested.get("has_mtp_draft"), Some(&json!(false)));
    }

    #[test]
    fn migrate_v1_qwen4_refuses_undeclared_ple_or_indexer_weights() {
        let make_tensor = |key: &str, shape: Vec<u64>| Tensor {
            key: key.into(),
            dtype: Dtype::BF16,
            shape,
            body: Body::Data(Location {
                chunk: 0,
                offset: 0,
                length: 0,
            }),
        };

        let base_cfg: Config = json!({
            "model_type": "qwen4",
            "vocab_size": 128,
            "hidden_size": 32,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "full_attention_interval": 4,
            "hc_count": 4,
            "hc_lowrank": 16,
            "num_experts": 8,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 32
        })
        .as_object()
        .unwrap()
        .clone();

        let mk_comp = |cfg: Config, keys: &[&str]| Component {
            name: "model".into(),
            class: ClassRef::default(),
            config: cfg,
            tensors: keys
                .iter()
                .map(|k| make_tensor(k, vec![32, 32]))
                .collect(),
            assets: BTreeMap::new(),
            config_file: None,
        };

        // 1. PLE table present without `ple` in config -> refused loudly.
        let c1 = mk_comp(
            base_cfg.clone(),
            &["token_embd.weight", "per_layer_token_embd.weight", "blk.0.hc_attn_norm.weight"],
        );
        let err = synth_qwen_lm_config(COZY_ARCH_QWEN4_LM, &c1, &c1.config)
            .unwrap_err()
            .to_string();
        assert!(err.contains("per-layer embedding") && err.contains("ple"), "got: {err}");

        // 2. PLE block weight on blk.1 while config declares only `ple.layers = [2]` -> refused loudly.
        let mut wrong_ple_layer = base_cfg.clone();
        wrong_ple_layer.insert(
            "ple".into(),
            json!({
                "layers": [2],
                "ngram_size": 3,
                "heads_per_ngram": 2,
                "embd_dim": 8,
                "conv_kernel": 4,
                "layer_multipliers": [1, 2, 3],
                "head_offsets": [0, 8, 16, 24],
                "head_vocab_sizes": [8, 8, 8, 8]
            }),
        );
        let c2 = mk_comp(
            wrong_ple_layer,
            &["token_embd.weight", "per_layer_token_embd.weight", "blk.1.ple_key.weight"],
        );
        let err = synth_qwen_lm_config(COZY_ARCH_QWEN4_LM, &c2, &c2.config)
            .unwrap_err()
            .to_string();
        assert!(err.contains("blk.1") && err.contains("ple.layers"), "got: {err}");

        // 3. PLE weights present with incomplete hash tables -> refused loudly.
        let mut incomplete_ple = base_cfg.clone();
        incomplete_ple.insert(
            "ple".into(),
            json!({
                "layers": [1],
                "ngram_size": 3,
                "heads_per_ngram": 2,
                "embd_dim": 8,
                "conv_kernel": 4
            }),
        );
        let c3 = mk_comp(
            incomplete_ple,
            &["token_embd.weight", "per_layer_token_embd.weight", "blk.1.ple_key.weight"],
        );
        let err = synth_qwen_lm_config(COZY_ARCH_QWEN4_LM, &c3, &c3.config)
            .unwrap_err()
            .to_string();
        assert!(err.contains("incomplete"), "got: {err}");

        // 4. QSA indexer tensor present without `qsa` in config -> refused loudly.
        let c4 = mk_comp(
            base_cfg.clone(),
            &["token_embd.weight", "blk.3.indexer.q_proj.weight", "blk.0.hc_attn_norm.weight"],
        );
        let err = synth_qwen_lm_config(COZY_ARCH_QWEN4_LM, &c4, &c4.config)
            .unwrap_err()
            .to_string();
        assert!(err.contains("indexer") && err.contains("qsa"), "got: {err}");

        // 5. QSA indexer tensor on layer 0 marked recurrent -> refused loudly.
        let mut recurrent_conflict = base_cfg.clone();
        recurrent_conflict.insert(
            "qsa".into(),
            json!({
                "indexer_heads": 4,
                "indexer_dim": 16,
                "kpool": 4,
                "top_k_tokens": 2048,
                "rotary_dim": 8
            }),
        );
        recurrent_conflict.insert(
            "layer_is_recurrent".into(),
            json!([true, true, true, false]),
        );
        let c5 = mk_comp(
            recurrent_conflict,
            &["token_embd.weight", "blk.0.indexer.q_proj.weight"],
        );
        let err = synth_qwen_lm_config(COZY_ARCH_QWEN4_LM, &c5, &c5.config)
            .unwrap_err()
            .to_string();
        assert!(err.contains("blk.0") && err.contains("recurrent"), "got: {err}");

        // 6. HF quantized scale companion keys (`*.weight.scale`) cannot evade PLE/indexer checks (P1-5).
        let c6_ple = mk_comp(
            base_cfg.clone(),
            &[
                "model.language_model.embed_tokens.weight",
                "model.language_model.embed_tokens_per_layer.weight.scale",
            ],
        );
        let err = synth_qwen_lm_config(COZY_ARCH_QWEN4_LM, &c6_ple, &c6_ple.config)
            .unwrap_err()
            .to_string();
        assert!(err.contains("per-layer embedding") && err.contains("ple"), "got: {err}");

        let c6_idx = mk_comp(
            base_cfg.clone(),
            &[
                "model.language_model.embed_tokens.weight",
                "model.language_model.layers.3.self_attn.indexer.q_proj.weight.scale",
            ],
        );
        let err = synth_qwen_lm_config(COZY_ARCH_QWEN4_LM, &c6_idx, &c6_idx.config)
            .unwrap_err()
            .to_string();
        assert!(err.contains("indexer") && err.contains("qsa"), "got: {err}");

        // 7. Published `@0.3.0`-style config (`general.architecture` stripped, `model_type: "qwen4exp"`,
        //    flat `ple_*`, `qwen4exp.ple.eos_token_id = 248044`, `tokenizer.ggml.eos_token_id = 248046`)
        //    must preserve `ple.eos_token_id == 248044` and NEVER corrupt it to `248046` (P0-2).
        let v030_cfg: Config = json!({
            "model_type": "qwen4exp",
            "vocab_size": 248320,
            "hidden_size": 2048,
            "num_hidden_layers": 4,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "ple_layer_ids": [1],
            "ple_ngram_size": 3,
            "ple_heads_per_ngram": 2,
            "ple_embd_dim": 128,
            "ple_conv_kernel": 4,
            "ple_layer_multipliers": [1, 2, 3],
            "ple_head_offsets": [0, 8, 16, 24],
            "ple_head_vocab_sizes": [8, 8, 8, 8],
            "qwen4exp.ple.eos_token_id": 248044,
            "tokenizer.ggml.eos_token_id": 248046,
            "qwen4exp.attention.recurrent_layers": [true, true, true, false, false],
            "layer_is_recurrent": []
        })
        .as_object()
        .unwrap()
        .clone();
        let c7 = Component {
            name: "model".into(),
            class: ClassRef::default(),
            config: v030_cfg.clone(),
            tensors: vec![
                make_tensor("token_embd.weight", vec![248320, 2048]),
                make_tensor("per_layer_token_embd.weight", vec![32, 128]),
                make_tensor("blk.1.ple_key.weight", vec![8192, 512]),
                make_tensor("blk.3.attn_q_norm.weight", vec![256]),
            ],
            assets: BTreeMap::new(),
            config_file: None,
        };
        let out_v030 = synth_qwen_lm_config(COZY_ARCH_QWEN4_LM, &c7, &v030_cfg).unwrap();
        assert_eq!(out_v030["ple"]["eos_token_id"], json!(248044));
        // Empty `layer_is_recurrent: []` did not short-circuit `qwen4exp.attention.recurrent_layers` (P1-4, P2-8).
        assert_eq!(
            out_v030.get("layer_is_recurrent"),
            Some(&json!([true, true, true, false]))
        );
        // `head_dim` scanned from `blk.3.attn_q_norm.weight` (not only `blk.0`, P2-9).
        assert_eq!(out_v030.get("head_dim"), Some(&json!(256)));

        // 8. Null flat keys and empty `"ple": {}` must NOT synthesize bogus `ple` or `qsa` objects (P1-3),
        //    and Qwen4 without `attn_q_norm` defaults `head_dim` to 256 (P2-9).
        let mut null_cfg = base_cfg.clone();
        null_cfg.remove("head_dim");
        null_cfg.insert("ple".into(), json!({}));
        null_cfg.insert("qsa_kpool".into(), Json::Null);
        null_cfg.insert("ple_ngram_size".into(), Json::Null);
        let c8 = mk_comp(
            null_cfg.clone(),
            &["token_embd.weight", "blk.0.hc_attn_norm.weight"],
        );
        let out_null = synth_qwen_lm_config(COZY_ARCH_QWEN4_LM, &c8, &null_cfg).unwrap();
        assert!(!out_null.contains_key("ple"), "empty ple must not synthesize bogus ple");
        assert!(!out_null.contains_key("qsa"), "null qsa_kpool must not synthesize bogus qsa");
        assert_eq!(out_null.get("head_dim"), Some(&json!(256)));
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

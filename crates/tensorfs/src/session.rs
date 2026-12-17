//! The public session: async object movement followed by synchronous engine reads.
//!
//! The backing store and downloader stay implementation details. Checkpoints and
//! component children own their sources and retention, independently of the Client.

mod checkpoint;
mod convert;
mod endpoint;
mod file;
mod provider;
#[cfg(feature = "quantize")]
mod quantize;
mod remote;
mod load;
pub use load::{LoadPlan, LoadTicket, LoadOutcome, LoadPolicy, LoadProgress, Ready};
mod selection;
mod writer;

pub use crate::fetch::Landed as Fetched;
pub use checkpoint::{Checkpoint, Component, Read, ReadInto};
pub use convert::{ConversionControl, Convert, ConvertProgress};
#[cfg(feature = "quantize")]
pub use quantize::{FitDetails, Normalization, NormalizationResult, NormalizeBf16Tensor, Quantization, QuantizationResult, QuantizedTensor, QuantizeFit, QuantizeTensor, quantization_implementation};
pub use endpoint::Endpoint;
pub use file::CheckpointFile;
pub use provider::{bearer, Boxed, HeaderMap, Request, TokenProvider};
pub use writer::{ComponentWriter, Writer, WriterOptions};
pub use writer::{PartData};

use std::fmt;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::Arc;

use crate::failure::{fail, Failure, Kind, Result};
use crate::format::{is_digest, model_name, ObjectRef, ROOT_ORG};
use crate::store::Store;

/// Locations and an ordinary supplied provider. Credentials are never formatted.
#[derive(Clone)]
pub struct Config {
    pub endpoint: String,
    pub cache_dir: PathBuf,
    pub mirror: Option<PathBuf>,
    pub token: Option<Arc<dyn TokenProvider>>,
    pub ca_der: Option<Vec<u8>>,
}

impl Config {
    /// Default TensorFS client configuration with zero implicit environment reads (`cl-1379`, `cr-365`).
    pub fn from_env() -> Self {
        Self {
            endpoint: crate::fetch::token::default_endpoint(),
            // Validation belongs to Client::new. An absent location must never
            // turn into a store in the process's working directory.
            cache_dir: crate::home::resolve(None).unwrap_or_default(),
            mirror: None,
            token: None,
            ca_der: None,
        }
    }
}

impl fmt::Debug for Config {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Config")
            .field("endpoint", &self.endpoint)
            .field("cache_dir", &self.cache_dir)
            .field("mirror", &self.mirror)
            .field("token", &self.token.as_ref().map(|_| "configured"))
            .field("ca_der", &self.ca_der.as_ref().map(|_| "configured"))
            .finish()
    }
}

/// A model identity, separate from the location serving it: `[org/]name[@release]` (a release,
/// or `sha256:<hex>` of one of its checkpoints), or `sha256:<hex>` alone (a checkpoint or a header).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ref {
    pub model_id: String,
    pub release: Option<String>,
    pub lane: Option<String>,
    pub endpoint: Option<String>,
}

impl FromStr for Ref {
    type Err = Failure;

    fn from_str(text: &str) -> Result<Self> {
        let (name, release) = text
            .split_once('@')
            .map_or((text, None), |(n, r)| (n, Some(r)));
        if release.is_some_and(|r| !crate::format::label(r) && !checkpoint_id(r)) {
            return fail(Kind::Invalid, "a release is a version label or sha256:<64 hex> of a checkpoint");
        }
        let digest = name.strip_prefix("sha256:");
        if digest.is_some_and(|d| !is_digest(d)) {
            return fail(
                Kind::Invalid,
                "a digest is sha256: followed by 64 lowercase hex digits",
            );
        }
        // A name with no org is first-party, the root namespace's: `sdxl` is `_/sdxl`.
        let name = match digest.is_some() || name.contains('/') {
            true => name.to_owned(),
            false => format!("{ROOT_ORG}/{name}"),
        };
        if digest.is_none() && !model_name(&name) {
            return fail(Kind::Invalid, "a model is [<org>/]<name>");
        }
        Ok(Self {
            model_id: name,
            release: release.map(str::to_owned),
            lane: None,
            endpoint: None,
        })
    }
}

/// `sha256:<64 hex>`.
pub(crate) fn checkpoint_id(text: &str) -> bool {
    text.strip_prefix("sha256:").is_some_and(is_digest)
}

/// How `Client::open` picks and loads a checkpoint: lane, GPUs, release, endpoint, offline, lazy.
#[derive(Clone, Debug)]
pub struct Open {
    /// The lane asked (a label: `bf16`, `fp8`, …): only it answers; none lets the endpoint pick
    /// what `gpus` run best.
    pub lane: Option<String>,
    /// Compute capabilities (e.g. "8.9"); none detects visible devices, empty is the CPU.
    pub gpus: Option<Vec<String>>,
    pub release: Option<String>,
    pub endpoint: Option<String>,
    pub local_files_only: bool,
    /// Load metadata only by default; false also waits for this checkpoint's bytes.
    pub lazy: bool,
}

impl Default for Open {
    fn default() -> Self {
        Self {
            lane: None,
            gpus: None,
            release: None,
            endpoint: None,
            local_files_only: false,
            lazy: true,
        }
    }
}

/// A failing progress callback cancels this fetch. Values are held and total bytes.
pub type Progress<'a> = dyn Fn(u64, u64) -> Result<()> + Sync + 'a;

pub(crate) use crate::store::Selection;

/// A download: its selection, its place in the queue (smaller first) and its progress callback.
#[derive(Default)]
pub struct Download<'a> {
    pub selection: Selection,
    pub priority: u64,
    pub progress: Option<&'a Progress<'a>>,
}

/// A session, not a public cache handle.
#[derive(Clone)]
pub struct Client {
    store: Store,
    config: Arc<Config>,
    transfers: remote::Transfers,
}

impl Client {
    pub fn new(config: Config) -> Result<Self> {
        if config.cache_dir.as_os_str().is_empty() {
            let why = crate::home::resolve(None).err().map_or_else(|| "it is empty".into(), |e| e.detail);
            return fail(Kind::Invalid, format!("name cache_dir: {why}"));
        }
        let store = Store::open(&config.cache_dir)?;
        Ok(Self {
            store,
            config: Arc::new(config),
            transfers: Default::default(),
        })
    }

    /// One path for a plain folder, local identity, digest, or remote model.
    /// Lazy opens return metadata only; eager opens await this checkpoint's bytes.
    pub async fn open(&self, name_or_path: &str, options: &Open) -> Result<Checkpoint> {
        self.open_with_priority(name_or_path, options, Download::default().priority).await
    }

    async fn open_with_priority(&self, name_or_path: &str, options: &Open, priority: u64) -> Result<Checkpoint> {
        let path = Path::new(name_or_path);
        let checkpoint = if path.exists() {
            let path = path
                .canonicalize()
                .map_err(|e| io_failure(path.display(), e))?;
            if path.is_file() {
                let (file, bytes, header) = crate::store::file::header(&path)?;
                let length = file.metadata().map_err(|e| io_failure(path.display(), e))?.len();
                if length > bytes.len() as u64 || header.objects().next().is_none() {
                    let store = self.store.clone();
                    let complete = path.clone();
                    let lane = options.lane.clone().unwrap_or_else(|| "default".into());
                    let tree = tokio::task::spawn_blocking(move || store.admit_file(&complete, &lane))
                        .await.map_err(|e| io_failure(path.display(), std::io::Error::other(e)))??;
                    let raw = self.store.at_checkpoint(&tree)?;
                    return Checkpoint::managed(raw, None, Some(tree), None, Vec::new(), self.store.clone());
                }
            }
            let raw = crate::store::Checkpoint::folder(&path, Some(&self.store))?;
            // A header file is a handle into the cache, rooted where it is opened; the cache's
            // own files are not.
            if path.is_file() && !path.starts_with(self.store.root()) {
                self.store.root_file(&path, raw.id())?;
            }
            let source = remote::Remote {
                store: self.store.clone(),
                endpoint: Endpoint::with_config(
                    if options.local_files_only { "local" } else { options.endpoint.as_deref().unwrap_or(&self.config.endpoint) },
                    &self.config,
                )?,
                mirror: self.config.mirror.clone(),
                offline: options.local_files_only,
                transfers: self.transfers.clone(),
                origin_key: options.endpoint.clone().unwrap_or_else(|| self.config.endpoint.clone()),
            };
            Checkpoint::local(raw, source, &path)?
        } else {
            let mut reference: Ref = name_or_path.parse()?;
            reference.release = options.release.clone().or(reference.release);
            reference.lane = options.lane.clone();
            reference.endpoint = options.endpoint.clone();
            let gpus = match &options.gpus {
                Some(gpus) => gpus.clone(),
                None => platform::gpu::probe(std::env::var("CUDA_VISIBLE_DEVICES").ok().as_deref())
                    .0.into_iter().map(|g| g.capability).collect(),
            };
            let source = self.source(&reference, options.local_files_only)?;
            source.open(reference, &crate::fetch::Hardware { gpus, ..Default::default() }, priority).await?
        };
        if !options.lazy {
            checkpoint.download(&Download::default()).await?;
        }
        Ok(checkpoint)
    }

    /// A checkpoint whose header lives only in memory (an adapter view composed by reference):
    /// `header`'s chunks and assets come from the cache, else from the endpoint as `open` reads
    /// them, and `own` holds the objects it cites that no store has. Nothing is written.
    pub fn view(&self, header: &[u8], own: &[Vec<u8>], options: &Open) -> Result<Checkpoint> {
        let raw = self.store.view(header, own)?;
        let source = remote::Remote {
            store: self.store.clone(),
            endpoint: Endpoint::with_config(if options.local_files_only { "local" } else { options.endpoint.as_deref().unwrap_or(&self.config.endpoint) }, &self.config)?,
            mirror: self.config.mirror.clone(),
            offline: options.local_files_only,
            transfers: self.transfers.clone(),
            origin_key: options.endpoint.clone().unwrap_or_else(|| self.config.endpoint.clone()),
        };
        Ok(Checkpoint::memory(raw, header.to_vec(), source))
    }

    /// Holds every fetched object while building the view. A `local_dir` belongs to the caller.
    pub async fn materialize(
        &self,
        reference: &Ref,
        want: &Download<'_>,
        local_dir: Option<&Path>,
        local_files_only: bool,
    ) -> Result<PathBuf> {
        let source = self.source(reference, local_files_only)?;
        source.snapshot(reference, want, local_dir).await
    }

    pub async fn download_file(
        &self,
        reference: &Ref,
        filename: &str,
        local_dir: Option<&Path>,
        local_files_only: bool,
    ) -> Result<PathBuf> {
        let source = self.source(reference, local_files_only)?;
        source.file(reference, filename, local_dir).await
    }

    /// Uploads the folder (one `.cozytensors` file and its ancillary files) as a new checkpoint of the
    /// model in lane `lane`, private until a release names it. The folder may be thin (its
    /// header and ancillary files): a chunk or asset it lacks comes from the store, and a remote
    /// model refuses only one the endpoint lacks too. The checkpoint.
    pub async fn upload_folder(
        &self,
        reference: &Ref,
        folder: &Path,
        lane: &str,
        progress: Option<&Progress<'_>>,
    ) -> Result<ObjectRef> {
        if !crate::format::label(lane) {
            return fail(Kind::Invalid, format!("lane {lane:?}: start alphanumeric, then at most 63 of letters, digits, . _ + ! -"));
        }
        let (tree, absent) = self.store.admit_folder(folder, lane)?;
        if let (Some(object), true) = (absent.first(), reference.model_id.starts_with("local/")) {
            return fail(
                Kind::NotFound,
                format!("{}: in neither the folder nor the store", object.id()),
            );
        }
        let parsed = self.store.tree(&tree)?;
        let mut objects = vec![tree.clone()];
        objects.extend(parsed.files.values().cloned());
        objects.extend(self.store.checkpoint(parsed.header()?.1)?.header().objects().cloned());
        let _hold = self.store.hold(&objects)?;
        let total = objects.iter().map(|object| object.length).sum();
        if let Some(report) = progress {
            report(0, total)?;
        }
        // A local model's endpoint is this store: one commit path for both.
        let source = self.source(reference, false)?;
        let control = crate::fetch::UploadControl { cancelled: &|| false, progress: &|_, _| {}, retrying: &|_| {}, commit: &|| true };
        let uploaded = crate::fetch::upload_checkpoint(
            &source.endpoint.inner,
            &reference.model_id,
            &tree,
            &self.store,
            &control,
        )
        .await
        .map_err(provider::from_native)?;
        if let Some(report) = progress {
            report(total, total)?;
        }
        Ok(uploaded.checkpoint)
    }

    /// Losslessly repack `source` into this client's store using block-scoped 64 MiB aligned
    /// slabs (pure CPU, zero GPU, zero decoding or re-quantization), verifying bit-exact
    /// per-tensor and per-asset SHA-256 parity before committing the new header.
    pub async fn repack(
        &self,
        source: &Checkpoint,
        progress: Option<&(dyn Fn(u64, u64) + Send + Sync)>,
    ) -> Result<(Checkpoint, crate::repack::RepackReport)> {
        source.download(&Download::default()).await?;
        let raw_src = source.stored();
        let report = match progress {
            Some(cb) => crate::repack::repack_checkpoint_with_progress(&self.store, &raw_src, cb)?,
            None => crate::repack::repack_checkpoint(&self.store, &raw_src)?,
        };
        let raw_dst = self.store.checkpoint(&report.header)?;
        let ck = Checkpoint::managed(
            raw_dst,
            None,
            None,
            None,
            Vec::new(),
            self.store.clone(),
        )?;
        Ok((ck, report))
    }

    /// Publish an already-admitted checkpoint header in this store as a new commit of `reference`
    /// on lane `lane` (works for both `local/<name>` and remote `<org>/<name>`).
    pub async fn publish_checkpoint(
        &self,
        reference: &Ref,
        header: &ObjectRef,
        lane: &str,
    ) -> Result<ObjectRef> {
        if !crate::format::label(lane) {
            return fail(
                Kind::Invalid,
                format!(
                    "lane {lane:?}: start alphanumeric, then at most 63 of letters, digits, . _ + ! -"
                ),
            );
        }
        if reference.model_id.starts_with("sha256:") || reference.release.is_some() {
            return fail(
                Kind::Invalid,
                format!(
                    "{:?}: publish target must be local/<name> or <org>/<name> without @release",
                    reference.model_id
                ),
            );
        }
        let tree_doc = crate::format::Tree::of(lane, header.clone(), &Default::default())?;
        let tree = self.store.put_tree(&tree_doc)?;
        let mut objects = vec![tree.clone(), header.clone()];
        objects.extend(self.store.checkpoint(header)?.header().objects().cloned());
        let _hold = self.store.hold(&objects)?;
        let source = self.source(reference, false)?;
        let control = crate::fetch::UploadControl {
            cancelled: &|| false,
            progress: &|_, _| {},
            retrying: &|_| {},
            commit: &|| true,
        };
        let uploaded = crate::fetch::upload_checkpoint(
            &source.endpoint.inner,
            &reference.model_id,
            &tree,
            &self.store,
            &control,
        )
        .await
        .map_err(provider::from_native)?;
        Ok(uploaded.checkpoint)
    }

    /// Publish an already-admitted commit `tree` (header + repository side-files such as
    /// `tables/index.json`) as a new commit of `reference` without modifying `model.cozytensors`.
    pub async fn publish_tree(
        &self,
        reference: &Ref,
        tree: &ObjectRef,
    ) -> Result<ObjectRef> {
        if reference.model_id.starts_with("sha256:") || reference.release.is_some() {
            return fail(
                Kind::Invalid,
                format!(
                    "{:?}: publish target must be local/<name> or <org>/<name> without @release",
                    reference.model_id
                ),
            );
        }
        let parsed = self.store.tree(tree)?;
        let header = parsed.header()?.1.clone();
        let mut objects = vec![tree.clone()];
        objects.extend(parsed.files.values().cloned());
        objects.extend(self.store.checkpoint(&header)?.header().objects().cloned());
        let _hold = self.store.hold(&objects)?;
        let source = self.source(reference, false)?;
        let control = crate::fetch::UploadControl {
            cancelled: &|| false,
            progress: &|_, _| {},
            retrying: &|_| {},
            commit: &|| true,
        };
        let uploaded = crate::fetch::upload_checkpoint(
            &source.endpoint.inner,
            &reference.model_id,
            tree,
            &self.store,
            &control,
        )
        .await
        .map_err(provider::from_native)?;
        Ok(uploaded.checkpoint)
    }

    fn source(&self, reference: &Ref, offline: bool) -> Result<remote::Remote> {
        let url = if offline || reference.model_id.starts_with("local/") {
            "local"
        } else {
            reference
                .endpoint
                .as_deref()
                .unwrap_or(&self.config.endpoint)
        };
        let endpoint = Endpoint::with_config(url, &self.config)?;
        Ok(remote::Remote {
            store: self.store.clone(),
            endpoint,
            mirror: self.config.mirror.clone(),
            offline: offline || reference.model_id.starts_with("local/"),
            transfers: self.transfers.clone(),
            origin_key: url.to_owned(),
        })
    }
}

fn io_failure(context: impl fmt::Display, error: std::io::Error) -> Failure {
    Failure {
        kind: if error.kind() == std::io::ErrorKind::NotFound {
            Kind::NotFound
        } else {
            Kind::Io
        },
        detail: format!("{context}: {error}"),
    }
}

/// Output supported by the existing serializer.
#[derive(Clone, Copy, Debug)]
pub enum Format {
    Safetensors,
    Cozytensors,
}

//! Offline ETL, writing, repacking, quantization, and export session helpers layered over
//! [`tensorfs::Client`] and [`tensorfs::Checkpoint`] (`tfs-315`).

mod convert;
mod quantize;
mod writer;

pub use convert::ConversionControl;
#[cfg(feature = "import")]
pub use convert::{convert_to_cozytensors, Convert, ConvertProgress};
pub use quantize::{
    preview_quantization, quantization_implementation, FitDetails, MeasuredTensor, Normalization,
    NormalizationResult, NormalizeBf16Tensor, PlannedTensor, Preview, Quantization,
    QuantizationResult, QuantizeFit, QuantizeTensor, QuantizedTensor, RowOutlier,
};
pub use writer::{open_writer, ComponentWriter, PartData, Writer, WriterOptions};

pub use tensorfs::session::{
    bearer, io_failure, Boxed, Checkpoint, CheckpointFile, Client, Component, Config, Download,
    Endpoint, Fetched, HeaderMap, LoadOutcome, LoadPlan, LoadPolicy, LoadProgress, LoadTicket,
    Open, Progress, Read, ReadInto, Ready, Ref, Request, TokenProvider,
};
pub(crate) use tensorfs::session::from_native;
#[cfg(feature = "import")]
pub(crate) use tensorfs::session::NativeProvider;
pub(crate) use tensorfs::store::Selection;

#[cfg(feature = "import")]
use std::collections::BTreeMap;
#[cfg(feature = "import")]
use std::fs;
#[cfg(feature = "import")]
use std::path::{Path, PathBuf};

#[cfg(feature = "import")]
use crate::failure::{fail, Kind};
use crate::failure::Result;

/// Output format supported by [`materialize_checkpoint`].
#[cfg(feature = "import")]
#[derive(Clone, Copy, Debug)]
pub enum Format {
    Safetensors,
    Cozytensors,
}

/// Decode a tensor from a session [`Component`] into its logical dtype bytes using the pure-Rust
/// reference decoder in [`cozytensors::format::decode`].
pub fn read_decoded(component: &Component, key: &str) -> Result<Vec<u8>> {
    component.read_decoded(key)
}

/// Losslessly repack `source` into `client`'s store using block-scoped 64 MiB aligned slabs
/// (pure CPU, zero GPU, zero decoding or re-quantization).
pub async fn repack_checkpoint_session(
    client: &Client,
    source: &Checkpoint,
    progress: Option<&(dyn Fn(u64, u64) + Send + Sync)>,
) -> Result<(Checkpoint, crate::repack::RepackReport)> {
    source.download(&Download::default()).await?;
    let raw_src = source.stored();
    let report = match progress {
        Some(cb) => crate::repack::repack_checkpoint_with_progress(client.store(), raw_src, cb)?,
        None => crate::repack::repack_checkpoint(client.store(), raw_src)?,
    };
    let raw_dst = client.store().checkpoint(&report.header)?;
    let ck = Checkpoint::from_managed(raw_dst, None, None, Vec::new(), client.store().clone())?;
    Ok((ck, report))
}

/// Download `checkpoint` and its repo files, then export to `dir` in `format`.
#[cfg(feature = "import")]
pub async fn materialize_checkpoint(
    checkpoint: &Checkpoint,
    dir: &Path,
    format: Format,
    decode: bool,
) -> Result<PathBuf> {
    if matches!(format, Format::Cozytensors) && decode {
        return fail(Kind::Invalid, "decode requires the safetensors format");
    }
    let runtime = tokio::runtime::Handle::try_current().map_err(|error| crate::Failure {
        kind: Kind::Unsupported,
        detail: format!("materialize requires a Tokio runtime: {error}"),
    })?;
    match fs::metadata(dir) {
        Ok(metadata) if !metadata.is_dir() => {
            return Err(io_failure(
                dir.display(),
                std::io::Error::from(std::io::ErrorKind::AlreadyExists),
            ));
        }
        Err(error) if error.kind() != std::io::ErrorKind::NotFound => {
            return Err(io_failure(dir.display(), error));
        }
        _ => {}
    }
    checkpoint.prepare_export().await?;
    let (checkpoint, dir) = (checkpoint.clone(), dir.to_path_buf());
    let worker = runtime.spawn_blocking(move || -> Result<PathBuf> {
        fs::create_dir_all(&dir).map_err(|error| io_failure(dir.display(), error))?;
        let repo = checkpoint.export_paths()?;
        match format {
            Format::Safetensors => {
                crate::export::safetensors(checkpoint.stored(), &repo, &dir, decode)?;
            }
            Format::Cozytensors => {
                let repo_objects = match checkpoint.tree() {
                    Some(tree) => checkpoint
                        .store()
                        .tree(tree)?
                        .repo_files()
                        .map(|(p, r)| (p.to_owned(), r.clone()))
                        .collect(),
                    None => BTreeMap::new(),
                };
                let header_bytes = checkpoint.header_bytes();
                crate::export::cozytensors(
                    checkpoint.stored(),
                    &repo,
                    &repo_objects,
                    &dir,
                    &header_bytes,
                )?;
            }
        }
        Ok(dir)
    });
    match worker.await {
        Ok(result) => result,
        Err(error) => fail(Kind::Io, format!("export worker failed: {error}")),
    }
}

/// Export selected tensor `keys` from `component` into a single canonical `.safetensors` file
/// at `dest`, verifying the written bytes with [`crate::tables::inspect_side_file_bytes`].
#[cfg(feature = "import")]
pub fn export_safetensors_selected(
    checkpoint: &Checkpoint,
    component: &str,
    keys: &[String],
    dest: &Path,
    decode: bool,
) -> Result<crate::tables::SideFileSummary> {
    crate::export::safetensors_selected(checkpoint.stored(), component, keys, dest, decode)
}

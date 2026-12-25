//! Offline TensorFS ETL, model converters, families, CPU decoders/quantizers, repacker,
//! side-file table builder/verifier, exporter, and `tfs` CLI (`tfs-315`).
//!
//! Separated from `cozytensors` (read-only runtime) and `tensorfs` (slim store + fetch) so
//! runtime crates never link converters or quantizers.
#![deny(unreachable_pub)]
#![deny(unsafe_code, clippy::undocumented_unsafe_blocks)]

pub use cozytensors::{err, home, sha256, ExecLayout, GgmlQuant};
pub use tensorfs::{
    failure, fetch, hf_remote, precision, store, Checkpoint, Client, Component, Config, Download,
    Endpoint, Failure, Kind, Open, Ref, Request, Result, Selection, TokenProvider, STORE_FORMAT,
    VERSION,
};

pub mod conform;
#[cfg(feature = "import")]
pub mod export;
pub mod family;
pub mod format;
#[cfg(feature = "import")]
pub mod gguf_names;
#[cfg(feature = "import")]
pub mod import;
mod canonical;
pub mod migrate_v2;
pub mod quantize;
pub mod repack;
pub mod session;
pub mod tables;
pub mod writer;

pub use format::{
    tensor_key_matches_pattern, TableEntry, TableIndex, TABLE_INDEX_FORMAT, TABLE_INDEX_PATH,
};
#[cfg(feature = "import")]
pub use session::{
    convert_to_cozytensors, export_safetensors_selected, materialize_checkpoint, Convert,
    ConvertProgress, Format,
};
pub use session::{
    open_writer, quantization_implementation, read_decoded, repack_checkpoint_session,
    ComponentWriter, ConversionControl, FitDetails, Normalization, NormalizationResult,
    NormalizeBf16Tensor, PartData, Quantization, QuantizationResult, QuantizeFit, QuantizeTensor,
    QuantizedTensor, Writer, WriterOptions,
};

/// Construct a low-level [`writer::Writer`] that re-verifies each family claim before commit.
pub fn writer_for_store(
    store: &store::Store,
    base: Option<&store::Checkpoint>,
    key: Option<&str>,
) -> store::Result<writer::Writer> {
    let mut writer = writer::Writer::open(store, base, key)?;
    writer.before_commit(family::reverify);
    Ok(writer)
}

/// Read a tensor's logical bytes from a [`store::Checkpoint`], decoding encoded tensors via the
/// pure-Rust reference decoder in [`cozytensors::format::decode`].
pub fn decode_checkpoint_tensor(
    ck: &store::Checkpoint,
    component: &str,
    key: &str,
) -> store::Result<Vec<u8>> {
    ck.read(component, key)
}

/// A streaming writer's upload: each object to `stream` as it seals, the commit into repo `name` in lane `lane`.
#[derive(Debug)]
struct Streamed {
    stream: std::sync::Arc<fetch::Stream>,
    name: String,
    lane: String,
}

impl writer::Upload for Streamed {
    fn sealed(&self, store: &store::Store, object: &format::ObjectRef) -> err::Result<()> {
        self.stream.put_stored(store, object)
    }

    fn commit(
        &self,
        header: Vec<u8>,
        repo: &std::collections::BTreeMap<String, format::ObjectRef>,
    ) -> err::Result<format::Tree> {
        self.stream
            .commit(&self.name, &self.lane, header, repo)
            .map(|(_, tree)| tree)
    }
}

/// Construct a streaming [`writer::Writer`] uploading objects as they seal to `stream`.
pub(crate) fn streaming_writer(
    store: &store::Store,
    stream: std::sync::Arc<fetch::Stream>,
    name: &str,
    lane: &str,
    base: Option<&store::Checkpoint>,
    key: Option<&str>,
) -> store::Result<writer::Writer> {
    if !format::label(lane) {
        return Err(format::Error::Invalid(format!("lane {lane:?} is not a label")).into());
    }
    let mut writer = writer_for_store(store, base, key)?;
    writer.uploading(std::sync::Arc::new(Streamed {
        stream,
        name: name.to_owned(),
        lane: lane.to_owned(),
    }));
    Ok(writer)
}

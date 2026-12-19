//! Offline TensorFS ETL, model converters, families, CPU decoders/quantizers, repacker,
//! side-file table builder/verifier, exporter, and `tfs` CLI (`tfs-315`).
//!
//! Separated from `cozytensors` (read-only runtime) and `tensorfs` (slim store + fetch) so
//! runtime crates never link converters or `faer`/`rayon`/`pulp` SVDQ fitting deps.
#![deny(unreachable_pub)]
#![deny(unsafe_code, clippy::undocumented_unsafe_blocks)]

pub use cozytensors::{err, home, sha256, ExecLayout, GgmlQuant};
pub use tensorfs::{
    failure, fetch, hf_remote, precision, store, Checkpoint, Client, Component, Config, Download,
    Endpoint, Failure, Kind, Open, Ref, Request, Result, Selection, TokenProvider, STORE_FORMAT,
    VERSION,
};

pub mod conform;
pub mod export;
pub mod family;
pub mod format;
pub mod gguf_names;
pub mod import;
pub mod quantize;
pub mod repack;
pub mod session;
pub mod tables;
pub mod writer;

pub use format::{
    tensor_key_matches_pattern, TableEntry, TableIndex, TABLE_INDEX_FORMAT, TABLE_INDEX_PATH,
};
pub use session::{
    convert_to_cozytensors, export_safetensors_selected, materialize_checkpoint, open_writer,
    quantization_implementation, read_decoded, repack_checkpoint_session, ComponentWriter,
    ConversionControl, Convert, ConvertProgress, FitDetails, Format, Normalization,
    NormalizationResult, NormalizeBf16Tensor, PartData, Quantization, QuantizationResult,
    QuantizeFit, QuantizeTensor, QuantizedTensor, Writer, WriterOptions,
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
/// offline CPU reference decoder in `tensorfs-tools`.
pub fn decode_checkpoint_tensor(
    ck: &store::Checkpoint,
    component: &str,
    key: &str,
) -> store::Result<Vec<u8>> {
    let tensor = ck.tensor(component, key)?;
    let read_loc = |at: &format::Location| -> store::Result<Vec<u8>> {
        let mut buf = vec![0u8; at.length as usize];
        ck.bytes_into(at, &mut buf)?;
        Ok(buf)
    };
    match &tensor.body {
        format::Body::Data(at) => read_loc(at),
        format::Body::Encoded { encoding, parts } => {
            let mut raw = Vec::with_capacity(parts.len());
            for p in parts {
                raw.push((p.role.as_str(), &p.dtype, p.shape.as_slice(), read_loc(&p.at())?));
            }
            let map: std::collections::BTreeMap<&str, format::PartBytes<'_>> = raw
                .iter()
                .map(|(role, dtype, shape, bytes)| {
                    (
                        *role,
                        format::PartBytes {
                            dtype,
                            shape,
                            bytes: bytes.as_slice(),
                        },
                    )
                })
                .collect();
            Ok(format::decode::decode(&tensor.dtype, &tensor.shape, encoding, &map)?)
        }
    }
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

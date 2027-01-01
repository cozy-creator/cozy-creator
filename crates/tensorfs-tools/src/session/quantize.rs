//! Bounded tensor conversion through the existing checkpoint reader and Writer journal.
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::io::{Read, Seek, SeekFrom, Write};
use std::sync::atomic::Ordering;

use serde::{Deserialize, Serialize};

use super::{
    Checkpoint, Component, ConversionControl, Download, PartData, ReadInto, Selection, Writer,
};
use crate::failure::{Failure, Kind, Result, fail};
use crate::format::{Body, Dtype, Encoding, PartBytes, encode};

#[path = "quantize_fit.rs"]
mod fitting;
#[path = "quantize_bf16.rs"]
mod normalization;
pub use normalization::{Normalization, NormalizationResult, NormalizeBf16Tensor};

/// A fully resolved tensor, never a model selector or a Python callback.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QuantizeTensor {
    pub component: String,
    pub key: String,
    pub source_dtype: Dtype,
    pub shape: Vec<u64>,
    pub dtype: Dtype,
    pub encoding: Encoding,
    pub strategy: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fit: Option<QuantizeFit>,
}

/// Exact immutable calibration tensor references for the versioned SVDQ fitter.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QuantizeFit {
    pub seed: u64,
    pub component: String,
    pub xmax: String,
    pub rows: String,
}

/// Options for `Writer::quantize`: the selection, calibration, buffer and byte bounds, error bound.
pub struct Quantization<'a> {
    /// Full immutable selection, including entries already completed by this Writer.
    pub tensors: &'a [QuantizeTensor],
    pub calibration: Option<&'a Checkpoint>,
    /// Execute one component of the unchanged full selection. Not part of resume identity.
    pub component: Option<&'a str>,
    /// Conversion working buffers; the existing reader/Writer retain their own bounded I/O buffers.
    pub max_buffer_bytes: usize,
    /// Remaining encoded payload allowance, including every companion part, before deduplication.
    pub max_new_bytes: u64,
    pub max_relative_frobenius: Option<f64>,
    pub control: &'a ConversionControl,
}

/// One encoded tensor: bytes read and written, relative Frobenius error, measured stats, any fit.
#[derive(Debug, Serialize)]
pub struct QuantizedTensor {
    pub component: String,
    pub key: String,
    pub source_bytes_read: u64,
    pub new_bytes_written: u64,
    pub relative_frobenius: f64,
    pub measured: encode::QuantizationStats,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fit: Option<FitDetails>,
}

/// An SVDQ fit: the chosen alpha, residual stats, calibration errors, buffer bytes, workers, time.
#[derive(Debug, Serialize)]
pub struct FitDetails {
    pub strategy: String,
    pub alpha: f32,
    pub residual: encode::QuantizationStats,
    pub calibration_error: f64,
    pub plain_nvfp4_error: f64,
    pub calibration_bytes_read: u64,
    pub required_buffer_bytes: usize,
    /// The fit's workers (one per usable core) and its wall time.
    pub workers: usize,
    pub fit_seconds: f64,
}

/// What `Writer::quantize` did: identity, keys encoded and reused, bytes, saturation, worst error.
#[derive(Default, Debug, Serialize)]
pub struct QuantizationResult {
    pub identity: String,
    pub encoded_keys: usize,
    pub reused_keys: usize,
    pub source_bytes_read: u64,
    pub calibration_bytes_read: u64,
    pub required_buffer_bytes: usize,
    /// Logical newly encoded bytes, not physical store growth after deduplication.
    pub new_bytes_written: u64,
    pub saturated_elements: u64,
    pub worst_relative_frobenius: Option<f64>,
    pub tensors: Vec<QuantizedTensor>,
}

struct Pending<'a> {
    spec: &'a QuantizeTensor,
    component: Component,
    total_rows: usize,
    cols: usize,
    rows_per_chunk: usize,
    source: Source,
    row_source_bytes: u64,
    output_bytes: u64,
    parts: Vec<(String, Dtype, Vec<u64>)>,
    nvfp4: bool,
    /// The parts after the first wait in memory for it to stream (`Stream`): they fit the buffer
    /// budget beside the chunks. Otherwise in scratch files.
    later_in_memory: bool,
    error_fraction: f64,
    required_buffer_bytes: usize,
    fit: Option<fitting::PendingFit>,
}

enum Source {
    Plain {
        width: usize,
    },
    Rowwise {
        encoding: Encoding,
        weight: Dtype,
        scale: Dtype,
        scale_width: usize,
    },
}

fn source_layout(tensor: &crate::format::Tensor) -> Result<Source> {
    match &tensor.body {
        Body::Data(_) => Ok(Source::Plain {
            width: if tensor.dtype == Dtype::F32 { 4 } else { 2 },
        }),
        Body::Encoded { encoding, parts } => {
            if !matches!(encoding.scheme.as_str(), "fp8.rowwise" | "int8.rowwise")
                || !encoding.params.is_empty()
            {
                return fail(
                    Kind::Unsupported,
                    "quantization source needs plain floats or parameter-free fp8.rowwise/int8.rowwise",
                );
            }
            let metadata = parts
                .iter()
                .map(|part| {
                    Ok(crate::format::decode::PartMetadata {
                        role: &part.role,
                        dtype: &part.dtype,
                        shape: &part.shape,
                        len: usize::try_from(part.at().length)
                            .map_err(|_| invalid("source part exceeds address space"))?,
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            crate::format::decode::check_metadata(&Dtype::F32, &tensor.shape, encoding, &metadata)?;
            let weight = parts
                .iter()
                .find(|part| part.role == "weight")
                .expect("validated weight");
            let scale = parts
                .iter()
                .find(|part| part.role == "scale")
                .expect("validated scale");
            Ok(Source::Rowwise {
                encoding: encoding.clone(),
                weight: weight.dtype.clone(),
                scale: scale.dtype.clone(),
                scale_width: if scale.dtype == Dtype::F32 { 4 } else { 2 },
            })
        }
    }
}

/// The same complete numerical/source-reader implementation identity used by Writer resume.
/// Computed at build time (`build.rs`) so source files are never embedded in `.rodata`.
pub fn quantization_implementation() -> String {
    env!("TENSORFS_QUANTIZE_IMPL_HASH").to_owned()
}

fn invalid(detail: impl Into<String>) -> Failure {
    Failure {
        kind: Kind::Invalid,
        detail: detail.into(),
    }
}
fn checked(value: Option<u64>) -> Result<u64> {
    value.ok_or_else(|| invalid("quantization shape or byte count overflows"))
}

struct Prepared<'a> {
    pending: Vec<Pending<'a>>,
    identity: String,
    reused: usize,
    output_bytes: u64,
}

/// Preflight metadata for one selected key, independent of writer state.
#[derive(Serialize)]
pub struct PlannedTensor<'a> {
    pub spec: &'a QuantizeTensor,
    pub encoded_payload_bytes: u64,
    pub required_buffer_bytes: usize,
}

/// A fresh conversion preview. Only measure mode reads the selected weights.
pub struct Preview<'a> {
    pub identity: String,
    pub selected: Vec<PlannedTensor<'a>>,
    pub encoded_payload_bytes: u64,
    pub measurements: Vec<MeasuredTensor>,
}

pub struct MeasuredTensor {
    pub tensor: QuantizedTensor,
    pub largest_row_outlier: Option<RowOutlier>,
}

/// A large weight relative to its own output channel's RMS. This is a
/// diagnostic, not an estimate of sensitivity to quantization.
#[derive(Serialize)]
pub struct RowOutlier {
    pub row: usize,
    pub column: usize,
    pub amax: f64,
    pub rms: f64,
    pub peak_to_rms: f64,
}

fn observe_rows(best: &mut Option<RowOutlier>, start: usize, cols: usize, data: &[u8]) {
    for (i, bytes) in data.chunks_exact(cols * 4).enumerate() {
        let mut energy = 0.0;
        let mut amax = 0.0;
        let mut column = 0;
        for (j, raw) in bytes.as_chunks::<4>().0.iter().enumerate() {
            let v = f64::from(f32::from_le_bytes(*raw).abs());
            energy += v * v;
            if v > amax {
                amax = v;
                column = j;
            }
        }
        let rms = (energy / cols as f64).sqrt();
        if rms > 0.0
            && best
                .as_ref()
                .is_none_or(|peak| amax / rms > peak.peak_to_rms)
        {
            *best = Some(RowOutlier {
                row: start + i,
                column,
                amax,
                rms,
                peak_to_rms: amax / rms,
            });
        }
    }
}

/// Use the same preflight, producer, global NVFP4 maximum and tripwires as a
/// fresh conversion based on source. No Writer, journal, staging file or commit.
pub async fn preview_quantization<'a>(
    source: &Checkpoint,
    options: &Quantization<'a>,
    measure: bool,
) -> Result<Preview<'a>> {
    let prepared = Writer::prepare(None, source, options)?;
    let mut preview = Preview {
        identity: prepared.identity,
        encoded_payload_bytes: prepared.output_bytes,
        selected: Vec::with_capacity(prepared.pending.len()),
        measurements: Vec::new(),
    };
    for entry in prepared.pending {
        options.control.check()?;
        preview.selected.push(PlannedTensor {
            spec: entry.spec,
            encoded_payload_bytes: entry.output_bytes,
            required_buffer_bytes: entry.required_buffer_bytes,
        });
        if measure {
            preview
                .measurements
                .push(Writer::quantize_one(None, source, &entry, options).await?);
        }
    }
    Ok(preview)
}

impl Writer {
    fn prepare<'a>(
        mut writer: Option<&mut Self>,
        source: &Checkpoint,
        options: &Quantization<'a>,
    ) -> Result<Prepared<'a>> {
        if options.tensors.is_empty() || options.max_buffer_bytes == 0 {
            return fail(
                Kind::Invalid,
                "quantization needs a nonempty selection and explicit buffer bound",
            );
        }
        if options
            .max_relative_frobenius
            .is_some_and(|n| !n.is_finite() || n < 0.0)
        {
            return fail(
                Kind::Invalid,
                "relative Frobenius bound must be finite and nonnegative",
            );
        }
        options.control.check()?;
        if options.component.is_some_and(|component| {
            !options
                .tensors
                .iter()
                .any(|spec| spec.component == component)
        }) {
            return fail(
                Kind::Invalid,
                "quantization component filter is absent from the resolved selection",
            );
        }
        let mut names = BTreeSet::new();
        let mut pending = Vec::new();
        let mut output_bytes = 0u64;
        let mut input_bytes = 0u64;
        let mut reused = 0;
        for spec in options.tensors {
            let active = options
                .component
                .is_none_or(|component| spec.component == component);
            if !names.insert((spec.component.clone(), spec.key.clone())) {
                return fail(Kind::Invalid, "quantization selection repeats a tensor");
            }
            let component = source.component(&spec.component)?;
            let tensor = component
                .tensors()
                .iter()
                .find(|t| t.key == spec.key)
                .ok_or_else(|| {
                    invalid(format!(
                        "{}: no source tensor {:?}",
                        spec.component, spec.key
                    ))
                })?;
            if tensor.dtype != spec.source_dtype || tensor.shape != spec.shape {
                return fail(
                    Kind::Invalid,
                    "quantization source identity, dtype or shape differs from resolved selection",
                );
            }
            if !matches!(spec.source_dtype, Dtype::F16 | Dtype::BF16 | Dtype::F32) {
                return fail(
                    Kind::Unsupported,
                    "native quantization needs logical F16, BF16 or F32 source weights",
                );
            }
            let source = source_layout(tensor)?;
            if !matches!(spec.dtype, Dtype::F16 | Dtype::BF16 | Dtype::F32) {
                return fail(
                    Kind::Invalid,
                    "quantization output logical dtype must be floating point",
                );
            }
            let is_ggml = spec.strategy == encode::GGML_REF_STRATEGY
                && encode::ggml_written(&spec.encoding.scheme)
                    .is_some_and(|ty| spec.encoding == ty.encoding());
            let stacks = is_ggml || spec.encoding.scheme.ends_with(".convrot");
            let (lead, rows, cols): (&[u64], u64, u64) = match spec.shape.as_slice() {
                [rows, cols] => (&spec.shape[..1], *rows, *cols),
                [experts, out, cols] if stacks && *experts > 1 && *out > 1 => {
                    let total_rows = checked(experts.checked_mul(*out))?;
                    (&spec.shape[..2], total_rows, *cols)
                }
                _ => {
                    return fail(
                        Kind::Invalid,
                        "native quantization needs a rank-2 matrix or rank-3 GGML or ConvRot packed MoE tensor ([E>1, out>1, cols])",
                    );
                }
            };
            let rows_usize = usize::try_from(rows)
                .map_err(|_| invalid("quantization row count exceeds address space"))?;
            let cols_usize = usize::try_from(cols)
                .map_err(|_| invalid("quantization column count exceeds address space"))?;
            if spec.strategy == encode::SVDQ_FIT_STRATEGY {
                if spec.shape.len() != 2 {
                    return fail(Kind::Invalid, "SVDQ fitting requires a rank-2 matrix");
                }
                if writer.is_none() {
                    return fail(
                        Kind::Unsupported,
                        "SVDQ fitting requires a calibrated writer",
                    );
                }
                let fit = fitting::preflight(spec, options, active)?;
                let row_source_bytes = match &source {
                    Source::Plain { width } => checked(cols.checked_mul(*width as u64))?,
                    Source::Rowwise { scale_width, .. } => {
                        checked(cols.checked_add(*scale_width as u64))?
                    }
                };
                let parts = fitting::parts(rows, cols);
                let bytes = parts.iter().try_fold(0u64, |sum, (_, dtype, shape)| {
                    checked(sum.checked_add(checked(dtype.byte_len(shape))?))
                })?;
                if active && Self::already_written(writer.as_deref_mut(), spec)? {
                    reused += 1;
                } else if active {
                    output_bytes = checked(output_bytes.checked_add(bytes))?;
                    pending.push(Pending {
                        spec,
                        component: component.clone(),
                        total_rows: rows_usize,
                        cols: cols_usize,
                        rows_per_chunk: 1,
                        source,
                        row_source_bytes,
                        output_bytes: bytes,
                        parts,
                        nvfp4: false,
                        later_in_memory: false,
                        error_fraction: 0.25,
                        required_buffer_bytes: fit.required_buffer_bytes,
                        fit: Some(fit),
                    });
                }
                continue;
            }
            if spec.fit.is_some() {
                return fail(
                    Kind::Invalid,
                    "fit references require the explicit SVDQ fitting strategy",
                );
            }
            let ggml = (spec.strategy == encode::GGML_REF_STRATEGY)
                .then(|| encode::ggml_written(&spec.encoding.scheme))
                .flatten()
                .filter(|ty| spec.encoding == ty.encoding());
            let (nvfp4, block, error_fraction) = match (
                spec.encoding.scheme.as_str(),
                spec.strategy.as_str(),
            ) {
                // A tripwire for a broken producer, as a fraction of the tensor's amax. A block's
                // worst step is 2·amax/15 for q4_k (its 4 bits span a min to a max), amax/16 for
                // q5_0 and smaller for q5_1, q5_k, q6_k and q8_0; an element is off by at most
                // half a step, so each bound is twice the worst error or more.
                (_, encode::GGML_REF_STRATEGY) if ggml.is_some() => {
                    let ty = ggml.expect("matched");
                    (false, ty.block, if ty.name == "q4_k" { 0.25 } else { 0.125 })
                }
                ("int8.convrot", encode::CONVROT_STRATEGY)
                    if spec.encoding == Encoding::int8_convrot(256) =>
                {
                    (false, 256, 0.0625)
                }
                ("nvfp4", encode::MIN_SSE_STRATEGY)
                    if spec.encoding
                        == Encoding::nvfp4(
                            encode::GlobalScale::Multiply,
                            encode::NibbleOrder::LowFirst,
                            crate::format::ScaleLayout::RowMajor,
                        ) =>
                {
                    (true, 16, 0.25)
                }
                ("fp8.rowwise", encode::FP8_ROWWISE_STRATEGY)
                    if spec.encoding == Encoding::fp8_rowwise() =>
                {
                    (false, 1, 0.125)
                }
                ("w4a8.convrot", encode::W4A8_STRATEGY)
                    if spec.encoding == Encoding::w4a8_convrot(256) =>
                {
                    (false, 256, 0.5)
                }
                _ => {
                    return fail(
                        Kind::Unsupported,
                        "native quantization requires an exact supported encoding and numerical strategy",
                    );
                }
            };
            let w4a8 = spec.strategy == encode::W4A8_STRATEGY;
            let fp8 = spec.strategy == encode::FP8_ROWWISE_STRATEGY;
            if rows == 0 || cols == 0 || cols % block != 0 {
                return fail(
                    Kind::Invalid,
                    "quantization needs nonempty complete rows aligned to the encoding block",
                );
            }
            let source_bytes = checked(spec.source_dtype.byte_len(&spec.shape))?;
            usize::try_from(source_bytes)
                .map_err(|_| invalid("tensor shape exceeds this platform's address space"))?;
            // Source + F32 input + every encoded part coexist. ConvRot additionally owns
            // one F64 row; the fixed allowance covers block arithmetic/metadata scratch.
            let row_output = if let Some(ty) = ggml {
                checked((cols / ty.block).checked_mul(ty.size))?
            } else if nvfp4 || w4a8 {
                checked(
                    cols.checked_div(2)
                        .and_then(|n| n.checked_add(cols / 16))
                        .and_then(|n| n.checked_add(if w4a8 { 4 } else { 0 })),
                )?
            } else {
                checked(cols.checked_add(4))?
            };
            let (row_source_bytes, row_memory) = match &source {
                Source::Plain { width } => (
                    checked(cols.checked_mul(*width as u64))?,
                    checked(
                        cols.checked_mul(*width as u64 + 4)
                            .and_then(|n| n.checked_add(row_output)),
                    )?,
                ),
                Source::Rowwise { scale_width, .. } => {
                    let stored = checked(cols.checked_add(*scale_width as u64))?;
                    // The shared CPU plan holds I32 codes and F32 values together, then
                    // F32 values and serialized output together. Scales widen to F32.
                    let decoding = checked(
                        cols.checked_mul(9)
                            .and_then(|n| n.checked_add(*scale_width as u64 + 4)),
                    )?;
                    let encoding =
                        checked(cols.checked_mul(4).and_then(|n| n.checked_add(row_output)))?;
                    (stored, decoding.max(encoding))
                }
            };
            let source_bytes = checked(rows.checked_mul(row_source_bytes))?;
            let scratch = checked(
                (if nvfp4 || fp8 {
                    Some(0)
                } else {
                    cols.checked_mul(8)
                })
                .and_then(|n| n.checked_add(if w4a8 { cols / 2 } else { 0 }))
                .and_then(|n| n.checked_add(4096)),
            )?;
            let room = (options.max_buffer_bytes as u64).saturating_sub(scratch);
            let rows_per_chunk = (room / row_memory).min(rows);
            if rows_per_chunk == 0 && active {
                return fail(
                    Kind::Full,
                    "one complete quantization row exceeds max_buffer_bytes",
                );
            }
            let bytes = checked(rows.checked_mul(row_output).and_then(|n| {
                n.checked_add(if nvfp4 {
                    4
                } else if w4a8 {
                    64
                } else {
                    0
                })
            }))?;
            let with_lead = |tail: &[u64]| -> Vec<u64> { [lead, tail].concat() };
            let parts = if let Some(ty) = ggml {
                vec![("blocks".into(), Dtype::U8, with_lead(&[cols / ty.block, ty.size]))]
            } else if nvfp4 {
                vec![
                    ("weight".into(), Dtype::F4, spec.shape.clone()),
                    ("scale".into(), Dtype::F8_E4M3, with_lead(&[cols / 16])),
                    ("scale_2".into(), Dtype::F32, vec![]),
                ]
            } else if w4a8 {
                vec![
                    ("weight".into(), Dtype::I8, with_lead(&[cols / 2])),
                    ("group_scale".into(), Dtype::F8_E4M3, with_lead(&[cols / 16])),
                    ("scale".into(), Dtype::F32, lead.to_vec()),
                    ("codebook".into(), Dtype::F32, vec![16]),
                ]
            } else {
                vec![
                    (
                        "weight".into(),
                        if fp8 { Dtype::F8_E4M3 } else { Dtype::I8 },
                        spec.shape.clone(),
                    ),
                    ("scale".into(), Dtype::F32, lead.to_vec()),
                ]
            };
            let later = parts.iter().skip(1).try_fold(0u64, |sum, (_, dtype, shape)| {
                checked(sum.checked_add(checked(dtype.byte_len(shape))?))
            })?;
            let chunks = scratch + rows_per_chunk * row_memory;
            let later_in_memory = chunks.saturating_add(later) <= options.max_buffer_bytes as u64;
            if active && Self::already_written(writer.as_deref_mut(), spec)? {
                reused += 1;
            } else if active {
                output_bytes = checked(output_bytes.checked_add(bytes))?;
                input_bytes = checked(input_bytes.checked_add(checked(
                    source_bytes.checked_mul(if nvfp4 { 2 } else { 1 }),
                )?))?;
                pending.push(Pending {
                    spec,
                    component: component.clone(),
                    total_rows: rows_usize,
                    cols: cols_usize,
                    rows_per_chunk: rows_per_chunk as usize,
                    source,
                    row_source_bytes,
                    output_bytes: bytes,
                    parts,
                    nvfp4,
                    later_in_memory,
                    error_fraction,
                    required_buffer_bytes: (chunks + if later_in_memory { later } else { 0 })
                        as usize,
                    fit: None,
                });
            }
        }
        if output_bytes > options.max_new_bytes {
            return fail(
                Kind::Full,
                format!(
                    "quantization needs {output_bytes} encoded bytes, allowance is {}",
                    options.max_new_bytes
                ),
            );
        }
        let identity = crate::sha256::hex_digest(
            &serde_json::to_vec(&(
                "tensorfs-quantization/1",
                quantization_implementation(),
                source.id(),
                options.calibration.map(Checkpoint::id),
                writer.as_deref().map_or(Some(source.id()), Self::base_id),
                options.tensors,
                options.max_relative_frobenius,
            ))
            .map_err(|e| invalid(e.to_string()))?,
        );
        if let Some(writer) = writer {
            writer.bind_quantization(&identity, &names.into_iter().collect::<Vec<_>>())?;
        }
        Ok(Prepared {
            pending,
            identity,
            reused,
            output_bytes,
        })
    }

    fn already_written(writer: Option<&mut Self>, spec: &QuantizeTensor) -> Result<bool> {
        let Some(writer) = writer else {
            return Ok(false);
        };
        writer.component_writer(&spec.component)?;
        writer.has(&spec.component, &spec.key)
    }

    /// Encode a full resolved selection. Entries publish one at a time after acceptance;
    /// this never commits the checkpoint. Cancellation is observed between bounded reads
    /// and writes, not a promise to interrupt a blocked filesystem syscall.
    pub async fn quantize(
        &mut self,
        source: &Checkpoint,
        options: &Quantization<'_>,
    ) -> Result<QuantizationResult> {
        let Prepared {
            pending,
            identity,
            reused,
            ..
        } = Self::prepare(Some(self), source, options)?;
        let mut result = QuantizationResult {
            identity,
            reused_keys: reused,
            worst_relative_frobenius: (reused == 0).then_some(0.0),
            ..Default::default()
        };
        for pending in pending {
            options.control.check()?;
            let row = if pending.fit.is_some() {
                self.quantize_fit(source, &pending, options).await?
            } else {
                Self::quantize_one(Some(self), source, &pending, options)
                    .await?
                    .tensor
            };
            result.encoded_keys += 1;
            result.source_bytes_read += row.source_bytes_read;
            result.new_bytes_written += row.new_bytes_written;
            result.required_buffer_bytes = result
                .required_buffer_bytes
                .max(pending.required_buffer_bytes);
            result.calibration_bytes_read +=
                row.fit.as_ref().map_or(0, |fit| fit.calibration_bytes_read);
            result.saturated_elements += row.measured.saturated;
            if let Some(worst) = &mut result.worst_relative_frobenius {
                *worst = worst.max(row.relative_frobenius);
            }
            result.tensors.push(row);
        }
        Ok(result)
    }

    /// One tensor, encoded chunk by chunk as the put reads it: the first part streams straight into
    /// the put, each later one waits for it to end (`Stream`). The tripwire is judged before the
    /// first part's last bytes go, so a lane that trips records nothing.
    async fn quantize_one(
        mut writer: Option<&mut Self>,
        source: &Checkpoint,
        pending: &Pending<'_>,
        options: &Quantization<'_>,
    ) -> Result<MeasuredTensor> {
        let spec = pending.spec;
        let rows = pending.total_rows;
        let reader = float_reader(source, pending);
        reader.fetch(options.control).await?;
        let mut read_bytes = 0u64;
        let mut maximum = 0.0f64;
        if pending.nvfp4 {
            for start in (0..rows).step_by(pending.rows_per_chunk) {
                let count = pending.rows_per_chunk.min(rows - start);
                let values = reader.read_local(start, count, options.control)?;
                read_bytes += count as u64 * pending.row_source_bytes;
                for raw in values.as_chunks::<4>().0 {
                    let value = f32::from_le_bytes(*raw);
                    if !value.is_finite() {
                        return fail(
                            Kind::Decode,
                            "quantization source contains nonfinite values",
                        );
                    }
                    maximum = maximum.max(f64::from(value.abs()));
                }
            }
        }
        let later = if let Some(writer) = writer.as_deref_mut() {
            pending
                .parts
                .iter()
                .skip(1)
                .map(|_| match pending.later_in_memory {
                    true => Ok(Staged::Memory(std::io::Cursor::new(Vec::new()))),
                    false => writer.scratch().map(Staged::File),
                })
                .collect::<Result<Vec<_>>>()?
        } else {
            Vec::new()
        };
        let stream = RefCell::new(Stream {
            reader,
            pending,
            control: options.control,
            limit: options.max_relative_frobenius,
            maximum,
            next: 0,
            head: Vec::new(),
            at: 0,
            head_bytes: 0,
            later,
            rewound: vec![false; pending.parts.len() - 1],
            measured: encode::QuantizationStats::default(),
            relative: 0.0,
            read_bytes,
            done: false,
            failed: None,
        });
        let writing = writer.is_some();
        let mut largest_row_outlier = None;
        let stream = if let Some(writer) = writer {
            let mut readers: Vec<_> = (0..pending.parts.len())
                .map(|index| PartReader {
                    stream: &stream,
                    index,
                })
                .collect();
            let parts = readers
                .iter_mut()
                .zip(&pending.parts)
                .map(|(reader, (role, dtype, shape))| PartData {
                    role: role.clone(),
                    dtype: dtype.clone(),
                    shape: shape.clone(),
                    data: reader,
                })
                .collect();
            let written = writer.component_writer(&spec.component)?.put_encoded(
                &spec.key,
                spec.dtype.clone(),
                &spec.shape,
                spec.encoding.clone(),
                parts,
            );
            drop(readers);
            let mut stream = stream.into_inner();
            if let Some(failure) = stream.failed.take() {
                return Err(failure);
            }
            if written.is_err() {
                options.control.check()?;
            }
            written?;
            if !stream.done {
                return fail(
                    Kind::Integrity,
                    "the put ended before the encoded tensor did",
                );
            }
            options
                .control
                .written_tensors
                .fetch_add(1, Ordering::Release);
            stream
        } else {
            let mut stream = stream.into_inner();
            while stream.next < rows {
                stream.chunk(|start, cols, data| {
                    observe_rows(&mut largest_row_outlier, start, cols, data)
                })?;
                stream.head = Vec::new();
            }
            stream
        };
        let tensor = QuantizedTensor {
            component: spec.component.clone(),
            key: spec.key.clone(),
            source_bytes_read: stream.read_bytes,
            new_bytes_written: if writing { pending.output_bytes } else { 0 },
            relative_frobenius: stream.relative,
            measured: stream.measured,
            fit: None,
        };
        Ok(MeasuredTensor {
            tensor,
            largest_row_outlier,
        })
    }
}

/// A tensor's encoding as its put reads it. The first part is produced a chunk of rows at a time
/// while the put reads it; the later parts (scales, codebooks: an eighth of the first or less)
/// gather beside it and are read once it ends, from memory where the buffer budget holds them
/// (`Pending::later_in_memory`), else from scratch files.
struct Stream<'s, 'a> {
    reader: FloatReader<'s>,
    pending: &'s Pending<'a>,
    control: &'s ConversionControl,
    limit: Option<f64>,
    maximum: f64,
    next: usize,
    head: Vec<u8>,
    at: usize,
    head_bytes: u64,
    later: Vec<Staged>,
    rewound: Vec<bool>,
    measured: encode::QuantizationStats,
    relative: f64,
    read_bytes: u64,
    done: bool,
    failed: Option<Failure>,
}

impl Stream<'_, '_> {
    /// The first part's next bytes, encoding the next chunk when these ran out; 0 at its end.
    fn head(&mut self, into: &mut [u8]) -> Result<usize> {
        while self.at == self.head.len() {
            if self.next == self.pending.total_rows {
                let (_, dtype, shape) = &self.pending.parts[0];
                if Some(self.head_bytes) != dtype.byte_len(shape) {
                    return fail(Kind::Integrity, "quantizer emitted a different part length");
                }
                self.done = true;
                return Ok(0);
            }
            self.chunk(|_, _, _| {})?;
        }
        let n = into.len().min(self.head.len() - self.at);
        into[..n].copy_from_slice(&self.head[self.at..self.at + n]);
        self.at += n;
        Ok(n)
    }

    /// Later part `index`'s bytes, once the first part has ended.
    fn later(&mut self, index: usize, into: &mut [u8]) -> Result<usize> {
        if !self.done {
            return fail(Kind::Integrity, "a later part was read before the first ended");
        }
        let io = self.later[index].io();
        if !self.rewound[index] {
            let (_, dtype, shape) = &self.pending.parts[index + 1];
            let length = io
                .seek(SeekFrom::End(0))
                .map_err(|e| super::io_failure("quantization staging", e))?;
            if Some(length) != dtype.byte_len(shape) {
                return fail(Kind::Integrity, "quantizer emitted a different part length");
            }
            io.seek(SeekFrom::Start(0))
                .map_err(|e| super::io_failure("quantization staging", e))?;
            self.rewound[index] = true;
        }
        io.read(into)
            .map_err(|e| super::io_failure("quantization staging", e))
    }

    fn chunk(&mut self, observe: impl FnOnce(usize, usize, &[u8])) -> Result<()> {
        let pending = self.pending;
        let spec = pending.spec;
        let (rows, cols) = (pending.total_rows, pending.cols);
        let lead_dims = spec.shape.len() - 1;
        let start = self.next;
        let count = pending.rows_per_chunk.min(rows - start);
        let values = self.reader.read_local(start, count, self.control)?;
        observe(start, cols, &values);
        self.read_bytes += count as u64 * pending.row_source_bytes;
        let encoded = encode_rows(spec, &values, cols, pending.nvfp4.then_some(self.maximum))?;
        if encoded.parts.len() != pending.parts.len() {
            return fail(Kind::Integrity, "quantizer changed its resolved part count");
        }
        self.measured.merge(&encoded.stats);
        let mut head = Vec::new();
        for (index, part) in encoded.parts.into_iter().enumerate() {
            let (role, dtype, geometry) = &pending.parts[index];
            let shared = geometry.is_empty() || role == "codebook";
            let expected = if shared {
                geometry.clone()
            } else {
                let mut exp = Vec::with_capacity(1 + geometry.len().saturating_sub(lead_dims));
                exp.push(count as u64);
                exp.extend_from_slice(&geometry[lead_dims..]);
                exp
            };
            if part.role != *role || part.dtype != *dtype || part.shape != expected {
                return fail(
                    Kind::Integrity,
                    "quantizer changed its resolved part geometry",
                );
            }
            if index == 0 {
                head = part.bytes;
            } else if !self.later.is_empty() && (!shared || start == 0) {
                self.later[index - 1]
                    .io()
                    .write_all(&part.bytes)
                    .map_err(|e| super::io_failure("quantization staging", e))?;
            }
        }
        self.next = start + count;
        if self.next == rows {
            self.tripwire()?;
        }
        self.head_bytes += head.len() as u64;
        (self.head, self.at) = (head, 0);
        Ok(())
    }

    /// A broken producer's tripwire, over the whole tensor, before its last bytes go.
    fn tripwire(&mut self) -> Result<()> {
        let measured = &self.measured;
        self.relative = if measured.energy > 0.0 {
            (measured.sse / measured.energy).sqrt()
        } else {
            0.0
        };
        let bound = measured.amax * self.pending.error_fraction;
        if !measured.max_abs_error.is_finite()
            || measured.max_abs_error > bound
            || !self.relative.is_finite()
            || self.limit.is_some_and(|limit| self.relative > limit)
        {
            let spec = self.pending.spec;
            return fail(
                Kind::Decode,
                format!(
                    "quantization_tripwire: {}.{} max error {}, bound {bound}, relative Frobenius {}",
                    spec.component, spec.key, measured.max_abs_error, self.relative
                ),
            );
        }
        Ok(())
    }
}

/// Rows in F32, encoded on all cores. No row depends on another, so the bytes are those of one core. A core gets 64 rows or more: beside
/// them the one row of scratch that each needs is little.
fn encode_rows(spec: &QuantizeTensor, values: &[u8], cols: usize, amax: Option<f64>) -> Result<encode::Quantized> {
    let row = cols * 4;
    let amax = amax.map(f64::to_le_bytes);
    let some = |values: &[u8]| {
        let shape = [(values.len() / row) as u64, cols as u64];
        let mut arrays = BTreeMap::from([("values", PartBytes { dtype: &Dtype::F32, shape: &shape, bytes: values })]);
        if let Some(amax) = &amax {
            arrays.insert("tensor_amax", PartBytes { dtype: &Dtype::F64, shape: &[], bytes: amax });
        }
        encode::quantize_measured(&encode::Input { dtype: &spec.dtype, shape: &shape, encoding: &spec.encoding, arrays: &arrays }, &spec.strategy)
    };
    let rows = values.len() / row;
    let cores = std::thread::available_parallelism().map_or(1, usize::from).min(rows / 64).max(1);
    let mut done = std::thread::scope(|scope| {
        let parts: Vec<_> = values.chunks(rows.div_ceil(cores) * row).map(|part| scope.spawn(|| some(part))).collect();
        parts.into_iter().map(|part| part.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic))).collect::<Vec<_>>()
    })
    .into_iter();
    let mut all = done.next().ok_or_else(|| invalid("no rows to quantize"))??;
    for next in done {
        let next = next?;
        all.stats.merge(&next.stats);
        for (to, part) in all.parts.iter_mut().zip(next.parts) {
            if !part.shape.is_empty() && part.role != "codebook" {
                to.shape[0] += part.shape[0];
                to.bytes.extend(part.bytes);
            }
        }
    }
    Ok(all)
}

/// One part of a `Stream` as the put reads it; a failure is kept for the put's caller to return.
struct PartReader<'r, 's, 'a> {
    stream: &'r RefCell<Stream<'s, 'a>>,
    index: usize,
}

impl Read for PartReader<'_, '_, '_> {
    fn read(&mut self, into: &mut [u8]) -> std::io::Result<usize> {
        let mut stream = self.stream.borrow_mut();
        let read = stream.control.check().and_then(|()| match self.index {
            0 => stream.head(into),
            index => stream.later(index - 1, into),
        });
        match read {
            Ok(read) => {
                stream
                    .control
                    .written_bytes
                    .fetch_add(read as u64, Ordering::Release);
                Ok(read)
            }
            Err(failure) => {
                let error = std::io::Error::other(failure.clone());
                stream.failed.get_or_insert(failure);
                Err(error)
            }
        }
    }
}

fn float_reader<'s>(source: &'s Checkpoint, pending: &'s Pending<'_>) -> FloatReader<'s> {
    FloatReader {
        checkpoint: source,
        component: &pending.component,
        component_name: &pending.spec.component,
        key: &pending.spec.key,
        dtype: &pending.spec.source_dtype,
        layout: &pending.source,
        columns: pending.cols,
    }
}

/// Shared bounded F32 source windows for normalization and encoded quantization.
struct FloatReader<'a> {
    checkpoint: &'a Checkpoint,
    component: &'a Component,
    component_name: &'a str,
    key: &'a str,
    dtype: &'a Dtype,
    layout: &'a Source,
    columns: usize,
}

impl FloatReader<'_> {
    /// The stored parts `count` rows from `start` come from: each role, offset and length.
    fn ranges(&self, start: usize, count: usize) -> Vec<(Option<&'static str>, u64, usize)> {
        let cols = self.columns;
        match self.layout {
            Source::Plain { width } => {
                vec![(None, (start * cols * width) as u64, count * cols * width)]
            }
            Source::Rowwise { scale_width, .. } => vec![
                (Some("weight"), (start * cols) as u64, count * cols),
                (
                    Some("scale"),
                    (start * scale_width) as u64,
                    count * scale_width,
                ),
            ],
        }
    }

    /// Every stored byte of the tensor local, for `read_local`.
    async fn fetch(&self, control: &ConversionControl) -> Result<()> {
        for (role, _, _) in self.ranges(0, 0) {
            fetch_part(self.checkpoint, self.component_name, self.key, role, None, control)
                .await?;
        }
        Ok(())
    }

    async fn read(
        &self,
        start: usize,
        count: usize,
        control: &ConversionControl,
    ) -> Result<Vec<u8>> {
        for (role, offset, length) in self.ranges(start, count) {
            let range = Some(offset..offset + length as u64);
            fetch_part(self.checkpoint, self.component_name, self.key, role, range, control)
                .await?;
        }
        self.read_local(start, count, control)
    }

    /// `count` rows from `start` as F32, from stored bytes already local.
    fn read_local(
        &self,
        start: usize,
        count: usize,
        control: &ConversionControl,
    ) -> Result<Vec<u8>> {
        control.check()?;
        let cols = self.columns;
        let mut stored = self
            .ranges(start, count)
            .into_iter()
            .map(|(role, offset, length)| {
                local_part(self.component, self.key, role, offset, length, control)
            })
            .collect::<Result<Vec<_>>>()?
            .into_iter();
        match self.layout {
            Source::Plain { .. } => {
                let bytes = stored.next().expect("a plain tensor's one part");
                if *self.dtype == Dtype::F32 {
                    return Ok(bytes);
                }
                let mut values = Vec::new();
                values
                    .try_reserve_exact(count * cols * 4)
                    .map_err(|_| Failure {
                        kind: Kind::Full,
                        detail: "quantization decode allocation failed".into(),
                    })?;
                for raw in bytes.as_chunks::<2>().0 {
                    let bits = u16::from_le_bytes(*raw);
                    let value = if *self.dtype == Dtype::BF16 {
                        crate::format::decode::elem::bf16(bits)
                    } else {
                        crate::format::decode::elem::f16(bits)
                    };
                    values.extend_from_slice(&value.to_le_bytes());
                }
                Ok(values)
            }
            Source::Rowwise {
                encoding,
                weight,
                scale,
                ..
            } => {
                let codes = stored.next().expect("the weight part");
                let scales = stored.next().expect("the scale part");
                let shape = [count as u64, cols as u64];
                let scale_shape = [count as u64];
                let parts = BTreeMap::from([
                    (
                        "weight",
                        PartBytes {
                            dtype: weight,
                            shape: &shape,
                            bytes: &codes,
                        },
                    ),
                    (
                        "scale",
                        PartBytes {
                            dtype: scale,
                            shape: &scale_shape,
                            bytes: &scales,
                        },
                    ),
                ]);
                // The source's logical BF16/F16 dtype is metadata, not an extra rounding
                // boundary: Runtime's model-values contract reconstructs directly into F32.
                Ok(crate::format::decode::decode(
                    &Dtype::F32,
                    &shape,
                    encoding,
                    &parts,
                )?)
            }
        }
    }
}

/// A stored part's bytes (`range`, or all of them) made local.
async fn fetch_part(
    source: &Checkpoint,
    component_name: &str,
    key: &str,
    role: Option<&str>,
    range: Option<std::ops::Range<u64>>,
    control: &ConversionControl,
) -> Result<()> {
    control.check()?;
    let wanted = Download {
        selection: Selection::Part {
            component: component_name.to_owned(),
            key: key.to_owned(),
            role: role.map(str::to_owned),
            range,
        },
        ..Default::default()
    };
    tokio::select! {
        fetched = source.download(&wanted) => { fetched?; }
        () = control.cancelled() => { control.check()?; }
    }
    control.check()
}

/// `length` stored bytes of a local part from `offset`.
fn local_part(
    component: &Component,
    key: &str,
    role: Option<&str>,
    offset: u64,
    length: usize,
    control: &ConversionControl,
) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(length).map_err(|_| Failure {
        kind: Kind::Full,
        detail: "quantization read allocation failed".into(),
    })?;
    bytes.resize(length, 0u8);
    component.read_into(
        key,
        &mut bytes,
        &ReadInto {
            offset,
            role,
            ..Default::default()
        },
    )?;
    control
        .read_bytes
        .fetch_add(length as u64, Ordering::Release);
    control.check()?;
    Ok(bytes)
}

/// A later encoded part while the first streams into the put: memory, or a scratch file.
enum Staged {
    File(crate::writer::Scratch),
    Memory(std::io::Cursor<Vec<u8>>),
}
trait Stage: Read + Write + Seek {}
impl<T: Read + Write + Seek> Stage for T {}
impl Staged {
    fn io(&mut self) -> &mut dyn Stage {
        match self {
            Staged::File(scratch) => scratch,
            Staged::Memory(bytes) => bytes,
        }
    }
}

struct CheckedRead<'a> {
    source: &'a mut dyn Stage,
    control: &'a ConversionControl,
}
impl Read for CheckedRead<'_> {
    fn read(&mut self, into: &mut [u8]) -> std::io::Result<usize> {
        self.control.check().map_err(std::io::Error::other)?;
        let read = self.source.read(into)?;
        self.control
            .written_bytes
            .fetch_add(read as u64, Ordering::Release);
        Ok(read)
    }
}

#[cfg(test)]
mod tests {
    use super::quantization_implementation;
    use crate::format::encode;


    #[test]
    fn rows_encoded_on_all_cores_are_those_of_one() {
        let (rows, cols) = (300_usize, 512_usize);
        let values: Vec<u8> = (0..rows * cols).flat_map(|i| ((i as f32 * 0.37).sin() * (1.0 + (i / cols) as f32 * 0.01)).to_le_bytes()).collect();
        let shape = [rows as u64, cols as u64];
        for name in ["int8.convrot", "w4a8.convrot", "fp8.rowwise", "nvfp4", "ggml.q8_0", "ggml.q4_k"] {
            let scheme = crate::quantize::SchemeSpec::parse(name).unwrap();
            let spec = super::QuantizeTensor {
                component: "m".into(),
                key: "w".into(),
                source_dtype: super::Dtype::F32,
                shape: shape.to_vec(),
                dtype: super::Dtype::BF16,
                encoding: scheme.encoding.clone(),
                strategy: scheme.strategy.to_owned(),
                fit: None,
            };
            let amax = 4.0_f64;
            let bytes = amax.to_le_bytes();
            let part = |dtype, shape, bytes| super::PartBytes { dtype, shape, bytes };
            let mut arrays = std::collections::BTreeMap::from([("values", part(&super::Dtype::F32, &shape[..], &values[..]))]);
            if name == "nvfp4" {
                arrays.insert("tensor_amax", part(&super::Dtype::F64, &[], &bytes));
            }
            let input = encode::Input { dtype: &spec.dtype, shape: &shape, encoding: &spec.encoding, arrays: &arrays };
            let one = encode::quantize_measured(&input, &spec.strategy).unwrap();
            let all = super::encode_rows(&spec, &values, cols, (name == "nvfp4").then_some(amax)).unwrap();
            assert!(one.parts == all.parts, "{name}");
            assert!((one.stats.sse - all.stats.sse).abs() <= 1e-9 * one.stats.sse, "{name}");
        }
    }
    #[test]
    fn rows_encoded_on_all_cores_are_those_of_one() {
        let (rows, cols) = (300_usize, 512_usize);
        let values: Vec<u8> = (0..rows * cols).flat_map(|i| ((i as f32 * 0.37).sin() * (1.0 + (i / cols) as f32 * 0.01)).to_le_bytes()).collect();
        let shape = [rows as u64, cols as u64];
        for name in ["int8.convrot", "w4a8.convrot", "fp8.rowwise", "nvfp4", "ggml.q8_0", "ggml.q4_k"] {
            let scheme = crate::quantize::SchemeSpec::parse(name).unwrap();
            let spec = super::QuantizeTensor {
                component: "m".into(),
                key: "w".into(),
                source_dtype: super::Dtype::F32,
                shape: shape.to_vec(),
                dtype: super::Dtype::BF16,
                encoding: scheme.encoding.clone(),
                strategy: scheme.strategy.to_owned(),
                fit: None,
            };
            let amax = 4.0_f64;
            let bytes = amax.to_le_bytes();
            let part = |dtype, shape, bytes| super::PartBytes { dtype, shape, bytes };
            let mut arrays = std::collections::BTreeMap::from([("values", part(&super::Dtype::F32, &shape[..], &values[..]))]);
            if name == "nvfp4" {
                arrays.insert("tensor_amax", part(&super::Dtype::F64, &[], &bytes));
            }
            let input = encode::Input { dtype: &spec.dtype, shape: &shape, encoding: &spec.encoding, arrays: &arrays };
            let one = encode::quantize_measured(&input, &spec.strategy).unwrap();
            let all = super::encode_rows(&spec, &values, cols, (name == "nvfp4").then_some(amax)).unwrap();
            assert!(one.parts == all.parts, "{name}");
            assert!((one.stats.sse - all.stats.sse).abs() <= 1e-9 * one.stats.sse, "{name}");
        }
    }
    #[test]
    fn build_time_quantization_implementation_hash_matches_sha256() {
        let got = quantization_implementation();
        assert_eq!(got.len(), 64);
        assert!(got.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')));

        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let mut expected = crate::sha256::Sha256::new();
        expected.update(encode::implementation().as_bytes());
        for rel in [
            "src/session/quantize.rs",
            "src/session/quantize_fit.rs",
            "src/session/quantize_bf16.rs",
            "src/session/writer.rs",
            "src/writer.rs",
            "../cozytensors/src/format/decode/elem.rs",
            "../cozytensors/src/format/decode/mod.rs",
            "../cozytensors/src/format/decode/plan.rs",
            "../cozytensors/src/format/decode/fp8.rs",
            "../cozytensors/src/format/decode/int8.rs",
            "../cozytensors/src/format/decode/affine.rs",
            "../cozytensors/src/format/decode/grid.rs",
        ] {
            let bytes = std::fs::read(root.join(rel)).unwrap();
            expected.update(&(bytes.len() as u64).to_le_bytes());
            expected.update(&bytes);
        }
        assert_eq!(got, crate::sha256::hex(&expected.finish()));
    }

    #[test]
    fn rank3_packed_moe_experts_quantize_and_decode_roundtrip_and_sensitive_ggml_excludes_hold() {
        // cr-672 [P1-4]: Quantizing rank-3 packed MoE expert tensors `[E, out, in]` must produce
        // `[E, out, in / block, block_bytes]` `blocks` parts passing `cozytensors::decode`, while
        // `GGML_DEFAULT_EXCLUDES` keeps sensitive rank-2 tensors (`token_embd`, `output`/`lm_head`,
        // `ssm_beta`/`ssm_alpha`/`ssm_ba`, `hc_*`, `indexer.*`, `ple_*`, `per_layer_token_embd`)
        // plain without excluding `attn_output.weight`!
        use crate::format::{Body, ClassRef, Dtype};
        use crate::quantize::{SchemeSpec, SelectionOptions, select_tensors};
        use crate::{Client, Config, ConversionControl, Open, Quantization, WriterOptions, open_writer};

        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let dir = tempfile::tempdir().unwrap();
            let client = Client::new(Config {
                cache_dir: dir.path().join("store"),
                ..Config::from_env()
            })
            .unwrap();

            let (experts, out_dim, in_dim) = (4usize, 6usize, 256usize);
            let mut moe_vals = vec![0.0_f32; experts * out_dim * in_dim];
            for e in 0..experts {
                for r in 0..out_dim {
                    for c in 0..in_dim {
                        // Give each expert a distinct amplitude & phase so slice-order bugs fail loudly.
                        let idx = (e * out_dim + r) * in_dim + c;
                        moe_vals[idx] = ((e as f32 + 1.0) * 0.25)
                            * (((r * 13 + c * 7 + e * 3) as f32) * 0.03).sin();
                    }
                }
            }
            let moe_bytes: Vec<u8> = moe_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            let plain_mat: Vec<u8> = (0..4 * 256)
                .flat_map(|i| (((i % 19) as f32 - 9.0) * 0.05).to_le_bytes())
                .collect();

            let sensitive_keys = [
                "token_embd.weight",
                "model.embed_tokens.weight",
                "output.weight",
                "lm_head.weight",
                "blk.0.ssm_beta.weight",
                "blk.0.ssm_alpha.weight",
                "blk.0.ssm_ba.weight",
                "blk.0.hc_attn_down_inject.weight",
                "blk.0.hc_ffn.up.weight",
                "output_hc_down.weight",
                "blk.3.indexer.q_proj.weight",
                "blk.3.indexer.k_proj.weight",
                "blk.1.ple_key.weight",
                "blk.1.ple_value.weight",
                "blk.1.ple.key.weight",
                "per_layer_token_embd.weight",
                "model.embed_tokens_per_layer.weight",
            ];

            let src_id = {
                let mut w = open_writer(
                    &client,
                    WriterOptions {
                        model_id: Some("local/qwen4-moe-test"),
                        lane: Some("f32"),
                        ..WriterOptions::default()
                    },
                )
                .unwrap();
                {
                    let mut comp = w
                        .component(
                            "model",
                            ClassRef::new("cozy", "1", "Qwen4ExpForCausalLM"),
                            Default::default(),
                            None,
                        )
                        .unwrap();
                    comp.set_arch("cozy.qwen4.lm/1").unwrap();
                    comp.put(
                        "blk.0.ffn_gate_exps.weight",
                        Dtype::F32,
                        &[experts as u64, out_dim as u64, in_dim as u64],
                        &mut moe_bytes.as_slice(),
                    )
                    .unwrap();
                    comp.put(
                        "blk.3.attn_output.weight",
                        Dtype::F32,
                        &[4, 256],
                        &mut plain_mat.as_slice(),
                    )
                    .unwrap();
                    for key in sensitive_keys {
                        comp.put(key, Dtype::F32, &[4, 256], &mut plain_mat.as_slice())
                            .unwrap();
                    }
                }
                w.commit().await.unwrap()
            };

            let source = client
                .open(
                    &src_id.id().id(),
                    &Open {
                        gpus: Some(vec![]),
                        local_files_only: true,
                        lazy: true,
                        ..Open::default()
                    },
                )
                .await
                .unwrap();

            let [e, o, i] = [experts, out_dim, in_dim].map(|n| n as u64);
            let named: &[&str] = &["model.blk.0.ffn_gate_exps.weight", "model.blk.3.attn_output.weight"];
            for (scheme_name, includes, stored, max_rel_err) in [
                ("ggml.q8_0", &[][..], ("blocks", vec![e, o, i / 32, 34]), 0.02f64),
                ("ggml.q4_k", &[][..], ("blocks", vec![e, o, i / 256, 144]), 0.12),
                ("int8.convrot", named, ("weight", vec![e, o, i]), 0.02),
                ("w4a8.convrot", named, ("weight", vec![e, o, i / 2]), 0.12),
            ] {
                let scheme = SchemeSpec::parse(scheme_name).unwrap();
                let selected = select_tensors(
                    &source,
                    &SelectionOptions {
                        default_scheme: &scheme,
                        overrides: &[],
                        components: &["model"],
                        includes,
                        excludes: &[],
                        output_precision: "preserve",
                        strict_includes: false,
                        always_apply_scheme_default_excludes: true,
                        require_all_components: true,
                    },
                )
                .unwrap();
                let keys: Vec<&str> = selected.tensors.iter().map(|t| t.key.as_str()).collect();
                assert_eq!(
                    keys,
                    vec!["blk.0.ffn_gate_exps.weight", "blk.3.attn_output.weight"],
                    "{scheme_name}: must select rank-3 MoE & attn_output while excluding all sensitive keys"
                );

                let mut w = open_writer(
                    &client,
                    WriterOptions {
                        base: Some(&source),
                        model_id: Some("local/qwen4-moe-test"),
                        lane: Some(scheme.default_lane),
                        ..WriterOptions::default()
                    },
                )
                .unwrap();
                let res = w
                    .quantize(
                        &source,
                        &Quantization {
                            tensors: &selected.tensors,
                            calibration: None,
                            component: None,
                            max_buffer_bytes: 1 << 20,
                            max_new_bytes: u64::MAX,
                            max_relative_frobenius: Some(max_rel_err),
                            control: &ConversionControl::default(),
                        },
                    )
                    .await
                    .unwrap();
                assert_eq!(res.encoded_keys, 2);
                let out_id = w.commit().await.unwrap();
                let quantized = client
                    .open(
                        &out_id.id().id(),
                        &Open {
                            gpus: Some(vec![]),
                            local_files_only: true,
                            lazy: true,
                            ..Open::default()
                        },
                    )
                    .await
                    .unwrap();
                let comp = quantized.component("model").unwrap();
                let t = comp
                    .tensors()
                    .iter()
                    .find(|t| t.key == "blk.0.ffn_gate_exps.weight")
                    .unwrap();
                assert_eq!(t.shape, vec![experts as u64, out_dim as u64, in_dim as u64]);
                match &t.body {
                    Body::Encoded { encoding, parts } => {
                        assert_eq!(encoding.scheme, scheme_name);
                        assert_eq!((parts[0].role.as_str(), &parts[0].shape), (stored.0, &stored.1));
                    }
                    Body::Data(_) => panic!("expected encoded rank-3 MoE tensor"),
                }
                // Decode round-trip through TensorFS / cozytensors::decode verifies every expert slice!
                let decoded_bytes = comp.read_decoded("blk.0.ffn_gate_exps.weight").unwrap();
                let decoded: Vec<f32> = decoded_bytes
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                assert_eq!(decoded.len(), moe_vals.len());
                let (mut sse, mut energy) = (0.0f64, 0.0f64);
                for (&a, &b) in moe_vals.iter().zip(&decoded) {
                    let diff = f64::from(a - b);
                    sse += diff * diff;
                    energy += f64::from(a) * f64::from(a);
                }
                let rel_err = (sse / energy).sqrt();
                assert!(
                    rel_err < max_rel_err,
                    "{scheme_name}: decoded rank-3 MoE relative Frobenius {rel_err} >= {max_rel_err}"
                );
                // Every sensitive tensor stayed plain Body::Data.
                for key in sensitive_keys {
                    let st = comp.tensors().iter().find(|t| t.key == key).unwrap();
                    assert!(
                        matches!(st.body, Body::Data(_)),
                        "{scheme_name}: sensitive key {key} must stay plain"
                    );
                }
            }

            // P1-A: Explicit `include: &["model.output.weight"]` under `ggml.q8_0` MUST still be
            // selected (preserving `_/flux.3-klein` & `_/p-h3-image` prompt-upsampler recipes),
            // while `ggml.q4_k` and unguided (`includes: &[]`) runs exclude `output.weight`.
            let q8 = SchemeSpec::parse("ggml.q8_0").unwrap();
            let q4 = SchemeSpec::parse("ggml.q4_k").unwrap();
            let explicit_q8 = select_tensors(
                &source,
                &SelectionOptions {
                    default_scheme: &q8,
                    overrides: &[],
                    components: &["model"],
                    includes: &["model.output.weight"],
                    excludes: &[],
                    output_precision: "preserve",
                    strict_includes: false,
                    always_apply_scheme_default_excludes: true,
                    require_all_components: true,
                },
            )
            .unwrap();
            assert_eq!(
                explicit_q8.tensors.iter().map(|t| t.key.as_str()).collect::<Vec<_>>(),
                vec!["output.weight"],
                "explicit ggml.q8_0 recipe include for model.output.weight must remain selected"
            );
            let mut q4_skip_reasons: Vec<(String, String)> = Vec::new();
            let explicit_q4 = crate::quantize::select_with_observer(
                &source,
                &SelectionOptions {
                    default_scheme: &q4,
                    overrides: &[],
                    components: &["model"],
                    includes: &["model.output.weight"],
                    excludes: &[],
                    output_precision: "preserve",
                    strict_includes: false,
                    always_apply_scheme_default_excludes: true,
                    require_all_components: false,
                },
                |_, _, _| Ok(()),
                |_, tensor, reason| {
                    if tensor.key == "output.weight" {
                        q4_skip_reasons.push((tensor.key.clone(), reason.to_owned()));
                    }
                },
            )
            .unwrap();
            assert!(
                explicit_q4.tensors.is_empty(),
                "ggml.q4_k must exclude output.weight even with explicit include"
            );
            assert_eq!(
                q4_skip_reasons,
                vec![("output.weight".to_owned(), "scheme_default".to_owned())]
            );

            // P1-B: Non-GGML schemes and degenerate rank-3 tensors (`[8192, 1, 4]` conv1d,
            // `[1, 6, 3072]` scale_shift_table) MUST be skipped with reason `"rank"`.
            let rank3_guard_id = {
                let mut w = open_writer(
                    &client,
                    WriterOptions {
                        model_id: Some("local/rank3-guard-test"),
                        lane: Some("f32"),
                        ..WriterOptions::default()
                    },
                )
                .unwrap();
                {
                    let mut comp = w
                        .component(
                            "model",
                            ClassRef::new("cozy", "1", "Qwen4ExpForCausalLM"),
                            Default::default(),
                            None,
                        )
                        .unwrap();
                    comp.set_arch("cozy.qwen4.lm/1").unwrap();
                    let conv_bytes = vec![0u8; 8192 * 4 * 4];
                    comp.put(
                        "blk.0.ssm_conv1d.weight",
                        Dtype::F32,
                        &[8192, 1, 4],
                        &mut conv_bytes.as_slice(),
                    )
                    .unwrap();
                    let sst_bytes = vec![0u8; 6 * 3072 * 4];
                    comp.put(
                        "blocks.0.scale_shift_table",
                        Dtype::F32,
                        &[1, 6, 3072],
                        &mut sst_bytes.as_slice(),
                    )
                    .unwrap();
                    comp.put(
                        "blk.0.ffn_gate_exps.weight",
                        Dtype::F32,
                        &[experts as u64, out_dim as u64, in_dim as u64],
                        &mut moe_bytes.as_slice(),
                    )
                    .unwrap();
                }
                w.commit().await.unwrap()
            };
            let rank3_src = client
                .open(
                    &rank3_guard_id.id().id(),
                    &Open {
                        gpus: Some(vec![]),
                        local_files_only: true,
                        lazy: true,
                        ..Open::default()
                    },
                )
                .await
                .unwrap();

            for scheme_name in ["fp8.rowwise", "ggml.q8_0", "nvfp4", "int8.convrot"] {
                let scheme = SchemeSpec::parse(scheme_name).unwrap();
                let mut skipped: std::collections::BTreeMap<String, String> =
                    std::collections::BTreeMap::new();
                let sel = crate::quantize::select_with_observer(
                    &rank3_src,
                    &SelectionOptions {
                        default_scheme: &scheme,
                        overrides: &[],
                        components: &["model"],
                        includes: &[],
                        excludes: &[],
                        output_precision: "preserve",
                        strict_includes: false,
                        always_apply_scheme_default_excludes: true,
                        require_all_components: false,
                    },
                    |_, _, _| Ok(()),
                    |_, tensor, reason| {
                        skipped.insert(tensor.key.clone(), reason.to_owned());
                    },
                )
                .unwrap();
                assert_eq!(
                    skipped.get("blk.0.ssm_conv1d.weight").map(String::as_str),
                    Some("rank"),
                    "{scheme_name}: [8192, 1, 4] conv1d must be skipped with reason \"rank\""
                );
                assert_eq!(
                    skipped.get("blocks.0.scale_shift_table").map(String::as_str),
                    Some("rank"),
                    "{scheme_name}: [1, 6, 3072] scale_shift_table must be skipped with reason \"rank\""
                );
                let sel_keys: Vec<&str> = sel.tensors.iter().map(|t| t.key.as_str()).collect();
                if scheme.is_ggml() {
                    assert_eq!(sel_keys, vec!["blk.0.ffn_gate_exps.weight"]);
                } else {
                    assert!(
                        sel_keys.is_empty(),
                        "{scheme_name}: non-GGML scheme must not select rank-3 tensors ({sel_keys:?})"
                    );
                    assert_eq!(
                        skipped.get("blk.0.ffn_gate_exps.weight").map(String::as_str),
                        Some("rank")
                    );
                }
            }
        });
    }
}

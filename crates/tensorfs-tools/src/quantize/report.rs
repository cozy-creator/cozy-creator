//! Stream an opt-in evidence document without retaining a second copy of all rows.
//! This records conversion measurements. Only a successful commit publishes a checkpoint.

use std::collections::BTreeMap;
use std::io::Write;

use serde_json::{json, Value};
use tensorfs::failure::fail;
use tensorfs::format::Body;
use tensorfs::{Checkpoint, Kind, Result};

use crate::format::encode;
use crate::{quantization_implementation, Quantization, QuantizationResult, QuantizedTensor};

fn measurement(row: &QuantizedTensor, strategy: &str) -> Value {
    let stats = &row.measured;
    // GGML's reference implementation reconstructs values but does not count clipping.
    // New producers must explicitly opt in when they supply the counter.
    let saturation = matches!(
        strategy,
        encode::FP8_ROWWISE_STRATEGY
            | encode::CONVROT_STRATEGY
            | encode::W4A8_STRATEGY
            | encode::MIN_SSE_STRATEGY
            | encode::SVDQ_FIT_STRATEGY
    )
    .then_some(stats.saturated);
    json!({
        "source_bytes_read": row.source_bytes_read,
        "new_bytes_written": row.new_bytes_written,
        "amax": stats.amax,
        "energy": stats.energy,
        "sse": stats.sse,
        "relative_frobenius": row.relative_frobenius,
        "max_abs_error": stats.max_abs_error,
        "saturated_elements": saturation,
        "fit": row.fit,
    })
}

/// Emit a single JSON document in source order. Supply the exact options passed to
/// the corresponding successful quantization call. Coverage counts keys, including
/// unmeasured selections outside an optional component filter.
pub fn write_report(
    mut out: impl Write,
    source: &Checkpoint,
    options: &Quantization<'_>,
    result: &QuantizationResult,
) -> Result<()> {
    let mut selected: BTreeMap<_, _> = options
        .tensors
        .iter()
        .map(|spec| ((spec.component.as_str(), spec.key.as_str()), spec))
        .collect();
    let mut measured: BTreeMap<_, _> = result
        .tensors
        .iter()
        .map(|row| ((row.component.as_str(), row.key.as_str()), row))
        .collect();
    if selected.len() != options.tensors.len()
        || measured.len() != result.encoded_keys
        || measured.len() != result.tensors.len()
    {
        return fail(
            Kind::Invalid,
            "quantization report has inconsistent or duplicate keys",
        );
    }

    let mut excluded = 0_usize;
    let mut reused = 0_usize;
    let mut unmeasured = 0_usize;
    let mut saturation_measured = 0_usize;
    let mut total = 0_usize;
    write!(out, "{{\"tensors\":[")?;
    for component in source.components() {
        for tensor in component.tensors() {
            let id = (component.name(), tensor.key.as_str());
            let spec = selected.remove(&id);
            let (status, metrics) = match spec {
                None => {
                    excluded += 1;
                    ("excluded", Value::Null)
                }
                Some(_) if options.component.is_some_and(|name| name != id.0) => {
                    unmeasured += 1;
                    ("unmeasured", Value::Null)
                }
                Some(s) => match measured.remove(&id) {
                    Some(row) => {
                        let doc = measurement(row, &s.strategy);
                        saturation_measured += usize::from(!doc["saturated_elements"].is_null());
                        ("measured", doc)
                    }
                    None => {
                        reused += 1;
                        ("reused", Value::Null)
                    }
                },
            };
            let source_encoding = match &tensor.body {
                Body::Data(_) => "plain",
                Body::Encoded { encoding, .. } => encoding.scheme.as_str(),
            };
            let payload: u64 = tensor.locations().iter().map(|(_, loc)| loc.length).sum();
            let doc = json!({
                "component": id.0,
                "key": id.1,
                "shape": tensor.shape,
                "source_dtype": tensor.dtype.name(),
                "source_encoding": source_encoding,
                "source_payload_bytes": payload,
                "logical_bytes": tensor.dtype.byte_len(&tensor.shape),
                "target_dtype": spec.map(|s|s.dtype.name()),
                "scheme":spec.map(|s|s.encoding.scheme.as_str()),
                "strategy":spec.map(|s|s.strategy.as_str()),
                "status":status,
                "measurement":metrics,
            });
            if total > 0 {
                out.write_all(b",")?;
            }
            write!(out, "{doc}")?;
            total += 1;
        }
    }
    if !selected.is_empty() || !measured.is_empty() || reused != result.reused_keys {
        return fail(
            Kind::Invalid,
            "quantization report coverage differs from selection",
        );
    }

    let summary = json!({
        "schema":"tensorfs.quantization-report/1",
        "identity":result.identity,
        "implementation":quantization_implementation(),
        "source_header":source.id().id(),
        "calibration_header":options.calibration.map(|ck|ck.id().id()),
        "coverage":{
            "total":total,
            "selected":options.tensors.len(),
            "measured":result.encoded_keys,
            "reused":reused,
            "excluded":excluded,
            "unmeasured":unmeasured,
            "saturation_measured":saturation_measured,
        },
        "source_bytes_read":result.source_bytes_read,
        "new_bytes_written":result.new_bytes_written,
        "calibration_bytes_read":result.calibration_bytes_read,
        "required_buffer_bytes":result.required_buffer_bytes,
        "worst_relative_frobenius":result.worst_relative_frobenius.filter(|_| unmeasured == 0 && reused == 0),
    });
    out.write_all(b"]")?;
    for (key, value) in summary.as_object().expect("summary object") {
        write!(out, ",\"{key}\":{value}")?;
    }
    out.write_all(b"}\n")?;
    out.flush()?;
    Ok(())
}

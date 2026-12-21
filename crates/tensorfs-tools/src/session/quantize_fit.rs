//! The SVDQ fitting strategy's plan geometry. TensorFS has no SVDQ fitter, so it refuses to run.
use super::*;

pub(super) struct PendingFit {
    pub(super) required_buffer_bytes: usize,
}

pub(super) fn parts(rows: u64, cols: u64) -> Vec<(String, Dtype, Vec<u64>)> {
    vec![
        ("weight".into(), Dtype::F4, vec![rows, cols]),
        ("scale".into(), Dtype::F8_E4M3, vec![rows, cols / 16]),
        ("scale_2".into(), Dtype::F32, vec![]),
        ("input_scale".into(), Dtype::F32, vec![]),
        ("pre_quant_scale".into(), Dtype::F32, vec![cols]),
        ("lowrank_down".into(), Dtype::BF16, vec![32, cols]),
        ("lowrank_up".into(), Dtype::BF16, vec![rows, 32]),
    ]
}

pub(super) fn preflight(
    _spec: &QuantizeTensor,
    _options: &Quantization<'_>,
    _active: bool,
) -> Result<PendingFit> {
    fail(Kind::Unsupported, "SVDQ fitting is not implemented")
}

impl Writer {
    pub(super) async fn quantize_fit(
        &mut self,
        _source: &Checkpoint,
        _pending: &Pending<'_>,
        _options: &Quantization<'_>,
    ) -> Result<QuantizedTensor> {
        fail(Kind::Unsupported, "SVDQ fitting is not implemented")
    }
}

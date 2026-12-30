//! Modality-sorted token routing (`ForwardContext`) and 1D sinusoidal diffusion-time injection.
//!
//! Verified verbatim against:
//! - `SandAI-org/MAGI-2/inference/model/magi2.py` (`VIDEO`, `AUDIO`, `TEXT`, `ForwardContext`)
//! - `SandAI-org/MAGI-2/inference/pipeline/data_proxy.py` (`sinusoidal_embedding_1d`, `Sequence::forward`)

use strassen::prelude::*;

use crate::config::{Magi2Error, NUM_MODALITY, Result};

/// Token modality discriminant verbatim from `magi2.py` (`VIDEO=0, AUDIO=1, TEXT=2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum Modality {
    Video = 0,
    Audio = 1,
    Text = 2,
}

impl Modality {
    #[inline]
    pub fn from_u8(v: u8) -> Result<Self> {
        match v {
            0 => Ok(Self::Video),
            1 => Ok(Self::Audio),
            2 => Ok(Self::Text),
            other => Err(Magi2Error::Shape(format!(
                "invalid MAGI-2 modality tag {other} (expected 0=VIDEO, 1=AUDIO, 2=TEXT)"
            ))),
        }
    }
}

/// Per-forward modality permutation metadata verbatim from `magi2.py::ForwardContext`.
///
/// Inside transformer layers, rows are stably sorted by modality `(VIDEO=0, AUDIO=1, TEXT=2)` so
/// per-modality weights apply to contiguous slices `[0..v]`, `[v..v+a]`, `[v+a..v+a+t]`.
/// Inside `Attention`, Q/K/V are un-permuted via `inv_perm` to sequence order for RoPE and SDPA,
/// then re-permuted via `perm` back to modality order.
///
/// When input rows are already grouped in `(VIDEO, AUDIO, TEXT)` order (e.g. standard T2V/I2V
/// without extra reference slots, where padding rows carry modality `TEXT`), `is_identity()` is
/// `true` and both permutation directions take a zero-copy identity fast path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ForwardContext {
    pub perm: Vec<usize>,
    pub inv_perm: Vec<usize>,
    pub sizes: [usize; NUM_MODALITY],
    pub valid: usize,
    pub is_identity: bool,
}

impl ForwardContext {
    /// Build a [`ForwardContext`] from per-row modality tags (`0=VIDEO, 1=AUDIO, 2=TEXT`) and the
    /// number of valid (non-padding) leading tokens `valid`.
    pub fn new(modality: &[u8], valid: usize) -> Result<Self> {
        if valid > modality.len() {
            return Err(Magi2Error::Shape(format!(
                "ForwardContext valid ({valid}) > total rows ({})",
                modality.len()
            )));
        }
        let n = modality.len();
        let mut sizes = [0usize; NUM_MODALITY];
        for &m in modality {
            let idx = Modality::from_u8(m)? as usize;
            sizes[idx] += 1;
        }

        // Stable counting sort by modality (exact match to `torch.argsort(modality, stable=True)`).
        let mut offsets = [0usize; NUM_MODALITY];
        offsets[1] = sizes[0];
        offsets[2] = sizes[0] + sizes[1];
        let mut perm = vec![0usize; n];
        let mut inv_perm = vec![0usize; n];
        let mut is_identity = true;
        for (orig_idx, &m) in modality.iter().enumerate() {
            let dst = offsets[m as usize];
            offsets[m as usize] += 1;
            perm[dst] = orig_idx;
            inv_perm[orig_idx] = dst;
            if dst != orig_idx {
                is_identity = false;
            }
        }

        Ok(Self {
            perm,
            inv_perm,
            sizes,
            valid,
            is_identity,
        })
    }

    /// Build a zero-copy identity [`ForwardContext`] for standard T2V/I2V sequences laid out as
    /// `[video | audio | text | pad(TEXT)]`.
    pub fn from_contiguous_t2v_i2v(
        video_rows: usize,
        audio_rows: usize,
        text_rows: usize,
        pad_rows: usize,
    ) -> Self {
        let total = video_rows + audio_rows + text_rows + pad_rows;
        let id: Vec<usize> = (0..total).collect();
        Self {
            perm: id.clone(),
            inv_perm: id,
            sizes: [video_rows, audio_rows, text_rows + pad_rows],
            valid: video_rows + audio_rows + text_rows,
            is_identity: true,
        }
    }

    #[inline]
    pub fn total_rows(&self) -> usize {
        self.perm.len()
    }

    /// Gather rows from sequence order into modality-sorted order (`x[perm]`).
    /// Takes an identity fast path when `is_identity` is `true`.
    pub fn permute_rows_f32(&self, x: &[f32], row_stride: usize) -> Result<Vec<f32>> {
        gather_rows_f32(x, &self.perm, row_stride, self.is_identity)
    }

    /// Gather rows from modality-sorted order back into sequence order (`x[inv_perm]`).
    /// Takes an identity fast path when `is_identity` is `true`.
    pub fn inv_permute_rows_f32(&self, x: &[f32], row_stride: usize) -> Result<Vec<f32>> {
        gather_rows_f32(x, &self.inv_perm, row_stride, self.is_identity)
    }

    /// Permute `x` (`[total_rows, ...]`) inside a Strassen [`Ops<'g>`] graph using zero-copy
    /// passthrough when `is_identity` is `true`.
    pub fn permute_ops<'g>(
        &self,
        ops: &Ops<'g>,
        x: Value<'g>,
        perm_indices: Option<Value<'g>>,
    ) -> strassen::prelude::Result<Value<'g>> {
        if self.is_identity {
            return Ok(x);
        }
        let idx = perm_indices.ok_or_else(|| AuthorError::InvalidOp {
            op: "ForwardContext::permute_ops".into(),
            detail: "non-identity ForwardContext requires perm_indices Value".into(),
        })?;
        ops.gather_rows(x, idx, 0)
    }

    /// Inverse-permute `x` (`[total_rows, ...]`) inside a Strassen [`Ops<'g>`] graph using
    /// zero-copy passthrough when `is_identity` is `true`.
    pub fn inv_permute_ops<'g>(
        &self,
        ops: &Ops<'g>,
        x: Value<'g>,
        inv_perm_indices: Option<Value<'g>>,
    ) -> strassen::prelude::Result<Value<'g>> {
        if self.is_identity {
            return Ok(x);
        }
        let idx = inv_perm_indices.ok_or_else(|| AuthorError::InvalidOp {
            op: "ForwardContext::inv_permute_ops".into(),
            detail: "non-identity ForwardContext requires inv_perm_indices Value".into(),
        })?;
        ops.gather_rows(x, idx, 0)
    }

    /// Materialize `perm` as a 1D `I32` [`HostTensor`] for `ops.gather_rows`.
    pub fn perm_i32_tensor(&self) -> Result<HostTensor> {
        let vals: Vec<i32> = self.perm.iter().map(|&i| i as i32).collect();
        Ok(HostTensor::from_i32(&vals, [vals.len()])?)
    }

    /// Materialize `inv_perm` as a 1D `I32` [`HostTensor`] for `ops.gather_rows`.
    pub fn inv_perm_i32_tensor(&self) -> Result<HostTensor> {
        let vals: Vec<i32> = self.inv_perm.iter().map(|&i| i as i32).collect();
        Ok(HostTensor::from_i32(&vals, [vals.len()])?)
    }
}

fn gather_rows_f32(
    x: &[f32],
    indices: &[usize],
    row_stride: usize,
    is_identity: bool,
) -> Result<Vec<f32>> {
    let expected = indices.len() * row_stride;
    if x.len() != expected {
        return Err(Magi2Error::Shape(format!(
            "gather_rows_f32 len {} != rows({}) * stride({row_stride})",
            x.len(),
            indices.len()
        )));
    }
    if is_identity {
        return Ok(x.to_vec());
    }
    let mut out = vec![0.0_f32; expected];
    for (dst_row, &src_row) in indices.iter().enumerate() {
        out[dst_row * row_stride..(dst_row + 1) * row_stride]
            .copy_from_slice(&x[src_row * row_stride..(src_row + 1) * row_stride]);
    }
    Ok(out)
}

/// 1D sinusoidal diffusion-time embedding verbatim from `data_proxy.py::sinusoidal_embedding_1d`:
/// ```text
/// position = position * 1000.0
/// freqs[i] = exp(-ln(10000.0) * i / (dim / 2))
/// out      = [cos(position * freqs), sin(position * freqs)]
/// ```
pub fn sinusoidal_embedding_1d(dim: usize, positions: &[f32]) -> Result<Vec<f32>> {
    if dim == 0 {
        return Ok(Vec::new());
    }
    if !dim.is_multiple_of(2) {
        return Err(Magi2Error::Shape(format!(
            "sinusoidal_embedding_1d dim ({dim}) must be even"
        )));
    }
    let half = dim / 2;
    let log_base = 10_000.0_f32.ln();
    let freqs: Vec<f32> = (0..half)
        .map(|i| (-log_base * (i as f32) / (half as f32)).exp())
        .collect();

    let mut out = vec![0.0_f32; positions.len() * dim];
    for (row, &p) in positions.iter().enumerate() {
        let scaled = p * 1000.0_f32;
        let dst = &mut out[row * dim..(row + 1) * dim];
        for i in 0..half {
            let arg = scaled * freqs[i];
            dst[i] = arg.cos();
            dst[half + i] = arg.sin();
        }
    }
    Ok(out)
}

/// Build `[total_rows, time_dim]` diffusion-time features for one denoising step verbatim from
/// `data_proxy.py::Sequence::forward`:
/// - Video tokens receive per-latent-frame diffusion time `video_t_per_frame[frame]` (`0.0` for
///   a clean I2V opening frame!).
/// - Audio tokens receive `audio_t`.
/// - Text and reference tokens receive `t = 0.0` (yielding `[1; half] | [0; half]`).
/// - Trailing padding rows `valid..total_rows` are strictly zeroed (`time_features[valid:] = 0`).
pub fn build_step_time_features(
    time_dim: usize,
    video_t_per_frame: &[f32],
    tokens_per_video_frame: usize,
    audio_len: usize,
    audio_t: f32,
    valid: usize,
    total_rows: usize,
) -> Result<Vec<f32>> {
    let video_rows = video_t_per_frame.len() * tokens_per_video_frame;
    if video_rows + audio_len > valid || valid > total_rows {
        return Err(Magi2Error::Shape(format!(
            "invalid sequence spans: video_rows={video_rows}, audio_len={audio_len}, valid={valid}, total_rows={total_rows}"
        )));
    }
    let mut raw_t = vec![0.0_f32; total_rows];
    for (f, &t_val) in video_t_per_frame.iter().enumerate() {
        let start = f * tokens_per_video_frame;
        raw_t[start..start + tokens_per_video_frame].fill(t_val);
    }
    if audio_len > 0 {
        raw_t[video_rows..video_rows + audio_len].fill(audio_t);
    }
    let mut feats = sinusoidal_embedding_1d(time_dim, &raw_t)?;
    // Padding rows strictly zeroed (`time_features[self.valid :] = 0`).
    for slot in &mut feats[valid * time_dim..total_rows * time_dim] {
        *slot = 0.0;
    }
    Ok(feats)
}

/// Overwrite channels `0..time_dim` of `[total_rows, width]` `PreAdapter` output in place
/// (`hidden[:, :time_features.shape[-1]] = time_features`, verbatim `magi2.py:478`).
pub fn inject_time_features_inplace(
    hidden: &mut [f32],
    total_rows: usize,
    width: usize,
    time_features: &[f32],
    time_dim: usize,
) -> Result<()> {
    if hidden.len() != total_rows * width {
        return Err(Magi2Error::Shape(format!(
            "hidden len {} != {total_rows}*{width}",
            hidden.len()
        )));
    }
    if time_features.len() != total_rows * time_dim {
        return Err(Magi2Error::Shape(format!(
            "time_features len {} != {total_rows}*{time_dim}",
            time_features.len()
        )));
    }
    if time_dim > width {
        return Err(Magi2Error::Shape(format!(
            "time_dim ({time_dim}) exceeds hidden width ({width})"
        )));
    }
    for r in 0..total_rows {
        hidden[r * width..r * width + time_dim]
            .copy_from_slice(&time_features[r * time_dim..(r + 1) * time_dim]);
    }
    Ok(())
}

/// Overwrite channels `0..time_dim` of `[total_rows, width]` inside a Strassen [`Ops<'g>`] graph.
pub fn inject_time_features_ops<'g>(
    ops: &Ops<'g>,
    hidden: Value<'g>,
    time_features: Value<'g>,
) -> strassen::prelude::Result<Value<'g>> {
    let h_shape = ops.shape(hidden)?;
    let t_shape = ops.shape(time_features)?;
    if h_shape.len() != 2 || t_shape.len() != 2 || h_shape[0] != t_shape[0] || t_shape[1] > h_shape[1]
    {
        return Err(AuthorError::InvalidShape {
            op: "inject_time_features_ops".into(),
            detail: format!("hidden={h_shape:?}, time_features={t_shape:?}"),
        });
    }
    let time_cast = ops.cast_if_needed(time_features, ops.dtype(hidden)?)?;
    if t_shape[1] == h_shape[1] {
        return Ok(time_cast);
    }
    let tail = ops.slice(hidden, 1, t_shape[1], h_shape[1] - t_shape[1])?;
    ops.concat(&[time_cast, tail], 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forward_context_permutation_roundtrip_and_identity_fast_path() {
        // Standard T2V/I2V order: [VIDEO, AUDIO, TEXT, PAD(TEXT)] -> zero-copy identity fast path!
        let t2v_mod = [0u8, 0, 0, 1, 1, 2, 2, 2];
        let ctx_id = ForwardContext::new(&t2v_mod, 7).unwrap();
        assert!(ctx_id.is_identity);
        assert_eq!(ctx_id.sizes, [3, 2, 3]);
        assert_eq!(ctx_id.valid, 7);

        // Mixed R2V order: [VIDEO, AUDIO, TEXT, ref_AUDIO, ref_IMAGE(VIDEO), ref_VIDEO(VIDEO), PAD(TEXT)]
        let r2v_mod = [0u8, 0, 1, 2, 2, 1, 0, 0, 2];
        let ctx = ForwardContext::new(&r2v_mod, 8).unwrap();
        assert!(!ctx.is_identity);
        assert_eq!(ctx.sizes, [4, 2, 3]);
        // Stability preserved within each modality
        assert_eq!(ctx.perm, vec![0, 1, 6, 7, 2, 5, 3, 4, 8]);
        for i in 0..r2v_mod.len() {
            assert_eq!(ctx.inv_perm[ctx.perm[i]], i);
            assert_eq!(ctx.perm[ctx.inv_perm[i]], i);
        }

        // Row round-trip
        let orig: Vec<f32> = (0..(9 * 4)).map(|i| i as f32).collect();
        let sorted = ctx.permute_rows_f32(&orig, 4).unwrap();
        let restored = ctx.inv_permute_rows_f32(&sorted, 4).unwrap();
        assert_eq!(orig, restored);
    }

    #[test]
    fn sinusoidal_time_embedding_and_i2v_clean_first_frame_injection() {
        let emb0 = sinusoidal_embedding_1d(64, &[0.0]).unwrap();
        assert_eq!(emb0.len(), 64);
        assert!(emb0[..32].iter().all(|&v| (v - 1.0).abs() < 1e-6));
        assert!(emb0[32..].iter().all(|&v| v.abs() < 1e-6));

        // 2 video frames (2 tokens/frame): clean I2V first frame at t=0.0, frame 1 at t=0.75;
        // 1 audio token at t=0.5; 1 text token; 1 padding row.
        let tf = build_step_time_features(64, &[0.0, 0.75], 2, 1, 0.5, 6, 7).unwrap();
        // Frame 0 tokens (rows 0, 1) match t=0.0 exactly
        assert_eq!(&tf[0..64], &emb0[..]);
        assert_eq!(&tf[64..128], &emb0[..]);
        // Frame 1 tokens (rows 2, 3) differ from frame 0
        assert!((tf[128] - 750.0_f32.cos()).abs() < 1e-5);
        assert!((tf[128 + 32] - 750.0_f32.sin()).abs() < 1e-5);
        // Audio token (row 4) matches t=0.5 -> 500.0
        assert!((tf[4 * 64] - 500.0_f32.cos()).abs() < 1e-5);
        // Padding row (row 6) is strictly all zeros (not cos(0)=1!)
        assert!(tf[6 * 64..7 * 64].iter().all(|&v| v == 0.0));

        // Inject onto width=96 hidden tensor and confirm channels 64..96 are preserved untouched.
        let mut hidden = vec![42.0_f32; 7 * 96];
        inject_time_features_inplace(&mut hidden, 7, 96, &tf, 64).unwrap();
        assert_eq!(&hidden[0..64], &tf[0..64]);
        assert!(hidden[64..96].iter().all(|&v| v == 42.0));
        assert!(hidden[6 * 96..6 * 96 + 64].iter().all(|&v| v == 0.0));
        assert!(hidden[6 * 96 + 64..7 * 96].iter().all(|&v| v == 42.0));
    }
}

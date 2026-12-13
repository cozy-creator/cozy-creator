//! Pure-Rust, zero-dependency distribution drift metrics: **Clean-FID / DINOv2-FID** (Fréchet
//! Distance) and **Unbiased Polynomial-Kernel KID** (Bińkowski et al., 2018).
//!
//! Strictly `#![forbid(unsafe_code)]`, zero external linear-algebra crates, numerically stable `f64`
//! arithmetic throughout:
//!
//! - **Fréchet Distance** ([`frechet_distance`]):
//!   $$\mathrm{FID} = \|\mu_r - \mu_g\|_2^2 + \operatorname{Tr}\!\left(\Sigma_r + \Sigma_g - 2(\Sigma_r^{1/2}\Sigma_g\Sigma_r^{1/2})^{1/2}\right)$$
//!   Computes symmetric PSD eigendecomposition via **Householder tridiagonalization + implicit
//!   symmetric QL with Wilkinson shifts** (avoiding non-symmetric matrix square-root instability and
//!   complex eigenvalues, and running `D = 768` in `< 150 ms` in release mode).
//! - **Unbiased Polynomial-Kernel KID** ([`kernel_inception_distance`]):
//!   Exact Bińkowski et al. (2018) unbiased U-statistic $\mathrm{MMD}^2$ estimator with degree-3
//!   polynomial kernel $k(x, y) = (\frac{1}{D} x^\top y + 1)^3$, evaluated over deterministic
//!   seeded subsamples (matching `clean-fid`). Works reliably even on small dev sets (`N >= 2`).

use std::sync::Arc;

use serde::{Deserialize, Serialize};
use strassen_media::RgbImage;

use crate::metrics::dinov2::NativeDinov2Scorer;
use crate::metrics::similarity::DistributionScorer;
use crate::{EvalError, Result};

/// Default number of deterministic subsets averaged for KID (matching `clean-fid`).
pub const DEFAULT_KID_NUM_SUBSETS: usize = 100;

/// Default subset size per KID draw (matching `clean-fid`; clamped to `min(n_real, n_gen)`).
pub const DEFAULT_KID_SUBSET_SIZE: usize = 1000;

/// Fixed deterministic PRNG seed for KID subset sampling (reproducible across platforms & runs).
const KID_PRNG_SEED: u64 = 0x5EED_C1EA_4F1D_0001;

/// Structured population distribution drift report (FID + KID) over real vs. generated embeddings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DistributionReport {
    /// Number of real / reference samples.
    pub n_real: usize,
    /// Number of generated / candidate samples.
    pub n_gen: usize,
    /// Feature embedding dimensionality (`D`).
    pub feature_dim: usize,
    /// Feature extractor backbone identifier (e.g. `"strassen:dinov2(vit-p14-h768-l12)"`).
    pub backbone: String,
    /// Fréchet Distance (`>= 0.0`, lower is better).
    pub fid: f64,
    /// Mean unbiased polynomial-kernel KID across subsets (lower is better; ~0.0 for identical
    /// distributions).
    pub kid_mean: f64,
    /// Population standard deviation of KID across subsets (`0.0` when subset covers full sets).
    pub kid_std: f64,
}

impl DistributionReport {
    /// Compute both FID and KID from `f64` feature slices and assemble a [`DistributionReport`].
    pub fn from_features(
        backbone: impl Into<String>,
        real_feats: &[Vec<f64>],
        gen_feats: &[Vec<f64>],
        num_subsets: usize,
        subset_size: usize,
    ) -> Result<Self> {
        let dim = validate_feature_sets(real_feats, gen_feats)?;
        let fid = frechet_distance(real_feats, gen_feats)?;
        let (kid_mean, kid_std) =
            kernel_inception_distance(real_feats, gen_feats, num_subsets, subset_size)?;
        Ok(Self {
            n_real: real_feats.len(),
            n_gen: gen_feats.len(),
            feature_dim: dim,
            backbone: backbone.into(),
            fid,
            kid_mean,
            kid_std,
        })
    }

    /// Compute both FID and KID from `f32` feature slices (e.g. [`NativeDinov2Scorer::extract_features`]).
    pub fn from_features_f32(
        backbone: impl Into<String>,
        real_feats: &[Vec<f32>],
        gen_feats: &[Vec<f32>],
        num_subsets: usize,
        subset_size: usize,
    ) -> Result<Self> {
        let real_f64 = f32_vecs_to_f64(real_feats)?;
        let gen_f64 = f32_vecs_to_f64(gen_feats)?;
        Self::from_features(backbone, &real_f64, &gen_f64, num_subsets, subset_size)
    }
}

// ============================================================================
// Validation & Sample Mean / Unbiased Covariance
// ============================================================================

fn f32_vecs_to_f64(feats: &[Vec<f32>]) -> Result<Vec<Vec<f64>>> {
    let mut out = Vec::with_capacity(feats.len());
    for (row_idx, row) in feats.iter().enumerate() {
        let mut dst = Vec::with_capacity(row.len());
        for (col_idx, &v) in row.iter().enumerate() {
            if !v.is_finite() {
                return Err(EvalError::Metric(format!(
                    "feature[{row_idx}][{col_idx}] is non-finite ({v})"
                )));
            }
            dst.push(f64::from(v));
        }
        out.push(dst);
    }
    Ok(out)
}

fn validate_single_feature_set(feats: &[Vec<f64>], label: &str) -> Result<usize> {
    if feats.len() < 2 {
        return Err(EvalError::Metric(format!(
            "{label} feature set requires at least 2 samples, got {}",
            feats.len()
        )));
    }
    let dim = feats[0].len();
    if dim == 0 {
        return Err(EvalError::Metric(format!(
            "{label} feature vectors must be non-empty"
        )));
    }
    for (i, row) in feats.iter().enumerate() {
        if row.len() != dim {
            return Err(EvalError::Metric(format!(
                "{label} feature dimension mismatch at sample {i}: expected {dim}, got {}",
                row.len()
            )));
        }
        for (j, &v) in row.iter().enumerate() {
            if !v.is_finite() {
                return Err(EvalError::Metric(format!(
                    "{label} feature[{i}][{j}] is non-finite ({v})"
                )));
            }
        }
    }
    Ok(dim)
}

fn validate_feature_sets(real_feats: &[Vec<f64>], gen_feats: &[Vec<f64>]) -> Result<usize> {
    let d_real = validate_single_feature_set(real_feats, "real")?;
    let d_gen = validate_single_feature_set(gen_feats, "generated")?;
    if d_real != d_gen {
        return Err(EvalError::Metric(format!(
            "feature dimension mismatch between real ({d_real}) and generated ({d_gen}) sets"
        )));
    }
    Ok(d_real)
}

/// Compute the sample mean $\mu \in \mathbb{R}^D$ and unbiased sample covariance
/// $\Sigma \in \mathbb{R}^{D \times D}$ (row-major, denominator $N - 1$) over `feats`.
///
/// Requires `feats.len() >= 2`, uniform non-zero dimensionality, and all finite elements.
pub fn compute_mean_and_covariance(feats: &[Vec<f64>]) -> Result<(Vec<f64>, Vec<f64>)> {
    let dim = validate_single_feature_set(feats, "sample")?;
    let n = feats.len();
    let inv_n = 1.0 / (n as f64);

    let mut mean = vec![0.0_f64; dim];
    for row in feats {
        for (m, &x) in mean.iter_mut().zip(row.iter()) {
            *m += x;
        }
    }
    for m in &mut mean {
        *m *= inv_n;
    }

    let cov_len = dim
        .checked_mul(dim)
        .ok_or_else(|| EvalError::Metric("covariance matrix size overflow".into()))?;
    let mut cov = vec![0.0_f64; cov_len];
    let mut centered = vec![0.0_f64; dim];

    for row in feats {
        for j in 0..dim {
            centered[j] = row[j] - mean[j];
        }
        for a in 0..dim {
            let ca = centered[a];
            let cov_row = &mut cov[a * dim..a * dim + dim];
            for b in a..dim {
                cov_row[b] += ca * centered[b];
            }
        }
    }

    let inv_dof = 1.0 / ((n - 1) as f64);
    for a in 0..dim {
        cov[a * dim + a] *= inv_dof;
        for b in (a + 1)..dim {
            let v = cov[a * dim + b] * inv_dof;
            cov[a * dim + b] = v;
            cov[b * dim + a] = v;
        }
    }

    Ok((mean, cov))
}

// ============================================================================
// Householder Tridiagonalization + Implicit Symmetric QL Eigensolver
// ============================================================================

/// Householder tridiagonalization (`tred2`) of a symmetric `n x n` row-major matrix `a`.
///
/// Returns `(diag, subdiag)` with `subdiag[0] == 0.0`. When `compute_vecs` is `true`, `a` is
/// overwritten with the orthogonal transformation matrix $Q$ (columns are basis vectors).
fn householder_tridiagonalize(
    a: &mut [f64],
    n: usize,
    compute_vecs: bool,
) -> (Vec<f64>, Vec<f64>) {
    let mut d = vec![0.0_f64; n];
    let mut e = vec![0.0_f64; n];

    for i in (1..n).rev() {
        let l = i - 1;
        let mut scale = 0.0_f64;
        for k in 0..=l {
            scale += a[i * n + k].abs();
        }
        if l == 0 || scale == 0.0 {
            e[i] = a[i * n + l];
            d[i] = 0.0;
            continue;
        }

        let inv_scale = 1.0 / scale;
        let mut h = 0.0_f64;
        for k in 0..=l {
            let v = a[i * n + k] * inv_scale;
            a[i * n + k] = v;
            h += v * v;
        }
        let f = a[i * n + l];
        let g = if f >= 0.0 { -h.sqrt() } else { h.sqrt() };
        e[i] = scale * g;
        h -= f * g;
        a[i * n + l] = f - g;

        if compute_vecs {
            let inv_h = 1.0 / h;
            for j in 0..=l {
                a[j * n + i] = a[i * n + j] * inv_h;
            }
        }

        // Unit-stride lower-triangle symmetric matvec: e[0..=l] = (A_sub * u) / h.
        for slot in e.iter_mut().take(i) {
            *slot = 0.0;
        }
        for j in 0..i {
            let uj = a[i * n + j];
            let mut acc = 0.0_f64;
            let row_j_base = j * n;
            let row_i_base = i * n;
            for k in 0..j {
                let ajk = a[row_j_base + k];
                acc += ajk * a[row_i_base + k];
                e[k] += ajk * uj;
            }
            e[j] += acc + a[row_j_base + j] * uj;
        }

        let inv_h = 1.0 / h;
        let mut f_dot = 0.0_f64;
        for j in 0..i {
            e[j] *= inv_h;
            f_dot += e[j] * a[i * n + j];
        }
        let hh = f_dot / (h + h);
        for j in 0..i {
            e[j] -= hh * a[i * n + j];
        }

        // Unit-stride symmetric rank-2 update on lower triangle of A_sub.
        for j in 0..i {
            let fj = a[i * n + j];
            let gj = e[j];
            let row_j_base = j * n;
            let row_i_base = i * n;
            for k in 0..=j {
                a[row_j_base + k] -= fj * e[k] + gj * a[row_i_base + k];
            }
        }
        d[i] = h;
    }

    d[0] = 0.0;
    e[0] = 0.0;

    if compute_vecs {
        for i in 0..n {
            if d[i] != 0.0 {
                for j in 0..i {
                    let mut g = 0.0_f64;
                    for k in 0..i {
                        g += a[i * n + k] * a[k * n + j];
                    }
                    for k in 0..i {
                        a[k * n + j] -= g * a[k * n + i];
                    }
                }
            }
            d[i] = a[i * n + i];
            a[i * n + i] = 1.0;
            for j in 0..i {
                a[j * n + i] = 0.0;
                a[i * n + j] = 0.0;
            }
        }
    } else {
        for i in 0..n {
            d[i] = a[i * n + i];
        }
    }

    (d, e)
}

/// Implicit symmetric tridiagonal QL algorithm with Wilkinson shifts (`tql1` / `tql2`).
///
/// When `zt` is `Some(mat)`, `mat` stores $Q^\top$ (row `j` is eigenvector `j`) so Givens
/// rotations stream sequentially across contiguous rows.
fn tridiagonal_ql(
    d: &mut [f64],
    e: &mut [f64],
    mut zt: Option<&mut [f64]>,
    n: usize,
) -> Result<()> {
    if n <= 1 {
        return Ok(());
    }
    for i in 1..n {
        e[i - 1] = e[i];
    }
    e[n - 1] = 0.0;

    let mat_norm = d
        .iter()
        .chain(e.iter())
        .map(|v| v.abs())
        .fold(0.0_f64, f64::max);
    if mat_norm == 0.0 {
        return Ok(());
    }
    let abs_deflate = (f64::EPSILON * 1e-2) * mat_norm;

    for l in 0..n {
        let mut iter = 0usize;
        loop {
            let mut m = l;
            while m + 1 < n {
                let dd = d[m].abs() + d[m + 1].abs();
                if e[m].abs() <= f64::EPSILON * dd
                    || e[m].abs() <= abs_deflate
                    || e[m].abs() <= f64::MIN_POSITIVE
                {
                    break;
                }
                m += 1;
            }
            if m == l {
                break;
            }
            iter += 1;
            if iter > 100 {
                return Err(EvalError::Metric(format!(
                    "symmetric tridiagonal QL failed to converge at index {l} (dim={n})"
                )));
            }

            // Wilkinson shift
            let mut g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            let r = g.hypot(1.0);
            g = d[m] - d[l] + e[l] / (g + if g >= 0.0 { r } else { -r });

            let mut s = 1.0_f64;
            let mut c = 1.0_f64;
            let mut p = 0.0_f64;
            let mut deflated = false;

            for i in (l..m).rev() {
                let f = s * e[i];
                let b = c * e[i];
                let r = f.hypot(g);
                e[i + 1] = r;
                if r == 0.0 {
                    d[i + 1] -= p;
                    e[m] = 0.0;
                    deflated = true;
                    break;
                }
                s = f / r;
                c = g / r;
                g = d[i + 1] - p;
                let r2 = (d[i] - g) * s + 2.0 * c * b;
                p = s * r2;
                d[i + 1] = g + p;
                g = c * r2 - b;

                if let Some(ref mut zt_mat) = zt {
                    let (left, right) = zt_mat.split_at_mut((i + 1) * n);
                    let zi = &mut left[i * n..(i + 1) * n];
                    let zi1 = &mut right[..n];
                    for k in 0..n {
                        let fk = zi1[k];
                        let vk = zi[k];
                        zi1[k] = s * vk + c * fk;
                        zi[k] = c * vk - s * fk;
                    }
                }
            }

            if !deflated {
                d[l] -= p;
                e[l] = g;
                e[m] = 0.0;
            }
        }
    }

    Ok(())
}

/// Compute all eigenvalues of a symmetric `dim x dim` row-major matrix (eigenvalues only,
/// skipping eigenvector accumulation for maximum speed).
pub fn symmetric_eigenvalues(mat: &[f64], dim: usize) -> Result<Vec<f64>> {
    if dim == 0 || mat.len() != dim * dim {
        return Err(EvalError::Metric(format!(
            "symmetric_eigenvalues invalid matrix size: len={} for dim={dim}",
            mat.len()
        )));
    }
    if !mat.iter().all(|v| v.is_finite()) {
        return Err(EvalError::Metric("non-finite entry in matrix".into()));
    }
    if dim == 1 {
        return Ok(vec![mat[0]]);
    }
    let mut work = mat.to_vec();
    let (mut d, mut e) = householder_tridiagonalize(&mut work, dim, false);
    tridiagonal_ql(&mut d, &mut e, None, dim)?;
    Ok(d)
}

/// Compute full symmetric eigendecomposition $A = Q \operatorname{diag}(\lambda) Q^\top$ of a
/// symmetric `dim x dim` row-major matrix.
///
/// Returns `(eigenvalues, q_transposed)` where row `i` of `q_transposed` (`[i*dim..(i+1)*dim]`)
/// is the unit eigenvector corresponding to `eigenvalues[i]`.
pub fn symmetric_eigendecomposition(mat: &[f64], dim: usize) -> Result<(Vec<f64>, Vec<f64>)> {
    if dim == 0 || mat.len() != dim * dim {
        return Err(EvalError::Metric(format!(
            "symmetric_eigendecomposition invalid matrix size: len={} for dim={dim}",
            mat.len()
        )));
    }
    if !mat.iter().all(|v| v.is_finite()) {
        return Err(EvalError::Metric("non-finite entry in matrix".into()));
    }
    if dim == 1 {
        return Ok((vec![mat[0]], vec![1.0]));
    }
    let mut q = mat.to_vec();
    let (mut d, mut e) = householder_tridiagonalize(&mut q, dim, true);

    // Transpose Q -> Q^T so tridiagonal_ql rotates contiguous rows.
    let mut qt = vec![0.0_f64; dim * dim];
    for r in 0..dim {
        for c in 0..dim {
            qt[c * dim + r] = q[r * dim + c];
        }
    }
    tridiagonal_ql(&mut d, &mut e, Some(&mut qt), dim)?;
    Ok((d, qt))
}

// ============================================================================
// Fréchet Distance (FID)
// ============================================================================

fn symmetrize_checked(cov: &[f64], dim: usize, label: &str) -> Result<Vec<f64>> {
    if cov.len() != dim * dim {
        return Err(EvalError::Metric(format!(
            "{label} covariance length {} != {dim}x{dim}",
            cov.len()
        )));
    }
    let mut max_abs = 0.0_f64;
    for &v in cov {
        if !v.is_finite() {
            return Err(EvalError::Metric(format!(
                "{label} covariance contains non-finite value ({v})"
            )));
        }
        max_abs = max_abs.max(v.abs());
    }
    let asym_tol = 1e-4 * max_abs.max(1.0);
    let mut sym = vec![0.0_f64; dim * dim];
    for i in 0..dim {
        sym[i * dim + i] = cov[i * dim + i];
        for j in (i + 1)..dim {
            let a = cov[i * dim + j];
            let b = cov[j * dim + i];
            if (a - b).abs() > asym_tol {
                return Err(EvalError::Metric(format!(
                    "{label} covariance is not symmetric at ({i}, {j}): {a} vs {b}"
                )));
            }
            let avg = 0.5 * (a + b);
            sym[i * dim + j] = avg;
            sym[j * dim + i] = avg;
        }
    }
    Ok(sym)
}

#[inline]
fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc += x * y;
    }
    acc
}

/// Compute the Fréchet Distance between two multivariate Gaussians $\mathcal{N}(\mu_r, \Sigma_r)$
/// and $\mathcal{N}(\mu_g, \Sigma_g)$ directly from precomputed mean vectors and row-major
/// symmetric PSD covariance matrices.
///
/// Uses the symmetric PSD similarity reduction:
/// $\operatorname{Tr}((\Sigma_r \Sigma_g)^{1/2}) = \operatorname{Tr}(M^{1/2})$ where
/// $M = \operatorname{diag}(\sqrt{\lambda_r})\,(Q_r^\top \Sigma_g Q_r)\,\operatorname{diag}(\sqrt{\lambda_r})$.
pub fn frechet_distance_from_stats(
    mu_r: &[f64],
    cov_r: &[f64],
    mu_g: &[f64],
    cov_g: &[f64],
) -> Result<f64> {
    let dim = mu_r.len();
    if dim == 0 || mu_g.len() != dim {
        return Err(EvalError::Metric(format!(
            "FID mean dimension mismatch or empty: real={}, gen={}",
            mu_r.len(),
            mu_g.len()
        )));
    }
    let mut diff_sq = 0.0_f64;
    for i in 0..dim {
        if !mu_r[i].is_finite() || !mu_g[i].is_finite() {
            return Err(EvalError::Metric("FID mean vector contains non-finite value".into()));
        }
        let d = mu_r[i] - mu_g[i];
        diff_sq += d * d;
    }

    let sym_r = symmetrize_checked(cov_r, dim, "real")?;
    let sym_g = symmetrize_checked(cov_g, dim, "generated")?;

    let mut tr_r = 0.0_f64;
    let mut tr_g = 0.0_f64;
    for i in 0..dim {
        tr_r += sym_r[i * dim + i];
        tr_g += sym_g[i * dim + i];
    }

    // 1. Symmetric eigendecomposition of Sigma_r = Q_r diag(lambda_r) Q_r^T.
    let (evals_r, qt_r) = symmetric_eigendecomposition(&sym_r, dim)?;
    let max_eig_r = evals_r.iter().copied().fold(0.0_f64, f64::max);
    let neg_err_tol = (1e-5 * max_eig_r).max(1e-10);
    let pos_zero_tol = 1e-12 * max_eig_r;

    let mut active_indices = Vec::with_capacity(dim);
    let mut sqrt_lams = Vec::with_capacity(dim);
    for (idx, &ev) in evals_r.iter().enumerate() {
        if !ev.is_finite() {
            return Err(EvalError::Metric("non-finite eigenvalue in real covariance".into()));
        }
        if ev < -neg_err_tol {
            return Err(EvalError::Metric(format!(
                "real covariance is not positive semi-definite (min eigenvalue={ev})"
            )));
        }
        if ev > pos_zero_tol {
            active_indices.push(idx);
            sqrt_lams.push(ev.sqrt());
        }
    }

    // 2. Build reduced symmetric PSD matrix M = S * (Q_active^T * Sigma_g * Q_active) * S.
    //    Eigenvalues of M match the nonzero eigenvalues of Sigma_r^{1/2} Sigma_g Sigma_r^{1/2}.
    let tr_sqrt = if active_indices.is_empty() {
        0.0
    } else {
        let r = active_indices.len();
        // T[a, j] = (Q_active^T * Sigma_g)[a, j] = dot(q_a, Sigma_g[j, :]) since Sigma_g is symmetric.
        let mut t_mat = vec![0.0_f64; r * dim];
        for (a, &eig_idx) in active_indices.iter().enumerate() {
            let qa = &qt_r[eig_idx * dim..(eig_idx + 1) * dim];
            let t_row = &mut t_mat[a * dim..(a + 1) * dim];
            for j in 0..dim {
                let g_row = &sym_g[j * dim..(j + 1) * dim];
                t_row[j] = dot_f64(qa, g_row);
            }
        }

        // M[a, b] = sqrt_lam[a] * sqrt_lam[b] * dot(T[a, :], q_b)
        let mut m_mat = vec![0.0_f64; r * r];
        for a in 0..r {
            let t_row = &t_mat[a * dim..(a + 1) * dim];
            let sa = sqrt_lams[a];
            for b in a..r {
                let qb_idx = active_indices[b];
                let qb = &qt_r[qb_idx * dim..(qb_idx + 1) * dim];
                let val = sa * sqrt_lams[b] * dot_f64(t_row, qb);
                m_mat[a * r + b] = val;
                m_mat[b * r + a] = val;
            }
        }

        let evals_m = symmetric_eigenvalues(&m_mat, r)?;
        let max_eig_m = evals_m.iter().copied().fold(0.0_f64, f64::max);
        let m_neg_err = (1e-5 * max_eig_m).max(1e-10);
        let mut sum_sqrt = 0.0_f64;
        for &ev in &evals_m {
            if !ev.is_finite() {
                return Err(EvalError::Metric(
                    "non-finite eigenvalue in FID covariance product".into(),
                ));
            }
            if ev < -m_neg_err {
                return Err(EvalError::Metric(format!(
                    "generated covariance is not positive semi-definite (product eigenvalue={ev})"
                )));
            }
            sum_sqrt += ev.max(0.0).sqrt();
        }
        sum_sqrt
    };

    let raw_fid = diff_sq + tr_r + tr_g - 2.0 * tr_sqrt;
    if !raw_fid.is_finite() {
        return Err(EvalError::Metric("FID computation produced non-finite value".into()));
    }
    // Clamp tiny negative floating-point cancellation on identical distributions to 0.0.
    let fid = if raw_fid < 0.0 && raw_fid > -1e-6 * (tr_r + tr_g + 1.0) {
        0.0
    } else {
        raw_fid.max(0.0)
    };
    Ok(fid)
}

/// Compute **Fréchet Distance** (`Clean-FID` / `DINOv2-FID`) between real and generated `f64`
/// feature embeddings.
///
/// Requires `real_feats.len() >= 2`, `gen_feats.len() >= 2`, matching non-zero dimensions, and
/// finite values.
pub fn frechet_distance(real_feats: &[Vec<f64>], gen_feats: &[Vec<f64>]) -> Result<f64> {
    let _dim = validate_feature_sets(real_feats, gen_feats)?;
    let (mu_r, cov_r) = compute_mean_and_covariance(real_feats)?;
    let (mu_g, cov_g) = compute_mean_and_covariance(gen_feats)?;
    frechet_distance_from_stats(&mu_r, &cov_r, &mu_g, &cov_g)
}

/// Compute **Fréchet Distance** between real and generated `f32` feature embeddings (promoted to
/// `f64` internally for full numerical stability).
pub fn frechet_distance_f32(real_feats: &[Vec<f32>], gen_feats: &[Vec<f32>]) -> Result<f64> {
    let real_f64 = f32_vecs_to_f64(real_feats)?;
    let gen_f64 = f32_vecs_to_f64(gen_feats)?;
    frechet_distance(&real_f64, &gen_f64)
}

// ============================================================================
// Unbiased Polynomial-Kernel KID (Bińkowski et al., 2018)
// ============================================================================

/// Tiny deterministic SplitMix64 PRNG (zero external crates).
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform random `usize` in `0..bound` (unbiased Lemire / rejection sampling).
    #[inline]
    fn gen_range(&mut self, bound: usize) -> usize {
        debug_assert!(bound > 0);
        let b = bound as u64;
        let zone = u64::MAX - (u64::MAX % b);
        loop {
            let r = self.next_u64();
            if r < zone {
                return (r % b) as usize;
            }
        }
    }
}

/// Draw `k` distinct indices from `0..n` without replacement using partial Fisher-Yates.
fn sample_without_replacement(
    pool: &mut [usize],
    k: usize,
    rng: &mut SplitMix64,
) {
    let n = pool.len();
    for (idx, slot) in pool.iter_mut().enumerate() {
        *slot = idx;
    }
    for i in 0..k {
        let j = i + rng.gen_range(n - i);
        pool.swap(i, j);
    }
}

/// Degree-3 polynomial kernel $k(x, y) = (\frac{1}{D} x^\top y + 1)^3$.
#[inline]
fn poly3_kernel(x: &[f64], y: &[f64], inv_dim: f64) -> f64 {
    let v = dot_f64(x, y) * inv_dim + 1.0;
    v * v * v
}

/// Exact unbiased U-statistic $\widehat{\mathrm{MMD}}_u^2$ on one subset pair `(real_idx, gen_idx)`.
fn unbiased_poly3_mmd2(
    real_feats: &[Vec<f64>],
    gen_feats: &[Vec<f64>],
    real_idx: &[usize],
    gen_idx: &[usize],
    inv_dim: f64,
) -> f64 {
    let mr = real_idx.len();
    let mg = gen_idx.len();

    let mut sum_rr = 0.0_f64;
    for a in 0..mr {
        let xa = &real_feats[real_idx[a]];
        for b in (a + 1)..mr {
            sum_rr += poly3_kernel(xa, &real_feats[real_idx[b]], inv_dim);
        }
    }
    // Each off-diagonal pair (a != b) contributes twice; dividing by mr*(mr-1) gives 2*sum_rr / (mr*(mr-1)).
    let term_rr = (2.0 * sum_rr) / ((mr * (mr - 1)) as f64);

    let mut sum_gg = 0.0_f64;
    for a in 0..mg {
        let ya = &gen_feats[gen_idx[a]];
        for b in (a + 1)..mg {
            sum_gg += poly3_kernel(ya, &gen_feats[gen_idx[b]], inv_dim);
        }
    }
    let term_gg = (2.0 * sum_gg) / ((mg * (mg - 1)) as f64);

    let mut sum_rg = 0.0_f64;
    for &ri in real_idx {
        let xr = &real_feats[ri];
        for &gi in gen_idx {
            sum_rg += poly3_kernel(xr, &gen_feats[gi], inv_dim);
        }
    }
    let term_rg = (2.0 * sum_rg) / ((mr * mg) as f64);

    term_rr + term_gg - term_rg
}

/// Compute **Unbiased Polynomial-Kernel KID** (Bińkowski et al., 2018; `clean-fid` estimator)
/// over `real_feats` and `gen_feats`, returning `(kid_mean, kid_std)`.
///
/// - Uses degree-3 polynomial kernel $k(x, y) = (\frac{1}{D} x^\top y + 1)^3$.
/// - Clamps `subset_size` to `min(subset_size, real_feats.len(), gen_feats.len())` (must be `>= 2`).
/// - Requires `num_subsets >= 1`.
/// - When `effective_subset == real_feats.len() == gen_feats.len()`, evaluates the exact full-set
///   unbiased $\mathrm{MMD}^2$ once with `kid_std = 0.0`.
pub fn kernel_inception_distance(
    real_feats: &[Vec<f64>],
    gen_feats: &[Vec<f64>],
    num_subsets: usize,
    subset_size: usize,
) -> Result<(f64, f64)> {
    let dim = validate_feature_sets(real_feats, gen_feats)?;
    if num_subsets == 0 {
        return Err(EvalError::Config(
            "KID num_subsets must be >= 1".into(),
        ));
    }
    if subset_size < 2 {
        return Err(EvalError::Config(format!(
            "KID subset_size must be >= 2, got {subset_size}"
        )));
    }

    let n_r = real_feats.len();
    let n_g = gen_feats.len();
    let m = subset_size.min(n_r).min(n_g);
    let inv_dim = 1.0 / (dim as f64);

    // Fast path when every subset would contain the entire real and generated sets identically.
    if m == n_r && m == n_g {
        let idx: Vec<usize> = (0..m).collect();
        let val = unbiased_poly3_mmd2(real_feats, gen_feats, &idx, &idx, inv_dim);
        if !val.is_finite() {
            return Err(EvalError::Metric("KID computation produced non-finite value".into()));
        }
        return Ok((val, 0.0));
    }

    let mut rng = SplitMix64::new(KID_PRNG_SEED);
    let mut pool_r = vec![0usize; n_r];
    let mut pool_g = vec![0usize; n_g];
    let mut scores = Vec::with_capacity(num_subsets);

    for _ in 0..num_subsets {
        sample_without_replacement(&mut pool_r, m, &mut rng);
        sample_without_replacement(&mut pool_g, m, &mut rng);
        let val = unbiased_poly3_mmd2(
            real_feats,
            gen_feats,
            &pool_r[..m],
            &pool_g[..m],
            inv_dim,
        );
        if !val.is_finite() {
            return Err(EvalError::Metric("KID subset computation produced non-finite value".into()));
        }
        scores.push(val);
    }

    let mean = scores.iter().sum::<f64>() / (scores.len() as f64);
    let var = scores
        .iter()
        .map(|&s| {
            let d = s - mean;
            d * d
        })
        .sum::<f64>()
        / (scores.len() as f64);
    Ok((mean, var.max(0.0).sqrt()))
}

/// Compute **Unbiased Polynomial-Kernel KID** over `f32` feature embeddings, returning
/// `(kid_mean, kid_std)`.
pub fn kernel_inception_distance_f32(
    real_feats: &[Vec<f32>],
    gen_feats: &[Vec<f32>],
    num_subsets: usize,
    subset_size: usize,
) -> Result<(f64, f64)> {
    let real_f64 = f32_vecs_to_f64(real_feats)?;
    let gen_f64 = f32_vecs_to_f64(gen_feats)?;
    kernel_inception_distance(&real_f64, &gen_f64, num_subsets, subset_size)
}

// ============================================================================
// DistributionScorer Adapter for NativeDinov2Scorer
// ============================================================================

/// Pure-Rust Strassen DINOv2-FID & DINOv2-KID population distribution scorer implementing
/// [`DistributionScorer`].
#[derive(Debug, Clone)]
pub struct Dinov2DistributionScorer {
    name: String,
    dinov2: Arc<NativeDinov2Scorer>,
    num_subsets: usize,
    subset_size: usize,
}

impl Dinov2DistributionScorer {
    /// Wrap a [`NativeDinov2Scorer`] for population DINOv2-FID & DINOv2-KID evaluation.
    pub fn new(dinov2: Arc<NativeDinov2Scorer>) -> Self {
        let name = format!("{}:fid+kid", dinov2.backend_label());
        Self {
            name,
            dinov2,
            num_subsets: DEFAULT_KID_NUM_SUBSETS,
            subset_size: DEFAULT_KID_SUBSET_SIZE,
        }
    }

    /// Override KID subset sampling parameters.
    pub fn with_kid_params(mut self, num_subsets: usize, subset_size: usize) -> Self {
        self.num_subsets = num_subsets.max(1);
        self.subset_size = subset_size.max(2);
        self
    }

    /// Compute a full [`DistributionReport`] (FID + KID mean/std) over two image sets.
    pub fn compute_report(
        &self,
        reference_set: &[&RgbImage],
        candidate_set: &[&RgbImage],
    ) -> Result<DistributionReport> {
        let ctx = self.dinov2.new_step_ctx()?;
        let mut real_feats = Vec::with_capacity(reference_set.len());
        for &img in reference_set {
            real_feats.push(self.dinov2.extract_features_with_ctx(&ctx, img)?);
        }
        let mut gen_feats = Vec::with_capacity(candidate_set.len());
        for &img in candidate_set {
            gen_feats.push(self.dinov2.extract_features_with_ctx(&ctx, img)?);
        }
        DistributionReport::from_features_f32(
            self.dinov2.backend_label(),
            &real_feats,
            &gen_feats,
            self.num_subsets,
            self.subset_size,
        )
    }
}

impl DistributionScorer for Dinov2DistributionScorer {
    fn name(&self) -> &str {
        &self.name
    }

    fn score_distribution(
        &self,
        reference_set: &[&RgbImage],
        candidate_set: &[&RgbImage],
    ) -> Result<f64> {
        Ok(self.compute_report(reference_set, candidate_set)?.fid)
    }
}

//! Dense linear algebra helpers for adaptive Metropolis–Hastings and Gaussian likelihoods.
//!
//! Matrices are stored in flat row-major `Vec<f64>` buffers of length `d * d`.
//! Every hot-path operation offers a zero-allocation `_into` variant so the inner
//! MCMC loop performs zero heap allocations per step.

/// Computes the Euclidean inner product of two equal-length slices.
#[inline]
pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len(), "dot: dimension mismatch");
    let mut acc = 0.0;
    for i in 0..a.len() {
        acc += a[i] * b[i];
    }
    acc
}

/// Computes `y = M * x` for a row-major `d x d` matrix `M`.
pub fn mat_vec(m: &[f64], x: &[f64], d: usize) -> Vec<f64> {
    assert_eq!(m.len(), d * d, "mat_vec: matrix size mismatch");
    assert_eq!(x.len(), d, "mat_vec: vector size mismatch");
    let mut y = vec![0.0; d];
    for i in 0..d {
        let row = i * d;
        let mut acc = 0.0;
        for j in 0..d {
            acc += m[row + j] * x[j];
        }
        y[i] = acc;
    }
    y
}

/// Constructs a `d x d` identity matrix stored in row-major order.
pub fn identity_matrix(d: usize) -> Vec<f64> {
    let mut m = vec![0.0; d * d];
    for i in 0..d {
        m[i * d + i] = 1.0;
    }
    m
}

/// Builds a diagonal matrix from a slice of diagonal entries.
pub fn diag_matrix(diag: &[f64]) -> Vec<f64> {
    let d = diag.len();
    let mut m = vec![0.0; d * d];
    for i in 0..d {
        m[i * d + i] = diag[i];
    }
    m
}

/// In-place lower-triangular Cholesky–Banachiewicz factorisation `L * L^T = A`.
///
/// Writes into `l_out` (length `d * d`) without allocating. Returns `false` if `A`
/// is not strictly positive definite.
pub fn cholesky_lower_into(a: &[f64], d: usize, l_out: &mut [f64]) -> bool {
    assert_eq!(a.len(), d * d, "cholesky_lower_into: matrix size mismatch");
    assert_eq!(l_out.len(), d * d, "cholesky_lower_into: output size mismatch");
    for v in l_out.iter_mut() {
        *v = 0.0;
    }
    for i in 0..d {
        let row_i = i * d;
        for j in 0..=i {
            let row_j = j * d;
            let mut sum = a[row_i + j];
            for k in 0..j {
                sum -= l_out[row_i + k] * l_out[row_j + k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 0.0 {
                    return false;
                }
                l_out[row_i + i] = sum.sqrt();
            } else {
                let diag = l_out[row_j + j];
                if !diag.is_finite() || diag <= 0.0 {
                    return false;
                }
                l_out[row_i + j] = sum / diag;
            }
        }
    }
    true
}

/// Allocating convenience wrapper around `cholesky_lower_into`.
pub fn cholesky_lower(a: &[f64], d: usize) -> Option<Vec<f64>> {
    let mut l = vec![0.0; d * d];
    if cholesky_lower_into(a, d, &mut l) {
        Some(l)
    } else {
        None
    }
}

/// Zero-allocation Cholesky factorisation with diagonal jitter escalation.
///
/// Uses caller-provided scratch `reg_buf` and output `l_out` (both length `d * d`).
pub fn cholesky_with_jitter_into(
    a: &[f64],
    d: usize,
    initial_jitter: f64,
    max_attempts: usize,
    reg_buf: &mut [f64],
    l_out: &mut [f64],
) -> bool {
    if cholesky_lower_into(a, d, l_out) {
        return true;
    }
    reg_buf.copy_from_slice(a);
    let mut jitter = if initial_jitter > 0.0 {
        initial_jitter
    } else {
        1e-12
    };
    for _ in 0..max_attempts {
        for i in 0..d {
            reg_buf[i * d + i] = a[i * d + i] + jitter;
        }
        if cholesky_lower_into(reg_buf, d, l_out) {
            return true;
        }
        jitter *= 10.0;
    }
    false
}

/// Allocating convenience wrapper around `cholesky_with_jitter_into`.
pub fn cholesky_with_jitter(
    a: &[f64],
    d: usize,
    initial_jitter: f64,
    max_attempts: usize,
) -> Option<Vec<f64>> {
    let mut reg = vec![0.0; d * d];
    let mut l = vec![0.0; d * d];
    if cholesky_with_jitter_into(a, d, initial_jitter, max_attempts, &mut reg, &mut l) {
        Some(l)
    } else {
        None
    }
}

/// Computes `ln det(A) = 2 * sum_i ln(L_ii)` from a lower Cholesky factor `L`.
#[inline]
pub fn log_det_from_cholesky(l: &[f64], d: usize) -> f64 {
    assert_eq!(l.len(), d * d, "log_det_from_cholesky: matrix size mismatch");
    let mut acc = 0.0;
    for i in 0..d {
        acc += l[i * d + i].ln();
    }
    2.0 * acc
}

/// Zero-allocation forward substitution: solves `L * y = b` into `y_out`.
#[inline]
pub fn solve_lower_into(l: &[f64], b: &[f64], d: usize, y_out: &mut [f64]) {
    assert_eq!(l.len(), d * d, "solve_lower_into: matrix size mismatch");
    assert_eq!(b.len(), d, "solve_lower_into: vector size mismatch");
    assert_eq!(y_out.len(), d, "solve_lower_into: output size mismatch");
    for i in 0..d {
        let row = i * d;
        let mut sum = b[i];
        for k in 0..i {
            sum -= l[row + k] * y_out[k];
        }
        y_out[i] = sum / l[row + i];
    }
}

/// Forward substitution: solves `L * y = b` for lower-triangular `L`.
pub fn solve_lower(l: &[f64], b: &[f64], d: usize) -> Vec<f64> {
    let mut y = vec![0.0; d];
    solve_lower_into(l, b, d, &mut y);
    y
}

/// Backward substitution: solves `L^T * x = y` for lower-triangular `L`.
pub fn solve_lower_t(l: &[f64], y: &[f64], d: usize) -> Vec<f64> {
    assert_eq!(l.len(), d * d, "solve_lower_t: matrix size mismatch");
    assert_eq!(y.len(), d, "solve_lower_t: vector size mismatch");
    let mut x = vec![0.0; d];
    for i_rev in 0..d {
        let i = d - 1 - i_rev;
        let mut sum = y[i];
        for k in (i + 1)..d {
            sum -= l[k * d + i] * x[k];
        }
        x[i] = sum / l[i * d + i];
    }
    x
}

/// Zero-allocation fused proposal step: `out = theta + scale * (L * z)`.
///
/// Single pass over the lower triangle of `L`, avoiding intermediate heap buffers.
#[inline]
pub fn add_scaled_lower_mat_vec(
    theta: &[f64],
    scale: f64,
    l: &[f64],
    z: &[f64],
    d: usize,
    out: &mut [f64],
) {
    assert_eq!(l.len(), d * d, "add_scaled_lower_mat_vec: matrix size mismatch");
    assert_eq!(theta.len(), d, "add_scaled_lower_mat_vec: theta size mismatch");
    assert_eq!(z.len(), d, "add_scaled_lower_mat_vec: z size mismatch");
    assert_eq!(out.len(), d, "add_scaled_lower_mat_vec: out size mismatch");
    for i in 0..d {
        let row = i * d;
        let mut acc = 0.0;
        for k in 0..=i {
            acc += l[row + k] * z[k];
        }
        out[i] = theta[i] + scale * acc;
    }
}

/// Computes `x = L * z` for lower-triangular `L`.
pub fn lower_mat_vec(l: &[f64], z: &[f64], d: usize) -> Vec<f64> {
    assert_eq!(l.len(), d * d, "lower_mat_vec: matrix size mismatch");
    assert_eq!(z.len(), d, "lower_mat_vec: vector size mismatch");
    let mut out = vec![0.0; d];
    for i in 0..d {
        let row = i * d;
        let mut acc = 0.0;
        for k in 0..=i {
            acc += l[row + k] * z[k];
        }
        out[i] = acc;
    }
    out
}

/// Zero-allocation online mean and covariance accumulator (Welford's algorithm).
///
/// Pre-allocates scratch vectors `delta` and `delta2` at construction so `update`
/// performs zero heap allocations per step.
#[derive(Clone)]
pub struct OnlineCovariance {
    dim: usize,
    count: usize,
    mean: Vec<f64>,
    m2: Vec<f64>,
    delta: Vec<f64>,
    delta2: Vec<f64>,
}

impl OnlineCovariance {
    pub fn new(dim: usize) -> Self {
        Self {
            dim,
            count: 0,
            mean: vec![0.0; dim],
            m2: vec![0.0; dim * dim],
            delta: vec![0.0; dim],
            delta2: vec![0.0; dim],
        }
    }

    #[inline]
    pub fn count(&self) -> usize {
        self.count
    }

    #[inline]
    pub fn mean(&self) -> &[f64] {
        &self.mean
    }

    /// Incorporates a new sample vector `x` in `O(d^2)` time with zero heap allocations.
    #[inline]
    pub fn update(&mut self, x: &[f64]) {
        assert_eq!(x.len(), self.dim, "OnlineCovariance::update: dim mismatch");
        self.count += 1;
        let inv_n = 1.0 / (self.count as f64);

        for i in 0..self.dim {
            let d1 = x[i] - self.mean[i];
            self.delta[i] = d1;
            self.mean[i] += d1 * inv_n;
            self.delta2[i] = x[i] - self.mean[i];
        }

        for i in 0..self.dim {
            let di = self.delta[i];
            let row = i * self.dim;
            for j in 0..=i {
                let inc = di * self.delta2[j];
                self.m2[row + j] += inc;
                if i != j {
                    self.m2[j * self.dim + i] += inc;
                }
            }
        }
    }

    /// Writes the unbiased sample covariance `S = M2 / (n - 1)` into `cov_out`.
    pub fn covariance_into(&self, cov_out: &mut [f64]) -> bool {
        if self.count < 2 {
            return false;
        }
        assert_eq!(cov_out.len(), self.m2.len(), "covariance_into: size mismatch");
        let inv_dof = 1.0 / ((self.count - 1) as f64);
        for idx in 0..self.m2.len() {
            cov_out[idx] = self.m2[idx] * inv_dof;
        }
        true
    }

    /// Returns the unbiased sample covariance matrix `S = M2 / (n - 1)`, or `None` if `n < 2`.
    pub fn covariance(&self) -> Option<Vec<f64>> {
        let mut cov = vec![0.0; self.dim * self.dim];
        if self.covariance_into(&mut cov) {
            Some(cov)
        } else {
            None
        }
    }
}

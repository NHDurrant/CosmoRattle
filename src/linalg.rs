//! Dense linear algebra helpers for adaptive Metropolis–Hastings and Gaussian likelihoods.
//!
//! Matrices are stored in flat row-major `Vec<f64>` buffers of length `d * d`.
//! This file uses Rattle's Rust dialect (automatic memory-safety proofs via checked
//! indexing and bounds verification).

/// Computes the Euclidean inner product of two equal-length slices.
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

/// Lower-triangular Cholesky–Banachiewicz factorisation `L` such that `L * L^T = A`.
///
/// Uses only the lower triangle of `a` (assumed symmetric). Returns `None` if `A`
/// is not strictly positive definite (a diagonal pivot is `<= 0.0` or non-finite).
pub fn cholesky_lower(a: &[f64], d: usize) -> Option<Vec<f64>> {
    assert_eq!(a.len(), d * d, "cholesky_lower: matrix size mismatch");
    let mut l = vec![0.0; d * d];
    for i in 0..d {
        for j in 0..=i {
            let mut sum = a[i * d + j];
            for k in 0..j {
                sum -= l[i * d + k] * l[j * d + k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 0.0 {
                    return None;
                }
                l[i * d + i] = sum.sqrt();
            } else {
                let diag = l[j * d + j];
                if !diag.is_finite() || diag <= 0.0 {
                    return None;
                }
                l[i * d + j] = sum / diag;
            }
        }
    }
    Some(l)
}

/// Cholesky factorisation with diagonal jitter escalation for near-singular covariances.
///
/// Attempts `A + eps * I` with `eps = 0`, then `initial_jitter * 10^attempt` up to
/// `max_attempts`. Useful when adaptive empirical covariances are briefly ill-conditioned.
pub fn cholesky_with_jitter(
    a: &[f64],
    d: usize,
    initial_jitter: f64,
    max_attempts: usize,
) -> Option<Vec<f64>> {
    if let Some(l) = cholesky_lower(a, d) {
        return Some(l);
    }
    let mut reg = a.to_vec();
    let mut jitter = if initial_jitter > 0.0 {
        initial_jitter
    } else {
        1e-12
    };
    for _ in 0..max_attempts {
        for i in 0..d {
            reg[i * d + i] = a[i * d + i] + jitter;
        }
        if let Some(l) = cholesky_lower(&reg, d) {
            return Some(l);
        }
        jitter *= 10.0;
    }
    None
}

/// Computes `ln det(A) = 2 * sum_i ln(L_ii)` from a lower Cholesky factor `L`.
pub fn log_det_from_cholesky(l: &[f64], d: usize) -> f64 {
    assert_eq!(l.len(), d * d, "log_det_from_cholesky: matrix size mismatch");
    let mut acc = 0.0;
    for i in 0..d {
        acc += l[i * d + i].ln();
    }
    2.0 * acc
}

/// Forward substitution: solves `L * y = b` for lower-triangular `L`.
pub fn solve_lower(l: &[f64], b: &[f64], d: usize) -> Vec<f64> {
    assert_eq!(l.len(), d * d, "solve_lower: matrix size mismatch");
    assert_eq!(b.len(), d, "solve_lower: vector size mismatch");
    let mut y = vec![0.0; d];
    for i in 0..d {
        let mut sum = b[i];
        for k in 0..i {
            sum -= l[i * d + k] * y[k];
        }
        y[i] = sum / l[i * d + i];
    }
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

/// Computes `x = L * z` for lower-triangular `L` (multivariate normal perturbation).
pub fn lower_mat_vec(l: &[f64], z: &[f64], d: usize) -> Vec<f64> {
    assert_eq!(l.len(), d * d, "lower_mat_vec: matrix size mismatch");
    assert_eq!(z.len(), d, "lower_mat_vec: vector size mismatch");
    let mut out = vec![0.0; d];
    for i in 0..d {
        let mut acc = 0.0;
        for k in 0..=i {
            acc += l[i * d + k] * z[k];
        }
        out[i] = acc;
    }
    out
}

/// Numerically stable online mean and covariance accumulator (Welford's algorithm).
///
/// Tracks `count`, running `mean`, and unnormalised cross-product matrix `m2` so
/// the sample covariance is `m2 / (count - 1)`.
#[derive(Clone)]
pub struct OnlineCovariance {
    dim: usize,
    count: usize,
    mean: Vec<f64>,
    m2: Vec<f64>,
}

impl OnlineCovariance {
    pub fn new(dim: usize) -> Self {
        Self {
            dim,
            count: 0,
            mean: vec![0.0; dim],
            m2: vec![0.0; dim * dim],
        }
    }

    pub fn count(&self) -> usize {
        self.count
    }

    pub fn mean(&self) -> &[f64] {
        &self.mean
    }

    /// Incorporates a new sample vector `x` in `O(d^2)` time.
    pub fn update(&mut self, x: &[f64]) {
        assert_eq!(x.len(), self.dim, "OnlineCovariance::update: dim mismatch");
        self.count += 1;
        let inv_n = 1.0 / (self.count as f64);

        let mut delta = vec![0.0; self.dim];
        let mut delta2 = vec![0.0; self.dim];
        for i in 0..self.dim {
            delta[i] = x[i] - self.mean[i];
            self.mean[i] += delta[i] * inv_n;
            delta2[i] = x[i] - self.mean[i];
        }

        for i in 0..self.dim {
            let di = delta[i];
            let row = i * self.dim;
            for j in 0..=i {
                let inc = di * delta2[j];
                self.m2[row + j] += inc;
                if i != j {
                    self.m2[j * self.dim + i] += inc;
                }
            }
        }
    }

    /// Returns the unbiased sample covariance matrix `S = M2 / (n - 1)`, or `None` if `n < 2`.
    pub fn covariance(&self) -> Option<Vec<f64>> {
        if self.count < 2 {
            return None;
        }
        let inv_dof = 1.0 / ((self.count - 1) as f64);
        let mut cov = vec![0.0; self.dim * self.dim];
        for idx in 0..self.m2.len() {
            cov[idx] = self.m2[idx] * inv_dof;
        }
        Some(cov)
    }
}

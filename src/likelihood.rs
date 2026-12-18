//! Cosmological priors, `LogPosterior` interface, Gaussian likelihoods, and a
//! flat LCDM toy BAO/distance likelihood.
//!
//! Units for `FlatLcdmToy`:
//! - Speed of light `c = 299792.458 km/s`
//! - Hubble constant `H0` in `km/s/Mpc`
//! - Comoving distance `D_C(z)` in `Mpc`

use crate::accept::within_bounds;
use crate::linalg::{cholesky_lower, dot, log_det_from_cholesky, solve_lower};

/// Speed of light in km/s.
pub const SPEED_OF_LIGHT_KM_S: f64 = 299_792.458;

/// Metadata and flat box prior bounds for a single cosmological parameter.
#[derive(Clone)]
pub struct ParameterSpec {
    pub name: &'static str,
    pub lower: f64,
    pub upper: f64,
    pub initial_step: f64,
}

/// Core interface implemented by cosmological log-posterior targets.
///
/// Implementations should return `f64::NEG_INFINITY` for points outside the
/// prior support or with non-finite physics outputs.
pub trait LogPosterior {
    fn dim(&self) -> usize;
    fn log_posterior(&self, theta: &[f64]) -> f64;
}

/// Uniform box prior over `[lower[i], upper[i]]`.
#[derive(Clone)]
pub struct FlatPrior {
    pub lower: Vec<f64>,
    pub upper: Vec<f64>,
}

impl FlatPrior {
    pub fn new(lower: Vec<f64>, upper: Vec<f64>) -> Self {
        assert_eq!(lower.len(), upper.len(), "FlatPrior: bound length mismatch");
        for i in 0..lower.len() {
            assert!(lower[i] < upper[i], "FlatPrior: require lower < upper");
        }
        Self { lower, upper }
    }

    pub fn dim(&self) -> usize {
        self.lower.len()
    }

    /// Returns `0.0` inside the box (unnormalised constant log-density) or `-inf` outside.
    pub fn log_prior(&self, theta: &[f64]) -> f64 {
        if theta.len() != self.lower.len() {
            return f64::NEG_INFINITY;
        }
        for i in 0..theta.len() {
            if !within_bounds(theta[i], self.lower[i], self.upper[i]) {
                return f64::NEG_INFINITY;
            }
        }
        0.0
    }
}

/// Independent Gaussian prior `prod_i N(mean[i], std[i]^2)` (up to additive constant).
#[derive(Clone)]
pub struct GaussianPrior {
    pub mean: Vec<f64>,
    pub std: Vec<f64>,
}

impl GaussianPrior {
    pub fn new(mean: Vec<f64>, std: Vec<f64>) -> Self {
        assert_eq!(mean.len(), std.len(), "GaussianPrior: length mismatch");
        for &s in &std {
            assert!(s > 0.0 && s.is_finite(), "GaussianPrior: std must be positive finite");
        }
        Self { mean, std }
    }

    pub fn log_prior(&self, theta: &[f64]) -> f64 {
        let mut chi2 = 0.0;
        for i in 0..self.mean.len() {
            let z = (theta[i] - self.mean[i]) / self.std[i];
            chi2 += z * z;
        }
        -0.5 * chi2
    }
}

/// Exact multivariate Gaussian log-likelihood (and optional flat box prior):
///
/// `ln L(theta) = -0.5 * (theta - mu)^T Cov^-1 (theta - mu) - 0.5 * (d ln(2 pi) + ln det Cov)`.
///
/// Precomputes the lower Cholesky factor `L` of `Cov` once at construction time so
/// each evaluation needs only one `O(d^2)` forward solve.
#[derive(Clone)]
pub struct MultivariateGaussian {
    mean: Vec<f64>,
    chol: Vec<f64>,
    log_norm: f64,
    prior: Option<FlatPrior>,
}

impl MultivariateGaussian {
    pub fn new(mean: Vec<f64>, cov: &[f64], prior: Option<FlatPrior>) -> Self {
        let d = mean.len();
        assert_eq!(cov.len(), d * d, "MultivariateGaussian: cov size mismatch");
        let chol = cholesky_lower(cov, d).expect("MultivariateGaussian: cov must be SPD");
        let log_det = log_det_from_cholesky(&chol, d);
        let two_pi = 6.283_185_307_179_586_476_925_f64;
        let log_norm = -0.5 * ((d as f64) * two_pi.ln() + log_det);
        Self {
            mean,
            chol,
            log_norm,
            prior,
        }
    }

    pub fn log_likelihood(&self, theta: &[f64]) -> f64 {
        let d = self.mean.len();
        let mut diff = vec![0.0; d];
        for i in 0..d {
            diff[i] = theta[i] - self.mean[i];
        }
        let y = solve_lower(&self.chol, &diff, d);
        self.log_norm - 0.5 * dot(&y, &y)
    }
}

impl LogPosterior for MultivariateGaussian {
    fn dim(&self) -> usize {
        self.mean.len()
    }

    fn log_posterior(&self, theta: &[f64]) -> f64 {
        if let Some(ref p) = self.prior {
            if !p.log_prior(theta).is_finite() {
                return f64::NEG_INFINITY;
            }
        }
        self.log_likelihood(theta)
    }
}

/// Dimensionless Hubble parameter `E(z) = H(z) / H0` for flat LCDM.
pub fn flat_lcdm_ez(z: f64, omega_m: f64) -> f64 {
    let one_plus_z = 1.0 + z;
    let om_term = omega_m * one_plus_z * one_plus_z * one_plus_z;
    let ol_term = 1.0 - omega_m;
    (om_term + ol_term).sqrt()
}

/// Flat LCDM comoving radial distance `D_C(z)` in Mpc using composite Simpson's rule.
///
/// `n_sub` is forced even and at least 2 so Simpson's rule is always valid.
pub fn flat_lcdm_comoving_distance(z: f64, h0: f64, omega_m: f64, n_sub: usize) -> f64 {
    if z <= 0.0 {
        return 0.0;
    }
    let n = if n_sub < 2 {
        2
    } else if n_sub % 2 == 1 {
        n_sub + 1
    } else {
        n_sub
    };
    let h = z / (n as f64);
    let mut sum = 1.0 / flat_lcdm_ez(0.0, omega_m) + 1.0 / flat_lcdm_ez(z, omega_m);
    for i in 1..n {
        let zi = (i as f64) * h;
        let coeff = if i % 2 == 1 { 4.0 } else { 2.0 };
        sum += coeff / flat_lcdm_ez(zi, omega_m);
    }
    (SPEED_OF_LIGHT_KM_S / h0) * (h / 3.0) * sum
}

/// Flat LCDM luminosity distance `D_L(z) = (1 + z) D_C(z)` in Mpc.
pub fn flat_lcdm_luminosity_distance(z: f64, h0: f64, omega_m: f64, n_sub: usize) -> f64 {
    (1.0 + z) * flat_lcdm_comoving_distance(z, h0, omega_m, n_sub)
}

/// Flat LCDM distance modulus `mu(z) = 5 log10(D_L(z) / 10 pc)`.
pub fn flat_lcdm_distance_modulus(z: f64, h0: f64, omega_m: f64, n_sub: usize) -> f64 {
    let d_l = flat_lcdm_luminosity_distance(z, h0, omega_m, n_sub);
    5.0 * d_l.log10() + 25.0
}

/// Toy flat LCDM likelihood combining diagonal distance-modulus `mu(z)` and `H(z)` measurements.
///
/// Parameter vector is `theta = [H0, Omega_m]`.
#[derive(Clone)]
pub struct FlatLcdmToy {
    pub z_mu: Vec<f64>,
    pub mu_obs: Vec<f64>,
    pub mu_err: Vec<f64>,
    pub z_hz: Vec<f64>,
    pub hz_obs: Vec<f64>,
    pub hz_err: Vec<f64>,
    pub n_quad: usize,
    pub prior: FlatPrior,
}

impl FlatLcdmToy {
    pub fn chi2(&self, h0: f64, omega_m: f64) -> f64 {
        let mut chi2 = 0.0;
        for i in 0..self.z_mu.len() {
            let model = flat_lcdm_distance_modulus(self.z_mu[i], h0, omega_m, self.n_quad);
            let r = (model - self.mu_obs[i]) / self.mu_err[i];
            chi2 += r * r;
        }
        for i in 0..self.z_hz.len() {
            let model = h0 * flat_lcdm_ez(self.z_hz[i], omega_m);
            let r = (model - self.hz_obs[i]) / self.hz_err[i];
            chi2 += r * r;
        }
        chi2
    }
}

impl LogPosterior for FlatLcdmToy {
    fn dim(&self) -> usize {
        2
    }

    fn log_posterior(&self, theta: &[f64]) -> f64 {
        if !self.prior.log_prior(theta).is_finite() {
            return f64::NEG_INFINITY;
        }
        let h0 = theta[0];
        let omega_m = theta[1];
        if h0 <= 0.0 || omega_m < 0.0 || omega_m > 1.0 {
            return f64::NEG_INFINITY;
        }
        let chi2 = self.chi2(h0, omega_m);
        if !chi2.is_finite() {
            return f64::NEG_INFINITY;
        }
        -0.5 * chi2
    }
}

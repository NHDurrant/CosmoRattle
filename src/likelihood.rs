//! Cosmological priors, `LogPosterior` interface, zero-allocation Gaussian likelihoods,
//! and a Gauss–Legendre flat LCDM distance-modulus + H(z) likelihood.
//!
//! Units for `FlatLcdmToy`:
//! - Speed of light `c = 299792.458 km/s`
//! - Hubble constant `H0` in `km/s/Mpc`
//! - Comoving distance `D_C(z)` in `Mpc`

use crate::distributions::{TWO_PI, within_bounds};
use crate::linalg::{cholesky_lower, dot, log_det_from_cholesky, solve_lower_into};

/// Speed of light in km/s.
pub const SPEED_OF_LIGHT_KM_S: f64 = 299_792.458;

/// Stack fast-path dimension limit for `MultivariateGaussian::log_likelihood`.
const STACK_DIM_LIMIT: usize = 32;

/// 16-point Gauss–Legendre nodes and weights mapped to `[0, 1]`.
///
/// Gives relative error `< 4e-15` for flat LCDM comoving distance integrals over
/// `z in [0, 3]` with 4x fewer `sqrt` evaluations than 64-step Simpson's rule.
const GL16_UNIT: [(f64, f64); 16] = [
    (5.299_532_504_175_030_74e-03, 1.357_622_970_587_702_91e-02),
    (2.771_248_846_338_369_99e-02, 3.112_676_196_932_388_78e-02),
    (6.718_439_880_608_412_24e-02, 4.757_925_584_124_644_84e-02),
    (1.222_977_958_224_985_01e-01, 6.231_448_562_776_697_31e-02),
    (1.910_618_777_986_781_15e-01, 7.479_799_440_828_840_96e-02),
    (2.709_916_111_713_863_15e-01, 8.457_825_969_750_128_18e-02),
    (3.591_982_246_103_705_42e-01, 9.130_170_752_246_180_58e-02),
    (4.524_937_450_811_812_87e-01, 9.472_530_522_753_423_72e-02),
    (5.475_062_549_188_187_69e-01, 9.472_530_522_753_423_72e-02),
    (6.408_017_753_896_294_58e-01, 9.130_170_752_246_180_58e-02),
    (7.290_083_888_286_136_29e-01, 8.457_825_969_750_128_18e-02),
    (8.089_381_222_013_218_85e-01, 7.479_799_440_828_840_96e-02),
    (8.777_022_041_775_015_55e-01, 6.231_448_562_776_697_31e-02),
    (9.328_156_011_939_159_33e-01, 4.757_925_584_124_644_84e-02),
    (9.722_875_115_366_163_00e-01, 3.112_676_196_932_388_78e-02),
    (9.947_004_674_958_249_69e-01, 1.357_622_970_587_702_91e-02),
];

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
/// Implementations should return `f64::NEG_INFINITY` for points outside prior
/// support or with non-finite physics outputs.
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

    #[inline]
    pub fn dim(&self) -> usize {
        self.lower.len()
    }

    /// Returns `0.0` inside the box or `-inf` outside.
    #[inline]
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
    pub inv_std: Vec<f64>,
}

impl GaussianPrior {
    pub fn new(mean: Vec<f64>, std: Vec<f64>) -> Self {
        assert_eq!(mean.len(), std.len(), "GaussianPrior: length mismatch");
        let mut inv_std = Vec::with_capacity(std.len());
        for &s in &std {
            assert!(
                s > 0.0 && s.is_finite(),
                "GaussianPrior: std must be positive finite"
            );
            inv_std.push(1.0 / s);
        }
        Self { mean, inv_std }
    }

    #[inline]
    pub fn log_prior(&self, theta: &[f64]) -> f64 {
        let mut chi2 = 0.0;
        for i in 0..self.mean.len() {
            let z = (theta[i] - self.mean[i]) * self.inv_std[i];
            chi2 += z * z;
        }
        -0.5 * chi2
    }
}

/// Exact multivariate Gaussian log-likelihood (with optional flat box prior):
///
/// `ln L(theta) = -0.5 * (theta - mu)^T Cov^-1 (theta - mu) - 0.5 * (d ln(2 pi) + ln det Cov)`.
///
/// Precomputes the lower Cholesky factor `L` once at construction and uses a
/// stack fast path for `d <= 32` so every evaluation allocates zero heap memory.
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
        let log_norm = -0.5 * ((d as f64) * TWO_PI.ln() + log_det);
        Self {
            mean,
            chol,
            log_norm,
            prior,
        }
    }

    #[inline]
    pub fn log_likelihood(&self, theta: &[f64]) -> f64 {
        let d = self.mean.len();
        if d <= STACK_DIM_LIMIT {
            let mut diff = [0.0_f64; STACK_DIM_LIMIT];
            let mut y = [0.0_f64; STACK_DIM_LIMIT];
            for i in 0..d {
                diff[i] = theta[i] - self.mean[i];
            }
            solve_lower_into(&self.chol, &diff[..d], d, &mut y[..d]);
            self.log_norm - 0.5 * dot(&y[..d], &y[..d])
        } else {
            let mut diff = vec![0.0; d];
            let mut y = vec![0.0; d];
            for i in 0..d {
                diff[i] = theta[i] - self.mean[i];
            }
            solve_lower_into(&self.chol, &diff, d, &mut y);
            self.log_norm - 0.5 * dot(&y, &y)
        }
    }
}

impl LogPosterior for MultivariateGaussian {
    #[inline]
    fn dim(&self) -> usize {
        self.mean.len()
    }

    #[inline]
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
#[inline]
pub fn flat_lcdm_ez(z: f64, omega_m: f64) -> f64 {
    let one_plus_z = 1.0 + z;
    let ez_sq = omega_m * one_plus_z * one_plus_z * one_plus_z + (1.0 - omega_m);
    if ez_sq <= 0.0 {
        f64::NAN
    } else {
        ez_sq.sqrt()
    }
}

/// Flat LCDM comoving radial distance `D_C(z)` in Mpc using 16-point Gauss–Legendre quadrature.
///
/// Relative error is `< 4e-15` across `z in [0, 3]` with 16 integrand evaluations.
#[inline]
pub fn flat_lcdm_comoving_distance(z: f64, h0: f64, omega_m: f64) -> f64 {
    if z <= 0.0 {
        return 0.0;
    }
    let ol = 1.0 - omega_m;
    let mut sum = 0.0;
    for &(u, w) in &GL16_UNIT {
        let one_plus_zi = 1.0 + z * u;
        let ez_sq = omega_m * one_plus_zi * one_plus_zi * one_plus_zi + ol;
        if ez_sq <= 0.0 {
            return f64::NAN;
        }
        sum += w / ez_sq.sqrt();
    }
    (SPEED_OF_LIGHT_KM_S / h0) * z * sum
}

/// Flat LCDM luminosity distance `D_L(z) = (1 + z) D_C(z)` in Mpc.
#[inline]
pub fn flat_lcdm_luminosity_distance(z: f64, h0: f64, omega_m: f64) -> f64 {
    (1.0 + z) * flat_lcdm_comoving_distance(z, h0, omega_m)
}

/// Flat LCDM distance modulus `mu(z) = 5 log10(D_L(z) / 10 pc)`.
#[inline]
pub fn flat_lcdm_distance_modulus(z: f64, h0: f64, omega_m: f64) -> f64 {
    let d_l = flat_lcdm_luminosity_distance(z, h0, omega_m);
    5.0 * d_l.log10() + 25.0
}

/// Toy flat LCDM likelihood combining diagonal distance-modulus `mu(z)` and `H(z)` measurements.
///
/// Parameter vector is `theta = [H0, Omega_m]`. Precomputes inverse uncertainties
/// (`1 / sigma`) so each likelihood evaluation uses multiplications rather than divisions.
#[derive(Clone)]
pub struct FlatLcdmToy {
    pub z_mu: Vec<f64>,
    pub mu_obs: Vec<f64>,
    pub inv_mu_err: Vec<f64>,
    pub z_hz: Vec<f64>,
    pub hz_obs: Vec<f64>,
    pub inv_hz_err: Vec<f64>,
    pub prior: FlatPrior,
}

impl FlatLcdmToy {
    pub fn new(
        z_mu: Vec<f64>,
        mu_obs: Vec<f64>,
        mu_err: Vec<f64>,
        z_hz: Vec<f64>,
        hz_obs: Vec<f64>,
        hz_err: Vec<f64>,
        prior: FlatPrior,
    ) -> Self {
        assert_eq!(z_mu.len(), mu_obs.len());
        assert_eq!(z_mu.len(), mu_err.len());
        assert_eq!(z_hz.len(), hz_obs.len());
        assert_eq!(z_hz.len(), hz_err.len());
        let inv_mu_err = mu_err.iter().map(|&e| 1.0 / e).collect();
        let inv_hz_err = hz_err.iter().map(|&e| 1.0 / e).collect();
        Self {
            z_mu,
            mu_obs,
            inv_mu_err,
            z_hz,
            hz_obs,
            inv_hz_err,
            prior,
        }
    }

    #[inline]
    pub fn chi2(&self, h0: f64, omega_m: f64) -> f64 {
        let mut chi2 = 0.0;
        for i in 0..self.z_mu.len() {
            let model = flat_lcdm_distance_modulus(self.z_mu[i], h0, omega_m);
            let r = (model - self.mu_obs[i]) * self.inv_mu_err[i];
            chi2 += r * r;
        }
        for i in 0..self.z_hz.len() {
            let model = h0 * flat_lcdm_ez(self.z_hz[i], omega_m);
            let r = (model - self.hz_obs[i]) * self.inv_hz_err[i];
            chi2 += r * r;
        }
        chi2
    }
}

impl LogPosterior for FlatLcdmToy {
    #[inline]
    fn dim(&self) -> usize {
        2
    }

    #[inline]
    fn log_posterior(&self, theta: &[f64]) -> f64 {
        if !self.prior.log_prior(theta).is_finite() {
            return f64::NEG_INFINITY;
        }
        let h0 = theta[0];
        let omega_m = theta[1];
        if h0 <= 0.0 || omega_m < 0.0 {
            return f64::NEG_INFINITY;
        }
        let chi2 = self.chi2(h0, omega_m);
        if !chi2.is_finite() {
            return f64::NEG_INFINITY;
        }
        -0.5 * chi2
    }
}

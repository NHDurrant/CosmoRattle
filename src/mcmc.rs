//! Adaptive Metropolis–Hastings sampler (Haario et al. 2001) with optional
//! Robbins–Monro log-scale tuning and multi-chain convergence diagnostics.
//!
//! Optimal Gaussian proposal scaling follows Gelman, Roberts & Gilks (1996):
//! `s_d = 2.38^2 / d`.

use crate::accept::{mh_accept, retained_samples};
use crate::diagnostics::{ChainSummary, summarise_parameter};
use crate::likelihood::LogPosterior;
use crate::linalg::{
    OnlineCovariance, cholesky_with_jitter, diag_matrix, lower_mat_vec,
};
use crate::prng::Rng;

/// Configuration for a single-chain or multi-chain Adaptive Metropolis run.
#[derive(Clone)]
pub struct McmcConfig {
    /// Total MH iterations per chain (including burn-in).
    pub n_steps: usize,
    /// Number of initial steps discarded before recording samples.
    pub burn_in: usize,
    /// Keep every `thin`-th post-burn-in draw (`thin >= 1`).
    pub thin: usize,
    /// Number of steps before enabling empirical covariance adaptation.
    pub adapt_start: usize,
    /// Recompute the proposal Cholesky factor every `adapt_interval` steps.
    pub adapt_interval: usize,
    /// Small diagonal regularisation added to the proposal covariance (`epsilon * I`).
    pub adapt_jitter: f64,
    /// Optional Robbins–Monro scale tuning targeting ~0.234 acceptance during burn-in.
    pub tune_scale: bool,
    /// Initial global scale multiplier (defaults to `2.38^2 / d` when `None`).
    pub scale_sq_override: Option<f64>,
    /// Master 64-bit seed used to derive independent chain streams.
    pub seed: u64,
}

impl McmcConfig {
    pub fn default_with_steps(n_steps: usize, burn_in: usize, seed: u64) -> Self {
        Self {
            n_steps,
            burn_in,
            thin: 1,
            adapt_start: 200,
            adapt_interval: 50,
            adapt_jitter: 1e-8,
            tune_scale: true,
            scale_sq_override: None,
            seed,
        }
    }
}

/// Output of a single Markov chain.
#[derive(Clone)]
pub struct Chain {
    pub dim: usize,
    /// Flat row-major buffer of retained post-burn-in draws (`n_retained * dim`).
    pub samples: Vec<f64>,
    pub log_posteriors: Vec<f64>,
    pub n_accepted: usize,
    pub n_steps: usize,
    pub final_scale_sq: f64,
}

impl Chain {
    pub fn n_retained(&self) -> usize {
        self.log_posteriors.len()
    }

    pub fn acceptance_rate(&self) -> f64 {
        if self.n_steps == 0 {
            0.0
        } else {
            (self.n_accepted as f64) / (self.n_steps as f64)
        }
    }

    /// Extracts the trace of parameter `param_idx` as a `Vec<f64>`.
    pub fn parameter_trace(&self, param_idx: usize) -> Vec<f64> {
        assert!(param_idx < self.dim, "parameter_trace: index out of bounds");
        let n = self.n_retained();
        let mut out = Vec::with_capacity(n);
        for s in 0..n {
            out.push(self.samples[s * self.dim + param_idx]);
        }
        out
    }
}

/// Result of running multiple independent chains together with diagnostics.
#[derive(Clone)]
pub struct SamplerResult {
    pub chains: Vec<Chain>,
    pub summaries: Vec<ChainSummary>,
}

impl SamplerResult {
    pub fn max_rhat(&self) -> f64 {
        let mut m = 0.0;
        for s in &self.summaries {
            if s.rhat > m || s.rhat.is_nan() {
                m = s.rhat;
            }
        }
        m
    }

    pub fn min_ess(&self) -> f64 {
        let mut m = f64::INFINITY;
        for s in &self.summaries {
            if s.ess < m {
                m = s.ess;
            }
        }
        m
    }

    pub fn mean_acceptance_rate(&self) -> f64 {
        if self.chains.is_empty() {
            return 0.0;
        }
        let mut acc = 0.0;
        for c in &self.chains {
            acc += c.acceptance_rate();
        }
        acc / (self.chains.len() as f64)
    }
}

/// Runs a single Adaptive Metropolis–Hastings chain.
pub fn run_adaptive_mh<P: LogPosterior>(
    target: &P,
    initial: &[f64],
    initial_cov: &[f64],
    config: &McmcConfig,
    chain_id: u64,
) -> Chain {
    let d = target.dim();
    assert_eq!(initial.len(), d, "run_adaptive_mh: initial dim mismatch");
    assert_eq!(initial_cov.len(), d * d, "run_adaptive_mh: cov size mismatch");
    assert!(config.thin >= 1, "run_adaptive_mh: thin must be >= 1");

    let mut rng = Rng::for_chain(config.seed, chain_id);
    let mut theta = initial.to_vec();
    let mut log_p = target.log_posterior(&theta);
    assert!(
        log_p.is_finite(),
        "run_adaptive_mh: initial point must have finite log-posterior"
    );

    let mut scale_sq = match config.scale_sq_override {
        Some(v) => v,
        None => (2.38 * 2.38) / (d as f64),
    };
    let mut base_cov = initial_cov.to_vec();
    let mut prop_chol = cholesky_with_jitter(&base_cov, d, config.adapt_jitter, 12)
        .expect("run_adaptive_mh: initial_cov must be positive definite");

    let mut online_cov = OnlineCovariance::new(d);
    online_cov.update(&theta);

    let n_keep = retained_samples(config.n_steps, config.burn_in, config.thin);
    let mut samples = Vec::with_capacity(n_keep * d);
    let mut log_posteriors = Vec::with_capacity(n_keep);
    let mut n_accepted: usize = 0;

    let target_accept = if d == 1 { 0.44 } else { 0.234 };
    let mut z = vec![0.0; d];
    let mut proposal = vec![0.0; d];

    for step in 0..config.n_steps {
        for i in 0..d {
            z[i] = rng.next_standard_normal();
        }
        let step_vec = lower_mat_vec(&prop_chol, &z, d);
        let scale = scale_sq.sqrt();
        for i in 0..d {
            proposal[i] = theta[i] + scale * step_vec[i];
        }

        let log_p_prop = target.log_posterior(&proposal);
        let u = rng.next_f64_open();
        let accepted = mh_accept(log_p, log_p_prop, u);
        if accepted {
            theta.copy_from_slice(&proposal);
            log_p = log_p_prop;
            n_accepted += 1;
        }

        // Track full chain trajectory for covariance adaptation during burn-in / adaptation.
        if step < config.burn_in || config.adapt_interval > 0 {
            online_cov.update(&theta);
        }

        // Robbins–Monro log-scale tuning during burn-in only (preserves ergodicity post-burn-in).
        if config.tune_scale && step < config.burn_in {
            let gamma = 1.0 / ((step as f64) + 10.0).powf(0.6);
            let ind = if accepted { 1.0 } else { 0.0 };
            let log_s = (scale_sq.ln() + gamma * (ind - target_accept)).clamp(-15.0, 15.0);
            scale_sq = log_s.exp();
        }

        // Haario et al. (2001) covariance update during burn-in.
        if config.adapt_interval > 0
            && step >= config.adapt_start
            && step < config.burn_in
            && (step - config.adapt_start) % config.adapt_interval == 0
        {
            if let Some(emp) = online_cov.covariance() {
                base_cov = emp;
                for i in 0..d {
                    base_cov[i * d + i] += config.adapt_jitter;
                }
                if let Some(l) = cholesky_with_jitter(&base_cov, d, config.adapt_jitter, 12) {
                    prop_chol = l;
                }
            }
        }

        if step >= config.burn_in && (step - config.burn_in) % config.thin == 0 {
            samples.extend_from_slice(&theta);
            log_posteriors.push(log_p);
        }
    }

    Chain {
        dim: d,
        samples,
        log_posteriors,
        n_accepted,
        n_steps: config.n_steps,
        final_scale_sq: scale_sq,
    }
}

/// Runs multiple independent Adaptive MH chains and computes per-parameter split-R-hat & ESS.
pub fn run_multi_chain<P: LogPosterior>(
    target: &P,
    initials: &[Vec<f64>],
    initial_stds: &[f64],
    config: &McmcConfig,
) -> SamplerResult {
    let d = target.dim();
    assert!(!initials.is_empty(), "run_multi_chain: need at least 1 chain");
    assert_eq!(initial_stds.len(), d, "run_multi_chain: std length mismatch");

    let mut var_diag = vec![0.0; d];
    for i in 0..d {
        var_diag[i] = initial_stds[i] * initial_stds[i];
    }
    let init_cov = diag_matrix(&var_diag);

    let mut chains = Vec::with_capacity(initials.len());
    for (idx, init) in initials.iter().enumerate() {
        chains.push(run_adaptive_mh(target, init, &init_cov, config, idx as u64));
    }

    let mut summaries = Vec::with_capacity(d);
    for p in 0..d {
        let traces: Vec<Vec<f64>> = chains.iter().map(|c| c.parameter_trace(p)).collect();
        let refs: Vec<&[f64]> = traces.iter().map(|t| t.as_slice()).collect();
        summaries.push(summarise_parameter(&refs));
    }

    SamplerResult { chains, summaries }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::likelihood::MultivariateGaussian;

    #[test]
    fn test_2d_correlated_gaussian_recovery() {
        let mean = vec![1.5, -2.0];
        let cov = vec![1.0, 0.8, 0.8, 2.0];
        let target = MultivariateGaussian::new(mean.clone(), &cov, None);
        let config = McmcConfig {
            n_steps: 20_000,
            burn_in: 4_000,
            thin: 2,
            adapt_start: 300,
            adapt_interval: 100,
            adapt_jitter: 1e-8,
            tune_scale: true,
            scale_sq_override: None,
            seed: 42,
        };
        let initials = vec![
            vec![0.0, 0.0],
            vec![3.0, -4.0],
            vec![-1.0, 1.0],
            vec![4.0, 1.0],
        ];
        let res = run_multi_chain(&target, &initials, &[0.5, 0.5], &config);
        assert!(res.max_rhat() < 1.02, "R-hat too high: {}", res.max_rhat());
        assert!((res.summaries[0].mean - mean[0]).abs() < 0.08);
        assert!((res.summaries[1].mean - mean[1]).abs() < 0.12);
        assert!(res.min_ess() > 500.0, "ESS too low: {}", res.min_ess());
    }
}

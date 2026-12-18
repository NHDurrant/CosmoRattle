//! Zero-allocation Adaptive Metropolis–Hastings sampler (Haario et al. 2001),
//! parallel multi-chain runner, and GetDist/Cobaya chain exporter.
//!
//! Optimal Gaussian proposal scaling follows Gelman, Roberts & Gilks (1996):
//! `s_d = 2.38^2 / d`. Both empirical covariance updates and Robbins–Monro scale
//! tuning are strictly confined to `step < burn_in` (enforced by plain-Rattle
//! `accept::should_adapt_step`), guaranteeing exact Markov stationarity for all
//! recorded samples.

use std::fs::File;
use std::io::{self, Write};
use std::sync::Arc;
use std::thread;

use crate::accept::{retained_samples, should_adapt_step, should_record_step};
use crate::diagnostics::{ChainSummary, summarise_parameter};
use crate::distributions::{NormalSampler, mh_accept};
use crate::likelihood::LogPosterior;
use crate::linalg::{
    OnlineCovariance, add_scaled_lower_mat_vec, cholesky_with_jitter_into, diag_matrix,
};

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
    /// Recompute the proposal Cholesky factor every `adapt_interval` steps (`0` disables).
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
    #[inline]
    pub fn n_retained(&self) -> usize {
        self.log_posteriors.len()
    }

    #[inline]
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

    pub fn max_r_minus_1(&self) -> f64 {
        let mut m = 0.0;
        for s in &self.summaries {
            if s.r_minus_1 > m || s.r_minus_1.is_nan() {
                m = s.r_minus_1;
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

/// Runs a single Adaptive Metropolis–Hastings chain with zero inner-loop heap allocations.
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

    let mut sampler = NormalSampler::for_chain(config.seed, chain_id);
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
    let mut scale = scale_sq.sqrt();

    let mut emp_cov = vec![0.0; d * d];
    let mut reg_buf = vec![0.0; d * d];
    let mut prop_chol = vec![0.0; d * d];
    let mut cand_chol = vec![0.0; d * d];
    assert!(
        cholesky_with_jitter_into(
            initial_cov,
            d,
            config.adapt_jitter,
            12,
            &mut reg_buf,
            &mut prop_chol,
        ),
        "run_adaptive_mh: initial_cov must be positive definite"
    );

    let adapt_enabled = config.adapt_interval > 0 && config.burn_in > 0;
    let mut online_cov = OnlineCovariance::new(d);
    if adapt_enabled {
        online_cov.update(&theta);
    }

    let n_keep = retained_samples(config.n_steps, config.burn_in, config.thin);
    let mut samples = Vec::with_capacity(n_keep * d);
    let mut log_posteriors = Vec::with_capacity(n_keep);
    let mut n_accepted: usize = 0;

    let target_accept = if d == 1 { 0.44 } else { 0.234 };
    let mut z = vec![0.0; d];
    let mut proposal = vec![0.0; d];

    for step in 0..config.n_steps {
        sampler.fill_standard_normals(&mut z);
        add_scaled_lower_mat_vec(&theta, scale, &prop_chol, &z, d, &mut proposal);

        let log_p_prop = target.log_posterior(&proposal);
        let u = sampler.next_f64_open();
        let accepted = mh_accept(log_p, log_p_prop, u);
        if accepted {
            theta.copy_from_slice(&proposal);
            log_p = log_p_prop;
            n_accepted += 1;
        }

        // Only update empirical covariance during burn-in (zero wasted O(d^2) work post-burn-in).
        if adapt_enabled && step < config.burn_in {
            online_cov.update(&theta);
        }

        // Robbins–Monro log-scale tuning during burn-in only.
        if config.tune_scale && step < config.burn_in {
            let gamma = 1.0 / ((step as f64) + 10.0).powf(0.6);
            let ind = if accepted { 1.0 } else { 0.0 };
            let log_s = (scale_sq.ln() + gamma * (ind - target_accept)).clamp(-15.0, 15.0);
            scale_sq = log_s.exp();
            scale = scale_sq.sqrt();
        }

        // Haario et al. (2001) empirical covariance adaptation strictly during burn-in.
        if should_adapt_step(step, config.burn_in, config.adapt_start, config.adapt_interval)
            && online_cov.covariance_into(&mut emp_cov)
        {
            for i in 0..d {
                emp_cov[i * d + i] += config.adapt_jitter;
            }
            if cholesky_with_jitter_into(
                &emp_cov,
                d,
                config.adapt_jitter,
                12,
                &mut reg_buf,
                &mut cand_chol,
            ) {
                prop_chol.copy_from_slice(&cand_chol);
            }
        }

        if should_record_step(step, config.burn_in, config.thin) {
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

fn summarise_chains(chains: Vec<Chain>, d: usize) -> SamplerResult {
    let mut summaries = Vec::with_capacity(d);
    for p in 0..d {
        let traces: Vec<Vec<f64>> = chains.iter().map(|c| c.parameter_trace(p)).collect();
        let refs: Vec<&[f64]> = traces.iter().map(|t| t.as_slice()).collect();
        summaries.push(summarise_parameter(&refs));
    }
    SamplerResult { chains, summaries }
}

/// Runs multiple independent Adaptive MH chains sequentially.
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
    summarise_chains(chains, d)
}

/// Runs multiple independent Adaptive MH chains in parallel across OS threads.
///
/// Produces bit-for-bit identical chains to `run_multi_chain` because each thread
/// derives its own deterministic `NormalSampler::for_chain(config.seed, chain_id)`.
pub fn run_multi_chain_parallel<P: LogPosterior + Send + Sync + 'static>(
    target: Arc<P>,
    initials: &[Vec<f64>],
    initial_stds: &[f64],
    config: &McmcConfig,
) -> SamplerResult {
    let d = target.dim();
    assert!(
        !initials.is_empty(),
        "run_multi_chain_parallel: need at least 1 chain"
    );
    assert_eq!(
        initial_stds.len(),
        d,
        "run_multi_chain_parallel: std length mismatch"
    );

    let mut var_diag = vec![0.0; d];
    for i in 0..d {
        var_diag[i] = initial_stds[i] * initial_stds[i];
    }
    let init_cov = Arc::new(diag_matrix(&var_diag));

    let mut handles = Vec::with_capacity(initials.len());
    for (idx, init) in initials.iter().enumerate() {
        let t = Arc::clone(&target);
        let cov = Arc::clone(&init_cov);
        let init_owned = init.clone();
        let cfg = config.clone();
        handles.push(thread::spawn(move || {
            run_adaptive_mh(t.as_ref(), &init_owned, cov.as_slice(), &cfg, idx as u64)
        }));
    }

    let mut chains = Vec::with_capacity(handles.len());
    for h in handles {
        chains.push(h.join().expect("chain worker thread panicked"));
    }
    summarise_chains(chains, d)
}

/// Runs multiple independent chains where each chain constructs its own target instance.
///
/// Ideal for persistent per-chain external workers (such as `CobayaWorkerLikelihood`
/// wrapping Cobaya + CAMB): each OS thread owns a dedicated worker process with zero
/// mutex contention and zero Python GIL contention.
pub fn run_multi_chain_with_factory<P, F>(
    dim: usize,
    make_target: F,
    initials: &[Vec<f64>],
    initial_stds: &[f64],
    config: &McmcConfig,
    parallel: bool,
) -> Result<SamplerResult, String>
where
    P: LogPosterior,
    F: Fn(usize) -> Result<P, String> + Send + Sync + 'static,
{
    assert!(
        !initials.is_empty(),
        "run_multi_chain_with_factory: need at least 1 chain"
    );
    assert_eq!(
        initial_stds.len(),
        dim,
        "run_multi_chain_with_factory: std length mismatch"
    );

    let mut var_diag = vec![0.0; dim];
    for i in 0..dim {
        var_diag[i] = initial_stds[i] * initial_stds[i];
    }
    let init_cov = Arc::new(diag_matrix(&var_diag));

    if !parallel || initials.len() == 1 {
        let mut chains = Vec::with_capacity(initials.len());
        for (idx, init) in initials.iter().enumerate() {
            let target = make_target(idx)?;
            chains.push(run_adaptive_mh(&target, init, init_cov.as_slice(), config, idx as u64));
        }
        return Ok(summarise_chains(chains, dim));
    }

    let factory = Arc::new(make_target);
    let mut handles = Vec::with_capacity(initials.len());
    for (idx, init) in initials.iter().enumerate() {
        let f = Arc::clone(&factory);
        let cov = Arc::clone(&init_cov);
        let init_owned = init.clone();
        let cfg = config.clone();
        handles.push(thread::spawn(move || -> Result<Chain, String> {
            let target = f(idx)?;
            Ok(run_adaptive_mh(&target, &init_owned, cov.as_slice(), &cfg, idx as u64))
        }));
    }

    let mut chains = Vec::with_capacity(handles.len());
    for h in handles {
        let chain = h.join().map_err(|_| "chain worker thread panicked".to_string())??;
        chains.push(chain);
    }
    Ok(summarise_chains(chains, dim))
}

/// Exports chains in GetDist / Cobaya text format:
/// - `<root>_1.txt`, `<root>_2.txt`, ... with columns: `weight  minuslogpost  p_0  p_1 ...`
/// - `<root>.paramnames` listing parameter names and LaTeX labels
///
/// Output files can be loaded directly with `getdist.loadMCSamples(root)`.
pub fn export_getdist_chains(
    root: &str,
    param_names: &[&str],
    param_labels: &[&str],
    chains: &[Chain],
) -> io::Result<()> {
    assert_eq!(
        param_names.len(),
        param_labels.len(),
        "export_getdist_chains: name/label count mismatch"
    );
    let mut pn_file = File::create(format!("{}.paramnames", root))?;
    for i in 0..param_names.len() {
        writeln!(pn_file, "{}\t{}", param_names[i], param_labels[i])?;
    }

    for (idx, chain) in chains.iter().enumerate() {
        assert_eq!(
            chain.dim,
            param_names.len(),
            "export_getdist_chains: chain dim mismatch"
        );
        let mut f = File::create(format!("{}_{}.txt", root, idx + 1))?;
        let mut buf = String::with_capacity(chain.n_retained() * (24 + chain.dim * 22));
        for s in 0..chain.n_retained() {
            use std::fmt::Write as _;
            let minus_log_post = -chain.log_posteriors[s];
            let _ = write!(buf, "1.0 {:.12e}", minus_log_post);
            let base = s * chain.dim;
            for p in 0..chain.dim {
                let _ = write!(buf, " {:.12e}", chain.samples[base + p]);
            }
            buf.push('\n');
        }
        f.write_all(buf.as_bytes())?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::likelihood::MultivariateGaussian;

    #[test]
    fn test_2d_correlated_gaussian_recovery() {
        let mean = vec![1.5, -2.0];
        let cov = vec![1.0, 0.8, 0.8, 2.0];
        let target = Arc::new(MultivariateGaussian::new(mean.clone(), &cov, None));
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
        let seq = run_multi_chain(target.as_ref(), &initials, &[0.5, 0.5], &config);
        let par = run_multi_chain_parallel(Arc::clone(&target), &initials, &[0.5, 0.5], &config);
        // Parallel execution must match sequential bit-for-bit.
        assert_eq!(seq.chains[0].samples, par.chains[0].samples);
        assert!(par.max_rhat() < 1.02, "R-hat too high: {}", par.max_rhat());
        assert!(
            par.max_r_minus_1() < 0.02,
            "R-1 too high: {}",
            par.max_r_minus_1()
        );
        assert!((par.summaries[0].mean - mean[0]).abs() < 0.08);
        assert!((par.summaries[1].mean - mean[1]).abs() < 0.12);
        assert!(par.min_ess() > 500.0, "ESS too low: {}", par.min_ess());
    }
}

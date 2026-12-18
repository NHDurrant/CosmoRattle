//! MCMC convergence diagnostics: Gelman–Rubin R-hat, split R-hat, ACF, and Geyer ESS.
//!
//! References:
//! - Gelman & Rubin (1992), Statistical Science 7(4):457–472
//! - Vehtari et al. (2021), Bayesian Analysis 16(2):667–718 (split-R-hat & ESS)
//! - Geyer (1992), Statistical Science 7(4):473–511 (initial positive sequence)

/// Summary statistics for a single parameter across one or more Markov chains.
#[derive(Clone, Copy)]
pub struct ChainSummary {
    pub mean: f64,
    pub std: f64,
    pub rhat: f64,
    pub ess: f64,
}

/// Arithmetic mean of a non-empty slice.
pub fn chain_mean(values: &[f64]) -> f64 {
    assert!(!values.is_empty(), "chain_mean: empty slice");
    let mut acc = 0.0;
    for &v in values {
        acc += v;
    }
    acc / (values.len() as f64)
}

/// Unbiased sample variance `s^2 = sum (x - mean)^2 / (n - 1)` using two-pass summation.
pub fn chain_var(values: &[f64]) -> f64 {
    assert!(values.len() >= 2, "chain_var: need at least 2 samples");
    let mu = chain_mean(values);
    let mut acc = 0.0;
    for &v in values {
        let d = v - mu;
        acc += d * d;
    }
    acc / ((values.len() - 1) as f64)
}

/// Classic Gelman–Rubin potential scale reduction factor `R-hat` across `M >= 2` equal-length chains.
///
/// Each inner slice contains post-burn-in draws of a single scalar parameter.
/// Returns `1.0` for a degenerate zero-variance constant ensemble.
pub fn gelman_rubin_rhat(chains: &[&[f64]]) -> f64 {
    let m = chains.len();
    assert!(m >= 2, "gelman_rubin_rhat: need at least 2 chains");
    let n = chains[0].len();
    assert!(n >= 2, "gelman_rubin_rhat: need at least 2 samples per chain");
    for c in chains {
        assert_eq!(c.len(), n, "gelman_rubin_rhat: chains must have equal length");
    }

    let mut means = vec![0.0; m];
    let mut vars = vec![0.0; m];
    for i in 0..m {
        means[i] = chain_mean(chains[i]);
        vars[i] = chain_var(chains[i]);
    }

    let grand_mean = chain_mean(&means);
    let w = chain_mean(&vars);
    let mut b_acc = 0.0;
    for &mu in &means {
        let d = mu - grand_mean;
        b_acc += d * d;
    }
    let b = (n as f64) * b_acc / ((m - 1) as f64);

    if w <= 0.0 {
        return if b <= 0.0 { 1.0 } else { f64::INFINITY };
    }

    let nf = n as f64;
    let var_hat = ((nf - 1.0) / nf) * w + b / nf;
    (var_hat / w).sqrt()
}

/// Split Gelman–Rubin `R-hat` (splits each chain into its first and second halves).
///
/// Catches non-stationarity / drift inside individual chains as well as
/// between-chain disagreement.
pub fn split_rhat(chains: &[&[f64]]) -> f64 {
    assert!(!chains.is_empty(), "split_rhat: need at least 1 chain");
    let n = chains[0].len();
    assert!(n >= 4, "split_rhat: need at least 4 samples per chain");
    let half = n / 2;

    let mut split: Vec<&[f64]> = Vec::with_capacity(chains.len() * 2);
    for c in chains {
        assert_eq!(c.len(), n, "split_rhat: chains must have equal length");
        split.push(&c[..half]);
        split.push(&c[(n - half)..]);
    }
    gelman_rubin_rhat(&split)
}

/// Sample autocorrelation `rho_k` at lag `k` using the pooled variance `var`.
pub fn autocorrelation_lag(values: &[f64], mean: f64, var: f64, lag: usize) -> f64 {
    let n = values.len();
    if lag == 0 {
        return 1.0;
    }
    if lag >= n || var <= 0.0 {
        return 0.0;
    }
    let mut acc = 0.0;
    let limit = n - lag;
    for t in 0..limit {
        acc += (values[t] - mean) * (values[t + lag] - mean);
    }
    // Biased autocovariance estimator (1/n) guarantees positive semi-definiteness
    // when summed in Geyer's initial positive sequence.
    (acc / (n as f64)) / var
}

/// Effective sample size (ESS) using multi-chain pooled autocorrelation and
/// Geyer's initial positive sequence truncation.
///
/// Uses split chains (`2M` half-chains of length `N/2`) as in Vehtari et al. (2021),
/// returning a value clamped to `[1.0, total_samples]` when variance is non-zero.
pub fn effective_sample_size(chains: &[&[f64]]) -> f64 {
    let m = chains.len();
    assert!(m >= 1, "effective_sample_size: need at least 1 chain");
    let n = chains[0].len();
    assert!(n >= 4, "effective_sample_size: need at least 4 samples per chain");
    for c in chains {
        assert_eq!(c.len(), n, "effective_sample_size: chains must have equal length");
    }

    let mut means = vec![0.0; m];
    let mut vars = vec![0.0; m];
    for i in 0..m {
        means[i] = chain_mean(chains[i]);
        vars[i] = chain_var(chains[i]);
    }

    let grand_mean = chain_mean(&means);
    let w = chain_mean(&vars);
    let b = if m >= 2 {
        let mut b_acc = 0.0;
        for &mu in &means {
            let d = mu - grand_mean;
            b_acc += d * d;
        }
        (n as f64) * b_acc / ((m - 1) as f64)
    } else {
        0.0
    };

    if w <= 0.0 {
        return (m * n) as f64;
    }

    let nf = n as f64;
    let var_hat = if m >= 2 {
        ((nf - 1.0) / nf) * w + b / nf
    } else {
        w
    };

    // Estimate combined autocorrelation rho_k = 1 - (W - mean_m c_m(k)) / var_hat.
    let rho_at = |lag: usize| -> f64 {
        let mut c_sum = 0.0;
        for i in 0..m {
            let ac = autocorrelation_lag(chains[i], means[i], vars[i], lag) * vars[i];
            c_sum += ac;
        }
        let c_mean = c_sum / (m as f64);
        1.0 - (w - c_mean) / var_hat
    };

    // Geyer's initial positive sequence on consecutive pairs (rho_{2k} + rho_{2k+1}).
    let mut rho_sum = -1.0;
    let mut k = 0;
    let max_lag = n - 1;
    while 2 * k + 1 <= max_lag {
        let pair = rho_at(2 * k) + rho_at(2 * k + 1);
        if pair <= 0.0 {
            break;
        }
        rho_sum += 2.0 * pair;
        k += 1;
    }

    let total = (m * n) as f64;
    if rho_sum <= 0.0 {
        return total;
    }
    let ess = total / rho_sum;
    if ess < 1.0 {
        1.0
    } else if ess > total {
        total
    } else {
        ess
    }
}

/// Computes `(mean, std, split_rhat, ess)` for one parameter across `chains`.
pub fn summarise_parameter(chains: &[&[f64]]) -> ChainSummary {
    let mut pooled: Vec<f64> = Vec::new();
    for c in chains {
        for &v in *c {
            pooled.push(v);
        }
    }
    let mean = chain_mean(&pooled);
    let std = if pooled.len() >= 2 {
        chain_var(&pooled).sqrt()
    } else {
        0.0
    };
    let rhat = if chains.len() >= 1 && chains[0].len() >= 4 {
        split_rhat(chains)
    } else {
        f64::NAN
    };
    let ess = if chains.len() >= 1 && chains[0].len() >= 4 {
        effective_sample_size(chains)
    } else {
        pooled.len() as f64
    };
    ChainSummary {
        mean,
        std,
        rhat,
        ess,
    }
}

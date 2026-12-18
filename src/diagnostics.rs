//! MCMC convergence diagnostics: Gelman–Rubin R-hat, split R-hat, cosmology R-1,
//! autocovariance, and split-chain Geyer Effective Sample Size (ESS).
//!
//! References:
//! - Gelman & Rubin (1992), Statistical Science 7(4):457–472
//! - Vehtari et al. (2021), Bayesian Analysis 16(2):667–718 (split-R-hat & split-ESS)
//! - Geyer (1992), Statistical Science 7(4):473–511 (initial positive sequence)
//! - Lewis & Bridle (2002) / Cobaya `Rminus1` convention ($B / (N W)$ / $\hat{R}^2 - 1$)

/// Summary statistics for a single parameter across one or more Markov chains.
#[derive(Clone, Copy)]
pub struct ChainSummary {
    pub mean: f64,
    pub std: f64,
    /// Split Gelman–Rubin $\hat{R}$ (aim for `< 1.01`).
    pub rhat: f64,
    /// Cosmology Gelman–Rubin $R - 1 = \hat{R}^2 - 1$ (Cobaya / GetDist convention; aim for `< 0.01`).
    pub r_minus_1: f64,
    /// Split-chain Geyer initial-positive-sequence Effective Sample Size.
    pub ess: f64,
}

/// Arithmetic mean of a non-empty slice.
#[inline]
pub fn chain_mean(values: &[f64]) -> f64 {
    assert!(!values.is_empty(), "chain_mean: empty slice");
    let mut acc = 0.0;
    for &v in values {
        acc += v;
    }
    acc / (values.len() as f64)
}

/// Unbiased sample variance `s^2 = sum (x - mean)^2 / (n - 1)` using two-pass summation.
#[inline]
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

/// Cosmology Gelman–Rubin $R - 1$ statistic (variance of chain means over mean of chain variances).
///
/// Matches the univariate $R - 1 = \mathrm{Var}(\bar{\theta}_m) / \overline{s^2_m}$ used in
/// CosmoMC/Cobaya (`Rminus1`). Note that for large $N$, $\hat{R}^2 - 1 \approx R - 1$.
pub fn gelman_rubin_r_minus_1(chains: &[&[f64]]) -> f64 {
    let m = chains.len();
    assert!(m >= 2, "gelman_rubin_r_minus_1: need at least 2 chains");
    let n = chains[0].len();
    assert!(n >= 2, "gelman_rubin_r_minus_1: need at least 2 samples per chain");
    for c in chains {
        assert_eq!(c.len(), n, "gelman_rubin_r_minus_1: chains must have equal length");
    }

    let mut means = vec![0.0; m];
    let mut vars = vec![0.0; m];
    for i in 0..m {
        means[i] = chain_mean(chains[i]);
        vars[i] = chain_var(chains[i]);
    }
    let grand_mean = chain_mean(&means);
    let w = chain_mean(&vars);
    let mut var_means = 0.0;
    for &mu in &means {
        let d = mu - grand_mean;
        var_means += d * d;
    }
    var_means /= (m - 1) as f64;

    if w <= 0.0 {
        return if var_means <= 0.0 { 0.0 } else { f64::INFINITY };
    }
    var_means / w
}

/// Split Gelman–Rubin `R-hat` (splits each chain into its first and second halves).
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

/// Biased (`1/n`) sample autocovariance at lag `k`.
///
/// The `1/n` divisor guarantees positive semi-definiteness for Geyer's initial
/// positive sequence without dividing by or multiplying back `var`.
#[inline]
pub fn autocovariance_lag(values: &[f64], mean: f64, lag: usize) -> f64 {
    let n = values.len();
    if lag >= n {
        return 0.0;
    }
    let mut acc = 0.0;
    let limit = n - lag;
    for t in 0..limit {
        acc += (values[t] - mean) * (values[t + lag] - mean);
    }
    acc / (n as f64)
}

/// Sample autocorrelation `rho_k` at lag `k` using variance `var`.
#[inline]
pub fn autocorrelation_lag(values: &[f64], mean: f64, var: f64, lag: usize) -> f64 {
    if lag == 0 {
        return 1.0;
    }
    if var <= 0.0 {
        return 0.0;
    }
    autocovariance_lag(values, mean, lag) / var
}

/// Split-chain Effective Sample Size (ESS) following Vehtari et al. (2021) with
/// Geyer's initial positive sequence truncation.
///
/// Splits each input chain into two halves (`2M` chains of length `N/2`) so
/// non-stationarity inside chains properly lowers ESS as well as raising split-$\hat{R}$.
pub fn effective_sample_size(chains: &[&[f64]]) -> f64 {
    assert!(!chains.is_empty(), "effective_sample_size: need at least 1 chain");
    let orig_n = chains[0].len();
    assert!(orig_n >= 4, "effective_sample_size: need at least 4 samples per chain");
    let half = orig_n / 2;

    let mut split: Vec<&[f64]> = Vec::with_capacity(chains.len() * 2);
    for c in chains {
        assert_eq!(c.len(), orig_n, "effective_sample_size: chains must have equal length");
        split.push(&c[..half]);
        split.push(&c[(orig_n - half)..]);
    }

    let m = split.len();
    let n = half;
    let mut means = vec![0.0; m];
    let mut vars = vec![0.0; m];
    for i in 0..m {
        means[i] = chain_mean(split[i]);
        vars[i] = chain_var(split[i]);
    }

    let grand_mean = chain_mean(&means);
    let w = chain_mean(&vars);
    let mut b_acc = 0.0;
    for &mu in &means {
        let d = mu - grand_mean;
        b_acc += d * d;
    }
    let b = (n as f64) * b_acc / ((m - 1) as f64);

    let total = (m * n) as f64;
    if w <= 0.0 {
        return total;
    }

    let nf = n as f64;
    let var_hat = ((nf - 1.0) / nf) * w + b / nf;
    if var_hat <= 0.0 {
        return total;
    }

    let inv_m = 1.0 / (m as f64);
    let rho_at = |lag: usize| -> f64 {
        let mut c_sum = 0.0;
        for i in 0..m {
            c_sum += autocovariance_lag(split[i], means[i], lag);
        }
        1.0 - (w - c_sum * inv_m) / var_hat
    };

    // Geyer's initial positive sequence on consecutive pairs (rho_{2k} + rho_{2k+1}).
    let mut tau = -1.0;
    let mut k = 0;
    let max_lag = n - 1;
    while 2 * k + 1 <= max_lag {
        let pair = rho_at(2 * k) + rho_at(2 * k + 1);
        if pair <= 0.0 {
            break;
        }
        tau += 2.0 * pair;
        k += 1;
    }

    if tau <= 0.0 {
        return total;
    }
    let ess = total / tau;
    if ess < 1.0 {
        1.0
    } else if ess > total {
        total
    } else {
        ess
    }
}

/// Computes `(mean, std, split_rhat, r_minus_1, ess)` for one parameter across `chains`.
pub fn summarise_parameter(chains: &[&[f64]]) -> ChainSummary {
    let mut total_len = 0;
    for c in chains {
        total_len += c.len();
    }
    let mut pooled: Vec<f64> = Vec::with_capacity(total_len);
    for c in chains {
        pooled.extend_from_slice(c);
    }
    let mean = chain_mean(&pooled);
    let std = if pooled.len() >= 2 {
        chain_var(&pooled).sqrt()
    } else {
        0.0
    };
    let rhat = if !chains.is_empty() && chains[0].len() >= 4 {
        split_rhat(chains)
    } else {
        f64::NAN
    };
    let r_minus_1 = if chains.len() >= 2 && chains[0].len() >= 2 {
        gelman_rubin_r_minus_1(chains)
    } else if rhat.is_finite() {
        rhat * rhat - 1.0
    } else {
        f64::NAN
    };
    let ess = if !chains.is_empty() && chains[0].len() >= 4 {
        effective_sample_size(chains)
    } else {
        pooled.len() as f64
    };
    ChainSummary {
        mean,
        std,
        rhat,
        r_minus_1,
        ess,
    }
}

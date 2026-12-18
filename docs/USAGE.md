# Usage Guide

This guide explains how to use `CosmoRattle` (crate `cosmo_rattle`) for cosmological MCMC inference, implement custom likelihoods, tune `McmcConfig`, interpret convergence diagnostics, and run validation tests.

---

## 1. Module Overview

### `prng` (`src/prng.rt`)

Deterministic random number generation built on `SplitMix64` seeding and `Xoshiro256**`:

- `SplitMix64::new(seed: u64)` / `next_u64(&mut self) -> u64`
- `Rng::seed_from_u64(seed: u64) -> Rng` (falls back to a fixed non-zero state if all four words expand to zero)
- `Rng::for_chain(master_seed: u64, chain_id: u64) -> Rng` (derives independent streams per chain)
- `next_u64(&mut self) -> u64` / `next_u53(&mut self) -> u64`
- `next_f64_unit(&mut self) -> f64` — uniform in `[0, 1)` (`mantissa * 2^-53`)
- `next_f64_open(&mut self) -> f64` — uniform in `(0, 1)` (`(mantissa + 0.5) * 2^-53`, safe for `ln()`)
- `next_standard_normal(&mut self) -> f64` — Box–Muller transform $\mathcal{N}(0, 1)$

### `accept` (`src/accept.rt`)

Small, `#[total]` plain-Rattle helpers for chain bookkeeping and acceptance:

- `clamp_index(idx, len) -> usize` (requires `0 < len`)
- `retained_samples(n_steps, burn_in, thin) -> usize` (requires `0 < thin`)
- `within_bounds(value, lo, hi) -> bool` — checks `value.is_finite() && lo <= value <= hi`
- `mh_accept(log_p_curr, log_p_prop, u_open) -> bool` — rejects any non-finite proposal (`NaN`, `±inf`) and accepts iff `log(u_open) < log_p_prop - log_p_curr` (with automatic acceptance when `log_p_prop >= log_p_curr`)

### `linalg` (`src/linalg.rs`)

Matrices use flat row-major `Vec<f64>` storage of length `d * d`:

- `dot(a, b) -> f64`, `mat_vec(m, x, d) -> Vec<f64>`, `lower_mat_vec(l, z, d) -> Vec<f64>`
- `identity_matrix(d)`, `diag_matrix(diag)`
- `cholesky_lower(a, d) -> Option<Vec<f64>>` — returns `None` if not strictly positive definite
- `cholesky_with_jitter(a, d, initial_jitter, max_attempts) -> Option<Vec<f64>>` — retries with `eps = initial_jitter * 10^k`
- `log_det_from_cholesky(l, d) -> f64` — computes $2 \sum_i \ln L_{ii}$
- `solve_lower(l, b, d)` / `solve_lower_t(l, y, d)` — triangular solves
- `OnlineCovariance::new(dim)` — Welford online `update(&x)` and unbiased `covariance() -> Option<Vec<f64>>`

### `diagnostics` (`src/diagnostics.rs`)

- `chain_mean(values)`, `chain_var(values)` (unbiased, `n - 1` denominator)
- `gelman_rubin_rhat(chains)` — classic $\hat{R}$ across `M >= 2` equal-length chains
- `split_rhat(chains)` — splits each chain into first and second halves to catch within-chain drift
- `autocorrelation_lag(values, mean, var, lag)` — biased `1/n` autocovariance divided by `var`
- `effective_sample_size(chains)` — multi-chain Geyer initial-positive-sequence ESS
- `summarise_parameter(chains) -> ChainSummary { mean, std, rhat, ess }`

### `likelihood` (`src/likelihood.rs`)

- `LogPosterior` trait:
  ```rust
  pub trait LogPosterior {
      fn dim(&self) -> usize;
      fn log_posterior(&self, theta: &[f64]) -> f64;
  }
  ```
- `FlatPrior::new(lower, upper)` — returns `0.0` inside box bounds, `-inf` outside
- `GaussianPrior::new(mean, std)` — independent diagonal Gaussian log-prior
- `MultivariateGaussian::new(mean, cov, prior)` — precomputes Cholesky factor once so each evaluation costs $O(d^2)$
- `FlatLcdmToy` — synthetic flat $\Lambda$CDM distance-modulus $\mu(z)$ (composite Simpson integral for $D_C(z)$) + $H(z)$ $\chi^2$ likelihood with parameters `[H0, Omega_m]`
- Helper functions: `flat_lcdm_ez`, `flat_lcdm_comoving_distance`, `flat_lcdm_luminosity_distance`, `flat_lcdm_distance_modulus`

### `mcmc` (`src/mcmc.rs`)

- `McmcConfig` — sampler controls (see Section 3)
- `run_adaptive_mh(target, initial, initial_cov, config, chain_id) -> Chain`
- `run_multi_chain(target, initials, initial_stds, config) -> SamplerResult`
- `Chain` helpers: `n_retained()`, `acceptance_rate()`, `parameter_trace(param_idx)`
- `SamplerResult` helpers: `max_rhat()`, `min_ess()`, `mean_acceptance_rate()`

---

## 2. Writing a Custom Cosmology Likelihood

Implement `LogPosterior` and return `f64::NEG_INFINITY` whenever a point falls outside the prior or produces non-finite values:

```rust
use cosmo_rattle::likelihood::{FlatPrior, GaussianPrior, LogPosterior};
use cosmo_rattle::mcmc::{McmcConfig, run_multi_chain};

/// Example: 2-parameter model [H0, Omega_m] with a Gaussian H0 prior and BAO constraint.
pub struct CustomBaoLikelihood {
    pub box_prior: FlatPrior,
    pub h0_prior: GaussianPrior,
    pub z_obs: f64,
    pub h_obs: f64,
    pub h_err: f64,
}

impl LogPosterior for CustomBaoLikelihood {
    fn dim(&self) -> usize {
        2
    }

    fn log_posterior(&self, theta: &[f64]) -> f64 {
        if !self.box_prior.log_prior(theta).is_finite() {
            return f64::NEG_INFINITY;
        }
        let h0 = theta[0];
        let om = theta[1];
        let ez = (om * (1.0 + self.z_obs).powi(3) + (1.0 - om)).sqrt();
        let residual = (h0 * ez - self.h_obs) / self.h_err;
        let log_like = -0.5 * residual * residual;
        let log_prior = self.h0_prior.log_prior(&[h0]);
        let total = log_like + log_prior;
        if total.is_finite() { total } else { f64::NEG_INFINITY }
    }
}
```

Then pass it directly to `run_multi_chain`:

```rust
let target = CustomBaoLikelihood {
    box_prior: FlatPrior::new(vec![50.0, 0.1], vec![90.0, 0.6]),
    h0_prior: GaussianPrior::new(vec![67.4], vec![0.5]),
    z_obs: 0.51,
    h_obs: 90.0,
    h_err: 2.0,
};
let cfg = McmcConfig::default_with_steps(20_000, 4_000, 12345);
let initials = vec![vec![66.0, 0.28], vec![69.0, 0.35], vec![65.0, 0.32], vec![70.0, 0.25]];
let res = run_multi_chain(&target, &initials, &[0.5, 0.02], &cfg);
```

---

## 3. Configuring `McmcConfig`

| Field | Default (`default_with_steps`) | Purpose |
| :--- | :--- | :--- |
| `n_steps` | required | Total iterations per chain (including burn-in) |
| `burn_in` | required | Initial steps discarded before recording samples |
| `thin` | `1` | Retain every `thin`-th post-burn-in draw (`thin >= 1`) |
| `adapt_start` | `200` | Step at which empirical covariance adaptation begins |
| `adapt_interval` | `50` | Steps between Cholesky proposal updates (`0` disables adaptation) |
| `adapt_jitter` | `1e-8` | Diagonal jitter added for numerical positive-definiteness |
| `tune_scale` | `true` | Robbins–Monro log-scale tuning during burn-in only |
| `scale_sq_override` | `None` | Overrides the Gelman–Roberts–Gilks default $s_d = 2.38^2 / d$ |
| `seed` | required | Master 64-bit seed expanded into independent per-chain streams |

**Ergodicity note:** Both empirical covariance adaptation and Robbins–Monro scale tuning are switched off once `step >= burn_in`, so the recorded post-burn-in chain is a homogeneous Markov chain with the exact target stationary distribution.

---

## 4. Interpreting Diagnostics

- **Acceptance rate:** For smooth Gaussian-like posteriors, expect $\approx 0.44$ in $d = 1$ and $\approx 0.234$ as $d$ grows.
- **Split-$\hat{R}$:** Aim for `max_rhat() < 1.01` (or `< 1.02` for quick checks) using at least 4 dispersed initial points.
- **ESS:** Aim for `ESS >= 400–1000` per parameter for reliable posterior means, variances, and credible intervals.

---

## 5. Testing & Cross-Checking

### Python/NumPy reference suite

```bash
cd python_ref
python3 -m unittest test_validation.py
```

You can also import `cosmo_rattle_ref` directly to prototype a new likelihood or inspect bit-exact PRNG outputs:

```python
from cosmo_rattle_ref import Rng, McmcConfig, MultivariateGaussian, run_multi_chain

r = Rng.for_chain(42, 0)
print([r.next_u64() for _ in range(4)])
# [1546998764402558742, 6990951692964543102, 12544586762248559009, 17057574109182124193]
```

### Quick syntax/numerics check with standard `rustc` (before Rattle is bootstrapped)

Because `prng.rt` and `accept.rt` only add Rattle-specific attributes (`#![targets(...)]`, `#[total]`) and contract lines (`requires`, `ensures`), you can smoke-test the whole crate in `/tmp` with `rustc --edition 2024`:

```bash
python3 - <<'EOF'
import pathlib, shutil
src = pathlib.Path(".")
dst = pathlib.Path("/tmp/cosmo_rattle_rustc_check")
if dst.exists(): shutil.rmtree(dst)
(dst / "src").mkdir(parents=True)
def strip_rattle(text):
    out = []
    for line in text.splitlines():
        s = line.strip()
        if s.startswith(("#![targets(", "#![dialect(")) or s == "#[total]":
            continue
        if s.startswith(("requires {", "ensures ", "ensures{")):
            continue
        out.append(line)
    return "\n".join(out) + "\n"
for name in ["lib.rt", "prng.rt", "accept.rt"]:
    (dst / "src" / name.replace(".rt", ".rs")).write_text(strip_rattle((src / "src" / name).read_text()))
for name in ["linalg.rs", "diagnostics.rs", "likelihood.rs", "mcmc.rs"]:
    shutil.copy(src / "src" / name, dst / "src" / name)
(dst / "main.rs").write_text(strip_rattle((src / "examples/lcdm_demo/src/main.rt").read_text()))
EOF

rustc --edition 2024 --crate-type lib --crate-name cosmo_rattle -O /tmp/cosmo_rattle_rustc_check/src/lib.rs -o /tmp/cosmo_rattle_rustc_check/libcosmo_rattle.rlib
rustc --edition 2024 --test --crate-name cosmo_rattle -O /tmp/cosmo_rattle_rustc_check/src/lib.rs -o /tmp/cosmo_rattle_rustc_check/test_bin
/tmp/cosmo_rattle_rustc_check/test_bin
rustc --edition 2024 -O --extern cosmo_rattle=/tmp/cosmo_rattle_rustc_check/libcosmo_rattle.rlib /tmp/cosmo_rattle_rustc_check/main.rs -o /tmp/cosmo_rattle_rustc_check/lcdm_demo
/tmp/cosmo_rattle_rustc_check/lcdm_demo
rm -rf /tmp/cosmo_rattle_rustc_check
```

# Usage Guide

This guide explains how to use `CosmoRattle` (crate `cosmo_rattle`) for cosmological MCMC inference, implement custom likelihoods, export GetDist/Cobaya chains, and run all validation suites.

---

## 1. Module Overview

### `prng` (`src/prng.rt`) — Plain Rattle (`#[total]`)

Pure integer PRNG core built on `SplitMix64` seeding and `Xoshiro256**`:

- `SplitMix64::new(seed: u64)` / `next_u64(&mut self) -> u64`
- `Rng::seed_from_u64(seed: u64) -> Rng` (guaranteed non-zero 4-word state)
- `Rng::for_chain(master_seed: u64, chain_id: u64) -> Rng` (independent deterministic streams per chain)
- `next_u64(&mut self) -> u64` / `next_u53(&mut self) -> u64` (strictly `< 2^53`)

### `accept` (`src/accept.rt`) — Plain Rattle (`#[total]`)

Pure `usize` chain scheduling and indexing invariants:

- `clamp_index(idx, len) -> usize` (requires `0 < len`)
- `retained_samples(n_steps, burn_in, thin) -> usize` (requires `0 < thin`)
- `should_record_step(step, burn_in, thin) -> bool` (guaranteed `false` during burn-in)
- `should_adapt_step(step, burn_in, adapt_start, adapt_interval) -> bool` (guaranteed `false` post-burn-in and when `adapt_interval == 0`)

### `distributions` (`src/distributions.rs`)

Floating-point sampling and NaN-safe acceptance built on top of `prng::Rng`:

- `next_f64_unit(&mut Rng) -> f64` — uniform in `[0, 1)` via exact `INV_2_53` multiply
- `next_f64_open(&mut Rng) -> f64` — uniform in `(0, 1)` (`>= 2^-54`, safe for `ln()`)
- `NormalSampler` — wraps `Rng` with **Box–Muller `sin_cos()` spare-variate caching** (`next_standard_normal`, `fill_standard_normals`)
- `within_bounds(value, lo, hi) -> bool` — finite + closed interval check
- `mh_accept(log_p_curr, log_p_prop, u_open) -> bool` — strictly rejects non-finite proposals (`NaN`, `±inf`)

### `linalg` (`src/linalg.rs`)

Flat row-major `d x d` linear algebra with zero-allocation `_into` primitives:

- `dot`, `mat_vec`, `lower_mat_vec`, `add_scaled_lower_mat_vec` (fused `theta + scale * L * z`)
- `identity_matrix`, `diag_matrix`, `log_det_from_cholesky`
- `cholesky_lower` / `cholesky_lower_into`, `cholesky_with_jitter` / `cholesky_with_jitter_into`
- `solve_lower` / `solve_lower_into`, `solve_lower_t`
- `OnlineCovariance` — pre-allocated Welford accumulator (`update` allocates zero memory; `covariance_into` writes into a caller buffer)

### `diagnostics` (`src/diagnostics.rs`)

- `chain_mean`, `chain_var`
- `gelman_rubin_rhat(chains)` — classic $\hat{R}$
- `split_rhat(chains)` — split-chain $\hat{R}$ (Vehtari et al. 2021)
- `gelman_rubin_r_minus_1(chains)` — cosmology $R - 1 = \mathrm{Var}(\bar{\theta}_m) / \overline{s^2_m}$ (Cobaya/GetDist convention)
- `autocovariance_lag`, `autocorrelation_lag`
- `effective_sample_size(chains)` — split-chain Geyer initial-positive-sequence ESS
- `summarise_parameter(chains) -> ChainSummary { mean, std, rhat, r_minus_1, ess }`

### `likelihood` (`src/likelihood.rs`)

- `LogPosterior` trait (`dim(&self) -> usize`, `log_posterior(&self, theta: &[f64]) -> f64`)
- `FlatPrior::new(lower, upper)` & `GaussianPrior::new(mean, std)` (precomputes `1 / std`)
- `MultivariateGaussian::new(mean, cov, prior)` — precomputes Cholesky factor once; stack fast path (`[f64; 32]`) for zero heap allocation when $d \le 32$
- `FlatLcdmToy::new(z_mu, mu_obs, mu_err, z_hz, hz_obs, hz_err, prior)` — flat $\Lambda$CDM distance-modulus + $H(z)$ likelihood using 16-point Gauss–Legendre `flat_lcdm_comoving_distance` ($< 10^{-13}$ relative error vs `scipy.integrate.quad`)

### `mcmc` (`src/mcmc.rs`)

- `McmcConfig`, `Chain`, `SamplerResult`
- `run_adaptive_mh(target, initial, initial_cov, config, chain_id)` — zero inner-loop heap allocations
- `run_multi_chain` (sequential) & `run_multi_chain_parallel` (`Arc<P>` across OS threads, bit-for-bit identical output)
- `export_getdist_chains(root, param_names, param_labels, &chains)` — writes `<root>_1.txt` ... and `<root>.paramnames` readable directly by `getdist.loadMCSamples`

---

## 2. Writing a Custom Cosmology Likelihood

Implement `LogPosterior`, precompute constants/inverse uncertainties in `new`, avoid heap allocations in `log_posterior`, and return `f64::NEG_INFINITY` outside prior support:

```rust
use std::sync::Arc;
use cosmo_rattle::likelihood::{FlatPrior, GaussianPrior, LogPosterior};
use cosmo_rattle::mcmc::{McmcConfig, run_multi_chain_parallel};

pub struct CustomBaoLikelihood {
    pub box_prior: FlatPrior,
    pub h0_prior: GaussianPrior,
    pub z_obs: f64,
    pub h_obs: f64,
    pub inv_h_err: f64,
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
        let ez_sq = om * (1.0 + self.z_obs).powi(3) + (1.0 - om);
        if ez_sq <= 0.0 {
            return f64::NEG_INFINITY;
        }
        let residual = (h0 * ez_sq.sqrt() - self.h_obs) * self.inv_h_err;
        let total = -0.5 * residual * residual + self.h0_prior.log_prior(&[h0]);
        if total.is_finite() { total } else { f64::NEG_INFINITY }
    }
}
```

Run in parallel across 4 threads:

```rust
let target = Arc::new(CustomBaoLikelihood {
    box_prior: FlatPrior::new(vec![50.0, 0.1], vec![90.0, 0.6]),
    h0_prior: GaussianPrior::new(vec![67.4], vec![0.5]),
    z_obs: 0.51,
    h_obs: 90.0,
    inv_h_err: 0.5,
});
let cfg = McmcConfig::default_with_steps(40_000, 6_000, 12345);
let initials = vec![vec![66.0, 0.28], vec![69.0, 0.35], vec![65.0, 0.32], vec![70.0, 0.25]];
let res = run_multi_chain_parallel(target, &initials, &[0.5, 0.02], &cfg);
```

---

## 3. Configuring `McmcConfig`

| Field | Default (`default_with_steps`) | Purpose |
| :--- | :--- | :--- |
| `n_steps` | required | Total iterations per chain (including burn-in) |
| `burn_in` | required | Initial steps discarded before recording samples |
| `thin` | `1` | Retain every `thin`-th post-burn-in draw (`thin >= 1`) |
| `adapt_start` | `200` | Step at which empirical covariance adaptation begins |
| `adapt_interval` | `50` | Steps between Cholesky updates (`0` disables adaptation) |
| `adapt_jitter` | `1e-8` | Diagonal regularisation (use `1e-12` if parameters span $10^{-4}$ like $\Omega_b h^2$) |
| `tune_scale` | `true` | Robbins–Monro log-scale tuning during burn-in only |
| `scale_sq_override` | `None` | Overrides the Gelman–Roberts–Gilks default $s_d = 2.38^2 / d$ |
| `seed` | required | Master 64-bit seed expanded into independent per-chain streams |

---

## 4. Loading Chains in GetDist

```python
from getdist import loadMCSamples

samples = loadMCSamples("/tmp/cosmorattle_chains/lcdm", settings={"ignore_rows": 0.0})
print(samples.getTable(limit=1).tableTex())
```

---

## 5. Testing, Benchmarking & Cobaya Cross-Validation

### Python/NumPy reference suite

```bash
cd python_ref
python3 -m unittest test_validation.py
```

### Compiled native smoke test, GetDist export & Cobaya comparison (pre-bootstrap)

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
for name in ["distributions.rs", "linalg.rs", "diagnostics.rs", "likelihood.rs", "mcmc.rs"]:
    shutil.copy(src / "src" / name, dst / "src" / name)
(dst / "main.rs").write_text(strip_rattle((src / "examples/lcdm_demo/src/main.rt").read_text()))
EOF

rustc --edition 2024 --crate-type lib --crate-name cosmo_rattle -O /tmp/cosmo_rattle_rustc_check/src/lib.rs -o /tmp/cosmo_rattle_rustc_check/libcosmo_rattle.rlib
rustc --edition 2024 --test --crate-name cosmo_rattle -O /tmp/cosmo_rattle_rustc_check/src/lib.rs -o /tmp/cosmo_rattle_rustc_check/test_bin
/tmp/cosmo_rattle_rustc_check/test_bin
rustc --edition 2024 -O --extern cosmo_rattle=/tmp/cosmo_rattle_rustc_check/libcosmo_rattle.rlib /tmp/cosmo_rattle_rustc_check/main.rs -o /tmp/cosmo_rattle_rustc_check/lcdm_demo
mkdir -p /tmp/cosmorattle_chains
/tmp/cosmo_rattle_rustc_check/lcdm_demo --export-dir /tmp/cosmorattle_chains

# Compare directly against Python Cobaya + GetDist (requires cobaya & getdist)
python python_ref/test_cobaya_comparison.py --export-dir /tmp/cosmorattle_chains
rm -rf /tmp/cosmo_rattle_rustc_check /tmp/cosmorattle_chains
```

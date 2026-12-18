# `CosmoRattle` — Cosmology MCMC Library in Rattle

A hybrid-verified Markov Chain Monte Carlo (MCMC) library for cosmological parameter inference, written for Anthropic's **Rattle** language (`anthropics/rattle`) alongside a bit-exact **Python/NumPy** reference and validation suite.

## Features

- **Deterministic, reproducible PRNG (`prng.rt`):** `SplitMix64` seeding into `Xoshiro256**` with independent per-chain streams (`Rng::for_chain`) and Box–Muller $\mathcal{N}(0, 1)$ draws using strictly positive $(0, 1)$ uniforms.
- **NaN-safe acceptance & bounds (`accept.rt`):** Plain Rattle `#[total]` helpers for prior box bounds, post-burn-in thinning counts, and log-space Metropolis–Hastings acceptance that strictly rejects non-finite proposals.
- **Dense linear algebra (`linalg.rs`):** Cholesky–Banachiewicz factorisation with diagonal jitter escalation, log-determinant, forward/backward triangular solves, and Welford online mean/covariance updates (`OnlineCovariance`).
- **Convergence diagnostics (`diagnostics.rs`):** Classic Gelman–Rubin $\hat{R}$, split-$\hat{R}$ (Vehtari et al. 2021), biased autocorrelation, and Geyer initial-positive-sequence Effective Sample Size (ESS).
- **Cosmological likelihoods (`likelihood.rs`):** `LogPosterior` trait, `FlatPrior`, `GaussianPrior`, pre-Cholesky `MultivariateGaussian`, and a synthetic flat $\Lambda$CDM distance-modulus + $H(z)$ likelihood (`FlatLcdmToy`).
- **Adaptive Metropolis–Hastings (`mcmc.rs`):** Haario et al. (2001) empirical covariance adaptation with optional burn-in-only Robbins–Monro log-scale tuning (targeting $\approx 0.234$ acceptance in $d \ge 2$) and multi-chain orchestration.

## Repository Layout

```text
CosmoRattle/
├── .bazelrc / .bazelversion / MODULE.bazel / BUILD.bazel
├── LICENSE                     # Apache-2.0
├── README.md
├── docs/
│   ├── USAGE.md                # API guide, custom likelihoods, Python mirror & testing
│   └── VERIFICATION.md         # Hybrid proof architecture & Rattle bootstrap guide
├── src/
│   ├── lib.rt                  # Plain Rattle crate root (#![targets("x86_64-linux")])
│   ├── prng.rt                 # Plain Rattle (#[total]) PRNG + contracts
│   ├── accept.rt               # Plain Rattle (#[total]) bounds & MH acceptance + contracts
│   ├── linalg.rs               # Rust dialect: Cholesky, triangular solves, online covariance
│   ├── diagnostics.rs          # Rust dialect: split-R-hat, ACF, Geyer ESS
│   ├── likelihood.rs           # Rust dialect: LogPosterior, priors, Gaussian, flat LCDM toy
│   └── mcmc.rs                 # Rust dialect: Adaptive MH & multi-chain runner (+ unit test)
├── specs/Lib.antt              # AnTT specs for prng.rt & accept.rt
├── proofs/Lib.antt             # AnTT default tactic & proof workspace
├── examples/lcdm_demo/         # Optimised Rattle demo binary (2D Gaussian + flat LCDM)
└── python_ref/
    ├── cosmo_rattle_ref.py       # Bit-exact Python/NumPy mirror
    └── test_validation.py      # Statistical & numerical validation suite
```

## Quick Start

### 1. Run the Python validation suite (works on Linux and macOS)

Requires Python 3.10+ and NumPy:

```bash
cd python_ref
python3 -m unittest test_validation.py
```

### 2. Minimal example (Rattle / Rust)

```rust
use cosmo_rattle::likelihood::{FlatPrior, MultivariateGaussian};
use cosmo_rattle::mcmc::{McmcConfig, run_multi_chain};

let prior = FlatPrior::new(vec![-10.0, -10.0], vec![10.0, 10.0]);
let target = MultivariateGaussian::new(
    vec![1.5, -2.0],
    &[1.0, 0.8, 0.8, 2.0],
    Some(prior),
);
let cfg = McmcConfig::default_with_steps(20_000, 4_000, 42);
let inits = vec![vec![0.0, 0.0], vec![3.0, -4.0], vec![-1.0, 1.0], vec![4.0, 1.0]];
let res = run_multi_chain(&target, &inits, &[0.5, 0.5], &cfg);
println!("max split-Rhat = {:.4}, min ESS = {:.1}", res.max_rhat(), res.min_ess());
```

See [docs/USAGE.md](docs/USAGE.md) for full API details and custom cosmology likelihood examples.

### 3. Build & verify with Rattle (x86-64 Linux)

Ensure `anthropics/rattle` is cloned at `../rattle-repo` (or update `MODULE.bazel`) and bootstrapped to produce `../rattle-repo/rattle/build/rattle` (see [docs/VERIFICATION.md](docs/VERIFICATION.md)):

```bash
bazel run //:cosmo_rattle.dev      # Incremental AnTT proof check
bazel build //:cosmo_rattle        # Full verified library build
bazel test //:cosmo_rattle_test    # Run verified unit tests
bazel run //examples/lcdm_demo   # Run optimised demo binary
```

## Validation Status

| Check | Status | Notes |
| :--- | :--- | :--- |
| Python/NumPy validation (`test_validation.py`) | **6/6 passed** (`9.80 s`) | PRNG, guards, Cholesky, Welford cov, diagnostics, 2D Gaussian, flat $\Lambda$CDM |
| `rustc 1.92.0 --edition 2024 -O` | **Passed, 0 warnings** | Unit test (`0.02 s`) + `lcdm_demo` (`Gaussian 2D` $\hat{R}=1.0001$, `Flat LCDM` $\hat{R}=1.0004$) |
| Bit-exact PRNG parity (Python vs Rust) | **Matched** | First 4 `u64` words of `Rng::for_chain(42, 0)` identical bit-for-bit |
| Rattle AnTT proof checking (`bazel build`) | **Pending bootstrap** | Requires bootstrapping `../rattle-repo/rattle/build/rattle` (~4–6 h on 12 cores) |

## Documentation

- [docs/USAGE.md](docs/USAGE.md) — API reference, custom likelihoods, configuration, diagnostics, and Python/Rust test recipes
- [docs/VERIFICATION.md](docs/VERIFICATION.md) — Hybrid verification tiers, current proof contracts, Rattle bootstrap instructions, and roadmap for lifting proofs

## Disclaimer & Licence

Anthropic's Rattle is an experimental, unmaintained research preview not intended for production security-critical use. This repository is licensed under the [Apache License 2.0](LICENSE).

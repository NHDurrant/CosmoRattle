# `CosmoRattle` — Cosmology MCMC Library in Rattle

A high-performance, hybrid-verified Markov Chain Monte Carlo (MCMC) library and compiled CLI for cosmological parameter inference, built for Anthropic's **Rattle** language (`anthropics/rattle`).

> **The compiled Rattle / native binary (`cosmo_rattle_run` and the `cosmo_rattle` crate) is the main product** — running at **5–18 million steps/s** across parallel threads with zero inner-loop heap allocations. The `python_ref/` folder is strictly a **validation & Cobaya/GetDist cross-check harness** (not intended for production sampling).

## Features

- **Zero-overhead Python wrapper (`cosmorattle/`):** `pip install -e .` lets you configure, compile C/C++/Fortran plugins, launch `./build/cosmo_rattle_run` (`cr.run`, `cr.run_yaml`, `cr.run_cobaya`), and load GetDist/NumPy results from Python scripts or notebooks with **0% MCMC slowdown** (all sampling runs in the compiled binary).
- **No-Rust YAML run interface (`configs/*.yaml`, `cosmo_rattle_run`):** Cobaya-inspired YAML files (`run:`, `sampler:`, `params:`, `likelihood:`) parsed with zero external dependencies — edit priors, data, or sampling settings in plain text and run directly.
- **Cobaya likelihoods + CAMB theory & C/C++/Fortran FFI (`ffi/`, `src/ffi.rs`, `python_ref/cobaya_worker.py`):**
  - `type: shared_library` loads compiled C, C++, or Fortran `.so` libraries via POSIX `dlopen` (~3 ns call overhead, **~10M steps/s**).
  - `type: cobaya_bridge` drives any standard Cobaya YAML (including real **CAMB** theory) via 1 persistent binary-framed worker per chain (bypasses the Python GIL, OpenMP thread budgeting, native ~1 ns prior pre-filtering).
  - Core `//:cosmo_rattle` Rattle library remains 100% foreign-code-free; FFI is cleanly gated behind `feature = "external_ffi"` / `//:cosmo_rattle_ext` + `cc_deps`.
- **Decidable plain-Rattle integer core (`prng.rt`, `accept.rt`):** `#[total]` `SplitMix64` seeding + `Xoshiro256**` stream (`NonZeroState`, `< 2^53` contracts) and ergodicity-preserving chain schedule contracts (`should_record_step`, `should_adapt_step` guaranteed `false` post-burn-in).
- **Zero-allocation numerical hot path (`distributions.rs`, `linalg.rs`, `mcmc.rs`):** Pre-allocated scratch buffers, fused `add_scaled_lower_mat_vec` proposals, cached `sin_cos()` Box–Muller pairs (`NormalSampler`), zero post-burn-in `OnlineCovariance` overhead, and stack fast-path Gaussian evaluations (`d <= 32`).
- **Parallel deterministic multi-chain execution (`run_multi_chain_parallel`):** Spawns independent OS threads via `std::thread::spawn` + `Arc`, producing bit-for-bit identical chains to sequential `run_multi_chain`.
- **Cosmology-standard diagnostics & export (`diagnostics.rs`, `mcmc.rs`):** Split-$\hat{R}$ (Vehtari et al. 2021), cosmology Gelman–Rubin $R - 1$ (`gelman_rubin_r_minus_1`), split-chain Geyer initial-positive-sequence ESS, and GetDist/Cobaya chain export (`export_getdist_chains`).
- **High-accuracy cosmology likelihoods (`likelihood.rs`):** `LogPosterior` trait, `FlatPrior`, `GaussianPrior`, pre-Cholesky `MultivariateGaussian`, and `FlatLcdmToy` using 16-point Gauss–Legendre quadrature ($< 10^{-13}$ relative error vs `scipy.integrate.quad`).
- **Agentic ergonomics:** Ships with `AGENTS.md`, `CLAUDE.md`, and `skills/cosmo-rattle/SKILL.md` matching `anthropics/rattle` conventions so coding agents can immediately build, extend, benchmark, and prove contracts.

## Repository Layout

```text
CosmoRattle/
├── AGENTS.md / CLAUDE.md       # Agent entry-point instructions
├── skills/cosmo-rattle/SKILL.md # Reusable agent playbook
├── .bazelrc / .bazelversion / MODULE.bazel / BUILD.bazel
├── LICENSE                     # Apache-2.0
├── README.md
├── docs/
│   ├── EXAMPLES.md             # Step-by-step pedagogical setup & cosmology walkthroughs
│   ├── CONFIG.md               # Zero-Rust YAML configuration schema
│   ├── USAGE.md                # Rust/Rattle API reference, custom likelihoods & testing
│   └── VERIFICATION.md         # Hybrid proof architecture & Rattle bootstrap guide
├── configs/                    # Editable YAML run templates (no Rust required)
├── scripts/build_native_cli.sh # Builds ./build/cosmo_rattle_run via rustc
├── src/
│   ├── lib.rt                  # Plain Rattle crate root (#![targets("x86_64-linux")])
│   ├── prng.rt                 # Plain Rattle (#[total]) SplitMix64 + Xoshiro256**
│   ├── accept.rt               # Plain Rattle (#[total]) schedule & indexing contracts
│   ├── config.rs               # Rust dialect: zero-dependency YAML parser & runner
│   ├── distributions.rs        # Rust dialect: exact-constant uniforms, cached Box–Muller, mh_accept
│   ├── linalg.rs               # Rust dialect: zero-alloc Cholesky, triangular solves, OnlineCovariance
│   ├── diagnostics.rs          # Rust dialect: split-R-hat, R-1, autocovariance, split-chain ESS
│   ├── likelihood.rs           # Rust dialect: LogPosterior, priors, Gaussian, GL16 FlatLcdmToy
│   └── mcmc.rs                 # Rust dialect: Adaptive MH, parallel runner, GetDist export (+ test)
├── specs/Lib.antt              # AnTT specs for prng.rt & accept.rt
├── proofs/Lib.antt             # AnTT default tactic & proof workspace
├── examples/
│   ├── cli/                    # Primary YAML CLI binary (`cosmo_rattle_run` & `_fast`)
│   └── lcdm_demo/              # Proved (`lcdm_demo`) & fast (`lcdm_demo_fast`) benchmark binaries
└── python_ref/                 # Validation & Cobaya/GetDist test harness ONLY
    ├── cosmo_rattle_ref.py     # Bit-exact reference oracle for parity tests
    ├── test_validation.py      # Unit & statistical validation suite
    ├── test_cobaya_comparison.py # End-to-end Cobaya 3.5.5 + GetDist 1.7.0 cross-validation
    └── run_config.py           # Optional zero-compile sanity-check runner (slow; ~177x slower)
```

## Quick Start

### 1. Build & run the compiled binary from a YAML config or Python wrapper (primary workflow)

**From the terminal (YAML):**
```bash
./scripts/build_native_cli.sh
./build/cosmo_rattle_run configs/flat_lcdm.yaml
```

**From Python / Jupyter (zero performance loss — runs the compiled binary underneath):**
```python
import cosmorattle as cr  # `pip install -e .` (auto-builds binary if missing)

res = cr.run_yaml("configs/flat_lcdm.yaml")
print(res.summary_table())          # 5.5M+ steps/s in compiled binary
samples = res.to_getdist()          # GetDist MCSamples ready for triangle plots

# Or drive any Cobaya + CAMB YAML with 4 parallel GIL-free workers:
res_camb = cr.run_cobaya(cobaya_yaml="configs/cobaya_models/camb_bao.yaml")
```

For step-by-step setup walkthroughs (custom data, Gaussian priors, GetDist triangle plots, Python wrapper), see [docs/EXAMPLES.md](docs/EXAMPLES.md). For the full YAML schema, see [docs/CONFIG.md](docs/CONFIG.md).

### 2. Run the validation harness (Python — testing & Cobaya cross-checks only)

`python_ref/` is **not** meant for production sampling (it is ~177× slower than `./build/cosmo_rattle_run`); it exists solely to verify bit-exact parity and cross-check against Cobaya, GetDist, and `scipy.integrate.quad`:

```bash
cd python_ref
python3 -m unittest test_validation.py
```

### 2. Minimal example (Rattle / Rust)

```rust
use std::sync::Arc;
use cosmo_rattle::likelihood::{FlatPrior, MultivariateGaussian};
use cosmo_rattle::mcmc::{McmcConfig, export_getdist_chains, run_multi_chain_parallel};

let prior = FlatPrior::new(vec![-10.0, -10.0], vec![10.0, 10.0]);
let target = Arc::new(MultivariateGaussian::new(
    vec![1.5, -2.0],
    &[1.0, 0.8, 0.8, 2.0],
    Some(prior),
));
let cfg = McmcConfig::default_with_steps(40_000, 6_000, 42);
let inits = vec![vec![0.0, 0.0], vec![3.0, -4.0], vec![-1.0, 1.0], vec![4.0, 1.0]];
let res = run_multi_chain_parallel(target, &inits, &[0.5, 0.5], &cfg);
println!("max R-1 = {:.5}, min ESS = {:.1}", res.max_r_minus_1(), res.min_ess());
export_getdist_chains("out/gauss2d", &["theta0", "theta1"], &["\\theta_0", "\\theta_1"], &res.chains).unwrap();
```

### 3. Build & verify with Rattle (x86-64 Linux)

Ensure `anthropics/rattle` is cloned at `../rattle-repo` (or update `MODULE.bazel`) and bootstrapped to produce `../rattle-repo/rattle/build/rattle` (see [docs/VERIFICATION.md](docs/VERIFICATION.md)):

```bash
bazel run //examples/lcdm_demo:lcdm_demo_fast  # Fast unproved O3 benchmark
bazel run //:cosmo_rattle.dev                  # Incremental AnTT proof check
bazel build //:cosmo_rattle                    # Full verified library build
bazel test //:cosmo_rattle_test                # Verified unit tests
bazel run //examples/lcdm_demo                 # Proved O3 demo binary
```

## Validation & Benchmark Results (vs Cobaya `3.5.5` + GetDist `1.7.0`)

Measured on a 12-core x86-64 Linux workstation (`rustc 1.92.0 --edition 2024 -O`, 4 parallel chains in CosmoRattle vs single-chain Cobaya `mcmc` converging to `Rminus1_stop = 0.002`):

| Benchmark | CosmoRattle (`-O`, 4 threads) | Cobaya `3.5.5` (Python) | Posterior Agreement |
| :--- | :--- | :--- | :--- |
| **2D Correlated Gaussian** | `9.42 ms` (`16.99M steps/s`, 160k steps) | `10,733 ms` (8,560 acc. rows) | $\theta_0 = 1.494 \pm 0.998$ vs `1.492 ± 1.017` (truth `1.5 ± 1.0`) |
| **4D CMB/BAO Gaussian** (`H0`, `ombh2`, `omch2`, `ns`) | `21.91 ms` (`10.96M steps/s`, 240k steps) | `10,717 ms` (37,280 acc. rows) | $\max |\rho_{\text{CR}} - \rho_{\text{Cobaya}}| = 0.0087$; all means within $0.02\sigma$ |
| **Flat $\Lambda$CDM** (`H0`, `omegam`, GL16 $D_C(z)$) | `27.65 ms` (`5.79M steps/s`, 160k steps) | `6,643 ms` (14,800 acc. rows) | $H_0 = 67.3678 \pm 1.0710$ vs `67.3677 ± 1.0674`; $\rho = -0.8468$ vs `-0.8474` |

Additional checks:
- **16-point Gauss–Legendre $D_C(z)$ vs `scipy.integrate.quad`:** max relative error `< 1e-13` across $z \in [0.05, 1.60]$.
- **Python reference suite (`test_validation.py`):** **7/7 passed** in `2.99 s` (bit-exact `Rng::for_chain(42, 0)` parity with compiled Rust).
- **Parallel determinism:** `run_multi_chain_parallel` verified bit-for-bit identical to sequential `run_multi_chain`.
- **Rattle AnTT proof checking:** **Pending compiler bootstrap** (`../rattle-repo/rattle/build/rattle` takes ~4–6 h on 12 cores).

## Documentation

- [docs/EXAMPLES.md](docs/EXAMPLES.md) — **Pedagogical setup guide & step-by-step examples** (from fresh clone to GetDist plots)
- [docs/CONFIG.md](docs/CONFIG.md) — **No-Rust YAML configuration guide** and schema reference
- [docs/INTEROP.md](docs/INTEROP.md) — **Cobaya, CAMB, C, C++ & Fortran zero-overhead interop guide** (with AI-agent anti-patterns checklist)
- [AGENTS.md](AGENTS.md) & [skills/cosmo-rattle/SKILL.md](skills/cosmo-rattle/SKILL.md) — Agent entry points and operational playbook
- [docs/USAGE.md](docs/USAGE.md) — Rust/Rattle API reference, custom likelihoods, GetDist export, and Cobaya/Rust test recipes
- [docs/VERIFICATION.md](docs/VERIFICATION.md) — Hybrid proof architecture, Rattle bootstrap instructions, and proof-lifting roadmap

## Disclaimer & Licence

Anthropic's Rattle is an experimental, unmaintained research preview not intended for production security-critical use. This repository is licensed under the [Apache License 2.0](LICENSE).

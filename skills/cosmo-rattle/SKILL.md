---
name: cosmo-rattle
description: Build, extend, benchmark, and formally verify cosmological MCMC analyses with CosmoRattle (Rattle + AnTT + Cobaya/GetDist validation). Use when adding cosmological likelihoods, running or diagnosing chains, optimising hot loops, or lifting Rust-dialect modules to proved plain Rattle.
license: Apache-2.0
---

# CosmoRattle Agent Playbook

## 1. Architecture Rules

`CosmoRattle` separates decidable formal invariants from high-throughput floating-point numerics:

1. **Plain Rattle (`.rt`):** `src/prng.rt` (`SplitMix64`, `Rng::seed_from_u64`, `Rng::for_chain`, `next_u64`, `next_u53`) and `src/accept.rt` (`clamp_index`, `retained_samples`, `should_record_step`, `should_adapt_step`). Every function is `#[total]` over pure `u64`/`usize` so `default_tactic` (`auto`, `with_powers`, `with_elements`, `with_lists`) can discharge obligations cleanly.
2. **Rust dialect (`.rs`):** `src/distributions.rs`, `src/linalg.rs`, `src/diagnostics.rs`, `src/likelihood.rs`, `src/mcmc.rs`. Rattle proves memory safety automatically while the inner MH loop runs with zero heap allocations, cached `sin_cos` Box–Muller pairs, 16-point Gauss–Legendre quadrature, and parallel OS threads (`run_multi_chain_parallel`).
3. **Ergodicity invariant:** Covariance adaptation and Robbins–Monro scale tuning are strictly disabled for `step >= burn_in` (`should_adapt_step` contract in `src/accept.rt`). Never modify `prop_chol` or `scale_sq` after `burn_in`.

## 2. Adding a New Cosmological Likelihood

1. Implement `LogPosterior` in `src/likelihood.rs` (or a new `.rs` module registered in `src/lib.rt`):
   - Precompute Cholesky factors and `1.0 / sigma` inverse uncertainties in `new(...)`.
   - Use stack buffers (`[f64; 32]` fast path) instead of heap `Vec`s inside `log_posterior`.
   - Return `f64::NEG_INFINITY` for out-of-prior points or non-finite physics outputs.
2. Mirror the likelihood in `python_ref/cosmo_rattle_ref.py` so numerical parity and Cobaya cross-checks remain reproducible.
3. Export chains with `export_getdist_chains(root, names, labels, &res.chains)` and validate against `cobaya` + `getdist.loadMCSamples`.

## 3. Verification & Benchmark Loop

Check whether `../rattle-repo/rattle/build/rattle` exists first:

- **With Rattle bootstrapped:**
  1. Time and test quickly with `bazel run //examples/lcdm_demo:lcdm_demo_fast` (`proved = False, o3 = True, whole_program = True`).
  2. Check proofs incrementally with `bazel run //:cosmo_rattle.dev` (filter with `-- --only prng` or `-- --only accept`).
  3. Close open goals in `proofs/Lib.antt` without weakening contracts or adding `proved = False` to `:cosmo_rattle`.
  4. Finish with `bazel build //:cosmo_rattle && bazel test //:cosmo_rattle_test`.
- **Before Rattle is bootstrapped (fast local validation):**
  1. Run `cd python_ref && python3 -m unittest test_validation.py`.
  2. Compile and run with `rustc --edition 2024 -O` (see `docs/USAGE.md` §5) and export chains via `lcdm_demo --export-dir /tmp/cr_chains`.
  3. Cross-validate against real Cobaya: `python python_ref/test_cobaya_comparison.py --export-dir /tmp/cr_chains`.

## 4. Diagnosing MCMC Issues

- **Acceptance rate far from `0.234` ($d \ge 2$) or `0.44` ($d = 1$):** Check `tune_scale = true`, `burn_in >= 2000`, and sensible `initial_stds`.
- **High split-$\hat{R}$ (`> 1.01`) or $R - 1$ (`> 0.01`):** Increase `burn_in` or `n_steps`, check for multimodality, or disperse `initials`.
- **Low ESS (`< 400`):** Strong parameter degeneracies — verify `adapt_interval > 0` and `adapt_start < burn_in` so empirical covariance adapts before recording starts.
- **Cholesky failure:** Increase `adapt_jitter` (default `1e-8`, or `1e-12` when parameters span $10^{-4}$ like $\Omega_b h^2$).

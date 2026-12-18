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

## 2. Adding or Linking a Cosmological Likelihood

Choose the lowest-overhead tier first (see `docs/INTEROP.md` for full C/C++/Fortran/Cobaya templates):

1. **Native Rust/Rattle (`t_eval < 50 µs`, analytic or emulator MLP):**
   - Implement `LogPosterior` in `src/likelihood.rs` (precompute Cholesky / `1 / sigma`, stack `[f64; 32]` fast path, return `f64::NEG_INFINITY` outside prior).
2. **Compiled C / C++ / Fortran library (`~3 ns` FFI overhead):**
   - Export `double cosmorattle_logpost(const double* theta, size_t dim, void* ctx)` (`extern "C"` in C++, `bind(C)` + `iso_c_binding` in Fortran), compile with `-O3 -shared -fPIC`, and reference via `likelihood: { type: shared_library, path: ..., thread_safe: true|false }`.
   - For static Rattle/Bazel linking, add `cc_library` to `cc_deps` on `//:cosmo_rattle_ext` and list `axioms = ["cosmo_rattle_ext::ffi::*"]` on the binary (keep core `//:cosmo_rattle` pure).
3. **Existing Cobaya likelihood + CAMB / CLASS theory (`t_eval >= 0.5 ms`):**
   - Point `likelihood: { type: cobaya_bridge, python_bin: ..., cobaya_yaml: ..., include_cobaya_prior: false, omp_threads: <cores / n_chains> }` at any standard Cobaya YAML.
   - One persistent binary-framed worker (`python_ref/cobaya_worker.py`) spawns per chain thread, bypassing the Python GIL while keeping native ~1 ns box-prior rejection.
   - **Never** spawn Python per step, **never** send JSON/ASCII floats over pipes, and **never** leave `omp_threads` unset with multiple parallel CAMB chains.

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

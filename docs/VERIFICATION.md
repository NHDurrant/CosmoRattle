# Verification Architecture & Rattle Workflow

`CosmoRattle` follows Anthropic's recommended design for fast, verified Rattle crates (`rattle/skills/rattle/references/large.md`): isolate decidable invariants into small, pure plain-Rattle `.rt` modules while keeping floating-point heuristics and hot loops in Rattle's Rust dialect (`.rs`), where Rattle still proves full memory safety automatically.

## Verification Tiers

| Module | Dialect | Current Guarantees |
| :--- | :--- | :--- |
| `src/lib.rt` | Plain Rattle | Target pinned to `x86_64-linux` |
| `src/prng.rt` | Plain Rattle (`#[total]`) | Pure wrapping `u64` arithmetic (zero overflow/float-NaN goals); `SplitMix64::next_u64` functional spec, `Rng::seed_from_u64` & `Rng::for_chain` (`NonZeroState`), `Rng::next_u53` (`< 2^53`) |
| `src/accept.rt` | Plain Rattle (`#[total]`) | Pure `usize` invariants: `clamp_index` (`< len`, identity), `retained_samples` (`0` when `n_steps <= burn_in`), `should_record_step` (`false` during burn-in), `should_adapt_step` (`false` post-burn-in & when `adapt_interval == 0`) |
| `src/distributions.rs` | Rattle Rust dialect | Automatic memory safety (checked indexing/overflow, no `unsafe`) |
| `src/linalg.rs` | Rattle Rust dialect | Automatic memory safety (zero-allocation `_into` kernels, no `unsafe`) |
| `src/diagnostics.rs` | Rattle Rust dialect | Automatic memory safety (split-$\hat{R}$, $R - 1$, split-chain ESS) |
| `src/likelihood.rs` | Rattle Rust dialect | Automatic memory safety (stack fast-path Gaussian, GL16 flat $\Lambda$CDM) |
| `src/mcmc.rs` | Rattle Rust dialect | Automatic memory safety + verified `std::thread::spawn` parallelism |

> **Current status:** Numerical accuracy, bit-exact PRNG parity, parallel determinism, and statistical agreement against Python **Cobaya `3.5.5`** + **GetDist `1.7.0`** have been verified on x86-64 Linux. Formal AnTT proof checking via `bazel build` has **not yet been executed** because `anthropics/rattle` ships no prebuilt binaries and `build/rattle` must be bootstrapped first.

## Bootstrapping Rattle on x86-64 Linux

Prerequisites from `anthropics/rattle`:
- x86-64 Linux with AVX2
- 16–32 GiB RAM (32 GiB recommended for bootstrap) and ~10 GB free disk
- `git`, `gcc`, `bash` 4.4+, GNU coreutils 8.31+, `rustup`, and `bazelisk` installed as `bazel`

```bash
# Install the pinned nightly musl target used by antt
cd ../rattle-repo/antt
rustup target add x86_64-unknown-linux-musl

# Cold bootstrap (4–6 hours on 12 cores; stages 4 & 5 must match byte-for-byte)
cd ../rattle
./bootstrap.sh
```

The resulting compiler binary is written to `../rattle-repo/rattle/build/rattle`.

## Fast Benchmarking & Checking Proof Goals

From the root of `CosmoRattle/`:

```bash
# 1. Fast unproved O3 benchmark binary (per Rattle large.md workflow)
bazel run //examples/lcdm_demo:lcdm_demo_fast

# 2. Incremental proof check during development
bazel run //:cosmo_rattle.dev
bazel run //:cosmo_rattle.dev -- --only prng
bazel run //:cosmo_rattle.dev -- --only accept

# 3. Full verified build + verified unit test runner (rattle_test)
bazel build //:cosmo_rattle
bazel test //:cosmo_rattle_test

# 4. Proved O3 demo executable
bazel run //examples/lcdm_demo
```

When `bazel run //:cosmo_rattle.dev` prints an open goal:
1. Check whether the goal is true from the printed facts; if not, strengthen a precondition, loop invariant, or callee `ensures` clause.
2. Otherwise, add a lemma to `default_tactic` in `proofs/Lib.antt` or discharge that goal explicitly by referencing its generated name from `Rattle.cosmo_rattle.crate.needs`.
3. Confirm `bazel build //:cosmo_rattle` exits with `0` (`.dev` does not produce a final verdict).

## Planned Proof-Lifting Roadmap

1. Close all open AnTT goals reported for `src/prng.rt` and `src/accept.rt` against `specs/Lib.antt`.
2. Add `MaybeNan<f64>` / `IsFinite` contracts to `distributions.rs` (`next_f64_unit`, `next_f64_open`, `mh_accept`).
3. Lift `src/linalg.rs` Cholesky & `OnlineCovariance` dimension/pivot invariants to plain `.rt`.
4. Add SIMD (`core::simd`) batch evaluation for high-dimensional likelihoods (`d >= 8`) once profiled against `lcdm_demo_fast`.

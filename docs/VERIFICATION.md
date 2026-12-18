# Verification Architecture & Rattle Workflow

`CosmoRattle` is structured around Rattle's hybrid verification model so that critical deterministic logic carries explicit AnTT contracts immediately while heavier numerical modules get automatic memory-safety proofs first and can be lifted incrementally.

## Verification Tiers

| Module | Dialect | Current Guarantees |
| :--- | :--- | :--- |
| `src/lib.rt` | Plain Rattle | Target pinned to `x86_64-linux` |
| `src/prng.rt` | Plain Rattle (`#[total]`) | Contracts on `SplitMix64::next_u64`, `Rng::seed_from_u64`, `Rng::for_chain` (`NonZeroState`), and `Rng::next_u53` (`< 2^53`) |
| `src/accept.rt` | Plain Rattle (`#[total]`) | Contracts on `clamp_index` (`< len`, identity), `retained_samples` (`0` when `n_steps <= burn_in`), plus NaN-safe `mh_accept` |
| `src/linalg.rs` | Rattle Rust dialect | Automatic memory safety (checked indexing/overflow, no `unsafe`) |
| `src/diagnostics.rs` | Rattle Rust dialect | Automatic memory safety (checked indexing/overflow, no `unsafe`) |
| `src/likelihood.rs` | Rattle Rust dialect | Automatic memory safety (checked indexing/overflow, no `unsafe`) |
| `src/mcmc.rs` | Rattle Rust dialect | Automatic memory safety (checked indexing/overflow, no `unsafe`) |

> **Current status:** Numerical correctness and bit-exact PRNG parity have been verified via `python_ref/test_validation.py` and `rustc 1.92.0 --edition 2024 -O`. Formal AnTT proof checking has **not yet been executed** because `anthropics/rattle` does not publish prebuilt binaries and `build/rattle` must be bootstrapped first.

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

## Checking & Closing Proof Goals

From the root of `CosmoRattle/`:

```bash
# Fast incremental check during proof development
bazel run //:cosmo_rattle.dev

# Restrict to a single function prefix
bazel run //:cosmo_rattle.dev -- --only prng

# Full verified build (fails if any proof goal remains open)
bazel build //:cosmo_rattle

# Verified unit tests and optimised demo binary
bazel test //:cosmo_rattle_test
bazel run //examples/lcdm_demo
```

When `bazel run //:cosmo_rattle.dev` prints an open goal:
1. Check whether the goal is true from the printed facts; if not, strengthen a precondition, loop invariant, or callee `ensures` clause.
2. Otherwise, add a lemma to `default_tactic` in `proofs/Lib.antt` or discharge that goal explicitly by referencing its generated name from `Rattle.cosmo_rattle.crate.needs`.
3. Confirm `bazel build //:cosmo_rattle` exits with `0` (remember `.dev` does not produce a final verdict).

## Planned Proof-Lifting Roadmap

1. Close all open AnTT goals reported for `src/prng.rt` and `src/accept.rt` against `specs/Lib.antt`.
2. Add explicit finite/non-NaN contracts (`IsFinite` or `MaybeNan<f64>`) to `next_f64_unit`, `next_f64_open`, `next_standard_normal`, and `mh_accept`.
3. Lift `src/linalg.rs` to plain `.rt` with invariants on matrix dimensions (`length m ≡ d * d`), symmetry, and positive Cholesky pivots.
4. Lift `src/diagnostics.rs` bounds (`split_rhat`, `effective_sample_size` clamped to `[1, M*N]`).

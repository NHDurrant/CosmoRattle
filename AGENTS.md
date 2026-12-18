# Working with CosmoRattle

`CosmoRattle` (`cosmo_rattle`) is a hybrid-verified Cosmology MCMC library written for Anthropic's **Rattle** language (`anthropics/rattle`), paired with a bit-exact Python/NumPy reference and a Cobaya/GetDist validation suite.

## Agent Skill Entry Point

Before editing Rattle code, AnTT specs/proofs, or cosmological likelihoods, read:

| Task | Read first |
| :--- | :--- |
| Adding likelihoods, tuning MCMC, running Cobaya checks, or lifting proofs | [skills/cosmo-rattle/SKILL.md](skills/cosmo-rattle/SKILL.md) |
| Linking Cobaya, CAMB, C, C++, or Fortran without overhead | [docs/INTEROP.md](docs/INTEROP.md) |
| Rattle `.rt` contracts & Bazel proving loop | `../rattle-repo/skills/rattle/SKILL.md` |
| AnTT `.antt` syntax & tactics | `../rattle-repo/skills/antt/SKILL.md` |

## Repository Map (Token-Efficient)

- **Zero-overhead Python wrapper (`pip install -e .`):** `pyproject.toml`, `cosmorattle/{__init__,wrapper}.py` (`cr.run`, `cr.run_yaml`, `cr.run_cobaya`, `cr.compile_shared_likelihood`) — calls compiled `build/cosmo_rattle_run` with 0% MCMC overhead
- **Zero-Rust YAML CLI & configs:** `src/config.rs`, `examples/cli/`, `configs/{gauss2d,cosmo4d,flat_lcdm,c_shared_lib,cobaya_camb_bao}.yaml`, `scripts/build_native_cli.sh`, `docs/CONFIG.md`
- **External FFI & Cobaya/CAMB bridge:** `ffi/cosmorattle_bridge.{h,c}`, `ffi/BUILD.bazel`, `ffi/c_example/bao_like.c`, `src/ffi.rs`, `python_ref/cobaya_worker.py`, `docs/INTEROP.md`
- **Plain Rattle (`.rt`, integer-verified `#[total]` contracts):** `src/lib.rt`, `src/prng.rt`, `src/accept.rt`, `specs/Lib.antt`, `proofs/Lib.antt`
- **Rust-dialect numerical engine (`.rs`, zero-allocation hot loops):** `src/distributions.rs`, `src/linalg.rs`, `src/diagnostics.rs`, `src/likelihood.rs`, `src/mcmc.rs`
- **Demo & benchmark binary:** `examples/lcdm_demo/` (`lcdm_demo` proved + `lcdm_demo_fast` unproved O3)
- **Reference & Cobaya cross-checks:** `python_ref/cosmo_rattle_ref.py`, `python_ref/test_validation.py`, `python_ref/test_cobaya_comparison.py`

## Verification Checklist for Agents

1. **Keep plain `.rt` contracts decidable:** Do not put raw floating-point arithmetic (`+`, `-`, `*`, `/`, `ln`, `sqrt`) directly inside plain `.rt` functions unless you intend to supply manual `RattleIeee` proofs (or use `MaybeNan<f64>`). Keep integer scheduling/PRNG contracts in `.rt` and float hot paths in `.rs`.
2. **Preserve zero allocations in the inner MH loop:** Never allocate `Vec`s per step inside `run_adaptive_mh`, `OnlineCovariance::update`, or `LogPosterior::log_posterior`.
3. **Follow the zero-overhead interop rules ([docs/INTEROP.md](docs/INTEROP.md)):**
   - Use `type: shared_library` (`dlopen` C/C++/Fortran `.so`) or static Rattle `cc_deps` + `axioms` for compiled libraries (~3 ns overhead); set `thread_safe: false` if Fortran/C code has global mutable state.
   - Use `type: cobaya_bridge` (1 persistent binary-framed worker per chain) for Cobaya/CAMB; always set `omp_threads = cores / n_chains` and `include_cobaya_prior: false` so CosmoRattle pre-filters priors natively.
   - Never spawn subprocesses per step, never use JSON/text pipes in the hot loop, and keep `//:cosmo_rattle` free of `extern "C"` (gate FFI under `feature = "external_ffi"` / `//:cosmo_rattle_ext`).
4. **Always run validation after edits:**
   - Python unit tests: `cd python_ref && python3 -m unittest test_validation.py`
   - Fast native check (pre-bootstrap): see `docs/USAGE.md` §5
   - Cobaya comparison (with `cobaya` + `getdist`): `python python_ref/test_cobaya_comparison.py --export-dir <dir>`
   - Rattle proofs (once `../rattle-repo/rattle/build/rattle` exists): `bazel run //:cosmo_rattle.dev` then `bazel build //:cosmo_rattle && bazel test //:cosmo_rattle_test`

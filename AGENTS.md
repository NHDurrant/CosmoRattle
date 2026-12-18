# Working with CosmoRattle

`CosmoRattle` (`cosmo_rattle`) is a hybrid-verified Cosmology MCMC library written for Anthropic's **Rattle** language (`anthropics/rattle`), paired with a bit-exact Python/NumPy reference and a Cobaya/GetDist validation suite.

## Agent Skill Entry Point

Before editing Rattle code, AnTT specs/proofs, or cosmological likelihoods, read:

| Task | Read first |
| :--- | :--- |
| Adding likelihoods, tuning MCMC, running Cobaya checks, or lifting proofs | [skills/cosmo-rattle/SKILL.md](skills/cosmo-rattle/SKILL.md) |
| Rattle `.rt` contracts & Bazel proving loop | `../rattle-repo/skills/rattle/SKILL.md` |
| AnTT `.antt` syntax & tactics | `../rattle-repo/skills/antt/SKILL.md` |

## Repository Map (Token-Efficient)

- **Zero-Rust YAML CLI & configs:** `src/config.rs`, `examples/cli/`, `configs/{gauss2d,cosmo4d,flat_lcdm}.yaml`, `python_ref/run_config.py`, `scripts/build_native_cli.sh`, `docs/CONFIG.md`
- **Plain Rattle (`.rt`, integer-verified `#[total]` contracts):** `src/lib.rt`, `src/prng.rt`, `src/accept.rt`, `specs/Lib.antt`, `proofs/Lib.antt`
- **Rust-dialect numerical engine (`.rs`, zero-allocation hot loops):** `src/distributions.rs`, `src/linalg.rs`, `src/diagnostics.rs`, `src/likelihood.rs`, `src/mcmc.rs`
- **Demo & benchmark binary:** `examples/lcdm_demo/` (`lcdm_demo` proved + `lcdm_demo_fast` unproved O3)
- **Reference & Cobaya cross-checks:** `python_ref/cosmo_rattle_ref.py`, `python_ref/test_validation.py`, `python_ref/test_cobaya_comparison.py`

## Verification Checklist for Agents

1. **Keep plain `.rt` contracts decidable:** Do not put raw floating-point arithmetic (`+`, `-`, `*`, `/`, `ln`, `sqrt`) directly inside plain `.rt` functions unless you intend to supply manual `RattleIeee` proofs (or use `MaybeNan<f64>`). Keep integer scheduling/PRNG contracts in `.rt` and float hot paths in `.rs`.
2. **Preserve zero allocations in the inner MH loop:** Never allocate `Vec`s per step inside `run_adaptive_mh`, `OnlineCovariance::update`, or `LogPosterior::log_posterior`.
3. **Always run validation after edits:**
   - Python unit tests: `cd python_ref && python3 -m unittest test_validation.py`
   - Fast native check (pre-bootstrap): see `docs/USAGE.md` §5
   - Cobaya comparison (with `cobaya` + `getdist`): `python python_ref/test_cobaya_comparison.py --export-dir <dir>`
   - Rattle proofs (once `../rattle-repo/rattle/build/rattle` exists): `bazel run //:cosmo_rattle.dev` then `bazel build //:cosmo_rattle && bazel test //:cosmo_rattle_test`

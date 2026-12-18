# Pedagogical Setup & Examples

`CosmoRattle` is designed around a simple split:

- **Use the compiled binary (`./build/cosmo_rattle_run`) or Rattle crate (`cosmo_rattle`) for sampling** — fast, deterministic, parallel, and built for Rattle's safety/contract workflow (5–18 million steps/s on a 12-core desktop).
- **Use Python only for plotting & validation** (`getdist` triangle plots, `test_validation.py`, and `test_cobaya_comparison.py`).

This guide walks step-by-step from a fresh clone to running your own cosmological MCMC analysis and plotting the resulting posteriors.

---

## Step 0: First-Time Setup

Clone the repository and build the native CLI binary once:

```bash
git clone https://github.com/NHDurrant/CosmoRattle.git
cd CosmoRattle
./scripts/build_native_cli.sh
```

This creates `./build/cosmo_rattle_run` (takes ~1–2 seconds with `rustc`). You never need to recompile when editing `.yaml` config files.

Run the built-in flat $\Lambda$CDM example to confirm everything works:

```bash
./build/cosmo_rattle_run configs/flat_lcdm.yaml
```

You should see output similar to:

```text
=== CosmoRattle: flat_lcdm ===
  4 chains x 40000 steps (burn_in=6000, thin=2, parallel=true) in 29.08 ms (5502270 steps/s)
  mean acceptance = 0.238 | max split R-hat = 1.0006 | max R-1 = 0.00042 | min ESS = 15899.0

  Parameter              Mean          Std split_Rhat        R-1        ESS
  H0                 67.37445      1.07083     1.0006    0.00042    16068.9
  omegam              0.31613      0.02103     1.0006    0.00023    15899.0
```

Three sets of files are written automatically to `out/`:
- `out/flat_lcdm_1.txt` … `out/flat_lcdm_4.txt` — chain samples (`weight  -ln P  H0  omegam`)
- `out/flat_lcdm.paramnames` — parameter names and LaTeX labels for GetDist
- `out/flat_lcdm.summary.txt` — plain-text summary table you can inspect or archive

---

## Example 1: Setting Up Your Own Gaussian Test Case

Suppose you want to sample a 2D correlated posterior—for instance, a quick Fisher-matrix forecast—without touching Rust code. Copy `configs/gauss2d.yaml` to `configs/my_forecast.yaml`:

```yaml
run:
  name: my_forecast
  output_root: out/my_forecast
  parallel: true

sampler:
  n_chains: 4
  n_steps: 40000
  burn_in: 6000       # adaptation stops here to preserve exact stationarity
  thin: 2             # keeps every 2nd post-burn-in draw
  adapt_start: 300
  adapt_interval: 100
  adapt_jitter: 1.0e-8
  tune_scale: true
  seed: 12345

params:
  alpha:
    latex: "\\alpha"
    prior: [-10.0, 10.0]   # flat box bounds [min, max]
    ref: [0.0, 1.0]        # starting points drawn around 0.0 ± 1.0
    proposal: 0.3          # initial 1D proposal step size
  beta:
    latex: "\\beta"
    prior: [-10.0, 10.0]
    ref: [1.0, 1.0]
    proposal: 0.3

likelihood:
  type: multivariate_gaussian
  mean: [0.5, 1.2]
  std: [0.4, 0.8]          # marginal 1-sigma widths
  corr: [
    [1.0, -0.7],
    [-0.7, 1.0]
  ]
```

Run it immediately (no recompilation):

```bash
./build/cosmo_rattle_run configs/my_forecast.yaml
```

### What to check in the output
1. **Acceptance rate:** Should settle near `0.234` for 2+ parameters (`0.44` in 1D) thanks to `tune_scale: true`.
2. **Convergence:** Aim for `split_Rhat < 1.01` and `R-1 < 0.01`. If higher, increase `burn_in` or `n_steps`.
3. **Effective sample size (ESS):** Aim for `ESS > 1000` for smooth marginalised contours.

---

## Example 2: Plugging In Real $\mu(z)$ and $H(z)$ Data + an External $H_0$ Prior

In `configs/flat_lcdm.yaml`, `synthetic_truth` generates noiseless mock observations automatically. To fit **your own measurements**, remove `synthetic_truth` and provide `mu_obs` and/or `hz_obs` directly:

```yaml
run:
  name: my_lcdm_fit
  output_root: out/my_lcdm_fit
  parallel: true

sampler:
  n_chains: 4
  n_steps: 50000
  burn_in: 10000
  thin: 2
  adapt_start: 300
  adapt_interval: 100
  adapt_jitter: 1.0e-8
  tune_scale: true
  seed: 2026

params:
  H0:
    latex: "H_0"
    prior: [50.0, 90.0]
    ref: [70.0, 3.0]
    proposal: 1.0
    # Optional external Gaussian prior, e.g. SH0ES-like [mean, std]:
    gaussian_prior: [73.04, 1.04]
  omegam:
    latex: "\\Omega_m"
    prior: [0.10, 0.60]
    ref: [0.30, 0.04]
    proposal: 0.02

likelihood:
  type: flat_lcdm
  z_mu:   [0.05, 0.15, 0.30, 0.50, 0.80]
  mu_obs: [36.68, 39.24, 40.96, 42.26, 43.52]
  mu_err: [0.10, 0.08, 0.08, 0.09, 0.12]
  z_hz:   [0.38, 0.51, 0.61]
  hz_obs: [81.5, 90.4, 97.3]
  hz_err: [1.9, 1.9, 2.1]
```

Run it with:

```bash
./build/cosmo_rattle_run configs/my_lcdm_fit.yaml
```

> **Tip:** To compare runs *with* and *without* the external `gaussian_prior`, save two configs (e.g. `lcdm_no_prior.yaml` and `lcdm_shoes_prior.yaml`) with different `output_root` values—each runs in ~30 ms.

---

## Example 3: Calling CosmoRattle from Python & Plotting with GetDist (Zero Overhead)

Install the lightweight `cosmorattle` Python wrapper once (`pip install -e .` — no sampling happens in Python; it launches `./build/cosmo_rattle_run` directly and loads results back into NumPy / GetDist):

```python
import cosmorattle as cr
from getdist import plots
import matplotlib.pyplot as plt

# 1. Run an existing YAML config at full native speed (~5.5M steps/s):
res = cr.run_yaml("configs/flat_lcdm.yaml")
print(res.summary_table())

# 2. Or configure entirely in Python dicts (still runs compiled binary!):
res2 = cr.run(
    name="py_lcdm",
    params={
        "H0": {"prior": [50.0, 90.0], "ref": [67.4, 3.0], "proposal": 1.0, "latex": "H_0"},
        "omegam": {"prior": [0.10, 0.60], "ref": [0.315, 0.05], "proposal": 0.02, "latex": r"\Omega_m"},
    },
    likelihood={
        "type": "flat_lcdm",
        "synthetic_truth": [67.4, 0.315],
        "z_mu": [0.05, 0.15, 0.30, 0.50, 0.70, 1.00, 1.30, 1.60],
        "mu_err": [0.08] * 8,
        "z_hz": [0.10, 0.38, 0.51, 0.61, 1.48, 2.33],
        "hz_err": [2.5, 2.0, 2.2, 2.5, 4.5, 7.0],
    },
    sampler={"n_chains": 4, "n_steps": 40_000, "burn_in": 6_000, "thin": 2, "seed": 99001},
)

# 3. Load directly into GetDist and plot:
samples = res2.to_getdist()
print(samples.getTable(limit=1).tableTex())

g = plots.get_subplot_plotter()
g.triangle_plot([samples], ["H0", "omegam"], filled=True)
plt.savefig("out/flat_lcdm_triangle.png", dpi=150, bbox_inches="tight")
```

You can also compile a C/C++/Fortran likelihood on the fly (`cr.compile_shared_likelihood("my_like.c", "build/libmy_like.so")`) or run any Cobaya + CAMB YAML in parallel (`cr.run_cobaya(cobaya_yaml="configs/cobaya_models/camb_bao.yaml")`).

Notice how clean the workflow is: **CosmoRattle's compiled binary handles all sampling**, while Python handles only configuration and plotting.

---

## Example 4: Using the Full Rattle / Bazel Toolchain (x86-64 Linux)

When you want to build and verify through Anthropic's Rattle compiler itself (rather than the fast `rustc` CLI helper):

1. Ensure `anthropics/rattle` sits next to `CosmoRattle`:
   ```text
   rattle-cosmo/
   ├── rattle-repo/     # https://github.com/anthropics/rattle (bootstrapped)
   └── CosmoRattle/     # this repo
   ```
2. Bootstrap `rattle-repo/rattle/build/rattle` once (see [VERIFICATION.md](VERIFICATION.md) — takes 4–6 hours on 12 cores).
3. From inside `CosmoRattle/`:
   ```bash
   # Fast unproved O3 benchmark binary
   bazel run //examples/cli:cosmo_rattle_run_fast -- configs/flat_lcdm.yaml

   # Incremental proof check of the plain-Rattle core (prng.rt, accept.rt)
   bazel run //:cosmo_rattle.dev

   # Full verified library & test suite
   bazel build //:cosmo_rattle
   bazel test //:cosmo_rattle_test

   # Proved O3 CLI binary
   bazel run //examples/cli:cosmo_rattle_run -- configs/flat_lcdm.yaml
   ```

---

## Next Steps

- Full YAML schema reference: [docs/CONFIG.md](CONFIG.md)
- Writing custom `LogPosterior` likelihoods in Rust/Rattle: [docs/USAGE.md](USAGE.md)
- Proof architecture and AnTT roadmap: [docs/VERIFICATION.md](VERIFICATION.md)
- Cross-checking against Cobaya: `python python_ref/test_cobaya_comparison.py` (see [docs/USAGE.md](USAGE.md#5-testing-benchmarking--cobaya-cross-validation))

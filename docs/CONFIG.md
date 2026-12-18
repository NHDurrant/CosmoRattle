# YAML Configuration Interface (No Rust Required)

CosmoRattle includes a Cobaya-inspired YAML file interface so you can define, edit, and run cosmological MCMC analyses without writing any Rust or Rattle code.

## Running a Config File

### Primary workflow: compiled binary (`cosmo_rattle_run`)

The compiled Rattle / native binary is the main way to run **CosmoRattle** (5–18 million steps/sec). Build it once, then edit `.yaml` files freely with no recompilation:

```bash
./scripts/build_native_cli.sh
./build/cosmo_rattle_run configs/flat_lcdm.yaml
```

*(With the Rattle/Bazel toolchain bootstrapped on x86-64 Linux: `bazel run //examples/cli:cosmo_rattle_run -- configs/flat_lcdm.yaml`.)*

### Optional sanity-check harness (Python — ~177× slower)

`python_ref/run_config.py` is **only** provided for quick zero-compile parity checks or machines without `rustc` (e.g. a laptop sanity check); do not use it for production runs:

```bash
python3 python_ref/run_config.py configs/flat_lcdm.yaml
```

Both accept the exact same `.yaml` file and write identical GetDist/Cobaya-compatible output files (`<output_root>_1.txt`, …, `<output_root>.paramnames`, and `<output_root>.summary.txt`). For step-by-step setup examples, see [docs/EXAMPLES.md](EXAMPLES.md).

---

## Full Schema Reference

Every CosmoRattle config file has four top-level sections: `run:`, `sampler:`, `params:`, and `likelihood:`.

### 1. `run:`

| Key | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `name` | string | `"cosmo_rattle_run"` | Label printed in logs and summary header |
| `output_root` | string / `none` | `none` | Output prefix for GetDist chains (`<root>_1.txt`, `<root>.paramnames`, `<root>.summary.txt`) |
| `parallel` | bool | `true` | Run chains concurrently across CPU threads (bit-for-bit deterministic) |

### 2. `sampler:`

| Key | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `n_chains` | int | `4` | Number of independent Markov chains |
| `n_steps` | int | `20000` | Total iterations per chain (including `burn_in`) |
| `burn_in` | int | `4000` | Initial steps discarded before recording; adaptation freezes at `burn_in` |
| `thin` | int | `1` | Record every `thin`-th post-burn-in sample |
| `adapt_start` | int | `200` | Step when Haario empirical covariance adaptation begins |
| `adapt_interval` | int | `50` | Steps between proposal Cholesky updates (`0` disables adaptation) |
| `adapt_jitter` | float | `1.0e-8` | Diagonal regularisation (use `1.0e-12` for small-scale params like $\Omega_b h^2$) |
| `tune_scale` | bool | `true` | Robbins–Monro scale tuning during burn-in targeting $\approx 0.234$ acceptance |
| `scale_sq_override` | float / `none` | `none` | Overrides Gelman–Roberts–Gilks default $s_d = 2.38^2 / d$ |
| `seed` | int | `42` | Master 64-bit seed expanded into independent per-chain streams |
| `initials` | 2D list | auto | Optional explicit starting points (`n_chains x d`); if omitted, drawn from each parameter's `ref` |

### 3. `params:`

Each entry under `params:` names a sampled parameter in order:

```yaml
params:
  H0:
    latex: "H_0"                 # optional LaTeX label for GetDist .paramnames
    prior: [50.0, 90.0]          # required: flat box bounds [min, max]
    ref: [67.4, 3.0]             # optional: [center, spread] for auto-dispersed starts
    proposal: 1.0                # optional: initial 1D proposal std
    gaussian_prior: [67.4, 0.5]  # optional: external Gaussian prior [mean, std]
```

### 4. `likelihood:`

#### `type: multivariate_gaussian`
Specify `mean` and **either** `cov` **or** `std` + `corr`:

```yaml
likelihood:
  type: multivariate_gaussian
  mean: [67.4, 0.02237, 0.1200, 0.9649]
  std: [0.54, 0.00015, 0.0012, 0.0042]
  corr: [
    [ 1.00,  0.65, -0.88,  0.55],
    [ 0.65,  1.00, -0.50,  0.45],
    [-0.88, -0.50,  1.00, -0.60],
    [ 0.55,  0.45, -0.60,  1.00]
  ]
```

#### `type: flat_lcdm`
Samples `[H0, omegam]` against distance-modulus $\mu(z)$ and/or $H(z)$ measurements using 16-point Gauss–Legendre quadrature for $D_C(z)$. Provide either real data (`mu_obs`, `hz_obs`) or `synthetic_truth: [H0, Omega_m]` to generate noiseless mock observations automatically:

```yaml
likelihood:
  type: flat_lcdm
  synthetic_truth: [67.4, 0.315]
  z_mu: [0.05, 0.15, 0.30, 0.50, 0.70, 1.00, 1.30, 1.60]
  mu_err: [0.08, 0.08, 0.08, 0.08, 0.08, 0.08, 0.08, 0.08]
  z_hz: [0.10, 0.38, 0.51, 0.61, 1.48, 2.33]
  hz_err: [2.5, 2.0, 2.2, 2.5, 4.5, 7.0]
```

#### `type: shared_library`
Calls a compiled C, C++, or Fortran `.so` directly via POSIX `dlopen` (~3 ns FFI call overhead; see [docs/INTEROP.md](INTEROP.md) for C/C++/Fortran templates):

```yaml
likelihood:
  type: shared_library
  path: "build/libbao_like.so"
  eval_symbol: "cosmorattle_logpost"   # default
  # init_symbol: "cosmorattle_init"    # optional
  # free_symbol: "cosmorattle_free"    # optional
  # config_str: ""                     # optional string passed to init_symbol
  thread_safe: true                    # set false for legacy non-re-entrant Fortran/C
```

#### `type: cobaya_bridge`
Drives any standard Cobaya YAML (including **CAMB** / CLASS theory and Planck/BAO/SNe likelihoods) via 1 persistent binary-framed Python worker per chain (bypasses the Python GIL; see [docs/INTEROP.md](INTEROP.md)):

```yaml
likelihood:
  type: cobaya_bridge
  python_bin: "/path/to/conda/envs/Cosmo1/bin/python"
  worker_script: "python_ref/cobaya_worker.py"
  cobaya_yaml: "configs/cobaya_models/camb_bao.yaml"
  include_cobaya_prior: false          # let CosmoRattle pre-filter priors natively (~1 ns)
  omp_threads: 3                       # set to floor(cores / n_chains) for CAMB OpenMP
```

---

## Ready-to-Edit Templates

- [configs/gauss2d.yaml](../configs/gauss2d.yaml) — 2D correlated Gaussian (`mean` + `cov`)
- [configs/cosmo4d.yaml](../configs/cosmo4d.yaml) — 4D Planck-like CMB/BAO Gaussian (`std` + `corr`)
- [configs/flat_lcdm.yaml](../configs/flat_lcdm.yaml) — Flat $\Lambda$CDM $(H_0, \Omega_m)$ from $\mu(z)$ + $H(z)$
- [configs/c_shared_lib.yaml](../configs/c_shared_lib.yaml) — Compiled C99 shared-library likelihood (`build/libbao_like.so`)
- [configs/cobaya_camb_bao.yaml](../configs/cobaya_camb_bao.yaml) — Real Cobaya `3.5.5` + CAMB `1.6.2` parallel bridge (`configs/cobaya_models/camb_bao.yaml`)

## Loading Output Chains in GetDist

```python
from getdist import loadMCSamples

samples = loadMCSamples("out/flat_lcdm", settings={"ignore_rows": 0.0})
print(samples.getTable(limit=1).tableTex())
```

# External Interop Guide: Cobaya, CAMB, C, C++ & Fortran (Zero-Overhead Design)

This guide explains—for both cosmologists and AI coding agents—how to link existing **Python (Cobaya / CAMB / CLASS)**, **C**, **C++**, and **Fortran** libraries into **CosmoRattle** while keeping compiled MCMC speed and avoiding common FFI/IPC bottlenecks.

---

## 1. Latency & Architecture Decision Matrix

Always pick the lowest-overhead tier that matches the external library's own evaluation cost:

| External Code | Recommended CosmoRattle Bridge | Per-Call Overhead | Measured Throughput (4 chains, 12 cores) | When to Use |
| :--- | :--- | :--- | :--- | :--- |
| Native Rust / Rattle | Implement `LogPosterior` in `src/likelihood.rs` | `0 ns` (inlined) | **5.5–17.8M steps/s** | Analytic models, Fisher/Gaussian likelihoods, exported neural emulators (`CosmoPower` MLPs) |
| **C / C++ / Fortran `.so`** | `type: shared_library` (`dlopen` + direct fn ptr) or static Rattle `cc_deps` | **~3–10 ns** | **~10.3M steps/s** (`libbao_like.so`) | Compiled C/C++ likelihoods, Fortran Boltzmann codes (`camblib.so`), C++ CLASS, ONNX/C++ emulators |
| **Python Cobaya + CAMB** | `type: cobaya_bridge` (1 persistent binary-framed worker per chain) | **~10 µs** (0.07% of CAMB) | **~150–200 CAMB steps/s** (linear $M\times$ scaling) | Any Cobaya YAML (`theory: camb`, Planck `plik`/`clik`, BAO, Pantheon+, custom Python likelihoods) |

**Rule of thumb for AI agents:**
- If `t_eval < 50 µs` (fast likelihood or emulator): **never** use Python IPC—either compile it to a C/C++/Fortran `.so` (`shared_library`) or port the forward pass to native Rust/Rattle.
- If `t_eval >= 0.5 ms` (CAMB, CLASS, full CMB likelihoods): `cobaya_bridge` adds `< 2%` overhead while **bypassing Python's GIL** via 1 persistent worker process per chain.

---

## 2. Linking Cobaya Likelihoods & CAMB Theory (`type: cobaya_bridge`)

### How the bridge stays fast
1. **Persistent per-chain worker processes (`run_multi_chain_with_factory`):** Each chain thread spawns its own long-lived `python_ref/cobaya_worker.py` once at startup (paying CAMB/Cobaya init once, not per step) and completely bypasses Python's GIL across chains.
2. **Raw binary IEEE-754 framing (`ffi/cosmorattle_bridge.c`):** Sends `1` opcode byte + `d * 8` raw little-endian `f64` bytes over POSIX pipes and reads `8` raw `f64` bytes back—zero JSON, zero ASCII float formatting, zero dict allocation (`model.loglike(vec, return_derived=False)`).
3. **Native box-prior pre-filtering (~1 ns):** CosmoRattle checks `prior: [min, max]` in compiled code *before* writing to the pipe. Out-of-bounds proposals never wake Python or CAMB.
4. **OpenMP thread budgeting (`omp_threads`):** CAMB uses OpenMP internally. Running 4 parallel chains with default `OMP_NUM_THREADS=12` causes 48 threads to thrash 12 cores. Always set:
   $$\texttt{omp\_threads} = \max\left(1,\; \left\lfloor \frac{\text{CPU cores}}{\texttt{n\_chains}} \right\rfloor\right)$$
   (e.g. `omp_threads: 3` for 4 chains on a 12-core workstation).
5. **Binary-safe stdout isolation:** `cobaya_worker.py` duplicates fd 1 for binary frames and redirects Python `sys.stdout` / fd 1 to `stderr`, so `[camb]` / `[cobaya]` logs never corrupt the binary pipe.

### Example YAML setup

1. Keep any standard Cobaya YAML (e.g. `configs/cobaya_models/camb_bao.yaml`):
   ```yaml
   theory:
     camb:
       extra_args:
         NonLinear: NonLinear_none
   likelihood:
     camb_bao_like.CambBaoBackground: {}
   params:
     H0:    {prior: {min: 55.0, max: 85.0}}
     ombh2: {prior: {min: 0.018, max: 0.027}}
     omch2: {prior: {min: 0.08, max: 0.16}}
   ```
2. Point CosmoRattle at it (`configs/cobaya_camb_bao.yaml`):
   ```yaml
   likelihood:
     type: cobaya_bridge
     python_bin: "/path/to/conda/envs/Cosmo1/bin/python"
     worker_script: "python_ref/cobaya_worker.py"
     cobaya_yaml: "configs/cobaya_models/camb_bao.yaml"
     include_cobaya_prior: false   # let CosmoRattle enforce box + gaussian_prior natively
     omp_threads: 3                # cores / n_chains
   ```
3. Run natively:
   ```bash
   ./scripts/build_native_cli.sh
   ./build/cosmo_rattle_run configs/cobaya_camb_bao.yaml
   ```

---

## 3. Linking Compiled C, C++ & Fortran Libraries (`type: shared_library`)

Any shared library (`.so` / `.dylib`) exporting the minimal C ABI in [ffi/cosmorattle_bridge.h](../ffi/cosmorattle_bridge.h) runs directly inside CosmoRattle's compiled hot loop (~3 ns overhead):

```c
// Required: return finite log-likelihood/posterior (or -INFINITY on invalid point).
double cosmorattle_logpost(const double* theta, size_t dim, void* ctx);

// Optional lifecycle hooks (omit if stateless):
void* cosmorattle_init(const char* config_str);
void  cosmorattle_free(void* ctx);
```

### A. C example (included in repo)
See [ffi/c_example/bao_like.c](../ffi/c_example/bao_like.c) and [configs/c_shared_lib.yaml](../configs/c_shared_lib.yaml):
```bash
cc -O3 -std=c99 -shared -fPIC ffi/c_example/bao_like.c -lm -o build/libbao_like.so
./build/cosmo_rattle_run configs/c_shared_lib.yaml
```

### B. C++ wrapper template (e.g. C++ CLASS, emulator, or likelihood)
Always wrap exported symbols in `extern "C"` (prevents name mangling) and catch all C++ exceptions before crossing the C boundary:

```cpp
#include <cmath>
#include <cstddef>
#include <new>

struct MyCppModel {
    // Pre-loaded data, Cholesky factors, neural-net weights (read-only during MCMC)
    double z_obs, val_obs, inv_err;
};

extern "C" void* cosmorattle_init(const char* /*config_str*/) {
    return new (std::nothrow) MyCppModel{0.51, 89.65, 1.0 / 2.2};
}

extern "C" double cosmorattle_logpost(const double* theta, std::size_t dim, void* ctx) {
    if (!ctx || dim < 2) return -INFINITY;
    try {
        const auto* m = static_cast<const MyCppModel*>(ctx);
        double h0 = theta[0], om = theta[1];
        double e2 = om * std::pow(1.0 + m->z_obs, 3) + (1.0 - om);
        if (e2 <= 0.0) return -INFINITY;
        double r = (h0 * std::sqrt(e2) - m->val_obs) * m->inv_err;
        return -0.5 * r * r;
    } catch (...) {
        return -INFINITY;
    }
}

extern "C" void cosmorattle_free(void* ctx) {
    delete static_cast<MyCppModel*>(ctx);
}
```
Compile with:
```bash
g++ -O3 -march=native -shared -fPIC my_like.cpp -lm -o build/libmy_cpp_like.so
```

### C. Fortran 2003+ wrapper template (`iso_c_binding` — e.g. CAMB / Fortran likelihoods)
Use `bind(C, name="cosmorattle_logpost")` with `value` scalars and assumed-size `real(c_double), intent(in) :: theta(*)` (zero-copy pass-by-pointer):

```fortran
module cosmorattle_fortran_like
  use, intrinsic :: iso_c_binding
  implicit none
contains
  function cosmorattle_logpost(theta, dim, ctx) bind(C, name="cosmorattle_logpost") result(lp)
    real(c_double), intent(in) :: theta(*)
    integer(c_size_t), value   :: dim
    type(c_ptr), value         :: ctx
    real(c_double)             :: lp
    real(c_double)             :: h0, om, e2, r

    if (dim < 2_c_size_t) then
      lp = -huge(1.0_c_double)
      return
    end if
    h0 = theta(1)
    om = theta(2)
    e2 = om * (1.51_c_double**3) + (1.0_c_double - om)
    if (e2 <= 0.0_c_double) then
      lp = -huge(1.0_c_double)
      return
    end if
    r = (h0 * sqrt(e2) - 89.655237_c_double) / 2.2_c_double
    lp = -0.5_c_double * r * r
  end function cosmorattle_logpost
end module cosmorattle_fortran_like
```
Compile with:
```bash
gfortran -O3 -march=native -shared -fPIC my_like.f90 -o build/libmy_fortran_like.so
```
> **Thread-safety warning for legacy Fortran:** If your Fortran code mutates module globals or `COMMON` blocks (like older Boltzmann codes), set `thread_safe: false` in the CosmoRattle YAML! CosmoRattle automatically serialises calls with a mutex so parallel chains never race—or prefer `cobaya_bridge` (separate OS processes = completely isolated Fortran global state!).

---

## 4. Linking C/C++/Fortran Statically in Rattle (`BUILD.bazel`)

When building through Anthropic's Rattle/Bazel toolchain, keep the core `//:cosmo_rattle` library **100% foreign-code-free** (unconditional Rattle verdict) and isolate all foreign calls behind `cc_deps` + `axioms` (following `rattle/tests/programs/assuming/`):

```python
# In BUILD.bazel:
rattle_library(
    name = "cosmo_rattle_ext",
    cc_deps = ["//ffi:cosmorattle_bridge_c"],
    crate_features = ["external_ffi"],
    deps = ["@rattle//library/std"],
)

# In examples/cli/BUILD.bazel:
rattle_binary(
    name = "cosmo_rattle_run_ffi",
    axioms = ["cosmo_rattle_ext::ffi::*"],
    cc_deps = ["//ffi:cosmorattle_bridge_c"],
    crate_features = ["external_ffi"],
    o3 = True,
    deps = ["//:cosmo_rattle_ext", "@rattle//library/std"],
)
```

---

## 5. AI-Agent Anti-Patterns Checklist (What NOT to Do)

1. **NEVER spawn a Python/shell subprocess per MCMC step:** Subprocess startup is ~50–150 ms; always use the persistent `cobaya_bridge` worker or compiled `shared_library`.
2. **NEVER serialise parameter vectors as JSON or ASCII text in the hot loop:** Binary IEEE-754 framing (`ffi/cosmorattle_bridge.c` + `struct.Struct('<Nd')`) is bit-exact and ~20× faster.
3. **NEVER embed a single `libpython` interpreter across multi-threaded chains:** Python's GIL serialises all threads to `1×` speed. Persistent per-chain workers (`run_multi_chain_with_factory`) scale linearly with cores.
4. **NEVER leave `OMP_NUM_THREADS` unset when running multiple CAMB workers:** Set `omp_threads: <cores / n_chains>` to prevent OpenMP thread thrashing.
5. **NEVER call Python/CAMB for out-of-prior points:** Put flat `prior: [min, max]` and `gaussian_prior: [mean, std]` in the CosmoRattle YAML (`include_cobaya_prior: false`) so rejected proposals cost ~1 ns instead of waking Python.
6. **NEVER pass non-re-entrant Fortran/C libraries with `thread_safe: true`:** Check for global mutable state (`static` variables, Fortran module vars / `COMMON` blocks); set `thread_safe: false` or use per-process workers.
7. **For emulators (`CosmoPower`, `baccoemu`, neural boost factors):** Export weights to a flat binary/header and evaluate the MLP matrix-vector multiplies in compiled C/C++ (`shared_library`) or native Rust—turning a ~20 ms CAMB step into a ~5 µs compiled step (**~4,000× speedup**).

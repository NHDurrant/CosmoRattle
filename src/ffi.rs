//! Foreign-function interface (FFI) for linking compiled C / C++ / Fortran
//! shared libraries and persistent Python Cobaya + CAMB workers into CosmoRattle.
//!
//! Gated behind `#[cfg(feature = "external_ffi")]` so the core `cosmo_rattle`
//! Rattle library remains 100% foreign-code-free with an unconditional verdict,
//! while CLI binaries and `cosmo_rattle_ext` enable `external_ffi` with
//! `cc_deps = ["//ffi:cosmorattle_bridge_c"]`.

use crate::likelihood::{FlatPrior, LogPosterior};

#[cfg(feature = "external_ffi")]
mod imp {
    use super::*;
    use std::ffi::{CStr, CString};
    use std::os::raw::{c_char, c_int, c_void};
    use std::sync::Mutex;

    unsafe extern "C" {
        fn cr_so_open(
            so_path: *const c_char,
            init_sym: *const c_char,
            eval_sym: *const c_char,
            free_sym: *const c_char,
            config_str: *const c_char,
            err_buf: *mut c_char,
            err_buf_len: usize,
        ) -> *mut c_void;
        fn cr_so_eval(h: *const c_void, theta: *const f64, dim: usize) -> f64;
        fn cr_so_close(h: *mut c_void);

        fn cr_worker_spawn(
            python_bin: *const c_char,
            worker_script: *const c_char,
            cobaya_yaml: *const c_char,
            param_names_csv: *const c_char,
            use_logpost: c_int,
            omp_threads: c_int,
            err_buf: *mut c_char,
            err_buf_len: usize,
        ) -> *mut c_void;
        fn cr_worker_eval(h: *mut c_void, theta: *const f64, dim: usize) -> f64;
        fn cr_worker_close(h: *mut c_void);
    }

    fn err_from_buf(buf: &[c_char]) -> String {
        unsafe { CStr::from_ptr(buf.as_ptr()) }
            .to_string_lossy()
            .into_owned()
    }

    /// Compiled C / C++ / Fortran shared-library likelihood (`dlopen` + direct function pointer).
    ///
    /// Native box priors are checked in CosmoRattle before crossing FFI (~1 ns rejection).
    /// When `thread_safe` is `false`, a mutex serialises foreign calls safely for legacy
    /// non-re-entrant Fortran/C libraries.
    pub struct SharedLibLikelihood {
        handle: *mut c_void,
        dim: usize,
        prior: FlatPrior,
        lock: Option<Mutex<()>>,
    }

    // SAFETY: Caller declares whether the underlying C/C++/Fortran symbol is re-entrant
    // (`thread_safe = true`); otherwise `lock` serialises all accesses.
    unsafe impl Send for SharedLibLikelihood {}
    unsafe impl Sync for SharedLibLikelihood {}

    impl SharedLibLikelihood {
        pub fn open(
            so_path: &str,
            init_sym: Option<&str>,
            eval_sym: &str,
            free_sym: Option<&str>,
            config_str: &str,
            prior: FlatPrior,
            thread_safe: bool,
        ) -> Result<Self, String> {
            let c_path = CString::new(so_path).map_err(|_| "so_path contains NUL byte")?;
            let c_init = CString::new(init_sym.unwrap_or("")).map_err(|_| "init_sym NUL")?;
            let c_eval = CString::new(eval_sym).map_err(|_| "eval_sym NUL")?;
            let c_free = CString::new(free_sym.unwrap_or("")).map_err(|_| "free_sym NUL")?;
            let c_cfg = CString::new(config_str).map_err(|_| "config_str NUL")?;
            let mut err_buf = [0 as c_char; 512];

            let handle = unsafe {
                cr_so_open(
                    c_path.as_ptr(),
                    c_init.as_ptr(),
                    c_eval.as_ptr(),
                    c_free.as_ptr(),
                    c_cfg.as_ptr(),
                    err_buf.as_mut_ptr(),
                    err_buf.len(),
                )
            };
            if handle.is_null() {
                return Err(format!(
                    "Failed to load shared library '{}': {}",
                    so_path,
                    err_from_buf(&err_buf)
                ));
            }
            let dim = prior.dim();
            Ok(Self {
                handle,
                dim,
                prior,
                lock: if thread_safe { None } else { Some(Mutex::new(())) },
            })
        }
    }

    impl Drop for SharedLibLikelihood {
        fn drop(&mut self) {
            if !self.handle.is_null() {
                unsafe { cr_so_close(self.handle) };
                self.handle = std::ptr::null_mut();
            }
        }
    }

    impl LogPosterior for SharedLibLikelihood {
        #[inline]
        fn dim(&self) -> usize {
            self.dim
        }

        #[inline]
        fn log_posterior(&self, theta: &[f64]) -> f64 {
            if !self.prior.log_prior(theta).is_finite() {
                return f64::NEG_INFINITY;
            }
            let val = if let Some(ref mtx) = self.lock {
                let _guard = mtx.lock().expect("SharedLibLikelihood mutex poisoned");
                unsafe { cr_so_eval(self.handle, theta.as_ptr(), self.dim) }
            } else {
                unsafe { cr_so_eval(self.handle, theta.as_ptr(), self.dim) }
            };
            if val.is_finite() { val } else { f64::NEG_INFINITY }
        }
    }

    /// Persistent binary-framed Cobaya + CAMB worker process.
    ///
    /// Spawn one instance per MCMC chain thread (`run_multi_chain_with_factory`) to
    /// completely bypass the Python GIL while keeping ~10 us IPC overhead and ~1 ns
    /// native box-prior pre-filtering.
    pub struct CobayaWorkerLikelihood {
        handle: *mut c_void,
        dim: usize,
        prior: FlatPrior,
    }

    // SAFETY: Each chain thread owns its own dedicated `CobayaWorkerLikelihood` process.
    unsafe impl Send for CobayaWorkerLikelihood {}

    impl CobayaWorkerLikelihood {
        pub fn spawn(
            python_bin: &str,
            worker_script: &str,
            cobaya_yaml: &str,
            param_names: &[String],
            use_logpost: bool,
            omp_threads: usize,
            prior: FlatPrior,
        ) -> Result<Self, String> {
            let c_py = CString::new(python_bin).map_err(|_| "python_bin NUL")?;
            let c_script = CString::new(worker_script).map_err(|_| "worker_script NUL")?;
            let c_yaml = CString::new(cobaya_yaml).map_err(|_| "cobaya_yaml NUL")?;
            let csv = param_names.join(",");
            let c_params = CString::new(csv).map_err(|_| "param_names NUL")?;
            let mut err_buf = [0 as c_char; 1024];

            let handle = unsafe {
                cr_worker_spawn(
                    c_py.as_ptr(),
                    c_script.as_ptr(),
                    c_yaml.as_ptr(),
                    c_params.as_ptr(),
                    if use_logpost { 1 } else { 0 },
                    omp_threads as c_int,
                    err_buf.as_mut_ptr(),
                    err_buf.len(),
                )
            };
            if handle.is_null() {
                return Err(format!(
                    "Failed to spawn Cobaya worker ('{}' with '{}'): {}",
                    python_bin,
                    cobaya_yaml,
                    err_from_buf(&err_buf)
                ));
            }
            let dim = prior.dim();
            Ok(Self {
                handle,
                dim,
                prior,
            })
        }
    }

    impl Drop for CobayaWorkerLikelihood {
        fn drop(&mut self) {
            if !self.handle.is_null() {
                unsafe { cr_worker_close(self.handle) };
                self.handle = std::ptr::null_mut();
            }
        }
    }

    impl LogPosterior for CobayaWorkerLikelihood {
        #[inline]
        fn dim(&self) -> usize {
            self.dim
        }

        #[inline]
        fn log_posterior(&self, theta: &[f64]) -> f64 {
            // Fast native rejection (~1 ns): never wake Python/CAMB for out-of-prior points.
            if !self.prior.log_prior(theta).is_finite() {
                return f64::NEG_INFINITY;
            }
            let val = unsafe { cr_worker_eval(self.handle, theta.as_ptr(), self.dim) };
            if val.is_finite() { val } else { f64::NEG_INFINITY }
        }
    }
}

#[cfg(feature = "external_ffi")]
pub use imp::{CobayaWorkerLikelihood, SharedLibLikelihood};

/// Fallback stubs when built without `feature = "external_ffi"` (pure verified Rattle core).
#[cfg(not(feature = "external_ffi"))]
mod stub {
    use super::*;

    pub struct SharedLibLikelihood;
    impl SharedLibLikelihood {
        pub fn open(
            _so_path: &str,
            _init_sym: Option<&str>,
            _eval_sym: &str,
            _free_sym: Option<&str>,
            _config_str: &str,
            _prior: FlatPrior,
            _thread_safe: bool,
        ) -> Result<Self, String> {
            Err("Built without 'external_ffi' feature; rebuild with ./scripts/build_native_cli.sh or :cosmo_rattle_ext".to_string())
        }
    }
    impl LogPosterior for SharedLibLikelihood {
        fn dim(&self) -> usize { 0 }
        fn log_posterior(&self, _theta: &[f64]) -> f64 { f64::NEG_INFINITY }
    }

    pub struct CobayaWorkerLikelihood;
    impl CobayaWorkerLikelihood {
        pub fn spawn(
            _python_bin: &str,
            _worker_script: &str,
            _cobaya_yaml: &str,
            _param_names: &[String],
            _use_logpost: bool,
            _omp_threads: usize,
            _prior: FlatPrior,
        ) -> Result<Self, String> {
            Err("Built without 'external_ffi' feature; rebuild with ./scripts/build_native_cli.sh or :cosmo_rattle_ext".to_string())
        }
    }
    impl LogPosterior for CobayaWorkerLikelihood {
        fn dim(&self) -> usize { 0 }
        fn log_posterior(&self, _theta: &[f64]) -> f64 { f64::NEG_INFINITY }
    }
}

#[cfg(not(feature = "external_ffi"))]
pub use stub::{CobayaWorkerLikelihood, SharedLibLikelihood};

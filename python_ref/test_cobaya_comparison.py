"""End-to-end validation & throughput benchmark: CosmoRattle vs Python Cobaya.

Compares compiled CosmoRattle GetDist chains (loaded via `getdist.loadMCSamples`)
against Python `cobaya.run` MCMC on three cosmology test cases:
  1. 2D correlated Gaussian posterior
  2. 4D CMB/BAO-like correlated Gaussian (H0, ombh2, omch2, ns)
  3. Non-Gaussian flat LCDM (H0, Omega_m) distance-modulus + H(z) likelihood

Usage (from the `CosmoRattle` root with Cobaya installed, e.g. Cosmo1 env):
  python python_ref/test_cobaya_comparison.py --export-dir /tmp/cosmorattle_chains
"""

from __future__ import annotations

import argparse
import logging
import math
import pathlib
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
from cobaya.log import logger_setup
from cobaya.run import run as cobaya_run
from getdist import loadMCSamples
from scipy.integrate import quad

logger_setup(debug=False)
logging.getLogger("cobaya").setLevel(logging.ERROR)

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from cosmo_rattle_ref import (
    SPEED_OF_LIGHT_KM_S,
    flat_lcdm_comoving_distance,
    flat_lcdm_distance_modulus,
    flat_lcdm_ez,
)


def _load_cr_stats(root: str, names: List[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    mcs = loadMCSamples(root, settings={"ignore_rows": 0.0})
    means = np.array([mcs.mean(p) for p in names])
    stds = np.array([mcs.std(p) for p in names])
    cov = mcs.cov(names)
    return means, stds, cov


def _cobaya_stats(sampler, names: List[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    raw = sampler.products()["sample"]
    n_accepted = int(len(raw))
    gd = sampler.products(skip_samples=0.2, to_getdist=True)["sample"]
    means = np.array([gd.mean(p) for p in names])
    stds = np.array([gd.std(p) for p in names])
    cov = gd.cov(names)
    return means, stds, cov, n_accepted


def compare_gauss2d(export_dir: str) -> None:
    print("\n=== Benchmark 1: 2D Correlated Gaussian ===")
    true_mean = np.array([1.5, -2.0])
    true_cov = np.array([[1.0, 0.8], [0.8, 2.0]])
    true_std = np.sqrt(np.diag(true_cov))
    inv_cov = np.linalg.inv(true_cov)

    def loglike(theta0, theta1):
        d = np.array([theta0 - true_mean[0], theta1 - true_mean[1]])
        return float(-0.5 * (d @ inv_cov @ d))

    info = {
        "likelihood": {"gauss2d": loglike},
        "params": {
            "theta0": {"prior": {"min": -20.0, "max": 20.0}, "ref": 1.5, "proposal": 0.5},
            "theta1": {"prior": {"min": -20.0, "max": 20.0}, "ref": -2.0, "proposal": 0.7},
        },
        "sampler": {
            "mcmc": {
                "max_samples": 40_000,
                "Rminus1_stop": 0.002,
                "Rminus1_cl_stop": 0.02,
                "burn_in": 0,
                "seed": 101,
            }
        },
        "debug": False,
    }
    t0 = time.perf_counter()
    _, sampler = cobaya_run(info, force=True, override={"output": None}, stop_at_error=True)
    cob_s = time.perf_counter() - t0

    names = ["theta0", "theta1"]
    cr_m, cr_s, cr_cov = _load_cr_stats(f"{export_dir}/gauss2d", names)
    cb_m, cb_s, cb_cov, cob_n = _cobaya_stats(sampler, names)

    for i, name in enumerate(names):
        print(
            f"  {name:7s} | Truth: {true_mean[i]:+.4f} +/- {true_std[i]:.4f} | "
            f"CosmoRattle: {cr_m[i]:+.4f} +/- {cr_s[i]:.4f} | "
            f"Cobaya: {cb_m[i]:+.4f} +/- {cb_s[i]:.4f}"
        )
        assert abs(cr_m[i] - true_mean[i]) < 0.06, f"CR mean mismatch on {name}"
        assert abs(cr_m[i] - cb_m[i]) < 0.10, f"CR vs Cobaya mean mismatch on {name}"
        assert abs(cr_s[i] - true_std[i]) < 0.06, f"CR std mismatch on {name}"
    assert abs(cr_cov[0, 1] - true_cov[0, 1]) < 0.08
    assert abs(cr_cov[0, 1] - cb_cov[0, 1]) < 0.12
    print(f"  Cobaya time: {cob_s*1e3:.1f} ms ({cob_n} accepted rows) | PASS")


def compare_cosmo4d(export_dir: str) -> None:
    print("\n=== Benchmark 2: 4D CMB/BAO-like Correlated Gaussian ===")
    true_mean = np.array([67.4, 0.02237, 0.1200, 0.9649])
    true_std = np.array([0.54, 0.00015, 0.0012, 0.0042])
    corr = np.array(
        [
            [1.00, 0.65, -0.88, 0.55],
            [0.65, 1.00, -0.50, 0.45],
            [-0.88, -0.50, 1.00, -0.60],
            [0.55, 0.45, -0.60, 1.00],
        ]
    )
    true_cov = corr * np.outer(true_std, true_std)
    inv_cov = np.linalg.inv(true_cov)

    def loglike(H0, ombh2, omch2, ns):
        d = np.array([H0, ombh2, omch2, ns]) - true_mean
        return float(-0.5 * (d @ inv_cov @ d))

    info = {
        "likelihood": {"cosmo4d": loglike},
        "params": {
            "H0": {"prior": {"min": 50.0, "max": 85.0}, "ref": 67.4, "proposal": 0.3},
            "ombh2": {"prior": {"min": 0.015, "max": 0.030}, "ref": 0.02237, "proposal": 0.0001},
            "omch2": {"prior": {"min": 0.08, "max": 0.16}, "ref": 0.1200, "proposal": 0.0008},
            "ns": {"prior": {"min": 0.90, "max": 1.05}, "ref": 0.9649, "proposal": 0.003},
        },
        "sampler": {
            "mcmc": {
                "max_samples": 60_000,
                "Rminus1_stop": 0.002,
                "Rminus1_cl_stop": 0.02,
                "burn_in": 0,
                "seed": 202,
            }
        },
        "debug": False,
    }
    t0 = time.perf_counter()
    _, sampler = cobaya_run(info, force=True, override={"output": None}, stop_at_error=True)
    cob_s = time.perf_counter() - t0

    names = ["H0", "ombh2", "omch2", "ns"]
    cr_m, cr_s, cr_cov = _load_cr_stats(f"{export_dir}/cosmo4d", names)
    cb_m, cb_s, cb_cov, cob_n = _cobaya_stats(sampler, names)

    cr_corr = cr_cov / np.outer(cr_s, cr_s)
    cb_corr = cb_cov / np.outer(cb_s, cb_s)

    for i, name in enumerate(names):
        print(
            f"  {name:7s} | Truth: {true_mean[i]:.5f} +/- {true_std[i]:.5f} | "
            f"CosmoRattle: {cr_m[i]:.5f} +/- {cr_s[i]:.5f} | "
            f"Cobaya: {cb_m[i]:.5f} +/- {cb_s[i]:.5f}"
        )
        assert abs(cr_m[i] - true_mean[i]) < 0.08 * true_std[i], f"CR mean drift on {name}"
        assert abs(cr_m[i] - cb_m[i]) < 0.15 * true_std[i], f"CR vs Cobaya mean mismatch on {name}"
        assert abs(cr_s[i] - true_std[i]) / true_std[i] < 0.06, f"CR std error on {name}"
    max_corr_err = float(np.max(np.abs(cr_corr - corr)))
    max_corr_diff = float(np.max(np.abs(cr_corr - cb_corr)))
    print(
        f"  max |corr_CR - corr_true| = {max_corr_err:.4f}, "
        f"max |corr_CR - corr_Cobaya| = {max_corr_diff:.4f}"
    )
    assert max_corr_err < 0.04
    assert max_corr_diff < 0.06
    print(f"  Cobaya time: {cob_s*1e3:.1f} ms ({cob_n} accepted rows) | PASS")


def compare_flat_lcdm(export_dir: str) -> None:
    print("\n=== Benchmark 3: Non-Gaussian Flat LCDM (H0, Omega_m) ===")
    h0_true, om_true = 67.4, 0.315
    z_mu = [0.05, 0.15, 0.30, 0.50, 0.70, 1.00, 1.30, 1.60]
    mu_obs = [flat_lcdm_distance_modulus(z, h0_true, om_true) for z in z_mu]
    mu_err = [0.08] * len(z_mu)
    z_hz = [0.10, 0.38, 0.51, 0.61, 1.48, 2.33]
    hz_obs = [h0_true * flat_lcdm_ez(z, om_true) for z in z_hz]
    hz_err = [2.5, 2.0, 2.2, 2.5, 4.5, 7.0]

    # Verify GL16 comoving distance against scipy.integrate.quad.
    for z in z_mu:
        gl = flat_lcdm_comoving_distance(z, h0_true, om_true)
        q, _ = quad(lambda zp: 1.0 / flat_lcdm_ez(zp, om_true), 0.0, z, epsabs=1e-14, epsrel=1e-14)
        ref = (SPEED_OF_LIGHT_KM_S / h0_true) * q
        assert abs(gl - ref) / ref < 1e-13, f"GL16 vs scipy.quad error at z={z}"
    print("  GL16 D_C(z) vs scipy.integrate.quad: max rel_err < 1e-13 | PASS")

    def loglike(H0, omegam):
        chi2 = 0.0
        for z, obs, err in zip(z_mu, mu_obs, mu_err):
            r = (flat_lcdm_distance_modulus(z, H0, omegam) - obs) / err
            chi2 += r * r
        for z, obs, err in zip(z_hz, hz_obs, hz_err):
            r = (H0 * flat_lcdm_ez(z, omegam) - obs) / err
            chi2 += r * r
        return float(-0.5 * chi2)

    info = {
        "likelihood": {"flat_lcdm": loglike},
        "params": {
            "H0": {"prior": {"min": 50.0, "max": 90.0}, "ref": 67.4, "proposal": 0.8},
            "omegam": {"prior": {"min": 0.10, "max": 0.60}, "ref": 0.315, "proposal": 0.015},
        },
        "sampler": {
            "mcmc": {
                "max_samples": 40_000,
                "Rminus1_stop": 0.002,
                "Rminus1_cl_stop": 0.02,
                "burn_in": 0,
                "seed": 303,
            }
        },
        "debug": False,
    }
    t0 = time.perf_counter()
    _, sampler = cobaya_run(info, force=True, override={"output": None}, stop_at_error=True)
    cob_s = time.perf_counter() - t0

    names = ["H0", "omegam"]
    cr_m, cr_s, cr_cov = _load_cr_stats(f"{export_dir}/lcdm", names)
    cb_m, cb_s, cb_cov, cob_n = _cobaya_stats(sampler, names)

    cr_rho = cr_cov[0, 1] / (cr_s[0] * cr_s[1])
    cb_rho = cb_cov[0, 1] / (cb_s[0] * cb_s[1])

    for i, name in enumerate(names):
        print(
            f"  {name:7s} | CosmoRattle: {cr_m[i]:.4f} +/- {cr_s[i]:.4f} | "
            f"Cobaya: {cb_m[i]:.4f} +/- {cb_s[i]:.4f}"
        )
        # Non-Gaussian banana posterior: CosmoRattle and Cobaya must match tightly.
        assert abs(cr_m[i] - cb_m[i]) < 0.08 * cb_s[i], f"Mean mismatch on {name}"
        assert abs(cr_s[i] - cb_s[i]) / cb_s[i] < 0.06, f"Std mismatch on {name}"
    print(f"  corr(H0, omegam) | CosmoRattle: {cr_rho:+.4f} | Cobaya: {cb_rho:+.4f}")
    assert abs(cr_rho - cb_rho) < 0.04
    print(f"  Cobaya time: {cob_s*1e3:.1f} ms ({cob_n} accepted rows) | PASS")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--export-dir", required=True, help="Directory with CosmoRattle GetDist chains")
    args = parser.parse_args()
    compare_gauss2d(args.export_dir)
    compare_cosmo4d(args.export_dir)
    compare_flat_lcdm(args.export_dir)
    print("\nALL COBAYA CROSS-VALIDATION BENCHMARKS PASSED.")


if __name__ == "__main__":
    main()

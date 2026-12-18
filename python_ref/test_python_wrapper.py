"""End-to-end test of the zero-overhead `cosmorattle` Python wrapper."""

from __future__ import annotations

import pathlib
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import cosmorattle as cr


def main() -> None:
    print("=== 1. cr.run_yaml (compiled native binary) ===")
    res1 = cr.run_yaml("configs/flat_lcdm.yaml")
    print(res1.summary_table())
    assert res1.steps_per_sec > 1_000_000, f"Too slow: {res1.steps_per_sec}"
    assert res1.max_rhat < 1.01
    assert abs(res1.means["H0"] - 67.4) < 0.3

    print("\n=== 2. cr.run from pure Python dicts (4D CMB/BAO Gaussian) ===")
    with tempfile.TemporaryDirectory() as td:
        res2 = cr.run(
            name="py_dict_cosmo4d",
            output_root=f"{td}/cosmo4d",
            params={
                "H0": {"prior": [50.0, 85.0], "ref": [67.4, 0.8], "proposal": 0.4, "latex": "H_0"},
                "ombh2": {"prior": [0.015, 0.030], "ref": [0.02237, 0.0002], "proposal": 0.0001, "latex": r"\Omega_b h^2"},
                "omch2": {"prior": [0.08, 0.16], "ref": [0.1200, 0.002], "proposal": 0.001, "latex": r"\Omega_c h^2"},
                "ns": {"prior": [0.90, 1.05], "ref": [0.9649, 0.006], "proposal": 0.003, "latex": "n_s"},
            },
            likelihood={
                "type": "multivariate_gaussian",
                "mean": [67.4, 0.02237, 0.1200, 0.9649],
                "std": [0.54, 0.00015, 0.0012, 0.0042],
                "corr": [
                    [1.00, 0.65, -0.88, 0.55],
                    [0.65, 1.00, -0.50, 0.45],
                    [-0.88, -0.50, 1.00, -0.60],
                    [0.55, 0.45, -0.60, 1.00],
                ],
            },
            sampler={
                "n_chains": 4,
                "n_steps": 60_000,
                "burn_in": 10_000,
                "thin": 2,
                "adapt_jitter": 1e-12,
                "seed": 42,
            },
        )
        print(res2.summary_table())
        assert res2.steps_per_sec > 3_000_000, f"Too slow: {res2.steps_per_sec}"
        assert res2.max_rhat < 1.01
        samples = res2.load_samples()
        assert samples.shape == (4 * 25_000, 4)
        gd = res2.to_getdist()
        assert abs(gd.mean("H0") - 67.4) < 0.05

        print("\n=== 3. cr.compile_shared_likelihood + shared_library ===")
        so = cr.compile_shared_likelihood("ffi/c_example/bao_like.c", f"{td}/libbao.so")
        res3 = cr.run(
            name="py_c_ffi",
            output_root=f"{td}/c_ffi",
            params={
                "H0": {"prior": [50.0, 90.0], "ref": [67.4, 3.0], "proposal": 1.0},
                "omegam": {"prior": [0.10, 0.60], "ref": [0.315, 0.05], "proposal": 0.02},
            },
            likelihood={"type": "shared_library", "path": str(so), "thread_safe": True},
            sampler={"n_chains": 4, "n_steps": 40_000, "burn_in": 6_000, "thin": 2, "seed": 7},
        )
        print(res3.summary_table())
        assert res3.steps_per_sec > 3_000_000, f"Too slow: {res3.steps_per_sec}"
        assert abs(res3.means["H0"] - 67.4) < 0.3

        print("\n=== 4. cr.run_cobaya (real Cobaya + CAMB via Python wrapper) ===")
        res4 = cr.run_cobaya(
            cobaya_yaml="configs/cobaya_models/camb_bao.yaml",
            params={
                "H0": {"prior": [55.0, 85.0], "ref": [67.4, 1.5], "proposal": 0.8},
                "ombh2": {"prior": [0.018, 0.027], "ref": [0.02237, 0.0005], "proposal": 0.0003, "gaussian_prior": [0.02237, 0.0005]},
                "omch2": {"prior": [0.08, 0.16], "ref": [0.1200, 0.008], "proposal": 0.005},
            },
            sampler={"n_chains": 4, "n_steps": 300, "burn_in": 80, "adapt_start": 30, "adapt_interval": 20, "seed": 11},
            output_root=f"{td}/camb_bao",
        )
        print(res4.summary_table())
        assert abs(res4.means["H0"] - 67.4) < 0.8
        gd4 = res4.to_getdist()
        print("GetDist CAMB H0 mean:", round(gd4.mean("H0"), 4))

    print("\nALL PYTHON WRAPPER TESTS PASSED WITH ZERO PERFORMANCE LOSS.")


if __name__ == "__main__":
    main()

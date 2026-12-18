"""Validation suite for `cosmo_rattle_ref.py` (mirrors Rattle `cosmo_rattle`)."""

from __future__ import annotations

import math
import unittest

import numpy as np

from cosmo_rattle_ref import (
    FlatLcdmToy,
    McmcConfig,
    MultivariateGaussian,
    OnlineCovariance,
    Rng,
    cholesky_lower,
    cholesky_with_jitter,
    effective_sample_size,
    flat_lcdm_distance_modulus,
    flat_lcdm_ez,
    gelman_rubin_rhat,
    log_det_from_cholesky,
    mh_accept,
    retained_samples,
    run_multi_chain,
    split_rhat,
)


class TestCosmoRattleReference(unittest.TestCase):
    def test_prng_determinism_and_ranges(self) -> None:
        r1 = Rng.seed_from_u64(123456)
        r2 = Rng.seed_from_u64(123456)
        seq1 = [r1.next_u64() for _ in range(10)]
        seq2 = [r2.next_u64() for _ in range(10)]
        self.assertEqual(seq1, seq2)

        # Print first 3 u64s from seed 42 (chain 0) for cross-check against Rust/Rattle.
        rc = Rng.for_chain(42, 0)
        self.assertNotEqual(rc.s, [0, 0, 0, 0])

        us = [r1.next_f64_unit() for _ in range(2000)]
        os = [r1.next_f64_open() for _ in range(2000)]
        self.assertTrue(all(0.0 <= u < 1.0 for u in us))
        self.assertTrue(all(0.0 < u < 1.0 for u in os))

        zs = np.array([r1.next_standard_normal() for _ in range(10_000)])
        self.assertAlmostEqual(float(np.mean(zs)), 0.0, delta=0.04)
        self.assertAlmostEqual(float(np.std(zs)), 1.0, delta=0.04)

    def test_retained_samples_and_accept_guards(self) -> None:
        self.assertEqual(retained_samples(100, 100, 1), 0)
        self.assertEqual(retained_samples(50, 100, 2), 0)
        self.assertEqual(retained_samples(101, 100, 1), 1)
        self.assertEqual(retained_samples(110, 100, 3), 4)  # steps 100, 103, 106, 109

        self.assertFalse(mh_accept(-1.0, math.nan, 0.5))
        self.assertFalse(mh_accept(-1.0, math.inf, 0.5))
        self.assertFalse(mh_accept(-1.0, -math.inf, 0.5))
        self.assertFalse(mh_accept(-1.0, -0.5, 0.0))
        self.assertTrue(mh_accept(-5.0, -2.0, 0.99))
        self.assertTrue(mh_accept(-math.inf, -2.0, 0.5))

    def test_cholesky_and_online_cov(self) -> None:
        A = np.array([[4.0, 1.2, -0.6], [1.2, 2.5, 0.8], [-0.6, 0.8, 3.0]])
        L = cholesky_lower(A)
        self.assertIsNotNone(L)
        assert L is not None
        self.assertLess(np.max(np.abs(L @ L.T - A)), 1e-12)
        sign, logdet_np = np.linalg.slogdet(A)
        self.assertEqual(sign, 1.0)
        self.assertAlmostEqual(log_det_from_cholesky(L), float(logdet_np), places=12)

        bad = np.array([[1.0, 2.0], [2.0, 1.0]])
        self.assertIsNone(cholesky_lower(bad))
        semi = np.array([[1.0, 1.0], [1.0, 1.0]])
        self.assertIsNone(cholesky_lower(semi))
        self.assertIsNotNone(cholesky_with_jitter(semi, 1e-8, 12))

        rng = np.random.default_rng(7)
        data = rng.multivariate_normal([1.0, -2.0, 0.5], A, size=500)
        oc = OnlineCovariance(3)
        for row in data:
            oc.update(row)
        cov = oc.covariance()
        assert cov is not None
        self.assertLess(np.max(np.abs(cov - np.cov(data, rowvar=False, ddof=1))), 1e-12)

    def test_diagnostics_on_iid_and_divergent_chains(self) -> None:
        rng = np.random.default_rng(11)
        iid = [rng.normal(0.0, 1.0, size=2000) for _ in range(4)]
        self.assertLess(split_rhat(iid), 1.01)
        ess = effective_sample_size(iid)
        self.assertGreater(ess, 6000.0)

        divergent = [
            rng.normal(-5.0, 1.0, size=500),
            rng.normal(5.0, 1.0, size=500),
        ]
        self.assertGreater(gelman_rubin_rhat(divergent), 3.0)

    def test_2d_correlated_gaussian_mcmc(self) -> None:
        mean = [1.5, -2.0]
        cov = [[1.0, 0.8], [0.8, 2.0]]
        target = MultivariateGaussian(mean, cov)
        cfg = McmcConfig(
            n_steps=20_000,
            burn_in=4_000,
            thin=2,
            adapt_start=300,
            adapt_interval=100,
            seed=42,
        )
        initials = [[0.0, 0.0], [3.0, -4.0], [-1.0, 1.0], [4.0, 1.0]]
        chains, summaries = run_multi_chain(target.log_posterior, initials, [0.5, 0.5], cfg)
        mean_acc = float(np.mean([c.acceptance_rate for c in chains]))
        print(f"\n[Gaussian 2D] mean_acc={mean_acc:.3f}, summaries={summaries}")
        self.assertGreater(mean_acc, 0.18)
        self.assertLess(mean_acc, 0.50)
        for i, s in enumerate(summaries):
            self.assertLess(s["rhat"], 1.02)
            self.assertGreater(s["ess"], 500.0)
            self.assertAlmostEqual(s["mean"], mean[i], delta=0.10)
            self.assertAlmostEqual(s["std"], math.sqrt(cov[i][i]), delta=0.10)

        pooled = np.vstack([c.samples for c in chains])
        emp_cov = np.cov(pooled, rowvar=False, ddof=1)
        self.assertLess(np.max(np.abs(emp_cov - np.array(cov))), 0.15)

    def test_flat_lcdm_toy_mcmc(self) -> None:
        h0_true, om_true = 67.4, 0.315
        z_mu = [0.05, 0.15, 0.30, 0.50, 0.70, 1.00, 1.30, 1.60]
        mu_obs = [flat_lcdm_distance_modulus(z, h0_true, om_true, 64) for z in z_mu]
        mu_err = [0.08] * len(z_mu)
        z_hz = [0.10, 0.38, 0.51, 0.61, 1.48, 2.33]
        hz_obs = [h0_true * flat_lcdm_ez(z, om_true) for z in z_hz]
        hz_err = [2.5, 2.0, 2.2, 2.5, 4.5, 7.0]

        target = FlatLcdmToy(z_mu, mu_obs, mu_err, z_hz, hz_obs, hz_err)
        cfg = McmcConfig(
            n_steps=16_000,
            burn_in=3_000,
            thin=2,
            adapt_start=300,
            adapt_interval=100,
            seed=99_001,
        )
        initials = [[62.0, 0.22], [73.0, 0.40], [65.0, 0.36], [70.0, 0.26]]
        chains, summaries = run_multi_chain(target.log_posterior, initials, [1.0, 0.02], cfg)
        mean_acc = float(np.mean([c.acceptance_rate for c in chains]))
        print(f"[Flat LCDM]  mean_acc={mean_acc:.3f}, summaries={summaries}")
        for s in summaries:
            self.assertLess(s["rhat"], 1.02)
            self.assertGreater(s["ess"], 500.0)
        # Posterior mean should sit tightly on the noiseless injected truth.
        self.assertAlmostEqual(summaries[0]["mean"], h0_true, delta=0.5)
        self.assertAlmostEqual(summaries[1]["mean"], om_true, delta=0.015)


if __name__ == "__main__":
    unittest.main(verbosity=2)

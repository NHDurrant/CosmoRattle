"""Validation suite for `cosmo_rattle_ref.py` (mirrors Rattle `cosmo_rattle`)."""

from __future__ import annotations

import math
import unittest

import numpy as np

from cosmo_rattle_ref import (
    FlatLcdmToy,
    McmcConfig,
    MultivariateGaussian,
    NormalSampler,
    OnlineCovariance,
    Rng,
    SPEED_OF_LIGHT_KM_S,
    cholesky_lower,
    cholesky_with_jitter,
    effective_sample_size,
    flat_lcdm_comoving_distance,
    flat_lcdm_distance_modulus,
    flat_lcdm_ez,
    gelman_rubin_r_minus_1,
    gelman_rubin_rhat,
    log_det_from_cholesky,
    mh_accept,
    retained_samples,
    run_multi_chain,
    should_adapt_step,
    should_record_step,
    split_rhat,
)


class TestCosmoRattleReference(unittest.TestCase):
    def test_prng_determinism_and_normal_sampler(self) -> None:
        r1 = Rng.seed_from_u64(123456)
        r2 = Rng.seed_from_u64(123456)
        self.assertEqual([r1.next_u64() for _ in range(10)], [r2.next_u64() for _ in range(10)])

        rc = Rng.for_chain(42, 0)
        self.assertEqual(
            [rc.next_u64() for _ in range(4)],
            [
                1546998764402558742,
                6990951692964543102,
                12544586762248559009,
                17057574109182124193,
            ],
        )

        # Verify paired fill_standard_normals matches sequential next_standard_normal bit-for-bit.
        s1 = NormalSampler.for_chain(77, 1)
        s2 = NormalSampler.for_chain(77, 1)
        seq = np.array([s1.next_standard_normal() for _ in range(7)])
        batched = np.zeros(7)
        s2.fill_standard_normals(batched)
        np.testing.assert_array_equal(seq, batched)

        us = [s1.next_f64_unit() for _ in range(2000)]
        os = [s1.next_f64_open() for _ in range(2000)]
        self.assertTrue(all(0.0 <= u < 1.0 for u in us))
        self.assertTrue(all(0.0 < u < 1.0 for u in os))

        zs = np.array([s1.next_standard_normal() for _ in range(10_000)])
        self.assertAlmostEqual(float(np.mean(zs)), 0.0, delta=0.04)
        self.assertAlmostEqual(float(np.std(zs)), 1.0, delta=0.04)

    def test_schedule_invariants_and_accept_guards(self) -> None:
        self.assertEqual(retained_samples(100, 100, 1), 0)
        self.assertEqual(retained_samples(50, 100, 2), 0)
        self.assertEqual(retained_samples(101, 100, 1), 1)
        self.assertEqual(retained_samples(110, 100, 3), 4)

        # Verify should_record_step count matches retained_samples exactly.
        for n_steps, burn_in, thin in [(100, 100, 1), (110, 100, 3), (250, 50, 4)]:
            count = sum(should_record_step(s, burn_in, thin) for s in range(n_steps))
            self.assertEqual(count, retained_samples(n_steps, burn_in, thin))

        # Adaptation must never trigger at or after burn_in, or when adapt_interval == 0.
        for step in range(100, 200):
            self.assertFalse(should_adapt_step(step, 100, 20, 10))
        for step in range(0, 100):
            self.assertFalse(should_adapt_step(step, 100, 20, 0))
        self.assertTrue(should_adapt_step(30, 100, 20, 10))

        self.assertFalse(mh_accept(-1.0, math.nan, 0.5))
        self.assertFalse(mh_accept(-1.0, math.inf, 0.5))
        self.assertFalse(mh_accept(-1.0, -math.inf, 0.5))
        self.assertFalse(mh_accept(-1.0, -0.5, 0.0))
        self.assertTrue(mh_accept(-5.0, -2.0, 0.99))
        self.assertTrue(mh_accept(-math.inf, -2.0, 0.5))

    def test_gl16_comoving_distance_accuracy(self) -> None:
        # Compare 16-pt Gauss–Legendre against 20,000-step composite Simpson reference.
        h0, om = 67.4, 0.315
        for z in [0.05, 0.5, 1.2, 2.33]:
            gl = flat_lcdm_comoving_distance(z, h0, om)
            n = 20_000
            h = z / n
            s = 1.0 / flat_lcdm_ez(0.0, om) + 1.0 / flat_lcdm_ez(z, om)
            for i in range(1, n):
                s += (4.0 if i % 2 else 2.0) / flat_lcdm_ez(i * h, om)
            ref = (SPEED_OF_LIGHT_KM_S / h0) * (h / 3.0) * s
            self.assertLess(abs(gl - ref) / ref, 1e-13)

    def test_cholesky_and_online_cov(self) -> None:
        A = np.array([[4.0, 1.2, -0.6], [1.2, 2.5, 0.8], [-0.6, 0.8, 3.0]])
        L = cholesky_lower(A)
        self.assertIsNotNone(L)
        assert L is not None
        self.assertLess(np.max(np.abs(L @ L.T - A)), 1e-12)
        sign, logdet_np = np.linalg.slogdet(A)
        self.assertEqual(sign, 1.0)
        self.assertAlmostEqual(log_det_from_cholesky(L), float(logdet_np), places=12)

        self.assertIsNone(cholesky_lower(np.array([[1.0, 2.0], [2.0, 1.0]])))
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
        self.assertLess(gelman_rubin_r_minus_1(iid), 0.01)
        self.assertGreater(effective_sample_size(iid), 6000.0)

        divergent = [rng.normal(-5.0, 1.0, size=500), rng.normal(5.0, 1.0, size=500)]
        self.assertGreater(gelman_rubin_rhat(divergent), 3.0)
        self.assertGreater(gelman_rubin_r_minus_1(divergent), 10.0)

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
            self.assertLess(s["r_minus_1"], 0.02)
            self.assertGreater(s["ess"], 500.0)
            self.assertAlmostEqual(s["mean"], mean[i], delta=0.10)
            self.assertAlmostEqual(s["std"], math.sqrt(cov[i][i]), delta=0.10)

        pooled = np.vstack([c.samples for c in chains])
        emp_cov = np.cov(pooled, rowvar=False, ddof=1)
        self.assertLess(np.max(np.abs(emp_cov - np.array(cov))), 0.15)

    def test_flat_lcdm_toy_mcmc(self) -> None:
        h0_true, om_true = 67.4, 0.315
        z_mu = [0.05, 0.15, 0.30, 0.50, 0.70, 1.00, 1.30, 1.60]
        mu_obs = [flat_lcdm_distance_modulus(z, h0_true, om_true) for z in z_mu]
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
            self.assertLess(s["r_minus_1"], 0.02)
            self.assertGreater(s["ess"], 500.0)
        self.assertAlmostEqual(summaries[0]["mean"], h0_true, delta=0.5)
        self.assertAlmostEqual(summaries[1]["mean"], om_true, delta=0.015)


if __name__ == "__main__":
    unittest.main(verbosity=2)

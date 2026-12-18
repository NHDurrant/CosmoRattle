"""Example Cobaya external likelihood using real CAMB theory (`H(z)` & `D_A(z)`).

Used by `configs/cobaya_models/camb_bao.yaml` to demonstrate driving genuine
Cobaya likelihoods + CAMB Boltzmann/background theory from CosmoRattle's
compiled binary via persistent per-chain binary IPC workers.
"""

from __future__ import annotations

import numpy as np
from cobaya.likelihood import Likelihood


class CambBaoBackground(Likelihood):
    """Diagonal BAO-like `H(z)` + `D_M(z) = (1+z) D_A(z)` likelihood powered by CAMB."""

    # Redshifts and synthetic observations generated from CAMB 1.6.2 at
    # H0 = 67.4, ombh2 = 0.02237, omch2 = 0.1200 (default Planck flat LCDM).
    z_grid = np.array([0.38, 0.51, 0.70, 1.48], dtype=np.float64)
    hz_obs = np.array([82.898099, 89.655237, 100.705466, 157.923994], dtype=np.float64)
    hz_err = np.array([2.0, 2.2, 2.8, 4.5], dtype=np.float64)
    dm_obs = np.array([1532.711835, 1984.964444, 2584.787547, 4444.392331], dtype=np.float64)
    dm_err = np.array([22.0, 27.0, 35.0, 75.0], dtype=np.float64)

    def get_requirements(self):
        return {
            "Hubble": {"z": self.z_grid},
            "angular_diameter_distance": {"z": self.z_grid},
        }

    def logp(self, **params_values):
        hz = self.provider.get_Hubble(self.z_grid)
        da = self.provider.get_angular_diameter_distance(self.z_grid)
        dm = (1.0 + self.z_grid) * da
        r_hz = (hz - self.hz_obs) / self.hz_err
        r_dm = (dm - self.dm_obs) / self.dm_err
        return float(-0.5 * (np.dot(r_hz, r_hz) + np.dot(r_dm, r_dm)))

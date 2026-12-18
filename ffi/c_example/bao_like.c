/* Copyright 2026 CosmoRattle contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Example native C99 cosmology likelihood plugin for CosmoRattle (`type: shared_library`).
 * Demonstrates zero-overhead, thread-safe FFI (~3 ns call overhead, millions of steps/sec).
 *
 * Compile with:
 *   gcc -O3 -shared -fPIC ffi/c_example/bao_like.c -lm -o build/libbao_like.so
 *
 * Parameters: theta = [H0, Omega_m]
 */

#include <math.h>
#include <stddef.h>

static const double C_KM_S = 299792.458;

/* 16-point Gauss-Legendre nodes & weights on [0, 1]. */
static const double GL_U[16] = {
    5.29953250417503074e-03, 2.77124884633836999e-02, 6.71843988060841224e-02, 1.22297795822498501e-01,
    1.91061877798678115e-01, 2.70991611171386315e-01, 3.59198224610370542e-01, 4.52493745081181287e-01,
    5.47506254918818769e-01, 6.40801775389629458e-01, 7.29008388828613629e-01, 8.08938122201321885e-01,
    8.77702204177501555e-01, 9.32815601193915933e-01, 9.72287511536616300e-01, 9.94700467495824969e-01
};
static const double GL_W[16] = {
    1.35762297058770291e-02, 3.11267619693238878e-02, 4.75792558412464484e-02, 6.23144856277669731e-02,
    7.47979944082884096e-02, 8.45782596975012818e-02, 9.13017075224618058e-02, 9.47253052275342372e-02,
    9.47253052275342372e-02, 9.13017075224618058e-02, 8.45782596975012818e-02, 7.47979944082884096e-02,
    6.23144856277669731e-02, 4.75792558412464484e-02, 3.11267619693238878e-02, 1.35762297058770291e-02
};

/* Synthetic BAO-like D_M(z) [Mpc] and H(z) [km/s/Mpc] generated at H0=67.4, Omega_m=0.315. */
static const double Z_DM[4]   = {0.38, 0.51, 0.70, 1.48};
static const double DM_OBS[4] = {1532.687025, 1984.926298, 2584.731800, 4444.329014};
static const double DM_INV[4] = {1.0 / 22.0, 1.0 / 27.0, 1.0 / 35.0, 1.0 / 75.0};

static const double Z_HZ[4]   = {0.38, 0.51, 0.70, 1.48};
static const double HZ_OBS[4] = {82.900430, 89.657951, 100.708209, 157.918825};
static const double HZ_INV[4] = {1.0 / 2.0, 1.0 / 2.2, 1.0 / 2.8, 1.0 / 4.5};

static inline double comoving_dist(double z, double h0, double om) {
    double ol = 1.0 - om;
    double acc = 0.0;
    for (int i = 0; i < 16; ++i) {
        double zp1 = 1.0 + z * GL_U[i];
        double e2 = om * zp1 * zp1 * zp1 + ol;
        if (e2 <= 0.0) return NAN;
        acc += GL_W[i] / sqrt(e2);
    }
    return (C_KM_S / h0) * z * acc;
}

/* Re-entrant, thread-safe log-likelihood called directly from CosmoRattle's hot loop. */
double cosmorattle_logpost(const double* theta, size_t dim, void* ctx) {
    (void)ctx;
    if (dim != 2) return -INFINITY;
    double h0 = theta[0];
    double om = theta[1];
    if (h0 <= 0.0 || om < 0.0) return -INFINITY;

    double chi2 = 0.0;
    for (int i = 0; i < 4; ++i) {
        double dm = comoving_dist(Z_DM[i], h0, om);
        double r = (dm - DM_OBS[i]) * DM_INV[i];
        chi2 += r * r;
    }
    for (int i = 0; i < 4; ++i) {
        double zp1 = 1.0 + Z_HZ[i];
        double e2 = om * zp1 * zp1 * zp1 + (1.0 - om);
        if (e2 <= 0.0) return -INFINITY;
        double hz = h0 * sqrt(e2);
        double r = (hz - HZ_OBS[i]) * HZ_INV[i];
        chi2 += r * r;
    }
    return isfinite(chi2) ? (-0.5 * chi2) : -INFINITY;
}

//! Floating-point sampling distributions and NaN-safe Metropolis–Hastings acceptance.
//!
//! Separated from plain-Rattle `prng.rt` / `accept.rt` so integer scheduling and
//! PRNG proofs stay decidable while floating-point hot loops get full O3 speed
//! (exact `INV_2_53` multiplication and cached `sin_cos` Box–Muller pairs).

use crate::prng::Rng;

/// Exact IEEE-754 binary64 value of `2^-53`.
pub const INV_2_53: f64 = 1.110_223_024_625_156_5e-16;

/// `2 * pi` in IEEE-754 binary64.
pub const TWO_PI: f64 = 6.283_185_307_179_586_476_925_f64;

/// Uniform `f64` in `[0, 1)` constructed from the top 53 random bits.
#[inline]
pub fn next_f64_unit(rng: &mut Rng) -> f64 {
    (rng.next_u53() as f64) * INV_2_53
}

/// Uniform `f64` in the strictly open interval `(0, 1)`.
///
/// Smallest possible output is `2^-54 > 0`, so `ln()` is always finite.
#[inline]
pub fn next_f64_open(rng: &mut Rng) -> f64 {
    ((rng.next_u53() as f64) + 0.5) * INV_2_53
}

/// Stateful standard normal sampler wrapping `Rng` with Box–Muller spare caching.
///
/// Each Box–Muller call computes `(sin(theta), cos(theta))` in a single `sin_cos()`
/// pass and caches the `sin` variate for the next draw, halving transcendental calls
/// across every proposal step.
#[derive(Clone, Copy)]
pub struct NormalSampler {
    rng: Rng,
    has_spare: bool,
    spare: f64,
}

impl NormalSampler {
    #[inline]
    pub fn new(rng: Rng) -> Self {
        Self {
            rng,
            has_spare: false,
            spare: 0.0,
        }
    }

    #[inline]
    pub fn for_chain(master_seed: u64, chain_id: u64) -> Self {
        Self::new(Rng::for_chain(master_seed, chain_id))
    }

    #[inline]
    pub fn rng_mut(&mut self) -> &mut Rng {
        &mut self.rng
    }

    #[inline]
    pub fn next_f64_unit(&mut self) -> f64 {
        next_f64_unit(&mut self.rng)
    }

    #[inline]
    pub fn next_f64_open(&mut self) -> f64 {
        next_f64_open(&mut self.rng)
    }

    /// Draws one standard normal variate `z ~ N(0, 1)`.
    #[inline]
    pub fn next_standard_normal(&mut self) -> f64 {
        if self.has_spare {
            self.has_spare = false;
            return self.spare;
        }
        let u1 = next_f64_open(&mut self.rng);
        let u2 = next_f64_unit(&mut self.rng);
        let r = (-2.0 * u1.ln()).sqrt();
        let (s, c) = (TWO_PI * u2).sin_cos();
        self.spare = r * s;
        self.has_spare = true;
        r * c
    }

    /// Fills `out` with independent `N(0, 1)` variates using paired Box–Muller draws.
    #[inline]
    pub fn fill_standard_normals(&mut self, out: &mut [f64]) {
        let mut i = 0;
        let n = out.len();
        if self.has_spare && i < n {
            out[i] = self.spare;
            self.has_spare = false;
            i += 1;
        }
        while i + 1 < n {
            let u1 = next_f64_open(&mut self.rng);
            let u2 = next_f64_unit(&mut self.rng);
            let r = (-2.0 * u1.ln()).sqrt();
            let (s, c) = (TWO_PI * u2).sin_cos();
            out[i] = r * c;
            out[i + 1] = r * s;
            i += 2;
        }
        if i < n {
            out[i] = self.next_standard_normal();
        }
    }
}

/// Checks whether a parameter value is finite and lies within closed box bounds `[lo, hi]`.
#[inline]
pub fn within_bounds(value: f64, lo: f64, hi: f64) -> bool {
    value.is_finite() && value >= lo && value <= hi
}

/// NaN-safe Metropolis–Hastings acceptance rule in log-space.
///
/// Strictly rejects any non-finite proposal (`NaN`, `+inf`, `-inf`) or invalid `u_open`.
#[inline]
pub fn mh_accept(log_p_curr: f64, log_p_prop: f64, u_open: f64) -> bool {
    if !log_p_prop.is_finite() || !u_open.is_finite() || u_open <= 0.0 {
        return false;
    }
    if !log_p_curr.is_finite() {
        return true;
    }
    let log_alpha = log_p_prop - log_p_curr;
    if log_alpha >= 0.0 {
        true
    } else {
        u_open.ln() < log_alpha
    }
}

"""Exact Python/NumPy reference mirror of the Rattle `cosmo_rattle` library.

Every bit-level PRNG operation, Cholesky factorisation, adaptive covariance
update, Metropolis-Hastings acceptance guard, split R-hat, and Geyer ESS
mirrors the Rattle sources in `../src/`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

MASK64 = (1 << 64) - 1
TWO_POW_53_INV = 1.0 / 9_007_199_254_740_992.0  # 2^-53
SPEED_OF_LIGHT_KM_S = 299_792.458
TWO_PI = 6.283_185_307_179_586_476_925


def _rotl64(x: int, k: int) -> int:
    x &= MASK64
    return ((x << k) | (x >> (64 - k))) & MASK64


class SplitMix64:
    def __init__(self, seed: int) -> None:
        self.state = seed & MASK64

    def next_u64(self) -> int:
        self.state = (self.state + 0x9E37_79B9_7F4A_7C15) & MASK64
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58_476D_1CE4_E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D0_49BB_1331_11EB) & MASK64
        return (z ^ (z >> 31)) & MASK64


class Rng:
    """Bit-exact mirror of `src/prng.rt::Rng` (Xoshiro256**)."""

    def __init__(self, state: Sequence[int]) -> None:
        self.s = [int(v) & MASK64 for v in state]
        assert len(self.s) == 4

    @classmethod
    def seed_from_u64(cls, seed: int) -> "Rng":
        sm = SplitMix64(seed)
        s0 = sm.next_u64()
        s1 = sm.next_u64()
        s2 = sm.next_u64()
        s3 = sm.next_u64()
        if (s0 | s1 | s2 | s3) == 0:
            return cls(
                [
                    0x9E37_79B9_7F4A_7C15,
                    0xBF58_476D_1CE4_E5B9,
                    0x94D0_49BB_1331_11EB,
                    0xD1B5_4A32_D192_ED03,
                ]
            )
        return cls([s0, s1, s2, s3])

    @classmethod
    def for_chain(cls, master_seed: int, chain_id: int) -> "Rng":
        mixed = (master_seed ^ ((chain_id * 0x9E37_79B9_7F4A_7C15) & MASK64)) & MASK64
        return cls.seed_from_u64(mixed)

    def next_u64(self) -> int:
        s = self.s
        result = (_rotl64((s[1] * 5) & MASK64, 7) * 9) & MASK64
        t = (s[1] << 17) & MASK64
        s[2] ^= s[0]
        s[3] ^= s[1]
        s[1] ^= s[2]
        s[0] ^= s[3]
        s[2] ^= t
        s[3] = _rotl64(s[3], 45)
        return result

    def next_u53(self) -> int:
        return self.next_u64() >> 11

    def next_f64_unit(self) -> float:
        return float(self.next_u53()) * TWO_POW_53_INV

    def next_f64_open(self) -> float:
        return (float(self.next_u53()) + 0.5) * TWO_POW_53_INV

    def next_standard_normal(self) -> float:
        u1 = self.next_f64_open()
        u2 = self.next_f64_unit()
        r = math.sqrt(-2.0 * math.log(u1))
        return r * math.cos(TWO_PI * u2)


def retained_samples(n_steps: int, burn_in: int, thin: int) -> int:
    assert thin > 0
    if n_steps <= burn_in:
        return 0
    return (n_steps - burn_in - 1) // thin + 1


def mh_accept(log_p_curr: float, log_p_prop: float, u_open: float) -> bool:
    if (not math.isfinite(log_p_prop)) or (not math.isfinite(u_open)) or u_open <= 0.0:
        return False
    if not math.isfinite(log_p_curr):
        return True
    log_alpha = log_p_prop - log_p_curr
    if log_alpha >= 0.0:
        return True
    return math.log(u_open) < log_alpha


def cholesky_lower(a: np.ndarray) -> Optional[np.ndarray]:
    d = a.shape[0]
    L = np.zeros((d, d), dtype=np.float64)
    for i in range(d):
        for j in range(i + 1):
            s = float(a[i, j])
            for k in range(j):
                s -= L[i, k] * L[j, k]
            if i == j:
                if (not math.isfinite(s)) or s <= 0.0:
                    return None
                L[i, i] = math.sqrt(s)
            else:
                diag = L[j, j]
                if (not math.isfinite(diag)) or diag <= 0.0:
                    return None
                L[i, j] = s / diag
    return L


def cholesky_with_jitter(
    a: np.ndarray, initial_jitter: float = 1e-8, max_attempts: int = 12
) -> Optional[np.ndarray]:
    L = cholesky_lower(a)
    if L is not None:
        return L
    reg = a.copy()
    jitter = initial_jitter if initial_jitter > 0.0 else 1e-12
    d = a.shape[0]
    for _ in range(max_attempts):
        for i in range(d):
            reg[i, i] = a[i, i] + jitter
        L = cholesky_lower(reg)
        if L is not None:
            return L
        jitter *= 10.0
    return None


def log_det_from_cholesky(L: np.ndarray) -> float:
    return 2.0 * float(np.sum(np.log(np.diag(L))))


def solve_lower(L: np.ndarray, b: np.ndarray) -> np.ndarray:
    d = L.shape[0]
    y = np.zeros(d, dtype=np.float64)
    for i in range(d):
        s = float(b[i])
        for k in range(i):
            s -= L[i, k] * y[k]
        y[i] = s / L[i, i]
    return y


class OnlineCovariance:
    def __init__(self, dim: int) -> None:
        self.dim = dim
        self.count = 0
        self.mean = np.zeros(dim, dtype=np.float64)
        self.m2 = np.zeros((dim, dim), dtype=np.float64)

    def update(self, x: np.ndarray) -> None:
        self.count += 1
        delta = x - self.mean
        self.mean = self.mean + delta / self.count
        delta2 = x - self.mean
        self.m2 += np.outer(delta, delta2)

    def covariance(self) -> Optional[np.ndarray]:
        if self.count < 2:
            return None
        return self.m2 / (self.count - 1)


def gelman_rubin_rhat(chains: Sequence[np.ndarray]) -> float:
    m = len(chains)
    n = len(chains[0])
    means = np.array([np.mean(c) for c in chains])
    vars_ = np.array([np.var(c, ddof=1) for c in chains])
    grand_mean = np.mean(means)
    w = float(np.mean(vars_))
    b = float(n * np.sum((means - grand_mean) ** 2) / (m - 1))
    if w <= 0.0:
        return 1.0 if b <= 0.0 else math.inf
    var_hat = ((n - 1.0) / n) * w + b / n
    return math.sqrt(var_hat / w)


def split_rhat(chains: Sequence[np.ndarray]) -> float:
    n = len(chains[0])
    half = n // 2
    split = []
    for c in chains:
        split.append(c[:half])
        split.append(c[n - half :])
    return gelman_rubin_rhat(split)


def autocorrelation_lag(values: np.ndarray, mean: float, var: float, lag: int) -> float:
    n = len(values)
    if lag == 0:
        return 1.0
    if lag >= n or var <= 0.0:
        return 0.0
    ac = float(np.dot(values[: n - lag] - mean, values[lag:] - mean)) / n
    return ac / var


def effective_sample_size(chains: Sequence[np.ndarray]) -> float:
    m = len(chains)
    n = len(chains[0])
    means = [float(np.mean(c)) for c in chains]
    vars_ = [float(np.var(c, ddof=1)) for c in chains]
    grand_mean = sum(means) / m
    w = sum(vars_) / m
    b = n * sum((mu - grand_mean) ** 2 for mu in means) / (m - 1) if m >= 2 else 0.0
    if w <= 0.0:
        return float(m * n)
    var_hat = ((n - 1.0) / n) * w + b / n if m >= 2 else w

    def rho_at(lag: int) -> float:
        c_mean = (
            sum(autocorrelation_lag(chains[i], means[i], vars_[i], lag) * vars_[i] for i in range(m))
            / m
        )
        return 1.0 - (w - c_mean) / var_hat

    rho_sum = -1.0
    k = 0
    while 2 * k + 1 <= n - 1:
        pair = rho_at(2 * k) + rho_at(2 * k + 1)
        if pair <= 0.0:
            break
        rho_sum += 2.0 * pair
        k += 1

    total = float(m * n)
    if rho_sum <= 0.0:
        return total
    return max(1.0, min(total, total / rho_sum))


class MultivariateGaussian:
    def __init__(self, mean: Sequence[float], cov: Sequence[Sequence[float]]) -> None:
        self.mean = np.asarray(mean, dtype=np.float64)
        self.cov = np.asarray(cov, dtype=np.float64)
        self.chol = cholesky_lower(self.cov)
        assert self.chol is not None, "cov must be SPD"
        d = len(self.mean)
        self.log_norm = -0.5 * (d * math.log(TWO_PI) + log_det_from_cholesky(self.chol))

    def log_posterior(self, theta: np.ndarray) -> float:
        y = solve_lower(self.chol, theta - self.mean)
        return self.log_norm - 0.5 * float(np.dot(y, y))


def flat_lcdm_ez(z: float, omega_m: float) -> float:
    return math.sqrt(omega_m * (1.0 + z) ** 3 + (1.0 - omega_m))


def flat_lcdm_comoving_distance(z: float, h0: float, omega_m: float, n_sub: int = 64) -> float:
    if z <= 0.0:
        return 0.0
    n = 2 if n_sub < 2 else (n_sub + 1 if n_sub % 2 == 1 else n_sub)
    h = z / n
    s = 1.0 / flat_lcdm_ez(0.0, omega_m) + 1.0 / flat_lcdm_ez(z, omega_m)
    for i in range(1, n):
        coeff = 4.0 if i % 2 == 1 else 2.0
        s += coeff / flat_lcdm_ez(i * h, omega_m)
    return (SPEED_OF_LIGHT_KM_S / h0) * (h / 3.0) * s


def flat_lcdm_distance_modulus(z: float, h0: float, omega_m: float, n_sub: int = 64) -> float:
    d_l = (1.0 + z) * flat_lcdm_comoving_distance(z, h0, omega_m, n_sub)
    return 5.0 * math.log10(d_l) + 25.0


class FlatLcdmToy:
    def __init__(
        self,
        z_mu: Sequence[float],
        mu_obs: Sequence[float],
        mu_err: Sequence[float],
        z_hz: Sequence[float],
        hz_obs: Sequence[float],
        hz_err: Sequence[float],
        lower: Tuple[float, float] = (50.0, 0.10),
        upper: Tuple[float, float] = (90.0, 0.60),
        n_quad: int = 64,
    ) -> None:
        self.z_mu = list(z_mu)
        self.mu_obs = list(mu_obs)
        self.mu_err = list(mu_err)
        self.z_hz = list(z_hz)
        self.hz_obs = list(hz_obs)
        self.hz_err = list(hz_err)
        self.lower = lower
        self.upper = upper
        self.n_quad = n_quad

    def log_posterior(self, theta: np.ndarray) -> float:
        h0, om = float(theta[0]), float(theta[1])
        if not (
            math.isfinite(h0)
            and math.isfinite(om)
            and self.lower[0] <= h0 <= self.upper[0]
            and self.lower[1] <= om <= self.upper[1]
        ):
            return -math.inf
        chi2 = 0.0
        for z, obs, err in zip(self.z_mu, self.mu_obs, self.mu_err):
            r = (flat_lcdm_distance_modulus(z, h0, om, self.n_quad) - obs) / err
            chi2 += r * r
        for z, obs, err in zip(self.z_hz, self.hz_obs, self.hz_err):
            r = (h0 * flat_lcdm_ez(z, om) - obs) / err
            chi2 += r * r
        return -0.5 * chi2 if math.isfinite(chi2) else -math.inf


@dataclass
class McmcConfig:
    n_steps: int
    burn_in: int
    thin: int = 1
    adapt_start: int = 200
    adapt_interval: int = 50
    adapt_jitter: float = 1e-8
    tune_scale: bool = True
    scale_sq_override: Optional[float] = None
    seed: int = 42


@dataclass
class ChainResult:
    samples: np.ndarray
    log_posteriors: np.ndarray
    n_accepted: int
    n_steps: int
    final_scale_sq: float

    @property
    def acceptance_rate(self) -> float:
        return self.n_accepted / self.n_steps if self.n_steps else 0.0


def run_adaptive_mh(
    log_post: Callable[[np.ndarray], float],
    initial: Sequence[float],
    initial_cov: np.ndarray,
    cfg: McmcConfig,
    chain_id: int = 0,
) -> ChainResult:
    theta = np.asarray(initial, dtype=np.float64).copy()
    d = len(theta)
    rng = Rng.for_chain(cfg.seed, chain_id)
    log_p = log_post(theta)
    assert math.isfinite(log_p), "initial point must have finite log-posterior"

    scale_sq = (
        cfg.scale_sq_override
        if cfg.scale_sq_override is not None
        else (2.38 * 2.38) / d
    )
    prop_chol = cholesky_with_jitter(initial_cov, cfg.adapt_jitter, 12)
    assert prop_chol is not None, "initial_cov must be positive definite"

    oc = OnlineCovariance(d)
    oc.update(theta)

    n_keep = retained_samples(cfg.n_steps, cfg.burn_in, cfg.thin)
    samples = np.zeros((n_keep, d), dtype=np.float64)
    log_ps = np.zeros(n_keep, dtype=np.float64)
    write_idx = 0
    n_accepted = 0
    target_accept = 0.44 if d == 1 else 0.234

    for step in range(cfg.n_steps):
        z = np.array([rng.next_standard_normal() for _ in range(d)], dtype=np.float64)
        proposal = theta + math.sqrt(scale_sq) * (prop_chol @ z)
        log_p_prop = log_post(proposal)
        u = rng.next_f64_open()
        accepted = mh_accept(log_p, log_p_prop, u)
        if accepted:
            theta = proposal
            log_p = log_p_prop
            n_accepted += 1

        if step < cfg.burn_in or cfg.adapt_interval > 0:
            oc.update(theta)

        if cfg.tune_scale and step < cfg.burn_in:
            gamma = 1.0 / ((step + 10.0) ** 0.6)
            ind = 1.0 if accepted else 0.0
            log_s = max(-15.0, min(15.0, math.log(scale_sq) + gamma * (ind - target_accept)))
            scale_sq = math.exp(log_s)

        if (
            cfg.adapt_interval > 0
            and step >= cfg.adapt_start
            and step < cfg.burn_in
            and (step - cfg.adapt_start) % cfg.adapt_interval == 0
        ):
            emp = oc.covariance()
            if emp is not None:
                reg = emp + cfg.adapt_jitter * np.eye(d)
                L = cholesky_with_jitter(reg, cfg.adapt_jitter, 12)
                if L is not None:
                    prop_chol = L

        if step >= cfg.burn_in and (step - cfg.burn_in) % cfg.thin == 0:
            samples[write_idx] = theta
            log_ps[write_idx] = log_p
            write_idx += 1

    return ChainResult(
        samples=samples,
        log_posteriors=log_ps,
        n_accepted=n_accepted,
        n_steps=cfg.n_steps,
        final_scale_sq=scale_sq,
    )


def run_multi_chain(
    log_post: Callable[[np.ndarray], float],
    initials: Sequence[Sequence[float]],
    initial_stds: Sequence[float],
    cfg: McmcConfig,
) -> Tuple[List[ChainResult], List[dict]]:
    init_cov = np.diag(np.square(np.asarray(initial_stds, dtype=np.float64)))
    chains = [
        run_adaptive_mh(log_post, init, init_cov, cfg, chain_id=i)
        for i, init in enumerate(initials)
    ]
    d = len(initial_stds)
    summaries = []
    for p in range(d):
        traces = [c.samples[:, p] for c in chains]
        pooled = np.concatenate(traces)
        summaries.append(
            {
                "mean": float(np.mean(pooled)),
                "std": float(np.std(pooled, ddof=1)),
                "rhat": split_rhat(traces),
                "ess": effective_sample_size(traces),
            }
        )
    return chains, summaries

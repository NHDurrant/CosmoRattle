"""Exact Python/NumPy reference mirror of the CosmoRattle (`cosmo_rattle`) library.

Every bit-level PRNG operation, cached Box–Muller `NormalSampler`, scheduling
invariant, Cholesky factorisation, 16-point Gauss–Legendre cosmology integral,
adaptive covariance update, Metropolis–Hastings guard, split-R-hat, R-1, and
split-chain Geyer ESS mirrors the Rattle sources in `../src/`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

MASK64 = (1 << 64) - 1
INV_2_53 = 1.110_223_024_625_156_5e-16  # Exact IEEE-754 binary64 value of 2^-53
SPEED_OF_LIGHT_KM_S = 299_792.458
TWO_PI = 6.283_185_307_179_586_476_925

# Exact 16-point Gauss–Legendre nodes & weights on [0, 1] (matches src/likelihood.rs).
GL16_UNIT: Tuple[Tuple[float, float], ...] = (
    (5.299_532_504_175_030_74e-03, 1.357_622_970_587_702_91e-02),
    (2.771_248_846_338_369_99e-02, 3.112_676_196_932_388_78e-02),
    (6.718_439_880_608_412_24e-02, 4.757_925_584_124_644_84e-02),
    (1.222_977_958_224_985_01e-01, 6.231_448_562_776_697_31e-02),
    (1.910_618_777_986_781_15e-01, 7.479_799_440_828_840_96e-02),
    (2.709_916_111_713_863_15e-01, 8.457_825_969_750_128_18e-02),
    (3.591_982_246_103_705_42e-01, 9.130_170_752_246_180_58e-02),
    (4.524_937_450_811_812_87e-01, 9.472_530_522_753_423_72e-02),
    (5.475_062_549_188_187_69e-01, 9.472_530_522_753_423_72e-02),
    (6.408_017_753_896_294_58e-01, 9.130_170_752_246_180_58e-02),
    (7.290_083_888_286_136_29e-01, 8.457_825_969_750_128_18e-02),
    (8.089_381_222_013_218_85e-01, 7.479_799_440_828_840_96e-02),
    (8.777_022_041_775_015_55e-01, 6.231_448_562_776_697_31e-02),
    (9.328_156_011_939_159_33e-01, 4.757_925_584_124_644_84e-02),
    (9.722_875_115_366_163_00e-01, 3.112_676_196_932_388_78e-02),
    (9.947_004_674_958_249_69e-01, 1.357_622_970_587_702_91e-02),
)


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
        if s0 == 0 and s1 == 0 and s2 == 0 and s3 == 0:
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


class NormalSampler:
    """Exact mirror of `src/distributions.rs::NormalSampler` (cached Box–Muller)."""

    def __init__(self, rng: Rng) -> None:
        self.rng = rng
        self.has_spare = False
        self.spare = 0.0

    @classmethod
    def for_chain(cls, master_seed: int, chain_id: int) -> "NormalSampler":
        return cls(Rng.for_chain(master_seed, chain_id))

    def next_f64_unit(self) -> float:
        return float(self.rng.next_u53()) * INV_2_53

    def next_f64_open(self) -> float:
        return (float(self.rng.next_u53()) + 0.5) * INV_2_53

    def next_standard_normal(self) -> float:
        if self.has_spare:
            self.has_spare = False
            return self.spare
        u1 = self.next_f64_open()
        u2 = self.next_f64_unit()
        r = math.sqrt(-2.0 * math.log(u1))
        theta = TWO_PI * u2
        self.spare = r * math.sin(theta)
        self.has_spare = True
        return r * math.cos(theta)

    def fill_standard_normals(self, out: np.ndarray) -> None:
        i = 0
        n = len(out)
        if self.has_spare and i < n:
            out[i] = self.spare
            self.has_spare = False
            i += 1
        while i + 1 < n:
            u1 = self.next_f64_open()
            u2 = self.next_f64_unit()
            r = math.sqrt(-2.0 * math.log(u1))
            theta = TWO_PI * u2
            out[i] = r * math.cos(theta)
            out[i + 1] = r * math.sin(theta)
            i += 2
        if i < n:
            out[i] = self.next_standard_normal()


def retained_samples(n_steps: int, burn_in: int, thin: int) -> int:
    assert thin > 0
    if n_steps <= burn_in:
        return 0
    return (n_steps - burn_in - 1) // thin + 1


def should_record_step(step: int, burn_in: int, thin: int) -> bool:
    assert thin > 0
    return step >= burn_in and (step - burn_in) % thin == 0


def should_adapt_step(step: int, burn_in: int, adapt_start: int, adapt_interval: int) -> bool:
    return (
        adapt_interval > 0
        and step >= adapt_start
        and step < burn_in
        and (step - adapt_start) % adapt_interval == 0
    )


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


def gelman_rubin_r_minus_1(chains: Sequence[np.ndarray]) -> float:
    m = len(chains)
    means = np.array([np.mean(c) for c in chains])
    vars_ = np.array([np.var(c, ddof=1) for c in chains])
    w = float(np.mean(vars_))
    var_means = float(np.var(means, ddof=1)) if m >= 2 else 0.0
    if w <= 0.0:
        return 0.0 if var_means <= 0.0 else math.inf
    return var_means / w


def split_rhat(chains: Sequence[np.ndarray]) -> float:
    n = len(chains[0])
    half = n // 2
    split = []
    for c in chains:
        split.append(c[:half])
        split.append(c[n - half :])
    return gelman_rubin_rhat(split)


def autocovariance_lag(values: np.ndarray, mean: float, lag: int) -> float:
    n = len(values)
    if lag >= n:
        return 0.0
    return float(np.dot(values[: n - lag] - mean, values[lag:] - mean)) / n


def effective_sample_size(chains: Sequence[np.ndarray]) -> float:
    orig_n = len(chains[0])
    half = orig_n // 2
    split = []
    for c in chains:
        split.append(c[:half])
        split.append(c[orig_n - half :])

    m = len(split)
    n = half
    means = [float(np.mean(c)) for c in split]
    vars_ = [float(np.var(c, ddof=1)) for c in split]
    grand_mean = sum(means) / m
    w = sum(vars_) / m
    b = n * sum((mu - grand_mean) ** 2 for mu in means) / (m - 1)
    total = float(m * n)
    if w <= 0.0:
        return total
    var_hat = ((n - 1.0) / n) * w + b / n
    if var_hat <= 0.0:
        return total

    def rho_at(lag: int) -> float:
        c_mean = sum(autocovariance_lag(split[i], means[i], lag) for i in range(m)) / m
        return 1.0 - (w - c_mean) / var_hat

    tau = -1.0
    k = 0
    while 2 * k + 1 <= n - 1:
        pair = rho_at(2 * k) + rho_at(2 * k + 1)
        if pair <= 0.0:
            break
        tau += 2.0 * pair
        k += 1

    if tau <= 0.0:
        return total
    return max(1.0, min(total, total / tau))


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
    ez_sq = omega_m * (1.0 + z) ** 3 + (1.0 - omega_m)
    return math.nan if ez_sq <= 0.0 else math.sqrt(ez_sq)


def flat_lcdm_comoving_distance(z: float, h0: float, omega_m: float) -> float:
    if z <= 0.0:
        return 0.0
    ol = 1.0 - omega_m
    s = 0.0
    for u, w in GL16_UNIT:
        ez_sq = omega_m * (1.0 + z * u) ** 3 + ol
        if ez_sq <= 0.0:
            return math.nan
        s += w / math.sqrt(ez_sq)
    return (SPEED_OF_LIGHT_KM_S / h0) * z * s


def flat_lcdm_distance_modulus(z: float, h0: float, omega_m: float) -> float:
    d_l = (1.0 + z) * flat_lcdm_comoving_distance(z, h0, omega_m)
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
    ) -> None:
        self.z_mu = list(z_mu)
        self.mu_obs = list(mu_obs)
        self.inv_mu_err = [1.0 / e for e in mu_err]
        self.z_hz = list(z_hz)
        self.hz_obs = list(hz_obs)
        self.inv_hz_err = [1.0 / e for e in hz_err]
        self.lower = lower
        self.upper = upper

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
        for z, obs, inv_e in zip(self.z_mu, self.mu_obs, self.inv_mu_err):
            r = (flat_lcdm_distance_modulus(z, h0, om) - obs) * inv_e
            chi2 += r * r
        for z, obs, inv_e in zip(self.z_hz, self.hz_obs, self.inv_hz_err):
            r = (h0 * flat_lcdm_ez(z, om) - obs) * inv_e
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
    sampler = NormalSampler.for_chain(cfg.seed, chain_id)
    log_p = log_post(theta)
    assert math.isfinite(log_p), "initial point must have finite log-posterior"

    scale_sq = (
        cfg.scale_sq_override
        if cfg.scale_sq_override is not None
        else (2.38 * 2.38) / d
    )
    scale = math.sqrt(scale_sq)
    prop_chol = cholesky_with_jitter(initial_cov, cfg.adapt_jitter, 12)
    assert prop_chol is not None, "initial_cov must be positive definite"

    adapt_enabled = cfg.adapt_interval > 0 and cfg.burn_in > 0
    oc = OnlineCovariance(d)
    if adapt_enabled:
        oc.update(theta)

    n_keep = retained_samples(cfg.n_steps, cfg.burn_in, cfg.thin)
    samples = np.zeros((n_keep, d), dtype=np.float64)
    log_ps = np.zeros(n_keep, dtype=np.float64)
    write_idx = 0
    n_accepted = 0
    target_accept = 0.44 if d == 1 else 0.234
    z = np.zeros(d, dtype=np.float64)

    for step in range(cfg.n_steps):
        sampler.fill_standard_normals(z)
        proposal = theta + scale * (prop_chol @ z)
        log_p_prop = log_post(proposal)
        u = sampler.next_f64_open()
        accepted = mh_accept(log_p, log_p_prop, u)
        if accepted:
            theta = proposal
            log_p = log_p_prop
            n_accepted += 1

        if adapt_enabled and step < cfg.burn_in:
            oc.update(theta)

        if cfg.tune_scale and step < cfg.burn_in:
            gamma = 1.0 / ((step + 10.0) ** 0.6)
            ind = 1.0 if accepted else 0.0
            log_s = max(-15.0, min(15.0, math.log(scale_sq) + gamma * (ind - target_accept)))
            scale_sq = math.exp(log_s)
            scale = math.sqrt(scale_sq)

        if should_adapt_step(step, cfg.burn_in, cfg.adapt_start, cfg.adapt_interval):
            emp = oc.covariance()
            if emp is not None:
                reg = emp + cfg.adapt_jitter * np.eye(d)
                L = cholesky_with_jitter(reg, cfg.adapt_jitter, 12)
                if L is not None:
                    prop_chol = L

        if should_record_step(step, cfg.burn_in, cfg.thin):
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
                "r_minus_1": gelman_rubin_r_minus_1(traces),
                "ess": effective_sample_size(traces),
            }
        )
    return chains, summaries

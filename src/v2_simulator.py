"""
Self-contained common-random-number (CRN) generator for the 8 synthetic
dichotomy regimes (Shift, Withholding, Combined, and Stationary Null).

Produces identical arrays to the frozen T2 v2 dichotomy extract (`N = 100`
paired outbreaks per regime, `T = 84` days, `D = 21` lags) with zero external
sibling repository dependencies.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import BSpline
from scipy.special import gammainc
from scipy.stats import gamma as scipy_gamma

T_HORIZON: int = 84
GI_MAX: int = 14
DELAY_MAX: int = 21
N_SPLINE: int = 6
N_PER_REGIME_V2: int = 100
SEED_V2: int = 20270101

LOG_RT_MIN: float = float(np.log(0.35))
LOG_RT_MAX: float = float(np.log(3.00))
LOG_I0_LOW: float = float(np.log(15.0))
LOG_I0_HIGH: float = float(np.log(15000.0))
LOG_PHI_LOW: float = float(np.log(6.0))
LOG_PHI_HIGH: float = float(np.log(80.0))
MAX_DAILY_I: float = 5_000_000.0
MIN_TOTAL_I: float = 200.0


def _build_spline_basis(T: int = T_HORIZON) -> np.ndarray:
    knots = np.array(
        [0.0, 0.0, 0.0, 0.0, 27.6667, 55.3333, 83.0, 83.0, 83.0, 83.0],
        dtype=np.float64,
    )
    return BSpline.design_matrix(np.arange(T, dtype=np.float64), knots, 3).toarray().astype(np.float64)


def _compute_generation_interval(mean_gi: float = 4.8, sd_gi: float = 2.3, gi_max: int = GI_MAX) -> np.ndarray:
    g = np.arange(1, gi_max + 1, dtype=np.float64)
    shape = (mean_gi / sd_gi) ** 2
    scale = (sd_gi ** 2) / mean_gi
    w = np.maximum(scipy_gamma.pdf(g, a=shape, scale=scale), 1e-12)
    return w / w.sum()


B_SPLINE: np.ndarray = _build_spline_basis(T_HORIZON)
W_GI: np.ndarray = _compute_generation_interval(4.8, 2.3, GI_MAX)
TRUNC_MASK: np.ndarray = (np.arange(T_HORIZON)[:, None] + np.arange(DELAY_MAX + 1)[None, :]) <= (T_HORIZON - 1)


def discretized_gamma_delay(mean: float | np.ndarray, sd: float | np.ndarray, max_d: int = DELAY_MAX) -> np.ndarray:
    mean_arr = np.asarray(mean, dtype=np.float64)
    sd_arr = np.asarray(sd, dtype=np.float64)
    shape = np.maximum((mean_arr / np.maximum(sd_arr, 1e-3)) ** 2, 0.2)
    scale = (np.maximum(sd_arr, 1e-3) ** 2) / np.maximum(mean_arr, 1e-3)
    edges = np.arange(0, max_d + 2, dtype=np.float64)
    x = np.clip(edges / scale[..., None], 0.0, 1e6)
    probs = np.maximum(np.diff(gammainc(shape[..., None], x), axis=-1), 1e-12)
    return probs / probs.sum(axis=-1, keepdims=True)


@dataclass(frozen=True)
class TriangleSpec:
    delay: str = "stationary"
    delay_base: float = 3.5
    delay_sd_ratio: float = 1.9 / 3.5
    step_delta: float = 0.0
    step_day: int = 42
    drift_from: float = 2.5
    drift_to: float = 7.5
    drift_day: float = 42.0
    drift_width: float = 8.0
    freeze_len: int = 0
    freeze_retention: float = 0.12


DICHOTOMY_REGIMES: tuple[str, ...] = (
    "P0_Base",
    "P1_Step3",
    "P2_Step6",
    "P4_Freeze3",
    "P5_Freeze5",
    "P6_Freeze7",
    "P7_Step6Freeze5",
    "P8_Drift",
)

REGIME_V2_SPEC: dict[str, TriangleSpec] = {
    "P0_Base": TriangleSpec(),
    "P1_Step3": TriangleSpec(delay="step", delay_base=3.0, step_delta=3.0),
    "P2_Step6": TriangleSpec(delay="step", delay_base=3.0, step_delta=6.0),
    "P4_Freeze3": TriangleSpec(freeze_len=3),
    "P5_Freeze5": TriangleSpec(freeze_len=5),
    "P6_Freeze7": TriangleSpec(freeze_len=7),
    "P7_Step6Freeze5": TriangleSpec(delay="step", delay_base=3.0, step_delta=6.0, freeze_len=5),
    "P8_Drift": TriangleSpec(delay="drift"),
}


def _sample_prior(n: int, rng: np.random.Generator) -> np.ndarray:
    c = np.empty((n, N_SPLINE), dtype=np.float64)
    c[:, 0] = rng.normal(0.02, 0.34, size=n)
    for k in range(1, N_SPLINE):
        c[:, k] = 0.85 * c[:, k - 1] + rng.normal(0.0, 0.30, size=n)
    c = np.clip(c, LOG_RT_MIN, LOG_RT_MAX)
    log_i0 = rng.uniform(LOG_I0_LOW, LOG_I0_HIGH, size=(n, 1))
    log_phi = rng.uniform(LOG_PHI_LOW, LOG_PHI_HIGH, size=(n, 1))
    return np.concatenate([c, log_i0, log_phi], axis=1)


def _simulate_latent_batch(theta: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    th = np.atleast_2d(np.asarray(theta, dtype=np.float64))
    B = th.shape[0]
    Rt = np.exp(np.clip(th[:, :N_SPLINE], LOG_RT_MIN, LOG_RT_MAX) @ B_SPLINE.T)
    i0 = np.exp(th[:, 6])
    phi_proc = np.exp(th[:, 7])

    k_pre = np.arange(-GI_MAX, 0, dtype=np.float64)[None, :]
    i_hist = np.empty((B, GI_MAX + T_HORIZON), dtype=np.float64)
    i_hist[:, :GI_MAX] = np.maximum(1.0, i0[:, None] * (Rt[:, 0:1] ** (k_pre / 4.8)))
    w_rev = W_GI[::-1]
    alive = np.ones(B, dtype=bool)

    for t in range(T_HORIZON):
        idx = GI_MAX + t
        lam_t = i_hist[:, idx - GI_MAX : idx] @ w_rev
        mu_t = np.maximum(Rt[:, t] * lam_t, 1e-8)
        over = mu_t > MAX_DAILY_I
        alive &= ~over
        mu_safe = np.where(over, 1.0, mu_t)
        p_nb = np.clip(phi_proc / (phi_proc + mu_safe), 1e-9, 1.0 - 1e-9)
        i_t = np.where(alive, rng.negative_binomial(n=phi_proc, p=p_nb).astype(np.float64), 0.0)
        i_hist[:, idx] = i_t
        alive &= i_t <= MAX_DAILY_I

    I_lat = i_hist[:, GI_MAX:]
    valid = alive & (I_lat.sum(axis=1) >= MIN_TOTAL_I) & (I_lat.max(axis=1) <= MAX_DAILY_I)
    return I_lat, valid


def _sample_valid_latent(n: int, rng: np.random.Generator, batch: int = 4096) -> np.ndarray:
    i_list = []
    n_kept = 0
    while n_kept < n:
        prop = min(max(int(np.ceil((n - n_kept) * 1.25)), 64), batch)
        I_p, valid = _simulate_latent_batch(_sample_prior(prop, rng), rng)
        if np.any(valid):
            i_list.append(I_p[valid])
            n_kept += int(valid.sum())
    return np.concatenate(i_list, axis=0)[:n]


def _simulate_triangle_crn(I_lat: np.ndarray, spec: TriangleSpec, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    B = I_lat.shape[0]
    t_arr = np.arange(T_HORIZON, dtype=np.float64)[None, :]
    _phases = rng.integers(0, 7, size=B)
    h1 = rng.integers(20, 46, size=(B, 1))
    h2 = rng.integers(64, 79, size=(B, 1))

    if spec.delay == "stationary":
        mean_d = np.full((B, T_HORIZON), spec.delay_base)
        sd_d = mean_d * spec.delay_sd_ratio
    elif spec.delay == "drift":
        sig = 1.0 / (1.0 + np.exp(-(t_arr - spec.drift_day) / spec.drift_width))
        mean_d = np.broadcast_to(spec.drift_from + (spec.drift_to - spec.drift_from) * sig, (B, T_HORIZON))
        sd_d = 0.55 * mean_d
    elif spec.delay == "step":
        mean_d = np.broadcast_to(np.where(t_arr < spec.step_day, spec.delay_base, spec.delay_base + spec.step_delta), (B, T_HORIZON))
        sd_d = 0.55 * mean_d
    else:
        raise ValueError(f"Unknown delay spec: {spec.delay}")

    p_d = discretized_gamma_delay(mean_d, sd_d, DELAY_MAX)
    mu = 0.30 * I_lat[:, :, None] * p_d
    phi_obs = 60.0
    p = np.clip(phi_obs / (phi_obs + mu), 1e-9, 1.0 - 1e-9)
    Y = rng.negative_binomial(n=np.broadcast_to(np.asarray(phi_obs), mu.shape), p=p).astype(np.float64)

    if spec.freeze_len > 0:
        L = spec.freeze_len
        Y_adj = Y.copy()
        y_ov = np.zeros((B, T_HORIZON), dtype=np.float64)
        for b in range(B):
            for h in (int(h1[b, 0]), int(h2[b, 0])):
                dump_day = h + L
                for t in range(T_HORIZON):
                    for r_f in range(h, dump_day):
                        d_orig = r_f - t
                        if 0 <= d_orig <= DELAY_MAX:
                            cnt = Y_adj[b, t, d_orig]
                            if cnt > 0:
                                kept = float(np.floor(cnt * spec.freeze_retention))
                                moved = cnt - kept
                                Y_adj[b, t, d_orig] = kept
                                d_new = dump_day - t
                                if 0 <= d_new <= DELAY_MAX:
                                    Y_adj[b, t, d_new] += moved
                                else:
                                    y_ov[b, t] += moved
        Y = Y_adj
        y_final = Y.sum(axis=-1) + y_ov
    else:
        y_final = Y.sum(axis=-1)

    T_obs = Y * TRUNC_MASK[None, :, :]
    return T_obs.astype(np.float32), y_final.astype(np.float32), h1[:, 0].astype(np.int64)


def generate_v2_dichotomy_suite(n_per_regime: int = N_PER_REGIME_V2, seed: int = SEED_V2) -> dict[str, np.ndarray]:
    """Generate all 8 dichotomy regimes (800 paired synthetic outbreaks)."""
    I_base = _sample_valid_latent(n_per_regime, np.random.default_rng(seed))
    t_list, y_list, r_list = [], [], []
    h1_days = None
    for reg in DICHOTOMY_REGIMES:
        rng_rep = np.random.default_rng(seed + 1)
        T_obs, y_final, h1 = _simulate_triangle_crn(I_base, REGIME_V2_SPEC[reg], rng_rep)
        if h1_days is None:
            h1_days = h1
        t_list.append(T_obs)
        y_list.append(y_final)
        r_list.append(np.array([reg] * n_per_regime))

    return {
        "T_obs": np.concatenate(t_list, axis=0),
        "y_final": np.concatenate(y_list, axis=0),
        "regime_names": np.concatenate(r_list, axis=0),
        "h1_freeze_days": h1_days,
    }

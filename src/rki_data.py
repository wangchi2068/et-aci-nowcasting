"""
Standalone data loaders, causal weekday-aware multi-lag RKI nowcasters, and
controlled Shift-vs-Withholding shock injectors.

Reads ONLY from `data/rki_clean_triangles.npz` (self-contained, zero sibling dependency).
"""
from __future__ import annotations

import os
from typing import Tuple

import numpy as np
from scipy.stats import gamma as scipy_gamma

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJ_DIR = os.path.dirname(SRC_DIR)
DATA_DIR = os.path.join(PROJ_DIR, "data")

DELAY_MAX = 21  # lags 0..21 (22 columns)
GI_MAX = 14


def _compute_generation_interval(mean_gi: float = 4.8, sd_gi: float = 2.3, gi_max: int = GI_MAX) -> np.ndarray:
    g = np.arange(1, gi_max + 1, dtype=np.float64)
    shape = (mean_gi / sd_gi) ** 2
    scale = (sd_gi ** 2) / mean_gi
    w = scipy_gamma.pdf(g, a=shape, scale=scale)
    w = np.maximum(w, 1e-12)
    w /= w.sum()
    return w


W_GI: np.ndarray = _compute_generation_interval(4.8, 2.3, GI_MAX)


def load_rki_continuous() -> dict:
    """Load complete consecutive 1,334-day RKI panels (DE 00+, 16 States 00+, DE 6 age strata)."""
    npz_path = os.path.join(DATA_DIR, "rki_clean_triangles.npz")
    d = np.load(npz_path, allow_pickle=False)
    de_00 = d["de_00plus"].astype(np.float64)       # (1334, 22)
    states_00 = d["states_00plus"].astype(np.float64)  # (16, 1334, 22)
    de_ages = d["de_ages"].astype(np.float64)       # (6, 1334, 22)
    mats = np.concatenate([de_00[None, :, :], states_00], axis=0)  # (17, 1334, 22)
    locs = ["DE"] + d["state_names"].astype(str).tolist()
    return {
        "locs": locs,
        "mats": mats,
        "de_00plus": de_00,
        "states_00plus": states_00,
        "state_names": d["state_names"].astype(str).tolist(),
        "de_ages": de_ages,
        "age_names": d["age_names"].astype(str).tolist(),
        "dow": d["dow"].astype(np.int64),
        "dates": d["dates"].astype(str),
    }


def inject_shock(
    mats: np.ndarray,   # (N, L_win, 22)
    t_shock: int,
    kind: str,          # "none" | "step3" | "step5" | "drift4" | "freeze5" | "freeze7" | "step3_freeze5"
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Inject Shift-type (`step3`, `step5`, `drift4`), Withholding-type (`freeze5`, `freeze7`),
    or Combined (`step3_freeze5`) shocks starting at local day `t_shock`.
    Preserves total finalized counts via `y_overflow`.
    """
    N, L_win, _ = mats.shape
    Y = mats.copy()
    y_ov = np.zeros((N, L_win), dtype=np.float64)
    if kind == "none":
        return Y, y_ov

    def apply_step(sh: int) -> None:
        for t in range(t_shock, L_win):
            orig = Y[:, t, :].copy()
            shifted = np.zeros_like(orig)
            shifted[:, sh:] = orig[:, : DELAY_MAX + 1 - sh]
            y_ov[:, t] += orig[:, DELAY_MAX + 1 - sh :].sum(axis=1)
            Y[:, t, :] = shifted

    def apply_freeze(L: int, retention: float = 0.15) -> None:
        dump_day = t_shock + L
        for t in range(max(0, t_shock - DELAY_MAX), min(L_win, dump_day)):
            for r_f in range(t_shock, dump_day):
                d_orig = r_f - t
                if 0 <= d_orig <= DELAY_MAX:
                    cnt = Y[:, t, d_orig]
                    kept = np.floor(cnt * retention)
                    moved = cnt - kept
                    Y[:, t, d_orig] = kept
                    d_new = dump_day - t
                    if 0 <= d_new <= DELAY_MAX:
                        Y[:, t, d_new] += moved
                    else:
                        y_ov[:, t] += moved

    if kind == "step3":
        apply_step(3)
    elif kind == "step5":
        apply_step(5)
    elif kind == "drift4":
        for t in range(t_shock, L_win):
            delta = 4.0 / (1.0 + np.exp(-(t - (t_shock + 7.0)) / 2.5))
            k0 = int(np.floor(delta))
            frac = delta - k0
            orig = Y[:, t, :].copy()
            shifted = np.zeros_like(orig)
            part0, part1 = orig * (1.0 - frac), orig * frac
            if k0 <= DELAY_MAX:
                shifted[:, k0:] += part0[:, : DELAY_MAX + 1 - k0]
                y_ov[:, t] += part0[:, DELAY_MAX + 1 - k0 :].sum(axis=1)
            if k0 + 1 <= DELAY_MAX:
                shifted[:, k0 + 1 :] += part1[:, : DELAY_MAX - k0]
                y_ov[:, t] += part1[:, DELAY_MAX - k0 :].sum(axis=1)
            Y[:, t, :] = shifted
    elif kind == "freeze5":
        apply_freeze(5)
    elif kind == "freeze7":
        apply_freeze(7)
    elif kind == "step3_freeze5":
        apply_step(3)
        apply_freeze(5)
    else:
        raise ValueError(f"Unknown shock kind: {kind}")

    return Y, y_ov


def build_7d_nowcasts(
    Y_inc: np.ndarray,      # (N, L_win, 22)
    y_ov: np.ndarray,       # (N, L_win)
    dow: np.ndarray,        # (L_win,)
    model_type: str,        # "CL-7d" | "B1-CL-7d"
    freeze_at: int | None = None,
    min_c: int = 90,
) -> dict:
    """
    Build causal 7-day rolling-sum point nowcasts `S_hat`, monotone partial sums `partial_cum`,
    finalized sums `S_true`, causal denominator `Omega_hat`, and true denominator `Omega_true`.
    """
    N, L_win, _ = Y_inc.shape
    cum = np.cumsum(Y_inc, axis=2)
    y_final = cum[:, :, -1] + y_ov

    partial_cum = np.zeros((N, L_win, DELAY_MAX + 1), dtype=np.float64)
    S_true = np.zeros((N, L_win), dtype=np.float64)
    S_hat = np.zeros((N, L_win), dtype=np.float64)
    Omega_true = np.full((N, L_win), np.nan, dtype=np.float64)
    Omega_hat = np.full((N, L_win), np.nan, dtype=np.float64)

    G = len(W_GI)
    w_rev = W_GI[::-1]

    for c in range(6, L_win):
        S_true[:, c] = y_final[:, c - 6 : c + 1].sum(axis=1)
        for k in range(DELAY_MAX + 1):
            s_k = np.zeros(N, dtype=np.float64)
            for u in range(7):
                s_k += cum[:, c - u, min(u + k, DELAY_MAX)]
            partial_cum[:, c, k] = s_k

    inf_true = np.zeros((N, L_win), dtype=np.float64)
    for s in range(G, L_win):
        inf_true[:, s] = y_final[:, s - G : s] @ w_rev
    for c in range(G + 6, L_win):
        Omega_true[:, c] = np.maximum(inf_true[:, c - 6 : c + 1].sum(axis=1), 1.0)

    w_exp = np.exp(-np.arange(34, -1, -1) / 14.0)
    cached_ref = -1
    cached_F = None

    for c in range(min_c, L_win):
        c_ref = min(c, freeze_at - 1) if freeze_at is not None else c
        if c_ref != cached_ref:
            if model_type == "CL-7d":
                m_end = c_ref - DELAY_MAX
                m_start = max(0, m_end - 90)
                F_wd = np.empty((N, 7, DELAY_MAX + 1), dtype=np.float64)
                for d_idx in range(7):
                    md = dow[m_start:m_end] == d_idx
                    den = y_final[:, m_start:m_end][:, md].sum(axis=1, keepdims=True)
                    num = cum[:, m_start:m_end, :][:, md, :].sum(axis=1)
                    F_wd[:, d_idx, :] = np.clip((num + 0.5) / (den + 1.0), 0.05, 0.999)
                cached_F = F_wd
            elif model_type == "B1-CL-7d":
                f_hat = np.ones((N, DELAY_MAX), dtype=np.float64)
                c_prior = 2.0
                for d in range(DELAY_MAX):
                    t_end = c_ref - (d + 1)
                    t_start = max(0, t_end - 34)
                    w = w_exp[-(t_end - t_start + 1) :]
                    A_d = (cum[:, t_start : t_end + 1, d] * w[None, :]).sum(axis=1)
                    B_d = (cum[:, t_start : t_end + 1, d + 1] * w[None, :]).sum(axis=1)
                    f_hat[:, d] = np.maximum((B_d + c_prior) / (A_d + c_prior), 1.0)
                inv_f = 1.0 / np.maximum(f_hat, 1.0)
                F_cl = np.ones((N, DELAY_MAX + 1), dtype=np.float64)
                F_cl[:, :-1] = np.cumprod(inv_f[:, ::-1], axis=1)[:, ::-1]
                F_cl = np.clip(F_cl, 0.03, 1.0)

                m_end = c_ref - DELAY_MAX
                m_start = max(0, m_end - 90)
                ov_F = np.clip(
                    (cum[:, m_start:m_end, :].sum(axis=1) + 0.5)
                    / (y_final[:, m_start:m_end].sum(axis=1, keepdims=True) + 1.0),
                    0.05, 0.999,
                )
                wd_rat = np.ones((N, 7, DELAY_MAX + 1), dtype=np.float64)
                for d_idx in range(7):
                    md = dow[m_start:m_end] == d_idx
                    fd = np.clip(
                        (cum[:, m_start:m_end, :][:, md, :].sum(axis=1) + 0.5)
                        / (y_final[:, m_start:m_end][:, md].sum(axis=1, keepdims=True) + 1.0),
                        0.05, 0.999,
                    )
                    wd_rat[:, d_idx, :] = np.clip(fd / ov_F, 0.25, 2.5)
                cached_F = np.clip(F_cl[:, None, :] * wd_rat, 0.05, 0.999)
            else:
                raise ValueError(f"Unknown model_type: {model_type}")
            cached_ref = c_ref

        F_wd = cached_F
        s_hat = np.zeros(N, dtype=np.float64)
        for u in range(7):
            t_ref = c - u
            y_tu = cum[:, t_ref, u]
            fu = F_wd[:, int(dow[t_ref]), u]
            s_hat += np.maximum((y_tu + 0.5) / fu - 0.5, y_tu)
        S_hat[:, c] = s_hat

        # Causal infectiousness denominator Omega_hat using lags 1..20
        y_past = np.empty((N, 20), dtype=np.float64)
        for idx_s, s_ref in enumerate(range(c - 20, c)):
            h_s = c - s_ref
            y_sh = cum[:, s_ref, h_s]
            f_sh = F_wd[:, int(dow[s_ref]), h_s]
            y_past[:, idx_s] = np.maximum((y_sh + 0.5) / f_sh - 0.5, y_sh)
        om = np.zeros(N, dtype=np.float64)
        for u in range(7):
            om += y_past[:, 6 - u : 20 - u] @ w_rev
        Omega_hat[:, c] = np.maximum(om, 1.0)

    return {
        "partial_cum": partial_cum,
        "y_final": y_final,
        "S_true": S_true,
        "S_hat": S_hat,
        "Omega_true": Omega_true,
        "Omega_hat": Omega_hat,
        "Lambda_true": S_true / np.maximum(Omega_true, 1.0),
        "Lambda_hat": S_hat / np.maximum(Omega_hat, 1.0),
    }

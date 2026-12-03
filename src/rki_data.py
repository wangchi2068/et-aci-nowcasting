"""
Standalone data loaders and causal nowcasters for:
  1. German RKI COVID-19 hospitalizations (preprocessed D=21 & D=40; raw signed increments;
     finalized 80+d truth totals)
  2. Puerto Rico Dengue weekly reporting triangles (`NobBS::denguedat`, D=8 weeks,
     strictly causal lag-1-anchored Empirical-Bayes chain-ladder `EB-CL-weekly`,
     updating on lag-8w counts `y_obs_H` and scoring on exact 26-week finalized totals)
  3. Controlled Shift-vs-Withholding shock injectors on RKI panels
"""
from __future__ import annotations

import os
from typing import Tuple

import numpy as np
from scipy.stats import gamma as scipy_gamma

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJ_DIR = os.path.dirname(SRC_DIR)
DATA_DIR = os.path.join(PROJ_DIR, "data")

DELAY_MAX = 21
GI_MAX = 14


def _compute_generation_interval(mean_gi: float = 4.8, sd_gi: float = 2.3, gi_max: int = GI_MAX) -> np.ndarray:
    g = np.arange(1, gi_max + 1, dtype=np.float64)
    shape = (mean_gi / sd_gi) ** 2
    scale = (sd_gi ** 2) / mean_gi
    w = scipy_gamma.pdf(g, a=shape, scale=scale)
    w = np.maximum(w, 1e-12)
    return w / w.sum()


W_GI: np.ndarray = _compute_generation_interval(4.8, 2.3, GI_MAX)


def load_rki_continuous() -> dict:
    """Load complete consecutive RKI panels (D=21 1,334d + D=40 1,315d + 80+d finalized totals)."""
    d = np.load(os.path.join(DATA_DIR, "rki_clean_triangles.npz"), allow_pickle=False)
    return {
        "de_00plus": d["de_00plus"].astype(np.float64),
        "de_final_80plus": d["de_final_80plus"].astype(np.float64),
        "states_00plus": d["states_00plus"].astype(np.float64),
        "states_final_80plus": d["states_final_80plus"].astype(np.float64),
        "state_names": d["state_names"].astype(str).tolist(),
        "de_ages": d["de_ages"].astype(np.float64),
        "age_names": d["age_names"].astype(str).tolist(),
        "dow": d["dow"].astype(np.int64),
        "dates": d["dates"].astype(str),
        "de_d40": d["de_d40"].astype(np.float64),
        "states_d40": d["states_d40"].astype(np.float64),
        "dow_d40": d["dow_d40"].astype(np.int64),
        "dates_d40": d["dates_d40"].astype(str),
    }


def load_rki_raw() -> dict:
    """Load raw un-preprocessed KIT RKI triangles with exact signed increments preserved."""
    d = np.load(os.path.join(DATA_DIR, "rki_raw_triangles.npz"), allow_pickle=False)
    return {
        "de_00plus": d["de_00plus"].astype(np.float64),
        "de_final_80plus": d["de_final_80plus"].astype(np.float64),
        "states_00plus": d["states_00plus"].astype(np.float64),
        "states_final_80plus": d["states_final_80plus"].astype(np.float64),
        "state_names": d["state_names"].astype(str).tolist(),
        "de_ages": d["de_ages"].astype(np.float64),
        "age_names": d["age_names"].astype(str).tolist(),
        "dow": d["dow"].astype(np.int64),
        "dates": d["dates"].astype(str),
        "de_d40": d["de_d40"].astype(np.float64),
        "states_d40": d["states_d40"].astype(np.float64),
        "dow_d40": d["dow_d40"].astype(np.int64),
        "dates_d40": d["dates_d40"].astype(str),
    }


def load_pr_dengue() -> dict:
    """Load Puerto Rico Dengue weekly reporting triangle (`NobBS::denguedat`, D=8 weeks)."""
    d = np.load(os.path.join(DATA_DIR, "pr_dengue_triangle.npz"), allow_pickle=False)
    return {
        "weekly_inc": d["weekly_inc"].astype(np.float64),
        "y_ov": d["y_ov"].astype(np.float64),
        "dates": d["dates"].astype(str),
    }


def inject_shock(
    mats: np.ndarray,   # (N, L_win, D+1)
    t_shock: int,
    kind: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Inject Shift-type (`step3`, `step5`, `drift4`), Withholding-type (`freeze5`, `freeze7`),
    or Combined (`step3_freeze5`) shocks starting at local day `t_shock`.
    """
    N, L_win, Dp1 = mats.shape
    H = Dp1 - 1
    Y = mats.copy()
    y_ov = np.zeros((N, L_win), dtype=np.float64)
    if kind == "none":
        return Y, y_ov

    def apply_step(sh: int) -> None:
        for t in range(t_shock, L_win):
            orig = Y[:, t, :].copy()
            shifted = np.zeros_like(orig)
            shifted[:, sh:] = orig[:, : Dp1 - sh]
            y_ov[:, t] += orig[:, Dp1 - sh :].sum(axis=1)
            Y[:, t, :] = shifted

    def apply_freeze(L: int, retention: float = 0.15) -> None:
        dump_day = t_shock + L
        for t in range(max(0, t_shock - H), min(L_win, dump_day)):
            for r_f in range(t_shock, dump_day):
                d_orig = r_f - t
                if 0 <= d_orig <= H:
                    cnt = Y[:, t, d_orig]
                    kept = np.floor(cnt * retention)
                    moved = cnt - kept
                    Y[:, t, d_orig] = kept
                    d_new = dump_day - t
                    if 0 <= d_new <= H:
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
            if k0 <= H:
                shifted[:, k0:] += part0[:, : Dp1 - k0]
                y_ov[:, t] += part0[:, Dp1 - k0 :].sum(axis=1)
            if k0 + 1 <= H:
                shifted[:, k0 + 1 :] += part1[:, : H - k0]
                y_ov[:, t] += part1[:, H - k0 :].sum(axis=1)
            Y[:, t, :] = shifted
    elif kind == "freeze5_pure":
        apply_freeze(5, retention=0.0)
    elif kind == "freeze5":
        apply_freeze(5, retention=0.15)
    elif kind == "freeze7":
        apply_freeze(7, retention=0.15)
    elif kind == "step3_freeze5":
        apply_step(3)
        apply_freeze(5, retention=0.15)
    else:
        raise ValueError(f"Unknown shock kind: {kind}")

    return Y, y_ov


def build_7d_nowcasts(
    Y_inc: np.ndarray,      # (N, L_win, H+1)
    y_ov: np.ndarray,       # (N, L_win)
    dow: np.ndarray,        # (L_win,)
    model_type: str,        # "CL-7d" | "B1-CL-7d"
    freeze_at: int | None = None,
    min_c: int = 40,
    delay_max: int = 21,
) -> dict:
    """
    Strictly causal 7-day rolling-sum point nowcasts `S_hat`:
      - Trained exclusively on horizon-H observed totals `y_obs_H = cum[:, :, -1]`
        (zero lookahead into post-horizon overflow `y_ov`).
      - Returns both `S_obs_H` (for causal lag-H updates) and `S_true` (including `y_ov`
        for retrospective out-of-sample evaluation).
    """
    N, L_win, Dp1 = Y_inc.shape
    H = Dp1 - 1
    assert H == delay_max
    cum = np.cumsum(Y_inc, axis=2)
    y_obs_H = np.maximum(cum[:, :, -1], 0.0)
    y_final = np.maximum(y_obs_H + y_ov, 0.0)

    partial_cum = np.zeros((N, L_win, H + 1), dtype=np.float64)
    S_obs_H = np.zeros((N, L_win), dtype=np.float64)
    S_true = np.zeros((N, L_win), dtype=np.float64)
    S_hat = np.zeros((N, L_win), dtype=np.float64)
    Omega_true = np.full((N, L_win), np.nan, dtype=np.float64)
    Omega_hat = np.full((N, L_win), np.nan, dtype=np.float64)

    G = len(W_GI)
    w_rev = W_GI[::-1]

    for c in range(6, L_win):
        S_obs_H[:, c] = y_obs_H[:, c - 6 : c + 1].sum(axis=1)
        S_true[:, c] = y_final[:, c - 6 : c + 1].sum(axis=1)
        for k in range(H + 1):
            s_k = np.zeros(N, dtype=np.float64)
            for u in range(7):
                s_k += cum[:, c - u, min(u + k, H)]
            partial_cum[:, c, k] = np.maximum(s_k, 0.0)

    inf_true = np.zeros((N, L_win), dtype=np.float64)
    for s in range(G, L_win):
        inf_true[:, s] = y_final[:, s - G : s] @ w_rev
    for c in range(G + 6, L_win):
        Omega_true[:, c] = np.maximum(inf_true[:, c - 6 : c + 1].sum(axis=1), 1.0)

    w_exp = np.exp(-np.arange(34, -1, -1) / 14.0)
    cached_ref = -1
    cached_F = None
    start_c = max(min_c, H + 14)

    for c in range(start_c, L_win):
        c_ref = min(c, freeze_at - 1) if freeze_at is not None else c
        if c_ref != cached_ref:
            m_end = c_ref - H
            m_start = max(0, m_end - 90)
            if model_type == "CL-7d":
                F_wd = np.empty((N, 7, H + 1), dtype=np.float64)
                for d_idx in range(7):
                    md = dow[m_start:m_end] == d_idx
                    den = y_obs_H[:, m_start:m_end][:, md].sum(axis=1, keepdims=True)
                    num = cum[:, m_start:m_end, :][:, md, :].sum(axis=1)
                    F_wd[:, d_idx, :] = np.clip((num + 0.5) / (den + 1.0), 0.05, 0.999)
                cached_F = F_wd
            elif model_type == "B1-CL-7d":
                f_hat = np.ones((N, H), dtype=np.float64)
                c_prior = 2.0
                for d in range(H):
                    t_end = c_ref - (d + 1)
                    t_start = max(0, t_end - 34)
                    w = w_exp[-(t_end - t_start + 1) :]
                    A_d = np.maximum((cum[:, t_start : t_end + 1, d] * w[None, :]).sum(axis=1), 0.0)
                    B_d = np.maximum((cum[:, t_start : t_end + 1, d + 1] * w[None, :]).sum(axis=1), 0.0)
                    f_hat[:, d] = np.maximum((B_d + c_prior) / (A_d + c_prior), 1.0)
                inv_f = 1.0 / np.maximum(f_hat, 1.0)
                F_cl = np.ones((N, H + 1), dtype=np.float64)
                F_cl[:, :-1] = np.cumprod(inv_f[:, ::-1], axis=1)[:, ::-1]
                F_cl = np.clip(F_cl, 0.03, 1.0)

                ov_F = np.clip(
                    (cum[:, m_start:m_end, :].sum(axis=1) + 0.5)
                    / (y_obs_H[:, m_start:m_end].sum(axis=1, keepdims=True) + 1.0),
                    0.05, 0.999,
                )
                wd_rat = np.ones((N, 7, H + 1), dtype=np.float64)
                for d_idx in range(7):
                    md = dow[m_start:m_end] == d_idx
                    fd = np.clip(
                        (cum[:, m_start:m_end, :][:, md, :].sum(axis=1) + 0.5)
                        / (y_obs_H[:, m_start:m_end][:, md].sum(axis=1, keepdims=True) + 1.0),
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
            y_tu = np.maximum(cum[:, t_ref, u], 0.0)
            fu = F_wd[:, int(dow[t_ref]), u]
            s_hat += np.maximum((y_tu + 0.5) / fu - 0.5, y_tu)
        S_hat[:, c] = s_hat

        y_past = np.empty((N, 20), dtype=np.float64)
        for idx_s, s_ref in enumerate(range(c - 20, c)):
            h_s = c - s_ref
            y_sh = np.maximum(cum[:, s_ref, h_s], 0.0)
            f_sh = F_wd[:, int(dow[s_ref]), h_s]
            y_past[:, idx_s] = np.maximum((y_sh + 0.5) / f_sh - 0.5, y_sh)
        om = np.zeros(N, dtype=np.float64)
        for u in range(7):
            om += y_past[:, 6 - u : 20 - u] @ w_rev
        Omega_hat[:, c] = np.maximum(om, 1.0)

    return {
        "partial_cum": partial_cum,
        "y_obs_H": y_obs_H,
        "y_final": y_final,
        "S_obs_H": S_obs_H,
        "S_true": S_true,
        "S_hat": S_hat,
        "Omega_true": Omega_true,
        "Omega_hat": Omega_hat,
        "Lambda_true": S_true / np.maximum(Omega_true, 1.0),
        "Lambda_hat": S_hat / np.maximum(Omega_hat, 1.0),
    }


def build_weekly_dengue_nowcasts(
    weekly_inc: np.ndarray,  # (T_w, 9) lags 0..8 weeks
    y_ov: np.ndarray,        # (T_w,) counts >8 weeks (exact 26w tail residual)
    delay_max: int = 8,
    min_c: int = 64,
    train_win: int = 52,
    w1: float = 0.7,
    k_prior: float = 1.5,
) -> dict:
    """
    Strictly causal lag-1-anchored Empirical-Bayes chain-ladder (`EB-CL-weekly`) on
    weekly Puerto Rico Dengue incidence (`NobBS::denguedat`).
      - Completeness fractions F0, F1, F2 are estimated strictly from 8-week matured
        counts `y_obs_H = cum[:, -1]` over [c - 8 - train_win, c - 8) (ZERO 26w lookahead!).
      - Anchors Poisson-Gamma shrinkage prior mean on causal lag-1 and lag-2 trajectory
        projections `(cum[c-1, 1]/F1, cum[c-2, 2]/F2)` with weights `(w1, 1-w1)` and
        prior strength `k_prior`.
      - Returns `y_obs_H` for strictly causal lag-8w conformal updates and `y_final` (26w)
        solely for retrospective out-of-sample evaluation.
    """
    T_w, Dp1 = weekly_inc.shape
    H = Dp1 - 1
    assert H == delay_max
    cum = np.cumsum(weekly_inc, axis=1)  # (T_w, 9)
    y_obs_H = cum[:, -1]                 # strictly observable at lag H=8w
    y_final = y_obs_H + y_ov             # exact 26w finalized truth
    N_hat = np.zeros(T_w, dtype=np.float64)

    for c in range(min_c, T_w):
        m_end = c - H
        m_start = max(0, m_end - train_win)
        den = y_obs_H[m_start:m_end].sum()
        F0 = float(np.clip((cum[m_start:m_end, 0].sum() + 0.5) / (den + 1.0), 0.02, 0.999))
        F1 = float(np.clip((cum[m_start:m_end, 1].sum() + 0.5) / (den + 1.0), 0.05, 0.999))
        F2 = float(np.clip((cum[m_start:m_end, 2].sum() + 0.5) / (den + 1.0), 0.10, 0.999))
        n_prev1 = max((cum[c - 1, 1] + 0.5) / F1 - 0.5, cum[c - 1, 1])
        n_prev2 = max((cum[c - 2, 2] + 0.5) / F2 - 0.5, cum[c - 2, 2])
        prior_mu = max(w1 * n_prev1 + (1.0 - w1) * n_prev2, 1.0)
        N_hat[c] = max((cum[c, 0] + k_prior) / (F0 + k_prior / prior_mu), cum[c, 0])

    return {
        "partial_cum": cum[None, :, :],  # (1, T_w, 9)
        "y_obs_H": y_obs_H[None, :],     # (1, T_w) causal lag-8w updates
        "y_final": y_final[None, :],     # (1, T_w) 26w finalized evaluation truth
        "N_hat": N_hat[None, :],         # (1, T_w)
    }

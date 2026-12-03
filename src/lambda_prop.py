"""
Causal Lambda_t = S_t / Omega_t uncertainty propagation and exact covariance-aware
log-error variance decomposition:
    Var(e_lam) = Var(e_num) + Var(e_den) - 2 Cov(e_num, e_den)
where e_lam = log(Lambda / Lambda_hat), e_num = log(S / S_hat), e_den = log(Omega / Omega_hat).
"""
from __future__ import annotations

from typing import Dict

import numpy as np

from et_aci import ALPHA_DEFAULT, pinball_loss


def evaluate_lambda_propagation(
    U_S_traj: np.ndarray,     # (N, T)
    S_true: np.ndarray,       # (N, T)
    S_hat: np.ndarray,        # (N, T)
    Omega_true: np.ndarray,   # (N, T)
    Omega_hat: np.ndarray,    # (N, T)
    eval_start: int,
    eval_end: int,
    window_masks: Dict[str, np.ndarray] | None = None,
    alpha: float = ALPHA_DEFAULT,
    return_trajectories: bool = False,
) -> dict:
    """Evaluate propagated upper bound U_Lambda = U_S / max(Omega_hat, 1)."""
    sl = slice(eval_start, eval_end)
    lam_true = S_true / np.maximum(Omega_true, 1.0)
    lam_hat = S_hat / np.maximum(Omega_hat, 1.0)
    U_lam = U_S_traj / np.maximum(Omega_hat, 1.0)

    # Note: Lambda upper log half-width is on log(1 + Lambda) scale, distinct from S_t margin q_c^U
    w_lam = np.maximum(np.log1p(np.maximum(U_lam, 0.0)) - np.log1p(np.maximum(lam_hat, 0.0)), 0.0)
    cov = (lam_true <= U_lam).astype(np.float64)
    pb = pinball_loss(lam_true, U_lam, alpha=alpha)

    out = {
        "overall": {
            "cov_mean": float(cov[:, sl].mean()),
            "width_mean": float(w_lam[:, sl].mean()),
            "score_mean": float(pb[:, sl].mean()),
        },
        "windows": {},
    }
    if window_masks:
        for wn, mk in window_masks.items():
            if int(mk.sum()) == 0:
                out["windows"][wn] = {"cov_mean": float("nan"), "width_mean": float("nan"), "score_mean": float("nan")}
            else:
                out["windows"][wn] = {
                    "cov_mean": float(cov[mk].mean()),
                    "width_mean": float(w_lam[mk].mean()),
                    "score_mean": float(pb[mk].mean()),
                }
    if return_trajectories:
        out["cov_full"] = cov
        out["w_full"] = w_lam
        out["pb_full"] = pb
    return out


def decompose_lambda_error(
    S_true: np.ndarray,
    S_hat: np.ndarray,
    Omega_true: np.ndarray,
    Omega_hat: np.ndarray,
    mask: np.ndarray,
) -> dict:
    """
    Exact variance identity for e_lam = e_num - e_den:
        Var(e_lam) = Var(e_num) + Var(e_den) - 2 Cov(e_num, e_den).
    Never drops the `-2 Cov` cross term.
    """
    lr_num = np.log(np.maximum(S_true[mask], 1.0)) - np.log(np.maximum(S_hat[mask], 1.0))
    lr_den = np.log(np.maximum(Omega_true[mask], 1.0)) - np.log(np.maximum(Omega_hat[mask], 1.0))
    lr_lam = lr_num - lr_den

    var_num = float(np.var(lr_num))
    var_den = float(np.var(lr_den))
    cov_nd = float(np.mean((lr_num - lr_num.mean()) * (lr_den - lr_den.mean())))
    var_lam = float(np.var(lr_lam))
    corr_nd = float(cov_nd / np.sqrt(max(var_num * var_den, 1e-24)))

    # Assert exact identity Var(e_lam) == Var(e_num) + Var(e_den) - 2 Cov(e_num, e_den)
    assert abs(var_lam - (var_num + var_den - 2.0 * cov_nd)) < 1e-9

    return {
        "n_points": int(mask.sum()),
        "mae_num_log": float(np.mean(np.abs(lr_num))),
        "mae_den_log": float(np.mean(np.abs(lr_den))),
        "mae_lam_log": float(np.mean(np.abs(lr_lam))),
        "p90_num_log": float(np.quantile(lr_num, 0.90)),
        "p90_den_log": float(np.quantile(-lr_den, 0.90)),
        "p90_lam_log": float(np.quantile(lr_lam, 0.90)),
        "var_num": var_num,
        "var_den": var_den,
        "cov_num_den": cov_nd,
        "two_cov": float(2.0 * cov_nd),
        "var_lam_exact": var_lam,
        "corr_num_den": corr_nd,
        "var_ratio_num_to_den": float(var_num / max(var_den, 1e-12)),
        "var_num_over_var_lam": float(var_num / max(var_lam, 1e-12)),
        "cov_cancel_over_var_num": float(2.0 * cov_nd / max(var_num, 1e-12)),
    }

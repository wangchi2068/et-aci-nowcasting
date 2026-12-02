"""
Renewal-ratio Lambda_t propagation (Proposition 5) and exact
numerator-vs-denominator uncertainty/error decomposition.

Given log Lambda_c - log Lambda_hat_c = (log S_c - log S_hat_c) - (log Omega_c - log Omega_hat_c),
quantifies how much of the renewal-ratio forecast error comes from the numerator S_c
versus the partially-observed infectiousness denominator Omega_c.
"""
from __future__ import annotations

import numpy as np


def evaluate_lambda_propagation(
    U_S: np.ndarray,          # (N, T) numerator upper bound (for Static, Delayed, or ET)
    S_true: np.ndarray,       # (N, T)
    S_hat: np.ndarray,        # (N, T)
    Omega_true: np.ndarray,   # (N, T)
    Omega_hat: np.ndarray,    # (N, T)
    sl: slice,
    mask: np.ndarray | None = None,
    alpha: float = 0.10,
) -> dict:
    """Propagate numerator upper bound U_S to U_Lambda = U_S / Omega_hat and score."""
    lam_true = S_true / np.maximum(Omega_true, 1.0)
    lam_hat = S_hat / np.maximum(Omega_hat, 1.0)
    U_lam = U_S / np.maximum(Omega_hat, 1.0)

    cov = (lam_true <= U_lam).astype(np.float64)
    margin = np.maximum(np.log1p(np.maximum(U_lam, 0.0)) - np.log1p(np.maximum(lam_hat, 0.0)), 0.0)
    diff = np.log1p(np.maximum(lam_true, 0.0)) - np.log1p(np.maximum(lam_hat, 0.0) + margin)
    # Use log1p(U_lam) directly for consistency with pinball loss
    diff_u = np.log1p(np.maximum(lam_true, 0.0)) - np.log1p(np.maximum(U_lam, 0.0))
    q = 1.0 - alpha
    pb = np.where(diff_u >= 0.0, q * diff_u, (q - 1.0) * diff_u)

    if mask is None:
        return {
            "cov": cov[:, sl],
            "width": margin[:, sl],
            "score": pb[:, sl],
            "cov_mean": float(cov[:, sl].mean()),
            "width_mean": float(margin[:, sl].mean()),
            "score_mean": float(pb[:, sl].mean()),
            "cov_full": cov,
            "width_full": margin,
            "pb_full": pb,
        }
    return {
        "cov": cov[mask],
        "width": margin[mask],
        "score": pb[mask],
        "cov_mean": float(cov[mask].mean()),
        "width_mean": float(margin[mask].mean()),
        "score_mean": float(pb[mask].mean()),
    }


def decompose_lambda_error(
    S_true: np.ndarray,
    S_hat: np.ndarray,
    Omega_true: np.ndarray,
    Omega_hat: np.ndarray,
    mask: np.ndarray,
) -> dict:
    """
    Exact decomposition of log(Lambda_true / Lambda_hat) = e_num - e_den,
    where e_num = log((S_true+1)/(S_hat+1)), e_den = log((Omega_true+1)/(Omega_hat+1)).
    Reports variance share, MAE share, and 90th-percentile magnitude of numerator vs denominator.
    """
    e_num = np.log1p(np.maximum(S_true[mask], 0.0)) - np.log1p(np.maximum(S_hat[mask], 0.0))
    e_den = np.log1p(np.maximum(Omega_true[mask], 0.0)) - np.log1p(np.maximum(Omega_hat[mask], 0.0))
    e_lam = np.log1p(np.maximum(S_true[mask] / np.maximum(Omega_true[mask], 1.0), 0.0)) - np.log1p(
        np.maximum(S_hat[mask] / np.maximum(Omega_hat[mask], 1.0), 0.0)
    )

    var_num = float(np.var(e_num))
    var_den = float(np.var(e_den))
    cov_nd = float(np.cov(e_num, e_den)[0, 1]) if e_num.size > 1 else 0.0
    corr_nd = float(np.corrcoef(e_num, e_den)[0, 1]) if (var_num > 1e-12 and var_den > 1e-12) else 0.0
    var_tot = var_num + var_den - 2.0 * cov_nd

    # Also compute exact log-ratio residuals (without +1 offset for additive identity)
    lr_num = np.log(np.maximum(S_true[mask], 1.0)) - np.log(np.maximum(S_hat[mask], 1.0))
    lr_den = np.log(np.maximum(Omega_true[mask], 1.0)) - np.log(np.maximum(Omega_hat[mask], 1.0))
    lr_lam = lr_num - lr_den

    return {
        "n_points": int(mask.sum()),
        "mae_num_log": float(np.mean(np.abs(lr_num))),
        "mae_den_log": float(np.mean(np.abs(lr_den))),
        "mae_lam_log": float(np.mean(np.abs(lr_lam))),
        "p90_num_log": float(np.quantile(lr_num, 0.90)),
        "p90_den_log": float(np.quantile(-lr_den, 0.90)),
        "p90_lam_log": float(np.quantile(lr_lam, 0.90)),
        "var_num": float(np.var(lr_num)),
        "var_den": float(np.var(lr_den)),
        "corr_num_den": float(np.corrcoef(lr_num, lr_den)[0, 1]) if (np.var(lr_num) > 1e-12 and np.var(lr_den) > 1e-12) else 0.0,
        "var_ratio_num_to_den": float(np.var(lr_num) / max(np.var(lr_den), 1e-12)),
        "var_num_share_of_sum": float(np.var(lr_num) / max(np.var(lr_num) + np.var(lr_den), 1e-12)),
        "log1p_q90_num": float(np.quantile(e_num, 0.90)),
        "log1p_q90_lam": float(np.quantile(e_lam, 0.90)),
    }

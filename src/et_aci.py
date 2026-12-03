"""
Core Early-Trigger Reconciled Adaptive Conformal Inference (ET-ACI) engine:
  1. Single-step-size one-sided `run_one_sided_conformal` (`Static`, `Delayed-ACI`, `ET-ACI`)
  2. Quantile-space multi-expert exponential-weights mixture `run_dtaci_conformal`
     (`Delayed-DtACI` vs `ET-DtACI`, adapted in quantile space from Gibbs & Candès 2024)
  3. Causal online Nested-CV step-size selector `run_nested_cv_conformal`
  4. Two-sided floor-aware `run_two_sided_conformal` (sensitivity analysis)

Guarantees:
  - Single daily clipping projection matching Eq. (4) verbatim
  - Exact separation of causal horizon-H observed feedback (`y_final`) from optional
    retrospective finalized evaluation truth (`y_eval`)
  - Exact `early_applied` tracking for boundary-safe negative-revision reconciliation
  - Empirical Proposition 1 boundary diagnostics and original-scale + log1p Pinball scoring
"""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np

ALPHA_DEFAULT = 0.10
Q_MIN_DEFAULT = -0.25
Q_MAX_DEFAULT = 3.00
EXPERT_ETAS_DEFAULT = (0.01, 0.03, 0.07, 0.15, 0.30, 0.60)


def certification_identity(F_d: np.ndarray, s_grid: Sequence[float]) -> np.ndarray:
    """Lemma 1: tau(s) = min{d in 0..D : F_d > 1/s} (or D if empty)."""
    F = np.asarray(F_d, dtype=np.float64)
    D = len(F) - 1
    out = np.empty(len(s_grid), dtype=np.int64)
    for i, s in enumerate(s_grid):
        thr = 1.0 / max(float(s), 1e-12)
        idx = np.where(F > thr)[0]
        out[i] = int(idx[0]) if idx.size > 0 else D
    return out


def pinball_loss(y_true: np.ndarray, U: np.ndarray, alpha: float = ALPHA_DEFAULT) -> np.ndarray:
    """Proper (1 - alpha) quantile Pinball loss in log1p space (lower is better)."""
    yt = np.log1p(np.maximum(y_true, 0.0))
    ut = np.log1p(np.maximum(U, 0.0))
    diff = yt - ut
    q = 1.0 - alpha
    return np.where(diff >= 0.0, q * diff, (q - 1.0) * diff)


def pinball_loss_raw(y_true: np.ndarray, U: np.ndarray, alpha: float = ALPHA_DEFAULT) -> np.ndarray:
    """Proper (1 - alpha) quantile Pinball loss on original count scale (lower is better)."""
    yt = np.maximum(y_true, 0.0)
    ut = np.maximum(U, 0.0)
    diff = yt - ut
    q = 1.0 - alpha
    return np.where(diff >= 0.0, q * diff, (q - 1.0) * diff)


def _interval_score(L: np.ndarray, U: np.ndarray, y_true: np.ndarray, alpha: float = ALPHA_DEFAULT) -> np.ndarray:
    yt = np.log1p(np.maximum(y_true, 0.0))
    lt = np.log1p(np.maximum(L, 0.0))
    ut = np.log1p(np.maximum(U, 0.0))
    return (ut - lt) + (2.0 / alpha) * np.maximum(lt - yt, 0.0) + (2.0 / alpha) * np.maximum(yt - ut, 0.0)


def _summarize_one_sided(
    qU_traj: np.ndarray,
    y_score: np.ndarray,
    log_nhat: np.ndarray,
    sl: slice,
    alpha: float,
    window_masks: Dict[str, np.ndarray] | None = None,
    return_trajectories: bool = False,
) -> dict:
    U = np.expm1(log_nhat + qU_traj)
    cov = (y_score <= U).astype(np.float64)
    pb = pinball_loss(y_score, U, alpha=alpha)
    pb_raw = pinball_loss_raw(y_score, U, alpha=alpha)
    q_slice = qU_traj[:, sl]
    margin_sd = float(np.mean(np.std(q_slice, axis=1)))
    out = {
        "overall": {
            "cov": cov[:, sl],
            "width": q_slice,
            "score": pb[:, sl],
            "score_raw": pb_raw[:, sl],
            "cov_mean": float(cov[:, sl].mean()),
            "width_mean": float(q_slice.mean()),
            "score_mean": float(pb[:, sl].mean()),
            "score_raw_mean": float(pb_raw[:, sl].mean()),
            "margin_sd": margin_sd,
        },
        "windows": {},
    }
    if window_masks:
        for wn, mk in window_masks.items():
            if int(mk.sum()) == 0:
                out["windows"][wn] = {
                    "cov": np.empty(0), "width": np.empty(0), "score": np.empty(0), "score_raw": np.empty(0),
                    "cov_mean": float("nan"), "width_mean": float("nan"), "score_mean": float("nan"),
                    "score_raw_mean": float("nan"), "margin_sd": float("nan"), "n_points": 0,
                }
            else:
                out["windows"][wn] = {
                    "cov": cov[mk],
                    "width": qU_traj[mk],
                    "score": pb[mk],
                    "score_raw": pb_raw[mk],
                    "cov_mean": float(cov[mk].mean()),
                    "width_mean": float(qU_traj[mk].mean()),
                    "score_mean": float(pb[mk].mean()),
                    "score_raw_mean": float(pb_raw[mk].mean()),
                    "margin_sd": float(qU_traj[mk].std()),
                    "n_points": int(mk.sum()),
                }
    if return_trajectories:
        out["qU_traj"] = qU_traj
        out["U_traj"] = U
        out["cov_full"] = cov
        out["pb_full"] = pb
        out["pb_raw_full"] = pb_raw
    return out


def _run_expert_trajectories(
    partial_cum: np.ndarray,
    y_obs_H: np.ndarray,
    log_nhat: np.ndarray,
    q0_U: float,
    H: int,
    eval_start: int,
    eval_end: int,
    eta_f: float,
    mode: str,  # "delayed" | "et"
    alpha: float,
    q_min: float,
    q_max: float,
    run_start: int | None = None,
    allow_negative_revisions: bool = False,
    reconcile_false_triggers: bool = True,
    max_trigger_lag: int | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """
    Run one causal expert trajectory using strictly lag-H observed outcomes `y_obs_H`
    and a single daily clipping projection matching Eq. (4) verbatim.
    """
    rs = eval_start if run_start is None else int(run_start)
    assert rs <= eval_start
    max_early_k = (H - 1) if max_trigger_lag is None else min(int(max_trigger_lag), H - 1)
    N, T, _ = partial_cum.shape
    T_eval = max(eval_end - eval_start, 1)
    sl = slice(eval_start, eval_end)
    qU = np.full((N, T), q0_U, dtype=np.float64)
    cU = np.full(N, q0_U, dtype=np.float64)
    tauU = np.full((N, T), H, dtype=np.int64)
    diag = {
        "n_early_triggers": 0,
        "n_false_early_triggers": 0,
        "false_trigger_rate": 0.0,
        "hit_min_rate": 0.0,
        "hit_max_rate": 0.0,
        "n_clipped_days_mean": 0.0,
        "sum_abs_clip_slack_mean": 0.0,
        "realized_endpoint_diff_mean": 0.0,
        "prop1_worst_bound": float((q_max - q_min) / (eta_f * T_eval) + (2 * H + 1) / T_eval) if eta_f > 0 else None,
        "prop1_realized_bound": None,
    }

    if mode == "delayed":
        eU = np.zeros((N, T), dtype=np.float64)
        for c in range(rs, eval_end):
            qU[:, c] = cU
            Uc = np.expm1(log_nhat[:, c] + cU)
            eU[:, c] = (y_obs_H[:, c] > Uc).astype(np.float64)
            ts = c - H
            if ts >= rs and eta_f > 0.0:
                cU = np.clip(cU + eta_f * (eU[:, ts] - alpha), q_min, q_max)
        q_sl = qU[:, sl]
        diag["hit_min_rate"] = float((q_sl <= q_min + 1e-9).mean())
        diag["hit_max_rate"] = float((q_sl >= q_max - 1e-9).mean())
        return qU, tauU, diag

    U_iss = np.zeros((N, T), dtype=np.float64)
    settled = np.zeros((N, T), dtype=bool)
    early_trig = np.zeros((N, T), dtype=bool)
    early_applied = np.zeros((N, T), dtype=np.float64)
    settle_cnt = np.zeros((N, T), dtype=np.int64)
    n_early_eval = 0
    n_false_eval = 0
    n_unreconciled_eval = 0
    clip_days_eval = np.zeros(N, dtype=np.float64)
    clip_slack_eval = np.zeros(N, dtype=np.float64)
    q_end_eval = cU.copy()

    for c in range(rs, eval_end + H):
        if c < eval_end:
            qU[:, c] = cU
            U_iss[:, c] = np.expm1(log_nhat[:, c] + cU)

        cU_prev = cU.copy()
        raw_net_sum = np.zeros(N, dtype=np.float64)
        day_early: list[tuple[int, np.ndarray, np.ndarray]] = []
        false_day_mask = np.zeros(N, dtype=bool)

        for t in range(max(rs, c - H), min(eval_end - 1, c) + 1):
            k = c - t
            yk = partial_cum[:, t, k]
            allow_early_here = (k <= max_early_k) and (k < H)
            trig = (~settled[:, t]) & (((yk > U_iss[:, t]) & allow_early_here) | (k == H))
            if np.any(trig):
                if k < H:
                    if not allow_negative_revisions:
                        assert np.all(y_obs_H[trig, t] > U_iss[trig, t] - 1e-9)
                    early_trig[trig, t] = True
                eu = np.where(k < H, 1.0, (y_obs_H[:, t] > U_iss[:, t]).astype(np.float64))
                settled[trig, t] = True
                settle_cnt[trig, t] += 1
                tauU[trig, t] = k
                upd = np.where(trig, eta_f * (eu - alpha), 0.0)
                raw_net_sum += upd
                if k < H:
                    day_early.append((t, trig.copy(), upd.copy()))
                    if eval_start <= t < eval_end:
                        n_early_eval += int(trig.sum())

            if k == H and allow_negative_revisions:
                false_t = early_trig[:, t] & (y_obs_H[:, t] <= U_iss[:, t])
                if np.any(false_t):
                    false_day_mask |= false_t
                    if eval_start <= t < eval_end:
                        n_false_eval += int(false_t.sum())
                    if reconcile_false_triggers and eta_f > 0.0:
                        raw_net_sum -= np.where(false_t, early_applied[:, t] + eta_f * alpha, 0.0)
                    elif eval_start <= t < eval_end:
                        n_unreconciled_eval += int(false_t.sum())

        if eta_f > 0.0:
            unclipped_next = cU_prev + raw_net_sum
            cU = np.clip(unclipped_next, q_min, q_max)
            slack = cU - unclipped_next
            if eval_start <= c < eval_end:
                clipped_here = np.abs(slack) > 1e-12
                clip_days_eval += clipped_here.astype(np.float64)
                clip_slack_eval += np.abs(slack)
            if day_early:
                actual_shift = cU - cU_prev
                tot_early = np.zeros(N, dtype=np.float64)
                for _, _, up in day_early:
                    tot_early += up
                scale = np.where(
                    tot_early > 1e-12,
                    np.clip(actual_shift / np.maximum(tot_early, 1e-12), 0.0, 1.0),
                    1.0,
                )
                for t_e, trg_e, up_e in day_early:
                    early_applied[trg_e, t_e] = (up_e * scale)[trg_e]
        if c == eval_end - 1:
            q_end_eval = cU.copy()

    assert np.all(settle_cnt[:, sl] == 1), "Accounting violation in ET expert"
    q_sl = qU[:, sl]
    ep_diff = float(np.mean(np.abs(q_end_eval - qU[:, eval_start])))
    slack_mean = float(np.mean(clip_slack_eval))
    n_false_net = float(n_unreconciled_eval / max(N, 1)) if not reconcile_false_triggers else 0.0
    diag["n_early_triggers"] = int(n_early_eval)
    diag["n_false_early_triggers"] = int(n_false_eval)
    diag["false_trigger_rate"] = float(n_false_eval / max(n_early_eval, 1))
    diag["hit_min_rate"] = float((q_sl <= q_min + 1e-9).mean())
    diag["hit_max_rate"] = float((q_sl >= q_max - 1e-9).mean())
    diag["n_clipped_days_mean"] = float(np.mean(clip_days_eval))
    diag["sum_abs_clip_slack_mean"] = slack_mean
    diag["realized_endpoint_diff_mean"] = ep_diff
    if eta_f > 0.0:
        diag["prop1_realized_bound"] = float(
            (ep_diff + slack_mean) / (eta_f * T_eval) + (H + n_false_net) / T_eval
        )
    return qU, tauU, diag


def run_one_sided_conformal(
    partial_cum: np.ndarray,
    y_final: np.ndarray,
    n_hat: np.ndarray,
    H: int,
    cal_start: int,
    cal_end: int,
    eval_start: int,
    eval_end: int,
    etas: Sequence[float],
    window_masks: Dict[str, np.ndarray] | None = None,
    alpha: float = ALPHA_DEFAULT,
    q_min: float = Q_MIN_DEFAULT,
    q_max: float = Q_MAX_DEFAULT,
    return_trajectories: bool = False,
    run_start: int | None = None,
    allow_negative_revisions: bool = False,
    reconcile_false_triggers: bool = True,
    y_eval: np.ndarray | None = None,
    max_trigger_lag: int | None = None,
) -> dict:
    """
    Run Static, Delayed-ACI, and ET-ACI across `etas`.
    `y_final` must be strictly causal horizon-H observable counts; optional `y_eval`
    is used solely for out-of-sample scoring (e.g., 26w Dengue truth vs 8w updates).
    """
    N, T, Hp1 = partial_cum.shape
    assert Hp1 - 1 == H
    assert eval_end + H <= T
    if not allow_negative_revisions:
        assert np.all(partial_cum[:, eval_start:eval_end, :-1] <= partial_cum[:, eval_start:eval_end, 1:] + 1e-9)
        assert np.all(partial_cum[:, eval_start:eval_end, -1] <= y_final[:, eval_start:eval_end] + 1e-6)

    y_score = y_final if y_eval is None else y_eval
    res_cal = np.log1p(np.maximum(y_final[:, cal_start:cal_end], 0.0)) - np.log1p(
        np.maximum(n_hat[:, cal_start:cal_end], 0.0)
    )
    q0_U = float(np.clip(max(float(np.quantile(res_cal, 1.0 - alpha)), 0.03), q_min, q_max))
    log_nhat = np.log1p(np.maximum(n_hat, 0.0))
    sl = slice(eval_start, eval_end)

    res: dict = {"q0_U": q0_U, "etas": list(etas), "Delayed-ACI": {}, "ET-ACI": {}}
    qU_stat = np.full((N, T), q0_U, dtype=np.float64)
    res["Static"] = _summarize_one_sided(
        qU_stat, y_score, log_nhat, sl, alpha, window_masks, return_trajectories
    )
    U_s = np.expm1(log_nhat + qU_stat)
    tauU_s = np.full((N, T), H, dtype=np.int64)
    for k in range(H + 1):
        hit = (partial_cum[:, :, k] > U_s) & (tauU_s == H)
        tauU_s[hit] = k
    res["Static"]["tauU"] = tauU_s
    res["Static"]["errU"] = y_score > U_s
    res["Static"]["overshoot_s"] = (y_score + 1.0) / np.maximum(U_s + 1.0, 1.0)

    for eta in etas:
        ef = float(eta)
        qU_d, _, diag_d = _run_expert_trajectories(
            partial_cum, y_final, log_nhat, q0_U, H, eval_start, eval_end, ef,
            "delayed", alpha, q_min, q_max, run_start=run_start,
            allow_negative_revisions=allow_negative_revisions,
            reconcile_false_triggers=reconcile_false_triggers,
            max_trigger_lag=max_trigger_lag,
        )
        del_out = _summarize_one_sided(qU_d, y_score, log_nhat, sl, alpha, window_masks, return_trajectories)
        del_out["diag"] = diag_d
        res["Delayed-ACI"][ef] = del_out

        qU_e, tauU_e, diag_e = _run_expert_trajectories(
            partial_cum, y_final, log_nhat, q0_U, H, eval_start, eval_end, ef,
            "et", alpha, q_min, q_max, run_start=run_start,
            allow_negative_revisions=allow_negative_revisions,
            reconcile_false_triggers=reconcile_false_triggers,
            max_trigger_lag=max_trigger_lag,
        )
        et_out = _summarize_one_sided(qU_e, y_score, log_nhat, sl, alpha, window_masks, return_trajectories)
        et_out["tauU"] = tauU_e
        et_out["diag"] = diag_e
        res["ET-ACI"][ef] = et_out

    return res


def run_dtaci_conformal(
    partial_cum: np.ndarray,
    y_final: np.ndarray,
    n_hat: np.ndarray,
    H: int,
    cal_start: int,
    cal_end: int,
    eval_start: int,
    eval_end: int,
    window_masks: Dict[str, np.ndarray] | None = None,
    expert_etas: Sequence[float] = EXPERT_ETAS_DEFAULT,
    lr_w: float = 2.0,
    sigma_mix: float = 0.02,
    alpha: float = ALPHA_DEFAULT,
    q_min: float = Q_MIN_DEFAULT,
    q_max: float = Q_MAX_DEFAULT,
    return_trajectories: bool = False,
    run_start: int | None = None,
    allow_negative_revisions: bool = False,
    reconcile_false_triggers: bool = True,
    y_eval: np.ndarray | None = None,
    max_trigger_lag: int | None = None,
) -> dict:
    """
    Quantile-space exponential-weights multi-expert mixture updating weights causally
    on lag-H Pinball losses of `y_final` (adapted in q-space from Gibbs & Candès 2024).
    """
    rs = eval_start if run_start is None else int(run_start)
    N, T, Hp1 = partial_cum.shape
    assert Hp1 - 1 == H
    assert eval_end + H <= T

    y_score = y_final if y_eval is None else y_eval
    res_cal = np.log1p(np.maximum(y_final[:, cal_start:cal_end], 0.0)) - np.log1p(
        np.maximum(n_hat[:, cal_start:cal_end], 0.0)
    )
    q0_U = float(np.clip(max(float(np.quantile(res_cal, 1.0 - alpha)), 0.03), q_min, q_max))
    log_nhat = np.log1p(np.maximum(n_hat, 0.0))
    sl = slice(eval_start, eval_end)
    K = len(expert_etas)

    def aggregate_experts(mode: str) -> dict:
        q_exps = np.stack([
            _run_expert_trajectories(
                partial_cum, y_final, log_nhat, q0_U, H, eval_start, eval_end, float(eta),
                mode, alpha, q_min, q_max, run_start=rs,
                allow_negative_revisions=allow_negative_revisions,
                reconcile_false_triggers=reconcile_false_triggers,
            )[0]
            for eta in expert_etas
        ], axis=0)

        U_exps = np.expm1(log_nhat[None, :, :] + q_exps)
        loss_exps = pinball_loss(y_final[None, :, :], U_exps, alpha=alpha)  # causal lag-H loss!

        w = np.full((K, N), 1.0 / K, dtype=np.float64)
        q_mix = np.full((N, T), q0_U, dtype=np.float64)
        for c in range(rs, eval_end):
            q_mix[:, c] = np.sum(w * q_exps[:, :, c], axis=0)
            ts = c - H
            if ts >= rs:
                losses = np.clip(loss_exps[:, :, ts], 0.0, 2.0)
                losses = losses - np.min(losses, axis=0, keepdims=True)
                w_bar = w * np.exp(-lr_w * losses)
                w_bar /= np.maximum(np.sum(w_bar, axis=0, keepdims=True), 1e-12)
                w = (1.0 - sigma_mix) * w_bar + sigma_mix * (1.0 / K)

        out = _summarize_one_sided(q_mix, y_score, log_nhat, sl, alpha, window_masks, return_trajectories)
        out["final_weights_mean"] = w.mean(axis=1).tolist()
        return out

    return {
        "q0_U": q0_U,
        "expert_etas": list(expert_etas),
        "Delayed-DtACI": aggregate_experts("delayed"),
        "ET-DtACI": aggregate_experts("et"),
    }


def run_nested_cv_conformal(
    partial_cum: np.ndarray,
    y_final: np.ndarray,
    n_hat: np.ndarray,
    H: int,
    cal_start: int,
    cal_end: int,
    eval_start: int,
    eval_end: int,
    window_masks: Dict[str, np.ndarray] | None = None,
    expert_etas: Sequence[float] = (0.01, 0.02, 0.05, 0.10, 0.15, 0.25),
    alpha: float = ALPHA_DEFAULT,
    q_min: float = Q_MIN_DEFAULT,
    q_max: float = Q_MAX_DEFAULT,
    return_trajectories: bool = False,
    run_start: int | None = None,
    allow_negative_revisions: bool = False,
    y_eval: np.ndarray | None = None,
) -> dict:
    """Causal forward nested CV selecting minimum trailing matured Pinball loss."""
    rs = eval_start if run_start is None else int(run_start)
    N, T, Hp1 = partial_cum.shape
    assert Hp1 - 1 == H and eval_end + H <= T

    y_score = y_final if y_eval is None else y_eval
    res_cal = np.log1p(np.maximum(y_final[:, cal_start:cal_end], 0.0)) - np.log1p(
        np.maximum(n_hat[:, cal_start:cal_end], 0.0)
    )
    q0_U = float(np.clip(max(float(np.quantile(res_cal, 1.0 - alpha)), 0.03), q_min, q_max))
    log_nhat = np.log1p(np.maximum(n_hat, 0.0))
    sl = slice(eval_start, eval_end)
    K = len(expert_etas)

    def select_online(mode: str) -> dict:
        q_exps = np.stack([
            _run_expert_trajectories(
                partial_cum, y_final, log_nhat, q0_U, H, eval_start, eval_end, float(eta),
                mode, alpha, q_min, q_max, run_start=rs,
                allow_negative_revisions=allow_negative_revisions,
            )[0]
            for eta in expert_etas
        ], axis=0)
        U_exps = np.expm1(log_nhat[None, :, :] + q_exps)
        loss_exps = pinball_loss(y_final[None, :, :], U_exps, alpha=alpha)

        cum_loss = np.zeros((K, N), dtype=np.float64)
        q_sel = np.full((N, T), q0_U, dtype=np.float64)
        warm_idx = min(2, K - 1)  # default 0.05 before first matured window
        sel_idx = np.full((N, T), warm_idx, dtype=np.int64)
        row_idx = np.arange(N)

        for c in range(rs, eval_end):
            # Round to 12 decimals so BLAS/NumPy ULP ties never alter argmin deterministically.
            chosen = np.argmin(np.round(cum_loss, 12), axis=0) if (c - H >= rs + 7) else np.full(N, warm_idx, dtype=np.int64)
            q_sel[:, c] = q_exps[chosen, row_idx, c]
            sel_idx[:, c] = chosen
            ts = c - H
            if ts >= rs:
                cum_loss += loss_exps[:, :, ts]

        out = _summarize_one_sided(q_sel, y_score, log_nhat, sl, alpha, window_masks, return_trajectories=return_trajectories)
        out["selected_eta_mean"] = float(np.asarray(expert_etas)[sel_idx[:, sl]].mean())
        return out

    return {
        "candidate_etas": list(expert_etas),
        "Delayed-NestedCV": select_online("delayed"),
        "ET-NestedCV": select_online("et"),
    }


def run_two_sided_conformal(
    partial_cum: np.ndarray,
    y_final: np.ndarray,
    n_hat: np.ndarray,
    H: int,
    cal_start: int,
    cal_end: int,
    eval_start: int,
    eval_end: int,
    etas: Sequence[float],
    window_masks: Dict[str, np.ndarray] | None = None,
    alpha: float = ALPHA_DEFAULT,
    q_min: float = Q_MIN_DEFAULT,
    q_max: float = Q_MAX_DEFAULT,
    y_eval: np.ndarray | None = None,
) -> dict:
    """Two-sided 90% prediction bands (alpha_U = alpha_L = alpha / 2) with single daily projection."""
    N, T, Hp1 = partial_cum.shape
    assert Hp1 - 1 == H
    assert eval_end + H <= T

    y_score = y_final if y_eval is None else y_eval
    res_cal = np.log1p(np.maximum(y_final[:, cal_start:cal_end], 0.0)) - np.log1p(
        np.maximum(n_hat[:, cal_start:cal_end], 0.0)
    )
    a_u = alpha / 2.0
    a_l = alpha / 2.0
    q0_U = float(np.clip(max(float(np.quantile(res_cal, 1.0 - a_u)), 0.03), q_min, q_max))
    q0_L = float(np.clip(max(float(-np.quantile(res_cal, a_l)), 0.03), 0.02, q_max))
    log_nhat = np.log1p(np.maximum(n_hat, 0.0))
    y0 = partial_cum[:, :, 0]
    sl = slice(eval_start, eval_end)

    def summ_2s(qU_tr: np.ndarray, qL_tr: np.ndarray) -> dict:
        U = np.expm1(log_nhat + qU_tr)
        L = np.minimum(np.maximum(y0, np.expm1(log_nhat - qL_tr)), U)
        cov = ((y_score >= L) & (y_score <= U)).astype(np.float64)
        w2 = np.log1p(np.maximum(U, 0.0)) - np.log1p(np.maximum(L, 0.0))
        is90 = _interval_score(L, U, y_score, alpha=alpha)
        out = {
            "overall": {"cov_mean": float(cov[:, sl].mean()), "width_mean": float(w2[:, sl].mean()),
                        "qU_mean": float(qU_tr[:, sl].mean()), "score_mean": float(is90[:, sl].mean())},
            "windows": {},
        }
        if window_masks:
            for wn, mk in window_masks.items():
                out["windows"][wn] = {
                    "cov_mean": float(cov[mk].mean()), "width_mean": float(w2[mk].mean()),
                    "qU_mean": float(qU_tr[mk].mean()), "score_mean": float(is90[mk].mean()),
                }
        return out

    res: dict = {"q0_U": q0_U, "q0_L": q0_L, "Delayed-ACI": {}, "ET-ACI": {}}
    res["Static"] = summ_2s(np.full((N, T), q0_U), np.full((N, T), q0_L))

    for eta in etas:
        ef = float(eta)
        qU_d, qL_d = np.full((N, T), q0_U), np.full((N, T), q0_L)
        cU, cL = np.full(N, q0_U), np.full(N, q0_L)
        eU_d, eL_d = np.zeros((N, T)), np.zeros((N, T))
        for c in range(eval_start, eval_end):
            qU_d[:, c], qL_d[:, c] = cU, cL
            Uc = np.expm1(log_nhat[:, c] + cU)
            Lc = np.minimum(np.maximum(y0[:, c], np.expm1(log_nhat[:, c] - cL)), Uc)
            eU_d[:, c] = (y_final[:, c] > Uc).astype(np.float64)
            eL_d[:, c] = (y_final[:, c] < Lc).astype(np.float64)
            ts = c - H
            if ts >= eval_start and ef > 0.0:
                cU = np.clip(cU + ef * (eU_d[:, ts] - a_u), q_min, q_max)
                cL = np.clip(cL + ef * (eL_d[:, ts] - a_l), 0.02, q_max)
        res["Delayed-ACI"][ef] = summ_2s(qU_d, qL_d)

        qU_e, qL_e = np.full((N, T), q0_U), np.full((N, T), q0_L)
        cU, cL = np.full(N, q0_U), np.full(N, q0_L)
        U_iss, L_iss = np.zeros((N, T)), np.zeros((N, T))
        sU, sL = np.zeros((N, T), dtype=bool), np.zeros((N, T), dtype=bool)
        cntU, cntL = np.zeros((N, T), dtype=np.int64), np.zeros((N, T), dtype=np.int64)
        for c in range(eval_start, eval_end + H):
            if c < eval_end:
                qU_e[:, c], qL_e[:, c] = cU, cL
                Uc = np.expm1(log_nhat[:, c] + cU)
                U_iss[:, c] = Uc
                L_iss[:, c] = np.minimum(np.maximum(y0[:, c], np.expm1(log_nhat[:, c] - cL)), Uc)
            net_u = np.zeros(N, dtype=np.float64)
            net_l = np.zeros(N, dtype=np.float64)
            for t in range(max(eval_start, c - H), min(eval_end - 1, c) + 1):
                k = c - t
                yk = partial_cum[:, t, k]
                trigU = (~sU[:, t]) & ((yk > U_iss[:, t]) | (k == H))
                if np.any(trigU):
                    eu = np.where(k < H, 1.0, (y_final[:, t] > U_iss[:, t]).astype(np.float64))
                    sU[trigU, t] = True
                    cntU[trigU, t] += 1
                    net_u += np.where(trigU, ef * (eu - a_u), 0.0)
                trigL = (~sL[:, t]) & ((yk >= L_iss[:, t]) | (k == H))
                if np.any(trigL):
                    el = np.where(k < H, 0.0, (y_final[:, t] < L_iss[:, t]).astype(np.float64))
                    sL[trigL, t] = True
                    cntL[trigL, t] += 1
                    net_l += np.where(trigL, ef * (el - a_l), 0.0)
            if ef > 0.0:
                cU = np.clip(cU + net_u, q_min, q_max)
                cL = np.clip(cL + net_l, 0.02, q_max)
        assert np.all(cntU[:, sl] == 1) and np.all(cntL[:, sl] == 1)
        res["ET-ACI"][ef] = summ_2s(qU_e, qL_e)

    return res

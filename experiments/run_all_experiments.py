#!/usr/bin/env python3
"""
Run all formal experiments for the ET-ACI methodology paper (standalone, reads only `data/`):
  Suite 1: Continuous 1,334d Real German RKI across 3 Panels (All 16 States 00+, National DE 00+,
           DE 6 Age Strata) & 3 Base Families (CL-7d, B1-CL-7d, B5-NPE), evaluating Static,
           Delayed-ACI, ET-ACI, parameter-free Delayed-DtACI vs ET-DtACI, and Two-Sided 90%.
  Suite 2: Shift vs. Withholding Dichotomy on isolated real-RKI (N=160) & standalone v2 suite (N=100).
  Suite 3: Proposition 4 Step-Size Stability Region (linear Schur boundary vs ET damping).
  Suite 4: Proposition 5 Lambda_t Numerator/Denominator Decomposition & Lemma 1 tau(s).

Writes `results/etaci_formal_results.json`, 8 LaTeX tables (`paper/tables/table_*.tex`),
and 4 figures (`paper/figures/fig_01..04.{png,pdf}`).
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

EXP_DIR = os.path.dirname(os.path.abspath(__file__))
PROJ_DIR = os.path.dirname(EXP_DIR)

sys.path.insert(0, os.path.join(PROJ_DIR, "src"))
from et_aci import (  # noqa: E402
    certification_identity,
    pinball_loss,
    run_dtaci_conformal,
    run_one_sided_conformal,
    run_two_sided_conformal,
)
from lambda_prop import decompose_lambda_error, evaluate_lambda_propagation  # noqa: E402
from rki_data import DELAY_MAX, build_7d_nowcasts, inject_shock, load_rki_continuous  # noqa: E402
from stats_bootstrap import block_bootstrap_pair, pareto_hull_and_halfwidth  # noqa: E402

DATA_DIR = os.path.join(PROJ_DIR, "data")
RES_DIR = os.path.join(PROJ_DIR, "results")
TAB_DIR = os.path.join(PROJ_DIR, "paper", "tables")
FIG_DIR = os.path.join(PROJ_DIR, "paper", "figures")

ETA_GRID = [0.0, 0.01, 0.02, 0.04, 0.07, 0.12, 0.20, 0.32, 0.50, 0.75, 1.10]
DENSE_ETAS = [0.0, 0.005, 0.01, 0.02, 0.035, 0.05, 0.073, 0.10, 0.14, 0.20, 0.28, 0.40, 0.55, 0.75, 1.00, 1.20]


def _curve_points(method_dict: dict, etas: List[float], win_key: str | None) -> List[dict]:
    pts = []
    for e in etas:
        blk = method_dict[float(e)]
        sl = blk["overall"] if win_key is None else blk["windows"][win_key]
        pts.append({
            "eta": float(e),
            "cov": float(sl["cov_mean"]),
            "width": float(sl["width_mean"]),
            "score": float(sl["score_mean"]),
            "margin_sd": float(sl["margin_sd"]),
        })
    return pts


# ---------------------------------------------------------------------------
# Suite 1: Continuous Real RKI (16 States, DE, 6 Age Strata, & B5-NPE + DtACI)
# ---------------------------------------------------------------------------
def _eval_panel_run(
    pc: np.ndarray,
    st: np.ndarray,
    sh: np.ndarray,
    ot: np.ndarray | None,
    oh: np.ndarray | None,
    cal_start: int,
    eval_start: int,
    eval_end: int,
    include_twosided: bool = False,
) -> tuple[dict, dict]:
    N_l, T = st.shape
    sl = slice(eval_start, eval_end)

    # Pre-registered selection: top 10% non-overlapping 14d blocks strictly by Static error rate
    res_cal = np.log1p(st[:, cal_start : eval_start - DELAY_MAX]) - np.log1p(
        np.maximum(sh[:, cal_start : eval_start - DELAY_MAX], 0.0)
    )
    q0_tmp = max(float(np.quantile(res_cal, 0.90)), 0.03)
    errU_tmp = st > np.expm1(np.log1p(np.maximum(sh, 0.0)) + q0_tmp)
    w_mask = np.zeros((N_l, T), dtype=bool)
    for i in range(N_l):
        blocks = [
            (float(errU_tmp[i, s0 : s0 + 14].mean()), s0)
            for s0 in range(eval_start, eval_end - 14, 14)
        ]
        blocks.sort(reverse=True)
        for _, s0 in blocks[:8]:
            w_mask[i, s0 : s0 + 14] = True

    res = run_one_sided_conformal(
        pc, st, sh, H=DELAY_MAX, cal_start=cal_start, cal_end=eval_start - DELAY_MAX,
        eval_start=eval_start, eval_end=eval_end, etas=ETA_GRID,
        window_masks={"worst_waves": w_mask}, return_trajectories=True,
    )
    dt_res = run_dtaci_conformal(
        pc, st, sh, H=DELAY_MAX, cal_start=cal_start, cal_end=eval_start - DELAY_MAX,
        eval_start=eval_start, eval_end=eval_end, window_masks={"worst_waves": w_mask},
        return_trajectories=True,
    )

    d_pts_ww = _curve_points(res["Delayed-ACI"], ETA_GRID, "worst_waves")
    e_pts_ww = _curve_points(res["ET-ACI"], ETA_GRID, "worst_waves")
    par_ww = pareto_hull_and_halfwidth(d_pts_ww, e_pts_ww, nominal=0.90)

    d_pts_ov = _curve_points(res["Delayed-ACI"], ETA_GRID, None)
    e_pts_ov = _curve_points(res["ET-ACI"], ETA_GRID, None)
    par_ov = pareto_hull_and_halfwidth(d_pts_ov, e_pts_ov, nominal=0.90)

    eta_dp = par_ww["delayed_peak"]["eta"]
    w_dp = par_ww["delayed_peak"]["width"]
    cands_mw = [p for p in e_pts_ww if p["width"] <= w_dp + 0.02]
    eta_mw = max(cands_mw, key=lambda r: r["cov"])["eta"] if cands_mw else eta_dp

    bb_mw = block_bootstrap_pair(
        res["ET-ACI"][eta_mw]["cov_full"][:, sl], res["Delayed-ACI"][eta_dp]["cov_full"][:, sl],
        res["ET-ACI"][eta_mw]["qU_traj"][:, sl], res["Delayed-ACI"][eta_dp]["qU_traj"][:, sl],
        res["ET-ACI"][eta_mw]["pb_full"][:, sl], res["Delayed-ACI"][eta_dp]["pb_full"][:, sl],
        block_len=28, active_mask=w_mask[:, sl],
    )
    bb_dt_ww = block_bootstrap_pair(
        dt_res["ET-DtACI"]["cov_full"][:, sl], dt_res["Delayed-DtACI"]["cov_full"][:, sl],
        dt_res["ET-DtACI"]["qU_traj"][:, sl], dt_res["Delayed-DtACI"]["qU_traj"][:, sl],
        dt_res["ET-DtACI"]["pb_full"][:, sl], dt_res["Delayed-DtACI"]["pb_full"][:, sl],
        block_len=28, active_mask=w_mask[:, sl],
    )
    bb_dt_ov = block_bootstrap_pair(
        dt_res["ET-DtACI"]["cov_full"][:, sl], dt_res["Delayed-DtACI"]["cov_full"][:, sl],
        dt_res["ET-DtACI"]["qU_traj"][:, sl], dt_res["Delayed-DtACI"]["qU_traj"][:, sl],
        dt_res["ET-DtACI"]["pb_full"][:, sl], dt_res["Delayed-DtACI"]["pb_full"][:, sl],
        block_len=28, active_mask=None,
    )

    err_m = res["Static"]["errU"] & w_mask
    tau_e = res["Static"]["tauU"][err_m]
    s_e = res["Static"]["overshoot_s"][err_m]

    entry = {
        "q0_U": res["q0_U"],
        "static_overall": {k: res["Static"]["overall"][k] for k in ("cov_mean", "width_mean", "score_mean")},
        "static_worst_waves": {k: res["Static"]["windows"]["worst_waves"][k] for k in ("cov_mean", "width_mean", "score_mean")},
        "diag_worst_waves": {
            "n_errU": int(err_m.sum()),
            "tauU_med": float(np.median(tau_e)) if tau_e.size else None,
            "tauU_iqr": [float(np.quantile(tau_e, 0.25)), float(np.quantile(tau_e, 0.75))] if tau_e.size else None,
            "frac_le_7d": float(np.mean(tau_e <= 7)) if tau_e.size else None,
            "s_med": float(np.median(s_e)) if s_e.size else None,
        },
        "overall": par_ov,
        "worst_waves": par_ww,
        "bb_worst_waves_matched": bb_mw,
        "dtaci": {
            "delayed_overall": {k: dt_res["Delayed-DtACI"]["overall"][k] for k in ("cov_mean", "width_mean", "score_mean", "margin_sd")},
            "et_overall": {k: dt_res["ET-DtACI"]["overall"][k] for k in ("cov_mean", "width_mean", "score_mean", "margin_sd")},
            "delayed_worst_waves": {k: dt_res["Delayed-DtACI"]["windows"]["worst_waves"][k] for k in ("cov_mean", "width_mean", "score_mean")},
            "et_worst_waves": {k: dt_res["ET-DtACI"]["windows"]["worst_waves"][k] for k in ("cov_mean", "width_mean", "score_mean")},
            "bb_overall": bb_dt_ov,
            "bb_worst_waves": bb_dt_ww,
        },
    }
    pcurve = {
        "S_static_ww": entry["static_worst_waves"],
        "S_delayed_ww": d_pts_ww,
        "S_et_ww": e_pts_ww,
        "S_dtaci_delayed_ww": entry["dtaci"]["delayed_worst_waves"],
        "S_dtaci_et_ww": entry["dtaci"]["et_worst_waves"],
    }

    if ot is not None and oh is not None:
        lam_stat_ww = evaluate_lambda_propagation(res["Static"]["U_traj"], st, sh, ot, oh, sl, mask=w_mask)
        lam_d_ww, lam_e_ww, lam_d_full, lam_e_full = [], [], {}, {}
        for e in ETA_GRID:
            ef = float(e)
            ld_ov = evaluate_lambda_propagation(res["Delayed-ACI"][ef]["U_traj"], st, sh, ot, oh, sl)
            le_ov = evaluate_lambda_propagation(res["ET-ACI"][ef]["U_traj"], st, sh, ot, oh, sl)
            ld_w = evaluate_lambda_propagation(res["Delayed-ACI"][ef]["U_traj"], st, sh, ot, oh, sl, mask=w_mask)
            le_w = evaluate_lambda_propagation(res["ET-ACI"][ef]["U_traj"], st, sh, ot, oh, sl, mask=w_mask)
            lam_d_full[ef], lam_e_full[ef] = ld_ov, le_ov
            lam_d_ww.append({"eta": ef, "cov": ld_w["cov_mean"], "width": ld_w["width_mean"], "score": ld_w["score_mean"]})
            lam_e_ww.append({"eta": ef, "cov": le_w["cov_mean"], "width": le_w["width_mean"], "score": le_w["score_mean"]})

        par_lam_ww = pareto_hull_and_halfwidth(lam_d_ww, lam_e_ww, nominal=0.90)
        eta_lp = par_lam_ww["delayed_peak"]["eta"]
        w_lp = par_lam_ww["delayed_peak"]["width"]
        cands_lmw = [p for p in lam_e_ww if p["width"] <= w_lp + 0.02]
        eta_lmw = max(cands_lmw, key=lambda r: r["cov"])["eta"] if cands_lmw else eta_lp
        bb_lam_mw = block_bootstrap_pair(
            lam_e_full[eta_lmw]["cov_full"][:, sl], lam_d_full[eta_lp]["cov_full"][:, sl],
            lam_e_full[eta_lmw]["width_full"][:, sl], lam_d_full[eta_lp]["width_full"][:, sl],
            lam_e_full[eta_lmw]["pb_full"][:, sl], lam_d_full[eta_lp]["pb_full"][:, sl],
            block_len=28, active_mask=w_mask[:, sl],
        )
        lam_dt_d_ww = evaluate_lambda_propagation(dt_res["Delayed-DtACI"]["U_traj"], st, sh, ot, oh, sl, mask=w_mask)
        lam_dt_e_ww = evaluate_lambda_propagation(dt_res["ET-DtACI"]["U_traj"], st, sh, ot, oh, sl, mask=w_mask)
        lam_dt_d_ov = evaluate_lambda_propagation(dt_res["Delayed-DtACI"]["U_traj"], st, sh, ot, oh, sl)
        lam_dt_e_ov = evaluate_lambda_propagation(dt_res["ET-DtACI"]["U_traj"], st, sh, ot, oh, sl)
        bb_lam_dt = block_bootstrap_pair(
            lam_dt_e_ov["cov_full"][:, sl], lam_dt_d_ov["cov_full"][:, sl],
            lam_dt_e_ov["width_full"][:, sl], lam_dt_d_ov["width_full"][:, sl],
            lam_dt_e_ov["pb_full"][:, sl], lam_dt_d_ov["pb_full"][:, sl],
            block_len=28, active_mask=w_mask[:, sl],
        )
        entry["static_lam_worst_waves"] = {"cov_mean": lam_stat_ww["cov_mean"], "width_mean": lam_stat_ww["width_mean"], "score_mean": lam_stat_ww["score_mean"]}
        entry["lam_worst_waves"] = par_lam_ww
        entry["bb_lam_worst_waves_matched"] = bb_lam_mw
        entry["dtaci"]["lam_delayed_ww"] = {"cov_mean": lam_dt_d_ww["cov_mean"], "width_mean": lam_dt_d_ww["width_mean"], "score_mean": lam_dt_d_ww["score_mean"]}
        entry["dtaci"]["lam_et_ww"] = {"cov_mean": lam_dt_e_ww["cov_mean"], "width_mean": lam_dt_e_ww["width_mean"], "score_mean": lam_dt_e_ww["score_mean"]}
        entry["dtaci"]["bb_lam_ww"] = bb_lam_dt
        pcurve["L_static_ww"] = entry["static_lam_worst_waves"]
        pcurve["L_delayed_ww"] = lam_d_ww
        pcurve["L_et_ww"] = lam_e_ww
        pcurve["L_dtaci_delayed_ww"] = entry["dtaci"]["lam_delayed_ww"]
        pcurve["L_dtaci_et_ww"] = entry["dtaci"]["lam_et_ww"]

    if include_twosided:
        ts_res = run_two_sided_conformal(
            pc, st, sh, H=DELAY_MAX, cal_start=cal_start, cal_end=eval_start - DELAY_MAX,
            eval_start=eval_start, eval_end=eval_end, etas=ETA_GRID, window_masks={"worst_waves": w_mask},
        )
        d2 = [{"eta": float(e), "cov": ts_res["Delayed-ACI"][float(e)]["windows"]["worst_waves"]["cov_mean"],
               "width": ts_res["Delayed-ACI"][float(e)]["windows"]["worst_waves"]["width_mean"],
               "qU": ts_res["Delayed-ACI"][float(e)]["windows"]["worst_waves"]["qU_mean"],
               "score": ts_res["Delayed-ACI"][float(e)]["windows"]["worst_waves"]["score_mean"]} for e in ETA_GRID]
        e2 = [{"eta": float(e), "cov": ts_res["ET-ACI"][float(e)]["windows"]["worst_waves"]["cov_mean"],
               "width": ts_res["ET-ACI"][float(e)]["windows"]["worst_waves"]["width_mean"],
               "qU": ts_res["ET-ACI"][float(e)]["windows"]["worst_waves"]["qU_mean"],
               "score": ts_res["ET-ACI"][float(e)]["windows"]["worst_waves"]["score_mean"]} for e in ETA_GRID]
        entry["twosided_worst_waves"] = {
            "static": ts_res["Static"]["windows"]["worst_waves"],
            "pareto": pareto_hull_and_halfwidth(d2, e2, nominal=0.90),
            "delayed_curve": d2,
            "et_curve": e2,
        }

    return entry, pcurve


def run_suite1_rki_continuous(rki: dict) -> dict:
    dow = rki["dow"]
    T = len(dow)
    cal_start, eval_start, eval_end = 40, 180, T - DELAY_MAX

    out = {"eval_days": eval_end - eval_start, "runs": {}, "plot_curves": {}, "per_age": {}}
    panel_specs = [
        ("National_DE", rki["de_00plus"][None, :, :], True),
        ("All_16_States", rki["states_00plus"], True),
        ("DE_6_Age_Strata", rki["de_ages"], True),
    ]
    for lgroup, sub_m, do_lam in panel_specs:
        n_l = sub_m.shape[0]
        for mtype in ("CL-7d", "B1-CL-7d"):
            built = build_7d_nowcasts(sub_m, np.zeros((n_l, T)), dow, mtype, freeze_at=None, min_c=cal_start)
            inc_2s = (lgroup == "All_16_States" and mtype == "CL-7d")
            entry, pcurve = _eval_panel_run(
                built["partial_cum"], built["S_true"], built["S_hat"],
                built["Omega_true"] if do_lam else None, built["Omega_hat"] if do_lam else None,
                cal_start, eval_start, eval_end, include_twosided=inc_2s,
            )
            key = f"{lgroup}__{mtype}"
            out["runs"][key] = entry
            out["plot_curves"][key] = pcurve

            # Per-stratum breakdown for DE_6_Age_Strata with CL-7d
            if lgroup == "DE_6_Age_Strata" and mtype == "CL-7d":
                for idx_a, aname in enumerate(rki["age_names"]):
                    e_a, _ = _eval_panel_run(
                        built["partial_cum"][idx_a : idx_a + 1],
                        built["S_true"][idx_a : idx_a + 1],
                        built["S_hat"][idx_a : idx_a + 1],
                        built["Omega_true"][idx_a : idx_a + 1],
                        built["Omega_hat"][idx_a : idx_a + 1],
                        cal_start, eval_start, eval_end,
                    )
                    out["per_age"][aname] = e_a

    # Model-agnostic B5-NPE on National DE (uses pre-staged frozen B5 predictions on c=83..1312)
    b5 = np.load(os.path.join(DATA_DIR, "b5_rki_de_predictions.npz"), allow_pickle=False)
    c_idx = b5["c_indices"]
    built_de = build_7d_nowcasts(rki["de_00plus"][None, :, :], np.zeros((1, T)), dow, "CL-7d", freeze_at=None, min_c=cal_start)
    sh_b5 = built_de["S_hat"].copy()
    sh_b5[0, c_idx] = b5["s_med"]
    # Evaluate raw uncalibrated B5 upper 90% quantile on [180, 1313)
    raw_q90_arr = np.zeros(T, dtype=np.float64)
    raw_q90_arr[c_idx] = b5["s_q90"]
    sl = slice(eval_start, eval_end)
    raw_cov_ov = float(np.mean(built_de["S_true"][0, sl] <= raw_q90_arr[sl]))
    raw_pb_ov = float(np.mean(pinball_loss(built_de["S_true"][0, sl], raw_q90_arr[sl])))

    # Evaluate conformalized B5-NPE starting calibration at c=83..158 (76 mature days)
    entry_b5, pcurve_b5 = _eval_panel_run(
        built_de["partial_cum"], built_de["S_true"], sh_b5,
        built_de["Omega_true"], built_de["Omega_hat"],
        cal_start=83, eval_start=eval_start, eval_end=eval_end,
    )
    entry_b5["raw_b5_q90_overall"] = {"cov": raw_cov_ov, "score": raw_pb_ov}
    out["runs"]["National_DE__B5-NPE"] = entry_b5
    out["plot_curves"]["National_DE__B5-NPE"] = pcurve_b5
    return out


# ---------------------------------------------------------------------------
# Suite 2: Shift vs. Withholding Dichotomy
# ---------------------------------------------------------------------------
def run_suite2_dichotomy(rki: dict) -> dict:
    mats_all = rki["states_00plus"]  # 16 states
    dow_all = rki["dow"]
    ep_starts = list(range(150, 1150, 110))
    L_PRE = 150
    t_shock = L_PRE + 42
    cal_start, cal_end = L_PRE - 30, t_shock - DELAY_MAX
    eval_start, eval_end = t_shock, L_PRE + 84

    rki_shocks = [
        ("none", "Stationary/Null"),
        ("step3", "Shift: +3d Step"),
        ("step5", "Shift: +5d Step"),
        ("drift4", "Shift: +4d Smooth Drift"),
        ("freeze5", r"Withholding: 5d Freeze (85\%)"),
        ("freeze7", r"Withholding: 7d Freeze (85\%)"),
        ("step3_freeze5", "Mixed: +3d Step + 5d Freeze"),
    ]
    rki_iso = {}
    for skind, label in rki_shocks:
        pc_l, st_l, sh_l = [], [], []
        for ep_s in ep_starts:
            sub_m = mats_all[:, ep_s - L_PRE : ep_s + 84 + DELAY_MAX, :]
            sub_dow = dow_all[ep_s - L_PRE : ep_s + 84 + DELAY_MAX]
            Y_inc, y_ov = inject_shock(sub_m, t_shock, skind)
            fr_at = t_shock if skind != "none" else None
            b = build_7d_nowcasts(Y_inc, y_ov, sub_dow, "CL-7d", freeze_at=fr_at, min_c=cal_start)
            pc_l.append(b["partial_cum"])
            st_l.append(b["S_true"])
            sh_l.append(b["S_hat"])
        pc, st, sh = np.concatenate(pc_l, axis=0), np.concatenate(st_l, axis=0), np.concatenate(sh_l, axis=0)
        N_tot, T_tot, _ = pc.shape
        m14 = np.zeros((N_tot, T_tot), dtype=bool)
        m14[:, t_shock : t_shock + 14] = True

        res = run_one_sided_conformal(
            pc, st, sh, H=DELAY_MAX, cal_start=cal_start, cal_end=cal_end,
            eval_start=eval_start, eval_end=eval_end, etas=ETA_GRID, window_masks={"win_14d": m14},
        )
        dt_r = run_dtaci_conformal(
            pc, st, sh, H=DELAY_MAX, cal_start=cal_start, cal_end=cal_end,
            eval_start=eval_start, eval_end=eval_end, window_masks={"win_14d": m14},
        )
        err_m = res["Static"]["errU"] & m14
        tau_e, s_e = res["Static"]["tauU"][err_m], res["Static"]["overshoot_s"][err_m]
        d14 = _curve_points(res["Delayed-ACI"], ETA_GRID, "win_14d")
        e14 = _curve_points(res["ET-ACI"], ETA_GRID, "win_14d")
        db, eb = min(d14, key=lambda r: r["score"]), min(e14, key=lambda r: r["score"])
        dt_d = dt_r["Delayed-DtACI"]["windows"]["win_14d"]["score_mean"]
        dt_e = dt_r["ET-DtACI"]["windows"]["win_14d"]["score_mean"]
        rki_iso[skind] = {
            "label": label,
            "static_14d": {"cov": res["Static"]["windows"]["win_14d"]["cov_mean"],
                           "score": res["Static"]["windows"]["win_14d"]["score_mean"]},
            "diag_14d": {"n_errU": int(err_m.sum()), "tauU_med": float(np.median(tau_e)) if tau_e.size else None,
                         "frac_le_7d": float(np.mean(tau_e <= 7)) if tau_e.size else None,
                         "s_med": float(np.median(s_e)) if s_e.size else None},
            "best_pinball_14d_delay": db,
            "best_pinball_14d_et": eb,
            "pinball_red_14d": float(1.0 - eb["score"] / max(db["score"], 1e-9)),
            "dtaci_14d_delay_score": float(dt_d),
            "dtaci_14d_et_score": float(dt_e),
            "dtaci_pinball_red_14d": float(1.0 - dt_e / max(dt_d, 1e-9)),
            "curve_14d_delay": d14,
            "curve_14d_et": e14,
        }

    # Standalone v2 dichotomy suite
    v2 = np.load(os.path.join(DATA_DIR, "v2_dichotomy_suite.npz"), allow_pickle=False)
    reg_v2 = v2["regime_names"].astype(str)
    T_v2 = v2["T_obs"].astype(np.float64)
    yf_v2 = v2["y_final"].astype(np.float64)
    h1_vec = v2["h1_freeze_days"].astype(np.int64)
    m_base = reg_v2 == "P0_Base"
    cum_base = np.cumsum(T_v2[m_base], axis=2)
    F0_v2 = float(cum_base[:, :63, 0].sum() / np.maximum(cum_base[:, :63, -1].sum(), 1.0))
    y0_b = cum_base[:, :42, 0]
    nh_b = np.maximum((y0_b + 0.5) / max(F0_v2, 0.04) - 0.5, y0_b)

    v2_specs = [
        ("P0_Base", "step42", "Null: Stationary Reference"),
        ("P8_Drift", "step42", "Shift: Logistic Delay Drift"),
        ("P1_Step3", "step42", "Shift: +3d Step"),
        ("P2_Step6", "step42", "Shift: +6d Step"),
        ("P7_Step6Freeze5", "step42", "Mixed: +6d Step + 5d Freeze"),
        ("P4_Freeze3", "freeze", "Withholding: 3d Freeze"),
        ("P5_Freeze5", "freeze", "Withholding: 5d Freeze"),
        ("P6_Freeze7", "freeze", "Withholding: 7d Freeze"),
    ]
    v2_out = {}
    for rname, kind, label in v2_specs:
        m = reg_v2 == rname
        cum_m = np.cumsum(T_v2[m], axis=2)
        yf_m = yf_v2[m]
        nh_m = np.maximum((cum_m[:, :, 0] + 0.5) / max(F0_v2, 0.04) - 0.5, cum_m[:, :, 0])
        m14 = np.zeros((100, 84), dtype=bool)
        if kind == "step42":
            m14[:, 42:56] = True
            ev_st = 42
        else:
            for i in range(100):
                m14[i, h1_vec[i] : h1_vec[i] + 14] = True
            ev_st = 20

        pc_comb = np.concatenate([cum_base[:, :35, :], cum_m], axis=1)
        yf_comb = np.concatenate([yf_v2[m_base, :35], yf_m], axis=1)
        nh_comb = np.concatenate([nh_b[:, :35], nh_m], axis=1)
        m14_comb = np.concatenate([np.zeros((100, 35), dtype=bool), m14], axis=1)

        res = run_one_sided_conformal(
            pc_comb, yf_comb, nh_comb, H=DELAY_MAX, cal_start=0, cal_end=35,
            eval_start=35 + ev_st, eval_end=35 + 84 - DELAY_MAX, etas=ETA_GRID, window_masks={"win_14d": m14_comb},
        )
        dt_r = run_dtaci_conformal(
            pc_comb, yf_comb, nh_comb, H=DELAY_MAX, cal_start=0, cal_end=35,
            eval_start=35 + ev_st, eval_end=35 + 84 - DELAY_MAX, window_masks={"win_14d": m14_comb},
        )
        d14 = _curve_points(res["Delayed-ACI"], ETA_GRID, "win_14d")
        e14 = _curve_points(res["ET-ACI"], ETA_GRID, "win_14d")
        db, eb = min(d14, key=lambda r: r["score"]), min(e14, key=lambda r: r["score"])
        dt_d = dt_r["Delayed-DtACI"]["windows"]["win_14d"]["score_mean"]
        dt_e = dt_r["ET-DtACI"]["windows"]["win_14d"]["score_mean"]
        err_m = res["Static"]["errU"] & m14_comb
        tau_e, s_e = res["Static"]["tauU"][err_m], res["Static"]["overshoot_s"][err_m]
        v2_out[rname] = {
            "label": label,
            "static_14d": {"cov": res["Static"]["windows"]["win_14d"]["cov_mean"],
                           "score": res["Static"]["windows"]["win_14d"]["score_mean"]},
            "diag_14d": {"tauU_med": float(np.median(tau_e)) if tau_e.size else None,
                         "s_med": float(np.median(s_e)) if s_e.size else None},
            "best_pinball_14d_delay": db,
            "best_pinball_14d_et": eb,
            "pinball_red_14d": float(1.0 - eb["score"] / max(db["score"], 1e-9)),
            "dtaci_14d_delay_score": float(dt_d),
            "dtaci_14d_et_score": float(dt_e),
            "dtaci_pinball_red_14d": float(1.0 - dt_e / max(dt_d, 1e-9)),
        }

    return {"rki_isolated": rki_iso, "t2_v2": v2_out}


# ---------------------------------------------------------------------------
# Suite 3: Step-Size Stability Region (Proposition 4)
# ---------------------------------------------------------------------------
def run_suite3_stability(rki: dict) -> dict:
    mats = rki["states_00plus"]
    dow = rki["dow"]
    T = mats.shape[1]
    cal_start, eval_start, eval_end = 40, 180, T - DELAY_MAX
    schur_raw = 2.0 * math.sin(math.pi / (2.0 * (2 * DELAY_MAX + 1)))

    out = {"schur_linear_unit_slope": schur_raw, "etas": DENSE_ETAS, "series": {}}
    for mtype in ("CL-7d", "B1-CL-7d"):
        b = build_7d_nowcasts(mats, np.zeros((16, T)), dow, mtype, freeze_at=None, min_c=cal_start)
        res = run_one_sided_conformal(
            b["partial_cum"], b["S_true"], b["S_hat"], H=DELAY_MAX,
            cal_start=cal_start, cal_end=eval_start - DELAY_MAX,
            eval_start=eval_start, eval_end=eval_end, etas=DENSE_ETAS,
        )
        r_all = (np.log1p(b["S_true"][:, eval_start:eval_end]) - np.log1p(np.maximum(b["S_hat"][:, eval_start:eval_end], 0.0))).ravel()
        q90 = float(np.quantile(r_all, 0.90))
        bw = 0.05
        m_slope = float(np.mean(np.abs(r_all - q90) <= bw) / (2.0 * bw))
        eta_crit = schur_raw / max(m_slope, 1e-6)
        out["series"][mtype] = {
            "empirical_density_m": m_slope,
            "eta_crit_linear": eta_crit,
            "delayed": _curve_points(res["Delayed-ACI"], DENSE_ETAS, None),
            "et": _curve_points(res["ET-ACI"], DENSE_ETAS, None),
        }
    return out


# ---------------------------------------------------------------------------
# Suite 4: Lambda_t Decomposition & Lemma 1 tau(s)
# ---------------------------------------------------------------------------
def run_suite4_decomp_and_tau(rki: dict) -> dict:
    dow = rki["dow"]
    T = len(dow)
    cal_start, eval_start, eval_end = 40, 180, T - DELAY_MAX
    decomp = {}

    for lgroup, sub_m in [("National_DE", rki["de_00plus"][None, :, :]), ("All_16_States", rki["states_00plus"])]:
        n_l = sub_m.shape[0]
        for mtype in ("CL-7d", "B1-CL-7d"):
            b = build_7d_nowcasts(sub_m, np.zeros((n_l, T)), dow, mtype, freeze_at=None, min_c=cal_start)
            m_ev = np.zeros((n_l, T), dtype=bool)
            m_ev[:, eval_start:eval_end] = True
            decomp[f"{lgroup}__{mtype}__overall"] = decompose_lambda_error(b["S_true"], b["S_hat"], b["Omega_true"], b["Omega_hat"], m_ev)
            res_c = np.log1p(b["S_true"][:, cal_start : eval_start - DELAY_MAX]) - np.log1p(
                np.maximum(b["S_hat"][:, cal_start : eval_start - DELAY_MAX], 0.0)
            )
            q0_tmp = max(float(np.quantile(res_c, 0.90)), 0.03)
            errU = b["S_true"] > np.expm1(np.log1p(np.maximum(b["S_hat"], 0.0)) + q0_tmp)
            w_mask = np.zeros((n_l, T), dtype=bool)
            for i in range(n_l):
                blocks = [(float(errU[i, s0 : s0 + 14].mean()), s0) for s0 in range(eval_start, eval_end - 14, 14)]
                blocks.sort(reverse=True)
                for _, s0 in blocks[:8]:
                    w_mask[i, s0 : s0 + 14] = True
            decomp[f"{lgroup}__{mtype}__worst_waves"] = decompose_lambda_error(b["S_true"], b["S_hat"], b["Omega_true"], b["Omega_hat"], w_mask)

    cum_pool = np.cumsum(rki["mats"], axis=2)
    keep = cum_pool[:, :, -1] >= 10.0
    F_single_med = np.median(cum_pool[keep] / cum_pool[keep][:, -1:], axis=0)
    b16 = build_7d_nowcasts(rki["states_00plus"], np.zeros((16, T)), dow, "CL-7d", freeze_at=None, min_c=cal_start)
    s_keep = b16["S_true"][:, eval_start:eval_end] >= 30.0
    F_7d_med = np.median(
        b16["partial_cum"][:, eval_start:eval_end, :][s_keep]
        / b16["S_true"][:, eval_start:eval_end][s_keep][:, None],
        axis=0,
    )
    s_grid = [1.02, 1.05, 1.10, 1.20, 1.35, 1.50, 1.80, 2.20, 3.00, 5.00]
    return {
        "lambda_decomp": decomp,
        "tau_curve": {
            "s_grid": s_grid,
            "tau_single_day": certification_identity(F_single_med, s_grid).tolist(),
            "tau_7d_sum": certification_identity(F_7d_med, s_grid).tolist(),
        },
    }


# ---------------------------------------------------------------------------
# Figures & Tables
# ---------------------------------------------------------------------------
def make_all_figures(s1: dict, s2: dict, s3: dict, s4: dict) -> None:
    os.makedirs(FIG_DIR, exist_ok=True)
    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.2, "axes.labelsize": 9.5})

    # Fig 1: Headline Pareto Frontier (incl. ET-DtACI stars & B5-NPE)
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.3), dpi=180)
    panels = [
        ("All_16_States__CL-7d", "S", "A. 16 States CL-7d (Nowcast $S_t$, Worst 10% Waves)"),
        ("All_16_States__CL-7d", "L", r"B. 16 States CL-7d (Renewal Ratio $\Lambda_t$, Worst 10% Waves)"),
        ("DE_6_Age_Strata__CL-7d", "S", "C. DE 6 Age Strata CL-7d (Nowcast $S_t$, Worst 10% Waves)"),
        ("National_DE__B5-NPE", "S", "D. National DE $B_5$-NPE (Model-Agnostic SBI, Worst 10% Waves)"),
    ]
    for ax, (key, tgt, title) in zip(axes.flat, panels):
        pc = s1["plot_curves"][key]
        run = s1["runs"][key]
        if tgt == "S":
            st, dc, ec = pc["S_static_ww"], pc["S_delayed_ww"], pc["S_et_ww"]
            dt_d, dt_e = pc["S_dtaci_delayed_ww"], pc["S_dtaci_et_ww"]
            hb = run["worst_waves"]["halfwidth_beat"]
            xlabel = r"Mean upper log half-width $\bar{q}_U$"
        else:
            st, dc, ec = pc["L_static_ww"], pc["L_delayed_ww"], pc["L_et_ww"]
            dt_d, dt_e = pc["L_dtaci_delayed_ww"], pc["L_dtaci_et_ww"]
            hb = run["lam_worst_waves"]["halfwidth_beat"]
            xlabel = r"Mean $\Lambda_t$ upper log-margin"

        ax.plot([p["width"] for p in dc], [100 * p["cov"] for p in dc], "o--", color="#c0392b", lw=1.7, ms=4.2, label="Delayed-ACI (21d)")
        ax.plot([p["width"] for p in ec], [100 * p["cov"] for p in ec], "s-", color="#1f618d", lw=2.1, ms=4.8, label="ET-ACI (early-trigger)")
        ax.scatter([st["width_mean"]], [100 * st["cov_mean"]], marker="X", s=110, color="#2c3e50", zorder=6, label="Static")
        ax.scatter([dt_d["width_mean"]], [100 * dt_d["cov_mean"]], marker="^", s=115, color="#e67e22", edgecolors="black", lw=0.7, zorder=7, label="Delayed-DtACI")
        ax.scatter([dt_e["width_mean"]], [100 * dt_e["cov_mean"]], marker="*", s=175, color="#27ae60", edgecolors="black", lw=0.7, zorder=8, label="ET-DtACI (tuning-free)")
        ax.axhline(90.0, color="#7f8c8d", ls=":", lw=1.2)

        dp_w, dp_c = hb["delayed_peak_width"], 100.0 * hb["delayed_peak_cov"]
        bt = hb["et_discrete_beat_point"]
        if bt is not None:
            bw, bc = bt["width"], 100.0 * bt["cov"]
            ax.scatter([dp_w], [dp_c], s=95, facecolors="none", edgecolors="#c0392b", lw=2.0, zorder=7)
            ax.scatter([bw], [bc], s=95, facecolors="none", edgecolors="#1f618d", lw=2.0, zorder=7)
            tx = bw + 0.14 * dp_w if key == "National_DE__B5-NPE" else (0.48 * dp_w if key == "DE_6_Age_Strata__CL-7d" else 0.42 * dp_w)
            ty = 76.0 if key == "DE_6_Age_Strata__CL-7d" else max(min(bc - 11.0, 82.0), 56.0)
            ax.annotate(
                f"{bw/max(dp_w,1e-9):.2f}x width\n({bc:.1f}% vs {dp_c:.1f}%)",
                xy=(bw, bc), xytext=(tx, ty), fontsize=7.8, color="#1f618d", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85),
                arrowprops=dict(arrowstyle="->", color="#1f618d", lw=1.2),
            )
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("90% upper-bound coverage (%)")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7.0, loc="lower right", ncol=2)

    fig.suptitle("Headline Pareto Frontier: ET-ACI & Tuning-Free ET-DtACI Across RKI Panels & Base Models", fontsize=11.8, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"fig_01_pareto_rki_headline.{ext}"))
    plt.close(fig)

    # Fig 2: Shift vs Withholding Dichotomy
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.0), dpi=180)
    rki_iso = s2["rki_isolated"]
    for ax, sk, title in [
        (axes[0, 0], "step3", "A. Shift Anomaly: Real RKI +3d Step [14d]"),
        (axes[0, 1], "drift4", "B. Shift Anomaly: Real RKI +4d Drift [14d]"),
        (axes[1, 0], "freeze5", "C. Withholding Anomaly: Real RKI 5d Freeze [14d]"),
    ]:
        blk = rki_iso[sk]
        etas = [p["eta"] for p in blk["curve_14d_delay"]]
        ax.plot(etas, [p["score"] for p in blk["curve_14d_delay"]], "o--", color="#c0392b", lw=1.8, ms=4.5, label="Delayed-ACI (21d)")
        ax.plot(etas, [p["score"] for p in blk["curve_14d_et"]], "s-", color="#1f618d", lw=2.2, ms=5.0, label="ET-ACI")
        ax.axhline(blk["dtaci_14d_et_score"], color="#27ae60", ls="-.", lw=1.4, label=f"ET-DtACI ({blk['dtaci_14d_et_score']:.3f})")
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel(r"Adaptation step size $\eta$")
        ax.set_ylabel("90% Pinball loss (lower is better)")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7.8)
    ax = axes[1, 1]
    tc = s4["tau_curve"]
    ax.plot(tc["s_grid"], tc["tau_single_day"], "o-", color="#8e44ad", lw=2.0, ms=5.0, label=r"Single-day $N_t$ (RKI median $F_d$)")
    ax.plot(tc["s_grid"], tc["tau_7d_sum"], "s-", color="#1f618d", lw=2.2, ms=5.0, label=r"7-day sum $S_t$ (RKI median $F^{\mathrm{7d}}_k$)")
    ax.axhline(21.0, color="#c0392b", ls="--", lw=1.3, label="Wait-21d baseline")
    ax.set_xscale("log")
    ax.set_xticks([1.02, 1.2, 1.5, 2.0, 3.0, 5.0])
    ax.set_xticklabels(["1.02", "1.2", "1.5", "2.0", "3.0", "5.0"])
    ax.minorticks_off()
    ax.set_title(r"D. Lemma 1 Certification Latency $\tau(s) = \min\{d: F_d \geq 1/s\}$", fontweight="bold")
    ax.set_xlabel(r"Overshoot ratio $s = N_t / U_t$")
    ax.set_ylabel("Certification delay (days)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.8)
    fig.suptitle("Shift vs. Withholding Dichotomy & Overshoot-Dependent Certification Latency", fontsize=12, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"fig_02_shift_vs_withholding.{ext}"))
    plt.close(fig)

    # Fig 3: Stability Region (Proposition 4)
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.0), dpi=180)
    for col, mtype in enumerate(("CL-7d", "B1-CL-7d")):
        sr = s3["series"][mtype]
        etas = s3["etas"]
        ecrit = sr["eta_crit_linear"]
        ax_top, ax_bot = axes[0, col], axes[1, col]
        ax_top.plot(etas, [100 * p["cov"] for p in sr["delayed"]], "o--", color="#c0392b", lw=1.8, ms=4.0, label="Delayed-ACI (21d)")
        ax_top.plot(etas, [100 * p["cov"] for p in sr["et"]], "s-", color="#1f618d", lw=2.2, ms=4.5, label="ET-ACI")
        ax_top.axhline(90.0, color="#7f8c8d", ls=":", lw=1.1)
        ax_top.axvline(ecrit, color="#d35400", ls="-.", lw=1.3, label=fr"Linear Schur $\eta_{{\mathrm{{crit}}}}\approx {ecrit:.2f}$")
        ax_top.set_title(f"{'A' if col==0 else 'B'}. 16 States {mtype}: Coverage vs Step Size $\\eta$", fontweight="bold")
        ax_top.set_ylabel("Overall 90% coverage (%)")
        ax_top.grid(alpha=0.25)
        ax_top.legend(fontsize=7.8)

        ax_bot.plot(etas, [p["margin_sd"] for p in sr["delayed"]], "o--", color="#c0392b", lw=1.8, ms=4.0, label="Delayed-ACI (21d)")
        ax_bot.plot(etas, [p["margin_sd"] for p in sr["et"]], "s-", color="#1f618d", lw=2.2, ms=4.5, label="ET-ACI")
        ax_bot.axvline(ecrit, color="#d35400", ls="-.", lw=1.3)
        ax_bot.set_title(f"{'C' if col==0 else 'D'}. 16 States {mtype}: Margin Oscillation $\\mathrm{{SD}}(q_c^U)$", fontweight="bold")
        ax_bot.set_xlabel(r"Adaptation step size $\eta$")
        ax_bot.set_ylabel(r"Temporal SD of $q_c^U$")
        ax_bot.grid(alpha=0.25)
        ax_bot.legend(fontsize=7.8)
    fig.suptitle("Proposition 4: Amplitude-Dependent Nonlinear Delay Damping Stabilizes Large Step Sizes", fontsize=12, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"fig_03_stability_region.{ext}"))
    plt.close(fig)

    # Fig 4: Lambda_t Decomposition
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4), dpi=180)
    keys_d = [
        ("National_DE__CL-7d__overall", "DE CL-7d\n(overall)"),
        ("National_DE__CL-7d__worst_waves", "DE CL-7d\n(worst waves)"),
        ("All_16_States__CL-7d__overall", "16 States CL-7d\n(overall)"),
        ("All_16_States__CL-7d__worst_waves", "16 States CL-7d\n(worst waves)"),
        ("All_16_States__B1-CL-7d__worst_waves", "16 States B1\n(worst waves)"),
    ]
    ld = s4["lambda_decomp"]
    x = np.arange(len(keys_d))
    num_s = [100.0 * ld[k]["var_num_share_of_sum"] for k, _ in keys_d]
    den_s = [100.0 - v for v in num_s]
    axes[0].bar(x, num_s, color="#1f618d", label=r"Numerator $S_t$ variance share")
    axes[0].bar(x, den_s, bottom=num_s, color="#d35400", label=r"Denominator $\Omega_t$ variance share")
    for xi, nv in zip(x, num_s):
        axes[0].text(xi, nv / 2, f"{nv:.0f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=8.5)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([lbl for _, lbl in keys_d], fontsize=8.2)
    axes[0].set_ylabel("Share of log-error variance (%)")
    axes[0].set_title(r"A. $\log\Lambda_t$ Error Variance Decomposition", fontweight="bold")
    axes[0].legend(fontsize=8, loc="lower right")
    axes[0].grid(axis="y", alpha=0.25)

    p90_num = [ld[k]["p90_num_log"] for k, _ in keys_d]
    p90_den = [ld[k]["p90_den_log"] for k, _ in keys_d]
    p90_lam = [ld[k]["p90_lam_log"] for k, _ in keys_d]
    wb = 0.25
    axes[1].bar(x - wb, p90_num, width=wb, color="#1f618d", label=r"Numerator $q_{90}(\log S_t/\hat{S}_t)$")
    axes[1].bar(x, p90_den, width=wb, color="#d35400", label=r"Denominator $q_{90}(\log\hat{\Omega}_t/\Omega_t)$")
    axes[1].bar(x + wb, p90_lam, width=wb, color="#2c3e50", label=r"Renewal ratio $q_{90}(\log\Lambda_t/\hat{\Lambda}_t)$")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([lbl for _, lbl in keys_d], fontsize=8.2)
    axes[1].set_ylabel("90th-percentile log under-prediction")
    axes[1].set_title(r"B. Tail Uncertainty Concentration in Numerator $S_t$", fontweight="bold")
    axes[1].legend(fontsize=8, loc="upper left")
    axes[1].grid(axis="y", alpha=0.25)

    fig.suptitle(r"Proposition 5: Why Early Certification on $S_t$ Propagates Cleanly to $\Lambda_t$", fontsize=11.8, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"fig_04_lambda_decomposition.{ext}"))
    plt.close(fig)


def make_all_tables(s1: dict, s2: dict, s3: dict, s4: dict) -> None:
    os.makedirs(TAB_DIR, exist_ok=True)

    # Table 1: Headline Continuous Real RKI Worst-Waves Comparison
    lines1 = [
        r"\begin{table}[!tbp]",
        r"\centering\footnotesize",
        r"\setlength{\tabcolsep}{2.5pt}",
        r"\caption{Continuous real German RKI worst-10\% natural stress waves (pre-registered selection by pre-calibrated Static error rate). Unclamped signed nominal gaps ($\mathrm{cov}-90\%$), 28-day joint block-bootstrap 95\% CIs for ET$-$Delayed coverage gain at matched discrete width, and minimum ET width achieving Delayed-ACI peak coverage.}",
        r"\label{tab:rki_main}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}llrrrrrr@{}}",
        r"\toprule",
        r"Panel \& Base & Target & Static & Delayed peak ($w_D$) & ET interp ($w_D$) & ET$-$Del (95\% block CI) & Beat width ($w_{\mathrm{ET}}/w_D$) \\",
        r"\midrule",
    ]
    rows_t1 = [
        ("All_16_States__CL-7d", "S", "16 States CL-7d", "$S_t$"),
        ("All_16_States__CL-7d", "L", "16 States CL-7d", r"$\Lambda_t$"),
        ("All_16_States__B1-CL-7d", "S", r"16 States $B_1$", "$S_t$"),
        ("All_16_States__B1-CL-7d", "L", r"16 States $B_1$", r"$\Lambda_t$"),
        ("DE_6_Age_Strata__CL-7d", "S", "DE 6 Age CL-7d", "$S_t$"),
        ("DE_6_Age_Strata__CL-7d", "L", "DE 6 Age CL-7d", r"$\Lambda_t$"),
        ("National_DE__B1-CL-7d", "S", r"DE $B_1$", "$S_t$"),
        ("National_DE__B1-CL-7d", "L", r"DE $B_1$", r"$\Lambda_t$"),
        ("National_DE__B5-NPE", "S", r"DE $B_5$-NPE (SBI)", "$S_t$"),
    ]
    for key, tgt, lbl, tlab in rows_t1:
        r = s1["runs"][key]
        if tgt == "S":
            stc = r["static_worst_waves"]["cov_mean"]
            par = r["worst_waves"]
            bb = r["bb_worst_waves_matched"]["cov_diff_pp"]
        else:
            stc = r["static_lam_worst_waves"]["cov_mean"]
            par = r["lam_worst_waves"]
            bb = r["bb_lam_worst_waves_matched"]["cov_diff_pp"]
        mc = par["matched_at_peak"]
        hb = par["halfwidth_beat"]
        gap_et = mc["signed_gap_et_pp"]
        wr = hb["width_ratio_discrete"]
        bw_val = hb["et_discrete_beat_point"]["width"] if hb["et_discrete_beat_point"] else float("nan")
        wr_str = f"{bw_val:.3f} ({wr:.2f}$\\times$)" if wr is not None else "--"
        lines1.append(
            f"{lbl} & {tlab} & {100*stc:.1f}\\% & {100*mc['cov_delayed']:.1f}\\% ({mc['width_delayed']:.3f}) & "
            f"{100*mc['cov_et']:.1f}\\% ({gap_et:+.1f}\\,pp) & {bb[0]:+.1f} [{bb[1]:+.1f}, {bb[2]:+.1f}] & {wr_str} \\\\"
        )
    lines1 += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    with open(os.path.join(TAB_DIR, "table_1_rki_main.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines1) + "\n")

    # Table 2: Parameter-Free Multi-Expert DtACI Head-to-Head (Delayed-DtACI vs ET-DtACI)
    lines_dt = [
        r"\begin{table}[!tbp]",
        r"\centering\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\caption{Parameter-free multi-expert aggregation (\texttt{Delayed-DtACI} vs.\ \texttt{ET-DtACI} over $\mathcal{E}=\{0.01,0.03,0.07,0.15,0.30,0.60\}$) on German RKI worst-10\% natural waves and 14-day Shift shocks (0 tuning hyperparameters). Bracketed intervals are 28-day joint block-bootstrap 95\% CIs.}",
        r"\label{tab:dtaci}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}llrrrrr@{}}",
        r"\toprule",
        r"Panel / Scenario & Target & \texttt{Delayed-DtACI} cov ($w$) & \texttt{ET-DtACI} cov ($w$) & $\Delta$width (95\% CI) & $\Delta$Pinball (95\% CI) \\",
        r"\midrule",
    ]
    for key, lbl in [
        ("All_16_States__CL-7d", "16 States CL-7d (worst waves)"),
        ("All_16_States__B1-CL-7d", r"16 States $B_1$ (worst waves)"),
        ("DE_6_Age_Strata__CL-7d", "DE 6 Age CL-7d (worst waves)"),
        ("National_DE__B1-CL-7d", r"DE $B_1$ (worst waves)"),
        ("National_DE__B5-NPE", r"DE $B_5$-NPE (worst waves)"),
    ]:
        dt = s1["runs"][key]["dtaci"]
        dw, ew = dt["delayed_worst_waves"], dt["et_worst_waves"]
        bb = dt["bb_worst_waves"]
        wd_c, pb_c = bb["width_diff"], bb["pinball_diff"]
        lines_dt.append(
            f"{lbl} & $S_t$ & {100*dw['cov_mean']:.1f}\\% ({dw['width_mean']:.3f}) & "
            f"{100*ew['cov_mean']:.1f}\\% ({ew['width_mean']:.3f}) & "
            f"{wd_c[0]:+.3f} [{wd_c[1]:+.3f}, {wd_c[2]:+.3f}] & {pb_c[0]:+.3f} [{pb_c[1]:+.3f}, {pb_c[2]:+.3f}] \\\\"
        )
    lines_dt.append(r"\addlinespace")
    for key, lbl in [
        ("All_16_States__CL-7d", "16 States CL-7d (worst waves)"),
        ("DE_6_Age_Strata__CL-7d", "DE 6 Age CL-7d (worst waves)"),
    ]:
        dt = s1["runs"][key]["dtaci"]
        dw, ew = dt["lam_delayed_ww"], dt["lam_et_ww"]
        bb = dt["bb_lam_ww"]
        wd_c, pb_c = bb["width_diff"], bb["pinball_diff"]
        lines_dt.append(
            f"{lbl} & $\\Lambda_t$ & {100*dw['cov_mean']:.1f}\\% ({dw['width_mean']:.3f}) & "
            f"{100*ew['cov_mean']:.1f}\\% ({ew['width_mean']:.3f}) & "
            f"{wd_c[0]:+.3f} [{wd_c[1]:+.3f}, {wd_c[2]:+.3f}] & {pb_c[0]:+.3f} [{pb_c[1]:+.3f}, {pb_c[2]:+.3f}] \\\\"
        )
    lines_dt += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    with open(os.path.join(TAB_DIR, "table_2_dtaci_tuningfree.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines_dt) + "\n")

    # Table 3: Dichotomy
    lines2 = [
        r"\begin{table}[!tbp]",
        r"\centering\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\caption{Shift versus withholding dichotomy (14-day post-shock window). Optimal fixed-$\eta$ 90\% Pinball loss and parameter-free \texttt{DtACI} Pinball loss on isolated real-RKI episodes ($N=160$) and paired T2 v2 regimes ($N=100$).}",
        r"\label{tab:dichotomy}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}llrrrrr@{}}",
        r"\toprule",
        r"Suite & Regime (Type) & Static cov & $\tau_{\mathrm{med}}^U$ ($s_{\mathrm{med}}$) & Fixed-$\eta$ Del/ET (red.) & DtACI Del/ET (red.) \\",
        r"\midrule",
    ]
    for sk in ("step3", "step5", "drift4", "step3_freeze5", "freeze5", "freeze7", "none"):
        x = s2["rki_isolated"][sk]
        d = x["diag_14d"]
        ts = f"{d['tauU_med']:.0f}\\,d ({d['s_med']:.2f})" if d["tauU_med"] is not None else "--"
        lines2.append(
            f"RKI 160 & {x['label']} & {100*x['static_14d']['cov']:.1f}\\% & {ts} & "
            f"{x['best_pinball_14d_delay']['score']:.3f}/{x['best_pinball_14d_et']['score']:.3f} ({100*x['pinball_red_14d']:+.1f}\\%) & "
            f"{x['dtaci_14d_delay_score']:.3f}/{x['dtaci_14d_et_score']:.3f} ({100*x['dtaci_pinball_red_14d']:+.1f}\\%) \\\\"
        )
    lines2.append(r"\midrule")
    for rk in ("P8_Drift", "P1_Step3", "P2_Step6", "P7_Step6Freeze5", "P4_Freeze3", "P5_Freeze5", "P6_Freeze7", "P0_Base"):
        x = s2["t2_v2"][rk]
        d = x["diag_14d"]
        ts = f"{d['tauU_med']:.0f}\\,d ({d['s_med']:.2f})" if d["tauU_med"] is not None else "--"
        lines2.append(
            f"T2 v2 & {x['label']} & {100*x['static_14d']['cov']:.1f}\\% & {ts} & "
            f"{x['best_pinball_14d_delay']['score']:.3f}/{x['best_pinball_14d_et']['score']:.3f} ({100*x['pinball_red_14d']:+.1f}\\%) & "
            f"{x['dtaci_14d_delay_score']:.3f}/{x['dtaci_14d_et_score']:.3f} ({100*x['dtaci_pinball_red_14d']:+.1f}\\%) \\\\"
        )
    lines2 += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    with open(os.path.join(TAB_DIR, "table_3_dichotomy.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines2) + "\n")

    # Table 4: Lambda Decomposition
    lines3 = [
        r"\begin{table}[!tbp]",
        r"\centering\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\caption{Exact log-error decomposition $\log(\Lambda_t/\hat{\Lambda}_t) = \log(S_t/\hat{S}_t) - \log(\Omega_t/\hat{\Omega}_t)$ across German RKI panels (Proposition 5).}",
        r"\label{tab:lambda_decomp}",
        r"\begin{tabular}{@{}lrrrrr@{}}",
        r"\toprule",
        r"Panel \& Window & $\mathrm{Var}(e_{\mathrm{num}})$ & $\mathrm{Var}(e_{\mathrm{den}})$ & Num.\ share & $q_{90}(e_{\mathrm{num}})$ & $q_{90}(e_{\Lambda})$ \\",
        r"\midrule",
    ]
    for k, lbl in [
        ("National_DE__CL-7d__overall", "DE CL-7d (overall)"),
        ("National_DE__CL-7d__worst_waves", "DE CL-7d (worst waves)"),
        ("All_16_States__CL-7d__overall", "16 States CL-7d (overall)"),
        ("All_16_States__CL-7d__worst_waves", "16 States CL-7d (worst waves)"),
        ("All_16_States__B1-CL-7d__worst_waves", r"16 States $B_1$ (worst waves)"),
    ]:
        v = s4["lambda_decomp"][k]
        lines3.append(
            f"{lbl} & {v['var_num']:.4f} & {v['var_den']:.4f} & {100*v['var_num_share_of_sum']:.1f}\\% & "
            f"{v['p90_num_log']:.3f} & {v['p90_lam_log']:.3f} \\\\"
        )
    lines3 += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    with open(os.path.join(TAB_DIR, "table_4_lambda_decomp.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines3) + "\n")

    # Supplementary Tables S1-S4
    # Table S1: Related Work
    s1_lines = [
        r"\begin{table}[!tbp]",
        r"\centering\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\caption{Comparison with the closest conformal prediction and epidemic nowcasting literature.}",
        r"\label{tab:s1_related}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}llllll@{}}",
        r"\toprule",
        r"Work & Feedback structure & Online / non-exch. & Uses $y_{t,d} \uparrow N_t$? & $\Lambda_t$ prop. & Dichotomy / stability \\",
        r"\midrule",
        r"Cand\`es, Lei, Ren (2023) & Static right censoring & No (exchangeable) & No & No & No \\",
        r"Liu, de Paula, Tamer (2025) & Static interval censoring & No (exchangeable) & No & No & No \\",
        r"Bao et al.\ (2024, CAP) & Selective delayed labels & Yes (FCR) & No & No & No \\",
        r"Wang \& Simeone (2026) & Random lag / capacity drop & Yes (OCRC/IPW) & No & No & Capacity scaling \\",
        r"Halabi \& Brandt (2026) & Fixed lag $\tau$ reveal & Yes (ACI) & No (blind $D$\,d) & No & $r=\tau/L$ linear \\",
        r"Silva (2026) & Batch ML + offline CQR & Rolling offline & No & No & Empirical only \\",
        r"\textbf{ET-ACI (this work)} & \textbf{Daily monotone lower bound} & \textbf{Yes (ACI / DtACI)} & \textbf{Yes ($\tau_t^U \ll D$)} & \textbf{Yes} & \textbf{Shift/Withhold + Nonlinear} \\",
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table}",
    ]
    with open(os.path.join(TAB_DIR, "table_s1_related_work.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(s1_lines) + "\n")

    # Table S2: Two-Sided Sensitivity (16 States CL-7d worst_waves)
    ts = s1["runs"]["All_16_States__CL-7d"]["twosided_worst_waves"]
    tp = ts["pareto"]
    s2_lines = [
        r"\begin{table}[!tbp]",
        r"\centering\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\caption{Two-sided 90\% prediction interval sensitivity on 16 States \texttt{CL-7d} worst-10\% waves ($\alpha_U=\alpha_L=0.05$, lower-margin floor $q_L \ge 0.02$). Static baseline coverage: " + f"{100*ts['static']['cov_mean']:.1f}\\%" + r" (mean two-sided log-width " + f"{ts['static']['width_mean']:.3f}" + r", IS90 " + f"{ts['static']['score_mean']:.3f}" + r").}",
        r"\label{tab:s2_twosided}",
        r"\begin{tabular}{@{}rrr@{}}",
        r"\toprule",
        r"Step size $\eta$ & Delayed cov ($w_2$, IS90) & ET cov ($w_2$, IS90) \\",
        r"\midrule",
    ]
    for pd, pe in zip(ts["delayed_curve"], ts["et_curve"]):
        s2_lines.append(
            f"{pd['eta']:.2f} & {100*pd['cov']:.1f}\\% ({pd['width']:.3f}, {pd['score']:.3f}) & "
            f"{100*pe['cov']:.1f}\\% ({pe['width']:.3f}, {pe['score']:.3f}) \\\\"
        )
    s2_lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    with open(os.path.join(TAB_DIR, "table_s2_twosided_sensitivity.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(s2_lines) + "\n")

    # Table S3: Proposition 4 Stability Grid
    s3_lines = [
        r"\begin{table}[!tbp]",
        r"\centering\footnotesize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\caption{Overall 90\% coverage and temporal margin SD $\mathrm{SD}(q_c^U)$ across 1,133 continuous days on 16 States RKI (Proposition 4; linear Schur threshold $\eta_{\mathrm{crit}} \approx 0.081$ for \texttt{CL-7d} and $0.083$ for $B_1$-\texttt{CL-7d}).}",
        r"\label{tab:s3_stability}",
        r"\begin{tabular}{@{}rrrrr@{}}",
        r"\toprule",
        r"Step $\eta$ & \texttt{CL-7d} Del cov (SD) & \texttt{CL-7d} ET cov (SD) & $B_1$ Del cov (SD) & $B_1$ ET cov (SD) \\",
        r"\midrule",
    ]
    c_sr, b_sr = s3["series"]["CL-7d"], s3["series"]["B1-CL-7d"]
    for i, eta in enumerate(s3["etas"]):
        if eta not in (0.01, 0.05, 0.073, 0.10, 0.20, 0.40, 0.75, 1.20):
            continue
        dc, ec = c_sr["delayed"][i], c_sr["et"][i]
        db, eb = b_sr["delayed"][i], b_sr["et"][i]
        s3_lines.append(
            f"{eta:.3f} & {100*dc['cov']:.1f}\\% ({dc['margin_sd']:.2f}) & {100*ec['cov']:.1f}\\% ({ec['margin_sd']:.2f}) & "
            f"{100*db['cov']:.1f}\\% ({db['margin_sd']:.2f}) & {100*eb['cov']:.1f}\\% ({eb['margin_sd']:.2f}) \\\\"
        )
    s3_lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    with open(os.path.join(TAB_DIR, "table_s3_stability_grid.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(s3_lines) + "\n")

    # Table S4: Per-Age-Stratum Breakdown (DE 6 Age Strata CL-7d worst waves)
    s4_lines = [
        r"\begin{table}[!tbp]",
        r"\centering\footnotesize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\caption{Per-age-stratum German RKI continuous evaluation (\texttt{CL-7d}, worst-10\% waves) across all six age strata from \texttt{00-04} to \texttt{80+}.}",
        r"\label{tab:s4_ages}",
        r"\begin{tabular}{@{}lrrrrr@{}}",
        r"\toprule",
        r"Age group & Static & Delayed peak ($w_D$) & ET interp ($w_D$) & Beat width ($w_{\mathrm{ET}}/w_D$) & ET-DtACI cov ($w$) \\",
        r"\midrule",
    ]
    for aname, ra in s1["per_age"].items():
        mc = ra["worst_waves"]["matched_at_peak"]
        hb = ra["worst_waves"]["halfwidth_beat"]
        dte = ra["dtaci"]["et_worst_waves"]
        wr = hb["width_ratio_discrete"]
        bw = hb["et_discrete_beat_point"]["width"] if hb["et_discrete_beat_point"] else float("nan")
        wr_s = f"{bw:.3f} ({wr:.2f}$\\times$)" if wr is not None else "--"
        s4_lines.append(
            f"\\texttt{{{aname}}} & {100*ra['static_worst_waves']['cov_mean']:.1f}\\% & "
            f"{100*mc['cov_delayed']:.1f}\\% ({mc['width_delayed']:.3f}) & "
            f"{100*mc['cov_et']:.1f}\\% ({mc['signed_gap_et_pp']:+.1f}\\,pp) & "
            f"{wr_s} & {100*dte['cov_mean']:.1f}\\% ({dte['width_mean']:.3f}) \\\\"
        )
    s4_lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    with open(os.path.join(TAB_DIR, "table_s4_age_strata.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(s4_lines) + "\n")


def main() -> None:
    t0 = time.perf_counter()
    os.makedirs(RES_DIR, exist_ok=True)
    rki = load_rki_continuous()

    print("Running Suite 1: Continuous RKI (16 States, DE, 6 Age Strata, & B5-NPE) + DtACI...", flush=True)
    s1 = run_suite1_rki_continuous(rki)

    print("Running Suite 2: Shift vs Withholding Dichotomy (RKI Isolated + T2 v2 + DtACI)...", flush=True)
    s2 = run_suite2_dichotomy(rki)

    print("Running Suite 3: Step-Size Stability Region (Proposition 4)...", flush=True)
    s3 = run_suite3_stability(rki)

    print("Running Suite 4: Lambda_t Decomposition & Lemma 1 tau(s)...", flush=True)
    s4 = run_suite4_decomp_and_tau(rki)

    make_all_figures(s1, s2, s3, s4)
    make_all_tables(s1, s2, s3, s4)

    def clean(o):
        if isinstance(o, np.ndarray):
            return None
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items() if clean(v) is not None}
        if isinstance(o, list):
            return [clean(x) for x in o]
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        return o

    res_path = os.path.join(RES_DIR, "etaci_formal_results.json")
    with open(res_path, "w", encoding="utf-8") as f:
        json.dump(clean({"suite1_rki": s1, "suite2_dichotomy": s2, "suite3_stability": s3, "suite4_decomp": s4,
                         "seconds": time.perf_counter() - t0}), f, indent=2)

    print("\n=== KEY VERIFIED RESULTS SUMMARY ===")
    for k, r in s1["runs"].items():
        mc = r["worst_waves"]["matched_at_peak"]
        hb = r["worst_waves"]["halfwidth_beat"]
        dt = r["dtaci"]
        print(f"[{k}] Static={100*r['static_worst_waves']['cov_mean']:.1f}% | DelayedPeak={100*mc['cov_delayed']:.1f}%(w={mc['width_delayed']:.3f}) -> ET={100*mc['cov_et']:.1f}% | BeatW={hb['width_ratio_discrete']} | DtACI: {100*dt['delayed_worst_waves']['cov_mean']:.1f}%({dt['delayed_worst_waves']['width_mean']:.3f}) vs ET-DtACI={100*dt['et_worst_waves']['cov_mean']:.1f}%({dt['et_worst_waves']['width_mean']:.3f})")
    print(f"\nCompleted in {time.perf_counter() - t0:.1f}s -> {res_path}")


if __name__ == "__main__":
    main()

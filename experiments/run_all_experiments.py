#!/usr/bin/env python3
"""
Run all formal experiments for the ET-ACI methodology paper (100% standalone, reads only `data/`):
  Suite 1: Continuous German RKI (1,334d, D=21, all 7 runs across DE, 16 States, 6 Age Strata;
           CL-7d, B1-CL-7d, B5-NPE; Full-Sample + Uniform Symmetric Oct 15 - Mar 15 Winter Waves;
           Static, Static+c, Empirical-Roll, Delayed/ET-ACI at stable eta=0.05 + DtACI + Nested-CV + Two-Sided).
  Suite 2: External Replication & Robustness:
           - Puerto Rico Dengue (`EB-CL-weekly`, strictly causal 8w feedback, scored on exact 26w finalized totals)
           - Raw un-preprocessed RKI (signed increments intact + 5% downward-revision stress test)
           - Long-horizon RKI (D=40, with Static+c & q0_U calibration diagnostics) + D=21 vs 80+d totals
  Suite 3: Shift vs. Withholding Dichotomy:
           - Isolated RKI (160 episodes, 10-date clustered CIs, stable eta=0.05 & DtACI)
           - Continuous-history non-frozen RKI (cal_end=111 < run_start=132, strictly causal lag-21 updates)
           - Self-contained T2 v2 (F0_v2 trained strictly on pre-eval :35)
           - Causal weekday-aligned backfill drop detector (d >= 4) across all 7 RKI regimes
  Suite 4: Stability Grid + Empirical Distributed-Lag Slopes (Prop 3), Covariance-Aware
           Lambda Decomposition (Prop 4), and 10-Start-Date Conditional Lemma 1 Curves.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from typing import List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

EXP_DIR = os.path.dirname(os.path.abspath(__file__))
PROJ_DIR = os.path.dirname(EXP_DIR)
sys.path.insert(0, os.path.join(PROJ_DIR, "src"))

from baselines import (  # noqa: E402
    compute_backfill_detector_roc,
    run_backfill_drop_detector,
    run_delayed_conformal_pid,
    run_empirical_rolling_baseline,
    run_static_inflation_curve,
)
from et_aci import (  # noqa: E402
    certification_identity,
    pinball_loss,
    pinball_loss_raw,
    run_dtaci_conformal,
    run_nested_cv_conformal,
    run_one_sided_conformal,
    run_two_sided_conformal,
)
from lambda_prop import decompose_lambda_error, evaluate_lambda_propagation  # noqa: E402
from rki_data import (  # noqa: E402
    DELAY_MAX,
    build_7d_nowcasts,
    build_weekly_dengue_nowcasts,
    inject_shock,
    load_pr_dengue,
    load_rki_continuous,
    load_rki_raw,
)
from stats_bootstrap import (  # noqa: E402
    block_bootstrap_pair,
    clustered_mean_ci,
    define_dengue_high_season,
    define_rki_winter_waves,
    pareto_hull_and_halfwidth,
    summarize_unclamped_comparison,
)

DATA_DIR = os.path.join(PROJ_DIR, "data")
RES_DIR = os.path.join(PROJ_DIR, "results")
TAB_DIR = os.path.join(PROJ_DIR, "paper", "tables")
FIG_DIR = os.path.join(PROJ_DIR, "paper", "figures")

ETA_GRID = [0.0, 0.01, 0.02, 0.05, 0.073, 0.10, 0.15, 0.20, 0.35, 0.60, 1.00]
STAB_ETAS = [0.01, 0.02, 0.05, 0.073, 0.10, 0.15, 0.20, 0.40, 0.75, 1.20]
DENSE_ETAS = [0.0, 0.01, 0.02, 0.05, 0.073, 0.10, 0.15, 0.20, 0.30, 0.40, 0.55, 0.75, 1.00, 1.20]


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
            "margin_sd": float(sl.get("margin_sd", 0.0)),
        })
    return pts


def _retro_high_err_mask(st: np.ndarray, sh: np.ndarray, cal_start: int, eval_start: int, eval_end: int, H: int) -> np.ndarray:
    """Retrospective descriptive stress-block diagnostic (Supplement Table S5 only)."""
    res_cal = np.log1p(st[:, cal_start : eval_start - H]) - np.log1p(np.maximum(sh[:, cal_start : eval_start - H], 0.0))
    q0_tmp = max(float(np.quantile(res_cal, 0.90)), 0.03)
    errU_tmp = st > np.expm1(np.log1p(np.maximum(sh, 0.0)) + q0_tmp)
    mask = np.zeros_like(st, dtype=bool)
    for i in range(st.shape[0]):
        blocks = [(float(errU_tmp[i, s0 : s0 + 14].mean()), s0) for s0 in range(eval_start, eval_end - 14, 14)]
        blocks.sort(reverse=True)
        for _, s0 in blocks[:8]:
            mask[i, s0 : s0 + 14] = True
    return mask


# ---------------------------------------------------------------------------
# Suite 1: Continuous RKI (Preprocessed D=21, All 7 Runs)
# ---------------------------------------------------------------------------
def _eval_panel_run(
    pc: np.ndarray,
    st_obs: np.ndarray,
    sh: np.ndarray,
    ot: np.ndarray | None,
    oh: np.ndarray | None,
    dates: np.ndarray,
    H: int,
    cal_start: int,
    eval_start: int,
    eval_end: int,
    st_eval: np.ndarray | None = None,
    include_twosided: bool = False,
    allow_negative_revisions: bool = False,
) -> tuple[dict, dict]:
    y_score = st_obs if st_eval is None else st_eval
    N_l, T = st_obs.shape
    sl = slice(eval_start, eval_end)
    w_winter = define_rki_winter_waves(dates, N_l, eval_start, eval_end)
    w_retro = _retro_high_err_mask(y_score, sh, cal_start, eval_start, eval_end, H)
    masks = {"winter_waves": w_winter, "retro_high_err": w_retro}

    res = run_one_sided_conformal(
        pc, st_obs, sh, H=H, cal_start=cal_start, cal_end=eval_start - H,
        eval_start=eval_start, eval_end=eval_end, etas=ETA_GRID,
        window_masks=masks, return_trajectories=True,
        allow_negative_revisions=allow_negative_revisions, y_eval=y_score,
    )
    dt_res = run_dtaci_conformal(
        pc, st_obs, sh, H=H, cal_start=cal_start, cal_end=eval_start - H,
        eval_start=eval_start, eval_end=eval_end, window_masks=masks,
        return_trajectories=True, allow_negative_revisions=allow_negative_revisions, y_eval=y_score,
    )
    nc_res = run_nested_cv_conformal(
        pc, st_obs, sh, H=H, cal_start=cal_start, cal_end=eval_start - H,
        eval_start=eval_start, eval_end=eval_end, window_masks=masks,
        return_trajectories=True, allow_negative_revisions=allow_negative_revisions, y_eval=y_score,
    )
    pid01_res = run_delayed_conformal_pid(
        st_obs, sh, H=H, cal_start=cal_start, cal_end=eval_start - H,
        eval_start=eval_start, eval_end=eval_end, eta=0.01, ki=0.05, window_masks=masks,
        return_trajectories=True, y_eval=y_score,
    )
    pid05_res = run_delayed_conformal_pid(
        st_obs, sh, H=H, cal_start=cal_start, cal_end=eval_start - H,
        eval_start=eval_start, eval_end=eval_end, eta=0.05, ki=0.05, window_masks=masks,
        return_trajectories=True, y_eval=y_score,
    )
    emp_res = run_empirical_rolling_baseline(
        st_obs, sh, H=H, cal_start=cal_start, cal_end=eval_start - H,
        eval_start=eval_start, eval_end=eval_end, roll_win=60, window_masks=masks,
        return_trajectories=True, y_eval=y_score,
    )
    stat_inf = run_static_inflation_curve(
        st_obs, sh, res["q0_U"], eval_start, eval_end, window_masks=masks, y_eval=y_score,
    )

    def pack_fixed(win_key: str | None) -> dict:
        out_f = {}
        mk_act = None if win_key is None else masks[win_key][:, sl]
        for eta in (0.01, 0.02, 0.05, 0.10):
            da, ea = res["Delayed-ACI"][eta], res["ET-ACI"][eta]
            sd = da["overall"] if win_key is None else da["windows"][win_key]
            se = ea["overall"] if win_key is None else ea["windows"][win_key]
            comp = summarize_unclamped_comparison(sd["cov_mean"], se["cov_mean"], sd["width_mean"], se["width_mean"])
            comp["score_delayed"] = float(sd["score_mean"])
            comp["score_et"] = float(se["score_mean"])
            comp["score_raw_delayed"] = float(sd["score_raw_mean"])
            comp["score_raw_et"] = float(se["score_raw_mean"])
            comp["bb"] = block_bootstrap_pair(
                ea["cov_full"][:, sl], da["cov_full"][:, sl],
                ea["qU_traj"][:, sl], da["qU_traj"][:, sl],
                ea["pb_full"][:, sl], da["pb_full"][:, sl],
                block_len=28, active_mask=mk_act,
            )
            if win_key is None:
                comp["diag_delayed"] = da["diag"]
                comp["diag_et"] = ea["diag"]
            out_f[f"eta_{eta:.2f}"] = comp

        dd, ed = dt_res["Delayed-DtACI"], dt_res["ET-DtACI"]
        sdd = dd["overall"] if win_key is None else dd["windows"][win_key]
        sed = ed["overall"] if win_key is None else ed["windows"][win_key]
        dt_comp = summarize_unclamped_comparison(sdd["cov_mean"], sed["cov_mean"], sdd["width_mean"], sed["width_mean"])
        dt_comp["score_delayed"] = float(sdd["score_mean"])
        dt_comp["score_et"] = float(sed["score_mean"])
        dt_comp["score_raw_delayed"] = float(sdd["score_raw_mean"])
        dt_comp["score_raw_et"] = float(sed["score_raw_mean"])
        dt_comp["bb"] = block_bootstrap_pair(
            ed["cov_full"][:, sl], dd["cov_full"][:, sl],
            ed["qU_traj"][:, sl], dd["qU_traj"][:, sl],
            ed["pb_full"][:, sl], dd["pb_full"][:, sl],
            block_len=28, active_mask=mk_act,
        )

        st_blk = res["Static"]["overall"] if win_key is None else res["Static"]["windows"][win_key]
        er_blk = emp_res["overall"] if win_key is None else emp_res["windows"][win_key]
        ncd, nce = nc_res["Delayed-NestedCV"], nc_res["ET-NestedCV"]
        ncd_blk = ncd["overall"] if win_key is None else ncd["windows"][win_key]
        nce_blk = nce["overall"] if win_key is None else nce["windows"][win_key]
        p01_blk = pid01_res["overall"] if win_key is None else pid01_res["windows"][win_key]
        p05_blk = pid05_res["overall"] if win_key is None else pid05_res["windows"][win_key]

        nc_bb = block_bootstrap_pair(
            nce["cov_full"][:, sl], ncd["cov_full"][:, sl],
            nce["qU_traj"][:, sl], ncd["qU_traj"][:, sl],
            nce["pb_full"][:, sl], ncd["pb_full"][:, sl],
            block_len=28, active_mask=mk_act,
        )
        et05_vs_pid05_bb = block_bootstrap_pair(
            res["ET-ACI"][0.05]["cov_full"][:, sl], pid05_res["cov_full"][:, sl],
            res["ET-ACI"][0.05]["qU_traj"][:, sl], pid05_res["qU_traj"][:, sl],
            res["ET-ACI"][0.05]["pb_full"][:, sl], pid05_res["pb_full"][:, sl],
            block_len=28, active_mask=mk_act,
        )

        return {
            "static": {"cov": float(st_blk["cov_mean"]), "width": float(st_blk["width_mean"]), "score": float(st_blk["score_mean"]), "score_raw": float(st_blk["score_raw_mean"])},
            "emp_roll": {"cov": float(er_blk["cov_mean"]), "width": float(er_blk["width_mean"]), "score": float(er_blk["score_mean"]), "score_raw": float(er_blk["score_raw_mean"])},
            "pid_001": {"cov": float(p01_blk["cov_mean"]), "width": float(p01_blk["width_mean"]), "score": float(p01_blk["score_mean"]), "score_raw": float(p01_blk["score_raw_mean"])},
            "pid_005": {"cov": float(p05_blk["cov_mean"]), "width": float(p05_blk["width_mean"]), "score": float(p05_blk["score_mean"]), "score_raw": float(p05_blk["score_raw_mean"]), "et05_vs_pid05_bb": et05_vs_pid05_bb},
            "fixed": out_f,
            "dtaci": dt_comp,
            "nested_cv": {
                "delayed": {"cov": float(ncd_blk["cov_mean"]), "width": float(ncd_blk["width_mean"]), "score": float(ncd_blk["score_mean"]), "score_raw": float(ncd_blk["score_raw_mean"]), "eta_mean": ncd["selected_eta_mean"]},
                "et": {"cov": float(nce_blk["cov_mean"]), "width": float(nce_blk["width_mean"]), "score": float(nce_blk["score_mean"]), "score_raw": float(nce_blk["score_raw_mean"]), "eta_mean": nce["selected_eta_mean"]},
                "bb": nc_bb,
            },
            "pareto": pareto_hull_and_halfwidth(
                _curve_points(res["Delayed-ACI"], ETA_GRID, win_key),
                _curve_points(res["ET-ACI"], ETA_GRID, win_key),
                ref_eta_d=0.05,
            ),
        }

    entry = {
        "n_loc": int(N_l),
        "n_eval_days": int(eval_end - eval_start),
        "n_winter_obs": int(w_winter.sum()),
        "q0_U": float(res["q0_U"]),
        "S_overall": pack_fixed(None),
        "S_winter": pack_fixed("winter_waves"),
        "S_retro": pack_fixed("retro_high_err"),
    }

    pcurve = {
        "S_delayed_winter": _curve_points(res["Delayed-ACI"], ETA_GRID, "winter_waves"),
        "S_et_winter": _curve_points(res["ET-ACI"], ETA_GRID, "winter_waves"),
        "S_static_inf_winter": [p["windows"]["winter_waves"] for p in stat_inf],
        "S_emp_roll_winter": entry["S_winter"]["emp_roll"],
        "S_dtaci_delayed_winter": {
            "cov": float(dt_res["Delayed-DtACI"]["windows"]["winter_waves"]["cov_mean"]),
            "width": float(dt_res["Delayed-DtACI"]["windows"]["winter_waves"]["width_mean"]),
        },
        "S_dtaci_et_winter": {
            "cov": float(dt_res["ET-DtACI"]["windows"]["winter_waves"]["cov_mean"]),
            "width": float(dt_res["ET-DtACI"]["windows"]["winter_waves"]["width_mean"]),
        },
        "S_nested_delayed_winter": entry["S_winter"]["nested_cv"]["delayed"],
        "S_nested_et_winter": entry["S_winter"]["nested_cv"]["et"],
        "S_pid05_winter": entry["S_winter"]["pid_005"],
    }

    if ot is not None and oh is not None:
        lam_curves = {"Delayed-ACI": {}, "ET-ACI": {}}
        for eta in ETA_GRID:
            ef = float(eta)
            lam_curves["Delayed-ACI"][ef] = evaluate_lambda_propagation(
                res["Delayed-ACI"][ef]["U_traj"], y_score, sh, ot, oh, eval_start, eval_end, masks, return_trajectories=(ef in (0.02, 0.05, 0.10)),
            )
            lam_curves["ET-ACI"][ef] = evaluate_lambda_propagation(
                res["ET-ACI"][ef]["U_traj"], y_score, sh, ot, oh, eval_start, eval_end, masks, return_trajectories=(ef in (0.02, 0.05, 0.10)),
            )
        lam_st = evaluate_lambda_propagation(res["Static"]["U_traj"], y_score, sh, ot, oh, eval_start, eval_end, masks)
        lam_er = evaluate_lambda_propagation(emp_res["U_traj"], y_score, sh, ot, oh, eval_start, eval_end, masks)
        lam_dt_d = evaluate_lambda_propagation(dt_res["Delayed-DtACI"]["U_traj"], y_score, sh, ot, oh, eval_start, eval_end, masks, return_trajectories=True)
        lam_dt_e = evaluate_lambda_propagation(dt_res["ET-DtACI"]["U_traj"], y_score, sh, ot, oh, eval_start, eval_end, masks, return_trajectories=True)

        def pack_lam(win_key: str | None) -> dict:
            out_l = {}
            mk_act = None if win_key is None else masks[win_key][:, sl]
            for eta in (0.02, 0.05, 0.10):
                ld, le = lam_curves["Delayed-ACI"][eta], lam_curves["ET-ACI"][eta]
                sd = ld["overall"] if win_key is None else ld["windows"][win_key]
                se = le["overall"] if win_key is None else le["windows"][win_key]
                comp = summarize_unclamped_comparison(sd["cov_mean"], se["cov_mean"], sd["width_mean"], se["width_mean"])
                comp["score_delayed"] = float(sd["score_mean"])
                comp["score_et"] = float(se["score_mean"])
                comp["bb"] = block_bootstrap_pair(
                    le["cov_full"][:, sl], ld["cov_full"][:, sl],
                    le["w_full"][:, sl], ld["w_full"][:, sl],
                    le["pb_full"][:, sl], ld["pb_full"][:, sl],
                    block_len=28, active_mask=mk_act,
                )
                out_l[f"eta_{eta:.2f}"] = comp
            sdd = lam_dt_d["overall"] if win_key is None else lam_dt_d["windows"][win_key]
            sed = lam_dt_e["overall"] if win_key is None else lam_dt_e["windows"][win_key]
            dtc = summarize_unclamped_comparison(sdd["cov_mean"], sed["cov_mean"], sdd["width_mean"], sed["width_mean"])
            dtc["score_delayed"] = float(sdd["score_mean"])
            dtc["score_et"] = float(sed["score_mean"])
            dtc["bb"] = block_bootstrap_pair(
                lam_dt_e["cov_full"][:, sl], lam_dt_d["cov_full"][:, sl],
                lam_dt_e["w_full"][:, sl], lam_dt_d["w_full"][:, sl],
                lam_dt_e["pb_full"][:, sl], lam_dt_d["pb_full"][:, sl],
                block_len=28, active_mask=mk_act,
            )
            st_b = lam_st["overall"] if win_key is None else lam_st["windows"][win_key]
            er_b = lam_er["overall"] if win_key is None else lam_er["windows"][win_key]
            return {
                "static": {"cov": float(st_b["cov_mean"]), "width": float(st_b["width_mean"]), "score": float(st_b["score_mean"])},
                "emp_roll": {"cov": float(er_b["cov_mean"]), "width": float(er_b["width_mean"]), "score": float(er_b["score_mean"])},
                "fixed": out_l,
                "dtaci": dtc,
            }

        entry["L_overall"] = pack_lam(None)
        entry["L_winter"] = pack_lam("winter_waves")

        def l_pts(md: dict, wk: str) -> list[dict]:
            return [
                {"eta": float(e), "cov": float(md[float(e)]["windows"][wk]["cov_mean"]),
                 "width": float(md[float(e)]["windows"][wk]["width_mean"]),
                 "score": float(md[float(e)]["windows"][wk]["score_mean"]), "margin_sd": 0.0}
                for e in ETA_GRID
            ]

        pcurve["L_delayed_winter"] = l_pts(lam_curves["Delayed-ACI"], "winter_waves")
        pcurve["L_et_winter"] = l_pts(lam_curves["ET-ACI"], "winter_waves")
        pcurve["L_static_winter"] = lam_st["windows"]["winter_waves"]
        pcurve["L_emp_roll_winter"] = lam_er["windows"]["winter_waves"]
        pcurve["L_dtaci_delayed_winter"] = lam_dt_d["windows"]["winter_waves"]
        pcurve["L_dtaci_et_winter"] = lam_dt_e["windows"]["winter_waves"]

    if include_twosided:
        ts = run_two_sided_conformal(pc, st_obs, sh, H=H, cal_start=cal_start, cal_end=eval_start - H, eval_start=eval_start, eval_end=eval_end, etas=ETA_GRID, window_masks=masks, y_eval=y_score)
        entry["twosided_winter"] = {
            "static": ts["Static"]["windows"]["winter_waves"],
            "delayed_curve": _curve_points(ts["Delayed-ACI"], ETA_GRID, "winter_waves"),
            "et_curve": _curve_points(ts["ET-ACI"], ETA_GRID, "winter_waves"),
        }

    return entry, pcurve


def run_suite1_rki_continuous(rki: dict) -> dict:
    dow = rki["dow"]
    dates = rki["dates"]
    T = len(dow)
    cal_start, eval_start, eval_end = 40, 180, T - DELAY_MAX

    out = {"eval_days": eval_end - eval_start, "runs": {}, "plot_curves": {}, "per_age": {}}
    for lgroup, sub_m in [
        ("National_DE", rki["de_00plus"][None, :, :]),
        ("All_16_States", rki["states_00plus"]),
        ("DE_6_Age_Strata", rki["de_ages"]),
    ]:
        n_l = sub_m.shape[0]
        for mtype in ("CL-7d", "B1-CL-7d"):
            built = build_7d_nowcasts(sub_m, np.zeros((n_l, T)), dow, mtype, min_c=cal_start, delay_max=DELAY_MAX)
            inc_2s = (lgroup == "All_16_States" and mtype == "CL-7d")
            entry, pcurve = _eval_panel_run(
                built["partial_cum"], built["S_obs_H"], built["S_hat"],
                built["Omega_true"], built["Omega_hat"], dates, DELAY_MAX,
                cal_start, eval_start, eval_end, st_eval=built["S_true"], include_twosided=inc_2s,
            )
            key = f"{lgroup}__{mtype}"
            out["runs"][key] = entry
            out["plot_curves"][key] = pcurve

            if lgroup == "DE_6_Age_Strata":
                out["per_age"][mtype] = {}
                for idx_a, aname in enumerate(rki["age_names"]):
                    e_a, _ = _eval_panel_run(
                        built["partial_cum"][idx_a : idx_a + 1], built["S_obs_H"][idx_a : idx_a + 1],
                        built["S_hat"][idx_a : idx_a + 1], built["Omega_true"][idx_a : idx_a + 1],
                        built["Omega_hat"][idx_a : idx_a + 1], dates, DELAY_MAX,
                        cal_start, eval_start, eval_end, st_eval=built["S_true"][idx_a : idx_a + 1],
                    )
                    e_a["median_daily_count"] = float(np.median(sub_m[idx_a].sum(axis=1)))
                    out["per_age"][mtype][aname] = e_a

    # External frozen neural posterior check: B5-NPE on National DE
    b5 = np.load(os.path.join(DATA_DIR, "b5_rki_de_predictions.npz"), allow_pickle=False)
    c_idx = b5["c_indices"]
    built_de = build_7d_nowcasts(rki["de_00plus"][None, :, :], np.zeros((1, T)), dow, "CL-7d", min_c=cal_start, delay_max=DELAY_MAX)
    sh_b5 = built_de["S_hat"].copy()
    sh_b5[0, c_idx] = b5["s_med"]
    raw_q90_arr = np.zeros(T, dtype=np.float64)
    raw_q90_arr[c_idx] = b5["s_q90"]
    sl = slice(eval_start, eval_end)
    w_de_win = define_rki_winter_waves(dates, 1, eval_start, eval_end)[0, sl]
    entry_b5, pcurve_b5 = _eval_panel_run(
        built_de["partial_cum"], built_de["S_obs_H"], sh_b5,
        built_de["Omega_true"], built_de["Omega_hat"], dates, DELAY_MAX,
        cal_start=83, eval_start=eval_start, eval_end=eval_end, st_eval=built_de["S_true"],
    )
    entry_b5["raw_b5_q90_overall"] = {
        "cov": float(np.mean(built_de["S_true"][0, sl] <= raw_q90_arr[sl])),
        "score": float(np.mean(pinball_loss(built_de["S_true"][0, sl], raw_q90_arr[sl]))),
    }
    entry_b5["raw_b5_q90_winter"] = {
        "cov": float(np.mean(built_de["S_true"][0, sl][w_de_win] <= raw_q90_arr[sl][w_de_win])),
        "score": float(np.mean(pinball_loss(built_de["S_true"][0, sl][w_de_win], raw_q90_arr[sl][w_de_win]))),
    }
    out["runs"]["National_DE__B5-NPE"] = entry_b5
    out["plot_curves"]["National_DE__B5-NPE"] = pcurve_b5

    # Real RKI epidemiological surge & holiday episode audit on 16-State CL-7d (calendar-defined)
    b16 = build_7d_nowcasts(rki["states_00plus"], np.zeros((16, T)), dow, "CL-7d", min_c=cal_start, delay_max=DELAY_MAX)
    r16_ep = run_one_sided_conformal(
        b16["partial_cum"], b16["S_obs_H"], b16["S_hat"], H=DELAY_MAX,
        cal_start=cal_start, cal_end=eval_start - DELAY_MAX, eval_start=eval_start, eval_end=eval_end,
        etas=(0.01, 0.05), return_trajectories=True,
    )
    nc16_ep = run_nested_cv_conformal(
        b16["partial_cum"], b16["S_obs_H"], b16["S_hat"], H=DELAY_MAX,
        cal_start=cal_start, cal_end=eval_start - DELAY_MAX, eval_start=eval_start, eval_end=eval_end,
        return_trajectories=True,
    )
    er16_ep = run_empirical_rolling_baseline(
        b16["S_obs_H"], b16["S_hat"], H=DELAY_MAX, cal_start=cal_start, cal_end=eval_start - DELAY_MAX,
        eval_start=eval_start, eval_end=eval_end, roll_win=60, return_trajectories=True,
    )
    pid16_ep = run_delayed_conformal_pid(
        b16["S_obs_H"], b16["S_hat"], H=DELAY_MAX, cal_start=cal_start, cal_end=eval_start - DELAY_MAX,
        eval_start=eval_start, eval_end=eval_end, eta=0.05, ki=0.05, return_trajectories=True,
    )

    ep_defs = [
        ("nov_dec_2021_delta_omicron", "Delta/Omicron surge (Nov--Dec 2021)", "2021-11-01", "2021-12-31"),
        ("sep_oct_2022_autumn", "Autumn surge (15 Sep--31 Oct 2022)", "2022-09-15", "2022-10-31"),
        ("nov_dec_2023_winter", "Winter surge (Nov--Dec 2023)", "2023-11-01", "2023-12-31"),
        ("dec20_jan10_holidays", "Year-end holidays (20 Dec--10 Jan, all yrs)", None, None),
    ]
    real_episodes = {}
    for ek, elbl, d0, d1 in ep_defs:
        if d0 is None:
            m_d = np.array([((dates[c][5:] >= "12-20") or (dates[c][5:] <= "01-10")) and (eval_start <= c < eval_end) for c in range(T)])
        else:
            m_d = np.array([(d0 <= dates[c] <= d1) and (eval_start <= c < eval_end) for c in range(T)])
        mm = np.broadcast_to(m_d[None, :], (16, T))

        def _ep_stat(u_tr: np.ndarray, q_tr: np.ndarray) -> dict:
            cov_b = (b16["S_obs_H"][mm] <= u_tr[mm])
            return {
                "cov": float(cov_b.mean()),
                "misses": int((~cov_b).sum()),
                "n_obs": int(mm.sum()),
                "width": float(q_tr[mm].mean()),
                "score": float(pinball_loss(b16["S_obs_H"][mm], u_tr[mm]).mean()),
            }

        real_episodes[ek] = {
            "label": elbl,
            "n_days": int(m_d.sum()),
            "static": _ep_stat(r16_ep["Static"]["U_traj"], np.full((16, T), r16_ep["q0_U"])),
            "emp_roll": _ep_stat(er16_ep["U_traj"], er16_ep["qU_traj"]),
            "del_01": _ep_stat(r16_ep["Delayed-ACI"][0.01]["U_traj"], r16_ep["Delayed-ACI"][0.01]["qU_traj"]),
            "et_01": _ep_stat(r16_ep["ET-ACI"][0.01]["U_traj"], r16_ep["ET-ACI"][0.01]["qU_traj"]),
            "del_05": _ep_stat(r16_ep["Delayed-ACI"][0.05]["U_traj"], r16_ep["Delayed-ACI"][0.05]["qU_traj"]),
            "et_05": _ep_stat(r16_ep["ET-ACI"][0.05]["U_traj"], r16_ep["ET-ACI"][0.05]["qU_traj"]),
            "pid_05": _ep_stat(pid16_ep["U_traj"], pid16_ep["qU_traj"]),
            "del_ncv": _ep_stat(nc16_ep["Delayed-NestedCV"]["U_traj"], nc16_ep["Delayed-NestedCV"]["qU_traj"]),
            "et_ncv": _ep_stat(nc16_ep["ET-NestedCV"]["U_traj"], nc16_ep["ET-NestedCV"]["qU_traj"]),
        }
    out["real_episodes"] = real_episodes

    # Ablations on 16-State CL-7d: (a) Lag-0-only trigger vs full-lag ET-ACI, (b) DtACI lr_w sensitivity
    w16 = define_rki_winter_waves(dates, 16, eval_start, eval_end)
    r_lag0 = run_one_sided_conformal(
        b16["partial_cum"], b16["S_obs_H"], b16["S_hat"], H=DELAY_MAX,
        cal_start=cal_start, cal_end=eval_start - DELAY_MAX, eval_start=eval_start, eval_end=eval_end,
        etas=(0.05,), window_masks={"winter_waves": w16}, max_trigger_lag=0,
    )
    dt_lr_grid = {}
    for lrw in (2.0, 10.0, 30.0):
        dt_g = run_dtaci_conformal(
            b16["partial_cum"], b16["S_obs_H"], b16["S_hat"], H=DELAY_MAX,
            cal_start=cal_start, cal_end=eval_start - DELAY_MAX, eval_start=eval_start, eval_end=eval_end,
            window_masks={"winter_waves": w16}, lr_w=lrw,
        )
        dt_lr_grid[f"lr_{int(lrw)}"] = {
            "lr_w": float(lrw),
            "delayed_ov": dt_g["Delayed-DtACI"]["overall"],
            "et_ov": dt_g["ET-DtACI"]["overall"],
            "delayed_win": dt_g["Delayed-DtACI"]["windows"]["winter_waves"],
            "et_win": dt_g["ET-DtACI"]["windows"]["winter_waves"],
            "weights_delayed": dt_g["Delayed-DtACI"]["final_weights_mean"],
            "weights_et": dt_g["ET-DtACI"]["final_weights_mean"],
        }
    out["ablations_16st"] = {
        "lag0_only_eta05_ov": r_lag0["ET-ACI"][0.05]["overall"],
        "lag0_only_eta05_win": r_lag0["ET-ACI"][0.05]["windows"]["winter_waves"],
        "dtaci_lr_sensitivity": dt_lr_grid,
    }

    # Sensitivity 1: Empirical-Roll window sweep (60..365 + expanding) on 16-State CL-7d
    emp_sweep = {}
    er365_ep = None
    for rw in (60, 90, 120, 180, 365, None):
        rkey = f"w{rw}" if rw is not None else "expanding"
        er_w = run_empirical_rolling_baseline(
            b16["S_obs_H"], b16["S_hat"], H=DELAY_MAX,
            cal_start=cal_start, cal_end=eval_start - DELAY_MAX,
            eval_start=eval_start, eval_end=eval_end, roll_win=rw,
            window_masks={"winter_waves": w16}, return_trajectories=(rw == 365),
        )
        if rw == 365:
            er365_ep = er_w
        emp_sweep[rkey] = {
            "roll_win": rw if rw is not None else "expanding",
            "overall": {
                "cov": float(er_w["overall"]["cov_mean"]),
                "width": float(er_w["overall"]["width_mean"]),
                "score": float(er_w["overall"]["score_mean"]),
                "score_raw": float(er_w["overall"]["score_raw_mean"]),
            },
            "winter": {
                "cov": float(er_w["windows"]["winter_waves"]["cov_mean"]),
                "width": float(er_w["windows"]["winter_waves"]["width_mean"]),
                "score": float(er_w["windows"]["winter_waves"]["score_mean"]),
                "score_raw": float(er_w["windows"]["winter_waves"]["score_raw_mean"]),
            },
        }
    out["emp_roll_window_sweep_16st"] = emp_sweep

    # Sensitivity 2: Calendar-year breakdown (2021-2024) on 16-State CL-7d
    years_arr = np.array([int(str(dt)[:4]) for dt in dates], dtype=np.int64)
    cal_years = {}
    for yr in (2021, 2022, 2023, 2024):
        m_yr = (years_arr == yr) & (np.arange(T) >= eval_start) & (np.arange(T) < eval_end)
        mm_yr = np.broadcast_to(m_yr[None, :], (16, T))

        def _yr_stat(res_obj: dict) -> dict:
            return {
                "cov": float(res_obj["cov_full"][mm_yr].mean()),
                "width": float(res_obj["qU_traj"][mm_yr].mean()),
                "score": float(res_obj["pb_full"][mm_yr].mean()),
            }

        cal_years[str(yr)] = {
            "n_days": int(m_yr.sum()),
            "static": _yr_stat(r16_ep["Static"]),
            "emp_roll_60": _yr_stat(er16_ep),
            "emp_roll_365": _yr_stat(er365_ep),
            "del_01": _yr_stat(r16_ep["Delayed-ACI"][0.01]),
            "et_01": _yr_stat(r16_ep["ET-ACI"][0.01]),
            "del_05": _yr_stat(r16_ep["Delayed-ACI"][0.05]),
            "et_05": _yr_stat(r16_ep["ET-ACI"][0.05]),
            "del_ncv": _yr_stat(nc16_ep["Delayed-NestedCV"]),
            "et_ncv": _yr_stat(nc16_ep["ET-NestedCV"]),
        }
    out["calendar_year_breakdown_16st"] = cal_years

    # Sensitivity 3: Block-length sensitivity (28, 84, 168d) & additional 28d paired CIs on 16-State CL-7d
    sl16 = slice(eval_start, eval_end)
    w16_sl = w16[:, sl16]

    def _pair_ci(a_obj: dict, b_obj: dict, bl: int, mk=None) -> dict:
        return block_bootstrap_pair(
            a_obj["cov_full"][:, sl16], b_obj["cov_full"][:, sl16],
            a_obj["qU_traj"][:, sl16], b_obj["qU_traj"][:, sl16],
            a_obj["pb_full"][:, sl16], b_obj["pb_full"][:, sl16],
            block_len=bl, active_mask=mk,
        )

    blk_sens = {}
    for bl in (28, 84, 168):
        blk_sens[f"block_{bl}d"] = {
            "et05_minus_del05": _pair_ci(r16_ep["ET-ACI"][0.05], r16_ep["Delayed-ACI"][0.05], bl),
            "et01_minus_del01": _pair_ci(r16_ep["ET-ACI"][0.01], r16_ep["Delayed-ACI"][0.01], bl),
            "etncv_minus_delncv": _pair_ci(nc16_ep["ET-NestedCV"], nc16_ep["Delayed-NestedCV"], bl),
        }
    out["block_length_sensitivity_16st"] = blk_sens

    out["paired_28d_cis_16st"] = {
        "overall": {
            "et_ncv_minus_static": _pair_ci(nc16_ep["ET-NestedCV"], r16_ep["Static"], 28),
            "et_ncv_minus_emp60": _pair_ci(nc16_ep["ET-NestedCV"], er16_ep, 28),
            "et_ncv_minus_emp365": _pair_ci(nc16_ep["ET-NestedCV"], er365_ep, 28),
            "et01_minus_static": _pair_ci(r16_ep["ET-ACI"][0.01], r16_ep["Static"], 28),
            "et05_minus_static": _pair_ci(r16_ep["ET-ACI"][0.05], r16_ep["Static"], 28),
        },
        "winter": {
            "et_ncv_minus_static": _pair_ci(nc16_ep["ET-NestedCV"], r16_ep["Static"], 28, w16_sl),
            "et_ncv_minus_emp60": _pair_ci(nc16_ep["ET-NestedCV"], er16_ep, 28, w16_sl),
            "et_ncv_minus_emp365": _pair_ci(nc16_ep["ET-NestedCV"], er365_ep, 28, w16_sl),
            "et01_minus_static": _pair_ci(r16_ep["ET-ACI"][0.01], r16_ep["Static"], 28, w16_sl),
            "et05_minus_static": _pair_ci(r16_ep["ET-ACI"][0.05], r16_ep["Static"], 28, w16_sl),
        },
    }
    return out


# ---------------------------------------------------------------------------
# Suite 2: External PR Dengue (EB-CL, Zero Lookahead) + Raw RKI (+ 5% Stress) + D=40 / 80+d
# ---------------------------------------------------------------------------
def run_suite2_external_and_robustness(rki: dict, raw: dict, den: dict) -> dict:
    # A. Puerto Rico Dengue (EB-CL-weekly, causal updates strictly on 8w y_obs_H, scored on 26w y_final)
    bd = build_weekly_dengue_nowcasts(den["weekly_inc"], den["y_ov"], delay_max=8, min_c=64)
    pc_d, y8_d, yf26_d, nh_d = bd["partial_cum"], bd["y_obs_H"], bd["y_final"], bd["N_hat"]
    Tw = yf26_d.shape[1]
    ev_st_d, ev_ed_d = 104, Tw - 8
    sl_d = slice(ev_st_d, ev_ed_d)
    hi_mask = define_dengue_high_season(den["dates"], ev_st_d, ev_ed_d)

    r_den = run_one_sided_conformal(
        pc_d, y8_d, nh_d, H=8, cal_start=64, cal_end=ev_st_d - 8,
        eval_start=ev_st_d, eval_end=ev_ed_d, etas=ETA_GRID,
        window_masks={"high_season": hi_mask}, return_trajectories=True, y_eval=yf26_d,
    )
    dt_den = run_dtaci_conformal(
        pc_d, y8_d, nh_d, H=8, cal_start=64, cal_end=ev_st_d - 8,
        eval_start=ev_st_d, eval_end=ev_ed_d, window_masks={"high_season": hi_mask},
        return_trajectories=True, y_eval=yf26_d,
    )
    er_den = run_empirical_rolling_baseline(
        y8_d, nh_d, H=8, cal_start=64, cal_end=ev_st_d - 8,
        eval_start=ev_st_d, eval_end=ev_ed_d, roll_win=52, window_masks={"high_season": hi_mask}, y_eval=yf26_d,
    )
    si_den = run_static_inflation_curve(
        y8_d, nh_d, r_den["q0_U"], ev_st_d, ev_ed_d, window_masks={"high_season": hi_mask}, y_eval=yf26_d,
    )
    nc_den = run_nested_cv_conformal(
        pc_d, y8_d, nh_d, H=8, cal_start=64, cal_end=ev_st_d - 8,
        eval_start=ev_st_d, eval_end=ev_ed_d, window_masks={"high_season": hi_mask},
        return_trajectories=True, y_eval=yf26_d,
    )
    pid_den = run_delayed_conformal_pid(
        y8_d, nh_d, H=8, cal_start=64, cal_end=ev_st_d - 8,
        eval_start=ev_st_d, eval_end=ev_ed_d, eta=0.05, ki=0.10,
        window_masks={"high_season": hi_mask}, return_trajectories=True, y_eval=yf26_d,
    )

    # Dengue EB-CL-weekly hyperparameter sensitivity grid (direct call to parameterized main builder)
    den_hp_sens = {}
    for w1, k_pr, t_w, hkey in [
        (0.5, 1.5, 52, "w050_k15_t52"),
        (0.7, 0.5, 52, "w070_k05_t52"),
        (0.7, 1.5, 52, "w070_k15_t52_main"),
        (0.7, 3.0, 52, "w070_k30_t52"),
        (0.7, 1.5, 36, "w070_k15_t36"),
        (0.7, 1.5, 78, "w070_k15_t78"),
    ]:
        bd_h = build_weekly_dengue_nowcasts(
            den["weekly_inc"], den["y_ov"], delay_max=8, min_c=64,
            train_win=t_w, w1=w1, k_prior=k_pr,
        )
        pc_h, y_obs8_h, y_fin_h, nh_h = bd_h["partial_cum"], bd_h["y_obs_H"], bd_h["y_final"], bd_h["N_hat"]
        r_h = run_one_sided_conformal(pc_h, y_obs8_h, nh_h, H=8, cal_start=64, cal_end=ev_st_d - 8, eval_start=ev_st_d, eval_end=ev_ed_d, etas=(0.05,), window_masks={"high_season": hi_mask}, y_eval=y_fin_h)
        dt_h = run_dtaci_conformal(pc_h, y_obs8_h, nh_h, H=8, cal_start=64, cal_end=ev_st_d - 8, eval_start=ev_st_d, eval_end=ev_ed_d, window_masks={"high_season": hi_mask}, y_eval=y_fin_h)
        den_hp_sens[hkey] = {
            "static_ov": r_h["Static"]["overall"]["cov_mean"],
            "static_hi": r_h["Static"]["windows"]["high_season"]["cov_mean"],
            "et05_ov": {"cov": r_h["ET-ACI"][0.05]["overall"]["cov_mean"], "pb": r_h["ET-ACI"][0.05]["overall"]["score_mean"]},
            "et05_hi": {"cov": r_h["ET-ACI"][0.05]["windows"]["high_season"]["cov_mean"], "pb": r_h["ET-ACI"][0.05]["windows"]["high_season"]["score_mean"]},
            "dtaci_et_ov": {"cov": dt_h["ET-DtACI"]["overall"]["cov_mean"], "pb": dt_h["ET-DtACI"]["overall"]["score_mean"]},
            "dtaci_et_hi": {"cov": dt_h["ET-DtACI"]["windows"]["high_season"]["cov_mean"], "pb": dt_h["ET-DtACI"]["windows"]["high_season"]["score_mean"]},
        }

    def pack_den(wk: str | None) -> dict:
        mk_act = None if wk is None else hi_mask[:, sl_d]
        out_f = {}
        for eta in (0.02, 0.05, 0.10, 0.15):
            da, ea = r_den["Delayed-ACI"][eta], r_den["ET-ACI"][eta]
            sd = da["overall"] if wk is None else da["windows"][wk]
            se = ea["overall"] if wk is None else ea["windows"][wk]
            c = summarize_unclamped_comparison(sd["cov_mean"], se["cov_mean"], sd["width_mean"], se["width_mean"])
            c["score_delayed"] = float(sd["score_mean"])
            c["score_et"] = float(se["score_mean"])
            c["score_raw_delayed"] = float(sd["score_raw_mean"])
            c["score_raw_et"] = float(se["score_raw_mean"])
            c["bb"] = block_bootstrap_pair(
                ea["cov_full"][:, sl_d], da["cov_full"][:, sl_d],
                ea["qU_traj"][:, sl_d], da["qU_traj"][:, sl_d],
                ea["pb_full"][:, sl_d], da["pb_full"][:, sl_d],
                block_len=8, active_mask=mk_act,
            )
            out_f[f"eta_{eta:.2f}"] = c
        dd, ed = dt_den["Delayed-DtACI"], dt_den["ET-DtACI"]
        sdd = dd["overall"] if wk is None else dd["windows"][wk]
        sed = ed["overall"] if wk is None else ed["windows"][wk]
        dtc = summarize_unclamped_comparison(sdd["cov_mean"], sed["cov_mean"], sdd["width_mean"], sed["width_mean"])
        dtc["score_delayed"] = float(sdd["score_mean"])
        dtc["score_et"] = float(sed["score_mean"])
        dtc["score_raw_delayed"] = float(sdd["score_raw_mean"])
        dtc["score_raw_et"] = float(sed["score_raw_mean"])
        dtc["bb"] = block_bootstrap_pair(
            ed["cov_full"][:, sl_d], dd["cov_full"][:, sl_d],
            ed["qU_traj"][:, sl_d], dd["qU_traj"][:, sl_d],
            ed["pb_full"][:, sl_d], dd["pb_full"][:, sl_d],
            block_len=8, active_mask=mk_act,
        )
        stb = r_den["Static"]["overall"] if wk is None else r_den["Static"]["windows"][wk]
        erb = er_den["overall"] if wk is None else er_den["windows"][wk]
        pdb = pid_den["overall"] if wk is None else pid_den["windows"][wk]
        ncd_b = nc_den["Delayed-NestedCV"]["overall"] if wk is None else nc_den["Delayed-NestedCV"]["windows"][wk]
        nce_b = nc_den["ET-NestedCV"]["overall"] if wk is None else nc_den["ET-NestedCV"]["windows"][wk]
        return {
            "static": {"cov": float(stb["cov_mean"]), "width": float(stb["width_mean"]), "score": float(stb["score_mean"]), "score_raw": float(stb["score_raw_mean"])},
            "emp_roll": {"cov": float(erb["cov_mean"]), "width": float(erb["width_mean"]), "score": float(erb["score_mean"]), "score_raw": float(erb["score_raw_mean"])},
            "pid_005": {"cov": float(pdb["cov_mean"]), "width": float(pdb["width_mean"]), "score": float(pdb["score_mean"]), "score_raw": float(pdb["score_raw_mean"])},
            "fixed": out_f,
            "dtaci": dtc,
            "nested_cv_delayed": {"cov": float(ncd_b["cov_mean"]), "width": float(ncd_b["width_mean"]), "score": float(ncd_b["score_mean"])},
            "nested_cv_et": {"cov": float(nce_b["cov_mean"]), "width": float(nce_b["width_mean"]), "score": float(nce_b["score_mean"])},
        }

    dengue_out = {
        "n_eval_weeks": int(ev_ed_d - ev_st_d),
        "n_high_season_weeks": int(hi_mask.sum()),
        "overall": pack_den(None),
        "high_season": pack_den("high_season"),
        "ebcl_hyperparam_sensitivity": den_hp_sens,
        "plot_hi": {
            "static": r_den["Static"]["windows"]["high_season"],
            "emp_roll": er_den["windows"]["high_season"],
            "static_inf": [p["windows"]["high_season"] for p in si_den],
            "delayed_curve": _curve_points(r_den["Delayed-ACI"], ETA_GRID, "high_season"),
            "et_curve": _curve_points(r_den["ET-ACI"], ETA_GRID, "high_season"),
            "dtaci_delayed": {"cov": dt_den["Delayed-DtACI"]["windows"]["high_season"]["cov_mean"], "width": dt_den["Delayed-DtACI"]["windows"]["high_season"]["width_mean"]},
            "dtaci_et": {"cov": dt_den["ET-DtACI"]["windows"]["high_season"]["cov_mean"], "width": dt_den["ET-DtACI"]["windows"]["high_season"]["width_mean"]},
        },
    }

    # B. Raw Un-Preprocessed RKI across ALL 6 D=21 panels + Raw D=40 + Clean-vs-Raw trigger diff + Heavy Stress Test
    T = raw["de_00plus"].shape[0]
    cal_start, eval_start, eval_end = 40, 180, T - DELAY_MAX
    w_win21 = define_rki_winter_waves(raw["dates"], 16, eval_start, eval_end)
    raw_all_panels = {}
    for lgroup, sub_m in [
        ("National_DE", raw["de_00plus"][None, :, :]),
        ("All_16_States", raw["states_00plus"]),
        ("DE_6_Age_Strata", raw["de_ages"]),
    ]:
        n_l = sub_m.shape[0]
        w_m = define_rki_winter_waves(raw["dates"], n_l, eval_start, eval_end)
        for mtype in ("CL-7d", "B1-CL-7d"):
            br = build_7d_nowcasts(sub_m, np.zeros((n_l, T)), raw["dow"], mtype, min_c=cal_start, delay_max=DELAY_MAX)
            rr = run_one_sided_conformal(br["partial_cum"], br["S_obs_H"], br["S_hat"], H=21, cal_start=cal_start, cal_end=eval_start - 21, eval_start=eval_start, eval_end=eval_end, etas=(0.01, 0.05, 0.10), window_masks={"winter_waves": w_m}, allow_negative_revisions=True, reconcile_false_triggers=True)
            dtr = run_dtaci_conformal(br["partial_cum"], br["S_obs_H"], br["S_hat"], H=21, cal_start=cal_start, cal_end=eval_start - 21, eval_start=eval_start, eval_end=eval_end, window_masks={"winter_waves": w_m}, allow_negative_revisions=True, reconcile_false_triggers=True)
            err_b = run_empirical_rolling_baseline(br["S_obs_H"], br["S_hat"], H=21, cal_start=cal_start, cal_end=eval_start - 21, eval_start=eval_start, eval_end=eval_end, roll_win=60, window_masks={"winter_waves": w_m})
            raw_all_panels[f"{lgroup}__{mtype}"] = {
                "frac_neg_cells": float((sub_m < 0).mean()),
                "static_overall": rr["Static"]["overall"],
                "static_winter": rr["Static"]["windows"]["winter_waves"],
                "emp_roll_overall": err_b["overall"],
                "emp_roll_winter": err_b["windows"]["winter_waves"],
                "eta05_delayed_ov": rr["Delayed-ACI"][0.05]["overall"],
                "eta05_et_ov": rr["ET-ACI"][0.05]["overall"],
                "eta05_delayed_win": rr["Delayed-ACI"][0.05]["windows"]["winter_waves"],
                "eta05_et_win": rr["ET-ACI"][0.05]["windows"]["winter_waves"],
                "eta05_diag": rr["ET-ACI"][0.05]["diag"],
                "eta10_diag": rr["ET-ACI"][0.10]["diag"],
                "dtaci_ov": {"delayed": dtr["Delayed-DtACI"]["overall"], "et": dtr["ET-DtACI"]["overall"]},
                "dtaci_win": {"delayed": dtr["Delayed-DtACI"]["windows"]["winter_waves"], "et": dtr["ET-DtACI"]["windows"]["winter_waves"]},
            }

    b_raw = build_7d_nowcasts(raw["states_00plus"], np.zeros((16, T)), raw["dow"], "CL-7d", min_c=cal_start, delay_max=DELAY_MAX)
    res_raw_rec = run_one_sided_conformal(b_raw["partial_cum"], b_raw["S_obs_H"], b_raw["S_hat"], H=21, cal_start=cal_start, cal_end=eval_start - 21, eval_start=eval_start, eval_end=eval_end, etas=ETA_GRID, window_masks={"winter_waves": w_win21}, allow_negative_revisions=True, reconcile_false_triggers=True)
    res_raw_unrec = run_one_sided_conformal(b_raw["partial_cum"], b_raw["S_obs_H"], b_raw["S_hat"], H=21, cal_start=cal_start, cal_end=eval_start - 21, eval_start=eval_start, eval_end=eval_end, etas=(0.05, 0.10), window_masks={"winter_waves": w_win21}, allow_negative_revisions=True, reconcile_false_triggers=False)
    dt_raw = run_dtaci_conformal(b_raw["partial_cum"], b_raw["S_obs_H"], b_raw["S_hat"], H=21, cal_start=cal_start, cal_end=eval_start - 21, eval_start=eval_start, eval_end=eval_end, window_masks={"winter_waves": w_win21}, allow_negative_revisions=True, reconcile_false_triggers=True)
    er_raw = run_empirical_rolling_baseline(b_raw["S_obs_H"], b_raw["S_hat"], H=21, cal_start=cal_start, cal_end=eval_start - 21, eval_start=eval_start, eval_end=eval_end, roll_win=60, window_masks={"winter_waves": w_win21})

    # Clean vs Raw trigger-day parity & D=40 Raw RKI
    b_clean16 = build_7d_nowcasts(rki["states_00plus"], np.zeros((16, T)), rki["dow"], "CL-7d", min_c=cal_start, delay_max=DELAY_MAX)
    r_clean16 = run_one_sided_conformal(b_clean16["partial_cum"], b_clean16["S_obs_H"], b_clean16["S_hat"], H=21, cal_start=cal_start, cal_end=eval_start - 21, eval_start=eval_start, eval_end=eval_end, etas=(0.05,))
    tau_c16 = r_clean16["ET-ACI"][0.05]["tauU"][:, eval_start:eval_end]
    tau_r16 = res_raw_rec["ET-ACI"][0.05]["tauU"][:, eval_start:eval_end]
    both_early_cr = (tau_c16 < 21) & (tau_r16 < 21)
    clean_vs_raw_parity = {
        "exact_tau_match_rate": float((tau_c16 == tau_r16).mean()),
        "n_early_clean": int((tau_c16 < 21).sum()),
        "n_early_raw": int((tau_r16 < 21).sum()),
        "mean_tau_raw_minus_clean_days": float((tau_r16[both_early_cr] - tau_c16[both_early_cr]).mean()),
    }

    T40_raw = raw["states_d40"].shape[1]
    ev_end_40_raw = T40_raw - 40
    w_win40_raw = define_rki_winter_waves(raw["dates_d40"], 16, eval_start, ev_end_40_raw)
    b40_raw = build_7d_nowcasts(raw["states_d40"], np.zeros((16, T40_raw)), raw["dow_d40"], "CL-7d", min_c=55, delay_max=40)
    r40_raw = run_one_sided_conformal(b40_raw["partial_cum"], b40_raw["S_obs_H"], b40_raw["S_hat"], H=40, cal_start=55, cal_end=eval_start - 40, eval_start=eval_start, eval_end=ev_end_40_raw, etas=(0.01, 0.05), window_masks={"winter_waves": w_win40_raw}, allow_negative_revisions=True, reconcile_false_triggers=True)
    dt40_raw = run_dtaci_conformal(b40_raw["partial_cum"], b40_raw["S_obs_H"], b40_raw["S_hat"], H=40, cal_start=55, cal_end=eval_start - 40, eval_start=eval_start, eval_end=ev_end_40_raw, window_masks={"winter_waves": w_win40_raw}, allow_negative_revisions=True, reconcile_false_triggers=True)
    er40_raw = run_empirical_rolling_baseline(b40_raw["S_obs_H"], b40_raw["S_hat"], H=40, cal_start=55, cal_end=eval_start - 40, eval_start=eval_start, eval_end=ev_end_40_raw, roll_win=60, window_masks={"winter_waves": w_win40_raw})

    # Synthetic heavy downward-revision stress test: 35% of rows receive +18% spike at lag d=2 removed at d=10
    rng_neg = np.random.default_rng(20261203)
    Y_stress = raw["states_00plus"].copy()
    purge_mask = rng_neg.random((16, T)) < 0.35
    bump = np.round(0.18 * np.maximum(Y_stress.sum(axis=2), 10.0)) * purge_mask
    Y_stress[:, :, 2] += bump
    Y_stress[:, :, 10] -= bump
    b_str = build_7d_nowcasts(Y_stress, np.zeros((16, T)), raw["dow"], "CL-7d", min_c=cal_start, delay_max=DELAY_MAX)
    r_str_rec = run_one_sided_conformal(b_str["partial_cum"], b_str["S_obs_H"], b_str["S_hat"], H=21, cal_start=cal_start, cal_end=eval_start - 21, eval_start=eval_start, eval_end=eval_end, etas=(0.05, 0.10), allow_negative_revisions=True, reconcile_false_triggers=True)
    r_str_unrec = run_one_sided_conformal(b_str["partial_cum"], b_str["S_obs_H"], b_str["S_hat"], H=21, cal_start=cal_start, cal_end=eval_start - 21, eval_start=eval_start, eval_end=eval_end, etas=(0.05, 0.10), allow_negative_revisions=True, reconcile_false_triggers=False)

    raw_out = {
        "frac_neg_cells": float((raw["states_00plus"] < 0).mean()),
        "clean_vs_raw_trigger_parity": clean_vs_raw_parity,
        "all_panels": raw_all_panels,
        "d40_raw_16states": {
            "static_ov": r40_raw["Static"]["overall"],
            "static_win": r40_raw["Static"]["windows"]["winter_waves"],
            "emp_roll_ov": er40_raw["overall"],
            "emp_roll_win": er40_raw["windows"]["winter_waves"],
            "eta05_delayed_ov": r40_raw["Delayed-ACI"][0.05]["overall"],
            "eta05_et_ov": r40_raw["ET-ACI"][0.05]["overall"],
            "eta05_delayed_win": r40_raw["Delayed-ACI"][0.05]["windows"]["winter_waves"],
            "eta05_et_win": r40_raw["ET-ACI"][0.05]["windows"]["winter_waves"],
            "eta05_diag": r40_raw["ET-ACI"][0.05]["diag"],
            "dtaci_ov": {"delayed": dt40_raw["Delayed-DtACI"]["overall"], "et": dt40_raw["ET-DtACI"]["overall"]},
            "dtaci_win": {"delayed": dt40_raw["Delayed-DtACI"]["windows"]["winter_waves"], "et": dt40_raw["ET-DtACI"]["windows"]["winter_waves"]},
        },
        "static_overall": res_raw_rec["Static"]["overall"],
        "static_winter": res_raw_rec["Static"]["windows"]["winter_waves"],
        "emp_roll_overall": er_raw["overall"],
        "emp_roll_winter": er_raw["windows"]["winter_waves"],
        "dtaci_overall": {"delayed": dt_raw["Delayed-DtACI"]["overall"], "et": dt_raw["ET-DtACI"]["overall"]},
        "dtaci_winter": {"delayed": dt_raw["Delayed-DtACI"]["windows"]["winter_waves"], "et": dt_raw["ET-DtACI"]["windows"]["winter_waves"]},
        "fixed": {
            f"eta_{eta:.2f}": {
                "diag": res_raw_rec["ET-ACI"][eta]["diag"],
                "overall_delayed": res_raw_rec["Delayed-ACI"][eta]["overall"],
                "overall_et_rec": res_raw_rec["ET-ACI"][eta]["overall"],
                "overall_et_unrec": res_raw_unrec["ET-ACI"][eta]["overall"],
                "winter_delayed": res_raw_rec["Delayed-ACI"][eta]["windows"]["winter_waves"],
                "winter_et_rec": res_raw_rec["ET-ACI"][eta]["windows"]["winter_waves"],
                "winter_et_unrec": res_raw_unrec["ET-ACI"][eta]["windows"]["winter_waves"],
            }
            for eta in (0.05, 0.10)
        },
        "heavy_purge_stress": {
            f"eta_{eta:.2f}": {
                "false_trig_rate": r_str_rec["ET-ACI"][eta]["diag"]["false_trigger_rate"],
                "n_false": r_str_rec["ET-ACI"][eta]["diag"]["n_false_early_triggers"],
                "cov_rec": r_str_rec["ET-ACI"][eta]["overall"]["cov_mean"],
                "cov_unrec": r_str_unrec["ET-ACI"][eta]["overall"]["cov_mean"],
                "width_rec": r_str_rec["ET-ACI"][eta]["overall"]["width_mean"],
                "width_unrec": r_str_unrec["ET-ACI"][eta]["overall"]["width_mean"],
            }
            for eta in (0.05, 0.10)
        },
    }

    # C. Long-Horizon D=40 (with Static+c curve & q0_U floor disclosure) + D=21 vs NaN-free 80+d finalized truth
    T40 = rki["states_d40"].shape[1]
    ev_end_40 = T40 - 40
    w_win40 = define_rki_winter_waves(rki["dates_d40"], 16, eval_start, ev_end_40)
    b40 = build_7d_nowcasts(rki["states_d40"], np.zeros((16, T40)), rki["dow_d40"], "CL-7d", min_c=55, delay_max=40)
    r40 = run_one_sided_conformal(b40["partial_cum"], b40["S_obs_H"], b40["S_hat"], H=40, cal_start=55, cal_end=eval_start - 40, eval_start=eval_start, eval_end=ev_end_40, etas=ETA_GRID, window_masks={"winter_waves": w_win40})
    dt40 = run_dtaci_conformal(b40["partial_cum"], b40["S_obs_H"], b40["S_hat"], H=40, cal_start=55, cal_end=eval_start - 40, eval_start=eval_start, eval_end=ev_end_40, window_masks={"winter_waves": w_win40})
    er40 = run_empirical_rolling_baseline(b40["S_obs_H"], b40["S_hat"], H=40, cal_start=55, cal_end=eval_start - 40, eval_start=eval_start, eval_end=ev_end_40, roll_win=60, window_masks={"winter_waves": w_win40})
    si40 = run_static_inflation_curve(b40["S_obs_H"], b40["S_hat"], r40["q0_U"], eval_start, ev_end_40, window_masks={"winter_waves": w_win40})

    # Fix M2: restrict 80+d finalized scoring strictly to NaN-free valid days
    valid_80p = ~np.isnan(rki["states_final_80plus"]).any(axis=0)
    last_valid_80p = int(np.where(valid_80p)[0][-1])
    ev_end_80p = min(eval_end, last_valid_80p + 1)
    assert not np.isnan(rki["states_final_80plus"][:, :ev_end_80p]).any(), "NaNs leaked into 80+d evaluation window"
    S_true_80p = np.zeros((16, T), dtype=np.float64)
    for c in range(6, ev_end_80p):
        S_true_80p[:, c] = rki["states_final_80plus"][:, c - 6 : c + 1].sum(axis=1)
    assert not np.isnan(S_true_80p[:, eval_start:ev_end_80p]).any()

    b21 = b_clean16
    r21 = run_one_sided_conformal(b21["partial_cum"], b21["S_obs_H"], b21["S_hat"], H=21, cal_start=40, cal_end=eval_start - 21, eval_start=eval_start, eval_end=eval_end, etas=(0.01, 0.05, 0.10), window_masks={"winter_waves": w_win21}, return_trajectories=True)
    dt21 = run_dtaci_conformal(b21["partial_cum"], b21["S_obs_H"], b21["S_hat"], H=21, cal_start=40, cal_end=eval_start - 21, eval_start=eval_start, eval_end=eval_end, window_masks={"winter_waves": w_win21}, return_trajectories=True)
    er21 = run_empirical_rolling_baseline(b21["S_obs_H"], b21["S_hat"], H=21, cal_start=40, cal_end=eval_start - 21, eval_start=eval_start, eval_end=eval_end, roll_win=60, window_masks={"winter_waves": w_win21}, return_trajectories=True)
    nc21 = run_nested_cv_conformal(b21["partial_cum"], b21["S_obs_H"], b21["S_hat"], H=21, cal_start=40, cal_end=eval_start - 21, eval_start=eval_start, eval_end=eval_end, window_masks={"winter_waves": w_win21}, return_trajectories=True)

    sl80 = slice(eval_start, ev_end_80p)
    w_win80 = w_win21[:, sl80]

    def _score_80p_method(u_tr: np.ndarray, q_tr: np.ndarray) -> dict:
        c80_ov = (S_true_80p[:, sl80] <= u_tr[:, sl80])
        p80_ov = pinball_loss(S_true_80p[:, sl80], u_tr[:, sl80])
        c80_wn = c80_ov[w_win80]
        p80_wn = p80_ov[w_win80]
        w_ov = q_tr[:, sl80]
        w_wn = w_ov[w_win80]
        return {
            "overall": {"cov": float(c80_ov.mean()), "width": float(w_ov.mean()), "score": float(p80_ov.mean())},
            "winter": {"cov": float(c80_wn.mean()), "width": float(w_wn.mean()), "score": float(p80_wn.mean())},
        }

    vs_80p = {
        "n_valid_days": int(ev_end_80p - eval_start),
        "last_valid_date": str(rki["dates"][ev_end_80p - 1]),
        "n_winter_valid_days": int(w_win80[0].sum()),
        "static": _score_80p_method(r21["Static"]["U_traj"], r21["Static"]["qU_traj"]),
        "emp_roll": _score_80p_method(er21["U_traj"], er21["qU_traj"]),
        "delayed_01": _score_80p_method(r21["Delayed-ACI"][0.01]["U_traj"], r21["Delayed-ACI"][0.01]["qU_traj"]),
        "et_01": _score_80p_method(r21["ET-ACI"][0.01]["U_traj"], r21["ET-ACI"][0.01]["qU_traj"]),
        "delayed_05": _score_80p_method(r21["Delayed-ACI"][0.05]["U_traj"], r21["Delayed-ACI"][0.05]["qU_traj"]),
        "et_05": _score_80p_method(r21["ET-ACI"][0.05]["U_traj"], r21["ET-ACI"][0.05]["qU_traj"]),
        "delayed_ncv": _score_80p_method(nc21["Delayed-NestedCV"]["U_traj"], nc21["Delayed-NestedCV"]["qU_traj"]),
        "et_ncv": _score_80p_method(nc21["ET-NestedCV"]["U_traj"], nc21["ET-NestedCV"]["qU_traj"]),
        "delayed_dtaci": _score_80p_method(dt21["Delayed-DtACI"]["U_traj"], dt21["Delayed-DtACI"]["qU_traj"]),
        "et_dtaci": _score_80p_method(dt21["ET-DtACI"]["U_traj"], dt21["ET-DtACI"]["qU_traj"]),
    }
    for eta in (0.01, 0.05, 0.10):
        u_d = r21["Delayed-ACI"][eta]["U_traj"]
        u_e = r21["ET-ACI"][eta]["U_traj"]
        cov_d_ov = (S_true_80p[:, sl80] <= u_d[:, sl80]).astype(np.float64)
        cov_e_ov = (S_true_80p[:, sl80] <= u_e[:, sl80]).astype(np.float64)
        pb_d_ov = pinball_loss(S_true_80p[:, sl80], u_d[:, sl80])
        pb_e_ov = pinball_loss(S_true_80p[:, sl80], u_e[:, sl80])
        vs_80p[f"eta_{eta:.2f}"] = {
            "cov_overall_delayed_vs_80p": float(cov_d_ov.mean()),
            "cov_overall_et_vs_80p": float(cov_e_ov.mean()),
            "cov_winter_delayed_vs_80p": float(cov_d_ov[w_win80].mean()),
            "cov_winter_et_vs_80p": float(cov_e_ov[w_win80].mean()),
            "pb_overall_delayed_vs_80p": float(pb_d_ov.mean()),
            "pb_overall_et_vs_80p": float(pb_e_ov.mean()),
            "pb_winter_delayed_vs_80p": float(pb_d_ov[w_win80].mean()),
            "pb_winter_et_vs_80p": float(pb_e_ov[w_win80].mean()),
            "cov_overall_et_vs_21d": float((b21["S_obs_H"][:, sl80] <= u_e[:, sl80]).mean()),
        }

    d40_out = {
        "n_eval_days": int(ev_end_40 - eval_start),
        "q0_U": float(r40["q0_U"]),
        "static_overall": r40["Static"]["overall"],
        "static_winter": r40["Static"]["windows"]["winter_waves"],
        "emp_roll_overall": er40["overall"],
        "emp_roll_winter": er40["windows"]["winter_waves"],
        "dtaci_overall": {"delayed": dt40["Delayed-DtACI"]["overall"], "et": dt40["ET-DtACI"]["overall"]},
        "dtaci_winter": {"delayed": dt40["Delayed-DtACI"]["windows"]["winter_waves"], "et": dt40["ET-DtACI"]["windows"]["winter_waves"]},
        "fixed": {
            f"eta_{eta:.2f}": {
                "overall_delayed": r40["Delayed-ACI"][eta]["overall"],
                "overall_et": r40["ET-ACI"][eta]["overall"],
                "winter_delayed": r40["Delayed-ACI"][eta]["windows"]["winter_waves"],
                "winter_et": r40["ET-ACI"][eta]["windows"]["winter_waves"],
            }
            for eta in (0.05, 0.10)
        },
        "plot_winter": {
            "static_inf": [p["windows"]["winter_waves"] for p in si40],
            "delayed_curve": _curve_points(r40["Delayed-ACI"], ETA_GRID, "winter_waves"),
            "et_curve": _curve_points(r40["ET-ACI"], ETA_GRID, "winter_waves"),
        },
        "d21_vs_80plus": vs_80p,
    }

    return {"pr_dengue": dengue_out, "raw_rki": raw_out, "d40_and_80plus": d40_out}


# ---------------------------------------------------------------------------
# Suite 3: Shift vs Withholding Dichotomy (Zero Overlap, Causal Feedback, Backfill Detector)
# ---------------------------------------------------------------------------
def run_suite3_dichotomy(rki: dict) -> dict:
    mats_all = rki["states_00plus"]
    dow_all = rki["dow"]
    ep_starts = list(range(150, 1150, 110))
    L_PRE = 150
    t_shock = L_PRE + 42          # 192
    cont_run_start = t_shock - 60 # 132
    eval_start, eval_end = t_shock, L_PRE + 84

    rki_shocks = [
        ("none", "Stationary/Null"),
        ("step3", "Shift: +3d Step"),
        ("step5", "Shift: +5d Step"),
        ("drift4", "Shift: +4d Smooth Drift"),
        ("step3_freeze5", "Mixed: +3d Step + 5d Freeze"),
        ("freeze5_pure", r"Withholding: 5d Freeze (100\%, $r=0$)"),
        ("freeze5", r"Withholding: 5d Freeze (85\%)"),
        ("freeze7", r"Withholding: 7d Freeze (85\%)"),
    ]

    rki_iso, rki_cont = {}, {}
    backfill_rates = {}
    yin_store = {}

    for skind, label in rki_shocks:
        for do_cont, target_dict in [(False, rki_iso), (True, rki_cont)]:
            cal_start = 40 if do_cont else (L_PRE - 40)
            cal_end = (cont_run_start - DELAY_MAX) if do_cont else (t_shock - DELAY_MAX)  # 111 vs 171 (ZERO overlap!)
            pc_l, sobs_l, strue_l, sh_l, yin_l = [], [], [], [], []
            for ep_s in ep_starts:
                sub_m = mats_all[:, ep_s - L_PRE : ep_s + 84 + DELAY_MAX, :]
                sub_dow = dow_all[ep_s - L_PRE : ep_s + 84 + DELAY_MAX]
                Y_inc, y_ov = inject_shock(sub_m, t_shock, skind)
                # Unified freeze_at=t_shock across ALL isolated rows (including null) for exact comparator symmetry
                fr_at = (t_shock if not do_cont else None)
                b = build_7d_nowcasts(Y_inc, y_ov, sub_dow, "CL-7d", freeze_at=fr_at, min_c=cal_start)
                pc_l.append(b["partial_cum"])
                sobs_l.append(b["S_obs_H"])
                strue_l.append(b["S_true"])
                sh_l.append(b["S_hat"])
                if not do_cont:
                    yin_l.append(Y_inc)

            pc = np.concatenate(pc_l, axis=0)
            sobs = np.concatenate(sobs_l, axis=0)
            strue = np.concatenate(strue_l, axis=0)
            sh = np.concatenate(sh_l, axis=0)
            N_tot, T_tot, _ = pc.shape
            m14 = np.zeros((N_tot, T_tot), dtype=bool)
            m14[:, t_shock : t_shock + 14] = True
            rs = cont_run_start if do_cont else eval_start

            # Update causally on lag-21 observed counts `sobs`; score on exact total `strue`!
            res = run_one_sided_conformal(
                pc, sobs, sh, H=DELAY_MAX, cal_start=cal_start, cal_end=cal_end,
                eval_start=eval_start, eval_end=eval_end, etas=ETA_GRID, window_masks={"win_14d": m14},
                return_trajectories=True, run_start=rs, y_eval=strue,
            )
            dt_r = run_dtaci_conformal(
                pc, sobs, sh, H=DELAY_MAX, cal_start=cal_start, cal_end=cal_end,
                eval_start=eval_start, eval_end=eval_end, window_masks={"win_14d": m14},
                return_trajectories=True, run_start=rs, y_eval=strue,
            )

            d05, e05 = res["Delayed-ACI"][0.05], res["ET-ACI"][0.05]
            pb_diff_05 = (e05["pb_full"][:, t_shock : t_shock + 14] - d05["pb_full"][:, t_shock : t_shock + 14]).mean(axis=1)
            cl05_ci = clustered_mean_ci(np.array([pb_diff_05[j * 16 : (j + 1) * 16].mean() for j in range(10)]))

            d10, e10 = res["Delayed-ACI"][0.10], res["ET-ACI"][0.10]
            pb_diff_10 = (e10["pb_full"][:, t_shock : t_shock + 14] - d10["pb_full"][:, t_shock : t_shock + 14]).mean(axis=1)
            cl10_ci = clustered_mean_ci(np.array([pb_diff_10[j * 16 : (j + 1) * 16].mean() for j in range(10)]))

            err_m = res["Static"]["errU"] & m14
            tau_e, s_e = res["Static"]["tauU"][err_m], res["Static"]["overshoot_s"][err_m]
            target_dict[skind] = {
                "label": label,
                "static_14d": {"cov": float(res["Static"]["windows"]["win_14d"]["cov_mean"]), "score": float(res["Static"]["windows"]["win_14d"]["score_mean"])},
                "diag_14d": {"n_errU": int(err_m.sum()), "tauU_med": float(np.median(tau_e)) if tau_e.size else None, "s_med": float(np.median(s_e)) if s_e.size else None},
                "eta05_del": d05["windows"]["win_14d"],
                "eta05_et": e05["windows"]["win_14d"],
                "eta05_red": float(1.0 - e05["windows"]["win_14d"]["score_mean"] / max(d05["windows"]["win_14d"]["score_mean"], 1e-9)),
                "eta05_pb_diff_clustered_ci": list(cl05_ci),
                "eta10_del": d10["windows"]["win_14d"],
                "eta10_et": e10["windows"]["win_14d"],
                "eta10_red": float(1.0 - e10["windows"]["win_14d"]["score_mean"] / max(d10["windows"]["win_14d"]["score_mean"], 1e-9)),
                "eta10_pb_diff_clustered_ci": list(cl10_ci),
                "dtaci_del": dt_r["Delayed-DtACI"]["windows"]["win_14d"],
                "dtaci_et": dt_r["ET-DtACI"]["windows"]["win_14d"],
                "dtaci_red": float(1.0 - dt_r["ET-DtACI"]["windows"]["win_14d"]["score_mean"] / max(dt_r["Delayed-DtACI"]["windows"]["win_14d"]["score_mean"], 1e-9)),
                "curve_14d_delay": _curve_points(res["Delayed-ACI"], ETA_GRID, "win_14d"),
                "curve_14d_et": _curve_points(res["ET-ACI"], ETA_GRID, "win_14d"),
            }

            if not do_cont:
                Y_cat = np.concatenate(yin_l, axis=0)
                yin_store[skind] = Y_cat
                fl = run_backfill_drop_detector(Y_cat, eval_start=t_shock, eval_end=t_shock + 14)
                backfill_rates[skind] = {
                    "day2": float(fl[:, t_shock + 2].mean()),
                    "days_1_4": float(np.any(fl[:, t_shock + 1 : t_shock + 5], axis=1).mean()),
                }

    # Standalone v2 Dichotomy Suite (F0_v2 strictly trained on pre-evaluation :35, zero lookahead)
    v2 = np.load(os.path.join(DATA_DIR, "v2_dichotomy_suite.npz"), allow_pickle=False)
    reg_v2 = v2["regime_names"].astype(str)
    T_v2 = v2["T_obs"].astype(np.float64)
    yf_v2 = v2["y_final"].astype(np.float64)
    h1_vec = v2["h1_freeze_days"].astype(np.int64)
    m_base = reg_v2 == "P0_Base"
    cum_base = np.cumsum(T_v2[m_base], axis=2)
    F0_v2 = float(cum_base[:, :35, 0].sum() / np.maximum(cum_base[:, :35, -1].sum(), 1.0))
    nh_b = np.maximum((cum_base[:, :35, 0] + 0.5) / max(F0_v2, 0.04) - 0.5, cum_base[:, :35, 0])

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
        y_obs_m = cum_m[:, :, -1]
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
        yobs_comb = np.concatenate([cum_base[:, :35, -1], y_obs_m], axis=1)
        yf_comb = np.concatenate([yf_v2[m_base, :35], yf_m], axis=1)
        nh_comb = np.concatenate([nh_b, nh_m], axis=1)
        m14_comb = np.concatenate([np.zeros((100, 35), dtype=bool), m14], axis=1)

        res = run_one_sided_conformal(pc_comb, yobs_comb, nh_comb, H=DELAY_MAX, cal_start=0, cal_end=35, eval_start=35 + ev_st, eval_end=35 + 84 - DELAY_MAX, etas=ETA_GRID, window_masks={"win_14d": m14_comb}, y_eval=yf_comb)
        dt_r = run_dtaci_conformal(pc_comb, yobs_comb, nh_comb, H=DELAY_MAX, cal_start=0, cal_end=35, eval_start=35 + ev_st, eval_end=35 + 84 - DELAY_MAX, window_masks={"win_14d": m14_comb}, y_eval=yf_comb)

        d05, e05 = res["Delayed-ACI"][0.05]["windows"]["win_14d"], res["ET-ACI"][0.05]["windows"]["win_14d"]
        d10, e10 = res["Delayed-ACI"][0.10]["windows"]["win_14d"], res["ET-ACI"][0.10]["windows"]["win_14d"]
        dt_d, dt_e = dt_r["Delayed-DtACI"]["windows"]["win_14d"], dt_r["ET-DtACI"]["windows"]["win_14d"]
        err_m = res["Static"]["errU"] & m14_comb
        tau_e, s_e = res["Static"]["tauU"][err_m], res["Static"]["overshoot_s"][err_m]
        v2_out[rname] = {
            "label": label,
            "static_14d": {"cov": float(res["Static"]["windows"]["win_14d"]["cov_mean"]), "score": float(res["Static"]["windows"]["win_14d"]["score_mean"])},
            "diag_14d": {"tauU_med": float(np.median(tau_e)) if tau_e.size else None, "s_med": float(np.median(s_e)) if s_e.size else None},
            "eta05_del": d05, "eta05_et": e05,
            "eta05_red": float(1.0 - e05["score_mean"] / max(d05["score_mean"], 1e-9)),
            "eta10_del": d10, "eta10_et": e10,
            "eta10_red": float(1.0 - e10["score_mean"] / max(d10["score_mean"], 1e-9)),
            "dtaci_del": dt_d, "dtaci_et": dt_e,
            "dtaci_red": float(1.0 - dt_e["score_mean"] / max(dt_d["score_mean"], 1e-9)),
            "curve_14d_delay": _curve_points(res["Delayed-ACI"], ETA_GRID, "win_14d"),
            "curve_14d_et": _curve_points(res["ET-ACI"], ETA_GRID, "win_14d"),
        }

    # Out-of-sample split ROC evaluation for cross-lag backfill drop detector (train/threshold on first 5 dates, test on last 5 dates)
    def _split_half(arr: np.ndarray, first_half: bool) -> np.ndarray:
        return arr[:80] if first_half else arr[80:]

    roc_dev = compute_backfill_detector_roc(
        [_split_half(yin_store["freeze5_pure"], True), _split_half(yin_store["freeze5"], True)],
        [_split_half(yin_store["step3"], True), _split_half(yin_store["drift4"], True), _split_half(yin_store["none"], True)],
        t_shock=t_shock,
    )
    roc_holdout = compute_backfill_detector_roc(
        [_split_half(yin_store["freeze5_pure"], False), _split_half(yin_store["freeze5"], False)],
        [_split_half(yin_store["step3"], False), _split_half(yin_store["drift4"], False), _split_half(yin_store["none"], False)],
        t_shock=t_shock,
    )
    backfill_rates["roc_dev_first5"] = roc_dev
    backfill_rates["roc_holdout_last5"] = roc_holdout

    return {"rki_isolated": rki_iso, "rki_continuous_nonfrozen": rki_cont, "t2_v2": v2_out, "backfill_detector": backfill_rates}


# ---------------------------------------------------------------------------
# Suite 4: Distributed-Lag Stability (Prop 3), Covariance-Aware Lambda (Prop 4),
#          10-Start-Date Averaged Conditional Lemma 1 Curves
# ---------------------------------------------------------------------------
def run_suite4_stability_and_lambda(rki: dict) -> dict:
    mats = rki["states_00plus"]
    dow = rki["dow"]
    dates = rki["dates"]
    T = mats.shape[1]
    cal_start, eval_start, eval_end = 40, 180, T - DELAY_MAX
    schur_raw = 2.0 * math.sin(math.pi / (2.0 * (2 * DELAY_MAX + 1)))

    stab = {"schur_linear_unit_slope": schur_raw, "etas": DENSE_ETAS, "series": {}}
    for mtype in ("CL-7d", "B1-CL-7d"):
        b = build_7d_nowcasts(mats, np.zeros((16, T)), dow, mtype, min_c=cal_start, delay_max=DELAY_MAX)
        res = run_one_sided_conformal(
            b["partial_cum"], b["S_obs_H"], b["S_hat"], H=DELAY_MAX,
            cal_start=cal_start, cal_end=eval_start - DELAY_MAX,
            eval_start=eval_start, eval_end=eval_end, etas=DENSE_ETAS,
        )
        # Compute exact companion-matrix spectral-radius critical step size across kernel bandwidths for BOTH Delayed-ACI and ET-ACI
        pc_log = (np.log1p(b["partial_cum"][:, eval_start:eval_end, :]) - np.log1p(np.maximum(b["S_hat"][:, eval_start:eval_end, None], 0.0)))
        q90 = float(np.quantile(pc_log[:, :, DELAY_MAX], 0.90))

        def _rho_max(eta_v: float, coeffs: np.ndarray) -> float:
            D_loc = len(coeffs) - 1
            M = np.zeros((D_loc + 1, D_loc + 1), dtype=np.float64)
            M[0, 0] = 1.0 - eta_v * coeffs[0]
            for kk in range(1, D_loc + 1):
                M[0, kk] = -eta_v * coeffs[kk]
            for ii in range(1, D_loc + 1):
                M[ii, ii - 1] = 1.0
            return float(np.max(np.abs(np.linalg.eigvals(M))))

        def _find_crit(coeffs: np.ndarray) -> float:
            lo, hi = 0.001, 5.0
            for _ in range(36):
                mid = 0.5 * (lo + hi)
                if _rho_max(mid, coeffs) < 1.0:
                    lo = mid
                else:
                    hi = mid
            return float(lo)

        bw_sensitivity = {}
        for bw_k in (0.03, 0.05, 0.08, 0.10):
            mk_vec = np.array([np.mean(np.abs(pc_log[:, :, kk] - q90) <= bw_k) / (2.0 * bw_k) for kk in range(DELAY_MAX + 1)])
            c_del = np.zeros(DELAY_MAX + 1, dtype=np.float64)
            c_del[DELAY_MAX] = mk_vec[DELAY_MAX]
            c_et = np.zeros(DELAY_MAX + 1, dtype=np.float64)
            c_et[0] = 0.90 * mk_vec[0]
            for kk in range(1, DELAY_MAX):
                c_et[kk] = 0.90 * (mk_vec[kk] - mk_vec[kk - 1])
            c_et[DELAY_MAX] = mk_vec[DELAY_MAX] - 0.90 * mk_vec[DELAY_MAX - 1]
            ec_del = _find_crit(c_del)
            ec_et = _find_crit(c_et)
            bw_sensitivity[f"bw_{bw_k:.2f}"] = {
                "bw": float(bw_k),
                "m_D": float(mk_vec[DELAY_MAX]),
                "m_Dm1": float(mk_vec[DELAY_MAX - 1]),
                "m_lagD_eff": float(c_et[DELAY_MAX]),
                "eta_crit_delayed": ec_del,
                "eta_crit_et": ec_et,
                "ratio_et_over_delayed": float(ec_et / max(ec_del, 1e-9)),
            }

        m_slope = bw_sensitivity["bw_0.05"]["m_D"]
        m_dm1 = bw_sensitivity["bw_0.05"]["m_Dm1"]
        m0 = float(np.mean(np.abs(pc_log[:, :, 0] - q90) <= 0.05) / 0.10)
        m_lagD_eff = bw_sensitivity["bw_0.05"]["m_lagD_eff"]
        eta_crit = schur_raw / max(m_slope, 1e-6)
        eta_crit_et = bw_sensitivity["bw_0.05"]["eta_crit_et"]

        stab["series"][mtype] = {
            "empirical_density_m": m_slope,
            "m0_density": m0,
            "m_dm1_density": m_dm1,
            "m_lagD_eff_et": m_lagD_eff,
            "eta_crit_linear": eta_crit,
            "eta_crit_et_linear": eta_crit_et,
            "bw_sensitivity": bw_sensitivity,
            "delayed": _curve_points(res["Delayed-ACI"], DENSE_ETAS, None),
            "et": _curve_points(res["ET-ACI"], DENSE_ETAS, None),
        }

    decomp = {}
    for lgroup, sub_m in [("National_DE", rki["de_00plus"][None, :, :]), ("All_16_States", mats)]:
        n_l = sub_m.shape[0]
        w_win = define_rki_winter_waves(dates, n_l, eval_start, eval_end)
        for mtype in ("CL-7d", "B1-CL-7d"):
            b = build_7d_nowcasts(sub_m, np.zeros((n_l, T)), dow, mtype, min_c=cal_start, delay_max=DELAY_MAX)
            m_ev = np.zeros((n_l, T), dtype=bool)
            m_ev[:, eval_start:eval_end] = True
            decomp[f"{lgroup}__{mtype}__overall"] = decompose_lambda_error(b["S_true"], b["S_hat"], b["Omega_true"], b["Omega_hat"], m_ev)
            decomp[f"{lgroup}__{mtype}__winter_waves"] = decompose_lambda_error(b["S_true"], b["S_hat"], b["Omega_true"], b["Omega_hat"], w_win)

    # Lemma 1 conditional curves averaged across ALL 10 start dates using exact (s_{t,k}+1)/(S_t+1)
    s_grid = [1.02, 1.05, 1.10, 1.20, 1.35, 1.50, 1.80, 2.20, 3.00, 5.00]
    b_stat = build_7d_nowcasts(mats, np.zeros((16, T)), dow, "CL-7d", min_c=cal_start, delay_max=DELAY_MAX)
    s_keep = b_stat["S_true"][:, eval_start:eval_end] >= 30.0
    F_stat = np.median((b_stat["partial_cum"][:, eval_start:eval_end, :][s_keep] + 1.0) / (b_stat["S_true"][:, eval_start:eval_end][s_keep][:, None] + 1.0), axis=0)

    def post_shock_F_10ep(skind: str) -> np.ndarray:
        ratios = []
        for ep_s in range(150, 1150, 110):
            sub_m = mats[:, ep_s - 40 : ep_s + 84 + DELAY_MAX, :]
            sub_d = dow[ep_s - 40 : ep_s + 84 + DELAY_MAX]
            Y_in, y_ov = inject_shock(sub_m, 40, skind)
            b_sh = build_7d_nowcasts(Y_in, y_ov, sub_d, "CL-7d", min_c=20, delay_max=DELAY_MAX)
            pc_p = b_sh["partial_cum"][:, 40:54, :]
            st_p = b_sh["S_true"][:, 40:54]
            kp = st_p >= 30.0
            if np.any(kp):
                ratios.append((pc_p[kp] + 1.0) / (st_p[kp][:, None] + 1.0))
        return np.median(np.concatenate(ratios, axis=0), axis=0)

    F_step3 = post_shock_F_10ep("step3")
    F_step5 = post_shock_F_10ep("step5")
    tau_cond = {
        "s_grid": s_grid,
        "tau_stat": certification_identity(F_stat, s_grid).tolist(),
        "tau_step3": certification_identity(F_step3, s_grid).tolist(),
        "tau_step5": certification_identity(F_step5, s_grid).tolist(),
    }
    return {"stability": stab, "lambda_decomp": decomp, "tau_conditional": tau_cond}


# ---------------------------------------------------------------------------
# Figures & Tables
# ---------------------------------------------------------------------------
def make_all_figures(s1: dict, s2: dict, s3: dict, s4: dict) -> None:
    os.makedirs(FIG_DIR, exist_ok=True)
    plt.rcParams.update({"font.size": 9.2, "axes.titlesize": 10.0, "axes.labelsize": 9.2})

    # Fig 1: Circled = stable eta=0.05; Static+c dotted in Panels A, C, and D
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.4), dpi=200)
    r16 = s1["plot_curves"]["All_16_States__CL-7d"]
    den_hi = s2["pr_dengue"]["plot_hi"]
    d40_w = s2["d40_and_80plus"]["plot_winter"]
    panel_cfg = [
        (axes[0, 0], "A. 16-State RKI Winter Waves ($S_t$, $D=21$d)",
         r16["S_delayed_winter"], r16["S_et_winter"], r16["S_static_inf_winter"], r16["S_emp_roll_winter"],
         r16["S_dtaci_delayed_winter"], r16["S_dtaci_et_winter"], r"Mean upper log half-width $\bar{q}_U$", None),
        (axes[0, 1], r"B. 16-State RKI Winter Waves ($\Lambda_t$ scale, $D=21$d)",
         r16["L_delayed_winter"], r16["L_et_winter"], None, r16["L_emp_roll_winter"],
         r16["L_dtaci_delayed_winter"], r16["L_dtaci_et_winter"], r"Mean $\Lambda_t$ upper log-margin (distinct scale)", None),
        (axes[1, 0], "C. Puerto Rico Dengue High Season ($N_t$, $D=8$w, EB-CL)",
         den_hi["delayed_curve"], den_hi["et_curve"], den_hi["static_inf"], den_hi["emp_roll"],
         den_hi["dtaci_delayed"], den_hi["dtaci_et"], r"Mean upper log half-width $\bar{q}_U$", (0.60, 1.35)),
        (axes[1, 1], "D. 16-State RKI Long Horizon ($S_t$, $D=40$d, Winter Waves)",
         d40_w["delayed_curve"], d40_w["et_curve"], d40_w["static_inf"], s2["d40_and_80plus"]["emp_roll_winter"],
         s2["d40_and_80plus"]["dtaci_winter"]["delayed"], s2["d40_and_80plus"]["dtaci_winter"]["et"], r"Mean upper log half-width $\bar{q}_U$", None),
    ]
    for ax, title, dc, ec, sinf, er, dtd, dte, xlab, xlim in panel_cfg:
        if sinf is not None:
            pts_inf = [p for p in sinf if xlim is None or (xlim[0] - 0.1 <= p["width"] <= xlim[1] + 0.3)]
            ax.plot([p["width"] for p in pts_inf], [100 * p["cov"] for p in pts_inf], ":", color="#566573", lw=1.7, label="Static + c (dotted)")
        ax.plot([p["width"] for p in dc], [100 * p["cov"] for p in dc], "o--", color="#c0392b", lw=1.7, ms=4.0, label="Delayed-ACI")
        ax.plot([p["width"] for p in ec], [100 * p["cov"] for p in ec], "s-", color="#1f618d", lw=2.1, ms=4.5, label="ET-ACI")
        if er is not None:
            ew = er.get("width_mean", er.get("width"))
            ecv = er.get("cov_mean", er.get("cov"))
            ax.scatter([ew], [100 * ecv], marker="D", s=85, color="#8e44ad", edgecolors="black", lw=0.6, zorder=7, label="Empirical-Roll")
        ax.scatter([dtd.get("width_mean", dtd.get("width"))], [100 * dtd.get("cov_mean", dtd.get("cov"))], marker="^", s=105, color="#e67e22", edgecolors="black", lw=0.7, zorder=7, label="Delayed-DtACI")
        ax.scatter([dte.get("width_mean", dte.get("width"))], [100 * dte.get("cov_mean", dte.get("cov"))], marker="*", s=165, color="#27ae60", edgecolors="black", lw=0.7, zorder=8, label="ET-DtACI")
        ax.axhline(90.0, color="#7f8c8d", ls=":", lw=1.0)
        d05 = next((p for p in dc if abs(p["eta"] - 0.05) < 1e-6), None)
        e05 = next((p for p in ec if abs(p["eta"] - 0.05) < 1e-6), None)
        if d05 and e05:
            ax.scatter([d05["width"]], [100 * d05["cov"]], s=90, facecolors="none", edgecolors="#c0392b", lw=1.8, zorder=8)
            ax.scatter([e05["width"]], [100 * e05["cov"]], s=90, facecolors="none", edgecolors="#1f618d", lw=1.8, zorder=8)
        if title.startswith("A."):
            nc_d = r16.get("S_nested_delayed_winter")
            nc_e = r16.get("S_nested_et_winter")
            pid05 = r16.get("S_pid05_winter")
            if nc_d and nc_e:
                ax.scatter([nc_d["width"]], [100 * nc_d["cov"]], marker="v", s=80, color="#922b21", edgecolors="black", lw=0.6, zorder=8, label="Del-NestedCV")
                ax.scatter([nc_e["width"]], [100 * nc_e["cov"]], marker="P", s=95, color="#117864", edgecolors="black", lw=0.6, zorder=9, label="ET-NestedCV")
            if pid05:
                ax.scatter([pid05["width"]], [100 * pid05["cov"]], marker="X", s=85, color="#7d3c98", edgecolors="black", lw=0.6, zorder=7, label="Del-PID (0.05)")
        if xlim is not None:
            ax.set_xlim(xlim)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel(xlab)
        ax.set_ylabel("90% upper-bound coverage (%)")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=6.9, loc="lower right", ncol=2)

    fig.suptitle("Uniform Seasonal Waves & Multi-Horizon Frontiers (Circled = stable $\\eta=0.05$)", fontsize=11.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"fig_01_pareto_rki_headline.{ext}"))
    plt.close(fig)

    # Fig 2: Dichotomy + Delayed-DtACI reference lines + 10-start-date Lemma 1 curves
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.2), dpi=200)
    ax = axes[0, 0]
    iso3, cont3 = s3["rki_isolated"]["step3"], s3["rki_continuous_nonfrozen"]["step3"]
    etas_c = [p["eta"] for p in iso3["curve_14d_delay"]]
    ax.plot(etas_c, [p["score"] for p in iso3["curve_14d_delay"]], "o--", color="#c0392b", lw=1.7, ms=4.0, label="Delayed-ACI (isolated)")
    ax.plot(etas_c, [p["score"] for p in iso3["curve_14d_et"]], "s-", color="#1f618d", lw=2.0, ms=4.5, label="ET-ACI (isolated)")
    ax.plot(etas_c, [p["score"] for p in cont3["curve_14d_delay"]], "^:", color="#e67e22", lw=1.6, ms=4.2, label="Delayed-ACI (live 60d cont.)")
    ax.plot(etas_c, [p["score"] for p in cont3["curve_14d_et"]], "D-", color="#16a085", lw=1.9, ms=4.2, label="ET-ACI (live 60d cont.)")
    ax.set_title("A. Shift Anomaly: RKI +3d Step (Isolated vs Continuous)", fontweight="bold")
    ax.set_xlabel(r"Step size $\eta$")
    ax.set_ylabel("14-day 90% Pinball loss")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.2)

    ax = axes[0, 1]
    v2_s6 = s3["t2_v2"]["P2_Step6"]
    etas_v = [p["eta"] for p in v2_s6["curve_14d_delay"]]
    ax.plot(etas_v, [p["score"] for p in v2_s6["curve_14d_delay"]], "o--", color="#c0392b", lw=1.8, ms=4.2, label="Delayed-ACI (21d)")
    ax.plot(etas_v, [p["score"] for p in v2_s6["curve_14d_et"]], "s-", color="#1f618d", lw=2.1, ms=4.5, label="ET-ACI")
    ax.axhline(v2_s6["dtaci_del"]["score_mean"], color="#e67e22", ls=":", lw=1.5, label=f"Delayed-DtACI ({v2_s6['dtaci_del']['score_mean']:.3f})")
    ax.axhline(v2_s6["dtaci_et"]["score_mean"], color="#27ae60", ls="-.", lw=1.5, label=f"ET-DtACI ({v2_s6['dtaci_et']['score_mean']:.3f})")
    ax.set_title("B. Shift Anomaly: T2 v2 +6d Step [14d Window]", fontweight="bold")
    ax.set_xlabel(r"Step size $\eta$")
    ax.set_ylabel("14-day 90% Pinball loss")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.4)

    ax = axes[1, 0]
    iso_f5 = s3["rki_isolated"]["freeze5"]
    etas_f = [p["eta"] for p in iso_f5["curve_14d_delay"]]
    ax.plot(etas_f, [p["score"] for p in iso_f5["curve_14d_delay"]], "o--", color="#c0392b", lw=1.8, ms=4.2, label="Delayed-ACI (no trigger)")
    ax.plot(etas_f, [p["score"] for p in iso_f5["curve_14d_et"]], "s-", color="#1f618d", lw=2.1, ms=4.5, label="ET-ACI (post-release overshoot)")
    ax.axhline(iso_f5["dtaci_del"]["score_mean"], color="#e67e22", ls=":", lw=1.5, label=f"Delayed-DtACI ({iso_f5['dtaci_del']['score_mean']:.3f})")
    ax.axhline(iso_f5["dtaci_et"]["score_mean"], color="#27ae60", ls="-.", lw=1.5, label=f"ET-DtACI ({iso_f5['dtaci_et']['score_mean']:.3f})")
    ax.set_title("C. Pure Withholding: RKI 5d Freeze (Overshoot Penalty)", fontweight="bold")
    ax.set_xlabel(r"Step size $\eta$")
    ax.set_ylabel("14-day 90% Pinball loss")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.3)

    ax = axes[1, 1]
    tc = s4["tau_conditional"]
    ax.plot(tc["s_grid"], tc["tau_stat"], "o-", color="#2c3e50", lw=2.0, ms=4.8, label=r"Stationary $F_d$ (no shift)")
    ax.plot(tc["s_grid"], tc["tau_step3"], "s-", color="#1f618d", lw=2.1, ms=4.8, label=r"Post +3d shift $F_d^{\mathrm{post}}$ (10-ep med.)")
    ax.plot(tc["s_grid"], tc["tau_step5"], "^--", color="#d35400", lw=1.9, ms=4.8, label=r"Post +5d shift $F_d^{\mathrm{post}}$ (10-ep med.)")
    ax.axhline(21.0, color="#c0392b", ls=":", lw=1.4, label="Wait-21d baseline")
    ax.set_xscale("log")
    ax.set_xticks([1.02, 1.2, 1.5, 2.0, 3.0, 5.0])
    ax.set_xticklabels(["1.02", "1.2", "1.5", "2.0", "3.0", "5.0"])
    ax.minorticks_off()
    ax.set_title(r"D. Lemma 1 Latency Under Realized Post-Shock $F_d^{\mathrm{post}}$", fontweight="bold")
    ax.set_xlabel(r"Overshoot ratio $s = (S_t+1)/(U_t+1)$")
    ax.set_ylabel("Certification delay (days)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.2)

    fig.suptitle("Shift vs. Withholding Dichotomy: Continuous Shocks, Release Overshoot & Realized Completeness", fontsize=11.4, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"fig_02_shift_vs_withholding.{ext}"))
    plt.close(fig)

    # Fig 3: Stability Region (Proposition 3 distributed-lag vs Schur + Remark 1 bounded oscillation)
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.0), dpi=200)
    st_s = s4["stability"]
    for col, mtype in enumerate(("CL-7d", "B1-CL-7d")):
        sr = st_s["series"][mtype]
        etas = st_s["etas"]
        ecrit = sr["eta_crit_linear"]
        ecrit_et = sr["eta_crit_et_linear"]
        ax_top, ax_bot = axes[0, col], axes[1, col]
        ax_top.axvspan(0.01, 0.15, color="#d5f5e3", alpha=0.55, label=r"Practical zone $[0.01, 0.15]$")
        ax_top.plot(etas, [100 * p["cov"] for p in sr["delayed"]], "o--", color="#c0392b", lw=1.8, ms=4.0, label="Delayed-ACI (21d)")
        ax_top.plot(etas, [100 * p["cov"] for p in sr["et"]], "s-", color="#1f618d", lw=2.1, ms=4.5, label="ET-ACI (distributed-lag damped)")
        ax_top.axhline(90.0, color="#7f8c8d", ls=":", lw=1.1)
        ax_top.axvline(ecrit, color="#d35400", ls="-.", lw=1.3, label=fr"Delayed Schur $\eta_{{\mathrm{{crit}}}}\approx {ecrit:.2f}$")
        ax_top.axvline(ecrit_et, color="#117864", ls="--", lw=1.3, label=fr"ET lin. $\eta_{{\mathrm{{crit}}}}^{{\mathrm{{ET}}}}\approx {ecrit_et:.2f}$")
        ax_top.set_title(f"{'A' if col==0 else 'B'}. 16 States {mtype}: Coverage vs Step Size", fontweight="bold")
        ax_top.set_ylabel("Overall 90% coverage (%)")
        ax_top.grid(alpha=0.25)
        ax_top.legend(fontsize=6.9)

        ax_bot.axvspan(0.01, 0.15, color="#d5f5e3", alpha=0.55)
        ax_bot.plot(etas, [p["margin_sd"] for p in sr["delayed"]], "o--", color="#c0392b", lw=1.8, ms=4.0, label="Delayed-ACI (21d)")
        ax_bot.plot(etas, [p["margin_sd"] for p in sr["et"]], "s-", color="#1f618d", lw=2.1, ms=4.5, label="ET-ACI (distributed-lag + bounded)")
        ax_bot.axvline(ecrit, color="#d35400", ls="-.", lw=1.3)
        ax_bot.axvline(ecrit_et, color="#117864", ls="--", lw=1.3)
        ax_bot.set_title(f"{'C' if col==0 else 'D'}. 16 States {mtype}: Margin $\\mathrm{{SD}}(q_c^U)$", fontweight="bold")
        ax_bot.set_xlabel(r"Adaptation step size $\eta$")
        ax_bot.set_ylabel(r"Temporal SD of $q_c^U$")
        ax_bot.grid(alpha=0.25)
        ax_bot.legend(fontsize=6.9)
    fig.suptitle(r"Distributed-Lag Gain Redistribution ($\eta \leq 0.15$) & Bounded Oscillation ($\eta \geq 0.20$)", fontsize=11.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"fig_03_stability_region.{ext}"))
    plt.close(fig)

    # Fig 4: Normalized Covariance-Aware Decomposition (Panel A dimensionless share of Var(e_lam))
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.5), dpi=200)
    keys_d = [
        ("National_DE__CL-7d__overall", "DE CL-7d\n(overall)"),
        ("National_DE__CL-7d__winter_waves", "DE CL-7d\n(winter)"),
        ("All_16_States__CL-7d__overall", "16 St. CL-7d\n(overall)"),
        ("All_16_States__CL-7d__winter_waves", "16 St. CL-7d\n(winter)"),
        ("All_16_States__B1-CL-7d__winter_waves", "16 St. B1\n(winter)"),
    ]
    ld = s4["lambda_decomp"]
    x = np.arange(len(keys_d))
    n_vnum = [ld[k]["var_num"] / ld[k]["var_lam_exact"] for k, _ in keys_d]
    n_vden = [ld[k]["var_den"] / ld[k]["var_lam_exact"] for k, _ in keys_d]
    n_mcov = [-ld[k]["two_cov"] / ld[k]["var_lam_exact"] for k, _ in keys_d]
    wb = 0.23
    axes[0].bar(x - wb, n_vnum, width=wb, color="#1f618d", label=r"$\mathrm{Var}(e_{\mathrm{num}}) / \mathrm{Var}(e_{\Lambda})$")
    axes[0].bar(x, n_vden, width=wb, color="#d35400", label=r"$\mathrm{Var}(e_{\mathrm{den}}) / \mathrm{Var}(e_{\Lambda})$")
    axes[0].bar(x + wb, n_mcov, width=wb, color="#27ae60", label=r"$-2\mathrm{Cov}(e_{\mathrm{num}}, e_{\mathrm{den}}) / \mathrm{Var}(e_{\Lambda})$")
    axes[0].axhline(1.0, color="#2c3e50", ls="--", lw=1.4, label=r"Exact normalized total $\mathrm{Var}(e_{\Lambda})/\mathrm{Var}(e_{\Lambda}) = 1$")
    axes[0].axhline(0.0, color="black", lw=0.8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([lbl for _, lbl in keys_d], fontsize=8.0)
    axes[0].set_ylim(-1.45, 2.55)
    axes[0].set_ylabel(r"Ratio to $\mathrm{Var}(e_{\Lambda})$")
    axes[0].set_title(r"A. Normalized Identity: $\mathrm{Sum} - 2\mathrm{Cov} = 1$", fontweight="bold")
    axes[0].legend(fontsize=7.0, loc="upper right", ncol=2, framealpha=0.92)
    axes[0].grid(axis="y", alpha=0.25)

    p90_num = [ld[k]["p90_num_log"] for k, _ in keys_d]
    p90_den = [ld[k]["p90_den_log"] for k, _ in keys_d]
    p90_lam = [ld[k]["p90_lam_log"] for k, _ in keys_d]
    axes[1].bar(x - wb, p90_num, width=wb, color="#1f618d", label=r"$q_{90}(\log S_t/\hat{S}_t)$")
    axes[1].bar(x, p90_den, width=wb, color="#d35400", label=r"$q_{90}(\log\hat{\Omega}_t/\Omega_t)$")
    axes[1].bar(x + wb, p90_lam, width=wb, color="#2c3e50", label=r"$q_{90}(\log\Lambda_t/\hat{\Lambda}_t)$")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([lbl for _, lbl in keys_d], fontsize=8.0)
    axes[1].set_ylabel("90th-percentile upper-tail log error")
    axes[1].set_title(r"B. Tail Concentration & Covariance Cancellation", fontweight="bold")
    axes[1].legend(fontsize=7.6, loc="upper left")
    axes[1].grid(axis="y", alpha=0.25)

    fig.suptitle(r"Normalized Covariance-Aware Log-Error Decomposition of $\Lambda_t = S_t / \Omega_t$", fontsize=11.6, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"fig_04_lambda_decomposition.{ext}"))
    plt.close(fig)


def make_all_tables(s1: dict, s2: dict, s3: dict, s4: dict) -> None:
    os.makedirs(TAB_DIR, exist_ok=True)

    # Table 1: ALL 6 Core RKI Panels scored on causal horizon-matured S_c^(21) (with Nested-CV, Delayed-PID, eta=0.05 & DtACI)
    lines1 = [
        r"\begin{table}[!tbp]",
        r"\centering\footnotesize",
        r"\setlength{\tabcolsep}{2.0pt}",
        r"\caption{German RKI evaluation ($1{,}133$ evaluation days, $D=21$\,d, scored against causal horizon-matured $S_c^{(21)}$; see Table~\ref{tab:external_raw_d40} for NaN-free $80{+}$d finalized truth and Supplementary Table~\ref{S-tab:s5_retro} for external $B_5$-NPE). Cells show coverage (Pinball loss) for \texttt{Static}, rolling empirical intervals (\texttt{Emp-Roll}), online \texttt{Nested-CV} (\texttt{Del}/\texttt{ET}), \texttt{Del-PID} ($\eta=0.05$, $k_I=0.05$), fixed $\eta=0.05$ ($<\eta_{\mathrm{crit}}^{\mathrm{Delay}}\approx 0.081$), and $q$-space \texttt{DtACI}.}",
        r"\label{tab:rki_main}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lllrrrrrrrr@{}}",
        r"\toprule",
        r"Panel \& Base & Target & Window & Static (pb) & Emp-Roll (pb) & Del-NCV (pb) & ET-NCV (pb) & Del-PID (pb) & Del $0.05$ & ET $0.05$ & ET-DtACI \\",
        r"\midrule",
    ]
    core_runs = [
        ("National_DE__CL-7d", "DE CL-7d"),
        ("National_DE__B1-CL-7d", r"DE $B_1$"),
        ("All_16_States__CL-7d", "16 States CL-7d"),
        ("All_16_States__B1-CL-7d", r"16 States $B_1$"),
        ("DE_6_Age_Strata__CL-7d", "DE 6 Age CL-7d"),
        ("DE_6_Age_Strata__B1-CL-7d", r"DE 6 Age $B_1$"),
    ]
    for idx_k, (key, lbl) in enumerate(core_runs):
        r = s1["runs"][key]
        for wkey, wlbl in [("S_overall", "Full (1,133d)"), ("S_winter", "Winter waves")]:
            blk = r[wkey]
            st, er, f05, dt = blk["static"], blk["emp_roll"], blk["fixed"]["eta_0.05"], blk["dtaci"]
            ncd, nce, pid5 = blk["nested_cv"]["delayed"], blk["nested_cv"]["et"], blk["pid_005"]
            lines1.append(
                f"{lbl} & $S_t^{{(21)}}$ & {wlbl} & {100*st['cov']:.1f}\\% ({st['score']:.3f}) & "
                f"{100*er['cov']:.1f}\\% ({er['score']:.3f}) & "
                f"{100*ncd['cov']:.1f}\\% ({ncd['score']:.3f}) & "
                f"{100*nce['cov']:.1f}\\% ({nce['score']:.3f}) & "
                f"{100*pid5['cov']:.1f}\\% ({pid5['score']:.3f}) & "
                f"{100*f05['cov_delayed']:.1f}\\% ({f05['score_delayed']:.3f}) & "
                f"{100*f05['cov_et']:.1f}\\% ({f05['score_et']:.3f}) & "
                f"{100*dt['cov_et']:.1f}\\% ({dt['score_et']:.3f}) \\\\"
            )
        if key in ("National_DE__CL-7d", "All_16_States__CL-7d", "All_16_States__B1-CL-7d"):
            lb = r["L_winter"]
            f05l, dtl, erl = lb["fixed"]["eta_0.05"], lb["dtaci"], lb["emp_roll"]
            lines1.append(
                f"{lbl} & $\\Lambda_t^{{(21)}}$ & Winter waves & {100*lb['static']['cov']:.1f}\\% ({lb['static']['score']:.3f}) & "
                f"{100*erl['cov']:.1f}\\% ({erl['score']:.3f}) & -- & -- & -- & "
                f"{100*f05l['cov_delayed']:.1f}\\% ({f05l['score_delayed']:.3f}) & "
                f"{100*f05l['cov_et']:.1f}\\% ({f05l['score_et']:.3f}) & "
                f"{100*dtl['cov_et']:.1f}\\% ({dtl['score_et']:.3f}) \\\\"
            )
        if idx_k < len(core_runs) - 1:
            lines1.append(r"\addlinespace")
    lines1 += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    with open(os.path.join(TAB_DIR, "table_1_rki_main.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines1) + "\n")

    # Table 2: External PR Dengue (26w) + ALL 6 Raw Un-Preprocessed RKI Panels + Raw & Clean D=40 + Valid NaN-free 80+d
    den = s2["pr_dengue"]
    raw = s2["raw_rki"]
    d40 = s2["d40_and_80plus"]
    v80 = d40["d21_vs_80plus"]
    lines2_ext = [
        r"\begin{table}[!tbp]",
        r"\centering\footnotesize",
        r"\setlength{\tabcolsep}{2.2pt}",
        r"\caption{External replication, full-panel raw un-preprocessed RKI ($0.59\%$ cells $<0$, zero smoothing), long horizon ($D=40$\,d, $q_0^U="
        + f"{d40['q0_U']:.2f}" + r"$), and valid NaN-free $80{+}$d finalized truth ($" + f"{v80['n_valid_days']:,}" + r"$ days ending " + v80["last_valid_date"] + r"). Uniform coverage (Pinball) reporting across all rows.}",
        r"\label{tab:external_raw_d40}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}llrrrrrr@{}}",
        r"\toprule",
        r"Dataset / Sensitivity & Window / Truth & Static (pb) & Emp-Roll (pb) & Del $\eta{=}0.05$ (pb) & ET $\eta{=}0.05$ (pb) & Del-DtACI / 0.01 & ET-DtACI / 0.01 \\",
        r"\midrule",
    ]
    for wlbl, blk in [("Overall (957w, 26w truth)", den["overall"]), ("Aug--Dec High (394w, 26w)", den["high_season"])]:
        f05, dt = blk["fixed"]["eta_0.05"], blk["dtaci"]
        lines2_ext.append(
            f"PR Dengue ($D=8$w) & {wlbl} & {100*blk['static']['cov']:.1f}\\% ({blk['static']['score']:.3f}) & "
            f"{100*blk['emp_roll']['cov']:.1f}\\% ({blk['emp_roll']['score']:.3f}) & "
            f"{100*f05['cov_delayed']:.1f}\\% ({f05['score_delayed']:.3f}) & "
            f"{100*f05['cov_et']:.1f}\\% ({f05['score_et']:.3f}) & "
            f"{100*dt['cov_delayed']:.1f}\\% ({dt['score_delayed']:.3f}) & "
            f"{100*dt['cov_et']:.1f}\\% ({dt['score_et']:.3f}) \\\\"
        )
    lines2_ext.append(r"\midrule")
    for pkey, plbl in [
        ("National_DE__CL-7d", "Raw DE CL-7d (FTR 0.00\\%)"),
        ("National_DE__B1-CL-7d", r"Raw DE $B_1$ (FTR 0.00\%)"),
        ("All_16_States__CL-7d", "Raw 16 St. CL-7d (FTR 0.49\\%)"),
        ("All_16_States__B1-CL-7d", r"Raw 16 St. $B_1$ (FTR 0.39\%)"),
        ("DE_6_Age_Strata__CL-7d", "Raw 6 Age CL-7d (FTR 0.60\\%)"),
        ("DE_6_Age_Strata__B1-CL-7d", r"Raw 6 Age $B_1$ (FTR 0.30\%)"),
    ]:
        rp = raw["all_panels"][pkey]
        lines2_ext.append(
            f"{plbl} & Overall ($S^{{(21)}}$) & {100*rp['static_overall']['cov_mean']:.1f}\\% ({rp['static_overall']['score_mean']:.3f}) & "
            f"{100*rp['emp_roll_overall']['cov_mean']:.1f}\\% ({rp['emp_roll_overall']['score_mean']:.3f}) & "
            f"{100*rp['eta05_delayed_ov']['cov_mean']:.1f}\\% ({rp['eta05_delayed_ov']['score_mean']:.3f}) & "
            f"{100*rp['eta05_et_ov']['cov_mean']:.1f}\\% ({rp['eta05_et_ov']['score_mean']:.3f}) & "
            f"{100*rp['dtaci_ov']['delayed']['cov_mean']:.1f}\\% ({rp['dtaci_ov']['delayed']['score_mean']:.3f}) & "
            f"{100*rp['dtaci_ov']['et']['cov_mean']:.1f}\\% ({rp['dtaci_ov']['et']['score_mean']:.3f}) \\\\"
        )
    raw40 = raw["d40_raw_16states"]
    lines2_ext.append(
        f"Raw 16 St. ($D=40$d, FTR 0.97\\%) & Overall ($S^{{(40)}}$) & {100*raw40['static_ov']['cov_mean']:.1f}\\% ({raw40['static_ov']['score_mean']:.3f}) & "
        f"{100*raw40['emp_roll_ov']['cov_mean']:.1f}\\% ({raw40['emp_roll_ov']['score_mean']:.3f}) & "
        f"{100*raw40['eta05_delayed_ov']['cov_mean']:.1f}\\% ({raw40['eta05_delayed_ov']['score_mean']:.3f}) & "
        f"{100*raw40['eta05_et_ov']['cov_mean']:.1f}\\% ({raw40['eta05_et_ov']['score_mean']:.3f}) & "
        f"{100*raw40['dtaci_ov']['delayed']['cov_mean']:.1f}\\% ({raw40['dtaci_ov']['delayed']['score_mean']:.3f}) & "
        f"{100*raw40['dtaci_ov']['et']['cov_mean']:.1f}\\% ({raw40['dtaci_ov']['et']['score_mean']:.3f}) \\\\"
    )
    lines2_ext.append(r"\midrule")
    for wlbl, st_b, er_b, d_b, e_b, dtd, dte in [
        ("Overall (1,095d)", d40["static_overall"], d40["emp_roll_overall"], d40["fixed"]["eta_0.05"]["overall_delayed"], d40["fixed"]["eta_0.05"]["overall_et"], d40["dtaci_overall"]["delayed"], d40["dtaci_overall"]["et"]),
        ("Winter waves", d40["static_winter"], d40["emp_roll_winter"], d40["fixed"]["eta_0.05"]["winter_delayed"], d40["fixed"]["eta_0.05"]["winter_et"], d40["dtaci_winter"]["delayed"], d40["dtaci_winter"]["et"]),
    ]:
        lines2_ext.append(
            f"RKI Extended ($D=40$d) & {wlbl} & {100*st_b['cov_mean']:.1f}\\% ({st_b['score_mean']:.3f}) & "
            f"{100*er_b['cov_mean']:.1f}\\% ({er_b['score_mean']:.3f}) & "
            f"{100*d_b['cov_mean']:.1f}\\% ({d_b['score_mean']:.3f}) & "
            f"{100*e_b['cov_mean']:.1f}\\% ({e_b['score_mean']:.3f}) & "
            f"{100*dtd['cov_mean']:.1f}\\% ({dtd['score_mean']:.3f}) & "
            f"{100*dte['cov_mean']:.1f}\\% ({dte['score_mean']:.3f}) \\\\"
        )
    # Valid NaN-free 80+d truth rows (last 2 cols give eta=0.01 Del / ET)
    lines2_ext.append(r"\midrule")
    lines2_ext.append(
        r"\emph{Finalized $80{+}$d check} & \emph{(cols 7--8: Del/ET $\eta{=}0.01$)} & & & & & \emph{Del $0.01$ (pb)} & \emph{ET $0.01$ (pb)} \\"
    )
    lines2_ext.append(
        f"$D{{=}}21$ vs $80{{+}}$d (NaN-free) & Overall (1,095d) & "
        f"{100*v80['static']['overall']['cov']:.1f}\\% ({v80['static']['overall']['score']:.3f}) & "
        f"{100*v80['emp_roll']['overall']['cov']:.1f}\\% ({v80['emp_roll']['overall']['score']:.3f}) & "
        f"{100*v80['delayed_05']['overall']['cov']:.1f}\\% ({v80['delayed_05']['overall']['score']:.3f}) & "
        f"{100*v80['et_05']['overall']['cov']:.1f}\\% ({v80['et_05']['overall']['score']:.3f}) & "
        f"{100*v80['delayed_01']['overall']['cov']:.1f}\\% ({v80['delayed_01']['overall']['score']:.3f}) & "
        f"{100*v80['et_01']['overall']['cov']:.1f}\\% ({v80['et_01']['overall']['score']:.3f}) \\\\"
    )
    lines2_ext.append(
        f"$D{{=}}21$ vs $80{{+}}$d (NaN-free) & Winter waves & "
        f"{100*v80['static']['winter']['cov']:.1f}\\% ({v80['static']['winter']['score']:.3f}) & "
        f"{100*v80['emp_roll']['winter']['cov']:.1f}\\% ({v80['emp_roll']['winter']['score']:.3f}) & "
        f"{100*v80['delayed_05']['winter']['cov']:.1f}\\% ({v80['delayed_05']['winter']['score']:.3f}) & "
        f"{100*v80['et_05']['winter']['cov']:.1f}\\% ({v80['et_05']['winter']['score']:.3f}) & "
        f"{100*v80['delayed_01']['winter']['cov']:.1f}\\% ({v80['delayed_01']['winter']['score']:.3f}) & "
        f"{100*v80['et_01']['winter']['cov']:.1f}\\% ({v80['et_01']['winter']['score']:.3f}) \\\\"
    )
    lines2_ext += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    with open(os.path.join(TAB_DIR, "table_2_external_raw_d40.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines2_ext) + "\n")

    # Table 3: Dichotomy at stable eta=0.05 + DtACI (Isolated + Continuous Zero-Overlap + T2 v2)
    lines3_dich = [
        r"\begin{table}[!tbp]",
        r"\centering\footnotesize",
        r"\setlength{\tabcolsep}{2.2pt}",
        r"\caption{Shift versus withholding dichotomy (14-day post-shock window $[t^*, t^*{+}13]$) at stable $\eta=0.05$ and \texttt{DtACI}. Under Isolated RKI ($N=160$, frozen point predictor on all rows including Stationary/Null), Wait-$D$ \texttt{Delayed-ACI} receives zero updates in $[t^*, t^*{+}13]$ and equals \texttt{Static}. Continuous RKI runs live for 60\,d pre-shock from calibration $[40, 111)$. Intervals are 10-date calendar-clustered 95\% CIs ($\Delta\mathrm{pb} = \mathrm{ET} - \mathrm{Del}$ at $\eta=0.05$).}",
        r"\label{tab:dichotomy}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}llrrrrr@{}}",
        r"\toprule",
        r"Protocol & Regime (Type) & Static / ET cov & $\tau_{\mathrm{med}}^U$ ($s_{\mathrm{med}}$) & $\eta{=}0.05$ Del/ET (red.) & 10-date CI ($\Delta\mathrm{pb}$) & DtACI Del/ET (red.) \\",
        r"\midrule",
    ]
    for sk in ("step3", "step5", "drift4", "step3_freeze5", "freeze5_pure", "freeze5", "freeze7", "none"):
        x = s3["rki_isolated"][sk]
        d = x["diag_14d"]
        ci = x["eta05_pb_diff_clustered_ci"]
        ts = f"{d['tauU_med']:.0f}\\,d ({d['s_med']:.2f})" if d["tauU_med"] is not None else "--"
        lines3_dich.append(
            f"RKI Iso & {x['label']} & {100*x['static_14d']['cov']:.1f}\\% / {100*x['eta05_et']['cov_mean']:.1f}\\% & {ts} & "
            f"{x['eta05_del']['score_mean']:.3f}/{x['eta05_et']['score_mean']:.3f} ({100*x['eta05_red']:+.1f}\\%) & "
            f"[{ci[1]:+.3f}, {ci[2]:+.3f}] & "
            f"{x['dtaci_del']['score_mean']:.3f}/{x['dtaci_et']['score_mean']:.3f} ({100*x['dtaci_red']:+.1f}\\%) \\\\"
        )
    lines3_dich.append(r"\addlinespace")
    for sk in ("step3", "step5", "drift4", "freeze5", "none"):
        x = s3["rki_continuous_nonfrozen"][sk]
        d = x["diag_14d"]
        ci = x["eta05_pb_diff_clustered_ci"]
        ts = f"{d['tauU_med']:.0f}\\,d ({d['s_med']:.2f})" if d["tauU_med"] is not None else "--"
        lines3_dich.append(
            f"RKI Cont & {x['label']} & {100*x['static_14d']['cov']:.1f}\\% / {100*x['eta05_et']['cov_mean']:.1f}\\% & {ts} & "
            f"{x['eta05_del']['score_mean']:.3f}/{x['eta05_et']['score_mean']:.3f} ({100*x['eta05_red']:+.1f}\\%) & "
            f"[{ci[1]:+.3f}, {ci[2]:+.3f}] & "
            f"{x['dtaci_del']['score_mean']:.3f}/{x['dtaci_et']['score_mean']:.3f} ({100*x['dtaci_red']:+.1f}\\%) \\\\"
        )
    lines3_dich.append(r"\midrule")
    for rk in ("P8_Drift", "P1_Step3", "P2_Step6", "P7_Step6Freeze5", "P4_Freeze3", "P5_Freeze5", "P6_Freeze7", "P0_Base"):
        x = s3["t2_v2"][rk]
        d = x["diag_14d"]
        ts = f"{d['tauU_med']:.0f}\\,d ({d['s_med']:.2f})" if d["tauU_med"] is not None else "--"
        lines3_dich.append(
            f"T2 v2 & {x['label']} & {100*x['static_14d']['cov']:.1f}\\% / {100*x['eta05_et']['cov_mean']:.1f}\\% & {ts} & "
            f"{x['eta05_del']['score_mean']:.3f}/{x['eta05_et']['score_mean']:.3f} ({100*x['eta05_red']:+.1f}\\%) & "
            f"-- & "
            f"{x['dtaci_del']['score_mean']:.3f}/{x['dtaci_et']['score_mean']:.3f} ({100*x['dtaci_red']:+.1f}\\%) \\\\"
        )
    lines3_dich += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    with open(os.path.join(TAB_DIR, "table_3_dichotomy.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines3_dich) + "\n")

    # Table 4: Covariance-Aware Lambda Decomposition (links to rem:lambda-decomp)
    ld_keys = [
        ("National_DE__CL-7d__overall", "DE CL-7d (overall)"),
        ("National_DE__CL-7d__winter_waves", "DE CL-7d (winter waves)"),
        ("National_DE__B1-CL-7d__overall", r"DE $B_1$ (overall)"),
        ("National_DE__B1-CL-7d__winter_waves", r"DE $B_1$ (winter waves)"),
        ("All_16_States__CL-7d__overall", "16 States CL-7d (overall)"),
        ("All_16_States__CL-7d__winter_waves", "16 States CL-7d (winter waves)"),
        ("All_16_States__B1-CL-7d__overall", r"16 States $B_1$ (overall)"),
        ("All_16_States__B1-CL-7d__winter_waves", r"16 States $B_1$ (winter waves)"),
    ]
    r_vals = [s4["lambda_decomp"][k]["corr_num_den"] for k, _ in ld_keys]
    rat_vals = [s4["lambda_decomp"][k]["var_num_over_var_lam"] for k, _ in ld_keys]
    lines4 = [
        r"\begin{table}[!tbp]",
        r"\centering\footnotesize",
        r"\setlength{\tabcolsep}{3.2pt}",
        (
            r"\caption{Covariance-aware log-error variance decomposition $\mathrm{Var}(e_{\Lambda}) = \mathrm{Var}(e_{\mathrm{num}}) + \mathrm{Var}(e_{\mathrm{den}}) - 2\,\mathrm{Cov}(e_{\mathrm{num}}, e_{\mathrm{den}})$ across German RKI panels (Remark~\ref{rem:lambda-decomp}). Shared short lags induce positive correlation $r = "
            + f"{min(r_vals):.2f}$--${max(r_vals):.2f}$"
            + r", leaving $\mathrm{Var}(e_{\mathrm{num}})/\mathrm{Var}(e_{\Lambda}) = "
            + f"{min(rat_vals):.2f}$--${max(rat_vals):.2f}\\times$"
            + r" while covariance cancellation ensures $q_{90}(e_{\Lambda}) < q_{90}(e_{\mathrm{num}})$.}"
        ),
        r"\label{tab:lambda_decomp}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lrrrrrrr@{}}",
        r"\toprule",
        r"Panel \& Window & $\mathrm{Var}(e_{\mathrm{num}})$ & $\mathrm{Var}(e_{\mathrm{den}})$ & Corr $r$ & $2\,\mathrm{Cov}$ & $\mathrm{Var}(e_{\Lambda})$ & $q_{90}(e_{\mathrm{num}})$ & $q_{90}(e_{\Lambda})$ \\",
        r"\midrule",
    ]
    for k, lbl in ld_keys:
        v = s4["lambda_decomp"][k]
        lines4.append(
            f"{lbl} & {v['var_num']:.4f} & {v['var_den']:.4f} & {v['corr_num_den']:.2f} & "
            f"{v['two_cov']:.4f} & {v['var_lam_exact']:.4f} & {v['p90_num_log']:.3f} & {v['p90_lam_log']:.3f} \\\\"
        )
    lines4 += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    with open(os.path.join(TAB_DIR, "table_4_lambda_decomp.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines4) + "\n")

    # Table S1: Related Work (includes Kim et al. 2026 & Skalse et al. 2026 & Angelopoulos et al. 2023)
    s1_lines = [
        r"\begin{table}[!tbp]",
        r"\centering\footnotesize",
        r"\setlength{\tabcolsep}{2.8pt}",
        r"\caption{Comparison with the closest conformal inference and epidemic nowcasting literature.}",
        r"\label{tab:s1_related}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}llllll@{}}",
        r"\toprule",
        r"Work & Feedback structure & Online / non-exch. & Uses $y_{t,d} \uparrow N_t$? & $\Lambda_t$ prop. & Dichotomy / stability \\",
        r"\midrule",
        r"Cand\`es, Lei, Ren (2023) & Static right censoring & No (exchangeable) & No & No & No \\",
        r"Liu, de Paula, Tamer (2025) & Static interval outcomes & No (exchangeable) & No & No & No \\",
        r"Angelopoulos et al.\ (2023) & Immediate error PID & Yes (conformal PID) & No & No & No \\",
        r"Wang \& Hyndman (2024) & Multi-step ARMA errors & Yes (ACI/PID) & No & No & Linear MA step control \\",
        r"Bao et al.\ (2025, CAP) & Selective delayed outcomes & Yes (FCR) & No & No & No \\",
        r"Lu et al.\ (2025) & Delayed selection feedback & Yes (FDR/conformal) & No & No & Feedback-enhanced \\",
        r"Johnson et al.\ (2025) & Historical empirical errors & Rolling non-conformal & No & No & Empirical baseline \\",
        r"Wang \& Simeone (2026) & Random lag / capacity drop & Yes (OCRC/IPW) & No & No & Capacity scaling \\",
        r"Kim et al.\ (2026) & Delayed / revised outcomes & Yes (downside mix) & No & No & No \\",
        r"Skalse et al.\ (2026) & Active label queries & Yes (partial monitoring) & No & No & Regret / query bound \\",
        r"El Halabi \& Brandt (2026) & Fixed lag $\tau$ reveal & Yes (ACI) & No (blind $\tau$\,d) & No & $r=\tau/L$ diagnostic \\",
        r"\textbf{ET-ACI (this work)} & \textbf{Daily monotone lower bound} & \textbf{Yes (ACI / $q$-DtACI)} & \textbf{Yes ($\tau_t^U \ll D$)} & \textbf{Yes} & \textbf{Shift/Withhold + Dist.-Lag} \\",
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table}",
    ]
    with open(os.path.join(TAB_DIR, "table_s1_related_work.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(s1_lines) + "\n")

    # Table S2: Comprehensive Sensitivity, Event-Level Surges, Ablations, Original-Scale Pinball, and Detector ROC
    r16 = s1["runs"]["All_16_States__CL-7d"]
    ts = r16["twosided_winter"]
    ov_r16 = r16["S_overall"]
    win_r16 = r16["S_winter"]
    nc16_win = win_r16["nested_cv"]
    nc16_ov = ov_r16["nested_cv"]
    bf = s3["backfill_detector"]
    hp = s2["raw_rki"]["heavy_purge_stress"]["eta_0.05"]
    hp10 = s2["raw_rki"]["heavy_purge_stress"]["eta_0.10"]
    abl = s1["ablations_16st"]
    ep_omic = s1["real_episodes"]["nov_dec_2021_delta_omicron"]
    ep_aut = s1["real_episodes"]["sep_oct_2022_autumn"]
    roc_h = bf["roc_holdout_last5"]
    den_hp = den["ebcl_hyperparam_sensitivity"]
    emp_sw = s1["emp_roll_window_sweep_16st"]
    cal_yr = s1["calendar_year_breakdown_16st"]
    blk_s = s1["block_length_sensitivity_16st"]
    p28 = s1["paired_28d_cis_16st"]["overall"]
    s2_lines = [
        r"\begin{table}[!tbp]",
        r"\centering\footnotesize",
        r"\setlength{\tabcolsep}{3.2pt}",
        r"\caption{Sensitivity, ablations, \texttt{Empirical-Roll} window sweep, calendar-year breakdown, block-length sensitivity and paired CIs, real surge episodes, original-count Pinball, and backfill detector ROC on 16-state RKI and Puerto Rico Dengue.}",
        r"\label{tab:s2_twosided}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lrr@{}}",
        r"\toprule",
        r"Sensitivity / Ablation / Episode & Comparator (\texttt{Delayed} / Baseline) & \texttt{ET-ACI} / Alternative \\",
        r"\midrule",
    ]
    for pd, pe in zip(ts["delayed_curve"], ts["et_curve"]):
        if pd["eta"] not in (0.01, 0.05, 0.10):
            continue
        s2_lines.append(
            f"Two-sided 90\\% winter $\\eta={pd['eta']:.2f}$ ($w_2$, IS90) & {100*pd['cov']:.1f}\\% ({pd['width']:.3f}, {pd['score']:.3f}) & "
            f"{100*pe['cov']:.1f}\\% ({pe['width']:.3f}, {pe['score']:.3f}) \\\\"
        )
    s2_lines.append(r"\midrule")
    s2_lines.append(
        f"Optimal $\\eta=0.01$ 16 St.\\ Overall ($w$, log pb) & "
        f"{100*ov_r16['fixed']['eta_0.01']['cov_delayed']:.1f}\\% ({ov_r16['fixed']['eta_0.01']['width_delayed']:.3f}, {ov_r16['fixed']['eta_0.01']['score_delayed']:.4f}) & "
        f"{100*ov_r16['fixed']['eta_0.01']['cov_et']:.1f}\\% ({ov_r16['fixed']['eta_0.01']['width_et']:.3f}, {ov_r16['fixed']['eta_0.01']['score_et']:.4f}) \\\\"
    )
    s2_lines.append(
        f"Online Nested-CV 16 St.\\ Overall ($w$, log pb) & "
        f"{100*nc16_ov['delayed']['cov']:.1f}\\% ({nc16_ov['delayed']['width']:.3f}, {nc16_ov['delayed']['score']:.4f}) & "
        f"{100*nc16_ov['et']['cov']:.1f}\\% ({nc16_ov['et']['width']:.3f}, {nc16_ov['et']['score']:.4f}) \\\\"
    )
    s2_lines.append(
        f"Original-scale Pinball $\\eta=0.05$ (16 St.\\ Overall / Winter) & "
        f"{ov_r16['fixed']['eta_0.05']['score_raw_delayed']:.2f} / {win_r16['fixed']['eta_0.05']['score_raw_delayed']:.2f} & "
        f"{ov_r16['fixed']['eta_0.05']['score_raw_et']:.2f} / {win_r16['fixed']['eta_0.05']['score_raw_et']:.2f} \\\\"
    )
    s2_lines.append(
        f"Lag-0-only trigger ablation ($\eta=0.05$ Ov / Win log pb) & "
        f"Lag-0 only: {100*abl['lag0_only_eta05_ov']['cov_mean']:.1f}\\% ({abl['lag0_only_eta05_ov']['score_mean']:.4f} / {abl['lag0_only_eta05_win']['score_mean']:.4f}) & "
        f"Full-lag ET: {100*ov_r16['fixed']['eta_0.05']['cov_et']:.1f}\\% ({ov_r16['fixed']['eta_0.05']['score_et']:.4f} / {win_r16['fixed']['eta_0.05']['score_et']:.4f}) \\\\"
    )
    dt2 = abl["dtaci_lr_sensitivity"]["lr_2"]
    dt10 = abl["dtaci_lr_sensitivity"]["lr_10"]
    dt30 = abl["dtaci_lr_sensitivity"]["lr_30"]
    s2_lines.append(
        f"$q$-DtACI learning-rate $l_w \\in \\{{2, 10, 30\\}}$ cov (log pb) & "
        f"Del: {100*dt2['delayed_ov']['cov_mean']:.1f} / {100*dt10['delayed_ov']['cov_mean']:.1f} / {100*dt30['delayed_ov']['cov_mean']:.1f}\\% & "
        f"ET: {100*dt2['et_ov']['cov_mean']:.1f} ({dt2['et_ov']['score_mean']:.4f}) / {100*dt10['et_ov']['cov_mean']:.1f} ({dt10['et_ov']['score_mean']:.4f}) / {100*dt30['et_ov']['cov_mean']:.1f}\\% \\\\"
    )
    s2_lines.append(r"\midrule")
    s2_lines.append(
        f"Real RKI Nov--Dec 2021 Delta/Omicron ($n=61$d, Stat: {100*ep_omic['static']['cov']:.1f}\\%, pb {ep_omic['static']['score']:.4f}) & "
        f"Del 0.01 / 0.05: {100*ep_omic['del_01']['cov']:.1f} ({ep_omic['del_01']['score']:.4f}) / {100*ep_omic['del_05']['cov']:.1f}\\% ({ep_omic['del_05']['score']:.4f}) & "
        f"ET 0.01 / 0.05: {100*ep_omic['et_01']['cov']:.1f} ({ep_omic['et_01']['score']:.4f}) / {100*ep_omic['et_05']['cov']:.1f}\\% ({ep_omic['et_05']['score']:.4f}) \\\\"
    )
    s2_lines.append(
        f"Real RKI Sep--Oct 2022 Autumn ($n=47$d, Stat: {100*ep_aut['static']['cov']:.1f}\\%, pb {ep_aut['static']['score']:.4f}) & "
        f"Del 0.05 / PID: {100*ep_aut['del_05']['cov']:.1f} ({ep_aut['del_05']['score']:.4f}) / {100*ep_aut['pid_05']['cov']:.1f}\\% ({ep_aut['pid_05']['score']:.4f}) & "
        f"ET 0.05 / NCV: {100*ep_aut['et_05']['cov']:.1f} ({ep_aut['et_05']['score']:.4f}) / {100*ep_aut['et_ncv']['cov']:.1f}\\% ({ep_aut['et_ncv']['score']:.4f}) \\\\"
    )
    s2_lines.append(
        f"Dengue EB-CL prior/win sens.\\ ($w_1=0.5$ / $t_w=78$w High ET-DtACI) & "
        f"Main ($0.7,1.5,52$): {100*den_hp['w070_k15_t52_main']['dtaci_et_hi']['cov']:.1f}\\% ({den_hp['w070_k15_t52_main']['dtaci_et_hi']['pb']:.3f}) & "
        f"$w_1{{=}}0.5$: {100*den_hp['w050_k15_t52']['dtaci_et_hi']['cov']:.1f}\\%, $t_w{{=}}78$: {100*den_hp['w070_k15_t78']['dtaci_et_hi']['cov']:.1f}\\% \\\\"
    )
    s2_lines.append(r"\midrule")
    s2_lines.append(
        f"Emp-Roll window sweep ($W=60, 90, 120$d; 16 St.\\ $S^{{(21)}}$) & "
        f"W60: {100*emp_sw['w60']['overall']['cov']:.1f}\\% ({emp_sw['w60']['overall']['score']:.4f}) / W90: {100*emp_sw['w90']['overall']['cov']:.1f}\\% ({emp_sw['w90']['overall']['score']:.4f}) & "
        f"W120: {100*emp_sw['w120']['overall']['cov']:.1f}\\% ({emp_sw['w120']['overall']['score']:.4f}) \\\\"
    )
    s2_lines.append(
        f"Emp-Roll window sweep ($W=180, 365$d, Expanding) & "
        f"W180: {100*emp_sw['w180']['overall']['cov']:.1f}\\% ({emp_sw['w180']['overall']['score']:.4f}) / W365: {100*emp_sw['w365']['overall']['cov']:.1f}\\% ({emp_sw['w365']['overall']['score']:.4f}) & "
        f"Exp: {100*emp_sw['expanding']['overall']['cov']:.1f}\\% ({emp_sw['expanding']['overall']['score']:.4f}) \\\\"
    )
    for yr_s in ("2021", "2022", "2023", "2024"):
        yc = cal_yr[yr_s]
        s2_lines.append(
            f"Calendar yr {yr_s} ({yc['n_days']}d): Stat / ER60 / ER365 & "
            f"Stat: {100*yc['static']['cov']:.1f}\\% ({yc['static']['score']:.4f}) / ER60: {100*yc['emp_roll_60']['cov']:.1f}\\% ({yc['emp_roll_60']['score']:.4f}) & "
            f"ER365: {100*yc['emp_roll_365']['cov']:.1f}\\% ({yc['emp_roll_365']['score']:.4f}) \\\\"
        )
        s2_lines.append(
            f"Calendar yr {yr_s} ({yc['n_days']}d): Del vs.\\ ET (0.01 / 0.05 / NCV) & "
            f"Del: {100*yc['del_01']['cov']:.1f} ({yc['del_01']['score']:.4f}) / {100*yc['del_05']['cov']:.1f} ({yc['del_05']['score']:.4f}) / {100*yc['del_ncv']['cov']:.1f}\\% ({yc['del_ncv']['score']:.4f}) & "
            f"ET: {100*yc['et_01']['cov']:.1f} ({yc['et_01']['score']:.4f}) / {100*yc['et_05']['cov']:.1f} ({yc['et_05']['score']:.4f}) / {100*yc['et_ncv']['cov']:.1f}\\% ({yc['et_ncv']['score']:.4f}) \\\\"
        )
    s2_lines.append(r"\midrule")
    for bkey, blbl in [
        ("et05_minus_del05", r"ET(0.05)$-$Del(0.05)"),
        ("et01_minus_del01", r"ET(0.01)$-$Del(0.01)"),
        ("etncv_minus_delncv", r"ET-NCV$-$Del-NCV"),
    ]:
        c28 = blk_s["block_28d"][bkey]["pinball_diff"]
        c84 = blk_s["block_84d"][bkey]["pinball_diff"]
        c168 = blk_s["block_168d"][bkey]["pinball_diff"]
        s2_lines.append(
            f"Block-length sens.\\ 28/84/168d ($\\Delta\\mathrm{{pb}}$ {blbl}) & "
            f"28d: [{c28[1]:+.4f}, {c28[2]:+.4f}] / 84d: [{c84[1]:+.4f}, {c84[2]:+.4f}] & "
            f"168d: [{c168[1]:+.4f}, {c168[2]:+.4f}] \\\\"
        )
    c_ns = p28["et_ncv_minus_static"]["pinball_diff"]
    c_ne60 = p28["et_ncv_minus_emp60"]["pinball_diff"]
    c_ne365 = p28["et_ncv_minus_emp365"]["pinball_diff"]
    c_e1s = p28["et01_minus_static"]["pinball_diff"]
    s2_lines.append(
        f"Paired 28d block CIs ($\\Delta\\mathrm{{pb}}$): ET-NCV vs.\\ Stat / ER60 & "
        f"vs.\\ Stat: {c_ns[0]:+.4f} [{c_ns[1]:+.4f}, {c_ns[2]:+.4f}] & "
        f"vs.\\ ER60: {c_ne60[0]:+.4f} [{c_ne60[1]:+.4f}, {c_ne60[2]:+.4f}] \\\\"
    )
    s2_lines.append(
        f"Paired 28d block CIs ($\\Delta\\mathrm{{pb}}$): NCV$-$ER365 / ET(0.01)$-$Stat & "
        f"NCV$-$ER365: {c_ne365[0]:+.4f} [{c_ne365[1]:+.4f}, {c_ne365[2]:+.4f}] & "
        f"ET01$-$Stat: {c_e1s[0]:+.4f} [{c_e1s[1]:+.4f}, {c_e1s[2]:+.4f}] \\\\"
    )
    s2_lines.append(r"\midrule")
    s2_lines.append(
        f"Heavy downward-rev.\\ stress ($\eta=0.05$, FTR {100*hp['false_trig_rate']:.1f}\\%) & "
        f"Unrec: {100*hp['cov_unrec']:.1f}\\% ($w={hp['width_unrec']:.3f}$) & "
        f"Rec: {100*hp['cov_rec']:.1f}\\% ($w={hp['width_rec']:.3f}$) \\\\"
    )
    s2_lines.append(
        f"Backfill drop detector (All / Holdout ROC-AUC {roc_h['auc']:.3f}) & "
        f"Pure $r=0$ / 85\\% Freeze: {100*bf['freeze5_pure']['days_1_4']:.1f}\\% / {100*bf['freeze5']['days_1_4']:.1f}\\% & "
        f"Shift +3d / Drift / Null FPR: {100*bf['step3']['days_1_4']:.1f}\\% / {100*bf['drift4']['days_1_4']:.1f}\\% / {100*bf['none']['days_1_4']:.1f}\\% \\\\"
    )
    s2_lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    with open(os.path.join(TAB_DIR, "table_s2_twosided_sensitivity.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(s2_lines) + "\n")

    # Table S3: Stability Grid + Companion-Matrix Critical Step Sizes + Prop 1 Realized Bounds
    st_s = s4["stability"]
    cl_sl, b1_sl = st_s["series"]["CL-7d"], st_s["series"]["B1-CL-7d"]
    diag01 = r16["S_overall"]["fixed"]["eta_0.01"]["diag_et"]
    diag05 = r16["S_overall"]["fixed"]["eta_0.05"]["diag_et"]
    bw03 = cl_sl["bw_sensitivity"]["bw_0.03"]
    bw05 = cl_sl["bw_sensitivity"]["bw_0.05"]
    bw10 = cl_sl["bw_sensitivity"]["bw_0.10"]
    s3_lines = [
        r"\begin{table}[!tbp]",
        r"\centering\footnotesize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\caption{Overall 90\% coverage and temporal margin SD $\mathrm{SD}(q_c^U)$ across $1{,}133$ days on 16 States RKI (Proposition~\ref{M-prop:stability} and Remark~\ref{M-rem:damping}). Companion-matrix spectral-radius limits on Eq.~\eqref{M-eq:dist-lag-lin}: Delayed $\eta_{\mathrm{crit}}^{\mathrm{Delay}} = "
        + f"{bw05['eta_crit_delayed']:.3f}$ (bandwidth $0.05$; $[{bw10['eta_crit_delayed']:.3f}, {bw03['eta_crit_delayed']:.3f}]$ across $\\mathrm{{bw}} \\in [0.03, 0.10]$) vs.\\ ET-ACI $\\eta_{{\\mathrm{{crit}}}}^{{\\mathrm{{ET}}}} = {bw05['eta_crit_et']:.3f}$ ($[{bw05['eta_crit_et']:.3f}, {bw10['eta_crit_et']:.3f}]$, $3.6$--$4.1\\times$ higher). Realized Proposition~1 Part~2 bounds (no saturation assumption): ${diag05['prop1_realized_bound']:.3f}$ vs.\\ worst-case ${diag05['prop1_worst_bound']:.3f}$ at $\\eta=0.05$ ($q_{{\\min}}$ hit rate ${100*diag05['hit_min_rate']:.2f}\\%$, $0$ at $\\eta=0.01$)." + r"}",
        r"\label{tab:s3_stability}",
        r"\begin{tabular}{@{}rrrrr@{}}",
        r"\toprule",
        r"Step $\eta$ & \texttt{CL-7d} Del cov (SD) & \texttt{CL-7d} ET cov (SD) & $B_1$ Del cov (SD) & $B_1$ ET cov (SD) \\",
        r"\midrule",
    ]
    for i, eta in enumerate(st_s["etas"]):
        if eta not in STAB_ETAS:
            continue
        dc, ec = cl_sl["delayed"][i], cl_sl["et"][i]
        db, eb = b1_sl["delayed"][i], b1_sl["et"][i]
        s3_lines.append(
            f"{eta:.3f} & {100*dc['cov']:.1f}\\% ({dc['margin_sd']:.2f}) & {100*ec['cov']:.1f}\\% ({ec['margin_sd']:.2f}) & "
            f"{100*db['cov']:.1f}\\% ({db['margin_sd']:.2f}) & {100*eb['cov']:.1f}\\% ({eb['margin_sd']:.2f}) \\\\"
        )
        if abs(eta - 0.15) < 1e-6:
            s3_lines.append(r"\midrule")
    s3_lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    with open(os.path.join(TAB_DIR, "table_s3_stability_grid.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(s3_lines) + "\n")

    # Table S4: All 6 DE Age Strata (CL-7d & B1-CL-7d) at stable eta=0.05 + DtACI
    s4_lines = [
        r"\begin{table}[!tbp]",
        r"\centering\footnotesize",
        r"\setlength{\tabcolsep}{2.8pt}",
        r"\caption{Per-age-stratum German RKI continuous evaluation across all six age strata (\texttt{00-04} to \texttt{80+}) during uniform winter waves at stable $\eta=0.05$ and \texttt{DtACI}, showing median daily stratum counts, pooled aggregate, and unweighted 6-stratum mean.}",
        r"\label{tab:s4_ages}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}llrrrrrr@{}}",
        r"\toprule",
        r"Model & Age group & Med.\ daily & Static cov & Del $\eta{=}0.05$ ($w$) & ET $\eta{=}0.05$ ($w$) & Del-DtACI (pb) & ET-DtACI (pb) \\",
        r"\midrule",
    ]
    for mtype, mlbl in [("CL-7d", "CL-7d"), ("B1-CL-7d", r"$B_1$")]:
        cd_l, ce_l, wd_l, we_l = [], [], [], []
        for aname, ra in s1["per_age"][mtype].items():
            wblk = ra["S_winter"]
            f05, dt = wblk["fixed"]["eta_0.05"], wblk["dtaci"]
            cd_l.append(f05["cov_delayed"]); ce_l.append(f05["cov_et"])
            wd_l.append(f05["width_delayed"]); we_l.append(f05["width_et"])
            s4_lines.append(
                f"{mlbl} & \\texttt{{{aname}}} & {ra['median_daily_count']:.0f} & {100*wblk['static']['cov']:.1f}\\% & "
                f"{100*f05['cov_delayed']:.1f}\\% ({f05['width_delayed']:.3f}) & "
                f"{100*f05['cov_et']:.1f}\\% ({f05['width_et']:.3f}) & "
                f"{100*dt['cov_delayed']:.1f}\\% ({dt['score_delayed']:.3f}) & "
                f"{100*dt['cov_et']:.1f}\\% ({dt['score_et']:.3f}) \\\\"
            )
        pool = s1["runs"][f"DE_6_Age_Strata__{mtype}"]["S_winter"]
        pf05, pdt = pool["fixed"]["eta_0.05"], pool["dtaci"]
        s4_lines.append(
            f"{mlbl} & \\emph{{Unwtd.\\ mean}} & -- & -- & {100*np.mean(cd_l):.1f}\\% ({np.mean(wd_l):.3f}) & "
            f"{100*np.mean(ce_l):.1f}\\% ({np.mean(we_l):.3f}) & -- & -- \\\\"
        )
        s4_lines.append(
            f"{mlbl} & \\emph{{Pooled 6 strata}} & -- & {100*pool['static']['cov']:.1f}\\% & "
            f"{100*pf05['cov_delayed']:.1f}\\% ({pf05['width_delayed']:.3f}) & "
            f"{100*pf05['cov_et']:.1f}\\% ({pf05['width_et']:.3f}) & "
            f"{100*pdt['cov_delayed']:.1f}\\% ({pdt['score_delayed']:.3f}) & "
            f"{100*pdt['cov_et']:.1f}\\% ({pdt['score_et']:.3f}) \\\\"
        )
        if mtype == "CL-7d":
            s4_lines.append(r"\midrule")
    s4_lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    with open(os.path.join(TAB_DIR, "table_s4_age_strata.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(s4_lines) + "\n")

    # Table S5: External B5-NPE (including raw q90) & Retrospective Diagnostic Blocks
    b5 = s1["runs"]["National_DE__B5-NPE"]
    r16_ret = s1["runs"]["All_16_States__CL-7d"]["S_retro"]
    r16_b1_ret = s1["runs"]["All_16_States__B1-CL-7d"]["S_retro"]
    s5_lines = [
        r"\begin{table}[!tbp]",
        r"\centering\footnotesize",
        r"\setlength{\tabcolsep}{2.8pt}",
        r"\caption{External frozen neural posterior check (\texttt{B5-NPE}, \texttt{data/b5\_model\_config.json}, including raw uncalibrated flow $q_{90}$ quantiles) and retrospective descriptive stress-block diagnostic (ex-post top-10\% Static error blocks) at stable $\eta=0.05$ and \texttt{DtACI}.}",
        r"\label{tab:s5_retro}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}llrrrrr@{}}",
        r"\toprule",
        r"Analysis / Panel & Window & Static / Raw (pb) & Del $\eta{=}0.05$ ($w$) & ET $\eta{=}0.05$ ($w$) & Del-DtACI (pb) & ET-DtACI (pb) \\",
        r"\midrule",
        f"DE $B_5$-NPE raw $q_{{90}}$ & Overall & {100*b5['raw_b5_q90_overall']['cov']:.1f}\\% ({b5['raw_b5_q90_overall']['score']:.3f}) & -- & -- & -- & -- \\\\",
        f"DE $B_5$-NPE raw $q_{{90}}$ & Winter waves & {100*b5['raw_b5_q90_winter']['cov']:.1f}\\% ({b5['raw_b5_q90_winter']['score']:.3f}) & -- & -- & -- & -- \\\\",
    ]
    for lbl, wname, blk in [
        (r"DE $B_5$-NPE (conformal)", "Overall", b5["S_overall"]),
        (r"DE $B_5$-NPE (conformal)", "Winter waves", b5["S_winter"]),
        (r"DE $B_5$-NPE (retro.\ blocks)", "Retro.\ top-10\\%", b5["S_retro"]),
        (r"16 States CL-7d (retro.\ blocks)", "Retro.\ top-10\\%", r16_ret),
        (r"16 States $B_1$ (retro.\ blocks)", "Retro.\ top-10\\%", r16_b1_ret),
    ]:
        f05, dt = blk["fixed"]["eta_0.05"], blk["dtaci"]
        s5_lines.append(
            f"{lbl} & {wname} & {100*blk['static']['cov']:.1f}\\% ({blk['static']['score']:.3f}) & "
            f"{100*f05['cov_delayed']:.1f}\\% ({f05['width_delayed']:.3f}) & "
            f"{100*f05['cov_et']:.1f}\\% ({f05['width_et']:.3f}) & "
            f"{100*dt['cov_delayed']:.1f}\\% ({dt['score_delayed']:.3f}) & "
            f"{100*dt['cov_et']:.1f}\\% ({dt['score_et']:.3f}) \\\\"
        )
    s5_lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    with open(os.path.join(TAB_DIR, "table_s5_retrospective_and_b5.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(s5_lines) + "\n")


def main() -> None:
    t0 = time.perf_counter()
    os.makedirs(RES_DIR, exist_ok=True)
    rki = load_rki_continuous()
    raw = load_rki_raw()
    den = load_pr_dengue()

    print("Running Suite 1: Continuous RKI (Preprocessed D=21, all 7 runs)...", flush=True)
    s1 = run_suite1_rki_continuous(rki)

    print("Running Suite 2: External PR Dengue (EB-CL) + Raw RKI (+5% stress) + D=40 / 80+d...", flush=True)
    s2 = run_suite2_external_and_robustness(rki, raw, den)

    print("Running Suite 3: Shift vs Withholding Dichotomy (Iso + Cont + v2 + Backfill Detector)...", flush=True)
    s3 = run_suite3_dichotomy(rki)

    print("Running Suite 4: Stability Grid + Dist-Lag Slopes, Cov-Aware Lambda, & 10-ep Lemma 1...", flush=True)
    s4 = run_suite4_stability_and_lambda(rki)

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
        json.dump(clean({
            "suite1_rki": s1, "suite2_external": s2,
            "suite3_dichotomy": s3, "suite4_stab_lambda": s4,
            "seconds": time.perf_counter() - t0,
        }), f, indent=2)

    print("\n=== VERIFIED KEY SUMMARY (STABLE ETA=0.05 & DTACI) ===", flush=True)
    for k in ("National_DE__CL-7d", "All_16_States__CL-7d", "All_16_States__B1-CL-7d", "DE_6_Age_Strata__CL-7d"):
        r = s1["runs"][k]
        ov, wn = r["S_overall"]["fixed"]["eta_0.05"], r["S_winter"]["fixed"]["eta_0.05"]
        print(f"[{k}] Overall eta=0.05 Del={100*ov['cov_delayed']:.1f}%(w={ov['width_delayed']:.3f}) ET={100*ov['cov_et']:.1f}%(w={ov['width_et']:.3f}) | Winter Del={100*wn['cov_delayed']:.1f}%(w={wn['width_delayed']:.3f}) ET={100*wn['cov_et']:.1f}%(w={wn['width_et']:.3f})")
    den_ov, den_hi = s2["pr_dengue"]["overall"], s2["pr_dengue"]["high_season"]
    print(f"[PR Dengue EB-CL] OV Static={100*den_ov['static']['cov']:.1f}%({den_ov['static']['score']:.3f}) -> ET05={100*den_ov['fixed']['eta_0.05']['cov_et']:.1f}%({den_ov['fixed']['eta_0.05']['score_et']:.3f}) | ET-DtACI={100*den_ov['dtaci']['cov_et']:.1f}%({den_ov['dtaci']['score_et']:.3f}) | HI Static={100*den_hi['static']['cov']:.1f}%({den_hi['static']['score']:.3f}) -> ET-DtACI={100*den_hi['dtaci']['cov_et']:.1f}%({den_hi['dtaci']['score_et']:.3f})")
    hp = s2["raw_rki"]["heavy_purge_stress"]["eta_0.05"]
    print(f"[Heavy Stress eta=0.05] FTR={100*hp['false_trig_rate']:.1f}% cov_unrec={100*hp['cov_unrec']:.1f}% cov_rec={100*hp['cov_rec']:.1f}%")
    print(f"[Backfill Detector] freeze5={100*s3['backfill_detector']['freeze5']['days_1_4']:.1f}%, step3={100*s3['backfill_detector']['step3']['days_1_4']:.1f}%, null={100*s3['backfill_detector']['none']['days_1_4']:.1f}%")
    print(f"Completed in {time.perf_counter() - t0:.1f}s -> {res_path}")


if __name__ == "__main__":
    main()

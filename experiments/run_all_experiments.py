#!/usr/bin/env python3
"""
Run all experiments for the ET-ACI methodology paper (100% standalone, reads only `data/`):
  Suite 1: Continuous German RKI (1,334d, D=21, all 7 runs across DE, 16 States, 6 Age Strata;
           CL-7d, B1-CL-7d, B5-NPE; Overall + Calendar Winter Waves; Static+c, Empirical-Roll,
           Delayed/ET-ACI, DtACI, Nested-CV, Two-Sided 90%).
  Suite 2: External Replication & Data/Horizon Robustness:
           - Puerto Rico Dengue (NobBS::denguedat, 1990-2010, D=8w, 26w finalized truth)
           - Raw un-preprocessed RKI (signed increments, false-trigger reconciliation)
           - Long-horizon RKI (D=40) & D=21 scored against 80+d finalized totals
  Suite 3: Shift vs. Withholding Dichotomy:
           - Isolated RKI (160 episodes, 10-start-date clustered CIs, fixed eta=0.10 & DtACI)
           - Continuous-history non-frozen RKI (60d pre-shock warm-up + live rolling CL-7d)
           - Self-contained T2 v2 (800 paired outbreaks from src/v2_simulator.py)
           - Causal lag-0 drop detector for withholding classification
  Suite 4: Step-Size Stability Grid, Covariance-Aware Lambda_t Decomposition,
           and Shock-Conditional Lemma 1 Curves.

Outputs:
  - `results/etaci_formal_results.json`
  - 9 LaTeX tables in `paper/tables/`
  - 4 publication-grade figures in `paper/figures/` (`fig_01..04.{png,pdf}`)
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

from baselines import (  # noqa: E402
    run_empirical_rolling_baseline,
    run_static_inflation_curve,
    run_withholding_drop_detector,
)
from et_aci import (  # noqa: E402
    certification_identity,
    pinball_loss,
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
    """Retrospective high-error diagnostic blocks (Supplement only; NOT exogenous)."""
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
    st: np.ndarray,
    sh: np.ndarray,
    ot: np.ndarray | None,
    oh: np.ndarray | None,
    dates: np.ndarray,
    H: int,
    cal_start: int,
    eval_start: int,
    eval_end: int,
    include_twosided: bool = False,
    allow_negative_revisions: bool = False,
) -> tuple[dict, dict]:
    N_l, T = st.shape
    sl = slice(eval_start, eval_end)
    w_winter = define_rki_winter_waves(dates, N_l, eval_start, eval_end)
    w_retro = _retro_high_err_mask(st, sh, cal_start, eval_start, eval_end, H)
    masks = {"winter_waves": w_winter, "retro_high_err": w_retro}

    res = run_one_sided_conformal(
        pc, st, sh, H=H, cal_start=cal_start, cal_end=eval_start - H,
        eval_start=eval_start, eval_end=eval_end, etas=ETA_GRID,
        window_masks=masks, return_trajectories=True,
        allow_negative_revisions=allow_negative_revisions,
    )
    dt_res = run_dtaci_conformal(
        pc, st, sh, H=H, cal_start=cal_start, cal_end=eval_start - H,
        eval_start=eval_start, eval_end=eval_end, window_masks=masks,
        return_trajectories=True, allow_negative_revisions=allow_negative_revisions,
    )
    nc_res = run_nested_cv_conformal(
        pc, st, sh, H=H, cal_start=cal_start, cal_end=eval_start - H,
        eval_start=eval_start, eval_end=eval_end, window_masks=masks,
        allow_negative_revisions=allow_negative_revisions,
    )
    emp_res = run_empirical_rolling_baseline(
        st, sh, H=H, cal_start=cal_start, cal_end=eval_start - H,
        eval_start=eval_start, eval_end=eval_end, roll_win=60, window_masks=masks,
    )
    stat_inf = run_static_inflation_curve(
        st, sh, res["q0_U"], eval_start, eval_end, window_masks=masks,
    )

    def pack_fixed(win_key: str | None) -> dict:
        out_f = {}
        mk_act = None if win_key is None else masks[win_key][:, sl]
        for eta in (0.05, 0.10, 0.15):
            da, ea = res["Delayed-ACI"][eta], res["ET-ACI"][eta]
            sd = da["overall"] if win_key is None else da["windows"][win_key]
            se = ea["overall"] if win_key is None else ea["windows"][win_key]
            comp = summarize_unclamped_comparison(sd["cov_mean"], se["cov_mean"], sd["width_mean"], se["width_mean"])
            comp["score_delayed"] = float(sd["score_mean"])
            comp["score_et"] = float(se["score_mean"])
            bb = block_bootstrap_pair(
                ea["cov_full"][:, sl], da["cov_full"][:, sl],
                ea["qU_traj"][:, sl], da["qU_traj"][:, sl],
                ea["pb_full"][:, sl], da["pb_full"][:, sl],
                block_len=28, active_mask=mk_act,
            )
            comp["bb"] = bb
            out_f[f"eta_{eta:.2f}"] = comp

        dd, ed = dt_res["Delayed-DtACI"], dt_res["ET-DtACI"]
        sdd = dd["overall"] if win_key is None else dd["windows"][win_key]
        sed = ed["overall"] if win_key is None else ed["windows"][win_key]
        dt_comp = summarize_unclamped_comparison(sdd["cov_mean"], sed["cov_mean"], sdd["width_mean"], sed["width_mean"])
        dt_comp["score_delayed"] = float(sdd["score_mean"])
        dt_comp["score_et"] = float(sed["score_mean"])
        dt_comp["bb"] = block_bootstrap_pair(
            ed["cov_full"][:, sl], dd["cov_full"][:, sl],
            ed["qU_traj"][:, sl], dd["qU_traj"][:, sl],
            ed["pb_full"][:, sl], dd["pb_full"][:, sl],
            block_len=28, active_mask=mk_act,
        )

        st_blk = res["Static"]["overall"] if win_key is None else res["Static"]["windows"][win_key]
        er_blk = emp_res["overall"] if win_key is None else emp_res["windows"][win_key]
        ncd_blk = nc_res["Delayed-NestedCV"]["overall"] if win_key is None else nc_res["Delayed-NestedCV"]["windows"][win_key]
        nce_blk = nc_res["ET-NestedCV"]["overall"] if win_key is None else nc_res["ET-NestedCV"]["windows"][win_key]
        return {
            "static": {"cov": float(st_blk["cov_mean"]), "width": float(st_blk["width_mean"]), "score": float(st_blk["score_mean"])},
            "emp_roll": {"cov": float(er_blk["cov_mean"]), "width": float(er_blk["width_mean"]), "score": float(er_blk["score_mean"])},
            "fixed": out_f,
            "dtaci": dt_comp,
            "nested_cv": {
                "delayed": {"cov": float(ncd_blk["cov_mean"]), "width": float(ncd_blk["width_mean"]), "score": float(ncd_blk["score_mean"]), "eta_mean": nc_res["Delayed-NestedCV"]["selected_eta_mean"]},
                "et": {"cov": float(nce_blk["cov_mean"]), "width": float(nce_blk["width_mean"]), "score": float(nce_blk["score_mean"]), "eta_mean": nc_res["ET-NestedCV"]["selected_eta_mean"]},
            },
            "pareto": pareto_hull_and_halfwidth(
                _curve_points(res["Delayed-ACI"], ETA_GRID, win_key),
                _curve_points(res["ET-ACI"], ETA_GRID, win_key),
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
    }

    if ot is not None and oh is not None:
        lam_curves = {"Delayed-ACI": {}, "ET-ACI": {}}
        for eta in ETA_GRID:
            ef = float(eta)
            lam_curves["Delayed-ACI"][ef] = evaluate_lambda_propagation(
                res["Delayed-ACI"][ef]["U_traj"], st, sh, ot, oh, eval_start, eval_end, masks, return_trajectories=(ef in (0.05, 0.10, 0.20)),
            )
            lam_curves["ET-ACI"][ef] = evaluate_lambda_propagation(
                res["ET-ACI"][ef]["U_traj"], st, sh, ot, oh, eval_start, eval_end, masks, return_trajectories=(ef in (0.05, 0.10, 0.20)),
            )
        lam_st = evaluate_lambda_propagation(res["Static"]["U_traj"], st, sh, ot, oh, eval_start, eval_end, masks)
        lam_dt_d = evaluate_lambda_propagation(dt_res["Delayed-DtACI"]["U_traj"], st, sh, ot, oh, eval_start, eval_end, masks, return_trajectories=True)
        lam_dt_e = evaluate_lambda_propagation(dt_res["ET-DtACI"]["U_traj"], st, sh, ot, oh, eval_start, eval_end, masks, return_trajectories=True)

        def pack_lam(win_key: str | None) -> dict:
            out_l = {}
            mk_act = None if win_key is None else masks[win_key][:, sl]
            for eta in (0.05, 0.10):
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
            st_b = lam_st["overall"] if win_key is None else lam_st["windows"][win_key]
            return {
                "static": {"cov": float(st_b["cov_mean"]), "width": float(st_b["width_mean"]), "score": float(st_b["score_mean"])},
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
        pcurve["L_dtaci_delayed_winter"] = lam_dt_d["windows"]["winter_waves"]
        pcurve["L_dtaci_et_winter"] = lam_dt_e["windows"]["winter_waves"]

    if include_twosided:
        ts = run_two_sided_conformal(pc, st, sh, H=H, cal_start=cal_start, cal_end=eval_start - H, eval_start=eval_start, eval_end=eval_end, etas=ETA_GRID, window_masks=masks)
        entry["twosided_winter"] = {
            "static": ts["Static"]["windows"]["winter_waves"],
            "delayed_curve": _curve_points(ts["Delayed-ACI"], ETA_GRID, "winter_waves"),
            "et_curve": _curve_points(ts["ET-ACI"], ETA_GRID, "winter_waves"),
            "overall_delayed_curve": _curve_points(ts["Delayed-ACI"], ETA_GRID, None),
            "overall_et_curve": _curve_points(ts["ET-ACI"], ETA_GRID, None),
        }

    return entry, pcurve


def run_suite1_rki_continuous(rki: dict) -> dict:
    dow = rki["dow"]
    dates = rki["dates"]
    T = len(dow)
    cal_start, eval_start, eval_end = 40, 180, T - DELAY_MAX

    out = {"eval_days": eval_end - eval_start, "runs": {}, "plot_curves": {}, "per_age": {}}
    panel_specs = [
        ("National_DE", rki["de_00plus"][None, :, :]),
        ("All_16_States", rki["states_00plus"]),
        ("DE_6_Age_Strata", rki["de_ages"]),
    ]
    for lgroup, sub_m in panel_specs:
        n_l = sub_m.shape[0]
        for mtype in ("CL-7d", "B1-CL-7d"):
            built = build_7d_nowcasts(sub_m, np.zeros((n_l, T)), dow, mtype, min_c=cal_start, delay_max=DELAY_MAX)
            inc_2s = (lgroup == "All_16_States" and mtype == "CL-7d")
            entry, pcurve = _eval_panel_run(
                built["partial_cum"], built["S_true"], built["S_hat"],
                built["Omega_true"], built["Omega_hat"], dates, DELAY_MAX,
                cal_start, eval_start, eval_end, include_twosided=inc_2s,
            )
            key = f"{lgroup}__{mtype}"
            out["runs"][key] = entry
            out["plot_curves"][key] = pcurve

            if lgroup == "DE_6_Age_Strata":
                out["per_age"][mtype] = {}
                for idx_a, aname in enumerate(rki["age_names"]):
                    e_a, _ = _eval_panel_run(
                        built["partial_cum"][idx_a : idx_a + 1], built["S_true"][idx_a : idx_a + 1],
                        built["S_hat"][idx_a : idx_a + 1], built["Omega_true"][idx_a : idx_a + 1],
                        built["Omega_hat"][idx_a : idx_a + 1], dates, DELAY_MAX,
                        cal_start, eval_start, eval_end,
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
        built_de["partial_cum"], built_de["S_true"], sh_b5,
        built_de["Omega_true"], built_de["Omega_hat"], dates, DELAY_MAX,
        cal_start=83, eval_start=eval_start, eval_end=eval_end,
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
    return out


# ---------------------------------------------------------------------------
# Suite 2: External Puerto Rico Dengue + Raw RKI + Long-Horizon D=40 / 80+d
# ---------------------------------------------------------------------------
def run_suite2_external_and_robustness(rki: dict, raw: dict, den: dict) -> dict:
    # A. Puerto Rico Dengue (1990-2010, D=8w, 26w exact finalized totals)
    bd = build_weekly_dengue_nowcasts(den["weekly_inc"], den["y_ov"], delay_max=8, min_c=64)
    pc_d, yf_d, nh_d = bd["partial_cum"], bd["y_final"], bd["N_hat"]
    Tw = yf_d.shape[1]
    ev_st_d, ev_ed_d = 104, Tw - 8
    sl_d = slice(ev_st_d, ev_ed_d)
    hi_mask = define_dengue_high_season(den["dates"], ev_st_d, ev_ed_d)

    r_den = run_one_sided_conformal(pc_d, yf_d, nh_d, H=8, cal_start=64, cal_end=ev_st_d - 8, eval_start=ev_st_d, eval_end=ev_ed_d, etas=ETA_GRID, window_masks={"high_season": hi_mask}, return_trajectories=True)
    dt_den = run_dtaci_conformal(pc_d, yf_d, nh_d, H=8, cal_start=64, cal_end=ev_st_d - 8, eval_start=ev_st_d, eval_end=ev_ed_d, window_masks={"high_season": hi_mask}, return_trajectories=True)
    er_den = run_empirical_rolling_baseline(yf_d, nh_d, H=8, cal_start=64, cal_end=ev_st_d - 8, eval_start=ev_st_d, eval_end=ev_ed_d, roll_win=52, window_masks={"high_season": hi_mask})
    si_den = run_static_inflation_curve(yf_d, nh_d, r_den["q0_U"], ev_st_d, ev_ed_d, window_masks={"high_season": hi_mask})
    nc_den = run_nested_cv_conformal(pc_d, yf_d, nh_d, H=8, cal_start=64, cal_end=ev_st_d - 8, eval_start=ev_st_d, eval_end=ev_ed_d, window_masks={"high_season": hi_mask})

    def pack_den(wk: str | None) -> dict:
        mk_act = None if wk is None else hi_mask[:, sl_d]
        out_f = {}
        for eta in (0.05, 0.10, 0.15):
            da, ea = r_den["Delayed-ACI"][eta], r_den["ET-ACI"][eta]
            sd = da["overall"] if wk is None else da["windows"][wk]
            se = ea["overall"] if wk is None else ea["windows"][wk]
            c = summarize_unclamped_comparison(sd["cov_mean"], se["cov_mean"], sd["width_mean"], se["width_mean"])
            c["score_delayed"] = float(sd["score_mean"])
            c["score_et"] = float(se["score_mean"])
            c["bb"] = block_bootstrap_pair(ea["cov_full"][:, sl_d], da["cov_full"][:, sl_d], ea["qU_traj"][:, sl_d], da["qU_traj"][:, sl_d], ea["pb_full"][:, sl_d], da["pb_full"][:, sl_d], block_len=8, active_mask=mk_act)
            out_f[f"eta_{eta:.2f}"] = c
        dd, ed = dt_den["Delayed-DtACI"], dt_den["ET-DtACI"]
        sdd = dd["overall"] if wk is None else dd["windows"][wk]
        sed = ed["overall"] if wk is None else ed["windows"][wk]
        dtc = summarize_unclamped_comparison(sdd["cov_mean"], sed["cov_mean"], sdd["width_mean"], sed["width_mean"])
        dtc["score_delayed"] = float(sdd["score_mean"])
        dtc["score_et"] = float(sed["score_mean"])
        dtc["bb"] = block_bootstrap_pair(ed["cov_full"][:, sl_d], dd["cov_full"][:, sl_d], ed["qU_traj"][:, sl_d], dd["qU_traj"][:, sl_d], ed["pb_full"][:, sl_d], dd["pb_full"][:, sl_d], block_len=8, active_mask=mk_act)
        stb = r_den["Static"]["overall"] if wk is None else r_den["Static"]["windows"][wk]
        erb = er_den["overall"] if wk is None else er_den["windows"][wk]
        return {
            "static": {"cov": float(stb["cov_mean"]), "width": float(stb["width_mean"]), "score": float(stb["score_mean"])},
            "emp_roll": {"cov": float(erb["cov_mean"]), "width": float(erb["width_mean"]), "score": float(erb["score_mean"])},
            "fixed": out_f,
            "dtaci": dtc,
            "nested_cv_et": nc_den["ET-NestedCV"]["overall"] if wk is None else nc_den["ET-NestedCV"]["windows"][wk],
        }

    dengue_out = {
        "n_eval_weeks": int(ev_ed_d - ev_st_d),
        "n_high_season_weeks": int(hi_mask.sum()),
        "overall": pack_den(None),
        "high_season": pack_den("high_season"),
        "plot_hi": {
            "static": r_den["Static"]["windows"]["high_season"],
            "emp_roll": er_den["windows"]["high_season"],
            "static_inf": [p["windows"]["high_season"] for p in si_den],
            "delayed_curve": _curve_points(r_den["Delayed-ACI"], ETA_GRID, "high_season"),
            "et_curve": _curve_points(r_den["ET-ACI"], ETA_GRID, "high_season"),
            "dtaci_delayed": dt_den["Delayed-DtACI"]["windows"]["high_season"],
            "dtaci_et": dt_den["ET-DtACI"]["windows"]["high_season"],
        },
        "plot_ov": {
            "delayed_curve": _curve_points(r_den["Delayed-ACI"], ETA_GRID, None),
            "et_curve": _curve_points(r_den["ET-ACI"], ETA_GRID, None),
        },
    }

    # B. Raw Un-Preprocessed RKI (D=21, 16 States CL-7d, exact signed increments)
    T = raw["de_00plus"].shape[0]
    cal_start, eval_start, eval_end = 40, 180, T - DELAY_MAX
    w_win21 = define_rki_winter_waves(raw["dates"], 16, eval_start, eval_end)
    b_raw = build_7d_nowcasts(raw["states_00plus"], np.zeros((16, T)), raw["dow"], "CL-7d", min_c=cal_start, delay_max=DELAY_MAX)
    res_raw_rec = run_one_sided_conformal(b_raw["partial_cum"], b_raw["S_true"], b_raw["S_hat"], H=21, cal_start=cal_start, cal_end=eval_start - 21, eval_start=eval_start, eval_end=eval_end, etas=ETA_GRID, window_masks={"winter_waves": w_win21}, allow_negative_revisions=True, reconcile_false_triggers=True)
    res_raw_unrec = run_one_sided_conformal(b_raw["partial_cum"], b_raw["S_true"], b_raw["S_hat"], H=21, cal_start=cal_start, cal_end=eval_start - 21, eval_start=eval_start, eval_end=eval_end, etas=(0.05, 0.10), window_masks={"winter_waves": w_win21}, allow_negative_revisions=True, reconcile_false_triggers=False)
    dt_raw = run_dtaci_conformal(b_raw["partial_cum"], b_raw["S_true"], b_raw["S_hat"], H=21, cal_start=cal_start, cal_end=eval_start - 21, eval_start=eval_start, eval_end=eval_end, window_masks={"winter_waves": w_win21}, allow_negative_revisions=True, reconcile_false_triggers=True)
    er_raw = run_empirical_rolling_baseline(b_raw["S_true"], b_raw["S_hat"], H=21, cal_start=cal_start, cal_end=eval_start - 21, eval_start=eval_start, eval_end=eval_end, roll_win=60, window_masks={"winter_waves": w_win21})

    raw_out = {
        "frac_neg_cells": float((raw["states_00plus"] < 0).mean()),
        "static_overall": res_raw_rec["Static"]["overall"],
        "static_winter": res_raw_rec["Static"]["windows"]["winter_waves"],
        "emp_roll_winter": er_raw["windows"]["winter_waves"],
        "dtaci_overall": {"delayed": dt_raw["Delayed-DtACI"]["overall"], "et": dt_raw["ET-DtACI"]["overall"]},
        "dtaci_winter": {"delayed": dt_raw["Delayed-DtACI"]["windows"]["winter_waves"], "et": dt_raw["ET-DtACI"]["windows"]["winter_waves"]},
        "fixed": {},
        "plot_winter": {
            "delayed_curve": _curve_points(res_raw_rec["Delayed-ACI"], ETA_GRID, "winter_waves"),
            "et_curve": _curve_points(res_raw_rec["ET-ACI"], ETA_GRID, "winter_waves"),
        },
    }
    for eta in (0.05, 0.10):
        raw_out["fixed"][f"eta_{eta:.2f}"] = {
            "diag": res_raw_rec["ET-ACI"][eta]["diag"],
            "overall_delayed": res_raw_rec["Delayed-ACI"][eta]["overall"],
            "overall_et_rec": res_raw_rec["ET-ACI"][eta]["overall"],
            "overall_et_unrec": res_raw_unrec["ET-ACI"][eta]["overall"],
            "winter_delayed": res_raw_rec["Delayed-ACI"][eta]["windows"]["winter_waves"],
            "winter_et_rec": res_raw_rec["ET-ACI"][eta]["windows"]["winter_waves"],
            "winter_et_unrec": res_raw_unrec["ET-ACI"][eta]["windows"]["winter_waves"],
        }

    # C. Long-Horizon D=40 (Preprocessed 16 States) + D=21 Bounds Scored Against 80+d Finalized Totals
    T40 = rki["states_d40"].shape[1]
    ev_end_40 = T40 - 40
    w_win40 = define_rki_winter_waves(rki["dates_d40"], 16, eval_start, ev_end_40)
    b40 = build_7d_nowcasts(rki["states_d40"], np.zeros((16, T40)), rki["dow_d40"], "CL-7d", min_c=55, delay_max=40)
    r40 = run_one_sided_conformal(b40["partial_cum"], b40["S_true"], b40["S_hat"], H=40, cal_start=55, cal_end=eval_start - 40, eval_start=eval_start, eval_end=ev_end_40, etas=ETA_GRID, window_masks={"winter_waves": w_win40})
    dt40 = run_dtaci_conformal(b40["partial_cum"], b40["S_true"], b40["S_hat"], H=40, cal_start=55, cal_end=eval_start - 40, eval_start=eval_start, eval_end=ev_end_40, window_masks={"winter_waves": w_win40})
    er40 = run_empirical_rolling_baseline(b40["S_true"], b40["S_hat"], H=40, cal_start=55, cal_end=eval_start - 40, eval_start=eval_start, eval_end=ev_end_40, roll_win=60, window_masks={"winter_waves": w_win40})

    # D=21 bounds scored against true 7d sum of 80+d finalized counts
    b21 = build_7d_nowcasts(rki["states_00plus"], np.zeros((16, T)), rki["dow"], "CL-7d", min_c=40, delay_max=21)
    r21 = run_one_sided_conformal(b21["partial_cum"], b21["S_true"], b21["S_hat"], H=21, cal_start=40, cal_end=eval_start - 21, eval_start=eval_start, eval_end=eval_end, etas=(0.05, 0.10), window_masks={"winter_waves": w_win21}, return_trajectories=True)
    S_true_80p = np.zeros((16, T), dtype=np.float64)
    for c in range(6, T):
        S_true_80p[:, c] = rki["states_final_80plus"][:, c - 6 : c + 1].sum(axis=1)
    sl21 = slice(eval_start, eval_end)
    vs_80p = {}
    for eta in (0.05, 0.10):
        u_d = r21["Delayed-ACI"][eta]["U_traj"]
        u_e = r21["ET-ACI"][eta]["U_traj"]
        vs_80p[f"eta_{eta:.2f}"] = {
            "cov_overall_delayed_vs_80p": float((S_true_80p[:, sl21] <= u_d[:, sl21]).mean()),
            "cov_overall_et_vs_80p": float((S_true_80p[:, sl21] <= u_e[:, sl21]).mean()),
            "cov_winter_delayed_vs_80p": float((S_true_80p[w_win21] <= u_d[w_win21]).mean()),
            "cov_winter_et_vs_80p": float((S_true_80p[w_win21] <= u_e[w_win21]).mean()),
            "cov_overall_et_vs_21d": float(r21["ET-ACI"][eta]["overall"]["cov_mean"]),
        }

    d40_out = {
        "n_eval_days": int(ev_end_40 - eval_start),
        "static_overall": r40["Static"]["overall"],
        "static_winter": r40["Static"]["windows"]["winter_waves"],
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
            "delayed_curve": _curve_points(r40["Delayed-ACI"], ETA_GRID, "winter_waves"),
            "et_curve": _curve_points(r40["ET-ACI"], ETA_GRID, "winter_waves"),
        },
        "d21_vs_80plus": vs_80p,
    }

    return {"pr_dengue": dengue_out, "raw_rki": raw_out, "d40_and_80plus": d40_out}


# ---------------------------------------------------------------------------
# Suite 3: Shift vs Withholding Dichotomy (Isolated + Non-Frozen Continuous + v2 + Detector)
# ---------------------------------------------------------------------------
def run_suite3_dichotomy(rki: dict) -> dict:
    mats_all = rki["states_00plus"]
    dow_all = rki["dow"]
    ep_starts = list(range(150, 1150, 110))  # 10 calendar starts
    L_PRE = 150
    t_shock = L_PRE + 42
    cal_start, cal_end = L_PRE - 40, t_shock - DELAY_MAX
    eval_start, eval_end = t_shock, L_PRE + 84
    cont_run_start = t_shock - 60  # continuous 60d live online warm-up

    rki_shocks = [
        ("none", "Stationary/Null"),
        ("step3", "Shift: +3d Step"),
        ("step5", "Shift: +5d Step"),
        ("drift4", "Shift: +4d Smooth Drift"),
        ("step3_freeze5", "Mixed: +3d Step + 5d Freeze"),
        ("freeze5", r"Withholding: 5d Freeze (85\%)"),
        ("freeze7", r"Withholding: 7d Freeze (85\%)"),
    ]

    rki_iso, rki_cont = {}, {}
    det_freeze5, det_freeze7, det_step3, det_none = [], [], [], []

    for skind, label in rki_shocks:
        # 1. Isolated Frozen Nowcaster Protocol (exact Theorem 1 setting) + 2. Continuous Non-Frozen Protocol
        for prot_name, do_cont, target_dict in [
            ("isolated", False, rki_iso),
            ("continuous", True, rki_cont),
        ]:
            pc_l, st_l, sh_l, yin_l = [], [], [], []
            for ep_s in ep_starts:
                sub_m = mats_all[:, ep_s - L_PRE : ep_s + 84 + DELAY_MAX, :]
                sub_dow = dow_all[ep_s - L_PRE : ep_s + 84 + DELAY_MAX]
                Y_inc, y_ov = inject_shock(sub_m, t_shock, skind)
                fr_at = (t_shock if (not do_cont and skind != "none") else None)
                b = build_7d_nowcasts(Y_inc, y_ov, sub_dow, "CL-7d", freeze_at=fr_at, min_c=cal_start)
                pc_l.append(b["partial_cum"])
                st_l.append(b["S_true"])
                sh_l.append(b["S_hat"])
                if not do_cont:
                    yin_l.append(Y_inc)

            pc, st, sh = np.concatenate(pc_l, axis=0), np.concatenate(st_l, axis=0), np.concatenate(sh_l, axis=0)
            N_tot, T_tot, _ = pc.shape
            m14 = np.zeros((N_tot, T_tot), dtype=bool)
            m14[:, t_shock : t_shock + 14] = True
            rs = cont_run_start if do_cont else eval_start

            res = run_one_sided_conformal(
                pc, st, sh, H=DELAY_MAX, cal_start=cal_start, cal_end=cal_end,
                eval_start=eval_start, eval_end=eval_end, etas=ETA_GRID, window_masks={"win_14d": m14},
                return_trajectories=True, run_start=rs,
            )
            dt_r = run_dtaci_conformal(
                pc, st, sh, H=DELAY_MAX, cal_start=cal_start, cal_end=cal_end,
                eval_start=eval_start, eval_end=eval_end, window_masks={"win_14d": m14},
                return_trajectories=True, run_start=rs,
            )

            # Fixed eta=0.10 evaluation + 10-start-date calendar-clustered 95% CI
            d10 = res["Delayed-ACI"][0.10]
            e10 = res["ET-ACI"][0.10]
            pb_diff_ep = (e10["pb_full"][:, t_shock : t_shock + 14] - d10["pb_full"][:, t_shock : t_shock + 14]).mean(axis=1)
            cl_diff = np.array([pb_diff_ep[j * 16 : (j + 1) * 16].mean() for j in range(10)])
            cl_d10_ci = clustered_mean_ci(cl_diff)

            pb_diff_dt = (dt_r["ET-DtACI"]["pb_full"][:, t_shock : t_shock + 14] - dt_r["Delayed-DtACI"]["pb_full"][:, t_shock : t_shock + 14]).mean(axis=1)
            cl_dt = np.array([pb_diff_dt[j * 16 : (j + 1) * 16].mean() for j in range(10)])
            cl_dt_ci = clustered_mean_ci(cl_dt)

            err_m = res["Static"]["errU"] & m14
            tau_e, s_e = res["Static"]["tauU"][err_m], res["Static"]["overshoot_s"][err_m]
            target_dict[skind] = {
                "label": label,
                "static_14d": {"cov": float(res["Static"]["windows"]["win_14d"]["cov_mean"]), "score": float(res["Static"]["windows"]["win_14d"]["score_mean"])},
                "diag_14d": {"n_errU": int(err_m.sum()), "tauU_med": float(np.median(tau_e)) if tau_e.size else None, "s_med": float(np.median(s_e)) if s_e.size else None},
                "eta10_del": d10["windows"]["win_14d"],
                "eta10_et": e10["windows"]["win_14d"],
                "eta10_red": float(1.0 - e10["windows"]["win_14d"]["score_mean"] / max(d10["windows"]["win_14d"]["score_mean"], 1e-9)),
                "eta10_pb_diff_clustered_ci": list(cl_d10_ci),
                "dtaci_del": dt_r["Delayed-DtACI"]["windows"]["win_14d"],
                "dtaci_et": dt_r["ET-DtACI"]["windows"]["win_14d"],
                "dtaci_red": float(1.0 - dt_r["ET-DtACI"]["windows"]["win_14d"]["score_mean"] / max(dt_r["Delayed-DtACI"]["windows"]["win_14d"]["score_mean"], 1e-9)),
                "dtaci_pb_diff_clustered_ci": list(cl_dt_ci),
                "curve_14d_delay": _curve_points(res["Delayed-ACI"], ETA_GRID, "win_14d"),
                "curve_14d_et": _curve_points(res["ET-ACI"], ETA_GRID, "win_14d"),
            }

            if not do_cont and skind in ("freeze5", "freeze7", "step3", "none"):
                Y_cat = np.concatenate(yin_l, axis=0)
                fl = run_withholding_drop_detector(Y_cat, eval_start=t_shock, eval_end=t_shock + 14)
                rate_any_1_4 = float(np.any(fl[:, t_shock + 1 : t_shock + 5], axis=1).mean())
                rate_day2 = float(fl[:, t_shock + 2].mean())
                if skind == "freeze5":
                    det_freeze5 = [rate_day2, rate_any_1_4]
                elif skind == "freeze7":
                    det_freeze7 = [rate_day2, rate_any_1_4]
                elif skind == "step3":
                    det_step3 = [rate_day2, rate_any_1_4]
                elif skind == "none":
                    det_none = [rate_day2, rate_any_1_4]

    # 3. Standalone v2 Dichotomy Suite
    v2 = np.load(os.path.join(DATA_DIR, "v2_dichotomy_suite.npz"), allow_pickle=False)
    reg_v2 = v2["regime_names"].astype(str)
    T_v2 = v2["T_obs"].astype(np.float64)
    yf_v2 = v2["y_final"].astype(np.float64)
    h1_vec = v2["h1_freeze_days"].astype(np.int64)
    m_base = reg_v2 == "P0_Base"
    cum_base = np.cumsum(T_v2[m_base], axis=2)
    F0_v2 = float(cum_base[:, :63, 0].sum() / np.maximum(cum_base[:, :63, -1].sum(), 1.0))
    nh_b = np.maximum((cum_base[:, :42, 0] + 0.5) / max(F0_v2, 0.04) - 0.5, cum_base[:, :42, 0])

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

        res = run_one_sided_conformal(pc_comb, yf_comb, nh_comb, H=DELAY_MAX, cal_start=0, cal_end=35, eval_start=35 + ev_st, eval_end=35 + 84 - DELAY_MAX, etas=ETA_GRID, window_masks={"win_14d": m14_comb})
        dt_r = run_dtaci_conformal(pc_comb, yf_comb, nh_comb, H=DELAY_MAX, cal_start=0, cal_end=35, eval_start=35 + ev_st, eval_end=35 + 84 - DELAY_MAX, window_masks={"win_14d": m14_comb})

        d10 = res["Delayed-ACI"][0.10]["windows"]["win_14d"]
        e10 = res["ET-ACI"][0.10]["windows"]["win_14d"]
        dt_d = dt_r["Delayed-DtACI"]["windows"]["win_14d"]
        dt_e = dt_r["ET-DtACI"]["windows"]["win_14d"]
        err_m = res["Static"]["errU"] & m14_comb
        tau_e, s_e = res["Static"]["tauU"][err_m], res["Static"]["overshoot_s"][err_m]
        v2_out[rname] = {
            "label": label,
            "static_14d": {"cov": float(res["Static"]["windows"]["win_14d"]["cov_mean"]), "score": float(res["Static"]["windows"]["win_14d"]["score_mean"])},
            "diag_14d": {"tauU_med": float(np.median(tau_e)) if tau_e.size else None, "s_med": float(np.median(s_e)) if s_e.size else None},
            "eta10_del": d10,
            "eta10_et": e10,
            "eta10_red": float(1.0 - e10["score_mean"] / max(d10["score_mean"], 1e-9)),
            "dtaci_del": dt_d,
            "dtaci_et": dt_e,
            "dtaci_red": float(1.0 - dt_e["score_mean"] / max(dt_d["score_mean"], 1e-9)),
            "curve_14d_delay": _curve_points(res["Delayed-ACI"], ETA_GRID, "win_14d"),
            "curve_14d_et": _curve_points(res["ET-ACI"], ETA_GRID, "win_14d"),
        }

    return {
        "rki_isolated": rki_iso,
        "rki_continuous_nonfrozen": rki_cont,
        "t2_v2": v2_out,
        "drop_detector": {
            "freeze5_day2_and_d1_4": det_freeze5,
            "freeze7_day2_and_d1_4": det_freeze7,
            "step3_fpr_day2_and_d1_4": det_step3,
            "null_fpr_day2_and_d1_4": det_none,
        },
    }


# ---------------------------------------------------------------------------
# Suite 4: Step-Size Stability, Covariance-Aware Lambda Decomp, Shock-Conditional Lemma 1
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
            b["partial_cum"], b["S_true"], b["S_hat"], H=DELAY_MAX,
            cal_start=cal_start, cal_end=eval_start - DELAY_MAX,
            eval_start=eval_start, eval_end=eval_end, etas=DENSE_ETAS,
        )
        r_all = (np.log1p(b["S_true"][:, eval_start:eval_end]) - np.log1p(np.maximum(b["S_hat"][:, eval_start:eval_end], 0.0))).ravel()
        q90 = float(np.quantile(r_all, 0.90))
        bw = 0.05
        m_slope = float(np.mean(np.abs(r_all - q90) <= bw) / (2.0 * bw))
        eta_crit = schur_raw / max(m_slope, 1e-6)
        stab["series"][mtype] = {
            "empirical_density_m": m_slope,
            "eta_crit_linear": eta_crit,
            "delayed": _curve_points(res["Delayed-ACI"], DENSE_ETAS, None),
            "et": _curve_points(res["ET-ACI"], DENSE_ETAS, None),
        }

    # Exact Covariance-Aware Lambda Decomposition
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

    # Shock-Conditional Lemma 1 Completeness Profiles (Stationary, +3d Shift, +5d Shift)
    s_grid = [1.02, 1.05, 1.10, 1.20, 1.35, 1.50, 1.80, 2.20, 3.00, 5.00]
    b_stat = build_7d_nowcasts(mats, np.zeros((16, T)), dow, "CL-7d", min_c=cal_start, delay_max=DELAY_MAX)
    s_keep = b_stat["S_true"][:, eval_start:eval_end] >= 30.0
    F_stat = np.median(b_stat["partial_cum"][:, eval_start:eval_end, :][s_keep] / b_stat["S_true"][:, eval_start:eval_end][s_keep][:, None], axis=0)

    def post_shock_F(skind: str) -> np.ndarray:
        sub_m = mats[:, 500 - 40 : 500 + 84 + DELAY_MAX, :]
        sub_d = dow[500 - 40 : 500 + 84 + DELAY_MAX]
        Y_in, y_ov = inject_shock(sub_m, 40, skind)
        b_sh = build_7d_nowcasts(Y_in, y_ov, sub_d, "CL-7d", min_c=20, delay_max=DELAY_MAX)
        pc_p = b_sh["partial_cum"][:, 40:54, :]
        st_p = b_sh["S_true"][:, 40:54]
        kp = st_p >= 30.0
        return np.median(pc_p[kp] / st_p[kp][:, None], axis=0)

    F_step3 = post_shock_F("step3")
    F_step5 = post_shock_F("step5")
    tau_cond = {
        "s_grid": s_grid,
        "F_stat_7d": F_stat.tolist(),
        "F_step3_7d": F_step3.tolist(),
        "F_step5_7d": F_step5.tolist(),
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

    # Fig 1: Coverage-vs-Width Pareto Frontiers (with Static+c & Empirical-Roll)
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.4), dpi=200)

    # Panel A: 16 States CL-7d Winter Waves (S_t)
    # Panel B: 16 States CL-7d Winter Waves (Lambda_t)
    # Panel C: Puerto Rico Dengue High Season (N_t, D=8w)
    # Panel D: Long-Horizon D=40 RKI Winter Waves (S_t)
    r16 = s1["plot_curves"]["All_16_States__CL-7d"]
    den_hi = s2["pr_dengue"]["plot_hi"]
    d40_w = s2["d40_and_80plus"]["plot_winter"]
    panel_cfg = [
        (axes[0, 0], "A. 16-State RKI Winter Waves ($S_t$, $D=21$d)",
         r16["S_delayed_winter"], r16["S_et_winter"], r16["S_static_inf_winter"], r16["S_emp_roll_winter"],
         r16["S_dtaci_delayed_winter"], r16["S_dtaci_et_winter"], r"Mean upper log half-width $\bar{q}_U$"),
        (axes[0, 1], r"B. 16-State RKI Winter Waves ($\Lambda_t$ scale, $D=21$d)",
         r16["L_delayed_winter"], r16["L_et_winter"], None, None,
         r16["L_dtaci_delayed_winter"], r16["L_dtaci_et_winter"], r"Mean $\Lambda_t$ upper log-margin (distinct scale)"),
        (axes[1, 0], "C. Puerto Rico Dengue Aug-Dec High Season ($N_t$, $D=8$w)",
         den_hi["delayed_curve"], den_hi["et_curve"], den_hi["static_inf"], den_hi["emp_roll"],
         den_hi["dtaci_delayed"], den_hi["dtaci_et"], r"Mean upper log half-width $\bar{q}_U$"),
        (axes[1, 1], "D. 16-State RKI Long Horizon ($S_t$, $D=40$d, Winter Waves)",
         d40_w["delayed_curve"], d40_w["et_curve"], None, s2["d40_and_80plus"]["emp_roll_winter"],
         s2["d40_and_80plus"]["dtaci_winter"]["delayed"], s2["d40_and_80plus"]["dtaci_winter"]["et"], r"Mean upper log half-width $\bar{q}_U$"),
    ]
    for ax, title, dc, ec, sinf, er, dtd, dte, xlab in panel_cfg:
        if sinf is not None:
            ax.plot([p["width"] for p in sinf], [100 * p["cov"] for p in sinf], ":", color="#566573", lw=1.6, label="Static + c (constant inflation)")
        ax.plot([p["width"] for p in dc], [100 * p["cov"] for p in dc], "o--", color="#c0392b", lw=1.7, ms=4.0, label="Delayed-ACI")
        ax.plot([p["width"] for p in ec], [100 * p["cov"] for p in ec], "s-", color="#1f618d", lw=2.1, ms=4.5, label="ET-ACI")
        if er is not None:
            ew = er.get("width_mean", er.get("width"))
            ecv = er.get("cov_mean", er.get("cov"))
            ax.scatter([ew], [100 * ecv], marker="D", s=85, color="#8e44ad", edgecolors="black", lw=0.6, zorder=7, label="Empirical-Roll")
        ax.scatter([dtd.get("width_mean", dtd.get("width"))], [100 * dtd.get("cov_mean", dtd.get("cov"))], marker="^", s=105, color="#e67e22", edgecolors="black", lw=0.7, zorder=7, label="Delayed-DtACI")
        ax.scatter([dte.get("width_mean", dte.get("width"))], [100 * dte.get("cov_mean", dte.get("cov"))], marker="*", s=165, color="#27ae60", edgecolors="black", lw=0.7, zorder=8, label="ET-DtACI")
        ax.axhline(90.0, color="#7f8c8d", ls=":", lw=1.0)
        # Highlight fixed eta=0.10 operating points
        d10 = next((p for p in dc if abs(p["eta"] - 0.10) < 1e-6), None)
        e10 = next((p for p in ec if abs(p["eta"] - 0.10) < 1e-6), None)
        if d10 and e10:
            ax.scatter([d10["width"]], [100 * d10["cov"]], s=85, facecolors="none", edgecolors="#c0392b", lw=1.8, zorder=8)
            ax.scatter([e10["width"]], [100 * e10["cov"]], s=85, facecolors="none", edgecolors="#1f618d", lw=1.8, zorder=8)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel(xlab)
        ax.set_ylabel("90% upper-bound coverage (%)")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=6.9, loc="lower right", ncol=2)

    fig.suptitle("Exogenous Winter/High-Season Waves & Multi-Horizon Frontiers (Circled = fixed $\\eta=0.10$)", fontsize=11.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"fig_01_pareto_rki_headline.{ext}"))
    plt.close(fig)

    # Fig 2: Shift vs Withholding Dichotomy + Continuous-History & Conditional Lemma 1 Curves
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.2), dpi=200)
    # A: RKI +3d Step (Isolated & Continuous Non-Frozen)
    ax = axes[0, 0]
    iso3 = s3["rki_isolated"]["step3"]
    cont3 = s3["rki_continuous_nonfrozen"]["step3"]
    etas_c = [p["eta"] for p in iso3["curve_14d_delay"]]
    ax.plot(etas_c, [p["score"] for p in iso3["curve_14d_delay"]], "o--", color="#c0392b", lw=1.7, ms=4.0, label="Delayed-ACI (isolated)")
    ax.plot(etas_c, [p["score"] for p in iso3["curve_14d_et"]], "s-", color="#1f618d", lw=2.0, ms=4.5, label="ET-ACI (isolated)")
    ax.plot(etas_c, [p["score"] for p in cont3["curve_14d_delay"]], "^:", color="#e67e22", lw=1.6, ms=4.2, label="Delayed-ACI (live 60d cont.)")
    ax.plot(etas_c, [p["score"] for p in cont3["curve_14d_et"]], "D-", color="#16a085", lw=1.9, ms=4.2, label="ET-ACI (live 60d cont.)")
    ax.set_title("A. Shift Anomaly: RKI +3d Step (Isolated vs Continuous)", fontweight="bold")
    ax.set_xlabel(r"Step size $\eta$")
    ax.set_ylabel("14-day 90% Pinball loss")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.3)

    # B: T2 v2 Shift +6d Step
    ax = axes[0, 1]
    v2_s6 = s3["t2_v2"]["P2_Step6"]
    etas_v = [p["eta"] for p in v2_s6["curve_14d_delay"]]
    ax.plot(etas_v, [p["score"] for p in v2_s6["curve_14d_delay"]], "o--", color="#c0392b", lw=1.8, ms=4.2, label="Delayed-ACI (21d)")
    ax.plot(etas_v, [p["score"] for p in v2_s6["curve_14d_et"]], "s-", color="#1f618d", lw=2.1, ms=4.5, label="ET-ACI")
    ax.axhline(v2_s6["dtaci_et"]["score_mean"], color="#27ae60", ls="-.", lw=1.5, label=f"ET-DtACI ({v2_s6['dtaci_et']['score_mean']:.3f})")
    ax.set_title("B. Shift Anomaly: T2 v2 +6d Step [14d Window]", fontweight="bold")
    ax.set_xlabel(r"Step size $\eta$")
    ax.set_ylabel("14-day 90% Pinball loss")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.6)

    # C: Withholding 5d Freeze (showing post-release batch overshoot penalty!)
    ax = axes[1, 0]
    iso_f5 = s3["rki_isolated"]["freeze5"]
    etas_f = [p["eta"] for p in iso_f5["curve_14d_delay"]]
    ax.plot(etas_f, [p["score"] for p in iso_f5["curve_14d_delay"]], "o--", color="#c0392b", lw=1.8, ms=4.2, label="Delayed-ACI (no trigger)")
    ax.plot(etas_f, [p["score"] for p in iso_f5["curve_14d_et"]], "s-", color="#1f618d", lw=2.1, ms=4.5, label="ET-ACI (post-release overshoot)")
    ax.axhline(iso_f5["dtaci_et"]["score_mean"], color="#27ae60", ls="-.", lw=1.5, label=f"ET-DtACI ({iso_f5['dtaci_et']['score_mean']:.3f})")
    ax.set_title("C. Pure Withholding: RKI 5d Freeze (Overshoot Penalty)", fontweight="bold")
    ax.set_xlabel(r"Step size $\eta$")
    ax.set_ylabel("14-day 90% Pinball loss")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.4)

    # D: Shock-conditional Lemma 1 curves
    ax = axes[1, 1]
    tc = s4["tau_conditional"]
    ax.plot(tc["s_grid"], tc["tau_stat"], "o-", color="#2c3e50", lw=2.0, ms=4.8, label=r"Stationary $F_d$ (no shift)")
    ax.plot(tc["s_grid"], tc["tau_step3"], "s-", color="#1f618d", lw=2.1, ms=4.8, label=r"Post +3d shift $F_d^{\mathrm{post}}$")
    ax.plot(tc["s_grid"], tc["tau_step5"], "^--", color="#d35400", lw=1.9, ms=4.8, label=r"Post +5d shift $F_d^{\mathrm{post}}$")
    ax.axhline(21.0, color="#c0392b", ls=":", lw=1.4, label="Wait-21d baseline")
    ax.set_xscale("log")
    ax.set_xticks([1.02, 1.2, 1.5, 2.0, 3.0, 5.0])
    ax.set_xticklabels(["1.02", "1.2", "1.5", "2.0", "3.0", "5.0"])
    ax.minorticks_off()
    ax.set_title(r"D. Lemma 1 Latency Under Realized Post-Shock $F_d^{\mathrm{post}}$", fontweight="bold")
    ax.set_xlabel(r"Overshoot ratio $s = S_t / U_t$")
    ax.set_ylabel("Certification delay (days)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.3)

    fig.suptitle("Shift vs. Withholding Dichotomy: Continuous Shocks, Release Overshoot & Realized Completeness", fontsize=11.4, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"fig_02_shift_vs_withholding.{ext}"))
    plt.close(fig)

    # Fig 3: Stability Region (Proposition 3 + Remark 1)
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.0), dpi=200)
    st_s = s4["stability"]
    for col, mtype in enumerate(("CL-7d", "B1-CL-7d")):
        sr = st_s["series"][mtype]
        etas = st_s["etas"]
        ecrit = sr["eta_crit_linear"]
        ax_top, ax_bot = axes[0, col], axes[1, col]
        ax_top.axvspan(0.01, 0.15, color="#d5f5e3", alpha=0.55, label=r"Practical zone $[0.01, 0.15]$")
        ax_top.plot(etas, [100 * p["cov"] for p in sr["delayed"]], "o--", color="#c0392b", lw=1.8, ms=4.0, label="Delayed-ACI (21d)")
        ax_top.plot(etas, [100 * p["cov"] for p in sr["et"]], "s-", color="#1f618d", lw=2.1, ms=4.5, label="ET-ACI")
        ax_top.axhline(90.0, color="#7f8c8d", ls=":", lw=1.1)
        ax_top.axvline(ecrit, color="#d35400", ls="-.", lw=1.3, label=fr"Kuruklis linear $\eta_{{\mathrm{{crit}}}}\approx {ecrit:.2f}$")
        ax_top.set_title(f"{'A' if col==0 else 'B'}. 16 States {mtype}: Coverage vs Step Size", fontweight="bold")
        ax_top.set_ylabel("Overall 90% coverage (%)")
        ax_top.grid(alpha=0.25)
        ax_top.legend(fontsize=7.3)

        ax_bot.axvspan(0.01, 0.15, color="#d5f5e3", alpha=0.55)
        ax_bot.plot(etas, [p["margin_sd"] for p in sr["delayed"]], "o--", color="#c0392b", lw=1.8, ms=4.0, label="Delayed-ACI (21d)")
        ax_bot.plot(etas, [p["margin_sd"] for p in sr["et"]], "s-", color="#1f618d", lw=2.1, ms=4.5, label="ET-ACI (bounded oscillation)")
        ax_bot.axvline(ecrit, color="#d35400", ls="-.", lw=1.3)
        ax_bot.set_title(f"{'C' if col==0 else 'D'}. 16 States {mtype}: Margin $\\mathrm{{SD}}(q_c^U)$", fontweight="bold")
        ax_bot.set_xlabel(r"Adaptation step size $\eta$")
        ax_bot.set_ylabel(r"Temporal SD of $q_c^U$")
        ax_bot.grid(alpha=0.25)
        ax_bot.legend(fontsize=7.3)
    fig.suptitle(r"Linear Schur Boundary ($\eta_{\mathrm{crit}} \approx 0.08$) vs. High-Gain Bounded Oscillation", fontsize=11.6, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"fig_03_stability_region.{ext}"))
    plt.close(fig)

    # Fig 4: Exact Covariance-Aware Lambda Decomposition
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
    vnum = [ld[k]["var_num"] for k, _ in keys_d]
    vden = [ld[k]["var_den"] for k, _ in keys_d]
    mcov = [-ld[k]["two_cov"] for k, _ in keys_d]
    vlam = [ld[k]["var_lam_exact"] for k, _ in keys_d]
    wb = 0.20
    axes[0].bar(x - 1.5 * wb, vnum, width=wb, color="#1f618d", label=r"$\mathrm{Var}(e_{\mathrm{num}})$")
    axes[0].bar(x - 0.5 * wb, vden, width=wb, color="#d35400", label=r"$\mathrm{Var}(e_{\mathrm{den}})$")
    axes[0].bar(x + 0.5 * wb, mcov, width=wb, color="#27ae60", label=r"$-2\mathrm{Cov}(e_{\mathrm{num}}, e_{\mathrm{den}})$")
    axes[0].bar(x + 1.5 * wb, vlam, width=wb, color="#2c3e50", label=r"Exact $\mathrm{Var}(e_{\Lambda})$")
    axes[0].axhline(0.0, color="black", lw=0.8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([lbl for _, lbl in keys_d], fontsize=8.0)
    axes[0].set_ylabel("Log-error variance terms")
    axes[0].set_title(r"A. Exact Identity: $\mathrm{Var}(e_{\Lambda}) = \mathrm{Var}_{\mathrm{num}} + \mathrm{Var}_{\mathrm{den}} - 2\mathrm{Cov}$", fontweight="bold")
    axes[0].legend(fontsize=7.4, loc="lower left")
    axes[0].grid(axis="y", alpha=0.25)

    p90_num = [ld[k]["p90_num_log"] for k, _ in keys_d]
    p90_den = [ld[k]["p90_den_log"] for k, _ in keys_d]
    p90_lam = [ld[k]["p90_lam_log"] for k, _ in keys_d]
    wb2 = 0.25
    axes[1].bar(x - wb2, p90_num, width=wb2, color="#1f618d", label=r"$q_{90}(\log S_t/\hat{S}_t)$")
    axes[1].bar(x, p90_den, width=wb2, color="#d35400", label=r"$q_{90}(\log\hat{\Omega}_t/\Omega_t)$")
    axes[1].bar(x + wb2, p90_lam, width=wb2, color="#2c3e50", label=r"$q_{90}(\log\Lambda_t/\hat{\Lambda}_t)$")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([lbl for _, lbl in keys_d], fontsize=8.0)
    axes[1].set_ylabel("90th-percentile log under-prediction")
    axes[1].set_title(r"B. Tail Concentration & Covariance Cancellation ($q_{90}(e_{\Lambda}) < q_{90}(e_{\mathrm{num}})$)", fontweight="bold")
    axes[1].legend(fontsize=7.6, loc="upper left")
    axes[1].grid(axis="y", alpha=0.25)

    fig.suptitle(r"Covariance-Aware Log-Error Decomposition of $\Lambda_t = S_t / \Omega_t$", fontsize=11.6, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"fig_04_lambda_decomposition.{ext}"))
    plt.close(fig)


def make_all_tables(s1: dict, s2: dict, s3: dict, s4: dict) -> None:
    os.makedirs(TAB_DIR, exist_ok=True)
    # Remove superseded old tables cleanly
    for old in ("table_2_dtaci_tuningfree.tex",):
        p = os.path.join(TAB_DIR, old)
        if os.path.exists(p):
            os.remove(p)

    # Table 1: Full-Sample (1,133d) + Exogenous Winter/Variant Waves across ALL 6 core RKI runs
    lines1 = [
        r"\begin{table}[!tbp]",
        r"\centering\footnotesize",
        r"\setlength{\tabcolsep}{2.4pt}",
        r"\caption{Complete German RKI evaluation ($1{,}133$ evaluation days, $D=21$): full sample vs.\ calendar-exogenous winter/variant waves across all six region/model combinations (external frozen $B_5$-NPE appears in Supplementary Table~\ref{S-tab:s5_retro}). Metrics show coverage (Pinball loss), comparing fixed $\eta = 0.10$, parameter-free \texttt{DtACI}, \texttt{Static}, and rolling empirical intervals (\texttt{Emp-Roll}).}",
        r"\label{tab:rki_main}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lllrrrrrr@{}}",
        r"\toprule",
        r"Panel \& Base & Target & Window & Static (pb) & Emp-Roll (pb) & Del $\eta{=}0.10$ & ET $\eta{=}0.10$ & Del-DtACI & ET-DtACI \\",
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
            st, er, f10, dt = blk["static"], blk["emp_roll"], blk["fixed"]["eta_0.10"], blk["dtaci"]
            lines1.append(
                f"{lbl} & $S_t$ & {wlbl} & {100*st['cov']:.1f}\\% ({st['score']:.3f}) & "
                f"{100*er['cov']:.1f}\\% ({er['score']:.3f}) & "
                f"{100*f10['cov_delayed']:.1f}\\% ({f10['score_delayed']:.3f}) & "
                f"{100*f10['cov_et']:.1f}\\% ({f10['score_et']:.3f}) & "
                f"{100*dt['cov_delayed']:.1f}\\% ({dt['score_delayed']:.3f}) & "
                f"{100*dt['cov_et']:.1f}\\% ({dt['score_et']:.3f}) \\\\"
            )
        # Add Lambda_t winter row for key panels
        if key in ("National_DE__CL-7d", "All_16_States__CL-7d", "All_16_States__B1-CL-7d"):
            lb = r["L_winter"]
            f10l, dtl = lb["fixed"]["eta_0.10"], lb["dtaci"]
            lines1.append(
                f"{lbl} & $\\Lambda_t$ & Winter waves & {100*lb['static']['cov']:.1f}\\% ({lb['static']['score']:.3f}) & "
                f"-- & "
                f"{100*f10l['cov_delayed']:.1f}\\% ({f10l['score_delayed']:.3f}) & "
                f"{100*f10l['cov_et']:.1f}\\% ({f10l['score_et']:.3f}) & "
                f"{100*dtl['cov_delayed']:.1f}\\% ({dtl['score_delayed']:.3f}) & "
                f"{100*dtl['cov_et']:.1f}\\% ({dtl['score_et']:.3f}) \\\\"
            )
        if idx_k < len(core_runs) - 1:
            lines1.append(r"\addlinespace")
    lines1 += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    with open(os.path.join(TAB_DIR, "table_1_rki_main.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines1) + "\n")

    # Table 2: Stage-2 External Validation (Puerto Rico Dengue) + Raw RKI + D=40 / 80+d Sensitivity
    den = s2["pr_dengue"]
    raw = s2["raw_rki"]
    d40 = s2["d40_and_80plus"]
    lines2_ext = [
        r"\begin{table}[!tbp]",
        r"\centering\footnotesize",
        r"\setlength{\tabcolsep}{2.6pt}",
        r"\caption{External validation and horizon/preprocessing sensitivity: (top) Puerto Rico Dengue weekly incidence ($N_t$, $D=8$ weeks, exact 26-week finalized totals, 957 evaluation weeks); (middle) raw un-preprocessed 16-state RKI preserving signed negative increments ($0.59\%$ cells $<0$, maturity-reconciled); (bottom) extended RKI horizon ($D=40$\,d) and $D=21$\,d bounds scored against $80{+}$d finalized counts.}",
        r"\label{tab:external_raw_d40}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}llrrrrrr@{}}",
        r"\toprule",
        r"Dataset / Sensitivity & Window & Static (pb) & Emp-Roll (pb) & Del $\eta{=}0.10$ ($w$) & ET $\eta{=}0.10$ ($w$) & Del-DtACI (pb) & ET-DtACI (pb) \\",
        r"\midrule",
    ]
    for wlbl, blk in [("Overall (957w)", den["overall"]), ("Aug--Dec High (394w)", den["high_season"])]:
        f10, dt = blk["fixed"]["eta_0.10"], blk["dtaci"]
        lines2_ext.append(
            f"PR Dengue ($D=8$w) & {wlbl} & {100*blk['static']['cov']:.1f}\\% ({blk['static']['score']:.3f}) & "
            f"{100*blk['emp_roll']['cov']:.1f}\\% ({blk['emp_roll']['score']:.3f}) & "
            f"{100*f10['cov_delayed']:.1f}\\% ({f10['width_delayed']:.3f}) & "
            f"{100*f10['cov_et']:.1f}\\% ({f10['width_et']:.3f}) & "
            f"{100*dt['cov_delayed']:.1f}\\% ({dt['score_delayed']:.3f}) & "
            f"{100*dt['cov_et']:.1f}\\% ({dt['score_et']:.3f}) \\\\"
        )
    lines2_ext.append(r"\midrule")
    for wlbl, st_b, d_b, e_b, dtd, dte in [
        ("Overall (1,133d)", raw["static_overall"], raw["fixed"]["eta_0.10"]["overall_delayed"], raw["fixed"]["eta_0.10"]["overall_et_rec"], raw["dtaci_overall"]["delayed"], raw["dtaci_overall"]["et"]),
        ("Winter waves", raw["static_winter"], raw["fixed"]["eta_0.10"]["winter_delayed"], raw["fixed"]["eta_0.10"]["winter_et_rec"], raw["dtaci_winter"]["delayed"], raw["dtaci_winter"]["et"]),
    ]:
        er_cell = "--" if "Overall" in wlbl else f"{100*raw['emp_roll_winter']['cov_mean']:.1f}\\% ({raw['emp_roll_winter']['score_mean']:.3f})"
        lines2_ext.append(
            f"Raw RKI ($D=21$d) & {wlbl} & {100*st_b['cov_mean']:.1f}\\% ({st_b['score_mean']:.3f}) & "
            f"{er_cell} & "
            f"{100*d_b['cov_mean']:.1f}\\% ({d_b['width_mean']:.3f}) & "
            f"{100*e_b['cov_mean']:.1f}\\% ({e_b['width_mean']:.3f}) & "
            f"{100*dtd['cov_mean']:.1f}\\% ({dtd['score_mean']:.3f}) & "
            f"{100*dte['cov_mean']:.1f}\\% ({dte['score_mean']:.3f}) \\\\"
        )
    lines2_ext.append(r"\midrule")
    for wlbl, st_b, d_b, e_b, dtd, dte in [
        ("Overall (1,095d)", d40["static_overall"], d40["fixed"]["eta_0.10"]["overall_delayed"], d40["fixed"]["eta_0.10"]["overall_et"], d40["dtaci_overall"]["delayed"], d40["dtaci_overall"]["et"]),
        ("Winter waves", d40["static_winter"], d40["fixed"]["eta_0.10"]["winter_delayed"], d40["fixed"]["eta_0.10"]["winter_et"], d40["dtaci_winter"]["delayed"], d40["dtaci_winter"]["et"]),
    ]:
        er_cell = "--" if "Overall" in wlbl else f"{100*d40['emp_roll_winter']['cov_mean']:.1f}\\% ({d40['emp_roll_winter']['score_mean']:.3f})"
        lines2_ext.append(
            f"RKI Extended ($D=40$d) & {wlbl} & {100*st_b['cov_mean']:.1f}\\% ({st_b['score_mean']:.3f}) & "
            f"{er_cell} & "
            f"{100*d_b['cov_mean']:.1f}\\% ({d_b['width_mean']:.3f}) & "
            f"{100*e_b['cov_mean']:.1f}\\% ({e_b['width_mean']:.3f}) & "
            f"{100*dtd['cov_mean']:.1f}\\% ({dtd['score_mean']:.3f}) & "
            f"{100*dte['cov_mean']:.1f}\\% ({dte['score_mean']:.3f}) \\\\"
        )
    v80 = d40["d21_vs_80plus"]["eta_0.10"]
    lines2_ext.append(
        f"$D{{=}}21$ vs $80{{+}}$d truth & Overall / Winter & -- & -- & "
        f"{100*v80['cov_overall_delayed_vs_80p']:.1f}\\% / {100*v80['cov_winter_delayed_vs_80p']:.1f}\\% & "
        f"{100*v80['cov_overall_et_vs_80p']:.1f}\\% / {100*v80['cov_winter_et_vs_80p']:.1f}\\% & -- & -- \\\\"
    )
    lines2_ext += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    with open(os.path.join(TAB_DIR, "table_2_external_raw_d40.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines2_ext) + "\n")

    # Table 3: Dichotomy (Fixed eta=0.10 & DtACI, isolated + continuous non-frozen + T2 v2, actual cov on Null + freeze overshoot)
    lines3_dich = [
        r"\begin{table}[!tbp]",
        r"\centering\footnotesize",
        r"\setlength{\tabcolsep}{2.2pt}",
        r"\caption{Shift versus withholding dichotomy (14-day post-shock window $[t^*, t^*{+}13]$) at fixed practical $\eta=0.10$ and parameter-free \texttt{DtACI}. Isolated RKI ($N=160$, frozen predictor) and Continuous RKI (live for 60\,d pre-shock with un-frozen rolling \texttt{CL-7d}) include 10-start-date calendar-clustered 95\% CIs for Pinball difference ($\mathrm{ET} - \mathrm{Del}$ at $\eta=0.10$); T2 v2 uses $N=100$ paired outbreaks.}",
        r"\label{tab:dichotomy}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}llrrrrrr@{}}",
        r"\toprule",
        r"Protocol & Regime (Type) & Static / ET cov & $\tau_{\mathrm{med}}^U$ ($s_{\mathrm{med}}$) & $\eta{=}0.10$ Del/ET (red.) & 10-date CI ($\Delta\mathrm{pb}$) & DtACI Del/ET (red.) \\",
        r"\midrule",
    ]
    for sk in ("step3", "step5", "drift4", "step3_freeze5", "freeze5", "freeze7", "none"):
        x = s3["rki_isolated"][sk]
        d = x["diag_14d"]
        ci = x["eta10_pb_diff_clustered_ci"]
        ts = f"{d['tauU_med']:.0f}\\,d ({d['s_med']:.2f})" if d["tauU_med"] is not None else "--"
        lines3_dich.append(
            f"RKI Iso & {x['label']} & {100*x['static_14d']['cov']:.1f}\\% / {100*x['eta10_et']['cov_mean']:.1f}\\% & {ts} & "
            f"{x['eta10_del']['score_mean']:.3f}/{x['eta10_et']['score_mean']:.3f} ({100*x['eta10_red']:+.1f}\\%) & "
            f"[{ci[1]:+.3f}, {ci[2]:+.3f}] & "
            f"{x['dtaci_del']['score_mean']:.3f}/{x['dtaci_et']['score_mean']:.3f} ({100*x['dtaci_red']:+.1f}\\%) \\\\"
        )
    lines3_dich.append(r"\addlinespace")
    for sk in ("step3", "step5", "drift4", "freeze5", "none"):
        x = s3["rki_continuous_nonfrozen"][sk]
        d = x["diag_14d"]
        ci = x["eta10_pb_diff_clustered_ci"]
        ts = f"{d['tauU_med']:.0f}\\,d ({d['s_med']:.2f})" if d["tauU_med"] is not None else "--"
        lines3_dich.append(
            f"RKI Cont & {x['label']} & {100*x['static_14d']['cov']:.1f}\\% / {100*x['eta10_et']['cov_mean']:.1f}\\% & {ts} & "
            f"{x['eta10_del']['score_mean']:.3f}/{x['eta10_et']['score_mean']:.3f} ({100*x['eta10_red']:+.1f}\\%) & "
            f"[{ci[1]:+.3f}, {ci[2]:+.3f}] & "
            f"{x['dtaci_del']['score_mean']:.3f}/{x['dtaci_et']['score_mean']:.3f} ({100*x['dtaci_red']:+.1f}\\%) \\\\"
        )
    lines3_dich.append(r"\midrule")
    for rk in ("P8_Drift", "P1_Step3", "P2_Step6", "P7_Step6Freeze5", "P4_Freeze3", "P5_Freeze5", "P6_Freeze7", "P0_Base"):
        x = s3["t2_v2"][rk]
        d = x["diag_14d"]
        ts = f"{d['tauU_med']:.0f}\\,d ({d['s_med']:.2f})" if d["tauU_med"] is not None else "--"
        lines3_dich.append(
            f"T2 v2 & {x['label']} & {100*x['static_14d']['cov']:.1f}\\% / {100*x['eta10_et']['cov_mean']:.1f}\\% & {ts} & "
            f"{x['eta10_del']['score_mean']:.3f}/{x['eta10_et']['score_mean']:.3f} ({100*x['eta10_red']:+.1f}\\%) & "
            f"-- & "
            f"{x['dtaci_del']['score_mean']:.3f}/{x['dtaci_et']['score_mean']:.3f} ({100*x['dtaci_red']:+.1f}\\%) \\\\"
        )
    lines3_dich += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    with open(os.path.join(TAB_DIR, "table_3_dichotomy.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines3_dich) + "\n")

    # Table 4: Covariance-Aware Lambda Decomposition (referencing Proposition~\ref{prop:lambda})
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
            r"\caption{Exact covariance-aware log-error variance decomposition $\mathrm{Var}(e_{\Lambda}) = \mathrm{Var}(e_{\mathrm{num}}) + \mathrm{Var}(e_{\mathrm{den}}) - 2\,\mathrm{Cov}(e_{\mathrm{num}}, e_{\mathrm{den}})$ across German RKI panels (Proposition~\ref{prop:lambda}). Shared short-lag cells induce positive correlation $r = "
            f"{min(r_vals):.2f}" + r"--" + f"{max(r_vals):.2f}"
            + r"$, so covariance cancellation leaves $\mathrm{Var}(e_{\mathrm{num}})/\mathrm{Var}(e_{\Lambda}) = "
            + f"{min(rat_vals):.2f}" + r"--" + f"{max(rat_vals):.2f}\\times$"
            + r" while $q_{90}(e_{\Lambda}) < q_{90}(e_{\mathrm{num}})$.}"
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

    # Supplementary Table S1: Related Work (accurate years & new works)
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
        r"Wang \& Hyndman (2024) & Multi-step ARMA errors & Yes (ACI/PID) & No & No & Linear MA step control \\",
        r"Bao et al.\ (2025, CAP) & Selective delayed labels & Yes (FCR) & No & No & No \\",
        r"Lu et al.\ (2025) & Delayed selection feedback & Yes (FDR/conformal) & No & No & Feedback-enhanced \\",
        r"Johnson et al.\ (2025) & Historical empirical errors & Rolling non-conformal & No & No & Empirical baseline \\",
        r"Wang \& Simeone (2026) & Random lag / capacity drop & Yes (OCRC/IPW) & No & No & Capacity scaling \\",
        r"Halabi \& Brandt (2026) & Fixed lag $\tau$ reveal & Yes (ACI) & No (blind $\tau$\,d) & No & $r=\tau/L$ diagnostic \\",
        r"\textbf{ET-ACI (this work)} & \textbf{Daily monotone lower bound} & \textbf{Yes (ACI / DtACI)} & \textbf{Yes ($\tau_t^U \ll D$)} & \textbf{Yes} & \textbf{Shift/Withhold + Schur} \\",
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table}",
    ]
    with open(os.path.join(TAB_DIR, "table_s1_related_work.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(s1_lines) + "\n")

    # Table S2: Two-Sided Sensitivity + Nested-CV + Withholding Drop Detector
    ts = s1["runs"]["All_16_States__CL-7d"]["twosided_winter"]
    nc16 = s1["runs"]["All_16_States__CL-7d"]["S_winter"]["nested_cv"]
    ddet = s3["drop_detector"]
    s2_lines = [
        r"\begin{table}[!tbp]",
        r"\centering\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\caption{Two-sided 90\% interval sensitivity ($\alpha_U=\alpha_L=0.05$, $q_L \ge 0.02$) and causal Nested-CV step selection on 16-state RKI winter waves. Static two-sided baseline: "
        + f"{100*ts['static']['cov_mean']:.1f}\\% ($w_2={ts['static']['width_mean']:.3f}$, IS90 ${ts['static']['score_mean']:.3f}$). "
        + r"Causal lag-0 drop detector: freeze-5 sensitivity "
        + f"{100*ddet['freeze5_day2_and_d1_4'][1]:.1f}\\%, freeze-7 {100*ddet['freeze7_day2_and_d1_4'][1]:.1f}\\%, stationary false-positive rate {100*ddet['null_fpr_day2_and_d1_4'][1]:.1f}\\%." + r"}",
        r"\label{tab:s2_twosided}",
        r"\begin{tabular}{@{}rrr@{}}",
        r"\toprule",
        r"Method / $\eta$ & Delayed cov ($w_2$, IS90) & ET cov ($w_2$, IS90) \\",
        r"\midrule",
    ]
    for pd, pe in zip(ts["delayed_curve"], ts["et_curve"]):
        if pd["eta"] not in (0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.35):
            continue
        s2_lines.append(
            f"{pd['eta']:.2f} & {100*pd['cov']:.1f}\\% ({pd['width']:.3f}, {pd['score']:.3f}) & "
            f"{100*pe['cov']:.1f}\\% ({pe['width']:.3f}, {pe['score']:.3f}) \\\\"
        )
    s2_lines.append(r"\midrule")
    s2_lines.append(
        f"One-sided Nested-CV & {100*nc16['delayed']['cov']:.1f}\\% ({nc16['delayed']['width']:.3f}, pb {nc16['delayed']['score']:.3f}) & "
        f"{100*nc16['et']['cov']:.1f}\\% ({nc16['et']['width']:.3f}, pb {nc16['et']['score']:.3f}) \\\\"
    )
    s2_lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    with open(os.path.join(TAB_DIR, "table_s2_twosided_sensitivity.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(s2_lines) + "\n")

    # Table S3: Step-Size Grid (Proposition~\ref{prop:stability} + Remark~\ref{rem:damping})
    st_s = s4["stability"]
    s3_lines = [
        r"\begin{table}[!tbp]",
        r"\centering\footnotesize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\caption{Overall 90\% coverage and temporal margin SD $\mathrm{SD}(q_c^U)$ across 1,133 continuous days on 16 States RKI (Proposition~\ref{M-prop:stability} and Remark~\ref{M-rem:damping}; Kuruklis linear Schur threshold $\eta_{\mathrm{crit}} \approx "
        + f"{st_s['series']['CL-7d']['eta_crit_linear']:.3f}$" + r" for \texttt{CL-7d} and $" + f"{st_s['series']['B1-CL-7d']['eta_crit_linear']:.3f}$" + r" for $B_1$-\texttt{CL-7d}). Practical step sizes are $\eta \le 0.15$; high-gain $\eta \ge 0.20$ exposes oscillation divergence vs.\ bounded excursions.}",
        r"\label{tab:s3_stability}",
        r"\begin{tabular}{@{}rrrrr@{}}",
        r"\toprule",
        r"Step $\eta$ & \texttt{CL-7d} Del cov (SD) & \texttt{CL-7d} ET cov (SD) & $B_1$ Del cov (SD) & $B_1$ ET cov (SD) \\",
        r"\midrule",
    ]
    c_sr, b_sr = st_s["series"]["CL-7d"], st_s["series"]["B1-CL-7d"]
    for i, eta in enumerate(st_s["etas"]):
        if eta not in STAB_ETAS:
            continue
        dc, ec = c_sr["delayed"][i], c_sr["et"][i]
        db, eb = b_sr["delayed"][i], b_sr["et"][i]
        s3_lines.append(
            f"{eta:.3f} & {100*dc['cov']:.1f}\\% ({dc['margin_sd']:.2f}) & {100*ec['cov']:.1f}\\% ({ec['margin_sd']:.2f}) & "
            f"{100*db['cov']:.1f}\\% ({db['margin_sd']:.2f}) & {100*eb['cov']:.1f}\\% ({eb['margin_sd']:.2f}) \\\\"
        )
        if abs(eta - 0.15) < 1e-6:
            s3_lines.append(r"\midrule")
    s3_lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    with open(os.path.join(TAB_DIR, "table_s3_stability_grid.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(s3_lines) + "\n")

    # Table S4: All 6 DE Age Strata (CL-7d & B1-CL-7d, Overall & Winter Waves, unweighted mean + pooled)
    s4_lines = [
        r"\begin{table}[!tbp]",
        r"\centering\footnotesize",
        r"\setlength{\tabcolsep}{2.8pt}",
        r"\caption{Per-age-stratum German RKI continuous evaluation across all six age strata (\texttt{00-04} to \texttt{80+}) during winter/variant waves at fixed $\eta=0.10$ and \texttt{DtACI}, reporting median daily stratum counts, pooled aggregate, and unweighted 6-stratum mean.}",
        r"\label{tab:s4_ages}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}llrrrrrr@{}}",
        r"\toprule",
        r"Model & Age group & Med.\ daily & Static cov & Del $\eta{=}0.10$ ($w$) & ET $\eta{=}0.10$ ($w$) & Del-DtACI (pb) & ET-DtACI (pb) \\",
        r"\midrule",
    ]
    for mtype, mlbl in [("CL-7d", "CL-7d"), ("B1-CL-7d", r"$B_1$")]:
        cov_d_list, cov_e_list, w_d_list, w_e_list = [], [], [], []
        for aname, ra in s1["per_age"][mtype].items():
            wblk = ra["S_winter"]
            f10, dt = wblk["fixed"]["eta_0.10"], wblk["dtaci"]
            cov_d_list.append(f10["cov_delayed"]); cov_e_list.append(f10["cov_et"])
            w_d_list.append(f10["width_delayed"]); w_e_list.append(f10["width_et"])
            s4_lines.append(
                f"{mlbl} & \\texttt{{{aname}}} & {ra['median_daily_count']:.0f} & {100*wblk['static']['cov']:.1f}\\% & "
                f"{100*f10['cov_delayed']:.1f}\\% ({f10['width_delayed']:.3f}) & "
                f"{100*f10['cov_et']:.1f}\\% ({f10['width_et']:.3f}) & "
                f"{100*dt['cov_delayed']:.1f}\\% ({dt['score_delayed']:.3f}) & "
                f"{100*dt['cov_et']:.1f}\\% ({dt['score_et']:.3f}) \\\\"
            )
        pool = s1["runs"][f"DE_6_Age_Strata__{mtype}"]["S_winter"]
        pf10, pdt = pool["fixed"]["eta_0.10"], pool["dtaci"]
        s4_lines.append(
            f"{mlbl} & \\emph{{Unwtd.\ mean}} & -- & -- & {100*np.mean(cov_d_list):.1f}\\% ({np.mean(w_d_list):.3f}) & "
            f"{100*np.mean(cov_e_list):.1f}\\% ({np.mean(w_e_list):.3f}) & -- & -- \\\\"
        )
        s4_lines.append(
            f"{mlbl} & \\emph{{Pooled 6 strata}} & -- & {100*pool['static']['cov']:.1f}\\% & "
            f"{100*pf10['cov_delayed']:.1f}\\% ({pf10['width_delayed']:.3f}) & "
            f"{100*pf10['cov_et']:.1f}\\% ({pf10['width_et']:.3f}) & "
            f"{100*pdt['cov_delayed']:.1f}\\% ({pdt['score_delayed']:.3f}) & "
            f"{100*pdt['cov_et']:.1f}\\% ({pdt['score_et']:.3f}) \\\\"
        )
        if mtype == "CL-7d":
            s4_lines.append(r"\midrule")
    s4_lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    with open(os.path.join(TAB_DIR, "table_s4_age_strata.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(s4_lines) + "\n")

    # Table S5: Retrospective High-Error Diagnostic & External Frozen B5-NPE Check
    b5 = s1["runs"]["National_DE__B5-NPE"]
    r16_ret = s1["runs"]["All_16_States__CL-7d"]["S_retro"]
    r16_b1_ret = s1["runs"]["All_16_States__B1-CL-7d"]["S_retro"]
    s5_lines = [
        r"\begin{table}[!tbp]",
        r"\centering\footnotesize",
        r"\setlength{\tabcolsep}{2.8pt}",
        r"\caption{External frozen neural posterior check (\texttt{B5-NPE}, architecture documented in \texttt{data/b5\_model\_config.json}) and retrospective descriptive stress-block diagnostic (top-10\% non-overlapping 14-day blocks ranked ex-post by Static error; reported solely as a descriptive historical diagnostic).}",
        r"\label{tab:s5_retro}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}llrrrrrr@{}}",
        r"\toprule",
        r"Analysis / Panel & Window & Static (pb) & Del $\eta{=}0.10$ ($w$) & ET $\eta{=}0.10$ ($w$) & Del-DtACI (pb) & ET-DtACI (pb) \\",
        r"\midrule",
    ]
    for lbl, blk in [
        (r"DE $B_5$-NPE (ext.\ ckpt)", b5["S_overall"]),
        (r"DE $B_5$-NPE (ext.\ ckpt)", b5["S_winter"]),
        (r"DE $B_5$-NPE (retro.\ blocks)", b5["S_retro"]),
        (r"16 States CL-7d (retro.\ blocks)", r16_ret),
        (r"16 States $B_1$ (retro.\ blocks)", r16_b1_ret),
    ]:
        wname = "Overall" if blk is b5["S_overall"] else ("Winter waves" if blk is b5["S_winter"] else "Retro.\ top-10\\%")
        f10, dt = blk["fixed"]["eta_0.10"], blk["dtaci"]
        s5_lines.append(
            f"{lbl} & {wname} & {100*blk['static']['cov']:.1f}\\% ({blk['static']['score']:.3f}) & "
            f"{100*f10['cov_delayed']:.1f}\\% ({f10['width_delayed']:.3f}) & "
            f"{100*f10['cov_et']:.1f}\\% ({f10['width_et']:.3f}) & "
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

    print("Running Suite 2: External PR Dengue + Raw RKI + D=40 / 80+d Robustness...", flush=True)
    s2 = run_suite2_external_and_robustness(rki, raw, den)

    print("Running Suite 3: Shift vs Withholding Dichotomy (Iso + Cont + v2 + Detector)...", flush=True)
    s3 = run_suite3_dichotomy(rki)

    print("Running Suite 4: Stability Grid, Covariance-Aware Lambda Decomp, & Lemma 1...", flush=True)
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

    print("\n=== VERIFIED HEADLINE SUMMARY ===", flush=True)
    for k in ("National_DE__CL-7d", "All_16_States__CL-7d", "All_16_States__B1-CL-7d", "DE_6_Age_Strata__CL-7d"):
        r = s1["runs"][k]
        ov = r["S_overall"]["fixed"]["eta_0.10"]
        wn = r["S_winter"]["fixed"]["eta_0.10"]
        print(f"[{k}] Overall eta=0.10 Del={100*ov['cov_delayed']:.1f}%(w={ov['width_delayed']:.3f}) ET={100*ov['cov_et']:.1f}%(w={ov['width_et']:.3f}) | Winter Del={100*wn['cov_delayed']:.1f}%(w={wn['width_delayed']:.3f}) ET={100*wn['cov_et']:.1f}%(w={wn['width_et']:.3f})")
    den_ov = s2["pr_dengue"]["overall"]
    den_hi = s2["pr_dengue"]["high_season"]
    print(f"[PR Dengue] Overall Static={100*den_ov['static']['cov']:.1f}% -> ET-DtACI={100*den_ov['dtaci']['cov_et']:.1f}%(pb={den_ov['dtaci']['score_et']:.3f}) | HighSeason Static={100*den_hi['static']['cov']:.1f}% -> ET-DtACI={100*den_hi['dtaci']['cov_et']:.1f}%(pb={den_hi['dtaci']['score_et']:.3f})")
    raw10 = s2["raw_rki"]["fixed"]["eta_0.10"]
    print(f"[Raw RKI D=21] false_trig(eta=0.10)={raw10['diag']['n_false_early_triggers']}/{raw10['diag']['n_early_triggers']} ({100*raw10['diag']['false_trigger_rate']:.2f}%) | Overall rec cov={100*raw10['overall_et_rec']['cov_mean']:.1f}%")
    print(f"[Withhold Drop Detector] freeze5 d1-4={100*s3['drop_detector']['freeze5_day2_and_d1_4'][1]:.1f}%, null FPR={100*s3['drop_detector']['null_fpr_day2_and_d1_4'][1]:.1f}%")
    print(f"Completed in {time.perf_counter() - t0:.1f}s -> {res_path}")


if __name__ == "__main__":
    main()

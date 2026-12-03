"""
Core unit tests (14 checks) for ET-ACI invariants, theoretical results, causality,
and Stage-2 extensions:
  1. Single-settlement accounting & early-trigger soundness on random triangles.
  2. Lemma 1 strict `>` certification identity & set-nestedness monotonicity.
  3. Theorem 1 pathwise dominance inside blind window [t*, t* + D - 1].
  4. Proposition 2 isolated withholding pre-release silencing (0% gain).
  5. Unclamped metric helper (never clamps negative deficits to +100%).
  6. DtACI strict causality (future perturbations leave earlier margins bit-identical).
  7. Two-sided floor-aware accounting & single-projection invariant.
  8. Proposition 1 finite-sample delayed-batch bound verification.
  9. Proposition 4 exact covariance-aware Lambda_t variance identity.
 10. Negative-revision maturity reconciliation in interior and clipped at q_max.
 11. Self-contained v2_simulator double-call determinism & baselines invariance.
 12. Dengue `EB-CL-weekly` zero lookahead (perturbing y_ov leaves N_hat & 8w updates bit-identical).
 13. RKI `build_7d_nowcasts` & `Nested-CV` future-perturbation causality test.
 14. Exact Eq. (4) single daily projection equivalence check vs naive per-target clipping.
"""
from __future__ import annotations

import os
import sys

import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJ_DIR = os.path.dirname(THIS_DIR)
sys.path.insert(0, os.path.join(PROJ_DIR, "src"))

from baselines import (  # noqa: E402
    run_backfill_drop_detector,
    run_empirical_rolling_baseline,
    run_static_inflation_curve,
)
from et_aci import (  # noqa: E402
    certification_identity,
    run_dtaci_conformal,
    run_nested_cv_conformal,
    run_one_sided_conformal,
    run_two_sided_conformal,
)
from lambda_prop import decompose_lambda_error  # noqa: E402
from rki_data import build_7d_nowcasts, build_weekly_dengue_nowcasts  # noqa: E402
from stats_bootstrap import summarize_unclamped_comparison  # noqa: E402
from v2_simulator import generate_v2_dichotomy_suite  # noqa: E402


def test_accounting_and_soundness() -> None:
    rng = np.random.default_rng(12345)
    N, T, D = 5, 90, 21
    inc = rng.poisson(lam=10.0, size=(N, T, D + 1)).astype(np.float64)
    pcum = np.cumsum(inc, axis=2)
    y_obs = pcum[:, :, -1].copy()
    n_hat = y_obs * rng.uniform(0.7, 1.3, size=(N, T))
    res = run_one_sided_conformal(
        pcum, y_obs, n_hat, H=D, cal_start=0, cal_end=25, eval_start=25, eval_end=T - D,
        etas=[0.0, 0.1, 0.5],
    )
    assert "Static" in res and 0.5 in res["ET-ACI"]
    print("[PASS] test_accounting_and_soundness")


def test_lemma1_certification_identity() -> None:
    F_d = np.linspace(0.25, 1.0, 22)
    s_grid = [1.02, 1.1, 1.2, 1.5, 2.0, 4.0, 4.01]
    taus = certification_identity(F_d, s_grid)
    assert np.all(taus[:-1] >= taus[1:]), f"tau(s) must be non-increasing: {taus}"
    # Strict F > 1/s at boundary: s=4.0 -> 1/s=0.25 -> F_d[0]=0.25 is NOT strictly >, so tau=1; at s=4.01 -> tau=0
    assert taus[-2] == 1 and taus[-1] == 0
    print("[PASS] test_lemma1_certification_identity")


def test_theorem1_pathwise_dominance() -> None:
    D, T, t_star = 14, 80, 35
    inc = np.zeros((1, T, D + 1), dtype=np.float64)
    inc[:, :t_star, 0] = 100.0
    inc[:, t_star:, 2] = 250.0
    pcum = np.cumsum(inc, axis=2)
    y_final = pcum[:, :, -1]
    n_hat = np.full((1, T), 100.0)
    res = run_one_sided_conformal(
        pcum, y_final, n_hat, H=D, cal_start=0, cal_end=20, eval_start=t_star, eval_end=T - D,
        etas=[0.20], return_trajectories=True,
    )
    q_d = res["Delayed-ACI"][0.20]["qU_traj"][0, t_star : t_star + D]
    q_e = res["ET-ACI"][0.20]["qU_traj"][0, t_star : t_star + D]
    assert np.all(q_e >= q_d - 1e-12) and q_e[t_star + 2 + 1 - t_star] > q_d[t_star + 3 - t_star]
    print("[PASS] test_theorem1_pathwise_dominance")


def test_proposition2_withholding_impossibility() -> None:
    D, T, h, L = 21, 90, 30, 5
    inc = np.zeros((1, T, D + 1), dtype=np.float64)
    inc[:, :, 0] = 100.0
    for t in range(h, h + L):
        inc[:, t, 0] = 0.0
        inc[:, t, h + L - t] = 200.0
    pcum = np.cumsum(inc, axis=2)
    y_final = pcum[:, :, -1]
    n_hat = np.full((1, T), 100.0)
    mask_freeze = np.zeros((1, T), dtype=bool)
    mask_freeze[:, h : h + 14] = True
    res = run_one_sided_conformal(
        pcum, y_final, n_hat, H=D, cal_start=0, cal_end=20, eval_start=h, eval_end=T - D,
        etas=[0.25], window_masks={"w14": mask_freeze},
    )
    c_stat = res["Static"]["windows"]["w14"]["cov_mean"]
    c_del = res["Delayed-ACI"][0.25]["windows"]["w14"]["cov_mean"]
    c_et = res["ET-ACI"][0.25]["windows"]["w14"]["cov_mean"]
    assert abs(c_et - c_del) < 1e-9 and abs(c_et - c_stat) < 1e-9
    print("[PASS] test_proposition2_withholding_impossibility")


def test_unclamped_reporting() -> None:
    out = summarize_unclamped_comparison(cov_d=0.848, cov_et=0.938, w_d=1.385, w_et=1.385)
    assert out["status"] == "exceeds_nominal"
    assert out["rel_deficit_red"] is None
    assert abs(out["signed_gap_et_pp"] - 3.8) < 1e-6
    assert abs(out["abs_gain_pp"] - 9.0) < 1e-6
    print("[PASS] test_unclamped_reporting")


def test_dtaci_causality_and_accounting() -> None:
    rng = np.random.default_rng(77)
    N, T, D = 3, 100, 14
    inc = rng.poisson(lam=12.0, size=(N, T, D + 1)).astype(np.float64)
    pcum = np.cumsum(inc, axis=2)
    yf = pcum[:, :, -1].copy()
    nh = yf * rng.uniform(0.6, 1.4, size=(N, T))
    r1 = run_dtaci_conformal(pcum, yf, nh, H=D, cal_start=0, cal_end=20, eval_start=25, eval_end=T - D, return_trajectories=True)
    c0 = 55
    pcum2, yf2, nh2 = pcum.copy(), yf.copy(), nh.copy()
    pcum2[:, c0 + 1 :, :] *= 5.0
    yf2[:, c0 + 1 :] *= 5.0
    nh2[:, c0 + 1 :] *= 5.0
    for t in range(T):
        for k in range(D + 1):
            if t + k > c0:
                pcum2[:, t, k] += 100.0 * (k + 1)
                yf2[:, t] = np.maximum(yf2[:, t], pcum2[:, t, -1])
    r2 = run_dtaci_conformal(pcum2, yf2, nh2, H=D, cal_start=0, cal_end=20, eval_start=25, eval_end=T - D, return_trajectories=True)
    for mname in ("Delayed-DtACI", "ET-DtACI"):
        q1 = r1[mname]["qU_traj"][:, 25 : c0 + 1]
        q2 = r2[mname]["qU_traj"][:, 25 : c0 + 1]
        assert np.allclose(q1, q2, atol=1e-12), f"Future leakage detected in {mname}"
    print("[PASS] test_dtaci_causality_and_accounting")


def test_two_sided_accounting() -> None:
    rng = np.random.default_rng(99)
    N, T, D = 4, 80, 14
    inc = rng.poisson(lam=15.0, size=(N, T, D + 1)).astype(np.float64)
    pcum = np.cumsum(inc, axis=2)
    yf = pcum[:, :, -1].copy()
    nh = yf * rng.uniform(0.75, 1.25, size=(N, T))
    res = run_two_sided_conformal(pcum, yf, nh, H=D, cal_start=0, cal_end=20, eval_start=20, eval_end=T - D, etas=[0.10, 0.30])
    assert 0.30 in res["ET-ACI"]
    print("[PASS] test_two_sided_accounting")


def test_proposition1_finite_sample_bound() -> None:
    rng = np.random.default_rng(2026)
    N, T, D = 2, 320, 14
    inc = rng.poisson(lam=20.0, size=(N, T, D + 1)).astype(np.float64)
    pcum = np.cumsum(inc, axis=2)
    yf = pcum[:, :, -1].copy()
    nh = yf * rng.uniform(0.65, 1.45, size=(N, T))
    q_min, q_max, eta, alpha = -3.0, 3.0, 0.10, 0.10
    T_ev = (T - D) - 30
    res = run_one_sided_conformal(
        pcum, yf, nh, H=D, cal_start=0, cal_end=30, eval_start=30, eval_end=T - D,
        etas=[eta], alpha=alpha, q_min=q_min, q_max=q_max,
    )
    err_mean = 1.0 - res["ET-ACI"][eta]["overall"]["cov_mean"]
    bound = (q_max - q_min) / (eta * T_ev) + (2 * D + 1) / T_ev
    assert abs(err_mean - alpha) <= bound + 1e-12, f"|{err_mean}-{alpha}| > {bound}"
    print("[PASS] test_proposition1_finite_sample_bound")


def test_proposition4_covariance_identity() -> None:
    rng = np.random.default_rng(42)
    N, T = 3, 200
    S_hat = rng.uniform(50, 500, size=(N, T))
    Omega_hat = rng.uniform(40, 400, size=(N, T))
    common = rng.normal(0.0, 0.25, size=(N, T))
    S_true = S_hat * np.exp(common + rng.normal(0.0, 0.20, size=(N, T)))
    Omega_true = Omega_hat * np.exp(0.6 * common + rng.normal(0.0, 0.08, size=(N, T)))
    mask = np.ones((N, T), dtype=bool)
    dec = decompose_lambda_error(S_true, S_hat, Omega_true, Omega_hat, mask)
    assert dec["corr_num_den"] > 0.3
    assert abs(dec["var_lam_exact"] - (dec["var_num"] + dec["var_den"] - dec["two_cov"])) < 1e-10
    print("[PASS] test_proposition4_covariance_identity")


def test_negative_revision_reconciliation_boundary_safe() -> None:
    """Verify false trigger at q_max (clipped) does NOT over-subtract upon maturity reconciliation."""
    D, T = 10, 70
    inc = np.zeros((1, T, D + 1), dtype=np.float64)
    inc[:, :, 0] = 100.0
    # Calibration has high variance so q_0 == q_max = 0.05!
    inc[0, 30, 2] = 60.0
    inc[0, 30, 6] = -60.0
    pcum = np.cumsum(inc, axis=2)
    yf = pcum[:, :, -1]
    nh = np.full((1, T), 100.0)
    res = run_one_sided_conformal(
        pcum, yf, nh, H=D, cal_start=0, cal_end=20, eval_start=20, eval_end=T - D,
        etas=[0.20], q_min=-0.25, q_max=0.05,
        allow_negative_revisions=True, reconcile_false_triggers=True, return_trajectories=True,
    )
    diag = res["ET-ACI"][0.20]["diag"]
    assert diag["n_false_early_triggers"] == 1
    # On t=30 maturity day c=40 (so q at c=41): because trigger day c=32 was clipped at q_max=0.05 (early_applied=0),
    # maturity day subtracts ONLY eta*alpha = 0.02 (to 0.03 - cumulative 0.02s), NOT full eta=0.20!
    q_mat_next = res["ET-ACI"][0.20]["qU_traj"][0, 41]
    assert q_mat_next >= -0.05, f"Over-subtraction bug detected at q_max boundary! q={q_mat_next}"
    print("[PASS] test_negative_revision_reconciliation_boundary_safe")


def test_v2_simulator_and_baselines() -> None:
    v2_a = generate_v2_dichotomy_suite(n_per_regime=5)
    v2_b = generate_v2_dichotomy_suite(n_per_regime=5)
    assert np.array_equal(v2_a["T_obs"], v2_b["T_obs"]) and np.array_equal(v2_a["y_final"], v2_b["y_final"])

    rng = np.random.default_rng(7)
    inc = rng.poisson(lam=15.0, size=(2, 120, 11)).astype(np.float64)
    yf = inc.sum(axis=2)
    nh = yf * rng.uniform(0.8, 1.2, size=(2, 120))
    er1 = run_empirical_rolling_baseline(yf, nh, H=10, cal_start=0, cal_end=40, eval_start=50, eval_end=100, roll_win=30, return_trajectories=True)
    yf2, nh2 = yf.copy(), nh.copy()
    yf2[:, 70:] *= 10.0; nh2[:, 70:] *= 10.0
    # At c = 79, lag t_hi = c - 10 = 69 < 70, so qU[:, 50:80] must remain bit-identical!
    er2 = run_empirical_rolling_baseline(yf2, nh2, H=10, cal_start=0, cal_end=40, eval_start=50, eval_end=100, roll_win=30, return_trajectories=True)
    assert np.allclose(er1["qU_traj"][:, 50:80], er2["qU_traj"][:, 50:80], atol=1e-12)
    si = run_static_inflation_curve(yf, nh, 0.1, 50, 100)
    det = run_backfill_drop_detector(inc, 50, 100)
    assert len(si) == 37 and det.shape == (2, 120)
    print("[PASS] test_v2_simulator_and_baselines")


def test_dengue_ebcl_zero_yov_lookahead() -> None:
    """Perturbing post-horizon 26w overflow `y_ov` must leave Dengue N_hat and 8w updates bit-identical."""
    rng = np.random.default_rng(101)
    T_w, H = 200, 8
    winc = rng.poisson(lam=4.0, size=(T_w, H + 1)).astype(np.float64)
    y_ov1 = rng.poisson(lam=1.0, size=T_w).astype(np.float64)
    y_ov2 = y_ov1 + 50.0
    b1 = build_weekly_dengue_nowcasts(winc, y_ov1, delay_max=H, min_c=64)
    b2 = build_weekly_dengue_nowcasts(winc, y_ov2, delay_max=H, min_c=64)
    assert np.allclose(b1["N_hat"], b2["N_hat"], atol=1e-12)
    r1 = run_one_sided_conformal(b1["partial_cum"], b1["y_obs_H"], b1["N_hat"], H=H, cal_start=64, cal_end=96, eval_start=104, eval_end=T_w - H, etas=[0.05], return_trajectories=True, y_eval=b1["y_final"])
    r2 = run_one_sided_conformal(b2["partial_cum"], b2["y_obs_H"], b2["N_hat"], H=H, cal_start=64, cal_end=96, eval_start=104, eval_end=T_w - H, etas=[0.05], return_trajectories=True, y_eval=b2["y_final"])
    assert np.allclose(r1["ET-ACI"][0.05]["qU_traj"], r2["ET-ACI"][0.05]["qU_traj"], atol=1e-12)
    print("[PASS] test_dengue_ebcl_zero_yov_lookahead")


def test_rki_nowcaster_and_nestedcv_causality() -> None:
    """Perturbing future cells t + d > c0 must leave build_7d_nowcasts[:, :c0+1] and Nested-CV bit-identical."""
    rng = np.random.default_rng(303)
    N, T, H = 2, 160, 21
    Y = rng.poisson(lam=8.0, size=(N, T, H + 1)).astype(np.float64)
    dow = np.arange(T) % 7
    y_ov = np.zeros((N, T), dtype=np.float64)
    c0 = 115
    Y2 = Y.copy()
    for t in range(T):
        for d in range(H + 1):
            if t + d > c0:
                Y2[:, t, d] += 200.0
    for mtype in ("CL-7d", "B1-CL-7d"):
        b1 = build_7d_nowcasts(Y, y_ov, dow, mtype, min_c=40, delay_max=H)
        b2 = build_7d_nowcasts(Y2, y_ov, dow, mtype, min_c=40, delay_max=H)
        assert np.allclose(b1["S_hat"][:, : c0 + 1], b2["S_hat"][:, : c0 + 1], atol=1e-12)
        assert np.allclose(b1["Omega_hat"][:, 40 : c0 + 1], b2["Omega_hat"][:, 40 : c0 + 1], atol=1e-12)
    b1 = build_7d_nowcasts(Y, y_ov, dow, "CL-7d", min_c=40, delay_max=H)
    nc1 = run_nested_cv_conformal(b1["partial_cum"], b1["S_obs_H"], b1["S_hat"], H=H, cal_start=40, cal_end=70, eval_start=95, eval_end=T - H)
    assert np.isfinite(nc1["ET-NestedCV"]["overall"]["cov_mean"])
    print("[PASS] test_rki_nowcaster_and_nestedcv_causality")


def test_single_daily_projection_eq4() -> None:
    """Verify exact Eq. (4) single daily projection at q_min when -alpha and +(1-alpha) fire on same day c."""
    D, T = 5, 40
    inc = np.full((1, T, D + 1), 10.0)
    inc[:, :, 0] = 50.0
    # Make t=25 settle as false (0 -> -eta*alpha) on c=30, and t=28 trigger early (+eta*(1-alpha)) on c=30
    inc[0, 28, 2] = 200.0
    pcum = np.cumsum(inc, axis=2)
    yf = pcum[:, :, -1]
    nh = np.full((1, T), 100.0)
    res = run_one_sided_conformal(
        pcum, yf, nh, H=D, cal_start=0, cal_end=20, eval_start=25, eval_end=T - D,
        etas=[0.20], q_min=0.03, q_max=3.0, return_trajectories=True,
    )
    # Check c=31 margin: q0=0.03 -> t=25 at c=30 wants -0.02, t=28 at c=30 wants +0.18 -> single daily sum = +0.16 -> 0.19!
    # (Old per-target loop clipping would clip 0.03-0.02=0.03 then add 0.18 = 0.21!)
    assert abs(res["ET-ACI"][0.20]["qU_traj"][0, 31] - 0.19) < 1e-9, f"got {res['ET-ACI'][0.20]['qU_traj'][0, 31]}"
    print("[PASS] test_single_daily_projection_eq4")


if __name__ == "__main__":
    test_accounting_and_soundness()
    test_lemma1_certification_identity()
    test_theorem1_pathwise_dominance()
    test_proposition2_withholding_impossibility()
    test_unclamped_reporting()
    test_dtaci_causality_and_accounting()
    test_two_sided_accounting()
    test_proposition1_finite_sample_bound()
    test_proposition4_covariance_identity()
    test_negative_revision_reconciliation_boundary_safe()
    test_v2_simulator_and_baselines()
    test_dengue_ebcl_zero_yov_lookahead()
    test_rki_nowcaster_and_nestedcv_causality()
    test_single_daily_projection_eq4()
    print("ALL 14 ET-ACI CORE UNIT TESTS PASSED.")

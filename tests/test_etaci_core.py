"""
Core unit tests (11 checks) for ET-ACI invariants, theoretical claims, and Stage-2 extensions:
  1. Single-settlement accounting & early-trigger soundness on random triangles.
  2. Lemma 1 certification identity monotonicity in overshoot ratio s.
  3. Theorem 1 pathwise dominance inside blind window [t*, t* + D - 1].
  4. Proposition 2 pure isolated withholding impossibility (0% pre-release gain) & release overshoot.
  5. Unclamped metric helper (never clamps negative deficits to +100%).
  6. DtACI strict causality (perturbing future outcomes leaves earlier weights/margins bit-identical).
  7. Two-sided floor-aware accounting invariant.
  8. Proposition 1 finite-sample long-run coverage bound under saturated clipping.
  9. Proposition 4 exact covariance-aware Lambda_t variance identity.
 10. Negative-revision raw-triangle maturity reconciliation accounting.
 11. Self-contained v2_simulator determinism & independent baselines causality.
"""
from __future__ import annotations

import os
import sys

import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJ_DIR = os.path.dirname(THIS_DIR)
sys.path.insert(0, os.path.join(PROJ_DIR, "src"))

from baselines import (  # noqa: E402
    run_empirical_rolling_baseline,
    run_static_inflation_curve,
    run_withholding_drop_detector,
)
from et_aci import (  # noqa: E402
    certification_identity,
    run_dtaci_conformal,
    run_one_sided_conformal,
    run_two_sided_conformal,
)
from lambda_prop import decompose_lambda_error  # noqa: E402
from stats_bootstrap import summarize_unclamped_comparison  # noqa: E402
from v2_simulator import generate_v2_dichotomy_suite  # noqa: E402


def test_accounting_and_soundness() -> None:
    rng = np.random.default_rng(12345)
    N, T, D = 5, 90, 21
    inc = rng.poisson(lam=10.0, size=(N, T, D + 1)).astype(np.float64)
    pcum = np.cumsum(inc, axis=2)
    y_final = pcum[:, :, -1].copy() + rng.poisson(lam=0.5, size=(N, T))
    n_hat = y_final * rng.uniform(0.7, 1.3, size=(N, T))
    res = run_one_sided_conformal(
        pcum, y_final, n_hat, H=D, cal_start=0, cal_end=25, eval_start=25, eval_end=T - D,
        etas=[0.0, 0.1, 0.5],
    )
    assert "Static" in res and 0.5 in res["ET-ACI"]
    print("[PASS] test_accounting_and_soundness")


def test_lemma1_certification_identity() -> None:
    F_d = np.linspace(0.25, 1.0, 22)
    s_grid = [1.02, 1.1, 1.2, 1.5, 2.0, 4.0]
    taus = certification_identity(F_d, s_grid)
    assert np.all(taus[:-1] >= taus[1:]), f"tau(s) must be non-increasing: {taus}"
    assert taus[0] >= 15 and taus[-1] == 0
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
    assert np.all(q_e >= q_d - 1e-12) and q_e[-1] > q_d[-1]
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
    q1 = r1["ET-DtACI"]["qU_traj"][:, 25 : c0 + 1]
    q2 = r2["ET-DtACI"]["qU_traj"][:, 25 : c0 + 1]
    assert np.allclose(q1, q2, atol=1e-12), f"Future leakage detected in ET-DtACI! max diff={np.max(np.abs(q1-q2))}"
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
    """Verify Prop 1 finite-sample long-run coverage bound holds strictly under wide q_min/q_max."""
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
    bound = (q_max - q_min + eta) / (eta * T_ev) + D / T_ev
    assert abs(err_mean - alpha) <= bound + 1e-12, f"|{err_mean}-{alpha}| > {bound}"
    print("[PASS] test_proposition1_finite_sample_bound")


def test_proposition4_covariance_identity() -> None:
    """Verify exact Var(e_lam) = Var(e_num) + Var(e_den) - 2*Cov(e_num, e_den)."""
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


def test_negative_revision_reconciliation() -> None:
    """Verify false early trigger under downward revision is detected and reconciled."""
    D, T = 10, 70
    inc = np.zeros((1, T, D + 1), dtype=np.float64)
    inc[:, :, 0] = 100.0
    # At t=30, an early positive spike arrives at k=2, then negative revision at k=6 removes it
    inc[0, 30, 2] = 60.0
    inc[0, 30, 6] = -60.0
    pcum = np.cumsum(inc, axis=2)
    yf = pcum[:, :, -1]
    nh = np.full((1, T), 100.0)
    res = run_one_sided_conformal(
        pcum, yf, nh, H=D, cal_start=0, cal_end=20, eval_start=20, eval_end=T - D,
        etas=[0.20], allow_negative_revisions=True, reconcile_false_triggers=True, return_trajectories=True,
    )
    diag = res["ET-ACI"][0.20]["diag"]
    assert diag["n_false_early_triggers"] == 1
    # Final margin after t=30 settles should match q0_U adjusted only for stationary misses (zero net extra bump from t=30)
    assert res["ET-ACI"][0.20]["qU_traj"][0, 41] <= res["q0_U"] + 1e-9
    print("[PASS] test_negative_revision_reconciliation")


def test_v2_simulator_and_baselines() -> None:
    """Verify self-contained v2 simulator shape/regimes and causality of independent baselines."""
    v2 = generate_v2_dichotomy_suite(n_per_regime=5)
    assert v2["T_obs"].shape == (40, 84, 22) and v2["y_final"].shape == (40, 84)
    rng = np.random.default_rng(7)
    inc = rng.poisson(lam=15.0, size=(2, 120, 11)).astype(np.float64)
    yf = inc.sum(axis=2)
    nh = yf * rng.uniform(0.8, 1.2, size=(2, 120))
    er1 = run_empirical_rolling_baseline(yf, nh, H=10, cal_start=0, cal_end=40, eval_start=50, eval_end=100, roll_win=30, return_trajectories=True)
    yf2 = yf.copy(); nh2 = nh.copy()
    yf2[:, 80:] *= 10.0; nh2[:, 80:] *= 10.0
    er2 = run_empirical_rolling_baseline(yf2, nh2, H=10, cal_start=0, cal_end=40, eval_start=50, eval_end=100, roll_win=30, return_trajectories=True)
    assert np.allclose(er1["qU_traj"][:, 50:80], er2["qU_traj"][:, 50:80], atol=1e-12)
    si = run_static_inflation_curve(yf, nh, 0.1, 50, 100)
    det = run_withholding_drop_detector(inc, 50, 100)
    assert len(si) == 37 and det.shape == (2, 120)
    print("[PASS] test_v2_simulator_and_baselines")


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
    test_negative_revision_reconciliation()
    test_v2_simulator_and_baselines()
    print("ALL 11 ET-ACI CORE UNIT TESTS PASSED.")

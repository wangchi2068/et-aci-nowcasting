#!/usr/bin/env python3
"""
Verify contextual numeric claims, SHA-256 digests, zero NaN/Inf leaves in
evaluated metrics, table column consistency, math-mode hyphenation, LaTeX hygiene,
figures, tables, and BibTeX bijectivity in the ET-ACI manuscript.
"""
from __future__ import annotations

import glob
import json
import math
import os
import re
import sys

sys.dont_write_bytecode = True

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJ_DIR = os.path.dirname(CODE_DIR)
PAPER_DIR = os.path.join(PROJ_DIR, "paper")
RES_JSON = os.path.join(PROJ_DIR, "results", "etaci_formal_results.json")
MAN_JSON = os.path.join(PROJ_DIR, "data", "data_manifest.json")

checks: list[tuple[str, bool, str]] = []


def chk(name: str, ok: bool, detail: str = "") -> None:
    checks.append((name, bool(ok), detail))


def norm(s: str) -> str:
    s = s.replace("\\%", "%").replace("\\_", "_").replace("\\,", "").replace("~", " ").replace("{,}", ",")
    s = s.replace("\\texttt{", "").replace("\\textbf{", "").replace("\\emph{", "")
    s = s.replace("{", "").replace("}", "").replace("$", "").replace("\\ ", " ")
    return re.sub(r"\s+", " ", s)


def _find_non_finite(obj, path: str = "") -> list[str]:
    bad = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            bad.extend(_find_non_finite(v, f"{path}.{k}" if path else str(k)))
    elif isinstance(obj, list):
        for idx, v in enumerate(obj):
            bad.extend(_find_non_finite(v, f"{path}[{idx}]"))
    elif isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            bad.append(f"{path}={obj}")
    return bad


def main() -> None:
    d = json.load(open(RES_JSON, encoding="utf-8"))
    man = json.load(open(MAN_JSON, encoding="utf-8"))
    s1, s2, s3, s4 = d["suite1_rki"], d["suite2_external"], d["suite3_dichotomy"], d["suite4_stab_lambda"]

    secs = {}
    for fn in glob.glob(os.path.join(PAPER_DIR, "sections", "*.tex")):
        secs[os.path.basename(fn)[:-4]] = norm(open(fn, encoding="utf-8").read())
    tables_norm = {os.path.basename(fn)[:-4]: norm(open(fn, encoding="utf-8").read()) for fn in glob.glob(os.path.join(PAPER_DIR, "tables", "*.tex"))}

    # 1. Zero NaN/Inf in formal JSON
    bad_nf = _find_non_finite(d)
    chk("Zero NaN/Inf values in etaci_formal_results.json", len(bad_nf) == 0, str(bad_nf[:5]))

    # 2. Data & provenance SHA-256 digests + 18 unit tests
    for dkey in ("rki", "rki_raw", "pr_dengue", "v2", "b5_rki_de"):
        sha = man["datasets"][dkey]["sha256"]
        chk(f"SHA-256 {dkey} in declarations", sha in secs["declarations"], sha[:12])
    chk("18 unit tests in declarations", "18 unit tests" in secs["declarations"])
    chk("Funding statement in declarations", "no specific grant from any funding agency" in secs["declarations"])
    readme_txt = open(os.path.join(PROJ_DIR, "README.md"), encoding="utf-8").read()
    chk("README reports 18 unit tests and 28 BibTeX entries", ("18 unit tests" in readme_txt) and ("28 verified entries" in readme_txt))

    # 3. Suite 1: Contextual binding on 16 States CL-7d, Nested-CV, Del-PID, Real Delta/Omicron surge, Sensitivities
    r16 = s1["runs"]["All_16_States__CL-7d"]
    ov05 = r16["S_overall"]["fixed"]["eta_0.05"]
    w05 = r16["S_winter"]["fixed"]["eta_0.05"]
    nc_ov = r16["S_overall"]["nested_cv"]
    pid_win = r16["S_winter"]["pid_005"]
    chk(
        "Contextual: 16St overall ET-NestedCV vs Del-NestedCV Pinball & CI",
        bool(re.search(rf"ET-NestedCV.*?{nc_ov['et']['score']:.4f}.*?Delayed-NestedCV.*?{nc_ov['delayed']['score']:.4f}", secs["abstract"]))
        and f"{nc_ov['bb']['pinball_diff'][1]:+.4f}" in secs["abstract"]
        and f"{nc_ov['bb']['pinball_diff'][2]:+.4f}" in secs["abstract"],
    )
    er365 = s1["emp_roll_window_sweep_16st"]["w365"]["overall"]
    chk(
        "Contextual: Abstract reports Static, EmpRoll(365), and 80+d caveats",
        f"{r16['S_overall']['static']['score']:.4f}" in secs["abstract"]
        and f"{er365['score']:.4f}" in secs["abstract"]
        and "crosses zero" in secs["abstract"]
        and "80+d finalized truth" in secs["abstract"],
    )
    blk_s = s1["block_length_sensitivity_16st"]
    p28 = s1["paired_28d_cis_16st"]["overall"]
    chk(
        "Contextual: EmpRoll sweep, cal-year breakdown, block-length & paired 28d CIs in Table S2",
        f"{100*er365['cov']:.1f}%" in tables_norm["table_s2_twosided_sensitivity"]
        and f"{blk_s['block_168d']['etncv_minus_delncv']['pinball_diff'][1]:+.4f}" in tables_norm["table_s2_twosided_sensitivity"]
        and f"{p28['et_ncv_minus_emp60']['pinball_diff'][2]:+.4f}" in tables_norm["table_s2_twosided_sensitivity"]
        and f"{100*s1['calendar_year_breakdown_16st']['2021']['et_ncv']['cov']:.1f}" in tables_norm["table_s2_twosided_sensitivity"],
    )
    wci_str = re.escape(f"[{w05['bb']['width_diff'][1]:+.3f}, {w05['bb']['width_diff'][2]:+.3f}]")
    chk(
        "Contextual: 16St winter width 0.226 vs 0.343 & CI",
        bool(re.search(rf"{w05['width_et']:.3f} vs\. {w05['width_delayed']:.3f}.*?{wci_str}", secs["experiments"])),
    )
    chk(
        "Contextual: Delayed-PID winter width & Pinball",
        f"{pid_win['width']:.3f}" in secs["experiments"] and f"{pid_win['score']:.4f}" in secs["experiments"],
    )
    ep_omic = s1["real_episodes"]["nov_dec_2021_delta_omicron"]
    chk(
        "Contextual: Real Nov-Dec 2021 Delta/Omicron surge cov & Pinball",
        bool(re.search(rf"Delta/Omicron.*{100*ep_omic['et_05']['cov']:.1f}%.*{100*ep_omic['static']['cov']:.1f}%.*{ep_omic['et_01']['score']:.4f}", secs["abstract"])),
    )

    # 4. Suite 2: Dengue, ALL 6 Raw RKI panels, D=40, and NaN-free 80+d truth
    den = s2["pr_dengue"]
    den_main = den["ebcl_hyperparam_sensitivity"]["w070_k15_t52_main"]["dtaci_et_hi"]
    chk(
        "Contextual: PR Dengue High-Season ET-DtACI 86.8% vs Static 78.9% & sensitivity parity",
        bool(re.search(rf"ET-DtACI.*?{100*den['high_season']['dtaci']['cov_et']:.1f}% vs\. {100*den['high_season']['static']['cov']:.1f}% Static", secs["abstract"]))
        and abs(den_main["cov"] - den["high_season"]["dtaci"]["cov_et"]) < 1e-12
        and abs(den_main["pb"] - den["high_season"]["dtaci"]["score_et"]) < 1e-12,
    )
    raw16 = s2["raw_rki"]["all_panels"]["All_16_States__CL-7d"]
    chk(
        "Contextual: Full Raw RKI FTR & clean-vs-raw parity 95.22%",
        f"{100*raw16['eta05_diag']['false_trigger_rate']:.2f}%" in secs["experiments"]
        and f"{100*s2['raw_rki']['clean_vs_raw_trigger_parity']['exact_tau_match_rate']:.2f}%" in secs["experiments"],
    )
    v80 = s2["d40_and_80plus"]["d21_vs_80plus"]
    chk(
        "Contextual: NaN-free 80+d 1,095d ET 82.3% vs Delayed 84.4%",
        v80["n_valid_days"] == 1095
        and bool(re.search(rf"1,095 NaN-free days.*?80\+d finalized counts.*?ET {100*v80['et_05']['overall']['cov']:.1f}% vs\. Delayed {100*v80['delayed_05']['overall']['cov']:.1f}%", secs["experiments"])),
    )

    # 5. Suite 3 & 4: freeze5_pure r=0, freeze7 CI, detector ROC, companion eta_crit_ET, Prop 4->Remark
    chk(
        "Contextual: freeze5_pure r=0 + freeze7 CI [+0.006, +0.009]",
        "freeze5_pure" in secs["experiments"]
        and f"[{s3['rki_isolated']['freeze7']['eta05_pb_diff_clustered_ci'][1]:+.3f}, {s3['rki_isolated']['freeze7']['eta05_pb_diff_clustered_ci'][2]:+.3f}]" in secs["experiments"],
    )
    bw05 = s4["stability"]["series"]["CL-7d"]["bw_sensitivity"]["bw_0.05"]
    chk(
        "Contextual: Companion-matrix eta_crit_ET ~0.30 & m_eff 0.093",
        f"{bw05['m_lagD_eff']:.3f}" in secs["experiments"] and f"{bw05['eta_crit_et']:.2f}" in secs["abstract"],
    )
    rats = [v["var_num_over_var_lam"] for v in s4["lambda_decomp"].values()]
    corrs = [v["corr_num_den"] for v in s4["lambda_decomp"].values()]
    chk(
        "Contextual: Lambda table caption ratios & corr",
        f"{min(rats):.2f}" in tables_norm["table_4_lambda_decomp"] and f"{max(rats):.2f}" in tables_norm["table_4_lambda_decomp"]
        and f"{min(corrs):.2f}" in tables_norm["table_4_lambda_decomp"] and f"{max(corrs):.2f}" in tables_norm["table_4_lambda_decomp"],
    )

    # 6. Figures, table column-count validation, hygiene, zero '--' inside math mode, BibTeX bijectivity
    for fn in ("fig_01_pareto_rki_headline", "fig_02_shift_vs_withholding", "fig_03_stability_region", "fig_04_lambda_decomposition"):
        for ext in ("png", "pdf"):
            p = os.path.join(PAPER_DIR, "figures", f"{fn}.{ext}")
            chk(f"Figure {fn}.{ext} exists", os.path.exists(p) and os.path.getsize(p) > 5000)

    expected_tables = (
        "table_1_rki_main", "table_2_external_raw_d40", "table_3_dichotomy", "table_4_lambda_decomp",
        "table_s1_related_work", "table_s2_twosided_sensitivity", "table_s3_stability_grid",
        "table_s4_age_strata", "table_s5_retrospective_and_b5",
    )
    for tb in expected_tables:
        p = os.path.join(PAPER_DIR, "tables", f"{tb}.tex")
        ok_tab = os.path.exists(p) and os.path.getsize(p) > 300
        if ok_tab:
            txt = open(p, encoding="utf-8").read()
            m_col = re.search(r"\\begin\{tabular\}\{@\{\}([^@]+)@\{\}\}", txt)
            ncol = len(m_col.group(1)) if m_col else 0
            bad_rows = [
                ln for ln in txt.splitlines()
                if ln.strip().endswith("\\\\") and (len(re.findall(r"(?<!\\)&", ln)) + 1 != ncol)
            ]
            ok_tab = (ncol > 0) and (len(bad_rows) == 0)
            chk(f"Table {tb}.tex valid ({ncol} cols)", ok_tab, f"bad_rows={bad_rows[:2]}")
        else:
            chk(f"Table {tb}.tex exists", False, "missing")

    raw_files = glob.glob(os.path.join(PAPER_DIR, "sections", "*.tex")) + glob.glob(os.path.join(PAPER_DIR, "tables", "*.tex"))
    raw_all = "".join(open(f, encoding="utf-8").read() for f in raw_files)
    has_md_backtick = bool(re.search(r"(?<!\\)(?<!`)`(?!`)", raw_all))
    chk("No stray Markdown bold/backticks/legacy refs in LaTeX", ("**" not in raw_all) and (not has_md_backtick) and ("prop:lambda" not in raw_all) and ("rem:lambda-emp" not in raw_all))

    math_spans = re.findall(r"\$[^\$]+\$", raw_all)
    bad_math_dash = [m for m in math_spans if "--" in m]
    chk("Zero -- inside inline math $...$", len(bad_math_dash) == 0, str(bad_math_dash))

    bib_txt = open(os.path.join(PAPER_DIR, "references.bib"), encoding="utf-8").read()
    bib_keys = set(re.findall(r"@\w+\{([^,]+),", bib_txt))
    cited = set()
    for match in re.findall(r"\\cite[a-z]*\*?(?:\[[^\]]*\])*\{([^}]+)\}", raw_all):
        for k in match.split(","):
            cited.add(k.strip())
    missing = sorted(cited - bib_keys)
    uncited = sorted(bib_keys - cited)
    chk(f"BibTeX bijectivity ({len(bib_keys)} entries)", not missing and not uncited, f"missing={missing} uncited={uncited}")

    failed = [c for c in checks if not c[1]]
    for n, ok, det in checks:
        print(f"[{'OK' if ok else 'FAIL'}] {n}" + (f" :: {det}" if det else ""))
    print(f"\n{len(checks) - len(failed)}/{len(checks)} paper checks passed.")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()

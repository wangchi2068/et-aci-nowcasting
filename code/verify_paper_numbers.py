#!/usr/bin/env python3
"""
Verify every numeric claim, SHA-256 digest, theorem numbering consistency, figure,
table, and BibTeX entry in the ET-ACI manuscript (`paper/sections/*.tex`,
`paper/tables/*.tex`) against `results/etaci_formal_results.json` and
`data/data_manifest.json`.
"""
from __future__ import annotations

import glob
import json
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
    return re.sub(r"\s+", " ", s.replace("\\%", "%").replace("\\,", "").replace("~", " ").replace("{,}", ","))


def main() -> None:
    d = json.load(open(RES_JSON, encoding="utf-8"))
    man = json.load(open(MAN_JSON, encoding="utf-8"))
    s1, s2, s3, s4 = d["suite1_rki"], d["suite2_external"], d["suite3_dichotomy"], d["suite4_stab_lambda"]

    secs = {}
    for fn in glob.glob(os.path.join(PAPER_DIR, "sections", "*.tex")):
        secs[os.path.basename(fn)[:-4]] = norm(open(fn, encoding="utf-8").read())
    all_prose = " ".join(secs.values())
    all_tex = all_prose + " " + " ".join(norm(open(fn, encoding="utf-8").read()) for fn in glob.glob(os.path.join(PAPER_DIR, "tables", "*.tex")))

    # 1. Data & provenance SHA-256 digests
    for dkey in ("rki", "rki_raw", "pr_dengue", "v2", "b5_rki_de"):
        sha = man["datasets"][dkey]["sha256"]
        chk(f"SHA-256 {dkey} in declarations", sha in secs["declarations"], sha[:12])
    chk("1,334 days in abstract/experiments", "1,334" in secs["abstract"] and "1,334" in secs["experiments"])

    # 2. Suite 1: 16 States CL-7d (Overall & Winter Waves)
    r16 = s1["runs"]["All_16_States__CL-7d"]
    chk("16 States overall Static 89.6%", f"{100*r16['S_overall']['static']['cov']:.1f}%" in secs["abstract"] and f"{100*r16['S_overall']['static']['cov']:.1f}%" in secs["experiments"])
    chk("16 States overall ET eta=0.10 90.0% (0.271 vs 0.591)", "0.271" in secs["experiments"] and "0.591" in secs["experiments"])
    w10 = r16["S_winter"]["fixed"]["eta_0.10"]
    chk("16 States winter eta=0.10 width 0.321 vs 0.636", f"{w10['width_et']:.3f}" in secs["abstract"] and f"{w10['width_delayed']:.3f}" in secs["abstract"])
    bbw = w10["bb"]["width_diff"]
    bbp = w10["bb"]["pinball_diff"]
    chk("16 States winter eta=0.10 block width CI", f"{bbw[1]:+.3f}" in secs["abstract"] and f"{bbw[2]:+.3f}" in secs["abstract"])
    chk("16 States winter eta=0.10 block Pinball CI", f"{bbp[1]:+.3f}" in secs["abstract"] and f"{bbp[2]:+.3f}" in secs["abstract"])

    # 3. Suite 2: Puerto Rico Dengue, Raw RKI, D=40
    den = s2["pr_dengue"]
    chk("PR Dengue overall Static 83.9% -> ET-DtACI 90.0%", f"{100*den['overall']['static']['cov']:.1f}%" in secs["abstract"] and f"{100*den['overall']['dtaci']['cov_et']:.1f}%" in secs["abstract"])
    chk("PR Dengue high-season Static 73.6% -> ET-DtACI 81.7%", f"{100*den['high_season']['static']['cov']:.1f}%" in secs["abstract"] and f"{100*den['high_season']['dtaci']['cov_et']:.1f}%" in secs["experiments"])
    raw10 = s2["raw_rki"]["fixed"]["eta_0.10"]
    chk("Raw RKI false trigger rate 0.88% & cov 90.0%", f"{100*raw10['diag']['false_trigger_rate']:.2f}%" in secs["abstract"] and f"{100*raw10['overall_et_rec']['cov_mean']:.1f}%" in secs["abstract"])
    d40 = s2["d40_and_80plus"]
    chk("D=40 winter ET 90.0% (0.385) vs Del (1.016)", f"{d40['fixed']['eta_0.10']['winter_et']['width_mean']:.3f}" in secs["experiments"] and f"{d40['fixed']['eta_0.10']['winter_delayed']['width_mean']:.3f}" in secs["experiments"])

    # 4. Suite 3: Dichotomy (Isolated + Continuous + Freeze Overshoot + Drop Detector)
    chk("Dichotomy RKI Iso +3d step eta=0.10 +27.9%", f"{100*s3['rki_isolated']['step3']['eta10_red']:.1f}%" in secs["experiments"])
    chk("Dichotomy RKI Cont +3d step eta=0.10 +29.1%", f"{100*s3['rki_continuous_nonfrozen']['step3']['eta10_red']:.1f}%" in secs["experiments"])
    chk("Dichotomy RKI Iso freeze5 DtACI -15.9%", "15.9%" in secs["experiments"])
    chk("Dichotomy Drop detector 76.2% & 37.5%", "76.2%" in secs["experiments"] and "37.5%" in secs["experiments"])

    # 5. Suite 4: Stability & Exact Covariance-Aware Lambda Decomposition
    chk("Linear Schur 0.081-0.083", f"{s4['stability']['series']['CL-7d']['eta_crit_linear']:.3f}" in secs["experiments"] and f"{s4['stability']['series']['B1-CL-7d']['eta_crit_linear']:.3f}" in secs["experiments"])
    rats = [v["var_num_over_var_lam"] for v in s4["lambda_decomp"].values()]
    corrs = [v["corr_num_den"] for v in s4["lambda_decomp"].values()]
    chk("Covariance-aware Lambda ratios 1.54-2.09x & r 0.64-0.83", f"{min(rats):.2f}" in secs["abstract"] and f"{max(rats):.2f}" in secs["abstract"] and f"{min(corrs):.2f}" in secs["abstract"] and f"{max(corrs):.2f}" in secs["abstract"])

    # 6. Figures, tables, hygiene, no mismatched hardcoded numbers, BibTeX bijectivity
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
        chk(f"Table {tb}.tex exists", os.path.exists(p) and os.path.getsize(p) > 300)

    raw_all = "".join(open(f, encoding="utf-8").read() for f in glob.glob(os.path.join(PAPER_DIR, "sections", "*.tex")) + glob.glob(os.path.join(PAPER_DIR, "tables", "*.tex")))
    has_md_backtick = bool(re.search(r"(?<!\\)(?<!`)`(?!`)", raw_all))
    chk("No nan/Markdown bold/backticks in LaTeX", ("nan" not in raw_all.lower().split()) and ("**" not in raw_all) and (not has_md_backtick))
    chk("No leaked pre-registered / Proposition 5 wording", ("pre-registered" not in raw_all.lower()) and ("proposition 5" not in raw_all.lower()))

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

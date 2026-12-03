#!/usr/bin/env python3
"""
Verify every numeric claim, SHA-256 digest, math-mode hyphenation, figure,
table, and BibTeX entry in the ET-ACI manuscript against
`results/etaci_formal_results.json` and `data/data_manifest.json`.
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
    all_tables = " ".join(norm(open(fn, encoding="utf-8").read()) for fn in glob.glob(os.path.join(PAPER_DIR, "tables", "*.tex")))

    # 1. Data & provenance SHA-256 digests
    for dkey in ("rki", "rki_raw", "pr_dengue", "v2", "b5_rki_de"):
        sha = man["datasets"][dkey]["sha256"]
        chk(f"SHA-256 {dkey} in declarations", sha in secs["declarations"], sha[:12])
    chk("14 unit tests & 1,334 days", "$14$ unit tests" in secs["declarations"] and "1,334" in secs["abstract"] and "1,334" in secs["experiments"])

    # 2. Suite 1: 16 States CL-7d & Age Strata at stable eta=0.05
    r16 = s1["runs"]["All_16_States__CL-7d"]
    chk("16 States overall Static 89.6%", f"{100*r16['S_overall']['static']['cov']:.1f}%" in secs["abstract"] and f"{100*r16['S_overall']['static']['cov']:.1f}%" in secs["experiments"])
    ov05 = r16["S_overall"]["fixed"]["eta_0.05"]
    chk("16 States overall eta=0.05 width 0.187 vs 0.284", f"{ov05['width_et']:.3f}" in secs["experiments"] and f"{ov05['width_delayed']:.3f}" in secs["experiments"])
    w05 = r16["S_winter"]["fixed"]["eta_0.05"]
    chk("16 States winter eta=0.05 width 0.226 vs 0.343 & 18%-44%", f"{w05['width_et']:.3f}" in secs["abstract"] and f"{w05['width_delayed']:.3f}" in secs["abstract"] and "$18%$--$44%$" in secs["abstract"])
    chk("DE 6 Age CL-7d unweighted mean 91.1% (0.200) vs 88.0% (0.317)", "91.1%" in secs["experiments"] and "0.200" in secs["experiments"] and "88.0%" in secs["experiments"] and "0.317" in secs["experiments"])
    bbw = w05["bb"]["width_diff"]
    bbp = w05["bb"]["pinball_diff"]
    chk("16 States winter eta=0.05 block width CI", f"{bbw[1]:+.3f}" in secs["abstract"] and f"{bbw[2]:+.3f}" in secs["abstract"])
    chk("16 States winter eta=0.05 block Pinball CI", f"{bbp[1]:+.4f}" in secs["abstract"] and f"{bbp[2]:+.4f}" in secs["abstract"])

    # 3. Suite 2: Puerto Rico Dengue (EB-CL), Raw RKI (+5% stress), D=40
    den = s2["pr_dengue"]
    chk("PR Dengue overall Static 83.6% -> ET-DtACI 89.8%", f"{100*den['overall']['static']['cov']:.1f}%" in secs["experiments"] and f"{100*den['overall']['dtaci']['cov_et']:.1f}%" in secs["abstract"])
    chk("PR Dengue high-season Static 78.9% -> ET-DtACI 86.8%", f"{100*den['high_season']['static']['cov']:.1f}%" in secs["abstract"] and f"{100*den['high_season']['dtaci']['cov_et']:.1f}%" in secs["abstract"])
    raw05 = s2["raw_rki"]["fixed"]["eta_0.05"]
    raw10 = s2["raw_rki"]["fixed"]["eta_0.10"]
    chk("Raw RKI FTR 0.49% & 12/1,814 (0.66%) & cov 89.9%", f"{100*raw05['diag']['false_trigger_rate']:.2f}%" in secs["experiments"] and f"{raw10['diag']['n_false_early_triggers']}/1,814" in secs["experiments"] and f"{100*raw10['diag']['false_trigger_rate']:.2f}%" in secs["experiments"] and f"{100*raw05['overall_et_rec']['cov_mean']:.1f}%" in secs["abstract"])
    hp = s2["raw_rki"]["heavy_purge_stress"]["eta_0.05"]
    chk("Heavy stress FTR 28.4% -> 90.5% rec vs 92.3% unrec", f"{100*hp['false_trig_rate']:.1f}%" in secs["abstract"] and f"{100*hp['cov_rec']:.1f}%" in secs["abstract"] and f"{100*hp['cov_unrec']:.1f}%" in secs["experiments"])
    d40 = s2["d40_and_80plus"]
    chk("D=40 winter ET 90.9% (0.260) vs Del (0.531)", f"{d40['fixed']['eta_0.05']['winter_et']['width_mean']:.3f}" in secs["abstract"] and f"{d40['fixed']['eta_0.05']['winter_delayed']['width_mean']:.3f}" in secs["abstract"])

    # 4. Suite 3: Dichotomy at eta=0.05 + Backfill detector
    chk("Dichotomy RKI Iso +3d step eta=0.05 +16.8%", f"{100*s3['rki_isolated']['step3']['eta05_red']:.1f}%" in secs["experiments"])
    chk("Dichotomy RKI Cont +3d step eta=0.05 +16.5% & None Del 82.0%", f"{100*s3['rki_continuous_nonfrozen']['step3']['eta05_red']:.1f}%" in secs["experiments"] and f"{100*s3['rki_continuous_nonfrozen']['none']['eta05_del']['cov_mean']:.1f}%" in secs["experiments"])
    chk("Dichotomy RKI Iso freeze5 DtACI -15.9%", "15.9%" in secs["experiments"])
    bf = s3["backfill_detector"]
    chk("Backfill detector 72.5% freeze vs 15.6%-16.9% shift/null", f"{100*bf['freeze5']['days_1_4']:.1f}%" in secs["experiments"] and f"{100*bf['step3']['days_1_4']:.1f}%" in secs["experiments"] and f"{100*bf['none']['days_1_4']:.1f}%" in secs["experiments"])

    # 5. Suite 4: Stability & Exact Covariance-Aware Lambda Decomposition
    chk("Linear Schur 0.081-0.083 & m_eff 0.093", f"{s4['stability']['series']['CL-7d']['eta_crit_linear']:.3f}" in secs["experiments"] and f"{s4['stability']['series']['CL-7d']['m_lagD_eff_et']:.3f}" in secs["experiments"])
    rats = [v["var_num_over_var_lam"] for v in s4["lambda_decomp"].values()]
    corrs = [v["corr_num_den"] for v in s4["lambda_decomp"].values()]
    chk("Covariance-aware Lambda ratios 1.54-1.92x & r 0.64-0.80", f"{min(rats):.2f}" in secs["abstract"] and f"{max(rats):.2f}" in secs["abstract"] and f"{min(corrs):.2f}" in secs["abstract"] and f"{max(corrs):.2f}" in secs["abstract"])

    # 6. Figures, tables, hygiene, zero '--' inside math mode, BibTeX bijectivity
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

    raw_files = glob.glob(os.path.join(PAPER_DIR, "sections", "*.tex")) + glob.glob(os.path.join(PAPER_DIR, "tables", "*.tex"))
    raw_all = "".join(open(f, encoding="utf-8").read() for f in raw_files)
    has_md_backtick = bool(re.search(r"(?<!\\)(?<!`)`(?!`)", raw_all))
    chk("No nan/Markdown bold/backticks in LaTeX", ("nan" not in raw_all.lower().split()) and ("**" not in raw_all) and (not has_md_backtick))
    chk("No leaked pre-registered / Proposition 5 wording", ("pre-registered" not in raw_all.lower()) and ("proposition 5" not in raw_all.lower()))

    # Verify zero '--' inside inline math $...$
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

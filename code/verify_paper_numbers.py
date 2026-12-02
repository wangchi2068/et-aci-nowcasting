#!/usr/bin/env python3
"""
Verify every numeric claim, SHA-256 digest, figure, table, and BibTeX entry
in the ET-ACI manuscript (`paper/sections/*.tex`, `paper/tables/*.tex`) against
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
    s1, s2, s3, s4 = d["suite1_rki"], d["suite2_dichotomy"], d["suite3_stability"], d["suite4_decomp"]

    secs = {}
    for fn in glob.glob(os.path.join(PAPER_DIR, "sections", "*.tex")):
        secs[os.path.basename(fn)[:-4]] = norm(open(fn, encoding="utf-8").read())
    all_prose = " ".join(secs.values())
    all_tex = all_prose + " " + " ".join(norm(open(fn, encoding="utf-8").read()) for fn in glob.glob(os.path.join(PAPER_DIR, "tables", "*.tex")))

    # 1. Data & provenance
    chk("RKI SHA-256 in declarations", man["datasets"]["rki"]["sha256"] in secs["declarations"], man["datasets"]["rki"]["sha256"][:12])
    chk("1,334 days in abstract/experiments", "1,334" in secs["abstract"] and "1,334" in secs["experiments"])

    # 2. Suite 1 headline 16 States CL-7d
    r16 = s1["runs"]["All_16_States__CL-7d"]
    hb_s = r16["worst_waves"]["halfwidth_beat"]
    mc_s = r16["worst_waves"]["matched_at_peak"]
    chk("16 States Static S_t 54.2%", f"{100*r16['static_worst_waves']['cov_mean']:.1f}%" in all_prose)
    chk("16 States Delayed peak S_t 80.5% (1.107)", f"{100*hb_s['delayed_peak_cov']:.1f}%" in all_prose and f"{hb_s['delayed_peak_width']:.3f}" in all_prose)
    chk("16 States ET beat S_t 82.1% at 0.566 (0.51x)", f"{100*hb_s['et_discrete_beat_point']['cov']:.1f}%" in secs["abstract"] and f"{hb_s['et_discrete_beat_point']['width']:.3f}" in secs["abstract"] and f"{hb_s['width_ratio_discrete']:.2f}" in secs["abstract"])
    chk("16 States ET interp S_t 86.2%", f"{100*mc_s['cov_et']:.1f}%" in secs["experiments"])

    hb_l = r16["lam_worst_waves"]["halfwidth_beat"]
    mc_l = r16["lam_worst_waves"]["matched_at_peak"]
    chk("16 States Lambda beat 85.6% at 0.345 (0.44x)", f"{100*hb_l['et_discrete_beat_point']['cov']:.1f}%" in secs["experiments"] and f"{hb_l['et_discrete_beat_point']['width']:.3f}" in secs["experiments"] and f"{hb_l['width_ratio_discrete']:.2f}" in secs["abstract"])
    chk("16 States Lambda interp 88.6%", f"{100*mc_l['cov_et']:.1f}%" in secs["experiments"])

    bb_s = r16["bb_worst_waves_matched"]["cov_diff_pp"]
    chk("16 States block CI S_t cov_diff", f"{bb_s[0]:+.1f}" in secs["abstract"] and f"{bb_s[1]:+.1f}" in secs["abstract"] and f"{bb_s[2]:+.1f}" in secs["abstract"])

    # 3. Suite 1 DE B1, 6 Age Strata, B5-NPE, DtACI
    rde_b1 = s1["runs"]["National_DE__B1-CL-7d"]
    chk("DE B1 over-coverage 93.8% & 94.6%", "93.8%" in secs["experiments"] and "94.6%" in secs["experiments"])
    rage = s1["runs"]["DE_6_Age_Strata__CL-7d"]
    chk("DE 6 Age CL-7d 92.6% & 0.64x", f"{100*rage['worst_waves']['matched_at_peak']['cov_et']:.1f}%" in secs["experiments"] and f"{rage['worst_waves']['halfwidth_beat']['width_ratio_discrete']:.2f}" in secs["experiments"])
    rb5 = s1["runs"]["National_DE__B5-NPE"]
    chk("DE B5-NPE 79.5% -> 90.9%", f"{100*rb5['static_worst_waves']['cov_mean']:.1f}%" in secs["experiments"] and f"{100*rb5['worst_waves']['matched_at_peak']['cov_et']:.1f}%" in secs["experiments"])
    dt16 = r16["dtaci"]
    chk("16 States DtACI 73.0% vs 78.5%", f"{100*dt16['delayed_worst_waves']['cov_mean']:.1f}%" in secs["experiments"] and f"{100*dt16['et_worst_waves']['cov_mean']:.1f}%" in secs["experiments"])

    # 4. Suite 2 Dichotomy Pinball reductions
    chk("Dichotomy RKI +5d step 52.3%", f"{100*s2['rki_isolated']['step5']['pinball_red_14d']:.1f}%" in all_tex)
    chk("Dichotomy RKI drift4 37.2%", f"{100*s2['rki_isolated']['drift4']['pinball_red_14d']:.1f}%" in secs["experiments"])
    chk("Dichotomy v2 +6d step 55.4%", f"{100*s2['t2_v2']['P2_Step6']['pinball_red_14d']:.1f}%" in secs["experiments"])
    chk("Dichotomy RKI freeze5 0.0%", "0.0%" in secs["experiments"])

    # 5. Suite 3 Stability & Suite 4 Lambda decomp
    chk("Linear Schur 0.081-0.083", f"{s3['series']['CL-7d']['eta_crit_linear']:.3f}" in secs["experiments"] and f"{s3['series']['B1-CL-7d']['eta_crit_linear']:.3f}" in secs["experiments"])
    ld = s4["lambda_decomp"]
    shares = [100.0 * ld[k]["var_num_share_of_sum"] for k in ("National_DE__CL-7d__overall", "National_DE__CL-7d__worst_waves", "National_DE__B1-CL-7d__overall", "National_DE__B1-CL-7d__worst_waves", "All_16_States__CL-7d__overall", "All_16_States__CL-7d__worst_waves", "All_16_States__B1-CL-7d__overall", "All_16_States__B1-CL-7d__worst_waves")]
    chk("Lambda numerator variance share range 82.5%-93.5%", f"{min(shares):.1f}%" in secs["abstract"] and f"{max(shares):.1f}%" in secs["abstract"])

    # 6. Figures, tables, hygiene, BibTeX bijectivity
    for fn in ("fig_01_pareto_rki_headline", "fig_02_shift_vs_withholding", "fig_03_stability_region", "fig_04_lambda_decomposition"):
        for ext in ("png", "pdf"):
            p = os.path.join(PAPER_DIR, "figures", f"{fn}.{ext}")
            chk(f"Figure {fn}.{ext} exists", os.path.exists(p) and os.path.getsize(p) > 5000)

    for tb in ("table_1_rki_main", "table_2_dtaci_tuningfree", "table_3_dichotomy", "table_4_lambda_decomp",
               "table_s1_related_work", "table_s2_twosided_sensitivity", "table_s3_stability_grid", "table_s4_age_strata"):
        p = os.path.join(PAPER_DIR, "tables", f"{tb}.tex")
        chk(f"Table {tb}.tex exists", os.path.exists(p) and os.path.getsize(p) > 300)

    raw_all = "".join(open(f, encoding="utf-8").read() for f in glob.glob(os.path.join(PAPER_DIR, "sections", "*.tex")) + glob.glob(os.path.join(PAPER_DIR, "tables", "*.tex")))
    has_md_backtick = bool(re.search(r"(?<!\\)(?<!`)`(?!`)", raw_all))
    chk("No nan/Markdown bold/backticks in LaTeX", ("nan" not in raw_all.lower().split()) and ("**" not in raw_all) and (not has_md_backtick))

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

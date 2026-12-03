# ET-ACI for Real-Time Epidemic Nowcasting & Renewal-Ratio Uncertainty

Self-contained reproducible codebase and manuscript for:
**"Shift versus Withholding Anomalies in Real-Time Epidemic Surveillance: Early-Trigger Adaptive Conformal Inference with Monotone Partial Counts"**

## Core Thesis (Shift-vs-Withholding Dichotomy)
In right-truncated epidemiological reporting triangles, cumulative reported counts $y_{t,0} \le \dots \le y_{t,D} = N_t^{(D)}$ form a monotonically tightening lower bound on horizon-matured incidence $N_t^{(D)}$.
- **Shift anomalies** (delay steps, gradual drift, epidemic surges): partial counts keep arriving and trigger early certification $\tau_t^U = \min(\{d \le D : y_{t,d} > U_t\} \cup \{D\}) \ll D$, yielding blind-window pathwise dominance over non-updating control under isolated shifts (**Theorem 1**), redistributing linearized feedback weight off lag $D$ to shorter lags $k < D$ (**Proposition 3**, cutting margins by $18\%$--$46\%$ relative to Wait-$D$ at $\eta=0.05$), and preventing high-gain coverage collapse past $\eta \ge 0.20$ via bounded excursions (**Remark 1**).
- **Withholding anomalies** (reporting freezes / outages over $[h, h+L)$): monotone lower bounds stay silent before release (`0%` pre-release gain; $(W-L)/W$ causal ceiling for monotone triggers), while batched post-release updates overshoot nominal days afterward (**Proposition 2**). A weekday-aligned cross-lag backfill drop detector ($d \ge 4$) separates freezes (`72.5%`) from shift anomalies (`15.6%–17.5%`).
- **Covariance-aware $\Lambda_t$ decomposition** (**Remark 2**): $\mathrm{Var}(e_{\Lambda}) = \mathrm{Var}(e_{\mathrm{num}}) + \mathrm{Var}(e_{\mathrm{den}}) - 2\,\mathrm{Cov}(e_{\mathrm{num}}, e_{\mathrm{den}})$, where $\mathrm{Var}(e_{\mathrm{num}}) = 1.54$--$1.92\times\,\mathrm{Var}(e_{\Lambda})$ with positive correlation $r = 0.64$--$0.80$.

## Repository Layout
- `src/`:
  - `et_aci.py`: Core `Static`, `Delayed-ACI`, `ET-ACI` (single daily projection Eq. (4), `run_start` warm-up, boundary-safe `early_applied` negative-revision reconciliation, causal `y_final` vs `y_eval` separation), `Delayed-DtACI` / `ET-DtACI`, `Nested-CV`, and two-sided 90% engines.
  - `baselines.py`: Independent `Static+c`, `Empirical-Roll` non-conformal trailing residual quantiles, and `run_backfill_drop_detector`.
  - `rki_data.py`: Standalone loaders for preprocessed RKI ($D=21$ & $D=40$, $80{+}$d totals), raw signed-increment RKI, Puerto Rico Dengue ($D=8$w `EB-CL-weekly`, 8w causal updates, 26w finalized truth), and shock injectors.
  - `stats_bootstrap.py`: Unclamped signed metrics, uniform calendar-exogenous seasons (`15 Oct–15 Mar` RKI, `Aug–Dec` Dengue), block bootstrap, and 10-date clustered CIs.
  - `lambda_prop.py`: Renewal-ratio $\Lambda_t$ propagation and exact covariance-aware variance decomposition.
  - `v2_simulator.py`: Self-contained common-random-number generator for the 8 dichotomy benchmark regimes (MIT).
- `data/`: Self-contained SHA-256-verified archives (`rki_clean_triangles.npz`, `rki_raw_triangles.npz`, `pr_dengue_triangle.npz`, `v2_dichotomy_suite.npz`, `b5_rki_de_predictions.npz`, `b5_model_config.json`, `data_manifest.json`).
- `tests/test_etaci_core.py`: **18 unit tests** verifying accounting invariants, single daily projection, boundary-safe reconciliation, Proposition 1–3 & Remark 2 identities, causal invariance across Dengue `y_ov` / RKI / `DtACI` / `Nested-CV` / `Empirical-Roll`, and `v2_simulator` determinism.
- `experiments/run_all_experiments.py`: Regenerates `results/etaci_formal_results.json`, 9 LaTeX tables (`paper/tables/`), and 4 figures (`paper/figures/fig_01..04.{png,pdf}`).
- `paper/`: Full LaTeX manuscript (`paper.tex`, `paper.pdf`), standalone technical appendix (`supplementary.tex`, `supplementary.pdf`), `references.bib` (28 verified entries), and `theory_draft.md`.
- `code/verify_paper_numbers.py` & `reproduce.py`: One-command reproducibility and strict manuscript-vs-JSON consistency audit.

## License & Upstream Data Terms
All original source code in this repository (`src/`, `experiments/`, `code/`, `tests/`, `reproduce.py`, including `src/v2_simulator.py`) is licensed under the **MIT License** (see `LICENSE`). Redistributed benchmark archives under `data/` are independent data inputs governed by their respective upstream licenses:
- **German RKI COVID-19 hospitalizations** (`data/rki_clean_triangles.npz`, `data/rki_raw_triangles.npz`): derived from the public KITmetricslab `hospitalization-nowcast-hub` (RKI source data under **CC-BY-4.0**; hub preprocessing scripts under **MIT**).
- **Puerto Rico Dengue** (`data/pr_dengue_triangle.npz`): extracted from CRAN `NobBS::denguedat` (originally U.S. CDC public surveillance counts, packaged in `NobBS` under **GPL-3**). This data file is stored purely as a standalone static input under `data/` without linking GPL-3 code into the MIT-licensed Python codebase.

## One-Command Reproduction
```bash
pip install -r requirements-lock.txt   # or requirements.txt
python -B reproduce.py
```
To recompile PDFs (requires XeLaTeX + BibTeX):
```bash
cd paper
xelatex supplementary.tex && bibtex supplementary && xelatex supplementary.tex
xelatex paper.tex && bibtex paper && xelatex paper.tex
xelatex supplementary.tex && xelatex paper.tex
```

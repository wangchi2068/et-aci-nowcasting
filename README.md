# ET-ACI for Real-Time Epidemic Nowcasting & Renewal-Ratio Uncertainty

Self-contained reproducible codebase and manuscript for:
**"Shift versus Withholding Anomalies in Real-Time Epidemic Surveillance: Early-Trigger Adaptive Conformal Inference with Monotone Partial Counts"**

## Core Thesis (Shift-vs-Withholding Dichotomy)
In right-truncated epidemiological reporting triangles, cumulative reported counts $y_{t,0} \le y_{t,1} \le \dots \le y_{t,D} \le N_t$ provide a monotonically tightening lower bound on finalized incidence $N_t$.
- **Shift anomalies** (delay steps, gradual drift, epidemic surges): partial counts keep arriving and trigger early certification $\tau_t^U = \min(\{d \le D : y_{t,d} > U_t\} \cup \{D\}) \ll D$, yielding blind-window pathwise dominance over Wait-$D$ `Delayed-ACI` under isolated shifts (**Theorem 1**), maintaining narrower margins across practical step sizes, and preventing high-gain limit-cycle coverage collapse past the Kuruklis linear Schur limit (**Proposition 3** & **Remark 1**).
- **Withholding anomalies** (reporting freezes / outages over $[h, h+L)$): monotone lower bounds stay silent before release (`0%` pre-release gain; $(W-L)/W$ causal ceiling for monotone triggers), while batched post-release updates overshoot subsequent nominal days (**Proposition 2**).
- **Covariance-aware $\Lambda_t$ decomposition** (**Proposition 4**): $\mathrm{Var}(e_{\Lambda}) = \mathrm{Var}(e_{\mathrm{num}}) + \mathrm{Var}(e_{\mathrm{den}}) - 2\,\mathrm{Cov}(e_{\mathrm{num}}, e_{\mathrm{den}})$, where $\mathrm{Var}(e_{\mathrm{num}}) = 1.54$--$2.09\times\,\mathrm{Var}(e_{\Lambda})$ with positive correlation $r = 0.64$--$0.83$.

## Repository Layout
- `src/`:
  - `et_aci.py`: Core `Static`, `Delayed-ACI`, `ET-ACI` (with `run_start` warm-up and maturity reconciliation for raw negative revisions), `Delayed-DtACI` / `ET-DtACI`, `Nested-CV`, and two-sided 90% engines.
  - `baselines.py`: Independent `Static+c` constant-inflation curves, `Empirical-Roll` non-conformal rolling residual intervals, and causal lag-0 drop detector.
  - `rki_data.py`: Standalone loaders for preprocessed RKI ($D=21$ & $D=40$, $80{+}$d totals), raw signed-increment RKI, Puerto Rico Dengue ($D=8$w, 26w finalized totals), and causal chain-ladder nowcasters.
  - `stats_bootstrap.py`: Unclamped signed metrics, purely calendar-exogenous wave masks, 28-day/8-week block bootstrap, and 10-date clustered shock CIs.
  - `lambda_prop.py`: Renewal-ratio $\Lambda_t$ propagation and exact covariance-aware variance decomposition.
  - `v2_simulator.py`: Self-contained common-random-number generator for the 8 dichotomy benchmark regimes (MIT).
- `data/`: Self-contained SHA-256-verified archives (`rki_clean_triangles.npz`, `rki_raw_triangles.npz`, `pr_dengue_triangle.npz`, `v2_dichotomy_suite.npz`, `b5_rki_de_predictions.npz`, `b5_model_config.json`, `data_manifest.json`).
- `tests/test_etaci_core.py`: 11 unit tests verifying accounting soundness, Proposition 1 bound, Lemma 1, Theorem 1, Proposition 2, Proposition 4 covariance identity, raw negative-revision reconciliation, DtACI causality, and `v2_simulator`.
- `experiments/run_all_experiments.py`: Regenerates `results/etaci_formal_results.json`, 9 LaTeX tables (`paper/tables/`), and 4 figures (`paper/figures/fig_01..04.{png,pdf}`).
- `paper/`: Full LaTeX manuscript (`paper.tex`, `paper.pdf`), standalone technical appendix (`supplementary.tex`, `supplementary.pdf`), `references.bib`, and `theory_draft.md`.
- `code/verify_paper_numbers.py` & `reproduce.py`: One-command reproducibility and strict manuscript-vs-JSON consistency audit.

## One-Command Reproduction
```bash
pip install -r requirements.txt
python -B reproduce.py
```
To recompile PDFs (requires XeLaTeX + BibTeX):
```bash
cd paper
xelatex supplementary.tex && bibtex supplementary && xelatex supplementary.tex
xelatex paper.tex && bibtex paper && xelatex paper.tex
xelatex supplementary.tex && xelatex paper.tex
```

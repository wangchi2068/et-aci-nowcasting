# ET-ACI for Real-Time Epidemic Nowcasting & Renewal-Ratio Uncertainty

Self-contained reproducible codebase and manuscript for:
**"Shift versus Withholding Anomalies in Real-Time Epidemic Surveillance: Early-Trigger Adaptive Conformal Inference with Monotone Partial Counts"**

## Core Thesis (Shift-vs-Withholding Dichotomy)
In right-truncated epidemiological reporting triangles, cumulative reported counts $y_{t,0} \le y_{t,1} \le \dots \le y_{t,D} \le N_t$ provide a **monotonically tightening lower bound** on finalized incidence $N_t$.
- **Shift-type anomalies** (delay shifts, gradual drift, epidemic surges): partial counts keep arriving and push $y_{t,d} > U_t$ at certification stopping time $\tau_t^U = \min(\{d \le D : y_{t,d} > U_t\} \cup \{D\}) \ll D$, yielding blind-window pathwise dominance over Wait-$D$ `Delayed-ACI` (Halabi & Brandt, 2026) and relaxing the finite-amplitude feedback stability limit via state-dependent delay damping ($15\times$ past the linear Schur boundary).
- **Withholding-type anomalies** (holiday reporting freezes / outages over $[h, h+L)$): counts are suppressed until batch release on $h+L$, silencing the monotone lower bound before release and yielding a sharp impossibility boundary ($0\%$ gain for isolated withholding; $\le (W-L)/W$ when followed by persistent shift).

## Repository Layout
- `src/`:
  - `et_aci.py`: Core `Static`, `Delayed-ACI`, `ET-ACI`, parameter-free `Delayed-DtACI` / `ET-DtACI`, and two-sided 90% conformal engines with single-settlement accounting assertions.
  - `rki_data.py`: Standalone data loader (`data/rki_clean_triangles.npz`), weekday-stratified causal chain-ladder baselines (`CL-7d`, `B1-CL-7d`), and Shift/Withholding shock injectors.
  - `stats_bootstrap.py`: Unclamped signed nominal gaps, half-width beat ratios, and 28-day joint temporal+spatial block bootstrap.
  - `lambda_prop.py`: Renewal-ratio $\Lambda_t$ propagation and exact numerator-vs-denominator log-error decomposition.
- `data/`: Self-contained SHA-256-verified extracts (`rki_clean_triangles.npz`, `v2_dichotomy_suite.npz`, `b5_rki_de_predictions.npz`, `data_manifest.json`).
- `tests/test_etaci_core.py`: 7 unit tests verifying accounting invariants, Lemma 1, Theorem 2, Proposition 3, DtACI causality, and two-sided intervals.
- `experiments/run_all_experiments.py`: Regenerates `results/etaci_formal_results.json`, all 8 LaTeX tables (`paper/tables/`), and all 4 figures (`paper/figures/fig_01..04.{png,pdf}`).
- `paper/`: Full LaTeX manuscript (`paper.tex`, `paper.pdf`), standalone technical appendix (`supplementary.tex`, `supplementary.pdf`), `references.bib`, and `theory_draft.md`.
- `code/verify_paper_numbers.py`: Strict consistency verifier checking every quoted number, figure, table, SHA-256 digest, and BibTeX entry.
- `reproduce.py`: One-command reproducibility suite.

## One-Command Reproduction
```bash
pip install -r requirements.txt
python -B reproduce.py
```
To recompile PDFs (requires XeLaTeX + BibTeX):
```bash
cd paper
xelatex paper.tex && bibtex paper && xelatex paper.tex && xelatex paper.tex
xelatex supplementary.tex && xelatex supplementary.tex
```

# A2 presentation figures

Copy `make_ppt_figures_a2.py` to `scripts/a2/` in `SDSC4107-Group-project-A2`, then run from the repository root:

```bash
python -m scripts.a2.make_ppt_figures_a2
```

Requires only NumPy and Matplotlib. It reads frozen JSON/CSV results and writes PNG (300 dpi) and SVG files to `figures/ppt/`. Existing paper-style figures are untouched. No training or simulation runs.

| Output | Recommended use |
|---|---|
| `ppt_e2_core` | Main slide: comparable CVaR50 and CVaR99 on common-price excess loss, five-seed mean ± sample SD |
| `ppt_e2_call_spread` | Main slide: call-spread payoff plus the risk-neutral model hedge and original-policy stock hedge cross-sections at day 15, V=0.03. Policy bands use seeds 1–4 because seed 0's compact summary does not retain the full grid. |
| `ppt_e3_distribution` | Main slide: enlarged distribution evidence. Uses raw losses when provided; otherwise crops the table from the actual archived Figure 5 so the saved histogram occupies the slide. |
| `ppt_e3_summary` | Appendix or side panel: five-seed prices versus paper and average cost/mean-loss savings. |
| `ppt_e4_combined` | Main slide: three lines, theory, Black–Scholes and Heston. Each seed is normalized to its own price increment at the smallest epsilon; the legend reports per-seed OLS slope mean ± sample SD. |

## Original E2/E3 histogram variants

The repository intentionally omits pathwise `pnl.npz` archives. If you have those saved run folders locally (e.g., from Kaggle), run:

```bash
python -m scripts.a2.make_ppt_figures_a2 \
  --e2-dir /Users/wantwa/SDSC4107-Group-project-A2/results/e2/0/evaluation_1000000/\
  --e3-dir /Users/wantwa/SDSC4107-Group-project-A2/results/e3/0/independent_evaluation_diagonostics/
```

- E2 input: `metrics.json`, `pnl.npz` containing `terminal_loss_alpha50` and `terminal_loss_alpha99`.
- E3 input: `evaluation.json`, `pnl.npz` containing matched `terminal_loss` and `terminal_loss_simpler` arrays.
- Optional output: `ppt_fig06_e2_own_price`, `ppt_fig07_e2_common_q`, `ppt_fig05_e3` (all PNG and SVG). These use large labels, thicker lines, a common histogram bin grid, and the canonical 0.1–99.9 percentile display range. Prefer Figure 7 for the presentation; keep Figure 6 and the E3 own-price histogram for discussion as needed. The histogram inputs determine the seed; do not label a single-seed histogram as a five-seed average.

The summary charts and combined E4 plot were successfully generated using repository snapshots. The original raw histogram branches were not run on the original data because the raw path archives were not present.

## E4 normalization

Define Δp(ε) = pε − p0. If Δp(ε) ≈ C ε^(2/3), then

```
log[Δp(ε)/Δp(εmin)] ≈ (2/3) log(ε/εmin)
```

This removes the model-specific intercept and provides a meaningful common theoretical line. It does not change fitted slopes. It is a comparison of scaling, not absolute price increments.

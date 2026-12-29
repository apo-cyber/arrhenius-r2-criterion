# Simulation code for "What the Arrhenius-plot R-squared criterion does and does not establish in accelerated stability studies: precision of the activation energy, not confirmation of Arrhenius behaviour"

[![DOI](https://zenodo.org/badge/1367340138.svg)](https://doi.org/10.5281/zenodo.22726459)

Yasushi Arai, 2026. Companion code archive for the manuscript (under review).

Seven short, self-contained Python scripts (NumPy + SciPy; Matplotlib for the figures). No measured stability data are used;
every table and figure in the paper and its supplement is produced from the generating model described in the paper's Methods section,
which is the same first-order / modified-Arrhenius model as the public repository of Arai (2026)
(apo-cyber/bayesian-shelf-life-arrhenius, https://doi.org/10.5281/zenodo.20576829), re-implemented here independently.

## Versions

- **1.1.0** (revised manuscript). Table and figure numbers below are those of the revised manuscript.
  - *Correction, `r2_break.py`:* the lack-of-fit columns of the break table (Table 3 of the first version, now Table 4) are now the pooled-variance $F$ test. Up to 1.0.1 the script printed only the $\chi^2$ version, and the first version of the manuscript labelled those values as $F$. The random numbers are unchanged, so the pass rates, extrapolation errors and $\chi^2$ values are the same as in 1.0.1.
  - *Correction, `realtime_power.py` and `make_figures.py`:* when several batches are treated as replicates, the residual variance has $B(m-2)$ degrees of freedom ($m$ time points), not $Bm-2$. This changes the three-batch rows of Tables 2 and 3 and Figure S1 by at most two percentage points.
  - *New, `assumption_checks.py`:* excluded replicates, unequal assay noise, other error models and reaction orders, coverage of the lower bound (Tables S2 to S5 and values quoted in the text).
  - Figure labels were simplified. The title of this archive follows the revised title of the manuscript.
- **1.0.1** (2026-09-26). Figure 1 panel (c) title shortened, TIFF outputs flattened to RGB; numerical code and outputs unchanged.
- **1.0.0** (2026-09-12). First release, under the manuscript's earlier title "Does the Arrhenius-plot R-squared criterion detect non-Arrhenius behaviour in accelerated stability data?".

## What produces what

| Script | Paper | What it does |
|---|---|---|
| `r2_width.py` | Table 1, Figure 1 (incl. the one-sided $t$ lower bound); Sections 4.1/4.3 (within-range residual vs SE of $\ln\hat k$) | The identity $t^2 = R^2(n-2)/(1-R^2)$ → relative SE of $E_a$ → prediction SE of $\ln t_{90}$ at 25 °C (unweighted least squares); plus the maximum within-range residual of the $T^{\pm4}$ truths and the per-temperature SE of $\ln\hat k$ |
| `r2_arrhenius_sweep.py` | Sections 4.1–4.3 (design-space statements) | Pass rate of $R^2>0.95$ and lack-of-fit ($\chi^2$) rejection over $n_T\in\{3,4,5\}$, $n_{pts}\in\{3,4,6\}$, $\sigma\in\{0.01,0.02,0.05\}$ for Arrhenius / concave / convex truths; pass rate vs $E_a$; apparent $E_a$ |
| `robustness_checks.py` | Table S1; Sections 4.1–4.3 | Calibration anchors with matched pure-Arrhenius controls (A), $E_a$ levels (B), deviation size $n=\pm1,\pm2,\pm4$ (C), thresholds 0.90/0.95/0.99 (D), lack-of-fit $F$ vs $\chi^2$ (E), zero-/second-order truths (F), seed stability (G) |
| `r2_break.py` | Table 4 | Relations with two Arrhenius segments (break inside / below the accelerated range) with matched controls; lack-of-fit $F$ (as in the paper) and $\chi^2$ |
| `assumption_checks.py` | Tables S2 to S5; Sections 2.2 (coverage of the lower bound), 2.3 (log-scale test), 3.2, 4.1 to 4.4 and 4.6 | Replicates with rate estimates that are not positive (B), unequal assay noise and a Welch-type test (C, F), other error models and reaction orders (D, E), faster degradation (G), rate-scale and log-scale tests (H), single values quoted in the text (I, J) |
| `realtime_power.py` | Tables 2 and 3, Section 4.5 (batch variation), Section 5.3 (one-sided variant) | Probability that real-time data at 25 °C reject a claimed shelf life $X$ times the true value: duration, batches × replicates, batch-to-batch variation with three treatments of the batches (replicates / poolability test at $\alpha=0.25$ / batch as unit) |
| `make_figures.py` | Figures 1, 2 and S1 | Imports `robustness_checks` and `realtime_power`; writes PNG (draft), PDF (vector, submission) and TIFF 600 dpi (RGB, LZW) |

Each script prints its tables to stdout; the `.txt` files in `output/` are the runs used for the paper (seeds are fixed in the scripts).
Script docstrings and printed table headers are in Japanese (the working language of the project); column meanings are given in this README and in the paper.

## Run

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
./run_all.sh            # about 1 min; writes output/*.txt and figures/*
```

Tested with Python 3.12, NumPy 2.4, SciPy 1.17, Matplotlib 3.10. Monte Carlo sizes: 4,000 replicates per design point (pass rates), 20,000 (real-time power), 40,000 to 200,000 (`assumption_checks.py`). With 4,000 replicates the standard error of a pass rate is at most 0.8 percentage points, slightly more where replicates are excluded.

## Model in one paragraph

$\ln(C/C_0) = -k(T)\,t + \varepsilon$, $\varepsilon\sim N(0,\sigma^2)$; $\ln k(T) = \ln A - E_a/(RT) + n\ln(T/313.15\,\mathrm{K})$ with $n=0$ (Arrhenius), $n>0$ concave, $n<0$ convex; $E_a=80$ kJ/mol unless varied; all forms share $k$ at 25 °C (true $t_{90}=61.6$ months) unless the calibration anchor is varied. Per temperature: ordinary least squares on content–time → $\hat k$; Arrhenius plot: unweighted least squares of $\ln\hat k$ on $1/T$ → $R^2$. Real-time: ICH long-term schedule {0,3,6,9,12,18,24,36} months at 25 °C, $B$ batches, $r$ replicate assays, two-sided $t$-test of $\hat k_{25}$ against the claimed rate $k_{25}/X$.

## Licence and citation

Code: MIT (see `LICENSE`). Please cite the paper (reference to be added on publication) and this archive: concept DOI https://doi.org/10.5281/zenodo.22726459 (all versions; v1.0.0: https://doi.org/10.5281/zenodo.22726460; v1.0.1: https://doi.org/10.5281/zenodo.22969995). See `CITATION.cff`.

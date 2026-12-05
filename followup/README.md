# Follow-up analyses (December 2026)

These analyses revisit the submitted width model (`src/s7_final_model.py`) after the challenge. They use the same
feature table, the same +14-bin thermal shift, the same leave-one-track-out folds and the same sample weights.
Track 21 (200 W) stays the held-out test track, and every setting is chosen on the three training tracks. With
seed 0 the code reproduces the submitted scorecard exactly: width MAE 96.7 µm, scale factor 2.6, CRPS 85.1 µm.

## How to run

```bash
pip install scikit-learn                      # xgboost is optional
python run_pipeline.py                        # once, to build cache/dataset_with_z.csv
python followup/run_followup.py               # a few minutes on a multi-core machine
python followup/make_followup_figures.py
```

Numbers go to `followup/results/followup_results.json` (per-seed interval scores in `intervals_by_seed.csv`,
correlations in `feature_correlations.csv`). Figures go to `followup/figures/`. All MAE and CRPS values are in µm.

## 1. Sensitivity to the random seed

The trees subsample 90% of rows and columns, so every run depends on its seed. Over ten seeds the Track 21 width
MAE of the submitted configuration ranges from 84 to 123 µm, with a mean of 104 µm. The submitted run is seed 0
(97 µm). XGBoost with the settings of `src/s8_xgboost_compare.py` ranges from 79 to 137 µm (mean 107 µm, version
3.2.0). The two implementations therefore tie on the test track, and the custom model keeps the lower error on the
training folds (mean LOTO MAE 178 µm against 217 µm). Differences of less than about 20 µm between configurations
on Track 21 are within this spread.

![Seed spread and interval calibration](figures/fig_f1_seeds_and_intervals.png)

## 2. Sharper intervals with conformalized quantile regression

The submitted model multiplies its quantile half-widths by one scale factor chosen on the training folds.
Conformalized quantile regression (CQR; Romano, Patterson and Candès, NeurIPS 2019) adds a margin to each interval.
The margin is the conformal quantile of the scores max(q_lo − y, y − q_hi) from the out-of-fold predictions of the
training tracks. Both rules use training-track errors only.

| Track 21, mean over 10 seeds | CRPS | 90% coverage | 50% coverage | median 90% width |
|---|---|---|---|---|
| Raw quantiles | 67 | 0.86 | 0.52 | 405 |
| Scale factor (submitted) | 86 | 1.00 | 0.83 | 932 |
| CQR | 80 | 1.00 | 0.85 | 809 |

CQR gives a lower CRPS in 9 of the 10 seeds and a narrower 90% interval in all 10, about 13% narrower on average,
at the same coverage. On the held-out training tracks, each calibrated on the other two, both rules reach a similar
CRPS (Track 10: 76 and 76; Track 14: 86 and 87). CQR covers Track 10 better (0.98 against 0.89) and gives narrower
intervals on Track 14. Neither rule covers Track 8, since 400 W lies above both of its calibration tracks. The raw
quantiles score the lowest CRPS on Track 21, and they cover only 13% and 68% of the held-out widths on Tracks 8 and
10, so they are unsafe at a new power. The conformal guarantee assumes exchangeable errors, which does not hold
across laser powers, so coverage at 200 W is an empirical result.

## 3. Which inputs the model uses

| Inputs (point model, 10 seeds) | Track 21 MAE, mean (range) | Mean LOTO MAE |
|---|---|---|
| All inputs (77) | 104 (84–123) | 178 |
| Thermal + power (70) | 100 (86–137) | 178 |
| Thermal only (69) | 112 (92–130) | 185 |
| Laser power only (1) | 124 (121–127) | 172 |
| SEM + power (8) | 127 (124–132) | 184 |
| SEM only (7) | 163 (159–170) | 210 |

The thermal inputs carry the extrapolation to 200 W, and adding the SEM texture to thermal and power does not lower
the error. Laser power alone reaches 124 µm, because a tree model that sees only the power predicts roughly the
width of the nearest training track (300 W). The thermal inputs move the prediction about 20 µm closer to the
measured 200 W widths.

Grouped permutation importance shuffles a whole feature family inside the held-out track. For every family, on
Track 21 and on the training folds, the width MAE changes by less than 3 µm in all ten seeds. The model therefore
uses its inputs to set the width level of each track, and no input family carries a measurable local signal. This
agrees with the low blocked-CV correlation (about 0.1) in `docs/FINAL_REPORT.md`.

LASSO with the penalty chosen on the training folds (alpha = 100 on standardized inputs) keeps between 0 and 3 of
the 77 inputs per fit and no input in all four fits. Its picks are melt-pool area (1400 and 1800 counts), peak
intensity, pool asymmetry and power. Many inputs are near-copies of the power level, so the selection changes from
fold to fold.

![Inputs: one data source at a time and grouped permutation importance](figures/fig_f2_inputs.png)

## 4. Linear and kernel models

| Model (setting chosen on the training folds) | LOTO MAE (8 / 10 / 14) | Mean | Track 21 |
|---|---|---|---|
| Training-mean baseline | 346 / 144 / 211 | 234 | 257 |
| Ridge, alpha = 30000 | 327 / 170 / 120 | 206 | 111 |
| LASSO, alpha = 100 | 346 / 143 / 109 | 200 | 157 |
| Support vector regression, RBF, C = 30 | 216 / 154 / 148 | 173 | 196 |
| Gaussian process, RBF + white noise | 346 / 112 / 170 | 210 | 249 |
| Gradient boosting as submitted, 10-seed mean | 306 / 113 / 115 | 178 | 104 |

Support vector regression has the best error on the 400 W fold and drifts toward the training mean at 200 W. The
Gaussian process does the same, and its 90% intervals cover 76% of Track 21 (CRPS 136 µm after the submitted scaling
rule). A heavily penalized ridge reaches 111 µm on Track 21. This result is fragile: the next penalty on the grid has
the same fold error and gives 168 µm, and weak penalties (alpha = 1 to 10) give 334 to 413 µm, in line with the
collapse reported in the original comparison. Gradient boosting remains the most reliable choice at 200 W.

## 5. Power level and local signal in the data

Of the 77 inputs, 32 have |r| ≥ 0.6 with width when all tracks are pooled. Inside the training tracks the largest
mean |r| among them is 0.20. Melt-pool area above 1400 counts, the strongest input, has r = 0.81 pooled and |r| = 0.18
inside a track. The scatter plots show the same picture: each track forms its own cloud, and the clouds line up with
laser power.

![Inputs against width](figures/fig_f3_scatter.png)

![Level signal against local signal for every input](figures/fig_f4_level_vs_local.png)

## 6. Thermal shift check

`s7_final_model.py` drops unlabeled bins and then shifts the thermal columns by 14 rows. Where bins are missing,
14 rows span more than 14 bins. This affects 3.8% of the rows on Track 8 and 2.9% on Track 10 (lags of up to
24 bins) and no rows on Tracks 14 and 21. Shifting on the full 400-bin grid first gives a Track 21 MAE of 101 µm
(78–121) against 104 µm (84–123) as submitted, which is within the seed spread. The submitted code is unchanged.

## Files

| File | Content |
|---|---|
| `run_followup.py` | All analyses above; imports `load()` from `src/s7_final_model.py` and the model from `src/np_models.py` |
| `make_followup_figures.py` | The four figures |
| `results/followup_results.json` | Every number quoted here, with per-seed values |
| `results/intervals_by_seed.csv` | Interval scores per seed, held-out track and rule |
| `results/feature_correlations.csv` | Pooled and within-track correlation of each input with width |

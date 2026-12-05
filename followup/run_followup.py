"""Follow-up analyses of the final width model (src/s7_final_model.py).

Five questions about the submitted model, answered on the same table, thermal alignment, folds and sample
weights as the submission:
 1. How much does the Track 21 result depend on the random seed of the subsampled trees? (10 seeds)
 2. Can the intervals be sharper at the same coverage? The submitted scale factor is compared with
    conformalized quantile regression (CQR). Both are calibrated on out-of-fold errors of the training tracks.
 3. Which inputs does the model use? One data source at a time, grouped permutation importance, LASSO stability.
 4. Do linear or kernel models extrapolate better to 200 W? Ridge, support vector regression, Gaussian process.
 5. How does each input relate to width across tracks (power level) and inside a track (local variation)?
A last check compares the +14-bin thermal shift as implemented (by row, after unlabeled rows are dropped)
with a shift by position on the full 400-bin grid.

Run from the repository root after the pipeline has written cache/dataset_with_z.csv:
    python followup/run_followup.py            # about 10 minutes on a multi-core machine
    python followup/make_followup_figures.py
Needs scikit-learn (joblib comes with it). XGBoost is optional; without it the XGBoost seed check is skipped.
Writes followup/results/followup_results.json and followup/results/feature_correlations.csv.
"""
import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from joblib import Parallel, delayed
from sklearn.compose import TransformedTargetRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, DotProduct, WhiteKernel
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
os.environ['PYTHONPATH'] = os.pathsep.join([str(ROOT / 'src'), os.environ.get('PYTHONPATH', '')])  # for the worker processes
from fmrg_paths import TEST_TRACK, TRAIN_TRACKS  # noqa: E402
from np_models import HistGBM, coverage, crps_from_quantiles, mae  # noqa: E402
from s7_final_model import QS, load  # noqa: E402  (same table, +14 thermal shift and label columns)

warnings.filterwarnings('ignore')
OUT = Path(__file__).resolve().parent / 'results'
OUT.mkdir(parents=True, exist_ok=True)
SEEDS = list(range(10))
S_GRID = np.arange(0.6, 3.0001, 0.05)
HELD = TRAIN_TRACKS + [TEST_TRACK]
T0 = time.time()


def log(*a):
    print(f'[{time.time() - T0:6.0f} s]', *a, flush=True)


# ------------------------------------------------------------------ data (identical to s7_final_model.py)
D, COLS = load()
X = D[COLS].values.astype(float)
Y = D['w_ens'].values.astype(float)
G = D['track'].values
WGT = np.clip(D['valid_frac'].values, 0.05, None) / (1 + np.nan_to_num(D['w_spread'].values, nan=30) / 30.0)
SPLITS = {h: (np.isin(G, [t for t in TRAIN_TRACKS if t != h]), G == h) for h in TRAIN_TRACKS}
SPLITS[TEST_TRACK] = (np.isin(G, TRAIN_TRACKS), G == TEST_TRACK)


def family(c):
    """Descriptor family of an input, used for grouped importance."""
    if c == 'power':
        return 'laser power'
    if c.startswith('sem_'):
        return 'SEM texture'
    b = c[3:].replace('_m5', '').replace('_s5', '')
    if b.startswith('t_'):
        return 'intensity'
    if b.startswith('a'):
        return 'melt-pool area'
    if b.startswith('tail'):
        return 'cooling tail'
    return 'shape and centroid'


FAMILIES = {f: [i for i, c in enumerate(COLS) if family(c) == f] for f in sorted({family(c) for c in COLS})}
SOURCES = {'all inputs (77)': COLS,
           'thermal only (69)': [c for c in COLS if c.startswith('th_')],
           'thermal + power (70)': [c for c in COLS if c.startswith('th_') or c == 'power'],
           'SEM only (7)': [c for c in COLS if c.startswith('sem_')],
           'SEM + power (8)': [c for c in COLS if c.startswith('sem_') or c == 'power'],
           'laser power only (1)': ['power']}
log('data', X.shape, {int(t): int((G == t).sum()) for t in HELD})


def summary(v):
    v = np.asarray(v, float)
    return {'mean': float(v.mean()), 'min': float(v.min()), 'max': float(v.max()), 'all': [round(float(x), 2) for x in v]}


# ------------------------------------------------------------------ 1. the submitted model, ten seeds
def fit_full(seed, h):
    """Point + five quantile models exactly as in s7 (seed changes row/column subsampling only),
    plus grouped permutation importance of the point model on the held-out track."""
    tr, te = SPLITS[h]
    gw = HistGBM(n_trees=150, lr=0.08, depth=3, seed=seed).fit(X[tr], Y[tr], sample_weight=WGT[tr])
    p = gw.predict(X[te])
    Q = np.sort(np.stack([HistGBM(n_trees=100, lr=0.08, depth=3, loss='pinball', q=q, seed=seed)
                          .fit(X[tr], Y[tr]).predict(X[te]) for q in QS]), axis=0)
    Q = Q + (p - Q[2])[None, :]
    rng = np.random.default_rng(1000 * seed + h)
    base = mae(Y[te], p)
    perm = {}
    for f, idx in FAMILIES.items():
        reps = []
        for _ in range(5):
            Xp = X[te].copy()
            Xp[:, idx] = Xp[rng.permutation(len(Xp))][:, idx]      # shuffle the whole family together
            reps.append(mae(Y[te], gw.predict(Xp)) - base)
        perm[f] = float(np.mean(reps))
    return seed, h, p, Q, perm


def fit_point(seed, h, cols):
    tr, te = SPLITS[h]
    idx = [COLS.index(c) for c in cols]
    if len(idx) < 3:
        idx = idx * 3      # the trees sample at least 3 columns; copies of one column add no information
    g = HistGBM(n_trees=150, lr=0.08, depth=3, seed=seed).fit(X[tr][:, idx], Y[tr], sample_weight=WGT[tr])
    return float(mae(Y[te], g.predict(X[te][:, idx])))


jobs = Parallel(n_jobs=-1)(delayed(fit_full)(s, h) for s in SEEDS for h in HELD)
RUN = {(s, h): (p, Q, perm) for s, h, p, Q, perm in jobs}
log('fitted', len(RUN), 'seed x track models')


def scaled(Q, p, s):
    return p[None, :] + (Q - p[None, :]) * s


def metrics(y, Q):
    return {'mae': float(mae(y, Q[2])), 'crps': float(crps_from_quantiles(y, Q, QS)),
            'cov90': float(coverage(y, Q[0], Q[4])), 'cov50': float(coverage(y, Q[1], Q[3])),
            'width90_median': float(np.median(Q[4] - Q[0]))}


def choose_s(seed, calib):
    """Submitted rule: smallest mean CRPS over the calibration tracks with mean 90% coverage >= 0.88.
    If no scale on the grid reaches 0.88, the largest scale is used (flagged)."""
    best = None
    for s in S_GRID:
        cr = np.mean([crps_from_quantiles(Y[G == h], scaled(RUN[seed, h][1], RUN[seed, h][0], s), QS) for h in calib])
        cv = np.mean([coverage(Y[G == h], *scaled(RUN[seed, h][1], RUN[seed, h][0], s)[[0, 4]]) for h in calib])
        if cv >= 0.88 and (best is None or cr < best[1]):
            best = (float(s), float(cr))
    return (round(best[0], 2), True) if best else (round(float(S_GRID[-1]), 2), False)


def cqr(seed, calib, Q):
    """Conformalized quantile regression: widen (or narrow) each interval by a margin taken from the
    conformity scores max(lo - y, y - hi) of the out-of-fold predictions on the calibration tracks."""
    y = np.concatenate([Y[G == h] for h in calib])
    Qc = np.concatenate([RUN[seed, h][1] for h in calib], axis=1)
    out = Q.copy()
    for lo, hi, alpha in [(0, 4, 0.10), (1, 3, 0.50)]:
        e = np.maximum(Qc[lo] - y, y - Qc[hi])
        n = len(e)
        m = float(np.quantile(e, min(1.0, np.ceil((n + 1) * (1 - alpha)) / n), method='higher'))
        out[lo] -= m
        out[hi] += m
    return np.sort(out, axis=0)


seed_rows, interval_rows = [], []
for s in SEEDS:
    fold_mae = {h: float(mae(Y[G == h], RUN[s, h][0])) for h in HELD}
    seed_rows.append({'seed': s, **{f'mae_{h}': v for h, v in fold_mae.items()},
                      'loto_mean_mae': float(np.mean([fold_mae[h] for h in TRAIN_TRACKS]))})
    # each held-out track is calibrated only on the other training tracks (for 21: all three)
    for h in HELD:
        calib = [t for t in TRAIN_TRACKS if t != h]
        p, Q = RUN[s, h][0], RUN[s, h][1]
        s_star, reached = choose_s(s, calib)
        for method, Qm in [('raw quantiles', Q), ('scale factor', scaled(Q, p, s_star)), ('CQR', cqr(s, calib, Q))]:
            interval_rows.append({'seed': s, 'held': h, 'method': method, 's_star': s_star if method == 'scale factor' else None,
                                  's_reached_088': reached if method == 'scale factor' else None, **metrics(Y[G == h], Qm)})
SEED_DF, INT_DF = pd.DataFrame(seed_rows), pd.DataFrame(interval_rows)

ref = INT_DF[(INT_DF.seed == 0) & (INT_DF.held == TEST_TRACK)].set_index('method')
reference_seed0 = {'t21_mae': float(SEED_DF.loc[0, f'mae_{TEST_TRACK}']), 'loto_mean_mae': float(SEED_DF.loc[0, 'loto_mean_mae']),
                   'scale_factor': float(ref.loc['scale factor', 's_star']),
                   't21_scale_factor': ref.loc['scale factor', ['crps', 'cov90', 'cov50', 'width90_median']].astype(float).to_dict()}
log('seed 0 reproduces the submission:', {k: (round(v, 2) if isinstance(v, float) else v) for k, v in reference_seed0.items()})

intervals = {}
for h in HELD:
    intervals[str(h)] = {}
    for method in ['raw quantiles', 'scale factor', 'CQR']:
        sub = INT_DF[(INT_DF.held == h) & (INT_DF.method == method)]
        intervals[str(h)][method] = {k: summary(sub[k]) for k in ['crps', 'cov90', 'cov50', 'width90_median']}
        if method == 'scale factor':
            intervals[str(h)][method]['s_star'] = summary(sub['s_star'])
            intervals[str(h)][method]['seeds_where_088_was_reachable'] = int(sub['s_reached_088'].sum())
t21 = INT_DF[INT_DF.held == TEST_TRACK].pivot(index='seed', columns='method', values=['crps', 'width90_median', 'cov90'])
cqr_vs_scale_t21 = {'crps_lower_with_cqr_in_seeds': int((t21['crps']['CQR'] < t21['crps']['scale factor']).sum()),
                    'width90_narrower_with_cqr_in_seeds': int((t21['width90_median']['CQR'] < t21['width90_median']['scale factor']).sum()),
                    'cov90_cqr_min': float(t21['cov90']['CQR'].min()),
                    'width90_reduction_pct_mean': float(100 * (1 - t21['width90_median']['CQR'] / t21['width90_median']['scale factor']).mean())}
log('Track 21 intervals over seeds:', {m: {k: round(intervals[str(TEST_TRACK)][m][k]['mean'], 3) for k in ['crps', 'cov90', 'cov50', 'width90_median']}
                                       for m in ['scale factor', 'CQR']}, cqr_vs_scale_t21)

permutation = {f: {'loto_mean_increase': summary([np.mean([RUN[s, h][2][f] for h in TRAIN_TRACKS]) for s in SEEDS]),
                   't21_increase': summary([RUN[s, TEST_TRACK][2][f] for s in SEEDS])} for f in FAMILIES}
log('permutation, largest mean increase on Track 21 (um):', max(abs(v['t21_increase']['mean']) for v in permutation.values()))

# ------------------------------------------------------------------ 3a. one data source at a time (point model)
abl_jobs = [(s, h, lab) for lab in SOURCES if lab != 'all inputs (77)' for s in SEEDS for h in HELD]
abl_res = Parallel(n_jobs=-1)(delayed(fit_point)(s, h, SOURCES[lab]) for s, h, lab in abl_jobs)
ABL = {(lab, s, h): v for (s, h, lab), v in zip(abl_jobs, abl_res)}
for s in SEEDS:
    for h in HELD:
        ABL['all inputs (77)', s, h] = float(mae(Y[G == h], RUN[s, h][0]))
ablation = {lab: {'t21_mae': summary([ABL[lab, s, TEST_TRACK] for s in SEEDS]),
                  'loto_mean_mae': summary([np.mean([ABL[lab, s, h] for h in TRAIN_TRACKS]) for s in SEEDS])} for lab in SOURCES}
log('ablation, Track 21 mean over seeds:', {k: round(v['t21_mae']['mean'], 1) for k, v in ablation.items()})


# ------------------------------------------------------------------ 3c. thermal shift by row vs by position
# s7 drops rows without labels first and then shifts the thermal columns by 14 rows. Where labels are missing,
# 14 rows span more than 14 bins. This check shifts on the full 400-bin grid first (exactly +2.8 mm everywhere).
def fit_point_xy(seed, Xa, Ya, Wa, tr, te):
    g = HistGBM(n_trees=150, lr=0.08, depth=3, seed=seed).fit(Xa[tr], Ya[tr], sample_weight=Wa[tr])
    return float(mae(Ya[te], g.predict(Xa[te])))


eff_lag = {}
for t in HELD:
    xs = D.loc[G == t, 'x'].values
    lag_bins = np.round((xs[14:] - xs[:-14]) / 0.2).astype(int)
    eff_lag[str(t)] = {'share_of_rows_not_14_bins': float(np.mean(np.abs(lag_bins) != 14)), 'max_bins': int(np.abs(lag_bins).max())}
B = pd.read_csv(ROOT / 'cache' / 'dataset_with_z.csv')
for t in B['track'].unique():
    m = (B['track'] == t).values
    for c in [c for c in B.columns if c.startswith('th_')]:
        B.loc[m, c] = pd.Series(B.loc[m, c].values).shift(14).values
B = B[B['w_ens'].notna() & B['center'].notna()].reset_index(drop=True)
XB, YB, GB = B[COLS].values.astype(float), B['w_ens'].values.astype(float), B['track'].values
WB = np.clip(B['valid_frac'].values, 0.05, None) / (1 + np.nan_to_num(B['w_spread'].values, nan=30) / 30.0)
SPB = {h: (np.isin(GB, [t for t in TRAIN_TRACKS if t != h]) if h in TRAIN_TRACKS else np.isin(GB, TRAIN_TRACKS), GB == h) for h in HELD}
alt_jobs = [(s, h) for s in SEEDS for h in HELD]
alt = dict(zip(alt_jobs, Parallel(n_jobs=-1)(delayed(fit_point_xy)(s, XB, YB, WB, *SPB[h]) for s, h in alt_jobs)))
shift_check = {'effective_lag_with_row_shift': eff_lag,
               'row_shift_as_submitted': {'t21_mae': ablation['all inputs (77)']['t21_mae'],
                                          'loto_mean_mae': ablation['all inputs (77)']['loto_mean_mae']},
               'shift_by_position': {'t21_mae': summary([alt[s, TEST_TRACK] for s in SEEDS]),
                                     'loto_mean_mae': summary([np.mean([alt[s, h] for h in TRAIN_TRACKS]) for s in SEEDS])}}
log('thermal shift by position, Track 21 over seeds:', {k: round(shift_check['shift_by_position']['t21_mae'][k], 1)
                                                        for k in ['mean', 'min', 'max']}, eff_lag)


# ------------------------------------------------------------------ 3b/4. linear and kernel models (deterministic)
def pipe(model, scale_y=False):
    m = TransformedTargetRegressor(regressor=model, transformer=StandardScaler()) if scale_y else model
    return make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), m)


def evaluate(make):
    out = {}
    for h in HELD:
        tr, te = SPLITS[h]
        m = make().fit(X[tr], Y[tr])
        out[h] = (m, m.predict(X[te]))
    fold = {h: float(mae(Y[G == h], out[h][1])) for h in HELD}
    return out, fold, float(np.mean([fold[h] for h in TRAIN_TRACKS]))


GRIDS = {
    'Ridge': {f'alpha={a}': (lambda a=a: pipe(Ridge(alpha=a))) for a in [1, 10, 100, 1000, 3000, 10000, 30000, 100000, 300000, 1000000]},
    'LASSO': {f'alpha={a}': (lambda a=a: pipe(Lasso(alpha=a, max_iter=50000))) for a in [0.3, 1, 3, 10, 30, 100, 300]},
    'Support vector regression (RBF)': {f'C={c}': (lambda c=c: pipe(SVR(kernel='rbf', C=c, epsilon=0.1, gamma='scale'), True))
                                        for c in [0.3, 1, 3, 10, 30, 100, 300, 1000]},
    'Gaussian process': {
        'RBF': lambda: pipe(GaussianProcessRegressor(ConstantKernel(1.0) * RBF(10.0, (1e-1, 1e4)) + WhiteKernel(0.5),
                                                     normalize_y=True, random_state=0)),
        'RBF + linear': lambda: pipe(GaussianProcessRegressor(ConstantKernel(1.0) * RBF(10.0, (1e-1, 1e4)) + DotProduct(1.0)
                                                              + WhiteKernel(0.5), normalize_y=True, random_state=0))},
}
baselines, KEEP = {}, {}
for name, grid in GRIDS.items():
    tried = {cfg: evaluate(make) for cfg, make in grid.items()}
    cfg = min(tried, key=lambda k: tried[k][2])            # chosen on the three training folds only
    out, fold, loto = tried[cfg]
    baselines[name] = {'chosen': cfg, 'loto_mean_mae': loto, 'fold_mae': {str(h): v for h, v in fold.items()},
                       'grid': {k: {'loto_mean_mae': v[2], 't21_mae': v[1][TEST_TRACK]} for k, v in tried.items()}}
    KEEP[name] = out
    log(f'{name:32s} {cfg:13s} folds {loto:6.1f}  Track 21 {fold[TEST_TRACK]:6.1f}')
naive = {h: float(mae(Y[G == h], np.full((G == h).sum(), Y[SPLITS[h][0]].mean()))) for h in HELD}
baselines['Training-mean baseline'] = {'loto_mean_mae': float(np.mean([naive[h] for h in TRAIN_TRACKS])),
                                       'fold_mae': {str(h): v for h, v in naive.items()}}

# Gaussian-process intervals, with the same scale rule as the submission
gp = KEEP['Gaussian process']
Zq = np.array([-1.6449, -0.6745, 0.0, 0.6745, 1.6449])
GPQ = {}
for h in HELD:
    mu, sd = gp[h][0].predict(X[SPLITS[h][1]], return_std=True)
    GPQ[h] = (mu, mu[None, :] + Zq[:, None] * sd[None, :])
best = None
for s in np.arange(0.6, 6.0001, 0.05):
    cr = np.mean([crps_from_quantiles(Y[G == h], scaled(GPQ[h][1], GPQ[h][0], s), QS) for h in TRAIN_TRACKS])
    cv = np.mean([coverage(Y[G == h], *scaled(GPQ[h][1], GPQ[h][0], s)[[0, 4]]) for h in TRAIN_TRACKS])
    if cv >= 0.88 and (best is None or cr < best[1]):
        best = (round(float(s), 2), float(cr))
y21 = Y[G == TEST_TRACK]
gp_intervals = {'raw': metrics(y21, GPQ[TEST_TRACK][1]), 'scale_factor': best[0],
                'scaled': metrics(y21, scaled(GPQ[TEST_TRACK][1], GPQ[TEST_TRACK][0], best[0]))}

# LASSO selection stability at the chosen alpha
alpha = float(baselines['LASSO']['chosen'].split('=')[1])
kept = {h: np.abs(KEEP['LASSO'][h][0][-1].coef_) > 1e-8 for h in HELD}
times = np.sum([kept[h] for h in HELD], axis=0)
lasso = {'alpha': alpha, 'n_kept_per_fit': {str(h): int(kept[h].sum()) for h in HELD},
         'kept_in_t21_fit': [COLS[i] for i in np.where(kept[TEST_TRACK])[0]],
         'kept_in_all_4_fits': [COLS[i] for i in np.where(times == 4)[0]],
         'kept_in_any_fit': [COLS[i] for i in np.where(times > 0)[0]]}
log('LASSO', lasso['n_kept_per_fit'], 'kept in all 4 fits:', lasso['kept_in_all_4_fits'])

# ------------------------------------------------------------------ optional: XGBoost seeds (s8 settings)
xgb_seeds = None
try:
    import xgboost as xgb
    P8 = dict(max_depth=3, eta=0.08, subsample=0.9, colsample_bytree=0.9, tree_method='hist', max_bin=32, reg_lambda=1.0)
    rows = []
    for s in SEEDS:
        r = {}
        for h in HELD:
            tr, te = SPLITS[h]
            dtr = xgb.DMatrix(X[tr].astype(np.float32), label=Y[tr].astype(np.float32), weight=WGT[tr])
            m = xgb.train({**P8, 'objective': 'reg:squarederror', 'seed': s}, dtr, num_boost_round=150)
            r[h] = float(mae(Y[te], m.predict(xgb.DMatrix(X[te].astype(np.float32)))))
        rows.append(r)
    xgb_seeds = {'version': xgb.__version__, 't21_mae': summary([r[TEST_TRACK] for r in rows]),
                 'loto_mean_mae': summary([np.mean([r[h] for h in TRAIN_TRACKS]) for r in rows])}
    log('XGBoost', xgb.__version__, 'Track 21 over seeds:', {k: xgb_seeds['t21_mae'][k] for k in ['mean', 'min', 'max']})
except ImportError:
    log('xgboost not installed: XGBoost seed check skipped')

# ------------------------------------------------------------------ 5. correlations (power level vs local)
corr = []
for j, c in enumerate(COLS):
    ok = ~np.isnan(X[:, j])
    within = [np.corrcoef(X[ok & (G == t), j], Y[ok & (G == t)])[0, 1] for t in TRAIN_TRACKS
              if (ok & (G == t)).sum() > 10 and np.std(X[ok & (G == t), j]) > 0]
    corr.append({'feature': c, 'family': family(c), 'r_pooled_all_tracks': float(np.corrcoef(X[ok, j], Y[ok])[0, 1]),
                 'mean_abs_r_within_training_tracks': float(np.mean(np.abs(within))) if within else np.nan})
corr = pd.DataFrame(corr).sort_values('r_pooled_all_tracks', key=np.abs, ascending=False)
corr.to_csv(OUT / 'feature_correlations.csv', index=False, float_format='%.4f')
strong = corr[corr.r_pooled_all_tracks.abs() >= 0.6]

# ------------------------------------------------------------------ save
results = {
    'data': {'rows': int(len(D)), 'inputs': len(COLS), 'families': {f: len(i) for f, i in FAMILIES.items()},
             'rows_per_track': {str(t): int((G == t).sum()) for t in HELD},
             'width_median_by_track': {str(t): float(np.median(Y[G == t])) for t in HELD}},
    'reference_seed0': reference_seed0,
    'seeds': {'gradient_boosting_t21_mae': summary(SEED_DF[f'mae_{TEST_TRACK}']),
              'gradient_boosting_loto_mean_mae': summary(SEED_DF['loto_mean_mae']),
              'gradient_boosting_fold_mae_mean': {str(h): float(SEED_DF[f'mae_{h}'].mean()) for h in HELD},
              'xgboost': xgb_seeds},
    'intervals': intervals, 'cqr_vs_scale_factor_t21': cqr_vs_scale_t21,
    'ablation': ablation, 'permutation': permutation, 'lasso': lasso, 'thermal_shift_check': shift_check,
    'linear_and_kernel_models': baselines, 'gaussian_process_intervals_t21': gp_intervals,
    'correlations': {'top_pooled': corr.head(5)[['feature', 'r_pooled_all_tracks', 'mean_abs_r_within_training_tracks']]
                     .round(3).to_dict('records'),
                     'n_inputs_pooled_abs_r_ge_0.6': int(len(strong)),
                     'max_within_r_among_those': float(strong.mean_abs_r_within_training_tracks.max())},
    'versions': {'numpy': np.__version__, 'pandas': pd.__version__, 'scikit-learn': sklearn.__version__},
}
json.dump(results, open(OUT / 'followup_results.json', 'w', encoding='utf-8'), indent=1)
INT_DF.to_csv(OUT / 'intervals_by_seed.csv', index=False, float_format='%.4f')
log('saved', OUT / 'followup_results.json')

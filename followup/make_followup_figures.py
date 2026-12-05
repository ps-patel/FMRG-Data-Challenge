"""Figures for the follow-up analyses. Run after run_followup.py, from the repository root:
    python followup/make_followup_figures.py
Writes followup/figures/fig_f1 ... fig_f4.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'src'))
from fmrg_paths import POWER, TEST_TRACK, TRAIN_TRACKS  # noqa: E402
from s7_final_model import load  # noqa: E402

RES, FIG = HERE / 'results', HERE / 'figures'
FIG.mkdir(exist_ok=True)
R = json.load(open(RES / 'followup_results.json', encoding='utf-8'))
INT = pd.read_csv(RES / 'intervals_by_seed.csv')
TCOL = {8: '#0b3c5d', 10: '#3a7ca5', 14: '#93c0de', 21: '#d1495b'}
GREY, DARK = '#9a9a9a', '#222222'
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 170,
                     'axes.titlesize': 9.5, 'axes.titleweight': 'bold', 'legend.frameon': False})


def save(fig, name):
    fig.savefig(FIG / name, bbox_inches='tight')
    plt.close(fig)
    print('  wrote', name)


# ---------------------------------------------------------------- f1: seed spread and interval calibration
fig, axs = plt.subplots(1, 3, figsize=(11, 3.1), layout='constrained')
ax = axs[0]
series = [('custom GBM\n(submitted)', R['seeds']['gradient_boosting_t21_mae']['all'], TCOL[8])]
if R['seeds'].get('xgboost'):
    series.append((f"XGBoost {R['seeds']['xgboost']['version']}", R['seeds']['xgboost']['t21_mae']['all'], TCOL[10]))
for i, (lab, vals, col) in enumerate(series):
    jit = np.linspace(-0.12, 0.12, len(vals))
    ax.scatter(i + jit, vals, s=22, color=col, zorder=3)
    ax.hlines(np.mean(vals), i - 0.25, i + 0.25, color=DARK, lw=1.4)
    ax.text(i + 0.28, np.mean(vals), f'mean {np.mean(vals):.0f}', va='center', fontsize=8)
ax.scatter([0 - 0.12], [series[0][1][0]], s=60, facecolor='none', edgecolor=TCOL[21], lw=1.5, zorder=4, label='seed 0 (submitted run)')
ax.axhline(R['linear_and_kernel_models']['Training-mean baseline']['fold_mae'][str(TEST_TRACK)], color=GREY, ls='--', lw=1)
ax.text(len(series) - 0.35, R['linear_and_kernel_models']['Training-mean baseline']['fold_mae'][str(TEST_TRACK)] + 3,
        'training-mean baseline', ha='right', va='bottom', fontsize=8, color=GREY)
ax.set_xticks(range(len(series)), [s[0] for s in series])
ax.set_xlim(-0.5, len(series) - 0.3)
ax.set_ylabel('Track 21 width MAE (µm)')
ax.set_title('(a) Ten random seeds, Track 21')
ax.legend(loc='upper left', bbox_to_anchor=(0, 0.88), fontsize=8)

t21 = INT[INT.held == TEST_TRACK]
for ax, key, lab, title in [(axs[1], 'crps', 'Track 21 CRPS (µm)', '(b) Interval score per seed'),
                            (axs[2], 'width90_median', 'median 90% interval width (µm)', '(c) Interval width per seed')]:
    a = t21[t21.method == 'scale factor'].sort_values('seed')[key].values
    b = t21[t21.method == 'CQR'].sort_values('seed')[key].values
    for va, vb in zip(a, b):
        ax.plot([0, 1], [va, vb], color='#cfcfcf', lw=1, zorder=1)
    ax.scatter(np.zeros_like(a), a, s=20, color=TCOL[8], zorder=3)
    ax.scatter(np.ones_like(b), b, s=20, color=TCOL[21], zorder=3)
    ax.set_xticks([0, 1], ['scale factor\n(submitted)', 'conformalized\nquantile regression'])
    ax.set_xlim(-0.4, 1.4)
    ax.set_ylabel(lab)
    ax.set_title(title)
cov = t21.groupby('method')['cov90'].mean()
axs[2].set_title(f"(c) Interval width per seed\n90% coverage, mean over seeds: {cov['scale factor']:.2f} vs {cov['CQR']:.2f}")
save(fig, 'fig_f1_seeds_and_intervals.png')

# ---------------------------------------------------------------- f2: which inputs the model uses
fig, axs = plt.subplots(1, 2, figsize=(11, 3.3), layout='constrained', gridspec_kw={'width_ratios': [1.15, 1]})
ax = axs[0]
ab = R['ablation']
labels = sorted(ab, key=lambda k: ab[k]['t21_mae']['mean'])
yy = np.arange(len(labels))[::-1]
for y, k in zip(yy, labels):
    for off, key, col in [(0.18, 'loto_mean_mae', GREY), (-0.18, 't21_mae', TCOL[21])]:
        s = ab[k][key]
        ax.barh(y + off, s['mean'], height=0.34, color=col)
        ax.errorbar(s['mean'], y + off, xerr=[[s['mean'] - s['min']], [s['max'] - s['mean']]], color=DARK, lw=0.8, capsize=2)
    ax.text(ab[k]['t21_mae']['max'] + 4, y - 0.18, f"{ab[k]['t21_mae']['mean']:.0f}", va='center', fontsize=8)
ax.set_yticks(yy, labels)
ax.set_xlabel('width MAE (µm), mean over 10 seeds, bars show min to max')
ax.set_xlim(0, 320)
ax.legend(handles=[Patch(color=GREY, label='mean of the 3 training folds'), Patch(color=TCOL[21], label='Track 21 (200 W, held out)')],
          loc='upper right', fontsize=8)
ax.set_title('(a) One data source at a time')

ax = axs[1]
pm = R['permutation']
fams = sorted(pm, key=lambda f: pm[f]['t21_increase']['mean'])
yy = np.arange(len(fams))
for y, f in zip(yy, fams):
    for off, key, col in [(0.18, 'loto_mean_increase', GREY), (-0.18, 't21_increase', TCOL[21])]:
        s = pm[f][key]
        ax.barh(y + off, s['mean'], height=0.34, color=col)
        ax.errorbar(s['mean'], y + off, xerr=[[s['mean'] - s['min']], [s['max'] - s['mean']]], color=DARK, lw=0.8, capsize=2)
ax.axvline(0, color=DARK, lw=0.8)
ax.set_yticks(yy, fams)
lim = max(10, max(abs(pm[f][k][b]) for f in pm for k in ['loto_mean_increase', 't21_increase'] for b in ['min', 'max']) * 1.15)
ax.set_xlim(-lim, lim)
ax.set_xlabel('change in MAE after shuffling the family\ninside the held-out track (µm), 10 seeds')
ax.set_title('(b) Grouped permutation importance')
save(fig, 'fig_f2_inputs.png')

# ---------------------------------------------------------------- f3: scatter plots of inputs vs width
D, _ = load()
feats = [('th_a1400_m5', 'melt-pool area above 1400 counts (mm²)'), ('th_t_max_m5', 'peak intensity (camera counts)'),
         ('th_wid1400_m5', 'melt-pool width above 1400 counts (mm)'), ('sem_s_std', 'SEM grey-level std (flank texture)')]
fig, axs = plt.subplots(1, 4, figsize=(12, 3.2), layout='constrained', sharey=True)
for ax, (c, lab) in zip(axs, feats):
    ok = D[c].notna()
    for t in TRAIN_TRACKS + [TEST_TRACK]:
        m = ok & (D.track == t)
        ax.scatter(D.loc[m, c], D.loc[m, 'w_ens'], s=5, alpha=0.6, color=TCOL[t], lw=0,
                   label=f'Track {t}, {POWER[t]} W' + (' (held out)' if t == TEST_TRACK else ''))
    r_all = np.corrcoef(D.loc[ok, c], D.loc[ok, 'w_ens'])[0, 1]
    r_in = np.mean([abs(np.corrcoef(D.loc[ok & (D.track == t), c], D.loc[ok & (D.track == t), 'w_ens'])[0, 1]) for t in TRAIN_TRACKS])
    ax.text(0.03, 0.97, f'all tracks: r = {r_all:.2f}\ninside a track: |r| = {r_in:.2f}', transform=ax.transAxes, va='top',
            fontsize=8, bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='none', alpha=0.85))
    ax.set_xlabel(lab)
axs[0].set_ylabel('local track width (µm)')
h, lab = axs[0].get_legend_handles_labels()
fig.legend(h, lab, loc='outside lower center', ncol=4, fontsize=8, markerscale=2.5, handletextpad=0.2)
fig.suptitle('Inputs against width: strong between tracks (laser power), weak inside a track', fontsize=9.5, fontweight='bold')
save(fig, 'fig_f3_scatter.png')

# ---------------------------------------------------------------- f4: power-level signal vs local signal of every input
corr = pd.read_csv(RES / 'feature_correlations.csv').dropna(subset=['mean_abs_r_within_training_tracks'])
fam_col = {'melt-pool area': TCOL[21], 'intensity': TCOL[8], 'shape and centroid': TCOL[10], 'cooling tail': TCOL[14],
           'SEM texture': '#e3a72f'}
fig, ax = plt.subplots(figsize=(5.4, 3.6), layout='constrained')
for f, col in fam_col.items():
    s = corr[corr.family == f]
    ax.scatter(s.r_pooled_all_tracks.abs(), s.mean_abs_r_within_training_tracks, s=20, color=col, label=f, alpha=0.9, lw=0)
ax.plot([0, 0.9], [0, 0.9], color=GREY, lw=0.8, ls='--')
ax.set_xlim(0, 0.9)
ax.set_ylim(0, 0.6)
ax.set_xlabel('|r| with width, all tracks pooled (power level)')
ax.set_ylabel('mean |r| inside each training track (local)')
ax.legend(fontsize=7.5, loc='upper left', ncol=2)
ax.set_title('Each of the 77 inputs: level signal vs local signal')
save(fig, 'fig_f4_level_vs_local.png')

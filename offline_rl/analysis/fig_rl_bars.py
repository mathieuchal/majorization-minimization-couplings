"""fig:rl-bars (images/xp_figures/fig_rl_bars.pdf): success rate on the 20 OGBench tasks, MMC vs FQL vs AG, each
method in its better setting per dataset (S: single actions + OGBench reward; C: 5-step chunks + sparse reward), FQL in
S only. Bars = mean over seeds, error bars = std over seeds (ddof 1, as in the tables); MMC: evaluation seeds 2-4,
online actor; FQL: matched gamma, seeds 0-2; AG: seeds 0-4, bar = AG's published guidance weight per dataset (cube 1,
scene 1, puzzle 2.5; antmaze has none -> 1), diamond = best of the 8 logged weights per task, in the reported setting,
selected on the same seeds. Datasets are ordered by MMC's mean success over their 5 tasks (best on the left), tasks
1-5 within. Right: radar chart of the mean success per dataset. Legend: average over the 20 tasks (mean of the 20
per-task means).

Data: results/rl_best_setting.json (analysis/rl_best_setting.py).
Usage: python analysis/fig_rl_bars.py [DATA_JSON] [OUT_PDF]   (default OUT_PDF: results/fig_rl_bars.pdf, plus a .png)
"""
import json
import os
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RS = os.path.join(HERE, '..', 'results')
DATA_JSON = sys.argv[1] if len(sys.argv) > 1 else os.path.join(RS, 'rl_best_setting.json')
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(RS, 'fig_rl_bars.pdf')

FAMS = ['cube-single', 'scene', 'puzzle-3x3', 'antmaze-large']
METHODS = ['MMC', 'FQL', 'AG']
# Palette: our method in a deep blue, the two baselines in warm tones (ochre, brick), solid
# fills separated by thin white gaps. Checked with a palette validator (light mode, all pairs): lightness band,
# chroma floor, CVD separation (worst 15.4, protan) and normal-vision floor (18.5) pass; ochre is below 3:1 contrast on
# white, acceptable because the legend names every series and tab:rl-all gives the numbers.
HUE = {'MMC': '#2E5C9E', 'FQL': '#D99A3E', 'AG': '#B8574B'}
TINT = 0.0  # no tint: solid fills
INK, INK2, SPINE, GRID = '#1D2733', '#5B6670', '#A9B6C1', '#E3E8EC'
RULE = SPINE


def _mix(c, other, w):
    """Blend colour c with other (weight w on other)."""
    a, b = np.array(matplotlib.colors.to_rgb(c)), np.array(matplotlib.colors.to_rgb(other))
    return matplotlib.colors.to_hex((1 - w) * a + w * b)


COL = {m: _mix(h, '#FFFFFF', TINT) for m, h in HUE.items()}
AG_BEST_EDGE = _mix(HUE['AG'], INK, 0.35)   # darkened AG hue
OURS_EDGE = dict(edgecolor=INK, linewidth=1.0)  # bold outline: our method stands out
OTHER_EDGE = dict(edgecolor='white', linewidth=0.4)

plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times'], 'mathtext.fontset': 'cm',
    'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7.5,
    'axes.linewidth': 0.5, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5,
    'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
    'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42, 'text.color': INK,
})


def ms(v):
    v = [x for x in v if x is not None]
    if not v:
        return np.nan, np.nan, 0
    return float(np.mean(v)), (float(np.std(v, ddof=1)) if len(v) > 1 else np.nan), len(v)


def load():
    """Per task: per-seed scores of each method in its reported setting, and AG's best-of-8-weights mean there."""
    data = []
    for r in json.load(open(DATA_JSON))['tasks']:
        st = r['setting']
        per_seed = {m: {int(s): v for s, v in r[m][st[m]].items()} for m in METHODS}
        best = max(r['AG_by_w'][st['AG']].values())
        data.append(dict(fam=r['env'], task=r['task'], default=r['default'], seeds=per_seed, best=best, setting=st,
                         stat={m: ms(list(per_seed[m].values())) for m in METHODS}))
    return data


def average(data, m):
    """Mean of per-task means; std over seeds of per-seed averages (seeds present on every task)."""
    mu = np.mean([d['stat'][m][0] for d in data])
    common = set.intersection(*[set(d['seeds'][m]) for d in data])
    per_seed = [np.mean([d['seeds'][m][s] for d in data]) for s in sorted(common)]
    sd = float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else np.nan
    return mu, sd, len(per_seed)


FAM_SHORT = {'cube-single': 'cube', 'scene': 'scene', 'puzzle-3x3': 'puzzle', 'antmaze-large': 'antmaze'}


def radar(axr, data, fams):
    """Right panel: one axis per dataset, at the mean
    success of each method over the dataset's 5 tasks; datasets clockwise from the top, in the order of the bars."""
    th = np.linspace(0, 2 * np.pi, len(fams), endpoint=False)
    thc = np.append(th, th[0])
    axr.set_theta_offset(np.pi / 2)
    axr.set_theta_direction(-1)
    axr.set_ylim(0, 140)  # rings up to 100; the margin holds the dataset labels inside the axes
    axr.grid(False)
    axr.spines['polar'].set_visible(False)
    axr.set_xticks([])
    axr.set_yticks([])
    for r in (25, 50, 75, 100):  # polygonal rings, as the axes of a radar chart
        axr.plot(thc, np.full(len(thc), r), color=SPINE if r == 100 else GRID, lw=0.5, zorder=0)
    for t in th:
        axr.plot([t, t], [0, 100], color=GRID, lw=0.5, zorder=0)
    # Tick labels on the top axis only, on its left side, where the method lines run above 75: small, no
    # halo, drawn above the fill but below the method lines.
    for r in (25, 50, 75, 100):  # 25-75 just above their ring; 100 beside the corner marker
        axr.annotate(f'{r}', xy=(0.0, r), xytext=(-3.0, 0.0) if r == 100 else (-1.5, 0.4), textcoords='offset points',
                     fontsize=3.8, color=INK2, zorder=1.5, ha='right', va='center' if r == 100 else 'bottom')
    for m in ['AG', 'FQL', 'MMC']:  # ours drawn last, on top
        v = [float(np.mean([d['stat'][m][0] for d in data if d['fam'] == f])) for f in fams]
        vc = v + v[:1]
        ours = m == 'MMC'
        if ours:  # only ours is filled, lightly
            axr.fill(thc, vc, color=HUE[m], alpha=0.12, lw=0, zorder=1)
        axr.plot(thc, vc, color=HUE[m], lw=1.6 if ours else 0.9, marker='o', ms=2.4 if ours else 1.8,
                 mfc=HUE[m], mec='white', mew=0.3, zorder=3 + ours)
    for t, f in zip(th, fams):  # labels just outside the outer ring, aligned away from the centre
        sx, sy = np.sin(t), np.cos(t)  # screen direction (theta measured clockwise from the top)
        axr.text(t, 106, FAM_SHORT[f], fontsize=6.5, color=INK,
                 ha='left' if sx > 0.3 else 'right' if sx < -0.3 else 'center',
                 va='bottom' if sy > 0.3 else 'top' if sy < -0.3 else 'center')


def main():
    data = load()
    # Datasets ordered by MMC's mean success over their 5 tasks (best on the left); tasks 1-5 within.
    fam_mu = {f: np.mean([d['stat']['MMC'][0] for d in data if d['fam'] == f]) for f in FAMS}
    fams = sorted(FAMS, key=lambda f: -fam_mu[f])
    data = sorted(data, key=lambda d: (fams.index(d['fam']), int(d['task'])))
    fig = plt.figure(figsize=(6.5, 1.95))
    gs = fig.add_gridspec(1, 2, width_ratios=[18.5, 5.5], wspace=0.04)
    ax, axr = fig.add_subplot(gs[0]), fig.add_subplot(gs[1], projection='polar')
    bw, gap = 0.26, 0.8
    xs, fam_span, x0 = [], {}, 0.0
    for fam in fams:
        start = x0
        for _ in range(5):
            xs.append(x0)
            x0 += 1.0
        fam_span[fam] = (start, x0 - 1.0)
        x0 += gap
    xs = np.array(xs)
    for fam in fams[1:]:
        ax.axvline(fam_span[fam][0] - (gap + 1.0) / 2, color=RULE, lw=0.5, zorder=1)

    ekw = dict(elinewidth=0.5, capsize=1.2, capthick=0.5, ecolor=INK2)
    mk = dict(ls='none', marker='D', ms=2.6, mfc='white', mec=AG_BEST_EDGE, mew=0.6, zorder=4)
    best = np.array([d['best'] for d in data])
    for k, m in enumerate(METHODS):
        off = (k - 1) * bw
        mu = np.array([d['stat'][m][0] for d in data])
        sd = np.array([d['stat'][m][1] for d in data])
        ok = ~np.isnan(mu)
        edge = OURS_EDGE if m == 'MMC' else OTHER_EDGE
        ax.bar(xs[ok] + off, mu[ok], bw, yerr=sd[ok], color=COL[m], **edge, error_kw=ekw, zorder=2 + (m == 'MMC'))
        # Success below 1.5%: a 1.5%-high stub without the white edge, so that a zero is visible (not a missing bar).
        lo = ok & (mu < 1.5)
        ax.bar(xs[lo] + off, np.full(lo.sum(), 1.5), bw * 0.86, color=COL[m], linewidth=0, zorder=2.5)
    okb = ~np.isnan(best)
    ax.plot(xs[okb] + bw, best[okb], **mk)
    radar(axr, data, fams)

    ax.set_xticks(xs)
    ax.set_xticklabels([f'{d["task"]}*' if d['default'] else f'{d["task"]}' for d in data], color=INK2)
    for fam, (a, b) in fam_span.items():
        ax.text((a + b) / 2, -0.13, fam, ha='center', va='top', fontsize=8, color=INK,
                transform=ax.get_xaxis_transform())
    ax.set_xlim(xs[0] - 0.6, xs[-1] + 0.6)
    for a in (ax,):
        a.set_ylim(0, 106)
        a.set_yticks([0, 25, 50, 75, 100])
        a.yaxis.grid(True, lw=0.4, color=GRID, zorder=0)
        a.set_axisbelow(True)
        a.tick_params(axis='x', length=0, pad=2.5)
        a.tick_params(axis='y', colors=INK2)
        a.spines['bottom'].set_color(SPINE)
        a.spines['left'].set_color(SPINE)
    ax.set_ylabel('success rate (%)', color=INK)
    avg = {m: f'{average(data, m)[0]:.1f}' for m in METHODS}  # average over the 20 tasks, in the legend
    handles = [Patch(facecolor=COL['MMC'], **OURS_EDGE, label=f'MMC (ours): {avg["MMC"]}'),
               Patch(facecolor=COL['FQL'], label=f'FQL: {avg["FQL"]}'),
               Patch(facecolor=COL['AG'], label=f'AG, published guidance weight: {avg["AG"]}'),
               Line2D([], [], **{**mk, 'ms': 3}, label='AG, best of 8 guidance weights')]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.53, 1.0), ncol=4, frameon=False,
               handlelength=1.1, handleheight=0.8, columnspacing=1.6)
    fig.subplots_adjust(left=0.065, right=0.995, top=0.87, bottom=0.185)
    os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
    fig.savefig(OUT)
    fig.savefig(os.path.splitext(OUT)[0] + '.png', dpi=300)
    # Summary for the text.
    for m in METHODS:
        per = {fam: round(float(np.mean([d['stat'][m][0] for d in data if d['fam'] == fam])), 1) for fam in FAMS}
        a_mu, a_sd, a_n = average(data, m)
        print(m, per, f'all20 {a_mu:.1f} +- {a_sd:.1f} (over {a_n} complete seeds)',
              'n_seeds per task', sorted({d['stat'][m][2] for d in data}))
    print('->', os.path.abspath(OUT))


if __name__ == '__main__':
    main()

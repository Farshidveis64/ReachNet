"""Data figures of the paper, drawn from results/*.json in the visual system of figstyle.py. Every figure is saved
panel by panel by figstyle.save_grid (figs/<name>_<i>.pdf, figs/<name>_legend.pdf and figs/<name>_grid.tex, which
sets the panels as LaTeX subfigures). Also writes the numbers used in the text to results/fig_macros.json."""
import json, os, sys, numpy as np
import matplotlib
from matplotlib.lines import Line2D
from matplotlib.colors import PowerNorm, TwoSlopeNorm
from matplotlib.patches import Rectangle, Patch
import matplotlib.colors as mcolors
from matplotlib.transforms import blended_transform_factory
_H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _H)
import figstyle as S
from figstyle import plt
R = os.path.join(_H, 'results') + '/'
OUT = os.environ.get('PAPER_DIR', os.path.join(_H, '..', 'paper')) + '/figs/'; os.makedirs(OUT, exist_ok=True)
J = lambda f: json.load(open(R + f)) if os.path.exists(R + f) else None
import gen_tables as G
NAME = {k: v.replace('\\_', '_') for k, v in G.NAME.items()}
NAME.update({'facebook': 'Facebook', 'github': 'GitHub'})
RAT = ['0.01', '0.05', '0.10']
S.setup()


# ----------------------------------------------------------------------------- compact grid: six panels per row
GRID_ADJ = dict(left=0.07, right=0.995, wspace=0.42)
GRID_AH = (0.98 - 0.10) * 2.55 / (2 + 0.80)          # axes height (in) of the two-row spread figure; one-row figures match it


def compact_row(n=6):
    H = GRID_AH + 0.55
    fig, axes = plt.subplots(1, n, figsize=(S.W, H))
    fig.subplots_adjust(bottom=0.40 / H, top=1 - 0.15 / H, **GRID_ADJ)
    return fig, axes


# ----------------------------------------------------------------------------- spread under the weighted cascade (RQ5)
def fig_spread():
    ds = [d for d in ['netscience', 'cora_ml', 'CA-GrQc', 'power_grid', 'youtube', 'pokec'] if J(f'main_p2_{d}.json')]
    keys = ['ReachNet', 'RIS-hi', 'RIS', 'Degree']
    fig, axes = plt.subplots(2, len(ds), figsize=(S.W, 2.55))
    caps = []
    for r, model in enumerate(('IC', 'LT')):
        for c, d in enumerate(ds):
            ax = axes[r, c]; data = J(f'main_p2_{d}.json')
            for k, z in (('Degree', 2), ('RIS', 3), ('RIS-hi', 4), ('ReachNet', 5)):   # open RIS-large markers frame ReachNet's
                y = [data[f'{model}@{q}'].get(k, {}).get('spread') for q in RAT]
                if any(v is None for v in y):
                    continue
                S.line(ax, [0, 1, 2], y, k, zorder=z)
            ax.set_xticks([0, 1, 2]); ax.set_xticklabels(['1%', '5%', '10%']); ax.set_xlim(-0.3, 2.3)
            ax.margins(y=0.12); caps.append(f'{model}-{NAME[d]}')
            if c == 0:
                ax.set_ylabel('spread (%)')
            ax.set_xlabel('budget')
    fig.subplots_adjust(bottom=0.10, top=0.98, hspace=0.80, **GRID_ADJ)
    S.save_grid(fig, list(axes.flatten()), 'spread_pb', caps, [len(ds), len(ds)], OUT,
                handles=[S.handle(k) for k in keys], labels=[S.SER[k][0] for k in keys], subfont='scriptsize')
    plt.close(fig)



# ----------------------------------------------------------------------------- IMGNN benchmark: spread against budget, all methods
MK, MK_BIG = 4.0, 4.6                 # marker sizes of the result curves (prominent markers, as in recent ML papers)
CURVE_SER = [   # family colours (violet: ours, orange: sampling, green: learned, grey: degree); marker and line style per member
    ('Degree', 'Degree', S.GREY, 'X', S.DOT), ('IMM', 'IMM', S.ORANGE, 'v', S.DASHDOT), ('OPIM-C', 'OPIM-C', S.ORANGE, '^', S.DASH),
    ('SUBSIM', 'SUBSIM', S.ORANGE, 's', S.DOT), ('ToupleGDD', 'ToupleGDD', S.GREEN, 'D', S.DASH), ('DeepSN', 'DeepSN', S.GREEN, 'p', S.DOT),
    ('IMGNN', 'IMGNN', S.GREEN, 'P', S.DASHDOT), ('HIM-MD', 'HIM$_{\\mathrm{MD}}$', S.GREEN, 'h', S.SOLID), ('HIM', 'HIM', S.GREEN, '*', S.DASH),
    ('ReachNet', 'ReachNet', S.VIOLET, 'o', S.SOLID)]


def fig_curves():
    """Small graphs of the IMGNN benchmark: one row of six panels (IC, then LT), in the form of the spread figure."""
    A = J('agg.json')
    if not A:
        return {}
    E = A.get('imgnn', {}); gs = ['netscience', 'cora_ml', 'CA-GrQc']             # the large graphs are in fig_large
    fig, axes = compact_row(2 * len(gs)); caps = []
    for c, (model, g) in enumerate([(m, g) for m in ('IC', 'LT') for g in gs]):
        ax = axes[c]; caps.append(f'{model}-{NAME[g]}')
        for key, lab, col, mk, ls in CURVE_SER:
            y = [(E.get(f'{model}|{g}|{q}') or {}).get(key) for q in RAT]
            xs = [i for i, v in enumerate(y) if v]
            if not xs:
                continue
            big = key == 'ReachNet'
            ax.plot(xs, [y[i]['mean'] for i in xs], color=col, marker=mk, linestyle=ls, linewidth=1.4 if big else 1.0,
                    markersize=MK_BIG if big else MK, markeredgewidth=0.5, markeredgecolor='white', zorder=6 if big else 3)
        ax.set_xticks([0, 1, 2]); ax.set_xticklabels(['1%', '5%', '10%']); ax.set_xlim(-0.3, 2.3); ax.margins(y=0.12)
        if c == 0:
            ax.set_ylabel('spread (%)')
        ax.set_xlabel('budget')
    hs = [Line2D([], [], color=col, marker=mk, linestyle=ls, linewidth=1.0, markersize=MK, markeredgewidth=0.5, markeredgecolor='white')
          for key, lab, col, mk, ls in CURVE_SER]
    S.save_grid(fig, list(axes), 'curves', caps, [len(caps)], OUT, handles=hs, labels=[lab for key, lab, col, mk, ls in CURVE_SER],
                subfont='scriptsize')
    plt.close(fig)
    return {}

# ----------------------------------------------------------------------------- large graphs of the IMGNN benchmark (curves)
EST_RED = '#d62728'


def fig_large():
    """Spread on the three large graphs of the IMGNN benchmark against the budget, in the form of the curves figure (Degree
    left out): mean with standard-deviation whiskers; a missing point is a method without a result (out of memory or more
    than one hour). With REACHNET_ESTIMATES (review drafts only), provisional points of runs still in progress have red
    outlines, and a red cross at the bottom marks a provisional time-out."""
    A = J('agg.json')
    if not A:
        return {}
    E = A.get('imgnn', {})
    est = (json.load(open(os.environ['REACHNET_ESTIMATES'])).get('cells', {}) if os.environ.get('REACHNET_ESTIMATES') else {})
    ser = (list(CURVE_SER) if os.environ.get('REACHNET_V2') == '1'            # version 2: degree ranking drawn too (it leads on Pokec at 5% under LT)
           else [x for x in CURVE_SER if x[0] != 'Degree'])
    gs = ['youtube', 'pokec', 'livejournal']
    one_row = os.environ.get('REACHNET_LARGE_ONE_ROW') == '1'      # version 2 of the paper: one row of six, as the curves figure
    if one_row:
        fig, axr = compact_row(6); axes = np.array(axr).reshape(2, 3)
    else:
        fig, axes = plt.subplots(2, 3, figsize=(S.W, 2.85))
    caps = []
    for r, model in enumerate(('IC', 'LT')):
        for c, g in enumerate(gs):
            ax = axes[r, c]; fails = []; caps.append(f'{model}-{NAME[g]}')
            for j, (key, lab, col, mk, ls) in enumerate(ser):
                ys, sds, reds = [], [], []
                for i, q in enumerate(RAT):
                    e = est.get(f'{model}|{g}|{q}|{key}'); v = (E.get(f'{model}|{g}|{q}') or {}).get(key)
                    if e is not None and e.get('fail'):
                        fails.append((i, j)); v = None
                    elif e is not None:
                        v = {'mean': e['mean'], 'std': e['std']}
                    ys.append(v['mean'] if v else None); sds.append(v.get('std', 0) if v else 0); reds.append(e is not None and v is not None)
                xs = [i for i, y in enumerate(ys) if y is not None]
                if not xs:
                    continue
                big = key == 'ReachNet'
                ax.plot(xs, [ys[i] for i in xs], color=col, marker=None, linestyle=ls, linewidth=1.4 if big else 1.0, zorder=6 if big else 3)
                for i in xs:
                    ax.plot([i], [ys[i]], color=col, marker=mk, markersize=MK_BIG if big else MK, linestyle='none', zorder=7 if big else 4,
                            markeredgewidth=0.9 if reds[i] else 0.5, markeredgecolor=EST_RED if reds[i] else 'white')
                    if sds[i] and sds[i] >= 0.05:
                        ax.errorbar([i], [ys[i]], yerr=[sds[i]], fmt='none', ecolor=EST_RED if reds[i] else col, elinewidth=0.6,
                                    capsize=1.2, capthick=0.6, zorder=2)
            ax.set_xticks([0, 1, 2]); ax.set_xticklabels(['1%', '5%', '10%']); ax.set_xlim(-0.3, 2.3); ax.margins(y=0.10)
            lo = ax.get_ylim()[0]
            for i, j in fails:
                ax.plot([i - 0.12 + 0.03 * (j % 9)], [lo], marker='x', markersize=2.8, markeredgewidth=0.7, color=EST_RED,
                        linestyle='none', zorder=8, clip_on=False)
            if not one_row or (r == 0 and c == 0):
                ax.set_ylabel('spread (%)')
            ax.set_xlabel('budget')
    hs = [Line2D([], [], color=col, marker=mk, linestyle=ls, linewidth=1.0, markersize=MK, markeredgewidth=0.5, markeredgecolor='white')
          for key, lab, col, mk, ls in ser]
    if one_row:
        S.save_grid(fig, list(axes.flatten()), 'large', caps, [6], OUT, handles=hs, labels=[lab for key, lab, col, mk, ls in ser],
                    subfont='scriptsize')
    else:
        fig.subplots_adjust(left=0.08, right=0.99, bottom=0.10, top=0.98, wspace=0.55, hspace=0.78)
        S.save_grid(fig, list(axes.flatten()), 'large', caps, [3, 3], OUT, handles=hs, labels=[lab for key, lab, col, mk, ls in ser])
    plt.close(fig)
    return {}

# ----------------------------------------------------------------------------- Fig. 5: deployment knobs (one at a time)
KNOB_G = [('cora_ml', S.VIOLET, 'o'), ('CA-GrQc', S.ORANGE, 's'), ('power_grid', S.GREEN, '^'),
          ('facebook', S.GREY, 'D'), ('github', S.VIOLET_L, 'v')]                                 # shades of its hue, one per graph


def fig_knobs():
    """Four knobs varied one at a time at the 10% budget, in the layout of knob sweeps in recent IM papers: refreshes R
    (as % of sequential selection, R = K), depth D and push tolerance tau (as % of the deployed configuration), and a
    fixed surrogate threshold of the threshold variant (as % of the returned set); dotted verticals mark the defaults."""
    Ab = J('ablation.json'); Se = J('sens.json'); HA = J('him_all.json') or {}
    if not Ab or not Se:
        return {}
    col = {g: (c, m) for g, c, m in KNOB_G}
    sty = {'p1': S.SOLID, 'p2': S.DASH, 'LT': S.SOLID, 'WLT': S.DASH}
    v2 = os.environ.get('REACHNET_V2') == '1'   # version 2: no push-tolerance panel (its lines are flat; the text gives the number)
    npan = 3 if v2 else 4
    small = os.environ.get('REACHNET_SMALLFIG') == '1'   # version 2: the width of the real-cascade figure (4.25 in)
    FW = 4.25 if small else S.W
    H, bot, top, lw_y, gap = (1.38, 0.30, 0.04, 0.34, 0.10) if small else (1.55, 0.33, 0.05, 0.36, 0.20)
    h = H - bot - top
    w = (FW - npan * lw_y - (npan - 1) * gap - 0.05) / npan
    fig = plt.figure(figsize=(FW, H + 0.24)); axs = []
    for i in range(4):
        axs.append(S.axes_in(fig, lw_y + min(i, npan - 1) * (w + lw_y + gap), bot + 0.24, w, h))
    kw = dict(linewidth=1.0, markersize=3.2, markeredgewidth=0.6)
    # (a) refreshes
    Rs = [1, 2, 5, 10, 20, 50]; ax = axs[0]
    for proto in ('p1', 'p2'):
        for g in ('cora_ml', 'CA-GrQc', 'power_grid'):
            k = f'{proto}_{g}'
            if k not in Ab:
                continue
            seq = Ab[k]['rounds=K (sequential)']['0.10']['spread']
            v = [Ab[k][f'rounds={r}']['0.10']['spread'] if r != 20 else Ab[k]['default']['0.10']['spread'] for r in Rs]
            c, m = col[g]; ax.plot(Rs, [100 * x / seq for x in v], color=c, marker=m, linestyle=sty[proto], **kw)
    ax.set_xscale('log', base=2); ax.set_xticks(Rs); ax.set_xticklabels([str(r) for r in Rs]); ax.minorticks_off()
    ax.axvline(20, color=S.INK2, linestyle=S.DOT, linewidth=0.8, zorder=1)
    ax.set_xlabel('$R$'); ax.set_ylabel('% of sequential')
    # (b) depth, (c) push tolerance: % of the deployed configuration (D = 3, tau = 0.02, the entry D=3)
    Ds = [1, 2, 3, 4, 5, 6]; taus = [0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2]
    for proto in ('p1', 'p2'):
        for g in ('cora_ml', 'CA-GrQc', 'power_grid'):
            k = f'{proto}_{g}'
            if k not in Se:
                continue
            base = Se[k]['D=3']['0.10']['spread']; c, m = col[g]
            axs[1].plot(Ds, [100 * Se[k][f'D={d}']['0.10']['spread'] / base for d in Ds], color=c, marker=m, linestyle=sty[proto], **kw)
            tv = [100 * (Se[k][f'tau={t}']['0.10']['spread'] if t != 0.02 else base) / base for t in taus]
            axs[2].plot(range(len(taus)), tv, color=c, marker=m, linestyle=sty[proto], **kw)
    axs[1].set_xticks(Ds); axs[1].axvline(3, color=S.INK2, linestyle=S.DOT, linewidth=0.8, zorder=1)
    axs[1].set_xlabel('$D$'); axs[1].set_ylabel('% of deployed')
    axs[2].set_xticks(range(len(taus))); axs[2].set_xticklabels(['0', '0.5', '1', '2', '5', '10', '20'])
    for ax in axs[1:3]:                      # same range for depth and tolerance: the tolerance curves are flat
        ax.set_ylim(96.6, 101.4); ax.set_yticks([97, 98, 99, 100, 101]); ax.ticklabel_format(axis='y', useOffset=False)
    axs[2].axvline(taus.index(0.02), color=S.INK2, linestyle=S.DOT, linewidth=0.8, zorder=1)
    axs[2].set_xlabel('$\\tau$ ($\\times 10^{-2}$)'); axs[2].set_ylabel('% of deployed')
    # (d) fixed surrogate threshold of the threshold variant, HIM benchmark, 10% budget
    ths = [0.5, 0.6, 0.7, 0.8, 0.9]; ax = axs[3]
    for model in ('LT', 'WLT'):
        for d in ('cora_ml', 'power_grid', 'facebook', 'github'):
            e = (HA.get(d) or {}).get(f'{model}@0.10')
            if not e or 'chosen' not in e.get('ReachNet', {}):
                continue
            c, m = col[d]
            ax.plot(ths, [100 * e[f'theta={t}']['spread'] / e['ReachNet']['spread'] for t in ths], color=c, marker=m, linestyle=sty[model], **kw)
    ax.axhline(100, color=S.INK2, linestyle=S.DOT, linewidth=0.8, zorder=1)
    ax.set_xticks(ths); ax.set_xlabel('$\\vartheta$'); ax.set_ylabel('% of returned set')
    axs[0].set_ylim(84.5, 101.5); axs[0].set_yticks([85, 90, 95, 100]); axs[3].set_yticks([60, 80, 100])
    # one legend below the panels: graphs by colour and marker, process by line style
    hs = [Line2D([], [], color=c, marker=m, linestyle=S.SOLID, linewidth=1.0, markersize=3.2) for g, c, m in KNOB_G]
    ls = [NAME[g] for g, c, m in KNOB_G]
    hs += [Line2D([], [], color=S.INK2, linestyle=S.SOLID, linewidth=1.0), Line2D([], [], color=S.INK2, linestyle=S.DASH, linewidth=1.0)]
    ls += ['IC / LT', 'WC / WLT']
    if small:                                # four legend columns: graphs in the first three, line styles in the last
        hs.insert(5, Line2D([], [], linestyle='none')); ls.insert(5, '')
    caps = ['Refreshes $R$', 'Depth $D$', 'Push tolerance $\\tau$', 'Surrogate threshold $\\vartheta$']
    if v2:                                   # drop the tolerance panel; the threshold panel takes its place
        fig.delaxes(axs[2]); axs = [axs[0], axs[1], axs[3]]; caps = [caps[0], caps[1], caps[3]]
    S.save_grid(fig, axs, 'knobs', caps, [len(axs)], OUT, handles=hs, labels=ls, lncol=4 if small else 7,
                **({'subfont': 'scriptsize'} if small else {}))
    plt.close(fig)
    return {}

# ----------------------------------------------------------------------------- Fig. 5: the gradient as a marginal gain
def fig_analysis():
    D = J('figdata.json')
    if not D:
        return {}
    from scipy.stats import spearmanr
    small = os.environ.get('REACHNET_SMALLFIG') == '1'   # version 2: the width of the real-cascade figure (4.25 in)
    FW = 4.25 if small else S.W
    H, bot, top = (1.40, 0.31, 0.04) if small else (1.80, 0.36, 0.05)
    h = H - bot - top
    fig = plt.figure(figsize=(FW, H))
    # strips: (left margin inside the strip, axes width)
    geo = [(0.33, h), (0.35, 0.99), (0.55, 0.80)] if small else [(0.40, h), (0.42, 1.46), (0.64, 1.24)]
    rm = 0.05 if small else 0.12
    extra = (FW - sum(a + b + rm for a, b in geo)) / 3; cuts = [0.0]; axs = []
    for lm, w in geo:
        x0 = cuts[-1] + extra + lm
        axs.append(S.axes_in(fig, x0, bot, w, h)); cuts.append(x0 + w + rm)
    cuts[-1] = FW
    fs = lambda d: 5.8 if small else d                  # in-plot annotations: 5.8 pt in the small mode, else the default d
    # (a) gradient at the empty set against simulated single-node influence; dashed line y = x
    ax = axs[0]; g = np.array(D['single']['grad']); s = np.array(D['single']['sim']); rho = spearmanr(g, s)[0]
    lim = [0, np.ceil(max(s.max(), g.max()) / 5) * 5]
    ax.plot(lim, lim, color=S.GREY, linewidth=0.8, linestyle=S.DASH, zorder=2)
    ylab = 0.80 if os.environ.get('REACHNET_V2') == '1' else 0.86   # version 2: the label clear of the dashed line
    ax.text(lim[1] * 0.97, lim[1] * ylab, '$y=x$', color=S.MUTED, fontsize=fs(6.3), ha='right', va='top', rotation=0)
    ax.scatter(s, g, s=5 if small else 7, color=S.VIOLET, alpha=0.5, linewidths=0, zorder=3)
    ax.set_xlim(lim); ax.set_ylim(lim); ax.set_xticks(np.arange(0, lim[1] + 1, 10)); ax.set_yticks(np.arange(0, lim[1] + 1, 10))
    ax.set_xlabel('influence $\\sigma(\\{u\\})$' if small else 'simulated influence $\\sigma(\\{u\\})$'); ax.set_ylabel('gradient $\\partial_u F$ at $\\emptyset$')
    ax.text(0.05, 0.95, (f'$\\rho$ = {rho:.3f}' if small else f'Spearman $\\rho$ = {rho:.3f}'), transform=ax.transAxes, va='top', ha='left', fontsize=fs(6.5),
            bbox=dict(boxstyle='round,pad=0.3', facecolor=S.SURF, edgecolor='#c8c8c8', linewidth=0.5))
    # (b) bound minus exact marginal gain: upper bound never below zero, lower bound never above
    ax = axs[1]; gu = np.array(D['sandwich']['grad']); m = np.array(D['sandwich']['marg']); lo = np.array(D['sandwich']['lower'])
    ax.axhline(0, color=S.FRAME, linewidth=0.7, zorder=2)
    ax.scatter(m, gu - m, s=6 if small else 8, marker='^', color=S.VIOLET, alpha=0.6, linewidths=0, zorder=3, label='upper bound')
    ax.scatter(m, lo - m, s=6 if small else 8, marker='v', color=S.VIOLET_L, alpha=0.75, linewidths=0, zorder=3, label='lower bound')
    ymax = max(np.abs(gu - m).max(), np.abs(lo - m).max()) * 1.15
    ax.set_ylim(-ymax, ymax); ax.set_yticks([-1, -0.5, 0, 0.5, 1]); ax.set_xlim(-0.3, np.ceil(m.max()) + 0.3); ax.set_xticks([0, 2, 4, 6, 8])
    ax.legend(loc='lower left' if small else 'upper left', handlelength=1.0, markerscale=1.4, borderpad=0.3,
              **({'fontsize': 5.8, 'borderaxespad': 0.3} if small else {}))
    ax.set_xlabel('exact marginal gain' if small else 'exact marginal gain of the model'); ax.set_ylabel('bound $-$ exact')
    # (c) gamma along sequential gradient-greedy runs: distribution over the steps of each run (box: quartiles, line:
    # median, whiskers: minimum and maximum); dashed: the smallest value over all runs, which the corollary uses
    ax = axs[2]; graphs = []
    for k in D['gamma']:
        gname = k.rsplit('_', 1)[0]
        if gname not in graphs:
            graphs.append(gname)
    proc = (('A', 'IC', S.VIOLET, -0.19), ('B', 'WC', S.VIOLET_L, 0.19))
    mins, means = [], []
    for i, gname in enumerate(graphs):
        for tag, lab, col, off in proc:
            e = D['gamma'].get(f'{gname}_{tag}')
            if not e:
                continue
            v = np.asarray(e['values']); y = i + off; mins.append(float(v.min())); means.append(float(v.mean()))
            ax.boxplot([v], positions=[y], vert=False, widths=0.30, whis=(0, 100), showfliers=False, patch_artist=True,
                       boxprops=dict(facecolor=mcolors.to_rgba(col, 0.35), edgecolor=col, linewidth=0.8),
                       medianprops=dict(color=col, linewidth=1.3), whiskerprops=dict(color=col, linewidth=0.8),
                       capprops=dict(color=col, linewidth=0.8), manage_ticks=False, zorder=3)
            if i == 0:
                ax.text(v.max() + 0.008, y, lab, va='center', ha='left', fontsize=fs(6.3), color=S.INK2)
    gmin = min(mins)
    ax.axvline(gmin, color=S.GREY, linewidth=0.7, linestyle=S.DASH, zorder=2)
    ax.text(gmin + 0.006, -0.72, f'min {gmin:.3f}', fontsize=5.5 if small else 6.0, color=S.MUTED, ha='left', va='top')
    ax.set_yticks(range(len(graphs))); ax.set_yticklabels([NAME[gname] for gname in graphs])
    ax.set_ylim(len(graphs) - 0.45, -0.85); ax.set_xlim(0.7, 1.095 if small else 1.065); ax.set_xticks([0.7, 0.8, 0.9, 1.0])
    ax.grid(axis='y', visible=False); ax.tick_params(axis='y', length=0)
    ax.set_xlabel('ratio $\\gamma$' if small else 'ratio $\\gamma$ along the greedy steps')
    S.save_grid(fig, axs, 'analysis', ['Single nodes', 'Sandwich bounds', 'Greedy ratio $\\gamma$'], [3], OUT,
                **({'subfont': 'scriptsize'} if small else {}))
    plt.close(fig)
    sw = (gu >= m - 1e-4).mean(), (lo <= m + 1e-4).mean()
    gfl = np.floor(min(mins) * 100) / 100
    return dict(spearman=f'{rho:.3f}', gammamin=f'{gfl:.2f}', gammabound=f'{np.floor((1 - np.exp(-gfl)) * 100) / 100:.2f}',
                gammameanmin=f'{min(means):.2f}', gammameanmax=f'{max(means):.2f}', sandwichok=f'{100 * min(sw):.0f}',
                sandwichn=str(len(m)), singlen=str(len(s)), ana_widths=[round(cuts[i + 1] - cuts[i], 4) for i in range(3)])


if __name__ == '__main__':
    fig_spread()
    fig_curves()
    fig_large()
    fig_knobs()
    st = fig_analysis()
    json.dump({k: v for k, v in (st or {}).items() if not k.endswith('widths')}, open(R + 'fig_macros.json', 'w'))
    print('figures written to', OUT, st)

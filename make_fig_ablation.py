"""Ablation figure (version 2 of the paper) as grouped bars: one panel per diffusion process (IC: evaluator of the IMGNN
benchmark, WC: weighted cascade), one group per configuration at the 10% budget and one bar per graph, the spread as a
percentage of ReachNet (dashed line at 100), and a red box around the score-and-rank control (no push, one round: the
top K gradient coordinates at x = 0). Colours of the sample figure the author chose (blue #6B94C4 and red #D67878, measured
from it, with edges in the opaque colours #4C72B0 and #C44E52) and a muted gold of the same style for the third graph
(dataviz validator: lightness band, colour-blind and normal-vision separation pass; the sample's blue is below the
chroma floor, and the darker edges give every bar contrast against the page). Drawn at the width of the real-cascade
figure (4.2 in).
Writes <PAPER_DIR>/figs/ablation_{0,1,legend}.pdf and ablation_grid.tex."""
import json, os, sys
import numpy as np
_H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _H)
import figstyle as S
from figstyle import plt
from matplotlib.patches import Patch, Rectangle

OUT = os.environ.get('PAPER_DIR', os.path.join(_H, '..', 'paper')) + '/figs/'
AB = json.load(open(os.path.join(_H, 'results', 'ablation.json')))
GRAPHS = [('cora_ml', 'Cora_ML', '#6B94C4', '#4C72B0'),          # (key, name, fill, edge)
          ('CA-GrQc', 'CA-GrQc', '#D67878', '#C44E52'),
          ('power_grid', 'Power Grid', '#D1AD55', '#B18B2C')]
GROUPS = [('w/o\npush', 'no push'), ('w/o\nrefresh', 'rounds=1'), ('w/o push\n+ refresh', 'rounds=1, no push (top-K)'),
          ('depth\n$D=1$', 'depth=1'), ('ReachNet', 'default')]
CONTROL = 2                                                       # the score-and-rank control, boxed
PANELS = [('p1', 'IC', (50, 102), [50, 60, 70, 80, 90, 100]), ('p2', 'WC', (85, 101.5), [85, 90, 95, 100])]
BUDGET, REF = '0.10', 'default'
BOX = '#E31A1C'

S.setup()
FW = 4.20
H_AX, BOT, TOP = 1.02, 0.36, 0.04
LEFT, GAP, RM = 0.40, 0.30, 0.03
pw = (FW - LEFT - GAP - RM) / 2
fig = plt.figure(figsize=(FW, BOT + H_AX + TOP))
axes = [S.axes_in(fig, LEFT + i * (pw + GAP), BOT, pw, H_AX) for i in range(2)]
x = np.arange(len(GROUPS)); bw = 0.26
for ax, (proto, name, ylim, ticks) in zip(axes, PANELS):
    for j, (g, _, fill, edge) in enumerate(GRAPHS):
        ref = AB[f'{proto}_{g}'][REF][BUDGET]['spread']
        v = [100 * AB[f'{proto}_{g}'][key][BUDGET]['spread'] / ref for _, key in GROUPS]
        ax.bar(x + (j - 1) * (bw + 0.02), [vi - ylim[0] for vi in v], bw, bottom=ylim[0], color=fill, edgecolor=edge,
               linewidth=0.6, zorder=3)
    ax.axhline(100, color=S.INK2, linewidth=0.85, linestyle=(0, (4, 2.5)), zorder=4)
    dy = 0.006 * (ylim[1] - ylim[0])
    ax.add_patch(Rectangle((CONTROL - 0.47, ylim[0] + dy), 0.94, ylim[1] - ylim[0] - 2 * dy, fill=False, edgecolor=BOX,
                           linewidth=1.1, zorder=5))
    ax.set_xlim(-0.55, len(GROUPS) - 0.45); ax.set_ylim(*ylim); ax.set_yticks(ticks)
    ax.set_xticks(x); ax.set_xticklabels([lab for lab, _ in GROUPS], fontsize=5.8, linespacing=1.0)
    ax.tick_params(axis='x', length=0, pad=2.5)
    ax.grid(axis='x', visible=False)
axes[0].set_ylabel('% of ReachNet')
S.save_grid(fig, axes, 'ablation', [n for _, n, _, _ in PANELS], [2], OUT,
            handles=[Patch(facecolor=f, edgecolor=e, linewidth=0.6) for _, _, f, e in GRAPHS],
            labels=[n for _, n, _, _ in GRAPHS], lncol=3, subfont='scriptsize')
print('ablation figure written to', OUT)

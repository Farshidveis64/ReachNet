"""Figure of the real-cascade experiment (RQ2): held-out negative log-likelihood of the gate assignments relative to
one constant gate, against the number of training cascades, on the three cascade sets; mean and standard deviation
over five random splits (three for Douban). Visual system of figstyle.py.
Also writes the numbers used in the text to results/real_summary.json."""
import json, glob, os, sys, collections, numpy as np
_H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _H)
import figstyle as S
from figstyle import plt

R = os.path.join(_H, 'results', 'pc', 'real') + '/'
OUT = os.environ.get('PAPER_DIR', os.path.join(_H, '..', 'paper')) + '/figs/'
DS = [('christianity', 'Christianity'), ('android', 'Android'), ('douban', 'Douban')]
SER = ['ReachNet-L', 'ReachNet-L+co', 'per-edge']
S.setup()

MAXSPLIT = {'douban': 3}                      # Douban: the first three splits (its runs take longest), the others: five
runs = collections.defaultdict(list)
for f in glob.glob(R + '*.json'):
    d = json.load(open(f))
    if d['seed'] >= MAXSPLIT.get(d['dataset'], 5):
        continue
    tag = 'all' if not os.path.basename(f)[:-5].endswith(('n30', 'n100')) else str(d['ntrain'])
    runs[(d['dataset'], tag)].append(d)

summary = {}
DODGE = {'ReachNet-L': -0.07, 'ReachNet-L+co': 0.0, 'per-edge': 0.07}
SMALL = os.environ.get('REACHNET_REAL_SMALL') == '1'     # version 2 of the paper: panels of the size of the six-panel rows
FW, FH = (4.35, 1.35) if SMALL else (S.W, 1.70)
fig, axes = plt.subplots(1, 3, figsize=(FW, FH))
for ax, (ds, title) in zip(axes, DS):
    xs = [t for t in ('30', '100', 'all') if runs.get((ds, t))]
    ax.axhline(0, color=S.GREY, linewidth=1.0, zorder=2)
    for key, z in (('per-edge', 3), ('ReachNet-L+co', 4), ('ReachNet-L', 5)):
        mean, sd = [], []
        for t in xs:
            rel = [100 * (r['results'][key]['nll'] / r['results']['constant']['nll'] - 1) for r in runs[(ds, t)]]
            mean.append(np.mean(rel)); sd.append(np.std(rel, ddof=1) if len(rel) > 1 else 0)
        S.line(ax, np.arange(len(xs)) + DODGE[key], mean, key, yerr=sd, zorder=z)   # small horizontal offsets keep the whiskers apart
    ax.set_xticks(range(len(xs))); ax.set_xticklabels(xs); ax.set_xlim(-0.3, len(xs) - 0.7)
    ax.set_xlabel('training cascades')
    for t in xs:
        Sm = {}
        for key in ('ReachNet-L', 'ReachNet-L+co', 'per-edge', 'credit', 'constant', 'WC'):
            v = [r['results'][key]['nll'] for r in runs[(ds, t)]]; a = [r['results'][key]['auc'] for r in runs[(ds, t)]]
            Sm[key] = dict(nll=float(np.mean(v)), nll_sd=float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, auc=float(np.mean(a)),
                           auc_sd=float(np.std(a, ddof=1)) if len(a) > 1 else 0.0, n_splits=len(v))
        summary[f'{ds}|{t}'] = dict(methods=Sm, ntrain=runs[(ds, t)][0]['ntrain'], n=runs[(ds, t)][0]['n'], m=runs[(ds, t)][0]['m'])
axes[0].set_ylabel('NLL change (%)' if SMALL else 'NLL vs. constant gate (%)')
if SMALL:
    fig.subplots_adjust(left=0.11, right=0.995, bottom=0.40 / FH, top=1 - 0.15 / FH, wspace=0.42)
else:
    fig.subplots_adjust(left=0.075, right=0.995, bottom=0.22, top=0.97, wspace=0.30)
S.save_grid(fig, list(axes), 'real', [t for _, t in DS], [3], OUT,
            handles=[S.handle(k) for k in SER + ['constant']], labels=[S.SER[k][0] for k in SER + ['constant']], lncol=4,
            **({'subfont': 'scriptsize'} if SMALL else {}))
json.dump(summary, open(os.path.join(_H, 'results', 'real_summary.json'), 'w'), indent=1)
print({k: (v['ntrain'], {m: round(x['nll'], 4) for m, x in v['methods'].items()}) for k, v in summary.items()})

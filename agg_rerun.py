"""Collects the re-run measurements into results/agg.json:
  agg[bench][f'{model}|{graph}|{ratio}'][method] = dict(mean, std, n, values)   (spreads in % of the nodes)
Sources: results/rerun_eval.json (small graphs, evaluated here), results/pc/large/<graph>.json (large graphs, evaluated on
the workstation), results/him_seeds.json (ReachNet-L, five runs). Significance: Welch's t-test of ReachNet (or ReachNet-L)
against the best re-run baseline of each setting."""
import os, json, glob, numpy as np
from scipy import stats
A = {}


def put(bench, key, method, vals):
    vals = [float(v) for v in vals]
    A.setdefault(bench, {}).setdefault(key, {})[method] = dict(mean=float(np.mean(vals)), std=float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                                                               n=len(vals), values=vals)


R = json.load(open('results/rerun_eval.json')) if os.path.exists('results/rerun_eval.json') else {}
for k, rec in R.items():
    bench, method, g, model, r = k.split('|')
    put(bench, f'{model}|{g}|{r}', method, [v['spread'] for v in rec.values()])
for f in glob.glob('results/pc/large/*.json'):
    g = os.path.basename(f)[:-5]; ev = json.load(open(f)).get('eval', {})
    groups = {}
    for k, v in ev.items():
        method, model, r, run = k.split('|')
        groups.setdefault((method, model, r), []).extend(v.get('values', [v['spread']]) if model == 'IC' else [v['spread']] * (5 if method in ('ReachNet', 'ReachNet-N', 'Degree', 'ToupleGDD') else 1))
    for (method, model, r), vals in groups.items():
        put('imgnn', f'{model}|{g}|{r}', method, vals)
if os.path.exists('results/him_seeds.json'):
    H = json.load(open('results/him_seeds.json')); groups = {}
    for k, v in H.items():
        model, g, s = k.split('|')
        for r, x in v.items():
            if isinstance(x, dict) and 'spread' in x:
                groups.setdefault((model, g, r), []).append(x['spread'])
    for (model, g, r), vals in groups.items():
        put('him', f'{model}|{g}|{r}', 'ReachNet-L', vals)
OURS = ('ReachNet', 'ReachNet-N', 'ReachNet-L')
for bench, D in A.items():
    for key, M in D.items():
        base = {m: v for m, v in M.items() if m not in OURS and m != 'Degree'}
        if not base:
            continue
        bm = max(base, key=lambda m: base[m]['mean']); M['_best_baseline'] = bm
        for o in OURS:
            if o in M and M[o]['n'] > 1 and base[bm]['n'] > 1:
                t, p = stats.ttest_ind(M[o]['values'], base[bm]['values'], equal_var=False)
                M[o]['vs_best'] = dict(baseline=bm, diff=M[o]['mean'] - base[bm]['mean'], p=float(p) if np.isfinite(p) else (0.0 if M[o]['mean'] != base[bm]['mean'] else 1.0))
json.dump(A, open('results/agg.json', 'w'), indent=1)
for bench, D in A.items():
    print(bench, len(D), 'settings;', sum(len(v) for v in D.values()), 'method entries')

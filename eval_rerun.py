"""Evaluates the seed sets of the re-run baselines (and five evaluation streams for ReachNet) on the small graphs with
the validated evaluators. Seed files: <dir>/<METHOD>/<graph>_<model>_<ratio>_s<run>.txt. Run r is evaluated with
simulation stream 1+r (1,000 runs). IMGNN benchmark (P1): model IC = its IC evaluator, LT = its deterministic threshold
evaluator. HIM benchmark: models WIC, WLT with the hidden parameters shipped with HIM's code.
Output: results/rerun_eval.json, key bench|method|graph|model|ratio -> list of spreads (%) over runs."""
import sys, os, glob, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rn.protocols import P1
from rn.him import HIMWIC, HIMWLT
src = sys.argv[1]; F = 'results/rerun_eval.json'; RUNS = 1000
out = json.load(open(F)) if os.path.exists(F) else {}
P1G = {'netscience', 'cora_ml', 'CA-GrQc'}; HIMG = {'cora_ml', 'power_grid', 'facebook', 'github'}
cache = {}
IC_ONLY = ('SUBSIM', 'ToupleGDD')      # codes without an LT option enter the LT settings with their IC seed sets


def ev_obj(bench, g, model):
    k = (bench, g, model)
    if k not in cache:
        cache[k] = P1(g) if bench == 'imgnn' else (HIMWIC(g) if model == 'WIC' else HIMWLT(g))
    return cache[k]


def clean(s, n, K):
    bad = int(((s < 0) | (s >= n)).sum()); s = s[(s >= 0) & (s < n)]
    _, first = np.unique(s, return_index=True); s = s[np.sort(first)][:K].astype(np.int32)
    return s, bad


for f in sorted(glob.glob(os.path.join(src, '*', '*_s*.txt'))):
    method = os.path.basename(os.path.dirname(f)); base = os.path.basename(f)[:-4]
    g, model, r, run = base.rsplit('_', 3); run = int(run[1:])
    if run >= 5:                       # test runs of the drivers (seeds 98, 99) are not part of the experiment
        continue
    if model in ('IC', 'LT') and g in P1G:
        bench = 'imgnn'
    elif model in ('WIC', 'WLT') and g in HIMG:
        bench = 'him'
    else:
        continue
    key = f'{bench}|{method}|{g}|{model}|{r}'
    rec = out.setdefault(key, {})
    ic_only = bench == 'imgnn' and method in IC_ONLY and model == 'IC'      # no LT option: its IC seeds under LT
    lt_rec = out.setdefault(f'imgnn|{method}|{g}|LT|{r}', {}) if ic_only else None
    if str(run) in rec and (not ic_only or str(run) in lt_rec):
        continue
    E = ev_obj(bench, g, model); n = E.n; K = int(n * float(r))
    s, bad = clean(np.loadtxt(f, dtype=np.int64, ndmin=1), n, K)
    if ic_only and str(run) not in lt_rec:
        lt_rec[str(run)] = dict(spread=100 * E.ft(s) / n, k=int(len(s)), K=K, invalid=bad, from_model='IC')
        json.dump(out, open(F, 'w'), indent=1)
    if str(run) in rec:
        continue
    if bench == 'imgnn':
        v = E.ic(s, RUNS, seed=1 + run)[0] if model == 'IC' else E.ft(s)
    else:
        v = E.spread(s, RUNS, seed=1 + run)[0]
    rec[str(run)] = dict(spread=100 * v / n, k=int(len(s)), K=K, invalid=bad)
    json.dump(out, open(F, 'w'), indent=1)
    print(key, run, f'{100 * v / n:.2f}', f'k={len(s)}/{K}' + (f' invalid={bad}' if bad else ''), flush=True)

"""WIC setting of the HIM benchmark: ReachNet's selection with the true hidden probabilities (oracle gates) and with
their mean only (level), against the learned gates of ReachNet-L (results/agg.json). Spread: 1000 simulations per
stream, streams 1..5 (as the five trainings of ReachNet-L)."""
import sys, os, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from rn.him import HIMWIC
from rn.core import select
out = {}
for name in sys.argv[1].split(','):
    H = HIMWIC(name); n = H.n; pm = float(H.inst.p.mean()); out[name] = dict(p_mean=pm, n=int(n))
    for frac in (0.01, 0.05, 0.10):
        K = int(n * frac); r = {}
        for lab, sd in (('oracle', select(H.inst, K)), ('level', select(H.topo, K, gate=np.full(H.topo.m, pm, np.float32)))):
            v = [100 * H.spread(sd, 1000, seed=1 + s)[0] / n for s in range(5)]
            r[lab] = dict(mean=float(np.mean(v)), std=float(np.std(v, ddof=1)), values=v)
        out[name][f'{frac:.2f}'] = r
        print(name, frac, {k: round(x['mean'], 2) for k, x in r.items()}, flush=True)
json.dump(out, open(os.path.join(HERE, 'results', 'wic_oracle.json'), 'w'), indent=1)

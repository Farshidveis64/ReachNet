"""Sensitivity of ReachNet to its depth D and push tolerance tau (IC; both protocols; budgets 1, 5, 10%).
Spread (%) from 1,000 simulations (generator seed 1) and selection time (s, median of 3, two threads)."""
import sys, json, time, statistics, numpy as np
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from rn.protocols import P1, P2
from rn.core import select
names = sys.argv[1].split(','); runs = int(sys.argv[2]); path = sys.argv[3]
base = dict(rounds=20, depth=3, mode='nb', hops=2, tol=0.02)
variants = {f'D={d}': dict(depth=d) for d in (1, 2, 3, 4, 5, 6)}
variants.update({f'tau={t:g}': dict(tol=t) for t in (0.0, 0.005, 0.01, 0.05, 0.1, 0.2)})
out = {}
for proto, cls in (('p1', P1), ('p2', P2)):
    for name in names:
        P = cls(name); n = P.n; res = {}
        select(P.inst, 5, **base)
        for vn, kw in variants.items():
            cfg = dict(base); cfg.update(kw); r = {}
            for frac in (0.01, 0.05, 0.10):
                K = int(n * frac); ts = []
                for _ in range(3):
                    t = time.time(); s = select(P.inst, K, **cfg); ts.append(time.time() - t)
                m, se = P.ic(s, runs, seed=1)
                r[f'{frac:.2f}'] = dict(spread=100 * m / n, se=100 * se / n, time=statistics.median(ts))
            res[vn] = r
        out[f'{proto}_{name}'] = res; json.dump(out, open(path, 'w'), indent=1)
        print(proto, name, ' | '.join(f"{k}: {v['0.05']['spread']:.2f} ({v['0.05']['time']*1000:.0f}ms)" for k, v in res.items()), flush=True)

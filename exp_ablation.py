"""Ablations of ReachNet under both protocols (IC). Spread (%) at 5% and 10% seeds."""
import sys, json, numpy as np
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from rn.protocols import P1, P2
from rn.core import select
names = sys.argv[1].split(','); runs = int(sys.argv[2]); out = {}
base = dict(rounds=20, depth=3, mode='nb', hops=2, tol=0.02, schedule='uniform')
variants = {'default': {}}
for d in (1, 2, 4, 5): variants[f'depth={d}'] = dict(depth=d)
for r in (1, 2, 5, 10, 50): variants[f'rounds={r}'] = dict(rounds=r)
variants['rounds=K (sequential)'] = dict(rounds=10 ** 9)
variants['closure=node-level'] = dict(mode='mf')
variants['no push'] = dict(hops=0)
variants['push 1 hop'] = dict(hops=1)
variants['push 3 hops'] = dict(hops=3)
variants['geometric schedule'] = dict(schedule='geometric')
variants['rounds=1, no push (top-K)'] = dict(rounds=1, hops=0)
for proto, cls in (('p1', P1), ('p2', P2)):
    for name in names:
        P = cls(name); n = P.n; res = {}
        for vn, kw in variants.items():
            cfg = dict(base); cfg.update(kw); r = {}
            for frac in (0.01, 0.05, 0.10):
                K = int(n * frac); s = select(P.inst, K, **cfg); assert len(set(s.tolist())) == K
                m, se = P.ic(s, runs, seed=1); r[f'{frac:.2f}'] = dict(spread=100 * m / n, se=100 * se / n)
            res[vn] = r
        out[f'{proto}_{name}'] = res
        print(proto, name, ' | '.join(f"{k}: {v['0.05']['spread']:.2f}/{v['0.10']['spread']:.2f}" for k, v in res.items()), flush=True)
        json.dump(out, open('results/ablation.json', 'w'), indent=1)

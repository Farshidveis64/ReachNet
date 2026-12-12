"""Threshold column of Protocol A: second relaxation of our family (linear, i.e. random-threshold LT with weights
1/deg) and best-of-two selection by the exact (deterministic) FT spread. Also adds the LT-sampling RIS baseline
where it is missing. Updates results/main_p1_<graph>.json in place."""
import sys, time, json, os, numpy as np
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from rn.protocols import P1
from rn.core import select
from rn.ris import opim_c
from rn.graph import Instance
for name in sys.argv[1].split(','):
    P = P1(name); n, inst = P.n, P.inst; path = f'results/main_p1_{name}.json'; out = json.load(open(path))
    gate = (1.0 / np.maximum(P.ft_den, 1.0))[inst.dst].astype(np.float32)
    select(inst, 3, rounds=2, lin=True, gate=gate)
    for frac in (0.01, 0.05, 0.10):
        K = int(n * frac); e = out[f'FT@{frac:.2f}']
        if 'ReachNet-FT-env' not in e: e['ReachNet-FT-env'] = dict(e['ReachNet'])
        t = time.time(); s = select(inst, K, rounds=20, depth=3, mode='nb', lin=True, gate=gate); dt = time.time() - t
        e['ReachNet-FT-lin'] = dict(spread=100 * P.ft(s) / n, se=0.0, time=dt)
        env, lin = e['ReachNet-FT-env'], e['ReachNet-FT-lin']
        best = env if env['spread'] >= lin['spread'] else lin
        e['ReachNet'] = dict(spread=best['spread'], se=0.0, time=env['time'] + lin['time'], chosen='env' if best is env else 'lin')
        if 'RIS' not in e:
            li = Instance(n, inst.src.astype(np.int64), inst.dst.astype(np.int64), (1.0 / np.maximum(np.bincount(inst.dst, minlength=n), 1))[inst.dst], need_rev=False)
            t = time.time(); r = opim_c(li, K, lt=True, seed=3, cap_entries=120_000_000); dt = time.time() - t
            e['RIS'] = dict(spread=100 * P.ft(r['seeds']) / n, se=0.0, time=dt, alpha=r['alpha'], theta=r['theta'], capped=r['capped']); del li
        print(name, f'{frac:.0%}', f"env {env['spread']:.2f} | lin {lin['spread']:.2f} | best {e['ReachNet']['spread']:.2f} ({e['ReachNet']['chosen']}) | RIS-LT {e['RIS']['spread']:.2f} | Degree {e['Degree']['spread']:.2f}", flush=True)
        json.dump(out, open(path, 'w'), indent=1)

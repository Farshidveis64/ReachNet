"""Efficiency. Must run on an otherwise idle machine. Median of 3 repetitions; JIT compiled beforehand.
usage: exp_scale.py <dataset> <protocol> [edge-scaling:0|1]"""
import sys, time, json, os, resource, numpy as np
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from rn.protocols import P1, P2
from rn.graph import custom_instance
from rn.core import select
from rn.ris import opim_c
name, proto = sys.argv[1], sys.argv[2]; scaling = len(sys.argv) > 3 and sys.argv[3] == '1'
REPS = int(sys.argv[4]) if len(sys.argv) > 4 else 3
path = 'results/scale.json'; out = json.load(open(path)) if os.path.exists(path) else {}
t = time.time(); P = (P1 if proto == 'p1' else P2)(name); tload = time.time() - t; inst = P.inst; n = inst.n
select(inst, 3, rounds=2); select(inst, 3, rounds=2, mode='mf'); opim_c(inst, 3, theta_fixed=500)
key = f'{proto}_{name}'; res = out.get(key, {}); res['n'] = n; res['m'] = int(inst.m); res['reps'] = REPS; res['build_instance_s'] = tload
for frac in (0.01, 0.05, 0.10):
    K = int(n * frac); r = {}
    for label, kw in (('ReachNet', dict(mode='nb')), ('ReachNet-mf', dict(mode='mf'))):
        ts = []; br = None
        for rep in range(REPS):
            t = time.time(); s, info = select(inst, K, return_info=True, **kw); ts.append(time.time() - t); br = info
        r[label] = dict(time=float(np.median(ts)), times=ts, t_pass=br['t_pass'], t_pick=br['t_pick'])
    if proto == 'p2':
        ts = []; a = None
        for rep in range(REPS):
            t = time.time(); a = opim_c(inst, K, eps=0.1, seed=rep, cap_entries=150_000_000); ts.append(time.time() - t)
        r['RIS (OPIM-C)'] = dict(time=float(np.median(ts)), times=ts, alpha=a['alpha'], theta=a['theta'], capped=a['capped'])
    res[f'{frac:.2f}'] = r
    print(key, frac, {k: round(v['time'], 2) for k, v in r.items()}, flush=True)
res['peak_rss_mb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
out[key] = res; json.dump(out, open(path, 'w'), indent=1)
if scaling:
    rng = np.random.default_rng(0); sc = {}
    for q in (0.125, 0.25, 0.5, 0.75, 1.0):
        keep = rng.random(inst.m) < q if q < 1 else np.ones(inst.m, bool)
        sub = custom_instance(n, inst.src[keep].astype(np.int64), inst.dst[keep].astype(np.int64), inst.p[keep].astype(np.float64))
        ts = []
        for rep in range(REPS):
            t = time.time(); select(sub, int(0.01 * n)); ts.append(time.time() - t)
        sc[str(q)] = dict(m=int(sub.m), time=float(np.median(ts))); print('scaling', q, sub.m, round(sc[str(q)]['time'], 2), flush=True)
    out[key + '_edge_scaling'] = sc; json.dump(out, open(path, 'w'), indent=1)

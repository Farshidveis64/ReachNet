"""Main spread/time experiment. usage: exp_main.py <protocol:p1|p2> <dataset> <runs> [methods]
Writes results/main_<protocol>_<dataset>.json ; every number in the paper's main tables comes from these files."""
import sys, time, json, os, numpy as np
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from rn.protocols import P1, P2
from rn.core import select
from rn.ft import select_ft
from rn.ris import opim_c

proto, name, runs = sys.argv[1], sys.argv[2], int(sys.argv[3])
methods = sys.argv[4].split(',') if len(sys.argv) > 4 else ['Degree', 'RIS', 'ReachNet']
cap = int(float(os.environ.get('RIS_CAP', 1.5e8)))            # RR-set memory budget (entries, int32) per collection
hi_theta = int(float(os.environ.get('RIS_HI', 2e6)))
P = P1(name) if proto == 'p1' else P2(name)
n, inst = P.n, P.inst
deg = np.bincount(inst.src, minlength=n)                       # out-degree of the diffusion instance
path = f'results/main_{proto}_{name}.json'
out = json.load(open(path)) if os.path.exists(path) else {}
select(inst, 3, rounds=2); select(inst, 3, rounds=2, mode='mf'); select(inst, 3, rounds=2, lin=True); select(inst, 3, rounds=2, lin=True, mode='mf')
if any(m_.startswith('RIS') for m_ in methods): opim_c(inst, 3, theta_fixed=500, cap_entries=cap); opim_c(inst, 3, theta_fixed=500, lt=True, cap_entries=cap)
if proto == 'p1': select_ft(P, 3, rounds=2); P.ic([0], 2); P.ft([0])
else: P.ic([0], 2); P.lt([0], 2)
models = ['IC', 'FT'] if proto == 'p1' else ['IC', 'LT']
print(f'== {proto} {name} {inst.dims()} methods={methods}', flush=True)
for model in models:
    for frac in (0.01, 0.05, 0.10):
        K = int(n * frac); key = f'{model}@{frac:.2f}'; res = out.get(key, {})
        def ev(s):
            if model == 'IC': m, se = P.ic(s, runs, seed=1)
            elif model == 'LT': m, se = P.lt(s, runs, seed=1)
            else: m, se = P.ft(s), 0.0
            return 100 * m / n, 100 * se / n
        for meth in methods:
            extra = {}
            t = time.time()
            if meth == 'Degree': s = np.argsort(-deg, kind='stable')[:K]
            elif meth == 'RIS':
                if model == 'FT':                      # no RR-set sampler exists for the deterministic threshold model:
                    r = opim_c(inst.__class__(n, inst.src.astype(np.int64), inst.dst.astype(np.int64), (1.0 / np.maximum(np.bincount(inst.dst, minlength=n), 1))[inst.dst]), K, lt=True, seed=3, cap_entries=cap)   # LT-RIS with weights 1/deg, as the published baselines do
                else: r = opim_c(inst, K, eps=0.1, lt=(model == 'LT'), seed=3, cap_entries=cap)
                s = r['seeds']; extra = dict(alpha=r['alpha'], theta=r['theta'], capped=r['capped'])
            elif meth == 'ReachNet':
                if model == 'FT': s = select_ft(P, K, rounds=20, depth=2, verify=64, eta=0.3, residual=True)
                else: s = select(inst, K, rounds=20, depth=3, mode='nb', lin=(model == 'LT'))
            elif meth == 'RIS-hi':
                if model == 'FT': continue
                r = opim_c(inst, K, theta_fixed=hi_theta, lt=(model == 'LT'), seed=4, cap_entries=cap); s = r['seeds']; extra = dict(alpha=r['alpha'], theta=r['theta'], capped=r['capped'])
            elif meth == 'ReachNet-mf':
                if model == 'FT': continue
                s = select(inst, K, rounds=20, depth=3, mode='mf', lin=(model == 'LT'))
            dt = time.time() - t
            assert len(set(np.asarray(s).tolist())) == K
            sp, se = ev(s); res[meth] = dict(spread=sp, se=se, time=dt, **extra)
            np.save(f'results/seeds/{proto}_{name}_{model}_{frac:.2f}_{meth}.npy', np.asarray(s))
        out[key] = res
        print(f'  {key} K={K}: ' + ' | '.join(f"{k} {v['spread']:.2f} ({v['time']:.2f}s)" for k, v in res.items()), flush=True)
        json.dump(out, open(path, 'w'), indent=1)

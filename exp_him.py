"""HIM's WIC setting (hidden edge probabilities), evaluated with HIM's evaluator semantics.
ReachNet-L sees only the topology and 30 observed cascades (the budget HIM uses)."""
import sys, time, json, numpy as np, torch
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__))); torch.set_num_threads(1)
from rn.him import HIMWIC
from rn.core import select
from rn.ris import opim_c
from rn.learn import sample_cascades, train_gates
import os
out = json.load(open('results/him_wic.json')) if os.path.exists('results/him_wic.json') else {}
for name in sys.argv[1].split(','):
    H = HIMWIC(name); n = H.n; out.setdefault(name, {})
    rng = np.random.default_rng(0)
    t = time.time(); X, Y = sample_cascades(H.inst, 30, rng, max_depth=99, plateau_stop=True); tc = time.time() - t
    t = time.time(); net, nll = train_gates([(H.topo, X, Y)], depth=4, epochs=200, batch=10, seed=0); tt = time.time() - t
    g = net.gates(H.topo)
    out[name]['learn'] = dict(cascades=30, cascade_time=tc, train_time=tt, nll=nll, gate_mean=float(g.mean()), true_mean=float(H.inst.p.mean()), params=sum(p.numel() for p in net.parameters()))
    print(f'== {name} n={n} m={len(H.und)}  learned gate mean {g.mean():.3f} (true mean p {H.inst.p.mean():.3f}), train {tt:.1f}s', flush=True)
    for frac in (0.01, 0.05, 0.10):
        if f'{frac:.2f}' in out[name]: continue
        K = int(n * frac); res = {}
        cand = {'Random': lambda: np.random.default_rng(1).choice(n, K, replace=False),
                'Degree': lambda: np.argsort(-H.deg, kind='stable')[:K],
                'RIS (true p)': lambda: opim_c(H.inst, K, eps=0.1, seed=3, cap_entries=60_000_000)['seeds'],
                'ReachNet (true p)': lambda: select(H.inst, K),
                'ReachNet-L (30 cascades)': lambda: select(H.topo, K, gate=g)}
        for k, fn in cand.items():
            t = time.time(); s = fn(); dt = time.time() - t
            x = H.spread(s, 1000, seed=1, raw=True)
            res[k] = dict(spread=100 * x.mean() / n, std=100 * x.std() / n, se=100 * x.std() / n / np.sqrt(len(x)), time=dt)
        out[name][f'{frac:.2f}'] = res
        print(f'  {frac:.0%}: ' + ' | '.join(f"{k} {v['spread']:.2f}±{v['std']:.2f}" for k, v in res.items()), flush=True)
    json.dump(out, open('results/him_wic.json', 'w'), indent=1)

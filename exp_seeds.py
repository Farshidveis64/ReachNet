"""Variability of the learned gates: five independent trainings (different cascade samples and initialisations)
on Cora_ML, each applied zero-shot to the target graphs. Reports mean and standard deviation of the spread."""
import sys, time, json, os, numpy as np, torch
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__))); torch.set_num_threads(2)
from rn.protocols import P1, P2
from rn.core import select
from rn.learn import sample_cascades, train_gates
SEEDS = [0, 1, 2, 3, 4]; runs = 1000
plan = {'p2': ['netscience', 'CA-GrQc', 'power_grid', 'youtube'], 'p1': ['netscience', 'CA-GrQc', 'power_grid']}
path = 'results/learn_seeds.json'; out = json.load(open(path)) if os.path.exists(path) else {}
for proto, cls, cap in (('p2', P2, 0), ('p1', P1, 49)):
    Ptr = cls('cora_ml'); nets = []
    for s in SEEDS:
        X, Y = sample_cascades(Ptr.inst, 200, np.random.default_rng(1000 + s), max_depth=cap)
        net, nll = train_gates([(Ptr.inst, X, Y)], depth=4, epochs=150, seed=s); nets.append(net)
        print(proto, 'trained seed', s, 'nll', round(nll, 4), flush=True)
    for name in plan[proto]:
        key = f'{proto}_{name}'
        if key in out: continue
        P = cls(name); n = P.n; res = {'corr': [float(np.corrcoef(net.gates(P.inst), P.inst.p)[0, 1]) for net in nets]}
        for frac in (0.01, 0.05, 0.10):
            K = int(n * frac); true = 100 * P.ic(select(P.inst, K), runs, seed=1)[0] / n
            vals = [100 * P.ic(select(P.inst, K, gate=net.gates(P.inst)), runs, seed=1)[0] / n for net in nets]
            res[f'{frac:.2f}'] = dict(true=true, learned=vals, mean=float(np.mean(vals)), std=float(np.std(vals, ddof=1)))
        out[key] = res; json.dump(out, open(path, 'w'), indent=1)
        print(key, {f: (round(res[f]['true'], 2), round(res[f]['mean'], 2), round(res[f]['std'], 2)) for f in ('0.01', '0.05', '0.10')}, flush=True)

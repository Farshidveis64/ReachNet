"""Uncontended timing of cascade generation and gate training on Cora_ML (200 cascades, 150 epochs, one core)."""
import sys, time, json, numpy as np, torch
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__))); torch.set_num_threads(1)
from rn.protocols import P2
from rn.learn import sample_cascades, train_gates
P = P2('cora_ml'); rng = np.random.default_rng(0); sample_cascades(P.inst, 2, np.random.default_rng(1))
t = time.time(); X, Y = sample_cascades(P.inst, 200, rng); tc = time.time() - t
ts = []
for rep in range(3):
    t = time.time(); net, nll = train_gates([(P.inst, X, Y)], depth=4, epochs=150, seed=0); ts.append(time.time() - t)
json.dump(dict(cascade_time=tc, train_time=float(np.median(ts)), train_times=ts, nll=nll), open('results/traintime.json', 'w'))
print('cascades', tc, 'train', ts)

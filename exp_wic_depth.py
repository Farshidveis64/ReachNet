"""WIC: the learned gates of ReachNet-L (same protocol and seeds as exp_him_seeds.py), selection with the deployed depth
D=3 and with D=5. Spread with 1000 simulations, stream 1+s.
Usage: python exp_wic_depth.py cora_ml,power_grid,facebook,github"""
import sys, os, json, time, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from rn.him import HIMWIC
from rn.core import select
from rn.learn import sample_cascades, train_gates
F = os.path.join(HERE, 'results', 'wic_depth.json')
out = json.load(open(F)) if os.path.exists(F) else {}
for name in sys.argv[1].split(','):
    H = HIMWIC(name); n = H.n
    for s in range(5):
        key = f'{name}|{s}'
        if key in out: continue
        rng = np.random.default_rng(s)
        X, Y = sample_cascades(H.inst, 30, rng, max_depth=99, plateau_stop=True)
        t = time.time(); net, nll = train_gates([(H.topo, X, Y)], depth=4, epochs=200, batch=10, seed=s); tt = time.time() - t
        g = net.gates(H.topo); r = dict(train_s=tt)
        for frac in (0.01, 0.05, 0.10):
            K = int(n * frac)
            for D in (3, 5):
                sd = select(H.topo, K, gate=g, depth=D); m, se = H.spread(sd, 1000, seed=1 + s)
                r[f'{frac:.2f}|D{D}'] = 100 * m / n
        out[key] = r; json.dump(out, open(F, 'w'), indent=1)
        print(key, {k: round(v, 2) for k, v in r.items()}, flush=True)

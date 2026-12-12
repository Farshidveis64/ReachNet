"""ReachNet-L on the HIM benchmark with unknown parameters, five independent runs: run s samples its 30 observed cascades
with generator seed s, trains the gate network (WIC) or estimates the activation curve (WLT) from them, selects seeds,
and is evaluated with simulation stream 1+s (1,000 runs). Run 0 is the configuration of the main experiment."""
import sys, os, time, json, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); torch.set_num_threads(1)
from rn.him import HIMWIC, HIMWLT, sample_threshold_cascades, activation_curve, learned_spread
from rn.core import select
from rn.ft import select_threshold
from rn.learn import sample_cascades, train_gates
F = 'results/him_seeds.json'
out = json.load(open(F)) if os.path.exists(F) else {}
names = sys.argv[1].split(','); runs = [int(x) for x in sys.argv[2].split(',')]
for name in names:
    for s in runs:
        key = f'WIC|{name}|{s}'
        if key not in out:
            H = HIMWIC(name); n = H.n; rng = np.random.default_rng(s)
            X, Y = sample_cascades(H.inst, 30, rng, max_depth=99, plateau_stop=True)
            t = time.time(); net, nll = train_gates([(H.topo, X, Y)], depth=4, epochs=200, batch=10, seed=s); tt = time.time() - t
            g = net.gates(H.topo); r = dict(train_s=tt, gate_mean=float(g.mean()))
            for frac in (0.01, 0.05, 0.10):
                K = int(n * frac); t = time.time(); sd = select(H.topo, K, gate=g); dt = time.time() - t
                m, se = H.spread(sd, 1000, seed=1 + s); r[f'{frac:.2f}'] = dict(spread=100 * m / n, select_s=dt)
            out[key] = r; json.dump(out, open(F, 'w'), indent=1)
            print(key, {k: round(v['spread'], 2) for k, v in r.items() if isinstance(v, dict)}, flush=True)
        key = f'WLT|{name}|{s}'
        if key not in out:
            H = HIMWLT(name); n = H.n; r = {}
            for frac in (0.01, 0.05, 0.10):
                K = int(n * frac); cas = sample_threshold_cascades(H, 30, frac, np.random.default_rng(s)); curve = activation_curve(H, cas)
                est = lambda x: learned_spread(H, curve, x, 300, 11)
                t = time.time(); sd, info = select_threshold(H, K, est); dt = time.time() - t
                m, se = H.spread(sd, 1000, seed=1 + s); r[f'{frac:.2f}'] = dict(spread=100 * m / n, select_s=dt, chosen=info['theta'])
            out[key] = r; json.dump(out, open(F, 'w'), indent=1)
            print(key, {k: round(v['spread'], 2) for k, v in r.items()}, flush=True)

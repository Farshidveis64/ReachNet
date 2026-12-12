"""Same-machine timing for the HIM benchmark (WIC, hidden probabilities), next to the released HIM code
(him_timing_<graph>.json, written by the HIM timing driver): ReachNet-L samples the 30 observed cascades, trains
the gate network (200 epochs, as in exp_him.py) and selects seeds at 1, 5 and 10%. PyTorch and Numba use all cores
of the machine, as the HIM code does. Usage: python3 exp_him_time.py cora_ml,power_grid,facebook,github"""
import sys, os, time, json, numpy as np, torch, numba
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rn.him import HIMWIC
from rn.core import select
from rn.learn import sample_cascades, train_gates
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results', 'him_time_reachnet.json')
out = json.load(open(OUT)) if os.path.exists(OUT) else {}
for name in sys.argv[1].split(','):
    H = HIMWIC(name); n = H.n
    rng = np.random.default_rng(0)
    t = time.time(); X, Y = sample_cascades(H.inst, 30, rng, max_depth=99, plateau_stop=True); tc = time.time() - t
    t = time.time(); net, nll = train_gates([(H.topo, X, Y)], depth=4, epochs=200, batch=10, seed=0); tt = time.time() - t
    g = net.gates(H.topo)
    select(H.topo, max(1, n // 1000), gate=g)                      # compile the Numba kernels once
    sel = {}
    for frac in (0.01, 0.05, 0.10):
        K = int(n * frac); ts = []
        for _ in range(3):
            t = time.time(); select(H.topo, K, gate=g); ts.append(time.time() - t)
        sel[f'{frac:.2f}'] = float(np.median(ts))
    out[name] = dict(n=n, cascades=30, cascade_time=tc, train_time=tt, train_epochs=200, train_time_per_epoch=tt / 200,
                     select=sel, torch_threads=torch.get_num_threads(), numba_threads=numba.get_num_threads())
    print(f'{name}: n={n} cascades {tc:.2f}s, training {tt:.1f}s ({tt / 200:.2f}s per epoch), selection ' + ', '.join(f'{k}: {v:.2f}s' for k, v in sel.items()), flush=True)
    json.dump(out, open(OUT, 'w'), indent=1)

"""Edge-level closure is exact on trees (IC); node-level closure upper-bounds the simulated spread (Prop. 2a/2b)."""
import sys, json, numpy as np
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from rn.graph import custom_instance
from rn.core import forward_backward
from rn.sim import spread_ic, spread_lt
rng = np.random.default_rng(1); max_tree_err = 0.0; viol = 0; tot = 0
for trial in range(30):
    n = int(rng.integers(20, 200))
    par = np.array([rng.integers(0, i) for i in range(1, n)]); ch = np.arange(1, n)          # random recursive tree
    src = np.concatenate([par, ch]); dst = np.concatenate([ch, par]); pu = rng.uniform(0.1, 0.9, n - 1); p = np.concatenate([pu, pu])
    inst = custom_instance(n, src, dst, p)
    S = rng.choice(n, int(rng.integers(1, max(2, n // 8))), replace=False); x = np.zeros(n, np.float32); x[S] = 1
    mc, se = spread_ic(inst, S, 200000, 0, trial)
    F = float(forward_backward(inst, x, n, 'nb', grad=False)[0].astype(np.float64).sum())
    max_tree_err = max(max_tree_err, abs(F - mc) / max(4 * se, 1e-9))
for trial in range(40):                                                                        # general graphs: upper bound
    n = int(rng.integers(30, 120)); m = int(rng.integers(2 * n, 5 * n)); s = rng.integers(0, n, m); d = rng.integers(0, n, m); k = s != d
    key = np.unique(s[k] * n + d[k]); s, d = key // n, key % n
    lt = trial % 2 == 1; p = rng.uniform(0.05, 0.6, len(s))
    if lt: p = p / np.maximum(np.bincount(d, weights=p, minlength=n)[d], 1.0)
    inst = custom_instance(n, s, d, p); S = rng.choice(n, 4, replace=False); x = np.zeros(n, np.float32); x[S] = 1
    mc, se = (spread_lt(inst, S, 100000, trial) if lt else spread_ic(inst, S, 100000, 0, trial))
    F = float(forward_backward(inst, x, n, 'mf', lin=lt, grad=False)[0].astype(np.float64).sum())
    tot += 1; viol += int(F < mc - 4 * se)
print('edge-level closure on trees: max |F - MC| in units of 4*SE =', round(max_tree_err, 2), '(<= 1 means agreement)')
print('node-level upper bound violations:', viol, '/', tot)
d = json.load(open(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), 'results', '') + 'theory_checks.json')); d.update(tree_err=float(max_tree_err), ub_viol=int(viol), ub_checks=int(tot))
json.dump(d, open(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), 'results', '') + 'theory_checks.json', 'w'))

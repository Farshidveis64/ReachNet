"""Finite-difference check of the adjoint, and numerical check of monotone DR-submodularity."""
import numpy as np, sys
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from rn.graph import custom_instance
from rn.core import forward_backward
rng = np.random.default_rng(0)
worst = 0; viol = 0; checks = 0
for trial in range(40):
    n = int(rng.integers(8, 30)); m = int(rng.integers(n, 4 * n))
    s = rng.integers(0, n, m); d = rng.integers(0, n, m); k = s != d
    key = np.unique(s[k] * n + d[k]); s, d = key // n, key % n
    lin = trial % 2 == 1
    p = rng.uniform(0.05, 1.0, len(s))
    if lin:   # in-weights must sum to <= 1
        tot = np.bincount(d, weights=p, minlength=n); p = p / np.maximum(tot[d], 1.0) * rng.uniform(0.5, 1.0)
    inst = custom_instance(n, s, d, p)
    for mode in ('mf', 'nb'):
        for depth in (1, 2, 4):
            x = rng.uniform(0, 1, n).astype(np.float32); x[rng.random(n) < 0.2] = 1; x[rng.random(n) < 0.2] = 0
            h, g = forward_backward(inst, x, depth, mode, lin)
            F = lambda z: float(forward_backward(inst, z.astype(np.float32), depth, mode, lin, False)[0].astype(np.float64).sum())
            eps = 1e-3; fd = np.zeros(n)
            for i in range(n):
                xp = x.astype(np.float64).copy(); xm = xp.copy(); xp[i] = min(1, xp[i] + eps); xm[i] = max(0, xm[i] - eps)
                fd[i] = (F(xp) - F(xm)) / (xp[i] - xm[i])
            err = np.abs(fd - g).max() / (1 + np.abs(g).max()); worst = max(worst, err)
            assert (g > -1e-4).all(), 'monotonicity'
            # DR-submodularity: gradient is antitone: x <= y  =>  grad(x) >= grad(y)
            y = np.minimum(1, x + rng.uniform(0, 1, n) * (rng.random(n) < 0.5)).astype(np.float32)
            gy = forward_backward(inst, y, depth, mode, lin)[1]
            checks += n; viol += int((gy > g + 2e-3 * (1 + np.abs(g))).sum())
print(f'max relative adjoint error vs finite differences: {worst:.2e}')
print(f'DR-submodularity (antitone gradient) violations: {viol} / {checks}')
import json; json.dump(dict(graderr=float(worst), drviol=int(viol), drchecks=int(checks)), open(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), 'results', '') + 'theory_checks.json', 'w'))

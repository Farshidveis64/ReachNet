"""Exact values shown in the overview figure (toy graph, all gates 0.5, seed set {1}, node-level closure, depth 3)."""
import sys, json, numpy as np
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from rn.graph import custom_instance
from rn.core import forward_backward
E = [(0, 1), (0, 2), (1, 3), (2, 3), (3, 4), (3, 5), (2, 6), (6, 5)]
inst = custom_instance(7, [a for a, b in E], [b for a, b in E], [0.5] * len(E))
x = np.zeros(7, np.float32); x[0] = 1
h, g = forward_backward(inst, x, 3, 'mf')
F = lambda z: float(forward_backward(inst, z, 3, 'mf', grad=False)[0].sum())
marg = [F(np.where(np.arange(7) == u, 1, x).astype(np.float32)) - F(x) for u in range(7)]
json.dump(dict(edges=[(a + 1, b + 1) for a, b in E], h=h.tolist(), grad=g.tolist(), marginal=marg), open('results/toy.json', 'w'))
print(np.round(h, 2), np.round(g, 2), np.round(marg, 2))

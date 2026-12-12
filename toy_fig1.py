"""Values of Figure 1 (motivating example in the introduction), computed with the code of the paper.

Toy graph with 10 users: hubs a1 and a2 both reach the same four users f1..f4, user b reaches three others g1..g3;
every edge transmits (IC with p = 1), so the spread of a seed set is the number of users it reaches.
  (a) exact spreads of the pairs {a1, a2} and {a1, b} (enumeration of reachable sets);
  (b) per-node scores = exact single-seed spreads sigma({v}) and the top-2 set they return;
  (c) ReachNet with the true probabilities as gates (noisy-OR, both closures, depth 3): gradient of F at x = 0 and
      after seeding a1 (x = e_a1), and the seeds chosen by push-refresh selection (rn.core.select) for K = 2.
usage: python toy_fig1.py   (writes results/toy_fig1.json)"""
import os, json, itertools
import numpy as np
from rn.graph import _sorted
from rn.core import forward_backward, select

NAMES = ['a1', 'a2', 'b', 'f1', 'f2', 'f3', 'f4', 'g1', 'g2', 'g3']
ID = {s: i for i, s in enumerate(NAMES)}
E = [('a1', f) for f in ('f1', 'f2', 'f3', 'f4')] + [('a2', f) for f in ('f1', 'f2', 'f3', 'f4')] + [('b', g) for g in ('g1', 'g2', 'g3')]
n = len(NAMES)
src = np.array([ID[u] for u, _ in E]); dst = np.array([ID[v] for _, v in E]); p = np.ones(len(E))
inst = _sorted(n, src, dst, p)


def reach(S):
    seen = set(S); front = list(S)
    while front:
        u = front.pop()
        for a, b in E:
            if a == u and b not in seen:
                seen.add(b); front.append(b)
    return seen


def spread(S):
    return len(reach(S))


out = dict(nodes=NAMES, edges=E, n=n)
out['single'] = {v: spread([v]) for v in ('a1', 'a2', 'b')}
out['pairs'] = {f'{u},{v}': spread([u, v]) for u, v in itertools.combinations(NAMES, 2)}
best = max(out['pairs'].values())
out['best_pair_spread'] = best
out['best_pairs'] = [k for k, s in out['pairs'].items() if s == best]
score = {v: spread([v]) for v in NAMES}
top2 = sorted(NAMES, key=lambda v: (-score[v], ID[v]))[:2]
out['top2_by_score'] = top2; out['top2_spread'] = spread(top2)
for mode in ('mf', 'nb'):
    rec = {}
    for tag, x in (('x0', np.zeros(n)), ('x_a1', np.eye(n)[ID['a1']])):
        h, grad = forward_backward(inst, x, depth=3, mode=mode)          # final states h^D and the gradient of F = sum(h^D)
        F, grad = float(np.sum(h)), np.asarray(grad, float)
        rec[tag] = dict(F=F, grad={v: round(float(grad[ID[v]]), 6) for v in ('a1', 'a2', 'b')})
    seeds = select(inst, 2, rounds=20, depth=3, mode=mode)
    seeds = seeds[0] if isinstance(seeds, tuple) else seeds
    rec['select_K2'] = [NAMES[int(i)] for i in seeds]
    rec['select_K2_spread'] = spread([NAMES[int(i)] for i in seeds])
    out[f'reachnet_{mode}'] = rec
os.makedirs('results', exist_ok=True)
json.dump(out, open('results/toy_fig1.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in out.items() if k not in ('pairs', 'edges')}, indent=1))

"""Evaluate seed files produced by the released IMGNN code with the Protocol-A evaluator; store in main_p1_<graph>.json"""
import sys, json, numpy as np
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from rn.protocols import P1
graph, seedstem, epochs, runs = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
offset = int(sys.argv[5]) if len(sys.argv) > 5 else 0            # id offset between the file ids and ours
P = P1(graph); n = P.n; path = f'results/main_p1_{graph}.json'; out = json.load(open(path))
for frac, tag in ((0.01, '1%'), (0.05, '5%'), (0.10, '10%')):
    K = int(n * frac); s = np.loadtxt(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), '..', 'third_party', 'runs', 'imgnn', 'seed', f'{seedstem}-{tag}-IC.txt'), dtype=np.int64) - offset
    valid = s[(s >= 0) & (s < n)]; dropped = len(s) - len(valid); s = valid[:K]
    m, se = P.ic(s, runs, seed=1); ft = P.ft(s)
    out[f'IC@{frac:.2f}']['IMGNN-released'] = dict(spread=100 * m / n, se=100 * se / n, epochs=int(epochs), k=int(len(s)), phantom_dropped=int(dropped))
    print(graph, tag, f'IMGNN-released (epochs={epochs}) IC {100*m/n:.2f} | ReachNet {out[f"IC@{frac:.2f}"]["ReachNet"]["spread"]:.2f} | Degree {out[f"IC@{frac:.2f}"]["Degree"]["spread"]:.2f}  (k={len(s)}, dropped {dropped})')
json.dump(out, open(path, 'w'), indent=1)

"""Per-step values of the ratio gamma of Fig. 8(c): the same sequential gradient-greedy runs as part (c) of
exp_figdata.py (deterministic), with the whole sequence stored in results/figdata.json (gamma/<run>/values) so that the
figure can show the distribution over the steps. Checks that min and mean equal the stored ones."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rn.protocols import P1, P2
from rn.core import forward_backward
F = 'results/figdata.json'
D = json.load(open(F))
for name in ('netscience', 'cora_ml', 'CA-GrQc', 'power_grid'):
    for proto, cls in (('B', P2), ('A', P1)):
        Q = cls(name); ins = Q.inst; m_ = Q.n; x = np.zeros(m_, np.float32); r = []
        Fq = lambda z: float(forward_backward(ins, z, 3, 'nb', grad=False)[0].astype(np.float64).sum())
        cur = Fq(x)
        for i in range(int(0.05 * m_)):
            g = forward_backward(ins, x, 3, 'nb')[1]; g[x > 0] = -1; u = int(np.argmax(g)); x[u] = 1; new = Fq(x)
            r.append(float((new - cur) / g[u])); cur = new
        e = D['gamma'][f'{name}_{proto}']
        assert abs(min(r) - e['min']) < 1e-9 and abs(np.mean(r) - e['mean']) < 1e-9 and len(r) == e['steps'], (name, proto, min(r), e['min'])
        e['values'] = r
        print(name, proto, 'steps', len(r), 'min', round(min(r), 4), 'mean', round(float(np.mean(r)), 4), 'matches', flush=True)
json.dump(D, open(F, 'w'))

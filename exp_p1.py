"""Protocol P1 (IMGNN's evaluator), IC column: spread (%) and selection time."""
import sys, time, json, numpy as np
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from rn.protocols import P1
from rn.core import select
from rn.ris import opim_c

names = sys.argv[1].split(','); runs = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
tag = sys.argv[3] if len(sys.argv) > 3 else 'p1_ic'
out = {}
for name in names:
    P = P1(name); n = P.n; inst = P.inst; out[name] = {}
    select(inst, 5, rounds=2); opim_c(inst, 5, theta_fixed=2000)            # JIT warm-up
    print(f'== {name}  {inst.dims()}', flush=True)
    for frac in (0.01, 0.05, 0.10):
        K = int(n * frac); res = {}
        def run(label, fn):
            t = time.time(); s = fn(); dt = time.time() - t
            m, se = P.ic(s, runs, seed=1)
            res[label] = dict(spread=100 * m / n, se=100 * se / n, time=dt, k=len(s))
        run('Degree', lambda: np.argsort(-P.deg, kind='stable')[:K])
        run('OneHop', lambda: select(inst, K, rounds=20, depth=1, mode='mf'))
        r = {}
        def ris():
            r.update(opim_c(inst, K, eps=0.1, seed=3)); return r['seeds']
        run('RIS-matched', ris); res['RIS-matched'].update(alpha=r['alpha'], theta=r['theta'], capped=r['capped'])
        run('ReachNet-mf', lambda: select(inst, K, rounds=20, depth=3, mode='mf'))
        run('ReachNet', lambda: select(inst, K, rounds=20, depth=3, mode='nb'))
        out[name][f'{frac:.2f}'] = res
        print(f'  {frac:.0%} K={K}: ' + ' | '.join(f"{k} {v['spread']:.2f} ({v['time']:.2f}s)" for k, v in res.items()), flush=True)
    json.dump(out, open(f'results/{tag}_{"_".join(names)}.json', 'w'), indent=1)

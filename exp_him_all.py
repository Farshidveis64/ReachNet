"""ReachNet under the IC, LT and WLT settings of HIM (Qiao et al., Tables II, III and V) on HIM's four graphs.
IC  (parameters known):   ReachNet with the true gates.
LT  (parameters known):   threshold variant; candidates are compared by simulating the known model (stream 11);
WLT (parameters hidden):  threshold variant; candidates are compared under the activation curve learned from 30
                          observed cascades (the number of propagation instances HIM uses); topology only otherwise.
All reported spreads use an independent simulation stream (seed 1, 1000 runs)."""
import sys, os, time, json, numpy as np
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from rn.him import HIMIC, HIMLT, HIMWLT, sample_threshold_cascades, activation_curve, learned_spread
from rn.core import select
from rn.ft import select_threshold, select_ft
F = 'results/him_all.json'
out = json.load(open(F)) if os.path.exists(F) else {}
def ev(H, s, n):
    x = H.spread(s, 1000, seed=1, raw=True); return dict(spread=100 * x.mean() / n, std=100 * x.std() / n, se=100 * x.std() / n / np.sqrt(len(x)))
for name in sys.argv[1].split(','):
    out.setdefault(name, {})
    I = HIMIC(name); n = I.n
    for frac in (0.01, 0.05, 0.10):
        key = f'IC@{frac:.2f}'
        if key in out[name]: continue
        K = int(n * frac); res = {}
        for lab, mode in (('ReachNet', 'nb'), ('ReachNet-mf', 'mf')):
            t = time.time(); s = select(I.inst, K, mode=mode); dt = time.time() - t
            res[lab] = dict(ev(I, s, n), time=dt)
        s = np.argsort(-I.deg, kind='stable')[:K]; res['Degree'] = ev(I, s, n)
        out[name][key] = res; print(name, key, {k: round(v['spread'], 2) for k, v in res.items()}, flush=True)
        json.dump(out, open(F, 'w'), indent=1)
    for model, cls in (('LT', HIMLT), ('WLT', HIMWLT)):
        H = cls(name)
        for frac in (0.01, 0.05, 0.10):
            key = f'{model}@{frac:.2f}'
            if key in out[name] and 'chosen' in out[name][key].get('ReachNet', {}): continue
            K = int(n * frac); res = {}; t = time.time()
            if model == 'LT':
                est = lambda s: float(H.spread(s, 300, seed=11)[0]); extra = {}
            else:
                cas = sample_threshold_cascades(H, 30, frac, np.random.default_rng(0)); curve = activation_curve(H, cas)
                est = lambda s: learned_spread(H, curve, s, 300, 11); extra = dict(learned_mean_threshold=curve[2])
            s, info = select_threshold(H, K, est); dt = time.time() - t
            res['ReachNet'] = dict(ev(H, s, n), time=dt, chosen=info['theta'], estimates={str(k): 100 * v / n for k, v in info['estimates'].items()}, **extra)
            for t2 in (0.5, 0.6, 0.7, 0.8, 0.9):        # sensitivity to the surrogate threshold
                res[f'theta={t2}'] = ev(H, select_ft(H, K, theta=t2, depth=2), n)
            s = np.argsort(-H.deg, kind='stable')[:K]; res['Degree'] = ev(H, s, n)
            out[name][key] = res; print(name, key, 'chosen', info['theta'], extra, {k: round(v['spread'], 2) for k, v in res.items()}, f'{dt:.1f}s', flush=True)
            json.dump(out, open(F, 'w'), indent=1)

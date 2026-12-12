"""Unbiased re-evaluation (1,000 fresh simulations) of the best-epoch seeds saved by HIM's released code."""
import sys, json, os, numpy as np
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from rn.him import HIMWIC
out = json.load(open('results/him_wic.json'))
for name in ['cora_ml', 'facebook', 'power_grid', 'github']:
    H = None
    for ratio, key in ((1, '0.01'), (5, '0.05'), (10, '0.10')):
        f = f'results/him_released_{name}_{ratio}.json'
        if not os.path.exists(f): continue
        H = H or HIMWIC(name); r = json.load(open(f)); x = H.spread(r['seeds'], 1000, seed=1, raw=True)
        out[name][key]['HIM-released'] = dict(spread=100 * x.mean() / H.n, std=100 * x.std() / H.n, se=100 * x.std() / H.n / np.sqrt(len(x)), best_epoch_value=r['best'], epoch=r['epoch'], time=r['seconds'])
        print(name, key, f"HIM released code: best-epoch value (its own 100-run estimate) {r['best']:.2f} | fresh 1000-run re-evaluation {100*x.mean()/H.n:.2f} | ReachNet-L {out[name][key]['ReachNet-L (30 cascades)']['spread']:.2f}")
json.dump(out, open('results/him_wic.json', 'w'), indent=1)

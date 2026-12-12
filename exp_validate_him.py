"""Compare our compiled evaluators with HIM's own Python evaluators on identical seed sets."""
import sys, json, random, pickle, numpy as np, logging
sys.path.insert(0, __import__('os').environ.get('HIM_ROOT', __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), '..', 'third_party', 'src', 'HIM'))); sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
logging.disable(logging.CRITICAL)
import tqdm as _t
import ndlib.models.ModelConfig as mc
from modules.diffusion.DiffusionTools import DiffusionTools
from modules.diffusion.ThresholdModel import ThresholdModel
from modules.evaluation import evaluate_influence_spread
from rn.him import HIMIC, HIMLT, HIMWLT
out = []
for name in ('cora_ml', 'power_grid'):
    I = HIMIC(name); L = HIMLT(name); W = HIMWLT(name); G = I.G; n = I.n
    rng = np.random.default_rng(0)
    for kind, frac in (('random', 0.05), ('degree', 0.05), ('degree', 0.10)):
        K = int(frac * n); seeds = [int(x) for x in (rng.choice(n, K, replace=False) if kind == 'random' else np.argsort(-I.deg, kind='stable')[:K])]
        R = 300
        # IC: HIM's evaluation function
        random.seed(1); np.random.seed(1)
        m_ic, s_ic = evaluate_influence_spread(G, seeds, 'IC', R)
        # WLT: HIM's DiffusionTools
        T = DiffusionTools(name, G, diffusion='WLT', num_bunch=100, random_type='random')
        m_w, s_w = T.spread_evaluation(seeds, R)
        # LT with thresholds U[0.5, 0.9]: HIM's ThresholdModel, thresholds redrawn per round
        tot = []
        for _ in range(R):
            model = ThresholdModel(G); cfg = mc.Configuration()
            for v in G.nodes(): cfg.add_node_configuration('threshold', v, np.random.uniform(0.5, 0.9))
            cfg.add_model_initial_configuration('Infected', seeds); model.set_initial_status(cfg)
            its = model.iteration_bunch(100); st = its[0]['status']
            for j in range(1, len(its)): st.update(its[j]['status'])
            tot.append(sum(1 for x in st.values() if x >= 1))
        m_l, s_l = float(np.mean(tot)), float(np.std(tot))
        o_ic = I.spread(seeds, 20000, seed=3, raw=True); o_w = W.spread(seeds, 20000, seed=3, raw=True); o_l = L.spread(seeds, 20000, seed=3, raw=True)
        rec = dict(graph=name, seeds=f'{kind}, {frac:.0%}', R=R,
                   IC=dict(orig=m_ic, orig_se=s_ic / np.sqrt(R), ours=float(o_ic.mean())), LT=dict(orig=m_l, orig_se=s_l / np.sqrt(R), ours=float(o_l.mean())),
                   WLT=dict(orig=float(m_w), orig_se=float(s_w) / np.sqrt(R), ours=float(o_w.mean())))
        out.append(rec); print(json.dumps(rec), flush=True)
json.dump(out, open(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), 'results', '') + 'validation_him.json', 'w'), indent=1)

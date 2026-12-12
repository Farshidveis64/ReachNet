"""Appendix table: compiled evaluators vs. the original evaluator code of IMGNN/DeepIM (ndlib) and of HIM."""
import sys, os, json, numpy as np, networkx as nx, warnings, logging; warnings.filterwarnings('ignore')
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__))); sys.path.insert(0, __import__('os').environ.get('HIM_ROOT', __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), '..', 'third_party', 'src', 'HIM')))
from rn.protocols import P1
from rn.him import HIMWIC
import ndlib.models.ModelConfig as mc, ndlib.models.epidemics as ep

def imgnn_eval(G, seed, diffusion, runs):          # logic of IMGNN utils.DeepIM_diffusion_evaluation (returns per-run counts)
    vals = []
    for _ in range(runs):
        if diffusion == 'LT':
            model = ep.ThresholdModel(G); config = mc.Configuration()
            for n in G.nodes(): config.add_node_configuration("threshold", n, 0.5)
        else:
            model = ep.IndependentCascadesModel(G); config = mc.Configuration()
            for e in G.edges(): config.add_edge_configuration("threshold", e, 1 / nx.degree(G)[e[1]])
        config.add_model_initial_configuration("Infected", seed); model.set_initial_status(config)
        iterations = model.iteration_bunch(50); node_status = iterations[0]['status']
        for j in range(1, len(iterations)): node_status.update(iterations[j]['status'])
        inf_vec = np.array(list(node_status.values())); inf_vec[inf_vec == 2] = 1; vals.append(inf_vec.sum())
    return np.array(vals, float)

rng = np.random.default_rng(7); rows = []
for name in ['netscience', 'cora_ml', 'CA-GrQc']:
    P = P1(name); n = P.n
    Gd = nx.DiGraph(); Gd.add_nodes_from(range(n)); Gd.add_edges_from(map(tuple, P.edges))
    G = nx.from_scipy_sparse_array(nx.adjacency_matrix(Gd).astype(np.float32))
    for frac, kind in ((0.01, 'random'), (0.10, 'random'), (0.05, 'degree')):
        K = int(n * frac)
        s = rng.choice(n, K, replace=False).tolist() if kind == 'random' else np.argsort(-P.deg, kind='stable')[:K].tolist()
        a = imgnn_eval(G, s, 'IC', 1000); b, se = P.ic(s, 10000, seed=5)
        c = imgnn_eval(G, s, 'LT', 1)[0]; d = P.ft(s)
        rows.append(dict(evaluator='A', graph=name, seeds=f'{kind}, {frac:.0%}', orig=a.mean(), orig_se=a.std(ddof=1) / np.sqrt(len(a)), ours=b, ours_se=se, ft_orig=float(c), ft_ours=float(d)))
        print(rows[-1], flush=True)
os.chdir(os.environ.get('HIM_ROOT', os.path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), '..', 'third_party', 'src', 'HIM'))); logging.disable(logging.CRITICAL)
from modules.diffusion.DiffusionTools import DiffusionTools
for name in ['cora_ml', 'power_grid', 'facebook']:
    H = HIMWIC(name); ev = DiffusionTools(data_name=name, graph=H.G, diffusion='WIC', random_type='random')
    for frac, kind in ((0.01, 'random'), (0.10, 'random'), (0.05, 'degree')):
        K = int(H.n * frac)
        s = rng.choice(H.n, K, replace=False).tolist() if kind == 'random' else np.argsort(-H.deg, kind='stable')[:K].tolist()
        vals = []
        for _ in range(5):
            m, sd = ev.spread_evaluation(seed=s, num_rounds=100); vals.append((m, sd))
        m = np.mean([v[0] for v in vals]); sd = np.sqrt(np.mean([v[1] ** 2 for v in vals]))
        x = H.spread(s, 10000, seed=5, raw=True)
        rows.append(dict(evaluator='HIM', graph=name, seeds=f'{kind}, {frac:.0%}', orig=float(m), orig_se=float(sd / np.sqrt(500)), ours=float(x.mean()), ours_se=float(x.std(ddof=1) / 100)))
        print(rows[-1], flush=True)
json.dump(rows, open(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), 'results', '') + 'validation.json', 'w'), indent=1)

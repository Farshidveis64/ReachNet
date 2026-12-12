"""Validate the numba evaluators against the *actual* evaluator code shipped with IMGNN (ndlib)."""
import sys, numpy as np, networkx as nx, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from rn.protocols import P1
import ndlib.models.ModelConfig as mc, ndlib.models.epidemics as ep

def imgnn_eval(G, seed, diffusion, runs):          # verbatim logic of IMGNN utils.DeepIM_diffusion_evaluation
    total = 0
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
        inf_vec = np.array(list(node_status.values())); inf_vec[inf_vec == 2] = 1; total += inf_vec.sum()
    return total / runs

rng = np.random.default_rng(7)
for name in ['cora_imgnn', 'CA-GrQc', 'netscience']:
    P = P1(name); n = P.n
    Gd = nx.DiGraph(); Gd.add_nodes_from(range(n)); Gd.add_edges_from(map(tuple, P.edges))
    G = nx.from_scipy_sparse_array(nx.adjacency_matrix(Gd).astype(np.float32))
    for frac in (0.01, 0.1):
        s = rng.choice(n, int(n * frac), replace=False).tolist()
        a = imgnn_eval(G, s, 'IC', 400); b, se = P.ic(s, 4000)
        c = imgnn_eval(G, s, 'LT', 1); d = P.ft(s)
        print(f'{name:11s} K={len(s):4d}  IC: ndlib(400)={a:8.2f}  numba(4000)={b:8.2f}+-{se:.2f}   FT: ndlib={c:.0f} numba={d:.0f}')

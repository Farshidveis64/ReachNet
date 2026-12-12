"""Statistics of every graph of the paper for the dataset table (Table 1): nodes, listed edges, connected components of
the symmetrised graph, share of nodes in the largest component, and the 90th-percentile effective diameter D90
(exact on graphs with fewer than 10,000 nodes, otherwise from uniformly drawn sources). LiveJournal and Twitter are
measured on the workstation (workstation/drivers/graph_stats.py) and merged from results/pc/stats/.
Writes results/graph_stats.json."""
import os, sys, json, pickle, numpy as np
_H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _H)
for _d in (os.path.join(_H, '..', 'workstation', 'drivers'), os.environ.get('RN_DRIVERS', '')):   # gstats.py: repository layout or RN_DRIVERS
    if _d and os.path.isdir(_d):
        sys.path.insert(0, _d)
import gstats
from rn import graph as G
from rn.him import ROOT as HIM_ROOT
CAS = os.path.join(_H, 'data', 'cascades')
SOURCES = {'github': 2000, 'douban': 2000, 'youtube': 300, 'pokec': 300}       # others: exact (every node a source)


def raw(name):
    n, e = G.load_raw(name); return n, e, int(len(e))


def him(name):
    Gx = pickle.load(open(f'{HIM_ROOT}/data/{name}/{name}.G', 'rb'))
    e = np.array([(int(u), int(v)) for u, v in Gx.edges()], np.int64)
    return Gx.number_of_nodes(), e, Gx.number_of_edges()


def cascades_graph(name):
    nodes = {}; src = []; dst = []
    for line in open(f'{CAS}/{name}/edges.txt'):
        a = line.strip().split(',')
        if len(a) < 2 or a[0] == a[1]:
            continue
        for x in a[:2]:
            nodes.setdefault(x, len(nodes))
        src.append(nodes[a[0]]); dst.append(nodes[a[1]])
    n = len(nodes); e = np.stack([np.array(src), np.array(dst)], 1).astype(np.int64)
    lo, hi = np.minimum(e[:, 0], e[:, 1]), np.maximum(e[:, 0], e[:, 1])
    return n, e, int(len(np.unique(lo * n + hi)))                                # symmetric links counted once


LOAD = {'netscience': raw, 'cora_ml': raw, 'CA-GrQc': raw, 'power_grid': raw, 'youtube': raw, 'pokec': raw,
        'facebook': him, 'github': him, 'christianity': cascades_graph, 'android': cascades_graph, 'douban': cascades_graph}

if __name__ == '__main__':
    out_p = os.path.join(_H, 'results', 'graph_stats.json')
    out = json.load(open(out_p)) if os.path.exists(out_p) else {}
    todo = sys.argv[1].split(',') if len(sys.argv) > 1 else list(LOAD)
    for g in todo:
        n, e, m_listed = LOAD[g](g)
        ptr, dst, m_sym = gstats.sym_csr(n, e)
        st = gstats.stats(ptr, dst, n, sources=SOURCES.get(g), seed=0)
        st.update(graph=g, m_listed=m_listed, m_sym=int(m_sym))
        out[g] = st
        print(f'{g:13s} n={n:>9,} listed={m_listed:>11,} sym={m_sym:>11,} comp={st["components"]:>6,} '
              f'LCC={st["lcc_share"]:.3f} D90={st["d90"]:.2f} sources={st["sources"]}', flush=True)
        json.dump(out, open(out_p, 'w'), indent=1)
    pcs = os.path.join(_H, 'results', 'pc', 'stats')
    for g in ('livejournal', 'twitter'):
        f = os.path.join(pcs, f'{g}.json')
        if os.path.exists(f):
            out[g] = json.load(open(f)); print(g, 'merged from the workstation')
    json.dump(out, open(out_p, 'w'), indent=1)

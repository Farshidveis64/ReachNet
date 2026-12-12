"""Generalisation: learn the gate network from cascades of a black-box diffusion on ONE small graph
(Cora_ML) and apply it zero-shot to other graphs. Compared against ReachNet given the true parameters."""
import sys, time, json, os, numpy as np, torch
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__))); torch.set_num_threads(2)
from rn.protocols import P1, P2
from rn.core import select
from rn.learn import sample_cascades, train_gates
targets = sys.argv[1].split(','); runs = int(sys.argv[2])
path = 'results/learn_transfer.json'; out = json.load(open(path)) if os.path.exists(path) else {}
for proto, cls, depthcap in (('p2', P2, 0), ('p1', P1, 49)):
    Ptr = cls('cora_ml'); rng = np.random.default_rng(0)
    key = f'{proto}_train'
    t = time.time(); X, Y = sample_cascades(Ptr.inst, 200, rng, max_depth=depthcap); tc = time.time() - t
    nets = {}
    for nc in (30, 200):
        t = time.time(); net, nll = train_gates([(Ptr.inst, X[:nc], Y[:nc])], depth=4, epochs=150, seed=0); tt = time.time() - t
        nets[nc] = net
        out[f'{key}_{nc}'] = dict(cascades=nc, cascade_time=tc * nc / 200, train_time=tt, nll=nll, params=sum(p.numel() for p in net.parameters()))
        print(f'[{proto}] trained on {nc} Cora_ML cascades: nll {nll:.4f}, {tt:.1f}s', flush=True)
    for name in targets:
        P = cls(name); n = P.n; res = {}
        for nc, net in nets.items():
            g = net.gates(P.inst)
            res[f'fidelity_{nc}'] = dict(corr=float(np.corrcoef(g, P.inst.p)[0, 1]), mae=float(np.abs(g - P.inst.p).mean()))
        for frac in (0.01, 0.05, 0.10):
            K = int(n * frac); r = {}
            r['true'] = 100 * P.ic(select(P.inst, K), runs, seed=1)[0] / n
            for nc, net in nets.items():
                r[f'learned_{nc}'] = 100 * P.ic(select(P.inst, K, gate=net.gates(P.inst)), runs, seed=1)[0] / n
            res[f'{frac:.2f}'] = r
        out[f'{proto}_{name}'] = res
        print(f'  [{proto}] {name}: corr {res["fidelity_200"]["corr"]:.3f} | ' + ' | '.join(f"{f}: true {res[f]['true']:.2f} L30 {res[f]['learned_30']:.2f} L200 {res[f]['learned_200']:.2f}" for f in ('0.01', '0.05', '0.10')), flush=True)
        json.dump(out, open(path, 'w'), indent=1)

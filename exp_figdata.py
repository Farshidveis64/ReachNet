"""Data for the analysis figures: (a) gradient vs simulated single-node influence, (b) gradient vs exact model
marginal gain (the sandwich of Theorem 4.3), (c) realized ratio gamma along a sequential gradient-greedy run,
(d) learned gates vs true probabilities on YouTube (zero-shot)."""
import sys, json, numpy as np, torch
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__))); torch.set_num_threads(2)
from rn.protocols import P1, P2
from rn.core import select, forward_backward
from rn.sim import spread_ic
from rn.learn import sample_cascades, train_gates
out = {}
rng = np.random.default_rng(0)
P = P2('CA-GrQc'); inst = P.inst; n = P.n
F = lambda x: float(forward_backward(inst, x, 3, 'nb', grad=False)[0].astype(np.float64).sum())
# (a) gradient at the empty set vs simulated influence of single nodes
x0 = np.zeros(n, np.float32); g0 = forward_backward(inst, x0, 3, 'nb')[1]
cand = np.unique(np.concatenate([np.argsort(-g0)[:150], rng.choice(n, 250, replace=False)]))
sim = [spread_ic(inst, [int(u)], 4000, 0, 7)[0] for u in cand]
out['single'] = dict(grad=g0[cand].tolist(), sim=sim)
# (b) sandwich at a non-trivial seed set (the 1% set chosen by ReachNet)
S = select(inst, int(0.01 * n)); xs = np.zeros(n, np.float32); xs[S] = 1; gS = forward_backward(inst, xs, 3, 'nb')[1]; FS = F(xs)
rest = np.setdiff1d(np.arange(n), S); cand = np.unique(np.concatenate([rest[np.argsort(-gS[rest])[:150]], rng.choice(rest, 250, replace=False)]))
marg = []; lower = []
for u in cand:
    x1 = xs.copy(); x1[u] = 1; marg.append(F(x1) - FS); lower.append(float(forward_backward(inst, x1, 3, 'nb')[1][u]))
out['sandwich'] = dict(grad=gS[cand].tolist(), marg=marg, lower=lower)
# (c) gamma along sequential gradient-greedy runs (ratio of realized model marginal gain to the largest gradient)
gam = {}
for name in ('netscience', 'cora_ml', 'CA-GrQc', 'power_grid'):
    for proto, cls in (('B', P2), ('A', P1)):
        Q = cls(name); ins = Q.inst; m_ = Q.n; x = np.zeros(m_, np.float32); r = []
        Fq = lambda z: float(forward_backward(ins, z, 3, 'nb', grad=False)[0].astype(np.float64).sum())
        cur = Fq(x)
        for i in range(int(0.05 * m_)):
            g = forward_backward(ins, x, 3, 'nb')[1]; g[x > 0] = -1; u = int(np.argmax(g)); x[u] = 1; new = Fq(x)
            r.append((new - cur) / g[u]); cur = new
        gam[f'{name}_{proto}'] = dict(min=float(np.min(r)), mean=float(np.mean(r)), p05=float(np.quantile(r, 0.05)), steps=len(r), hist=np.histogram(r, bins=20, range=(0, 1))[0].tolist())
        print(name, proto, 'gamma min/mean', round(gam[f'{name}_{proto}']['min'], 3), round(gam[f'{name}_{proto}']['mean'], 3), flush=True)
out['gamma'] = gam
json.dump(out, open('results/figdata.json', 'w'))
# (d) learned gates vs true probabilities, trained on Cora_ML, applied to YouTube
for proto, cls, cap in (('B', P2, 0), ('A', P1, 49)):
    Ptr = cls('cora_ml'); X, Y = sample_cascades(Ptr.inst, 200, np.random.default_rng(0), max_depth=cap)
    net, _ = train_gates([(Ptr.inst, X, Y)], depth=4, epochs=150, seed=0)
    T = cls('youtube'); g = net.gates(T.inst); idx = np.random.default_rng(1).choice(T.inst.m, 6000, replace=False)
    out[f'gates_{proto}'] = dict(p=T.inst.p[idx].tolist(), g=g[idx].tolist(), corr=float(np.corrcoef(g, T.inst.p)[0, 1]))
    print('gates', proto, out[f'gates_{proto}']['corr'], flush=True)
    json.dump(out, open('results/figdata.json', 'w'))

"""Learning the gates from real cascades (Twitter URLs, Douban, Android, Christianity; data of github.com/slingling/MS-HGAT).
Social graph = the listed (symmetric) links; a cascade's seed is its first adopter in the graph, its outcome the set of all
its adopters. Cascades are split 80/10/10 (train/validation/test) at random; five splits. Gate assignments compared:
  ReachNet-L   the gate network of Section 4.3 (369 parameters), maximum likelihood (7) with the node-level network
  per-edge     one free gate per edge, same likelihood and optimiser (no sharing)
  credit       static Bernoulli estimate of Goyal et al. (2010): p_uv = A_{u->v} / A_u from the training cascades
  constant     one gate for all edges, chosen by likelihood on the training cascades
  WC           weighted cascade 1/deg(v)
Metrics on test cascades (depth-D network, D=4): mean Bernoulli NLL per non-seed node; AUC of adopters against non-adopters,
averaged over cascades; Spearman correlation of the predicted and the observed number of adopters."""
import sys, os, json, time, numpy as np, torch
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from rn.graph import custom_instance
from rn.learn import GateNet, edge_features, diffuse
torch.set_num_threads(2)
ROOT = __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), 'data', 'cascades')


def load(name):
    nodes = {}; src = []; dst = []
    for line in open(f'{ROOT}/{name}/edges.txt'):
        a = line.strip().split(',')
        if len(a) < 2 or a[0] == a[1]: continue
        for x in a[:2]:
            if x not in nodes: nodes[x] = len(nodes)
        src.append(nodes[a[0]]); dst.append(nodes[a[1]])
    n = len(nodes); s = np.array(src); d = np.array(dst)
    key = np.unique(np.concatenate([s * n + d, d * n + s])); s, d = key // n, key % n      # symmetric, deduplicated
    cas = []
    for line in open(f'{ROOT}/{name}/cascades.txt'):
        items = [x.split() for x in line.strip().strip(',').split(',') if x.strip()]
        seq = []; seen = set()
        for it in items:
            u = nodes.get(it[0]); t = float(it[1]) if len(it) > 1 else len(seq)
            if u is not None and u not in seen: seen.add(u); seq.append((t, u))
        seq.sort()
        if len(seq) >= 2: cas.append([u for _, u in seq])
    return n, s, d, cas


def cooccur(n, s, d, cas):
    """For every edge u->v: number of training cascades in which u adopted before v, and in which u adopted."""
    A = np.zeros(n); cnt = np.zeros(len(s))
    out_ptr = np.zeros(n + 1, np.int64); np.cumsum(np.bincount(s, minlength=n), out=out_ptr[1:])
    for c in cas:
        pos = {u: i for i, u in enumerate(c)}
        for u in c:
            A[u] += 1
            for e in range(out_ptr[u], out_ptr[u + 1]):
                v = int(d[e])
                if v in pos and pos[v] > pos[u]: cnt[e] += 1
    return cnt, A


def credit(n, s, d, cas):
    A = np.zeros(n); Auv = {}
    for c in cas:
        pos = {u: i for i, u in enumerate(c)}
        for u in c: A[u] += 1
    eid = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(s, d))}
    cnt = np.zeros(len(s))
    for c in cas:
        pos = {u: i for i, u in enumerate(c)}
        for v in c:
            pass
    # count u before v for every edge (u,v) with both in the cascade
    out_ptr = np.zeros(n + 1, np.int64); np.cumsum(np.bincount(s, minlength=n), out=out_ptr[1:])
    for c in cas:
        pos = {u: i for i, u in enumerate(c)}
        for u in c:
            for e in range(out_ptr[u], out_ptr[u + 1]):
                v = int(d[e])
                if v in pos and pos[v] > pos[u]: cnt[e] += 1
    return np.where(A[s] > 0, cnt / np.maximum(A[s], 1), 0.0).astype(np.float32)


def tensors(n, cas):
    X = np.zeros((len(cas), n), np.float32); Y = np.zeros((len(cas), n), np.float32)
    for i, c in enumerate(cas):
        X[i, c[0]] = 1; Y[i, c] = 1
    return torch.from_numpy(X), torch.from_numpy(Y)


def nll(g, src, dst, X, Y, depth, bs=64):
    tot = 0.0; cnt = 0.0
    with torch.no_grad():
        for b in range(0, X.shape[0], bs):
            x, y = X[b:b + bs], Y[b:b + bs]
            h = diffuse(g, src, dst, x, depth).clamp(1e-6, 1 - 1e-6); m = 1 - x
            tot += float((-(y * torch.log(h) + (1 - y) * torch.log(1 - h)) * m).sum()); cnt += float(m.sum())
    return tot / cnt


def evaluate(g, src, dst, X, Y, depth):
    from scipy.stats import spearmanr, rankdata
    aucs = []; pred = []; act = []
    with torch.no_grad():
        H = torch.cat([diffuse(g, src, dst, X[b:b + 64], depth) for b in range(0, X.shape[0], 64)])
    H = H.numpy(); Xn = X.numpy(); Yn = Y.numpy()
    for i in range(H.shape[0]):
        m = Xn[i] == 0; h = H[i, m]; y = Yn[i, m]; P = y.sum(); N = len(y) - P
        if P > 0 and N > 0:
            r = rankdata(h); aucs.append((r[y == 1].sum() - P * (P + 1) / 2) / (P * N))
        pred.append(h.sum()); act.append(y.sum())
    return dict(nll=nll(g, src, dst, X, Y, depth), auc=float(np.mean(aucs)), spearman=float(spearmanr(pred, act)[0]),
                pred_size=float(np.mean(pred)), true_size=float(np.mean(act)))


def train(params_fn, params, src, dst, Xtr, Ytr, Xva, Yva, depth, steps, lr, bs, seed):
    opt = torch.optim.Adam(params, lr=lr); g_ = torch.Generator().manual_seed(seed); best = (1e9, None); step = 0
    while step < steps:
        perm = torch.randperm(Xtr.shape[0], generator=g_)
        for b in range(0, Xtr.shape[0], bs):
            idx = perm[b:b + bs]; x, y = Xtr[idx], Ytr[idx]
            h = diffuse(params_fn(), src, dst, x, depth).clamp(1e-6, 1 - 1e-6); m = 1 - x
            loss = -((y * torch.log(h) + (1 - y) * torch.log(1 - h)) * m).sum() / m.sum()
            opt.zero_grad(); loss.backward(); opt.step(); step += 1
            if step % 100 == 0 or step == steps:
                v = nll(params_fn().detach(), src, dst, Xva, Yva, depth)
                if v < best[0]: best = (v, params_fn().detach().clone())
            if step >= steps: break
    return best[1]


def main(names, seeds, depth=4, steps=1000, out='results/real_cascades.json'):
    res = json.load(open(out)) if os.path.exists(out) else {}
    for name in names:
        n, s, d, cas = load(name); inst = custom_instance(n, s, d, np.ones(len(s)))
        src = torch.from_numpy(inst.src.astype(np.int64)); dst = torch.from_numpy(inst.dst.astype(np.int64))
        f = torch.from_numpy(edge_features(inst)); deg = np.bincount(inst.dst, minlength=n)
        print(f'{name}: n={n} m={inst.m} cascades={len(cas)} mean size {np.mean([len(c) for c in cas]):.1f}', flush=True)
        for seed in seeds:
            key = f'{name}|{seed}'
            if key in res: continue
            rng = np.random.default_rng(seed); perm = rng.permutation(len(cas)); a, b = int(0.8 * len(cas)), int(0.9 * len(cas))
            tr = [cas[i] for i in perm[:a]]; va = [cas[i] for i in perm[a:b]]; te = [cas[i] for i in perm[b:]]
            Xtr, Ytr = tensors(n, tr); Xva, Yva = tensors(n, va); Xte, Yte = tensors(n, te); r = {}
            t = time.time(); torch.manual_seed(seed); net = GateNet()
            g = train(lambda: net(f), list(net.parameters()), src, dst, Xtr, Ytr, Xva, Yva, depth, steps, 1e-2, 32, seed)
            r['ReachNet-L'] = dict(**evaluate(g, src, dst, Xte, Yte, depth), train_s=time.time() - t, mean_gate=float(g.mean()))
            cnt, A = cooccur(n, inst.src, inst.dst, tr)
            f2 = torch.cat([f, torch.from_numpy(np.stack([np.log1p(cnt), np.log1p(A[inst.src])], 1).astype(np.float32))], 1)
            t = time.time(); torch.manual_seed(seed); net2 = GateNet(d_in=6)
            g = train(lambda: net2(f2), list(net2.parameters()), src, dst, Xtr, Ytr, Xva, Yva, depth, steps, 1e-2, 32, seed)
            r['ReachNet-L+co'] = dict(**evaluate(g, src, dst, Xte, Yte, depth), train_s=time.time() - t, mean_gate=float(g.mean()))
            t = time.time(); torch.manual_seed(seed); w = torch.full((inst.m,), -2.0, requires_grad=True)
            g = train(lambda: torch.sigmoid(w), [w], src, dst, Xtr, Ytr, Xva, Yva, depth, steps, 1e-1, 32, seed)
            r['per-edge'] = dict(**evaluate(g, src, dst, Xte, Yte, depth), train_s=time.time() - t, mean_gate=float(g.mean()))
            # credit uses the instance's edge order
            gc = torch.from_numpy(credit(n, inst.src, inst.dst, tr)); r['credit'] = dict(**evaluate(gc, src, dst, Xte, Yte, depth), mean_gate=float(gc.mean()))
            best = (1e9, None)
            for c in np.geomspace(1e-4, 0.5, 25):
                v = nll(torch.full((inst.m,), float(c)), src, dst, Xtr, Ytr, depth)
                if v < best[0]: best = (v, c)
            r['constant'] = dict(**evaluate(torch.full((inst.m,), float(best[1])), src, dst, Xte, Yte, depth), gate=float(best[1]))
            gw = torch.from_numpy((1.0 / deg[inst.dst]).astype(np.float32)); r['WC'] = evaluate(gw, src, dst, Xte, Yte, depth)
            res[key] = r; json.dump(res, open(out, 'w'), indent=1)
            print(key, ' | '.join(f"{k}: nll {v['nll']:.4f} auc {v['auc']:.3f} rho {v['spearman']:.2f}" for k, v in r.items()), flush=True)


if __name__ == '__main__':
    main(sys.argv[1].split(','), [int(x) for x in sys.argv[2].split(',')], steps=int(sys.argv[3]) if len(sys.argv) > 3 else 1000)

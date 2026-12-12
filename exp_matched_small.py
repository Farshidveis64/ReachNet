"""Sampling algorithms given the probabilities of the evaluated process (matched), on the small graphs of the IMGNN
benchmark. IMM (eps 0.5) and OPIM-C (eps 0.1) run with the authors' C++ code (OPIM-C code base): the P1 probabilities
are written to the input file, formatted with -mode=w and loaded with -pdist=load. SUBSIM (authors' C++ code, eps 0.1)
runs through workstation/drivers/subsim_p1_job.py with -pdist=weights. IC; five runs per budget; run s is evaluated
with 1000 simulations of 49 steps, stream 1+s (rn.protocols.P1.ic).
Binaries (third_party builds): IMM_EXE, OPIM_EXE, SUBSIM_EXE.  Usage: python exp_matched_small.py [graphs] [runs]
Writes results/matched_small.json and results/subsim_p1_small.json."""
import sys, os, re, json, time, shutil, subprocess, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'workstation', 'drivers'))
import subsim_p1_job as J
sys.path.insert(0, HERE)
from rn.protocols import P1
IMM, OPIM = os.environ['IMM_EXE'], os.environ['OPIM_EXE']
graphs = (sys.argv[1] if len(sys.argv) > 1 else 'netscience,cora_ml,CA-GrQc').split(',')
runs = int(sys.argv[2]) if len(sys.argv) > 2 else 5
RATIOS = ('0.01', '0.05', '0.10')
out = dict(_about='IMM (eps 0.5), OPIM-C and SUBSIM (eps 0.1), authors C++ code given the P1 probabilities (IC); five runs; '
                  'run s evaluated with 1000 simulations of 49 steps, stream 1+s.')
sub = dict(_about='SUBSIM (authors C++ code, eps=0.1) given the edge probabilities of the IMGNN benchmark IC evaluator (P1) via '
                  '-pdist=weights; five runs per budget; run s evaluated with 1000 simulations of 49 steps, stream 1+s (rn.protocols.P1.ic).')
for g in graphs:
    P = P1(g); n = P.n; inst = P.inst; out[g] = {}
    # IMM and OPIM-C: weighted input file, formatted once
    wd = os.path.join(HERE, 'work', 'matched', g); gi = os.path.join(wd, 'graphInfo'); os.makedirs(gi, exist_ok=True)
    name = g + 'M'
    J.write_weights(os.path.join(gi, name), n, inst.src, inst.dst, inst.p)
    subprocess.run([OPIM, '-func=0', f'-gname={name}', '-dir=graphInfo', '-mode=w'], cwd=wd, capture_output=True, text=True, check=True)
    for alg, exe, eps in (('IMM', IMM, 0.5), ('OPIM-C', OPIM, 0.1)):
        out[g][alg] = {}
        for r in RATIOS:
            K = int(n * float(r)); vals, times = [], []
            for s in range(runs):
                rd = os.path.join(wd, 'run'); os.makedirs(rd, exist_ok=True); shutil.rmtree(os.path.join(rd, 'result'), ignore_errors=True)
                time.sleep(1.2)                      # the programs name their output by the second
                cmd = [exe, '-func=1', f'-gname={name}', '-dir=../graphInfo', f'-alg={alg.lower()}', f'-seedsize={K}', f'-eps={eps}',
                       '-model=IC', '-pdist=load']
                q = subprocess.run(cmd, cwd=rd, capture_output=True, text=True, timeout=3600)
                tm = re.findall(r'time: ([0-9.eE+-]+)', q.stdout)
                sd = os.path.join(rd, 'result', 'seed'); f = sorted(os.listdir(sd))[0]
                seeds = np.array([int(x) for x in open(os.path.join(sd, f)).read().split()][:K], np.int64)
                m, _ = P.ic(seeds, 1000, seed=1 + s); vals.append(100 * m / n); times.append(float(tm[-1]) if tm else None)
                print(g, alg, r, s, 'time', times[-1], 'spread', round(vals[-1], 3), flush=True)
            out[g][alg][r] = dict(mean=float(np.mean(vals)), std=float(np.std(vals, ddof=1)), values=vals, times=times)
    # SUBSIM through the driver of the large graphs
    swd = os.path.join(HERE, 'work', 'subsim_p1', g); run_wd = os.path.join(swd, 'subsim_p1'); os.makedirs(run_wd, exist_ok=True)
    rec = {}; sname, _ = J.prepare(g, swd, rec, os.path.join(swd, 'record.json'), inst=inst, n=n)
    out[g]['SUBSIM'] = {}; sub[g] = {}
    for r in RATIOS:
        K = int(n * float(r)); vals, times, rl = [], [], []
        for s in range(runs):
            e, seeds = J.run_one(sname, run_wd, K, 600, 0.5)
            m, _ = P.ic(np.array(seeds, np.int64), 1000, seed=1 + s); v = 100 * m / n
            vals.append(v); times.append(e['time']); rl.append(dict(run=s, time=e['time'], rr_sets=e['rr_sets'], spread=round(v, 3)))
            print(g, 'SUBSIM', r, s, 'time', e['time'], 'rr', e['rr_sets'], 'spread', round(v, 3), flush=True)
        st = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        out[g]['SUBSIM'][r] = dict(mean=float(np.mean(vals)), std=st, values=vals, times=times)
        sub[g][r] = dict(mean=float(np.mean(vals)), std=st, values=vals, runs=rl)
json.dump(out, open(os.path.join(HERE, 'results', 'matched_small.json'), 'w'), indent=1)
json.dump(sub, open(os.path.join(HERE, 'results', 'subsim_p1_small.json'), 'w'), indent=1)

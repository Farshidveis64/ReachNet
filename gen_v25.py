"""Tables, figure data and text macros of manuscript version 25 (re-run baselines with five runs, LiveJournal and
Twitter, workstation timing, real cascades, sensitivity). Reads:
  results/agg.json              re-run spreads: mean, std, n, values per method and setting (agg_rerun.py)
  results/reported.json         values reported in the two benchmark papers
  results/pc/large/<g>.json     ReachNet selection times and evaluations on the large graphs (workstation)
  results/pc/cpp/*.json, results/pc/imgnn/*.json, results/pc/touplegdd/*.json   baseline times and memory (workstation)
  results/pc/time/<g>.json      ReachNet timing on the idle workstation (rn_time.py)
  results/pc/real/*.json, results/real_cascades.json   real-cascade experiment
  results/sens.json             sensitivity to D and tau
Writes the .tex tables into ../paper and ../paper/numbers25.tex (macros used in the text)."""
import os, re, json, glob, math
import numpy as np
from scipy import stats

PAPER = os.environ.get('REACHNET_PAPER', (__import__('os').environ.get('PAPER_DIR', __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), '..', 'paper')) + '/'))   # another copy of the paper (e.g. version 2): set REACHNET_PAPER
OLD = PAPER + 'extra_tables/'
A = json.load(open('results/agg.json'))
# model-matched sampling on the small graphs (IC): the authors' programs given the probabilities of the evaluated process
_MM = json.load(open('results/matched_small.json')) if os.path.exists('results/matched_small.json') else {}
for _g, _d in _MM.items():
    if _g.startswith('_'):
        continue
    for _m, _byq in _d.items():
        for _q, _v in _byq.items():
            A.setdefault('imgnn', {}).setdefault(f'IC|{_g}|{_q}', {})[f'{_m}-mm'] = dict(mean=_v['mean'], std=_v['std'], n=len(_v['values']), values=_v['values'])
REP = json.load(open('results/reported.json'))
RATIOS = ('0.01', '0.05', '0.10')
PCT = ('1\\%', '5\\%', '10\\%')
NAMES = {'netscience': 'NetScience', 'cora_ml': 'Cora\\_ML', 'CA-GrQc': 'CA-GrQc', 'youtube': 'YouTube', 'pokec': 'Pokec',
         'livejournal': 'LiveJournal', 'twitter': 'Twitter', 'power_grid': 'Power Grid', 'facebook': 'Facebook', 'github': 'GitHub'}
OURS_TAG = os.environ.get('REACHNET_OURS_TAG', ' (ours)')
V2 = os.environ.get('REACHNET_V2') == '1'   # version 2 of the paper: fixes from the table-by-table review (defaults build version 1)        # version 2: REACHNET_OURS_TAG='' (no "(ours)" in row names)
OURS = {'ReachNet': '\\method' + OURS_TAG, 'ReachNet-N': '\\method-N' + OURS_TAG, 'ReachNet-L': '\\methodL' + OURS_TAG}
M = {}                       # text macros
ROWS = {}                    # table rows by (table, model)


def mac(name, value):
    M[name] = value


def f1(x):
    return f'{x:.1f}'


def fsd(s):
    """Standard deviation with one decimal and without the leading zero (0.24 -> .2, 2.51 -> 2.5)."""
    t = f'{s:.1f}'
    return t[1:] if t.startswith('0') else t


class Cell:
    """A table entry: mean, standard deviation and the number n of values behind them (runs, evaluation streams, or the
    simulations of a value reported in a paper); `values` holds the per-run values when we have them."""
    def __init__(self, mean, std=None, n=1, values=None):
        self.mean, self.std, self.n, self.values = mean, std, n, values
        self.best = False; self.sig = False; self.second = False

    def tex(self):
        if self.mean is None:
            return '--'
        s = f'\\second{{{f1(self.mean)}}}' if self.second else f1(self.mean)
        if self.std is not None and self.n > 1:
            s += f'\\sd{{{fsd(self.std)}}}'
        if getattr(self, 'partial', False):
            s += '$^\\dagger$'
        if self.sig:
            s += '\\sig'
        if self.best:
            s = '\\best ' + s
        return s


class Pending(Cell):
    """Interim drafts only (REACHNET_INTERIM names a JSON of cells whose runs are still going): printed as a dot."""
    def __init__(self):
        super().__init__(None)

    def tex(self):
        return '$\\cdot$'


INTERIM = json.load(open(os.environ['REACHNET_INTERIM'])) if os.environ.get('REACHNET_INTERIM') else None
ESTIM = json.load(open(os.environ['REACHNET_ESTIMATES'])) if os.environ.get('REACHNET_ESTIMATES') else None
if ESTIM is not None:
    INTERIM = {'pending': list(ESTIM['cells']), 'partial': []}


class Estimate(Cell):
    """Review drafts only (REACHNET_ESTIMATES): a provisional value for a run still in progress, printed in red and left out
    of the best/second/significance marks."""
    def __init__(self, est):
        super().__init__(None); self.est = est

    def tex(self):
        e = self.est
        if e.get('fail'):
            return '\\textcolor{red}{--}'
        return '\\textcolor{red}{' + f1(e['mean']) + f'\\sd{{{fsd(e["std"])}}}' + '}'


def interim(key, method, cell):
    if ESTIM is not None:
        e = ESTIM['cells'].get(f'{key}|{method}')
        return Estimate(e) if e is not None else cell
    if INTERIM is None:
        return cell
    k = f'{key}|{method}'
    if k in INTERIM['pending'] and cell.mean is None:
        return Pending()
    if k in INTERIM['partial'] and cell.mean is not None:
        cell.partial = True
    return cell


def agg_cell(bench, key, method):
    v = A.get(bench, {}).get(key, {}).get(method)
    if not v:
        return Cell(None)
    return Cell(v['mean'], v['std'], v['n'], v['values'])


def rep_him(model, method, g, i):
    """Value reported in the HIM paper: mean and standard deviation over its 100 simulations."""
    try:
        x = REP['HIM'][model][method][g][i]
    except (KeyError, IndexError, TypeError):
        return Cell(None)
    return Cell(x[0], x[1], 100) if x is not None else Cell(None)


def ptest(a, b):
    """Welch's t-test (two-sided p) of two cells: on the per-run values when both have them, otherwise on mean,
    standard deviation and number of values; None when either side has a single value."""
    if a.mean is None or b.mean is None or a.n < 2 or b.n < 2 or a.std is None or b.std is None:
        return None
    if a.values and b.values and len(a.values) > 1 and len(b.values) > 1:
        if np.std(a.values) == 0 and np.std(b.values) == 0:
            return 0.0 if a.mean != b.mean else 1.0
        return float(stats.ttest_ind(a.values, b.values, equal_var=False).pvalue)
    if a.std == 0 and b.std == 0:
        return 0.0 if a.mean != b.mean else 1.0
    return float(stats.ttest_ind_from_stats(a.mean, a.std, a.n, b.mean, b.std, b.n, equal_var=False).pvalue)


def is_ours(name):
    return name.startswith('\\method')        # our rows, with or without the "(ours)" tag


HOLM = None          # {(table key, our row, column): Holm-adjusted p}, set after a first pass over all result tables
CURKEY = None        # key of the table section being marked


def holm(ps):
    """Holm's step-down adjustment of a list of p-values (family-wise error control)."""
    order = sorted(range(len(ps)), key=lambda i: ps[i]); m = len(ps); adj = [1.0] * m; run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * ps[i])); adj[i] = run
    return adj


def mark(rows):
    """Shades the best mean of every column and marks our cell with \\sig when its mean is above every baseline and
    Welch's t-test against the best baseline gives p < 0.05. Returns {(our row, column): (best baseline, difference, p)}."""
    ncol = len(rows[0][1]); out = {}
    for j in range(ncol):
        cells = [(n, r[j]) for n, r in rows if r[j].mean is not None]
        if not cells:
            continue
        top = max(c.mean for _, c in cells)
        for _, c in cells:
            if round(c.mean, 1) == round(top, 1):
                c.best = True
        rest = [c for _, c in cells if round(c.mean, 1) < round(top, 1)]          # second-best mean of the column: underlined
        if rest:
            nxt = max(c.mean for c in rest)
            for c in rest:
                if round(c.mean, 1) == round(nxt, 1):
                    c.second = True
        base = [(n, c) for n, c in cells if not is_ours(n)]
        if not base:
            continue
        bn, bc = max(base, key=lambda t: t[1].mean)
        for n, c in cells:
            if is_ours(n):
                p = ptest(c, bc)
                if HOLM is not None and p is not None:                     # second pass: Holm-adjusted over all comparisons
                    p = HOLM.get((CURKEY, n, j), p)
                out[(n, j)] = (bn, c.mean - bc.mean, p)
                if c.mean > bc.mean and p is not None and p < 0.05:
                    c.sig = True
    return out


def render(fname, caption, label, header_groups, blocks, size='\\scriptsize', sep='2.6pt', rotate=False):
    ncol = sum(len(g[1]) for g in header_groups)
    L = [f'\\begin{{table}}[t]\\centering{size}\\setlength{{\\tabcolsep}}{{{sep}}}', f'\\caption{{{caption}}}\\label{{{label}}}',
         '\\begin{tabular}{@{}l' + 'r' * ncol + '@{}}\\toprule']
    top = ' & ' + ' & '.join(f'\\multicolumn{{{len(c)}}}{{c}}{{{t}}}' for t, c in header_groups) + '\\\\'
    rules = ''; c0 = 2
    for t, c in header_groups:
        rules += f'\\cmidrule(lr){{{c0}-{c0 + len(c) - 1}}}'; c0 += len(c)
    L += [top + rules, 'Method & ' + ' & '.join(x for _, c in header_groups for x in c) + '\\\\']
    for title, rows, ours_start in blocks:
        L.append(f'\\midrule\\multicolumn{{{ncol + 1}}}{{c}}{{{title}}}\\\\\\midrule')
        for i, (name, cells) in enumerate(rows):
            if i == ours_start:
                L.append('\\midrule')
            L.append(name + ' & ' + ' & '.join(c.tex() for c in cells) + '\\\\')
    L += ['\\bottomrule\\end{tabular}', '\\end{table}']
    open(PAPER + fname, 'w').write('\n'.join(L) + '\n')


def ours_start(rows):
    return next(i for i, (n, _) in enumerate(rows) if is_ours(n))


# ======================================================================================= IMGNN benchmark (Tables 2 and 3)
SMALL = ('netscience', 'cora_ml', 'CA-GrQc')
LARGE = ('youtube', 'pokec', 'livejournal', 'twitter')
LARGE_T = ('youtube', 'pokec', 'livejournal')          # in the table; Twitter (IC, 1% only) is reported in the text
IMG_ALL = ['Degree', 'IMM', 'OPIM-C', 'SUBSIM', 'IMM-mm', 'OPIM-C-mm', 'SUBSIM-mm', 'ToupleGDD', 'DeepSN', 'IMGNN', 'HIM-MD', 'HIM']
HNAME = {'SubSIM': 'SUBSIM', 'HIM-MD': 'HIM$_{\\mathrm{MD}}$', 'HIM': 'HIM', 'IMM-mm': 'IMM (matched)', 'OPIM-C-mm': 'OPIM-C (matched)', 'SUBSIM-mm': 'SUBSIM (matched)'}


def _has(size, m, model):
    graphs = SMALL if size == 'small' else LARGE_T
    return any(m in A.get('imgnn', {}).get(f'{model}|{g}|{r}', {}) for g in graphs for r in RATIOS)


# rows of a section: every method with a result on these graphs under this process (IMG_FAILED: attempted, no result)
IMG_FAILED = {('large', 'IC'): ('DeepSN',), ('large', 'LT'): ('DeepSN',)}   # DeepSN: GPU out of memory (YouTube), more than one hour (Pokec, LiveJournal)
IMG_BASE = {(size, model): [m for m in IMG_ALL if _has(size, m, model) or m in IMG_FAILED.get((size, model), ())
                             or (size == 'large' and INTERIM and any(k.startswith(model + '|') and k.endswith('|' + m) for k in INTERIM['pending']))]
            for size in ('small', 'large') for model in ('IC', 'LT')}


def img_rows(size, model):
    graphs = SMALL if size == 'small' else LARGE_T
    return [(OURS.get(m, HNAME.get(m, m)), [interim(f'{model}|{g}|{r}', m, agg_cell('imgnn', f'{model}|{g}|{r}', m)) if size == 'large'
                                            else agg_cell('imgnn', f'{model}|{g}|{r}', m) for g in graphs for r in RATIOS])
            for m in IMG_BASE[(size, model)] + ['ReachNet']]


# ======================================================================================= HIM benchmark (Table 4)
HDS = ('cora_ml', 'power_grid', 'facebook', 'github')
HA = json.load(open('results/him_all.json'))
HBASE = ['IMM', 'SubSIM', 'PIANO', 'ToupleGDD', 'IMINFECTOR', 'SGNN', 'GCNM', 'DeepIM', 'DeepSN', 'HIM-MD', 'HIM']


def him_ours_known(model, key):
    """Deterministic selections under the known parameters: one evaluation, mean and standard deviation over 1,000 simulations."""
    cells = []
    for g in HDS:
        for r in RATIOS:
            e = HA.get(g, {}).get(f'{model}@{r}', {}).get(key)
            cells.append(Cell(e['spread'], e.get('std'), 1000) if e else Cell(None))
    return cells


SIG = {}


def build_tables(do_render):
    """Result tables of RQ1 and RQ2 (IMGNN and HIM benchmarks): fills SIG and ROWS; renders only if do_render."""
    global CURKEY
    SIG.clear()
    for size, fname, label, graphs, cap in (
            ('small', 'tab_imgnn.tex', 'tab:imgnn', SMALL,
             'Influence spread (\\% of the nodes) on the small graphs of the IMGNN benchmark, mean$\\pm$standard deviation; marks as in Table~\\ref{tab:him}. '
             '(matched): the sampling algorithm given the probabilities of the evaluated process '
             'instead of the weighted cascade (IC only: no RR-set method models the deterministic threshold evaluator).'),
            ('large', 'tab_imgnn_large.tex', 'tab:imgnn_large', LARGE_T,
             'Influence spread (\\% of the nodes) on the large graphs of the IMGNN benchmark, mean$\\pm$standard deviation. '
             '--: out of memory or more than one hour. Marks as in Table~\\ref{tab:imgnn}.'
             + (' Red: provisional estimates for runs still in progress.' if ESTIM else
                ' Interim draft: $\\cdot$ still running; $^\\dagger$ not all runs finished.' if INTERIM else ''))):
        blocks = []
        for model in ('IC', 'LT'):
            rows = img_rows(size, model)
            CURKEY = (f'imgnn_{size}', model)
            SIG[CURKEY] = mark(rows); ROWS[(size, model)] = rows
            blocks.append((f'\\textsc{{{model}}}', rows, ours_start(rows)))
        if do_render:
            render(fname, cap, label, [(NAMES[g], PCT) for g in graphs], blocks, size='\\scriptsize', sep='3.1pt' if size == 'small' else '2.9pt')


    blocks = []
    for model in ('IC', 'LT', 'WIC', 'WLT'):
        rows = [(HNAME.get(m, m), [rep_him(model, m, g, i) for g in HDS for i in range(3)]) for m in HBASE]
        if model in ('WIC', 'WLT'):
            ours = [(OURS['ReachNet-L'], [agg_cell('him', f'{model}|{g}|{r}', 'ReachNet-L') for g in HDS for r in RATIOS])]
        else:
            ours = [(OURS['ReachNet'], him_ours_known(model, 'ReachNet'))]
        rows += ours
        CURKEY = ('him', model)
        SIG[CURKEY] = mark(rows); ROWS[('him', model)] = rows
        blocks.append((f'\\textsc{{{model}}}', rows, len(rows) - len(ours)))
    if do_render:
        render('tab_him.tex',
               'Influence spread (\\% of the nodes) on the HIM benchmark with known (IC, LT) and unknown (WIC, WLT) parameters, mean$\\pm$standard deviation '
               'over the simulations (for \\methodL over five trainings); baselines from~\\cite{qiao2025him}. Shaded: best mean of a column; underlined: second best; '
               '\\sig: above every baseline and significantly above the best one (Welch\'s $t$-test, Holm-corrected for the \\holmm{} comparisons of RQ1 and RQ2, $p<0.05$).',
               'tab:him', [(NAMES[g], PCT) for g in HDS], blocks, size='\\scriptsize', sep='2.3pt')


build_tables(False)                                     # first pass: unadjusted p-values of all comparisons
_fam = [(k, n, j, v[2]) for k, d in SIG.items() for (n, j), v in d.items() if v[2] is not None]
HOLM = {(k, n, j): q for (k, n, j, _), q in zip(_fam, holm([f[3] for f in _fam]))}
NHOLM = len(_fam); mac('holmm', str(NHOLM))
build_tables(True)                                      # second pass: marks and counts with Holm-adjusted p-values
mac('hbknownse', f"{max((HA[g][f'{mo}@{r}'][k] or {}).get('se', 0) for g in HDS for mo, k in (('IC', 'ReachNet'), ('LT', 'ReachNet')) for r in RATIOS if HA.get(g, {}).get(f'{mo}@{r}', {}).get(k)):.2f}")


# Twitter (IC, 1%): numbers for the text
for m, ab in (('ReachNet', 'RN'), ('SUBSIM', 'SUBSIM'), ('Degree', 'Degree')):
    v = A.get('imgnn', {}).get('IC|twitter|0.01', {}).get(m)
    mac(f'tw{ab}', f1(v['mean']) if v else '--')


# ======================================================================================= RQ3: time and memory on the workstation
PCR = 'results/pc/'


def jl(path):
    try:
        return json.load(open(path))
    except Exception:
        return None


def ftime(x):
    if x is None:
        return '--'
    if isinstance(x, str):
        return x
    return f'{x:.1f}' if x < 10 else f'{x:,.0f}'.replace(',', '{,}')


def fgb(x):
    return '--' if x is None else (f'{x:.1f}' if x < 10 else f'{x:.0f}')


IDLE = ('youtube', 'pokec')            # columns of the timing table (idle workstation)
TEXTG = ('livejournal', 'twitter')     # stated in the text: idle timing if available, else the production run (flagged)


def cpp_time(v):
    if v is None:
        return None
    if v.get('rc') is None:
        return '$>$1\\,h' if 'not finished' in (v.get('note') or '') else None
    if v.get('rc') != 0:
        return 'OOM' if 'bad_alloc' in (v.get('tail') or '') else 'fail'
    return v['time']


def time_cells():
    T = {}
    for g in LARGE:
        rt = jl(f'{PCR}time/{g}.json') or {}
        sel = (jl(f'{PCR}large/{g}.json') or {}).get('select', {})
        for lab in ('ReachNet', 'ReachNet-N'):
            gbs = []; T[(lab, g, 'threads')] = None; T[(lab, g, 'src')] = None
            for r in ('0.01', '0.10'):
                v = rt.get(f'{lab}|{r}|t36'); src = 'idle' if v else None
                if v is None and g in TEXTG:
                    v = sel.get(f'{lab}|IC|{r}'); src = 'prod' if v else None
                T[(lab, g, r)] = v['time'] if v else None
                if v:
                    gbs.append(v.get('rss_peak_gb') or 0); T[(lab, g, 'threads')] = v.get('threads'); T[(lab, g, 'src')] = T[(lab, g, 'src')] or src
            T[(lab, g, 'gb')] = (rt.get('peak_rss_gb') or (max(gbs) if gbs else None)) if T[(lab, g, 'src')] == 'idle' else (max(gbs) if gbs else None)
        for alg in ('IMM', 'OPIM-C', 'SUBSIM'):
            cj = jl(f'{PCR}cpp/{g}__time_{alg}.json') or {}; src = 'idle'
            if not any(k.startswith(f'{alg}|IC|') for k in cj) and g in TEXTG:
                cj = {**(jl(f'{PCR}cpp/{g}.json') or {}), **(jl(f'{PCR}cpp/{g}__{alg}.json') or {})}; src = 'prod'
            gbs = []
            for r in ('0.01', '0.10'):
                v = cj.get(f'{alg}|IC|{r}|0'); T[(alg, g, r)] = cpp_time(v)
                if T[(alg, g, r)] is None and r == '0.10':          # first run of this budget made separately (stage v52)
                    va = (jl(f'{PCR}cpp/{g}__att_{alg.lower().replace("-", "")}_ic10.json') or {}).get(f'{alg}|IC|{r}|0')
                    T[(alg, g, r)] = cpp_time(va)
                if v and v.get('rc') == 0:
                    gbs.append(v.get('peak_gb') or 0)
            T[(alg, g, 'gb')] = max(gbs) if gbs else None; T[(alg, g, 'src')] = src
        gbs = []                                                    # ReachNet with one thread (rn_time.py <graph> 1)
        for r in ('0.01', '0.10'):
            v = rt.get(f'ReachNet|{r}|t1'); T[('ReachNet-1t', g, r)] = v['time'] if v else None
            if v:
                gbs.append(v.get('rss_peak_gb') or 0)
        T[('ReachNet-1t', g, 'gb')] = max(gbs) if gbs else None
        sj = jl(f'{PCR}cpp/{g}__subsim_p1.json') or {}; gbs = []        # SUBSIM given the evaluated process (subsim_p1_job.py)
        for r in ('0.01', '0.10'):
            v = sj.get(f'SUBSIM-P1|IC|{r}|0')
            stopped = v is not None and str(v.get('note', '')).startswith('stopped:')   # memory guard while sharing the machine
            T[('SUBSIM-P1', g, r)] = None if (v is None or stopped) else cpp_time(v)
            if v and v.get('rc') == 0:
                gbs.append(v.get('peak_gb') or 0)
        T[('SUBSIM-P1', g, 'gb')] = max(gbs) if gbs else None
        ij = (jl(f'{PCR}imgnn/CA-GrQc_IC_s0.json') or {}).get('select_time' if g in IDLE else 'select', {})
        gbs = []
        for r in ('0.01', '0.10'):
            v = ij.get(f'{g}|{r}')
            T[('IMGNN', g, r)] = (v['loop_s'] + v['features_s']) if v else None
            if v:
                gbs.append(v.get('rss_peak_gb') or 0)
        T[('IMGNN', g, 'gb')] = max(gbs) if gbs else None
        tj = dict(jl(f'{PCR}touplegdd/{g}__time.json') or {})
        for _k, _v in (jl(f'{PCR}touplegdd/{g}__time2.json') or {}).items():      # retry on the GPU without display
            if 'error' not in _v or _k not in tj:
                tj[_k] = _v
        gbs = []
        for r in ('0.01', '0.10'):
            v = tj.get(f'{r}|0')
            if v is None:
                T[('ToupleGDD', g, r)] = None
            elif 'error' in v:
                T[('ToupleGDD', g, r)] = 'OOM' if 'memory' in v['error'].lower() else 'fail'
            else:
                T[('ToupleGDD', g, r)] = v['select_s'] + v['embed_s']; gbs.append(v.get('rss_peak_gb') or 0)
        T[('ToupleGDD', g, 'gb')] = max(gbs) if gbs else None
    return T


TT = time_cells()
SPM = any(TT.get(('SUBSIM-P1', g, r)) is not None for g in IDLE for r in ('0.01', '0.10'))
TLAB = {'SUBSIM-P1': 'SUBSIM (matched)', 'ReachNet-1t': '\\method' + OURS_TAG + ', one thread'}
ONE_T = any(TT.get(('ReachNet-1t', g, r)) is not None for g in IDLE for r in ('0.01', '0.10'))
L = ['\\begin{table}[t]\\centering\\scriptsize\\setlength{\\tabcolsep}{4.0pt}',
     '\\caption{Seed-selection time (s) at budgets of 1\\% and 10\\% and peak memory (GB) under the IC evaluator of the IMGNN benchmark '
     '(graph reading excluded). \\method uses 36 threads (one in the last row), the C++ programs one thread, IMGNN and ToupleGDD one GPU. '
     '$>$1\\,h: not finished within one hour, so no peak memory (--).'
     + (' SUBSIM (matched): given the probabilities of the evaluated process instead of the weighted cascade.' if SPM else '')
     + '}\\label{tab:time}',
     '\\begin{tabular}{@{}l' + 'rrr' * len(IDLE) + '@{}}\\toprule',
     ' & ' + ' & '.join(f'\\multicolumn{{3}}{{c}}{{{NAMES[g]}}}' for g in IDLE) + '\\\\' + ''.join(f'\\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}' for i in range(len(IDLE))),
     'Method & ' + ' & '.join('1\\% & 10\\% & GB' for _ in IDLE) + '\\\\\\midrule']
for m in ('IMM', 'OPIM-C', 'SUBSIM', 'SUBSIM-P1', 'ToupleGDD', 'IMGNN', 'ReachNet', 'ReachNet-1t'):
    if (m == 'SUBSIM-P1' and not SPM) or (m == 'ReachNet-1t' and not ONE_T):
        continue
    if m == 'ReachNet':
        L.append('\\midrule')
    L.append((OURS.get(m, TLAB.get(m, m))) + ' & ' + ' & '.join(f'{ftime(TT[(m, g, "0.01")])} & {ftime(TT[(m, g, "0.10")])} & {fgb(TT[(m, g, "gb")])}' for g in IDLE) + '\\\\')
L += ['\\bottomrule\\end{tabular}', '\\end{table}']
open(PAPER + 'tab_time.tex', 'w').write('\n'.join(L) + '\n')

# ======================================================================================= comparisons for the text
def cmp_rows(rows, cols, ours, ref=None):
    """Compares row `ours` with the best baseline of each column (ref=None) or with the baseline row `ref`.
    Returns wins, significant wins and losses, total, the labels of the columns lost, the margins and the columns won by most."""
    R = dict(rows); o = R.get(ours)
    w = sw = sl = t = 0; lost = []; marg = []
    if o is None:
        return dict(w=0, sw=0, sl=0, t=0, lost=[], marg=[], argmax=None)
    for j, col in enumerate(cols):
        oc = o[j]
        if oc.mean is None:
            continue
        if ref is None:
            cand = [c[j] for n, c in rows if not is_ours(n) and c[j].mean is not None]
            if not cand:
                continue
            bc = max(cand, key=lambda c: c.mean)
        else:
            bc = R[ref][j]
            if bc.mean is None:
                continue
        t += 1; d = oc.mean - bc.mean; marg.append((d, col))
        if d > 0:
            w += 1
        else:
            lost.append(col)
        p = ptest(oc, bc)
        if p is not None and p < 0.05:
            sw += d > 0; sl += d < 0
    return dict(w=w, sw=sw, sl=sl, t=t, lost=lost, marg=[d for d, _ in marg], argmax=max(marg)[1] if marg else None)


def collabels(graphs):
    return [f'{NAMES[g]} at {b}' for g in graphs for b in ('1\\%', '5\\%', '10\\%')]


def _join(x, oxford=False):
    return x[0] if len(x) == 1 else ', '.join(x[:-1]) + (', and ' if oxford else ' and ') + x[-1]


def lst(x):
    """Joins labels; labels of the form 'Graph at budget' are merged per graph ('GitHub at 5\\% and 10\\%', 'at all budgets')."""
    x = list(x)
    if not x:
        return 'none'
    if all(' at ' in v for v in x):
        groups = {}
        for v in x:
            g, b = v.split(' at ', 1); groups.setdefault(g, []).append(b)
        segs = [f'{g} at all budgets' if len(bs) == 3 else f'{g} at ' + _join(bs) for g, bs in groups.items()]
        return _join(segs, oxford=any(' and ' in t for t in segs) and len(segs) > 1)
    return _join(x)


WORDS = {0: 'none', 1: 'one', 2: 'two', 3: 'three', 4: 'four', 5: 'five', 6: 'six', 7: 'seven', 8: 'eight', 9: 'nine', 10: 'ten', 11: 'eleven', 12: 'twelve'}


def merged(model):
    """Rows of the small and the large IMGNN tables side by side (rows present in both, in the order of the small one;
    Degree, which only the large table has, is added with empty small-graph cells)."""
    sm, lg = ROWS[('small', model)], ROWS[('large', model)]
    cols = collabels(SMALL) + collabels(LARGE_T)
    names = [n for n, _ in sm] + [n for n, _ in lg if n not in dict(sm)]
    empty = [Cell(None)] * len(collabels(SMALL)); emptyl = [Cell(None)] * len(collabels(LARGE_T))
    return [(n, dict(sm).get(n, empty) + dict(lg).get(n, emptyl)) for n in names], cols


# ---------------------------------------------------------------------------------------------- text macros: RQ1/RQ2
tot = dict(w=0, t=0, sw=0, sl=0)
_lost = []
for model in ('IC', 'LT'):
    rows, cols = merged(model)
    c = cmp_rows(rows, cols, OURS['ReachNet'])
    mac(f'img{model}winsbest', c['w']); mac(f'img{model}totbest', c['t']); mac(f'img{model}sigbest', c['sw']); mac(f'img{model}siglossbest', c['sl'])
    mac(f'img{model}lostbest', lst(c['lost']))
    for k in tot:
        tot[k] += c[k]
    if c['lost']:
        _lost.append(f"{lst(c['lost'])} under {model}")
_sent = (f'Against the best baseline of each setting, \\method has the higher mean in {tot["w"]} of the {tot["t"]} settings of this benchmark, '
         f'significantly so in {tot["sw"]}')
if V2:                                    # version 2: no counts, as in the abstract; name the settings a baseline leads, with the margin under IC
    assert tot['w'] > tot['t'] / 2 and tot['sw'] >= 0.9 * tot['w'], 'the qualitative wording below no longer holds'
    _sent = 'Against the best baseline of each setting, \\method has the higher mean in most settings of this benchmark, nearly always significantly'
    _parts = []
    for model in ('IC', 'LT'):
        c_ = cmp_rows(*merged(model), OURS['ReachNet'])
        if c_['lost']:
            _neg = [-d for d in c_['marg'] if d < 0]
            _parts.append(f"{lst(c_['lost'])} under {model}" + (f", by at most {max(_neg):.1f} points" if model == 'IC' and _neg else ''))
    if _parts:
        _sent += '; it is behind in ' + ', and in '.join(_parts)
elif _lost:
    _sent += '; it is behind in ' + ' and in '.join(_lost) + (f', significantly so in {tot["sl"]}' if tot['sl'] else '')
mac('imgbestsentence', _sent + '.')

htot = dict(w=0, t=0, sw=0, sl=0)
for model in ('IC', 'LT', 'WIC', 'WLT'):
    rows = ROWS[('him', model)]; cols = collabels(HDS)
    ours = OURS['ReachNet-L'] if model in ('WIC', 'WLT') else OURS['ReachNet']
    b = cmp_rows(rows, cols, ours)                 # against the best of the eleven baselines
    h = cmp_rows(rows, cols, ours, 'HIM')          # against HIM
    mac(f'hb{model}best', b['w']); mac(f'hb{model}tot', b['t']); mac(f'hb{model}sig', b['sw']); mac(f'hb{model}sigloss', b['sl'])
    mac(f'hb{model}lostbest', lst(b['lost']))
    mac(f'hb{model}winshim', h['w']); mac(f'hb{model}losthim', lst(h['lost']))
    if h['marg']:
        mac(f'hb{model}gainhim', f'{np.mean(h["marg"]):.1f}'); mac(f'hb{model}gainmaxhim', f'{np.max(h["marg"]):.1f}')
    if b['marg']:
        mac(f'hb{model}gainmaxbest', f'{np.max(b["marg"]):.1f}'); mac(f'hb{model}gainmaxat', b['argmax'])
        _neg = [-d for d in b['marg'] if d <= 0]; mac(f'hb{model}lostgap', f'{max(_neg):.1f}' if _neg else '0.0')
    n_ = int(b['sl'])
    mac(f'hb{model}lossphrase', 'and is never significantly below it' if n_ == 0 else f'and is significantly below it in {WORDS.get(n_, n_)}')
    for k in htot:
        htot[k] += b[k]
mac('sumbw', tot['w'] + htot['w']); mac('sumbt', tot['t'] + htot['t'])
mac('sumbsw', tot['sw'] + htot['sw']); mac('sumbsl', tot['sl'] + htot['sl'])
# spread range of all methods in the settings that HIM wins under IC (to qualify the exception in the text)
_ic = ROWS[('him', 'IC')]; _icl = collabels(HDS)
_spans = []
for j, col in enumerate(_icl):
    vals = [c[j].mean for n, c in _ic if c[j].mean is not None]
    o = dict(_ic)[OURS['ReachNet']][j]; hm = dict(_ic)['HIM'][j]
    if o.mean is not None and hm.mean is not None and o.mean <= hm.mean:
        _spans.append(max(vals) - min(vals))
mac('hbICexceptspan', f'{max(_spans):.1f}' if _spans else '0.0')


# ---------------------------------------------------------------------------------------------- real cascades, sensitivity
if os.path.exists('results/real_summary.json'):
    RS = json.load(open('results/real_summary.json'))
    dsets = sorted({k.split('|')[0] for k in RS})
    def best(key):
        M_ = RS[key]['methods']; return min(M_, key=lambda m: M_[m]['nll'])
    t30 = [d for d in dsets if f'{d}|30' in RS]; tall = [d for d in dsets if f'{d}|all' in RS]
    mac('realthirtywin', sum(best(f'{d}|30') == 'ReachNet-L' for d in t30))
    imp = [100 * (1 - RS[f'{d}|30']['methods']['ReachNet-L']['nll'] / RS[f'{d}|30']['methods']['constant']['nll']) for d in t30]
    mac('realthirtyimp', f'{min(imp):.1f}--{max(imp):.1f}\\%' if imp else '--')
    mac('realthirtyedgebad', sum(RS[f'{d}|30']['methods']['per-edge']['nll'] >= RS[f'{d}|30']['methods']['constant']['nll'] for d in t30))
    mac('realallpe', sum(best(f'{d}|all') == 'per-edge' for d in tall))
    _w = lambda k, tot: ('all three' if k == tot == 3 else ('both' if k == tot == 2 else ('none' if k == 0 else f'{WORDS.get(k, k)} of the {WORDS.get(tot, tot)}')))
    mac('realthirtywinphrase', _w(int(M['realthirtywin']), len(t30)))
    mac('realthirtyedgebadphrase', _w(int(M['realthirtyedgebad']), len(t30)))
    mac('realallpephrase', _w(int(M['realallpe']), len(tall)))
    na = [RS[f'{d}|all']['ntrain'] for d in tall]
    mac('realallmin', f'{min(na):,}'.replace(',', '{,}') if na else '--'); mac('realallmax', f'{max(na):,}'.replace(',', '{,}') if na else '--')
    sh = []
    for d in tall:
        M_ = RS[f'{d}|all']['methods']; gap = M_['ReachNet-L']['nll'] - M_['per-edge']['nll']
        if gap > 0:
            sh.append((M_['ReachNet-L']['nll'] - M_['ReachNet-L+co']['nll']) / gap)
    mac('realcoshare', f'{100 * np.mean(sh):.0f}' if sh else '--')
    cf = [RS[k]['methods']['credit']['nll'] / RS[k]['methods']['constant']['nll'] for k in RS]
    wf = [RS[k]['methods']['WC']['nll'] / RS[k]['methods']['constant']['nll'] for k in RS]
    mac('realcreditfac', f'{min(cf):.1f}--{max(cf):.1f}'); mac('realwcfac', f'{min(wf):.1f}--{max(wf):.1f}')
    nn = [RS[k]['n'] for k in RS]
    mac('realnmin', f'{min(nn) / 1000:.1f}k'.replace('.0k', 'k')); mac('realnmax', f'{max(nn) / 1000:.1f}k'.replace('.0k', 'k'))
SE = json.load(open('results/sens.json'))
if V2:                                    # version 2: only the graphs drawn in the knob figure (NetScience is not drawn)
    SE = {k: v for k, v in SE.items() if not k.endswith('_netscience')}
d1 = [SE[k]['D=3'][r]['spread'] - SE[k]['D=1'][r]['spread'] for k in SE for r in RATIOS]
dd = [abs(SE[k][f'D={D}'][r]['spread'] - SE[k]['D=3'][r]['spread']) for k in SE for r in RATIOS for D in (2, 4, 5, 6)]
tt = [abs(SE[k][f'tau={t}'][r]['spread'] - SE[k]['D=3'][r]['spread']) for k in SE for r in RATIOS for t in ('0', '0.005', '0.01', '0.05', '0.1', '0.2')]
mac('sensDonemean', f'{np.mean(d1):.1f}'); mac('sensDonemax', f'{np.max(d1):.1f}'); mac('sensDrange', f'{np.max(dd):.1f}'); mac('senstaumax', f'{np.max(tt):.2f}')


# ---------------------------------------------------------------------------------------------- specific numbers for RQ1
def aggm(bench, key, m):
    v = A.get(bench, {}).get(key, {}).get(m); return None if not v else v['mean']


mac('immcoraltrun', f1(aggm('imgnn', 'LT|cora_ml|0.05', 'IMM') or float('nan')))
mac('rncoraltrun', f1(aggm('imgnn', 'LT|cora_ml|0.05', 'ReachNet') or float('nan')))
mac('opimnsrun', f1(aggm('imgnn', 'IC|netscience|0.01', 'OPIM-C') or float('nan')))
_bad = []
for _g in LARGE_T:
    for _i, _r in enumerate(RATIOS):
        _d = aggm('imgnn', f'LT|{_g}|{_r}', 'Degree'); _o = aggm('imgnn', f'LT|{_g}|{_r}', 'ReachNet')
        if _d is not None and _o is not None and _d - _o > 5:
            _bad.append((_g, PCT[_i], _d, _o))
mac('ltdegreesentence', ('' if not _bad else
    'The deterministic threshold process has a sharp transition, and on the large graphs the seed sets of the threshold variant can stay below it: on '
    + lst([f'{NAMES[g]} at {p}' for g, p, d, o in _bad]) + ' the nodes of highest degree activate ' + lst([f'{d:.1f}\\%' for g, p, d, o in _bad])
    + ' of the nodes, against ' + lst([f'{o:.1f}\\%' for g, p, d, o in _bad]) + '.'))
lw = lt_ = 0
for model in ('IC', 'LT'):
    c = cmp_rows(ROWS[('large', model)], collabels(LARGE_T), OURS['ReachNet']); lw += c['w']; lt_ += c['t']
mac('largeestnote', ' Red: provisional estimates for runs still in progress (a red cross: no result expected).' if ESTIM else '')
mac('imglargesentence', f'On the three large graphs alone, \\method is above the best baseline in {lw} of the {lt_} settings.' if lt_ else '')


# macros for every number of the RQ3 text: t<Method><graph><budget>, gb<Method><graph>
ABBR = {'youtube': 'yt', 'pokec': 'pk', 'livejournal': 'lj', 'twitter': 'tw'}
MABBR = {'ReachNet': 'RN', 'ReachNet-N': 'RNN', 'IMM': 'IMM', 'OPIM-C': 'OPIM', 'SUBSIM': 'SUBSIM', 'IMGNN': 'IMGNN', 'ToupleGDD': 'TGDD', 'SUBSIM-P1': 'SUBSIMP', 'ReachNet-1t': 'RNone'}
for (m, g, k), v in TT.items():
    if k == 'src':
        continue
    if k == 'threads':
        mac(f'thr{MABBR[m]}{ABBR[g]}', '--' if v is None else str(v))
    elif k == 'gb':
        mac(f'gb{MABBR[m]}{ABBR[g]}', fgb(v))
    else:
        mac(f't{MABBR[m]}{ABBR[g]}{"one" if k == "0.01" else "ten"}', ftime(v))
prod = any(TT.get((m, g, 'src')) == 'prod' for m in ('ReachNet', 'SUBSIM') for g in TEXTG)
_lj = (f"on LiveJournal, with 10.7 million nodes and 225 million directed edges, \\method selects 1\\% of the nodes in {ftime(TT[('ReachNet', 'livejournal', '0.01')])}\\,s "
       f"with a peak memory of {fgb(TT[('ReachNet', 'livejournal', 'gb')])}\\,GB, and on Twitter, with 41.7 million nodes and 2.4 billion directed edges in the evaluated "
       f"instance, in {ftime(TT[('ReachNet', 'twitter', '0.01')])}\\,s with {fgb(TT[('ReachNet', 'twitter', 'gb')])}\\,GB; SUBSIM needs "
       f"{ftime(TT[('SUBSIM', 'livejournal', '0.01')])} and {ftime(TT[('SUBSIM', 'twitter', '0.01')])}\\,s")
def _tv(x):
    """A time with its unit; time-outs in words."""
    if x is None:
        return None
    if isinstance(x, str):
        return 'more than one hour' if '1\\,h' in x else x
    return ftime(x) + '\\,s'


def _pair(m):
    a, b = TT.get((m, 'youtube', '0.10')), TT.get((m, 'pokec', '0.10'))
    if a is None and b is None:
        return None
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return f'{ftime(a)} and {ftime(b)}\\,s'
    bt = _tv(b)
    if b is None and isinstance(TT.get((m, 'pokec', '0.01')), str):
        bt = 'more than one hour already at 1\\%'
    return f'{_tv(a) or "--"} and {bt or "--"}'


_full, _to = [], []
for lab, m in (('SUBSIM', 'SUBSIM'), ('OPIM-C', 'OPIM-C'), ('IMM', 'IMM'), ('IMGNN', 'IMGNN'), ('ToupleGDD', 'ToupleGDD')):
    _a, _b = TT.get((m, 'youtube', '0.10')), TT.get((m, 'pokec', '0.10'))
    if isinstance(_a, (int, float)) and _b is None and isinstance(TT.get((m, 'pokec', '0.01')), str):
        _to.append((lab, _a))                                   # finished on YouTube, timed out on Pokec at 1%
    elif _pair(m):
        _full.append((lab, _pair(m)))
_ts = f'On YouTube and Pokec, \\method needs {_pair("ReachNet")} at the 10\\% budget, ' + ', '.join(f'{l} {v}' for l, v in _full[:-1]) \
    + (f', and {_full[-1][0]} {_full[-1][1]}' if _full else '')
if _to:
    _ts += (f'; {lst([l for l, _ in _to])} need{"s" if len(_to) == 1 else ""} {lst([ftime(a) for _, a in _to])}\\,s on YouTube '
            f'but did not finish even the 1\\% budget on Pokec within one hour')
mac('ttablesentence', _ts + '.')
_tlj, _ttw = TT.get(('ReachNet', 'livejournal', '0.01')), TT.get(('ReachNet', 'twitter', '0.01'))
_mlj = jl(f'{PCR}time/livejournal.json') or {}; _mtw = jl(f'{PCR}time/twitter.json') or {}
mac('tscalesentence', '' if not (isinstance(_tlj, (int, float)) and isinstance(_ttw, (int, float)) and _mlj.get('m') and _mtw.get('m')) else
    f'from LiveJournal to Twitter, {_mtw["m"] / _mlj["m"]:.1f} times as many edges take {_ttw / _tlj:.1f} times as long.')
_sgb = [TT.get(('SUBSIM', g, 'gb')) for g in TEXTG]
_lj = _lj + (f' and at most {fgb(max(x for x in _sgb if x is not None))}\\,GB' if any(x is not None for x in _sgb) else '')
mac('tlargesentence', ('O' + _lj[1:] if not prod else
                       'The two largest graphs were processed while other jobs shared the machine, so their times are upper bounds: ' + _lj) + '.')
_sps = jl('results/subsim_p1_small.json') or {}
_d = [(_e['ReachNet']['mean'] - _sps[g][q]['mean']) for g in ('netscience', 'cora_ml', 'CA-GrQc') for q in ('0.01', '0.05', '0.10')
      for _e in [A.get('imgnn', {}).get(f'IC|{g}|{q}') or {}] if g in _sps and 'ReachNet' in _e]
mac('spmsmallmean', f'{np.mean(_d):.2f}' if _d else '--'); mac('spmsmallmin', f'{min(_d):.2f}' if _d else '--')
mac('spmsmallmax', f'{max(_d):.2f}' if _d else '--'); mac('spmsmalln', str(len(_d)))


def _spm_part(g):
    a, b = TT.get(('SUBSIM-P1', g, '0.01')), TT.get(('SUBSIM-P1', g, '0.10'))
    num = lambda x: isinstance(x, (int, float)); slow = lambda x: isinstance(x, str) and x.startswith('$>$')
    if num(a) and num(b):
        return f'needs {ftime(a)} and {ftime(b)}\\,s at the 1\\% and 10\\% budgets on {NAMES[g]}'
    if num(a) and slow(b):
        return f'needs {ftime(a)}\\,s at the 1\\% budget and more than one hour at 10\\% on {NAMES[g]}'
    if num(a):
        return f'needs {ftime(a)}\\,s at the 1\\% budget on {NAMES[g]}'
    if slow(a) and slow(b):
        return f'does not finish within one hour on {NAMES[g]}, at either budget'
    if slow(a):
        return f'does not finish the 1\\% budget on {NAMES[g]} within one hour'
    return None


_sp = [x for x in (_spm_part(g) for g in IDLE) if x]
_slow1 = [NAMES[g] for g in IDLE if (_spm_part(g) or '').startswith('does not finish the 1')]
_spall = {g: (jl(f'{PCR}cpp/{g}__subsim_p1.json') or {}) for g in ('youtube', 'pokec', 'livejournal')}
_sprec = [_spall[g].get(f'SUBSIM-P1|IC|{r}|0') for g in _spall for r in ('0.01', '0.10')]
_spnone = all(v is not None and v.get('rc') is None and str(v.get('note', '')).startswith('not finished') for v in _sprec)
if _spnone:                                                     # no run finished on any large graph, at either budget
    _pk = [v['peak_gb'] for v in _sprec if v.get('peak_gb')]
    _spt = (f'finishes neither budget within one hour on YouTube, Pokec or LiveJournal, while its memory grows to '
            f'{fgb(min(_pk))}--{fgb(max(_pk))}\\,GB')
elif _slow1 and len(_slow1) == len(_sp):                         # the same outcome on every graph: one clause
    _spt = f'does not finish the 1\\% budget within one hour on {" or ".join(_slow1)}'
else:
    _spt = '; it '.join(_sp)
mac('spmsentence', '' if not _sp else 'Given the probabilities of the evaluated process instead of the weighted cascade (matched), SUBSIM ' + _spt + '.')
_ya = TT.get(('SUBSIM-P1', 'youtube', '0.01'))
_yrec = (jl(f'{PCR}cpp/youtube__subsim_p1.json') or {}).get('SUBSIM-P1|IC|0.01|0') or {}
_ygb = f", after its memory had reached {fgb(_yrec['peak_gb'])}\\,GB" if _yrec.get('peak_gb') and _yrec.get('rc') is None else ''
mac('spmytclause', 'and matched SUBSIM is still running' if _ya is None else
    (f'and matched SUBSIM does not finish the 1\\% budget within one hour{_ygb} (Table~\\ref{{tab:time}})' if isinstance(_ya, str) and _ya.startswith('$>$') else
     f'and matched SUBSIM needs {ftime(_ya)}\\,s at the 1\\% budget, against {ftime(TT.get(("SUBSIM", "youtube", "0.01")))}\\,s on the weighted cascade (Table~\\ref{{tab:time}})'))
_mmd = []                                                       # ReachNet minus the best matched sampling algorithm (small graphs, IC)
for g in SMALL:
    for q in RATIOS:
        _e = A.get('imgnn', {}).get(f'IC|{g}|{q}', {})
        _mm = [_e[m]['mean'] for m in ('IMM-mm', 'OPIM-C-mm', 'SUBSIM-mm') if m in _e]
        if _mm and 'ReachNet' in _e:
            _mmd.append(_e['ReachNet']['mean'] - max(_mm))
mac('mmmin', f'{min(_mmd):.2f}' if _mmd else '--'); mac('mmmax', f'{max(_mmd):.2f}' if _mmd else '--')
mac('mmmean', f'{np.mean(_mmd):.2f}' if _mmd else '--'); mac('mmn', str(len(_mmd)))
mac('mmabove', str(sum(d > 0 for d in _mmd)))
_e = A.get('imgnn', {}).get('IC|netscience|0.01', {}).get('OPIM-C-mm')
mac('mmopimns', f"{_e['mean']:.2f}" if _e else '--')
mac('mmlargeclause', 'matched SUBSIM finishes neither budget within one hour on any of the large graphs (Table~\\ref{tab:time})' if _spnone else
    'matched SUBSIM is still running on the large graphs' if _ya is None else
    (f'matched SUBSIM does not finish the 1\\% budget on YouTube within one hour{_ygb} (Table~\\ref{{tab:time}})' if isinstance(_ya, str) and _ya.startswith('$>$') else
     f'matched SUBSIM needs {ftime(_ya)}\\,s for the 1\\% budget on YouTube (Table~\\ref{{tab:time}})'))
if V2:                                    # version 2: the same clause as a sentence of its own (shorter sentences)
    mac('mmlargesentence', M['mmlargeclause'][0].upper() + M['mmlargeclause'][1:] + '.')
_wo = jl('results/wic_oracle.json') or {}                       # WIC: selection with the true hidden probabilities
_wd = [(_wo[g][r]['oracle']['mean'] - A['him'][f'WIC|{g}|{r}']['ReachNet-L']['mean']) for g in HDS for r in RATIOS
       if g in _wo and f'WIC|{g}|{r}' in A.get('him', {}) and 'ReachNet-L' in A['him'][f'WIC|{g}|{r}']]
mac('wicoracmax', f'{max(abs(x) for x in _wd):.2f}' if _wd else '--'); mac('wicoracmean', f'{np.mean(_wd):+.2f}'.replace('+', '') if _wd else '--')
_wl = [-v[1] for (n_, j), v in SIG.get(('him', 'WIC'), {}).items() if v[1] < 0]
mac('wicmaxloss', f'{max(_wl):.1f}' if _wl else '--')
# WIC with depth five (same learned gates, results/wic_depth.json): settings lost at the deployed depth that it wins
_wdj = jl('results/wic_depth.json') or {}
_wcol = [(g, r) for g in HDS for r in RATIOS]
_lost = [(j, v) for (n_, j), v in SIG.get(('him', 'WIC'), {}).items() if v[1] < 0]
_won5 = 0; _n5 = 0; _gain = []
for j, v in _lost:
    g, r = _wcol[j]; vals5 = [x[f'{r}|D5'] for k, x in _wdj.items() if k.startswith(g + '|') and f'{r}|D5' in x]
    vals3 = [x[f'{r}|D3'] for k, x in _wdj.items() if k.startswith(g + '|') and f'{r}|D3' in x]
    if len(vals5) == 5:
        _n5 += 1; best = A['him'][f'WIC|{g}|{r}']['ReachNet-L']['mean'] - v[1]
        _won5 += np.mean(vals5) > best; _gain.append(np.mean(vals5) - np.mean(vals3))
mac('wicdfivewon', str(int(_won5))); mac('wicdfiven', str(_n5))
mac('wicdfivegain', f'{min(_gain):.1f}--{max(_gain):.1f}' if _gain else '--')
# seed selection on real cascades (real_im_job.py): gap to selection on the reference process, averaged over the
# datasets, splits and budgets; Douban from the CPU re-runs (tag 'c')
_rim = {}
for _f in sorted(glob.glob(f'{PCR}real_im/*.json')):
    _b = os.path.basename(_f)[:-5]; _ds, _sd = _b.rsplit('_s', 1)
    if _ds == 'douban' and not _sd.endswith('c'):
        continue
    _rim[_b] = json.load(open(_f))
_RIMM = {'ReachNet-L': 'RN', 'ReachNet-L+co': 'RNco', 'per-edge': 'PE', 'constant': 'CO', 'credit': 'CR', 'WC': 'WC', 'Degree': 'DG'}
for _N in ('n30', 'n100'):
    for _m, _ab in _RIMM.items():
        _g = [d[_N]['methods'][_m][r]['spread'] - d[_N]['methods']['oracle'][r]['spread'] for d in _rim.values() if _N in d for r in RATIOS]
        mac(f'rim{_ab}{"thirty" if _N == "n30" else "hundred"}', f'{-np.mean(_g):.2f}' if _g else '--')
mac('rimruns', str(sum('n30' in d for d in _rim.values())))
_lrn, _non = [], []
for _N in ('n30', 'n100'):
    _gap = {m: -np.mean([d[_N]['methods'][m][r]['spread'] - d[_N]['methods']['oracle'][r]['spread'] for d in _rim.values() if _N in d for r in RATIOS])
            for m in _RIMM if any(_N in d for d in _rim.values())}
    if _gap:
        _l = [_gap[m] for m in ('ReachNet-L', 'ReachNet-L+co', 'per-edge', 'constant')]; _o = [_gap[m] for m in ('credit', 'WC', 'Degree')]
        _lrn.append(max(_l) - min(_l)); _non.append(min(_o) - max(_l))
mac('rimlearnedrange', f'{max(_lrn):.2f}' if _lrn else '--'); mac('rimadv', f'{min(_non):.2f}' if _non else '--')
mac('rimdatasets', str(len({k.rsplit('_s', 1)[0] for k in _rim})))
_t1 = []                                                        # ReachNet with one thread, as the C++ programs
for g in IDLE:
    _rt = jl(f'{PCR}time/{g}.json') or {}
    _a, _b = _rt.get('ReachNet|0.01|t1'), _rt.get('ReachNet|0.10|t1')
    if _a and _b:
        _t1.append(f'{ftime(_a["time"])} and {ftime(_b["time"])}\\,s on {NAMES[g]}')
mac('tonethreadsentence', '' if not _t1 else 'With one thread, like the C++ programs, \\method needs ' + lst(_t1) + ' at the 1\\% and 10\\% budgets.')
mac('timesentences', M.get('timesentences', '[timing results pending]'))
mac('trainsentences', M.get('trainsentences', '[training times pending]'))


# ---------------------------------------------------------------------------------------------- Table 1: the graphs
GS = jl('results/graph_stats.json') or {}
DOMAIN = {'netscience': 'co-authorship', 'cora_ml': 'citation', 'CA-GrQc': 'co-authorship', 'youtube': 'online social',
          'pokec': 'online social', 'livejournal': 'user--group membership', 'twitter': 'online social (follower)',
          'power_grid': 'infrastructure', 'facebook': 'online social', 'github': 'developer social',
          'christianity': 'Q\\&A community', 'android': 'Q\\&A community', 'douban': 'online social'}
DIRECTED = {'pokec', 'twitter'}
DEV, BOTH = {'netscience', 'power_grid'}, {'cora_ml'}
GROUPS = [['cora_ml', 'power_grid', 'facebook', 'github'],
          ['netscience', 'CA-GrQc', 'youtube', 'pokec', 'livejournal', 'twitter'], ['christianity', 'android', 'douban']]
TNAME = dict(NAMES, christianity='Christianity', android='Android', douban='Douban')
_th = lambda x: f'{x:,}'.replace(',', '{,}')
_src = {}
if V2:
    # no group labels (the datasets paragraph names the sources); components, LCC and D90 on the symmetrized graph stated
    # once; an LCC share that rounds to 1.00 on a graph with several components is shown as >0.99
    L = ['\\begin{table}[t]\\centering\\footnotesize\\setlength{\\tabcolsep}{5pt}',
         '\\caption{Statistics of the graphs. $|E|$: edges, undirected ones counted once (Pokec and Twitter are directed); Comp.: connected components; '
         'LCC: share of nodes in the largest one; $D_{90}$: 90th-percentile effective diameter, interpolated (@SRC@). Comp., LCC and $D_{90}$ are computed '
         'on the symmetrized graph. \\dag: graphs on which the threshold variant was configured; \\ddag: also in the IMGNN benchmark.}\\label{tab:data}',
         '\\begin{tabular}{@{}lrrrrrl@{}}\\toprule',
         'Graph & $|V|$ & $|E|$ & Comp. & LCC & $D_{90}$ & Domain\\\\', '\\midrule']
    def _lcc(st):
        v = f'{st["lcc_share"]:.2f}'
        return '$>$0.99' if v == '1.00' and st['components'] > 1 else v
    for gi, grp in enumerate(GROUPS):
        if gi:
            L.append('\\midrule')          # groups as in the datasets paragraph, without heading rows
        for g in grp:
            st = GS.get(g)
            if not st:
                L.append(f'{TNAME[g]} & -- & -- & -- & -- & -- & {DOMAIN[g]}\\\\'); continue
            m_ = st['m_listed'] if g in DIRECTED else st['m_sym']
            mark = ('$^\\dag$' if g in DEV else '') + ('$^\\ddag$' if g in BOTH else '')
            _src.setdefault('exact' if st['exact'] else st['sources'], []).append(TNAME[g])
            L.append(f'{TNAME[g]}{mark} & {_th(st["n"])} & {_th(m_)} & {_th(st["components"])} & {_lcc(st)} & {st["d90"]:.1f} & {DOMAIN[g]}\\\\')
else:
    L = ['\\begin{table}[t]\\centering\\footnotesize\\setlength{\\tabcolsep}{5pt}',
         '\\caption{Statistics of the graphs (top: HIM benchmark~\\cite{qiao2025him}, Table~\\ref{tab:him}; middle: IMGNN benchmark~\\cite{zhang2026imgnn}, '
         'Table~\\ref{tab:imgnn} and Figure~\\ref{fig:large}; bottom: social graphs of the cascade sets, Figure~\\ref{fig:real}). '
         '$|E|$: edges, undirected ones counted once (Pokec and Twitter are directed); Comp.: connected components; LCC: share of nodes in the largest one; '
         '$D_{90}$: 90th-percentile effective diameter, interpolated (@SRC@), all on the symmetrized graph. '
         '\\dag: graphs on which the threshold variant was configured; \\ddag: also in the IMGNN benchmark.}\\label{tab:data}',
         '\\begin{tabular}{@{}lrrrrrl@{}}\\toprule',
         'Graph & $|V|$ & $|E|$ & Comp. & LCC & $D_{90}$ & Domain\\\\']
    for gi, grp in enumerate(GROUPS):
        L.append('\\midrule')
        for g in grp:
            st = GS.get(g)
            if not st:
                L.append(f'{TNAME[g]} & -- & -- & -- & -- & -- & {DOMAIN[g]}\\\\'); continue
            m_ = st['m_listed'] if g in DIRECTED else st['m_sym']
            mark = ('$^\\dag$' if g in DEV else '') + ('$^\\ddag$' if g in BOTH else '')
            _src.setdefault('exact' if st['exact'] else st['sources'], []).append(TNAME[g])
            L.append(f'{TNAME[g]}{mark} & {_th(st["n"])} & {_th(m_)} & {_th(st["components"])} & {st["lcc_share"]:.2f} & {st["d90"]:.1f} & {DOMAIN[g]}\\\\')
L += ['\\bottomrule\\end{tabular}', '\\end{table}']
_parts = []
for i, k in enumerate(sorted((k for k in _src if k != 'exact'), reverse=True)):
    _parts.append(f'{_th(k)}' + (' sampled sources' if i == 0 else '') + ' on ' + lst(_src[k]))
_srcs = ('exact below 10{,}000 nodes; ' if 'exact' in _src else '') + ', '.join(_parts)
open(PAPER + 'tab_data.tex', 'w').write('\n'.join(L).replace('@SRC@', _srcs) + '\n')
if all(GS.get(g) for g in ('netscience', 'CA-GrQc', 'power_grid')):
    _soc = [GS[g]['d90'] for g in GS if 'social' in DOMAIN.get(g, '') or 'Q' in DOMAIN.get(g, '')]
    mac('datastructsentence', f'They differ in structure as well as in size: NetScience and CA-GrQc fall apart into {GS["netscience"]["components"]} and '
        f'{GS["CA-GrQc"]["components"]} components, Power Grid has long paths ($D_{{90}}={GS["power_grid"]["d90"]:.1f}$), and the social graphs '
        f'are small worlds with $D_{{90}}$ between {min(_soc):.1f} and {max(_soc):.1f}.')
# ----------------------------------------------------------------------------- ablation table (deployed row, one change per row, control)
_ab = json.load(open('results/ablation.json'))
ABL_T = [('\\method (deployed)', 'default'), None,
         ('$R=1$ (one refresh)', 'rounds=1'), ('$R=5$', 'rounds=5'), ('no push', 'no push'), ('one-hop push', 'push 1 hop'),
         ('three-hop push', 'push 3 hops'), ('node-level closure', 'closure=node-level'), ('$D=1$', 'depth=1'), ('$D=2$', 'depth=2'),
         ('$D=5$', 'depth=5'), ('geometric refresh schedule', 'geometric schedule'), None,
         ('top-$K$ gradient at $x=0$, no push', 'rounds=1, no push (top-K)')]
_cols = [f'{pr}_{g}' for pr in ('p1', 'p2') for g in ('cora_ml', 'CA-GrQc', 'power_grid')]
_L = ['\\begin{table}[t]',
      '\\caption{Ablations at the 10\\% budget, as a percentage of sequential selection ($R=K$, one forward and one backward pass per seed). '
      'The top row is the deployed configuration ($R=\\defaultrounds$, $D=\\defaultdepth$, two-hop push, edge-level closure); the middle block changes one '
      'mechanism per row, and the last row is the score-and-rank control. IC: evaluator of the IMGNN benchmark; WC: weighted cascade.}',
      '\\label{tab:ablation}', '\\footnotesize', '\\setlength{\\tabcolsep}{5pt}', '\\begin{tabular}{@{}lrrrrrr@{}}', '\\toprule',
      ' & \\multicolumn{3}{c}{IC} & \\multicolumn{3}{c}{WC}\\\\', '\\cmidrule(lr){2-4}\\cmidrule(l){5-7}',
      'Variant & Cora\\_ML & CA-GrQc & Power Grid & Cora\\_ML & CA-GrQc & Power Grid\\\\', '\\midrule']
for row in ABL_T:
    if row is None:
        _L.append('\\midrule'); continue
    lab, key = row
    vals = [100 * _ab[c][key]['0.10']['spread'] / _ab[c]['rounds=K (sequential)']['0.10']['spread'] for c in _cols]
    _L.append(lab + ' & ' + ' & '.join(f'{v:.1f}' for v in vals) + '\\\\')
_L += ['\\bottomrule', '\\end{tabular}', '\\end{table}', '']
open(PAPER + 'tab_ablation.tex', 'w').write('\n'.join(_L))

if V2:                                    # version 2 summary: leads per benchmark and the most frequent leading baseline
    import collections as _co
    _lead = _co.Counter(v[0] for d in SIG.values() for v in d.values() if v[1] < 0)
    mac('summaxlead', max(_lead.values()) if _lead else 0)
    _sm = [v for k, d in SIG.items() if k[0] == 'imgnn_small' for v in d.values()]
    mac('sumsmallw', sum(v[1] > 0 for v in _sm)); mac('sumsmallt', len(_sm))
    _hb = [v for k, d in SIG.items() if k[0] == 'him' for v in d.values()]
    mac('sumhimw', sum(v[1] > 0 for v in _hb)); mac('sumhimt', len(_hb))
    _ls = [-v[1] for d in SIG.values() for v in d.values() if v[1] < 0]
    mac('sumleadsubone', sum(x < 1.0 for x in _ls)); mac('sumleadn', len(_ls))
if V2:                                    # version 2: result sentences that name every exception with its leader and size (no counts)
    _COLS = {'imgnn_small': collabels(SMALL), 'imgnn_large': collabels(LARGE_T), 'him': collabels(HDS)}
    def _entries(keys):
        """Settings a baseline leads [(label, leader, margin)] and wins that are not significant after Holm [(label, margin)]."""
        lead, nsig = [], []
        for key in keys:
            for (n_, j), (bn, d_, p_) in SIG.get(key, {}).items():
                lab = _COLS[key[0]][j]
                if d_ <= 0:
                    lead.append((lab, bn, -d_))
                elif p_ is None or p_ >= 0.05:
                    nsig.append((lab, d_))
        return lead, nsig
    def _lstb(labels):
        """'YouTube at 1\\%' and 'LiveJournal at 1\\%' -> 'YouTube and LiveJournal at 1\\%'; otherwise as lst()."""
        if len(labels) > 1 and all(' at ' in l for l in labels):
            gs = [l.split(' at ')[0] for l in labels]; bs = {l.split(' at ')[1] for l in labels}
            if len(bs) == 1 and len(set(gs)) == len(gs):
                return _join(gs) + ' at ' + bs.pop()
        return lst(labels)
    _nm = lambda n: {'Degree': 'degree ranking', 'HIM-MD': 'HIM$_{\\mathrm{MD}}$'}.get(n, n)
    def _by(ms):
        return ('by ' + _join([f'{m:.1f}' for m in ms]) + ' points') if len(ms) <= 3 else f'by at most {max(ms):.1f} points'
    def _groups(lead):
        order, grp = [], {}
        for lab, ld, m in lead:
            if ld not in grp:
                grp[ld] = []; order.append(ld)
            grp[ld].append((lab, m))
        return [(ld, [l for l, _ in grp[ld]], [m for _, m in grp[ld]]) for ld in order]
    def _except(keys):
        """'is significantly above every baseline except on A, where L is ahead by m, and on B, where it is ahead by x points but not significantly'."""
        lead, nsig = _entries(keys)
        parts = [f'on {_lstb(labs)}, where {_nm(ld)} is ahead {_by(ms)}' for ld, labs, ms in _groups(lead)]
        if nsig:
            parts.append(f'on {_lstb([l for l, _ in nsig])}, where it is ahead {_by([m for _, m in nsig])} but not significantly')
        return 'is significantly above every baseline' + (' except ' + ', and '.join(parts) if parts else '')
    for _mo in ('IC', 'LT', 'WIC', 'WLT'):
        mac(f'hb{_mo}vtwo', _except([('him', _mo)]))
    def _behind(keys, only=False):
        """'behind [only] IMM on YouTube at 5\\% and 10\\% and ToupleGDD on Pokec at 1\\%, by 0.2, 0.4 and 0.5 points'."""
        g_ = _groups(_entries(keys)[0])
        ms = [m for _, _, mm in g_ for m in mm]
        return ('behind ' + ('only ' if only else '') + _join([f'{_nm(ld)} on {_lstb(labs)}' for ld, labs, _ in g_]) + ', ' + _by(ms)) if g_ else ''
    _imk = [k for k in SIG if k[0].startswith('imgnn')]
    _imv = [v for k in _imk for v in SIG[k].values()]
    _imsw = sum(v[1] > 0 and v[2] is not None and v[2] < 0.05 for v in _imv)
    assert _imsw > len(_imv) / 2, 'significantly higher in most settings of the IMGNN benchmark no longer holds'
    _hbk = [v for k in SIG if k[0] == 'him' for v in SIG[k].values()]
    assert sum(v[1] > 0 and v[2] is not None and v[2] < 0.05 for v in _hbk) > len(_hbk) / 2, 'introduction: significantly higher in most settings of the HIM benchmark no longer holds'
    mac('imgbestsentence', '\\method has a significantly higher mean spread than the best baseline in most settings of this benchmark. Under IC it is '
        + _behind([('imgnn_small', 'IC'), ('imgnn_large', 'IC')], only=True) + '.')
    mac('ltlosssentence', 'It is ' + _behind([('imgnn_small', 'LT'), ('imgnn_large', 'LT')]) + '.')
    _lsm, _nsm = _entries([('imgnn_small', 'IC')])
    assert not _lsm and _nsm and all(l.endswith(' at 1\\%') for l, _ in _nsm), 'text: matched samplers significantly below at 5% and 10% only'
    # the qualitative claims of the abstract, introduction, summary and conclusion
    _all = [v for d in SIG.values() for v in d.values()]
    _sig = lambda vs: sum(v[1] > 0 and v[2] is not None and v[2] < 0.05 for v in vs)
    _unk = [v for k, d in SIG.items() if k[1] in ('WIC', 'WLT') for v in d.values()]
    _kno = [v for k, d in SIG.items() if k[1] not in ('WIC', 'WLT') for v in d.values()]
    assert _sig(_all) > len(_all) / 2 and _sig(_unk) > len(_unk) / 2 and _sig(_kno) > len(_kno) / 2, 'significantly higher in most settings no longer holds'
    _smv = [v for k, d in SIG.items() if k[0] == 'imgnn_small' for v in d.values()]
    _hbv = [v for k, d in SIG.items() if k[0] == 'him' for v in d.values()]
    assert all(v[1] > 0 for v in _smv) and sum(v[1] > 0 for v in _hbv) > len(_hbv) / 2, 'summary: leads on the small graphs / most HIM settings'
    _ls2 = sorted(-v[1] for v in _all if v[1] < 0)
    assert sum(x < 1.0 for x in _ls2) > len(_ls2) / 2, 'summary: margins mostly below one point'
    # LT on the large graphs: the reason for the large margins
    if _bad:
        mac('ltdegreesentence', 'The deterministic threshold process has a sharp transition, and on the large graphs the seed sets of the threshold variant can stay below it: on '
            + lst([f'{NAMES[g]} at {p}' for g, p, d, o in _bad]) + ' the nodes of highest degree activate ' + lst([f'{d:.1f}\\%' for g, p, d, o in _bad])
            + ' of the nodes, against ' + lst([f'{o:.1f}\\%' for g, p, d, o in _bad]) + ' for the threshold variant.')
    if not prod:
        mac('tlargesentence', f"On LiveJournal and Twitter, "
            f"\\method selects 1\\% of the nodes in {ftime(TT[('ReachNet', 'livejournal', '0.01')])} and {ftime(TT[('ReachNet', 'twitter', '0.01')])}\\,s with peak memories of "
            f"{fgb(TT[('ReachNet', 'livejournal', 'gb')])} and {fgb(TT[('ReachNet', 'twitter', 'gb')])}\\,GB, against {ftime(TT[('SUBSIM', 'livejournal', '0.01')])} and "
            f"{ftime(TT[('SUBSIM', 'twitter', '0.01')])}\\,s" + (f" and at most {fgb(max(x for x in _sgb if x is not None))}\\,GB" if any(x is not None for x in _sgb) else '')
            + ' for SUBSIM. The two graphs have 10.7 and 41.7 million nodes and 225 million and 2.4 billion directed edges in the evaluated instances.')
    if os.path.exists('results/real_summary.json'):
        _nn = [RS[k]['n'] for k in RS]
        mac('realnmin', f'{min(_nn):,}'.replace(',', '{,}')); mac('realnmax', f'{max(_nn):,}'.replace(',', '{,}'))
    _e1 = A.get('imgnn', {}).get('IC|netscience|0.01', {}).get('OPIM-C-mm')
    mac('mmopimns', f"{_e1['mean']:.1f}" if _e1 else '--')
    _T = jl('results/learn_transfer.json') or {}
    _d30 = [_T[k][r]['true'] - _T[k][r]['learned_30'] for k in _T if k.startswith('p2_') and 'train' not in k for r in RATIOS if r in _T[k]]
    mac('transfergapthirtyB', f'{max(_d30):.2f}' if _d30 else '--')
    _cB = [_T[k]['fidelity_200']['corr'] for k in _T if k.startswith('p2_') and 'train' not in k]
    mac('transfercorrBtwo', f'{math.floor(min(_cB) * 100) / 100:.2f}' if _cB else '--')
    _nt = open(PAPER + 'numbers.tex').read() if os.path.exists(PAPER + 'numbers.tex') else ''
    _gm = re.search(r'\\newcommand\{\\gapmeanB\}\{(-?[0-9.]+)\}', _nt)
    assert _gm and float(_gm.group(1)) < 0, 'text: ReachNet ahead of RIS-large on average'
    mac('gapmeanBabs', _gm.group(1).lstrip('-'))
    _lt2 = M.get('ltdegreesentence', '')
    if _lt2.startswith('The deterministic threshold process has'):
        mac('ltdegreesentence', 'The threshold process has' + _lt2[len('The deterministic threshold process has'):])
    # version 2: shorter sentences (a colon that joined two sentences becomes a full stop)
    _lt3 = M.get('ltdegreesentence', '')
    if ' can stay below it: on ' in _lt3:
        mac('ltdegreesentence', _lt3.replace(' can stay below it: on ', ' can stay below it. On ', 1))
    # version 2: evaluator validation table (Appendix C), one row per evaluator, from the two validation files
    _VA = jl('results/validation.json') or []
    _VH = jl('results/validation_him.json') or []
    if _VA and _VH:
        _gn = lambda gs: ', '.join(NAMES.get(g, g) for g in gs)
        def _row(bench, proc, rows, sims):
            gs = [g for g in ('netscience', 'cora_ml', 'CA-GrQc', 'power_grid', 'facebook') if any(r['graph'] == g for r in rows)]
            rel = max(abs(r['ours'] - r['orig']) / r['orig'] for r in rows)
            se = max(abs(r['ours'] - r['orig']) / r['orig_se'] for r in rows)
            return f'{bench} & {proc} & {_gn(gs)} & {sims} & {len(rows)} & {100 * rel:.2f} & {se:.1f}\\\\'
        _A = [r for r in _VA if r['evaluator'] == 'A']
        _W = [r for r in _VA if r['evaluator'] == 'HIM']
        _ft = [r for r in _A if r.get('ft_orig') is not None]
        assert all(r['ft_orig'] == r['ft_ours'] for r in _ft), 'validation: deterministic threshold evaluator no longer identical'
        _hp = lambda proc: [dict(graph=r['graph'], orig=r[proc]['orig'], orig_se=r[proc]['orig_se'], ours=r[proc]['ours']) for r in _VH]
        _gsA = _gn([g for g in ('netscience', 'cora_ml', 'CA-GrQc') if any(r['graph'] == g for r in _ft)])
        def _row2(bench, proc, rows, sims):
            rel = max(abs(r['ours'] - r['orig']) / r['orig'] for r in rows)
            se = max(abs(r['ours'] - r['orig']) / r['orig_se'] for r in rows)
            return f'{bench} & {proc} & {sims} & {len(rows)} & {100 * rel:.2f} & {se:.1f}\\\\'
        L = ['\\begin{table}[h]\\centering\\footnotesize\\setlength{\\tabcolsep}{5pt}',
             '\\caption{Validation of the compiled evaluators against the public Python code on identical seed sets.}\\label{tab:validation}',
             '\\begin{tabular}{llcrrr}\\toprule',
             'Benchmark & Evaluator & Simulations (orig./ours) & Comparisons & Max.\\ rel.\\ diff.\\ (\\%) & Max.\\ diff.\\ (SE)\\\\\\midrule',
             _row2('IMGNN', 'IC', _A, '1{,}000/10{,}000'),
             f'IMGNN & FT, $\\vartheta=0.5$ & deterministic & {len(_ft)} & 0.00 & --\\\\',
             _row2('HIM', 'WIC', _W, '500/10{,}000'),
             _row2('HIM', 'IC', _hp('IC'), '300/20{,}000'),
             _row2('HIM', 'LT', _hp('LT'), '300/20{,}000'),
             _row2('HIM', 'WLT', _hp('WLT'), '300/20{,}000'),
             '\\bottomrule\\end{tabular}', '\\end{table}']
        open(PAPER + 'tab_validation.tex', 'w').write('\n'.join(L) + '\n')
        _allse = [abs(r['ours'] - r['orig']) / r['orig_se'] for r in _A + _W] + [abs(r['ours'] - r['orig']) / r['orig_se'] for pr in ('IC', 'LT', 'WLT') for r in _hp(pr)]
        mac('valsemax', f'{max(_allse):.1f}')
    _ds = M.get('datastructsentence', '')
    if _ds.startswith('They differ in structure as well as in size: '):
        mac('datastructsentence', 'They differ in structure as well as in size. ' + _ds[len('They differ in structure as well as in size: '):][0].upper() + _ds[len('They differ in structure as well as in size: ') + 1:])
json.dump({f'{k[0]}|{k[1]}': {f'{n.replace(OURS_TAG, "") if OURS_TAG else n}|{j}': v for (n, j), v in d.items()} for k, d in SIG.items()},   # keys without the tag: the same file for both versions
          open('results/sig25.json', 'w'), indent=1)
open(PAPER + 'numbers25.tex', 'w').write(''.join(f'\\providecommand{{\\{k}}}{{}}\\renewcommand{{\\{k}}}{{{v}}}\n' for k, v in M.items()))
json.dump(M, open('results/macros25.json', 'w'), indent=1)
print('tables written')

import re
import os
"""Generates every table and every numeric macro of the paper from results/*.json.
Reported numbers are transcribed from Tables 2-3 of IMGNN (Zhang et al., KDD'26) and Table IV of HIM (Qiao et al.)."""
import json, os, sys, numpy as np
R = __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), 'results') + '/'; OUT = __import__('os').environ.get('PAPER_DIR', __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), '..', 'paper')) + '/'; OLD = R + 'extra_tables/'; os.makedirs(OLD, exist_ok=True)
J = lambda f: json.load(open(R + f)) if os.path.exists(R + f) else None
F2 = lambda x: f'{x:.2f}'
RAT = ['0.01', '0.05', '0.10']

# ----------------------------------------------------------------------------- reported numbers
IMGNN_IC = {
 'IMM':       {'netscience': (4.73, 18.62, 32.28), 'cora_ml': (16.44, 33.97, 43.24), 'CA-GrQc': (17.53, 37.42, 49.27), 'youtube': (56.09, 66.38, 77.14), 'pokec': (50.35, 55.93, 61.66)},
 'OPIM':      {'netscience': (4.53, 18.81, 33.12), 'cora_ml': (17.93, 33.12, 43.57), 'CA-GrQc': (17.03, 37.18, 49.56), 'youtube': (55.00, 66.02, 76.23), 'pokec': (50.54, 55.76, 60.70)},
 'SUBSIM':    {'netscience': (5.34, 18.62, 32.15), 'cora_ml': (17.55, 33.47, 42.69), 'CA-GrQc': (17.80, 37.86, 49.05), 'youtube': (55.92, 66.05, 76.45), 'pokec': (50.54, 55.63, 60.74)},
 'ToupleGDD': {'netscience': (5.03, 18.92, 32.85), 'cora_ml': (17.58, 34.17, 44.03), 'CA-GrQc': (18.75, 36.92, 46.88), 'youtube': (54.23, 67.47, 74.14), 'pokec': (48.73, 55.42, 59.99)},
 'DeepIM':    {'netscience': (6.62, 19.89, 33.04), 'cora_ml': (18.60, 33.78, 44.34), 'CA-GrQc': (17.42, 37.38, 48.97), 'youtube': (56.69, 68.63, 78.04), 'pokec': (50.01, 55.32, 61.40)},
 'DeepSN':    {'netscience': (7.89, 21.34, 32.97), 'cora_ml': (19.57, 34.52, 45.72), 'CA-GrQc': (18.97, 37.89, 49.20)},
 'IMGNN':     {'netscience': (8.07, 22.97, 33.48), 'cora_ml': (20.18, 37.24, 48.53), 'CA-GrQc': (18.63, 38.32, 49.78), 'youtube': (57.30, 70.46, 79.80), 'pokec': (50.62, 55.96, 61.95)},
}
IMGNN_LT = {
 'IMM':    {'netscience': (3.57, 7.15, 17.04), 'cora_ml': (11.25, 38.86, 79.57), 'CA-GrQc': (3.89, 20.22, 55.83), 'youtube': (63.89, 80.22, 88.94), 'pokec': (18.09, 48.28, 77.83)},
 'OPIM':   {'netscience': (3.97, 8.18, 16.36), 'cora_ml': (11.45, 35.06, 75.57), 'CA-GrQc': (4.99, 18.60, 55.03), 'youtube': (70.42, 76.87, 87.42), 'pokec': (17.92, 48.17, 77.70)},
 'SUBSIM': {'netscience': (3.66, 9.58, 17.44), 'cora_ml': (11.29, 35.28, 77.09), 'CA-GrQc': (5.60, 23.44, 58.49), 'youtube': (72.59, 78.63, 87.14), 'pokec': (17.55, 49.37, 76.55)},
 'DeepIM': {'netscience': (4.23, 11.26, 23.41), 'cora_ml': (11.24, 38.74, 80.31), 'CA-GrQc': (4.83, 28.41, 60.70), 'youtube': (77.45, 80.54, 90.61), 'pokec': (18.03, 47.54, 76.32)},
 'DeepSN': {'netscience': (3.93, 12.49, 23.80), 'cora_ml': (12.55, 37.94, 81.27), 'CA-GrQc': (3.87, 30.55, 61.51)},
 'IMGNN':  {'netscience': (5.23, 13.22, 24.53), 'cora_ml': (12.27, 39.69, 82.47), 'CA-GrQc': (7.02, 29.71, 63.39), 'youtube': (78.97, 86.41, 91.09), 'pokec': (18.84, 49.43, 78.45)},
}
HIM_WIC = {
 'IMM':       {'cora_ml': (24.34, 31.64, 36.65), 'power_grid': (2.33, 9.25, 16.86), 'facebook': (16.99, 23.47, 28.72), 'github': (27.12, 30.66, 33.22)},
 'SubSIM':    {'cora_ml': (21.89, 31.61, 36.06), 'power_grid': (2.85, 9.65, 17.17), 'facebook': (16.67, 23.40, 28.95), 'github': (26.68, 30.58, 33.21)},
 'ToupleGDD': {'cora_ml': (26.74, 30.02, 36.32), 'power_grid': (2.90, 10.74, 17.74), 'facebook': (19.32, 25.64, 30.26), 'github': (26.62, 29.27, 34.82)},
 'DeepIM':    {'cora_ml': (26.00, 30.90, 36.65), 'power_grid': (2.84, 11.19, 18.32), 'facebook': (19.67, 24.77, 28.63), 'github': (26.75, 27.47, 29.51)},
 'DeepSN':    {'cora_ml': (23.68, 32.19, 37.54), 'power_grid': (2.20, 8.67, 16.51), 'facebook': (19.63, 25.78, 32.42), 'github': (27.37, 30.81, 34.81)},
 'HIM':       {'cora_ml': (27.65, 33.41, 38.87), 'power_grid': (3.46, 11.45, 19.13), 'facebook': (21.33, 26.99, 32.69), 'github': (27.74, 31.60, 36.27)},
}
NAME = {'netscience': 'NetScience', 'cora_ml': 'Cora\\_ML', 'cora_imgnn': 'Cora', 'CA-GrQc': 'CA-GrQc', 'power_grid': 'Power Grid',
        'youtube': 'YouTube', 'pokec': 'Pokec', 'facebook': 'Facebook', 'github': 'GitHub', 'livejournal': 'LiveJournal', 'twitter': 'Twitter'}
macros = {}
allnum = set()


def main(proto, name):
    return J(f'main_{proto}_{name}.json')


def cell(v, best=False, grey=False, second=False):
    """One table cell. Quoted and measured values are set in the same color; the block headings carry the distinction."""
    if v is None: return '--'
    allnum.add(F2(v))
    s = F2(v)
    if best: s = f'\\textbf{{{s}}}'
    elif second: s = f'\\underline{{{s}}}'
    return s


def rank2(cands):
    """best and second-best distinct value (to two decimals) of a list with Nones."""
    u = sorted({round(c, 2) for c in cands if c is not None}, reverse=True)
    return (u[0] if u else None), (u[1] if len(u) > 1 else None)


def marks(v, cands, ranked=True):
    if v is None or not ranked: return dict(best=False, second=False)
    b, s2 = rank2(cands)
    return dict(best=round(v, 2) == b, second=(s2 is not None and round(v, 2) == s2))


def spread_table(fname, proto, model, datasets, rep, measured, caption, label, extra_rows=None, size='\\scriptsize', note=''):
    """rep: dict of reported rows; measured: list of (row label, json key)."""
    ds = [d for d in datasets if main(proto, d) is not None]
    cols = 'l' + ''.join('rrr' for _ in ds)
    L = [f'\\begin{{table}}[t]\\centering{size}\\setlength{{\\tabcolsep}}{{3.2pt}}', f'\\caption{{{caption}}}\\label{{{label}}}', f'\\begin{{tabular}}{{{cols}}}\\toprule']
    L.append(' & ' + ' & '.join(f'\\multicolumn{{3}}{{c}}{{{NAME[d]}}}' for d in ds) + '\\\\')
    L.append(''.join(f'\\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}' for i in range(len(ds))))
    L.append('Method & ' + ' & '.join('1\\% & 5\\% & 10\\%' for _ in ds) + '\\\\\\midrule')
    if rep:
        L.append(f'\\multicolumn{{{1 + 3 * len(ds)}}}{{l}}{{\\emph{{Reported in~\\cite{{zhang2026imgnn}} (not re-measured)}}}}\\\\')
        for m, row in rep.items():
            L.append(f'{m} & ' + ' & '.join(' & '.join(cell(row[d][i], grey=True) if d in row else '--' for i in range(3)) for d in ds) + '\\\\')
        L.append('\\midrule')
        L.append(f'\\multicolumn{{{1 + 3 * len(ds)}}}{{l}}{{\\emph{{Measured in this work}}}}\\\\')
    data = {d: main(proto, d) for d in ds}
    rows = list(measured) + list(extra_rows or [])
    def val(d, i, key):
        r = data[d].get(f'{model}@{RAT[i]}', {}).get(key)
        return None if r is None else r['spread']
    for lab, key in rows:
        cs = []
        for d in ds:
            for i in range(3):
                v = val(d, i, key)
                cand = [val(d, i, k) for _, k in rows if not k.startswith('RIS-hi')]
                c_ = cell(v, **marks(v, cand, not key.startswith('RIS-hi')))
                if v is not None and data[d][f'{model}@{RAT[i]}'][key].get('capped'): c_ += '$^{\\times}$'
                cs.append(c_)
        if all(c == '--' for c in cs): continue
        L.append(f'{lab} & ' + ' & '.join(cs) + '\\\\')
    L.append('\\bottomrule\\end{tabular}')
    if note: L.append(f'\\\\[2pt]\\parbox{{0.97\\linewidth}}{{\\footnotesize {note}}}')
    L.append('\\end{table}')
    open(OLD + fname, 'w').write('\n'.join(L) + '\n')
    return data


UNRANKED = ('RIS-hi', 'ReachNet-FT-env', 'ReachNet-FT-lin')   # reference row and the two internal candidates of the threshold variant


def stacked(fname, proto, sections, datasets, rows, caption, label, rep_cite='zhang2026imgnn', size='\\scriptsize', note=''):
    """sections: list of (model key, heading, reported dict or None). rows: list of (label, json key)."""
    ds = [d for d in datasets if main(proto, d) is not None]
    data = {d: main(proto, d) for d in ds}
    if not ds:
        open(OLD + fname, 'w').write(''); return data
    nc = 1 + 3 * len(ds)
    size, sep = ('\\small', '6pt') if len(ds) <= 2 else ('\\footnotesize', '2.7pt')
    L = [f'\\begin{{table}}[t]\\centering{size}\\setlength{{\\tabcolsep}}{{{sep}}}', f'\\caption{{{caption}}}\\label{{{label}}}', '\\begin{tabular}{@{}l' + 'rrr' * len(ds) + '@{}}\\toprule',
         ' & ' + ' & '.join(f'\\multicolumn{{3}}{{c}}{{{NAME[d]}}}' for d in ds) + '\\\\', ''.join(f'\\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}' for i in range(len(ds))),
         'Method & ' + ' & '.join('1\\% & 5\\% & 10\\%' for _ in ds) + '\\\\']
    for model, head, rep in sections:
        L.append(f'\\midrule\\multicolumn{{{nc}}}{{c}}{{\\textsc{{{head}}}}}\\\\\\midrule')
        if rep:
            L.append(f'\\multicolumn{{{nc}}}{{l}}{{\\emph{{Quoted from~\\cite{{{rep_cite}}}}}}}\\\\')
            for m, row in rep.items():
                if not any(d in row for d in ds): continue
                L.append(f'{m} & ' + ' & '.join(' & '.join(cell(row[d][i], grey=True) if d in row else '--' for i in range(3)) for d in ds) + '\\\\')
            L.append(f'\\addlinespace[3pt]\\multicolumn{{{nc}}}{{l}}{{\\emph{{Measured in this work}}}}\\\\')
        def val(d, i, key):
            r = data[d].get(f'{model}@{RAT[i]}', {}).get(key)
            return None if r is None else r['spread']
        for lab, key in rows:
            cs = []
            for d in ds:
                for i in range(3):
                    v = val(d, i, key); cand = [c for c in (val(d, i, k) for _, k in rows if k not in UNRANKED) if c is not None]
                    c_ = cell(v, **marks(v, cand, key not in UNRANKED))
                    if v is not None and data[d][f'{model}@{RAT[i]}'][key].get('capped'): c_ += '$^{\\times}$'
                    cs.append(c_)
            if all(c == '--' for c in cs): continue
            lab2 = lab if not (model == 'FT' and key == 'RIS') else 'RIS (LT sampling)'
            if key == 'RIS-hi': L.append('\\addlinespace[3pt]'); lab2 = '\\emph{Reference:} RIS-large'
            L.append(f'{lab2} & ' + ' & '.join(cs) + '\\\\')
    L.append('\\bottomrule\\end{tabular}')
    if note: L.append(f'\\\\[2pt]\\parbox{{0.97\\linewidth}}{{\\footnotesize {note}}}')
    L.append('\\end{table}')
    open(OLD + fname, 'w').write('\n'.join(L) + '\n'); return data


if __name__ == '__main__':
    RK = 'Among the measured methods the best value per column is in bold and the second best is underlined; the reference row is not ranked.'
    rowsA = [('Degree', 'Degree'), ('RIS (OPIM-C, matched)', 'RIS'), ('IMGNN (released code)', 'IMGNN-released'), ('\\method-N', 'ReachNet-mf'), ('\\method', 'ReachNet'), ('\\quad\\emph{candidate:} envelope', 'ReachNet-FT-env'), ('\\quad\\emph{candidate:} linear', 'ReachNet-FT-lin'), ('RIS-large', 'RIS-hi')]
    capx = ' $^{\\times}$: the RR sets exceeded the memory budget before the stopping rule was met.'
    dAs = stacked('tab_pa_ic.tex', 'p1', [('IC', '``IC\'\' of the shared evaluator', IMGNN_IC)], ['netscience', 'cora_ml', 'cora_imgnn', 'CA-GrQc'], rowsA,
        'Influence spread (\\% of nodes) under \\PA, ``IC\'\' column, on the small graphs, for seed budgets of 1\\%, 5\\% and 10\\% of the nodes. The upper block is quoted from~\\cite{zhang2026imgnn}; the lower block was measured by us. ' + RK + ' RIS-large uses $2\\times10^6$ RR sets.', 'tab:pa_ic',
        note='Cora is the 2{,}708-node file shipped with the IMGNN code under the name \\texttt{cora\\_ml}; the quoted rows refer to ``Cora\\_ML\'\'.')
    dFs = stacked('tab_pa_ft.tex', 'p1', [('FT', '``LT\'\' of the shared evaluator $=$ fractional threshold, $\\vartheta=0.5$', IMGNN_LT)], ['netscience', 'cora_ml', 'cora_imgnn', 'CA-GrQc'], rowsA,
        'Influence spread (\\%) under \\PA, ``LT\'\' column (deterministic fractional-threshold process), on the small graphs. The upper block is quoted from~\\cite{zhang2026imgnn}; the lower block was measured by us. ' + RK.replace('; the reference row is not ranked', '') + ' The two candidates of the threshold variant are listed below the returned set (row \\method) and are not ranked.', 'tab:pa_ft')
    dAl = stacked('tab_pa_large.tex', 'p1', [('IC', '``IC\'\' of the shared evaluator', IMGNN_IC), ('FT', '``LT\'\' of the shared evaluator (fractional threshold)', IMGNN_LT)], ['youtube', 'pokec', 'livejournal', 'twitter'], rowsA,
        'Influence spread (\\%) under \\PA on the large graphs. Layout and marks as in Table~\\ref{tab:pa_ic}; the two candidates of the threshold variant are listed below the returned set and are not ranked.' + capx, 'tab:pa_large')
    dA = {**dAs, **dAl}; dF = dA
    rowsB = [('Degree', 'Degree'), ('RIS (OPIM-C)', 'RIS'), ('\\method-N', 'ReachNet-mf'), ('\\method', 'ReachNet'), ('RIS-large', 'RIS-hi')]
    capB = 'RIS is OPIM-C with $\\epsilon=0.1$; RIS-large is greedy selection on $2\\times10^6$ RR sets ($4\\times10^6$ on YouTube). ' + RK
    dBs = stacked('tab_pb.tex', 'p2', [('IC', 'Independent cascade', None), ('LT', 'Linear threshold', None)], ['netscience', 'cora_ml', 'CA-GrQc', 'power_grid'], rowsB,
        'Influence spread (\\%) under \\PB (weighted cascade, 1{,}000 simulations run to completion) on the small graphs. All values were measured by us. ' + capB, 'tab:pb')
    dBl = stacked('tab_pb_large.tex', 'p2', [('IC', 'Independent cascade', None), ('LT', 'Linear threshold', None)], ['youtube', 'pokec', 'livejournal', 'twitter'], rowsB,
        'Influence spread (\\%) under \\PB (weighted cascade) on the large graphs. All values were measured by us. ' + capB + capx, 'tab:pb_large', size='\\small')
    dB = {**dBs, **dBl}
    # ---- statistics for the text
    stats = {}
    wins = tot = winsbest = 0; lost = []
    for model, rep, dd in (('IC', IMGNN_IC, dA), ('FT', IMGNN_LT, dF)):
        for d in dd:
            if d not in rep['IMGNN']: continue
            for i in range(3):
                ours = dd[d].get(f'{model}@{RAT[i]}', {}).get('ReachNet')
                if ours is None: continue
                tot += 1; r = rep['IMGNN'][d][i]; b = max(row[d][i] for row in rep.values() if d in row)
                wins += ours['spread'] > r; winsbest += ours['spread'] > b
                if ours['spread'] <= r: lost.append(f"{NAME[d]} {model} {int(float(RAT[i]) * 100)}\\% ({F2(ours['spread'])} vs. {F2(r)})")
    macros['winsreported'] = str(wins); macros['totalreported'] = str(tot); macros['winsbestreported'] = str(winsbest)
    macros['lostlist'] = '; '.join(lost) if lost else 'none'
    # gap to the ceiling
    gaps = {'p1': [], 'p2': []}; gaps_ris = {'p1': [], 'p2': []}
    for proto, dd, models in (('p1', dAs, ['IC']), ('p2', dB, ['IC', 'LT'])):
        for d in dd:
            for model in models:
                for r_ in RAT:
                    e = dd[d].get(f'{model}@{r_}', {})
                    if 'RIS-hi' in e and 'ReachNet' in e: gaps[proto].append(e['RIS-hi']['spread'] - e['ReachNet']['spread'])
                    if 'RIS' in e and 'ReachNet' in e: gaps_ris[proto].append(e['ReachNet']['spread'] - e['RIS']['spread'])
    PN = {'p1': 'A', 'p2': 'B'}
    for p_ in gaps:
        if gaps[p_]:
            macros[f'ahead{PN[p_]}'] = str(int(np.sum(np.array(gaps[p_]) < 0))); macros[f'lead{PN[p_]}'] = F2(-np.min(gaps[p_]))
            macros[f'gapmean{PN[p_]}'] = F2(np.mean(gaps[p_])); macros[f'gapmax{PN[p_]}'] = F2(np.max(gaps[p_])); macros[f'gapmin{PN[p_]}'] = F2(np.min(gaps[p_])); macros[f'gapn{PN[p_]}'] = str(len(gaps[p_]))
        if gaps_ris[p_]:
            macros[f'overrismean{PN[p_]}'] = F2(np.mean(gaps_ris[p_])); macros[f'overrismin{PN[p_]}'] = F2(np.min(gaps_ris[p_])); macros[f'overrismax{PN[p_]}'] = F2(np.max(gaps_ris[p_]))
    cm = main('p1', 'cora_ml')
    if cm and all('RIS-hi' in cm[f'IC@{r_}'] for r_ in RAT):
        ex = [IMGNN_IC['IMGNN']['cora_ml'][i] - cm[f'IC@{r_}']['RIS-hi']['spread'] for i, r_ in enumerate(RAT)]
        macros['coraexcessmin'] = F2(min(ex)); macros['coraexcessmax'] = F2(max(ex))
    ya_, pa_ = main('p1', 'youtube'), main('p1', 'pokec')
    if ya_: macros['ytAtenmargin'] = F2(ya_['IC@0.10']['ReachNet']['spread'] - IMGNN_IC['IMGNN']['youtube'][2])
    if pa_:
        g_ = [pa_[f'IC@{r_}']['ReachNet']['spread'] - IMGNN_IC['IMGNN']['pokec'][i] for i, r_ in enumerate(RAT)]
        macros['pkAonegap'] = F2(-g_[0]); macros['pkAfivegap'] = F2(-g_[1]); macros['pkAtengap'] = F2(g_[2])
        allq = [row['pokec'][0] for row in IMGNN_IC.values() if 'pokec' in row] + [pa_['IC@0.01'][k]['spread'] for k in ('Degree', 'ReachNet', 'ReachNet-mf')]
        macros['pkAonerange'] = f'{max(allq) - min(allq):.1f}'
    cg = []
    for dd, models in ((dA, ['IC']), (dB, ['IC', 'LT'])):
        for d in dd:
            for model in models:
                for r_ in RAT:
                    e = dd[d].get(f'{model}@{r_}', {})
                    if 'ReachNet' in e and 'ReachNet-mf' in e: cg.append(e['ReachNet']['spread'] - e['ReachNet-mf']['spread'])
    macros['closuregapmean'] = F2(np.mean(cg)); macros['closuregapmin'] = F2(np.min(cg)); macros['closuregapmax'] = F2(np.max(cg)); macros['closurewins'] = str(int(np.sum(np.array(cg) > 0))); macros['closuretotal'] = str(len(cg))
    for i, r_ in enumerate(RAT):
        g_ = [dB[d][f'{model}@{r_}']['ReachNet']['spread'] - dB[d][f'{model}@{r_}']['RIS']['spread'] for d in dB for model in ('IC', 'LT') if 'RIS' in dB[d].get(f'{model}@{r_}', {})]
        macros['overrisB' + 'abc'[i]] = F2(np.mean(g_))
    ses = []
    for f in os.listdir(R):
        if f.startswith('main_'):
            for k, v in J(f).items():
                for m, e in v.items(): ses.append(e.get('se', 0))
    macros['maxse'] = f'{max(ses):.2f}'
    big = max((J(f'main_{p}_{d}.json') is not None, n) for d, n in (('youtube', 1134890), ('pokec', 1632803)) for p in ('p1', 'p2'))
    macros['pokecnodes'] = '1.6 million' if main('p2', 'pokec') or main('p1', 'pokec') else '1.1 million'
    macros['paramcount'] = '369'; macros['defaultrounds'] = '20'; macros['defaultdepth'] = '3'
    th = J('theory_checks.json')
    if th: macros['graderr'] = f"{th['graderr']:.0e}".replace('e-0', '\\times10^{-').replace('e-', '\\times10^{-') + '}'; macros['graderr'] = '$' + macros['graderr'] + '$'; macros['drviol'] = str(th['drviol']); macros['drchecks'] = f"{th['drchecks']:,}".replace(',', '{,}')

    # ---- datasets
    rowsD = [('netscience', 1589, 2742, 'undirected', '\\cite{ling2023}', 'A, B'), ('cora_ml', 2810, 7981, 'undirected', '\\cite{ling2023,qiao2025him}', 'A, B, WIC'), ('cora_imgnn', 2708, 5278, 'undirected', '\\cite{zhang2026imgnn}', 'A'),
             ('power_grid', 4941, 6594, 'undirected', '\\cite{ling2023,qiao2025him}', 'B, WIC'), ('CA-GrQc', 5242, 14484, 'undirected', '\\cite{zhang2026imgnn}', 'A, B'), ('facebook', 5908, 41729, 'undirected', '\\cite{qiao2025him}', 'WIC'),
             ('github', 37700, 289003, 'undirected', '\\cite{qiao2025him}', 'WIC'), ('youtube', 1134890, 2987624, 'undirected', '\\cite{zhang2026imgnn}', 'A, B'), ('pokec', 1632803, 30622564, 'directed', '\\cite{leskovec2016snap}', 'A, B')]
    L = ['\\begin{table}[t]\\centering\\small', '\\caption{Datasets. Edges are counted once for undirected graphs.}\\label{tab:data}', '\\begin{tabular}{lrrlll}\\toprule', 'Graph & Nodes & Edges & Type & Source file & Used in\\\\\\midrule']
    for d, n_, m_, ty, src, use in rowsD: L.append(f'{NAME[d]} & {n_:,} & {m_:,} & {ty} & {src} & {use}\\\\'.replace(',', '{,}').replace('A{,} B', 'A, B').replace('B{,} WIC', 'B, WIC').replace('{,}qiao', ',qiao'))
    L += ['\\bottomrule\\end{tabular}', '\\end{table}']; open(OLD + 'tab_data.tex', 'w').write('\n'.join(L) + '\n')

    # ---- HIM WIC
    H = J('him_wic.json')
    if H:
        hs = [d for d in ('cora_ml', 'power_grid', 'facebook', 'github') if d in H and all(r in H[d] for r in RAT)]
        L = ['\\begin{table}[t]\\centering\\footnotesize\\setlength{\\tabcolsep}{2.7pt}', '\\caption{Influence spread (\\%) with hidden edge probabilities (WIC setting and evaluator of~\\cite{qiao2025him}; mean over 1{,}000 simulations). \\methodL sees the topology and 30 cascades only. The upper block is quoted; among the measured methods without access to the parameters the best value is in bold and the second best underlined. Methods marked $^\\dagger$ are given the true probabilities and serve as a reference.}\\label{tab:him}',
             '\\begin{tabular}{l' + 'rrr' * len(hs) + '}\\toprule', ' & ' + ' & '.join(f'\\multicolumn{{3}}{{c}}{{{NAME[d]}}}' for d in hs) + '\\\\', ''.join(f'\\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}' for i in range(len(hs))),
             'Method & ' + ' & '.join('1\\% & 5\\% & 10\\%' for _ in hs) + '\\\\\\midrule', f'\\multicolumn{{{1 + 3 * len(hs)}}}{{l}}{{\\emph{{Quoted from~\\cite{{qiao2025him}} (best epoch, 100 simulations)}}}}\\\\']
        for m, row in HIM_WIC.items(): L.append(f'{m} & ' + ' & '.join(' & '.join(cell(row[d][i], grey=True) for i in range(3)) for d in hs) + '\\\\')
        L += [f'\\addlinespace[3pt]\\multicolumn{{{1 + 3 * len(hs)}}}{{l}}{{\\emph{{Measured in this work, parameters hidden}}}}\\\\']
        mrows = [('Random', 'Random'), ('Degree', 'Degree'), ('HIM (released code)', 'HIM-released'), ('\\methodL (30 cascades)', 'ReachNet-L (30 cascades)'), ('RIS$^\\dagger$', 'RIS (true p)'), ('\\method{}$^\\dagger$', 'ReachNet (true p)')]
        hw = ht = 0; hl = []
        for lab, key in mrows:
            if not any(key in H[d][r] for d in hs for r in RAT): continue
            if key == 'RIS (true p)': L.append(f'\\addlinespace[3pt]\\multicolumn{{{1 + 3 * len(hs)}}}{{l}}{{\\emph{{Reference: measured in this work, true parameters given}}}}\\\\')
            cs = []
            for d in hs:
                for i, r_ in enumerate(RAT):
                    v = H[d][r_].get(key, {}).get('spread'); cand = [H[d][r_].get(k, {}).get('spread') for _, k in mrows[:4]]
                    cs.append(cell(v, **marks(v, cand, key in [k for _, k in mrows[:4]])))
            L.append(f'{lab} & ' + ' & '.join(cs) + '\\\\')
        for d in hs:
            for i, r_ in enumerate(RAT):
                o = H[d][r_]['ReachNet-L (30 cascades)']['spread']; ht += 1; hw += o > HIM_WIC['HIM'][d][i]
                if o <= HIM_WIC['HIM'][d][i]: hl.append(f"{NAME[d]} {int(float(r_) * 100)}\\% ({F2(o)} vs. {F2(HIM_WIC['HIM'][d][i])})")
        og = max(abs(H[d][r_]['ReachNet-L (30 cascades)']['spread'] - H[d][r_]['ReachNet (true p)']['spread']) for d in hs for r_ in RAT)
        macros['himoraclegap'] = F2(og)
        nb_ = 0
        for d in hs:
            for r_ in RAT:
                c_ = {k: H[d][r_][k]['spread'] for k in ('Random', 'Degree', 'ReachNet-L (30 cascades)') if k in H[d][r_]}
                if 'HIM-released' in H[d][r_]: c_['HIM-released'] = H[d][r_]['HIM-released']['spread']
                nb_ += max(c_, key=c_.get) == 'ReachNet-L (30 cascades)'
        macros['himbestcount'] = str(nb_)
        macros['himwins'] = str(hw); macros['himtotal'] = str(ht); macros['himlost'] = '; '.join(hl) if hl else 'none'
        L += ['\\bottomrule\\end{tabular}', '\\end{table}']; open(OLD + 'tab_him.tex', 'w').write('\n'.join(L) + '\n')
        if all('HIM-released' in H['cora_ml'][r_] for r_ in RAT):
            hr = [H['cora_ml'][r_]['HIM-released'] for r_ in RAT]
            macros['himrerun'] = ('Running the released HIM code on Cora\\_ML with its default settings, we obtained best-epoch values of ' + ', '.join(F2(x['best_epoch_value']) for x in hr[:2]) + ' and ' + F2(hr[2]['best_epoch_value'])
                + ' (reported: ' + ', '.join(F2(v) for v in HIM_WIC['HIM']['cora_ml'][:2]) + ' and ' + F2(HIM_WIC['HIM']['cora_ml'][2]) + '); re-evaluating the selected seeds with 1{,}000 fresh simulations gives ' + ', '.join(F2(x['spread']) for x in hr[:2]) + ' and ' + F2(hr[2]['spread'])
                + ' (row ``HIM (released code)\'\'), which shows the size of the selection effect. Against these re-evaluated values \\methodL is ' + F2(abs(H['cora_ml']['0.01']['ReachNet-L (30 cascades)']['spread'] - hr[0]['spread'])) + (' points lower' if H['cora_ml']['0.01']['ReachNet-L (30 cascades)']['spread'] < hr[0]['spread'] else ' points higher') + ' at 1\\% and '
                + F2(H['cora_ml']['0.05']['ReachNet-L (30 cascades)']['spread'] - hr[1]['spread']) + ' and ' + F2(H['cora_ml']['0.10']['ReachNet-L (30 cascades)']['spread'] - hr[2]['spread']) + ' points higher at 5\\% and 10\\%.')
            for x in hr: allnum.add(F2(x['best_epoch_value']))
        else: macros['himrerun'] = ''
        macros['himgatecora'] = f"{H['cora_ml']['learn']['gate_mean']:.3f}"; macros['himtruecora'] = f"{H['cora_ml']['learn']['true_mean']:.3f}"
    else: open(OLD + 'tab_him.tex', 'w').write('')

    # ---- transfer
    T = J('learn_transfer.json')
    if T:
        L = ['\\begin{table}[t]\\centering\\small\\setlength{\\tabcolsep}{4pt}', '\\caption{Generalization across graphs. The gate network is trained on cascades on Cora\\_ML and applied unchanged to the target graph. Influence spread (\\%) of \\method with the true parameters (true) and of \\methodL with gates learned from 30 or 200 cascades (L-30, L-200); $r$ is the correlation between learned gates and true probabilities on the target graph.}\\label{tab:transfer}',
             '\\begin{tabular}{llr' + 'rrr' * 3 + '}\\toprule', ' & & & \\multicolumn{3}{c}{1\\%} & \\multicolumn{3}{c}{5\\%} & \\multicolumn{3}{c}{10\\%}\\\\\\cmidrule(lr){4-6}\\cmidrule(lr){7-9}\\cmidrule(lr){10-12}',
             'Process & Target graph & $r$ & true & L-30 & L-200 & true & L-30 & L-200 & true & L-30 & L-200\\\\\\midrule']
        dmax = {'p1': [], 'p2': []}
        for proto, lab in (('p2', 'weighted cascade'), ('p1', 'IMGNN (IC)')):
            tg = [k[len(proto) + 1:] for k in T if k.startswith(proto + '_') and not k.startswith(proto + '_train')]
            for j, d in enumerate(tg):
                e = T[f'{proto}_{d}']; cs = []
                for r_ in RAT:
                    cs += [cell(e[r_]['true']), cell(e[r_]['learned_30']), cell(e[r_]['learned_200'])]; dmax[proto].append(e[r_]['true'] - e[r_]['learned_200'])
                allnum.add(f"{e['fidelity_200']['corr']:.3f}")
                L.append((f'\\multirow{{{len(tg)}}}{{*}}{{\\parbox{{2.2cm}}{{{lab}}}}}' if j == 0 else '') + f" & {NAME[d]} & {e['fidelity_200']['corr']:.3f} & " + ' & '.join(cs) + '\\\\')
            if proto == 'p2': L.append('\\midrule')
            if dmax[proto]: macros['transfergap' + {'p1': 'A', 'p2': 'B'}[proto]] = F2(max(dmax[proto])); macros['transfergapmean' + {'p1': 'A', 'p2': 'B'}[proto]] = F2(np.mean(dmax[proto]))
        L += ['\\bottomrule\\end{tabular}', '\\end{table}']; open(OUT + 'tab_transfer.tex', 'w').write('\n'.join(L) + '\n')
        cB = [T[k]['fidelity_200']['corr'] for k in T if k.startswith('p2_') and 'train' not in k]; cA = [T[k]['fidelity_200']['corr'] for k in T if k.startswith('p1_') and 'train' not in k]
        if 'p1_youtube' in T:
            dy = [T['p1_youtube'][r_]['learned_200'] - T['p1_youtube'][r_]['true'] for r_ in RAT]; macros['transferytAmin'] = F2(min(dy)); macros['transferytAmax'] = F2(max(dy))
            sm = [T[k][r_]['true'] - T[k][r_]['learned_200'] for k in T if k.startswith('p1_') and 'train' not in k and 'youtube' not in k for r_ in RAT]
            macros['transfersmallAmax'] = F2(max(sm)); macros['transfersmallAmean'] = F2(np.mean(sm))
        if cB: macros['transfercorrB'] = f'{np.floor(min(cB) * 1000) / 1000:.3f}'
        if cA: macros['transfercorrAmin'] = f'{min(cA):.2f}'; macros['transfercorrAmax'] = f'{max(cA):.2f}'
        macros['traintime'] = f"{T['p2_train_200']['train_time']:.0f}"; macros['cascadetime'] = f"{T['p2_train_200']['cascade_time']:.1f}"
    else: open(OUT + 'tab_transfer.tex', 'w').write('')

    # ---- time (scale.json = dedicated timing runs; fall back to the times logged by the main run, which ran alone)
    S = J('scale.json') or {}
    T_ = {}
    for k in ('p2_youtube', 'p1_youtube', 'p2_pokec', 'p1_pokec', 'p2_livejournal', 'p1_livejournal', 'p2_twitter', 'p1_twitter'):
        proto, d = k.split('_'); e = {}
        if k in S and all(r_ in S[k] for r_ in RAT):
            for r_ in RAT:
                e[r_] = {m_: (v_['time'], v_.get('capped', False)) for m_, v_ in S[k][r_].items()}
            e['m'] = S[k]['m']; e['reps'] = S[k].get('reps', 1)
        elif main(proto, d):
            mj = main(proto, d)
            for r_ in RAT:
                e[r_] = {('RIS (OPIM-C)' if m_ == 'RIS' else m_): (v_['time'], v_.get('capped', False)) for m_, v_ in mj[f'IC@{r_}'].items() if m_ in ('ReachNet', 'ReachNet-mf', 'RIS')}
            e['m'] = S.get(k, {}).get('m') or {'p1_pokec': 44603928, 'p2_pokec': 30622564}.get(k); e['reps'] = 1
        if e and e.get('m'): T_[k] = e
    if T_:
        # one row per (graph, protocol); the three budgets are columns
        L = ['\\begin{table}[t]\\centering\\small\\setlength{\\tabcolsep}{4.5pt}', '\\caption{Seed-selection time in seconds on a two-core CPU for budgets of 1\\%, 5\\% and 10\\%, compilation excluded (YouTube: median of three runs; Pokec: one run). $m$ is the number of edges of the diffusion instance. --: not timed (see text).}\\label{tab:time}',
             '\\begin{tabular}{@{}llr' + 'rrr' * 3 + '@{}}\\toprule', ' & & & \\multicolumn{3}{c}{\\method} & \\multicolumn{3}{c}{\\method-N} & \\multicolumn{3}{c}{RIS (OPIM-C, $\\epsilon=0.1$)}\\\\\\cmidrule(lr){4-6}\\cmidrule(lr){7-9}\\cmidrule(lr){10-12}',
             'Graph & Protocol & $m$ & ' + ' & '.join('1\\% & 5\\% & 10\\%' for _ in range(3)) + '\\\\\\midrule']
        def fm(x):
            if x is None: return '--'
            allnum.add(F2(x[0])); return F2(x[0]) + ('$^{\\times}$' if x[1] else '')
        for k in list(T_):
            proto, d = k.split('_'); e = T_[k]
            L.append(f"{NAME[d]} & {'B' if proto == 'p2' else 'A'} & {e['m'] / 1e6:.1f}M & " + ' & '.join(fm(e[r_].get(m_)) for m_ in ('ReachNet', 'ReachNet-mf', 'RIS (OPIM-C)') for r_ in RAT) + '\\\\')
        L += ['\\bottomrule\\end{tabular}', '\\end{table}']; open(OLD + 'tab_time.tex', 'w').write('\n'.join(L) + '\n')
        for k, e in T_.items():
            nm = {'p2_youtube': 'ytB', 'p1_youtube': 'ytA', 'p2_pokec': 'pkB', 'p1_pokec': 'pkA'}.get(k)
            if not nm: continue
            for m_, tag in (('ReachNet', 'nb'), ('ReachNet-mf', 'mf'), ('RIS (OPIM-C)', 'ris')):
                v_ = [e[r_][m_][0] for r_ in RAT if m_ in e[r_]]
                if v_: macros[f'time{nm}{tag}min'] = f'{min(v_):.0f}'; macros[f'time{nm}{tag}max'] = f'{max(v_):.0f}'; macros[f'rng{nm}{tag}'] = (f'{min(v_):.0f}' if f'{min(v_):.0f}' == f'{max(v_):.0f}' else f'{min(v_):.0f}--{max(v_):.0f}')
        yt_ = [e[r_]['ReachNet'][0] for k, e in T_.items() if 'youtube' in k for r_ in RAT]
        pk_ = [e[r_]['ReachNet'][0] for k, e in T_.items() if 'pokec' in k for r_ in RAT]
        if yt_ and pk_:
            macros['timeclaim'] = f"{min(yt_):.0f}--{max(yt_):.0f}\\,s on a graph with 1.1 million nodes and in {min(pk_) / 60:.0f}--{max(pk_) / 60:.0f} minutes on one with 1.6 million nodes and 31 million edges"
    else: open(OLD + 'tab_time.tex', 'w').write('')
    pb = main('p2', 'pokec')
    if pb:
        g_ = [pb[f'{m_}@{r_}']['ReachNet']['spread'] - pb[f'{m_}@{r_}']['RIS']['spread'] for m_ in ('IC', 'LT') for r_ in RAT]
        macros['pkBgainmin'] = f'{min(g_):.1f}'; macros['pkBgainmax'] = f'{max(g_):.1f}'
    yb = main('p2', 'youtube')
    if yb and all('RIS-hi' in yb[f'IC@{r_}'] for r_ in RAT):
        v_ = [yb[f'IC@{r_}']['RIS-hi']['time'] for r_ in RAT]; macros['timeytrislargemin'] = f'{min(v_):.0f}'; macros['timeytrislargemax'] = f'{max(v_):.0f}'
    ya = main('p1', 'youtube')
    if ya and 'theta' in ya['IC@0.01'].get('RIS', {}): macros['ytArrsets'] = str(ya['IC@0.01']['RIS']['theta'])
    # ---- ablation
    Ab = J('ablation.json')
    if Ab:
        ks = [k for k in Ab]
        L = ['\\begin{table}[t]\\centering\\scriptsize\\setlength{\\tabcolsep}{3.5pt}', '\\caption{Ablation of \\method (IC). Spread (\\%) at budgets of 5\\% and 10\\%. The default is the edge-level closure with $D=3$, $R=20$, two-hop push and a uniform batch schedule.}\\label{tab:ablation}',
             '\\begin{tabular}{l' + 'rr' * len(ks) + '}\\toprule', ' & ' + ' & '.join(f"\\multicolumn{{2}}{{c}}{{{NAME[k.split('_', 1)[1]]} ({'A' if k.startswith('p1') else 'B'})}}" for k in ks) + '\\\\',
             ''.join(f'\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}' for i in range(len(ks))), 'Variant & ' + ' & '.join('5\\% & 10\\%' for _ in ks) + '\\\\\\midrule']
        for vn in Ab[ks[0]]:
            lab = vn.replace('=', '$=$').replace('rounds', '$R$').replace('depth', '$D$').replace('%', '\\%')
            L.append(f'{lab} & ' + ' & '.join(f"{cell(Ab[k][vn]['0.05']['spread'])} & {cell(Ab[k][vn]['0.10']['spread'])}" for k in ks) + '\\\\' + ('\\midrule' if vn == 'default' else ''))
        L += ['\\bottomrule\\end{tabular}', '\\end{table}']; open(OLD + 'tab_ablation.tex', 'w').write('\n'.join(L) + '\n')
        seqgap = [Ab[k]['rounds=K (sequential)'][r_]['spread'] - Ab[k]['default'][r_]['spread'] for k in ks for r_ in RAT]
        macros['seqgapmax'] = F2(max(abs(x) for x in seqgap)); macros['seqgapmean'] = F2(np.mean(seqgap))
        topk = [Ab[k]['default'][r_]['spread'] - Ab[k]['rounds=1, no push (top-K)'][r_]['spread'] for k in ks for r_ in RAT]
        macros['topkloss'] = F2(np.mean(topk)); macros['topklossmax'] = F2(max(topk))
        def loss(v): return [Ab[k]['default'][r_]['spread'] - Ab[k][v][r_]['spread'] for k in ks for r_ in RAT]
        for nm, v in (('nopush', 'no push'), ('oneround', 'rounds=1'), ('fiveround', 'rounds=5'), ('depthone', 'depth=1'), ('depthtwo', 'depth=2'), ('depthfive', 'depth=5'), ('pushone', 'push 1 hop'), ('geom', 'geometric schedule')):
            l_ = loss(v); macros.setdefault('depthrange', '0'); macros[nm + 'loss'] = F2(np.mean(l_)); macros[nm + 'lossmax'] = F2(max(l_)); macros[nm + 'lossmin'] = F2(min(l_))
        macros['depthrange'] = F2(max(abs(x) for v in ('depth=2', 'depth=4', 'depth=5') for x in loss(v)))
    else: open(OLD + 'tab_ablation.tex', 'w').write('')

    # ---- validation
    V = J('validation.json')
    if V:
        L = ['\\begin{table}[h]\\centering\\small', '\\caption{Original evaluator code versus our compiled re-implementation on identical seed sets (mean number of active nodes $\\pm$ standard error; the original with 1{,}000 simulations for \\PA and 500 for WIC, ours with 10{,}000). The threshold model is deterministic.}\\label{tab:validation}',
             '\\begin{tabular}{lllrrrr}\\toprule', 'Evaluator & Graph & Seed set & original & ours & FT original & FT ours\\\\\\midrule']
        for r in V:
            ft = f"{r['ft_orig']:.0f} & {r['ft_ours']:.0f}" if 'ft_orig' in r else '-- & --'
            L.append(f"{'\\PA' if r['evaluator'] == 'A' else 'WIC~\\cite{qiao2025him}'} & {NAME[r['graph']]} & {r['seeds'].replace('%', chr(92) + '%')} & {r['orig']:.1f}$\\pm${r['orig_se']:.1f} & {r['ours']:.1f}$\\pm${r['ours_se']:.1f} & {ft}\\\\")
        L += ['\\bottomrule\\end{tabular}', '\\end{table}']; open(OLD + 'tab_validation.tex', 'w').write('\n'.join(L) + '\n')
    else: open(OLD + 'tab_validation.tex', 'w').write('')

    # ---- edge-scaling fit (the figures themselves are drawn by make_figs.py)
    if any(k.endswith('_edge_scaling') for k in S):
        k = [k for k in S if k.endswith('_edge_scaling')][0]; pts = sorted((v['m'] / 1e6, v['time']) for v in S[k].values())
        xs = np.array([p_[0] for p_ in pts]); ys = np.array([p_[1] for p_ in pts]); a, b = np.polyfit(xs, ys, 1)
        r2 = 1 - ((ys - (a * xs + b)) ** 2).sum() / ((ys - ys.mean()) ** 2).sum()
        macros['scaler'] = f'{r2:.3f}'; macros['scaleslope'] = f'{a:.2f}'; macros['scalegraph'] = NAME[k.split('_')[1]]
    # ---- how often a ReachNet variant leads the measured block (RIS-large excluded)
    for proto, tag, dsl in (('p1', 'A', ['netscience', 'cora_ml', 'cora_imgnn', 'CA-GrQc', 'youtube', 'pokec']), ('p2', 'B', ['netscience', 'cora_ml', 'CA-GrQc', 'power_grid', 'youtube', 'pokec'])):
        led = tot_ = 0
        for d in dsl:
            mj = main(proto, d)
            if not mj: continue
            for k_, v_ in mj.items():
                c_ = {m_: e_['spread'] for m_, e_ in v_.items() if m_ != 'RIS-hi'}
                tot_ += 1; led += max(c_, key=c_.get).startswith('ReachNet')
        macros['led' + tag] = f'each of the {tot_}' if led == tot_ else f'{led} of the {tot_}'
    # ---- variability over independent trainings
    LS = J('learn_seeds.json')
    if LS:
        L = ['\\begin{table}[t]\\centering\\small\\setlength{\\tabcolsep}{4pt}', '\\caption{Variability of \\methodL over five independent trainings on Cora\\_ML (different cascade samples and initializations, 200 cascades each), applied zero-shot. Spread (\\%) as mean $\\pm$ standard deviation over the five trainings, next to \\method with the true parameters; $r$ is the range of the gate--probability correlation.}\\label{tab:seeds}',
             '\\begin{tabular}{llcrrrrrr}\\toprule', ' & & & \\multicolumn{2}{c}{1\\%} & \\multicolumn{2}{c}{5\\%} & \\multicolumn{2}{c}{10\\%}\\\\\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}',
             'Process & Target graph & $r$ & true & learned & true & learned & true & learned\\\\\\midrule']
        sds = {'p1': [], 'p2': []}
        for proto, lab in (('p2', 'weighted cascade'), ('p1', 'IMGNN (IC)')):
            tg = [k[3:] for k in LS if k.startswith(proto + '_')]
            for j_, d in enumerate(tg):
                e = LS[f'{proto}_{d}']; cs = []
                for r_ in RAT:
                    allnum.add(F2(e[r_]['true'])); allnum.add(F2(e[r_]['mean'])); allnum.add(F2(e[r_]['std'])); sds[proto].append(e[r_]['std'])
                    cs += [F2(e[r_]['true']), f"{F2(e[r_]['mean'])}$\\pm${F2(e[r_]['std'])}"]
                L.append((f'\\multirow{{{len(tg)}}}{{*}}{{\\parbox{{2.2cm}}{{{lab}}}}}' if j_ == 0 else '') + f" & {NAME[d]} & {min(e['corr']):.3f}--{max(e['corr']):.3f} & " + ' & '.join(cs) + '\\\\')
            if proto == 'p2' and any(k.startswith('p1_') for k in LS): L.append('\\midrule')
            if sds[proto]: macros['seedstdmax' + {'p1': 'A', 'p2': 'B'}[proto]] = F2(max(sds[proto]))
        L += ['\\bottomrule\\end{tabular}', '\\end{table}']; open(OLD + 'tab_seeds.tex', 'w').write('\n'.join(L) + '\n')
    else: open(OLD + 'tab_seeds.tex', 'w').write('')
    # ---- statements about the released-code re-runs (all numbers taken from the result files)
    meta = J('imgnn_meta.json'); rel = {}
    for d in ('netscience', 'cora_ml', 'cora_imgnn', 'CA-GrQc', 'youtube'):
        mj = main('p1', d)
        if mj and all('IMGNN-released' in mj[f'IC@{r_}'] for r_ in RAT): rel[d] = [(mj[f'IC@{r_}']['IMGNN-released']['spread'], mj[f'IC@{r_}']['ReachNet']['spread']) for r_ in RAT]
    if meta and rel:
        tri = lambda v: '/'.join(F2(x) for x in v)
        diffs = [o - i_ for d in rel for i_, o in rel[d]]
        macros['imgnnrelwins'] = str(sum(x > 0 for x in diffs)); macros['imgnnreltotal'] = str(len(diffs)); macros['imgnnrelmean'] = F2(np.mean(diffs)); macros['imgnnrelmin'] = F2(min(diffs)); macros['imgnnrelmax'] = F2(max(diffs))
        macros['imgnnrerun'] = (f"We ran the public IMGNN code with its default hyper-parameters, trained on the Cora file it ships (IC model), and applied the trained model to the other graphs without retraining, as the method prescribes. Because one epoch takes {meta['epoch_time_2threads']:.0f}\\,s and more than 4\\,GB of memory on our machine, we trained for {meta['epochs']} epochs instead of the default of up to 500; "
            f"the training loss fell from {meta['loss_first']:.3f} to ${meta['loss_last'] * 1e5:.1f}\\times10^{{-5}}$ and had stopped decreasing. We ran it for the IC column on the small graphs and on YouTube; we did not run it for the threshold column, which needs separate training, or on Pokec. The execution details are documented with our code.")
        macros['imgnnrerunshort'] = (f"We also ran the public IMGNN code with its default hyper-parameters on the same evaluator, trained on the Cora file it ships and applied to the other graphs without retraining; for reasons of compute we trained for {meta['epochs']} epochs instead of up to 500 and covered the ``IC'' column on the small graphs and on YouTube (details in Appendix~\\ref{{app:validation}}).")
        macros['imgnnreleasedshort'] = (f"\\method is above the re-run of the released IMGNN code in all {len(diffs)} settings in which we ran it, by {F2(np.mean(diffs))} points on average" if all(x > 0 for x in diffs) else '')
        macros['imgnnreleasedtext'] = ('The row ``IMGNN (released code)\'\' is a consistency check on the same evaluator. The re-run attains ' + tri(x[0] for x in rel['netscience']) + ' on NetScience and ' + tri(x[0] for x in rel['CA-GrQc']) + ' on CA-GrQc, close to the reported values. '
            'On the 2{,}708-node Cora file it attains ' + tri(x[0] for x in rel['cora_imgnn']) + ', which is close to the values reported for ``Cora\\_ML\'\' (' + tri(IMGNN_IC['IMGNN']['cora_ml']) + '), whereas on the 2{,}810-node Cora\\_ML it attains ' + tri(x[0] for x in rel['cora_ml']) + '. '
            'On YouTube it attains ' + tri(x[0] for x in rel['youtube']) + ', below the reported ' + tri(IMGNN_IC['IMGNN']['youtube']) + ', most clearly at the two larger budgets, which may reflect our shorter training. '
            f"\\method is above the re-run in all {len(diffs)} settings, by {F2(np.mean(diffs))} points on average." if all(x > 0 for x in diffs) else '')
        macros['limitrerun'] = (f"We re-ran IMGNN for {meta['epochs']} of its up to 500 default epochs and for the IC column only, and HIM on Cora\\_ML only. Longer training may improve these baselines. The quoted rows, which are the authors' own runs, are therefore the primary comparison; the re-runs serve as a consistency check under an identical evaluator.")
        import re as _re
        ts = []
        for r_ in ('1%', '5%', '10%'):
            f_ = __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), 'logs', f'imgnn_infer_youtube_{r_}.log')
            if os.path.exists(f_):
                m_ = _re.search(r'Total Inference Time: ([\d.]+)s', open(f_).read())
                if m_: ts.append(float(m_.group(1)))
        if ts:
            macros['imgnntimetext'] = ("The released IMGNN inference, which performs 100 forward passes of a GNN with " + f"{meta['params']:,}".replace(',', '{,}') + " parameters" + f", takes {min(ts):.0f}--{max(ts):.0f}\\,s on YouTube on the same machine, an order of magnitude more than \\method. Its training requires label construction by RR-set sampling on 300 subgraphs ({meta['feature_time']:.0f}\\,s on Cora) followed by epochs of {meta['epoch_time_2threads']:.0f}\\,s each.")
    tt = J('traintime.json')
    if tt: macros['traintime'] = f"{tt['train_time']:.0f}"; macros['cascadetime'] = f"{tt['cascade_time']:.1f}"
    extra = J('text_macros.json') or {}
    macros.update(extra)
    fm_ = J('fig_macros.json') or {}   # statistics of the analysis figure (written by make_figs.py)
    macros.update(fm_); allnum.update(v for v in fm_.values() if '.' in v)
    rg_ = J('range.json')
    if rg_: macros['belowtrainpct'] = f"{100 * rg_['frac_below']:.0f}"; macros['trainmaxdeg'] = str(rg_['train_max_indeg'])
    fd_ = J('figdata.json') or {}
    for k_, n_ in (('gates_B', 'gatecorrB'), ('gates_A', 'gatecorrA')):
        if k_ in fd_: macros[n_] = f"{fd_[k_]['corr']:.3f}"; allnum.add(macros[n_])
    macros.setdefault('imgnnrerun', 'Not available in this draft.')

    # =========================================================================================================
    # Benchmark tables (layout of Zhang et al. 2026, Tables 2-5, and of Qiao et al. 2025, Tables II-V).
    # Baseline rows are the values reported in those papers (results/reported.json, produced by parse_reported.py);
    # the ReachNet rows are our measurements under validated re-implementations of the same evaluators.
    REP = J('reported.json'); HA = J('him_all.json') or {}; HW = J('him_wic.json') or {}
    PRETTY = {'SUBSIM': 'SUBSIM', 'SubSIM': 'SubSIM', 'HIM-MD': 'HIM$_{\\mathrm{MD}}$'}

    def bench(fname, sections, ds, caption, label, size='\\footnotesize', sep='2.4pt'):
        """sections: (heading, reported {method: {ds: [3 values]}}, ours [(label, fn(d, i))])."""
        nc = 1 + 3 * len(ds)
        L = [f'\\begin{{table}}[t]\\centering{size}\\setlength{{\\tabcolsep}}{{{sep}}}', f'\\caption{{{caption}}}\\label{{{label}}}', '\\begin{tabular}{@{}l' + 'rrr' * len(ds) + '@{}}\\toprule',
             ' & ' + ' & '.join(f'\\multicolumn{{3}}{{c}}{{{NAME[d]}}}' for d in ds) + '\\\\' + ''.join(f'\\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}' for i in range(len(ds))),
             'Method & ' + ' & '.join('1\\% & 5\\% & 10\\%' for _ in ds) + '\\\\']
        stats = {}
        for head, rep, ours in sections:
            L.append(f'\\midrule\\multicolumn{{{nc}}}{{c}}{{\\textsc{{{head}}}}}\\\\\\midrule')
            col = {(d, i): [v for v in [rep[m].get(d, [None] * 3)[i] for m in rep] + [fn(d, i) for _, fn in ours] if v is not None] for d in ds for i in range(3)}
            for m in rep:
                L.append(PRETTY.get(m, m) + ' & ' + ' & '.join(cell(rep[m].get(d, [None] * 3)[i], **marks(rep[m].get(d, [None] * 3)[i], col[(d, i)])) for d in ds for i in range(3)) + '\\\\')
            L.append('\\midrule')
            for lab, fn in ours:
                L.append(lab + ' & ' + ' & '.join(cell(fn(d, i), **marks(fn(d, i), col[(d, i)])) for d in ds for i in range(3)) + '\\\\')
            stats[head] = (rep, ours)
        L += ['\\bottomrule\\end{tabular}', '\\end{table}']; open(OUT + fname, 'w').write('\n'.join(L) + '\n')

    def tally(rep, fn, ds, ref):
        """(#settings above the reference method, #settings above every reported value, #settings, losses vs reference, margins)"""
        w = b = t = 0; lost = []; gain = []
        for d in ds:
            for i in range(3):
                o = fn(d, i); r_ = rep[ref][d][i]
                if o is None or r_ is None: continue
                best = max(v[d][i] for v in rep.values() if v.get(d, [None] * 3)[i] is not None)
                t += 1; w += o > r_; b += o > best; gain.append(o - r_)
                if not o > r_: lost.append(f"{NAME[d]} at {['1', '5', '10'][i]}\\%")
        return w, b, t, lost, gain

    IDS = [d for d in ['netscience', 'cora_ml', 'CA-GrQc', 'youtube', 'pokec'] if main('p1', d)]
    oursI = lambda key, model: (lambda d, i: (main('p1', d).get(f'{model}@{RAT[i]}', {}).get(key) or {}).get('spread'))
    repIC = {m: {d: v[d] for d in IDS} for m, v in REP['IMGNN']['IC'].items()}; repLT = {m: {d: v[d] for d in IDS} for m, v in REP['IMGNN']['LT'].items()}
    # two tables without empty cells: the three small graphs with all baselines, and the two million-node graphs with
    # the baselines that have a reported value there (the others ran out of memory in Zhang et al.)
    SM = [d for d in IDS if d in ('netscience', 'cora_ml', 'CA-GrQc')]; LG = [d for d in IDS if d in ('youtube', 'pokec')]
    sub = lambda rep, ds: {m: {d: v[d] for d in ds} for m, v in rep.items() if all(x is not None for d in ds for x in v[d])}
    oomIC = [m for m in repIC if m not in sub(repIC, LG)]; oomLT = [m for m in repLT if m not in sub(repLT, LG)]
    capI = ' Baseline rows are the values reported in~\\cite{zhang2026imgnn} (Tables~2 and~3); the \\method rows were measured by us with a validated re-implementation of the same evaluator. Best value per column in bold, second best underlined.'
    bench('tab_imgnn.tex', [('IC', sub(repIC, SM), [('\\method-N (ours)', oursI('ReachNet-mf', 'IC')), ('\\method (ours)', oursI('ReachNet', 'IC'))]),
                            ('LT', sub(repLT, SM), [('\\method (ours)', oursI('ReachNet', 'FT'))])], SM,
          'Influence spread (\\%) on the three small graphs of the IMGNN benchmark under its IC and LT evaluators.' + capI, 'tab:imgnn', size='\\footnotesize', sep='4pt')
    bench('tab_imgnn_large.tex', [('IC', sub(repIC, LG), [('\\method-N (ours)', oursI('ReachNet-mf', 'IC')), ('\\method (ours)', oursI('ReachNet', 'IC'))]),
                                  ('LT', sub(repLT, LG), [('\\method (ours)', oursI('ReachNet', 'FT'))])], LG,
          'Influence spread (\\%) on the two million-node graphs of the IMGNN benchmark. Listed are all baselines for which~\\cite{zhang2026imgnn} reports a value on these graphs; ' + ', '.join(oomIC[:-1]) + ' and ' + oomIC[-1] + ' ran out of memory there. Marks as in Table~\\ref{tab:imgnn}.', 'tab:imgnn_large', size='\\small', sep='6pt')
    assert set(oomLT) <= set(oomIC)
    for tag, rep, key, model in (('IC', repIC, 'ReachNet', 'IC'), ('ICN', repIC, 'ReachNet-mf', 'IC'), ('LT', repLT, 'ReachNet', 'FT')):
        w, b, t, lost, gain = tally(rep, oursI(key, model), IDS, 'IMGNN')
        macros[f'imgwins{tag}'] = str(w); macros[f'imgbest{tag}'] = str(b); macros[f'imgtot{tag}'] = str(t); macros[f'imglost{tag}'] = ', '.join(lost) if lost else 'none'
        macros[f'imggain{tag}'] = F2(np.mean(gain))
    macros['imgwins'] = str(int(macros['imgwinsIC']) + int(macros['imgwinsLT'])); macros['imgbest'] = str(int(macros['imgbestIC']) + int(macros['imgbestLT'])); macros['imgtot'] = str(int(macros['imgtotIC']) + int(macros['imgtotLT']))

    HDS = ['cora_ml', 'power_grid', 'facebook', 'github']
    repH = {m: {k: {d: [x[0] for x in v[d]] for d in HDS} for k, v in REP['HIM'][m].items()} for m in ('IC', 'LT', 'WIC', 'WLT')}
    oursH = lambda model, key='ReachNet': (lambda d, i: (HA.get(d, {}).get(f'{model}@{RAT[i]}', {}).get(key) or {}).get('spread'))
    oursW = lambda d, i: (HW.get(d, {}).get(RAT[i], {}).get('ReachNet-L (30 cascades)') or {}).get('spread')
    capH = ' Baseline rows are the means reported in~\\cite{qiao2025him}; the \\method rows were measured by us with a validated re-implementation of the same evaluator (mean over 1{,}000 simulations). Best value per column in bold, second best underlined.'
    bench('tab_him_known.tex', [('IC (Table II of~\\cite{qiao2025him})', repH['IC'], [('\\method-N (ours)', oursH('IC', 'ReachNet-mf')), ('\\method (ours)', oursH('IC'))]),
                                ('LT (Table III of~\\cite{qiao2025him})', repH['LT'], [('\\method (ours)', oursH('LT'))])], HDS,
          'Influence spread (\\%) on the HIM benchmark with known diffusion parameters.' + capH, 'tab:him_known')
    bench('tab_him_unknown.tex', [('WIC (Table IV of~\\cite{qiao2025him})', repH['WIC'], [('\\methodL (ours)', oursW)]),
                                  ('WLT (Table V of~\\cite{qiao2025him})', repH['WLT'], [('\\methodL (ours)', oursH('WLT'))])], HDS,
          'Influence spread (\\%) on the HIM benchmark with unknown diffusion parameters; all methods see the topology and 30 cascades.' + capH, 'tab:him_unknown')
    tw = tb = tt = 0
    for tag, fn in (('IC', oursH('IC')), ('LT', oursH('LT')), ('WIC', oursW), ('WLT', oursH('WLT'))):
        w, b, t, lost, gain = tally(repH[tag], fn, HDS, 'HIM'); tw += w; tb += b; tt += t
        macros[f'hbwins{tag}'] = str(w); macros[f'hbbest{tag}'] = str(b); macros[f'hbtot{tag}'] = str(t); macros[f'hblost{tag}'] = ', '.join(lost) if lost else 'none'
        macros[f'hbgain{tag}'] = F2(np.mean(gain)); macros[f'hbgainmax{tag}'] = F2(np.max(gain))
    macros['hbwins'] = str(tw); macros['hbbest'] = str(tb); macros['hbtot'] = str(tt)
    macros['allwins'] = str(tw + int(macros['imgwins']))
    lw = [repH['WIC']['HIM'][d][i] - oursW(d, i) for d in HDS for i in range(3) if oursW(d, i) is not None and oursW(d, i) <= repH['WIC']['HIM'][d][i]]
    if lw: macros['hblossmaxWIC'] = F2(max(lw))
    wN = tally(repH['IC'], oursH('IC', 'ReachNet-mf'), HDS, 'HIM'); macros['hbwinsICN'] = str(wN[0])
    ths = [HA[d][f'{m}@{r_}']['ReachNet']['chosen'] for d in HDS for m in ('LT', 'WLT') for r_ in RAT if 'chosen' in HA.get(d, {}).get(f'{m}@{r_}', {}).get('ReachNet', {})]
    lm = [HA[d][f'WLT@{r_}']['ReachNet']['learned_mean_threshold'] for d in HDS for r_ in RAT if 'learned_mean_threshold' in HA.get(d, {}).get(f'WLT@{r_}', {}).get('ReachNet', {})]
    if ths: macros['thetamin'] = f'{min(ths):.2f}'; macros['thetamax'] = f'{max(ths):.2f}'; allnum.update([macros['thetamin'], macros['thetamax']])
    if lm: macros['curvemeanmin'] = f'{min(lm):.2f}'; macros['curvemeanmax'] = f'{max(lm):.2f}'; allnum.update([macros['curvemeanmin'], macros['curvemeanmax']])
    # loss of a fixed surrogate threshold against the selected one (sensitivity)
    sens = {t2: [HA[d][f'{m}@{r_}']['ReachNet']['spread'] - HA[d][f'{m}@{r_}'][f'theta={t2}']['spread'] for d in HDS for m in ('LT', 'WLT') for r_ in RAT if f'theta={t2}' in HA.get(d, {}).get(f'{m}@{r_}', {})] for t2 in (0.5, 0.6, 0.7, 0.8, 0.9)}
    if sens[0.7]:
        macros['sensfive'] = F2(np.mean(sens[0.5])); macros['sensseven'] = F2(np.mean(sens[0.7])); macros['sensnine'] = F2(np.mean(sens[0.9])); macros['senssevenabs'] = F2(abs(np.mean(sens[0.7]))); macros['senssevendir'] = 'better' if np.mean(sens[0.7]) < 0 else 'worse'
    # evaluator validation: largest relative deviation between original code and re-implementation
    VH = J('validation_him.json') or []
    if VH:
        dev = [abs(r_[m]['orig'] - r_[m]['ours']) / r_[m]['orig'] for r_ in VH for m in ('IC', 'LT', 'WLT')]
        macros['valhimn'] = str(len(dev)); macros['valhimmax'] = f'{100 * max(dev):.1f}'; allnum.add(macros['valhimmax'])

    VA = J('validation.json') or []
    if VA:
        dv = [abs(r_['orig'] - r_['ours']) / r_['orig'] for r_ in VA]; ftn = [r_ for r_ in VA if r_.get('ft_orig') is not None]
        macros['valAn'] = str(len(dv)); macros['valAmax'] = f'{100 * max(dv):.1f}'; allnum.add(macros['valAmax'])
        macros['valFTn'] = str(len(ftn)); macros['valFTsame'] = str(sum(1 for r_ in ftn if r_['ft_orig'] == r_['ft_ours']))
    # share of the benchmark settings with known parameters / all settings, for the abstract
    macros['alltot'] = str(int(macros['imgtot']) + int(macros['hbtot']))
    # datasets
    rowsD = [('netscience', 1589, 2742, 'I'), ('cora_ml', 2810, 7981, 'I, H'), ('CA-GrQc', 5242, 14484, 'I'), ('power_grid', 4941, 6594, 'H'), ('facebook', 5908, 41729, 'H'),
             ('github', 37700, 289003, 'H'), ('youtube', 1134890, 2987624, 'I'), ('pokec', 1632803, 30622564, 'I')]
    L = ['\\begin{table}[t]\\centering\\small', '\\caption{Datasets. I: used in the IMGNN benchmark~\\cite{zhang2026imgnn}; H: used in the HIM benchmark~\\cite{qiao2025him}. Edges of undirected graphs are counted once; Pokec is directed.}\\label{tab:data}',
         '\\begin{tabular}{@{}l' + 'r' * len(rowsD) + '@{}}\\toprule', ' & ' + ' & '.join(NAME[d] for d, *_ in rowsD) + '\\\\\\midrule',
         'Nodes & ' + ' & '.join(f'{n_:,}'.replace(',', '{,}') for _, n_, _, _ in rowsD) + '\\\\', 'Edges & ' + ' & '.join(f'{m_:,}'.replace(',', '{,}') for _, _, m_, _ in rowsD) + '\\\\',
         'Avg. degree & ' + ' & '.join(f'{2 * m_ / n_:.1f}' if d != 'pokec' else f'{m_ / n_:.1f}' for d, n_, m_, _ in rowsD) + '\\\\', 'Benchmark & ' + ' & '.join(u for *_, u in rowsD) + '\\\\',
         '\\bottomrule\\end{tabular}', '\\end{table}']
    for d, n_, m_, _ in rowsD: allnum.add(f'{2 * m_ / n_:.1f}' if d != 'pokec' else f'{m_ / n_:.1f}')
    open(OUT + 'tab_data.tex', 'w').write('\n'.join(L).replace('\\centering\\small', '\\centering\\footnotesize\\setlength{\\tabcolsep}{3.2pt}') + '\n')

    # selection time, layout of Table 4 of Zhang et al. (IC); reported rows from their server, ours from a two-core machine
    TI = REP['IMGNN']['time_IC']; S_ = J('scale.json') or {}; tds = ['youtube', 'pokec']
    def tcell(v):
        if v is None: return '--'
        allnum.add(F2(v)); return F2(v)
    L = ['\\begin{table}[t]\\centering\\small\\setlength{\\tabcolsep}{5pt}',
         '\\caption{Seed-selection time in seconds under the IC evaluator of the IMGNN benchmark (layout of Table~4 of~\\cite{zhang2026imgnn}). Upper block: reported in~\\cite{zhang2026imgnn} (server with an Intel Xeon 6258R CPU, a GTX~1080Ti GPU and 256\\,GB). Lower block: measured by us (two CPU cores, 8\\,GB, no GPU). The blocks are not comparable in absolute terms.}\\label{tab:time}',
         '\\begin{tabular}{@{}l' + 'rrr' * len(tds) + '@{}}\\toprule', ' & ' + ' & '.join(f'\\multicolumn{{3}}{{c}}{{{NAME[d]}}}' for d in tds) + '\\\\\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}',
         'Method & ' + ' & '.join('1\\% & 5\\% & 10\\%' for _ in tds) + '\\\\\\midrule', f'\\multicolumn{{{1 + 3 * len(tds)}}}{{@{{}}l}}{{\\emph{{Reported in~\\cite{{zhang2026imgnn}} (server with GPU)}}}}\\\\']
    for m in TI: L.append(f'{m} & ' + ' & '.join(tcell(TI[m][d][i]) for d in tds for i in range(3)) + '\\\\')
    L.append(f'\\addlinespace[3pt]\\multicolumn{{{1 + 3 * len(tds)}}}{{@{{}}l}}{{\\emph{{Measured in this work (two CPU cores)}}}}\\\\')
    its = []
    for r_ in ('1%', '5%', '10%'):
        f_ = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'logs', f'imgnn_infer_youtube_{r_}.log')
        if os.path.exists(f_):
            m_ = re.search(r'Total Inference Time: ([\d.]+)s', open(f_).read()); its.append(float(m_.group(1)) if m_ else None)
    for v in its: tcell(v)        # same-machine inference times of the released IMGNN code are reported in the text
    for lab, key in (('\\method-N (ours)', 'ReachNet-mf'), ('\\method (ours)', 'ReachNet')):
        L.append(f'{lab} & ' + ' & '.join(tcell((T_.get(f'p1_{d}', {}).get(r_, {}).get(key) or [None])[0]) for d in tds for r_ in RAT) + '\\\\')
    L += ['\\bottomrule\\end{tabular}', '\\end{table}']; open(OUT + 'tab_time.tex', 'w').write('\n'.join(L) + '\n')

    # same-machine block: every method except DeepIM timed on one machine (results/pc/, from the benchmark package)
    PCDIR = 'pc/' if J('pc/time_pc.json') else 'pc_cpu2/'      # pc/: the GPU workstation; pc_cpu2/: the two-core machine of this work
    PC = J(PCDIR + 'time_pc.json'); PH = J(PCDIR + 'hardware.json') or {}
    if PC:
        def hwname():
            cpu = re.sub(r'\((R|TM)\)|CPU|@.*$|\s+Processor', '', str(PH.get('cpu', ''))).replace('  ', ' ').strip()
            gs = [l_ for l_ in str(PH.get('gpu', '')).splitlines() if l_.strip() and not l_.startswith('unavailable')]
            ram = PH.get('ram_gb'); cores = PH.get('physical_cores')
            ramtxt = (f'{float(ram):.0f}' if ram else '?') + '\\,GB RAM'
            if not gs:
                ct = {1: 'one core', 2: 'two cores', 4: 'four cores'}.get(int(cores), f'{cores} cores') if cores else 'cores'
                return f'{ct} of an {cpu}, {ramtxt} and no GPU'
            g_ = gs[0].split(','); mem_ = re.sub('[^0-9.]', '', g_[1]) if len(g_) > 1 else ''
            gpu = (f'{len(gs)}$\\times$' if len(gs) > 1 else '') + g_[0].strip().replace('NVIDIA ', 'NVIDIA~') + (f' with {round(float(mem_) / 1024):d}\\,GB' + (' each' if len(gs) > 1 else '') if mem_ else '')
            return f"an {cpu}{f' with {cores} cores' if cores else ''}, {ramtxt} and {gpu}"
        HAS_GPU = 'no GPU' not in hwname()
        GPU_M = {'IMGNN', 'ToupleGDD'}; flags = set()
        def pcell(meth, d, r_):
            e = PC.get(f'{d}|{meth}|{r_}')
            if not e: return '--'
            if e.get('time') is None:
                nt = e.get('note', '')
                if 'out of memory' in nt: flags.add('oom'); return 'OOM'
                if 'not finished' in nt: flags.add('to'); return '$>$3\\,h'
                flags.add('err'); return 'n/a'
            v_ = F2(e['time']); allnum.add(v_)
            if HAS_GPU and meth in GPU_M and str(e.get('device', '')).startswith('cpu'): flags.add('cpu'); v_ += '$^\\dagger$'
            return v_
        rows = [('IMM', 'IMM'), ('OPIM-C', 'OPIM-C'), ('SUBSIM', 'SUBSIM'), ('ToupleGDD', 'ToupleGDD'), ('IMGNN', 'IMGNN'),
                ('\\method-N (ours)', 'ReachNet-N'), ('\\method (ours)', 'ReachNet')]
        body = [f'{lab} & ' + ' & '.join(pcell(k_, d, r_) for d in tds for r_ in RAT) + '\\\\' for lab, k_ in rows]
        notes = []
        if 'oom' in flags: notes.append('OOM: out of memory')
        if 'to' in flags: notes.append('$>$3\\,h: not finished within three hours')
        if 'cpu' in flags: notes.append('$^\\dagger$: run on the CPU, because the forward pass of the model does not fit into the GPU memory')
        if not HAS_GPU: notes.insert(0, 'IMGNN and ToupleGDD run on the CPU')
        L = ['\\begin{table}[t]\\centering\\footnotesize\\setlength{\\tabcolsep}{4.5pt}',
             '\\caption{Seed-selection time (s) under the IC evaluator of the IMGNN benchmark (layout of Table~4 of~\\cite{zhang2026imgnn}). '
             f'Upper block: measured by us on one machine ({hwname()}). '
             'Lower block: reported in~\\cite{zhang2026imgnn} (Xeon 6258R, GTX~1080Ti, 256\\,GB), with DeepIM, whose code is not released.'
             + (' ' + '; '.join(notes) + '.' if notes else '') + '}\\label{tab:time}',
             '\\begin{tabular}{@{}l' + 'rrr' * len(tds) + '@{}}\\toprule', ' & ' + ' & '.join(f'\\multicolumn{{3}}{{c}}{{{NAME[d]}}}' for d in tds) + '\\\\\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}',
             'Method & ' + ' & '.join('1\\% & 5\\% & 10\\%' for _ in tds) + '\\\\\\midrule',
             f'\\multicolumn{{{1 + 3 * len(tds)}}}{{@{{}}l}}{{\\emph{{Measured on one machine (this work)}}}}\\\\'] + body + \
            [f'\\addlinespace[3pt]\\multicolumn{{{1 + 3 * len(tds)}}}{{@{{}}l}}{{\\emph{{Reported in~\\cite{{zhang2026imgnn}}}}}}\\\\'] + \
            [f'{m} & ' + ' & '.join(tcell(TI[m][d][i]) for d in tds for i in range(3)) + '\\\\' for m in TI] + ['\\bottomrule\\end{tabular}', '\\end{table}']
        open(OUT + 'tab_time.tex', 'w').write('\n'.join(L) + '\n')
        # same-machine ratios for the text
        def t_(meth, d, r_):
            e = PC.get(f'{d}|{meth}|{r_}') or {}; return e.get('time')
        for d in tds:
            rn = [t_('ReachNet', d, r_) for r_ in RAT]
            for meth, tag in (('IMGNN', 'imgnn'), ('ToupleGDD', 'tgdd'), ('IMM', 'imm'), ('OPIM-C', 'opim'), ('SUBSIM', 'subsim'), ('ReachNet-N', 'rnn')):
                ot = [t_(meth, d, r_) for r_ in RAT]
                rat = [o / x for o, x in zip(ot, rn) if o and x]
                if len(rat) == 3:
                    macros[f'pc{tag}{d}min'] = f'{min(rat):.1f}'; macros[f'pc{tag}{d}max'] = f'{max(rat):.1f}'
            if all(rn): macros[f'pcrn{d}min'] = F2(min(rn)); macros[f'pcrn{d}max'] = F2(max(rn)); allnum.update({F2(min(rn)), F2(max(rn))})
            for meth, tag in (('ReachNet', 'rn'), ('ReachNet-N', 'rnn'), ('IMGNN', 'imgnn'), ('ToupleGDD', 'tgdd'), ('IMM', 'imm'), ('OPIM-C', 'opim'), ('SUBSIM', 'subsim')):
                ab = [t_(meth, d, r_) for r_ in RAT]
                if all(ab):
                    macros[f'pct{tag}{d}'] = F2(min(ab)) + '--' + F2(max(ab)); allnum.update({F2(min(ab)), F2(max(ab))})
                    macros[f'pcmin{tag}{d}'] = f'{min(ab) / 60:.1f}'; macros[f'pcmax{tag}{d}'] = f'{max(ab) / 60:.1f}'   # minutes
            fl = [(PC.get(f'{d}|IMGNN|{r_}') or {}).get('features_plus_loop') for r_ in RAT]
            if all(fl): macros[f'pcimgnnfl{d}min'] = F2(min(fl)); macros[f'pcimgnnfl{d}max'] = F2(max(fl)); allnum.update({F2(min(fl)), F2(max(fl))})
        macros['pchardware'] = hwname()
        yt_ = [t_('ReachNet', 'youtube', r_) for r_ in RAT]; pk_ = [t_('ReachNet', 'pokec', r_) for r_ in RAT]
        if all(yt_) and all(pk_):
            rg = lambda a, b: a if a == b else f'{a}--{b}'
            macros['timeclaim'] = (f"{rg(f'{min(yt_):.0f}', f'{max(yt_):.0f}')}\\,s on a graph with 1.1 million nodes and in "
                                   f"{rg(f'{min(pk_) / 60:.1f}', f'{max(pk_) / 60:.1f}')} minutes on one with 1.6 million nodes and 31 million edges")
    # HIM benchmark: training and selection time of the released HIM code and of ReachNet-L on the same machine
    HT = {g_: J(f'him_timing_{g_}.json') for g_ in ('cora_ml', 'power_grid', 'facebook', 'github')}
    RT = J('him_time_reachnet.json') or {}
    if all(HT.values()) and all(g_ in RT for g_ in HT):
        import statistics as _st
        gs_ = list(HT)
        hep = {g_: _st.mean(HT[g_]['train_epoch']) for g_ in gs_}
        hsel = {g_: {m_: [_st.mean(HT[g_]['select'][f'{m_}@{r_}']) for r_ in (1, 5, 10)] for m_ in ('MD', 'ASW')} for g_ in gs_}
        rep_ = {g_: RT[g_]['train_time_per_epoch'] for g_ in gs_}; rtot = {g_: RT[g_]['train_time'] for g_ in gs_}
        rsel = {g_: [RT[g_]['select'][r_] for r_ in RAT] for g_ in gs_}
        def f2(x): v_ = F2(x); allnum.add(v_); return v_
        trip = lambda xs: '/'.join(f2(x) for x in xs)
        L = ['\\begin{table}[t]\\centering\\footnotesize\\setlength{\\tabcolsep}{4pt}',
             '\\caption{Training time per epoch and selection time at 1/5/10\\% (s) on the HIM benchmark (WIC), on the machine of Table~\\ref{tab:time}.}\\label{tab:himtime}',
             '\\begin{tabular}{@{}ll' + 'r' * len(gs_) + '@{}}\\toprule',
             ' & & ' + ' & '.join(NAME[g_] for g_ in gs_) + '\\\\\\midrule',
             'Training per epoch & HIM & ' + ' & '.join(f2(hep[g_]) for g_ in gs_) + '\\\\',
             ' & \\methodL & ' + ' & '.join(f2(rep_[g_]) for g_ in gs_) + '\\\\\\addlinespace[2pt]',
             'Selection & HIM$_{\\mathrm{MD}}$ & ' + ' & '.join(trip(hsel[g_]['MD']) for g_ in gs_) + '\\\\',
             ' & HIM & ' + ' & '.join(trip(hsel[g_]['ASW']) for g_ in gs_) + '\\\\',
             ' & \\methodL & ' + ' & '.join(trip(rsel[g_]) for g_ in gs_) + '\\\\',
             '\\bottomrule\\end{tabular}', '\\end{table}']
        open(OUT + 'tab_himtime.tex', 'w').write('\n'.join(L) + '\n')
        macros['himepochmin'] = f2(min(hep.values())); macros['himepochmax'] = f2(max(hep.values()))
        macros['rlepochmin'] = f2(min(rep_.values())); macros['rlepochmax'] = f2(max(rep_.values()))
        macros['rlepochratiomin'] = f'{min(hep[g_] / rep_[g_] for g_ in gs_):.0f}'; macros['rlepochratiomax'] = f'{max(hep[g_] / rep_[g_] for g_ in gs_):.0f}'
        macros['rltrainmin'] = f'{min(rtot.values()):.0f}'; macros['rltrainmax'] = f'{max(rtot.values()):.0f}'
        macros['rltraincora'] = f"{rtot['cora_ml']:.0f}"; macros['rltraingithub'] = f"{rtot['github']:.0f}"
        macros['himselmax'] = f2(max(max(v_['ASW']) for v_ in hsel.values())); macros['rlselmax'] = f2(max(max(v_) for v_ in rsel.values()))
        macros['mdselmax'] = f2(max(max(v_['MD']) for v_ in hsel.values()))
        macros['himselgh'] = f2(hsel['github']['ASW'][2]); macros['rlselgh'] = f2(rsel['github'][2])
        macros['himselghone'] = f2(hsel['github']['ASW'][0]); macros['rlselghone'] = f2(rsel['github'][0])
        hr_ = [J(f'him_released_cora_ml_{r_}.json') for r_ in (1, 5, 10)]
        if all(hr_):
            macros['himpipemin'] = f"{min(x['seconds'] for x in hr_):.0f}"; macros['himpipemax'] = f"{max(x['seconds'] for x in hr_):.0f}"
            macros['himbestepochs'] = '/'.join(str(x['epoch']) for x in hr_)
        hy_ = J('him_timing_youtube.json')
        if hy_ and hy_.get('oom'):
            macros['himytcascade'] = f"{hy_['t_cascades']:.0f}"; macros['himytrss'] = f"{hy_['peak_rss_gb']:.1f}"; allnum.add(macros['himytrss'])
        tw_ = list(rtot.values())
        macros['wictrainmin'] = f'{int(round(min(tw_)))}'; macros['wictrainmaxmin'] = f'{int(np.ceil(max(tw_) / 60))}'
    else:
        open(OUT + 'tab_himtime.tex', 'w').write('')
    if len(its) == 3:
        sp = [its[i] / T_['p1_youtube'][r_]['ReachNet'][0] for i, r_ in enumerate(RAT)]
        macros['imgnnspeedmin'] = f'{int(np.floor(min(sp)))}'; macros['imgnnspeedmax'] = f'{int(np.floor(max(sp)))}'
    hbt = [e_[k_]['time'] for d_ in HA.values() for q_, e_ in d_.items() for k_ in ('ReachNet',) if 'time' in e_.get(k_, {})]
    hbt += [e_['ReachNet-L (30 cascades)']['time'] for d_ in HW.values() for q_, e_ in d_.items() if isinstance(e_, dict) and 'ReachNet-L (30 cascades)' in e_]
    if hbt: macros['hbtimemax'] = f'{int(np.ceil(max(hbt)))}'
    tw_ = [v_['learn']['train_time'] for v_ in HW.values() if 'learn' in v_]
    if tw_ and 'wictrainmin' not in macros: macros['wictrainmin'] = f'{int(round(min(tw_)))}'; macros['wictrainmaxmin'] = f'{int(np.ceil(max(tw_) / 60))}'
    macros['imgnnreleasedapp'] = macros.get('imgnnreleasedtext', '').replace("The row ``IMGNN (released code)'' is a consistency check on the same evaluator. The re-run attains", 'The re-run attains')
    macros['imgnnrerunapp'] = macros.get('imgnnrerun', '').replace(' We ran it for the IC column on the small graphs and on YouTube; we did not run it for the threshold column, which needs separate training, or on Pokec. The execution details are documented with our code.', ' We ran it for the IC evaluator on the small graphs and on YouTube.')
    macros['himrerunapp'] = macros.get('himrerun', '').replace(" (row ``HIM (released code)'')", '')
    # condensed wording for the appendix (same content)
    macros['imgnnrerunapp'] = macros['imgnnrerunapp'].replace(" We ran it for the IC evaluator on the small graphs and on YouTube.", "")
    _m = re.search(r'one epoch takes ([0-9.]+)\\,s .*?we trained for ([0-9]+) epochs .*?the training loss fell from ([0-9.]+) to (\$[^$]+\$)', macros['imgnnrerunapp'])
    if _m:
        macros['imgnnrerunapp'] = ("We trained the public IMGNN code with its default hyper-parameters on the Cora file it ships (IC model) for " + _m.group(2) + " instead of up to 500 epochs ("
                                   + _m.group(1) + "\\,s per epoch; the loss had stopped decreasing at " + _m.group(4) + ") and applied it without retraining to the small graphs and YouTube.")
    for a_, b_ in ((", which is close to the values reported for", ", close to the values reported for"),
                   (" on NetScience and ", " (NetScience) and "), (" on CA-GrQc, close to the reported values.", " (CA-GrQc), close to the reported values."),
                   ("On the 2{,}708-node Cora file it attains", "On the 2{,}708-node Cora file it attains"),
                   (", whereas on the 2{,}810-node Cora\\_ML it attains", ", but on the 2{,}810-node Cora\\_ML"),
                   (", most clearly at the two larger budgets, which may reflect our shorter training.", ", possibly due to the shorter training."),
                   ("The re-run attains", "It attains"), (", close to the values reported for ``Cora\\_ML'' (", ", close to the ``Cora\\_ML'' values ("),
                   (" is above the re-run in all ", " is above it in all "), (" settings, by ", " settings (by "), (" points on average.", " points on average).")):
        macros['imgnnreleasedapp'] = macros['imgnnreleasedapp'].replace(a_, b_)
    for a_, b_ in (("Running the released HIM code on Cora\\_ML with its default settings, we obtained best-epoch values of", "On Cora\\_ML the released HIM code reaches best-epoch values of"),
                   ("; re-evaluating the selected seeds with 1{,}000 fresh simulations gives", "; 1{,}000 fresh simulations of these seeds give"),
                   (", which shows the size of the selection effect. Against these re-evaluated values \\methodL is", " (the selection effect), where \\methodL is")):
        macros['himrerunapp'] = macros['himrerunapp'].replace(a_, b_)
    _y = re.search(r'On YouTube it attains (\d+\.\d\d)/(\d+\.\d\d)/(\d+\.\d\d), below the reported (\d+\.\d\d)/(\d+\.\d\d)/(\d+\.\d\d), possibly due to the shorter training\.', macros['imgnnreleasedapp'])
    if _y:
        _d = [float(_y.group(i + 3)) - float(_y.group(i)) for i in (1, 2, 3)]
        allnum.update({F2(min(_d)), F2(max(_d))})
        macros['imgnnreleasedapp'] = macros['imgnnreleasedapp'].replace(_y.group(0), f'On YouTube it is {F2(min(_d))} to {F2(max(_d))} points below the reported values, possibly due to the shorter training.')
    macros['himrerunapp'] = re.sub(r'(\d+\.\d\d), (\d+\.\d\d) and (\d+\.\d\d)', r'\1/\2/\3', macros['himrerunapp']).replace('best-epoch values of ', 'best-epoch values ').replace('(reported: ', '(reported ')
    tr = REP['IMGNN']['train_time_cora_ml']; macros['imgnntraintime'] = f"{tr['IMGNN']:.0f}"; macros['deepimtraintime'] = f"{tr['DeepIM']:.0f}"
    tt_ = J('traintime.json')
    if tt_: macros['gatetraintime'] = f"{tt_['train_time']:.0f}"

    open(OUT + 'numbers.tex', 'w').write(''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k, v in macros.items()))
    json.dump(sorted(allnum), open(R + 'allowed_numbers.json', 'w'))
    for k, v in macros.items(): print(f'{k:22s} {v}')

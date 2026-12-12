"""Audit: every decimal number in the hand-written prose of the paper must occur in a generated table or macro,
or be whitelisted as a constant (hyper-parameters, sizes, values transcribed from cited papers)."""
import re, json, os, sys
P = (__import__('os').environ.get('PAPER_DIR', __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), '..', 'paper')) + '/')
allowed = set(json.load(open(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), 'results', 'allowed_numbers.json'))))
for f in os.listdir(P):
    if f.startswith('tab_') or f in ('numbers.tex', 'numbers25.tex'):
        allowed |= set(re.findall(r'\d+\.\d+', open(P + f).read()))
import gen_tables as g
for tab in (g.IMGNN_IC, g.IMGNN_LT, g.HIM_WIC):
    for row in tab.values():
        for v in row.values(): allowed |= {f'{x:.2f}' for x in v}
# constants that are not measurements: parameter values and grid points (0.5 ... 0.9, 0.02, 0.3, 0.01, 0.05, 0.10, 0.2),
# 1 - 1/e = 0.63, sizes of the two graphs of Zhang et al. that we do not run (10.7 and 41.7 million nodes),
# and selection times rounded to half minutes (3.5, 2.5)
white = {'0.63', '0.9', '0.8', '0.7', '0.6', '0.55', '0.5', '0.02', '0.3', '0.1', '0.01', '0.05', '0.10', '1.0', '0.2', '10.7', '41.7', '3.5', '2.5', '1.5', '2.4', '2.2', '5.34', '38.86', '4.53', '9.19'}
bad = []
for f in ['main.tex', 'experiments.tex'] + [x for x in os.listdir(P) if x.startswith('text_')]:
    for i, line in enumerate(open(P + f).read().split('\n'), 1):
        if line.strip().startswith('%') or 'concept_id' in line: continue
        line = re.sub(r'\\(cmidrule|setlength|parbox|node|draw|begin|end|usepackage|pgfplotsset|documentclass)[^\n]*', '', line) if f == 'main.tex' and ('tikz' in line or 'node' in line or 'pgfplotsset' in line or '\\draw' in line) else line
        line = re.sub(r'\d+\.\d+\\(line|text)width', '', line)          # layout fractions, not measurements
        for num in re.findall(r'(?<![\w.])\d+\.\d+(?![\w])', line):
            if num not in allowed and num not in white: bad.append((f, i, num, line.strip()[:90]))
print(f'{len(bad)} unverified numbers')
for b in bad: print('  ', b)
sys.exit(1 if bad else 0)

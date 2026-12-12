"""Transcribes the baseline numbers of the two benchmark papers from the text of their PDFs (pdftotext -layout), so that
no number is typed by hand.  Output: results/reported.json.
  IMGNN (Zhang et al., KDD 2026): Tables 2-6.   HIM (Qiao et al., arXiv:2502.13571v2): Tables II-V."""
import re, json, sys, os
# usage: python3 parse_reported.py <imgnn.txt> <him.txt>   (each produced by `pdftotext -layout paper.pdf`)
IMG_TXT = sys.argv[1] if len(sys.argv) > 2 else None  # text of the IMGNN paper (pdftotext), not distributed
HIM_TXT = sys.argv[2] if len(sys.argv) > 2 else None  # text of the HIM paper (pdftotext), not distributed
him = open(HIM_TXT, errors='ignore').read().split('\n')
img = open(IMG_TXT, errors='ignore').read().split('\n')
out = {'HIM': {}, 'IMGNN': {}}

# ---------------------------------------------------------------- HIM: rows "name  a±b  a±b ..." (12 cells)
HNAMES = ['IMM', 'SubSIM', 'PIANO', 'ToupleGDD', 'IMINFECTOR', 'SGNN', 'GCNM', 'DeepIM', 'DeepSN', 'HIMM D', 'HIM']
HDS = ['cora_ml', 'power_grid', 'facebook', 'github']
starts = {m.group(1): i for i, l in enumerate(him) for m in [re.match(r'\s*TABLE (II|III|IV|V): The overall performance', l)] if m}
for roman, model in (('II', 'IC'), ('III', 'LT'), ('IV', 'WIC'), ('V', 'WLT')):
    tab = {}
    for l in him[starts[roman]:starts[roman] + 18]:
        cells = re.findall(r'(\d+\.\d+)±(\d+\.\d+)', l)
        if len(cells) != 12: continue
        name = l[:l.index(cells[0][0])].strip()
        assert name in HNAMES, name
        tab[name.replace('HIMM D', 'HIM-MD')] = {d: [[float(a), float(b)] for a, b in cells[3 * i:3 * i + 3]] for i, d in enumerate(HDS)}
    assert len(tab) == 11, (roman, list(tab))
    out['HIM'][model] = tab

# ---------------------------------------------------------------- IMGNN: rows "name  v v v ..." with '-' for out of memory
def rows(start_pat, names, ncell, maxlines=16):
    i0 = next(i for i, l in enumerate(img) if re.match(start_pat, l.strip()))
    tab = {}
    for l in img[i0:i0 + maxlines]:
        t = l.split()
        if not t or t[0] not in names: continue
        cells = t[1:1 + ncell]
        if len(cells) != ncell or not all(re.fullmatch(r'-|\d+(\.\d+)?', c) for c in cells): continue
        tab[t[0]] = [None if c == '-' else float(c) for c in cells]
    assert set(tab) == set(names), (start_pat, sorted(set(names) - set(tab)))
    return tab
IDS = ['netscience', 'cora_ml', 'CA-GrQc', 'youtube', 'pokec', 'livejournal', 'twitter']
def split(tab, ds):
    return {m.replace('Ours', 'IMGNN'): {d: v[3 * i:3 * i + 3] for i, d in enumerate(ds)} for m, v in tab.items()}
out['IMGNN']['IC'] = split(rows(r'Table 2: The influence spreads', ['IMM', 'OPIM', 'SUBSIM', 'GAT', 'GCOMB', 'PIANO', 'ToupleGDD', 'DeepIM', 'DeepSN', 'Ours'], 21), IDS)
out['IMGNN']['LT'] = split(rows(r'Table 3: The influence spreads', ['IMM', 'OPIM', 'SUBSIM', 'GAT', 'PIANO', 'DeepIM', 'DeepSN', 'Ours'], 21), IDS)
TDS = ['youtube', 'pokec', 'livejournal', 'twitter']
out['IMGNN']['time_IC'] = split(rows(r'Table 4: The seed set inference time', ['IMM', 'OPIM', 'SUBSIM', 'ToupleGDD', 'DeepIM', 'Ours'], 12, 10), TDS)
out['IMGNN']['time_LT'] = split(rows(r'Table 5: The seed set inference time', ['IMM', 'OPIM', 'SUBSIM', 'DeepIM', 'Ours'], 12, 9), TDS)
i0 = next(i for i, l in enumerate(img) if l.strip().startswith('Table 6: The training time'))
hdr = next(l for l in img[i0:i0 + 8] if 'ToupleGDD' in l and 'PIANO' in l).split(); val = next(l for l in img[i0:i0 + 10] if 'Training time' in l).split()
names6 = [h for h in hdr if h in ('GAT', 'PIANO', 'ToupleGDD', 'DeepIM', 'Ours')]; vals6 = [float(v) for v in val if re.fullmatch(r'\d+', v)][:5]
out['IMGNN']['train_time_cora_ml'] = {n.replace('Ours', 'IMGNN'): v for n, v in zip(names6, vals6)}
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results', 'reported.json'), 'w'), indent=1)
print({k: {m: len(v) for m, v in t.items()} for k, t in out.items()})

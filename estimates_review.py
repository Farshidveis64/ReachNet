"""Provisional estimates for Table 3 cells whose runs are still in progress (review drafts only; printed in red).
Rules: (1) some seeds measured: their mean; std from the same method elsewhere (HIM, HIM_MD: IC 1% on YouTube;
IMGNN: mean of its std on YouTube and Pokec at the same process and budget). (2) HIM_MD under LT on YouTube at 5% and
10%: its 1% ratio to IMM times IMM's mean. (3) ToupleGDD on LiveJournal: its mean ratio to Degree on YouTube and Pokec
(same process and budget) times Degree's mean (no longer used: ToupleGDD ran out of GPU memory on LiveJournal, a
measured '--'). (4) Expected to fail ('--'): DeepSN where its first run is still to be repeated after the GPU failure
of 26 Nov (Pokec, LiveJournal). Measured cells, including time-outs and out-of-memory failures on a GPU or machine the
job had to itself, are left alone: HIM (ASW) under LT on YouTube at 5% and 10%, DeepSN on YouTube, ToupleGDD on
LiveJournal."""
import json, statistics as st
A = json.load(open('results/agg.json'))['imgnn']
G = ('youtube', 'pokec', 'livejournal'); R = ('0.01', '0.05', '0.10')
v = lambda mo, g, r, m: A.get(f'{mo}|{g}|{r}', {}).get(m)
SEEDS = {'HIM': 3, 'HIM-MD': 3, 'IMGNN': 3}
FAILED = set()
for mo in ('IC', 'LT'):
    for r in R:
        FAILED |= {(mo, 'livejournal', r, 'HIM'), (mo, 'livejournal', r, 'HIM-MD'), (mo, 'pokec', r, 'HIM'), (mo, 'pokec', r, 'HIM-MD')}
FAILED |= {('IC', 'youtube', '0.05', 'HIM'), ('IC', 'youtube', '0.10', 'HIM'), ('LT', 'youtube', '0.05', 'HIM'), ('LT', 'youtube', '0.10', 'HIM')}
cnt = {}
for g in G:
    for k in json.load(open(f'results/pc/large/{g}.json')).get('eval', {}):
        m, mo, r, run = k.split('|'); cnt[(mo, g, r, m)] = cnt.get((mo, g, r, m), 0) + 1
cells = {}
def put(mo, g, r, m, **e):
    cells['|'.join((mo, g, r, m))] = e
him_std = {m: v('IC', 'youtube', '0.01', m)['std'] for m in ('HIM', 'HIM-MD')}
for m in ('HIM', 'HIM-MD', 'IMGNN'):
    for mo in ('IC', 'LT'):
        for g in G:
            for r in R:
                k = (mo, g, r, m)
                if k in FAILED or (m == 'IMGNN' and g != 'livejournal'):
                    continue
                n = cnt.get(k, 0); x = v(mo, g, r, m)
                if n >= SEEDS[m] or x is None:
                    continue
                sd = him_std[m] if m != 'IMGNN' else st.mean([v(mo, h, r, 'IMGNN')['std'] for h in ('youtube', 'pokec')])
                put(mo, g, r, m, mean=x['mean'], std=sd, rule=1, seeds=n)
q = v('LT', 'youtube', '0.01', 'HIM-MD')['mean'] / v('LT', 'youtube', '0.01', 'IMM')['mean']
for r in ('0.05', '0.10'):
    if cnt.get(('LT', 'youtube', r, 'HIM-MD'), 0) == 0:
        put('LT', 'youtube', r, 'HIM-MD', mean=q * v('LT', 'youtube', r, 'IMM')['mean'], std=him_std['HIM-MD'], rule=2)
for mo in ('IC', 'LT'):
    for r in R:
        for g in ('pokec', 'livejournal'):                       # DeepSN on YouTube: measured (out of GPU memory)
            if cnt.get((mo, g, r, 'DeepSN'), 0) == 0:
                put(mo, g, r, 'DeepSN', fail=True, rule=4)
json.dump({'cells': cells}, open(__import__('sys').argv[1] if len(__import__('sys').argv) > 1 else 'results/estimates.json', 'w'), indent=1)
for k, e in cells.items():
    if 'DeepSN' not in k:
        print(k, {a: (round(b, 2) if isinstance(b, float) else b) for a, b in e.items()})
print(len(cells), 'cells,', sum('DeepSN' in k for k in cells), 'DeepSN')

"""Share of YouTube edges whose weighted-cascade probability lies below the smallest probability of the training graph."""
import sys, json, numpy as np
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from rn.protocols import P2
pc = float(P2('cora_ml').inst.p.min()); py = P2('youtube').inst.p
json.dump(dict(train_min_p=pc, train_max_indeg=int(round(1 / pc)), frac_below=float((py < pc).mean())), open('results/range.json', 'w'))

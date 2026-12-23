"""Skeptic: is the literary 'turn' hit rate (mean pct .33, p=.037) better than dumb positional predictors?
Reads only agents/literary/out/turns_vs_novelty.json (numbers). Writes out/turns_baselines.json."""
import json, numpy as np
from pathlib import Path
from scipy.stats import spearmanr
H = Path(__file__).resolve().parent
d = json.load(open(H.parents[0] / 'literary/out/turns_vs_novelty.json'))
songs = {k: v for k, v in d.items() if k != '_summary'}
def pct(nov, s):
    order = sorted(nov, key=lambda x: -nov[x]); return order.index(s) / (len(order) - 1)
res = {}
# observed
res['observed'] = float(np.mean([pct(v['novelty'], str(v['predicted'])) for v in songs.values()]))
# fixed-rank predictors: always the j-th candidate (by stanza order)
for j in range(0, 4):
    res[f'always_candidate_{j+1}'] = float(np.mean([pct(v['novelty'], sorted(v['novelty'], key=int)[min(j, len(v['novelty'])-1)]) for v in songs.values()]))
# relative-position predictor: candidate at same relative position (median of predicted)
relpos = []
for v in songs.values():
    c = sorted(v['novelty'], key=int); relpos.append(c.index(str(v['predicted'])) / (len(c) - 1))
res['predicted_relative_positions'] = [round(x, 2) for x in relpos]
# position-preserving null: shuffle relative positions of predicted turns across songs
rng = np.random.default_rng(1); sims = []
for _ in range(20000):
    rp = rng.permutation(relpos); m = []
    for r, v in zip(rp, songs.values()):
        c = sorted(v['novelty'], key=int); s = c[int(round(r * (len(c) - 1)))]; m.append(pct(v['novelty'], s))
    sims.append(np.mean(m))
sims = np.array(sims)
res['position_shuffle_null_mean'] = float(sims.mean()); res['p_position_shuffle'] = float(((sims <= res['observed']).sum() + 1) / (len(sims) + 1))
# novelty vs position (pooled, within-song rank)
xs, ys = [], []
for v in songs.values():
    c = sorted(v['novelty'], key=int)
    for i, s in enumerate(c): xs.append(i / (len(c) - 1)); ys.append(v['novelty'][s])
r = spearmanr(xs, ys); res['novelty_vs_relpos_spearman'] = [float(r[0]), float(r[1])]
json.dump(res, open(H / 'out/turns_baselines.json', 'w'), indent=1); print(json.dumps(res, indent=1))

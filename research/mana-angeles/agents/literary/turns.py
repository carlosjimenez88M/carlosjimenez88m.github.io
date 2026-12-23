"""Do embedding 'novelty' peaks fall on the close-read argumentative turns (out/predicted_turns.json,
written before this script ran)? novelty_i = 1 - cos(e_i, mean of earlier unique stanzas of the same song).
Candidates: unique stanzas after the first with >= 3 content tokens. Score: percentile rank of the
predicted turn among candidates (1 = most novel). Null: predicted turn uniform among candidates."""
import json
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[3]; CACHE = ROOT / '.research-cache/mana-angeles'
rng = np.random.default_rng(20261222)
E = np.load(CACHE / 'stanza_emb.npy'); E /= np.linalg.norm(E, axis=1, keepdims=True)
idx = json.load(open(CACHE / 'stanza_emb_index.json')); st = json.load(open(CACHE / 'stanzas.json'))
VOC = set('oh uh ah ahh haaa yeah yeh hey no eh mm instrumental ay ópale'.split())
import re
VRE = re.compile(r'^(u+h*|a+h*|o+h*|n+o+|h+a+|y+e+a*h*|e+h+|m+|ay)$')  # v2: regex vocable filter (v1 missed 'uhh','noo')
ok = {(r['n'], r['stanza']) for r in st if r['album'].startswith('Cuando') and r['repeat_of'] is None
      and len([t for t in r['tokens'] if t not in VOC and not VRE.match(t)]) >= 3}
pred = {int(k): v for k, v in json.load(open(HERE / 'out/predicted_turns.json')).items() if not k.startswith('_')}
out = {}; pct = []; nulls = []
for n, turn in pred.items():
    rows = [(i, r['stanza']) for i, r in enumerate(idx) if r['album'].startswith('Cuando') and r['n'] == n and (n, r['stanza']) in ok]
    nov = {}
    for k in range(1, len(rows)):
        prev = E[[i for i, _ in rows[:k]]].mean(0); prev /= np.linalg.norm(prev)
        nov[rows[k][1]] = 1 - float(E[rows[k][0]] @ prev)
    order = sorted(nov, key=lambda s: -nov[s]); m = len(order)
    r_ = order.index(turn) + 1
    pct.append((r_ - 1) / (m - 1)); nulls.append(m)
    out[n] = {'candidates': m, 'rank_of_predicted': r_, 'argmax_stanza': order[0], 'predicted': turn,
              'novelty': {str(s): round(v, 3) for s, v in nov.items()}}
obs = float(np.mean(pct))
sim = np.array([np.mean([(rng.integers(m) ) / (m - 1) for m in nulls]) for _ in range(20000)])
out['_summary'] = {'mean_percentile_obs (0=top)': round(obs, 3), 'null_mean': 0.5,
                   'p_one_sided': float(((sim <= obs).sum() + 1) / 20001),
                   'hits_rank1': sum(v['rank_of_predicted'] == 1 for k, v in out.items() if k != '_summary'),
                   'hits_top2': sum(v['rank_of_predicted'] <= 2 for k, v in out.items() if k != '_summary')}
json.dump(out, open(HERE / 'out/turns_vs_novelty.json', 'w'), indent=1)
for k, v in out.items():
    print(k, {a: b for a, b in v.items() if a != 'novelty'})

"""Probe: which stanza pairs drive Selva Negra's negative chroma Mantel (numbers only)."""
import json, re, unicodedata
from pathlib import Path
import numpy as np
HERE = Path(__file__).parent; MA = HERE.parents[1]; ROOT = MA.parents[1]
CACHE = ROOT / '.research-cache/mana-angeles'; AUD = MA / 'outputs/audio'
norm = lambda s: re.sub(r'[^a-z ]', '', ''.join(c for c in unicodedata.normalize('NFKD', s.lower()) if not unicodedata.combining(c)))
rows = json.loads((CACHE / 'stanzas.json').read_text())
E = np.load(CACHE / 'stanza_emb.npy'); idx = json.loads((CACHE / 'stanza_emb_index.json').read_text())
emb = {(i['album'], i['n'], i['stanza']): E[k] / np.linalg.norm(E[k]) for k, i in enumerate(idx)}
import sys
name = sys.argv[1]; grp = json.loads(sys.argv[2])  # stanza -> group label
st = sorted([r for r in rows if r['album'].startswith('Cuando') and norm(r['title']) == norm(name)], key=lambda r: r['stanza'])
z = np.load(AUD / f'{name}.npz'); bt = z['beat_times'].astype(float); C = z['chroma'].astype(float); S = z['ssm'].astype(float)
Cn = C / (np.linalg.norm(C, axis=0, keepdims=True) + 1e-9); Sc = Cn.T @ Cn
m = min(len(bt), Sc.shape[0], S.shape[0]); bt = bt[:m]; Sc = Sc[:m, :m]; S = S[:m, :m]
starts = [r['start'] for r in st]; ends = starts[1:] + [starts[-1] + 30]
sp = [np.flatnonzero((bt >= a) & (bt < b)) for a, b in zip(starts, ends)]
key = lambda r: r['stanza'] if r['repeat_of'] is None else r['repeat_of']
V = np.array([emb[(r['album'], r['n'], key(r))] for r in st]); T = V @ V.T
g = [grp.get(str(r['stanza']), '?') for r in st]
labs = sorted(set(g))
for M, nm in ((Sc, 'chroma'), (S, 'full')):
    print(nm)
    for a in labs:
        line = []
        for b in labs:
            vals = [M[np.ix_(sp[i], sp[j])].mean() for i in range(len(st)) for j in range(len(st)) if i < j and g[i] == a and g[j] == b] + \
                   [M[np.ix_(sp[i], sp[j])].mean() for i in range(len(st)) for j in range(len(st)) if i < j and g[i] == b and g[j] == a and a != b]
            line.append(f"{b}:{np.mean(vals):+.3f}(n{len(vals)})" if vals else f"{b}:   -   ")
        print(' ', a, ' '.join(line))
print('text sim within/between groups')
for a in labs:
    print(' ', a, ' '.join(f"{b}:{np.mean([T[i,j] for i in range(len(st)) for j in range(len(st)) if i!=j and g[i]==a and g[j]==b] or [np.nan]):.2f}" for b in labs))

"""Targeted probes (numbers only): Selva Negra leading-tone at shouts; Hundido intro/breakdown recurrence;
circular-shift null for the Mantel statistic (stanza grid rotated in time)."""
import json, re, unicodedata
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
HERE = Path(__file__).parent; MA = HERE.parents[1]; ROOT = MA.parents[1]
CACHE = ROOT / '.research-cache/mana-angeles'; AUD = MA / 'outputs/audio'
NOTES = ['C', 'C#', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'Ab', 'A', 'Bb', 'B']
norm = lambda s: re.sub(r'[^a-z ]', '', ''.join(c for c in unicodedata.normalize('NFKD', s.lower()) if not unicodedata.combining(c)))
rows = json.loads((CACHE / 'stanzas.json').read_text())
E = np.load(CACHE / 'stanza_emb.npy'); idx = json.loads((CACHE / 'stanza_emb_index.json').read_text())
emb = {(i['album'], i['n'], i['stanza']): E[k] / np.linalg.norm(E[k]) for k, i in enumerate(idx)}
summ = json.loads((AUD / 'summary.json').read_text())
out = {}
def load(name):
    z = np.load(AUD / f'{name}.npz'); bt = z['beat_times'].astype(float); C = z['chroma'].astype(float); S = z['ssm'].astype(float)
    m = min(len(bt), C.shape[1], S.shape[0]); return bt[:m], C[:, :m], S[:m, :m]
# 1. Selva Negra: pitch-class share in 6 s after each shout line vs rest of song
bt, C, S = load('Selva Negra'); P = C / C.sum(0, keepdims=True)
shouts = [95.89, 184.67, 254.01]
w = np.zeros(len(bt), bool)
for s in shouts: w |= (bt >= s - 2) & (bt < s + 6)
rng = np.random.default_rng(3)
d = {}
for pc in ('Bb', 'A', 'G', 'F#', 'D'):
    k = NOTES.index(pc); obs = P[k, w].mean() - P[k, ~w].mean()
    # null: random windows of same size placed at random onsets in vocal region
    null = []
    for _ in range(4000):
        ww = np.zeros(len(bt), bool)
        for s in rng.uniform(44, 285, 3): ww |= (bt >= s - 2) & (bt < s + 6)
        null.append(P[k, ww].mean() - P[k, ~ww].mean())
    d[pc] = {'diff': round(float(obs), 4), 'p_upper': round(float((np.sum(np.array(null) >= obs) + 1) / 4001), 4)}
out['selva_shout_pcs'] = d; print('Selva shout PC shares', d)
# 2. Hundido: intro (0-14.7) vs breakdown (254.7-266.5) vs other 12-s windows
bt, C, S = load('Hundido en Un Rincón')
blk = lambda a, b, c, e: S[np.ix_(np.flatnonzero((bt >= a) & (bt < b)), np.flatnonzero((bt >= c) & (bt < e)))].mean()
obs = blk(0, 14.7, 254.7, 266.5)
others = [blk(0, 14.7, t, t + 11.8) for t in np.arange(20, 335, 2.0)]
out['hundido_intro_breakdown'] = {'sim': round(float(obs), 3), 'rank_pct': round(float(np.mean(np.array(others) < obs)), 3), 'median_other': round(float(np.median(others)), 3)}
print('Hundido intro~breakdown', out['hundido_intro_breakdown'])
# 3. circular-shift null for Mantel (shift stanza grid by delta, wrapping inside first-lyric..end)
key = lambda r: r['stanza'] if r['repeat_of'] is None else r['repeat_of']
cs = {}
for name in summ:
    st = sorted([r for r in rows if r['album'].startswith('Cuando') and norm(r['title']) == norm(name)], key=lambda r: r['stanza'])
    bt, C, S = load(name); dur = summ[name]['duration_s']
    starts = np.array([r['start'] for r in st]); ends = np.r_[starts[1:], min(dur, starts[-1] + 30)]
    V = np.array([emb[(r['album'], r['n'], key(r))] for r in st]); T = V @ V.T; iu = np.triu_indices(len(st), 1)
    def rho_for(sh):
        lo, hi = 0.0, dur
        a = (starts + sh - lo) % (hi - lo) + lo; b = a + (ends - starts)
        A = np.full((len(st), len(st)), np.nan)
        sp = []
        for x, y in zip(a, b):
            if y <= hi: sp.append(np.flatnonzero((bt >= x) & (bt < y)))
            else: sp.append(np.flatnonzero((bt >= x) | (bt < y - (hi - lo))))
        for i in range(len(st)):
            for j in range(len(st)):
                A[i, j] = S[np.ix_(sp[i], sp[j])].mean() if len(sp[i]) and len(sp[j]) else np.nan
        t, aa = T[iu], A[iu]; ok = ~np.isnan(aa); return spearmanr(t[ok], aa[ok]).statistic
    r0 = rho_for(0.0); null = np.array([rho_for(s) for s in np.arange(10, dur - 10, 1.5)])
    cs[name] = {'rho': round(float(r0), 3), 'p_circ': round(float((np.sum(null >= r0) + 1) / (len(null) + 1)), 4), 'n_shifts': len(null)}
    print(name, cs[name])
out['circular_shift'] = cs
json.dump(out, open(HERE / 'out/probes2.json', 'w'), indent=1)

"""Stanza trajectories on the pre-registered anchor axes (anchors.json, fixed before scoring).

Score definition (fixed here, before looking at album contrasts):
  raw_k(e)  = cos(e, anchor_k)
  rel_k(e)  = raw_k(e) - mean_j raw_j(e)   (relative affinity; removes the generic "lyric-ness")
Stanzas with < 3 content tokens (vocables, '(Instrumental)') are dropped.
Song score = mean over unique stanzas (primary) and over all sung stanzas incl. repeats (secondary).
Tests (song is the unit; n = 12 / 12 / 11):
  - album contrast Ángeles - control: difference of song means, permutation of album labels
    (10k) + bootstrap CI over songs; leave-one-song-out range.
  - within-song drift: OLS slope of rel_k on stanza position scaled to [0,1]; album mean slope.
  - album arc: Spearman(track number, song score); permutation of track order.
Outputs: agents/literary/out/emb_*.csv/json (numbers only).
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[3]
CACHE = ROOT / '.research-cache/mana-angeles'; OUT = HERE / 'out'; OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(20261222)
E = np.load(CACHE / 'stanza_emb.npy'); idx = json.load(open(CACHE / 'stanza_emb_index.json'))
A = np.load(CACHE / 'anchors.npy'); AX = json.load(open(CACHE / 'anchors.json'))
st = json.load(open(CACHE / 'stanzas.json'))
TAG = {'Cuando los ángeles lloran': 'ang', '¿Dónde jugarán los niños?': 'nin', 'Falta amor': 'fal'}
VOC = set('oh uh ah ahh haaa yeah yeh hey no eh mm instrumental ay ópale'.split())

En = E / np.linalg.norm(E, axis=1, keepdims=True); An = A / np.linalg.norm(A, axis=1, keepdims=True)
raw = En @ An.T; rel = raw - raw.mean(1, keepdims=True)
key = {(r['album'], r['n'], r['stanza']): i for i, r in enumerate(idx)}
rows = []
for r in st:
    src = r['stanza'] if r['repeat_of'] is None else r['repeat_of']
    i = key.get((r['album'], r['n'], src))
    content = [t for t in r['tokens'] if t not in VOC]
    if i is None: continue
    rows.append({'tag': TAG[r['album']], 'n': r['n'], 'title': r['title'], 'stanza': r['stanza'],
                 'unique': r['repeat_of'] is None, 'content_tokens': len(content),
                 **{f'raw_{k}': raw[i, j] for j, k in enumerate(AX)}, **{f'rel_{k}': rel[i, j] for j, k in enumerate(AX)}})
D = pd.DataFrame(rows); D = D[D.content_tokens >= 3]
D['pos'] = D.groupby(['tag', 'n']).stanza.transform(lambda s: (s - s.min()) / max(s.max() - s.min(), 1))
D.to_csv(OUT / 'emb_stanza_scores.csv', index=False)   # numbers only

R = [f'rel_{k}' for k in AX]
def song_table(df):
    g = df.groupby(['tag', 'n', 'title'])
    T = g[R + [f'raw_{k}' for k in AX]].mean()
    sl = {}
    for (t, n, ti), x in g:
        x = x[x.unique]
        sl[(t, n, ti)] = {f'slope_{k}': (np.polyfit(x.pos, x[f'rel_{k}'], 1)[0] if len(x) >= 3 else np.nan) for k in AX}
    return T.join(pd.DataFrame(sl).T.rename_axis(['tag', 'n', 'title'])).reset_index()
S1 = song_table(D[D.unique]); S2 = song_table(D)
S1.round(4).to_csv(OUT / 'emb_song_scores_unique.csv', index=False)
S2.round(4).to_csv(OUT / 'emb_song_scores_with_repeats.csv', index=False)

def contrast(S, col, ctrl):
    a = S[S.tag == 'ang'][col].dropna().values; c = S[S.tag == ctrl][col].dropna().values
    obs = a.mean() - c.mean(); pool = np.r_[a, c]; na = len(a)
    perm = np.array([(lambda p: p[:na].mean() - p[na:].mean())(rng.permutation(pool)) for _ in range(10000)])
    boot = np.array([rng.choice(a, na).mean() - rng.choice(c, len(c)).mean() for _ in range(5000)])
    loo = [np.delete(a, i).mean() - c.mean() for i in range(na)]
    d = obs / np.sqrt((a.var(ddof=1) + c.var(ddof=1)) / 2)
    return {'diff': round(obs, 4), 'cohen_d': round(d, 2), 'p_perm_2s': round(((np.abs(perm) >= abs(obs)).sum() + 1) / 10001, 4),
            'ci95': [round(x, 4) for x in np.percentile(boot, [2.5, 97.5])], 'loo_range': [round(min(loo), 4), round(max(loo), 4)]}

res = {}
for name, S in [('unique', S1), ('with_repeats', S2)]:
    res[name] = {}
    for k in AX:
        for col in (f'rel_{k}', f'slope_{k}'):
            res[name][col] = {ctrl: contrast(S, col, ctrl) for ctrl in ('nin', 'fal')}
            res[name][col]['means'] = S.groupby('tag')[col].mean().round(4).to_dict()
    # album arc across track order
    arc = {}
    for t, x in S.groupby('tag'):
        x = x.sort_values('n'); arc[t] = {}
        for k in AX:
            rho = spearmanr(x.n, x[f'rel_{k}']).statistic
            null = np.array([spearmanr(rng.permutation(x.n.values), x[f'rel_{k}']).statistic for _ in range(5000)])
            arc[t][k] = {'rho': round(rho, 3), 'p_perm': round(((np.abs(null) >= abs(rho)).sum() + 1) / 5001, 4)}
        # lag-1 autocorrelation of the dominant axis per track (do neighbouring tracks resemble each other?)
        M = x[R].values; sims = [np.corrcoef(M[i], M[i + 1])[0, 1] for i in range(len(M) - 1)]
        null = []
        for _ in range(5000):
            P = M[rng.permutation(len(M))]; null.append(np.mean([np.corrcoef(P[i], P[i + 1])[0, 1] for i in range(len(P) - 1)]))
        arc[t]['adjacent_profile_corr'] = {'obs': round(float(np.mean(sims)), 3), 'p_perm_gt': round(((np.array(null) >= np.mean(sims)).sum() + 1) / 5001, 4)}
    res[name]['album_arc'] = arc
json.dump(res, open(OUT / 'emb_results.json', 'w'), ensure_ascii=False, indent=1, default=float)
pd.set_option('display.width', 250)
print(S1[S1.tag == 'ang'][['n', 'title'] + R + [f'slope_{k}' for k in AX]].round(3).to_string(index=False))
print(S1.groupby('tag')[R + [f'slope_{k}' for k in AX]].mean().round(3))
for k in AX:
    print(k, res['unique'][f'rel_{k}']['nin'], res['unique'][f'rel_{k}']['fal'])
print('slopes', {k: (res['unique'][f'slope_{k}']['nin']['p_perm_2s'], res['unique'][f'slope_{k}']['fal']['p_perm_2s']) for k in AX})
print(json.dumps(res['unique']['album_arc'], indent=0))
print('with repeats', {k: (res['with_repeats'][f'rel_{k}']['nin']['diff'], res['with_repeats'][f'rel_{k}']['nin']['p_perm_2s'], res['with_repeats'][f'rel_{k}']['fal']['p_perm_2s']) for k in AX})

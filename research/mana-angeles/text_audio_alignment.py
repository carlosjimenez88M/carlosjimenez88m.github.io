"""Does the lyric structure of a song mirror its musical structure?

For each locally available track: every stanza (repeats included) gets a time
span from the synced lyrics; text similarity = cosine of OpenAI embeddings
(repeats share their original's vector); audio similarity = mean of the
beat-level self-similarity block between the two spans. Mantel test (Spearman)
with stanza-label permutations, plus a list of the most divergent pairs:
music repeats while the text moves on, and the reverse.
"""
import json, re, unicodedata
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]; CACHE = ROOT / '.research-cache/mana-angeles'
OUT = Path(__file__).parent / 'outputs'; AUD = OUT / 'audio'
rng = np.random.default_rng(7)
norm = lambda s: re.sub(r'[^a-z ]', '', ''.join(c for c in unicodedata.normalize('NFKD', s.lower()) if not unicodedata.combining(c)))

rows = json.loads((CACHE / 'stanzas.json').read_text())
E = np.load(CACHE / 'stanza_emb.npy'); idx = json.loads((CACHE / 'stanza_emb_index.json').read_text())
emb = {(i['album'], i['n'], i['stanza']): E[k] / np.linalg.norm(E[k]) for k, i in enumerate(idx)}
summ = json.loads((AUD / 'summary.json').read_text())

res = {}
for name in summ:
    st = [r for r in rows if r['album'].startswith('Cuando') and norm(r['title']) == norm(name)]
    st.sort(key=lambda r: r['stanza'])
    z = np.load(AUD / f'{name}.npz'); bt = z['beat_times'].astype(float); S = z['ssm'].astype(float)
    dur = summ[name]['duration_s']
    starts = [r['start'] for r in st]; ends = starts[1:] + [min(dur, starts[-1] + 30)]
    spans = [np.flatnonzero((bt >= a) & (bt < b)) for a, b in zip(starts, ends)]
    V = np.array([emb[(r['album'], r['n'], r['stanza'] if r['repeat_of'] is None else r['repeat_of'])] for r in st])
    T = V @ V.T
    n = len(st); A = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            A[i, j] = S[np.ix_(spans[i], spans[j])].mean() if len(spans[i]) and len(spans[j]) else np.nan
    iu = np.triu_indices(n, 1); t, a = T[iu], A[iu]; ok = ~np.isnan(a)
    rho = spearmanr(t[ok], a[ok]).statistic
    null = []
    for _ in range(5000):
        p = rng.permutation(n); Ap = A[np.ix_(p, p)][iu]; m = ~np.isnan(Ap)
        null.append(spearmanr(t[m], Ap[m]).statistic)
    pval = (np.sum(np.array(null) >= rho) + 1) / 5001
    # divergence: rank-standardised difference (audio-similar but text-different = "music loops, text moves")
    rt = np.argsort(np.argsort(t)) / len(t); ra = np.argsort(np.argsort(a)) / len(a)
    d = ra - rt
    order = np.argsort(d)
    pairs = lambda ks: [{'a': int(iu[0][k]), 'b': int(iu[1][k]), 't_a': starts[iu[0][k]], 't_b': starts[iu[1][k]],
                         'text_sim': round(float(t[k]), 3), 'audio_sim': round(float(a[k]), 3),
                         'repeat_a': st[iu[0][k]]['repeat_of'], 'repeat_b': st[iu[1][k]]['repeat_of']} for k in ks]
    res[name] = {'stanzas': n, 'mantel_rho': round(float(rho), 3), 'p': round(float(pval), 4),
                 'music_loops_text_moves': pairs(order[::-1][:4]), 'text_repeats_music_changes': pairs(order[:4])}
    np.savez_compressed(OUT / f'align_{norm(name).replace(" ", "_")}.npz', text=T, audio=A, starts=np.array(starts))
    print(f"{name:28s} stanzas={n:2d} rho={rho:+.3f} p={pval:.4f}")
json.dump(res, open(OUT / 'text_audio_alignment.json', 'w'), ensure_ascii=False, indent=1)

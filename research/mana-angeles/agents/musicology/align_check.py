"""Is the text-audio Mantel result compositional or an artefact of span definition?

Variants per song (Spearman Mantel, label-permutation p, 5000 perms):
  base      : spans = start -> next start (as in text_audio_alignment.py)
  capped    : spans capped at n_lines * L s (L = per-song median s/line from tight stanzas)
  chroma    : base spans, harmony-only SSM (cosine of beat chroma)
  no_ident  : base, excluding pairs with identical text (repeat_of links)
Also: span diagnostics, SSM loopness (mean similarity at lags 8/16/32 beats),
variance of audio block-similarity A, share of repeated stanzas.
Writes out/align_check.json (numbers only).
"""
import json, re, unicodedata
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).parent; MA = HERE.parents[1]; ROOT = MA.parents[1]
AUD = MA / 'outputs/audio'; CACHE = ROOT / '.research-cache/mana-angeles'
rng = np.random.default_rng(11)
norm = lambda s: re.sub(r'[^a-z ]', '', ''.join(c for c in unicodedata.normalize('NFKD', s.lower()) if not unicodedata.combining(c)))
rows = json.loads((CACHE / 'stanzas.json').read_text())
E = np.load(CACHE / 'stanza_emb.npy'); idx = json.loads((CACHE / 'stanza_emb_index.json').read_text())
emb = {(i['album'], i['n'], i['stanza']): E[k] / np.linalg.norm(E[k]) for k, i in enumerate(idx)}
summ = json.loads((AUD / 'summary.json').read_text())

def mantel(T, A, mask=None, B=5000):
    n = len(T); iu = np.triu_indices(n, 1)
    keep = np.ones(len(iu[0]), bool) if mask is None else mask[iu]
    t = T[iu]; a = A[iu]; ok = keep & ~np.isnan(a)
    rho = spearmanr(t[ok], a[ok]).statistic
    null = []
    for _ in range(B):
        p = rng.permutation(n); ap = A[np.ix_(p, p)][iu]; m = keep & ~np.isnan(ap)
        null.append(spearmanr(t[m], ap[m]).statistic)
    return round(float(rho), 3), round(float((np.sum(np.array(null) >= rho) + 1) / (B + 1)), 4)

def block(S, spans):
    n = len(spans); A = np.full((n, n), np.nan)
    for i in range(n):
        for j in range(n):
            if len(spans[i]) and len(spans[j]): A[i, j] = S[np.ix_(spans[i], spans[j])].mean()
    return A

out = {}
for name in summ:
    st = sorted([r for r in rows if r['album'].startswith('Cuando') and norm(r['title']) == norm(name)], key=lambda r: r['stanza'])
    z = np.load(AUD / f'{name}.npz'); bt = z['beat_times'].astype(float); S = z['ssm'].astype(float)
    C = z['chroma'].astype(float); Cn = C / (np.linalg.norm(C, axis=0, keepdims=True) + 1e-9); Sc = Cn.T @ Cn
    m = min(len(bt), S.shape[0], Sc.shape[0]); bt, S, Sc = bt[:m], S[:m, :m], Sc[:m, :m]
    dur = summ[name]['duration_s']
    starts = np.array([r['start'] for r in st]); ends = np.r_[starts[1:], min(dur, starts[-1] + 30)]
    nl = np.array([r['n_lines'] for r in st]); gap = ends - starts
    spl = gap / nl; L = float(np.median(spl[spl < np.percentile(spl, 60)]))
    cap_end = np.minimum(ends, starts + nl * L * 1.15)
    sp = lambda e: [np.flatnonzero((bt >= a) & (bt < b)) for a, b in zip(starts, e)]
    key = lambda r: r['stanza'] if r['repeat_of'] is None else r['repeat_of']
    V = np.array([emb[(r['album'], r['n'], key(r))] for r in st]); T = V @ V.T
    ident = np.array([[key(a) == key(b) for b in st] for a in st])
    A = block(S, sp(ends)); Acap = block(S, sp(cap_end)); Ach = block(Sc, sp(ends))
    # loopness: mean SSM along diagonals at lag k beats
    loop = {k: round(float(np.mean(np.diag(S, k))), 3) for k in (8, 16, 32, 64)}
    # time NOT covered by any lyric (instrumental share) inside capped vs base spans
    first = starts[0]
    out[name] = {
        'n_stanzas': len(st), 'repeat_share': round(float(np.mean([r['repeat_of'] is not None for r in st])), 2),
        'text_ident_pairs': int(np.triu(ident, 1).sum()),
        'sec_per_line_L': round(L, 2), 'intro_before_first_lyric_s': round(float(first), 1),
        'base_span_s': gap.round(1).tolist(), 'capped_span_s': (cap_end - starts).round(1).tolist(),
        'excess_s_total': round(float((ends - cap_end).sum()), 1), 'excess_share_of_song': round(float((ends - cap_end).sum() / dur), 2),
        'A_sd': round(float(np.nanstd(A[np.triu_indices(len(st), 1)])), 3),
        'T_sd': round(float(np.std(T[np.triu_indices(len(st), 1)])), 3),
        'loopness': loop,
        'mantel_base': mantel(T, A), 'mantel_capped': mantel(T, Acap), 'mantel_chroma': mantel(T, Ach),
        'mantel_no_ident': mantel(T, A, ~ident),
        'mantel_capped_chroma': mantel(T, block(Sc, sp(cap_end))),
    }
    print(name, json.dumps({k: v for k, v in out[name].items() if 'span_s' not in k}))
json.dump(out, open(HERE / 'out/align_check.json', 'w'), indent=1)

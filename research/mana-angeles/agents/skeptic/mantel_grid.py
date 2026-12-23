"""Skeptic: forking-path grid for stanza-level text-audio Mantel.
features {mix (stats/original SSM), chroma-only (musicology)} x spans {base, capped (musicology rule)}
x pairs {ALL, NOREP}; null = circular time shift of the audio SSM (|tau|>=16 beats), one-sided upper
and lower. Numbers only -> out/mantel_grid.json."""
import json, re, unicodedata
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
H = Path(__file__).resolve().parent; PROJ = H.parents[1]; ROOT = PROJ.parents[1]
CACHE = ROOT / '.research-cache/mana-angeles'; AUD = PROJ / 'outputs/audio'
nrm = lambda s: re.sub(r'[^a-z ]', '', ''.join(c for c in unicodedata.normalize('NFKD', s.lower()) if not unicodedata.combining(c)))
rows = json.loads((CACHE / 'stanzas.json').read_text()); summ = json.loads((AUD / 'summary.json').read_text())
def blocks(S, spans):
    n = len(spans); A = np.full((n, n), np.nan)
    for i in range(n):
        for j in range(i + 1, n):
            if len(spans[i]) and len(spans[j]): A[i, j] = S[np.ix_(spans[i], spans[j])].mean()
    return A
def rho(T, A, M):
    t, a = T[M], A[M]; ok = ~np.isnan(a); return spearmanr(t[ok], a[ok]).statistic
res = {}
for name in summ:
    st = sorted([r for r in rows if r['album'].startswith('Cuando') and nrm(r['title']) == nrm(name)], key=lambda r: r['stanza'])
    T = np.load(PROJ / f'outputs/align_{nrm(name).replace(" ", "_")}.npz')['text']
    au = np.load(AUD / f'{name}.npz'); bt = au['beat_times'].astype(float); S = au['ssm'].astype(float)
    C = au['chroma'].astype(float); Cn = C / (np.linalg.norm(C, axis=0, keepdims=True) + 1e-9); Sc = Cn.T @ Cn
    m = min(len(bt), S.shape[0], Sc.shape[0]); bt, S, Sc = bt[:m], S[:m, :m], Sc[:m, :m]
    dur = summ[name]['duration_s']; starts = np.array([r['start'] for r in st]); ends = np.r_[starts[1:], min(dur, starts[-1] + 30)]
    nl = np.array([r['n_lines'] for r in st]); spl = (ends - starts) / nl; L = float(np.median(spl[spl < np.percentile(spl, 60)]))
    cap = np.minimum(ends, starts + nl * L * 1.15)
    sp = lambda e: [np.flatnonzero((bt >= a) & (bt < b)) for a, b in zip(starts, e)]
    n = len(st); orig = np.array([r['stanza'] if r['repeat_of'] is None else r['repeat_of'] for r in st])
    U = np.zeros((n, n), bool); U[np.triu_indices(n, 1)] = True
    masks = {'ALL': U, 'NOREP': U & (orig[:, None] != orig[None, :])}
    shifts = [s for s in range(0, m, 2) if min(s, m - s) >= 16]
    out = {}
    for fn, SS in (('mix', S), ('chroma', Sc)):
        for spn, e in (('base', ends), ('capped', cap)):
            spans = sp(e); A = blocks(SS, spans)
            nulls = [blocks(np.roll(np.roll(SS, -s, 0), -s, 1), spans) for s in shifts]
            for pn, M in masks.items():
                r0 = rho(T, A, M); nt = np.array([rho(T, An, M) for An in nulls])
                out[f'{fn}|{spn}|{pn}'] = {'rho': round(float(r0), 3), 'p_up': round(float(((nt >= r0).sum() + 1) / (len(nt) + 1)), 4),
                                           'p_low': round(float(((nt <= r0).sum() + 1) / (len(nt) + 1)), 4)}
    res[name] = out; print(name, json.dumps(out))
json.dump(res, open(H / 'out/mantel_grid.json', 'w'), indent=1)

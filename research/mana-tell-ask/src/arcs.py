"""Movimiento dentro de la canción. Cada estadístico se compara con el mismo conjunto de bloques en otro orden (nulo de permutación).

deriva     r de Pearson entre separación |i-j| y distancia: >0 si la canción se aleja de donde estaba
paso       distancia media entre vecinos menos distancia media de todos los pares: <0 si los vecinos se parecen más
cierre     distancia primero-último menos distancia media: <0 si vuelve al principio
ini, fin   distancia media del primer (último) bloque al resto menos la media: >0 si queda aparte
La longitud se controla (a) porque permutar conserva los bloques y (b) restando de cada distancia lo que predicen los tamaños de los dos bloques.
"""
import sys, json, itertools, math
sys.path.insert(0, 'src')
import numpy as np, pandas as pd
import corpus as C, features as F
from embed import h, VIEWS, SEGS
STATS = ['deriva', 'paso', 'cierre', 'ini', 'fin']
def tfidf_space(songs, ud):
    """idf sobre canciones: el mismo lema en muchas canciones pesa menos."""
    df = {}; 
    for s in songs.values():
        for x in {F.lemma(w) for l in s['lines'] if not l['vocal'] for w in ud[l['text']] if w['u'] in F.CONT}: df[x] = df.get(x, 0) + 1
    V = {x: i for i, x in enumerate(sorted(df))}; idf = np.array([math.log((1 + len(songs)) / (1 + df[x])) + 1 for x in sorted(df)]); return V, idf
def get_blocks(x, view, seg):
    if seg == 'linea': return [dict(text=l['text'], idx=[l['i']], n=l['n'], coro=float(l['coro']), t=l['t']) for l in C.view(x['lines'], view) if l['n'] >= 3]
    return C.blocks(x['lines'], view, seg)
def vectors(songs, ud, emb, model, view, seg, tf=None, center=True):
    out = {}
    if model == 'tfidf':
        V, idf = tf
        for s, x in songs.items():
            B = get_blocks(x, view, seg)
            if not B: continue
            byi = {l['i']: l for l in x['lines']}; M = np.zeros((len(B), len(V)))
            for k, b in enumerate(B):
                for i in b['idx']:
                    for w in ud[byi[i]['text']]:
                        if w['u'] in F.CONT: M[k, V[F.lemma(w)]] += 1
            M = np.log1p(M) * idf; n = np.linalg.norm(M, axis=1, keepdims=True); out[s] = (M / np.where(n == 0, 1, n), B)
        return out
    E = emb[model]
    for s, x in songs.items():
        B = get_blocks(x, view, seg)
        if B: out[s] = (np.stack([E[h(b['text'])] for b in B]).astype(float), B)
    if center:
        mu = np.concatenate([np.unique(X, axis=0).mean(0, keepdims=True) for X, _ in out.values()]).mean(0)      # media de medias por canción
        out = {s: ((lambda Z: Z / np.linalg.norm(Z, axis=1, keepdims=True))(X - mu), B) for s, (X, B) in out.items()}
    return out
def dist(X): return 1 - X @ X.T
def residual(vec):
    """Quita a cada distancia lo que predicen las longitudes de los dos bloques (regresión común a todas las canciones, con intercepto por canción)."""
    rows = []
    for s, (X, B) in vec.items():
        T = len(B)
        if T < 3: continue
        D = dist(X); ln = np.log([b['n'] for b in B]); i, j = np.triu_indices(T, 1); y = D[i, j]; a, b_ = ln[i] + ln[j], abs(ln[i] - ln[j])
        rows.append((s, D, i, j, y - y.mean(), a - a.mean(), b_ - b_.mean(), a, b_, y.mean()))
    if not rows: return {}
    Y, A = np.concatenate([r[4] for r in rows]), np.c_[np.concatenate([r[5] for r in rows]), np.concatenate([r[6] for r in rows])]
    beta = np.linalg.lstsq(A, Y, rcond=None)[0]; out = {}
    for s, D, i, j, y, a0, b0, a, b_, m in rows:
        R = np.zeros_like(D); R[i, j] = y - np.c_[a0, b0] @ beta; out[s] = R + R.T
    return out
def stats(D, P):
    """D matriz TxT (media de pares = 0 tras residual); P permutaciones (BxT). Devuelve B x len(STATS)."""
    T = D.shape[0]; i, j = np.triu_indices(T, 1); lag = (j - i).astype(float); lag -= lag.mean(); m = D[i, j].mean()
    V = D[P[:, i], P[:, j]]; Vc = V - m; sd = np.sqrt((Vc ** 2).sum(1)); 
    der = (Vc @ lag) / np.where(sd == 0, 1, sd) / np.sqrt((lag ** 2).sum()); paso = D[P[:, :-1], P[:, 1:]].mean(1) - m
    cie = D[P[:, 0], P[:, -1]] - m; row = D.sum(1) / (T - 1); return np.c_[der, paso, cie, row[P[:, 0]] - m, row[P[:, -1]] - m]
def perms(T, B, rng):
    if math.factorial(T) <= B: return np.array(list(itertools.permutations(range(T))))
    return np.argsort(rng.random((B, T)), axis=1)
def run(vec, B=5000, seed=1, minT=4):
    """Por canción: observado, z y p; y prueba global: media de z frente a la misma media bajo permutación independiente."""
    rng = np.random.default_rng(seed); R = residual(vec); rows = []; Z0 = np.zeros((B, len(STATS))); n = 0
    for s, D in R.items():
        T = len(D)
        if T < minT: continue
        S = stats(D, perms(T, B, rng)); o = stats(D, np.arange(T)[None])[0]; mu, sd = S.mean(0), S.std(0); sd = np.where(sd == 0, 1, sd)
        z = (o - mu) / sd; ge = (np.abs(S - mu) >= np.abs(o - mu) - 1e-12).mean(0)
        rows.append(dict(song=s, T=T, **{k: v for k, v in zip(STATS, o)}, **{'z_' + k: v for k, v in zip(STATS, z)}, **{'p_' + k: v for k, v in zip(STATS, ge)}))
        Z0 += ((S - mu) / sd)[rng.integers(0, len(S), B)]; n += 1
    d = pd.DataFrame(rows); obs = d[['z_' + k for k in STATS]].mean().to_numpy(); Z0 /= n
    p = ((np.abs(Z0) >= np.abs(obs)).sum(0) + 1) / (B + 1)
    return d, dict(n=n, **{k: (round(float(o), 3), round(float(q), 4)) for k, o, q in zip(STATS, obs, p)})
def load(base, src):
    songs = C.load(src); ud = json.load(open(base + '/ud.json')); emb = {m: dict(np.load(f'{base}/emb_{m}.npz')) for m in ('bge', 'e5', 'qwen', 'minilm')}; return songs, ud, emb
if __name__ == '__main__':
    songs, ud, emb = load('private/base', 'private/base/lyrics.json'); tf = tfidf_space(songs, ud); res = {}
    for v in ('cantada', 'sinrep', 'versos'):
        for g in SEGS:
            for m in ('bge', 'e5', 'qwen', 'minilm', 'tfidf'):
                d, r = run(vectors(songs, ud, emb, m, v, g, tf)); res[f'{v}|{g}|{m}'] = r
                print(f"{v:8s} {g:8s} {m:7s} n={r['n']:2d} " + ' '.join(f"{k} {r[k][0]:+.2f} p{r[k][1]:.3f}" for k in STATS), flush=True)
    json.dump(res, open('out/explora_arcos.json', 'w'), indent=1)

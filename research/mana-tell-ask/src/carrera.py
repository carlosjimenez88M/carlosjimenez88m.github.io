"""Arco del disco y de la carrera, ejes semánticos y posición de los motivos.
Uso: carrera.py <salida.json> <carpeta> [<carpeta> ...]      cada carpeta: lyrics.json, ud.json, emb_*.npz

Elecciones hechas mirando solo 1990, 1992 y 1995. Las anclas de los ejes se escribieron después de leer las letras
de 1997-2015 y antes de medir nada en ellas.

Disco     arcs.run con el disco como «canción» y cada pista como bloque: el nulo es otro orden de las mismas pistas
Carrera   ¿difieren los discos? R2 permutando canciones entre discos. ¿Se alejan con los años? r entre años y
          distancia de centroides, permutando el orden de los discos (exacto hasta 8 discos)
Canción   pendiente de cada eje, persona y motivo a lo largo de los bloques. Bajo permutación del orden Var(r) = 1/(T-1),
          así que z = r * sqrt(T-1) tiene varianza 1 y la media de z sobre n canciones se compara con N(0, 1/n)
"""
import itertools, json, os, sys
sys.path.insert(0, 'src')
import numpy as np, pandas as pd
from scipy import stats as st
import arcs as A, corpus as C, embed as M, features as F, lexicon as X, tiempos as TV
from axes_anchors import EJES

DENSE, SEED, B = ('bge', 'e5', 'qwen'), 20261229, 5000
ALL = DENSE + ('minilm',)
AUC_MIN = .80
CAMPOS, _vistas = {}, set()
for _k, _v in X.MOTIVOS.items():          # cada palabra cuenta en un solo campo; si no, dos campos se asocian por compartirla
    CAMPOS[_k] = _v - _vistas
    _vistas |= _v


def load_all(dirs):
    S, U, E = {}, {}, {}
    for d in dirs:
        s, u, e = A.load(d, f'{d}/lyrics.json')
        S.update(s)
        U.update(u)
        for m in e: E.setdefault(m, {}).update(e[m])
    return S, U, E


def unit(Z):
    n = np.linalg.norm(Z, axis=1, keepdims=True)
    return Z / np.where(n == 0, 1, n)


def bh(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    q = np.empty_like(p)
    q[o] = np.minimum.accumulate((p[o] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    return np.minimum(q, 1)


def campos(words):
    w = {F.lemma(x) for x in words} | {x['t'].lower() for x in words}
    return {k for k, v in CAMPOS.items() if w & v}


def axes():
    """Eje = media de anclas positivas menos media de negativas. Validación: AUC de una mitad de las anclas en el eje de la otra."""
    os.makedirs('private/ejes', exist_ok=True)
    T = {M.h(t): t for e in EJES.values() for p in e.values() for t in p}
    V, ax, val = {m: M.encode(T, m, 'private/ejes') for m in ALL}, {}, {}
    for m in ALL:
        for e, d in EJES.items():
            P, N = (np.stack([V[m][M.h(t)] for t in d[k]]).astype(float) for k in ('pos', 'neg'))
            auc = []
            for a, b in ((0, 1), (1, 0)):
                w = P[a::2].mean(0) - N[a::2].mean(0)
                auc.append(np.mean([p @ w > n @ w for p in P[b::2] for n in N[b::2]]))
            w = P.mean(0) - N.mean(0)
            ax[m, e], val[f'{e}|{m}'] = w / np.linalg.norm(w), round(float(np.mean(auc)), 3)
    ax = {k: v for k, v in ax.items() if val[f'{k[1]}|{k[0]}'] >= AUC_MIN}          # un modelo que no separa las anclas no opina sobre ese eje
    cos = {f'{a}~{b}|{m}': round(float(ax[m, a] @ ax[m, b]), 2) for a, b in itertools.combinations(EJES, 2) for m in ALL if (m, a) in ax and (m, b) in ax}
    return ax, val, cos


def song_vectors(S, U, E, view='sinrep'):
    songs, out = sorted(S), {}
    for m in ALL:
        Z = np.stack([E[m][M.h('\n'.join(l['text'] for l in C.view(S[s]['lines'], view)))] for s in songs]).astype(float)
        out[m] = unit(Z - Z.mean(0))
    V, idf = A.tfidf_space(S, U)
    Z = np.zeros((len(songs), len(V)))
    for k, s in enumerate(songs):
        for l in C.view(S[s]['lines'], view):
            for w in U[l['text']]:
                if w['u'] in F.CONT: Z[k, V[F.lemma(w)]] += 1
    Z = np.log1p(Z) * idf
    out['tfidf'] = unit(Z - Z.mean(0))
    return songs, out


def zr(x):
    """r entre un rasgo y la posición, tipificada bajo permutación del orden. NaN si el rasgo no varía."""
    T = len(x)
    x, t = x - x.mean(), np.arange(T) - (T - 1) / 2
    s = np.linalg.norm(x)
    return np.nan if s < 1e-9 else float(x @ t / s / np.linalg.norm(t) * np.sqrt(T - 1))


def media_z(z):
    z = np.array([v for v in z if np.isfinite(v)])
    m = z.mean() if len(z) else np.nan
    return dict(n=len(z), z=round(float(m), 3), p=round(float(2 * st.norm.sf(abs(m) * len(z) ** .5)), 4))


def tendencia(y, yr):
    """Spearman entre año y valor medio del disco; p exacta permutando los discos (dos colas)."""
    a, b = st.rankdata(yr) - (len(yr) + 1) / 2, st.rankdata(y) - (len(y) + 1) / 2
    P = np.array(list(itertools.permutations(range(len(y)))))
    q = b[P] @ a
    return dict(rho=round(float(st.spearmanr(yr, y)[0]), 3), p=round(float((abs(q) >= abs(a @ b) - 1e-9).mean()), 4))


def discos(S, U, E, ax):
    songs, V = song_vectors(S, U, E)
    tag = np.array([s[:3] for s in songs])
    tags = sorted({s[:3] for s in songs}, key=C.YEAR.get)
    yr, na, N = np.array([C.YEAR[a] for a in tags]), len(tags), len(songs)
    rng = np.random.default_rng(SEED)
    W = np.array([sum(l['n'] for l in C.view(S[s]['lines'], 'sinrep')) for s in songs])
    R = dict(canciones={a: int((tag == a).sum()) for a in tags}, orden={}, discos={}, ejes={}, persona={}, pista={}, tendencia={}, contra_1995={})
    for m, Z in V.items():
        d, r = A.run({a: (Z[tag == a], [dict(n=int(w)) for w in W[tag == a]]) for a in tags}, seed=SEED)
        R['orden'][m] = dict(deriva=r['deriva'], paso=r['paso'], cierre=r['cierre'],
                             por_disco={x.song: [round(x.z_deriva, 2), round(x.z_paso, 2)] for x in d.itertuples()})
        D2 = 2 * (1 - Z @ Z.T)
        def r2(t): return 1 - sum(D2[np.ix_(t == k, t == k)].sum() / (t == k).sum() for k in tags) / (D2.sum() / N)
        o, q = r2(tag), np.array([r2(rng.permutation(tag)) for _ in range(2000)])
        e = dict(R2=round(float(o), 4), esperado=round(float(q.mean()), 4), p=round(float((q >= o - 1e-12).sum() + 1) / 2001, 4))
        if na >= 5:
            K = unit(np.stack([Z[tag == k].mean(0) for k in tags]))
            i, j = np.triu_indices(na, 1)
            y = (1 - K @ K.T)[i, j]
            f = lambda o_: np.corrcoef(abs(yr[o_][i] - yr[o_][j]), y)[0, 1]
            v = np.array([f(np.array(p)) for p in itertools.permutations(range(na))])
            e.update(r_anios=round(float(f(np.arange(na))), 3), p_anios=round(float((v >= f(np.arange(na)) - 1e-12).mean()), 4))
        R['discos'][m] = e
    Q = F.lines(S, U)
    P = Q[~Q.rep].groupby('song').apply(F.person, include_groups=False).loc[songs]
    val = {k: P[k].to_numpy() for k in ('tu', 'yo', 'nos', 'el')}
    val.update({'eje_' + e: np.mean([st.zscore(V[m] @ ax[m, e]) for m in DENSE if (m, e) in ax], axis=0) for e in EJES})
    N = pd.DataFrame([pd.DataFrame([TV.cuenta(U[l['text']]) for l in C.view(S[s]['lines'], 'sinrep')]).sum() for s in songs])
    val.update({k: (N[k] / N.verbos).to_numpy() for k in ('pasado', 'adelante')})
    for k, v in val.items():
        md = {a: round(float(np.nanmean(v[tag == a])), 3) for a in tags}
        R['ejes' if k.startswith('eje') else 'persona'][k] = md
        R['pista'][k] = media_z([zr(st.rankdata(v[tag == a])) for a in tags])
        if na >= 5: R['tendencia'][k] = tendencia([md[a] for a in tags], yr)
        i95, v_ = tag == 'ang', np.nan_to_num(v, nan=float(np.nanmean(v)))                # ¿es 1995 el punto más alto? canción a canción, una cola
        o = v_[i95].mean() - v_[~i95].mean()
        q = np.array([(lambda w: w[i95].mean() - w[~i95].mean())(rng.permutation(v_)) for _ in range(10000)])
        R['contra_1995'][k] = dict(n=[int(i95.sum()), int((~i95).sum())], a1995=round(float(v_[i95].mean()), 3), resto=round(float(v_[~i95].mean()), 3), p_mayor=round(float(((q >= o - 1e-12).sum() + 1) / 10001), 4))
    return R


def bloques(S, U, E, ax, view, seg):
    """Por canción con 4 bloques o más: rasgos por bloque y matriz bloque x campo."""
    vec = {m: A.vectors(S, U, E, m, view, seg) for m in ALL}
    D = F.lines(S, U).set_index(['song', 'i'])
    G, K, LN = {}, {}, {}
    for s in sorted(vec['bge']):
        BL = vec['bge'][s][1]
        if len(BL) < 4: continue
        txt = {l['i']: l['text'] for l in S[s]['lines']}
        g = [D.loc[[(s, i) for i in b['idx']]] for b in BL]
        f = {f'{e}|{m}': vec[m][s][0] @ ax[m, e] for m, e in ax}
        n = np.array([x[['p1', 'pp', 'p2', 'p3']].to_numpy().sum() for x in g], float)
        for k, c, den in (('yo', 'p1', n), ('tu', 'p2', n), ('el', 'p3', n)):
            x = np.array([y[c].sum() for y in g], float)
            r = np.divide(x, den, out=np.full(len(x), np.nan), where=den > 0)
            f[k] = np.where(np.isnan(r), np.nanmean(r) if np.isfinite(r).any() else 0, r)      # bloque sin marcas: media de la canción
        f['pregunta'] = np.array([y.preg.mean() for y in g], float)
        G[s], LN[s] = f, np.log([b['n'] for b in BL])
        K[s] = np.array([[c in set().union(*(campos(U[txt[i]]) for i in b['idx'])) for c in CAMPOS] for b in BL], float)
    for k in [f'{e}|{m}' for m, e in ax] + list(range(len(CAMPOS))):  # descuenta la longitud del bloque, con intercepto por canción
        col = (lambda s: K[s][:, k]) if isinstance(k, int) else (lambda s: G[s][k])
        x, l = (np.concatenate([v - v.mean() for v in w]) for w in ([col(s) for s in G], [LN[s] for s in G]))
        beta = x @ l / (l @ l)
        for s in G:
            v = col(s) - beta * LN[s] if np.ptp(col(s)) > 0 else np.zeros(len(LN[s]))      # campo ausente o constante: no cuenta
            G[s][f'campo_{list(CAMPOS)[k]}' if isinstance(k, int) else k] = v
    return G, K


def pendientes(G, K):
    R = {}
    for e in EJES:
        ms = [m for m in ALL if f'{e}|{m}' in next(iter(G.values()))]
        for m in ms: R[f'{e}|{m}'] = media_z([zr(G[s][f'{e}|{m}']) for s in G])
        u = lambda x: (x - x.mean()) / max(np.linalg.norm(x - x.mean()), 1e-9)
        R[e] = media_z([zr(sum(u(G[s][f'{e}|{m}']) for m in ms if m in DENSE)) for s in G])
    for k in ('yo', 'tu', 'el', 'pregunta'): R[k] = media_z([zr(G[s][k]) for s in G])
    for k in CAMPOS: R['campo_' + k] = media_z([zr(G[s]['campo_' + k]) for s in G])
    for fam in (list(EJES), ['yo', 'tu', 'el', 'pregunta'], ['campo_' + k for k in CAMPOS]):
        for k, q in zip(fam, bh([1 if np.isnan(R[k]['p']) else R[k]['p'] for k in fam])): R[k]['q'] = round(float(q), 4)
    return R


def precedencia(K, min_songs=8):
    """¿Qué campo aparece antes que otro? Diferencia media de posición (0-1) en canciones con ambos; nulo: otro orden de los bloques."""
    rng = np.random.default_rng(SEED)
    c = len(CAMPOS)
    obs, nul, n = np.zeros((c, c)), np.zeros((B, c, c)), np.zeros((c, c))
    for M_ in K.values():
        T, k = len(M_), M_.sum(0)
        ok = (k > 0) & (k < T)
        pos = np.arange(T) / (T - 1)
        both = np.outer(ok, ok)
        f = lambda p: (lambda a: a[..., :, None] - a[..., None, :])(p @ M_ / np.where(k == 0, 1, k)) * both
        obs += f(pos)
        nul += f(pos[np.argsort(rng.random((B, T)), axis=1)])
        n += both
    ks, R = list(CAMPOS), []
    for i, j in itertools.combinations(range(c), 2):
        if n[i, j] < min_songs: continue
        a, b = (i, j) if obs[i, j] <= 0 else (j, i)
        R.append(dict(antes=ks[a], despues=ks[b], n=int(n[i, j]), dif=round(float(abs(obs[i, j]) / n[i, j]), 3),
                      p=float(((abs(nul[:, i, j]) >= abs(obs[i, j]) - 1e-12).sum() + 1) / (B + 1))))
    for r, q in zip(R, bh([r['p'] for r in R])): r['p'], r['q'] = round(r['p'], 4), round(float(q), 4)
    return sorted(R, key=lambda r: r['p'])


if __name__ == '__main__':
    out, dirs = sys.argv[1], sys.argv[2:]
    S, U, E = load_all(dirs)
    ax, val, cos = axes()
    R = dict(n=len(S), validacion_ejes=val, coseno_ejes=cos, **discos(S, U, E, ax), cancion={})
    for v, g in (('sinrep', 'win4'), ('sinrep', 'estrofa'), ('sinrep', 'pausa'), ('versos', 'win4')):
        G, K = bloques(S, U, E, ax, v, g)
        R['cancion'][f'{v}|{g}'] = pendientes(G, K)
        if (v, g) == ('sinrep', 'win4'): R['precedencia'] = precedencia(K)
    json.dump(R, open(out, 'w'), ensure_ascii=False, indent=1)
    print(R['n'], 'canciones', R['canciones'])
    print('AUC ejes', val)
    print('cos ejes', {k: v for k, v in cos.items() if not k.endswith('minilm')})
    for k in ('orden', 'discos'):
        for m, r in R[k].items(): print(k, m, json.dumps(r, ensure_ascii=False))
    for k in ('persona', 'ejes', 'pista', 'tendencia', 'contra_1995'):
        for m, r in R[k].items(): print(k, m, json.dumps(r, ensure_ascii=False))
    for c, r in R['cancion'].items():
        print('\n' + c)
        for k, x in r.items():
            if '|' not in k: print(f"  {k:16s} n={x['n']:3d} z={x['z']:+.3f} p={x['p']:.4f} q={x.get('q', float('nan')):.3f}" + ('   ' + ' '.join(f"{m} {r[k + '|' + m]['z']:+.2f}" for m in ALL if k + '|' + m in r) if k in EJES else ''))
    print('\nprecedencia', *[json.dumps(r, ensure_ascii=False) for r in R['precedencia'][:10]], sep='\n  ')

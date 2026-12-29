"""¿Qué ordena la red de canciones? Regresión múltiple sobre matrices de semejanza (MRQAP) con cinco representaciones.
Uso: redes_pruebas.py <salida.json> <carpeta> [<carpeta> ...]

Respuesta: semejanza coseno entre dos canciones (texto sin repetición). Predictores, tipificados:
  tema      mismo tema (A, S/s, O)            persona   -|diferencia en la parte de tercera persona|
  disco     mismo disco                       largo     -|diferencia de log palabras|
Nulo: se permutan filas y columnas de la semejanza a la vez (5.000 veces), que respeta la dependencia entre pares que comparten canción.
Temas aprendidos: NMF sobre tf-idf; estabilidad por remuestreo de canciones.
"""
import json, sys
sys.path.insert(0, 'src')
import numpy as np, pandas as pd
import carrera as K, coding as Z, corpus as C, features as F, arcs as A

B, SEED = 5000, 20261229


def mrqap(Y, X, rng):
    n = len(Y)
    i, j = np.triu_indices(n, 1)
    t = lambda M: (M[i, j] - M[i, j].mean()) / M[i, j].std()
    Q = np.c_[np.ones(len(i)), *[t(M) for M in X.values()]]
    H = np.linalg.pinv(Q)
    y = t(Y)
    o, v = H @ y, np.empty((B, Q.shape[1]))
    for b in range(B):
        p = rng.permutation(n)
        v[b] = H @ ((Y[p][:, p][i, j] - Y[i, j].mean()) / Y[i, j].std())
    p = ((np.abs(v) >= np.abs(o) - 1e-12).sum(0) + 1) / (B + 1)
    return {k: dict(beta=round(float(o[c + 1]), 3), p=round(float(p[c + 1]), 4)) for c, k in enumerate(X)} | dict(R2=round(float(1 - ((y - Q @ o) ** 2).sum() / (y ** 2).sum()), 3))


def temas_nmf(S, U, k, rng, R=30):
    """NMF con k temas. Estabilidad: coseno medio entre cada tema y su mejor pareja al remuestrear el 80 % de las canciones."""
    from scipy.optimize import linear_sum_assignment
    from sklearn.decomposition import NMF
    songs = sorted(S)
    V, idf = A.tfidf_space(S, U)
    M = np.zeros((len(songs), len(V)))
    for a, s in enumerate(songs):
        for l in C.view(S[s]['lines'], 'sinrep'):
            for w in U[l['text']]:
                if w['u'] in F.CONT and F.lemma(w) not in F.STOPV and len(F.lemma(w)) > 2: M[a, V[F.lemma(w)]] += 1
    keep = (M > 0).sum(0) >= 3
    M = K.unit(np.log1p(M[:, keep]) * idf[keep])
    voc = [w for w, q in zip(sorted(V, key=V.get), keep) if q]
    f = lambda X: K.unit(NMF(k, init='nndsvda', max_iter=600, random_state=0).fit(X).components_)
    H, e = f(M), []
    for _ in range(R):
        c = H @ f(M[rng.choice(len(songs), int(.8 * len(songs)), replace=False)]).T
        a, b = linear_sum_assignment(-c)
        e.append(c[a, b])
    return dict(k=k, estabilidad=round(float(np.mean(e)), 2), por_tema=[round(float(x), 2) for x in np.mean(e, 0)], palabras=[[voc[i] for i in np.argsort(-h)[:7]] for h in H])


if __name__ == '__main__':
    out, dirs = sys.argv[1], sys.argv[2:]
    S, U, E = K.load_all(dirs)
    songs, V = K.song_vectors(S, U, E)
    rng = np.random.default_rng(SEED)
    Q = F.lines(S, U)
    Q = Q[~Q.rep]
    P, W = Q.groupby('song').apply(F.person, include_groups=False).loc[songs], np.log(Q.groupby('song').n.sum().loc[songs].to_numpy(float))
    cod = {**Z.BASE, **Z.EXT}
    tema, disco = np.array([cod[s][0].upper() for s in songs]), np.array([s[:3] for s in songs])
    dif = lambda x: -np.abs(np.subtract.outer(x, x))
    X = dict(tema=(tema[:, None] == tema).astype(float), persona=dif(P.el.to_numpy()), disco=(disco[:, None] == disco).astype(float), largo=dif(W))
    SIM, (i, j) = {m: Y @ Y.T for m, Y in V.items()}, np.triu_indices(len(songs), 1)
    SIM = dict(densa=sum((SIM[m] - SIM[m][i, j].mean()) / SIM[m][i, j].std() for m in K.DENSE), **SIM)      # media de BGE, E5 y Qwen: la que se prueba
    R = dict(n=len(songs), mrqap={m: mrqap(Y, X, rng) for m, Y in SIM.items()}, nmf=[temas_nmf(S, U, k, rng) for k in (4, 6, 8)])
    json.dump(R, open(out, 'w'), ensure_ascii=False, indent=1)
    for m, r in R['mrqap'].items(): print(f'{m:7s}', json.dumps(r, ensure_ascii=False))
    for r in R['nmf']: print('NMF', r['k'], 'estabilidad', r['estabilidad'], r['por_tema'], *[' '.join(x) for x in r['palabras']], sep='\n   ')

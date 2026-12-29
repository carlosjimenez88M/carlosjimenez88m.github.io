"""Pruebas H6-H11 sobre canciones nuevas, con Holm entre las seis. Fijadas en HIPOTESIS-2.md.
Uso: confirm2.py <salida.json> <carpeta de canciones nuevas> [canciones que se quitan, separadas por coma]
     confirm2.py <salida.json> ensayo          trata 1990 y 1992 como si fueran nuevas (solo para comprobar el código)
"""
import json, sys
sys.path.insert(0, 'src')
import numpy as np
from scipy import stats as st
import carrera as K, coding as Z, corpus as C, features as F, redes_pruebas as N, tiempos as T

SEED, B = 20261229, 10000


def una_cola(p, est, signo): return p / 2 if est * signo > 0 else 1 - p / 2


def mayor(a, b, rng):
    """¿Media de a mayor que la de b? Permutación de canciones, una cola."""
    v, k = np.r_[a, b], len(a)
    o = a.mean() - b.mean()
    q = np.array([(lambda w: w[:k].mean() - w[k:].mean())(rng.permutation(v)) for _ in range(B)])
    return round(float(a.mean()), 3), round(float(b.mean()), 3), float(((q >= o - 1e-12).sum() + 1) / (B + 1))


def main(out, nuevas, quita=''):
    rng = np.random.default_rng(SEED)
    S0, U, E = K.load_all(['private/base'])
    A95 = {s: x for s, x in S0.items() if s[:3] == 'ang'}
    if nuevas == 'ensayo': S = {s: x for s, x in S0.items() if s[:3] != 'ang'}
    else:
        S, U1, E1 = K.load_all([nuevas])
        U = {**U, **U1}
        E = {m: {**E[m], **E1[m]} for m in E}
    S = {s: x for s, x in S.items() if s not in quita.split(',')}
    R = {}
    D = T.bloques(S, U, 'sinrep', 'win4')
    for h, k, g in (('H6', 'pasado', -1), ('H7', 'adelante', 1)):
        r = T.pendiente(D, k, rng)
        R[h] = dict(que=f'pendiente de «{k}» {"<" if g < 0 else ">"} 0', n=r['n'], est=r['z'], p=una_cola(r['p'], r['z'], g))
    par = {**A95, **S}
    share = {s: (lambda c: c['pasado'] / c['verbos'])({k: sum(T.cuenta(U[l['text']])[k] for l in C.view(par[s]['lines'], 'sinrep')) for k in ('pasado', 'verbos')}) for s in par}
    a, b, p = mayor(np.array([share[s] for s in A95]), np.array([share[s] for s in S]), rng)
    R['H8'] = dict(que='pasado: 1995 > discos nuevos', n=[len(A95), len(S)], est=round(a - b, 3), a1995=a, nuevos=b, p=p)
    ax, _, _ = K.axes()
    songs, V = K.song_vectors(par, U, E)
    pr = np.mean([st.zscore(V[m] @ ax[m, 'colectivo']) for m in K.DENSE if (m, 'colectivo') in ax], axis=0)
    i = np.array([s[:3] == 'ang' for s in songs])
    a, b, p = mayor(pr[i], pr[~i], rng)
    R['H9'] = dict(que='eje colectivo: 1995 > discos nuevos', n=[int(i.sum()), int((~i).sum())], est=round(a - b, 3), a1995=a, nuevos=b, p=p)
    songs, V = K.song_vectors(S, U, E)
    Q = F.lines(S, U)
    Q = Q[~Q.rep]
    P, W = Q.groupby('song').apply(F.person, include_groups=False).loc[songs], np.log(Q.groupby('song').n.sum().loc[songs].to_numpy(float))
    cod = {**Z.BASE, **Z.EXT}
    tema, disco, dif = np.array([cod[s][0].upper() for s in songs]), np.array([s[:3] for s in songs]), lambda x: -np.abs(np.subtract.outer(x, x))
    X = dict(tema=(tema[:, None] == tema).astype(float), persona=dif(P.el.to_numpy()), disco=(disco[:, None] == disco).astype(float), largo=dif(W))
    u, v = np.triu_indices(len(songs), 1)
    sims = [V[m] @ V[m].T for m in K.DENSE]
    r = N.mrqap(sum((Y - Y[u, v].mean()) / Y[u, v].std() for Y in sims), X, rng)
    for h, k in (('H10', 'persona'), ('H11', 'tema')):
        R[h] = dict(que=f'red de canciones: beta de {k} > 0', n=len(songs), est=r[k]['beta'], p=una_cola(r[k]['p'], r[k]['beta'], 1))
    m = 0
    for c, h in enumerate(sorted(R, key=lambda h: R[h]['p'])):
        m = max(m, min(1, R[h]['p'] * (len(R) - c)))
        R[h]['p_holm'] = round(m, 5)
        R[h]['p'] = round(R[h]['p'], 5)
    R['disco_en_la_red'] = r['disco']
    json.dump(R, open(out, 'w'), ensure_ascii=False, indent=1)
    for h, x in R.items(): print(h, json.dumps(x, ensure_ascii=False))


if __name__ == '__main__': main(*sys.argv[1:4])

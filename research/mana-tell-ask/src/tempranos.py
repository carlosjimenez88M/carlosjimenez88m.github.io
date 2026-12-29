"""C1, C2, C3, H6 y H7 sin cambios sobre un conjunto que no estaba en las listas (regla de HIPOTESIS-2.md).
Uso: tempranos.py <salida.json> <carpeta>"""
import json, sys
sys.path.insert(0, 'src')
import numpy as np
import tags, arcs as A, confirm as K, confirm2 as K2, features as F, tiempos as T


def prueba(S, U, E, estratos=lambda s: s[:3]):
    tf, rng, R = A.tfidf_space(S, U), np.random.default_rng(K.SEED), {}
    D = F.lines(S, U)
    P = D[~D.rep].groupby('song').apply(F.person, include_groups=False)
    z, _ = K.z_mean(S, U, E, tf, 'sinrep', 'win4')
    zc, _ = K.z_mean(S, U, E, tf, 'cantada', 'win4')
    g, x = np.array([estratos(s) for s in z.index]), z.to_numpy()
    for h, k, sg in (('C1', 'el', 1), ('C2', 'tu', -1)):
        y = P[k][z.index].fillna(P[k].mean()).to_numpy()
        r, p = K.perm_rho(x, y, g, sg, rng)
        R[h] = dict(n=len(x), est=round(r, 3), ic95=K.boot(x, y, rng), p=round(p, 4))
    d = (zc[z.index] - z).to_numpy()
    sg = rng.choice([-1, 1], (K.NP, len(d)))
    R['C3'] = dict(n=len(d), est=round(float(d.mean()), 3), cantada=round(float(zc[z.index].mean()), 3), sinrep=round(float(z.mean()), 3), p=round(float((((sg * d).mean(1) >= d.mean() - 1e-12).sum() + 1) / (K.NP + 1)), 4))
    B = T.bloques(S, U, 'sinrep', 'win4')
    for h, k, s_ in (('H6', 'pasado', -1), ('H7', 'adelante', 1)):
        r = T.pendiente(B, k, rng)
        R[h] = dict(n=r['n'], est=r['z'], p=round(K2.una_cola(r['p'], r['z'], s_), 4))
    return R


if __name__ == '__main__':
    out, d = sys.argv[1:3]
    S, U, E = A.load(d, d + '/lyrics.json')
    R = dict(canciones=len(S), **prueba(S, U, E))
    json.dump(R, open(out, 'w'), ensure_ascii=False, indent=1)
    for k, v in R.items(): print(k, json.dumps(v, ensure_ascii=False))

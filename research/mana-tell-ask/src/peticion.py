"""¿Pide más al final la canción que más contó al principio? Exploratorio, hecho al escribir el post. Uso: peticion.py <salida.json>

Mitades de las líneas únicas. cuenta_1 = parte de los verbos en pasado en la primera mitad; pide_1 y pide_2 = parte que mira adelante en cada mitad.
Se compara pide_2 entre las canciones que cuentan al principio y las que no, descontando lo que ya pedían en la primera mitad."""
import json, sys
sys.path.insert(0, 'src')
import numpy as np, pandas as pd
from scipy import stats as st
import tags, contraste as Q, corpus as C, tiempos as T
rng = np.random.default_rng(20261229)

def tabla(*ds):
    S, U = Q.carga(*ds); R = {}
    for s in S:
        L = C.view(S[s]['lines'], 'sinrep')
        if len(L) < 10: continue
        d = pd.DataFrame([T.cuenta(U[l['text']]) for l in L]).groupby(np.arange(len(L)) * 2 // len(L)).sum()
        if (d.verbos < 3).any(): continue
        R[s] = dict(cuenta_1=d.pasado[0] / d.verbos[0], cuenta_2=d.pasado[1] / d.verbos[1], pide_1=d.adelante[0] / d.verbos[0], pide_2=d.adelante[1] / d.verbos[1])
    return pd.DataFrame(R).T

def parcial(x, y, z):
    r = lambda v: st.rankdata(v)
    A = np.c_[np.ones(len(x)), r(z)]; e = lambda v: r(v) - A @ np.linalg.lstsq(A, r(v), rcond=None)[0]
    a, b = e(x), e(y); o = np.corrcoef(a, b)[0, 1]; n = np.array([np.corrcoef(a, rng.permutation(b))[0, 1] for _ in range(10000)])
    return round(float(o), 3), round(float((np.sum(abs(n) >= abs(o)) + 1) / 10001), 4)

R = {}
for g, ds in {'mana': ('base', 'ext'), 'pop': ('pop',), 'rock': ('ref',)}.items():
    d = tabla(*ds); c = d.cuenta_1 >= .25
    R[g] = dict(n=len(d), rho=[round(float(v), 3) for v in st.spearmanr(d.cuenta_1, d.pide_2)], parcial=parcial(d.cuenta_1, d.pide_2, d.pide_1),
                cuentan=dict(n=int(c.sum()), pide_1=round(float(d.pide_1[c].mean()), 3), pide_2=round(float(d.pide_2[c].mean()), 3), pasado_2=round(float(d.cuenta_2[c].mean()), 3)),
                no_cuentan=dict(n=int((~c).sum()), pide_1=round(float(d.pide_1[~c].mean()), 3), pide_2=round(float(d.pide_2[~c].mean()), 3), pasado_2=round(float(d.cuenta_2[~c].mean()), 3)))
    print(g, json.dumps(R[g], ensure_ascii=False))
json.dump(R, open(sys.argv[1], 'w'), ensure_ascii=False, indent=1)

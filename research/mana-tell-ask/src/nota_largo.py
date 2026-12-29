"""¿El puntaje del giro empata a las biografías con las canciones solo porque entran con más bloques? Uso: nota_largo.py <salida.json>
El puntaje es la correlación entre posición y (adelante - pasado)/verbos multiplicada por la raíz de (bloques - 1). Aquí se compara la correlación sin ese factor,
y se vuelven a medir las biografías en siete bloques, la mediana de las canciones. Se decidió al revisar el texto, con todos los resultados a la vista."""
import json, sys
sys.path.insert(0, 'src')
import numpy as np, pandas as pd
from scipy import stats
import tags, corpus as C, contraste as Q

C.PRE.update({'Artículo': 'art'})
rng = np.random.default_rng(Q.SEED)
S, U = Q.carga('base', 'ext'); A, V = C.load('private/art/lyrics.json'), json.load(open('private/art/ud.json'))
DS, DA = Q.bloques(S, U, 'sinrep', 'win4'), Q.bloques(A, V, 'sinrep', 'linea')


def junta(d, q=7):
    """Los mismos conteos en q bloques seguidos de tamaño parecido."""
    c = ['verbos', 'pasado', 'adelante']
    x = d[c].groupby(np.arange(len(d)) * q // len(d)).sum(); x['giro'] = x.adelante - x.pasado
    return x


m_ = lambda x: dict(n=int(x.size), media=round(float(x.mean()), 3), p=round(float(stats.ttest_1samp(x, 0).pvalue), 4))
n = lambda D: pd.Series({s: len(d) for s, d in D.items()})
D7 = {s: junta(d) for s, d in DA.items()}
R = dict(bloques_mediana=dict(canciones=float(n(DS).median()), biografías=float(n(DA).median())))
for k in Q.K3:
    zs, za, z7 = Q.z_cancion(DS, k), Q.z_cancion(DA, k), Q.z_cancion(D7, k)
    rs, ra, r7 = (z / np.sqrt(n(D).reindex(z.index) - 1) for z, D in ((zs, DS), (za, DA), (z7, D7)))
    R[k] = {'puntaje, canciones': m_(zs), 'puntaje, biografías en 20 frases': m_(za), 'puntaje, biografías en 7 bloques': m_(z7),
            'correlación, canciones': m_(rs), 'correlación, biografías en 20 frases': m_(ra), 'correlación, biografías en 7 bloques': m_(r7),
            'canciones - biografías': {'puntaje (20)': Q.dif(zs.to_numpy(), za.to_numpy(), rng), 'puntaje (7)': Q.dif(zs.to_numpy(), z7.to_numpy(), rng),
                                       'correlación (20)': Q.dif(rs.to_numpy(), ra.to_numpy(), rng), 'correlación (7)': Q.dif(rs.to_numpy(), r7.to_numpy(), rng)}}

# lo mismo con el eje «contar o pedir» de los embeddings, media de los tres modelos
import arcs, carrera as K, eje_giro2 as E2, embed as M
ax, _ = E2.ejes()
_, _, E = K.load_all(['private/base', 'private/ext'])
eje = E2.por_cancion(S, U, E, ax)['giro']
P, T = {}, {M.h(l['text']): l['text'] for s in A.values() for l in s['lines']}
e = {m: M.encode(T, m, 'private/art') for m in K.DENSE}
for m in K.DENSE:
    for s, (X, _) in arcs.vectors(A, V, e, m, 'sinrep', 'linea').items():
        y = X @ ax[m, 'giro']; i = np.arange(len(y)) * 7 // len(y)
        P[s, m] = K.zr(np.array([y[i == q].mean() for q in range(7)]))
e7 = pd.Series(P).unstack().mean(axis=1)
R['eje'] = {'puntaje, canciones': m_(eje), 'puntaje, biografías en 7 bloques': m_(e7), 'canciones - biografías': Q.dif(eje.to_numpy(), e7.to_numpy(), rng)}
json.dump(R, open(sys.argv[1], 'w'), ensure_ascii=False, indent=1)
print(json.dumps(R, ensure_ascii=False, indent=1))

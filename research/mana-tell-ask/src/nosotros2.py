"""Controles del «nosotros» en la canción social: corte elegido después de mirar, banda y época. Uso: nosotros2.py <salida.json>"""
import json, os, re, sys, time
sys.path.insert(0, 'src')
import numpy as np, pandas as pd, requests
from scipy import stats as st
import tags, corpus as C, contraste as Q, nosotros as N
from collect_ext import norm

M, S = N.cuenta(*Q.carga('base', 'ext')), Q.carga('ref')[0]
K = N.cuenta(*Q.carga('ref'))
tm = json.load(open('out/temas_94.json'))
tr = {s: v['tema_letra'] for s, v in json.load(open('private/ref/coder2.json')).items()}
F_ = 'private/ref/anios.json'
if not os.path.exists(F_):
    A = {}
    for b in sorted({x['title'] and s[:3] for s, x in S.items()}):
        name = {v: k for k, v in tags.BANDAS.items()}[b]
        r = requests.get('https://itunes.apple.com/search', params=dict(term=name, entity='musicArtist', limit=8, country='MX'), timeout=30).json()['results']; time.sleep(1.5)
        a = [x for x in r if norm(name) in norm(x['artistName'])][0]['artistId']
        T = [t for t in requests.get('https://itunes.apple.com/lookup', params=dict(id=a, entity='song', limit=200, country='MX'), timeout=30).json()['results'] if t['wrapperType'] == 'track']; time.sleep(1.5)
        for s, x in S.items():
            if s[:3] == b:
                y = [int(t['releaseDate'][:4]) for t in T if norm(re.sub(r'\s*[\(\[].*?[\)\]]|\s+-\s+.*$', '', t['trackName'])) == norm(x['title'])]
                A[s] = min(y) if y else None
    json.dump(A, open(F_, 'w'))
A = pd.Series(json.load(open(F_)), dtype=float)
rng = np.random.default_rng(11)
yr = pd.Series({s: C.YEAR[s[:3]] for s in M.index})
fis = lambda a, b: float(st.fisher_exact([[(a > 0).sum(), (a == 0).sum()], [(b > 0).sum(), (b == 0).sum()]], alternative='less')[1])
R = {}
for n, c in (('primer codificador', pd.Series({s: tm[s]['c1'] in 'Ss' for s in M.index})), ('segundo codificador', pd.Series({s: tm[s]['c2'] == 'S' for s in M.index}))):
    m, y = (M.verbos[c] > 0).astype(int).values, yr[c].values
    k = (K.verbos[[tr[s] == 'S' for s in K.index]] > 0).astype(int)
    cortes = sorted(set(y))[:-1]
    # estadístico: el menor p de Fisher entre todos los cortes, por delante y por detrás
    def peor(v, ref=None):
        p = []
        for q in cortes:
            for a, b in ((v[y <= q], v[y > q]), (v[y > q], v[y <= q])): p.append(fis(a, b if ref is None else ref))
        return min(p)
    o = peor(m); d = [peor(rng.permutation(m)) for _ in range(4000)]
    R[f'{n} | cambio dentro de Maná, corte libre'] = dict(p_min=round(o, 4), p_corregido=round((1 + sum(x <= o + 1e-12 for x in d)) / 4001, 4), n=len(m))
    o = peor(m, k.values); z = np.r_[m, k.values]; d = []
    for _ in range(4000):
        w = rng.permutation(z); d.append(peor(w[:len(m)], w[len(m):]))
    R[f'{n} | contra rock, corte libre'] = dict(p_min=round(o, 4), p_corregido=round((1 + sum(x <= o + 1e-12 for x in d)) / 4001, 4))
soc = pd.DataFrame(dict(v=K.verbos, banda=[s[:3] for s in K.index], anio=A.reindex(K.index)))[[tr[s] == 'S' for s in K.index]]
R['rock por banda'] = {b: [int((g.v > 0).sum()), len(g)] for b, g in soc.groupby('banda')}
e = M.verbos[pd.Series({s: tm[s]['c1'] in 'Ss' for s in M.index}) & (yr <= 1997)]
e2 = M.verbos[pd.Series({s: tm[s]['c2'] == 'S' for s in M.index}) & (yr <= 1997)]
for q in (1995, 1999, 2005):
    g = soc.v[soc.anio <= q]; R[f'rock hasta {q}'] = dict(con=int((g > 0).sum()), n=len(g), p_contra_12=round(fis(e, g), 4), p_contra_9=round(fis(e2, g), 4))
R['años conocidos'] = [int(soc.anio.notna().sum()), len(soc), float(soc.anio.median())]
# banda como unidad: probabilidad de sacar 9 canciones sociales sin «nosotros» de una banda con la tasa de cada una (beta-binomial ajustada por momentos)
q = soc.groupby('banda').v.agg(k=lambda v: (v > 0).sum(), n='size')
from scipy.optimize import minimize
from scipy.special import betaln, gammaln
ll = lambda t: -sum(betaln(np.exp(t[0]) + a, np.exp(t[1]) + n - a) - betaln(np.exp(t[0]), np.exp(t[1])) for a, n in zip(q.k, q.n))
f = min((minimize(ll, x0, method='Nelder-Mead', options=dict(maxiter=4000)) for x0 in ((0, 0), (1, 1), (-1, -1), (3, 3))), key=lambda r: r.fun)
a, b = np.exp(np.clip(f.x, -6, 8))
p0 = lambda n: float(np.exp(betaln(a, b + n) - betaln(a, b)))
R['banda como unidad (beta-binomial)'] = dict(alfa=round(float(a), 2), beta=round(float(b), 2), prob_cero_de_9=round(p0(9), 4), prob_cero_de_12=round(p0(12), 4))
for n, r in R.items(): print(n, json.dumps(r, ensure_ascii=False))
json.dump(R, open(sys.argv[1], 'w'), ensure_ascii=False, indent=1)

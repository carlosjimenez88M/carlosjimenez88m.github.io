"""Datos públicos de las figuras del post: medidas por canción y por verso, sin una sola línea de letra.
Uso: export_public.py <carpeta de salida> <canciones.csv>      lee private/ y out/
"""
import json, sys
sys.path.insert(0, 'src')
import numpy as np, pandas as pd
import tags, contraste as Q, corpus as C, tiempos as T, nosotros as N, ocupa as X, vecinos as V

OUT, CAN = sys.argv[1:3]
S, U = Q.carga('base', 'ext')
soc = N.cuenta(S, U)
d = pd.read_csv(CAN, index_col=0)
d['verbos_nosotros'] = soc.verbos.reindex(d.index)
d.to_csv(f'{OUT}/songs.csv')

W = json.load(open('out/vecinos.json')) | {'artículos': json.load(open('out/vecinos2.json'))['artículos']}
ZV = pd.read_csv('out/vecinos_z.csv', index_col=[0, 1])
O = json.load(open('out/ocupa.json'))
EPOCAS = {'Maná primeras (35)': (1990, 1995), 'Maná 1997-2006 (36)': (1997, 2006), 'Maná 2011-2015 (23)': (2011, 2015)}      # el corte de 2006 se eligió después de ver los datos
for g, (a, b) in EPOCAS.items():
    e = [s for s in S if a <= C.YEAR[s[:3]] <= b]
    W[g] = dict(textos=len(e), perfil=Q.perfil({s: S[s] for s in e}, U), z={k: V.media(ZV.loc['Maná'][k][e]) for k in ('pasado', 'adelante', 'giro', 'eje', 'a1', 'a2')})
    if g not in O:
        F = X.cambios({s: S[s] for s in e}, U)[1]
        O[g] = dict(n=len(F), cambio=X.resumen(F, np.random.default_rng(Q.SEED)))
NOMBRE = {'mana': 'Maná', 'mana_first': 'Maná primeras (35)', 'mana_new': 'Maná nuevas (59)', 'mana_1997_2006': 'Maná 1997-2006 (36)', 'mana_2011_2015': 'Maná 2011-2015 (23)', 'pop': 'pop', 'rock': 'rock', 'fables': 'Samaniego', 'rhymes': 'Bécquer', 'letters': 'cartas',
          'speeches': 'discursos', 'biography_leads': 'biografías', 'biographies': 'artículos'}
GRUPO = {'cartas': 'cartas', 'discursos': 'discursos', 'biografías': 'biografías (entradilla)', 'artículos': 'biografías (artículo)'}
CLASE = dict(past='pasado', forward='adelante', orders='orden', futures='futuro', unreal='irreal', present='presente')
MEDIDA = dict(past='pasado', forward='adelante', turn='giro', axis='eje', stops_telling='a1', asks='a2')
json.dump({k: dict(texts=W[n]['textos'], past=W[n]['perfil']['pasado'], forward=W[n]['perfil']['adelante'],
                   slopes={e: {c: W[n]['z'][m][c] for c in ('z', 'ic95', 'p', 'n')} for e, m in MEDIDA.items()},
                   change=dict(texts=O[GRUPO.get(n, n)]['n']) | {e: dict(points=(v := O[GRUPO.get(n, n)]['cambio'][m])['puntos'], ic95=v['ic95']) for e, m in CLASE.items()}) for k, n in NOMBRE.items()},
          open(f'{OUT}/profiles.json', 'w'), ensure_ascii=False, indent=1)

R = []
for s in sorted(x for x in S if x[:3] == 'ang'):
    L = C.view(S[s]['lines'], 'sinrep')
    for j, l in enumerate(L):
        k = T.cuenta(U[l['text']])
        R.append((s, S[s]['title'], j + 1, len(L), 'past' if k['pasado'] > k['adelante'] else 'forward' if k['adelante'] > k['pasado'] else 'other' if k['verbos'] else 'none'))
pd.DataFrame(R, columns=['song', 'title', 'line', 'lines', 'class']).to_csv(f'{OUT}/lines_1995.csv', index=False)
json.dump(json.load(open('out/redes_post.json')), open(f'{OUT}/networks.json', 'w'), ensure_ascii=False, indent=1)
u = json.load(open('out/acople_umbral.json'))
json.dump(u, open(f'{OUT}/coupling.json', 'w'), ensure_ascii=False, indent=1)
for k, g in json.load(open(f'{OUT}/profiles.json')).items(): print(k, g['texts'], g['past'], g['forward'], {a: (b['z'], b['p'], b['n']) for a, b in g['slopes'].items()})
print(list(u), '\n', pd.DataFrame(R).groupby([0, 1])[4].value_counts().unstack(fill_value=0))

"""Tabla por canción sin letra, acuerdo de rangos entre modelos y copia de resultados. Uso: tabla.py <carpeta datos>"""
import itertools, json, os, shutil, sys
sys.path.insert(0, 'src')
import numpy as np, pandas as pd
from scipy import stats as st
import tags, arcs as A, carrera as K, confirm as CF, contraste as Q, corpus as C, features as F, tiempos as T

D_ = sys.argv[1]
os.makedirs(D_ + '/resultados', exist_ok=True)
S, U, E = K.load_all(['private/base', 'private/ext'])
tm = json.load(open('out/temas_94.json'))
P = F.lines(S, U)
P = P[~P.rep].groupby('song').apply(F.person, include_groups=False)
N = pd.DataFrame({s: pd.DataFrame([T.cuenta(U[l['text']]) for l in C.view(S[s]['lines'], 'sinrep')]).sum() for s in S}).T
B = Q.bloques(S, U, 'sinrep', 'win4')
Z = pd.DataFrame({k: Q.z_cancion(B, k) for k in Q.K3})
eje = pd.read_csv('out/eje_giro2_z.csv', index_col=[0, 1]).loc['mana']
der = pd.read_csv('out/total94_canciones.csv', index_col=0)
X = pd.DataFrame(dict(titulo={s: S[s]['title'] for s in S}, anio={s: C.YEAR[s[:3]] for s in S}, pista={s: S[s]['n'] for s in S}, tema_1={s: tm[s]['c1'] for s in S}, tema_2={s: tm[s]['c2'] for s in S}))
X = X.join(P[['tu', 'yo', 'nos', 'el', 'marcas']]).assign(verbos=N.verbos, pasado=N.pasado / N.verbos, adelante=N.adelante / N.verbos, bloques=pd.Series({s: len(b) for s, b in B.items()}))
X = X.join(Z.rename(columns=lambda k: 'z_' + k)).join(eje[['giro', 'limpio', 'minilm']].rename(columns=dict(giro='eje_giro', limpio='eje_giro_sin_persona', minilm='eje_giro_minilm'))).join(der[['z_sinrep', 'z_cantada']].rename(columns=dict(z_sinrep='deriva_sin_repetir', z_cantada='deriva_cantada')))
X.sort_values(['anio', 'pista']).round(3).to_csv(D_ + '/canciones.csv', index_label='id')

tf = A.tfidf_space(S, U)
G = {m: CF.z_mean(S, U, E, tf, 'sinrep', 'win4', (m,))[0] for m in ('bge', 'e5', 'qwen', 'minilm', 'tfidf')}
R = {f'{a}~{b}': round(float(st.spearmanr(G[a], G[b][G[a].index])[0]), 2) for a, b in itertools.combinations(G, 2)}
print('acuerdo de rangos entre modelos, deriva sin repetición', R)
z4 = CF.z_mean(S, U, E, tf, 'sinrep', 'win4')[0]
R['cortes'] = {}
for c in ('estrofa', 'pausa', 'linea'):
    y = CF.z_mean(S, U, E, tf, 'sinrep', c)[0]
    k = z4.index.intersection(y.index)
    R['cortes'][f'win4~{c}'] = [round(float(st.spearmanr(z4[k], y[k])[0]), 2), len(k)]
print(R['cortes'])
t = Q.carga('tem')
R['tempranas_con_4_bloques'] = [f"{t[0][s]['title']} ({C.YEAR[s[:3]]})" for s in Q.bloques(*t, 'sinrep', 'win4')]
print(R['tempranas_con_4_bloques'])
json.dump(R, open('out/acuerdo.json', 'w'), ensure_ascii=False, indent=1)
fuera = {'albums_metadata.json', 'ensayo2.json', 'temas_base.json', 'temas_ext.json'}
for f in sorted(os.listdir('out')):
    if (f.endswith('.json') and f not in fuera) or f.startswith('redes_94') or f in ('contraste_z.csv', 'remate_verbo_z.csv', 'eje_giro2_z.csv'): shutil.copy('out/' + f, D_ + '/resultados/' + f)
w = D_ + '/resultados/redes_94_palabras.csv'
pd.read_csv(w).sort_values('z', ascending=False).head(100).round(4).to_csv(w, index=False)      # solo los 100 pares más fuertes
print(len(os.listdir(D_ + '/resultados')), 'archivos')

"""El eje «contar <-> pedir» de eje_giro.py, comparado entre grupos y limpio de persona gramatical. Uso: eje_giro2.py <salida.json>

Las anclas de petición llevan «tú» más a menudo que las de relato. Se construye un eje tú / él con frases del mismo tiempo verbal y se resta del eje del giro.
Pendiente de cada canción: media de BGE-M3, E5 y Qwen. MiniLM aparte.
"""
import json, sys
sys.path.insert(0, 'src')
import numpy as np, pandas as pd
from scipy import stats as st
import tags, arcs as A, carrera as K, contraste as Q, corpus as C, embed as M
from eje_giro import PARES
from remate import pred

SEED = 20261229
PERSONA = [("tú llegaste tarde a la casa", "ella llegó tarde a la casa"), ("tú cantas en la plaza", "él canta en la plaza"), ("tu hermano trabaja aquí", "su hermano trabaja aquí"), ("vas a salir mañana", "va a salir mañana"),
           ("te gusta el café", "le gusta el café"), ("tienes las manos frías", "tiene las manos frías"), ("compraste pan", "compró pan"), ("estabas dormido", "estaba dormido"),
           ("contigo todo es fácil", "con ella todo es fácil"), ("sabes la respuesta", "sabe la respuesta")]


def ejes():
    T = {M.h(t): t for p in PARES + PERSONA for t in p}
    ax, cos = {}, {}
    for m in K.ALL:
        V = M.encode(T, m, 'private/ejes')
        d = lambda PP: (lambda w: w / np.linalg.norm(w))(np.mean([V[M.h(a)].astype(float) - V[M.h(b)].astype(float) for a, b in PP], axis=0))
        g, p = d(PARES), d(PERSONA)
        cos[m] = round(float(g @ p), 2)
        l = g - (g @ p) * p
        ax[m, 'giro'], ax[m, 'limpio'] = g, l / np.linalg.norm(l)
    return ax, cos


def por_cancion(S, U, E, ax, v='sinrep', c='win4'):
    G = {}
    for (m, k), w in ax.items():
        Z = {s: (X @ w, np.log([b['n'] for b in B])) for s, (X, B) in A.vectors(S, U, E, m, v, c).items() if len(B) >= 4}
        y, l = (np.concatenate([q[i] - q[i].mean() for q in Z.values()]) for i in (0, 1))
        beta = y @ l / (l @ l)
        G[m, k] = pd.Series({s: K.zr(a - beta * b) for s, (a, b) in Z.items()})
    D = pd.DataFrame(G)
    return pd.DataFrame({k: D[[(m, k) for m in K.DENSE]].mean(axis=1) for k in ('giro', 'limpio')} | {'minilm': D['minilm', 'giro'], 'minilm_limpio': D['minilm', 'limpio']})


if __name__ == '__main__':
    rng, R = np.random.default_rng(SEED), {}
    ax, R['coseno_con_persona'] = ejes()
    print('coseno del eje del giro con el de persona', R['coseno_con_persona'])
    G = {}
    for g, ds in {'mana': ['private/base', 'private/ext'], 'rock': ['private/ref'], 'pop': ['private/pop'], 'poemas': ['private/poe'], 'tempranas': ['private/tem'], 'otra': ['private/alt']}.items():
        S, U, E = K.load_all(ds)
        G[g] = por_cancion(S, U, E, ax)
        if g == 'mana': E94 = {f'{v}|{c}': por_cancion(S, U, E, ax, v, c) for v in ('sinrep', 'versos') for c in ('win4', 'estrofa', 'pausa', 'linea')}
    G['samaniego'], G['becquer'] = (G['poemas'][G['poemas'].index.str[:3] == t] for t in ('sam', 'bec'))
    G['nuevas'] = G['mana'][[C.YEAR[s[:3]] > 1995 for s in G['mana'].index]]
    # media de tres modelos correlacionados: el error sale de las canciones (t), no de la varianza teórica
    R['media'] = {g: {k: dict(n=len(x), z=round(float(x[k].mean()), 3), ic95=[round(float(q), 3) for q in st.t.interval(.95, len(x) - 1, x[k].mean(), st.sem(x[k]))], p=float(f'{st.ttest_1samp(x[k], 0).pvalue:.2g}')) for k in x} for g, x in G.items() if g != 'poemas'}
    R['celdas_mana'] = {c: {k: [round(float(x[k].mean()), 3), float(f'{st.ttest_1samp(x[k], 0).pvalue:.2g}')] for k in ('giro', 'limpio')} | dict(n=len(x)) for c, x in E94.items()}
    R['diferencias'] = {f'{a} - {b}': {k: Q.dif(G[a][k].to_numpy(), G[b][k].to_numpy(), rng) for k in ('giro', 'limpio')} for a, b in (('mana', 'rock'), ('nuevas', 'rock'), ('mana', 'pop'), ('nuevas', 'pop'), ('pop', 'rock'), ('mana', 'samaniego'))}
    R['artista_como_unidad'] = {f'mana frente a {o}': {k: pred(G[o][k], G['mana'][k]) for k in ('giro', 'limpio')} for o in ('rock', 'pop')}
    tm = json.load(open('out/temas_94.json'))
    tr = {s: v['tema_letra'] for s, v in json.load(open('private/ref/coder2.json')).items()}
    x, y = G['mana'], G['rock']
    R['por_tema'] = {'mana': {c: {k: round(float(x[k][[s for s in x.index if tm[s]['c2'] == c]].mean()), 3) for k in ('giro', 'limpio')} for c in 'ASO'}, 'rock': {c: {k: round(float(y[k][[s for s in y.index if tr[s] == c]].mean()), 3) for k in ('giro', 'limpio')} for c in 'ASO'}}
    R['H12_segundo_instrumento'] = {k: Q.dif(x[k][[s for s in x.index if tm[s]['c2'] == 'S']].to_numpy(), y[k][[s for s in y.index if tr[s] == 'S']].to_numpy(), rng) for k in ('giro', 'limpio')}
    al = x.index.str[:3]
    R['por_disco'] = {a: round(float(x.giro[al == a].mean()), 2) for a in ('fal', 'nin', 'ang', 'sue', 'rev', 'com', 'dra', 'cam')}
    R['1995_menos_resto'] = Q.dif(x.giro[al == 'ang'].to_numpy(), x.giro[al != 'ang'].to_numpy(), rng)
    rec = al.isin(['dra', 'cam'])
    R['2011_2015_menos_antes'] = Q.dif(x.giro[rec].to_numpy(), x.giro[~rec].to_numpy(), rng)
    for k, v in R.items():
        print('\n' + k)
        if isinstance(v, dict): [print('  ', a, json.dumps(b, ensure_ascii=False)) for a, b in v.items()]
    json.dump(R, open(sys.argv[1], 'w'), ensure_ascii=False, indent=1)
    pd.concat({g: x for g, x in G.items() if g not in ('poemas', 'nuevas')}).to_csv(sys.argv[1].replace('.json', '_z.csv'))

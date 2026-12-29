"""Comprobaciones que deciden con qué fuerza se puede afirmar el arco verbal. No estaban en ningún candado, salvo el contraste con pop (candado-4).
Uso: remate.py verbo   -> out/remate_verbo.json     solo necesita lyrics.json y ud.json
     remate.py deriva  -> out/remate_deriva.json    necesita también emb_*.npz de ref y poe
     remate.py temas   -> out/remate_temas.json     necesita coder2.json de ref (segundo codificador)
     remate.py carrera -> out/remate_carrera.json
"""
import json, re, sys
sys.path.insert(0, 'src')
import numpy as np, pandas as pd
from scipy import stats as st
import tags, arcs as A, corpus as C, features as F, tiempos as T
import contraste as Q

SEED = 20261229
K3 = ('pasado', 'adelante', 'giro')
TOP = ['cam-06', 'fal-03', 'rev-07', 'dra-10', 'sue-06', 'dra-02', 'com-02', 'dra-01']      # Maná con la regla de las bandas (collect_top.py)
OTRA_PLUMA = {'Álex González', 'Sergio Vallín'}
r3 = lambda x: None if x is None or not np.isfinite(x) else round(float(x), 3)


def pred(z, m):
    """Artistas como unidad: efectos aleatorios (DerSimonian-Laird) sobre la media de cada artista y dónde cae Maná respecto de un artista nuevo."""
    g = {a: v.to_numpy() for a, v in z.groupby(z.index.str[:3]) if len(v) >= 3}
    s2 = sum(((v - v.mean()) ** 2).sum() for v in g.values()) / sum(len(v) - 1 for v in g.values())
    y, v = np.array([x.mean() for x in g.values()]), np.array([s2 / len(x) for x in g.values()])
    w = 1 / v
    q = (w * (y - (w @ y) / w.sum()) ** 2).sum()
    tau2 = max(0, (q - len(y) + 1) / (w.sum() - (w ** 2).sum() / w.sum()))
    w = 1 / (v + tau2)
    mu, se = (w @ y) / w.sum(), w.sum() ** -.5
    t = (m.mean() - mu) / np.sqrt(tau2 + se ** 2 + m.var(ddof=1) / len(m))
    return dict(artistas=len(y), media=r3(mu), ic95=[r3(mu - st.t.ppf(.975, len(y) - 1) * se), r3(mu + st.t.ppf(.975, len(y) - 1) * se)], tau=r3(tau2 ** .5), mana=r3(m.mean()), t=r3(t),
                p=r3(2 * st.t.sf(abs(t), len(y) - 1)), artistas_mas_extremos=int((y < m.mean()).sum() if m.mean() < mu else (y > m.mean()).sum()))


def verbo():
    rng, R = np.random.default_rng(SEED), {}
    G = dict(todas=Q.carga('base', 'ext'), nuevas=Q.carga('ext'), bandas=Q.carga('ref'), pop=Q.carga('pop'))
    B = {g: Q.bloques(*x, 'sinrep', 'win4') for g, x in G.items()}
    Z = {g: {k: Q.z_cancion(D, k) for k in K3} for g, D in B.items()}
    R['grupos'] = {}
    for g, (S, U) in G.items():
        celdas = {f'{v}|{c}': {k: T.pendiente(Q.bloques(S, U, v, c), k, rng) for k in K3} for v in ('sinrep', 'versos') for c in ('win4', 'estrofa', 'pausa', 'linea')}
        sin = {s: d.assign(giro=d.adelante - d.pasado) for s, d in T.bloques(S, U, 'sinrep', 'win4', True).items()}
        R['grupos'][g] = dict(n=len(S), perfil=Q.perfil(S, U), celdas=celdas, sin_ultimo={k: T.pendiente(sin, k, rng) for k in K3},
                              bloques_mediana=float(np.median([len(d) for d in B[g].values()])), palabras_mediana=float(np.median([sum(l['n'] for l in C.view(x['lines'], 'sinrep')) for x in S.values()])))
        e = R['grupos'][g]
        print(f"\n{g}: {len(S)} | bloques {e['bloques_mediana']} palabras {e['palabras_mediana']} | quintos {e['perfil']['pasado']} {e['perfil']['adelante']}")
        for c, r in list(celdas.items()) + [('sin último', e['sin_ultimo'])]: print(f'  {c:15s}', '  '.join(f"{k} {x['z']:+.2f} (n{x['n']} p{x['p']:.3f})" for k, x in r.items()))
    R['diferencias'] = {f'{a} - {b}': {k: Q.dif(Z[a][k].to_numpy(), Z[b][k].to_numpy(), rng) for k in K3} for a, b in (('todas', 'bandas'), ('nuevas', 'bandas'), ('todas', 'pop'), ('nuevas', 'pop'), ('pop', 'bandas'))}
    otros = {k: pd.concat([Z['bandas'][k], Z['pop'][k]]) for k in K3}
    R['artista_como_unidad'] = {f'{m} frente a {o}': {k: pred(z[k], Z[m][k]) for k in K3} for m in ('todas', 'nuevas') for o, z in (('bandas', Z['bandas']), ('pop', Z['pop']), ('los 32', otros))}
    top = {k: Z['todas'][k].reindex(TOP).dropna() for k in K3}
    R['misma_regla_que_las_bandas'] = {k: dict(n=len(v), media=r3(v.mean()), por_cancion={s: r3(x) for s, x in v.items()},
                                                 puesto_entre_33=int((otros[k].groupby(otros[k].index.str[:3]).mean() < v.mean()).sum()) + 1) for k, v in top.items()}
    # la z crece con la raíz del número de bloques: se repite con r y con la longitud como covariable
    R['longitud'] = {}
    for k in K3:
        L = {g: pd.Series({s: len(B[g][s]) for s in Z[g][k].index}) for g in ('todas', 'bandas', 'pop')}
        r = {g: Z[g][k] / np.sqrt(L[g] - 1) for g in L}
        y, n = pd.concat([Z[g][k] for g in L]).to_numpy(), pd.concat(list(L.values())).to_numpy(float)
        X = np.c_[np.ones(len(y)), np.r_[np.ones(len(L['todas'])), np.zeros(len(y) - len(L['todas']))], n - n.mean()]
        b, *_ = np.linalg.lstsq(X, y, rcond=None)
        s = np.sqrt(((y - X @ b) ** 2).sum() / (len(y) - 3) * np.linalg.inv(X.T @ X)[1, 1])
        R['longitud'][k] = dict(r_media={g: r3(v.mean()) for g, v in r.items()}, mana_ajustado_por_bloques=r3(b[1]), ee=r3(s), p=r3(2 * st.t.sf(abs(b[1] / s), len(y) - 3)))
    # quién firma la letra
    c = json.load(open('private/cobertura.json'))['tracks']
    S = G['todas'][0]
    nm = lambda s: re.sub(r'[^a-z0-9]', '', C.strip(re.sub(r'\s*[\(\[].*?[\)\]]', '', s)))
    firma = {}
    for x in c:
        if x['kind'] != 'song' or not x['songwriter']: continue
        l = x['songwriter'].split(';')[0].replace('letra:', '').strip()
        for s in S:
            if C.YEAR[s[:3]] == x['year'] and nm(S[s]['title']) == nm(x['title']): firma[s] = l
    F_ = {'Fher solo': [s for s, l in firma.items() if l == 'Fher Olvera'], 'otra pluma': [s for s, l in firma.items() if l in OTRA_PLUMA], 'Fher y Álex sin separar letra': [s for s, l in firma.items() if '·' in l]}
    R['firma'] = {g: dict(canciones=len(v), **{k: T.pendiente({s: B['todas'][s] for s in v if s in B['todas']}, k, rng) for k in K3}) for g, v in F_.items()} | dict(sin_dato=len(S) - sum(map(len, F_.values())))
    tm = json.load(open('out/temas_94.json'))
    R['tema'] = {g: {k: T.pendiente({s: d for s, d in B['todas'].items() if tm[s]['c1'] in cs}, k, rng) for k in K3} for g, cs in (('amor', 'A'), ('social', 'Ss'), ('otro', 'O'))}
    for k in ('diferencias', 'artista_como_unidad', 'misma_regla_que_las_bandas', 'longitud', 'firma', 'tema'):
        print('\n' + k); [print('  ', a, json.dumps(b, ensure_ascii=False)) for a, b in R[k].items()]
    pd.concat({g: pd.DataFrame(z) for g, z in Z.items()}).to_csv('out/remate_verbo_z.csv')
    return R


def deriva():
    from tempranos import prueba
    R = {}
    S, U, E = A.load('private/ref', 'private/ref/lyrics.json')
    R['bandas'] = dict(canciones=len(S), **prueba(S, U, E))
    S, U, E = A.load('private/poe', 'private/poe/lyrics.json')
    import confirm as K
    tf, rng = A.tfidf_space(S, U), np.random.default_rng(SEED)
    D = F.lines(S, U)
    P = D[~D.rep].groupby('song').apply(F.person, include_groups=False)
    R['poemas'] = {}
    for c in ('win4', 'estrofa'):
        z, n = K.z_mean(S, U, E, tf, 'sinrep', c)
        sam, bec = z[z.index.str[:3] == 'sam'], z[z.index.str[:3] == 'bec']
        if len(bec) < 3: R['poemas'][c] = dict(samaniego=len(sam), becquer=len(bec)); continue
        o, v, k = sam.mean() - bec.mean(), np.r_[sam, bec], len(sam)
        q = np.array([(lambda w: w[:k].mean() - w[k:].mean())(rng.permutation(v)) for _ in range(10000)])
        e = P.el[z.index].fillna(P.el.mean())
        rho, p = K.perm_rho(z.to_numpy(), e.to_numpy(), np.zeros(len(z)), 1, rng)
        R['poemas'][c] = dict(P1=dict(samaniego=[len(sam), r3(sam.mean()), r3(st.ttest_1samp(sam, 0, alternative='greater').pvalue)], becquer=[len(bec), r3(bec.mean()), r3(st.ttest_1samp(bec, 0).pvalue)], dif=r3(o), p=r3(((q >= o - 1e-12).sum() + 1) / 10001)),
                              P2=dict(n=len(z), rho=r3(rho), p=r3(p), solo_samaniego=[r3(x) for x in st.spearmanr(sam, e[sam.index])]),
                              por_modelo={m: [r3(K.z_mean(S, U, E, tf, 'sinrep', c, (m,))[0].groupby(lambda s: s[:3]).mean()[g]) for g in ('sam', 'bec')] for m in ('bge', 'e5', 'qwen', 'minilm', 'tfidf')})
    for a, b in R.items(): print(a); [print('  ', k, json.dumps(v, ensure_ascii=False)) for k, v in b.items()]
    return R


def temas():
    S, U = Q.carga('ref')
    c2 = json.load(open('private/ref/coder2.json'))
    D = F.lines(S, U)
    D = D[~D.rep]
    P = D.groupby('song').apply(F.person, include_groups=False)
    M = D.groupby('song')[['p1', 'pp', 'p2', 'p3']].sum()
    t = pd.Series({s: v['tema_letra'] for s, v in c2.items()}).reindex(P.index)
    rng, a, b = np.random.default_rng(SEED), P.yo[t == 'S'].to_numpy(), P.yo[t == 'A'].to_numpy()
    q = Q.dif(a, b, rng)
    Sm, Um = Q.carga('base', 'ext')
    Dm = F.lines(Sm, Um)
    Pm = Dm[~Dm.rep].groupby('song').apply(F.person, include_groups=False)
    tm = pd.DataFrame(json.load(open('out/temas_94.json'))).T.reindex(Pm.index)
    sm, so = Pm.nos[tm.c2 == 'S'], P.nos[t == 'S']
    R = dict(n_temas=t.value_counts().to_dict(), C4=dict(social=r3(a.mean()), amor=r3(b.mean()), **q), nosotros=dict(total=r3(M.pp.sum() / M.sum().sum()), sociales=r3(M.pp[t == 'S'].sum() / M[t == 'S'].sum().sum())),
             nosotros_en_sociales_mana_menos_bandas=dict(mana=r3(sm.mean()), bandas=r3(so.mean()), **Q.dif(sm.to_numpy(), so.to_numpy(), rng)),
             persona_por_tema={g: {k: r3(P[k][t == g].mean()) for k in ('tu', 'yo', 'nos', 'el')} for g in 'ASO'})
    for a, b in R.items(): print(a, json.dumps(b, ensure_ascii=False))
    return R


def carrera():
    import carrera as K
    rng, R = np.random.default_rng(SEED), {}
    S, U, E = K.load_all(['private/base', 'private/ext'])
    D = F.lines(S, U)
    D = D[~D.rep]
    P, M = D.groupby('song').apply(F.person, include_groups=False), D.groupby('song')[['p1', 'pp', 'p2', 'p3']].sum()
    tm = pd.DataFrame(json.load(open('out/temas_94.json'))).T.reindex(P.index)
    yr = np.array([C.YEAR[s[:3]] for s in P.index])
    R['nosotros_en_sociales'] = {}
    for nom, soc in (('estricto', tm.c1 == 'S'), ('amplio', tm.c1.isin(['S', 's'])), ('segundo codificador', tm.c2 == 'S')):
        a, b = P.nos[soc & (yr > 1995)], P.nos[soc & (yr <= 1995)]
        R['nosotros_en_sociales'][nom] = dict(despues=r3(a.mean()), hasta_1995=r3(b.mean()), **Q.dif(a.to_numpy(), b.to_numpy(), rng), sin_cover=Q.dif(a.drop('cam-10', errors='ignore').to_numpy(), b.to_numpy(), rng))
    R['nosotros_por_cancion'] = {s: r3(P.nos[s]) for s in P.index[tm.c1.isin(['S', 's'])]}
    R['no_sociales_nosotros'] = dict(despues=r3(P.nos[(tm.c1 == 'A') & (yr > 1995)].mean()), hasta_1995=r3(P.nos[(tm.c1 == 'A') & (yr <= 1995)].mean()))
    # tendencia sin los temas: ¿el tú sube también dentro de las canciones de amor?
    for g, i in (('amor', tm.c1 == 'A'), ('no amor', tm.c1 != 'A')):
        R[f'tendencia_{g}'] = {k: dict(**K.tendencia([float(P[k][i & (yr == y)].mean()) for y in sorted(set(yr))], sorted(set(yr))), por_disco=[r3(P[k][i & (yr == y)].mean()) for y in sorted(set(yr))]) for k in ('tu', 'yo', 'nos', 'el')}
    R['parte_de_amor'] = {int(y): r3((tm.c1[yr == y] == 'A').mean()) for y in sorted(set(yr))}
    # canción como unidad, con el año como covariable: menos exigente que el disco, y dice cuánto explica
    R['cancion_como_unidad'] = {k: dict(zip(('rho', 'p'), map(r3, st.spearmanr(yr, P[k], nan_policy='omit')))) for k in ('tu', 'yo', 'nos', 'el')}
    ax, _, _ = K.axes()
    songs, V = K.song_vectors(S, U, E)
    y = np.array([C.YEAR[s[:3]] for s in songs])
    R['ejes_por_modelo'] = {f'{e}|{m}': dict(**K.tendencia([float((V[m][y == a] @ w).mean()) for a in sorted(set(y))], sorted(set(y))), cancion=r3(st.spearmanr(y, V[m] @ w)[0])) for (m, e), w in ax.items()}
    # discos incompletos de 1981 y 1987, solo como sensibilidad
    St, Ut = Q.carga('tem')
    Dt = F.lines(St, Ut)
    Pt = Dt[~Dt.rep].groupby('song').apply(F.person, include_groups=False)
    N = pd.DataFrame({s: pd.DataFrame([T.cuenta(Ut[l['text']]) for l in C.view(St[s]['lines'], 'sinrep')]).sum() for s in St}).T
    Pt['pasado'] = N.pasado / N.verbos
    R['tempranas'] = {a: dict(n=int((Pt.index.str[:3] == a).sum()), **{k: r3(Pt[k][Pt.index.str[:3] == a].mean()) for k in ('tu', 'yo', 'nos', 'el', 'pasado')}) for a in ('som', 'ati', 'man')} | dict(queremos_paz={k: r3(Pt[k]['man-10']) for k in ('tu', 'yo', 'nos', 'el')}, concierto={k: r3(Pt[k]['som-08']) for k in ('tu', 'yo', 'nos', 'el')})
    al = [('som', 1981), ('man', 1987)] + [(a, C.YEAR[a]) for a in ('fal', 'nin', 'ang', 'sue', 'rev', 'com', 'dra', 'cam')]
    J = pd.concat([P, Pt])
    R['tendencia_con_1981_y_1987'] = {}
    for k in ('tu', 'el', 'nos', 'yo'):
        m = [float(J[k][J.index.str[:3] == a].mean()) for a, _ in al]
        o = st.spearmanr([y_ for _, y_ in al], m)[0]
        q = np.array([st.spearmanr(range(len(m)), rng.permutation(m))[0] for _ in range(4000)])
        R['tendencia_con_1981_y_1987'][k] = dict(rho=r3(o), p=r3(((abs(q) >= abs(o) - 1e-9).sum() + 1) / 4001))
    # regrabaciones de 2025: ¿cambia la letra?
    Sn, _ = Q.carga('noc')
    nm = lambda s: re.sub(r'[^a-z0-9]', '', C.strip(re.sub(r'\s*[\(\[].*?[\)\]]', '', s)))
    R['regrabaciones_2025'] = {}
    for s, x in Sn.items():
        o = next((t for t in S if nm(S[t]['title']) == nm(x['title'])), None)
        if o is None: R['regrabaciones_2025'][x['title']] = None; continue
        a, b = [l['key'] for l in C.view(x['lines'], 'sinrep')], [l['key'] for l in C.view(S[o]['lines'], 'sinrep')]
        R['regrabaciones_2025'][x['title']] = dict(original=C.YEAR[o[:3]], lineas=[len(b), len(a)], lineas_2025_que_ya_estaban=r3(np.mean([any(C.near(u, w) for w in b) for u in a])))
    for a, b in R.items(): print(a, json.dumps(b, ensure_ascii=False))
    return R


if __name__ == '__main__':
    k = sys.argv[1]
    json.dump(dict(verbo=verbo, deriva=deriva, temas=temas, carrera=carrera)[k](), open(f'out/remate_{k}.json', 'w'), ensure_ascii=False, indent=1)

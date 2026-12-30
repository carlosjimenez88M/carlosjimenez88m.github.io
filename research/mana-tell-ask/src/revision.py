"""Comprobaciones hechas después de publicar, a raíz de cuatro revisiones críticas del artículo. Uso: revision.py <salida.json>

Ninguna estaba prevista: sirven para corregir lo que el artículo decía, no para confirmar nada. El corte de 2006 se eligió después de ver los discos.
Los p son a dos colas salvo donde se indica. Lee private/, out/ y data/verb_audit.csv (los verbos releídos a ciegas, sin palabras).
"""
import csv, itertools, json, sys
sys.path.insert(0, 'src')
import numpy as np, pandas as pd
import tags, corpus as C, contraste as Q, tiempos as T
from ordenes import parte

C.PRE.update({'Biografía': 'bio', 'Carta': 'car', 'Discurso': 'dis', 'Artículo': 'art'})
SEED, B, K3 = 20261229, 10000, ('pasado', 'adelante', 'giro')
CL = ('pasado', 'adelante', 'orden', 'futuro', 'presente', 'irreal')
EPOCAS = {'1990-2015': (1990, 2015), '1990-1995': (1990, 1995), '1997-2015': (1997, 2015), '1990-2006': (1990, 2006), '1997-2006': (1997, 2006), '2011-2015': (2011, 2015)}
anio = lambda s: C.YEAR[s[:3]]
en = lambda s, e: EPOCAS[e][0] <= anio(s) <= EPOCAS[e][1]
azar = lambda: np.random.default_rng(SEED)
r = lambda x, d=3: round(float(x), d)


def versos(S, U):
    """Una fila por verso distinto: canción, puesto, cuántos hay y verbos de cada clase."""
    F = []
    for s, x in S.items():
        L = C.view(x['lines'], 'sinrep')
        for k, l in enumerate(L):
            c, q = T.cuenta(U[l['text']]), parte(U[l['text']])
            F.append(dict(s=s, k=k, n=len(L), verbos=c['verbos'], pasado=c['pasado'], adelante=c['adelante'], orden=q['orden'], futuro=q['futuro'], presente=c['presente'], irreal=c['irreal']))
    return pd.DataFrame(F)


def bloques(S, V):
    D = {}
    for s, x in S.items():
        L, W = C.view(x['lines'], 'sinrep'), C.blocks(x['lines'], 'sinrep', 'win4') or []
        if len(W) < 4: continue
        pos, R = {l['i']: k for k, l in enumerate(L)}, V[V.s == s].set_index('k')
        D[s] = pd.DataFrame([R.loc[[pos[i] for i in b['idx']], ['verbos', *CL]].sum() for b in W]).assign(giro=lambda d: d.adelante - d.pasado)
    return D


def quintos(V, sin=0):
    """Por canción, parte de los verbos de cada quinto que es de cada clase, en %. sin = versos finales que se quitan antes de partir."""
    d = V.assign(n=V.n - sin)
    d = d[(d.k < d.n) & (d.n >= 5)]
    h = d.groupby(['s', d.k * 5 // d.n])[['verbos', *CL]].sum()
    return h[list(CL)].div(h.verbos.replace(0, np.nan), axis=0).mul(100).unstack()


def intervalo(v, rng, d=1):
    v = np.asarray(v, float)
    m = v[rng.integers(0, len(v), (B, len(v)))].mean(1)
    return dict(puntos=r(v.mean(), d), ic95=[r(x, d) for x in np.quantile(m, [.025, .975])])


def permuta(a, b, rng):
    v, n = np.r_[a, b], len(a)
    o = a.mean() - b.mean()
    w = v[np.argsort(rng.random((B, len(v))), axis=1)]
    q = w[:, :n].mean(1) - w[:, n:].mean(1)
    return dict(dif=r(o), p=r(((abs(q) >= abs(o) - 1e-12).sum() + 1) / (B + 1), 4))


def epocas(D):
    return {e: {k: T.pendiente({s: d for s, d in D.items() if en(s, e)}, k, azar()) for k in (*K3, 'orden', 'futuro')} for e in EPOCAS}


def corte(Z):
    """1997-2006 frente a 2011-2015, y el mismo p corregido por haber podido cortar los cinco discos en cuatro sitios."""
    R = {}
    for k in K3:
        z = Z[k][Z[k].index.map(anio) > 1995]
        y, v, rng = z.index.map(anio).to_numpy(), z.to_numpy(), azar()
        def mayor(w): return max(abs(w[y >= c].mean() - w[y < c].mean()) / np.sqrt(w.var(ddof=1) * (1 / (y >= c).sum() + 1 / (y < c).sum())) for c in (2002, 2006, 2011, 2015))
        o = mayor(v)
        R[k] = permuta(v[y < 2011], v[y >= 2011], rng) | dict(p_corregido=r((sum(mayor(rng.permutation(v)) >= o - 1e-12 for _ in range(B)) + 1) / (B + 1), 4))
    return R


def discos(Z):
    m = pd.DataFrame({k: Z[k].groupby(Z[k].index.map(anio)).mean() for k in K3})
    def signo(v): return r(np.mean([abs(np.mean(np.array(s) * v)) >= abs(v.mean()) - 1e-12 for s in itertools.product((1, -1), repeat=len(v))]), 4)
    R = dict(media={int(a): {k: r(x, 2) for k, x in f.items()} for a, f in m.iterrows()},
             n={int(a): {k: int((Z[k].index.map(anio) == a).sum()) for k in K3} for a in m.index},
             p_cambio_de_signo={n: {k: signo(m[k][i].to_numpy()) for k in K3} for n, i in (('cinco de prueba', m.index > 1995), ('ocho', m.index > 0), ('seis hasta 2006', m.index < 2011))})
    return R


def forma(V):
    """Quintos, y cambio del primero al último en puntos: media, mediana y cuántas canciones suben, bajan o no se mueven."""
    R, G, G4 = {}, quintos(V), quintos(V, 4)
    for e in EPOCAS:
        q, q4 = G[[en(s, e) for s in G.index]], G4[[en(s, e) for s in G4.index]]
        d = {k: (q[k][4] - q[k][0]).dropna() for k in CL}
        R[e] = dict(canciones=len(q), quintos={k: [r(q[k][i].mean(), 1) for i in range(5)] for k in CL}, n=len(d['pasado']), cambio={k: intervalo(d[k], azar()) for k in CL}, mediana={k: r(d[k].median(), 1) for k in CL},
                    canciones_que={k: dict(bajan=int((d[k] < 0).sum()), igual=int((d[k] == 0).sum()), suben=int((d[k] > 0).sum())) for k in ('pasado', 'adelante')},
                    sin_4_ultimos={k: intervalo((q4[k][4] - q4[k][0]).dropna(), azar()) for k in ('pasado', 'adelante')})
    h = V.assign(q=V.k * 5 // V.n).groupby(['s', 'q']).verbos.sum().unstack().fillna(0)
    R['verbos_por_quinto'] = dict(mediana=[r(h[i].median(), 1) for i in range(5)], ultimo_con_dos_o_menos=int((h[4] <= 2).sum()), ultimo_sin_verbos=int((h[4] == 0).sum()))
    return R


def recuentos(D, Z):
    """Cuántas canciones van de contar a pedir, cuántas con las dos mitades, y cuántas serían si el orden de los bloques diera igual."""
    R, rng = {}, azar()
    for e in EPOCAS:
        X = {s: d for s, d in D.items() if en(s, e)}
        g, dos = Z['giro'][[en(s, e) for s in Z['giro'].index]], lambda z: int(((z['pasado'] < -1e-9) & (z['adelante'] > 1e-9) & (z['giro'] > 1e-9)).sum())
        o = (int((g > 1e-9).sum()), dos(pd.DataFrame({k: Z[k][[en(s, e) for s in Z[k].index]] for k in K3})))
        q = []
        for _ in range(400):
            M = {s: d.iloc[rng.permutation(len(d))].reset_index(drop=True) for s, d in X.items()}
            z = {k: Q.z_cancion(M, k) for k in K3}
            q.append(((z['giro'] > 1e-9).sum(), dos(pd.DataFrame(z))))
        q = np.array(q)
        R[e] = dict(medibles=len(g), van_a_pedir=o[0], al_reves=int((g < -1e-9).sum()), por_azar=r(q[:, 0].mean(), 1), dos_mitades=o[1], dos_mitades_por_azar=r(q[:, 1].mean(), 1))
    return R


def ajuste(x, v, y, w):
    b, X = np.zeros(2), np.c_[np.ones(len(x)), x - .5]
    for _ in range(40):
        p = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))
        d = np.linalg.solve((X * (w * v * p * (1 - p))[:, None]).T @ X + 1e-9 * np.eye(2), X.T @ (w * (y - v * p)))
        b = b + d
        if abs(d).max() < 1e-8: break
    return b[1]


def momios():
    """Por cuánto se multiplican, del principio al final del texto, los momios de que un verbo sea de cada clase. Regresión logística; se remuestrean textos."""
    lee = lambda d: (C.load(f'private/{d}/lyrics.json'), json.load(open(f'private/{d}/ud.json')))
    S, U = Q.carga('base', 'ext')
    G = {f'Maná {e}': ({s: x for s, x in S.items() if en(s, e)}, U) for e in ('1990-2015', '1997-2015', '1990-2006', '2011-2015')}
    G |= dict(pop=Q.carga('pop'), rock=Q.carga('ref'), cartas=lee('car'), discursos=lee('dis'), biografías=lee('art'))
    R, V = {}, {g: versos(*x)[lambda d: d.verbos > 0] for g, x in G.items()}
    for k in ('pasado', 'adelante', 'orden', 'futuro'):
        R[k], M = {}, {}
        for g, d in V.items():
            c, ix = np.unique(d.s, return_inverse=True)
            x, v, y, rng = ((d.k + .5) / d.n).to_numpy(), d.verbos.to_numpy(float), d[k].to_numpy(float), azar()
            o = ajuste(x, v, y, np.ones(len(x)))
            M[g] = o, np.array([ajuste(x, v, y, np.bincount(rng.integers(0, len(c), len(c)), minlength=len(c)).astype(float)[ix]) for _ in range(2000)])
            R[k][g] = dict(por=r(np.exp(o), 2), ic95=[r(np.exp(q), 2) for q in np.quantile(M[g][1], [.025, .975])], casos=int(y.sum()), verbos=int(v.sum()))
        for g in M:
            if g == 'biografías': continue
            q = M[g][1] - np.random.default_rng(SEED + 1).permutation(M['biografías'][1])
            R[k][g]['p_frente_a_biografías'] = r(max(2 * min((q > 0).mean(), (q < 0).mean()), 1 / 2000), 3)
    return R


def familias():
    """Holm y Benjamini-Hochberg sobre las 6, 11 y 16 predicciones, con los p de una cola del estudio y con el doble."""
    o = lambda f: json.load(open(f'out/{f}.json'))
    a, b, d = o('confirmacion'), o('confirmacion2'), o('remate_deriva')['poemas']['win4']
    una = {h: a[h]['p'] for h in ('C1', 'C2', 'C3', 'C4', 'C5')} | {h: b[h]['p'] for h in ('H6', 'H7', 'H8', 'H9', 'H10', 'H11')}
    una |= {'H12': o('social')['H12']['p'], 'H13': o('final_rock')['segundo codificador']['p_una_cola'], 'H14': o('nosotros')['H14']['p_una_cola'], 'P1': d['P1']['p'], 'P2': d['P2']['p']}
    def ajusta(x):
        L, h, q, m = sorted(x.items(), key=lambda t: t[1]), {}, {}, 0
        for i, (n, p) in enumerate(L): h[n] = m = max(m, min(1, p * (len(L) - i)))
        m = 1
        for i, (n, p) in reversed(list(enumerate(L))): q[n] = m = min(m, p * len(L) / (i + 1))
        return {n: dict(p=r(x[n], 4), holm=r(h[n], 4), bh=r(q[n], 4)) for n in ('H6', 'H7')}
    F = {'6': [h for h in una if h[0] == 'H' and int(h[1:]) < 12], '11': [h for h in una if h[0] == 'C' or h[0] == 'H' and int(h[1:]) < 12], '16': list(una)}
    return {f'{n} pruebas, {cola}': ajusta({h: min(1, una[h] * (1 if h == 'C5' else c)) for h in hs}) for n, hs in F.items() for cola, c in (('una cola', 1), ('dos colas', 2))}


def sin_medir(V, Z):
    """Cuántas canciones quedan fuera de cada prueba y qué puntaje sale si se cuentan como cero."""
    n = V.groupby('s')[['pasado', 'adelante']].sum()
    return {e: {k: dict(medidas=int(len(z := Z[k][[en(s, e) for s in Z[k].index]])), media=r(z.mean()), fuera=(t := sum(en(s, e) for s in n.index)) - len(z), sin_un_caso=int((n[k][[en(s, e) and s not in z.index for s in n.index]] == 0).sum()), con_ceros=r(z.sum() / t)) for k in ('pasado', 'adelante')} for e in ('1990-2015', '1997-2015')}


def regla_de_signos():
    """La regla escrita pedía que el signo se mantuviera en otras ocho celdas y sin el último bloque. ¿Cuántos resultados debidos al azar la pasarían?
    Se barajan los versos distintos de cada una de las 59 canciones y se miran solo las barajas que dan p < 0,05 (una cola) en la medida principal."""
    S, U = Q.carga('ext')
    rng, CE, P, L2 = azar(), [(v, g) for v in ('sinrep', 'versos') for g in ('win4', 'estrofa', 'pausa', 'linea')], {}, {}
    for s, x in S.items():
        for v in ('sinrep', 'versos'):
            L = C.view(x['lines'], v)
            pos, R = {l['i']: k for k, l in enumerate(L)}, np.array([[(c := T.cuenta(U[l['text']]))['verbos'], c['pasado'], c['adelante']] for l in L], float)
            for g in ('win4', 'estrofa', 'pausa', 'linea'):
                W = [np.array([i]) for i in range(len(L))] if g == 'linea' else [np.array([pos[i] for i in b['idx']]) for b in C.blocks(x['lines'], v, g)]
                if len(W) >= 4: P[s, v, g] = R, W
        L2[s] = [l['i'] for l in C.view(x['lines'], 'sinrep')], [l['i'] for l in C.view(x['lines'], 'versos')]

    def z(R, W, k, o, sin):
        M = np.array([(R if o is None else R[o])[w].sum(0) for w in W])
        M = M[M[:, 0] > 0][:-1 if sin else None]
        if len(M) < 4: return np.nan
        y, t = M[:, k] / M[:, 0], np.arange(len(M), dtype=float)
        y, t = y - y.mean(), t - t.mean()
        q = np.sqrt((y ** 2).sum() * (t ** 2).sum())
        return np.nan if q < 1e-9 else y @ t / q * np.sqrt(len(y) - 1)

    def media(v, g, k, O=None, sin=False):
        x = np.array([z(*P[s, v, g], k, None if O is None else O[s, v], sin) for s in S if (s, v, g) in P])
        return np.nanmean(x), np.isfinite(x).sum()
    R = {}
    for n, k, sg in (('pasado', 1, -1), ('adelante', 2, 1)):
        tot = fp = ok = 0
        while fp < 200:
            tot, O = tot + 1, {}
            for s in S:
                a, b = L2[s]
                o = rng.permutation(len(a))
                sitio = {a[j]: i for i, j in enumerate(o)}
                O[s, 'sinrep'], O[s, 'versos'] = o, np.argsort([sitio.get(i, 1e6 + q) for q, i in enumerate(b)])
            m, c = media('sinrep', 'win4', k, O)
            if sg * m * np.sqrt(c) < 1.645: continue
            fp += 1
            ok += all(sg * media(v, g, k, O)[0] > 0 for v, g in CE) and sg * media('sinrep', 'win4', k, O, True)[0] > 0
        R[n] = dict(barajas=tot, falsos=fp, pasan_la_regla=r(ok / fp, 2))
    return R


def tercio(V):
    """En el último tercio de la letra, qué parte de lo que se pide es futuro (y no orden), y qué parte de todos los verbos es futuro, en canciones sociales y de amor."""
    tm, R = json.load(open('out/temas_94.json')), {}
    f = V[V.k * 3 // V.n == 2].groupby('s')[['orden', 'futuro']].sum()
    t = V.groupby('s')[['futuro', 'verbos']].sum()
    for c in ('c1', 'c2'):
        so, am = (lambda s: tm[s][c] in 'Ss'), (lambda s: tm[s][c] == 'A')
        for e, i in (('1995', lambda s: anio(s) == 1995), ('1990-1997', lambda s: anio(s) <= 1997), ('2002-2015', lambda s: anio(s) >= 2002)):
            p = f[(f.orden + f.futuro) > 0]
            a, b = p[[so(s) and i(s) for s in p.index]], p[[am(s) and i(s) for s in p.index]]
            x, y = (a.futuro / (a.futuro + a.orden)).to_numpy(), (b.futuro / (b.futuro + b.orden)).to_numpy()
            u, w = [(100 * t.futuro / t.verbos)[[g(s) and i(s) for s in t.index]].to_numpy() for g in (so, am)]
            R[f'{c} | {e}'] = dict(futuro_entre_lo_que_se_pide=dict(social=r(x.mean(), 2), amor=r(y.mean(), 2), **permuta(x, y, azar())), futuros_y_ordenes=dict(social=[int(a.futuro.sum()), int(a.orden.sum())], amor=[int(b.futuro.sum()), int(b.orden.sum())]),
                                   futuro_entre_todos_los_verbos=dict(social=r(u.mean(), 1), amor=r(w.mean(), 1), **permuta(u, w, azar())))
    return R


def auditoria(V):
    """Los verbos del primer y del último quinto, releídos por un modelo de lenguaje sin saber de qué extremo venían."""
    a = pd.DataFrame(csv.DictReader(open('data/verb_audit.csv', encoding='utf8')))
    a['q'] = a.fifth.astype(int)
    e = a[a.program != '']
    ask = lambda c: a[c] == 'forward'
    R = dict(verbos=len(e), clase_cambiada=r(100 * (e.program != e.checked).mean(), 1), por_extremo={q: r(100 * (d.program != d.checked).mean(), 1) for q, d in e.groupby('q')}, sin_ver=int((a.program == '').sum()),
             peticiones=dict(acierta=r(100 * (ask('program') & ask('checked')).sum() / ask('program').sum(), 0), encuentra=r(100 * (ask('program') & ask('checked')).sum() / ask('checked').sum(), 0)), cambio={})
    for n, col in (('programa', 'program'), ('releído', 'checked')):
        d = a[a[col] != '']
        t = pd.crosstab([d.song, d.q], d[col])
        p = t.div(t.sum(axis=1), axis=0).mul(100)[['past', 'forward']].unstack().dropna()
        for g in ('1990-2015', '1997-2015', '1990-2006', '2011-2015'):
            x = p[[en(s, g) for s in p.index]]
            R['cambio'][f'{g} | {n}'] = {k: intervalo(x[c][5] - x[c][1], azar()) for k, c in (('pasado', 'past'), ('adelante', 'forward'))}
    return R


def principio(V):
    """¿Abre el pasado la canción? Primer verso con verbo, primer quinto y canciones sin un solo pasado."""
    R = {}
    for e in EPOCAS:
        d = V[[en(s, e) for s in V.s]]
        p = d[d.verbos > 0].groupby('s').first()
        R[e] = dict(canciones=d.s.nunique(), primer_verbo_en_pasado=int((p.pasado > 0).sum()), algun_pasado_en_el_primer_quinto=int((d[d.k * 5 // d.n == 0].groupby('s').pasado.sum() > 0).sum()), sin_pasado=int((d.groupby('s').pasado.sum() == 0).sum()))
    return R


if __name__ == '__main__':
    S, U = Q.carga('base', 'ext')
    V = versos(S, U)
    D = bloques(S, V)
    Z = {k: Q.z_cancion(D, k) for k in K3}
    R = dict(epocas=epocas(D), corte_2006=corte(Z), discos=discos(Z), forma=forma(V), recuentos=recuentos(D, Z), momios=momios(), familias=familias(), sin_medir=sin_medir(V, Z), regla_de_signos=regla_de_signos(), ultimo_tercio=tercio(V), principio=principio(V), auditoria=auditoria(V))
    Sa, Ua = Q.carga('alt')
    R['otra_transcripcion'] = epocas(bloques(Sa, versos(Sa, Ua)))
    for k, v in R.items():
        print('\n' + k)
        for a, b in v.items(): print('  ', a, json.dumps(b, ensure_ascii=False))
    json.dump(R, open(sys.argv[1], 'w'), ensure_ascii=False, indent=1)

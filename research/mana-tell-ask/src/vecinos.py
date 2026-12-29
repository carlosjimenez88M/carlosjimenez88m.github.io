"""El vecino: textos que cuentan sin pedir (biografías) y textos que piden sin ser canción (cartas y discursos).
Uso: vecinos.py bajar                          textos públicos a private/{vec,car,dis} (no se publican; sí sus títulos)
     vecinos.py fijar <carpeta del almacén>    candado-9.json, antes de medir nada en ellos
     vecinos.py medir <salida.json>

Biografías: artículos destacados de Wikipedia en español cuyo elemento de Wikidata es un ser humano (P31 = Q5). Solo la entradilla.
Cartas:     Wikisource en español, «Epístolas por autor» y «Epístolas». De 80 a 800 palabras, 15 por autor como máximo, por orden alfabético.
Discursos:  Wikisource, «Discursos» y sus subcategorías, con la misma regla.
Una frase de prosa tiene las palabras de una ventana de cuatro versos, así que aquí el bloque es la frase.

El eje «contar <-> pedir» suma dos cosas, y una tercera frase con el mismo contenido las separa: contar -> describir -> pedir.
    a1  deja de contar   (de «cerró la puerta» a «la puerta está cerrada»), con a2 constante
    a2  pide             (de «la puerta está cerrada» a «cierra la puerta, por favor»), con a1 constante
"""
import datetime, hashlib, json, os, re, sys, time, urllib.parse, urllib.request
sys.path.insert(0, 'src')
import numpy as np

DESCRIBE = ["la puerta está cerrada", "vive en la casa", "me dice la verdad", "te llamo todos los días", "siempre llega tarde", "me ayuda con esto", "me espera en la esquina", "cada verano viajan juntos",
            "ella cuida a los niños", "me escucha con atención", "se queda todas las noches", "llora con frecuencia", "defiende su tierra", "tiene los ojos abiertos", "te busco por todas partes", "se levanta y camina"]
UA = {'User-Agent': 'carlosjimenez88m-blog-research/1.0 (https://carlosjimenez88m.github.io)'}
SEED, B, AUC_MIN = 20261229, 10000, .80


def api(host, **p):
    q = urllib.parse.urlencode(dict(format='json', formatversion=2, maxlag=5, **p)).encode()
    for k in range(5):
        try: return json.load(urllib.request.urlopen(urllib.request.Request(f'https://{host}/w/api.php', data=q, headers=UA), timeout=60))
        except Exception as e:
            if k == 4: raise
            time.sleep(3 * 2 ** k)


def miembros(host, cat, tipo='page'):
    out, c = [], {}
    while True:
        r = api(host, action='query', list='categorymembers', cmtitle=cat, cmlimit=500, cmtype=tipo, **c)
        out += [x['title'] for x in r['query']['categorymembers'] if tipo == 'subcat' or x['ns'] == 0]
        c = r.get('continue')
        if not c: return out


def frases(t):
    t = re.sub(r'^=+.*?=+\s*$', '', t, flags=re.M)
    t = re.sub(r'\b([A-ZÁÉÍÓÚÑ][\wáéíóúñª]{0,2}|etc|pág|vol|núm|art|cap|n|c|a|h|m|s|fr)\.', r'\1', t)      # abreviaturas: no cierran frase
    F = re.split(r'(?<=[.!?…])["»”)]*\s+(?=[A-ZÁÉÍÓÚÑ¿¡«"“—(\d])|;\s+|\n+', t)
    return [x for x in (re.sub(r'\s+', ' ', f).strip() for f in F) if len(re.findall(r'[a-záéíóúüñ]+', x.lower())) >= 3]


def guarda(d, album, T):
    os.makedirs(d, exist_ok=True)
    J = {f'{album}|{k:03d}': dict(album=album, title=t, plain='\n'.join(frases(x)), n=k, itunes_seconds=0, synced=None) for k, (t, x) in enumerate(T, 1)}
    json.dump(J, open(d + '/lyrics.json', 'w'), ensure_ascii=False)
    n = [len(j['plain'].splitlines()) for j in J.values()]
    print(album, len(J), 'textos | frases por texto: mediana', int(np.median(n)), 'rango', min(n), max(n))


def biografias():
    W = 'es.wikipedia.org'
    A = miembros(W, 'Categoría:Wikipedia:Artículos destacados')
    q = {}
    for i in range(0, len(A), 50):
        for p in api(W, action='query', prop='pageprops', ppprop='wikibase_item', titles='|'.join(A[i:i + 50]))['query']['pages']:
            if 'pageprops' in p: q[p['pageprops']['wikibase_item']] = p['title']
    s = 'SELECT ?i WHERE { VALUES ?i { ' + ' '.join('wd:' + x for x in q) + ' } ?i wdt:P31 wd:Q5 }'
    r = json.load(urllib.request.urlopen(urllib.request.Request('https://query.wikidata.org/sparql?format=json', data=urllib.parse.urlencode(dict(query=s)).encode(), headers=UA), timeout=90))
    H = sorted({q[b['i']['value'].rsplit('/', 1)[1]] for b in r['results']['bindings']})
    print(len(A), 'destacados;', len(H), 'personas')
    X = {}
    for i in range(0, len(H), 20):
        for p in api(W, action='query', prop='extracts', exintro=1, explaintext=1, exlimit=20, titles='|'.join(H[i:i + 20]))['query']['pages']: X[p['title']] = p.get('extract', '')
    guarda('private/vec', 'Biografía', [(t, X[t]) for t in H if len(frases(X.get(t, ''))) >= 4])


def wikisource(d, album, raiz, hojas):
    """Páginas de la categoría y de las subcategorías de `raiz`. El tope de 15 rige en las subcategorías, que son por autor."""
    H, visto, L = 'es.wikisource.org', set(), []
    for c in miembros(H, raiz, 'subcat') + [hojas]:
        k = 0
        for t in sorted(miembros(H, c)):
            if t in visto: continue
            visto.add(t)
            if c != hojas and k >= 15: continue
            x = api(H, action='query', prop='extracts', explaintext=1, titles=t)['query']['pages'][0].get('extract', '')
            if 80 <= len(x.split()) <= 800 and len(frases(x)) >= 4:
                L.append((t, x))
                k += 1
    guarda(d, album, L)


def bajar():
    if not os.path.exists('private/vec/lyrics.json'): biografias()
    if not os.path.exists('private/car/lyrics.json'): wikisource('private/car', 'Carta', 'Categoría:Epístolas por autor', 'Categoría:Epístolas')
    if not os.path.exists('private/dis/lyrics.json'): wikisource('private/dis', 'Discurso', 'Categoría:Discursos', 'Categoría:Discursos')


def fijar(d):
    j = dict(fijado=datetime.datetime.now().astimezone().isoformat(timespec='seconds'), zona='America/El_Salvador (UTC-6)', sha256={'vecinos.py': hashlib.sha256(open(__file__, 'rb').read()).hexdigest()},
             visto='que el eje contar <-> pedir gira en 29 biografías tanto como en las canciones (revisión de otro agente, +0,51); los textos bajados se contaron, no se leyeron ni se midieron',
             no_visto='ninguna medida en estas biografías, cartas ni discursos; ninguna proyección de las frases que describen',
             predicciones=dict(V1='biografías: el eje contar -> pedir sube (repite lo que vio la revisión)', V2='biografías: órdenes, ruegos y futuros no suben (gramática)', V3='biografías: a2 no sube',
                               V4='Maná, 59 canciones nuevas: a2 sube', V5='a2 sube más en Maná que en las biografías', V6='cartas y discursos: suben el eje, a2 y órdenes, ruegos y futuros (primero cuentan, después piden)'))
    json.dump(j, open(d + '/candado-9.json', 'w'), ensure_ascii=False, indent=1)
    print(j['fijado'])


def polos():
    """Coordenadas (a1, a2) de cada modelo y su validación con las frases que no se usaron para construirlas."""
    import carrera as K, embed as M
    from eje_giro import PARES
    pide, cuenta = [p[0] for p in PARES], [p[1] for p in PARES]
    T = {M.h(t): t for t in pide + cuenta + DESCRIBE}
    C, val = {}, {}
    for m in K.ALL:
        V = M.encode(T, m, 'private/ejes')
        X = {k: np.stack([V[M.h(t)] for t in L]).astype(float) for k, L in dict(cuenta=cuenta, describe=DESCRIBE, pide=pide).items()}
        def coord(ix):
            mu = {k: x[ix].mean(0) for k, x in X.items()}
            W = np.c_[mu['describe'] - mu['cuenta'], mu['pide'] - mu['describe']]
            return W @ np.linalg.inv(W.T @ W)
        a = dict(a1_describe_cuenta=[], a1_pide_describe=[], a2_pide_describe=[], a2_describe_cuenta=[])
        for tr, te in ((0, 1), (1, 0)):
            P = {k: x[te::2] @ coord(np.arange(tr, 16, 2)) for k, x in X.items()}
            for n in a:
                j, hi, lo = int(n[1]) - 1, *n[3:].split('_')
                a[n].append(np.mean([x > y for x in P[hi][:, j] for y in P[lo][:, j]]))
        val[m] = {n: round(float(np.mean(v)), 2) for n, v in a.items()}
        C[m] = coord(np.arange(16))
    return C, val


def pendientes(S, U, E, C, g='win4', v='sinrep'):
    """z por canción de a1 y a2, descontada la longitud del bloque; media de los tres modelos densos, y MiniLM aparte."""
    import arcs as A, carrera as K, pandas as pd
    G = {}
    for m, W in C.items():
        Z = {s: (X @ W, np.log([b['n'] for b in Bl])) for s, (X, Bl) in A.vectors(S, U, E, m, v, g).items() if len(Bl) >= 4}
        l = np.concatenate([q[1] - q[1].mean() for q in Z.values()])
        for j in (0, 1):
            y = np.concatenate([q[0][:, j] - q[0][:, j].mean() for q in Z.values()])
            beta = y @ l / (l @ l)
            G[m, f'a{j + 1}'] = pd.Series({s: K.zr(a[:, j] - beta * b) for s, (a, b) in Z.items()})
    D = pd.DataFrame(G)
    return pd.DataFrame({a: D[[(m, a) for m in K.DENSE if m in C]].mean(axis=1) for a in ('a1', 'a2')} | {f'minilm_{a}': D['minilm', a] for a in ('a1', 'a2') if 'minilm' in C})


def media(x):
    from scipy import stats as st
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return dict(n=len(x), z=round(float(x.mean()), 3), ic95=[round(float(q), 3) for q in st.t.interval(.95, len(x) - 1, x.mean(), st.sem(x))], p=float(f'{st.ttest_1samp(x, 0).pvalue:.2g}'))


def medir(out):
    import pandas as pd
    import tags, carrera as K, contraste as Q, corpus as C, embed as M, eje_giro2 as E2, tiempos as TV
    C.PRE.update({'Biografía': 'bio', 'Carta': 'car', 'Discurso': 'dis'})
    rng = np.random.default_rng(SEED)
    cor, val = polos()
    print('AUC en frases no usadas (a1 debe separar solo describe/cuenta; a2, solo pide/describe)')
    for m, v in val.items(): print('  ', m, v)
    cor = {m: c for m, c in cor.items() if val[m]['a2_pide_describe'] >= AUC_MIN and val[m]['a1_describe_cuenta'] >= AUC_MIN}
    ax, _ = E2.ejes()
    R, Z, sets = dict(AUC=val, modelos=list(cor)), {}, {'Maná': ['private/base', 'private/ext'], 'pop': ['private/pop'], 'rock': ['private/ref'], 'poemas': ['private/poe'], 'biografías': ['private/vec'], 'cartas': ['private/car'], 'discursos': ['private/dis']}
    for g, ds in sets.items():
        prosa = g in ('biografías', 'cartas', 'discursos')
        if prosa:
            S = C.load(ds[0] + '/lyrics.json')
            U, T = json.load(open(ds[0] + '/ud.json')), {M.h(l['text']): l['text'] for s in S.values() for l in s['lines']}
            E = {m: M.encode(T, m, ds[0]) for m in K.ALL}
        else: S, U, E = K.load_all(ds)
        partes = {g: S} if g != 'poemas' else {n: {s: x for s, x in S.items() if s[:3] == t} for n, t in (('Samaniego', 'sam'), ('Bécquer', 'bec'))}
        if g == 'Maná': partes['Maná nuevas (59)'] = {s: x for s, x in S.items() if C.YEAR[s[:3]] > 1995}
        seg = 'linea' if prosa else 'win4'
        eje, pol = E2.por_cancion(S, U, E, ax, 'sinrep', seg), pendientes(S, U, E, cor, seg)
        lin = pendientes(S, U, E, cor, 'linea') if g == 'Maná' else None
        for n, s in partes.items():
            D = Q.bloques(s, U, 'sinrep', seg)
            ok = [x for x in pol.index if x in s]
            Z[n] = pd.concat([pol.loc[ok], eje.loc[ok, ['giro']].rename(columns=dict(giro='eje'))], axis=1).join(pd.DataFrame({k: Q.z_cancion(D, k) for k in ('pasado', 'adelante', 'giro')}))
            R[n] = dict(textos=len(s), perfil=Q.perfil(s, U), z={k: media(Z[n][k]) for k in Z[n]}, sin_ultimo={k: TV.pendiente(TV.bloques(s, U, 'sinrep', seg, True), k, rng) for k in ('pasado', 'adelante')})
            if lin is not None: R[n]['por_linea'] = {k: media(lin.loc[ok, k]) for k in ('a1', 'a2')}
            print(f"\n{n}: {len(s)} | quintos pasado {R[n]['perfil']['pasado']} adelante {R[n]['perfil']['adelante']} (n {R[n]['perfil']['n']})")
            for k, r in R[n]['z'].items(): print(f"   {k:10s} {r['z']:+.2f} [{r['ic95'][0]:+.2f}; {r['ic95'][1]:+.2f}] p {r['p']} n {r['n']}")
            print('   sin el último bloque', R[n]['sin_ultimo'], R[n].get('por_linea', ''))
    R['diferencias'] = {f'{a} - {b}': {k: Q.dif(Z[a][k].dropna().to_numpy(), Z[b][k].dropna().to_numpy(), rng) for k in ('a1', 'a2', 'eje', 'pasado', 'adelante', 'giro')}
                        for a, b in (('Maná', 'biografías'), ('Maná nuevas (59)', 'biografías'), ('pop', 'biografías'), ('rock', 'biografías'), ('Samaniego', 'biografías'), ('cartas', 'biografías'), ('discursos', 'biografías'), ('Maná', 'cartas'))}
    print('\ndiferencias')
    for k, v in R['diferencias'].items(): print('  ', k, {a: (b['dif'], b['p']) for a, b in v.items()})
    json.dump(R, open(out, 'w'), ensure_ascii=False, indent=1)
    pd.concat(Z).to_csv(out.replace('.json', '_z.csv'))


if __name__ == '__main__': dict(bajar=bajar, fijar=fijar, medir=medir)[sys.argv[1]](*sys.argv[2:])

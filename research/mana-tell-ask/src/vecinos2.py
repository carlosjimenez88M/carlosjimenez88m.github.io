"""El vecino difícil: la biografía entera. La entradilla casi no sale del pasado; un artículo completo sí puede dejarlo sin pedir nada.
Uso: vecinos2.py bajar | vecinos2.py fijar <carpeta del almacén> | vecinos2.py medir <salida.json>

Las mismas 305 biografías de vecinos.py, enteras, hasta la primera sección de notas o referencias. De cada una, 20 frases a la misma distancia."""
import datetime, hashlib, json, os, re, sys, time
sys.path.insert(0, 'src')
import numpy as np
import vecinos as V

FIN = re.compile(r'^=+\s*(véase también|notas.*|referencias.*|bibliografía.*|enlaces externos|fuentes.*|obras?|filmografía.*|discografía.*|premios.*|publicaciones.*|anexos?)\s*=+\s*$', re.I | re.M)
N = 20


def bajar():
    T = [x['title'] for x in json.load(open('private/vec/lyrics.json')).values()]
    L = []
    for t in T:
        x = V.api('es.wikipedia.org', action='query', prop='extracts', explaintext=1, titles=t)['query']['pages'][0].get('extract', '')
        m = FIN.search(x)
        F = V.frases(x[:m.start()] if m else x)
        if len(F) >= N: L.append((t, F))
    os.makedirs('private/art', exist_ok=True)
    J = {f'Artículo|{k:03d}': dict(album='Artículo', title=t, plain='\n'.join(F[i] for i in np.round(np.linspace(0, len(F) - 1, N)).astype(int)), n=k, itunes_seconds=0, synced=None) for k, (t, F) in enumerate(L, 1)}
    json.dump(J, open('private/art/lyrics.json', 'w'), ensure_ascii=False)
    print(len(J), 'artículos; frases en total, mediana', int(np.median([len(F) for _, F in L])))


def fijar(d):
    j = dict(fijado=datetime.datetime.now().astimezone().isoformat(timespec='seconds'), zona='America/El_Salvador (UTC-6)', sha256={'vecinos2.py': hashlib.sha256(open(__file__, 'rb').read()).hexdigest()},
             visto='vecinos.py entero: en las entradillas el eje baja (-0,23) y no repite el +0,51 de la revisión', no_visto='ninguna medida en los artículos completos',
             predicciones=dict(W1='el eje contar -> pedir sube, porque el artículo deja el pasado', W2='a1 sube y a2 no', W3='órdenes, ruegos y futuros no suben'))
    json.dump(j, open(d + '/candado-10.json', 'w'), ensure_ascii=False, indent=1)
    print(j['fijado'])


def medir(out):
    import pandas as pd
    import tags, carrera as K, contraste as Q, corpus as C, embed as M, eje_giro2 as E2, tiempos as TV
    C.PRE.update({'Artículo': 'art', 'Biografía': 'bio', 'Carta': 'car', 'Discurso': 'dis'})
    rng = np.random.default_rng(V.SEED)
    cor, _ = V.polos()
    ax, _ = E2.ejes()
    S, U = C.load('private/art/lyrics.json'), json.load(open('private/art/ud.json'))
    T = {M.h(l['text']): l['text'] for s in S.values() for l in s['lines']}
    E = {m: M.encode(T, m, 'private/art') for m in K.ALL}
    pol, eje = V.pendientes(S, U, E, cor, 'linea'), E2.por_cancion(S, U, E, ax, 'sinrep', 'linea')
    D = Q.bloques(S, U, 'sinrep', 'linea')
    Z = pd.concat([pol, eje[['giro']].rename(columns=dict(giro='eje'))], axis=1).join(pd.DataFrame({k: Q.z_cancion(D, k) for k in ('pasado', 'adelante', 'giro')}))
    R = dict(artículos=dict(textos=len(S), perfil=Q.perfil(S, U), z={k: V.media(Z[k]) for k in Z}))
    A = pd.read_csv('out/vecinos_z.csv', index_col=[0, 1])
    R['diferencias'] = {f'{a} - artículos': {k: Q.dif(A.loc[a][k].dropna().to_numpy(), Z[k].dropna().to_numpy(), rng) for k in ('a1', 'a2', 'eje', 'pasado', 'adelante', 'giro')} for a in ('Maná', 'Maná nuevas (59)', 'pop', 'rock', 'Samaniego', 'cartas', 'discursos')}

    # lo que aguanta sin el último bloque, también con los embeddings
    R['sin_ultimo_a2'] = {}
    for g, ds, seg in (('Maná', ['private/base', 'private/ext'], 'win4'), ('cartas', ['private/car'], 'linea')):
        if g == 'Maná': s, u, e = K.load_all(ds)
        else: s, u, e = C.load(ds[0] + '/lyrics.json'), None, {m: dict(np.load(f'{ds[0]}/emb_{m}.npz')) for m in K.ALL}
        import arcs
        G = {}
        for m, W in cor.items():
            z = {x: (X @ W, np.log([b['n'] for b in B])) for x, (X, B) in arcs.vectors(s, u, e, m, 'sinrep', seg).items() if len(B) >= 5}
            z = {x: (a[:-1], b[:-1]) for x, (a, b) in z.items()}
            l = np.concatenate([q[1] - q[1].mean() for q in z.values()])
            for j in (0, 1):
                y = np.concatenate([q[0][:, j] - q[0][:, j].mean() for q in z.values()])
                G[m, j] = pd.Series({x: K.zr(a[:, j] - (y @ l / (l @ l)) * b) for x, (a, b) in z.items()})
        t = {f'a{j + 1}': pd.concat([G[m, j] for m in K.DENSE if m in cor], axis=1).mean(axis=1) for j in (0, 1)}
        R['sin_ultimo_a2'][g] = {k: V.media(v) for k, v in t.items()}
        if g == 'Maná': R['sin_ultimo_a2']['Maná nuevas (59)'] = {k: V.media(v[[x for x in v.index if C.YEAR[x[:3]] > 1995]]) for k, v in t.items()}
    print('quintos', R['artículos']['perfil'])
    for k, r in R['artículos']['z'].items(): print(f"   {k:10s} {r['z']:+.2f} [{r['ic95'][0]:+.2f}; {r['ic95'][1]:+.2f}] p {r['p']} n {r['n']}")
    for k, v in R['diferencias'].items(): print('  ', k, {a: (b['dif'], b['p']) for a, b in v.items()})
    print('sin el último bloque', json.dumps(R['sin_ultimo_a2'], ensure_ascii=False))
    json.dump(R, open(out, 'w'), ensure_ascii=False, indent=1)
    Z.to_csv(out.replace('.json', '_z.csv'))


if __name__ == '__main__': dict(bajar=bajar, fijar=fijar, medir=medir)[sys.argv[1]](*sys.argv[2:])

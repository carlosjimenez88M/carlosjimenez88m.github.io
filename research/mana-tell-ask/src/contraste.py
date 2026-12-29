"""¿Es de Maná o de cualquier canción? El giro del pasado al ruego en otras 16 bandas y en poemas.
Uso: contraste.py <salida.json>        lee private/{base,ext,tem,ref,poe}; solo necesita lyrics.json y ud.json

giro = (adelante - pasado) / verbos, por bloque; pendiente a lo largo de la canción como en tiempos.py
"""
import json, sys
sys.path.insert(0, 'src')
import numpy as np, pandas as pd
from scipy import stats as st
import tags, corpus as C, features as F, tiempos as T

SEED, B = 20261229, 10000
K3 = ('pasado', 'adelante', 'giro')


def carga(*ds):
    S, U = {}, {}
    for d in ds:
        S.update(C.load(f'private/{d}/lyrics.json'))
        U.update(json.load(open(f'private/{d}/ud.json')))
    return S, U


def z_cancion(D, k):
    """z por canción, sin promediar (misma regla de inclusión que tiempos.pendiente)."""
    out = {}
    for s, d in D.items():
        v = d.verbos.to_numpy(float)
        if (v > 0).sum() < 3: continue
        x = np.divide(d[k].to_numpy(float), v, out=np.full(len(v), np.nan), where=v > 0)
        x = np.where(np.isnan(x), np.nanmean(x), x)
        x = x - x.mean()
        n, t = len(x), np.arange(len(x)) - (len(x) - 1) / 2
        if np.linalg.norm(x) > 1e-9: out[s] = float(x @ t / np.linalg.norm(x) / np.linalg.norm(t) * np.sqrt(n - 1))
    return pd.Series(out, dtype=float)


def bloques(S, U, v, g):
    D = T.bloques(S, U, v, g)
    for d in D.values(): d['giro'] = d.adelante - d.pasado
    return D


def perfil(S, U, q=5):
    """Proporción media por quinto de las líneas únicas (se suman los verbos de cada canción y se promedian canciones)."""
    R = {k: [] for k in ('pasado', 'adelante')}
    for s in S:
        L = C.view(S[s]['lines'], 'sinrep')
        if len(L) < 10: continue
        d = pd.DataFrame([T.cuenta(U[l['text']]) for l in L]).groupby(np.arange(len(L)) * q // len(L)).sum()
        for k in R: R[k].append((d[k] / d.verbos.replace(0, np.nan)).to_numpy())
    return {k: [round(float(x), 3) for x in np.nanmean(np.array(v), axis=0)] for k, v in R.items()} | dict(n=len(R['pasado']))


def dif(a, b, rng):
    v, k = np.r_[a, b], len(a)
    o = a.mean() - b.mean()
    q = np.array([(lambda w: w[:k].mean() - w[k:].mean())(rng.permutation(v)) for _ in range(B)])
    return dict(dif=round(float(o), 3), p=round(float(((abs(q) >= abs(o) - 1e-12).sum() + 1) / (B + 1)), 4), n=[len(a), len(b)])


if __name__ == '__main__':
    rng = np.random.default_rng(SEED)
    G = {'Maná 1990-2015': carga('base', 'ext'), 'Maná 1981-1987': carga('tem'), 'otras 16 bandas': carga('ref')}
    P = carga('poe')
    G['Samaniego'] = ({s: x for s, x in P[0].items() if s[:3] == 'sam'}, P[1])
    G['Bécquer'] = ({s: x for s, x in P[0].items() if s[:3] == 'bec'}, P[1])
    R, Z = {}, {}
    for g, (S, U) in G.items():
        R[g] = dict(n=len(S), perfil=perfil(S, U), celdas={})
        for v in ('sinrep', 'versos'):
            for c in ('win4', 'estrofa', 'pausa', 'linea'):
                D = bloques(S, U, v, c)
                if len(D) < 5: continue
                R[g]['celdas'][f'{v}|{c}'] = {k: T.pendiente(D, k, rng) for k in K3}
                if (v, c) == ('sinrep', 'win4'): Z[g] = {k: z_cancion(D, k) for k in K3}
        R[g]['sin_ultimo'] = {k: T.pendiente({s: d.assign(giro=d.adelante - d.pasado) for s, d in T.bloques(S, U, 'sinrep', 'win4', True).items()}, k, rng) for k in K3}
        print(f"\n{g}: {len(S)} textos | quintos: pasado {R[g]['perfil']['pasado']} adelante {R[g]['perfil']['adelante']}")
        for c, r in list(R[g]['celdas'].items()) + [('sin último', R[g]['sin_ultimo'])]: print(f'  {c:15s}', '  '.join(f"{k} {x['z']:+.2f} (n{x['n']} p{x['p']:.3f})" for k, x in r.items()))
    R['comparacion'] = {g: {k: dif(Z['Maná 1990-2015'][k].to_numpy(), Z[g][k].to_numpy(), rng) for k in K3} for g in list(G)[1:]}
    print('\nManá 1990-2015 menos cada grupo'); [print('  ', g, json.dumps(r)) for g, r in R['comparacion'].items()]
    Rf = Z['otras 16 bandas']
    R['por_banda'] = {b: {k: [round(float(Rf[k][[s for s in Rf[k].index if s[:3] == t]].mean()), 2), int(sum(s[:3] == t for s in Rf[k].index))] for k in K3} for b, t in tags.BANDAS.items()}
    print('\npor banda (giro)', {b: r['giro'] for b, r in sorted(R['por_banda'].items(), key=lambda x: -x[1]['giro'][0])})
    Zm = Z['Maná 1990-2015']
    R['por_disco'] = {a: {k: [round(float(Zm[k][[s for s in Zm[k].index if s[:3] == a]].mean()), 2), int(sum(s[:3] == a for s in Zm[k].index))] for k in K3} for a in ('fal', 'nin', 'ang', 'sue', 'rev', 'com', 'dra', 'cam')}
    print('\npor disco', json.dumps(R['por_disco'], ensure_ascii=False))
    # nivel medio de cada rasgo: Maná frente a las bandas, con la banda como unidad
    M = {}
    for g in ('Maná 1990-2015', 'otras 16 bandas'):
        S, U = G[g]
        q = F.lines(S, U)
        p = q[~q.rep].groupby('song').apply(F.person, include_groups=False)
        N = pd.DataFrame({s: pd.DataFrame([T.cuenta(U[l['text']]) for l in C.view(S[s]['lines'], 'sinrep')]).sum() for s in S}).T
        p['pasado'], p['adelante'] = N.pasado / N.verbos, N.adelante / N.verbos
        M[g] = p
    mb = M['otras 16 bandas'].groupby(lambda s: s[:3])[['tu', 'yo', 'nos', 'el', 'pasado', 'adelante']].mean()
    R['nivel'] = {k: dict(mana=round(float(M['Maná 1990-2015'][k].mean()), 3), bandas_media=round(float(mb[k].mean()), 3), bandas_rango=[round(float(mb[k].min()), 3), round(float(mb[k].max()), 3)], bandas_por_encima=int((mb[k] > M['Maná 1990-2015'][k].mean()).sum())) for k in mb}
    print('\nnivel medio', *[f'{k}: {json.dumps(v, ensure_ascii=False)}' for k, v in R['nivel'].items()], sep='\n  ')
    json.dump(R, open(sys.argv[1], 'w'), ensure_ascii=False, indent=1)
    pd.concat({g: pd.DataFrame(z) for g, z in Z.items()}).to_csv(sys.argv[1].replace('.json', '_z.csv'))

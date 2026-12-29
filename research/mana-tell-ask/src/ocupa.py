"""¿Qué ocupa el lugar que deja el pasado? Cambio en la proporción de verbos, del primer quinto del texto al último.
Uso: ocupa.py <salida.json>
Exploratorio: se escribió después de ver en vecinos2.py que las biografías enteras giran, en desviaciones típicas, tanto como las canciones.
Una pendiente en desviaciones típicas dice si algo sube con regularidad; no dice cuánto. Aquí se cuenta cuánto."""
import json, sys
sys.path.insert(0, 'src')
import numpy as np, pandas as pd
import tags, corpus as C, contraste as Q, tiempos as T
from ordenes import parte

C.PRE.update({'Biografía': 'bio', 'Carta': 'car', 'Discurso': 'dis', 'Artículo': 'art'})
K = ['pasado', 'orden', 'futuro', 'irreal', 'presente']
B = 10000


def lee(d): return C.load(f'private/{d}/lyrics.json'), json.load(open(f'private/{d}/ud.json'))


def cuenta(W):
    r, p = T.cuenta(W), parte(W)
    return dict(pasado=r['pasado'], orden=p['orden'], futuro=p['futuro'], irreal=r['irreal'], presente=r['presente'], verbos=r['verbos'])


def cambios(S, U, sin=0):
    """Por texto: quintos y último quinto menos primero, en puntos porcentuales. sin = líneas finales que se quitan antes de partir."""
    q, F, tot = {}, {}, pd.Series(0, index=K + ['verbos'])
    for s, x in S.items():
        L = C.view(x['lines'], 'sinrep')
        L = L[:-sin] if sin else L
        d = pd.DataFrame([cuenta(U[l['text']]) for l in L])
        tot = tot + d.sum()
        if len(L) < 10: continue
        h = d.groupby(np.arange(len(L)) * 5 // len(L)).sum()
        q[s] = h[K].div(h.verbos.replace(0, np.nan), axis=0)
        if h.verbos[0] and h.verbos[4]: F[s] = 100 * (q[s].iloc[4] - q[s].iloc[0])
    F = pd.DataFrame(F).T
    F.insert(1, 'adelante', F.orden + F.futuro)
    return np.array([v.to_numpy() for v in q.values()]), F, tot


def resumen(F, rng):
    X = F.to_numpy()
    b = np.array([X[rng.integers(0, len(X), len(X))].mean(axis=0) for _ in range(B)])
    return {k: dict(puntos=round(float(X[:, i].mean()), 1), ic95=[round(float(v), 1) for v in np.quantile(b[:, i], [.025, .975])]) for i, k in enumerate(F.columns)}


def main(out):
    rng, R, D = np.random.default_rng(Q.SEED), {}, {}
    M, P = Q.carga('base', 'ext'), Q.carga('poe')
    sub = lambda X, f: ({s: x for s, x in X[0].items() if f(s)}, X[1])
    G = {'Maná': M, 'Maná primeras (35)': sub(M, lambda s: C.YEAR[s[:3]] <= 1995), 'Maná nuevas (59)': sub(M, lambda s: C.YEAR[s[:3]] > 1995), 'pop': Q.carga('pop'), 'rock': Q.carga('ref'),
         'Samaniego': sub(P, lambda s: s[:3] == 'sam'), 'Bécquer': sub(P, lambda s: s[:3] != 'sam'), 'cartas': lee('car'), 'discursos': lee('dis'), 'biografías (entradilla)': lee('vec'), 'biografías (artículo)': lee('art')}
    for g, (S, U) in G.items():
        q, F, tot = cambios(S, U)
        D[g] = F
        R[g] = dict(textos=len(S), n=len(F), verbos=int(tot.verbos), del_total={k: round(float(tot[k] / tot.verbos), 4) for k in K},
                    quintos={k: [round(float(v), 3) for v in np.nanmean(q, axis=0)[:, i]] for i, k in enumerate(K)}, cambio=resumen(F, rng), sin_4_ultimas=resumen(cambios(S, U, 4)[1], rng))
        print(f"{g:24s} n {len(F):3d} ", {k: (v['puntos'], v['ic95']) for k, v in R[g]['cambio'].items() if k not in ('orden', 'futuro')}, '| sin las 4 últimas líneas: pasado', R[g]['sin_4_ultimas']['pasado']['puntos'], 'adelante', R[g]['sin_4_ultimas']['adelante'])
    R['menos biografías (artículo)'] = {a: {k: Q.dif(D[a][k].to_numpy(), D['biografías (artículo)'][k].to_numpy(), rng) for k in ('pasado', 'adelante', 'presente')} for a in D if not a.startswith('biog')}
    for a, v in R['menos biografías (artículo)'].items(): print('  ', a, '- biografías', {k: (x['dif'], x['p']) for k, x in v.items()})
    pd.concat(D).round(2).to_csv(out.replace('.json', '_textos.csv'))
    json.dump(R, open(out, 'w'), ensure_ascii=False, indent=1)


if __name__ == '__main__': main(sys.argv[1])

"""¿Piden o prometen? La clase «adelante» partida en orden o ruego y futuro. Uso: ordenes.py <salida.json>
Descriptivo: se separó después de ver el resultado conjunto."""
import json, sys
sys.path.insert(0, 'src')
import numpy as np, pandas as pd
import tags, corpus as C, contraste as Q, tiempos as T, persona as P, features as F


def parte(W):
    """futuro = simple o «voy a + infinitivo»; orden = el resto de «adelante» (imperativo afirmativo o negado)."""
    r = T.cuenta(W)
    fut, ix = 0, {w['i']: k for k, w in enumerate(W)}
    for i, p, c, mood in P.marks(W):
        if c != 'verbo': continue
        k, w = ix[i], W[ix[i]]
        f, t = P.feats(w['m']), w['t'].lower()
        inf = any('VerbForm=Inf' in x['m'] for x in W[k + 2:k + 4])
        a = [x['t'].lower() for x in W[k + 1:k + 2]] == ['a']
        if t in ('va', 'vá') and not (a and inf): continue
        fut += mood != 'Imp' and (f.get('Tense') == 'Fut' or (f.get('Mood') not in ('Sub', 'Cnd') and f.get('Tense') not in ('Past', 'Imp') and F.lemma(w) == 'ir' and a and inf))
    return dict(futuro=fut, orden=r['adelante'] - fut, verbos=r['verbos'], pasado=r['pasado'], otros=r['presente'] + r['irreal'])


def main(out):
    rng, R = np.random.default_rng(Q.SEED), {}
    M = Q.carga('base', 'ext')
    G = {'Maná': M, 'Maná nuevas': ({s: x for s, x in M[0].items() if C.YEAR[s[:3]] > 1995}, M[1]), 'pop': Q.carga('pop'), 'rock': Q.carga('ref')}
    for g, (S, U) in G.items():
        q, D = {k: [] for k in ('orden', 'futuro', 'pasado', 'otros')}, {}
        for s, x in S.items():
            L = C.view(x['lines'], 'sinrep')
            d = pd.DataFrame([parte(U[l['text']]) for l in L])
            if len(L) >= 10:
                h = d.groupby(np.arange(len(L)) * 5 // len(L)).sum()
                for k in q: q[k].append((h[k] / h.verbos.replace(0, np.nan)).to_numpy())
            tx, B = {l['i']: l['text'] for l in x['lines']}, C.blocks(x['lines'], 'sinrep', 'win4') or []
            if len(B) >= 4: D[s] = pd.DataFrame([pd.DataFrame([parte(U[tx[i]]) for i in b['idx']]).sum() for b in B])
        R[g] = dict(quintos={k: [round(float(v), 3) for v in np.nanmean(np.array(q[k]), axis=0)] for k in q}, pendiente={k: T.pendiente(D, k, rng) for k in ('orden', 'futuro')},
                    sin_ultimo={k: T.pendiente({s: d.iloc[:-1].reset_index(drop=True) for s, d in D.items()}, k, rng) for k in ('orden', 'futuro')})
        print(g, json.dumps(R[g], ensure_ascii=False))
    json.dump(R, open(out, 'w'), ensure_ascii=False, indent=1)


if __name__ == '__main__': main(sys.argv[1])

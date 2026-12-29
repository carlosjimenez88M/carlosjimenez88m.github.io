"""¿En qué acaba la canción: en un ruego o en un futuro? Separa «adelante» en orden (imperativo, también negado) y futuro (futuro simple o «ir a + infinitivo»).
Uso: partes.py <salida.json>          descriptivo; la suma de las dos partes se comprueba contra tiempos.cuenta línea a línea
"""
import json, sys
sys.path.insert(0, 'src')
import numpy as np, pandas as pd
import tags, corpus as C, features as F, persona as P, tiempos as T, contraste as Q


def parte(W):
    """Misma lógica que tiempos.cuenta, con el imperativo y el futuro aparte, y la persona de cada uno."""
    ix, r = {w['i']: k for k, w in enumerate(W)}, dict(orden=0, futuro=0, futuro_yo=0, orden_tu=0, verbos=0, pasado=T.cuenta(W)['pasado'])
    for i, p, c, mood in P.marks(W):
        if c != 'verbo': continue
        k, w = ix[i], W[ix[i]]
        f, t = P.feats(w['m']), w['t'].lower()
        sig = [x['t'].lower() for x in W[k + 1:k + 2]]
        inf = any('VerbForm=Inf' in x['m'] for x in W[k + 2:k + 4])
        ant = [x['t'].lower() for x in W[max(0, k - 4):k]]
        proc = bool(ant) and ant[-1] in T.CLIT
        j = next((q for q in range(len(ant) - 1, -1, -1) if ant[q] not in T.CLIT), None)
        neg = f.get('Mood') == 'Sub' and p == '2' and f.get('Tense') != 'Imp' and j is not None and ant[j] in T.NEG and 'que' not in ant[:j]
        r['verbos'] += 1
        g = None
        if t in ('va', 'vá') and not (sig == ['a'] and inf): pass
        elif mood == 'Imp' and proc and t in P.IMP0: pass
        elif mood == 'Imp': g = 'orden'
        elif f.get('Tense') == 'Fut': g = 'futuro'
        elif neg: g = 'orden'
        elif f.get('Mood') in ('Sub', 'Cnd') or f.get('Tense') in ('Past', 'Imp') or t.endswith(('aste', 'iste')): pass
        elif F.lemma(w) == 'ir' and sig == ['a'] and inf: g = 'futuro'
        if g:
            r[g] += 1
            r['futuro_yo'] += g == 'futuro' and p in ('1s', '1p')
            r['orden_tu'] += g == 'orden' and p == '2'
    return r


def quintos(S, U, songs, ks=('orden', 'futuro', 'futuro_yo', 'pasado'), q=5):
    R = {k: [] for k in ks}
    for s in songs:
        L = C.view(S[s]['lines'], 'sinrep')
        if len(L) < 10: continue
        d = pd.DataFrame([parte(U[l['text']]) for l in L]).groupby(np.arange(len(L)) * q // len(L)).sum()
        for k in ks: R[k].append((d[k] / d.verbos.replace(0, np.nan)).to_numpy())
    return {k: [round(float(x), 3) for x in np.nanmean(np.array(v), axis=0)] for k, v in R.items()} | dict(n=len(R[ks[0]]))


def main(out):
    rng, R = np.random.default_rng(20261229), {}
    G = {'Maná 1990-2015': Q.carga('base', 'ext'), 'rock (16 bandas)': Q.carga('ref'), 'pop y balada (16)': Q.carga('pop')}
    P_ = Q.carga('poe')
    G['Samaniego'] = ({s: x for s, x in P_[0].items() if s[:3] == 'sam'}, P_[1])
    mal = n = 0
    for S, U in G.values():
        for x in S.values():
            for l in C.view(x['lines'], 'cantada'):
                a, b = parte(U[l['text']]), T.cuenta(U[l['text']])
                n, mal = n + 1, mal + (a['orden'] + a['futuro'] != b['adelante'] or a['verbos'] != b['verbos'])
    print('líneas', n, 'que no cuadran con tiempos.cuenta', mal)
    assert mal == 0
    tm = json.load(open('out/temas_94.json'))
    for g, (S, U) in G.items():
        D = {}
        for s, x in S.items():
            BL, tx = C.blocks(x['lines'], 'sinrep', 'win4') or [], {l['i']: l['text'] for l in x['lines']}
            if len(BL) >= 4: D[s] = pd.DataFrame([pd.DataFrame([parte(U[tx[i]]) for i in b['idx']]).sum() for b in BL])
        R[g] = dict(quintos=quintos(S, U, sorted(S)), pendiente={k: T.pendiente(D, k, rng) for k in ('orden', 'futuro')})
        if g.startswith('Maná'):
            for t, cs in (('amor', 'A'), ('social', 'Ss')):
                v = [s for s in sorted(S) if tm[s]['c1'] in cs]
                R[g][t] = dict(quintos=quintos(S, U, v), pendiente={k: T.pendiente({s: D[s] for s in v if s in D}, k, rng) for k in ('orden', 'futuro')})
        print('\n' + g); [print('  ', k, json.dumps(v, ensure_ascii=False)) for k, v in R[g].items()]
    json.dump(R, open(out, 'w'), ensure_ascii=False, indent=1)


if __name__ == '__main__': main(sys.argv[1])

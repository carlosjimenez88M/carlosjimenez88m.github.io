"""Tiempo verbal a lo largo de la canción. Uso: tiempos.py <salida.json> <csv por canción de confirm.py> <carpeta> [<carpeta> ...]

Cada verbo finito cae en una clase:
  pasado     pretérito, imperfecto o perfecto («he buscado»)
  adelante   orden, ruego o futuro: imperativo, imperativo negado («no me busques»), futuro o «voy a + infinitivo»
  irreal     el resto del subjuntivo, y el condicional
  presente   el resto
«pasado0» (sin el perfecto) y «adelante0» (sin el imperativo negado) son las medidas con las que apareció el hallazgo; se conservan como comprobación.
Muestra revisada a mano: 128 verbos de 1990-1995; de ahí salen las reglas de CLIT, «vá» y el imperativo negado.
"""
import json, re, sys
sys.path.insert(0, 'src')
import numpy as np, pandas as pd
from scipy import stats as st
import arcs as A, corpus as C, features as F, persona as P

CL = ('pasado', 'adelante', 'presente', 'irreal', 'pasado0', 'adelante0')
CLIT, NEG = {'me', 'te', 'se', 'lo', 'la', 'le', 'los', 'las', 'les', 'nos'}, {'no', 'nunca', 'ni', 'jamás'}
SEED, B = 20261229, 10000


def cuenta(W):
    ix, r = {w['i']: k for k, w in enumerate(W)}, dict.fromkeys(CL, 0) | dict(verbos=0)
    for i, p, c, mood in P.marks(W):
        if c != 'verbo': continue
        k, w = ix[i], W[ix[i]]
        f, t = P.feats(w['m']), w['t'].lower()
        sig = [x['t'].lower() for x in W[k + 1:k + 2]]
        inf = any('VerbForm=Inf' in x['m'] for x in W[k + 2:k + 4])
        part = any('VerbForm=Part' in x['m'] for x in W[k + 1:k + 3])
        ant = [x['t'].lower() for x in W[max(0, k - 4):k]]
        proc = bool(ant) and ant[-1] in CLIT                         # «te di», «te ven»: con el pronombre delante no es imperativo
        j = next((q for q in range(len(ant) - 1, -1, -1) if ant[q] not in CLIT), None)
        orden_neg = f.get('Mood') == 'Sub' and p == '2' and f.get('Tense') != 'Imp' and j is not None and ant[j] in NEG and 'que' not in ant[:j]
        a0 = False
        if t in ('va', 'vá') and not (sig == ['a'] and inf): g = 'presente'
        elif mood == 'Imp' and proc and t in P.IMP0: g = 'pasado' if t == 'di' else 'presente'
        elif mood == 'Imp' or f.get('Tense') == 'Fut': g, a0 = 'adelante', True
        elif orden_neg: g = 'adelante'
        elif f.get('Mood') in ('Sub', 'Cnd'): g = 'irreal'
        elif f.get('Tense') in ('Past', 'Imp') or re.search(r'(aste|iste)$', t): g = 'pasado'
        elif F.lemma(w) == 'ir' and sig == ['a'] and inf: g, a0 = 'adelante', True
        elif F.lemma(w) == 'haber' and part: g = 'pasado'
        else: g = 'presente'
        r[g] += 1
        r['verbos'] += 1
        r['adelante0'] += a0
        r['pasado0'] += f.get('VerbForm') == 'Fin' and f.get('Tense') in ('Past', 'Imp')
    return r


def bloques(S, U, view, seg, sin_ultimo=False):
    out = {}
    for s, x in S.items():
        BL = A.get_blocks(x, view, seg) or []
        if sin_ultimo: BL = BL[:-1]
        if len(BL) < (3 if sin_ultimo else 4): continue
        tx = {l['i']: l['text'] for l in x['lines']}
        out[s] = pd.DataFrame([pd.DataFrame([cuenta(U[tx[i]]) for i in b['idx']]).sum() for b in BL]).reset_index(drop=True)
    return out


def pendiente(D, k, rng=None):
    """Media de r(posición, proporción) * sqrt(T-1); bloque sin verbos = media de la canción. p por permutación de bloques dentro de cada canción."""
    Z, nul, n = [], np.zeros(B), 0
    for s, d in D.items():
        v = d.verbos.to_numpy(float)
        if (v > 0).sum() < 3: continue
        x = np.divide(d[k].to_numpy(float), v, out=np.full(len(v), np.nan), where=v > 0)
        x = np.where(np.isnan(x), np.nanmean(x), x)
        x = x - x.mean()
        q, T = np.linalg.norm(x), len(x)
        if q < 1e-9: continue
        t = (np.arange(T) - (T - 1) / 2)
        t = t / np.linalg.norm(t) * np.sqrt(T - 1) / q
        Z.append(x @ t)
        if rng is not None: nul += x[np.argsort(rng.random((B, T)), axis=1)] @ t
        n += 1
    m = float(np.mean(Z)) if Z else np.nan
    return dict(n=n, z=round(m, 3), p=None if rng is None else round(float(((abs(nul / n) >= abs(m) - 1e-12).sum() + 1) / (B + 1)), 4))


def tercios(S, U, songs):
    """Proporción de cada clase en el primer, segundo y último tercio de las líneas únicas: media entre canciones."""
    R = {k: [] for k in CL}
    for s in songs:
        L = C.view(S[s]['lines'], 'sinrep')
        d = pd.DataFrame([cuenta(U[l['text']]) for l in L])
        g = d.groupby(np.minimum(2, np.arange(len(L)) * 3 // len(L))).sum()
        if len(g) < 3 or (g.verbos == 0).any(): continue
        for k in CL: R[k].append((g[k] / g.verbos).to_list())
    return {k: dict(n=len(v), tercios=[round(float(x), 3) for x in np.mean(v, axis=0)]) for k, v in R.items()}


def main(out, tabla, dirs, temas=None):
    from carrera import load_all
    S, U, _ = load_all(dirs)
    rng, R = np.random.default_rng(SEED), dict(n=len(S), rejilla={}, tercios=tercios(S, U, sorted(S)))
    for v in ('sinrep', 'versos', 'cantada'):
        for g in ('win4', 'estrofa', 'pausa', 'linea'):
            D = bloques(S, U, v, g)
            R['rejilla'][f'{v}|{g}'] = {k: pendiente(D, k, rng) for k in CL}
    R['sin_ultimo_bloque'] = {k: pendiente(bloques(S, U, 'sinrep', 'win4', True), k, rng) for k in CL}
    T = pd.read_csv(tabla, index_col=0)
    D = bloques(S, U, 'sinrep', 'win4')
    R['por_tema'] = {g: {k: pendiente({s: d for s, d in D.items() if T.c1.get(s) in set(g)}, k, rng) for k in CL[:2]} for g in ('A', 'Ss', 'O')}
    N = pd.DataFrame({s: pd.DataFrame([cuenta(U[l['text']]) for l in C.view(S[s]['lines'], 'sinrep')]).sum() for s in S}).T
    for k in CL: T['t_' + k] = N[k] / N.verbos
    T['verbos'] = N.verbos
    d = T.dropna(subset=['z_sinrep'])
    R['con_deriva'] = {k: [round(float(x), 3) for x in st.spearmanr(d.z_sinrep, d['t_' + k])] for k in CL}
    R['con_tercera_persona'] = {k: [round(float(x), 3) for x in st.spearmanr(T.el, T['t_' + k])] for k in CL}
    R['media_por_cancion'] = {k: round(float(T['t_' + k].mean()), 3) for k in CL}
    json.dump(R, open(out, 'w'), ensure_ascii=False, indent=1)
    T.to_csv(out.replace('.json', '_canciones.csv'))
    print(R['n'], 'canciones | media', R['media_por_cancion'])
    for k in CL: print(f'{k:9s} tercios', R['tercios'][k]['tercios'], 'n', R['tercios'][k]['n'])
    for c, r in list(R['rejilla'].items()) + [('sin último', R['sin_ultimo_bloque'])] + [('tema ' + g, r) for g, r in R['por_tema'].items()]:
        print(f'{c:16s}', '  '.join(f"{k} {x['z']:+.2f} (n{x['n']} p{x['p']:.3f})" for k, x in r.items()))
    print('rho con deriva', R['con_deriva'])
    print('rho con 3.ª persona', R['con_tercera_persona'])


if __name__ == '__main__': main(sys.argv[1], sys.argv[2], sys.argv[3:])

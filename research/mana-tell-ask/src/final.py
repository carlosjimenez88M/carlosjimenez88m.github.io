"""¿A quién se le pide? En el último tercio de la letra, qué parte de lo que mira adelante es futuro y no orden, en canciones sociales y de amor.
Uso: final.py mana <salida.json>        exploratorio, en Maná
     final.py fijar <carpeta>           candado-7.json, antes de mirar las bandas
     final.py rock <salida.json>        la misma prueba en las 16 bandas de rock
"""
import datetime, hashlib, json, os, sys
sys.path.insert(0, 'src')
import numpy as np, pandas as pd
import tags, corpus as C, contraste as Q, tiempos as T
from partes import parte

SEED = 20261229


def ultimo_tercio(S, U):
    """Por canción: futuro / (futuro + orden) en el último tercio de las líneas únicas; sin ninguno de los dos, la canción no cuenta."""
    R = {}
    for s, x in S.items():
        L = C.view(x['lines'], 'sinrep')
        d = pd.DataFrame([parte(U[l['text']]) for l in L[len(L) * 2 // 3:]]).sum()
        if d.futuro + d.orden > 0: R[s] = d.futuro / (d.futuro + d.orden)
    return pd.Series(R)


def prueba(S, U, tema):
    rng, x = np.random.default_rng(SEED), ultimo_tercio(S, U)
    t = pd.Series(tema).reindex(x.index)
    a, b = x[t == 'S'].to_numpy(), x[t == 'A'].to_numpy()
    o, v, k = a.mean() - b.mean(), np.r_[a, b], len(a)
    q = np.array([(lambda w: w[:k].mean() - w[k:].mean())(rng.permutation(v)) for _ in range(10000)])
    R = dict(social=round(float(a.mean()), 3), amor=round(float(b.mean()), 3), n=[k, len(b)], dif=round(float(o), 3), p_una_cola=round(float(((q >= o - 1e-12).sum() + 1) / 10001), 4), p_dos_colas=round(float(((abs(q) >= abs(o) - 1e-12).sum() + 1) / 10001), 4))
    D = {}
    for s, y in S.items():
        BL, tx = C.blocks(y['lines'], 'sinrep', 'win4') or [], {l['i']: l['text'] for l in y['lines']}
        if len(BL) >= 4: D[s] = pd.DataFrame([pd.DataFrame([parte(U[tx[i]]) for i in b['idx']]).sum() for b in BL])
    z = {k_: Q.z_cancion(D, k_) for k_ in ('futuro', 'orden')}
    R['pendiente'] = {k_: dict(social=round(float(w[[s for s in w.index if tema.get(s) == 'S']].mean()), 3), amor=round(float(w[[s for s in w.index if tema.get(s) == 'A']].mean()), 3), **Q.dif(w[[s for s in w.index if tema.get(s) == 'S']].to_numpy(), w[[s for s in w.index if tema.get(s) == 'A']].to_numpy(), rng)) for k_, w in z.items()}
    return R, x


if __name__ == '__main__':
    k, a = sys.argv[1:3]
    if k == 'fijar':
        j = dict(fijado=datetime.datetime.now().astimezone().isoformat(timespec='seconds'), zona='America/El_Salvador (UTC-6)', visto_en_mana=json.load(open('out/final_mana.json')), no_visto='nada de esto por tema en las bandas de rock',
                 H13='En las 16 bandas de rock, en el ultimo tercio de la letra, futuro / (futuro + orden) es mayor en las canciones sociales que en las de amor (segundo codificador, permutacion de canciones, una cola, alfa 0,05).',
                 lectura='Si se cumple, es un rasgo de la cancion social en general. Si falla, lo de Maná queda como lectura exploratoria de 94 canciones.', sha256={f: hashlib.sha256(open('src/' + f, 'rb').read()).hexdigest() for f in ('final.py', 'partes.py')})
        json.dump(j, open(a + '/candado-7.json', 'w'), ensure_ascii=False, indent=1)
        print(j['fijado'])
    else:
        S, U = Q.carga('base', 'ext') if k == 'mana' else Q.carga('ref')
        c2 = {**json.load(open('private/base/coder2.json')), **json.load(open('private/ext/coder2.json'))} if k == 'mana' else json.load(open('private/ref/coder2.json'))
        R, x = prueba(S, U, {s: v['tema_letra'] for s, v in c2.items()})
        R = {'segundo codificador': R}
        if k == 'mana':
            tm = json.load(open('out/temas_94.json'))
            for n, f in (('primer codificador, amplio', lambda c: {'S': 'S', 's': 'S'}.get(c, c)), ('primer codificador, estricto', lambda c: 'O' if c == 's' else c)): R[n], _ = prueba(S, U, {s: f(v['c1']) for s, v in tm.items()})
            R['por_cancion_social'] = {f"{S[s]['title']} ({C.YEAR[s[:3]]})": round(float(x[s]), 2) for s in x.index if tm[s]['c1'] in 'Ss'}
        for n, r in R.items(): print(n, json.dumps(r, ensure_ascii=False))
        json.dump(R, open(a, 'w'), ensure_ascii=False, indent=1)

"""¿Alguien dice «nosotros» con un verbo en la canción social? Uso: nosotros.py fijar <carpeta> | nosotros.py medir <salida.json>

Unidad: la canción social. Cuenta si tiene al menos un verbo en primera persona del plural en sus líneas únicas.
"""
import datetime, hashlib, json, re, sys
sys.path.insert(0, 'src')
import numpy as np, pandas as pd
from scipy import stats as st
import tags, corpus as C, contraste as Q, persona as P


def cuenta(S, U):
    R = {}
    for s, x in S.items():
        L = C.view(x['lines'], 'sinrep')
        v = [w['t'].lower() for l in L for i, p, c, _ in P.marks(U[l['text']]) if p == '1p' and c == 'verbo' for w in U[l['text']] if w['i'] == i]
        # control del analizador: cualquier palabra en -mos (y -monos, -mosla...) que no sea un nombre o adjetivo corriente
        t = [w for l in L for w in C.toks(l['text']) if re.search(r'mos$|monos$|mosl[aeo]s?$', w) and w not in {'mismos', 'últimos', 'extremos', 'ramos', 'tramos', 'próximos', 'íntimos', 'ritmos', 'átomos', 'hermosos', 'años'}]
        R[s] = (len(v), len(t))
    return pd.DataFrame(R, index=['verbos', 'en_mos']).T


if __name__ == '__main__':
    k, a = sys.argv[1:3]
    if k == 'fijar':
        j = dict(fijado=datetime.datetime.now().astimezone().isoformat(timespec='seconds'), zona='America/El_Salvador (UTC-6)',
                 visto='en Maná, 0 de 12 canciones sociales de 1990-1997 y 6 de 10 de 2002-2015 tienen un verbo en nosotros (primer codificador, sentido amplio); en las bandas, la parte media de marcas de nosotros en sus canciones sociales (0,063)',
                 no_visto='en cuantas canciones sociales de las 16 bandas de rock hay al menos un verbo en nosotros',
                 H14='En las canciones sociales, Maná 1990-1997 tiene menos canciones con algun verbo en nosotros que las 16 bandas de rock (segundo codificador en los dos grupos; Fisher, una cola, alfa 0,05).',
                 lectura='Si se cumple, la ausencia de nosotros en 1990-1997 distingue a Maná de sus contemporaneos. Si falla, es un rasgo comun de la cancion social en español.', sha256={'nosotros.py': hashlib.sha256(open(__file__, 'rb').read()).hexdigest()})
        json.dump(j, open(a + '/candado-8.json', 'w'), ensure_ascii=False, indent=1)
        print(j['fijado'])
        sys.exit()
    M, K, Pp, Al = (cuenta(*Q.carga(*d)) for d in (('base', 'ext'), ('ref',), ('pop',), ('alt',)))
    tm = json.load(open('out/temas_94.json'))
    tr = {s: v['tema_letra'] for s, v in json.load(open('private/ref/coder2.json')).items()}
    yr = pd.Series({s: C.YEAR[s[:3]] for s in M.index})
    f = lambda x, y: dict(a=[int((x > 0).sum()), len(x)], b=[int((y > 0).sum()), len(y)], p_una_cola=round(float(st.fisher_exact([[(x > 0).sum(), (x == 0).sum()], [(y > 0).sum(), (y == 0).sum()]], alternative='less')[1]), 4),
                          p_dos_colas=round(float(st.fisher_exact([[(x > 0).sum(), (x == 0).sum()], [(y > 0).sum(), (y == 0).sum()]])[1]), 4))
    c1, c1s, c2 = (pd.Series({s: g(tm[s]) for s in M.index}) for g in (lambda t: t['c1'] in 'Ss', lambda t: t['c1'] == 'S', lambda t: t['c2'] == 'S'))
    b = pd.Series({s: tr[s] == 'S' for s in K.index})
    R = dict(H14=f(M.verbos[c2 & (yr <= 1997)], K.verbos[b]))
    R['H14, primer codificador en Maná'] = f(M.verbos[c1 & (yr <= 1997)], K.verbos[b])
    for n, c in (('primer codificador, amplio', c1), ('primer codificador, estricto', c1s), ('segundo codificador', c2)): R[f'Maná 1990-1997 frente a 2002-2015 | {n}'] = f(M.verbos[c & (yr <= 1997)], M.verbos[c & (yr >= 2002)])
    R['sin la canción ajena'] = f(M.verbos[c1 & (yr <= 1997)], M.verbos[c1 & (yr >= 2002)].drop('cam-10'))
    R['palabras en -mos, sin analizador'] = f(M.en_mos[c1 & (yr <= 1997)], M.en_mos[c1 & (yr >= 2002)])
    R['otra transcripción'] = f(Al.verbos[c1.reindex(Al.index) & (yr.reindex(Al.index) <= 1997)], Al.verbos[c1.reindex(Al.index) & (yr.reindex(Al.index) >= 2002)])
    am = pd.Series({s: tm[s]['c1'] == 'A' for s in M.index})
    R['canciones de amor de Maná'] = f(M.verbos[am & (yr <= 1997)], M.verbos[am & (yr >= 2002)])
    R['Maná 2002-2015 frente a rock, sociales'] = f(M.verbos[c2 & (yr >= 2002)], K.verbos[b])
    R['nivel general'] = dict(mana=[int((M.verbos > 0).sum()), len(M)], rock=[int((K.verbos > 0).sum()), len(K)], pop=[int((Pp.verbos > 0).sum()), len(Pp)])
    R['por canción'] = {f"{C.YEAR[s[:3]]} {s}": [int(M.verbos[s]), int(M.en_mos[s])] for s in sorted(M.index[c1 | c2], key=lambda s: (C.YEAR[s[:3]], s))}
    for n, r in R.items(): print(n, json.dumps(r, ensure_ascii=False))
    json.dump(R, open(a, 'w'), ensure_ascii=False, indent=1)

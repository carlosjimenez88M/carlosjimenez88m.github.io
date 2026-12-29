"""H12, H12b y H12c (candado-5.json): ¿la canción social de Maná gira como una balada y la de las bandas de rock no?
Uso: social.py <salida.json>       tema del segundo codificador (tema_letra) en los dos grupos
"""
import json, sys
sys.path.insert(0, 'src')
import numpy as np, pandas as pd
import tags, corpus as C, contraste as Q, tiempos as T

SEED, B = 20261229, 10000


def una_cola(a, b, signo, rng):
    v, k = np.r_[a, b], len(a)
    o = a.mean() - b.mean()
    q = np.array([(lambda w: w[:k].mean() - w[k:].mean())(rng.permutation(v)) for _ in range(B)])
    bs = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(4000)]
    return dict(mana=round(float(a.mean()), 3), bandas=round(float(b.mean()), 3), n=[len(a), len(b)], dif=round(float(o), 3), ic95=[round(float(x), 3) for x in np.percentile(bs, [2.5, 97.5])],
                p=round(float(((signo * q >= signo * o - 1e-12).sum() + 1) / (B + 1)), 4))


if __name__ == '__main__':
    rng, R = np.random.default_rng(SEED), {}
    M, Rf = Q.carga('base', 'ext'), Q.carga('ref')
    tm = {**json.load(open('private/base/coder2.json')), **json.load(open('private/ext/coder2.json'))}
    tr = json.load(open('private/ref/coder2.json'))
    D = {'mana': Q.bloques(*M, 'sinrep', 'win4'), 'bandas': Q.bloques(*Rf, 'sinrep', 'win4')}
    Z = {g: {k: Q.z_cancion(d, k) for k in Q.K3} for g, d in D.items()}
    t = dict(mana={s: v['tema_letra'] for s, v in tm.items()}, bandas={s: v['tema_letra'] for s, v in tr.items()})
    de = lambda g, k, c: Z[g][k][[s for s in Z[g][k].index if t[g].get(s) == c]].to_numpy()
    R['temas'] = {g: pd.Series(t[g]).value_counts().to_dict() for g in t}
    R['H12'] = una_cola(de('mana', 'giro', 'S'), de('bandas', 'giro', 'S'), 1, rng)
    R['H12b'] = una_cola(de('mana', 'pasado', 'S'), de('bandas', 'pasado', 'S'), -1, rng)
    I = {g: de(g, 'giro', 'A').mean() - de(g, 'giro', 'S').mean() for g in t}
    o, q = I['bandas'] - I['mana'], []
    X = {g: (de(g, 'giro', 'A'), de(g, 'giro', 'S')) for g in t}
    for _ in range(B):
        e = {}
        for g, (a, s) in X.items():
            w = rng.permutation(np.r_[a, s])
            e[g] = w[:len(a)].mean() - w[len(a):].mean()
        q.append(e['bandas'] - e['mana'])
    R['H12c'] = dict(amor_menos_social={g: round(float(v), 3) for g, v in I.items()}, interaccion=round(float(o), 3), p=round(float((np.sum(np.array(q) >= o - 1e-12) + 1) / (B + 1)), 4))
    R['pendientes_por_tema'] = {g: {c: {k: T.pendiente({s: d for s, d in D[g].items() if t[g].get(s) == c}, k, rng) for k in Q.K3} for c in 'ASO'} for g in D}
    # sensibilidad: en Maná, solo donde coinciden los dos codificadores; y solo las 59 canciones nuevas
    c = json.load(open('out/temas_94.json'))
    dos = Z['mana']['giro'][[s for s in Z['mana']['giro'].index if c[s]['c1'] in 'Ss' and c[s]['c2'] == 'S']].to_numpy()
    nue = Z['mana']['giro'][[s for s in Z['mana']['giro'].index if t['mana'][s] == 'S' and C.YEAR[s[:3]] > 1995]].to_numpy()
    R['sensibilidad'] = dict(ambos_codificadores=una_cola(dos, de('bandas', 'giro', 'S'), 1, rng), solo_nuevas=una_cola(nue, de('bandas', 'giro', 'S'), 1, rng))
    for k, v in R.items(): print(k, json.dumps(v, ensure_ascii=False))
    json.dump(R, open(sys.argv[1], 'w'), ensure_ascii=False, indent=1)

"""Segundo instrumento para el arco verbal, sin analizador gramatical: eje «contar <-> pedir» en el espacio de embeddings.
Uso: eje_giro.py fijar <carpeta del almacén>       escribe candado-6.json con el hash de este archivo, antes de proyectar
     eje_giro.py medir <salida.json>

Las anclas van en pares con el mismo contenido: solo cambia que algo se cuente en pasado o se pida, mande o prometa. No usan letras del corpus.
Un modelo opina solo si separa las anclas que no se usaron para construir su eje (AUC >= 0,80 al partirlas en dos).
"""
import datetime, hashlib, json, sys
sys.path.insert(0, 'src')
import numpy as np
from scipy import stats as st

PARES = [("cierra la puerta, por favor", "cerró la puerta"), ("no te vayas de la casa", "se fue de la casa"), ("dime la verdad", "me dijo la verdad"), ("mañana te llamaré", "ayer te llamé"),
         ("vuelve pronto", "volvió tarde"), ("ayúdame con esto", "me ayudó con esto"), ("espérame en la esquina", "me esperó en la esquina"), ("vamos a viajar juntos", "viajamos juntos el año pasado"),
         ("cuida a los niños", "cuidaba a los niños"), ("escúchame un momento", "me escuchó un momento"), ("quédate esta noche", "se quedó aquella noche"), ("no llores más", "lloraba mucho"),
         ("defiende tu tierra", "defendió su tierra"), ("abre los ojos", "abrió los ojos"), ("te buscaré por todas partes", "te busqué por todas partes"), ("levántate y camina", "se levantó y caminó")]
AUC_MIN = .80


def fijar(d):
    j = dict(fijado=datetime.datetime.now().astimezone().isoformat(timespec='seconds'), zona='America/El_Salvador (UTC-6)', sha256={'eje_giro.py': hashlib.sha256(open(__file__, 'rb').read()).hexdigest()},
             visto='el arco verbal medido con el analizador en Maná, rock, pop y poemas', no_visto='ninguna proyeccion de este eje',
             prediccion='la pendiente del eje es > 0 en las 94 canciones de Maná en los modelos que superen el AUC; si no, los embeddings no ven el giro ni cuando se les pregunta por él')
    json.dump(j, open(d + '/candado-6.json', 'w'), ensure_ascii=False, indent=1)
    print(j['fijado'])


def medir(out):
    import os
    import tags, arcs as A, carrera as K, corpus as C, embed as M
    os.makedirs('private/ejes', exist_ok=True)
    T = {M.h(t): t for p in PARES for t in p}
    ax, val = {}, {}
    for m in K.ALL:
        V = M.encode(T, m, 'private/ejes')
        P, N = (np.stack([V[M.h(p[i])] for p in PARES]).astype(float) for i in (0, 1))
        auc = [np.mean([p @ w > n @ w for p in P[b::2] for n in N[b::2]]) for a, b in ((0, 1), (1, 0)) for w in [P[a::2].mean(0) - N[a::2].mean(0)]]
        w = P.mean(0) - N.mean(0)
        val[m] = round(float(np.mean(auc)), 3)
        if val[m] >= AUC_MIN: ax[m] = w / np.linalg.norm(w)
    print('AUC', val)
    R = dict(AUC=val)
    sets = {'Maná (94)': ['private/base', 'private/ext'], 'Maná nuevas (59)': ['private/ext'], 'rock (128)': ['private/ref'], 'pop y balada (128)': ['private/pop'], 'Samaniego (108)': ['private/poe']}
    for g, ds in sets.items():
        if not all(os.path.exists(f'{d}/emb_minilm.npz') for d in ds): print(g, 'sin embeddings'); continue
        S, U, E = K.load_all(ds)
        if g.startswith('Samaniego'): S = {s: x for s, x in S.items() if s[:3] == 'sam'}
        R[g] = {}
        for v, c in (('sinrep', 'win4'), ('sinrep', 'estrofa'), ('versos', 'win4')):
            G = {}
            for m, w in ax.items():
                Z = {s: (X @ w, np.log([b['n'] for b in B])) for s, (X, B) in A.vectors(S, U, E, m, v, c).items() if len(B) >= 4}
                y, l = (np.concatenate([q[i] - q[i].mean() for q in Z.values()]) for i in (0, 1))
                beta = y @ l / (l @ l)
                G[m] = {s: K.zr(a - beta * b) for s, (a, b) in Z.items()}
            R[g][f'{v}|{c}'] = {m: K.media_z(list(x.values())) for m, x in G.items()}
            print(f'{g:20s} {v}|{c:8s}', '  '.join(f"{m} {r['z']:+.2f} (n{r['n']} p{r['p']:.3f})" for m, r in R[g][f'{v}|{c}'].items()))
            if g.startswith('Maná (94)') and (v, c) == ('sinrep', 'win4'):
                import contraste as Q
                z = Q.z_cancion(Q.bloques(S, U, v, c), 'giro')
                med = {s: np.mean([G[m][s] for m in ax if m in K.DENSE]) for s in z.index}
                R['acuerdo_con_el_analizador'] = [round(float(x), 3) for x in st.spearmanr(z.to_numpy(), [med[s] for s in z.index])]
                print('rho por canción con el analizador', R['acuerdo_con_el_analizador'])
    json.dump(R, open(out, 'w'), ensure_ascii=False, indent=1)


if __name__ == '__main__': dict(fijar=fijar, medir=medir)[sys.argv[1]](sys.argv[2])

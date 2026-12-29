"""Tablas ordenadas (tidy) para R: palabra-canción, motivo-canción, motivo-bloque, embedding por canción. Quedan en private/ (la tabla palabra-canción no se publica)."""
import sys, json
sys.path.insert(0, 'src')
import numpy as np, pandas as pd
import corpus as C, features as F, arcs as A, coding as K
from carrera import CAMPOS, campos
from embed import h
DIRS = sys.argv[2:] or ['base']; OUT = f'private/{sys.argv[1]}/' if len(sys.argv) > 1 else 'private/net_base/'
def songs_all():
    S, U, E = {}, {}, {}
    for d in DIRS:
        s, u, e = A.load('private/' + d, f'private/{d}/lyrics.json'); S.update(s); U.update(u)
        for m in e: E.setdefault(m, {}).update(e[m])
    return S, U, E
if __name__ == '__main__':
    import os; os.makedirs(OUT, exist_ok=True); S, U, E = songs_all(); D = F.lines(S, U); Q = D[~D.rep]
    codes = {**K.BASE, **K.EXT}
    P = Q.groupby('song').apply(F.person, include_groups=False); W = Q.groupby('song').n.sum()
    meta = pd.DataFrame(dict(song=P.index, titulo=[S[s]['title'] for s in P.index], disco=[s[:3] for s in P.index], anio=[C.YEAR[s[:3]] for s in P.index], pista=[int(s[4:]) for s in P.index], tu=P.tu.values, yo=P.yo.values, nos=P.nos.values, el=P.el.values, palabras=W.values, tema=[codes[s][0] for s in P.index]))
    meta.to_csv(OUT + 'meta.csv', index=False)
    r = [(q.song, l) for q in Q.itertuples() for l in q.lem]; w = pd.DataFrame(r, columns=['song', 'lemma']).value_counts().rename('n').reset_index(); w.to_csv(OUT + 'palabras.csv', index=False)
    m = []
    for q in Q.itertuples():
        m += [(q.song, q.i, k) for k in sorted(campos(U[S[q.song]['lines'][q.i]['text']]))]
    m = pd.DataFrame(m, columns=['song', 'i', 'motivo']); m.to_csv(OUT + 'motivos_linea.csv', index=False)
    for v in ('sinrep',):
        for md in ('bge', 'e5', 'qwen', 'minilm'):
            M = np.stack([E[md][h('\n'.join(l['text'] for l in C.view(S[s]['lines'], v)))] for s in P.index]).astype(float); M -= M.mean(0); M /= np.linalg.norm(M, axis=1, keepdims=True); pd.DataFrame(M @ M.T, index=P.index, columns=P.index).to_csv(f'{OUT}sim_{md}.csv')
    print(len(P), 'canciones', len(w), 'pares palabra-canción', w.lemma.nunique(), 'lemas', m.groupby('motivo').song.nunique().to_dict())

"""POST HOC (tras ver la matriz de transiciones): ¿cuántas canciones pasan de narrar (3ª) a interpelar (2ª)
en estrofas consecutivas? Fisher Ángeles vs controles y permutación de etiquetas de disco."""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import fisher_exact
OUT = Path(__file__).resolve().parent / 'out'; rng = np.random.default_rng(11)
d = pd.read_csv(OUT / 'stanza_deixis.csv')
rows = []
for (a, n), g in d.groupby(['album', 'n']):
    for lab, s in (('sung', g), ('uniq', g[~g.is_copy])):
        m = s['mode'].tolist(); k = sum(1 for x, y in zip(m[:-1], m[1:]) if x == 'NARR' and y == 'ADDR')
        rows.append(dict(album=a, n=n, title=g.title.iloc[0], variant=lab, k=k, has_turn=int(k > 0), n_narr=m.count('NARR')))
R = pd.DataFrame(rows); R.to_csv(OUT / 'song_narr_to_addr.csv', index=False)
for lab in ('sung', 'uniq'):
    T = R[R.variant == lab]; ia = (T.album == 'ang').values; h = T.has_turn.values
    ct = [[int(h[ia].sum()), int((~h.astype(bool))[ia].sum())], [int(h[~ia].sum()), int((~h.astype(bool))[~ia].sum())]]
    obs = h[ia].mean() - h[~ia].mean()
    null = np.array([(lambda p: h[p].mean() - h[~p].mean())(rng.permutation(ia)) for _ in range(20000)])
    print(lab, 'by album', T.groupby('album').has_turn.sum().to_dict(), 'table', ct, 'fisher', fisher_exact(ct),
          'perm_two', (np.sum(np.abs(null) >= abs(obs)) + 1) / 20001)
    print('  songs:', T[T.has_turn == 1][['album', 'title', 'k']].values.tolist())
    T2 = T[T.n_narr > 0]; print('  songs with any NARR:', T2.groupby('album').size().to_dict(), 'of which turn:', T2.groupby('album').has_turn.sum().to_dict())

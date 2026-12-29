"""Cruce deixis x trayectoria (post hoc, declarado) + controles de longitud (agente narrativa).
 - ¿Las canciones narradas en 3ª persona son arcos? Spearman entre narr (deixis, independiente de
   embeddings) y zRn por variante; permutación de canciones.
 - Longitud del camino normalizada por número de pasos (L depende de cuántas estrofas tiene la canción).
 - Cuántas canciones cierran en una coda vocal (sin léxico) por disco.
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr

OUT = Path(__file__).resolve().parent / 'out'
rng = np.random.default_rng(7)
S = pd.read_csv(OUT / 'song_deixis.csv'); R = pd.read_csv(OUT / 'song_trajectories.csv')
M = S.merge(R, on=['album', 'n', 'title'])
res = {}
for v in 'ABCD':
    x, y = M['narr'].values, M[f'{v}_zRn'].values
    ok = ~np.isnan(y); x, y = x[ok], y[ok]
    rho = spearmanr(x, y).statistic
    null = np.array([spearmanr(rng.permutation(x), y).statistic for _ in range(5000)])
    res[f'narr_vs_zRn_{v}'] = dict(rho=round(float(rho), 3), p_two=round(float((np.sum(np.abs(null) >= abs(rho)) + 1) / 5001), 4))
    # within-album version (stratified permutation)
    nullw = []
    for _ in range(5000):
        xx = M['narr'].values.copy()
        for a in ('ang', 'nin', 'fal'):
            m = (M.album == a).values; xx[m] = rng.permutation(xx[m])
        nullw.append(spearmanr(xx[ok], y).statistic)
    res[f'narr_vs_zRn_{v}']['p_two_within_album'] = round(float((np.sum(np.abs(nullw) >= abs(rho)) + 1) / 5001), 4)
    M[f'{v}_step'] = M[f'{v}_L'] / (M[f'{v}_T'] - 1)
    res[f'{v}_mean_step_by_album'] = M.groupby('album')[f'{v}_step'].mean().round(4).to_dict()
    a = (M.album == 'ang').values; s = M[f'{v}_step'].values
    obs = s[a].mean() - s[~a].mean()
    null = np.array([(lambda p: s[p].mean() - s[~p].mean())(rng.permutation(a)) for _ in range(20000)])
    res[f'{v}_mean_step_diff'] = dict(diff=round(float(obs), 4), p_two=round(float((np.sum(np.abs(null) >= abs(obs)) + 1) / 20001), 4))
res['n_stanzas_sung_mean'] = M.groupby('album')['A_T'].mean().round(2).to_dict()
res['last_vocalise_by_album'] = M.groupby('album')['last_vocalise'].sum().to_dict()
res['last_vocalise_songs'] = M[M.last_vocalise == 1][['album', 'title', 'social']].values.tolist()
res['social_last_vocalise'] = f"{int(M[(M.social == 1)].last_vocalise.sum())}/{int(M.social.sum())}"
res['nonsocial_last_vocalise'] = f"{int(M[(M.social == 0)].last_vocalise.sum())}/{int((M.social == 0).sum())}"
res['arcs_D_social'] = M[M.social == 1][['album', 'title', 'A_Rn', 'D_Rn', 'A_pRn_high', 'D_pRn_high']].round(3).values.tolist()
json.dump(res, open(OUT / 'cross_results.json', 'w'), indent=1, ensure_ascii=False)
print(json.dumps(res, indent=1, ensure_ascii=False))

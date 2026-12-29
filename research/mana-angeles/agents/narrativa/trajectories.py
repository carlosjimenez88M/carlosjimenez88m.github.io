"""Trayectorias de estrofas en el espacio de embeddings (agente narrativa).

Secuencia = estrofas en orden de canto; una copia (repeat_of) reusa el vector del original
(vuelta exacta a un punto). Distancia = 1 - coseno en 3072-d.
Métricas por canción:
  L   longitud del camino (suma de pasos)
  D   desplazamiento inicio->final = d(primera, última)
  Rn  retorno normalizado = D / media de distancias entre estrofas únicas de la canción
      (<1: cierra más cerca de su inicio que un par típico; >1: termina lejos = arco)
  rank_first  percentil de la primera estrofa entre las más cercanas a la última (0 = la más cercana)
  S   rectitud = D / L ; tortuosidad = L / D
  PR  dimensión efectiva (participation ratio de la covarianza de estrofas únicas; no depende del orden)
Variantes: A cantada con copias; B solo primeras apariciones (sin copias); C B + fusionar casi-copias
  (coseno > NEAR con una estrofa anterior ya retenida).
Nulos por canción: A: se permutan los vectores entre los ids únicos (las copias siguen a su id: se
  conserva el patrón de repetición, se baraja el contenido); B/C: permutación del orden.
Album: media de z(Rn) por disco; permutación de etiquetas Ángeles vs controles.
Predictor tonto: ¿la última estrofa cantada es copia/casi-copia de una anterior?
"""
import json
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent; OUT = HERE / 'out'
CACHE = HERE.parents[3] / '.research-cache/mana-angeles'
TAG = {'Cuando los ángeles lloran': 'ang', '¿Dónde jugarán los niños?': 'nin', 'Falta amor': 'fal'}
NEAR = 0.90
rng = np.random.default_rng(20261223)
E = np.load(CACHE / 'stanza_emb.npy'); E = E / np.linalg.norm(E, axis=1, keepdims=True)
idx = json.load(open(CACHE / 'stanza_emb_index.json'))
row = {(TAG[r['album']], r['n'], r['stanza']): i for i, r in enumerate(idx)}
st = json.load(open(CACHE / 'stanzas.json'))

INTERJ = set('no noo nooo oh ohh uh uhh ah ahh haaa yeh yeah hey yo ay eoh na ra la pa para uoh ole ola aw ugh instrumental mm ajá aja uh-uh-uh oh-oh ah-ah ah-ah-ah-ah'.split())
def is_vocalise(r):
    import re
    toks = [t for t in re.findall(r"[\wáéíóúñü-]+", r['text'].lower())]
    toks = [t for t in toks for t in t.split('-')]
    return len(toks) == 0 or np.mean([t in INTERJ for t in toks]) >= 0.8
VOCAL = {row[(TAG[r['album']], r['n'], r['stanza'])] for r in st if r['repeat_of'] is None and is_vocalise(r)}
songs = {}
for r in st:
    k = (TAG[r['album']], r['n'])
    s = songs.setdefault(k, dict(title=r['title'], seq=[], ids=[]))
    src = r['stanza'] if r['repeat_of'] is None else r['repeat_of']
    # chains: repeat_of always points to an original in this data; guard anyway
    while (k[0], k[1], src) not in row:
        src = next(x['repeat_of'] for x in st if TAG[x['album']] == k[0] and x['n'] == k[1] and x['stanza'] == src)
    s['ids'].append(src); s['seq'].append(row[(k[0], k[1], src)])

def song_space(rows_):
    """unique global rows -> Gram matrix, mean pairwise distance, participation ratio."""
    u = list(dict.fromkeys(rows_)); X = E[u]; G = X @ X.T
    iu = np.triu_indices(len(u), 1); mpd = (1 - G[iu]).mean() if len(iu[0]) else np.nan
    C = X - X.mean(0); ev = np.linalg.svd(C, compute_uv=False) ** 2
    PR = ev.sum() ** 2 / (ev ** 2).sum() if ev.sum() > 0 else np.nan
    return u, G, mpd, PR

def metrics(loc, G, mpd):
    """loc: sequence of local indices into G."""
    loc = np.asarray(loc)
    steps = 1 - G[loc[:-1], loc[1:]]; L = steps.sum(); D = 1 - G[loc[0], loc[-1]]
    dl = 1 - G[loc[:-1], loc[-1]]
    rank_first = np.sum(dl < dl[0]) / max(1, len(dl) - 1)
    return dict(T=len(loc), L=L, D=D, Rn=D / mpd, rank_first=rank_first, S=D / L if L > 0 else np.nan)

def variant_seqs(s):
    ids, seq = s['ids'], s['seq']
    A = list(seq)
    seen, B = set(), []
    for i, r in zip(ids, seq):
        if i not in seen: seen.add(i); B.append(r)
    C = []
    for r in B:
        if any(E[r] @ E[c] > NEAR for c in C): continue
        C.append(r)
    D = [r for r in C if r not in VOCAL]
    return A, B, C, D

def evaluate(seq, mode, n=2000):
    u, G, mpd, PR = song_space(seq); pos = {r: j for j, r in enumerate(u)}
    loc = np.array([pos[r] for r in seq]); m = metrics(loc, G, mpd); m['PR'] = PR
    nl = []
    for _ in range(n):
        if mode == 'relabel':
            p = rng.permutation(len(u)); nl.append(metrics(p[loc], G, mpd))
        else:
            nl.append(metrics(rng.permutation(loc), G, mpd))
    return m, nl

rows_out, fig = [], []
for (alb, n), s in songs.items():
    A, B, C, Dv = variant_seqs(s)
    last_is_copy = int(s['ids'][-1] in s['ids'][:-1])
    last_near_copy = int(last_is_copy or any(E[s['seq'][-1]] @ E[r] > NEAR for r in s['seq'][:-1] if r != s['seq'][-1]))
    rec = dict(album=alb, n=n, title=s['title'], last_is_copy=last_is_copy, last_near_copy=last_near_copy, last_vocalise=int(s['seq'][-1] in VOCAL))
    for name, seq, mode in (('A', A, 'relabel'), ('B', B, 'order'), ('C', C, 'order'), ('D', Dv, 'order')):
        if len(seq) < 3:
            rec.update({f'{name}_{k}': np.nan for k in ('T', 'L', 'D', 'Rn', 'rank_first', 'S', 'PR', 'zRn', 'pRn_low', 'pRn_high', 'zS')}); continue
        m, nl = evaluate(seq, mode)
        nR = np.array([x['Rn'] for x in nl]); nS = np.array([x['S'] for x in nl])
        rec.update({f'{name}_{k}': m[k] for k in ('T', 'L', 'D', 'Rn', 'rank_first', 'S', 'PR')})
        rec[f'{name}_zRn'] = (m['Rn'] - nR.mean()) / (nR.std() + 1e-12)
        rec[f'{name}_pRn_low'] = (np.sum(nR <= m['Rn']) + 1) / (len(nR) + 1)    # closes (circle) more than chance
        rec[f'{name}_pRn_high'] = (np.sum(nR >= m['Rn']) + 1) / (len(nR) + 1)   # ends far (arc) more than chance
        rec[f'{name}_zS'] = (m['S'] - np.nanmean(nS)) / (np.nanstd(nS) + 1e-12)
    rows_out.append(rec)
R = pd.DataFrame(rows_out)
R.to_csv(OUT / 'song_trajectories.csv', index=False)

# PCA fixed on the 302 unique stanzas of the three albums
mu = E.mean(0); U_, Sv, Vt = np.linalg.svd(E - mu, full_matrices=False)
P2 = (E - mu) @ Vt[:2].T
var2 = (Sv[:2] ** 2 / (Sv ** 2).sum()).round(4).tolist()
for (alb, n), s in songs.items():
    for t, (i, r) in enumerate(zip(s['ids'], s['seq'])):
        fig.append(dict(album=alb, n=n, title=s['title'], pos=t, stanza_id=i, is_copy=int(i in s['ids'][:t]),
                        pc1=round(float(P2[r, 0]), 4), pc2=round(float(P2[r, 1]), 4)))
pd.DataFrame(fig).to_csv(OUT / 'fig_trajectories_pca.csv', index=False)

def perm_album(col, n_perm=20000):
    v = R[col].values.astype(float); ok = ~np.isnan(v); v = v[ok]; a = (R.album.values == 'ang')[ok]
    obs = v[a].mean() - v[~a].mean()
    null = np.array([(lambda p: v[p].mean() - v[~p].mean())(rng.permutation(a)) for _ in range(n_perm)])
    bs = [rng.choice(v[a], a.sum()).mean() - rng.choice(v[~a], (~a).sum()).mean() for _ in range(5000)]
    return dict(by_album=R.groupby('album')[col].mean().round(3).to_dict(), diff=round(obs, 3),
                ci95=[round(np.percentile(bs, 2.5), 3), round(np.percentile(bs, 97.5), 3)],
                p_two=round((np.sum(np.abs(null) >= abs(obs)) + 1) / (n_perm + 1), 4))

res = dict(vocalise_stanzas=len(VOCAL), NEAR=NEAR, pca_var_explained=var2, n_songs=len(R))
for v in ('A', 'B', 'C', 'D'):
    res[v] = {c: perm_album(f'{v}_{c}') for c in ('Rn', 'zRn', 'rank_first', 'S', 'zS', 'PR', 'L')}
    res[v]['songs_circle_p05'] = R[R[f'{v}_pRn_low'] < 0.05][['album', 'title']].values.tolist()
    res[v]['songs_arc_p05'] = R[R[f'{v}_pRn_high'] < 0.05][['album', 'title']].values.tolist()
    res[v]['n_songs_tested'] = int(R[f'{v}_Rn'].notna().sum())
res['dumb_predictor'] = dict(
    last_is_copy_by_album=R.groupby('album').last_is_copy.mean().round(3).to_dict(),
    last_near_copy_by_album=R.groupby('album').last_near_copy.mean().round(3).to_dict(),
    A_Rn_mean_if_last_copy=round(R[R.last_is_copy == 1].A_Rn.mean(), 3),
    A_Rn_mean_if_not=round(R[R.last_is_copy == 0].A_Rn.mean(), 3),
    circleA_explained_by_copy=int(R[(R.A_pRn_low < 0.05)].last_near_copy.sum()),
    circleA_total=int((R.A_pRn_low < 0.05).sum()))
# PR depends on n: residualize on log(n_unique)
for v in ('B',):
    ok = R[f'{v}_PR'].notna()
    X = np.c_[np.ones(ok.sum()), np.log(R.loc[ok, f'{v}_T'])]
    beta = np.linalg.lstsq(X, R.loc[ok, f'{v}_PR'], rcond=None)[0]
    R.loc[ok, 'PR_resid'] = R.loc[ok, f'{v}_PR'] - X @ beta
res['PR_resid_logn'] = perm_album('PR_resid')
json.dump(res, open(OUT / 'trajectory_results.json', 'w'), indent=1, ensure_ascii=False, default=float)
print(json.dumps(res, indent=1, ensure_ascii=False, default=float))
pd.set_option('display.width', 250)
print(R[['album', 'n', 'title', 'last_is_copy', 'last_near_copy', 'A_Rn', 'A_pRn_low', 'A_pRn_high', 'B_T', 'B_Rn', 'B_pRn_low', 'B_pRn_high', 'C_T', 'C_Rn', 'C_pRn_high', 'D_T', 'D_Rn', 'D_pRn_high', 'B_rank_first', 'B_PR']].round(3).to_string())

# Figure data in full space (no PCA distortion): distance to first stanza along sung position
curv = []
for (alb, n), s in songs.items():
    v0 = E[s['seq'][0]]
    for t, (i, r) in enumerate(zip(s['ids'], s['seq'])):
        curv.append(dict(album=alb, n=n, title=s['title'], pos=t, rel_pos=round(t / max(1, len(s['seq']) - 1), 3),
                         is_copy=int(i in s['ids'][:t]), vocalise=int(r in VOCAL), d_to_first=round(float(1 - v0 @ E[r]), 4)))
pd.DataFrame(curv).to_csv(OUT / 'fig_distance_to_first.csv', index=False)

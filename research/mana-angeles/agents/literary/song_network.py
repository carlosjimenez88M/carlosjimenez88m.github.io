"""Album-level word networks that cannot be won by a single chorus.

Three designs, all per album, lemma units from tidy_lemmas.csv (unique stanzas):

A. Song x lemma bipartite (binary). Lemma pair weight = number of songs containing both.
   Null: curveball on the song x lemma matrix (fixes each song's vocabulary size and each
   lemma's song-frequency). One-sided p per pair, BH within album.
B. Song-song projection: weight = sum of idf (log S/df) over shared lemmas. Same null.
   z-score per song pair; which lemmas carry each excess pair.
C. Cross-song collocations: pair (a,b) scores k = number of *distinct songs* in which a and b
   share a stanza. Null: curveball swaps only between stanzas of the SAME song, which keeps
   every song's lemma set and stanza lengths. So the null holds fixed which songs contain both
   words; only "do they sit in the same stanza" is randomised. k >= 2 under this null = a
   collocation that recurs across songs beyond within-song chance.
Function words (pre-specified list below, fixed before looking at results) are dropped.
Outputs: agents/literary/out/net_*.csv / net_summary.json (lemmas + counts only, no lyrics).
"""
import json
from pathlib import Path
from itertools import combinations
import numpy as np, pandas as pd
from scipy.stats import false_discovery_control

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[3]
CACHE = ROOT / '.research-cache/mana-angeles'; OUT = HERE / 'out'; OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(20261222)
STOP = set('no ya más qué cómo dónde quién sin ser estar haber tener hacer ir decir dar poner ver '
           'saber poder querer dejar venir llegar pasar seguir sí oh yeah uh ah eh hey nada todo '
           'algo así aquí ahí bien mal tan tanto muy siempre nunca ma solo cuando'.split())
B = 2000
d = pd.read_csv(CACHE / 'tidy_lemmas.csv')
d = d[~d.lemma.isin(STOP)].drop_duplicates(['unit', 'lemma'])

def curveball_rows(rows, steps, groups=None):
    """rows: list of sets. If groups given, swaps only between rows with the same group."""
    n = len(rows)
    if groups is None: pools = [np.arange(n)]
    else: pools = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    pools = [p for p in pools if len(p) >= 2]
    w = np.array([len(p) for p in pools], float); w /= w.sum()
    for _ in range(steps):
        p = pools[rng.choice(len(pools), p=w)]
        i, j = rng.choice(p, 2, replace=False)
        a, b = rows[i] - rows[j], rows[j] - rows[i]
        if not a or not b: continue
        pool = list(a | b); rng.shuffle(pool); k = len(a)
        rows[i] = (rows[i] - a) | set(pool[:k]); rows[j] = (rows[j] - b) | set(pool[k:])
    return rows

def to_mat(rows, nv):
    X = np.zeros((len(rows), nv), np.int8)
    for r, cols in enumerate(rows): X[r, list(cols)] = 1
    return X

summary = {}
for tag, a in d.groupby('tag'):
    songs = a.drop_duplicates('n').sort_values('n')[['n', 'title']].values.tolist()
    S = len(songs); title = dict(songs)
    # ---------- A + B: song x lemma ----------
    sl = a.drop_duplicates(['n', 'lemma'])
    sdf = sl.groupby('lemma').n.nunique(); vocab = sorted(sdf[sdf >= 2].index)  # cross-song words only
    vi = {v: i for i, v in enumerate(vocab)}; si = {s: i for i, (s, _) in enumerate(songs)}
    rows = [set() for _ in songs]
    for s, l in zip(sl.n, sl.lemma):
        if l in vi: rows[si[s]].add(vi[l])
    X = to_mat(rows, len(vocab)); C = X.T.astype(int) @ X
    idf = np.log(S / X.sum(0)); W = (X * idf) @ X.T          # song-song weighted overlap
    iu = np.triu_indices(len(vocab), 1); su = np.triu_indices(S, 1)
    geC = np.zeros(len(iu[0])); geW = np.zeros(len(su[0])); Wn = np.zeros((B, len(su[0])))
    cur = [set(r) for r in rows]
    for b in range(B):
        cur = curveball_rows(cur, 5 * S * 10)
        Y = to_mat(cur, len(vocab)); Cb = Y.T.astype(int) @ Y; Wb = (Y * idf) @ Y.T
        geC += Cb[iu] >= C[iu]; geW += Wb[su] >= W[su] - 1e-12; Wn[b] = Wb[su]
    pa = (geC + 1) / (B + 1)
    EA = pd.DataFrame({'item1': np.array(vocab)[iu[0]], 'item2': np.array(vocab)[iu[1]],
                       'co_songs': C[iu], 'p_null': pa})
    EA['q'] = false_discovery_control(EA.p_null, method='bh')
    EA = EA[EA.co_songs >= 2].sort_values(['p_null', 'co_songs'], ascending=[True, False])
    EA.to_csv(OUT / f'net_A_lemma_pairs_{tag}.csv', index=False)
    pw = (geW + 1) / (B + 1); z = (W[su] - Wn.mean(0)) / Wn.std(0)
    shared = []
    for k, (i, j) in enumerate(zip(*su)):
        sh = [vocab[c] for c in np.flatnonzero(X[i] & X[j])]
        sh = sorted(sh, key=lambda v: -idf[vi[v]])
        shared.append(' '.join(sh[:8]))
    EB = pd.DataFrame({'song1': [songs[i][1] for i in su[0]], 'song2': [songs[j][1] for j in su[1]],
                       'track_gap': su[1] - su[0], 'w_idf': W[su].round(2), 'z': z.round(2),
                       'p_null': pw, 'shared_top': shared})
    EB['q'] = false_discovery_control(EB.p_null, method='bh')
    EB = EB.sort_values('z', ascending=False); EB.to_csv(OUT / f'net_B_song_pairs_{tag}.csv', index=False)
    # adjacency in track order: do neighbouring tracks share more than distant ones?
    adj = EB.track_gap == 1
    # ---------- C: cross-song collocations, within-song null ----------
    st = a[a.lemma.isin(vocab)]
    units = sorted(st.unit.unique()); ui = {u: i for i, u in enumerate(units)}
    grp = st.drop_duplicates('unit').set_index('unit').n.reindex(units).values
    srows = [set() for _ in units]
    for u, l in zip(st.unit, st.lemma): srows[ui[u]].add(vi[l])
    def k_songs(rows_):
        Y = to_mat(rows_, len(vocab)); K = np.zeros((len(vocab), len(vocab)), int)
        for g in np.unique(grp):
            Yg = Y[grp == g].astype(int); K += ((Yg.T @ Yg) > 0)
        return K
    K = k_songs(srows); geK = np.zeros(len(iu[0])); nk2 = np.zeros(B)
    cur = [set(r) for r in srows]
    for b in range(B):
        cur = curveball_rows(cur, 5 * len(units), groups=grp)
        Kb = k_songs(cur); geK += Kb[iu] >= K[iu]; nk2[b] = (Kb[iu] >= 2).sum()
    pc = (geK + 1) / (B + 1)
    EC = pd.DataFrame({'item1': np.array(vocab)[iu[0]], 'item2': np.array(vocab)[iu[1]],
                       'k_songs_same_stanza': K[iu], 'songs_with_both': C[iu], 'p_null': pc})
    EC = EC[EC.k_songs_same_stanza >= 2].copy()
    EC['songs'] = [' | '.join(title[s] for s in np.unique(grp) if
                   any((vi[x] in srows[r] and vi[y] in srows[r]) for r in np.flatnonzero(grp == s)))
                   for x, y in zip(EC.item1, EC.item2)]
    EC['q_within_k2'] = false_discovery_control(EC.p_null, method='bh') if len(EC) else []
    EC = EC.sort_values('p_null'); EC.to_csv(OUT / f'net_C_cross_song_colloc_{tag}.csv', index=False)
    obs_k2 = int((K[iu] >= 2).sum())
    summary[tag] = {
        'songs': S, 'cross_song_vocab': len(vocab),
        'A_pairs_co2': int(len(EA)), 'A_p_lt_05': int((EA.p_null < .05).sum()), 'A_q_lt_10': int((EA.q < .10).sum()),
        'B_song_pairs_p_lt_05': int((EB.p_null < .05).sum()), 'B_top': EB.head(5)[['song1', 'song2', 'z', 'p_null']].to_dict('records'),
        'B_mean_z_adjacent': float(EB.z[adj].mean()), 'B_mean_z_nonadjacent': float(EB.z[~adj].mean()),
        'C_obs_pairs_k2': obs_k2, 'C_null_mean_k2': float(nk2.mean()), 'C_null_sd_k2': float(nk2.std()),
        'C_p_total': float(((nk2 >= obs_k2).sum() + 1) / (B + 1)),
        'C_pairs_p_lt_05': int((EC.p_null < .05).sum())}
    print(tag, json.dumps(summary[tag], ensure_ascii=False, indent=0))
    print(EC.head(12).to_string(index=False, max_colwidth=80))
    print(EB.head(8).to_string(index=False, max_colwidth=70))
json.dump(summary, open(OUT / 'net_summary.json', 'w'), ensure_ascii=False, indent=1)

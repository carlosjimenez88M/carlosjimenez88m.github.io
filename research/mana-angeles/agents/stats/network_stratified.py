"""Song-stratified null for the stanza word network (audit of null_network.py).

Null S1 (exact): for each word pair, the stanza co-occurrence count is a sum over songs of
independent hypergeometrics (word occurrences exchangeable among the stanzas of the SAME song,
per-song word frequencies fixed = song topic fixed). Exact p by convolution (Zelen / stratified
Fisher, the exact version of CMH). BH over all pairs.
Null S2 (simulation): curveball swaps restricted to stanzas within one song: preserves stanza
lengths AND per-song word frequencies. B draws, statistic = co-occurrence count.
Sensitivity: collapse chorus variants (within-song Jaccard of lemma sets >= 0.5) into one unit.
Also: song-level (12 x V) co-presence test with curveball over songs (cross-song topical edges).
No lyrics are written: only lemma pairs and counts.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import hypergeom, fisher_exact, false_discovery_control
ROOT = Path(__file__).resolve().parents[4]; CACHE = ROOT / '.research-cache/mana-angeles'
OUT = Path(__file__).parent / 'out'; OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(20261222)
d = pd.read_csv(CACHE / 'tidy_lemmas.csv')
B = 2000

def strat_pvalue(xi, xj, song, c_obs):
    """P(sum_s H_s >= c_obs), H_s ~ Hypergeom(n_s, K_is, K_js)."""
    dist = np.array([1.0])
    for s in np.unique(song):
        m = song == s; n = m.sum(); ki = xi[m].sum(); kj = xj[m].sum()
        if ki == 0 or kj == 0: continue
        ks = np.arange(0, min(ki, kj) + 1)
        dist = np.convolve(dist, hypergeom.pmf(ks, n, ki, kj))
    return min(1.0, float(dist[c_obs:].sum())) if c_obs < len(dist) else 0.0, float((np.arange(len(dist)) * dist).sum())

def curveball_block(rows, groups, steps):
    rows = [set(r) for r in rows]
    for g in groups:
        if len(g) < 2: continue
        for _ in range(steps * len(g)):
            i, j = rng.choice(g, 2, replace=False)
            a, b = rows[i] - rows[j], rows[j] - rows[i]
            if not a and not b: continue
            pool = list(a | b); rng.shuffle(pool); k = len(a)
            rows[i] = (rows[i] - a) | set(pool[:k]); rows[j] = (rows[j] - b) | set(pool[k:])
    return rows

def collapse_variants(a, thr=0.5):
    """Merge stanzas of the same song whose lemma sets have Jaccard >= thr (chorus variants)."""
    sets = a.groupby('unit').lemma.apply(set); title = a.drop_duplicates('unit').set_index('unit').title
    mapping = {}
    for t, us in title.groupby(title):
        us = list(us.index); rep = {}
        for u in us:
            for r in rep:
                if len(sets[u] & sets[r]) / len(sets[u] | sets[r]) >= thr: mapping[u] = r; break
            else: rep[u] = 1; mapping[u] = u
    a = a.copy(); a['unit'] = a.unit.map(mapping)
    return a.drop_duplicates(['unit', 'lemma'])

def analyse(a, tag, label, sim=True):
    a = a.drop_duplicates(['unit', 'lemma'])
    dfc = a.groupby('lemma').unit.nunique(); vocab = sorted(dfc[dfc >= 3].index)
    k = a[a.lemma.isin(vocab)]; units = sorted(k.unit.unique())
    ui = {u: i for i, u in enumerate(units)}; vi = {v: i for i, v in enumerate(vocab)}
    X = np.zeros((len(units), len(vocab)), int)
    for u, l in zip(k.unit, k.lemma): X[ui[u], vi[l]] = 1
    song = a.drop_duplicates('unit').set_index('unit').title.reindex(units).values
    N = len(units); df = X.sum(0); C = X.T @ X; iu = np.triu_indices(len(vocab), 1)
    rows = []
    for i, j in zip(*iu):
        c = int(C[i, j])
        if c == 0: pf = 1.0
        else: pf = fisher_exact([[c, df[i] - c], [df[j] - c, N - df[i] - df[j] + c]], alternative='greater').pvalue
        ps, ec = strat_pvalue(X[:, i], X[:, j], song, c)
        both = np.flatnonzero(X[:, i] & X[:, j])
        # songs where both words appear at all (topic overlap) vs songs where they share a stanza
        sh = [s for s in np.unique(song) if X[song == s, i].any() and X[song == s, j].any()]
        rows.append((vocab[i], vocab[j], c, round(ec, 3), len(set(song[both])), len(sh), pf, ps))
    E = pd.DataFrame(rows, columns=['item1', 'item2', 'co_stanzas', 'E_strat', 'co_songs_stanza', 'co_songs_present', 'p_fisher', 'p_strat'])
    E['q_fisher'] = false_discovery_control(E.p_fisher, method='bh')
    E['q_strat'] = false_discovery_control(E.p_strat, method='bh')
    # BY (arbitrary dependence) as conservative check
    E['q_strat_by'] = false_discovery_control(E.p_strat, method='by')
    E['p_cb_strat'] = np.nan
    if sim:
        S = E.index[(E.q_fisher < .05) | (E.p_strat < .01)]
        groups = [list(np.flatnonzero(song == s)) for s in np.unique(song)]
        cur = [list(np.flatnonzero(r)) for r in X]; ge = np.zeros(len(S))
        pr = [(vi[E.item1[s]], vi[E.item2[s]]) for s in S]; cobs = E.co_stanzas[S].values
        for b in range(B):
            cur = curveball_block(cur, groups, 5)
            Y = np.zeros_like(X)
            for r, cols in enumerate(cur): Y[r, list(cols)] = 1
            Cb = Y.T @ Y
            ge += np.array([Cb[i, j] for i, j in pr]) >= cobs
        E.loc[S, 'p_cb_strat'] = (ge + 1) / (B + 1)
    # song-level co-presence (12 songs x vocab), curveball over songs: are cross-song topical edges beyond chance?
    titles = np.unique(song); Z = np.array([X[song == t].any(0) for t in titles]).astype(int)
    Cz = Z.T @ Z; gez = np.zeros(len(iu[0])); cur = [list(np.flatnonzero(r)) for r in Z]
    allrows = [np.arange(len(titles))]
    for b in range(B if sim else 0):
        cur = curveball_block(cur, allrows, 10)
        Y = np.zeros_like(Z)
        for r, cols in enumerate(cur): Y[r, list(cols)] = 1
        gez += (Y.T @ Y)[iu] >= Cz[iu]
    if sim:
        E['p_song_level'] = (gez + 1) / (B + 1); E['q_song_level'] = false_discovery_control(E.p_song_level, method='bh')
    fs = E[E.q_fisher < .05]; ss = E[E.q_strat < .05]
    summ = {'units': N, 'vocab': len(vocab), 'pairs': len(E),
            'fisher_sig': len(fs), 'fisher_sig_cross': int((fs.co_songs_stanza >= 2).sum()),
            'strat_sig': len(ss), 'strat_sig_cross': int((ss.co_songs_stanza >= 2).sum()),
            'strat_sig_BY': int((E.q_strat_by < .05).sum()),
            'fisher_sig_also_strat': int(((E.q_fisher < .05) & (E.q_strat < .05)).sum()),
            'cb_strat_lt05_among_fisher_sig': int((E.loc[fs.index, 'p_cb_strat'] < .05).sum()) if sim else None,
            'min_p_strat': float(E.p_strat.min()),
            'song_level_sig_q05': int((E.q_song_level < .05).sum()) if sim else None,
            'song_level_min_p': float(E.p_song_level.min()) if sim else None,
            'cross_song_fisher_edges': fs[fs.co_songs_stanza >= 2][['item1', 'item2', 'co_stanzas', 'E_strat', 'co_songs_stanza', 'q_fisher', 'p_strat', 'q_strat', 'p_cb_strat']].round(4).to_dict('records'),
            'top_strat': E.nsmallest(8, 'p_strat')[['item1', 'item2', 'co_stanzas', 'E_strat', 'co_songs_stanza', 'p_strat', 'q_strat', 'p_cb_strat']].round(5).to_dict('records')}
    E.sort_values('p_strat').to_csv(OUT / f'edges_strat_{tag}_{label}.csv', index=False)
    print(tag, label, {k: v for k, v in summ.items() if not isinstance(v, list)})
    return summ

res = {}
for tag, a in d.groupby('tag'):
    res[f'{tag}_unique'] = analyse(a, tag, 'unique')
    ac = collapse_variants(a)
    res[f'{tag}_collapsed'] = analyse(ac, tag, 'collapsed', sim=False)
    res[f'{tag}_collapsed']['units_before_after'] = [int(a.unit.nunique()), int(ac.unit.nunique())]
json.dump(res, open(OUT / 'network_stratified.json', 'w'), ensure_ascii=False, indent=1, default=float)

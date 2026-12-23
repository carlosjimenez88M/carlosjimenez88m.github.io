"""Phi network per album: Fisher exact + BH (primary), curveball null that also
preserves stanza lengths (robustness check on surviving edges), and a split into
within-song vs. across-song support."""
import json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import fisher_exact, false_discovery_control
ROOT = Path(__file__).resolve().parents[2]; CACHE = ROOT / '.research-cache/mana-angeles'
OUT = Path(__file__).parent / 'outputs'; OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(20261222)
d = pd.read_csv(CACHE / 'tidy_lemmas.csv')

def curveball(rows, steps):
    rows = [set(r) for r in rows]; n = len(rows)
    for _ in range(steps):
        i, j = rng.choice(n, 2, replace=False)
        a, b = rows[i] - rows[j], rows[j] - rows[i]
        if not a and not b: continue
        pool = list(a | b); rng.shuffle(pool); k = len(a)
        rows[i] = (rows[i] - a) | set(pool[:k]); rows[j] = (rows[j] - b) | set(pool[k:])
    return rows

summary = {}
for tag, a in d.groupby('tag'):
    a = a.drop_duplicates(['unit', 'lemma'])
    dfc = a.groupby('lemma').unit.nunique(); vocab = sorted(dfc[dfc >= 3].index)
    k = a[a.lemma.isin(vocab)]
    units = sorted(k.unit.unique())            # same unit set as widyr (units with >=1 kept word)
    ui = {u: i for i, u in enumerate(units)}; vi = {v: i for i, v in enumerate(vocab)}
    X = np.zeros((len(units), len(vocab)), int)
    for u, l in zip(k.unit, k.lemma): X[ui[u], vi[l]] = 1
    song = a.drop_duplicates('unit').set_index('unit').title.reindex(units).values
    N = len(units); df = X.sum(0); iu = np.triu_indices(len(vocab), 1)
    R = np.corrcoef(X, rowvar=False); C = X.T @ X
    rows = []
    for i, j in zip(*iu):
        c = C[i, j]
        p = fisher_exact([[c, df[i] - c], [df[j] - c, N - df[i] - df[j] + c]], alternative='greater').pvalue
        both = np.flatnonzero(X[:, i] & X[:, j])
        rows.append((vocab[i], vocab[j], R[i, j], int(c), len(set(song[both])), p, sorted(set(song[both]))))
    E = pd.DataFrame(rows, columns=['item1', 'item2', 'phi', 'co_stanzas', 'co_songs', 'p_fisher', 'songs'])
    E['q_fisher'] = false_discovery_control(E.p_fisher, method='bh')
    # curveball robustness for surviving edges
    S = E.index[E.q_fisher < .05]; ge = np.zeros(len(S)); B = 2000
    cur = [list(np.flatnonzero(r)) for r in X]
    pairs = [(vi[E.item1[s]], vi[E.item2[s]]) for s in S]
    for b in range(B):
        cur = curveball(cur, 5 * N)
        Y = np.zeros_like(X)
        for r, cols in enumerate(cur): Y[r, list(cols)] = 1
        Rb = np.corrcoef(Y, rowvar=False)
        ge += np.array([Rb[i, j] >= R[i, j] - 1e-12 for i, j in pairs])
    E['p_curveball'] = np.nan; E.loc[S, 'p_curveball'] = (ge + 1) / (B + 1)
    E = E.sort_values('phi', ascending=False); E.to_csv(OUT / f'edges_{tag}.csv', index=False)
    spread = {v: sorted(set(song[np.flatnonzero(X[:, vi[v]])])) for v in vocab}
    json.dump({'units': N, 'vocab': len(vocab), 'df': {v: int(dfc[v]) for v in vocab}, 'songs': spread},
              open(OUT / f'vocab_{tag}.json', 'w'), ensure_ascii=False, indent=1)
    s = E[E.q_fisher < .05]
    summary[tag] = {'units': N, 'vocab': len(vocab), 'pairs': len(E), 'sig': len(s), 'sig_cross_song': int((s.co_songs >= 2).sum()),
                    'sig_curveball_05': int((s.p_curveball < .05).sum())}
    print(tag, summary[tag])
    print(s[s.co_songs >= 2][['item1', 'item2', 'phi', 'co_stanzas', 'co_songs', 'q_fisher', 'p_curveball', 'songs']].to_string(index=False, max_colwidth=70))
json.dump(summary, open(OUT / 'network_summary.json', 'w'), indent=1)

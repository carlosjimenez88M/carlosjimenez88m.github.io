"""armonia: is Selva's negative chroma Mantel an artifact of block-mean similarity? Block-mean vs time-aligned similarity."""
from pathlib import Path
exec(open(Path(__file__).parent / 'analyze.py').read().split('# ---------- 2/3.')[0])
from scipy.stats import spearmanr
out = {}
for name in SONGS:
    z = np.load(AUD / f'{name}.npz'); bt = z['beat_times'].astype(float); C = z['chroma'].astype(float)
    Cn = C / (np.linalg.norm(C, axis=0, keepdims=True) + 1e-9); m = min(len(bt), Cn.shape[1]); bt = bt[:m]; Cn = Cn[:, :m]
    st = D[name]['st']; starts = [r['start'] for r in st]; ends = starts[1:] + [starts[-1] + 30]  # same untrimmed spans as Mantel
    sp = [np.flatnonzero((bt >= a) & (bt < b)) for a, b in zip(starts, ends)]
    g, chorus = groups(name)
    al, nn = st[0]['album'], st[0]['n']; key = lambda r: r['stanza'] if r['repeat_of'] is None else r['repeat_of']
    V = np.array([emb[(al, nn, key(r))] for r in st]); Tm = V @ V.T
    def block(i, j): return float((Cn[:, sp[i]].T @ Cn[:, sp[j]]).mean())
    def aligned(i, j):
        a, b = sp[i], sp[j]; best = -1
        for s in range(-2, 3):
            L = min(len(a), len(b)) - abs(s)
            if L < 4: continue
            x = a[max(0, s):max(0, s) + L]; y = b[max(0, -s):max(0, -s) + L]
            best = max(best, float(np.mean(np.sum(Cn[:, x] * Cn[:, y], 0))))
        return best
    P = [(i, j) for i in range(len(st)) for j in range(i + 1, len(st)) if len(sp[i]) >= 4 and len(sp[j]) >= 4]
    tb = [Tm[i, j] for i, j in P]; bb = [block(i, j) for i, j in P]; aa = [aligned(i, j) for i, j in P]
    rb = spearmanr(tb, bb)[0]; ra = spearmanr(tb, aa)[0]
    # null for aligned: circularly shift chroma (preserves autocorrelation)
    NR = [q for q, (i, j) in enumerate(P) if Tm[i, j] <= 0.95]
    ra_nr = spearmanr([tb[q] for q in NR], [aa[q] for q in NR])[0]; rb_nr = spearmanr([tb[q] for q in NR], [bb[q] for q in NR])[0]
    null = []; null_nr = []
    Cs = Cn.copy()
    for _ in range(300):
        k = rng.integers(16, m - 16); Cn = np.roll(Cs, k, axis=1)
        al_ = [aligned(i, j) for i, j in P]
        null.append(spearmanr(tb, al_)[0]); null_nr.append(spearmanr([tb[q] for q in NR], [al_[q] for q in NR])[0])
    Cn = Cs
    null = np.array(null); null_nr = np.array(null_nr)
    cc = [(i, j) for i, j in P if Tm[i, j] > 0.95]
    out[SH[name]] = dict(rho_aligned_norep=round(float(ra_nr), 3), rho_block_norep=round(float(rb_nr), 3),
                         p_aligned_norep=round(float((1 + (np.abs(null_nr) >= abs(ra_nr)).sum()) / 301), 4),rho_text_vs_block=round(float(rb), 3), rho_text_vs_aligned=round(float(ra), 3),
                         p_aligned_circshift_two_sided=round(float((1 + (np.abs(null) >= abs(ra)).sum()) / 301), 4),
                         textcopies_block_mean=round(float(np.mean([block(i, j) for i, j in cc])), 3) if cc else None,
                         textcopies_aligned_mean=round(float(np.mean([aligned(i, j) for i, j in cc])), 3) if cc else None,
                         otherpairs_block_mean=round(float(np.mean([block(i, j) for i, j in P if Tm[i, j] <= 0.95])), 3),
                         otherpairs_aligned_mean=round(float(np.mean([aligned(i, j) for i, j in P if Tm[i, j] <= 0.95])), 3), n_pairs=len(P), n_copy_pairs=len(cc))
json.dump(out, open(OUT / 'selva_metric.json', 'w'), indent=1, ensure_ascii=False)
print(json.dumps(out, indent=0, ensure_ascii=False))

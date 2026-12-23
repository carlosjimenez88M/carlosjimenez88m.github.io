"""Robust re-test of the stanza-level text-audio alignment (audit of text_audio_alignment.py).

Per song: Spearman rho between upper-triangle text similarity (embedding cosine) and audio
similarity (mean beat-SSM block between stanza spans).
Variants : ALL pairs (original) | NOREP: drop pairs that are copies of the same original stanza
           (text_sim = 1 by construction) | UNIQ: drop repeated stanzas entirely | NOHI: drop pairs with text_sim > .9.
Nulls    : (L) stanza-label permutation (original, exchangeable) ; (C) cyclic shift of stanza order
           (n-1 shifts, min p = 1/n) ; (T) circular time shift of the audio (roll the beat SSM by tau
           beats, |tau| >= 16 beats, recompute block means with the same lyric spans) - preserves
           autocorrelation of both modalities.
Effect   : node (stanza) bootstrap 95% percentile CI, B=2000; jackknife.
Combine  : Stouffer (equal and sqrt(n_pairs) weights) and Fisher on null-T p; random-effects (DL)
           meta-analysis of Fisher-z with bootstrap SE; Holm across the 5 songs.
Outputs only numbers (no lyrics).
"""
import json, re, unicodedata
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr, norm as N, combine_pvalues
HERE = Path(__file__).resolve().parent; PROJ = HERE.parents[1]; ROOT = PROJ.parents[1]
CACHE = ROOT / '.research-cache/mana-angeles'; AUD = PROJ / 'outputs/audio'; OUT = HERE / 'out'; OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(20261222)
nrm = lambda s: re.sub(r'[^a-z ]', '', ''.join(c for c in unicodedata.normalize('NFKD', s.lower()) if not unicodedata.combining(c)))
rows = json.loads((CACHE / 'stanzas.json').read_text())
summ = json.loads((AUD / 'summary.json').read_text())

def block_means(S, spans):
    n = len(spans); A = np.full((n, n), np.nan)
    for i in range(n):
        for j in range(n):
            if len(spans[i]) and len(spans[j]): A[i, j] = S[np.ix_(spans[i], spans[j])].mean()
    return A

def rho_of(T, A, mask):
    t, a = T[mask], A[mask]; ok = ~np.isnan(a)
    return spearmanr(t[ok], a[ok]).statistic if ok.sum() > 3 else np.nan

def pv(null, obs): null = np.asarray(null); null = null[~np.isnan(null)]; return (np.sum(null >= obs - 1e-12) + 1) / (len(null) + 1)

res = {}; B = 2000
for name in summ:
    st = sorted([r for r in rows if r['album'].startswith('Cuando') and nrm(r['title']) == nrm(name)], key=lambda r: r['stanza'])
    z = np.load(PROJ / f'outputs/align_{nrm(name).replace(" ", "_")}.npz'); T = z['text']; A0 = z['audio']
    au = np.load(AUD / f'{name}.npz'); bt = au['beat_times'].astype(float); S = au['ssm'].astype(float); nb = len(S)
    dur = summ[name]['duration_s']; starts = [r['start'] for r in st]; ends = starts[1:] + [min(dur, starts[-1] + 30)]
    spans = [np.flatnonzero((bt >= a) & (bt < b)) for a, b in zip(starts, ends)]
    A = block_means(S, spans); assert np.allclose(np.nan_to_num(A), np.nan_to_num(A0), atol=1e-3)
    n = len(st); orig = np.array([r['stanza'] if r['repeat_of'] is None else r['repeat_of'] for r in st])
    isrep = np.array([r['repeat_of'] is not None for r in st])
    I, J = np.triu_indices(n, 1)
    def mask_for(variant, Tm=T, og=orig, rep=isrep, nn=n):
        M = np.zeros((nn, nn), bool); M[np.triu_indices(nn, 1)] = True
        if variant == 'NOREP': M &= og[:, None] != og[None, :]
        if variant == 'UNIQ': M &= (~rep)[:, None] & (~rep)[None, :]
        if variant == 'NOHI': M &= Tm < .9
        return M
    out = {'stanzas': n, 'repeats': int(isrep.sum()), 'beats': nb}
    out['exact_repeat_pairs'] = int((orig[I] == orig[J]).sum()); out['pairs'] = len(I)
    rp = orig[I] == orig[J]
    out['audio_sim_mean_repeat_pairs'] = float(np.nanmean(A[I, J][rp])) if rp.any() else None
    out['audio_sim_mean_other_pairs'] = float(np.nanmean(A[I, J][~rp]))
    shifts = [s for s in range(nb) if min(s, nb - s) >= 16]
    for v in ['ALL', 'NOREP', 'UNIQ', 'NOHI']:
        M = mask_for(v); r0 = rho_of(T, A, M); o = {'rho': r0, 'n_pairs': int(M.sum())}
        if np.isnan(r0): out[v] = o; continue
        o['p_label'] = pv([rho_of(T, A[np.ix_(p, p)], M) for p in (rng.permutation(n) for _ in range(5000))], r0)
        # cyclic stanza shift: permute audio rows/cols by roll; mask stays on text indices
        o['p_cyclic'] = pv([rho_of(T, A[np.ix_(np.roll(np.arange(n), k), np.roll(np.arange(n), k))], M) for k in range(1, n)], r0)
        nt = [rho_of(T, block_means(np.roll(np.roll(S, -s, 0), -s, 1), spans), M) for s in shifts]
        o['p_timeshift'] = pv(nt, r0); o['n_shifts'] = len(shifts)
        o['p_timeshift_lower'] = pv(-np.asarray(nt), -r0); o['p_timeshift_two'] = min(1.0, 2 * min(o['p_timeshift'], o['p_timeshift_lower']))
        o['z_vs_timeshift'] = float((r0 - np.nanmean(nt)) / np.nanstd(nt))
        o['null_timeshift_mean'] = float(np.nanmean(nt)); o['null_timeshift_sd'] = float(np.nanstd(nt))
        # node bootstrap
        bs = []
        for _ in range(B):
            k = rng.choice(n, n, replace=True)
            Tb, Ab = T[np.ix_(k, k)], A[np.ix_(k, k)]
            Mb = mask_for(v, Tb, orig[k], isrep[k], n) & (k[:, None] != k[None, :])
            bs.append(rho_of(Tb, Ab, Mb))
        bs = np.array(bs); bs = bs[~np.isnan(bs)]
        o['boot_ci'] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
        o['boot_se_z'] = float(np.std(np.arctanh(np.clip(bs, -.999, .999))))
        o['jackknife_range'] = [float(x) for x in np.nanpercentile([rho_of(np.delete(np.delete(T, i, 0), i, 1), np.delete(np.delete(A, i, 0), i, 1),
                               mask_for(v, np.delete(np.delete(T, i, 0), i, 1), np.delete(orig, i), np.delete(isrep, i), n - 1)) for i in range(n)], [0, 100])]
        out[v] = o
    res[name] = out
    print(name, n, {v: {k: (round(x, 3) if isinstance(x, float) else x) for k, x in out[v].items() if k in ('rho', 'n_pairs', 'p_label', 'p_cyclic', 'p_timeshift', 'boot_ci')} for v in ['ALL', 'NOREP', 'UNIQ']})

def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o): run = max(run, (m - r) * p[i]); adj[i] = min(1, run)
    return adj.tolist()

comb = {}
names = list(res)
for v in ['ALL', 'NOREP', 'UNIQ', 'NOHI']:
    for nul in ['p_label', 'p_timeshift']:
        ps = np.array([res[k][v][nul] for k in names]); w = np.sqrt([res[k][v]['n_pairs'] for k in names])
        ps = np.clip(ps, 1e-6, 1 - 1e-3); zs = N.isf(ps)
        comb[f'{v}_{nul}'] = {'p': dict(zip(names, ps.round(4).tolist())), 'holm': dict(zip(names, np.round(holm(ps), 4).tolist())),
                              'stouffer_equal_p': float(N.sf(zs.sum() / np.sqrt(len(zs)))),
                              'stouffer_wsqrtpairs_p': float(N.sf((w * zs).sum() / np.sqrt((w ** 2).sum()))),
                              'fisher_p': float(combine_pvalues(ps, method='fisher').pvalue)}
    # random-effects meta on Fisher z (bootstrap SE)
    zz = np.arctanh([res[k][v]['rho'] for k in names]); se = np.array([res[k][v]['boot_se_z'] for k in names])
    wf = 1 / se ** 2; zf = (wf * zz).sum() / wf.sum(); Q = (wf * (zz - zf) ** 2).sum(); df = len(zz) - 1
    tau2 = max(0, (Q - df) / (wf.sum() - (wf ** 2).sum() / wf.sum())); wr = 1 / (se ** 2 + tau2)
    zr = (wr * zz).sum() / wr.sum(); ser = 1 / np.sqrt(wr.sum())
    from scipy.stats import chi2
    comb[f'{v}_meta'] = {'rho_RE': float(np.tanh(zr)), 'ci95': [float(np.tanh(zr - 1.96 * ser)), float(np.tanh(zr + 1.96 * ser))],
                         'tau2': float(tau2), 'Q': float(Q), 'Q_p': float(chi2.sf(Q, df)), 'I2': float(max(0, (Q - df) / Q)) if Q > 0 else 0.0}
    # Hundido - Selva contrast (independent bootstraps -> normal approx on z)
    h, s = 'Hundido en Un Rincón', 'Selva Negra'
    dz = np.arctanh(res[h][v]['rho']) - np.arctanh(res[s][v]['rho']); sed = np.hypot(res[h][v]['boot_se_z'], res[s][v]['boot_se_z'])
    comb[f'{v}_hundido_minus_selva'] = {'dz': float(dz), 'ci95_z': [float(dz - 1.96 * sed), float(dz + 1.96 * sed)], 'p_two_sided': float(2 * N.sf(abs(dz) / sed))}
    hz, sz = res[h][v]['z_vs_timeshift'], res[s][v]['z_vs_timeshift']
    comb[f'{v}_hundido_minus_selva']['timeshift_z_contrast'] = float((hz - sz) / np.sqrt(2))
    comb[f'{v}_two_sided_holm'] = dict(zip(names, np.round(holm([res[k][v]['p_timeshift_two'] for k in names]), 4).tolist()))
res['_combined'] = comb
json.dump(res, open(OUT / 'mantel_robust.json', 'w'), indent=1, default=float)
for k, x in comb.items(): print(k, x)

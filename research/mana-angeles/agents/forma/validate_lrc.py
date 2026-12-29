"""Validate LRC line onsets and LRC-derived sung/instrumental segmentation against the demucs vocal stem
(5 tracks with audio). Reads stems from the private cache (read-only); writes numbers only."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, soundfile as sf
from scipy.ndimage import uniform_filter1d, median_filter

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[3]
STEMS = ROOT / '.research-cache/mana-angeles/stems/htdemucs'
tag = sys.argv[1] if len(sys.argv) > 1 else 'base'
lines = pd.read_csv(HERE / f'out/lines_{tag}.csv'); blocks = pd.read_csv(HERE / f'out/form_blocks_{tag}.csv')
songs = pd.read_csv(HERE / f'out/songs_{tag}.csv')
MAP = {1: 'Como Un Perro Enloquecido', 2: 'Selva Negra', 3: 'Hundido en Un Rincón', 4: 'El Reloj Cucú', 9: 'Déjame Entrar'}
HOP = 0.05
rng = np.random.default_rng(7)
out = {}; allerr = []; allnull = []
for n, name in MAP.items():
    v, sr = sf.read(STEMS / name / 'vocals.wav', always_2d=True); v = v.mean(1)
    h = int(sr * HOP); nf = len(v) // h
    e = np.sqrt((v[:nf * h].reshape(nf, h) ** 2).mean(1) + 1e-12); db = 20 * np.log10(e)
    dbs = uniform_filter1d(db, 5)  # 250 ms smoothing
    tt = np.arange(nf) * HOP
    res = {}
    for thr in (20, 25, 30):
        act = dbs > np.percentile(dbs, 95) - thr
        act = median_filter(act.astype(int), 11).astype(bool)  # 0.55 s
        # LRC sung mask
        L = lines[(lines.album == 'ang') & (lines.n == n)]
        G = blocks[(blocks.album == 'ang') & (blocks.n == n) & blocks.kind.str.startswith('gap')]
        lrc_gap = np.zeros(nf, bool)
        for _, g in G.iterrows(): lrc_gap[(tt >= g.t0) & (tt < g.t1)] = True
        # stem gaps with the same rule: inactive runs >= 4 s
        stem_gap = np.zeros(nf, bool); run = 0
        for i in range(nf + 1):
            if i < nf and not act[i]: run += 1
            else:
                if run * HOP >= 4: stem_gap[i - run:i] = True
                run = 0
        dur = nf * HOP
        res[thr] = dict(instr_share_stem=float(stem_gap.mean()), instr_share_lrc=float(lrc_gap.mean()),
                        agree=float((stem_gap == lrc_gap).mean()),
                        lrc_gap_but_voice=float((lrc_gap & act).sum() / max(1, lrc_gap.sum())),
                        lrc_sung_but_stem_gap=float((~lrc_gap & stem_gap).sum() / max(1, (~lrc_gap).sum())))
    # onset error: within +/-2 s of each LRC line start, time of max rise of smoothed vocal dB
    d = np.gradient(uniform_filter1d(db, 3))
    def best_rise(t0, w=2.0):
        i0, i1 = max(0, int((t0 - w) / HOP)), min(nf - 1, int((t0 + w) / HOP))
        return tt[i0 + int(np.argmax(d[i0:i1 + 1]))] - t0
    err = np.array([best_rise(t) for t in L.t])
    # null: random times inside the song's sung region shifted by U(4,8)s  (how good a random clock looks)
    nul = np.array([best_rise(t + rng.choice([-1, 1]) * rng.uniform(4, 8)) for t in L.t for _ in range(5)])
    # line onsets preceded by >=1.5 s of vocal silence: cleaner test
    pre = []
    for t in L.t:
        i = int(t / HOP); j0 = max(0, i - 40)
        pre.append(not act[j0:max(j0 + 1, i - 10)].any())
    pre = np.array(pre)
    # global offset by maximising agreement
    out[name] = dict(n_lines=len(err), median_abs_err=float(np.median(np.abs(err))), median_signed=float(np.median(err)),
                     share_within_0_5s=float(np.mean(np.abs(err) <= 0.5)), share_within_1s=float(np.mean(np.abs(err) <= 1)),
                     null_median_abs=float(np.median(np.abs(nul))), null_within_0_5s=float(np.mean(np.abs(nul) <= .5)),
                     n_isolated_onsets=int(pre.sum()),
                     isolated_median_abs_err=float(np.median(np.abs(err[pre]))) if pre.any() else None,
                     isolated_median_signed=float(np.median(err[pre])) if pre.any() else None,
                     segmentation=res)
    allerr += list(err); allnull += list(nul)
allerr = np.array(allerr); allnull = np.array(allnull)
out['_pooled'] = dict(n=len(allerr), median_abs_err=float(np.median(np.abs(allerr))), p90_abs=float(np.percentile(np.abs(allerr), 90)),
                      median_signed=float(np.median(allerr)), within_0_5=float(np.mean(np.abs(allerr) <= .5)),
                      null_median_abs=float(np.median(np.abs(allnull))), null_within_0_5=float(np.mean(np.abs(allnull) <= .5)))
(HERE / f'out/lrc_validation_{tag}.json').write_text(json.dumps(out, indent=1, ensure_ascii=False))
print(json.dumps(out, indent=1, ensure_ascii=False))

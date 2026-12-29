"""Follow-up on Q1 (decided after seeing base results -> reported as post hoc): share of the extra length that is
instrumental, year trend, intros > 30 s."""
import json, numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import spearmanr
H = Path(__file__).resolve().parent; rng = np.random.default_rng(3)
out = {}
for tag in ['base', 'gap3', 'gap6', 'k15']:
    D = pd.read_csv(H / f'out/songs_{tag}.csv'); yr = D.album.map({'fal': 1990, 'nin': 1992, 'ang': 1995}).to_numpy()
    A = D[D.album == 'ang']; R = D[D.album != 'ang']
    def ratio(a, r): return (a.instr.mean() - r.instr.mean()) / (a.dur.mean() - r.dur.mean())
    bs = [ratio(A.sample(len(A), replace=True, random_state=rng.integers(1e9)), R.sample(len(R), replace=True, random_state=rng.integers(1e9))) for _ in range(4000)]
    res = dict(instr_fraction_of_extra_length=ratio(A, R), ci=list(np.percentile(bs, [2.5, 97.5])))
    for c in ['instr', 'sung', 'intro', 'inner_gap_total', 'outro', 'dur']:
        rho = spearmanr(yr, D[c]).correlation
        null = np.array([spearmanr(rng.permutation(yr), D[c]).correlation for _ in range(5000)])
        res[f'trend_{c}'] = dict(rho=rho, p_two=float((1 + (np.abs(null) >= abs(rho)).sum()) / 5001))
    res['corr_dur_instr'] = float(np.corrcoef(D.dur, D.instr)[0, 1]); res['corr_dur_sung'] = float(np.corrcoef(D.dur, D.sung)[0, 1])
    res['intro_gt30'] = {a: int((D[D.album == a].intro > 30).sum()) for a in ['ang', 'nin', 'fal']}
    res['sd_sung'] = {a: float(D[D.album == a].sung.std()) for a in ['ang', 'nin', 'fal']}
    out[tag] = res
(H / 'out/q1_extra.json').write_text(json.dumps(out, indent=1, default=float))
print(json.dumps(out['base'], indent=1, default=lambda x: round(float(x), 3)))
print({t: (round(v['instr_fraction_of_extra_length'], 2), [round(x, 2) for x in v['ci']], round(v['trend_instr']['p_two'], 4), round(v['trend_sung']['p_two'], 3)) for t, v in out.items()})

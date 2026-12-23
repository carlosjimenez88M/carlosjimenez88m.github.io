"""Skeptic: independent check of Perro's tempo drift using the ORIGINAL librosa beat times
(outputs/audio/*.npz), not the DSP agent's ACF/essentia pipeline. Local BPM = 60 / OLS beat period (median IBI is frame-quantised) in
30 s windows (hop 10 s); slope by OLS and Theil-Sen; split-half (first vs last third). -> out/tempo_check.json"""
import json, numpy as np
from pathlib import Path
from scipy.stats import theilslopes
H = Path(__file__).resolve().parent; AUD = H.parents[1] / 'outputs/audio'
summ = json.loads((AUD / 'summary.json').read_text()); res = {}
for name in summ:
    bt = np.load(AUD / f'{name}.npz')['beat_times'].astype(float)[1:]
    ibi = np.diff(bt); mid = bt[1:]
    t0s = np.arange(bt[0], bt[-1] - 30, 10); loc = []
    for a in t0s:
        m = (mid >= a) & (mid < a + 30)
        if m.sum() > 20:
            bb = bt[1:][m]; loc.append((a + 15, 60 / np.polyfit(np.arange(len(bb)), bb, 1)[0]))  # OLS period: sub-frame precision
    loc = np.array(loc); x, y = loc[:, 0] / 60, loc[:, 1]
    # fold octave to the summary tempo to avoid half/double flips
    ref = np.median(y); y = np.where(y > 1.5 * ref, y / 2, np.where(y < 0.67 * ref, y * 2, y))
    ts = theilslopes(y, x)
    k = len(y) // 3
    res[name] = {'median_bpm': round(float(np.median(y)), 2), 'sd_bpm': round(float(np.std(y)), 3),
                 'range_bpm': [round(float(y.min()), 2), round(float(y.max()), 2)],
                 'ols_slope_bpm_per_min': round(float(np.polyfit(x, y, 1)[0]), 3),
                 'theilsen_slope': round(float(ts[0]), 3), 'theilsen_ci95': [round(float(ts[2]), 3), round(float(ts[3]), 3)],
                 'first_third_vs_last_third_bpm': [round(float(np.median(y[:k])), 2), round(float(np.median(y[-k:])), 2)],
                 'curve_min_bpm': [[round(float(a), 2), round(float(b), 2)] for a, b in zip(x, y)]}
    print(name, {k: v for k, v in res[name].items() if k != 'curve_min_bpm'})
json.dump(res, open(H / 'out/tempo_check.json', 'w'), indent=1)

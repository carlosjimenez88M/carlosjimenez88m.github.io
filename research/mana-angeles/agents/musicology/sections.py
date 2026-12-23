"""Musicology agent: section maps, chord loops, energy curves for the 5 local tracks.

Reads derived features only (outputs/audio/*.npz) plus stanza start times.
Writes out/sections.json (numbers only, no lyrics).
"""
import json, re, unicodedata
from pathlib import Path
from collections import Counter
import numpy as np

HERE = Path(__file__).parent; MA = HERE.parents[1]; ROOT = MA.parents[1]
AUD = MA / 'outputs/audio'; CACHE = ROOT / '.research-cache/mana-angeles'
OUT = HERE / 'out'; OUT.mkdir(exist_ok=True)
NOTES = ['C', 'C#', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'Ab', 'A', 'Bb', 'B']
norm = lambda s: re.sub(r'[^a-z ]', '', ''.join(c for c in unicodedata.normalize('NFKD', s.lower()) if not unicodedata.combining(c)))

# triad templates (maj, min) + power chord (root+5th)
T, L = [], []
for r in range(12):
    for q, iv in (('', (0, 4, 7)), ('m', (0, 3, 7)), ('5', (0, 7))):
        v = np.zeros(12); v[[(r + i) % 12 for i in iv]] = 1
        if q == '5': v *= 0.9  # slight penalty so triads win when the 3rd is present
        T.append(v / np.linalg.norm(v)); L.append(NOTES[r] + q)
T = np.array(T)

def chords(C):
    Cn = C / (np.linalg.norm(C, axis=0, keepdims=True) + 1e-9)
    return [L[k] for k in np.argmax(T @ Cn, axis=0)]

rows = json.loads((CACHE / 'stanzas.json').read_text())
summ = json.loads((AUD / 'summary.json').read_text())
res = {}
for name in summ:
    z = np.load(AUD / f'{name}.npz')
    bt = z['beat_times'].astype(float); C = z['chroma'].astype(float)
    rms = z['rms_db']; cen = z['centroid_hz']; hp = z['h_over_p']; nov = z['novelty']; hc = z['hcdf']
    n = min(len(bt), C.shape[1], len(rms))
    bt, C, rms, cen, hp, hc = bt[:n], C[:, :n], rms[:n], cen[:n], hp[:n], hc[:n]
    # bar-level chords: 2-beat windows (beat tracker may be at half or full tempo)
    win = 2
    nb = n // win
    Cb = C[:, :nb * win].reshape(12, nb, win).mean(2)
    ch = chords(Cb); tb = bt[:nb * win:win]
    # segment by novelty peaks
    bnds = [0.0] + summ[name]['novelty_peaks_s'] + [summ[name]['duration_s']]
    st = sorted([r for r in rows if r['album'].startswith('Cuando') and norm(r['title']) == norm(name)], key=lambda r: r['stanza'])
    segs = []
    for a, b in zip(bnds[:-1], bnds[1:]):
        if b - a < 2: continue
        m = (bt >= a) & (bt < b); mb = (tb >= a) & (tb < b)
        seq = [c for c, k in zip(ch, mb) if k]
        # compress runs
        run = [c for i, c in enumerate(seq) if i == 0 or c != seq[i - 1]]
        stz = [(r['stanza'], r['repeat_of'], r['n_lines']) for r in st if a <= r['start'] < b]
        segs.append({'t0': round(a, 1), 't1': round(b, 1), 'rms_db': round(float(np.mean(rms[m])), 1),
                     'cent_hz': int(np.median(cen[m])), 'h_p': round(float(np.median(hp[m])), 2),
                     'hcdf': round(float(np.mean(hc[m])), 3),
                     'top_chords': Counter(seq).most_common(4), 'chord_run': run[:14], 'stanzas_starting': stz})
    # global pitch-class profile & chord histogram
    pcp = C.mean(1); pcp = pcp / pcp.sum()
    res[name] = {'pcp': {NOTES[i]: round(float(pcp[i]), 3) for i in np.argsort(-pcp)},
                 'chord_hist': Counter(ch).most_common(10), 'segments': segs}
    print('\n=====', name, summ[name]['tempo_bpm'], summ[name]['key'])
    print('PCP', list(res[name]['pcp'].items())[:8]); print('chords', res[name]['chord_hist'])
    for s in segs:
        print(f"{s['t0']:6.1f}-{s['t1']:6.1f} rms{s['rms_db']:6.1f} cen{s['cent_hz']:5d} hp{s['h_p']:5.2f} hc{s['hcdf']:.2f} "
              f"{[c for c,_ in s['top_chords']]} {' '.join(s['chord_run'][:10])} | {s['stanzas_starting']}")
json.dump(res, open(OUT / 'sections.json', 'w'), indent=1)

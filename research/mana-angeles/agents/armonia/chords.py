"""armonia: beat-level chords by two methods (numbers/labels only, no audio leaves the cache).
A: essentia HPCP(36) + ChordsDetectionBeats on the WAV (cache), ticks = librosa beats from outputs/audio.
B: chroma_cqt (outputs/audio/*.npz, beat-synced) + templates maj/min/7 + N, HMM Viterbi smoothing.
Writes out/chords_<slug>.json
"""
import json, re, unicodedata
from pathlib import Path
import numpy as np
import essentia.standard as es

HERE = Path(__file__).parent; MA = HERE.parents[1]; ROOT = MA.parents[1]
AUD = MA / 'outputs/audio'; CACHE = ROOT / '.research-cache/mana-angeles'
OUT = HERE / 'out'; OUT.mkdir(exist_ok=True)
NOTES = ['C', 'C#', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'Ab', 'A', 'Bb', 'B']
ENH = {'Db': 'C#', 'D#': 'Eb', 'Gb': 'F#', 'G#': 'Ab', 'A#': 'Bb'}
slug = lambda s: re.sub(r'[^a-z]+', '_', ''.join(c for c in unicodedata.normalize('NFKD', s.lower()) if not unicodedata.combining(c))).strip('_')

# ---- templates for B
T, L = [], []
for r in range(12):
    for q, iv, w in (('', (0, 4, 7), (1, .8, .9)), ('m', (0, 3, 7), (1, .8, .9)), ('7', (0, 4, 7, 10), (1, .8, .9, .6))):
        v = np.zeros(12)
        for i, ww in zip(iv, w): v[(r + i) % 12] = ww
        T.append(v / np.linalg.norm(v)); L.append(NOTES[r] + q)
T = np.array(T); NS = len(L) + 1  # + N

def viterbi_B(C, p_stay=0.7, beta=20.0):
    e = C.sum(0)
    Cn = C / (np.linalg.norm(C, axis=0, keepdims=True) + 1e-9)
    S = T @ Cn                                     # cosine 36 x n
    Nsc = np.where(e < np.percentile(e, 3), 1.0, 0.55)[None]  # N state wins only on near-silence
    S = np.vstack([S, Nsc])
    logE = beta * S; logE -= np.logaddexp.reduce(logE, axis=0, keepdims=True)
    A = np.full((NS, NS), (1 - p_stay) / (NS - 1)); np.fill_diagonal(A, p_stay); logA = np.log(A)
    n = C.shape[1]; D = np.zeros((NS, n)); P = np.zeros((NS, n), int)
    D[:, 0] = logE[:, 0]
    for t in range(1, n):
        M = D[:, t - 1][:, None] + logA
        P[:, t] = M.argmax(0); D[:, t] = M.max(0) + logE[:, t]
    path = [int(D[:, -1].argmax())]
    for t in range(n - 1, 0, -1): path.append(P[path[-1], t])
    path = path[::-1]
    return [L[k] if k < len(L) else 'N' for k in path]

def essentia_chords(wav, ticks):
    y = es.MonoLoader(filename=str(wav), sampleRate=44100)()
    w = es.Windowing(type='blackmanharris62'); sp = es.Spectrum(); pk = es.SpectralPeaks(orderBy='magnitude', magnitudeThreshold=1e-5, minFrequency=40, maxFrequency=5000, maxPeaks=60)
    hp = es.HPCP(size=36, referenceFrequency=440, bandPreset=False, minFrequency=40, maxFrequency=5000, weightType='cosine', nonLinear=False, windowSize=1.)
    H = []
    for fr in es.FrameGenerator(y, frameSize=4096, hopSize=2048, startFromZero=True):
        f, m = pk(sp(w(fr))); H.append(hp(f, m))
    H = np.array(H, dtype=np.float32)
    ch, stg = es.ChordsDetectionBeats(hopSize=2048, sampleRate=44100)(H, ticks.astype(np.float32))
    return list(ch), list(map(float, stg))

def norm_label(c):
    if c == 'N': return c
    m = re.match(r'^([A-G][#b]?)(.*)$', c); r, q = m.group(1), m.group(2)
    r = ENH.get(r, r); return r + q

summ = json.loads((AUD / 'summary.json').read_text())
for name in summ:
    z = np.load(AUD / f'{name}.npz')
    bt = z['beat_times'].astype(float); C = z['chroma'].astype(float)
    n = min(len(bt) - 1, C.shape[1])  # column k spans bt[k]..bt[k+1]
    C = C[:, :n]; t0 = bt[:n]; t1 = bt[1:n + 1]
    B = viterbi_B(C)
    ticks = bt[:n + 1]
    A, sA = essentia_chords(CACHE / 'audio' / f'{name}.wav', ticks)
    A = [norm_label(a) for a in A]
    A = (A + ['N'] * n)[:n]; sA = (sA + [0.] * n)[:n]
    json.dump({'name': name, 't0': list(np.round(t0, 3)), 't1': list(np.round(t1, 3)), 'B': B, 'A': A, 'A_strength': list(np.round(sA, 3))},
              open(OUT / f'chords_{slug(name)}.json', 'w'))
    print(name, n, B[:12], A[:12])

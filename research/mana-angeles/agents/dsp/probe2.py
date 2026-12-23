"""Second-pass checks: meter/drum profile, independent local tempo, scale-degree evidence for key,
bar-level structure with pooled tests under two nulls. Derived numbers only -> out/probe2.json."""
import json, re, unicodedata
from pathlib import Path
import numpy as np, librosa, scipy.signal as sg, scipy.stats as st
import scipy.sparse.csgraph as csg
from scipy.ndimage import median_filter
from sklearn.cluster import KMeans
import ruptures as rpt
import essentia.standard as es

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[3]
CACHE = ROOT / '.research-cache/mana-angeles'; AUDIO = CACHE / 'audio'; OUT = HERE / 'out'
SR, HOP, FHOP = 22050, 512, 128; FPS = SR / FHOP
NOTES = ['C', 'C#', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'Ab', 'A', 'Bb', 'B']
rng = np.random.default_rng(5)
norm = lambda s: re.sub(r'[^a-z ]', '', ''.join(c for c in unicodedata.normalize('NFKD', s.lower())
                                                   if not unicodedata.combining(c)))
stanzas = json.loads((CACHE / 'stanzas.json').read_text())


def foote(S, L):
    g = np.outer(sg.windows.gaussian(2 * L, L / 2), sg.windows.gaussian(2 * L, L / 2))
    K = g * np.kron([[1, -1], [-1, 1]], np.ones((L, L)))
    Sp = np.pad(S, L, mode='constant')
    nov = np.array([np.sum(Sp[i:i + 2 * L, i:i + 2 * L] * K) for i in range(len(S))])
    nov[:L] = 0; nov[-L:] = 0
    return (nov - nov.min()) / (np.ptp(nov) + 1e-9)


def laplacian(CQs, Ms, k, width=3, filt=7):
    R = librosa.segment.recurrence_matrix(CQs, width=width, mode='affinity', sym=True)
    Rf = librosa.segment.path_enhance(R, 7)
    pd = np.sum(np.diff(Ms, axis=1) ** 2, axis=0); ps = np.exp(-pd / np.median(pd))
    Rp = np.diag(ps, 1) + np.diag(ps, -1)
    dp, dr = Rp.sum(1), Rf.sum(1); mu = dp.dot(dp + dr) / np.sum((dp + dr) ** 2)
    Lap = csg.laplacian(mu * Rf + (1 - mu) * Rp, normed=True)
    _, ev = np.linalg.eigh(Lap); ev = median_filter(ev, size=(filt, 1))
    Cn = np.cumsum(ev ** 2, axis=1) ** 0.5; X = ev[:, :k] / (Cn[:, k - 1:k] + 1e-9)
    lab = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(X)
    return np.flatnonzero(np.diff(lab)) + 1, lab


songs = {}
for wav in sorted(AUDIO.glob('*.wav')):
    name = wav.stem; print('==', name, flush=True)
    y, _ = librosa.load(wav, sr=SR, mono=True); dur = len(y) / SR
    yh, yp = librosa.effects.hpss(y)
    y44 = es.MonoLoader(filename=str(wav), sampleRate=44100)()
    bpm, ticks, conf, _, _ = es.RhythmExtractor2013(method='multifeature')(y44)
    ticks = np.asarray(ticks); P = 60 / bpm
    out = {'essentia_bpm': round(float(bpm), 2)}

    # --- independent local tempo: ACF of onset envelope at the 4-beat lag, 20-s windows ---
    oenv = librosa.onset.onset_strength(y=y, sr=SR, hop_length=FHOP)
    loc = []
    for t0 in np.arange(5, dur - 25, 10):
        x = oenv[int(t0 * FPS):int((t0 + 20) * FPS)]; x = x - x.mean()
        a = np.correlate(x, x, 'full')[len(x) - 1:]
        lag0 = 4 * P * FPS; lo, hi = int(lag0 * 0.95), int(lag0 * 1.05)
        k = lo + np.argmax(a[lo:hi])
        d = 0.5 * (a[k - 1] - a[k + 1]) / (a[k - 1] - 2 * a[k] + a[k + 1] + 1e-12)
        loc.append((t0 + 10, 240 / ((k + d) / FPS)))
    lt, lb = np.array(loc).T
    out['acf_local_bpm'] = {'p5_p50_p95': [round(float(x), 2) for x in np.percentile(lb, [5, 50, 95])],
                            'slope_bpm_per_min': round(float(st.linregress(lt / 60, lb).slope), 3),
                            'sd': round(float(lb.std()), 3)}
    # beat-time residual vs constant grid using essentia ticks, robust to a few tracker slips
    idx = np.arange(len(ticks)); res = ticks - np.polyval(np.polyfit(idx, ticks, 1), idx)
    out['tick_residual_ms_p50_p95_abs'] = [round(float(x), 1) for x in np.percentile(np.abs(res) * 1000, [50, 95])]

    # --- drum profile across 4 positions of the essentia grid (kick <150 Hz, snare 150-2.5k, hat >5k; percussive part)
    S = librosa.feature.melspectrogram(y=yp, sr=SR, hop_length=FHOP, n_mels=64, fmax=11000)
    mf = librosa.mel_frequencies(66, fmax=11000)[1:-1]
    band = lambda lo, hi: librosa.onset.onset_strength(S=librosa.power_to_db(S[np.searchsorted(mf, lo):np.searchsorted(mf, hi)]))
    kick, snare, hat = band(20, 150), band(150, 2500), band(5000, 11000)
    fr = np.clip((ticks * FPS).astype(int), 0, len(kick) - 1)
    def prof(v, sub=0.0):
        f = np.clip(((ticks[:-1] + sub * np.diff(ticks)) * FPS).astype(int), 0, len(v) - 1)
        vals = v[f]; n = len(vals) // 4 * 4; m = vals[:n].reshape(-1, 4).mean(0)
        return m / m.mean()
    kp = prof(kick); ph = int(np.argmax(kp))
    roll = lambda m: np.roll(m, -ph).round(2).tolist()
    out['drum_profile_4pos(kick-phase aligned)'] = {'kick': roll(kp), 'snare': roll(prof(snare)), 'hat': roll(prof(hat)),
                                                    'hat_offbeat/onbeat': round(float(hat[np.clip(((ticks[:-1] + 0.5 * np.diff(ticks)) * FPS).astype(int), 0, len(hat)-1)].mean() / hat[fr].mean()), 2),
                                                    'full_onset_offbeat/onbeat': round(float(oenv[np.clip(((ticks[:-1] + 0.5 * np.diff(ticks)) * FPS).astype(int), 0, len(oenv)-1)].mean() / oenv[fr].mean()), 2),
                                                    'full_onset_third/onbeat': round(float(oenv[np.clip(((ticks[:-1] + np.diff(ticks) / 3) * FPS).astype(int), 0, len(oenv)-1)].mean() / oenv[fr].mean()), 2)}

    # --- key: scale-degree evidence + bass pitch class ---
    C = librosa.feature.chroma_cqt(y=yh, sr=SR, hop_length=HOP); cm = C.mean(1) / C.mean(1).sum()
    Cb = librosa.feature.chroma_cqt(y=yh, sr=SR, hop_length=HOP, fmin=librosa.note_to_hz('E1'), n_octaves=2)
    # bass: lowest-energy-dominant pitch class per frame within E1..E3
    bass_pc = np.bincount(Cb.argmax(0), minlength=12) / Cb.shape[1]
    out['chroma_share'] = {NOTES[i]: round(float(cm[i]), 3) for i in range(12)}
    out['bass_pc_top4'] = [(NOTES[i], round(float(bass_pc[i]), 3)) for i in np.argsort(-bass_pc)[:4]]
    # final 10 s (before fade) bass
    tC = librosa.frames_to_time(np.arange(Cb.shape[1]), sr=SR, hop_length=HOP)

    # --- bar-level structure (4 essentia beats = 1 'bar', phase arbitrary) ---
    bf = librosa.time_to_frames(ticks, sr=SR, hop_length=HOP)
    mfcc = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=20, hop_length=HOP)
    CQ = librosa.amplitude_to_db(np.abs(librosa.cqt(y=y, sr=SR, hop_length=HOP, bins_per_octave=36, n_bins=252)), ref=np.max)
    Cs = librosa.util.sync(C, bf, aggregate=np.median); Ms = librosa.util.sync(mfcc, bf); CQs = librosa.util.sync(CQ, bf)
    bt = np.r_[0.0, ticks][:Cs.shape[1]]
    feat = np.vstack([librosa.util.normalize(Ms[1:13], axis=0), librosa.util.normalize(Cs, axis=0)])
    Fz = (feat - feat.mean(1, keepdims=True)) / (feat.std(1, keepdims=True) + 1e-9)
    Fz /= np.linalg.norm(Fz, axis=0, keepdims=True) + 1e-9
    SSM = Fz.T @ Fz
    stz = sorted([r['start'] for r in stanzas if r['album'].startswith('Cuando') and norm(r['title']) == norm(name)])
    seg = {}
    for Ls in [6, 12, 24]:                         # kernel half-width in seconds, tempo-independent
        L = max(4, int(round(Ls / P))); nov = foote(SSM, L)
        for prom in [0.1, 0.25]:
            p, _ = sg.find_peaks(nov, distance=L, prominence=prom); seg[f'foote_{Ls}s_prom{prom}'] = bt[p]
    for k in [4, 5, 6]:
        b, lab = laplacian(CQs, Ms, k, filt=17)    # stronger smoothing (~4 bars) against label flicker
        keep = [x for i, x in enumerate(b) if i == 0 or x - b[i - 1] >= 8]
        seg[f'laplacian_k{k}'] = bt[keep]
    algo = rpt.KernelCPD(kernel='rbf', min_size=8).fit(Fz.T)
    seg['ruptures_oracle_n'] = bt[algo.predict(n_bkps=len(stz))[:-1]]
    seg['ruptures_n12'] = bt[algo.predict(n_bkps=12)[:-1]]
    seg = {k: v[(v > 2) & (v < dur - 2)] for k, v in seg.items()}
    songs[name] = dict(out=out, seg=seg, stz=np.array(stz), dur=dur, phrase=32 * P)

# ---------- pooled evaluation ----------
def recall(b, s, dur, tol):
    if len(b) == 0: return np.zeros(len(s), bool)
    d = np.abs(((b[None, :] - s[:, None] + dur / 2) % dur) - dur / 2).min(1); return d <= tol

methods = list(next(iter(songs.values()))['seg'])
pooled = {}
for m in methods:
    for tol in [1.5, 3.0]:
        obs = sum(recall(v['seg'][m], v['stz'], v['dur'], tol).sum() for v in songs.values())
        ntot = sum(len(v['stz']) for v in songs.values())
        nu, ng = [], []
        for _ in range(2000):
            nu.append(sum(recall((v['seg'][m] + rng.uniform(0, v['dur'])) % v['dur'], v['stz'], v['dur'], tol).sum() for v in songs.values()))
            # phrase-grid null: shift by a non-zero multiple of 8 bars (32 beats) -> keeps phrase alignment
            tot = 0
            for v in songs.values():
                kmax = int(v['dur'] / 2 / v['phrase']); kk = rng.choice([i for i in range(-kmax, kmax + 1) if i != 0])
                tot += recall((v['seg'][m] + kk * v['phrase']) % v['dur'], v['stz'], v['dur'], tol).sum()
            ng.append(tot)
        nu, ng = np.array(nu), np.array(ng)
        pooled[f'{m}|tol{tol}'] = {'n_bounds': int(sum(len(v['seg'][m]) for v in songs.values())),
                                   'recall': round(obs / ntot, 3), 'null_shift_mean': round(nu.mean() / ntot, 3),
                                   'p_shift': round(float((np.sum(nu >= obs) + 1) / 2001), 4),
                                   'null_phrase_mean': round(ng.mean() / ntot, 3),
                                   'p_phrase': round(float((np.sum(ng >= obs) + 1) / 2001), 4)}
res = {'per_song': {k: v['out'] for k, v in songs.items()}, 'pooled_structure': pooled,
       'boundaries': {k: {m: np.round(b, 1).tolist() for m, b in v['seg'].items()} for k, v in songs.items()}}
json.dump(res, open(OUT / 'probe2.json', 'w'), ensure_ascii=False, indent=1)
print(json.dumps(pooled, indent=0))
for k, v in res['per_song'].items(): print(k, json.dumps(v, ensure_ascii=False))

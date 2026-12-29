"""groove calibration: does the pipeline itself invent wander / autocorrelated jitter?
Synthetic drum track (kick 1&3, snare 2&4, hats 8ths) at 115.15 BPM, 250 s, sample-exact (MACHINE) or with
AR(1) human-like jitter (sd 8 ms, phi 0.6, applied per beat) (HUMAN). Bleed: real 'Selva Negra' (108.9 BPM, unrelated phase)
mixed at a given gain relative to the drum RMS. Same HPSS + flux + beat_track + metrics as extract/analyze.
Nothing is written to disk except out/calibration.json (numbers)."""
import json, numpy as np, librosa, scipy.signal as ss
from pathlib import Path
H = Path(__file__).resolve().parent; ROOT = H.parents[1]; AUD = ROOT.parents[1] / '.research-cache/mana-angeles/audio'
SR, HOP = 44100, 128; rng = np.random.default_rng(3)
bpm = 115.15; T = 250; per = 60 / bpm; nbeats = int(T / per) - 2
def burst(kind):
    n = int(0.25 * SR); t = np.arange(n) / SR
    if kind == 'kick': return np.sin(2 * np.pi * (45 + 40 * np.exp(-t / 0.03)) * t) * np.exp(-t / 0.12)
    if kind == 'snare':
        b, a = ss.butter(2, [200, 5000], 'band', fs=SR); return (ss.lfilter(b, a, rng.standard_normal(n)) * 2 + 0.5 * np.sin(2 * np.pi * 185 * t)) * np.exp(-t / 0.09)
    b, a = ss.butter(2, 6000, 'high', fs=SR); return ss.lfilter(b, a, rng.standard_normal(n)) * np.exp(-t / 0.02) * 0.4
def synth(jit_ms):
    y = np.zeros(int(T * SR) + SR)
    e = np.zeros(nbeats * 2)
    if jit_ms:
        for i in range(1, len(e)): e[i] = 0.6 * e[i - 1] + rng.standard_normal() * jit_ms * np.sqrt(1 - .36)
    for k in range(nbeats * 2):  # 8th notes
        t = 1.0 + k * per / 2 + e[k] / 1000; s = int(t * SR)
        parts = ['hat'] + (['kick'] if k % 8 in (0, 4) else []) + (['snare'] if k % 8 in (2, 6) else [])
        for p in parts:
            x = burst(p); y[s:s + len(x)] += x
    return y
bleed, _ = librosa.load(AUD / 'Selva Negra.wav', sr=SR, mono=True)
def metrics(y):
    D = librosa.stft(y, n_fft=2048, hop_length=512); _, P = librosa.decompose.hpss(D, margin=2.0)
    yp = librosa.istft(P, hop_length=512, length=len(y))
    S = librosa.feature.melspectrogram(y=yp, sr=SR, n_fft=2048, hop_length=HOP, n_mels=128, fmin=20, fmax=16000)
    fr = librosa.mel_frequencies(n_mels=128, fmin=20, fmax=16000); m = (fr >= 30) & (fr < 12000)
    L = librosa.power_to_db(S[m], ref=np.max); env = np.maximum(0, np.diff(L, axis=1, prepend=L[:, :1])).mean(0)
    _, bt = librosa.beat.beat_track(onset_envelope=env, sr=SR, hop_length=HOP, start_bpm=bpm, tightness=400, units='time', trim=False)
    import importlib.util
    ns = {'__file__': str(H / 'analyze.py')}; exec(open(H / 'analyze.py').read().split("OUT = {}")[0].split("def analyse")[0], ns)
    g, _ = ns['smooth_grid'](bt); idx = np.arange(len(bt)); p = np.polyfit(idx, bt, 1)
    n5 = len(bt) // 20; w = (g - np.polyval(p, idx))[n5:-n5] * 1000
    tf, _ = ns['pick'](env, HOP, SR, 0.2); straight = np.polyval(p, idx); ser = []
    for x in straight:
        j = np.argmin(np.abs(tf - x)); ser.append((tf[j] - x) * 1000 if abs(tf[j] - x) < 0.03 else np.nan)
    ser = np.array(ser)[n5:-n5]; sv = ser[~np.isnan(ser)]; a, b = ser[:-1], ser[1:]; mk = ~np.isnan(a) & ~np.isnan(b)
    return {'wander_body_sd_ms': float(np.std(w)), 'wander_body_maxabs_ms': float(np.max(np.abs(w))), 'beat_dev_sd_ms': float(np.std(sv)),
            'lag1': float(np.corrcoef(a[mk], b[mk])[0, 1]), 'dfa_alpha': ns['dfa_alpha'](sv), 'n': int(len(sv)), 'bpm_fit': float(60 / p[0])}
res = {}
for jit in (0, 8):
    dr = synth(jit); rd = np.sqrt(np.mean(dr[SR:-SR] ** 2))
    for gain_db in (-100, -6, 0, 6):
        bl = bleed[:len(dr)]; bl = np.pad(bl, (0, len(dr) - len(bl))); bl = bl / np.sqrt(np.mean(bl ** 2)) * rd * 10 ** (gain_db / 20)
        k = f'{"human" if jit else "machine"}_bleed{gain_db}dB'; res[k] = metrics(dr + bl); print(k, res[k], flush=True)
json.dump(res, open(H / 'out/calibration.json', 'w'), indent=1)

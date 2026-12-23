"""Audio as time series for the tracks available locally.

Input : private WAVs in .research-cache/mana-angeles/audio (never published).
Output: derived, non-invertible features in outputs/audio/ (frame-level curves at
        coarse resolution, beat times, segment boundaries, summary statistics).

Master caveat: integrated loudness of the files is -7.7 to -9.8 LUFS, typical of
a modern remaster, so loudness/dynamics describe that master, not the 1995 record.
"""
import json
from pathlib import Path
import numpy as np, librosa, scipy.signal as sg
from scipy.ndimage import median_filter

ROOT = Path(__file__).resolve().parents[2]
AUDIO = ROOT / '.research-cache/mana-angeles/audio'
OUT = Path(__file__).parent / 'outputs/audio'; OUT.mkdir(parents=True, exist_ok=True)
SR, HOP = 22050, 512
FPS = SR / HOP
# Krumhansl–Kessler key profiles
MAJ = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MIN = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
NOTES = ['C', 'C#', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'Ab', 'A', 'Bb', 'B']

def key_of(chroma_mean):
    best = []
    for k in range(12):
        best.append((np.corrcoef(chroma_mean, np.roll(MAJ, k))[0, 1], f'{NOTES[k]} mayor'))
        best.append((np.corrcoef(chroma_mean, np.roll(MIN, k))[0, 1], f'{NOTES[k]} menor'))
    best.sort(reverse=True)
    return best[0][1], float(best[0][0]), float(best[0][0] - best[1][0])

def foote(S, L):
    """Foote novelty with a Gaussian-tapered checkerboard kernel of half-width L frames."""
    g = np.outer(sg.windows.gaussian(2 * L, L / 2), sg.windows.gaussian(2 * L, L / 2))
    K = g * np.kron([[1, -1], [-1, 1]], np.ones((L, L)))
    n = len(S); Sp = np.pad(S, L, mode='constant')
    return np.array([np.sum(Sp[i:i + 2 * L, i:i + 2 * L] * K) for i in range(n)])

def beat_sync(F, beats):
    return librosa.util.sync(F, beats, aggregate=np.median)

summary = {}
for wav in sorted(AUDIO.glob('*.wav')):
    name = wav.stem
    y, _ = librosa.load(wav, sr=SR, mono=True)
    yh, yp = librosa.effects.hpss(y)
    dur = len(y) / SR
    # rhythm
    onset = librosa.onset.onset_strength(y=y, sr=SR, hop_length=HOP)
    tempo, beats = librosa.beat.beat_track(onset_envelope=onset, sr=SR, hop_length=HOP, units='frames')
    bt = librosa.frames_to_time(beats, sr=SR, hop_length=HOP)
    ibi = np.diff(bt)
    local_bpm = 60 / ibi
    # energy and timbre
    rms = librosa.feature.rms(y=y, hop_length=HOP)[0]
    cent = librosa.feature.spectral_centroid(y=y, sr=SR, hop_length=HOP)[0]
    flux = onset
    mfcc = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=20, hop_length=HOP)
    # harmony on the harmonic component
    chroma = librosa.feature.chroma_cqt(y=yh, sr=SR, hop_length=HOP)
    tonnetz = librosa.feature.tonnetz(chroma=chroma)
    key, kr, margin = key_of(chroma.mean(1))
    # harmonic change rate: distance between consecutive beat-synced tonal centroids
    tz_b = beat_sync(tonnetz, beats)
    hcdf = np.r_[0, np.linalg.norm(np.diff(tz_b, axis=1), axis=0)]
    # beat-synchronous self-similarity (timbre + harmony), recurrence-enhanced
    feat = np.vstack([librosa.util.normalize(beat_sync(mfcc[1:13], beats), axis=0),
                      librosa.util.normalize(beat_sync(chroma, beats), axis=0)])
    Fz = (feat - feat.mean(1, keepdims=True)) / (feat.std(1, keepdims=True) + 1e-9)
    Fz = Fz / (np.linalg.norm(Fz, axis=0, keepdims=True) + 1e-9)
    SSM = Fz.T @ Fz
    SSM_f = median_filter(SSM, size=(1, 1))
    nov = foote(SSM, L=16)  # 16 beats ≈ 4 bars each side
    nov = (nov - nov.min()) / (np.ptp(nov) + 1e-9)
    peaks, _ = sg.find_peaks(nov, distance=16, prominence=0.1)
    bt_full = np.r_[0.0, bt]  # sync() adds a segment before the first beat
    bt_full = bt_full[:SSM.shape[0]]
    # harmonic/percussive balance over time (per beat)
    eh = beat_sync(librosa.feature.rms(y=yh, hop_length=HOP), beats)[0]
    ep = beat_sync(librosa.feature.rms(y=yp, hop_length=HOP), beats)[0]
    rms_b = beat_sync(rms[None], beats)[0]; cent_b = beat_sync(cent[None], beats)[0]
    np.savez_compressed(OUT / f'{name}.npz', beat_times=bt_full, ssm=SSM.astype(np.float16), novelty=nov,
                        rms_db=librosa.amplitude_to_db(rms_b, ref=1.0), centroid_hz=cent_b, hcdf=hcdf,
                        h_over_p=eh / (ep + 1e-9), tonnetz=tz_b.astype(np.float16),
                        chroma=beat_sync(chroma, beats).astype(np.float16))
    summary[name] = {
        'duration_s': round(dur, 1), 'tempo_bpm': round(float(np.atleast_1d(tempo)[0]), 1),
        'beats': int(len(bt)), 'ibi_cv': round(float(np.std(ibi) / np.mean(ibi)), 4),
        'local_bpm_iqr': [round(float(x), 1) for x in np.percentile(local_bpm, [25, 75])],
        'key': key, 'key_r': round(kr, 3), 'key_margin': round(margin, 3),
        'centroid_hz_median': round(float(np.median(cent)), 0),
        'rms_db_range_p5_p95': round(float(np.ptp(np.percentile(librosa.amplitude_to_db(rms_b), [5, 95]))), 2),
        'hcdf_mean': round(float(hcdf.mean()), 4),
        'novelty_peaks_s': [round(float(bt_full[p]), 1) for p in peaks if p < len(bt_full)],
        'h_over_p_median': round(float(np.median(eh / (ep + 1e-9))), 3),
    }
    print(name, summary[name])
json.dump(summary, open(OUT / 'summary.json', 'w'), ensure_ascii=False, indent=1)

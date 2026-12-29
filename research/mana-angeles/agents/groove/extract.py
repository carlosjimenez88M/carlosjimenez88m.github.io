"""groove: percussive band envelopes + onsets + beat grid per song -> out/feat_<slug>.npz (derived numbers only, no audio).
HPSS (librosa, margin 2) -> mel-band spectral flux at hop 128 (2.9 ms):
 kick <150 Hz, snare 150-5000 Hz, hats 5-12 kHz, full 30-12000 Hz. Beats: librosa beat_track on full perc flux, start_bpm from skeptic tempo_check."""
import json, sys, numpy as np, librosa, unicodedata
from pathlib import Path
H = Path(__file__).resolve().parent; ROOT = H.parents[1]
AUD = ROOT.parents[1] / '.research-cache/mana-angeles/audio'
ref = {k: v['median_bpm'] for k, v in json.load(open(ROOT / 'agents/skeptic/out/tempo_check.json')).items()}
SR, HOP, NFFT = 44100, 128, 2048
def slug(s): return unicodedata.normalize('NFKD', s).encode('ascii', 'ignore').decode().lower().replace(' ', '_')
def band_flux(S_mel, freqs, lo, hi):
    m = (freqs >= lo) & (freqs < hi)
    L = librosa.power_to_db(S_mel[m], ref=np.max)
    f = np.maximum(0, np.diff(L, axis=1, prepend=L[:, :1])).mean(0)
    return f
names = sys.argv[1:] or list(ref)
for name in names:
    y, _ = librosa.load(AUD / f'{name}.wav', sr=SR, mono=True)
    D = librosa.stft(y, n_fft=NFFT, hop_length=512)
    _, P = librosa.decompose.hpss(D, margin=2.0)
    yp = librosa.istft(P, hop_length=512, length=len(y)); del D, P
    S = librosa.feature.melspectrogram(y=yp, sr=SR, n_fft=NFFT, hop_length=HOP, n_mels=128, fmin=20, fmax=16000)
    fr = librosa.mel_frequencies(n_mels=128, fmin=20, fmax=16000)
    env = {b: band_flux(S, fr, lo, hi) for b, (lo, hi) in
           {'kick': (20, 150), 'snare': (150, 5000), 'hat': (5000, 12000), 'full': (30, 12000)}.items()}
    # per-frame perc RMS (for intensity per bar)
    rms = librosa.feature.rms(y=yp, frame_length=2048, hop_length=HOP)[0]
    rms_full = librosa.feature.rms(y=y, frame_length=2048, hop_length=HOP)[0]
    out = {}
    for lvl, bpm in (('ref', ref[name]),) + ((('half', ref[name] / 2),) if name in ('Como Un Perro Enloquecido', 'Hundido en Un Rincón') else ()):
        tempo, bt = librosa.beat.beat_track(onset_envelope=env['full'], sr=SR, hop_length=HOP, start_bpm=bpm, tightness=400, units='time', trim=False)
        out[f'beats_{lvl}'] = bt
    np.savez_compressed(H / f'out/feat_{slug(name)}.npz', hop=HOP, sr=SR, rms_perc=rms.astype(np.float32), rms_full=rms_full.astype(np.float32),
                        **{f'env_{k}': v.astype(np.float32) for k, v in env.items()}, **out)
    print(name, {k: (len(v), round(60 / np.median(np.diff(v)), 2)) for k, v in out.items()}, flush=True)

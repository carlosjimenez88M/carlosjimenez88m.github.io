"""Raw f0 over demucs (htdemucs, two-stems) vocal stems: pYIN (librosa) + CREPE full (torchcrepe) as a
second estimator. Raw arrays stay in the private cache; gating/cleaning happens in analyze.py."""
import pathlib, os, sys, numpy as np, librosa, torch, torchcrepe

ROOT = pathlib.Path(__file__).resolve().parents[4]
CACHE = ROOT / ".research-cache/mana-angeles"
TRACKS = ["Como Un Perro Enloquecido", "Selva Negra", "Hundido en Un Rincón", "El Reloj Cucú", "Déjame Entrar"]
SR, HOP = 22050, 256  # 11.6 ms
dev = os.environ.get("F0_DEVICE", "cpu")  # mps stalled on long tracks; CPU is reliable
if len(sys.argv) > 1: TRACKS = sys.argv[1:]

for t in TRACKS:
    if (CACHE / f"stems/f0raw_{t}.npz").exists(): continue
    y, _ = librosa.load(CACHE / f"stems/htdemucs/{t}/vocals.wav", sr=SR, mono=True)
    acc, _ = librosa.load(CACHE / f"stems/htdemucs/{t}/no_vocals.wav", sr=SR, mono=True)
    f0, vflag, vprob = librosa.pyin(y, fmin=65, fmax=1050, sr=SR, frame_length=2048, hop_length=HOP)
    n = len(f0)
    times = librosa.times_like(f0, sr=SR, hop_length=HOP)
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=HOP)[0][:n]
    rms_acc = librosa.feature.rms(y=acc, frame_length=2048, hop_length=HOP)[0][:n]
    # CREPE at 16 kHz, 10 ms
    y16 = librosa.resample(y, orig_sr=SR, target_sr=16000)
    cf, cp = torchcrepe.predict(torch.tensor(y16)[None], 16000, 160, 65, 1050, "full", return_periodicity=True,
                                batch_size=1024, device=dev, decoder=torchcrepe.decode.viterbi)
    cf, cp = cf[0].cpu().numpy(), cp[0].cpu().numpy()
    ct = np.arange(len(cf)) * 0.01
    idx = np.clip(np.round(times / 0.01).astype(int), 0, len(cf) - 1)
    np.savez_compressed(CACHE / f"stems/f0raw_{t}.npz", times=times, pyin_midi=librosa.hz_to_midi(f0), vflag=vflag,
                        vprob=vprob, crepe_midi=librosa.hz_to_midi(cf[idx]), crepe_per=cp[idx], rms=rms, rms_acc=rms_acc)
    print(t, n, flush=True)

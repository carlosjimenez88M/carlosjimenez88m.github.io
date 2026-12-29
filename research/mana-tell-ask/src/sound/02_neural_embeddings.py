"""02_neural_embeddings.py
Extracción de embeddings locales de audio con dos modelos fundacionales gratuitos
(sin llamadas API pagadas):
  1. LAION-CLAP (laion/larger_clap_music_and_speech, 48 kHz, 512-D, espacio audio-texto)
  2. MERT (m-a-p/MERT-v1-95M, 24 kHz, 768-D x 12 capas transformer)

Corre secuencialmente en dos etapas (CLAP -> libera memoria -> MERT en MPS) sobre:
  - Mezcla completa (decodificada en private/sound/audio/ desde los MP4)
  - Stem instrumental sin voz (no_vocals.wav, solo lectura desde .research-cache)
    para medir explícitamente fuga vocal / confusión por presencia de voz.

No guarda audio ni letras completas en el repositorio ni en el Agent Store.
"""
from __future__ import annotations

import gc
import json
import pathlib
import time
import unicodedata
import warnings

import librosa
import numpy as np
import soundfile as sf
import torch
from transformers import AutoModel, ClapModel, ClapProcessor, Wav2Vec2FeatureExtractor

warnings.filterwarnings("ignore")

REPO_ROOT = pathlib.Path(__file__).resolve().parents[4]
SCRATCH_AUDIO = REPO_ROOT / "research/mana-tell-ask/private/sound/audio"
SCRATCH_OUT = REPO_ROOT / "research/mana-tell-ask/private/sound/out"
CACHE_DIR = REPO_ROOT / ".research-cache/mana-angeles"
STORE_OUT = pathlib.Path(__file__).resolve().parent

TRACKS = [
    (1, "Como un Perro Enloquecido", "Como Un Perro Enloquecido"),
    (2, "Selva Negra", "Selva Negra"),
    (3, "Hundido en un Rincón", "Hundido en Un Rincón"),
    (4, "El Reloj Cucú", "El Reloj Cucú"),
    (9, "Déjame Entrar", "Déjame Entrar"),
]

CLAP_ID = "laion/larger_clap_music_and_speech"
MERT_ID = "m-a-p/MERT-v1-95M"

HOP_S = 2.5
MERT_WIN_S = 5.0

CLAP_CONCEPTS = {
    "guitar_electric_vs_acoustic": (
        ["clean acoustic guitar ballad fingerpicking soft"],
        ["loud distorted electric rock guitar riff energetic"],
    ),
    "vocal_vs_instrumental": (
        ["purely instrumental music band solo with no singing voice"],
        ["male rock singer lead vocals singing expressively"],
    ),
    "reggae_latin_vs_straight_rock": (
        ["straight driving rock drums electric guitar anthem"],
        ["reggae latin rock syncopated percussion groove bassline"],
    ),
    "ballad_quiet_vs_intense_climax": (
        ["soft quiet intimate slow ballad gentle arrangement"],
        ["loud powerful anthemic rock chorus full band climax"],
    ),
    "vocal_vs_instrumental_es": (
        ["música puramente instrumental sin voz ni canto"],
        ["cantante masculino de rock cantando voz principal"],
    ),
}


def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def find_by_nfc_stem(directory: pathlib.Path, stem: str, suffix: str = "") -> pathlib.Path:
    target = nfc(stem)
    for p in directory.iterdir():
        name = nfc(p.stem if suffix else p.name)
        if suffix and p.suffix.lower() != suffix.lower():
            continue
        if name == target:
            return p
    raise FileNotFoundError(f"Not found: {stem}{suffix} in {directory}")


def l2norm(x: np.ndarray, axis: int = -1) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=axis, keepdims=True) + 1e-12)


def load_mono(path: pathlib.Path, target_sr: int) -> np.ndarray:
    y, sr = sf.read(path, dtype="float32")
    if y.ndim == 2:
        y = y.mean(axis=1)
    if sr != target_sr:
        y = librosa.resample(y, orig_sr=sr, target_sr=target_sr)
    return y.astype(np.float32)


def slice_audio(y: np.ndarray, sr: int, t0: float, t1: float, min_s: float = 1.0, max_s: float | None = None) -> np.ndarray:
    i0 = max(0, int(round(t0 * sr)))
    i1 = min(len(y), int(round(t1 * sr)))
    if max_s is not None:
        i1 = min(i1, i0 + int(round(max_s * sr)))
    seg = y[i0:i1]
    min_len = int(round(min_s * sr))
    if len(seg) < min_len:
        seg = np.pad(seg, (0, min_len - len(seg)))
    return seg


def extract_clap_batch(clips: list[np.ndarray], proc: ClapProcessor, model: ClapModel, sr: int = 48000, batch_size: int = 8) -> np.ndarray:
    out = []
    for i in range(0, len(clips), batch_size):
        batch = clips[i : i + batch_size]
        inp = proc(audio=batch, sampling_rate=sr, return_tensors="pt")
        with torch.inference_mode():
            feat = model.get_audio_features(**inp).pooler_output
        out.append(feat.cpu().numpy())
    return l2norm(np.vstack(out).astype(np.float32))


def extract_clap_for_spans(y: np.ndarray, spans: list[tuple[float, float]], proc: ClapProcessor, model: ClapModel, sr: int = 48000) -> np.ndarray:
    all_clips, mapping = [], []
    for idx_s, (t0, t1) in enumerate(spans):
        dur = max(1.0, t1 - t0)
        if dur <= 10.0:
            all_clips.append(slice_audio(y, sr, t0, t1, min_s=1.0, max_s=10.0))
            mapping.append(idx_s)
        else:
            starts = np.arange(t0, max(t0, t1 - 5.0) + 1e-6, 5.0)
            for s0 in starts:
                all_clips.append(slice_audio(y, sr, float(s0), min(t1, float(s0 + 10.0)), min_s=1.0, max_s=10.0))
                mapping.append(idx_s)
    embs = extract_clap_batch(all_clips, proc, model, sr=sr, batch_size=8)
    out = np.zeros((len(spans), embs.shape[1]), dtype=np.float32)
    mapping_arr = np.asarray(mapping)
    for idx_s in range(len(spans)):
        out[idx_s] = embs[mapping_arr == idx_s].mean(axis=0)
    return l2norm(out)


def build_clap_axes(proc: ClapProcessor, model: ClapModel) -> dict[str, np.ndarray]:
    axes = {}
    for name, (pole_a, pole_b) in CLAP_CONCEPTS.items():
        with torch.inference_mode():
            ea = model.get_text_features(**proc(text=pole_a, return_tensors="pt", padding=True)).pooler_output.cpu().numpy().mean(axis=0)
            eb = model.get_text_features(**proc(text=pole_b, return_tensors="pt", padding=True)).pooler_output.cpu().numpy().mean(axis=0)
        v = eb - ea
        axes[name] = (v / (np.linalg.norm(v) + 1e-12)).astype(np.float32)
    return axes


def run_clap_stage(stanza_spans_map: dict) -> tuple[dict, dict]:
    print(f"=== STAGE 1: LAION-CLAP ({CLAP_ID}) on CPU ===", flush=True)
    proc = ClapProcessor.from_pretrained(CLAP_ID)
    model = ClapModel.from_pretrained(CLAP_ID).eval()
    clap_axes = build_clap_axes(proc, model)

    payload = {f"clap_axis_{k}": v for k, v in clap_axes.items()}
    info_out = {}

    for n, canon, stem in TRACKS:
        ts = time.time()
        print(f"  [CLAP {n:2d}] {canon}...", flush=True)
        wav_mix = find_by_nfc_stem(SCRATCH_AUDIO, stem, ".wav")
        wav_nv = find_by_nfc_stem(CACHE_DIR / "stems/htdemucs", stem) / "no_vocals.wav"

        y48_mix = load_mono(wav_mix, 48000)
        y48_nv = load_mono(wav_nv, 48000)
        dur = len(y48_mix) / 48000.0
        win_starts = np.arange(0.0, max(0.0, dur - MERT_WIN_S) + 1e-6, HOP_S)
        win_centers = win_starts + MERT_WIN_S / 2.0

        clips_mix = [slice_audio(y48_mix, 48000, max(0.0, c - 5.0), min(dur, c + 5.0), min_s=1.0, max_s=10.0) for c in win_centers]
        clips_nv = [slice_audio(y48_nv, 48000, max(0.0, c - 5.0), min(dur, c + 5.0), min_s=1.0, max_s=10.0) for c in win_centers]
        w_mix = extract_clap_batch(clips_mix, proc, model, sr=48000, batch_size=8)
        w_nv = extract_clap_batch(clips_nv, proc, model, sr=48000, batch_size=8)

        spans_info = stanza_spans_map[str(n)]
        spans_full = [(s["start"], s["end_full"]) for s in spans_info]
        spans_cap = [(s["start"], s["end_capped"]) for s in spans_info]
        spans_vad = [(s["start"], s["end_vad"]) for s in spans_info]

        st_full_mix = extract_clap_for_spans(y48_mix, spans_full, proc, model, sr=48000)
        st_cap_mix = extract_clap_for_spans(y48_mix, spans_cap, proc, model, sr=48000)
        st_vad_mix = extract_clap_for_spans(y48_mix, spans_vad, proc, model, sr=48000)
        st_cap_nv = extract_clap_for_spans(y48_nv, spans_cap, proc, model, sr=48000)
        st_vad_nv = extract_clap_for_spans(y48_nv, spans_vad, proc, model, sr=48000)

        p = f"t{n:02d}_"
        payload[p + "win_centers"] = win_centers.astype(np.float32)
        payload[p + "clap_w_mix"] = w_mix
        payload[p + "clap_w_nv"] = w_nv
        payload[p + "clap_st_full_mix"] = st_full_mix
        payload[p + "clap_st_cap_mix"] = st_cap_mix
        payload[p + "clap_st_vad_mix"] = st_vad_mix
        payload[p + "clap_st_cap_nv"] = st_cap_nv
        payload[p + "clap_st_vad_nv"] = st_vad_nv

        cos_mn = float(np.mean(np.sum(w_mix * w_nv, axis=1)))
        track_vec = l2norm(w_mix.mean(axis=0))
        cscores = {ax: round(float(track_vec @ vec), 4) for ax, vec in clap_axes.items()}
        info_out[canon] = {
            "track_num": n,
            "n_windows": int(len(win_centers)),
            "n_stanzas": len(spans_info),
            "clap_elapsed_s": round(time.time() - ts, 1),
            "mean_cos_clap_mix_vs_novocals": round(cos_mn, 4),
            "clap_concept_scores_mix": cscores,
        }
        print(f"    CLAP done in {time.time()-ts:.1f}s | cos(mix,nv)={cos_mn:.3f}", flush=True)

    np.savez_compressed(SCRATCH_OUT / "clap_embeddings.npz", **payload)
    del model, proc
    gc.collect()
    return info_out, clap_axes


def extract_mert_clips(clips: list[np.ndarray], proc, model, device: str, sr: int = 24000, batch_size: int = 6) -> np.ndarray:
    captured = {}
    hooks = []
    for i, layer in enumerate(model.encoder.layers):
        def make_hook(idx):
            def fn(mod, inp, out):
                t = out[0] if isinstance(out, tuple) else out
                captured[idx] = t.detach()
            return fn
        hooks.append(layer.register_forward_hook(make_hook(i)))

    out = np.zeros((len(clips), 12, 768), dtype=np.float32)
    try:
        for i in range(0, len(clips), batch_size):
            batch = clips[i : i + batch_size]
            inp = proc(batch, sampling_rate=sr, return_tensors="pt", padding=True)
            inp = {k: v.to(device) for k, v in inp.items()}
            captured.clear()
            with torch.inference_mode():
                _ = model(**inp)
            for li in range(12):
                out[i : i + len(batch), li, :] = captured[li].mean(dim=1).cpu().numpy()
    finally:
        for h in hooks:
            h.remove()
    return out


def extract_mert_spans(y: np.ndarray, spans: list[tuple[float, float]], proc, model, device: str, sr: int = 24000) -> np.ndarray:
    chunks, mapping = [], []
    for idx_s, (t0, t1) in enumerate(spans):
        dur = max(1.0, t1 - t0)
        if dur <= 5.0:
            chunks.append(slice_audio(y, sr, t0, t1, min_s=1.0, max_s=5.0))
            mapping.append(idx_s)
        else:
            starts = np.arange(t0, max(t0, t1 - 2.5) + 1e-6, 2.5)
            for s0 in starts:
                chunks.append(slice_audio(y, sr, float(s0), min(t1, float(s0 + 5.0)), min_s=1.0, max_s=5.0))
                mapping.append(idx_s)
    embs = extract_mert_clips(chunks, proc, model, device, sr=sr, batch_size=6)
    out = np.zeros((len(spans), 12, 768), dtype=np.float32)
    mapping_arr = np.asarray(mapping)
    for idx_s in range(len(spans)):
        out[idx_s] = embs[mapping_arr == idx_s].mean(axis=0)
    return out


def run_mert_stage(stanza_spans_map: dict, summary_tracks: dict) -> None:
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"\n=== STAGE 2: MERT ({MERT_ID}) on {device} ===", flush=True)
    proc = Wav2Vec2FeatureExtractor.from_pretrained(MERT_ID, trust_remote_code=True)
    model = AutoModel.from_pretrained(MERT_ID, trust_remote_code=True).eval().to(device)

    payload = {}
    for n, canon, stem in TRACKS:
        ts = time.time()
        print(f"  [MERT {n:2d}] {canon}...", flush=True)
        wav_mix = find_by_nfc_stem(SCRATCH_AUDIO, stem, ".wav")
        wav_nv = find_by_nfc_stem(CACHE_DIR / "stems/htdemucs", stem) / "no_vocals.wav"

        y24_mix = load_mono(wav_mix, 24000)
        y24_nv = load_mono(wav_nv, 24000)
        dur = len(y24_mix) / 24000.0
        win_starts = np.arange(0.0, max(0.0, dur - MERT_WIN_S) + 1e-6, HOP_S)

        clips_mix = [slice_audio(y24_mix, 24000, float(t0), float(t0 + MERT_WIN_S), min_s=1.0, max_s=5.0) for t0 in win_starts]
        clips_nv = [slice_audio(y24_nv, 24000, float(t0), float(t0 + MERT_WIN_S), min_s=1.0, max_s=5.0) for t0 in win_starts]
        w_mix = extract_mert_clips(clips_mix, proc, model, device, sr=24000, batch_size=6)
        w_nv = extract_mert_clips(clips_nv, proc, model, device, sr=24000, batch_size=6)

        spans_info = stanza_spans_map[str(n)]
        spans_full = [(s["start"], s["end_full"]) for s in spans_info]
        spans_cap = [(s["start"], s["end_capped"]) for s in spans_info]
        spans_vad = [(s["start"], s["end_vad"]) for s in spans_info]

        st_full_mix = extract_mert_spans(y24_mix, spans_full, proc, model, device, sr=24000)
        st_cap_mix = extract_mert_spans(y24_mix, spans_cap, proc, model, device, sr=24000)
        st_vad_mix = extract_mert_spans(y24_mix, spans_vad, proc, model, device, sr=24000)
        st_cap_nv = extract_mert_spans(y24_nv, spans_cap, proc, model, device, sr=24000)
        st_vad_nv = extract_mert_spans(y24_nv, spans_vad, proc, model, device, sr=24000)

        p = f"t{n:02d}_"
        payload[p + "mert_w_mix"] = w_mix
        payload[p + "mert_w_nv"] = w_nv
        payload[p + "mert_st_full_mix"] = st_full_mix
        payload[p + "mert_st_cap_mix"] = st_cap_mix
        payload[p + "mert_st_vad_mix"] = st_vad_mix
        payload[p + "mert_st_cap_nv"] = st_cap_nv
        payload[p + "mert_st_vad_nv"] = st_vad_nv

        cos_layers = {}
        for li in range(12):
            a = l2norm(w_mix[:, li, :])
            b = l2norm(w_nv[:, li, :])
            cos_layers[f"L{li+1}"] = round(float(np.mean(np.sum(a * b, axis=1))), 4)
        summary_tracks[canon]["mert_elapsed_s"] = round(time.time() - ts, 1)
        summary_tracks[canon]["mean_cos_mert_mix_vs_novocals_by_layer"] = cos_layers
        print(f"    MERT done in {time.time()-ts:.1f}s | L2={cos_layers['L2']:.3f} L6={cos_layers['L6']:.3f} L11={cos_layers['L11']:.3f}", flush=True)
        if device == "mps":
            torch.mps.empty_cache()
        gc.collect()

    np.savez_compressed(SCRATCH_OUT / "mert_embeddings.npz", **payload)
    del model, proc
    if device == "mps":
        torch.mps.empty_cache()
    gc.collect()


def main():
    t0 = time.time()
    audit_json = json.loads((STORE_OUT / "01_audit_and_vocal_results.json").read_text())
    stanza_spans_map = audit_json["vocal_analysis"]["stanza_spans"]

    summary_tracks, _ = run_clap_stage(stanza_spans_map)
    run_mert_stage(stanza_spans_map, summary_tracks)

    summary = {
        "clap_model": CLAP_ID,
        "mert_model": MERT_ID,
        "total_elapsed_s": round(time.time() - t0, 1),
        "tracks": summary_tracks,
    }
    (STORE_OUT / "02_neural_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nALL DONE in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

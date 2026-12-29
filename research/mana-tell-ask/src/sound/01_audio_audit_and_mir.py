"""01_audio_audit_and_mir.py
Auditoría acústica/mastering + MIR clásico (ventanas 5 s / paso 2.5 s y beat-sync)
+ análisis vocal f0 (pYIN sobre stem vocal Demucs para las 5 pistas disponibles).

Lee exclusivamente los WAV decodificados en private/sound/audio/ a partir de los MP4
de private/sound/originals/ (sin modificar los originales) y los metadatos/stems en modo solo lectura. No guarda audio ni letras
completas en el repositorio ni en el Agent Store.
"""
from __future__ import annotations

import json
import pathlib
import re
import subprocess
import time
import unicodedata
import warnings

import librosa
import numpy as np
import pandas as pd
import scipy.ndimage as ndi
import soundfile as sf
from scipy import stats

warnings.filterwarnings("ignore")

REPO_ROOT = pathlib.Path(__file__).resolve().parents[4]
DESKTOP_DIR = REPO_ROOT / "research/mana-tell-ask/private/sound/originals"
SCRATCH_AUDIO = REPO_ROOT / "research/mana-tell-ask/private/sound/audio"
SCRATCH_OUT = REPO_ROOT / "research/mana-tell-ask/private/sound/out"
CACHE_DIR = REPO_ROOT / ".research-cache/mana-angeles"
STORE_OUT = pathlib.Path(__file__).resolve().parent

ALBUM_TITLE = "Cuando los ángeles lloran"
TRACKS = [
    (1, "Como un Perro Enloquecido", "Como Un Perro Enloquecido"),
    (2, "Selva Negra", "Selva Negra"),
    (3, "Hundido en un Rincón", "Hundido en Un Rincón"),
    (4, "El Reloj Cucú", "El Reloj Cucú"),
    (9, "Déjame Entrar", "Déjame Entrar"),
]

WIN_S = 5.0
HOP_S = 2.5
RNG = np.random.default_rng(20261229)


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


def probe_mp4_and_lufs(mp4_path: pathlib.Path) -> dict:
    probe_raw = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=format_name,duration,size,bit_rate:stream=codec_type,codec_name,profile,sample_rate,channels,bit_rate,duration",
            "-of",
            "json",
            str(mp4_path),
        ],
        text=True,
    )
    info = json.loads(probe_raw)
    audio_stream = next(s for s in info["streams"] if s["codec_type"] == "audio")
    video_stream = next((s for s in info["streams"] if s["codec_type"] == "video"), None)

    ebur = subprocess.run(
        ["ffmpeg", "-nostats", "-i", str(mp4_path), "-filter_complex", "ebur128=peak=true", "-f", "null", "-"],
        capture_output=True,
        text=True,
        check=True,
    ).stderr
    summary = ebur.split("Summary:")[-1]
    lufs = float(re.search(r"I:\s+([-\d.]+)\s+LUFS", summary).group(1))
    lra = float(re.search(r"LRA:\s+([-\d.]+)\s+LU", summary).group(1))
    tpeak = float(re.search(r"Peak:\s+([-\d.]+)\s+dBFS", summary).group(1))

    return {
        "file_size_bytes": int(info["format"]["size"]),
        "container": info["format"]["format_name"],
        "video_codec": video_stream["codec_name"] if video_stream else None,
        "video_bitrate_kbps": round(int(video_stream["bit_rate"]) / 1000.0, 1) if video_stream and "bit_rate" in video_stream else None,
        "audio_codec": f"{audio_stream['codec_name'].upper()}-{audio_stream.get('profile', '')}".rstrip("-"),
        "audio_bitrate_kbps": round(int(audio_stream["bit_rate"]) / 1000.0, 1),
        "sample_rate_hz": int(audio_stream["sample_rate"]),
        "channels": int(audio_stream["channels"]),
        "mp4_duration_s": round(float(audio_stream["duration"]), 3),
        "integrated_lufs": lufs,
        "lra_lu": lra,
        "true_peak_dbfs": tpeak,
    }


def spectral_and_mastering_stats(wav_path: pathlib.Path) -> dict:
    y_st, sr = sf.read(wav_path, dtype="float32")
    assert sr == 44100 and y_st.ndim == 2
    stereo_corr = float(np.corrcoef(y_st[:, 0], y_st[:, 1])[0, 1])
    clipped_frac = float(np.mean(np.abs(y_st) >= 0.999))
    y = y_st.mean(axis=1)
    dur_s = len(y) / sr

    # Frame-level crest factor (1 s frames)
    n_fr = int(len(y) // sr)
    crests = []
    for i in range(n_fr):
        seg = y[i * sr : (i + 1) * sr]
        rms = float(np.sqrt(np.mean(seg**2) + 1e-12))
        pk = float(np.max(np.abs(seg)) + 1e-12)
        if rms > 1e-4:
            crests.append(20.0 * np.log10(pk / rms))

    # Full-band power spectrum (44.1 kHz -> Nyquist 22.05 kHz) to detect AAC 16 kHz shelf
    S = np.abs(librosa.stft(y, n_fft=4096, hop_length=2048)) ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=4096)
    psd = S.mean(axis=1)
    tot = float(psd.sum() + 1e-12)
    e_16_20 = float(psd[(freqs >= 16000) & (freqs < 20000)].sum() / tot)
    e_18_22 = float(psd[freqs >= 18000].sum() / tot)
    e_1_16 = float(psd[(freqs >= 1000) & (freqs < 16000)].sum() + 1e-12)
    hf_db_16_20_vs_mid = float(10.0 * np.log10((psd[(freqs >= 16000) & (freqs < 20000)].mean() + 1e-15) / (psd[(freqs >= 1000) & (freqs < 8000)].mean() + 1e-15)))
    hf_db_18_22_vs_mid = float(10.0 * np.log10((psd[freqs >= 18000].mean() + 1e-15) / (psd[(freqs >= 1000) & (freqs < 8000)].mean() + 1e-15)))
    cum = np.cumsum(psd) / tot
    eff_bw_99 = float(freqs[np.searchsorted(cum, 0.99)])
    eff_bw_999 = float(freqs[np.searchsorted(cum, 0.999)])

    return {
        "wav_duration_s": round(dur_s, 3),
        "stereo_lr_corr": round(stereo_corr, 4),
        "clipped_sample_pct": round(clipped_frac * 100.0, 4),
        "crest_db_median": round(float(np.median(crests)), 2),
        "crest_db_p10": round(float(np.percentile(crests, 10)), 2),
        "energy_share_16_20khz": round(e_16_20, 6),
        "energy_share_18_22khz": round(e_18_22, 6),
        "hf_16_20_vs_1_8khz_db": round(hf_db_16_20_vs_mid, 1),
        "hf_18_22_vs_1_8khz_db": round(hf_db_18_22_vs_mid, 1),
        "spectral_bw_99pct_hz": round(eff_bw_99, 0),
        "spectral_bw_999pct_hz": round(eff_bw_999, 0),
    }


def extract_windowed_mir(wav_path: pathlib.Path, vocals_path: pathlib.Path) -> dict:
    """Extract classic MIR features on 5 s windows / 2.5 s hop AND beat-sync grid."""
    y, sr = librosa.load(wav_path, sr=22050, mono=True)
    yv, _ = librosa.load(vocals_path, sr=22050, mono=True)
    n_min = min(len(y), len(yv))
    y, yv = y[:n_min], yv[:n_min]
    dur = len(y) / sr
    hop_len = 512

    # Frame-level features
    S_mag = np.abs(librosa.stft(y, n_fft=2048, hop_length=hop_len))
    rms = librosa.feature.rms(S=S_mag)[0]
    rms_db = librosa.amplitude_to_db(rms + 1e-9, ref=np.max)
    centroid = librosa.feature.spectral_centroid(S=S_mag, sr=sr)[0]
    rolloff = librosa.feature.spectral_rolloff(S=S_mag, sr=sr, roll_percent=0.85)[0]
    flatness = librosa.feature.spectral_flatness(S=S_mag)[0]
    contrast = librosa.feature.spectral_contrast(S=S_mag, sr=sr)  # (7, T)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20, hop_length=hop_len)  # (20, T)
    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop_len)
    onset_frames = librosa.onset.onset_detect(onset_envelope=onset_env, sr=sr, hop_length=hop_len)
    onset_times = librosa.frames_to_time(onset_frames, sr=sr, hop_length=hop_len)

    # HPSS
    y_h, y_p = librosa.effects.hpss(y)
    rms_h = librosa.feature.rms(y=y_h, hop_length=hop_len)[0]
    rms_p = librosa.feature.rms(y=y_p, hop_length=hop_len)[0]
    h_minus_p_db = 20.0 * np.log10((rms_h + 1e-9) / (rms_p + 1e-9))

    # Harmony: CQT chroma + Tonnetz + HCDF
    chroma = librosa.feature.chroma_cqt(y=y_h, sr=sr, hop_length=hop_len, norm=2)  # (12, T)
    tonnetz = librosa.feature.tonnetz(chroma=chroma)  # (6, T)
    tonnetz_diff = np.linalg.norm(np.diff(tonnetz, axis=1, prepend=tonnetz[:, :1]), axis=0)
    # Chroma entropy per frame
    c_pos = np.maximum(chroma, 0)
    c_prob = c_pos / (c_pos.sum(axis=0, keepdims=True) + 1e-9)
    chroma_ent = -np.sum(c_prob * np.log2(c_prob + 1e-12), axis=0)

    # Beat tracking
    tempo_est, beat_frames = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr, hop_length=hop_len)
    beat_times = librosa.frames_to_time(beat_frames, sr=sr, hop_length=hop_len)
    tempo_val = float(np.asarray(tempo_est).item())

    # Vocal RMS & pYIN f0 on vocal stem
    v_rms = librosa.feature.rms(y=yv, hop_length=hop_len)[0]
    v_rms_db = 20.0 * np.log10(v_rms + 1e-9)
    v_rms_rel = v_rms_db - np.percentile(v_rms_db, 99)

    f0_hz, vflag, vprob = librosa.pyin(
        yv,
        fmin=librosa.note_to_hz("C2"),
        fmax=librosa.note_to_hz("C6"),
        sr=sr,
        hop_length=hop_len,
    )
    frame_times = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=hop_len)
    T = min(len(frame_times), len(f0_hz), len(v_rms_rel))
    frame_times = frame_times[:T]
    f0_hz = f0_hz[:T]
    vflag = vflag[:T]
    vprob = vprob[:T]
    v_rms_rel = v_rms_rel[:T]

    # Clean pYIN f0 in MIDI semitones (matching agents/voz/analyze.py cleaning logic)
    with np.errstate(divide="ignore", invalid="ignore"):
        f0_midi_raw = librosa.hz_to_midi(f0_hz)
    vad = vflag & (v_rms_rel > -30.0)
    keep = vad & np.isfinite(f0_midi_raw) & (vprob >= 0.3)
    f0_clean = np.where(keep, f0_midi_raw, np.nan)
    dt = frame_times[1] - frame_times[0]
    w_med = max(3, int(round(1.5 / dt)))
    filled = np.nan_to_num(f0_clean, nan=0.0)
    med_local = ndi.generic_filter(
        filled,
        lambda a: np.median(a[a > 0]) if (a > 0).sum() > 5 else 0.0,
        size=w_med,
        mode="nearest",
    )
    fix = np.isfinite(f0_clean) & (med_local > 0)
    up = fix & (f0_clean - med_local > 9.0)
    dn = fix & (f0_clean - med_local < -9.0)
    f0_clean[up] -= 12.0
    f0_clean[dn] += 12.0
    # Drop voiced blips < 60 ms
    lab, nl = ndi.label(np.isfinite(f0_clean))
    if nl > 0:
        sizes = ndi.sum(np.ones_like(f0_clean), lab, index=np.arange(1, nl + 1))
        for i_lab, sz in enumerate(sizes, 1):
            if sz * dt < 0.06:
                f0_clean[lab == i_lab] = np.nan

    # Aggregate to uniform sliding windows (WIN_S=5.0s, HOP_S=2.5s)
    win_starts = np.arange(0.0, max(0.0, dur - WIN_S) + 1e-6, HOP_S)
    win_centers = win_starts + WIN_S / 2.0
    n_w = len(win_starts)

    w_rms = np.zeros(n_w, dtype=np.float32)
    w_dyn = np.zeros(n_w, dtype=np.float32)
    w_onset = np.zeros(n_w, dtype=np.float32)
    w_flux = np.zeros(n_w, dtype=np.float32)
    w_cent = np.zeros(n_w, dtype=np.float32)
    w_roll = np.zeros(n_w, dtype=np.float32)
    w_flat = np.zeros(n_w, dtype=np.float32)
    w_hmp = np.zeros(n_w, dtype=np.float32)
    w_hcdf = np.zeros(n_w, dtype=np.float32)
    w_cent_h = np.zeros(n_w, dtype=np.float32)
    w_mfcc = np.zeros((n_w, 20), dtype=np.float32)
    w_contrast = np.zeros((n_w, 7), dtype=np.float32)
    w_chroma = np.zeros((n_w, 12), dtype=np.float32)
    w_tonnetz = np.zeros((n_w, 6), dtype=np.float32)
    w_vad = np.zeros(n_w, dtype=np.float32)
    w_vrms = np.zeros(n_w, dtype=np.float32)
    w_f0_med = np.full(n_w, np.nan, dtype=np.float32)
    w_f0_p95 = np.full(n_w, np.nan, dtype=np.float32)

    for i, t0 in enumerate(win_starts):
        t1 = t0 + WIN_S
        m = (frame_times >= t0) & (frame_times < t1)
        if not np.any(m):
            continue
        w_rms[i] = float(np.mean(rms_db[:T][m]))
        w_dyn[i] = float(np.percentile(rms_db[:T][m], 90) - np.percentile(rms_db[:T][m], 10))
        w_onset[i] = float(np.sum((onset_times >= t0) & (onset_times < t1)) / WIN_S)
        w_flux[i] = float(np.mean(onset_env[:T][m]))
        w_cent[i] = float(np.mean(centroid[:T][m]))
        w_roll[i] = float(np.mean(rolloff[:T][m]))
        w_flat[i] = float(np.mean(flatness[:T][m]))
        w_hmp[i] = float(np.mean(h_minus_p_db[:T][m]))
        w_hcdf[i] = float(np.mean(tonnetz_diff[:T][m]))
        w_cent_h[i] = float(np.mean(chroma_ent[:T][m]))
        w_mfcc[i] = np.mean(mfcc[:, :T][:, m], axis=1)
        w_contrast[i] = np.mean(contrast[:, :T][:, m], axis=1)
        cm = np.mean(chroma[:, :T][:, m], axis=1)
        w_chroma[i] = cm / (np.linalg.norm(cm) + 1e-9)
        w_tonnetz[i] = np.mean(tonnetz[:, :T][:, m], axis=1)
        w_vad[i] = float(np.mean(vad[m]))
        w_vrms[i] = float(np.mean(v_rms_rel[m]))
        f_seg = f0_clean[m]
        f_seg = f_seg[np.isfinite(f_seg)]
        if len(f_seg) >= 10:
            w_f0_med[i] = float(np.median(f_seg))
            w_f0_p95[i] = float(np.percentile(f_seg, 95))

    return {
        "duration_s": float(dur),
        "tempo_bpm": tempo_val,
        "beat_times": beat_times.astype(np.float32),
        "frame_times": frame_times.astype(np.float32),
        "frame_mfcc": mfcc[:, :T].T.astype(np.float32),
        "frame_chroma": chroma[:, :T].T.astype(np.float32),
        "frame_rms_db": rms_db[:T].astype(np.float32),
        "frame_hmp_db": h_minus_p_db[:T].astype(np.float32),
        "frame_vad": vad.astype(np.bool_),
        "frame_vrms_rel": v_rms_rel.astype(np.float32),
        "frame_f0_midi": f0_clean.astype(np.float32),
        "octave_fixes": int(up.sum() + dn.sum()),
        "win_starts": win_starts.astype(np.float32),
        "win_centers": win_centers.astype(np.float32),
        "w_rms": w_rms,
        "w_dyn": w_dyn,
        "w_onset": w_onset,
        "w_flux": w_flux,
        "w_cent": w_cent,
        "w_roll": w_roll,
        "w_flat": w_flat,
        "w_hmp": w_hmp,
        "w_hcdf": w_hcdf,
        "w_chroma_ent": w_cent_h,
        "w_mfcc": w_mfcc,
        "w_contrast": w_contrast,
        "w_chroma": w_chroma,
        "w_tonnetz": w_tonnetz,
        "w_vad": w_vad,
        "w_vrms": w_vrms,
        "w_f0_med": w_f0_med,
        "w_f0_p95": w_f0_p95,
    }


# --- Spanish syllable counter (for completing voz H_c without storing any lyrics) ---
STRONG = set("aeoáéóíú")
VOW = STRONG | set("iuüy")


def word_syl(w: str) -> int:
    w = re.sub(r"(?<=[qg])u(?=[eiéí])", "", w)
    w = re.sub(r"y(?=[aeiouáéíóú])", "j", w)
    n, prev = 0, None
    for ch in w:
        if ch in VOW:
            if prev is None or (prev in STRONG and ch in STRONG):
                n += 1
            prev = ch
        else:
            prev = None
    return max(n, 1) if any(c in VOW for c in w) else 0


def line_syl(line: str) -> int:
    ws = re.findall(r"[a-záéíóúüñ]+", line.lower())
    n = sum(word_syl(w) for w in ws)
    for a, b in zip(ws, ws[1:]):
        if a[-1] in VOW and (b[0] in VOW or (b[0] == "h" and len(b) > 1 and b[1] in VOW)):
            n -= 1
    return n


def parse_lrc(txt: str) -> list[tuple[float, str]]:
    out = []
    for ln in txt.splitlines():
        m = re.match(r"\[(\d+):(\d+(?:\.\d+)?)\](.*)", ln)
        if m:
            out.append((int(m[1]) * 60 + float(m[2]), m[3].strip()))
    return out


def compute_voz_hypotheses(mir_by_track: dict) -> dict:
    """Complete agents/voz/HYPOTHESES.md tests for ALL 5 songs (non-invertible outputs only)."""
    lyr_raw = json.loads((CACHE_DIR / "lyrics.json").read_text())
    stanzas = [
        s for s in json.loads((CACHE_DIR / "stanzas.json").read_text())
        if s["album"] == ALBUM_TITLE and s["n"] in {t[0] for t in TRACKS}
    ]
    lrc = {}
    for _, v in lyr_raw.items():
        if v["album"] == ALBUM_TITLE and v["n"] in {t[0] for t in TRACKS}:
            lrc[v["n"]] = parse_lrc(v["synced"])

    rows = []
    stanza_spans = {}
    for track_n, title_canon, _ in TRACKS:
        d = mir_by_track[track_n]
        t = d["frame_times"]
        s_f0 = d["frame_f0_midi"]
        vad = d["frame_vad"]
        dt = float(t[1] - t[0])
        L = lrc[track_n]
        ss = sorted([x for x in stanzas if x["n"] == track_n], key=lambda x: x["stanza"])
        nst = len(ss)
        sources = {x["repeat_of"] for x in ss if x["repeat_of"] is not None}
        stanza_spans[track_n] = []

        for idx_s, x in enumerate(ss):
            t_start = float(x["start"])
            t_next = float(ss[idx_s + 1]["start"]) if idx_s + 1 < nst else min(d["duration_s"], t_start + 30.0)
            t_capped = min(t_next, t_start + 30.0)

            # Line-based sung span from LRC (matching agents/voz/analyze.py)
            i0 = min(range(len(L)), key=lambda i: abs(L[i][0] - t_start))
            lines, i = [], i0
            while len(lines) < x["n_lines"] and i < len(L):
                if L[i][1]:
                    end_l = L[i + 1][0] if i + 1 < len(L) else min(d["duration_s"], L[i][0] + 6.0)
                    lines.append((L[i][0], min(end_l, L[i][0] + 10.0)))
                i += 1
            t_sung_end = max((b for _, b in lines), default=t_capped)
            t_sung_end = min(t_sung_end, t_next)

            # Vocal-active trimmed span: last VAD frame inside [t_start, min(t_next, t_sung_end + 2.0)]
            m_lines = np.zeros_like(t, dtype=bool)
            for a, b in lines:
                m_lines |= (t >= a) & (t < b)
            m_full = (t >= t_start) & (t < t_next)
            m_vad_span = m_lines & vad
            if np.any(m_vad_span):
                t_vad_end = float(t[m_vad_span][-1] + 0.5)
            else:
                t_vad_end = t_sung_end
            t_vad_end = max(t_start + 2.0, min(t_vad_end, t_next))

            stanza_spans[track_n].append(
                {
                    "stanza": int(x["stanza"]),
                    "repeat_of": None if x["repeat_of"] is None else int(x["repeat_of"]),
                    "start": round(t_start, 3),
                    "end_full": round(t_next, 3),
                    "end_capped": round(t_capped, 3),
                    "end_sung": round(t_sung_end, 3),
                    "end_vad": round(t_vad_end, 3),
                    "chorus": bool(x["repeat_of"] is not None or x["stanza"] in sources),
                    "instr_tail_s": round(max(0.0, t_next - t_vad_end), 2),
                }
            )

            f_seg = s_f0[m_lines]
            f_seg = f_seg[np.isfinite(f_seg)]
            sung_dur = float(m_lines.sum() * dt)
            full_dur = float(m_full.sum() * dt)
            vsec = float((m_lines & vad).sum() * dt)
            syl = sum(line_syl(ln) for ln in x["text"].split("\n"))
            blk = int(x["repeat_of"]) if x["repeat_of"] is not None else int(x["stanza"])

            rows.append(
                {
                    "n": track_n,
                    "title": title_canon,
                    "stanza": int(x["stanza"]),
                    "pos": round(x["stanza"] / max(nst - 1, 1), 4),
                    "repeat_of": x["repeat_of"],
                    "block": blk,
                    "chorus": bool(x["repeat_of"] is not None or x["stanza"] in sources),
                    "full_dur_s": round(full_dur, 2),
                    "sung_dur_s": round(sung_dur, 2),
                    "voiced_sec": round(vsec, 2),
                    "voiced_share_sung": round(vsec / sung_dur, 3) if sung_dur > 0 else np.nan,
                    "voiced_share_full": round(float((m_full & vad).sum() * dt) / full_dur, 3) if full_dur > 0 else np.nan,
                    "f0_med_midi": round(float(np.median(f_seg)), 2) if len(f_seg) >= 15 else np.nan,
                    "f0_p95_midi": round(float(np.percentile(f_seg, 95)), 2) if len(f_seg) >= 15 else np.nan,
                    "f0_p05_midi": round(float(np.percentile(f_seg, 5)), 2) if len(f_seg) >= 15 else np.nan,
                    "f0_range_midi": round(float(np.percentile(f_seg, 95) - np.percentile(f_seg, 5)), 2) if len(f_seg) >= 15 else np.nan,
                    "syl": int(syl),
                    "syl_per_voiced_sec": round(syl / vsec, 3) if vsec > 0.5 else np.nan,
                    "syl_per_sung_sec": round(syl / sung_dur, 3) if sung_dur > 0.5 else np.nan,
                }
            )

    df = pd.DataFrame(rows)
    df.to_csv(STORE_OUT / "stanza_vocal_features.csv", index=False)

    def block_perm_diff(d_in: pd.DataFrame, col: str, nperm: int = 10000) -> dict:
        d = d_in.dropna(subset=[col])
        songs = [g for _, g in d.groupby("n") if g["chorus"].any() and (~g["chorus"]).any()]

        def stat(labels):
            vals = []
            for g, lab in zip(songs, labels):
                c = g["block"].map(lab).astype(bool)
                if c.all() or (~c).all():
                    return np.nan
                vals.append(g[col][c].mean() - g[col][~c].mean())
            return float(np.mean(vals))

        obs_lab = [g.groupby("block")["chorus"].first().to_dict() for g in songs]
        obs = stat(obs_lab)
        null = []
        for _ in range(nperm):
            lab = []
            for l in obs_lab:
                ks = list(l)
                v = np.array(list(l.values()))
                RNG.shuffle(v)
                lab.append(dict(zip(ks, v)))
            null.append(stat(lab))
        null = np.asarray(null)
        null = null[np.isfinite(null)]
        per_song = {
            g["title"].iloc[0]: round(float(g[col][g["chorus"]].mean() - g[col][~g["chorus"]].mean()), 3)
            for g in songs
        }
        return {
            "obs": round(obs, 3),
            "p_greater": round(float(np.mean(null >= obs)), 4),
            "p_less": round(float(np.mean(null <= obs)), 4),
            "n_songs": len(songs),
            "per_song": per_song,
        }

    def resid_within(d_in: pd.DataFrame, y: str, x: str = "pos") -> pd.Series:
        r = pd.Series(np.nan, index=d_in.index)
        for _, g in d_in.groupby("n"):
            g = g.dropna(subset=[y])
            if len(g) < 3:
                continue
            b = np.polyfit(g[x], g[y], 1)
            r[g.index] = g[y] - np.polyval(b, g[x])
        return r

    sc = pd.read_csv(REPO_ROOT / "research/mana-angeles/agents/literary/out/emb_stanza_scores.csv")
    sc = sc[sc["tag"] == "ang"][["n", "stanza", "rel_perdida", "rel_deseo", "rel_naturaleza", "rel_sociedad"]]

    def sem_test(axis: str, ycol: str = "f0_med_midi", nperm: int = 10000) -> dict:
        d = df[df["repeat_of"].isna()].merge(sc, on=["n", "stanza"]).dropna(subset=[ycol]).copy()
        d["ry"] = resid_within(d, ycol)
        d["rx"] = resid_within(d, f"rel_{axis}")
        d = d.dropna(subset=["ry", "rx"])
        obs = float(stats.spearmanr(d["rx"], d["ry"]).statistic)
        null = []
        for _ in range(nperm):
            rx = d.groupby("n")["rx"].transform(lambda v: RNG.permutation(v.values))
            null.append(stats.spearmanr(rx, d["ry"]).statistic)
        null = np.asarray(null)
        per = {
            g["title"].iloc[0]: round(float(stats.spearmanr(g["rx"], g["ry"]).statistic), 3)
            for _, g in d.groupby("n")
            if len(g) >= 4
        }
        return {
            "rho": round(obs, 3),
            "p_greater": round(float(np.mean(null >= obs)), 4),
            "p_two_sided": round(float(np.mean(np.abs(null) >= abs(obs))), 4),
            "n_stanzas": int(len(d)),
            "per_song": per,
        }

    df_pos = df.copy()
    df_pos["f0_p95_resid_pos"] = resid_within(df_pos, "f0_p95_midi")
    pos_vs_p95 = {
        g["title"].iloc[0]: round(float(stats.spearmanr(g["pos"], g["f0_p95_midi"], nan_policy="omit").statistic), 3)
        for _, g in df.groupby("n")
    }

    # Global track vocal summary
    track_vocal = {}
    for track_n, title_canon, _ in TRACKS:
        d = mir_by_track[track_n]
        f = d["frame_f0_midi"]
        f = f[np.isfinite(f)]
        track_vocal[title_canon] = {
            "vad_share_track": round(float(d["frame_vad"].mean()), 3),
            "f0_median_midi": round(float(np.median(f)), 2),
            "f0_median_note": librosa.midi_to_note(float(np.median(f))),
            "f0_p95_midi": round(float(np.percentile(f, 95)), 2),
            "f0_p95_note": librosa.midi_to_note(float(np.percentile(f, 95))),
            "f0_p05_midi": round(float(np.percentile(f, 5)), 2),
            "f0_range_semitones": round(float(np.percentile(f, 95) - np.percentile(f, 5)), 2),
            "octave_fixes": d["octave_fixes"],
        }

    return {
        "track_vocal_summary": track_vocal,
        "stanza_spans": stanza_spans,
        "H_a_climax_p95_chorus_minus_verse": block_perm_diff(df, "f0_p95_midi"),
        "H_a_climax_p95_after_position": block_perm_diff(df_pos, "f0_p95_resid_pos"),
        "H_a_median_chorus_minus_verse": block_perm_diff(df, "f0_med_midi"),
        "dumb_predictor_pos_vs_p95": pos_vs_p95,
        "H_b_sem_perdida_f0_med": sem_test("perdida", "f0_med_midi"),
        "H_b_sem_deseo_f0_med": sem_test("deseo", "f0_med_midi"),
        "H_b_sem_perdida_f0_p95": sem_test("perdida", "f0_p95_midi"),
        "H_c_melisma_syl_per_voiced_sec": block_perm_diff(df, "syl_per_voiced_sec"),
        "H_c_melisma_syl_per_sung_sec": block_perm_diff(df, "syl_per_sung_sec"),
    }


def main():
    t0 = time.time()
    albums = json.loads((REPO_ROOT / "research/mana-angeles/albums.json").read_text())
    # Build full 12-track inventory table
    ang_meta = albums[ALBUM_TITLE]

    audit_rows = []
    mir_by_track = {}
    npz_payload = {}

    present_map = {n: (canon, file_stem) for n, canon, file_stem in TRACKS}

    for tr in ang_meta["tracks"]:
        n = int(tr["n"])
        row = {
            "track_num": n,
            "title": tr["title"],
            "catalog_1995_dur_s": tr["seconds"],
            "present_on_desktop": n in present_map,
            "present_in_cache": n in present_map,
        }
        if n in present_map:
            canon, stem = present_map[n]
            mp4_path = find_by_nfc_stem(DESKTOP_DIR, stem, ".mp4")
            wav_path = find_by_nfc_stem(SCRATCH_AUDIO, stem, ".wav")
            stem_dir = find_by_nfc_stem(CACHE_DIR / "stems/htdemucs", stem)
            vocals_path = stem_dir / "vocals.wav"

            print(f"[{n:2d}] Auditing + extracting MIR + vocal pYIN: {canon}...")
            row.update(probe_mp4_and_lufs(mp4_path))
            row.update(spectral_and_mastering_stats(wav_path))
            mir = extract_windowed_mir(wav_path, vocals_path)
            mir_by_track[n] = mir
            row["mir_tempo_bpm"] = round(mir["tempo_bpm"], 1)
            row["mir_rms_db_mean"] = round(float(mir["w_rms"].mean()), 2)
            row["mir_centroid_hz_mean"] = round(float(mir["w_cent"].mean()), 1)
            row["mir_h_minus_p_db_mean"] = round(float(mir["w_hmp"].mean()), 2)
            row["mir_onset_rate_mean"] = round(float(mir["w_onset"].mean()), 2)
            row["mir_chroma_entropy_mean"] = round(float(mir["w_chroma_ent"].mean()), 3)
            row["n_windows_5s_hop2_5s"] = int(len(mir["win_starts"]))

            # Store arrays in scratch npz
            prefix = f"t{n:02d}_"
            for k, v in mir.items():
                if isinstance(v, np.ndarray):
                    npz_payload[prefix + k] = v
        audit_rows.append(row)

    df_audit = pd.DataFrame(audit_rows)
    df_audit.to_csv(STORE_OUT / "album_audio_audit.csv", index=False)

    print("Running vocal hypotheses (completing voz analysis across all 5 tracks)...")
    voz_results = compute_voz_hypotheses(mir_by_track)

    np.savez_compressed(SCRATCH_OUT / "mir_features.npz", **npz_payload)
    out_json = {
        "generated_at_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "desktop_folder": str(DESKTOP_DIR),
        "n_album_tracks": len(ang_meta["tracks"]),
        "n_present": len(TRACKS),
        "n_missing": len(ang_meta["tracks"]) - len(TRACKS),
        "missing_tracks": [
            {"track_num": r["track_num"], "title": r["title"], "catalog_dur_s": r["catalog_1995_dur_s"]}
            for r in audit_rows
            if not r["present_on_desktop"]
        ],
        "audit_present": [r for r in audit_rows if r["present_on_desktop"]],
        "vocal_analysis": voz_results,
    }
    (STORE_OUT / "01_audit_and_vocal_results.json").write_text(
        json.dumps(out_json, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Done in {time.time() - t0:.1f}s")
    print("\n=== PRESENT TRACKS SUMMARY ===")
    cols = ["track_num", "title", "mp4_duration_s", "audio_bitrate_kbps", "integrated_lufs", "lra_lu", "true_peak_dbfs", "hf_16_20_vs_1_8khz_db", "spectral_bw_999pct_hz"]
    print(df_audit[df_audit["present_on_desktop"]][cols].to_string(index=False))
    print("\n=== VOCAL HYPOTHESES (ALL 5 SONGS) ===")
    for k in [
        "H_a_climax_p95_chorus_minus_verse",
        "H_a_climax_p95_after_position",
        "H_a_median_chorus_minus_verse",
        "H_b_sem_perdida_f0_med",
        "H_b_sem_deseo_f0_med",
        "H_c_melisma_syl_per_voiced_sec",
        "H_c_melisma_syl_per_sung_sec",
    ]:
        print(f"  {k}: {voz_results[k]}")


if __name__ == "__main__":
    main()

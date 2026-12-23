"""DSP/MIR validation of the audio time-series analysis (Cuando los ángeles lloran, 5 local tracks).

Reads private WAVs from .research-cache (never copied). Writes only derived numbers to agents/dsp/out/.
Sections: (1) tempo octave + stability, (2) key with several profiles + per-window confidence,
(3) structure: Foote (several kernels) / Laplacian (McFee & Ellis 2014) / ruptures vs lyric stanza starts,
(4) within-song arcs (onset density, H/P balance, loudness) with master-dependence flags.
Run:  .venv/bin/python agents/dsp/validate.py
"""
import json, re, unicodedata, sys
from pathlib import Path
import numpy as np, librosa, scipy.signal as sg, scipy.stats as st
import scipy.sparse.csgraph as csg
from scipy.ndimage import median_filter
from sklearn.cluster import KMeans
import ruptures as rpt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
CACHE = ROOT / '.research-cache/mana-angeles'
AUDIO = CACHE / 'audio'
OUT = HERE / 'out'; OUT.mkdir(exist_ok=True)
SR, HOP, FHOP = 22050, 512, 128          # FHOP: fine hop (5.8 ms) for beat timing
rng = np.random.default_rng(11)
NOTES = ['C', 'C#', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'Ab', 'A', 'Bb', 'B']
PROFILES = {
    'krumhansl': ([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88],
                  [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]),
    'temperley': ([5.0, 2.0, 3.5, 2.0, 4.5, 4.0, 2.0, 4.5, 2.0, 3.5, 1.5, 4.0],
                  [5.0, 2.0, 3.5, 4.5, 2.0, 4.0, 2.0, 4.5, 3.5, 2.0, 1.5, 4.0]),
    'albrecht_shanahan': ([0.238, 0.006, 0.111, 0.006, 0.137, 0.094, 0.016, 0.214, 0.009, 0.080, 0.008, 0.081],
                          [0.220, 0.006, 0.104, 0.123, 0.019, 0.103, 0.012, 0.214, 0.062, 0.022, 0.061, 0.052]),
}
norm = lambda s: re.sub(r'[^a-z ]', '', ''.join(c for c in unicodedata.normalize('NFKD', s.lower())
                                                   if not unicodedata.combining(c)))


def key_scores(c, prof):
    M, m = map(np.array, PROFILES[prof]); r = []
    for k in range(12):
        r.append((np.corrcoef(c, np.roll(M, k))[0, 1], f'{NOTES[k]} major'))
        r.append((np.corrcoef(c, np.roll(m, k))[0, 1], f'{NOTES[k]} minor'))
    r.sort(reverse=True); return r


def band_onset(S_mel, lo, hi):
    return librosa.onset.onset_strength(S=librosa.power_to_db(S_mel[lo:hi]), sr=SR, hop_length=FHOP)


def acf_peak_lag(x, fps, lo_s, hi_s):
    x = x - x.mean(); a = np.correlate(x, x, 'full')[len(x) - 1:]; a /= a[0]
    lo, hi = int(lo_s * fps), int(hi_s * fps)
    k = lo + np.argmax(a[lo:hi]); return k / fps, float(a[k])


def beat_stats(bt):
    ibi = np.diff(bt); n = len(bt)
    # global constant-tempo fit: residual = how far the performance wanders from a fixed grid
    idx = np.arange(n); p = np.polyfit(idx, bt, 1); res = bt - np.polyval(p, idx)
    # quadratic term = monotone drift (accelerando if period shrinks)
    q = np.polyfit(idx, bt, 2)
    # local tempo from 16-beat sliding linear fits (averages out frame quantisation)
    W = 16; loc_t, loc_bpm = [], []
    for i in range(0, n - W, 4):
        s = np.polyfit(idx[i:i + W], bt[i:i + W], 1)[0]; loc_bpm.append(60 / s); loc_t.append(bt[i + W // 2])
    loc_bpm = np.array(loc_bpm); loc_t = np.array(loc_t)
    slope = st.linregress(loc_t / 60, loc_bpm).slope if len(loc_t) > 3 else np.nan
    return {'bpm_global_fit': round(60 / p[0], 2), 'ibi_cv_raw': round(float(ibi.std() / ibi.mean()), 4),
            'ibi_cv_robust': round(float(st.median_abs_deviation(ibi, scale='normal') / np.median(ibi)), 4),
            'grid_residual_ms_rms': round(float(res.std() * 1000), 1),
            'grid_residual_ms_max': round(float(np.abs(res).max() * 1000), 1),
            'local16_bpm_p5_p50_p95': [round(float(x), 1) for x in np.percentile(loc_bpm, [5, 50, 95])],
            'local16_slope_bpm_per_min': round(float(slope), 3),
            'quad_period_change_ms_over_song': round(float(2 * q[0] * n * 1000), 2)}, loc_t, loc_bpm


def foote(S, L):
    g = np.outer(sg.windows.gaussian(2 * L, L / 2), sg.windows.gaussian(2 * L, L / 2))
    K = g * np.kron([[1, -1], [-1, 1]], np.ones((L, L)))
    Sp = np.pad(S, L, mode='constant')
    nov = np.array([np.sum(Sp[i:i + 2 * L, i:i + 2 * L] * K) for i in range(len(S))])
    nov[:L] = 0; nov[-L:] = 0  # zero-padding artefacts at the edges
    return (nov - nov.min()) / (np.ptp(nov) + 1e-9)


def laplacian_segments(Csync, Msync, k):
    """McFee & Ellis 2014, following the librosa gallery recipe."""
    R = librosa.segment.recurrence_matrix(Csync, width=3, mode='affinity', sym=True)
    Rf = librosa.segment.path_enhance(R, 15)
    path_d = np.sum(np.diff(Msync, axis=1) ** 2, axis=0); sigma = np.median(path_d)
    path_sim = np.exp(-path_d / sigma)
    R_path = np.diag(path_sim, 1) + np.diag(path_sim, -1)
    deg_path = np.sum(R_path, axis=1); deg_rec = np.sum(Rf, axis=1)
    mu = deg_path.dot(deg_path + deg_rec) / np.sum((deg_path + deg_rec) ** 2)
    A = mu * Rf + (1 - mu) * R_path
    Lap = csg.laplacian(A, normed=True)
    evals, evecs = np.linalg.eigh(Lap)
    evecs = median_filter(evecs, size=(9, 1))
    Cn = np.cumsum(evecs ** 2, axis=1) ** 0.5
    X = evecs[:, :k] / (Cn[:, k - 1:k] + 1e-9)
    lab = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(X)
    return np.flatnonzero(np.diff(lab)) + 1, lab


def hit_eval(bounds, stanzas, dur, tol=1.5, B=2000):
    """recall of stanza starts within ±tol; null = circular shift of the boundary set."""
    bounds = np.asarray(bounds); stz = np.asarray(stanzas)
    if len(bounds) == 0: return None
    def rec(b):
        return np.mean([np.min(np.abs(((b - s + dur / 2) % dur) - dur / 2)) <= tol for s in stz])
    obs = rec(bounds)
    null = np.array([rec((bounds + rng.uniform(0, dur)) % dur) for _ in range(B)])
    near = [((bounds - s + dur / 2) % dur - dur / 2)[np.argmin(np.abs((bounds - s + dur / 2) % dur - dur / 2))] for s in stz]
    return {'n_bounds': int(len(bounds)), 'recall': round(float(obs), 3), 'null_mean': round(float(null.mean()), 3),
            'p': round(float((np.sum(null >= obs) + 1) / (B + 1)), 4),
            'median_signed_offset_s': round(float(np.median(near)), 2)}


stanzas = json.loads((CACHE / 'stanzas.json').read_text())
results, curves = {}, {}
for wav in sorted(AUDIO.glob('*.wav')):
    name = wav.stem; print('==', name, flush=True)
    y, _ = librosa.load(wav, sr=SR, mono=True); dur = len(y) / SR
    yh, yp = librosa.effects.hpss(y)
    R = {'duration_s': round(dur, 1), 'tuning_cents': round(float(librosa.estimate_tuning(y=yh, sr=SR) * 100), 1)}

    # ---------- 1. TEMPO ----------
    fps = SR / FHOP
    oenv = librosa.onset.onset_strength(y=y, sr=SR, hop_length=FHOP)
    S_mel = librosa.feature.melspectrogram(y=yp, sr=SR, hop_length=FHOP, n_mels=64, fmax=8000)
    mel_f = librosa.mel_frequencies(66, fmax=8000)[1:-1]
    kick = band_onset(S_mel, 0, np.searchsorted(mel_f, 150))
    snare = band_onset(S_mel, np.searchsorted(mel_f, 150), np.searchsorted(mel_f, 2500))
    hat = band_onset(S_mel, np.searchsorted(mel_f, 5000), 64)
    tg = librosa.feature.tempogram(onset_envelope=oenv, sr=SR, hop_length=FHOP, win_length=1024)
    tfreq = librosa.tempo_frequencies(tg.shape[0], sr=SR, hop_length=FHOP)
    acg = tg.mean(1); ok = (tfreq > 50) & (tfreq < 220)
    pk, _ = sg.find_peaks(acg[ok]); cand = sorted([(acg[ok][i], tfreq[ok][i]) for i in pk], reverse=True)[:4]
    t_uniform = float(librosa.feature.tempo(onset_envelope=oenv, sr=SR, hop_length=FHOP, prior=None)[0])
    t_default = float(librosa.feature.tempo(onset_envelope=oenv, sr=SR, hop_length=FHOP)[0])
    plp = librosa.beat.plp(onset_envelope=oenv, sr=SR, hop_length=FHOP, tempo_min=50, tempo_max=220)
    plp_beats = np.flatnonzero(librosa.util.localmax(plp)); plp_bpm = 60 / np.median(np.diff(plp_beats) / fps)
    # drum-pattern periodicities (percussive part): snare backbeat lands on beats 2 and 4 -> period = 2 tactus beats
    s_lag, s_a = acf_peak_lag(snare, fps, 0.5, 2.0); k_lag, k_a = acf_peak_lag(kick, fps, 0.5, 2.0)
    h_lag, h_a = acf_peak_lag(hat, fps, 0.15, 0.8)
    R['tempo'] = {'librosa_tempo_lognormal_prior': round(t_default, 1),
                  'librosa_tempo_uniform_prior': round(t_uniform, 1), 'plp_median_bpm': round(float(plp_bpm), 1),
                  'tempogram_peaks_bpm(strength)': [(round(float(b), 1), round(float(a), 3)) for a, b in cand],
                  'snare_acf_lag_s': round(s_lag, 3), 'snare_acf': round(s_a, 3),
                  'kick_acf_lag_s': round(k_lag, 3), 'hat_acf_lag_s': round(h_lag, 3)}
    try:
        import essentia.standard as es
        y44 = es.MonoLoader(filename=str(wav), sampleRate=44100)()
        bpm_e, ticks, conf, est, _ = es.RhythmExtractor2013(method='multifeature')(y44)
        R['tempo']['essentia_multifeature_bpm'] = round(float(bpm_e), 1)
        R['tempo']['essentia_confidence(0-5.3)'] = round(float(conf), 2)
        keys_e = {}
        for prof in ['krumhansl', 'temperley', 'edma', 'bgate', 'shaath']:
            k_, s_, str_ = es.KeyExtractor(profileType=prof)(y44); keys_e[prof] = f'{k_} {s_} ({str_:.2f})'
        R['key_essentia'] = keys_e
    except Exception as e:
        ticks = None; R['tempo']['essentia_error'] = str(e)[:120]

    # beat tracks at fine hop, both octaves, loose tightness so drift is not hidden
    base = 60 / (s_lag / 2)  # backbeat-implied tactus
    tracks = {}
    octs = sorted({round(t_uniform, 1), round(t_uniform / 2, 1), round(t_uniform * 2, 1)})
    octs = [o for o in octs if 55 <= o <= 200]
    for o in octs:
        _, b = librosa.beat.beat_track(onset_envelope=oenv, sr=SR, hop_length=FHOP, start_bpm=o, tightness=30,
                                       units='time')
        tracks[o] = b
    # metrical evidence on each candidate grid: snare on even vs odd beats (backbeat strength)
    meter = {}
    for o, b in tracks.items():
        fr = np.clip((b * fps).astype(int), 0, len(snare) - 1)
        sv, kv = snare[fr], kick[fr]
        # backbeat contrast at lag-2 periodicity of the beat-sampled snare (strong alternation -> this grid is tactus)
        alt = lambda v: float(np.abs(np.mean(v[0::2]) - np.mean(v[1::2])) / (v.mean() + 1e-9))
        meter[o] = {'n_beats': int(len(b)), 'median_bpm': round(float(60 / np.median(np.diff(b))), 1),
                    'snare_even_odd_contrast': round(alt(sv), 3), 'kick_even_odd_contrast': round(alt(kv), 3),
                    'onset_on_beat/mid_beat': round(float(oenv[fr[:-1]].mean() /
                        (oenv[((fr[:-1] + fr[1:]) // 2)].mean() + 1e-9)), 2)}
    R['tempo']['octave_grids'] = meter
    R['tempo']['backbeat_implied_tactus_bpm'] = round(float(base), 1)
    curves[name] = {}
    stats = {}
    for o, b in tracks.items():
        s_, lt, lb = beat_stats(b); stats[o] = s_; curves[name][f'local_bpm_{o}'] = (lt, lb)
    if ticks is not None and len(ticks) > 20:
        s_, lt, lb = beat_stats(np.asarray(ticks)); stats['essentia_ticks'] = s_
    R['tempo_stability'] = stats

    # ---------- 2. KEY ----------
    C = librosa.feature.chroma_cqt(y=yh, sr=SR, hop_length=HOP)
    _, beats = librosa.beat.beat_track(onset_envelope=librosa.onset.onset_strength(y=y, sr=SR, hop_length=HOP),
                                       sr=SR, hop_length=HOP, units='frames')
    Cs = librosa.util.sync(C, beats, aggregate=np.median)
    bt = np.r_[0.0, librosa.frames_to_time(beats, sr=SR, hop_length=HOP)][:Cs.shape[1]]
    key = {}
    for prof in PROFILES:
        r = key_scores(C.mean(1), prof)
        # 20-s windows, hop 10 s
        win = []
        for t0 in np.arange(0, dur - 20, 10):
            m = (bt >= t0) & (bt < t0 + 20)
            if m.sum() > 8: win.append(key_scores(Cs[:, m].mean(1), prof)[0][1])
        # bootstrap over 8-beat blocks
        nb = Cs.shape[1] // 8; blocks = Cs[:, :nb * 8].reshape(12, nb, 8).mean(2)
        boot = [key_scores(blocks[:, rng.integers(0, nb, nb)].mean(1), prof)[0][1] for _ in range(300)]
        vals, cnt = np.unique(win, return_counts=True)
        key[prof] = {'global': r[0][1], 'r': round(float(r[0][0]), 3), 'runner_up': r[1][1],
                     'margin': round(float(r[0][0] - r[1][0]), 3),
                     'bootstrap_support': round(boot.count(r[0][1]) / len(boot), 3),
                     'window_share_global': round(win.count(r[0][1]) / max(1, len(win)), 3),
                     'windows_top3': sorted(zip(cnt.tolist(), vals.tolist()), reverse=True)[:3]}
    key['window_sequence_krumhansl'] = [key_scores(Cs[:, (bt >= t0) & (bt < t0 + 20)].mean(1), 'krumhansl')[0][1]
                                        for t0 in np.arange(0, dur - 20, 20) if ((bt >= t0) & (bt < t0 + 20)).sum() > 8]
    key['pitch_class_share_top5'] = [(NOTES[i], round(float(C.mean(1)[i] / C.mean(1).sum()), 3))
                                     for i in np.argsort(-C.mean(1))[:5]]
    R['key'] = key

    # ---------- 3. STRUCTURE ----------
    mf = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=20, hop_length=HOP)
    Ms = librosa.util.sync(mf, beats); Ms = Ms[:, :Cs.shape[1]]
    feat = np.vstack([librosa.util.normalize(Ms[1:13], axis=0), librosa.util.normalize(Cs, axis=0)])
    Fz = (feat - feat.mean(1, keepdims=True)) / (feat.std(1, keepdims=True) + 1e-9)
    Fz /= np.linalg.norm(Fz, axis=0, keepdims=True) + 1e-9
    SSM = Fz.T @ Fz
    stz = sorted([r['start'] for r in stanzas if r['album'].startswith('Cuando') and norm(r['title']) == norm(name)])
    stz = [s for s in stz if s < dur]
    beat_s = np.median(np.diff(bt[1:]))
    seg = {}
    for L in [8, 16, 32, 48]:
        nov = foote(SSM, L)
        for prom in [0.1, 0.2, 0.3]:
            p, _ = sg.find_peaks(nov, distance=L, prominence=prom)
            seg[f'foote_L{L}_prom{prom}'] = bt[p]
    # Laplacian on beat-synced CQT + MFCC (computed once)
    CQ = librosa.amplitude_to_db(np.abs(librosa.cqt(y=y, sr=SR, hop_length=HOP, bins_per_octave=36, n_bins=252)),
                                 ref=np.max)
    CQs = librosa.util.sync(CQ, beats)[:, :Cs.shape[1]]
    lap_labels = {}
    for k in [3, 4, 5, 6, 8]:
        b, lab = laplacian_segments(CQs, Ms, k)
        # drop boundaries that create segments shorter than 4 beats (label flicker)
        keep = [x for i, x in enumerate(b) if (i == 0 or x - b[i - 1] >= 4)]
        seg[f'laplacian_k{k}'] = bt[keep]; lap_labels[k] = lab
    for pen in [5, 10, 20]:
        algo = rpt.KernelCPD(kernel='rbf', min_size=8).fit(Fz.T)
        bk = algo.predict(pen=pen)[:-1]; seg[f'ruptures_rbf_pen{pen}'] = bt[bk]
    seg = {k: v[(v > 2) & (v < dur - 2)] for k, v in seg.items()}
    ev = {k: hit_eval(v, stz, dur) for k, v in seg.items()}
    ev3 = {k: hit_eval(v, stz, dur, tol=3.0, B=1000) for k, v in seg.items()}
    R['structure'] = {'n_stanzas': len(stz), 'stanza_starts': [round(s, 1) for s in stz],
                      'eval_tol1.5': ev, 'eval_tol3': ev3,
                      'boundaries': {k: [round(float(x), 1) for x in v] for k, v in seg.items()
                                     if k in ('foote_L32_prom0.2', 'foote_L16_prom0.1', 'laplacian_k4',
                                              'laplacian_k5', 'ruptures_rbf_pen10')},
                      'laplacian_k4_labels_by_stanza': [int(lap_labels[4][np.searchsorted(bt, s + 1.0) - 1])
                                                        for s in stz]}

    # ---------- 4. ARCS ----------
    rms = librosa.feature.rms(y=y, hop_length=HOP)[0]
    rh = librosa.feature.rms(y=yh, hop_length=HOP)[0]; rp = librosa.feature.rms(y=yp, hop_length=HOP)[0]
    on_p = librosa.onset.onset_detect(y=yp, sr=SR, hop_length=HOP, units='time')
    t_fr = librosa.frames_to_time(np.arange(len(rms)), sr=SR, hop_length=HOP)
    W = 10.0; grid = np.arange(0, dur, W)
    arc = {'t': grid.tolist(),
           'rms_db': [float(20 * np.log10(np.sqrt(np.mean(rms[(t_fr >= g) & (t_fr < g + W)] ** 2)) + 1e-9)) for g in grid],
           'onsets_per_s': [float(np.sum((on_p >= g) & (on_p < g + W)) / W) for g in grid],
           'h_minus_p_db': [float(10 * np.log10(np.sum(rh[(t_fr >= g) & (t_fr < g + W)] ** 2) /
                                                (np.sum(rp[(t_fr >= g) & (t_fr < g + W)] ** 2) + 1e-12))) for g in grid]}
    body = (grid >= 10) & (grid <= dur - 20)  # drop fade-in / fade-out windows
    def arc_stats(v):
        v = np.array(v)[body]; g = grid[body]
        thirds = np.array_split(v, 3)
        return {'spearman_time': round(float(st.spearmanr(g, v).statistic), 2),
                'argmax_frac': round(float(g[np.argmax(v)] / dur), 2),
                'thirds_mean': [round(float(np.mean(x)), 2) for x in thirds],
                'range_p10_p90': round(float(np.ptp(np.percentile(v, [10, 90]))), 2)}
    R['arcs'] = {k: arc_stats(arc[k]) for k in ('rms_db', 'onsets_per_s', 'h_minus_p_db')}
    R['arcs']['rms_vs_onsets_spearman'] = round(float(st.spearmanr(np.array(arc['rms_db'])[body],
                                                                   np.array(arc['onsets_per_s'])[body]).statistic), 2)
    # crest factor & short-term dynamics: master-dependent, reported only as a flag
    R['master_dependent'] = {'crest_db_median': round(float(np.median(20 * np.log10(
        np.array([np.abs(y[i:i + SR]).max() / (np.sqrt(np.mean(y[i:i + SR] ** 2)) + 1e-9)
                  for i in range(0, len(y) - SR, SR)])))), 2)}
    curves[name]['arc'] = arc
    results[name] = R
    json.dump(results, open(OUT / 'validation.json', 'w'), ensure_ascii=False, indent=1, default=str)

np.save(OUT / 'curves.npy', curves, allow_pickle=True)
print('done')

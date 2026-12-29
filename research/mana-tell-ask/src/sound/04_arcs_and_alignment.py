"""04_arcs_and_alignment.py
Análisis unificado de:
  1. Geometría de arcos sonoros internos (MIR clásico, f0 vocal, CLAP, MERT L1..L12; mezcla vs no_vocals)
     y comparación con arcos líricos (OpenAI text-embedding-3-large).
  2. Validación de sondeos audio-texto de CLAP contra observables DSP y contraste inglés vs español.
  3. Trampa del "predictor tonto de posición" en novedad acumulada vs novedad local de Foote.
  4. Malla completa Mantel sonido x letra por estrofa:
     - 12+ representaciones (MFCC, Chroma bloque, Chroma diagonal, Mix bloque, f0 vocal, CLAP mix/nv, MERT L2/L6/L11 mix/nv + perfil completo L1..L12)
     - 3 conjuntos de pares (ALL, NOREP, UNIQ) -> cuantifica inflación por repetición
     - 3 definiciones de tramo (full, capped 30s, trimmed VAD vocal)
     - 3 modelos nulos (rotación circular temporal, permutación por bloques de copias, Mantel ingenuo)
     - Combinación Stouffer y cuantificación de fuga vocal (mix - no_vocals)
  5. Acople continuo de curvas (distancia al inicio y ejes semánticos controlando posición).
  6. Espacio entre canciones (5x5 exacto, 120 permutaciones) + potencia estadística, MDE, N_eff y auditoría de H1-H4.

No guarda audio ni letras completas en el repositorio ni en el Agent Store.
"""
from __future__ import annotations

import json
import math
import pathlib
import time
import warnings

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

REPO_ROOT = pathlib.Path(__file__).resolve().parents[4]
SCRATCH_OUT = REPO_ROOT / "research/mana-tell-ask/private/sound/out"
CACHE_DIR = REPO_ROOT / ".research-cache/mana-angeles"
STORE_OUT = pathlib.Path(__file__).resolve().parent

ALBUM_TITLE = "Cuando los ángeles lloran"
TRACKS = [
    (1, "Como un Perro Enloquecido"),
    (2, "Selva Negra"),
    (3, "Hundido en un Rincón"),
    (4, "El Reloj Cucú"),
    (9, "Déjame Entrar"),
]
RNG = np.random.default_rng(20261229)
N_PERM = 2999


def l2norm(x: np.ndarray, axis: int = -1) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=axis, keepdims=True) + 1e-12)


def zscore_cols(X: np.ndarray) -> np.ndarray:
    mu = X.mean(axis=0, keepdims=True)
    sd = X.std(axis=0, keepdims=True) + 1e-9
    return (X - mu) / sd


def cosine_sim_matrix(X: np.ndarray, center: bool = False) -> np.ndarray:
    Y = X - X.mean(axis=0, keepdims=True) if center else X
    Yn = l2norm(Y, axis=1)
    return np.clip(Yn @ Yn.T, -1.0, 1.0)


def overlap_pool_windows(
    win_feats: np.ndarray,
    win_starts: np.ndarray,
    win_len: float,
    spans: list[tuple[float, float]],
    center_track: bool = True,
) -> np.ndarray:
    """Pool fixed-duration sliding windows onto variable-length stanza spans weighted by exact temporal overlap.
    Guarantees zero batch-padding / variable-duration artifacts in neural embeddings (CLAP/MERT)."""
    wf = win_feats - win_feats.mean(axis=0, keepdims=True) if center_track else win_feats
    ws = win_starts[: len(wf)]
    we = ws + win_len
    out = np.empty((len(spans), wf.shape[1]), dtype=np.float64)
    for i, (s0, s1) in enumerate(spans):
        ov = np.maximum(0.0, np.minimum(we, s1) - np.maximum(ws, s0))
        tot = float(ov.sum())
        if tot <= 1e-6:
            k = int(np.argmin(np.abs(0.5 * (ws + we) - 0.5 * (s0 + s1))))
            out[i] = wf[k]
        else:
            out[i] = (wf * ov[:, None]).sum(axis=0) / tot
    return out


def diag_aligned_ssm(frame_feats: np.ndarray, frame_times: np.ndarray, spans: list[tuple[float, float]], max_lag: int = 8) -> np.ndarray:
    """Compute sequence-aligned (diagonal) similarity between every pair of stanza spans on frame features.
    Resamples each stanza's feature sequence to 32 evenly spaced steps and takes max mean cosine across small lags,
    directly testing the block-average vs sequence-aligned chroma effect (selva_metric.json)."""
    M = len(spans)
    L_grid = 32
    seqs = []
    for t0, t1 in spans:
        m = (frame_times >= t0) & (frame_times < t1)
        F = frame_feats[m]
        if len(F) < 2:
            F = np.repeat(frame_feats[max(0, np.searchsorted(frame_times, t0) - 1) : np.searchsorted(frame_times, t0) + 1], 2, axis=0)
        idx = np.linspace(0, len(F) - 1, L_grid).astype(int)
        seqs.append(l2norm(F[idx], axis=1))
    S = np.eye(M, dtype=np.float64)
    for i in range(M):
        for j in range(i + 1, M):
            C = seqs[i] @ seqs[j].T  # (L, L)
            # Best diagonal around main diagonal (allows small phase offset)
            best = float(np.mean(np.diag(C, 0)))
            for k in range(-max_lag, max_lag + 1):
                d = np.diag(C, k)
                if len(d) >= L_grid // 2:
                    val = float(np.mean(d))
                    if val > best:
                        best = val
            S[i, j] = S[j, i] = best
    return S


def block_mean_ssm(frame_feats: np.ndarray, frame_times: np.ndarray, spans: list[tuple[float, float]], center: bool = False) -> np.ndarray:
    """Exact beat/frame block-mean SSM (matches repo's text_audio_alignment.py behavior)."""
    # Downsample frames to ~0.5 s blocks (~11 frames @ 23ms) for speed & beat-like resolution
    step = 20
    F = frame_feats[::step]
    ft = frame_times[::step]
    if center:
        F = zscore_cols(F)
    Fn = l2norm(F, axis=1)
    bigS = Fn @ Fn.T
    M = len(spans)
    idx_list = []
    for t0, t1 in spans:
        ix = np.where((ft >= t0) & (ft < t1))[0]
        if len(ix) == 0:
            ix = np.array([min(len(ft) - 1, int(np.searchsorted(ft, t0)))])
        idx_list.append(ix)
    S = np.eye(M, dtype=np.float64)
    for i in range(M):
        for j in range(i + 1, M):
            val = float(bigS[np.ix_(idx_list[i], idx_list[j])].mean())
            S[i, j] = S[j, i] = val
    return S


def load_lyric_embeddings_per_track() -> dict[int, dict]:
    """Load OpenAI stanza embeddings (read-only) and map every stanza including exact repeat_of copies."""
    stanzas_all = json.loads((CACHE_DIR / "stanzas.json").read_text())
    emb_idx = json.loads((CACHE_DIR / "stanza_emb_index.json").read_text())
    emb_mat = np.load(CACHE_DIR / "stanza_emb.npy")

    key_to_row = {(e["album"], int(e["n"]), int(e["stanza"])): i for i, e in enumerate(emb_idx)}

    out = {}
    for n, title in TRACKS:
        ss = sorted([s for s in stanzas_all if s["album"] == ALBUM_TITLE and int(s["n"]) == n], key=lambda s: int(s["stanza"]))
        M = len(ss)
        E = np.zeros((M, emb_mat.shape[1]), dtype=np.float32)
        blocks = []
        is_repeat = []
        for i, s in enumerate(ss):
            src = int(s["stanza"]) if s["repeat_of"] is None else int(s["repeat_of"])
            E[i] = emb_mat[key_to_row[(ALBUM_TITLE, n, src)]]
            blocks.append(src)
            is_repeat.append(s["repeat_of"] is not None)
        E = l2norm(E, axis=1)
        out[n] = {
            "title": title,
            "emb": E,
            "blocks": np.asarray(blocks, dtype=int),
            "is_repeat": np.asarray(is_repeat, dtype=bool),
            "starts": np.asarray([float(s["start"]) for s in ss], dtype=float),
        }
    return out


def load_neural_data() -> dict[str, np.ndarray]:
    comb = SCRATCH_OUT / "neural_embeddings.npz"
    if comb.exists():
        return dict(np.load(comb))
    d = {}
    d.update(dict(np.load(SCRATCH_OUT / "clap_embeddings.npz")))
    d.update(dict(np.load(SCRATCH_OUT / "mert_embeddings.npz")))
    return d


def arc_geometry(X: np.ndarray, center: bool = False) -> dict:
    """Compute trajectory geometry matching agents/narrativa: path length L, net displacement D,
    return ratio R_n = D_end / mean_pairwise_dist, straightness S = D/L, participation ratio PR,
    and monotonic opening-distance trend rho(d(t,0), t)."""
    Y = X - X.mean(axis=0, keepdims=True) if center else X
    Yn = l2norm(Y, axis=1)
    T = len(Yn)
    # Cosine distances
    sim = np.clip(Yn @ Yn.T, -1.0, 1.0)
    dist = 1.0 - sim
    steps = np.array([dist[i, i + 1] for i in range(T - 1)])
    L = float(steps.sum())
    D = float(dist[0, -1])
    iu = np.triu_indices(T, k=1)
    mean_d = float(dist[iu].mean() + 1e-12)
    Rn = float(D / mean_d)
    S = float(D / (L + 1e-12))

    # Participation ratio of covariance eigenvalues (intrinsic dimensionality)
    Yc = Yn - Yn.mean(axis=0, keepdims=True)
    sv = np.linalg.svd(Yc, compute_uv=False)
    lam = sv**2
    PR = float((lam.sum() ** 2) / (np.sum(lam**2) + 1e-12))

    # Distance from opening curve
    d_open = dist[0, :]
    rho_open = float(stats.spearmanr(np.arange(1, T), d_open[1:]).statistic) if T > 3 else np.nan
    # Thirds mean distance from opening
    t3 = np.array_split(d_open, 3)
    thirds = [round(float(a.mean()), 4) for a in t3]

    # Lag-1 autocorrelation along PC1 & effective sample size (Bartlett)
    u, _, _ = np.linalg.svd(Yc, full_matrices=False)
    pc1 = u[:, 0]
    acfs = []
    pc1_c = pc1 - pc1.mean()
    denom = float(np.dot(pc1_c, pc1_c) + 1e-12)
    for k in range(1, min(15, T // 3)):
        r = float(np.dot(pc1_c[:-k], pc1_c[k:]) / denom)
        if r <= 0:
            break
        acfs.append(r)
    n_eff = float(T / (1.0 + 2.0 * sum(acfs)))
    lag1 = float(np.dot(pc1_c[:-1], pc1_c[1:]) / denom) if T > 2 else 0.0

    return {
        "T": int(T),
        "L": round(L, 4),
        "D": round(D, 4),
        "R_n": round(Rn, 4),
        "S": round(S, 4),
        "PR": round(PR, 3),
        "rho_open_time": round(rho_open, 4),
        "thirds_d_open": thirds,
        "pc1_lag1_acf": round(lag1, 4),
        "n_eff_bartlett": round(n_eff, 1),
    }


def foote_novelty(S: np.ndarray, L: int = 4) -> np.ndarray:
    """Checkerboard kernel novelty along the diagonal of an SSM S (T x T)."""
    T = S.shape[0]
    # Gaussian-tapered checkerboard kernel of size 2L x 2L
    g = np.linspace(-1, 1, 2 * L)
    gx, gy = np.meshgrid(g, g)
    gauss = np.exp(-2.0 * (gx**2 + gy**2))
    ker = np.ones((2 * L, 2 * L))
    ker[:L, L:] = -1.0
    ker[L:, :L] = -1.0
    ker *= gauss
    nov = np.full(T, np.nan, dtype=float)
    for i in range(L, T - L):
        patch = S[i - L : i + L, i - L : i + L]
        nov[i] = float(np.sum(patch * ker))
    return nov


def cumulative_novelty(S: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Cumulative novelty: (1 - max previous sim) and (1 - mean previous sim)."""
    T = S.shape[0]
    nov_max = np.full(T, np.nan, dtype=float)
    nov_mean = np.full(T, np.nan, dtype=float)
    for i in range(1, T):
        prev = S[i, :i]
        nov_max[i] = 1.0 - float(np.max(prev))
        nov_mean[i] = 1.0 - float(np.mean(prev))
    return nov_max, nov_mean


def mantel_three_nulls(
    S_text: np.ndarray,
    S_audio: np.ndarray,
    blocks: np.ndarray,
    pair_mode: str,
    win_feats: np.ndarray | None = None,
    win_starts: np.ndarray | None = None,
    win_len: float = 5.0,
    spans: list[tuple[float, float]] | None = None,
    center_audio: bool = False,
    diag_frames: tuple[np.ndarray, np.ndarray] | None = None,
    n_perm: int = N_PERM,
) -> dict:
    """Compute Spearman Mantel rho between S_text and S_audio under 3 null models:
      1. circshift: exact apples-to-apples circular rotation of audio time grid (>= 10 s),
         using overlap-weighted fixed windows OR frame-level sequence-aligned diagonal chroma.
      2. block_perm: permutes unique stanza block identities keeping exact chorus copies bound together.
      3. naive_mantel: standard row/column permutation treating all stanzas as independent (diagnostic contrast!).
    """
    M = len(blocks)
    iu_i, iu_j = np.triu_indices(M, k=1)

    if pair_mode == "ALL":
        mask = np.ones(len(iu_i), dtype=bool)
    elif pair_mode == "NOREP":
        mask = blocks[iu_i] != blocks[iu_j]
    elif pair_mode == "UNIQ":
        first_idx = []
        seen = set()
        for k, b in enumerate(blocks):
            if b not in seen:
                seen.add(b)
                first_idx.append(k)
        first_idx = np.asarray(first_idx)
        S_text = S_text[np.ix_(first_idx, first_idx)]
        S_audio = S_audio[np.ix_(first_idx, first_idx)]
        blocks = blocks[first_idx]
        if spans is not None:
            spans = [spans[k] for k in first_idx]
        M = len(blocks)
        iu_i, iu_j = np.triu_indices(M, k=1)
        mask = np.ones(len(iu_i), dtype=bool)
    else:
        raise ValueError(pair_mode)

    x = S_text[iu_i[mask], iu_j[mask]]
    y = S_audio[iu_i[mask], iu_j[mask]]
    if np.std(x) < 1e-12 or np.std(y) < 1e-12 or len(x) < 5:
        return {"rho": np.nan, "rho_win": np.nan, "n_pairs": int(len(x)), "p_circ_up": np.nan, "p_circ_low": np.nan, "circ_ci95": None, "p_block_up": np.nan, "p_naive_up": np.nan}

    obs = float(stats.spearmanr(x, y).statistic)
    rx = stats.rankdata(x)
    rx = rx - rx.mean()
    rx_norm = float(np.linalg.norm(rx) + 1e-12)

    def fast_spearman(y_vec: np.ndarray) -> float:
        ry = stats.rankdata(y_vec)
        ry = ry - ry.mean()
        return float(np.dot(rx, ry) / (rx_norm * (np.linalg.norm(ry) + 1e-12)))

    # 1. Exact apples-to-apples circular time-shift null (>= 10 s offset)
    p_circ_up = np.nan
    p_circ_low = np.nan
    circ_ci = [np.nan, np.nan]
    obs_win = obs
    if diag_frames is not None and spans is not None:
        # Exact frame-level circular time shift for sequence-aligned diagonal chroma!
        f_mat, f_t = diag_frames
        step = 4  # ~93 ms frames
        F_sub = f_mat[::step]
        ft_sub = f_t[::step]
        nf = len(ft_sub)
        dt = float(ft_sub[1] - ft_sub[0]) if nf > 1 else 0.093
        min_sh = max(1, int(round(10.0 / dt)))
        shifts = np.unique(np.linspace(min_sh, nf - min_sh, 96).astype(int))
        obs_sub = fast_spearman(diag_aligned_ssm(F_sub, ft_sub, spans)[iu_i[mask], iu_j[mask]])
        null_circ = np.empty(len(shifts), dtype=float)
        for k_sh, sh in enumerate(shifts):
            Sr = diag_aligned_ssm(np.roll(F_sub, int(sh), axis=0), ft_sub, spans)
            null_circ[k_sh] = fast_spearman(Sr[iu_i[mask], iu_j[mask]])
        obs_win = obs_sub
        p_circ_up = float((np.sum(null_circ >= obs_sub) + 1) / (len(null_circ) + 1))
        p_circ_low = float((np.sum(null_circ <= obs_sub) + 1) / (len(null_circ) + 1))
        circ_ci = [round(float(np.percentile(null_circ, 2.5)), 4), round(float(np.percentile(null_circ, 97.5)), 4)]
    elif win_feats is not None and win_starts is not None and spans is not None:
        nw = len(win_feats)
        min_shift = 4  # >= 10 s (hop = 2.5 s)
        shifts = np.arange(min_shift, nw - min_shift)
        wf = win_feats - win_feats.mean(axis=0, keepdims=True) if center_audio else win_feats
        ws = win_starts[:nw]
        we = ws + win_len
        W_ov = np.zeros((M, nw), dtype=np.float64)
        for i_sp, (s0, s1) in enumerate(spans):
            ov = np.maximum(0.0, np.minimum(we, s1) - np.maximum(ws, s0))
            tot = float(ov.sum())
            if tot <= 1e-6:
                W_ov[i_sp, int(np.argmin(np.abs(0.5 * (ws + we) - 0.5 * (s0 + s1))))] = 1.0
            else:
                W_ov[i_sp] = ov / tot
        S_aud_win = cosine_sim_matrix(W_ov @ wf, center=False)
        obs_win = fast_spearman(S_aud_win[iu_i[mask], iu_j[mask]])
        null_circ = np.empty(len(shifts), dtype=float)
        for k_sh, sh in enumerate(shifts):
            Sr = cosine_sim_matrix(W_ov @ np.roll(wf, int(sh), axis=0), center=False)
            null_circ[k_sh] = fast_spearman(Sr[iu_i[mask], iu_j[mask]])
        p_circ_up = float((np.sum(null_circ >= obs_win) + 1) / (len(null_circ) + 1))
        p_circ_low = float((np.sum(null_circ <= obs_win) + 1) / (len(null_circ) + 1))
        circ_ci = [round(float(np.percentile(null_circ, 2.5)), 4), round(float(np.percentile(null_circ, 97.5)), 4)]

    # 2. Block-permutation null (permutes unique blocks keeping chorus copies locked together)
    uniq_blocks = np.unique(blocks)
    block_to_indices = [np.where(blocks == b)[0] for b in uniq_blocks]
    n_b = len(uniq_blocks)
    rep_idx = np.array([ix[0] for ix in block_to_indices])
    S_text_blk = S_text[np.ix_(rep_idx, rep_idx)]
    blk_pos = np.searchsorted(uniq_blocks, blocks)
    bi = blk_pos[iu_i[mask]]
    bj = blk_pos[iu_j[mask]]

    ry = stats.rankdata(y)
    ry = ry - ry.mean()
    ry_norm = float(np.linalg.norm(ry) + 1e-12)

    null_blk = np.empty(n_perm, dtype=float)
    for k in range(n_perm):
        perm = RNG.permutation(n_b)
        xp = S_text_blk[perm[bi], perm[bj]]
        rxp = stats.rankdata(xp)
        rxp = rxp - rxp.mean()
        null_blk[k] = float(np.dot(rxp, ry) / ((np.linalg.norm(rxp) + 1e-12) * ry_norm))
    p_blk_up = float((np.sum(null_blk >= obs) + 1) / (n_perm + 1))

    # 3. Naive Mantel row/column permutation (treats all M stanzas as exchangeable — ignores copy structure!)
    null_naive = np.empty(n_perm, dtype=float)
    for k in range(n_perm):
        perm = RNG.permutation(M)
        S_p = S_audio[np.ix_(perm, perm)]
        yp = S_p[iu_i[mask], iu_j[mask]]
        ryp = stats.rankdata(yp)
        ryp = ryp - ryp.mean()
        null_naive[k] = float(np.dot(rx, ryp) / (rx_norm * (np.linalg.norm(ryp) + 1e-12)))
    p_naive_up = float((np.sum(null_naive >= obs) + 1) / (n_perm + 1))

    return {
        "rho": round(obs, 4),
        "rho_win": round(obs_win, 4),
        "n_pairs": int(len(x)),
        "p_circ_up": round(p_circ_up, 4) if np.isfinite(p_circ_up) else None,
        "p_circ_low": round(p_circ_low, 4) if np.isfinite(p_circ_low) else None,
        "circ_ci95": circ_ci if np.isfinite(p_circ_up) else None,
        "p_block_up": round(p_blk_up, 4),
        "p_naive_up": round(p_naive_up, 4),
    }


def stouffer_z(p_list: list[float]) -> dict:
    ps = [float(np.clip(p, 1e-6, 1.0 - 1e-6)) for p in p_list if p is not None and np.isfinite(p)]
    if not ps:
        return {"z": None, "p_up": None, "k": 0}
    zs = [stats.norm.isf(p) for p in ps]
    z_comb = float(np.sum(zs) / math.sqrt(len(zs)))
    p_comb = float(stats.norm.sf(z_comb))
    return {"z": round(z_comb, 3), "p_up": round(p_comb, 5), "k": len(ps)}


def exact_5x5_mantel(A: np.ndarray, B: np.ndarray) -> dict:
    """Exact permutation test across all 5! = 120 permutations for a 5x5 similarity matrix."""
    import itertools
    iu = np.triu_indices(5, k=1)
    x = A[iu]
    y = B[iu]
    obs = float(stats.spearmanr(x, y).statistic)
    null = []
    for perm in itertools.permutations(range(5)):
        p = np.asarray(perm)
        Bp = B[np.ix_(p, p)]
        null.append(float(stats.spearmanr(x, Bp[iu]).statistic))
    null = np.asarray(null)
    return {
        "spearman_rho": round(obs, 4),
        "p_exact_up": round(float(np.mean(null >= obs - 1e-12)), 4),
        "p_exact_two_sided": round(float(np.mean(np.abs(null) >= abs(obs) - 1e-12)), 4),
        "n_pairs": 10,
        "n_perms": 120,
    }


def main():
    t0_start = time.time()
    print("Loading MIR, neural embeddings, and lyric embeddings...", flush=True)
    mir = dict(np.load(SCRATCH_OUT / "mir_features.npz"))
    neu = load_neural_data()
    lyr = load_lyric_embeddings_per_track()
    audit_json = json.loads((STORE_OUT / "01_audit_and_vocal_results.json").read_text())
    stanza_spans_map = audit_json["vocal_analysis"]["stanza_spans"]
    stanza_vocal_df = pd.read_csv(STORE_OUT / "stanza_vocal_features.csv")
    sem_df = pd.read_csv(REPO_ROOT / "research/mana-angeles/agents/literary/out/emb_stanza_scores.csv")
    sem_df = sem_df[sem_df["tag"] == "ang"]

    # =========================================================================
    # 1. WITHIN-SONG ARC GEOMETRY + CLAP PROBE VALIDATION + VOCAL/INSTR CONTRAST
    # =========================================================================
    print("1) Computing within-song arc geometry, CLAP validation, and novelty-position trap...", flush=True)
    arcs_summary = {}
    clap_validation = {}
    novelty_position_rows = []
    vocal_instr_contrast = {}

    clap_axes = {k.replace("clap_axis_", ""): neu[k] for k in neu if k.startswith("clap_axis_")}

    for n, title in TRACKS:
        p = f"t{n:02d}_"
        wc = mir[p + "win_centers"]
        # Build classic MIR multi-feature vector (standardized per song)
        w_mir_all = zscore_cols(
            np.column_stack(
                [
                    mir[p + "w_rms"],
                    mir[p + "w_cent"],
                    mir[p + "w_hmp"],
                    mir[p + "w_onset"],
                    mir[p + "w_mfcc"],
                    mir[p + "w_chroma"],
                ]
            )
        )
        w_mfcc = zscore_cols(mir[p + "w_mfcc"])
        w_chroma = mir[p + "w_chroma"]
        w_clap_mix = neu[p + "clap_w_mix"]
        w_clap_nv = neu[p + "clap_w_nv"]
        w_mert_mix = neu[p + "mert_w_mix"]  # (W, 12, 768)
        w_mert_nv = neu[p + "mert_w_nv"]

        # Ensure exact same window count
        nw = min(len(wc), len(w_clap_mix), len(w_mert_mix))
        wc = wc[:nw]
        w_mir_all, w_mfcc, w_chroma = w_mir_all[:nw], w_mfcc[:nw], w_chroma[:nw]
        w_clap_mix, w_clap_nv = w_clap_mix[:nw], w_clap_nv[:nw]
        w_mert_mix, w_mert_nv = w_mert_mix[:nw], w_mert_nv[:nw]
        w_vad = mir[p + "w_vad"][:nw]
        w_vrms = mir[p + "w_vrms"][:nw]
        w_rms = mir[p + "w_rms"][:nw]
        w_cent = mir[p + "w_cent"][:nw]
        w_hmp = mir[p + "w_hmp"][:nw]
        w_onset = mir[p + "w_onset"][:nw]

        # Arc geometry across representations
        arcs_summary[title] = {
            "lyrics_all": arc_geometry(lyr[n]["emb"], center=False),
            "mir_combined": arc_geometry(w_mir_all, center=True),
            "mir_mfcc": arc_geometry(w_mfcc, center=True),
            "mir_chroma": arc_geometry(w_chroma, center=False),
            "clap_mix": arc_geometry(w_clap_mix, center=True),
            "clap_nv": arc_geometry(w_clap_nv, center=True),
            "mert_L2_mix": arc_geometry(w_mert_mix[:, 1, :], center=True),
            "mert_L6_mix": arc_geometry(w_mert_mix[:, 5, :], center=True),
            "mert_L11_mix": arc_geometry(w_mert_mix[:, 10, :], center=True),
            "mert_L6_nv": arc_geometry(w_mert_nv[:, 5, :], center=True),
            "mert_L11_nv": arc_geometry(w_mert_nv[:, 10, :], center=True),
        }

        # CLAP zero-shot acoustic probe validation against DSP ground truth
        probe_voc_en = w_clap_mix @ clap_axes["vocal_vs_instrumental"]
        probe_voc_es = w_clap_mix @ clap_axes["vocal_vs_instrumental_es"]
        probe_climax = w_clap_mix @ clap_axes["ballad_quiet_vs_intense_climax"]
        probe_elec = w_clap_mix @ clap_axes["guitar_electric_vs_acoustic"]
        clap_validation[title] = {
            "vocal_en_vs_demucs_vad_rho": round(float(stats.spearmanr(probe_voc_en, w_vad).statistic), 4),
            "vocal_en_vs_demucs_vrms_rho": round(float(stats.spearmanr(probe_voc_en, w_vrms).statistic), 4),
            "vocal_es_vs_demucs_vad_rho": round(float(stats.spearmanr(probe_voc_es, w_vad).statistic), 4),
            "vocal_en_vs_es_rho": round(float(stats.spearmanr(probe_voc_en, probe_voc_es).statistic), 4),
            "climax_vs_rms_rho": round(float(stats.spearmanr(probe_climax, w_rms).statistic), 4),
            "climax_vs_centroid_rho": round(float(stats.spearmanr(probe_climax, w_cent).statistic), 4),
            "elec_vs_hmp_rho": round(float(stats.spearmanr(probe_elec, w_hmp).statistic), 4),
            "elec_vs_onset_rho": round(float(stats.spearmanr(probe_elec, w_onset).statistic), 4),
        }

        # Vocal vs instrumental separation inside each representation (mean cos within vs across)
        m_voc = w_vad >= 0.30
        m_ins = w_vad <= 0.05
        vic = {"n_voc_win": int(m_voc.sum()), "n_ins_win": int(m_ins.sum())}
        if m_voc.sum() >= 3 and m_ins.sum() >= 3:
            for rep_name, mat, ctr in [
                ("mir_mfcc", w_mfcc, True),
                ("mir_chroma", w_chroma, False),
                ("clap_mix", w_clap_mix, True),
                ("clap_nv", w_clap_nv, True),
                ("mert_L6_mix", w_mert_mix[:, 5, :], True),
                ("mert_L6_nv", w_mert_nv[:, 5, :], True),
                ("mert_L11_mix", w_mert_mix[:, 10, :], True),
                ("mert_L11_nv", w_mert_nv[:, 10, :], True),
            ]:
                S = cosine_sim_matrix(mat, center=ctr)
                within_v = S[np.ix_(m_voc, m_voc)]
                within_i = S[np.ix_(m_ins, m_ins)]
                across = S[np.ix_(m_voc, m_ins)]
                w_mean = 0.5 * (
                    float(within_v[np.triu_indices(len(within_v), 1)].mean())
                    + float(within_i[np.triu_indices(len(within_i), 1)].mean())
                )
                a_mean = float(across.mean())
                vic[rep_name] = round(w_mean - a_mean, 4)  # positive = vocal vs instr strongly separated
        vocal_instr_contrast[title] = vic

        # Novelty vs Position trap (cumulative novelty vs Foote local novelty)
        for rep_name, S_mat, L_foote in [
            ("lyrics_stanza", cosine_sim_matrix(lyr[n]["emb"], center=False), 2),
            ("mir_mfcc_win", cosine_sim_matrix(w_mfcc, center=True), 4),
            ("mir_chroma_win", cosine_sim_matrix(w_chroma, center=False), 4),
            ("clap_mix_win", cosine_sim_matrix(w_clap_mix, center=True), 4),
            ("clap_nv_win", cosine_sim_matrix(w_clap_nv, center=True), 4),
            ("mert_L6_mix_win", cosine_sim_matrix(w_mert_mix[:, 5, :], center=True), 4),
            ("mert_L11_mix_win", cosine_sim_matrix(w_mert_mix[:, 10, :], center=True), 4),
            ("mert_L6_nv_win", cosine_sim_matrix(w_mert_nv[:, 5, :], center=True), 4),
        ]:
            nov_max, nov_mean = cumulative_novelty(S_mat)
            fnov = foote_novelty(S_mat, L=L_foote)
            idx_c = np.where(np.isfinite(nov_max))[0]
            idx_f = np.where(np.isfinite(fnov))[0]
            novelty_position_rows.append(
                {
                    "track_num": n,
                    "title": title,
                    "representation": rep_name,
                    "rho_cum_max_vs_pos": round(float(stats.spearmanr(idx_c, nov_max[idx_c]).statistic), 4),
                    "rho_cum_mean_vs_pos": round(float(stats.spearmanr(idx_c, nov_mean[idx_c]).statistic), 4),
                    "rho_foote_vs_pos": round(float(stats.spearmanr(idx_f, fnov[idx_f]).statistic), 4) if len(idx_f) > 4 else np.nan,
                }
            )

    df_nov_pos = pd.DataFrame(novelty_position_rows)
    df_nov_pos.to_csv(STORE_OUT / "novelty_vs_position.csv", index=False)

    # =========================================================================
    # 2. COMPREHENSIVE SOUND x LYRIC MANTEL GRID (STANZA LEVEL, 3 NULLS)
    # =========================================================================
    print("2) Running comprehensive stanza-level Sound x Lyric Mantel grid (3 null models)...", flush=True)
    mantel_rows = []
    mert_layer_profile_rows = []

    for n, title in TRACKS:
        p = f"t{n:02d}_"
        S_text = cosine_sim_matrix(lyr[n]["emb"], center=False)
        blocks = lyr[n]["blocks"]
        spans_info = stanza_spans_map[str(n)]
        spans_by_kind = {
            "full": [(s["start"], s["end_full"]) for s in spans_info],
            "capped": [(s["start"], s["end_capped"]) for s in spans_info],
            "vad": [(s["start"], s["end_vad"]) for s in spans_info],
        }
        ft = mir[p + "frame_times"]
        f_mfcc = mir[p + "frame_mfcc"]
        f_chroma = mir[p + "frame_chroma"]
        ws = mir[p + "win_starts"]
        wc = mir[p + "win_centers"]
        nw = min(len(ws), len(wc), len(neu[p + "clap_w_mix"]), len(neu[p + "mert_w_mix"]))
        ws = ws[:nw]
        wc = wc[:nw]
        w_mfcc = zscore_cols(mir[p + "w_mfcc"][:nw])
        w_chroma = mir[p + "w_chroma"][:nw]
        w_mix_mir = np.hstack([l2norm(w_mfcc), w_chroma])
        w_clap_mix = neu[p + "clap_w_mix"][:nw]
        w_clap_nv = neu[p + "clap_w_nv"][:nw]
        w_mert_mix = neu[p + "mert_w_mix"][:nw]
        w_mert_nv = neu[p + "mert_w_nv"][:nw]

        # Vocal f0 stanza matrix
        vf = stanza_vocal_df[stanza_vocal_df["n"] == n].sort_values("stanza")
        vmat = vf[["f0_med_midi", "f0_p95_midi", "f0_range_midi"]].to_numpy(dtype=float)
        for c in range(vmat.shape[1]):
            col = vmat[:, c]
            med = np.nanmedian(col) if np.any(np.isfinite(col)) else 0.0
            vmat[~np.isfinite(col), c] = med
        vmat_z = zscore_cols(vmat)
        S_vocal = -np.linalg.norm(vmat_z[:, None, :] - vmat_z[None, :, :], axis=-1)

        # Evaluate main representations across span_kind in ["full", "capped", "vad"] and pair_mode in ["ALL", "NOREP", "UNIQ"]
        # ALL neural representations use overlap-weighted pooling of fixed-duration 5.0s zero-padding windows!
        for span_kind in ["full", "capped", "vad"]:
            spans = spans_by_kind[span_kind]

            # Build classic MIR SSMs for this span kind
            S_mfcc_blk = block_mean_ssm(f_mfcc, ft, spans, center=True)
            S_chr_blk = block_mean_ssm(f_chroma, ft, spans, center=False)
            S_chr_diag = diag_aligned_ssm(f_chroma, ft, spans)
            S_mix_blk = 0.5 * (S_mfcc_blk + S_chr_blk)

            # Build padding-free fixed-window neural SSMs (5.0s overlap-weighted, track-centered)
            S_clap_m = cosine_sim_matrix(overlap_pool_windows(w_clap_mix, ws, 5.0, spans, center_track=True), center=False)
            S_clap_nv = cosine_sim_matrix(overlap_pool_windows(w_clap_nv, ws, 5.0, spans, center_track=True), center=False)
            S_m2_m = cosine_sim_matrix(overlap_pool_windows(w_mert_mix[:, 1, :], ws, 5.0, spans, center_track=True), center=False)
            S_m6_m = cosine_sim_matrix(overlap_pool_windows(w_mert_mix[:, 5, :], ws, 5.0, spans, center_track=True), center=False)
            S_m11_m = cosine_sim_matrix(overlap_pool_windows(w_mert_mix[:, 10, :], ws, 5.0, spans, center_track=True), center=False)
            S_m2_nv = cosine_sim_matrix(overlap_pool_windows(w_mert_nv[:, 1, :], ws, 5.0, spans, center_track=True), center=False)
            S_m6_nv = cosine_sim_matrix(overlap_pool_windows(w_mert_nv[:, 5, :], ws, 5.0, spans, center_track=True), center=False)
            S_m11_nv = cosine_sim_matrix(overlap_pool_windows(w_mert_nv[:, 10, :], ws, 5.0, spans, center_track=True), center=False)

            # tuple: (name, S_aud, win_feats, center_audio, diag_frames)
            reps = [
                ("mir_mix_block", S_mix_blk, w_mix_mir, False, None),
                ("mir_mfcc_block", S_mfcc_blk, w_mfcc, True, None),
                ("mir_chroma_block", S_chr_blk, w_chroma, False, None),
                ("mir_chroma_diag", S_chr_diag, None, False, (f_chroma, ft)),
                ("clap_mix", S_clap_m, w_clap_mix, True, None),
                ("mert_L2_mix", S_m2_m, w_mert_mix[:, 1, :], True, None),
                ("mert_L6_mix", S_m6_m, w_mert_mix[:, 5, :], True, None),
                ("mert_L11_mix", S_m11_m, w_mert_mix[:, 10, :], True, None),
            ]
            if span_kind == "vad":
                reps.append(("vocal_f0", S_vocal, None, False, None))
            if span_kind in ("capped", "vad"):
                reps.extend(
                    [
                        ("clap_nv", S_clap_nv, w_clap_nv, True, None),
                        ("mert_L2_nv", S_m2_nv, w_mert_nv[:, 1, :], True, None),
                        ("mert_L6_nv", S_m6_nv, w_mert_nv[:, 5, :], True, None),
                        ("mert_L11_nv", S_m11_nv, w_mert_nv[:, 10, :], True, None),
                    ]
                )

            for rep_name, S_aud, wf, ctr, dfr in reps:
                for pmode in ["ALL", "NOREP", "UNIQ"]:
                    res = mantel_three_nulls(
                        S_text, S_aud, blocks, pmode,
                        win_feats=wf, win_starts=ws, win_len=5.0, spans=spans, center_audio=ctr,
                        diag_frames=dfr,
                        n_perm=N_PERM if span_kind in ("capped", "vad") else 1999,
                    )
                    mantel_rows.append(
                        {
                            "track_num": n,
                            "title": title,
                            "span_kind": span_kind,
                            "rep": rep_name,
                            "pair_mode": pmode,
                            **res,
                        }
                    )

        # Full MERT L1..L12 layer profile on VAD-trimmed spans using clean padding-free 5s fixed windows!
        spans_vad = spans_by_kind["vad"]
        S_mfcc_vad = block_mean_ssm(f_mfcc, ft, spans_vad, center=True)
        S_chr_vad = diag_aligned_ssm(f_chroma, ft, spans_vad)
        M_st = len(blocks)
        iu_i, iu_j = np.triu_indices(M_st, k=1)
        m_norep = blocks[iu_i] != blocks[iu_j]
        for li in range(12):
            for mode_lbl, warr in [("mix", w_mert_mix[:, li, :]), ("no_vocals", w_mert_nv[:, li, :])]:
                P_li = overlap_pool_windows(warr, ws, 5.0, spans_vad, center_track=True)
                Sm = cosine_sim_matrix(P_li, center=False)
                mert_layer_profile_rows.append(
                    {
                        "track_num": n,
                        "title": title,
                        "layer": li + 1,
                        "stem": mode_lbl,
                        "rho_lyrics_all": round(float(stats.spearmanr(S_text[iu_i, iu_j], Sm[iu_i, iu_j]).statistic), 4),
                        "rho_lyrics_norep": round(float(stats.spearmanr(S_text[iu_i[m_norep], iu_j[m_norep]], Sm[iu_i[m_norep], iu_j[m_norep]]).statistic), 4),
                        "rho_mfcc": round(float(stats.spearmanr(S_mfcc_vad[iu_i, iu_j], Sm[iu_i, iu_j]).statistic), 4),
                        "rho_chroma_diag": round(float(stats.spearmanr(S_chr_vad[iu_i, iu_j], Sm[iu_i, iu_j]).statistic), 4),
                    }
                )

    df_mantel = pd.DataFrame(mantel_rows)
    df_mantel.to_csv(STORE_OUT / "mantel_full_grid.csv", index=False)
    df_layers = pd.DataFrame(mert_layer_profile_rows)
    df_layers.to_csv(STORE_OUT / "mert_layer_profile.csv", index=False)

    # Pooled summary across the 5 tracks (mean rho, Stouffer Z for all 3 nulls, repetition inflation, vocal leakage)
    pooled_rows = []
    for (span_kind, rep, pmode), g in df_mantel.groupby(["span_kind", "rep", "pair_mode"]):
        st_circ = stouffer_z(g["p_circ_up"].tolist())
        st_blk = stouffer_z(g["p_block_up"].tolist())
        st_naive = stouffer_z(g["p_naive_up"].tolist())
        pooled_rows.append(
            {
                "span_kind": span_kind,
                "rep": rep,
                "pair_mode": pmode,
                "mean_rho": round(float(g["rho"].mean()), 4),
                "median_rho": round(float(g["rho"].median()), 4),
                "mean_rho_win": round(float(g["rho_win"].mean()), 4),
                "stouffer_z_circ": st_circ["z"],
                "stouffer_p_circ": st_circ["p_up"],
                "stouffer_z_block": st_blk["z"],
                "stouffer_p_block": st_blk["p_up"],
                "stouffer_z_naive": st_naive["z"],
                "stouffer_p_naive": st_naive["p_up"],
                "n_sig_circ_05": int((g["p_circ_up"] < 0.05).sum()) if g["p_circ_up"].notna().any() else None,
                "n_sig_block_05": int((g["p_block_up"] < 0.05).sum()),
                "n_sig_naive_05": int((g["p_naive_up"] < 0.05).sum()),
            }
        )
    df_pooled = pd.DataFrame(pooled_rows).sort_values(["span_kind", "pair_mode", "mean_rho"], ascending=[True, True, False])
    df_pooled.to_csv(STORE_OUT / "mantel_pooled_summary.csv", index=False)

    # =========================================================================
    # 3. CONTINUOUS CURVE COUPLING (DISTANCE-FROM-OPENING & SEMANTIC AXES vs SOUND)
    # =========================================================================
    print("3) Testing continuous arc coupling and semantic axes vs sound features (controlling position)...", flush=True)
    curve_coupling = {}
    stanza_sem_rows = []
    for n, title in TRACKS:
        p = f"t{n:02d}_"
        spans_vad = [(s["start"], s["end_vad"]) for s in stanza_spans_map[str(n)]]
        ft = mir[p + "frame_times"]
        f_rms = mir[p + "frame_rms_db"]
        f_hmp = mir[p + "frame_hmp_db"]
        E_lyr = lyr[n]["emb"]
        d_lyr_open = 1.0 - (E_lyr @ E_lyr[0])

        ws = mir[p + "win_starts"]
        nw = min(len(ws), len(neu[p + "clap_w_mix"]), len(neu[p + "mert_w_mix"]))
        ws = ws[:nw]
        E_clap = l2norm(overlap_pool_windows(neu[p + "clap_w_mix"][:nw], ws, 5.0, spans_vad, center_track=True))
        E_m6 = l2norm(overlap_pool_windows(neu[p + "mert_w_mix"][:nw, 5, :], ws, 5.0, spans_vad, center_track=True))
        E_m11 = l2norm(overlap_pool_windows(neu[p + "mert_w_mix"][:nw, 10, :], ws, 5.0, spans_vad, center_track=True))
        E_m6_nv = l2norm(overlap_pool_windows(neu[p + "mert_w_nv"][:nw, 5, :], ws, 5.0, spans_vad, center_track=True))

        d_clap = 1.0 - (E_clap @ E_clap[0])
        d_m6 = 1.0 - (E_m6 @ E_m6[0])
        d_m11 = 1.0 - (E_m11 @ E_m11[0])
        d_m6_nv = 1.0 - (E_m6_nv @ E_m6_nv[0])

        pos = np.linspace(0, 1, len(E_lyr))

        def partial_rho(a, b, z):
            # Exclude stanza 0 where d_open = 0 identically for both!
            a, b, z = a[1:], b[1:], z[1:]
            ra = a - np.polyval(np.polyfit(z, a, 1), z)
            rb = b - np.polyval(np.polyfit(z, b, 1), z)
            raw_r = float(stats.spearmanr(a, b).statistic)
            part_r = float(stats.spearmanr(ra, rb).statistic)
            return {"raw_rho": round(raw_r, 4), "partial_rho_ctrl_pos": round(part_r, 4)}

        curve_coupling[title] = {
            "d_open_clap_mix": partial_rho(d_lyr_open, d_clap, pos),
            "d_open_mert_L6_mix": partial_rho(d_lyr_open, d_m6, pos),
            "d_open_mert_L11_mix": partial_rho(d_lyr_open, d_m11, pos),
            "d_open_mert_L6_nv": partial_rho(d_lyr_open, d_m6_nv, pos),
        }

        # Collect per-stanza table (unique stanzas) for semantic axis vs acoustic feature partial correlations
        s_sub = sem_df[sem_df["n"] == n].sort_values("stanza")
        v_sub = stanza_vocal_df[stanza_vocal_df["n"] == n].sort_values("stanza")
        clap_raw = l2norm(overlap_pool_windows(neu[p + "clap_w_mix"][:nw], ws, 5.0, spans_vad, center_track=False))
        c_climax = clap_raw @ clap_axes["ballad_quiet_vs_intense_climax"]
        c_elec = clap_raw @ clap_axes["guitar_electric_vs_acoustic"]
        for i, (t0, t1) in enumerate(spans_vad):
            m = (ft >= t0) & (ft < t1)
            row_s = s_sub[s_sub["stanza"] == i]
            row_v = v_sub[v_sub["stanza"] == i]
            if row_s.empty:
                continue
            stanza_sem_rows.append(
                {
                    "n": n,
                    "title": title,
                    "stanza": i,
                    "unique": bool(row_s["unique"].iloc[0]),
                    "pos": float(row_s["pos"].iloc[0]),
                    "rel_naturaleza": float(row_s["rel_naturaleza"].iloc[0]),
                    "rel_deseo": float(row_s["rel_deseo"].iloc[0]),
                    "rel_perdida": float(row_s["rel_perdida"].iloc[0]),
                    "rel_sociedad": float(row_s["rel_sociedad"].iloc[0]),
                    "rms_db": float(f_rms[m].mean()) if np.any(m) else np.nan,
                    "hmp_db": float(f_hmp[m].mean()) if np.any(m) else np.nan,
                    "f0_p95": float(row_v["f0_p95_midi"].iloc[0]) if not row_v.empty else np.nan,
                    "clap_climax": float(c_climax[i]),
                    "clap_elec": float(c_elec[i]),
                }
            )

    df_ssem = pd.DataFrame(stanza_sem_rows)
    df_ssem_u = df_ssem[df_ssem["unique"]].copy()
    sem_audio_tests = []
    for ax in ["rel_naturaleza", "rel_deseo", "rel_perdida", "rel_sociedad"]:
        for af in ["rms_db", "hmp_db", "f0_p95", "clap_climax", "clap_elec"]:
            d = df_ssem_u.dropna(subset=[ax, af]).copy()
            # Residualize both within song on position
            rx, ry = np.zeros(len(d)), np.zeros(len(d))
            for _, g in d.groupby("n"):
                idx_g = g.index
                pos_loc = d.index.get_indexer(idx_g)
                bx = np.polyfit(g["pos"], g[ax], 1)
                by = np.polyfit(g["pos"], g[af], 1)
                rx[pos_loc] = g[ax].values - np.polyval(bx, g["pos"].values)
                ry[pos_loc] = g[af].values - np.polyval(by, g["pos"].values)
            obs = float(stats.spearmanr(rx, ry).statistic)
            # Within-song permutation null
            null = np.empty(3000)
            groups = [d.index.get_indexer(g.index) for _, g in d.groupby("n")]
            for k in range(3000):
                rxp = rx.copy()
                for gp in groups:
                    rxp[gp] = RNG.permutation(rxp[gp])
                null[k] = stats.spearmanr(rxp, ry).statistic
            p_two = float((np.sum(np.abs(null) >= abs(obs)) + 1) / 3001)
            sem_audio_tests.append(
                {
                    "semantic_axis": ax,
                    "audio_feature": af,
                    "n_unique_stanzas": int(len(d)),
                    "partial_rho": round(obs, 4),
                    "p_two_sided": round(p_two, 4),
                }
            )
    # Holm-Bonferroni correction across the 20 exploratory tests
    df_sem_aud = pd.DataFrame(sem_audio_tests).sort_values("p_two_sided").reset_index(drop=True)
    m_tests = len(df_sem_aud)
    holm = []
    running_max = 0.0
    for i, pval in enumerate(df_sem_aud["p_two_sided"]):
        adj = min(1.0, pval * (m_tests - i))
        running_max = max(running_max, adj)
        holm.append(round(running_max, 4))
    df_sem_aud["p_holm"] = holm
    df_sem_aud.to_csv(STORE_OUT / "semantic_vs_audio_partial.csv", index=False)

    # =========================================================================
    # 4. ACROSS-SONG (5x5 ALBUM SPACE) SIMILARITY & EXACT PERMUTATION TESTS
    # =========================================================================
    print("4) Computing 5x5 across-song similarity matrices and exact 120-perm Mantel tests...", flush=True)
    titles_5 = [t for _, t in TRACKS]
    # Build track-level vectors (5 x D)
    V_lyr = np.vstack([l2norm(lyr[n]["emb"][~lyr[n]["is_repeat"]].mean(axis=0)) for n, _ in TRACKS])
    V_clap_mix = np.vstack([l2norm(neu[f"t{n:02d}_clap_w_mix"].mean(axis=0)) for n, _ in TRACKS])
    V_clap_nv = np.vstack([l2norm(neu[f"t{n:02d}_clap_w_nv"].mean(axis=0)) for n, _ in TRACKS])
    V_mert2 = np.vstack([l2norm(neu[f"t{n:02d}_mert_w_mix"][:, 1, :].mean(axis=0)) for n, _ in TRACKS])
    V_mert6 = np.vstack([l2norm(neu[f"t{n:02d}_mert_w_mix"][:, 5, :].mean(axis=0)) for n, _ in TRACKS])
    V_mert11 = np.vstack([l2norm(neu[f"t{n:02d}_mert_w_mix"][:, 10, :].mean(axis=0)) for n, _ in TRACKS])
    V_mert6_nv = np.vstack([l2norm(neu[f"t{n:02d}_mert_w_nv"][:, 5, :].mean(axis=0)) for n, _ in TRACKS])
    V_mert11_nv = np.vstack([l2norm(neu[f"t{n:02d}_mert_w_nv"][:, 10, :].mean(axis=0)) for n, _ in TRACKS])

    # Track-level MIR summary vector (tempo, rms, centroid, hmp, onset, chroma entropy, 20 MFCC means)
    mir_rows = []
    for n, _ in TRACKS:
        p = f"t{n:02d}_"
        mir_rows.append(
            np.concatenate(
                [
                    [
                        mir[p + "w_rms"].mean(),
                        mir[p + "w_cent"].mean(),
                        mir[p + "w_hmp"].mean(),
                        mir[p + "w_onset"].mean(),
                        mir[p + "w_chroma_ent"].mean(),
                    ],
                    mir[p + "w_mfcc"].mean(axis=0),
                ]
            )
        )
    V_mir = zscore_cols(np.vstack(mir_rows))

    mats_5x5 = {
        "lyrics": cosine_sim_matrix(V_lyr, center=False),
        "mir_summary": cosine_sim_matrix(V_mir, center=False),
        "clap_mix": cosine_sim_matrix(V_clap_mix, center=False),
        "clap_nv": cosine_sim_matrix(V_clap_nv, center=False),
        "mert_L2_mix": cosine_sim_matrix(V_mert2, center=False),
        "mert_L6_mix": cosine_sim_matrix(V_mert6, center=False),
        "mert_L11_mix": cosine_sim_matrix(V_mert11, center=False),
        "mert_L6_nv": cosine_sim_matrix(V_mert6_nv, center=False),
        "mert_L11_nv": cosine_sim_matrix(V_mert11_nv, center=False),
    }
    # Centered 5x5 versions (removes common-album mean vector — critical for anisotropic embeddings!)
    mats_5x5_centered = {
        "lyrics_centered": cosine_sim_matrix(V_lyr, center=True),
        "clap_mix_centered": cosine_sim_matrix(V_clap_mix, center=True),
        "clap_nv_centered": cosine_sim_matrix(V_clap_nv, center=True),
        "mert_L6_mix_centered": cosine_sim_matrix(V_mert6, center=True),
        "mert_L11_mix_centered": cosine_sim_matrix(V_mert11, center=True),
        "mert_L6_nv_centered": cosine_sim_matrix(V_mert6_nv, center=True),
        "mert_L11_nv_centered": cosine_sim_matrix(V_mert11_nv, center=True),
    }

    album_mantel = {}
    for k, M in mats_5x5.items():
        if k != "lyrics":
            album_mantel[f"lyrics_vs_{k}"] = exact_5x5_mantel(mats_5x5["lyrics"], M)
    album_mantel["clap_mix_vs_mert_L6_mix"] = exact_5x5_mantel(mats_5x5["clap_mix"], mats_5x5["mert_L6_mix"])
    album_mantel["clap_mix_vs_mert_L11_mix"] = exact_5x5_mantel(mats_5x5["clap_mix"], mats_5x5["mert_L11_mix"])
    album_mantel["clap_mix_vs_mir"] = exact_5x5_mantel(mats_5x5["clap_mix"], mats_5x5["mir_summary"])
    album_mantel["mert_L6_vs_mir"] = exact_5x5_mantel(mats_5x5["mert_L6_mix"], mats_5x5["mir_summary"])
    for k, M in mats_5x5_centered.items():
        if k != "lyrics_centered":
            album_mantel[f"centered_lyrics_vs_{k}"] = exact_5x5_mantel(mats_5x5_centered["lyrics_centered"], M)

    # Mean off-diagonal inter-track similarity (diagnostic of embedding anisotropy / "common sound")
    iu5 = np.triu_indices(5, k=1)
    mean_inter_track = {k: round(float(M[iu5].mean()), 4) for k, M in mats_5x5.items()}

    # Sequencing smoothness on the 4 consecutive tracks 1->2->3->4 (indices 0,1,2,3)
    seq_stats = {}
    for k in ["lyrics", "mir_summary", "clap_mix", "mert_L6_mix", "mert_L11_mix"]:
        M = mats_5x5[k]
        adj_1234 = [float(1.0 - M[0, 1]), float(1.0 - M[1, 2]), float(1.0 - M[2, 3])]
        nonadj_1234 = [float(1.0 - M[0, 2]), float(1.0 - M[0, 3]), float(1.0 - M[1, 3])]
        seq_stats[k] = {
            "step_1to2_2to3_3to4_dist": [round(v, 4) for v in adj_1234],
            "mean_adj_1to4": round(float(np.mean(adj_1234)), 4),
            "mean_nonadj_1to4": round(float(np.mean(nonadj_1234)), 4),
        }

    # =========================================================================
    # 5. STATISTICAL POWER, MDE, AND PREREGISTRATION H1-H4 AUDIT
    # =========================================================================
    print("5) Computing power & MDE tables for n=5, 7, 12, 35 tracks...", flush=True)
    power_table = []
    for n_s in [5, 7, 12, 24, 35]:
        # Fisher-z MDE for two-sided alpha=0.05 (and Bonferroni m=4 alpha=0.0125) at 80% power
        for alpha_lbl, alpha in [("0.05_two_sided", 0.05), ("0.0125_holm4", 0.0125)]:
            if n_s <= 3:
                mde = np.nan
            else:
                z_a = stats.norm.isf(alpha / 2.0)
                z_b = stats.norm.isf(0.20)
                z_mde = (z_a + z_b) / math.sqrt(n_s - 3)
                mde = float(math.tanh(z_mde))
            power_table.append(
                {
                    "n_songs": n_s,
                    "n_pairs": n_s * (n_s - 1) // 2,
                    "alpha": alpha_lbl,
                    "mde_r_80pct_power": round(mde, 3),
                }
            )

    # Exact binomial sign-test audit for Preregistered H2 (n=7 new tracks)
    h2_sign_table = {
        f"{k}_of_7": round(float(stats.binomtest(k, 7, 0.5, alternative="greater").pvalue), 5)
        for k in range(4, 8)
    }

    # Save padding-artifact diagnostic (unmasked variable-length MERT vs clean fixed-5s overlap-pooled MERT)
    padding_diag = {}
    for n, title in TRACKS:
        p = f"t{n:02d}_"
        sp = stanza_spans_map[str(n)]
        spans_vad = [(s["start"], s["end_vad"]) for s in sp]
        durs = np.array([max(0.5, s["end_vad"] - s["start"]) for s in sp])
        blocks_t = lyr[n]["blocks"]
        S_txt = cosine_sim_matrix(lyr[n]["emb"], center=False)
        iu_i, iu_j = np.triu_indices(len(sp), k=1)
        m_nr = blocks_t[iu_i] != blocks_t[iu_j]
        ddur = np.abs(durs[iu_i] - durs[iu_j])[m_nr]

        E_dir = neu[p + "mert_st_vad_mix"][:, 5, :]
        S_dir = cosine_sim_matrix(E_dir, center=True)
        Z_dir = E_dir - E_dir.mean(0, keepdims=True)
        U_d, sv_d, _ = np.linalg.svd(Z_dir, full_matrices=False)
        pc1_var_dir = float((sv_d[0] ** 2) / np.sum(sv_d ** 2))
        pc1_rho_dur_dir = float(abs(stats.spearmanr(U_d[:, 0], durs).statistic))

        ws = mir[p + "win_starts"]
        nw = min(len(ws), len(neu[p + "mert_w_mix"]))
        E_win = overlap_pool_windows(neu[p + "mert_w_mix"][:nw, 5, :], ws[:nw], 5.0, spans_vad, center_track=True)
        S_win = cosine_sim_matrix(E_win, center=False)
        Z_win = E_win - E_win.mean(0, keepdims=True)
        U_w, sv_w, _ = np.linalg.svd(Z_win, full_matrices=False)
        pc1_var_win = float((sv_w[0] ** 2) / np.sum(sv_w ** 2))
        pc1_rho_dur_win = float(abs(stats.spearmanr(U_w[:, 0], durs).statistic))

        padding_diag[title] = {
            "n_short_stanzas_lt5s": int(np.sum(durs < 5.0)),
            "unmasked_varlen_mertL6_rho_norep": round(float(stats.spearmanr(S_txt[iu_i[m_nr], iu_j[m_nr]], S_dir[iu_i[m_nr], iu_j[m_nr]]).statistic), 4),
            "unmasked_varlen_rho_aud_vs_neg_ddur": round(float(stats.spearmanr(S_dir[iu_i[m_nr], iu_j[m_nr]], -ddur).statistic), 4),
            "unmasked_varlen_pc1_var_share": round(pc1_var_dir, 4),
            "unmasked_varlen_pc1_abs_rho_dur": round(pc1_rho_dur_dir, 4),
            "fixed5s_clean_mertL6_rho_norep": round(float(stats.spearmanr(S_txt[iu_i[m_nr], iu_j[m_nr]], S_win[iu_i[m_nr], iu_j[m_nr]]).statistic), 4),
            "fixed5s_clean_rho_aud_vs_neg_ddur": round(float(stats.spearmanr(S_win[iu_i[m_nr], iu_j[m_nr]], -ddur).statistic), 4),
            "fixed5s_clean_pc1_var_share": round(pc1_var_win, 4),
            "fixed5s_clean_pc1_abs_rho_dur": round(pc1_rho_dur_win, 4),
        }

    # Save master JSON (no raw audio, no lyrics)
    master_out = {
        "generated_at_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "tracks_analyzed": [{"n": n, "title": t} for n, t in TRACKS],
        "within_song_arcs": arcs_summary,
        "clap_probe_validation": clap_validation,
        "vocal_vs_instrumental_separation": vocal_instr_contrast,
        "mert_padding_artifact_diagnostic": padding_diag,
        "curve_coupling_d_open": curve_coupling,
        "across_song_5x5": {
            "titles": titles_5,
            "mean_inter_track_similarity": mean_inter_track,
            "matrices": {k: np.round(M, 4).tolist() for k, M in mats_5x5.items()},
            "mantel_exact_120perms": album_mantel,
            "sequencing_tracks_1_to_4": seq_stats,
        },
        "power_and_prereg_audit": {
            "correlation_mde_80pct": power_table,
            "h2_sign_test_n7_exact_p": h2_sign_table,
        },
    }
    (STORE_OUT / "04_arcs_and_alignment_results.json").write_text(
        json.dumps(master_out, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"\nDone in {time.time()-t0_start:.1f}s!", flush=True)
    print("\n=== POOLED STANZA MANTEL (VAD-TRIMMED SPANS, ALL vs NOREP) ===")
    sub_v = df_pooled[(df_pooled["span_kind"] == "vad") & (df_pooled["pair_mode"].isin(["ALL", "NOREP"]))]
    print(sub_v[["rep", "pair_mode", "mean_rho", "stouffer_z_circ", "stouffer_p_circ", "stouffer_p_block", "stouffer_p_naive"]].to_string(index=False))

    print("\n=== POOLED STANZA MANTEL (CAPPED 30s SPANS, NOREP) ===")
    sub_c = df_pooled[(df_pooled["span_kind"] == "capped") & (df_pooled["pair_mode"] == "NOREP")]
    print(sub_c[["rep", "mean_rho", "stouffer_z_circ", "stouffer_p_circ", "stouffer_p_block", "stouffer_p_naive"]].to_string(index=False))

    print("\n=== SELVA NEGRA CHROMA: BLOCK vs DIAGONAL vs CLAP vs MERT (VAD, NOREP) ===")
    sub_s = df_mantel[(df_mantel["title"] == "Selva Negra") & (df_mantel["span_kind"] == "vad") & (df_mantel["pair_mode"] == "NOREP")]
    print(sub_s[["rep", "rho", "p_circ_up", "p_circ_low", "p_block_up", "p_naive_up"]].to_string(index=False))

    print("\n=== MERT LAYER PROFILE (MEAN ACROSS 5 TRACKS, VAD) ===")
    print(df_layers.groupby(["stem", "layer"])[["rho_lyrics_all", "rho_lyrics_norep", "rho_mfcc", "rho_chroma_diag"]].mean().round(3).to_string())

    print("\n=== NOVELTY vs POSITION TRAP (MEAN ACROSS 5 TRACKS) ===")
    print(df_nov_pos.groupby("representation")[["rho_cum_max_vs_pos", "rho_cum_mean_vs_pos", "rho_foote_vs_pos"]].mean().round(3).to_string())

    print("\n=== ACROSS-SONG 5x5 EXACT MANTEL ===")
    for k, v in album_mantel.items():
        print(f"  {k:36s}: rho={v['spearman_rho']:+.3f} (p_up={v['p_exact_up']:.4f}, p_2s={v['p_exact_two_sided']:.4f})")


if __name__ == "__main__":
    main()

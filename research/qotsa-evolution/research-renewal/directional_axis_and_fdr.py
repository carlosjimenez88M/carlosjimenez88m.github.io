"""Directional-axis trajectory test, reversal-invariance audit, and FDR correction.

Addendum to arc_trajectories.py and arc_development.py.
Addresses two methodological findings:
  1. The original drift metric (Spearman rho of |i - j| vs 1 - cos(v_i, v_j))
     and return_ratio are mathematically invariant to reversing stanza order.
     Novelty asymmetry (late minus early novelty) detects asymmetric recurrence
     (closing refrains) but also fails to separate forward vs reversed clean
     monotonic A -> B trajectories.
  2. Projecting ordered stanzas onto an external semantic axis defined by
     multiple anchor phrases per pole strictly flips sign under stanza reversal
     (rho -> -rho, pct -> 1 - pct).
  3. Multiple-comparison adjustments (Benjamini-Hochberg FDR and Holm-Bonferroni)
     are computed across all trajectory, dimension-scaling, reader, and axis
     hypothesis families.

Zero paid API calls. Reads existing local stanza vectors and local open models
only. No lyric text is written to any output file.
"""
from pathlib import Path
import collections
import hashlib
import itertools
import json
import math
import os
import random

import numpy as np
from scipy.stats import mannwhitneyu, spearmanr
from sklearn.preprocessing import normalize

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
DEFAULT_CACHE = BASE.parents[1] / ".research-cache"
PRIVATE = Path(os.environ.get("QOTSA_PRIVATE_CACHE", str(DEFAULT_CACHE / "qotsa-evolution")))
MODEL_CACHE = Path(os.environ.get("QOTSA_MODEL_CACHE", str(DEFAULT_CACHE / "fear-lyrics/model-cache")))

SEGMENTS = PRIVATE / "segments.json"
MANIFEST = BASE / "corpus-manifest.json"
ARC_DEV = BASE / "arc-development.json"
ARC_TRAJ = BASE / "arc-trajectories.json"
OUT = BASE / "directional-axis-and-fdr.json"

SEED = 20261103
NULL_SAMPLES = 2000
PERMUTATIONS = 20000
ERAS = {"temprana": (1998, 2002), "media": (2005, 2007), "tardía": (2013, 2023)}
YEARS = [1998, 2000, 2002, 2005, 2007, 2013, 2017, 2023]

LOCAL_ENCODERS = {
    "e5_large": (
        "intfloat/multilingual-e5-large-instruct",
        "Instruct: Represent the situation, speaker stance and action of this song passage.\nQuery: ",
        "e5_large-blocks.npz",
        True,
    ),
    "e5_small": (
        "intfloat/multilingual-e5-small",
        "query: ",
        "e5_small-blocks.npz",
        True,
    ),
    "minilm": (
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        "",
        "minilm-blocks.npz",
        True,
    ),
    "bge_m3": (
        "BAAI/bge-m3",
        "",
        None,
        False,
    ),
}

# Directional axes, with several anchor phrases per pole. See AXES_NOTE.
# Original English prose only; zero lyric quotations.
SONG_AXES = [
    {
        "case_id": "CP03",
        "song_id": "Q2017T04",
        "title": "Fortress",
        "year": 2017,
        "expected": "positive_shift",
        "axis_name": "guarded_wall_to_offered_shelter",
        "pole_a": [
            "Someone builds a hard wall around themselves to keep everyone out.",
            "A person hides behind an armored shell built to shut out danger.",
            "Your defensive walls are strong now, though every fortress can crack.",
            "Closed-off self-protection keeps others at a distance.",
        ],
        "pole_b": [
            "If your defenses ever collapse, you can take shelter with me.",
            "I offer you my own refuge whenever your walls fall down.",
            "When your protection fails, you can come inside my safe place.",
            "A conditional promise to shelter someone if their own guard breaks.",
        ],
    },
    {
        "case_id": "CP02",
        "song_id": "Q2013T02",
        "title": "I Sat by the Ocean",
        "year": 2013,
        "expected": "positive_shift",
        "axis_name": "distant_passage_to_collision",
        "pole_a": [
            "Two people drift past each other in silence without making contact.",
            "Passing like distant ships in the night, missing each other completely.",
            "Quiet separation where neither side reaches the other.",
            "Watching from afar as two paths move past one another.",
        ],
        "pole_b": [
            "Two vessels crash straight into each other in a sudden collision.",
            "A violent impact where distance breaks into direct collision.",
            "Smashing head-on after passing in silence.",
            "Abrupt impact and wreckage replacing distant passage.",
        ],
    },
    {
        "case_id": "CP01",
        "song_id": "Q2017T06",
        "title": "Un-Reborn Again",
        "year": 2017,
        "expected": "positive_shift_with_coexistence",
        "axis_name": "blocked_renewal_to_collective_drowning",
        "pole_a": [
            "Standing near a source of renewal while remaining stuck and unable to enter.",
            "Longing for rebirth or youth that stays just out of reach.",
            "Frozen and immobile beside a promised transformation.",
            "Blocked access to a fresh start that never quite opens.",
        ],
        "pole_b": [
            "Everyone sinking together and drowning beneath the surface.",
            "Submerged and suffocating in a shared collapse.",
            "Collective harm where the promise of renewal turns into drowning.",
            "Overwhelmed and pulled underwater together.",
        ],
    },
    {
        "case_id": "CP04",
        "song_id": "Q2000T01",
        "title": "Feel Good Hit of the Summer",
        "year": 2000,
        "expected": "null_persistence",
        "axis_name": "repeated_list_to_deliberate_change",
        "pole_a": [
            "A repeating list of items named over and over with no plot.",
            "Reciting a chant of substances in a loop without narrative progression.",
            "An unchanged catalog repeated like a mantra.",
            "Simple enumeration with no cause, consequence, or resolution.",
        ],
        "pole_b": [
            "Making a conscious decision to change behavior and leave old habits behind.",
            "A turning point where actions produce a clear new outcome.",
            "Stepping out of a cycle after learning a hard lesson.",
            "Resolving a conflict through deliberate action.",
        ],
    },
    {
        "case_id": "CP05",
        "song_id": "Q2007T02",
        "title": "Sick, Sick, Sick",
        "year": 2007,
        "expected": "null_persistence",
        "axis_name": "stubborn_pressure_to_reconciliation",
        "pole_a": [
            "Relentless pressure and a stubborn refusal to give in or change.",
            "Telling someone not to resist while holding the same defiant stance.",
            "Sustained deadlock with no concession or new choice.",
            "Repeating a hard command and refusing to bend.",
        ],
        "pole_b": [
            "Choosing a genuinely different path and letting go of the standoff.",
            "Reaching reconciliation and releasing the pressure to comply.",
            "Abandoning stubborn defiance in favor of compromise.",
            "Resolving the struggle through a new decision.",
        ],
    },
    {
        "case_id": "CP06",
        "song_id": "Q2017T09",
        "title": "Villains of Circumstance",
        "year": 2017,
        "expected": "null_persistence",
        "axis_name": "open_promise_to_completed_reunion",
        "pole_a": [
            "Being far away and promising to come back without having returned yet.",
            "Repeating a vow of devotion across ongoing separation.",
            "Holding onto a promise of return while distance remains unresolved.",
            "An open commitment spoken from afar with no reunion yet.",
        ],
        "pole_b": [
            "Finally arriving back home and ending the separation for good.",
            "A completed reunion where the promise has been fulfilled.",
            "Returning in person and closing the distance permanently.",
            "Settling back together after the journey is over.",
        ],
    },
]

CATALOG_AXES = [
    {
        "axis_id": "static_to_negotiation",
        "label": "Static state or withdrawal -> conditional offer, promise, or turning point",
        "pole_a": [
            "Describing a fixed inner state, numbness, or lingering doubt.",
            "Stating a condition that repeats without offering anything new.",
            "Suspicion, guardedness, and refusing to open up.",
            "A static scene of desire, control, or alienation that stays put.",
        ],
        "pole_b": [
            "Making a conditional offer of shelter or protection to someone else.",
            "Proposing a deal, making a promise, or negotiating terms of trust.",
            "Reaching a turning point where the speaker attempts to change course.",
            "Revaluing a relationship or asking someone to accept an offer.",
        ],
    },
    {
        "axis_id": "appearance_to_trust",
        "label": "Doubting appearances -> testing promises, accusations, and trust",
        "pole_a": [
            "Wondering whether what appears on the surface is real or an illusion.",
            "Confusion about perception, masks, and appearances.",
            "Questioning reality without naming a promise or betrayal.",
            "Describing deceptive surfaces and uncertain impressions.",
        ],
        "pole_b": [
            "Making a vow, demanding honesty, or withdrawing broken trust.",
            "Accusing someone of breaking their word or failing a promise.",
            "Negotiating credibility, loyalty, and whom one can believe.",
            "Staking a commitment on whether another person can be trusted.",
        ],
    },
    {
        "axis_id": "endurance_to_release",
        "label": "Enduring or keeping traces -> erasing, breaking, or letting go",
        "pole_a": [
            "Holding onto memories, scars, and traces of a past bond.",
            "Enduring a fever, wound, or compulsion that keeps repeating.",
            "Clinging to an attachment and refusing to let it fade.",
            "Replaying old remnants of a relationship over and over.",
        ],
        "pole_b": [
            "Erasing traces, discarding reminders, and breaking the fever.",
            "Letting go of a bond, walking away, or cutting ties.",
            "A shift from enduring pain to releasing or revaluing it.",
            "Closing the door on an old habit or failed remedy.",
        ],
    },
]


# The title of CP05 was corrected after the run. Titles are part of the hashed
# design, so the hash recorded when the axes were fixed is kept next to the current one.
AXES_SHA256_AS_RUN = "49684cc86b10b8ce84f21e93afa1429de3aa33e5d07e72ae27b8c62893831b42"
AXES_NOTE = (
    "Axes and results entered git in one commit (31232ff5, 29 December 2026), so git can't show that the axes came first. "
    "The axes for single songs were written after a close reading of those songs."
)
CORRECTIONS = [
    {
        "date": "2026-12-29",
        "case_id": "CP05",
        "field": "title",
        "was": "Turnin' on the Screw",
        "is": "Sick, Sick, Sick",
        "note": "The song tested was always Q2007T02, with nine stanzas. Only its label was wrong: anchor sentences, projections and p-values are unchanged.",
    },
]


def era(year):
    return next(k for k, (a, b) in ERAS.items() if a <= year <= b)


def bh_fdr(pvals):
    m = len(pvals)
    idx = sorted(range(m), key=lambda i: pvals[i])
    q = [0.0] * m
    prev = 1.0
    for rank_rev, i in enumerate(reversed(idx)):
        rank = m - rank_rev
        val = min(prev, pvals[i] * m / rank)
        q[i] = val
        prev = val
    return [round(float(x), 4) for x in q]


def holm(pvals):
    m = len(pvals)
    idx = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    prev = 0.0
    for k, i in enumerate(idx):
        val = min(1.0, max(prev, pvals[i] * (m - k)))
        adj[i] = val
        prev = val
    return [round(float(x), 4) for x in adj]


def drift_rho(V):
    k = len(V)
    D = np.round(1.0 - np.clip(V @ V.T, -1.0, 1.0), 12)
    pairs = [(i, j) for i in range(k) for j in range(i + 1, k)]
    lag = [abs(i - j) for i, j in pairs]
    dist = [D[i, j] for i, j in pairs]
    return float(spearmanr(lag, dist).statistic)


def novelty_profile(V):
    k = len(V)
    D = 1.0 - np.clip(V @ V.T, -1.0, 1.0)
    pairs = [(i, j) for i in range(k) for j in range(i + 1, k)]
    mpd = float(np.mean([D[i, j] for i, j in pairs]))
    if mpd <= 1e-9:
        return None
    return [float(min(D[i, j] for j in range(i))) / mpd for i in range(1, k)]


def late_minus_early(prof):
    n = len(prof)
    half = n // 2
    return float(np.mean(prof[-half:]) - np.mean(prof[:half]))


def axis_trend_perm(V, u, rng):
    """Project ordered stanzas V onto unit axis u; compute Spearman rho and permutation percentile."""
    k = len(V)
    proj = V @ u
    idx = np.arange(k, dtype=float)
    obs = float(spearmanr(idx, proj).statistic)
    slope = float(np.polyfit(idx / max(1, k - 1), proj, 1)[0])
    if k <= 6:
        null = [float(spearmanr(idx, proj[list(p)]).statistic) for p in itertools.permutations(range(k))]
    else:
        null = []
        base = list(range(k))
        for _ in range(NULL_SAMPLES):
            p = base[:]
            rng.shuffle(p)
            null.append(float(spearmanr(idx, proj[p]).statistic))
    null = np.array([x for x in null if np.isfinite(x)])
    pct = float((np.sum(null < obs) + 0.5 * np.sum(null == obs)) / len(null))
    p_greater = float((np.sum(null >= obs - 1e-12) + 1) / (len(null) + 1)) if k > 6 else float(np.mean(null >= obs - 1e-12))
    p_two_sided = float(np.mean(np.abs(null) >= abs(obs) - 1e-12))
    return {
        "blocks": k,
        "rho": round(obs, 4),
        "slope": round(slope, 5),
        "end_minus_start": round(float(proj[-1] - proj[0]), 5),
        "percentile": round(pct, 4),
        "p_greater": round(p_greater, 4),
        "p_two_sided": round(p_two_sided, 4),
        "projections": [round(float(x), 5) for x in proj],
    }


def stratified_perm(values, eras, strata, rng):
    def stat(e):
        a = [v for v, x in zip(values, e) if x == "tardía"]
        b = [v for v, x in zip(values, e) if x == "temprana"]
        return float(np.median(a) - np.median(b))
    obs = stat(eras)
    groups = collections.defaultdict(list)
    for i, s in enumerate(strata):
        groups[s].append(i)
    hi = lo = 0
    for _ in range(PERMUTATIONS):
        e = list(eras)
        for idx in groups.values():
            vals = [eras[i] for i in idx]
            rng.shuffle(vals)
            for i, v in zip(idx, vals):
                e[i] = v
        s = stat(e)
        hi += s >= obs - 1e-12
        lo += s <= obs + 1e-12
    p_gt = (hi + 1) / (PERMUTATIONS + 1)
    p_lt = (lo + 1) / (PERMUTATIONS + 1)
    return {
        "late_minus_early_median": round(obs, 4),
        "p_greater": round(p_gt, 4),
        "p_less": round(p_lt, 4),
        "p_two_sided": round(min(1.0, 2.0 * min(p_gt, p_lt)), 4),
    }


def synthetic_clean_trajectory_check():
    """Show mathematically & numerically how drift, novelty asymmetry, and axis behave on a clean A -> B path."""
    # Construct unit vectors a, b at 60 degrees apart in R^8, k=6 stanzas linearly interpolated
    rng_np = np.random.default_rng(SEED)
    a = np.zeros(8); a[0] = 1.0
    b = np.zeros(8); b[0] = 0.5; b[1] = math.sqrt(3) / 2.0
    alphas = np.linspace(0.0, 1.0, 6)
    V_fwd = normalize(np.array([(1.0 - t) * a + t * b for t in alphas]))
    V_rev = V_fwd[::-1].copy()
    u = normalize((b - a).reshape(1, -1))[0]
    rng = random.Random(SEED)

    prof_fwd = novelty_profile(V_fwd)
    prof_rev = novelty_profile(V_rev)
    ax_fwd = axis_trend_perm(V_fwd, u, rng)
    ax_rev = axis_trend_perm(V_rev, u, rng)

    # Also run a 100-song noisy synthetic check (8 stanzas in R^384 moving linearly from pole A to B + isotropic noise sigma=0.04)
    noisy_drift_fwd, noisy_drift_rev = [], []
    noisy_axis_fwd, noisy_axis_rev = [], []
    dim = 384
    pa = np.zeros(dim); pa[0] = 1.0
    pb = np.zeros(dim); pb[1] = 1.0
    u_noisy = normalize((pb - pa).reshape(1, -1))[0]
    ts = np.linspace(0.0, 1.0, 8)
    idx_n = np.arange(8, dtype=float)
    for _ in range(100):
        base = np.array([(1.0 - t) * pa + t * pb for t in ts])
        noise = rng_np.normal(0.0, 0.04, size=base.shape)
        Vn = normalize(base + noise)
        Vn_rev = Vn[::-1].copy()
        noisy_drift_fwd.append(drift_rho(Vn))
        noisy_drift_rev.append(drift_rho(Vn_rev))
        noisy_axis_fwd.append(float(spearmanr(idx_n, Vn @ u_noisy).statistic))
        noisy_axis_rev.append(float(spearmanr(idx_n, Vn_rev @ u_noisy).statistic))

    return {
        "description": "Clean 6-stanza monotonic trajectory from unit pole A to unit pole B (60 deg apart), forward vs reversed, plus 100-song noisy 8-stanza check in R^384 (sigma=0.04).",
        "drift_rho_forward": round(drift_rho(V_fwd), 6),
        "drift_rho_reversed": round(drift_rho(V_rev), 6),
        "drift_abs_diff": round(abs(drift_rho(V_fwd) - drift_rho(V_rev)), 12),
        "novelty_late_minus_early_forward": round(late_minus_early(prof_fwd), 6),
        "novelty_late_minus_early_reversed": round(late_minus_early(prof_rev), 6),
        "novelty_asymmetry_abs_diff": round(abs(late_minus_early(prof_fwd) - late_minus_early(prof_rev)), 12),
        "axis_rho_forward": ax_fwd["rho"],
        "axis_rho_reversed": ax_rev["rho"],
        "axis_percentile_forward": ax_fwd["percentile"],
        "axis_percentile_reversed": ax_rev["percentile"],
        "axis_reversal_sum_check": round(ax_fwd["rho"] + ax_rev["rho"], 12),
        "noisy_100_songs_R384": {
            "n_songs": 100,
            "stanzas": 8,
            "dim": dim,
            "noise_sigma": 0.04,
            "mean_drift_forward": round(float(np.mean(noisy_drift_fwd)), 4),
            "mean_drift_reversed": round(float(np.mean(noisy_drift_rev)), 4),
            "max_drift_abs_diff": round(float(np.max(np.abs(np.array(noisy_drift_fwd) - np.array(noisy_drift_rev)))), 12),
            "mean_axis_rho_forward": round(float(np.mean(noisy_axis_fwd)), 4),
            "mean_axis_rho_reversed": round(float(np.mean(noisy_axis_rev)), 4),
        },
    }


def main():
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    import torch
    from sentence_transformers import SentenceTransformer

    seg = sorted(json.loads(SEGMENTS.read_text()), key=lambda s: (s["song_id"], s["index"]))
    ids = [s["block_id"] for s in seg]
    texts = [s["text"] for s in seg]
    manifest = {t["song_id"]: t for t in json.loads(MANIFEST.read_text())}
    arcdev = json.loads(ARC_DEV.read_text())
    arctraj = json.loads(ARC_TRAJ.read_text())
    both_arc = {s["song_id"] for s in arcdev["songs_with_arc_by_both_readers"]}
    songs = sorted({s["song_id"] for s in seg}, key=lambda k: (manifest[k]["year"], manifest[k]["position"]))
    rows_of = collections.defaultdict(list)
    for i, s in enumerate(seg):
        rows_of[s["song_id"]].append(i)
    kblocks = {sid: len(rows_of[sid]) for sid in songs}
    cuts = np.quantile(list(kblocks.values()), [1 / 3, 2 / 3])
    stratum = {sid: 0 if kblocks[sid] <= cuts[0] else (1 if kblocks[sid] <= cuts[1] else 2) for sid in songs}

    device = "mps" if torch.backends.mps.is_available() else "cpu"

    # Collect all unique anchor texts to encode once per model
    anchor_texts = []
    for item in SONG_AXES + CATALOG_AXES:
        anchor_texts.extend(item["pole_a"])
        anchor_texts.extend(item["pole_b"])
    unique_anchors = list(dict.fromkeys(anchor_texts))

    stanza_vecs = {}
    anchor_vecs = {}

    for short, (model_id, prefix, npz_name, use_model_cache) in LOCAL_ENCODERS.items():
        print(f"Loading local encoder: {short} ({model_id})...", flush=True)
        kwargs = {"device": device, "local_files_only": True}
        if use_model_cache:
            kwargs["cache_folder"] = str(MODEL_CACHE)
        model = SentenceTransformer(model_id, **kwargs)
        if short == "minilm":
            model.max_seq_length = 256

        # Encode anchor phrases
        az = model.encode([prefix + t for t in unique_anchors], batch_size=32, normalize_embeddings=True, show_progress_bar=False)
        anchor_vecs[short] = {t: np.asarray(v, float) for t, v in zip(unique_anchors, az)}

        # Load cached stanza vectors or encode locally (bge_m3)
        if npz_name is not None:
            z = np.load(PRIVATE / "analysis" / npz_name, allow_pickle=True)
            idx_map = {b: i for i, b in enumerate(z["ids"])}
            stanza_vecs[short] = normalize(z["vectors"][[idx_map[b] for b in ids]])
        else:
            sz = model.encode([prefix + t for t in texts], batch_size=16, normalize_embeddings=True, show_progress_bar=False)
            stanza_vecs[short] = normalize(np.asarray(sz, float))
        del model
        if device == "mps":
            torch.mps.empty_cache()

    # 1. Exact reversal-invariance check on all 87 real QOTSA songs (k >= 3)
    reversal_audit = {}
    for short in LOCAL_ENCODERS:
        V = stanza_vecs[short]
        max_drift_diff = 0.0
        max_return_diff = 0.0
        for sid in songs:
            if kblocks[sid] < 3:
                continue
            Vs = V[rows_of[sid]]
            Vr = Vs[::-1]
            d_f, d_r = drift_rho(Vs), drift_rho(Vr)
            if np.isfinite(d_f) and np.isfinite(d_r):
                max_drift_diff = max(max_drift_diff, abs(d_f - d_r))
            D_f = 1.0 - np.clip(Vs @ Vs.T, -1.0, 1.0)
            D_r = 1.0 - np.clip(Vr @ Vr.T, -1.0, 1.0)
            mpd_f = float(np.mean([D_f[i, j] for i in range(len(Vs)) for j in range(i + 1, len(Vs))]))
            mpd_r = float(np.mean([D_r[i, j] for i in range(len(Vr)) for j in range(i + 1, len(Vr))]))
            if mpd_f > 1e-9:
                max_return_diff = max(max_return_diff, abs(D_f[0, -1] / mpd_f - D_r[0, -1] / mpd_r))
        reversal_audit[short] = {
            "n_songs_k_ge_3": sum(1 for sid in songs if kblocks[sid] >= 3),
            "max_abs_drift_rho_diff_forward_vs_reversed": round(float(max_drift_diff), 12),
            "max_abs_return_ratio_diff_forward_vs_reversed": round(float(max_return_diff), 12),
        }

    # 2. Song-specific directional-axis test on the 6 close-reading songs
    rng = random.Random(SEED)
    song_axis_results = []
    for item in SONG_AXES:
        sid = item["song_id"]
        entry = {
            "case_id": item["case_id"],
            "song_id": sid,
            "title": item["title"],
            "year": item["year"],
            "blocks": kblocks[sid],
            "expected": item["expected"],
            "axis_name": item["axis_name"],
            "encoders": {},
        }
        for short in LOCAL_ENCODERS:
            pa = np.mean([anchor_vecs[short][t] for t in item["pole_a"]], axis=0)
            pb = np.mean([anchor_vecs[short][t] for t in item["pole_b"]], axis=0)
            u = normalize((pb - pa).reshape(1, -1))[0]
            Vs = stanza_vecs[short][rows_of[sid]]
            fwd = axis_trend_perm(Vs, u, rng)
            rev = axis_trend_perm(Vs[::-1], u, rng)
            fwd["reversed_rho_check"] = rev["rho"]
            fwd["reversed_percentile_check"] = rev["percentile"]
            entry["encoders"][short] = fwd
        song_axis_results.append(entry)

    # 3. Catalog-wide directional-axis test across all 87 songs (k >= 3)
    catalog_axis_results = {}
    catalog_axis_tests_flat = []
    for ax in CATALOG_AXES:
        ax_id = ax["axis_id"]
        catalog_axis_results[ax_id] = {"label": ax["label"], "encoders": {}}
        for short in LOCAL_ENCODERS:
            pa = np.mean([anchor_vecs[short][t] for t in ax["pole_a"]], axis=0)
            pb = np.mean([anchor_vecs[short][t] for t in ax["pole_b"]], axis=0)
            u = normalize((pb - pa).reshape(1, -1))[0]
            per_song = {}
            for sid in songs:
                if kblocks[sid] < 3:
                    continue
                Vs = stanza_vecs[short][rows_of[sid]]
                res = axis_trend_perm(Vs, u, rng)
                per_song[sid] = {"rho": res["rho"], "percentile": res["percentile"], "end_minus_start": res["end_minus_start"]}
            valid_ids = [sid for sid in songs if sid in per_song and np.isfinite(per_song[sid]["percentile"])]
            pcts = [per_song[sid]["percentile"] for sid in valid_ids]
            abs_rhos = [abs(per_song[sid]["rho"]) for sid in valid_ids]
            eras_list = [era(manifest[sid]["year"]) for sid in valid_ids]
            strata_list = [stratum[sid] for sid in valid_ids]

            era_perm = stratified_perm(pcts, eras_list, strata_list, rng)
            arc_yes = [per_song[sid]["percentile"] for sid in valid_ids if sid in both_arc]
            arc_no = [per_song[sid]["percentile"] for sid in valid_ids if sid not in both_arc]
            mw_p = float(mannwhitneyu(arc_yes, arc_no, alternative="two-sided").pvalue)
            mw_p_gt = float(mannwhitneyu(arc_yes, arc_no, alternative="greater").pvalue)

            # Also check bidirectional magnitude |rho| (in case arcs move along axis in either direction)
            arc_yes_abs = [abs(per_song[sid]["rho"]) for sid in valid_ids if sid in both_arc]
            arc_no_abs = [abs(per_song[sid]["rho"]) for sid in valid_ids if sid not in both_arc]
            mw_abs_p = float(mannwhitneyu(arc_yes_abs, arc_no_abs, alternative="two-sided").pvalue)

            rec = {
                "n": len(valid_ids),
                "median_percentile_early": round(float(np.median([v for v, e in zip(pcts, eras_list) if e == "temprana"])), 4),
                "median_percentile_mid": round(float(np.median([v for v, e in zip(pcts, eras_list) if e == "media"])), 4),
                "median_percentile_late": round(float(np.median([v for v, e in zip(pcts, eras_list) if e == "tardía"])), 4),
                "era_test_within_block_terciles": era_perm,
                "median_percentile_arc_yes": round(float(np.median(arc_yes)), 4),
                "median_percentile_arc_no": round(float(np.median(arc_no)), 4),
                "arc_mannwhitney_p_two_sided": round(mw_p, 4),
                "arc_mannwhitney_p_greater": round(mw_p_gt, 4),
                "median_abs_rho_arc_yes": round(float(np.median(arc_yes_abs)), 4),
                "median_abs_rho_arc_no": round(float(np.median(arc_no_abs)), 4),
                "abs_rho_arc_mannwhitney_p_two_sided": round(mw_abs_p, 4),
            }
            catalog_axis_results[ax_id]["encoders"][short] = rec
            catalog_axis_tests_flat.append((f"{ax_id}|{short}|era", era_perm["p_two_sided"]))
            catalog_axis_tests_flat.append((f"{ax_id}|{short}|arc", mw_p))

    # 4. Direction-sensitive novelty asymmetry (late minus early novelty) across all 12 saved representations
    nov_asym = {}
    nov_asym_era_tests = []
    nov_asym_arc_tests = []
    for rep in arctraj["representations"]:
        valid_ids = [sid for sid in songs if arctraj["songs"][sid][rep] and len(arctraj["songs"][sid][rep]["novelty_profile"]) >= 2]
        vals = [late_minus_early(arctraj["songs"][sid][rep]["novelty_profile"]) for sid in valid_ids]
        eras_list = [era(manifest[sid]["year"]) for sid in valid_ids]
        strata_list = [stratum[sid] for sid in valid_ids]
        ep = stratified_perm(vals, eras_list, strata_list, rng)
        arc_yes = [v for sid, v in zip(valid_ids, vals) if sid in both_arc]
        arc_no = [v for sid, v in zip(valid_ids, vals) if sid not in both_arc]
        mw_p = float(mannwhitneyu(arc_yes, arc_no, alternative="two-sided").pvalue)
        nov_asym[rep] = {
            "n": len(valid_ids),
            "median_early": round(float(np.median([v for v, e in zip(vals, eras_list) if e == "temprana"])), 4),
            "median_late": round(float(np.median([v for v, e in zip(vals, eras_list) if e == "tardía"])), 4),
            "era_test": ep,
            "median_arc_yes": round(float(np.median(arc_yes)), 4),
            "median_arc_no": round(float(np.median(arc_no)), 4),
            "arc_mannwhitney_p_two_sided": round(mw_p, 4),
        }
        if rep in arctraj["main_representations"]:
            nov_asym_era_tests.append((f"{rep}|late_minus_early_novelty|era", ep["p_two_sided"]))
            nov_asym_arc_tests.append((f"{rep}|late_minus_early_novelty|arc", mw_p))

    # 5. Multiple-comparison corrections (BH-FDR and Holm-Bonferroni) across all test families
    def pack_family(name, items):
        pvals = [p for _, p in items]
        qs = bh_fdr(pvals)
        hs = holm(pvals)
        rows = [{"test": t, "p_raw": round(float(p), 4), "bh_q": q, "holm_p": h} for (t, p), q, h in zip(items, qs, hs)]
        return {
            "family": name,
            "n_tests": len(rows),
            "n_raw_lt_0_05": sum(r["p_raw"] < 0.05 for r in rows),
            "n_bh_lt_0_05": sum(r["bh_q"] < 0.05 for r in rows),
            "n_holm_lt_0_05": sum(r["holm_p"] < 0.05 for r in rows),
            "rows": rows,
        }

    # Family 1: 6 main representations x 3 original trajectory metrics (era tests, one-sided as originally specified AND two-sided)
    f1_1s = []
    f1_2s = []
    for rep in arctraj["main_representations"]:
        for metric, key in [("novelty", "p_greater"), ("recurrence", "p_less"), ("drift_percentile", "p_greater")]:
            et = arctraj["summary"][rep][metric]["era_test_within_block_terciles"]
            f1_1s.append((f"{rep}|{metric}|era_1s", et[key]))
            f1_2s.append((f"{rep}|{metric}|era_2s", min(1.0, 2.0 * min(et["p_greater"], et["p_less"]))))

    # Family 2: 8 OpenAI dimension variants x 3 metrics (era + arc)
    oai = ["small_256", "small_512", "small", "small_1536", "large_256", "large_512", "large", "large_3072"]
    f2_era = []
    f2_arc = []
    for rep in oai:
        for metric, key in [("novelty", "p_greater"), ("recurrence", "p_less"), ("drift_percentile", "p_greater")]:
            et = arctraj["summary"][rep][metric]["era_test_within_block_terciles"]
            f2_era.append((f"{rep}|{metric}|era_1s", et[key]))
            f2_arc.append((f"{rep}|{metric}|arc_mw_2s", arctraj["summary"][rep][metric]["mannwhitney_p_two_sided"]))

    # Family 3: Reader arc & subtopic tests (14 tests from arc-development.json)
    f3 = [
        ("arc_perm_Mini", arcdev["models"]["Mini"]["permutation_within_length_terciles"]["one_sided_p"]),
        ("arc_perm_Haiku", arcdev["models"]["Haiku"]["permutation_within_length_terciles"]["one_sided_p"]),
        ("arc_perm_Both", arcdev["models"]["Ambos"]["permutation_within_length_terciles"]["one_sided_p"]),
        ("arc_logit_Mini_adj", arcdev["models"]["Mini"]["year_length_repetition"]["terms"]["decade"]["p_wald"]),
        ("arc_logit_Haiku_adj", arcdev["models"]["Haiku"]["year_length_repetition"]["terms"]["decade"]["p_wald"]),
        ("arc_logit_Both_adj", arcdev["models"]["Ambos"]["year_length_repetition"]["terms"]["decade"]["p_wald"]),
        ("first_rubric_Mini", arcdev["first_rubric_check"]["Mini"]["permutation_within_length_terciles"]["one_sided_p"]),
        ("first_rubric_Haiku", arcdev["first_rubric_check"]["Haiku"]["permutation_within_length_terciles"]["one_sided_p"]),
        ("ST02_perm_Mini", arcdev["adjusted_presence"]["ST02"]["Mini"]["permutation_within_length_terciles"]["one_sided_p"]),
        ("ST02_perm_Haiku", arcdev["adjusted_presence"]["ST02"]["Haiku"]["permutation_within_length_terciles"]["one_sided_p"]),
        ("ST04_perm_Mini", arcdev["adjusted_presence"]["ST04"]["Mini"]["permutation_within_length_terciles"]["one_sided_p"]),
        ("ST04_perm_Haiku", arcdev["adjusted_presence"]["ST04"]["Haiku"]["permutation_within_length_terciles"]["one_sided_p"]),
        ("ST03_perm_Mini", arcdev["adjusted_presence"]["ST03"]["Mini"]["permutation_within_length_terciles"]["one_sided_p"]),
        ("ST03_perm_Haiku", arcdev["adjusted_presence"]["ST03"]["Haiku"]["permutation_within_length_terciles"]["one_sided_p"]),
    ]

    # Family 4: Song-specific directional-axis tests (3 expected-shift songs x 4 encoders = 12 tests; 3 persistence controls x 4 = 12)
    f4_shift = []
    f4_ctrl = []
    for item in song_axis_results:
        for short in LOCAL_ENCODERS:
            if item["expected"].startswith("positive"):
                f4_shift.append((f"{item['case_id']}|{item['title']}|{short}", item["encoders"][short]["p_greater"]))
            else:
                f4_ctrl.append((f"{item['case_id']}|{item['title']}|{short}", item["encoders"][short]["p_two_sided"]))

    # Family 5: Catalog-wide directional-axis tests (3 axes x 4 encoders x 2 contrasts = 24 tests)
    f5 = catalog_axis_tests_flat

    # Family 6: Novelty asymmetry (6 main reps x 2 contrasts = 12 tests)
    f6 = nov_asym_era_tests + nov_asym_arc_tests

    # Pooled across ALL 108 primary tests (F1_1s + F2_era + F2_arc + F3 + F4_shift + F5) for reference
    pooled = f1_1s + f2_era + f2_arc + f3 + f4_shift + f5

    out = {
        "schema": "qotsa-directional-axis-and-fdr-v1",
        "status": "local_models_only",
        "axes_note": AXES_NOTE,
        "axes_sha256": hashlib.sha256(json.dumps({"song": SONG_AXES, "catalog": CATALOG_AXES}, sort_keys=True).encode()).hexdigest(),
        "axes_sha256_as_run": AXES_SHA256_AS_RUN,
        "corrections": CORRECTIONS,
        "synthetic_clean_trajectory_check": synthetic_clean_trajectory_check(),
        "real_corpus_reversal_invariance_audit": reversal_audit,
        "song_specific_axes_design": SONG_AXES,
        "song_specific_axis_results": song_axis_results,
        "catalog_axes_design": CATALOG_AXES,
        "catalog_axis_results": catalog_axis_results,
        "novelty_asymmetry_results": nov_asym,
        "multiple_comparison_families": {
            "main_trajectories_era_one_sided": pack_family("Main trajectories era (one-sided, 6 reps x 3 metrics)", f1_1s),
            "main_trajectories_era_two_sided": pack_family("Main trajectories era (two-sided, 6 reps x 3 metrics)", f1_2s),
            "openai_dimensions_era": pack_family("OpenAI dimensions era (one-sided, 8 variants x 3 metrics)", f2_era),
            "openai_dimensions_arc": pack_family("OpenAI dimensions arc separation (two-sided, 8 variants x 3 metrics)", f2_arc),
            "reader_arcs_and_subtopics": pack_family("Reader arcs and subtopics (14 tests)", f3),
            "song_specific_axes_expected_shift": pack_family("Song-specific axes, expected shift (3 songs x 4 encoders)", f4_shift),
            "song_specific_axes_persistence_controls": pack_family("Song-specific axes, persistence controls (3 songs x 4 encoders)", f4_ctrl),
            "catalog_wide_axes": pack_family("Catalog-wide axes (3 axes x 4 encoders x 2 contrasts)", f5),
            "novelty_asymmetry_main": pack_family("Late-minus-early novelty asymmetry (6 main reps x 2 contrasts)", f6),
            "pooled_all_primary": pack_family("Pooled primary tests (116 tests)", pooled),
        },
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print("WROTE:", OUT)

    # Print concise summary to stdout
    print("\n=== Synthetic Clean A->B Trajectory Check ===")
    print(json.dumps(out["synthetic_clean_trajectory_check"], indent=2))
    print("\n=== Real QOTSA Reversal-Invariance Audit ===")
    print(json.dumps(reversal_audit, indent=2))
    print("\n=== Song-Specific Directional Axes (6 Close-Reading Songs) ===")
    for item in song_axis_results:
        print(f"\n{item['case_id']} {item['title']} ({item['year']}, k={item['blocks']}, expected={item['expected']}):")
        for short, r in item["encoders"].items():
            print(f"  {short:10s} rho={r['rho']:+.4f} (rev={r['reversed_rho_check']:+.4f}) pct={r['percentile']:.4f} p_gt={r['p_greater']:.4f} end-start={r['end_minus_start']:+.4f}")
    print("\n=== Catalog-Wide Directional Axes (87 songs, k>=3) ===")
    for ax_id, ax_res in catalog_axis_results.items():
        print(f"\nAxis: {ax_id}")
        for short, r in ax_res["encoders"].items():
            ep = r["era_test_within_block_terciles"]
            print(f"  {short:10s} era(E={r['median_percentile_early']:.3f}, L={r['median_percentile_late']:.3f}, p_2s={ep['p_two_sided']:.4f}) | arc(Y={r['median_percentile_arc_yes']:.3f}, N={r['median_percentile_arc_no']:.3f}, MW_p={r['arc_mannwhitney_p_two_sided']:.4f}, |rho|_p={r['abs_rho_arc_mannwhitney_p_two_sided']:.4f})")
    print("\n=== Multiple Comparison Summary ===")
    for k, fam in out["multiple_comparison_families"].items():
        print(f"  {k:40s} m={fam['n_tests']:3d} raw<0.05:{fam['n_raw_lt_0_05']:2d} BH<0.05:{fam['n_bh_lt_0_05']:2d} Holm<0.05:{fam['n_holm_lt_0_05']:2d}")


if __name__ == "__main__":
    main()

"""How much do the stanza-trajectory results depend on where the lyrics are cut?

prepare_catalogue.py cuts every lyric into blocks of six consecutive non-empty
lines, ignoring LRCLIB's blank lines. This script repeats the era tests for
novelty, recurrence and drift, and the six song axes, with other cuts: the
blank-line stanzas, other block lengths, and six-line blocks that start later.

Only the three local encoders and TF-IDF are covered. The two OpenAI models
would need new paid requests. No API calls; the output holds counts and
aggregates only, no lyrics.

Usage
  python cut_sensitivity.py
"""
from pathlib import Path
import collections
import itertools
import json
import os
import random

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
from scipy.stats import rankdata
from sklearn.feature_extraction.text import TfidfVectorizer

from directional_axis_and_fdr import (
    BASE, ERAS, LOCAL_ENCODERS, MANIFEST, MODEL_CACHE, NULL_SAMPLES, PERMUTATIONS,
    PRIVATE, SEED, SEGMENTS, SONG_AXES, axis_trend_perm, bh_fdr, era,
)

OUT = BASE / "cut-sensitivity.json"
HUB = Path.home() / ".cache/huggingface/hub"
ENCODERS = ("e5_large", "e5_small", "minilm")
METRICS = ("novelty", "recurrence", "drift_percentile")


def sung_lines(record):
    return [l["text"] for l in record["lines"] if l["text"].strip() and not l["is_section_label"]]


def every(n, start=0):
    def cut(record):
        lines = sung_lines(record)
        head = [lines[:start]] if start else []
        return [b for b in head + [lines[i:i + n] for i in range(start, len(lines), n)] if b]
    return cut


def stanzas(record):
    out, current = [], []
    for line in record["lines"]:
        if not line["text"].strip():
            if current:
                out.append(current)
            current = []
        elif not line["is_section_label"]:
            current.append(line["text"])
    return out + [current] if current else out


def stanzas_or_six(record):
    found = stanzas(record)
    return found if len(found) > 1 else every(6)(record)


CUTS = {
    "six_lines": every(6),
    "stanzas": stanzas,
    "stanzas_or_six_lines": stanzas_or_six,
    **{f"{n}_lines": every(n) for n in (3, 4, 5, 7, 8, 10)},
    **{f"six_lines_start_{s}": every(6, s) for s in range(1, 6)},
}


class Encoder:
    def __init__(self):
        self.models, self.vectors = {}, {}

    def load(self, short):
        import torch
        from sentence_transformers import SentenceTransformer
        model_id, prefix, _, own_cache = LOCAL_ENCODERS[short]
        root = (MODEL_CACHE if own_cache else HUB) / ("models--" + model_id.replace("/", "--"))
        revision = (root / "refs/main").read_text().strip()
        model = SentenceTransformer(str(root / "snapshots" / revision), local_files_only=True,
                                    device="mps" if torch.backends.mps.is_available() else "cpu")
        if short == "minilm":
            model.max_seq_length = 256
        self.models[short] = (model, prefix)

    def __call__(self, short, texts):
        if short not in self.models:
            self.load(short)
        model, prefix = self.models[short]
        new = [t for t in dict.fromkeys(texts) if (short, t) not in self.vectors]
        if new:
            z = model.encode([prefix + t for t in new], batch_size=16, normalize_embeddings=True, show_progress_bar=False)
            for text, v in zip(new, np.asarray(z, float)):
                self.vectors[short, text] = v / np.linalg.norm(v)
        return np.array([self.vectors[short, t] for t in texts])


def tfidf(texts):
    x = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1).fit_transform(texts).toarray()
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def song_metrics(V, rng):
    """Same definitions as arc_trajectories.song_metrics, vectorized over the shuffles."""
    k = len(V)
    if k < 2:
        return {}
    D = 1 - np.clip(V @ V.T, -1, 1)
    i, j = np.triu_indices(k, 1)
    mean_distance = D[i, j].mean()
    if mean_distance <= 1e-9:
        return {}
    novelty = np.array([D[r, :r].min() / mean_distance for r in range(1, k)])
    out = {"novelty": float(novelty.mean()), "recurrence": float((novelty < 0.5).mean())}
    if k >= 3:
        lag_rank = np.zeros(k)
        lags = np.abs(i - j)
        lag_rank[lags] = rankdata(lags)
        d = rankdata(D[i, j])
        d = (d - d.mean()) / np.linalg.norm(d - d.mean())
        order = np.array(list(itertools.permutations(range(k)))) if k <= 6 else rng.permuted(
            np.tile(np.arange(k), (NULL_SAMPLES, 1)), axis=1)
        def rho(position):
            r = lag_rank[np.abs(position[:, i] - position[:, j])]
            r = r - r.mean(axis=1, keepdims=True)
            return (r @ d) / np.linalg.norm(r, axis=1)
        observed, null = rho(np.arange(k)[None])[0], rho(order)
        out["drift_percentile"] = float(((null < observed - 1e-9).sum() + 0.5 * (np.abs(null - observed) <= 1e-9).sum()) / len(null))
    return out


def era_test(values, eras, strata, rng):
    """arc_trajectories.stratified_perm: late minus early median, periods shuffled within strata."""
    values, eras, strata = np.array(values), np.array(eras), np.array(strata)
    observed = np.median(values[eras == "tardía"]) - np.median(values[eras == "temprana"])
    late, early = [], []
    for s in np.unique(strata):
        rows = np.flatnonzero(strata == s)
        n_late, n_early = (eras[rows] == "tardía").sum(), (eras[rows] == "temprana").sum()
        shuffled = rng.permuted(np.tile(rows, (PERMUTATIONS, 1)), axis=1)
        late.append(shuffled[:, :n_late])
        early.append(shuffled[:, n_late:n_late + n_early])
    null = np.median(values[np.hstack(late)], axis=1) - np.median(values[np.hstack(early)], axis=1)
    return {"late_minus_early_median": round(float(observed), 4),
            "p_greater": round(float(((null >= observed - 1e-12).sum() + 1) / (PERMUTATIONS + 1)), 4),
            "p_less": round(float(((null <= observed + 1e-12).sum() + 1) / (PERMUTATIONS + 1)), 4)}


def terciles(sizes):
    lo, hi = np.quantile(list(sizes.values()), [1 / 3, 2 / 3])
    return {s: int(v > lo) + int(v > hi) for s, v in sizes.items()}


def main():
    manifest = {t["song_id"]: t for t in json.loads(MANIFEST.read_text())}
    records = [json.loads(l) for l in (PRIVATE / "corpus.jsonl").read_text().splitlines()]
    records = [r for r in records if r["status"] != "instrumental"]
    songs = [r["song_id"] for r in records]
    period = {s: era(manifest[s]["year"]) for s in songs}
    published = collections.defaultdict(list)
    for s in sorted(json.loads(SEGMENTS.read_text()), key=lambda s: (s["song_id"], s["index"])):
        published[s["song_id"]].append(s["text"])
    assert all(published[r["song_id"]] == ["\n".join(b) for b in every(6)(r)] for r in records)

    real = {r["song_id"]: stanzas(r) for r in records}
    checked = inside = 0
    for r in records:
        if len(real[r["song_id"]]) > 1:
            boundaries = set(np.cumsum([len(b) for b in real[r["song_id"]]]))
            cuts_here = range(6, len(sung_lines(r)), 6)
            checked += len(cuts_here)
            inside += sum(c not in boundaries for c in cuts_here)

    encode = Encoder()
    axes = {}
    for axis in SONG_AXES:
        for short in LOCAL_ENCODERS:
            a, b = (encode(short, axis[pole]).mean(axis=0) for pole in ("pole_a", "pole_b"))
            axes[axis["song_id"], short] = (b - a) / np.linalg.norm(b - a)

    report = {}
    for name, cut in CUTS.items():
        rng = np.random.default_rng(SEED)
        blocks = {r["song_id"]: ["\n".join(b) for b in cut(r)] for r in records}
        flat = [t for s in songs for t in blocks[s]]
        ends = np.cumsum([len(blocks[s]) for s in songs])
        rows = {s: slice(e - len(blocks[s]), e) for s, e in zip(songs, ends)}
        usable = {s: len(blocks[s]) for s in songs if len(blocks[s]) > 1}
        stratum = terciles(usable)
        entry = {
            "units": len(flat),
            "songs_with_two_or_more": len(usable),
            "songs_with_three_or_more": sum(k >= 3 for k in usable.values()),
            "songs_by_period": dict(collections.Counter(period[s] for s in usable)),
            "units_equal_to_a_stanza": sum(b.split("\n") in real[s] for s in songs for b in blocks[s]),
            "representations": {},
        }
        tests = []
        for short in (*ENCODERS, "tfidf"):
            V = tfidf(flat) if short == "tfidf" else encode(short, flat)
            per_song = {s: song_metrics(V[rows[s]], rng) for s in usable}
            entry["representations"][short] = {}
            for metric in METRICS:
                ids = [s for s in usable if metric in per_song[s]]
                values = [per_song[s][metric] for s in ids]
                test = era_test(values, [period[s] for s in ids], [stratum[s] for s in ids], rng)
                cell = {"n": len(ids), "median_all": round(float(np.median(values)), 4),
                        "per_era_median": {e: round(float(np.median([v for v, s in zip(values, ids) if period[s] == e])), 4) for e in ERAS},
                        "era_test_within_unit_terciles": test,
                        "p_in_expected_direction": test["p_less" if metric == "recurrence" else "p_greater"]}
                if metric == "drift_percentile":
                    cell["share_above_half"] = round(float(np.mean(np.array(values) > 0.5)), 4)
                entry["representations"][short][metric] = cell
                tests.append(cell)
        for cell, q in zip(tests, bh_fdr([c["p_in_expected_direction"] for c in tests])):
            cell["bh_q_over_12_tests"] = round(float(q), 4)

        shuffler = random.Random(SEED)
        entry["song_axes"] = {}
        for axis in SONG_AXES:
            texts = blocks[axis["song_id"]]
            result = {"units": len(texts), "expected": axis["expected"], "encoders": {}}
            if len(texts) >= 3:
                for short in LOCAL_ENCODERS:
                    t = axis_trend_perm(encode(short, texts), axes[axis["song_id"], short], shuffler)
                    result["encoders"][short] = {k: t[k] for k in ("rho", "percentile", "p_greater", "p_two_sided")}
            entry["song_axes"][axis["title"]] = result
        turns = [(axis["title"], short) for axis in SONG_AXES if axis["expected"].startswith("positive") for short in LOCAL_ENCODERS
                 if entry["song_axes"][axis["title"]]["encoders"]]
        for (title, short), q in zip(turns, bh_fdr([entry["song_axes"][t]["encoders"][s]["p_greater"] for t, s in turns])):
            entry["song_axes"][title]["encoders"][short]["bh_q_over_expected_turns"] = round(float(q), 4)
        report[name] = entry
        print(name, entry["units"], {s: [m[k]["p_in_expected_direction"] for k in METRICS] for s, m in entry["representations"].items()}, flush=True)

    rng = np.random.default_rng(SEED)
    lines = {s: manifest[s]["sung_line_count"] for s in songs}
    repeated = [manifest[s]["repeat_fraction"] for s in songs]
    strata = terciles(lines)
    OUT.write_text(json.dumps({
        "schema": "qotsa-cut-sensitivity-v1",
        "status": "post_hoc_exploratory",
        "definitions": {
            "six_lines": "The published cut: blocks of six consecutive non-empty lines, 513 blocks.",
            "stanzas": "Split at LRCLIB's blank lines. Lyrics without blank lines are a single unit and drop out.",
            "stanzas_or_six_lines": "Split at blank lines, or every six lines in lyrics without any.",
            "n_lines": "Blocks of n consecutive non-empty lines.",
            "six_lines_start_s": "Six-line blocks after a first block of s lines.",
            "p_in_expected_direction": "One-sided: novelty and drift rise, recurrence falls, from 1998-2002 to 2013-2023.",
            "not_covered": "OpenAI text-embedding-3-small and -large were not re-run.",
            "recomputed": "Vectors were recomputed. The published cut reproduces; the drift p in E5 large comes out at 0.047 instead of 0.068, and neither survives correction.",
        },
        "repeated_lines_without_any_cut": {
            "per_era_median": {e: round(float(np.median([v for v, s in zip(repeated, songs) if period[s] == e])), 4) for e in ERAS},
            "era_test_within_line_count_terciles": era_test(repeated, [period[s] for s in songs], [strata[s] for s in songs], rng),
        },
        "published_cut_against_blank_lines": {
            "lyrics_without_blank_lines": dict(collections.Counter(period[s] for s in songs if len(real[s]) == 1)),
            "cuts_in_lyrics_with_blank_lines": checked,
            "of_those_inside_a_stanza": inside,
        },
        "cuts": report,
    }, ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    main()

"""How far does each result of the QOTSA essay hold?

Written after the review of 29 December 2026. Nothing here replaces the published
files; it tests the claims the essay makes from them:

  repeated_lines            the count that needs no model, per album
  all_tests_corrected       novelty and recurrence when the 116 main tests are corrected together
  album_as_the_unit         the era tests with albums, not songs, as the unit
  without_repeated_lines    how much of the novelty rise is left once literal repetition is discounted
  song_axes                 exact p-values, one stanza dropped at a time, every other cut, and what each control could show
  catalogue_axes            which way the lyrics with an arc lean
  sentence_test             the 70 audited pairs, why the others were rejected, and what the audit selects for
  e5_large_instruction      E5 large with and without the instruction written for the sentence test
  cosine_reference          how alike two different stanzas of one song are
  triplets                  the margins behind the counts for the two OpenAI models

No API calls and no lyrics in the output. Needs the private cache for the parts
that embed stanzas again, and the local models of cut_sensitivity.py plus
BAAI/bge-reranker-v2-m3.

Usage
  python robustness_checks.py
"""
from pathlib import Path
import collections
import itertools
import json
import math
import os
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import statsmodels.api as sm
from scipy.stats import rankdata

import cut_sensitivity as cut
from directional_axis_and_fdr import (
    BASE, ERAS, LOCAL_ENCODERS, MANIFEST, MODEL_CACHE, PERMUTATIONS, PRIVATE, SEED, SONG_AXES, bh_fdr, era,
)

BENCHMARK = BASE / "synthetic-relational-benchmark"
sys.path.insert(0, str(BENCHMARK))
import run_benchmark as bench

OUT = BASE / "robustness-checks.json"
YEARS = (1998, 2000, 2002, 2005, 2007, 2013, 2017, 2023)
MEASURES = {"novelty": 1, "recurrence": -1}
FINE_PERMUTATIONS = 2_000_000
RANDOM_ORDERS = 2_000_000
EXHAUSTIVE_UP_TO = 10
OPENAI_BLOCKS = {"small": "small-blocks-1024.npz", "large": "large-blocks-1024.npz"}
E5_LARGE = "intfloat/multilingual-e5-large-instruct"
E5_INSTRUCTIONS = {
    "written_for_this_test": bench.MODEL_REGISTRY["e5_large"][2][1],
    "authors_web_search": "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: ",
    "authors_similar_text": "Instruct: Retrieve semantically similar text.\nQuery: ",
    "none": "",
}


def r4(x):
    return round(float(x), 4)


# --- songs and albums ---------------------------------------------------------

def album_medians(values, year):
    return {y: float(np.median([v for s, v in values.items() if year[s] == y])) for y in YEARS}


def album_tests(values, year, sign):
    """One-sided tests in the expected direction (sign=1 rises, sign=-1 falls), albums as the unit."""
    by_album = {y: np.array([v for s, v in values.items() if year[s] == y]) for y in YEARS}
    medians = album_medians(values, year)

    def late_minus_early(late, early):
        return sign * (np.median(np.concatenate([by_album[y] for y in late])) - np.median(np.concatenate([by_album[y] for y in early])))

    ends = [medians[y] for y in YEARS[:3] + YEARS[5:]]
    observed = sign * (np.median(ends[3:]) - np.median(ends[:3]))
    splits = [sign * (np.median([ends[i] for i in late]) - np.median([ends[i] for i in range(6) if i not in late]))
              for late in itertools.combinations(range(6), 3)]

    r = rankdata([medians[y] for y in YEARS])
    r = r - r.mean()
    t = np.arange(8) - 3.5
    orders = np.array(list(itertools.permutations(range(8))))
    rho = sign * (r[orders] @ t) / (np.linalg.norm(r) * np.linalg.norm(t))

    observed_labels = late_minus_early(YEARS[5:], YEARS[:3])
    labels = [late_minus_early(late, early) for late in itertools.combinations(YEARS, 3)
              for early in itertools.combinations([y for y in YEARS if y not in late], 3)]
    return {
        "album_medians": {str(y): r4(v) for y, v in medians.items()},
        "three_early_against_three_late": {"splits": len(splits), "lowest_possible_p": r4(1 / len(splits)),
                                           "p": r4(np.mean(np.array(splits) >= observed - 1e-12))},
        "trend_over_eight_albums": {"orders": len(orders), "spearman": r4(sign * rho[0]), "p": r4(np.mean(rho >= rho[0] - 1e-12))},
        "period_labels_over_eight_albums": {"assignments": len(labels), "p": r4(np.mean(np.array(labels) >= observed_labels - 1e-12))},
    }


def finer_era_p(songs, year, reps):
    """One-sided p of novelty and recurrence with FINE_PERMUTATIONS shuffles instead of 20,000; same test, same strata."""
    ids = list(songs)
    period = np.array([era(year[s]) for s in ids])
    stratum = cut.terciles({s: songs[s]["blocks"] for s in ids})
    strata = np.array([stratum[s] for s in ids])
    values = {(rep, m): np.array([songs[s][rep][m] for s in ids]) for rep in reps for m in MEASURES}

    def shift(v, late, early):
        return np.median(v[late], axis=-1) - np.median(v[early], axis=-1)

    observed = {k: shift(v, period == "tardía", period == "temprana") for k, v in values.items()}
    hits = dict.fromkeys(values, 0)
    rng = np.random.default_rng(SEED)
    chunk = 100_000
    for _ in range(FINE_PERMUTATIONS // chunk):
        late, early = [], []
        for s in np.unique(strata):
            rows = np.flatnonzero(strata == s)
            n_late, n_early = (period[rows] == "tardía").sum(), (period[rows] == "temprana").sum()
            shuffled = rng.permuted(np.tile(rows, (chunk, 1)), axis=1)
            late.append(shuffled[:, :n_late])
            early.append(shuffled[:, n_late:n_late + n_early])
        late, early = np.hstack(late), np.hstack(early)
        for k, v in values.items():
            hits[k] += int((MEASURES[k[1]] * (shift(v, late, early) - observed[k]) >= -1e-12).sum())
    return {f"{rep}|{m}|era_1s": (n + 1) / (FINE_PERMUTATIONS + 1) for (rep, m), n in hits.items()}


def likeness_within_albums(values, year):
    """ICC of songs within an album once the period mean is removed."""
    groups = [np.array([v for s, v in values.items() if year[s] == y]) for y in YEARS]
    n, k = sum(map(len, groups)), len(groups)
    within = sum(((g - g.mean()) ** 2).sum() for g in groups) / (n - k)
    between = 0.0
    for period in ERAS:
        mine = [g for g, y in zip(groups, YEARS) if era(y) == period]
        centre = np.concatenate(mine).mean()
        between += sum(len(g) * (g.mean() - centre) ** 2 for g in mine)
    between /= k - len(ERAS)
    return r4((between - within) / (between + (n / k - 1) * within))


# --- the novelty rise without literal repetition ------------------------------

def rise(y, late, covariates):
    fit = sm.OLS(y, sm.add_constant(np.column_stack([late, *covariates]))).fit(cov_type="HC3")
    return float(fit.params[1]), float(fit.pvalues[1])


def freedman_lane(y, late, middle, covariates, strata, rng):
    """One-sided p for the late-minus-early coefficient, residuals shuffled within thirds of stanza count."""
    reduced = np.column_stack([np.ones(len(y)), *covariates])
    fitted = reduced @ np.linalg.pinv(reduced) @ y
    residual = y - fitted
    row = np.linalg.pinv(np.column_stack([np.ones(len(y)), late, middle, *covariates]))[1]
    order = np.zeros((PERMUTATIONS, len(y)), int)
    for s in np.unique(strata):
        members = np.flatnonzero(strata == s)
        order[:, members] = rng.permuted(np.tile(members, (PERMUTATIONS, 1)), axis=1)
    null = (fitted[None, :] + residual[order]) @ row
    return r4((np.sum(null >= row @ y - 1e-12) + 1) / (PERMUTATIONS + 1))


def without_repeated_lines(trajectories, manifest, records, encode):
    songs = list(trajectories["songs"])
    period = np.array([era(manifest[s]["year"]) for s in songs])
    late, middle = (period == "tardía").astype(float), (period == "media").astype(float)
    repeated = np.array([manifest[s]["repeat_fraction"] for s in songs])
    blocks = np.array([trajectories["songs"][s]["blocks"] for s in songs], float)
    lo, hi = np.quantile(blocks, [1 / 3, 2 / 3])
    third = (blocks > lo).astype(int) + (blocks > hi).astype(int)
    lengths = {"log_stanza_count": [np.log(blocks)],
               "thirds_of_stanza_count": [(third == 1).astype(float), (third == 2).astype(float)]}
    ends = period != "media"

    adjusted = {}
    for rep in trajectories["main_representations"]:
        y = np.array([trajectories["songs"][s][rep]["novelty"] for s in songs])
        entry = {}
        for name, length in lengths.items():
            here = [c[ends] for c in length]
            before, p_before = rise(y[ends], late[ends], here)
            after, p_after = rise(y[ends], late[ends], here + [repeated[ends]])
            entry[name] = {"rise": r4(before), "p": r4(p_before), "rise_with_repetition_held_fixed": r4(after), "p_with_repetition": r4(p_after),
                           "share_left": round(after / before, 2)}
        entry["thirds_of_stanza_count"]["permutation_p_one_sided_all_songs"] = freedman_lane(
            y, late, middle, lengths["thirds_of_stanza_count"] + [repeated], third, np.random.default_rng(SEED))
        adjusted[rep] = entry

    removed = {}
    for rep in (*cut.ENCODERS, "tfidf"):
        found = {}
        for name in ("all_lines", "first_occurrences_only"):
            lines = {r["song_id"]: cut.sung_lines(r) for r in records}
            if name == "first_occurrences_only":
                lines = {s: list(dict.fromkeys(l)) for s, l in lines.items()}
            pieces = {s: ["\n".join(l[i:i + 6]) for i in range(0, len(l), 6)] for s, l in lines.items()}
            flat = [b for s in pieces for b in pieces[s]]
            V = cut.tfidf(flat) if rep == "tfidf" else encode(rep, flat)
            y, x, n, at = [], [], [], 0
            for s, b in pieces.items():
                metrics = cut.song_metrics(V[at:at + len(b)], np.random.default_rng(SEED))
                at += len(b)
                if metrics and era(manifest[s]["year"]) != "media":
                    y.append(metrics["novelty"])
                    x.append(float(era(manifest[s]["year"]) == "tardía"))
                    n.append(math.log(len(b)))
            found[name] = (*rise(np.array(y), np.array(x), [np.array(n)]), len(y))
        (before, p_before, n_before), (after, p_after, n_after) = found["all_lines"], found["first_occurrences_only"]
        removed[rep] = {"rise": r4(before), "p": r4(p_before), "songs": n_before,
                        "rise_after_removing_repeated_lines": r4(after), "p_after": r4(p_after), "songs_after": n_after,
                        "share_left": round(after / before, 2)}
    return {
        "rise": "Late minus early novelty in a linear model with stanza count held fixed, songs of 1998-2002 and 2013-2023. HC3 two-sided p.",
        "repetition_held_fixed": adjusted,
        "repeated_lines_removed": {
            "definition": "Every line identical to an earlier one is dropped, the lyric is cut again every six lines and embedded again; log stanza count held fixed. OpenAI's two models were not re-run.",
            **removed},
    }


# --- song axes ----------------------------------------------------------------

def order_p(projections, seed=SEED):
    """p of the stanza order on an axis: every reordering up to ten stanzas, two million random ones above."""
    k = len(projections)
    r = rankdata(projections)
    r = r - r.mean()
    t = np.arange(k) - (k - 1) / 2
    scale = np.linalg.norm(r) * np.linalg.norm(t)
    observed = (r @ t) / scale
    exhaustive = k <= EXHAUSTIVE_UP_TO
    greater = two = n = 0
    if exhaustive:
        orders = itertools.permutations(range(k))
        while batch := list(itertools.islice(orders, 200_000)):
            x = (r[np.array(batch, dtype=np.int8)] @ t) / scale
            n, greater, two = n + len(x), greater + int((x >= observed - 1e-9).sum()), two + int((np.abs(x) >= abs(observed) - 1e-9).sum())
    else:
        rng = np.random.default_rng(seed)
        for _ in range(RANDOM_ORDERS // 200_000):
            x = (rng.permuted(np.tile(r, (200_000, 1)), axis=1) @ t) / scale
            n, greater, two = n + len(x), greater + int((x >= observed - 1e-9).sum()), two + int((np.abs(x) >= abs(observed) - 1e-9).sum())
        greater, two, n = greater + 1, two + 1, n + 1
    return {"stanzas": k, "rho": r4(observed), "p_one_sided": round(greater / n, 5), "p_two_sided": round(two / n, 5),
            "every_order": exhaustive}


def song_axes(published, records, encode):
    results = {s["title"]: s for s in published["song_specific_axis_results"]}
    turns = [(t, e) for t, s in results.items() if s["expected"].startswith("positive") for e in LOCAL_ENCODERS]
    exact = {t: {e: order_p(s["encoders"][e]["projections"]) for e in LOCAL_ENCODERS} for t, s in results.items()}
    p = {turn: exact[turn[0]][turn[1]]["p_one_sided"] for turn in turns}

    def corrected(changes):
        q = bh_fdr([{**p, **changes}[turn] for turn in turns])
        return dict(zip(turns, q))

    q = corrected({})
    for (title, encoder), value in q.items():
        exact[title][encoder]["q_over_12_turn_tests"] = value

    target = ("Fortress", "bge_m3")
    projections = {e: results["Fortress"]["encoders"][e]["projections"] for e in LOCAL_ENCODERS}
    dropped = []
    for i in range(len(projections["bge_m3"])):
        without = {e: order_p(v[:i] + v[i + 1:]) for e, v in projections.items()}
        dropped.append({
            "stanza": i + 1,
            "rho": without["bge_m3"]["rho"],
            "p": without["bge_m3"]["p_one_sided"],
            "q_if_only_this_test_changes": corrected({target: without["bge_m3"]["p_one_sided"]})[target],
            "q_if_dropped_in_the_four_models": corrected({("Fortress", e): w["p_one_sided"] for e, w in without.items()})[target],
        })

    lyrics = {r["song_id"]: r for r in records}
    turning = [axis for axis in SONG_AXES if axis["expected"].startswith("positive")]
    fortress = lyrics[next(axis["song_id"] for axis in turning if axis["title"] == "Fortress")]
    by_cut, other_survivors = {}, []
    for name, how in cut.CUTS.items():
        if len(how(fortress)) < 3 or (name != "six_lines" and how(fortress) == cut.every(6)(fortress)):
            continue
        tests = {}
        for axis in turning:
            texts = ["\n".join(b) for b in how(lyrics[axis["song_id"]])]
            for e in LOCAL_ENCODERS:
                a, b = (encode(e, axis[pole]).mean(axis=0) for pole in ("pole_a", "pole_b"))
                tests[axis["title"], e] = order_p((encode(e, texts) @ (b - a)).tolist())
        q = dict(zip(tests, bh_fdr([v["p_one_sided"] for v in tests.values()])))
        by_cut[name] = {e: {**{k: tests["Fortress", e][k] for k in ("stanzas", "rho", "p_one_sided", "every_order")},
                            "q_over_12_turn_tests": q["Fortress", e]} for e in LOCAL_ENCODERS}
        other_survivors += [f"{name}|{t}|{e}" for (t, e), v in q.items() if v < 0.05 and t != "Fortress"]
    survives = {e: [name for name, r in by_cut.items() if r[e]["q_over_12_turn_tests"] < 0.05] for e in LOCAL_ENCODERS}

    return {
        "axes_written_after_reading": "The reading of 'Fortress' was published on 3 November 2026 (commit 914b40d4). The axes entered the repository on 29 December, together with their results (commit 31232ff5), so the history cannot show which came first.",
        "p_values": "One-sided for the expected turns, two-sided for the controls. The published file drew 2,000 random orders.",
        "songs": exact,
        "fortress_bge_m3_without_one_stanza": dropped,
        "fortress_by_cut": {"note": "The transcription has no blank lines in this lyric, so the two cuts by stanza do not apply. Each cut is corrected over its own twelve turn tests.",
                            "survives_correction": survives, "other_turns_that_survive": other_survivors, "cuts": by_cut},
        "controls": {t: {"stanzas": s["blocks"], "lowest_possible_two_sided_p": round(2 / math.factorial(s["blocks"]), 6),
                         "could_reach_0_05": 2 / math.factorial(s["blocks"]) < 0.05}
                     for t, s in results.items() if not s["expected"].startswith("positive")},
    }


def catalogue_axes(published):
    q = {r["test"]: r["bh_q"] for r in published["multiple_comparison_families"]["catalog_wide_axes"]["rows"]}
    return {
        "expected": "Lyrics with an arc further along the axis than the rest.",
        "axes": {axis: {e: {"median_percentile_with_arc": c["median_percentile_arc_yes"], "median_percentile_without": c["median_percentile_arc_no"],
                            "p_two_sided": c["arc_mannwhitney_p_two_sided"], "q_over_24_tests": q[f"{axis}|{e}|arc"]}
                        for e, c in result["encoders"].items()}
                 for axis, result in published["catalog_axis_results"].items()},
    }


# --- the sentence test --------------------------------------------------------

def accuracy(items, scores, subset):
    out = {}
    for name, part in (("overall", None), *((c, c) for c in bench.CATEGORIES)):
        chosen = [i for i in items if i["id"] in subset and (part is None or i["category"] == part)]
        if chosen:
            margins = [[scores[c["comp_id"]][0] - scores[c["comp_id"]][1] for c in i["comparisons"]] for i in chosen]
            mean, interval = bench.item_cluster_bootstrap([np.mean(np.array(m) > 1e-12) for m in margins])
            out[name] = {"pairs": len(chosen), "accuracy": mean, "ci95": interval}
    return out


def per_pair(items, scores, subset):
    return [float(np.mean([scores[c["comp_id"]][0] > scores[c["comp_id"]][1] for c in i["comparisons"]])) for i in items if i["id"] in subset]


def sentence_test(items, audit):
    confirmed = set(audit["validated_item_ids"])
    everything = {i["id"] for i in items}
    kind = {i["id"]: i for i in items}
    passed = collections.Counter(kind[i]["subcategory"] for i in confirmed)
    reasons = {}
    for category in bench.CATEGORIES:
        failures = [(i["id"], f["reasons"]) for i in audit["excluded_items"] if i["category"] == category for f in i["failures"]]
        converse = [i for i, r in failures if "wrong_mutually_entailed" in r]
        paraphrase = [i for i, r in failures if any(x.endswith("not_entailed") for x in r)]
        reasons[category] = {
            "pairs": sum(i["category"] == category for i in items), "pairs_confirmed": sum(kind[i]["category"] == category for i in confirmed),
            "pairs_rejected": len({i for i, _ in failures}), "comparisons_rejected": len(failures),
            "wrong_sentence_taken_as_equivalent": {"comparisons": len(converse), "pairs": len(set(converse))},
            "own_paraphrase_not_accepted": {"comparisons": len(paraphrase), "pairs": len(set(paraphrase))},
        }

    scores = {}
    for key in ("bge_m3", "bge_reranker_v2_m3"):
        family, _, spec = bench.MODEL_REGISTRY[key]
        scores[key] = bench.score_crossencoder(items, spec)[0] if family == "crossencoder" else bench.score_biencoder(items, *spec)
    groups = {"confirmed_70": confirmed, "rejected_140": everything - confirmed, "all_210": everything}
    return {
        "auditor": audit["validator_model"],
        "protocol": "protocol.json makes the pairs with all four comparisons confirmed the primary set, and all 840 comparisons the sensitivity check.",
        "confirmed_by_type": {s: passed.get(s, 0) for s in sorted({i["subcategory"] for i in items})},
        "why_the_rest_failed": reasons,
        "what_the_audit_selects_for": "The auditor reads both sentences together, as a reranker does, so the pairs it confirms may be the easier ones for a reranker. The same comparison on the pairs it rejected does not have that problem.",
        "bge_reranker_minus_bge_m3": {
            name: {"bge_m3": accuracy(items, scores["bge_m3"], chosen), "bge_reranker_v2_m3": accuracy(items, scores["bge_reranker_v2_m3"], chosen),
                   "paired": bench.paired_item_bootstrap_and_perm(per_pair(items, scores["bge_reranker_v2_m3"], chosen), per_pair(items, scores["bge_m3"], chosen))}
            for name, chosen in groups.items()},
    }


def e5_large(items, audit, records):
    import torch
    from sentence_transformers import SentenceTransformer
    root = MODEL_CACHE / ("models--" + E5_LARGE.replace("/", "--"))
    model = SentenceTransformer(str(root / "snapshots" / (root / "refs/main").read_text().strip()), local_files_only=True,
                                device="mps" if torch.backends.mps.is_available() else "cpu")

    def vectors(texts, prefix=""):
        z = model.encode([prefix + t for t in texts], batch_size=16 if prefix.startswith("Instruct: Represent") else 64,
                         normalize_embeddings=True, show_progress_bar=False)
        return dict(zip(texts, np.asarray(z, np.float64)))

    confirmed = set(audit["validated_item_ids"])
    everything = {i["id"] for i in items}
    passages = vectors(sorted({t for i in items for t in (i["c1"], i["c2"])}))
    queries = sorted({c["query"] for i in items for c in i["comparisons"]})
    instructions, by_pair = {}, {}
    for name, prefix in E5_INSTRUCTIONS.items():
        q = vectors(queries, prefix)
        scores = {c["comp_id"]: (float(q[c["query"]] @ passages[i[c["right"]]]), float(q[c["query"]] @ passages[i[c["wrong"]]]))
                  for i in items for c in i["comparisons"]}
        by_pair[name] = {"confirmed_70": per_pair(items, scores, confirmed), "all_210": per_pair(items, scores, everything)}
        instructions[name] = {"instruction": prefix, "confirmed_70": accuracy(items, scores, confirmed), "all_210": accuracy(items, scores, everything)}
        if name != "written_for_this_test":
            instructions[name]["written_for_this_test_minus_this_one"] = {
                g: bench.paired_item_bootstrap_and_perm(by_pair["written_for_this_test"][g], by_pair[name][g]) for g in ("confirmed_70", "all_210")}

    probe = json.loads((BASE / "research-renewal/context-probe-design.json").read_text())["encoders"]["e5"]["instruction"]
    blocks = {r["song_id"]: ["\n".join(b) for b in cut.every(6)(r)] for r in records}
    z = vectors(sorted({b for v in blocks.values() for b in v}), probe)
    return instructions, between_stanzas({s: np.array([z[b] for b in v]) for s, v in blocks.items()}), probe


def between_stanzas(vectors):
    """Median over songs of the mean cosine between two different stanzas of the song."""
    means = []
    for V in vectors.values():
        if len(V) > 1:
            V = V / np.linalg.norm(V, axis=1, keepdims=True)
            i, j = np.triu_indices(len(V), 1)
            means.append(float((V @ V.T)[i, j].mean()))
    return r4(np.median(means))


def cosine_reference(records, e5_reference, e5_probe_instruction):
    segments = sorted(json.loads((PRIVATE / "segments.json").read_text()), key=lambda s: (s["song_id"], s["index"]))
    probe = json.loads((BASE / "research-renewal/context-probe-results.json").read_text())["reordered"]
    names = {"small": "small", "large": "large", "e5": "e5_large"}
    out = {}
    for short, name in names.items():
        reversed_cos = sorted({r["case_id"]: r["cos_original_reversed"] for r in probe if r["encoder"] == short}.values())
        if short == "e5":
            reference = e5_reference
        else:
            z = np.load(PRIVATE / "analysis" / OPENAI_BLOCKS[short], allow_pickle=True)
            at = {b: i for i, b in enumerate(z["ids"])}
            songs = collections.defaultdict(list)
            for s in segments:
                songs[s["song_id"]].append(z["vectors"][at[s["block_id"]]])
            reference = between_stanzas({s: np.array(v, float) for s, v in songs.items()})
        out[name] = {"same_passage_with_its_lines_reversed": [r4(reversed_cos[0]), r4(reversed_cos[-1])], "two_different_stanzas_of_a_song": reference}
    return {"definition": "Reversed: lowest and highest cosine of three six-line passages with their own lines in reverse order. Reference: mean cosine between different stanzas of a song, median over the songs. Both with the same model settings.",
            "e5_large_instruction_in_both": e5_probe_instruction, "models": out}


def triplets():
    found = {}
    for result in json.loads((BASE / "control-results.json").read_text())["results"]:
        found[result["encoder"]] = {row["test_id"]: row["cos_preserving"] - row["cos_changing"] for row in result["rows"]}
    small, large = (next(v for k, v in found.items() if size in k) for size in ("small", "large"))
    only_small = [t for t in small if small[t] > 0 >= large[t]]
    return {"right_out_of_12": {k: sum(m > 0 for m in v.values()) for k, v in found.items()},
            "right_in_small_and_wrong_in_large": {t: {"margin_small": round(small[t], 4), "margin_large": round(large[t], 4)} for t in only_small},
            "right_in_large_and_wrong_in_small": [t for t in small if large[t] > 0 >= small[t]]}


def main():
    manifest = {t["song_id"]: t for t in json.loads(MANIFEST.read_text())}
    trajectories = json.loads((BASE / "arc-trajectories.json").read_text())
    published = json.loads((BASE / "directional-axis-and-fdr.json").read_text())
    records = [json.loads(l) for l in (PRIVATE / "corpus.jsonl").read_text().splitlines()]
    records = [r for r in records if r["status"] != "instrumental"]
    items = json.loads((BENCHMARK / "items.json").read_text())["items"]
    audit = json.loads((BENCHMARK / "validation-deberta-v3.json").read_text())
    songs, main_reps = trajectories["songs"], trajectories["main_representations"]
    year = {s: manifest[s]["year"] for s in songs}

    repeated = {s: manifest[s]["repeat_fraction"] for s in songs}
    unit = {"repeated_lines": {"tests": album_tests(repeated, year, -1), "icc_within_period": likeness_within_albums(repeated, year)}}
    for measure, sign in MEASURES.items():
        unit[measure] = {}
        for rep in main_reps:
            values = {s: songs[s][rep][measure] for s in songs if measure in songs[s][rep]}
            unit[measure][rep] = {**album_tests(values, year, sign), "icc_within_period": likeness_within_albums(values, year)}

    rows = published["multiple_comparison_families"]["pooled_all_primary"]["rows"]
    distinct = {r["test"]: r["p_raw"] for r in rows}
    q_distinct = dict(zip(distinct, bh_fdr(list(distinct.values()))))
    q_all = {r["test"]: r["bh_q"] for r in rows}
    family = {r["test"]: r["bh_q"] for r in published["multiple_comparison_families"]["main_trajectories_era_one_sided"]["rows"]}
    together = {m: {rep: {"q_over_18": family[f"{rep}|{m}|era_1s"], "q_over_116": q_all[f"{rep}|{m}|era_1s"], "q_over_110_distinct": q_distinct[f"{rep}|{m}|era_1s"]}
                    for rep in main_reps} for m in (*MEASURES, "drift_percentile")}

    encode = cut.Encoder()
    discounted = without_repeated_lines(trajectories, manifest, records, encode)
    axes = song_axes(published, records, encode)
    encode.models.clear()

    finer = finer_era_p(songs, year, trajectories["representations"])
    for title, encoders in axes["songs"].items():
        for e, r in encoders.items():
            if "q_over_12_turn_tests" in r:
                finer |= {test: r["p_one_sided"] for test in distinct if test.endswith(f"|{title}|{e}")}
    q_finer = {r["test"]: q for r, q in zip(rows, bh_fdr([finer.get(r["test"], r["p_raw"]) for r in rows]))}
    finer_q = {m: {rep: round(q_finer[f"{rep}|{m}|era_1s"], 4) for rep in main_reps} for m in MEASURES}
    instructions, e5_reference, probe_instruction = e5_large(items, audit, records)

    OUT.write_text(json.dumps({
        "schema": "qotsa-robustness-checks-v1",
        "status": "post_hoc_after_the_review_of_2026_12_29",
        "repeated_lines": {"per_album_median": {str(y): r4(v) for y, v in album_medians(repeated, year).items()},
                           "per_period_median": {e: r4(np.median([v for s, v in repeated.items() if era(year[s]) == e])) for e in ERAS},
                           "note": "35% to 17% compares the first album with the last; 35% to 21% compares the first three with the last three."},
        "all_tests_corrected": {"note": "The 116 main tests repeat six: OpenAI's two models at 1,024 dimensions appear in two families. Without those six the counts are the same.",
                                "survive_over_116": {m: sum(v["q_over_116"] < 0.05 for v in r.values()) for m, r in together.items()},
                                "survive_over_110_distinct": {m: sum(v["q_over_110_distinct"] < 0.05 for v in r.values()) for m, r in together.items()}, **together,
                                "with_finer_p_values": {"what": "Several published p-values, drawn with 20,000 shuffles, sit next to the threshold. Here novelty and recurrence use 2,000,000 and the song axes use every reordering, or two million random ones for the one song with more than ten stanzas, over the same 116 tests.",
                                                        "survive_over_116": {m: sum(v < 0.05 for v in r.values()) for m, r in finer_q.items()}, "q_over_116": finer_q}},
        "album_as_the_unit": {"note": "Three albums against three allow 20 splits, so that test cannot go below 0.05. The other two use all eight albums.", **unit},
        "without_repeated_lines": discounted,
        "song_axes": axes,
        "catalogue_axes": catalogue_axes(published),
        "sentence_test": sentence_test(items, audit),
        "e5_large_instruction": instructions,
        "cosine_reference": cosine_reference(records, e5_reference, probe_instruction),
        "triplets": triplets(),
    }, ensure_ascii=False, indent=1) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()

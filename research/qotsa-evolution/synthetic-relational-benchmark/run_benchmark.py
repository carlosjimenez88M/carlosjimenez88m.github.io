"""Run the 210-item, 840-comparison synthetic relational retrieval benchmark.

Scores:
  - Baselines: Unigram word overlap (exact 0.500), Surface-position scorer (exact 0.500),
    TF-IDF (word 1-2 n-grams)
  - Local dense bi-encoders (4):
      BAAI/bge-m3
      intfloat/multilingual-e5-large-instruct
      intfloat/multilingual-e5-small
      sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
  - Local cross-encoder retrieval rerankers (2, primary f(q,c) + symmetrized sensitivity):
      BAAI/bge-reranker-v2-m3 (same XLM-RoBERTa-large backbone as BAAI/bge-m3)
      cross-encoder/ms-marco-MiniLM-L-6-v2
  - Independent NLI diagnostic reference (separate model family, not a retrieval reranker):
      MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli (scored from pre-scoring audit)

Also runnable as a standalone RAG regression test:
  python run_benchmark.py --out results.json
  python run_benchmark.py --models bge_m3 bge_reranker_v2_m3 --min-acc 0.75

Zero paid API calls. Uses only local cached models.
"""
from collections import Counter
from pathlib import Path
import argparse
import hashlib
import json
import math
import os
import re
import sys

import numpy as np
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
import torch
import torch.nn.functional as F
from sentence_transformers import CrossEncoder, SentenceTransformer

HERE = Path(__file__).resolve().parent
ITEMS_PATH = HERE / "items.json"
VAL_PATH = HERE / "validation-deberta-v3.json"
OUT_PATH = HERE / "results.json"

DEFAULT_MODEL_CACHE = Path(
    "/Users/carlosdaniel/Documents/Projects/Personal/carlosjimenez88m.github.io/.research-cache/fear-lyrics/model-cache"
)
MODEL_CACHE = Path(os.environ.get("QOTSA_MODEL_CACHE", str(DEFAULT_MODEL_CACHE)))
SEED = 20261103
N_BOOT = 10000
CATEGORIES = ("roles", "order", "condition")


def word_list(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def wilson_ci(k, n, z=1.959963984540054):
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def bh_fdr(pvals):
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    q = [0.0] * m
    prev = 1.0
    for rank_idx in range(m - 1, -1, -1):
        i = order[rank_idx]
        rank = rank_idx + 1
        val = min(prev, pvals[i] * m / rank)
        prev = val
        q[i] = round(min(1.0, val), 6)
    return q


def item_cluster_bootstrap(item_scores, seed=SEED, n_boot=N_BOOT):
    """Bootstrap mean across item-level values (each item is one cluster of 4 comparisons)."""
    arr = np.asarray(item_scores, dtype=float)
    n = len(arr)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return round(float(arr.mean()), 4), [round(float(lo), 4), round(float(hi), 4)]


def paired_item_bootstrap_and_perm(a_item, b_item, seed=SEED, n_boot=N_BOOT):
    """Paired difference (a - b) over items with bootstrap 95% CI and two-sided sign-flip p."""
    diff = np.asarray(a_item, dtype=float) - np.asarray(b_item, dtype=float)
    n = len(diff)
    obs = float(diff.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff[idx].mean(axis=1)
    lo, hi = np.quantile(boot_means, [0.025, 0.975])
    signs = rng.choice([-1.0, 1.0], size=(n_boot, n))
    perm_means = (signs * diff[None, :]).mean(axis=1)
    p_2s = float((np.sum(np.abs(perm_means) >= abs(obs) - 1e-12) + 1) / (n_boot + 1))
    return {
        "diff": round(obs, 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "p_2s_perm": round(p_2s, 6),
        "n_items": n,
    }


def score_unigram_overlap(items):
    """Jaccard similarity over word multisets (tie-split accuracy must equal 0.500)."""
    out = {}
    for it in items:
        w1, w2 = Counter(word_list(it["c1"])), Counter(word_list(it["c2"]))
        assert w1 == w2
        for comp in it["comparisons"]:
            wq = Counter(word_list(comp["query"]))
            def jac(wc):
                inter = sum((wq & wc).values())
                union = sum((wq | wc).values())
                return inter / union if union else 0.0
            s_r = jac(w1 if comp["right"] == "c1" else w2)
            s_w = jac(w2 if comp["right"] == "c1" else w1)
            out[comp["comp_id"]] = (s_r, s_w)
    return out


def score_surface_position(items):
    """Oracle that always chooses the candidate matching the query's left-to-right order."""
    out = {}
    for it in items:
        for comp in it["comparisons"]:
            if comp["surface_order"] == "congruent":
                out[comp["comp_id"]] = (1.0, 0.0)
            else:
                out[comp["comp_id"]] = (0.0, 1.0)
    return out


def score_tfidf_12(items):
    corpus = []
    for it in items:
        corpus.extend([it["c1"], it["c2"]])
        for comp in it["comparisons"]:
            corpus.append(comp["query"])
    vec = TfidfVectorizer(ngram_range=(1, 2), lowercase=True, sublinear_tf=True)
    vec.fit(corpus)
    out = {}
    for it in items:
        vc1, vc2 = vec.transform([it["c1"], it["c2"]])
        for comp in it["comparisons"]:
            vq = vec.transform([comp["query"]])
            s1 = float((vq @ vc1.T).toarray()[0, 0])
            s2 = float((vq @ vc2.T).toarray()[0, 0])
            out[comp["comp_id"]] = (s1, s2) if comp["right"] == "c1" else (s2, s1)
    return out


def score_biencoder(items, model_id, q_prefix="", d_prefix="", use_cache_folder=False, device="mps"):
    kwargs = {"device": device, "local_files_only": True}
    if use_cache_folder:
        kwargs["cache_folder"] = str(MODEL_CACHE)
    model = SentenceTransformer(model_id, **kwargs)
    unique_cands = sorted({t for it in items for t in (it["c1"], it["c2"])})
    unique_queries = sorted({c["query"] for it in items for c in it["comparisons"]})
    cand_vecs = model.encode(
        [d_prefix + t for t in unique_cands],
        normalize_embeddings=True,
        batch_size=64,
        show_progress_bar=False,
    )
    query_vecs = model.encode(
        [q_prefix + t for t in unique_queries],
        normalize_embeddings=True,
        batch_size=64,
        show_progress_bar=False,
    )
    c_map = {k: v.astype(np.float64) for k, v in zip(unique_cands, cand_vecs)}
    q_map = {k: v.astype(np.float64) for k, v in zip(unique_queries, query_vecs)}
    out = {}
    for it in items:
        v1, v2 = c_map[it["c1"]], c_map[it["c2"]]
        for comp in it["comparisons"]:
            vq = q_map[comp["query"]]
            s1 = float(np.dot(vq, v1))
            s2 = float(np.dot(vq, v2))
            out[comp["comp_id"]] = (s1, s2) if comp["right"] == "c1" else (s2, s1)
    del model
    if device == "mps":
        torch.mps.empty_cache()
    return out


def score_crossencoder(items, model_id, device="mps"):
    model = CrossEncoder(model_id, device=device, local_files_only=True)
    fwd_pairs = []
    rev_pairs = []
    meta = []
    for it in items:
        for comp in it["comparisons"]:
            q = comp["query"]
            r = it[comp["right"]]
            w = it[comp["wrong"]]
            fwd_pairs.extend([(q, r), (q, w)])
            rev_pairs.extend([(r, q), (w, q)])
            meta.append(comp["comp_id"])
    fwd_scores = model.predict(fwd_pairs, batch_size=64, show_progress_bar=False)
    rev_scores = model.predict(rev_pairs, batch_size=64, show_progress_bar=False)
    out_primary = {}
    out_sym = {}
    for i, cid in enumerate(meta):
        fr, fw = float(fwd_scores[2 * i]), float(fwd_scores[2 * i + 1])
        rr, rw = float(rev_scores[2 * i]), float(rev_scores[2 * i + 1])
        out_primary[cid] = (fr, fw)
        out_sym[cid] = (0.5 * (fr + rr), 0.5 * (fw + rw))
    del model
    if device == "mps":
        torch.mps.empty_cache()
    return out_primary, out_sym


def summarize_scores(items, score_map, subset_item_ids=None, subset_comp_ids=None):
    """Compute per-category and overall metrics with item-clustered bootstrap CIs."""
    filtered_items = [it for it in items if subset_item_ids is None or it["id"] in subset_item_ids]

    def eval_slice(item_list):
        comp_accs = []
        strict_wins = []
        ties = 0
        cong_accs = []
        incong_accs = []
        margins = []
        item_mean_accs = []
        item_all4 = []
        item_margins = []
        item_cong_minus_incong = []

        for it in item_list:
            i_accs = []
            i_strict = []
            i_margs = []
            i_c = []
            i_ic = []
            for comp in it["comparisons"]:
                if subset_comp_ids is not None and comp["comp_id"] not in subset_comp_ids:
                    continue
                sr, sw = score_map[comp["comp_id"]]
                m = sr - sw
                margins.append(m)
                i_margs.append(m)
                if abs(m) <= 1e-12:
                    a = 0.5
                    s = 0.0
                    ties += 1
                elif m > 0:
                    a = 1.0
                    s = 1.0
                else:
                    a = 0.0
                    s = 0.0
                comp_accs.append(a)
                strict_wins.append(s)
                i_accs.append(a)
                i_strict.append(s)
                if comp["surface_order"] == "congruent":
                    cong_accs.append(a)
                    i_c.append(a)
                else:
                    incong_accs.append(a)
                    i_ic.append(a)
            if i_accs:
                item_mean_accs.append(float(np.mean(i_accs)))
                item_margins.append(float(np.mean(i_margs)))
                if len(i_strict) == 4:
                    item_all4.append(1.0 if sum(i_strict) == 4 else 0.0)
                if i_c and i_ic:
                    item_cong_minus_incong.append(float(np.mean(i_c) - np.mean(i_ic)))

        n_c = len(comp_accs)
        n_i = len(item_mean_accs)
        mean_acc, boot_ci = item_cluster_bootstrap(item_mean_accs) if n_i else (0.0, [0.0, 0.0])
        strict_item_rate = float(np.mean(item_all4)) if item_all4 else 0.0
        _, strict_item_ci = item_cluster_bootstrap(item_all4) if item_all4 else (0.0, [0.0, 0.0])
        mean_margin, margin_ci = item_cluster_bootstrap(item_margins) if n_i else (0.0, [0.0, 0.0])
        std_m = float(np.std(margins, ddof=1)) if len(margins) > 1 else 0.0
        cohen_d = round(float(np.mean(margins) / std_m), 4) if std_m > 1e-12 else 0.0
        c_acc = float(np.mean(cong_accs)) if cong_accs else 0.0
        ic_acc = float(np.mean(incong_accs)) if incong_accs else 0.0
        gap, gap_ci = item_cluster_bootstrap(item_cong_minus_incong) if item_cong_minus_incong else (0.0, [0.0, 0.0])

        return {
            "n_items": n_i,
            "n_comparisons": n_c,
            "accuracy_tie_split": round(float(np.mean(comp_accs)), 4) if n_c else 0.0,
            "accuracy_strict": round(float(np.mean(strict_wins)), 4) if n_c else 0.0,
            "n_ties": ties,
            "wilson_ci95_tie_split": wilson_ci(sum(comp_accs), n_c),
            "item_cluster_boot_ci95": boot_ci,
            "strict_4of4_item_accuracy": round(strict_item_rate, 4),
            "strict_4of4_boot_ci95": strict_item_ci,
            "congruent_accuracy": round(c_acc, 4),
            "incongruent_accuracy": round(ic_acc, 4),
            "surface_bias_gap": round(gap, 4),
            "surface_bias_gap_ci95": gap_ci,
            "mean_margin": round(mean_margin, 5),
            "mean_margin_ci95": [round(x, 5) for x in margin_ci],
            "cohen_d_margin": cohen_d,
            "_item_accs": item_mean_accs,
        }

    res = {"overall": eval_slice(filtered_items), "by_category": {}, "by_subcategory": {}}
    for cat in CATEGORIES:
        res["by_category"][cat] = eval_slice([it for it in filtered_items if it["category"] == cat])
    subs = sorted({it["subcategory"] for it in filtered_items})
    for sub in subs:
        res["by_subcategory"][sub] = eval_slice([it for it in filtered_items if it["subcategory"] == sub])
    return res


def strip_private(d):
    if isinstance(d, dict):
        return {k: strip_private(v) for k, v in d.items() if not k.startswith("_")}
    return d


MODEL_REGISTRY = {
    "unigram_overlap": ("baseline", "Unigram word overlap (Jaccard)", None),
    "surface_position": ("baseline", "Surface-position scorer", None),
    "tfidf_12": ("baseline", "TF-IDF (word 1-2 n-grams)", None),
    "bge_m3": ("biencoder", "BAAI/bge-m3", ("BAAI/bge-m3", "", "", False)),
    "e5_large": (
        "biencoder",
        "intfloat/multilingual-e5-large-instruct",
        (
            "intfloat/multilingual-e5-large-instruct",
            "Instruct: Given a query, retrieve the passage that expresses the exact same relation.\nQuery: ",
            "",
            True,
        ),
    ),
    "e5_small": (
        "biencoder",
        "intfloat/multilingual-e5-small",
        ("intfloat/multilingual-e5-small", "query: ", "passage: ", True),
    ),
    "minilm": (
        "biencoder",
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        ("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", "", "", True),
    ),
    "bge_reranker_v2_m3": ("crossencoder", "BAAI/bge-reranker-v2-m3", "BAAI/bge-reranker-v2-m3"),
    "ms_marco_minilm_l6": ("crossencoder", "cross-encoder/ms-marco-MiniLM-L-6-v2", "cross-encoder/ms-marco-MiniLM-L-6-v2"),
}


def main():
    parser = argparse.ArgumentParser(description="Run the 210-item / 840-comparison RAG relational sensitivity benchmark.")
    parser.add_argument("--models", nargs="+", default=list(MODEL_REGISTRY.keys()), choices=list(MODEL_REGISTRY.keys()))
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    parser.add_argument("--min-acc", type=float, default=None, help="Optional regression threshold (exits non-zero if any non-baseline model falls below).")
    args = parser.parse_args()

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    raw_items = ITEMS_PATH.read_text()
    items_sha = hashlib.sha256(raw_items.encode()).hexdigest()
    items_data = json.loads(raw_items)
    items = items_data["items"]

    val_data = json.loads(VAL_PATH.read_text()) if VAL_PATH.exists() else None
    val_item_ids = set(val_data["validated_item_ids"]) if val_data else None
    val_comp_ids = set(val_data["validated_comp_ids"]) if val_data else None

    score_maps = {}
    full_summaries = {}
    val_item_summaries = {}

    for key in args.models:
        kind, label, spec = MODEL_REGISTRY[key]
        print(f"Scoring {key} ({label})...", flush=True)
        if key == "unigram_overlap":
            smap = score_unigram_overlap(items)
            score_maps[key] = smap
        elif key == "surface_position":
            smap = score_surface_position(items)
            score_maps[key] = smap
        elif key == "tfidf_12":
            smap = score_tfidf_12(items)
            score_maps[key] = smap
        elif kind == "biencoder":
            mid, qp, dp, use_cf = spec
            smap = score_biencoder(items, mid, qp, dp, use_cf, device=device)
            score_maps[key] = smap
        elif kind == "crossencoder":
            smap, sym_map = score_crossencoder(items, spec, device=device)
            score_maps[key] = smap
            score_maps[key + "_sym"] = sym_map

    # Verify exact 0.500 baselines
    if "unigram_overlap" in score_maps:
        u_sum = summarize_scores(items, score_maps["unigram_overlap"])
        assert u_sum["overall"]["accuracy_tie_split"] == 0.5, u_sum["overall"]
        assert u_sum["overall"]["n_ties"] == 840
    if "surface_position" in score_maps:
        s_sum = summarize_scores(items, score_maps["surface_position"])
        assert s_sum["overall"]["accuracy_tie_split"] == 0.5, s_sum["overall"]
        assert s_sum["overall"]["congruent_accuracy"] == 1.0
        assert s_sum["overall"]["incongruent_accuracy"] == 0.0

    for key, smap in score_maps.items():
        full_summaries[key] = summarize_scores(items, smap)
        if val_item_ids:
            val_item_summaries[key] = summarize_scores(items, smap, subset_item_ids=val_item_ids)

    # Paired cross-encoder vs bi-encoder tests (on full 210 items / 840 comparisons)
    paired_tests = {}
    pairs_to_test = [
        ("bge_reranker_v2_m3_vs_bge_m3", "bge_reranker_v2_m3", "bge_m3", "Same XLM-RoBERTa-large backbone"),
        ("bge_reranker_v2_m3_vs_e5_large", "bge_reranker_v2_m3", "e5_large", "Top reranker vs top bi-encoder"),
        ("ms_marco_minilm_l6_vs_minilm", "ms_marco_minilm_l6", "minilm", "MiniLM cross-encoder vs MiniLM bi-encoder"),
        ("bge_reranker_v2_m3_vs_ms_marco_minilm_l6", "bge_reranker_v2_m3", "ms_marco_minilm_l6", "Large vs small reranker"),
    ]
    pvals_for_fdr = []
    fdr_keys = []
    for pname, a, b, note in pairs_to_test:
        if a not in full_summaries or b not in full_summaries:
            continue
        entry = {"a": a, "b": b, "note": note}
        entry["overall"] = paired_item_bootstrap_and_perm(
            full_summaries[a]["overall"]["_item_accs"],
            full_summaries[b]["overall"]["_item_accs"],
        )
        pvals_for_fdr.append(entry["overall"]["p_2s_perm"])
        fdr_keys.append((pname, "overall"))
        entry["by_category"] = {}
        for cat in CATEGORIES:
            entry["by_category"][cat] = paired_item_bootstrap_and_perm(
                full_summaries[a]["by_category"][cat]["_item_accs"],
                full_summaries[b]["by_category"][cat]["_item_accs"],
            )
            pvals_for_fdr.append(entry["by_category"][cat]["p_2s_perm"])
            fdr_keys.append((pname, cat))
        paired_tests[pname] = entry

    if pvals_for_fdr:
        qs = bh_fdr(pvals_for_fdr)
        for (pname, slot), qv in zip(fdr_keys, qs):
            if slot == "overall":
                paired_tests[pname]["overall"]["bh_fdr_q"] = qv
            else:
                paired_tests[pname]["by_category"][slot]["bh_fdr_q"] = qv

    # Also evaluate DeBERTa-v3 NLI pairwise preference directly from validation-deberta-v3.json?
    # Keep validator cleanly documented from val_data summary.
    out = {
        "schema": "rag-relational-benchmark-results-840-v1",
        "items_sha256": items_sha,
        "n_items": len(items),
        "n_comparisons": 840,
        "device": device,
        "paid_api_calls": 0,
        "bootstrap_resamples": N_BOOT,
        "seed": SEED,
        "models": {
            k: {
                "kind": MODEL_REGISTRY[k.replace("_sym", "")][0],
                "label": MODEL_REGISTRY[k.replace("_sym", "")][1] + (" (symmetrized)" if k.endswith("_sym") else ""),
                "all_840": strip_private(full_summaries[k]),
                "deberta_strict_validated_subset": strip_private(val_item_summaries[k]) if k in val_item_summaries else None,
            }
            for k in full_summaries
        },
        "paired_tests_all_840": paired_tests,
        "deberta_v3_nli_audit_summary": (
            {
                "validator_model": val_data["validator_model"],
                "n_validated_items_all4": val_data["n_validated_items"],
                "n_validated_comparisons_individual": val_data["n_validated_comparisons"],
                "summary_by_category": val_data["summary_by_category"],
            }
            if val_data
            else None
        ),
    }

    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(f"\nWrote {args.out}\n")
    print(f"{'Model':<26} {'All840':>7} {'[CI95]':>16} {'Roles':>7} {'Order':>7} {'Cond':>7} {'Cong':>7} {'Incong':>7} {'Gap':>7} {'4/4':>7}")
    print("-" * 108)
    for k, m in out["models"].items():
        ov = m["all_840"]["overall"]
        bc = m["all_840"]["by_category"]
        ci = f"[{ov['item_cluster_boot_ci95'][0]:.3f},{ov['item_cluster_boot_ci95'][1]:.3f}]"
        print(
            f"{k:<26} {ov['accuracy_tie_split']:>7.3f} {ci:>16} "
            f"{bc['roles']['accuracy_tie_split']:>7.3f} {bc['order']['accuracy_tie_split']:>7.3f} {bc['condition']['accuracy_tie_split']:>7.3f} "
            f"{ov['congruent_accuracy']:>7.3f} {ov['incongruent_accuracy']:>7.3f} {ov['surface_bias_gap']:>+7.3f} {ov['strict_4of4_item_accuracy']:>7.3f}"
        )

    if args.min_acc is not None:
        failed = []
        for k, m in out["models"].items():
            if m["kind"] == "baseline" or k.endswith("_sym"):
                continue
            acc = m["all_840"]["overall"]["accuracy_tie_split"]
            if acc < args.min_acc:
                failed.append((k, acc))
        if failed:
            print(f"\nREGRESSION CHECK FAILED (min_acc={args.min_acc}): {failed}", file=sys.stderr)
            sys.exit(1)


if __name__ == "__main__":
    main()

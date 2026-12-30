"""Does a model notice when the same words say something else?

Each pair has two sentences with the same words and the relation reversed. Given a
query, the model has to score the sentence that says the same thing above the other
one. The words the query shares with each sentence can't give the answer away.

  python run_benchmark.py --out results.json                          the essay's six models
  python run_benchmark.py --models org/embedding-model org/reranker   any other model
  python run_benchmark.py --models ./my-model --items my-pairs.json   your model on your pairs
  python run_benchmark.py --models bge_reranker_v2_m3 --min-acc 0.85  a check for CI

Models come from Hugging Face or from a local folder, and no paid API is called.
README.md explains the format of the pairs and of the results.
"""
from collections import Counter
from pathlib import Path
from typing import NamedTuple
import argparse
import csv
import hashlib
import json
import math
import os
import re
import sys
import traceback

import numpy as np

HERE = Path(__file__).resolve().parent
ITEMS = HERE / "items.json"
AUDIT = HERE / "validation-deberta-v3.json"
STUDY_CACHE = HERE.parents[2] / ".research-cache/fear-lyrics/model-cache"
SEED = 20261103
N_BOOT = 10000
TIE = 1e-12
CATEGORIES = ("roles", "order", "condition")
KINDS = ("embedding", "reranker")


class Model(NamedTuple):
    kind: str
    id: str
    query_prefix: str | None = None    # None keeps the prompt the model ships with
    passage_prefix: str | None = None
    revision: str | None = None        # None is the latest one


# The revisions are the ones behind the published figures.
ESSAY_MODELS = {
    "bge_m3": Model("embedding", "BAAI/bge-m3", "", "", "5617a9f61b028005a4858fdac845db406aefb181"),
    "e5_large": Model(
        "embedding", "intfloat/multilingual-e5-large-instruct",
        "Instruct: Given a query, retrieve the passage that expresses the exact same relation.\nQuery: ", "",
        "274baa43b0e13e37fafa6428dbc7938e62e5c439",
    ),
    "e5_small": Model("embedding", "intfloat/multilingual-e5-small", "query: ", "passage: ", "614241f622f53c4eeff9890bdc4f31cfecc418b3"),
    "minilm": Model("embedding", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", "", "", "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"),
    "bge_reranker_v2_m3": Model("reranker", "BAAI/bge-reranker-v2-m3", revision="953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"),
    "ms_marco_minilm_l6": Model("reranker", "cross-encoder/ms-marco-MiniLM-L-6-v2", revision="233902d25c440f23af6f7d6e94d2946bac0bee0a"),
}
ESSAY_COMPARISONS = (
    ("bge_reranker_v2_m3", "bge_m3", "Same XLM-RoBERTa-large backbone"),
    ("bge_reranker_v2_m3", "e5_large", "Top reranker vs top bi-encoder"),
    ("ms_marco_minilm_l6", "minilm", "MiniLM cross-encoder vs MiniLM bi-encoder"),
    ("bge_reranker_v2_m3", "ms_marco_minilm_l6", "Large vs small reranker"),
)


def fail(message):
    print(message, file=sys.stderr)
    sys.exit(2)


# --- pairs ----------------------------------------------------------------------

def words(text):
    return Counter(re.findall(r"\w+", text.lower()))


def read_json(path):
    try:
        raw = path.read_text(encoding="utf-8")
        return json.loads(raw), hashlib.sha256(raw.encode()).hexdigest()
    except OSError as error:
        fail(f"{path}: {error.strerror}.")
    except ValueError as error:
        fail(f"{path} isn't valid JSON: {error}.")


def load_items(path=ITEMS):
    """Read the pairs, check them, and fill in what the file can leave out."""
    data, sha = read_json(path)
    items = data.get("items") if isinstance(data, dict) else data
    if not items or not isinstance(items, list):
        fail(f'{path.name}: it needs a list of pairs, or an object with that list under "items".')
    for n, item in enumerate(items, 1):
        where = f"{path.name}, {item.get('id') or f'pair {n}'}"
        missing = [k for k in ("id", "c1", "c2", "comparisons") if not item.get(k)]
        if missing:
            fail(f"{where}: missing {', '.join(missing)}.")
        item.setdefault("category", "all")
        for m, c in enumerate(item["comparisons"], 1):
            if not c.get("query") or c.get("right") not in ("c1", "c2"):
                fail(f'{where}, comparison {m}: it needs a "query", and a "right" that is "c1" or "c2".')
            c.setdefault("comp_id", f"{item['id']}_{m}")
            c["wrong"] = "c2" if c["right"] == "c1" else "c1"
    for ids in ([i["id"] for i in items], [c["comp_id"] for i in items for c in i["comparisons"]]):
        repeated = [k for k, n in Counter(ids).items() if n > 1]
        if repeated:
            fail(f"{path.name}: {repeated[0]} appears more than once.")
    return items, sha


def load_audit(path, items_sha):
    """The ids of the pairs an auditor confirmed. The essay's audit only applies to the essay's pairs."""
    audit, _ = read_json(path or AUDIT)
    if not isinstance(audit, dict) or not isinstance(audit.get("validated_item_ids"), list):
        fail(f'{path.name}: it needs the ids of the confirmed pairs under "validated_item_ids".')
    if audit.get("items_sha256", items_sha) != items_sha:
        if path:
            fail(f"{path.name} audits another version of the pairs.")
        return None
    return audit


def each(items):
    for item in items:
        for c in item["comparisons"]:
            yield c["comp_id"], c["query"], item[c["right"]], item[c["wrong"]]


# --- scores: {comparison: (right sentence, wrong sentence)} -----------------------

def score_word_overlap(items):
    def jaccard(a, b):
        return sum((a & b).values()) / sum((a | b).values())
    return {i: (jaccard(words(q), words(right)), jaccard(words(q), words(wrong))) for i, q, right, wrong in each(items)}


def score_word_position(items):
    """Always picks the sentence that names things in the query's order."""
    return {c["comp_id"]: (1.0, 0.0) if c["surface_order"] == "congruent" else (0.0, 1.0) for i in items for c in i["comparisons"]}


def score_tfidf(items):
    from sklearn.feature_extraction.text import TfidfVectorizer
    texts = [t for i in items for t in (i["c1"], i["c2"], *(c["query"] for c in i["comparisons"]))]
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit(texts)

    def cosine(a, b):
        return float((vectorizer.transform([a]) @ vectorizer.transform([b]).T).toarray()[0, 0])
    return {i: (cosine(q, right), cosine(q, wrong)) for i, q, right, wrong in each(items)}


def score_baselines(items):
    out = {"unigram_overlap": score_word_overlap(items), "tfidf_12": score_tfidf(items)}
    if all(c.get("surface_order") for i in items for c in i["comparisons"]):
        out["surface_position"] = score_word_position(items)
    return out


def pick_device(name="auto"):
    import torch
    if name != "auto":
        return name
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def cache_folder(model_id):
    """The study's own cache if the model is already there; otherwise Hugging Face's."""
    for folder in (os.environ.get("QOTSA_MODEL_CACHE"), STUDY_CACHE):
        if folder and (Path(folder) / ("models--" + model_id.replace("/", "--"))).is_dir():
            return str(folder)
    return None


def score_model(items, model, device, offline=False, trust_remote_code=False, both_orders=False):
    """The scores, the average of the two input orders if asked of a reranker, and what the model ran with."""
    from sentence_transformers import CrossEncoder, SentenceTransformer
    rows = list(each(items))
    options = {"batch_size": 64, "show_progress_bar": False}
    try:
        net = (CrossEncoder if model.kind == "reranker" else SentenceTransformer)(
            model.id, device=device, revision=model.revision, cache_folder=cache_folder(model.id),
            local_files_only=offline, trust_remote_code=trust_remote_code)
    except (OSError, ValueError) as error:
        fail(f"{model.id} can't be loaded{', and --offline only uses models already on this machine' if offline else ''}.\n{error}")
    used = {"revision": getattr(net.config, "_commit_hash", None) or model.revision, "dtype": str(net.dtype).removeprefix("torch.")}

    if model.kind == "reranker":
        if net.num_labels != 1:
            fail(f"{model.id} gives {net.num_labels} scores per pair, and this test needs one.")

        def predict(pairs):
            return net.predict(pairs, **options).astype(np.float64).reshape(-1, 2)

        def by_comparison(table):
            return {i: tuple(map(float, pair)) for (i, *_), pair in zip(rows, table)}
        forward = predict([(q, s) for _, q, right, wrong in rows for s in (right, wrong)])
        if not both_orders:
            return by_comparison(forward), None, used
        backward = predict([(s, q) for _, q, right, wrong in rows for s in (right, wrong)])
        return by_comparison(forward), by_comparison((forward + backward) / 2), used

    def vectors(encode, texts, prefix):
        texts = sorted(set(texts))
        return dict(zip(texts, encode(texts, prompt=prefix, normalize_embeddings=True, **options).astype(np.float64)))
    queries = vectors(net.encode_query, (q for _, q, _, _ in rows), model.query_prefix)
    passages = vectors(net.encode_document, (s for _, _, *pair in rows for s in pair), model.passage_prefix)
    own = net.prompts
    used["query_prefix"] = own.get("query", "") if model.query_prefix is None else model.query_prefix
    used["passage_prefix"] = own.get("document", "") if model.passage_prefix is None else model.passage_prefix
    return {i: (float(queries[q] @ passages[right]), float(queries[q] @ passages[wrong])) for i, q, right, wrong in rows}, None, used


# --- which model it is ------------------------------------------------------------

def split_kind(name):
    kind, _, rest = name.partition(":")
    return (kind, rest) if kind in KINDS else (None, name)


def detect_kind(model_id, offline):
    """Embedding model or reranker, from the model's own files."""
    from huggingface_hub.errors import RepositoryNotFoundError
    from sentence_transformers.util import load_file_path

    def read(name):
        path = load_file_path(model_id, name, cache_folder=cache_folder(model_id), local_files_only=offline)
        return json.loads(Path(path).read_text(encoding="utf-8")) if path else None
    try:
        modules, config = read("modules.json"), read("config.json")
    except RepositoryNotFoundError:
        modules = config = None
    if modules is None and config is None:
        fail(f"{model_id}: no such folder, and no model by that name "
             + ("in the local cache. Without --offline it would be downloaded." if offline else "that can be read on Hugging Face."))
    if modules:
        declared = (read("config_sentence_transformers.json") or {}).get("model_type", "SentenceTransformer")
        kind = {"SentenceTransformer": "embedding", "CrossEncoder": "reranker"}.get(declared)
    else:
        labels = len(config["id2label"]) if "id2label" in config else config.get("num_labels", 2)
        scores_pairs = (config.get("architectures") or [""])[0].endswith("ForSequenceClassification") and labels == 1
        kind = "reranker" if scores_pairs else None
    if kind is None:
        fail(f"{model_id}: its files don't say whether it's an embedding model or a reranker. Write embedding:{model_id} or reranker:{model_id}.")
    return kind


def find_models(names, args):
    found = {}
    for name in names:
        kind, model_id = split_kind(name)
        found[model_id] = ESSAY_MODELS.get(model_id) or Model(
            kind or detect_kind(model_id, args.offline), model_id, args.query_prefix, args.passage_prefix)
    return found


# --- figures ----------------------------------------------------------------------

def wilson_ci(k, n, z=1.959963984540054):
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
        prev = min(prev, pvals[i] * m / (rank_idx + 1))
        q[i] = round(min(1.0, prev), 6)
    return q


def item_cluster_bootstrap(item_scores, seed=SEED, n_boot=N_BOOT):
    """Mean over pairs with its 95% interval: the four comparisons of a pair are not independent."""
    arr = np.asarray(item_scores, dtype=float)
    idx = np.random.default_rng(seed).integers(0, len(arr), size=(n_boot, len(arr)))
    lo, hi = np.quantile(arr[idx].mean(axis=1), [0.025, 0.975])
    return round(float(arr.mean()), 4), [round(float(lo), 4), round(float(hi), 4)]


def paired_item_bootstrap_and_perm(a_item, b_item, seed=SEED, n_boot=N_BOOT):
    """Paired difference (a - b) over pairs with bootstrap 95% CI and two-sided sign-flip p."""
    diff = np.asarray(a_item, dtype=float) - np.asarray(b_item, dtype=float)
    n = len(diff)
    obs = float(diff.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    lo, hi = np.quantile(diff[idx].mean(axis=1), [0.025, 0.975])
    signs = rng.choice([-1.0, 1.0], size=(n_boot, n))
    perm_means = (signs * diff[None, :]).mean(axis=1)
    p_2s = float((np.sum(np.abs(perm_means) >= abs(obs) - 1e-12) + 1) / (n_boot + 1))
    return {"diff": round(obs, 4), "ci95": [round(float(lo), 4), round(float(hi), 4)], "p_2s_perm": round(p_2s, 6), "n_items": n}


def credit(right, wrong):
    """1 if the right sentence scores higher, 0 if the wrong one does, half for a tie."""
    return 0.5 if abs(right - wrong) <= TIE else float(right > wrong)


def per_item(items, scores):
    return [float(np.mean([credit(*scores[c["comp_id"]]) for c in i["comparisons"]])) for i in items]


def picks(item, scores):
    """The sentence the model puts first for each query; None is a tie."""
    def pick(c):
        right, wrong = scores[c["comp_id"]]
        return None if abs(right - wrong) <= TIE else c["right"] if right > wrong else c["wrong"]
    return [pick(c) for c in item["comparisons"]]


def pairs_where(held):
    """How many pairs, their share, and its 95% interval. It counts pairs, so it stays usable with a handful of them."""
    return {"pairs": sum(held), "share": round(sum(held) / len(held), 4), "wilson_ci95": wilson_ci(sum(held), len(held))}


def figures(items, scores):
    credits = [credit(*scores[i]) for i, *_ in each(items)]
    margins = [scores[i][0] - scores[i][1] for i, *_ in each(items)]
    accuracy, interval = item_cluster_bootstrap(per_item(items, scores))
    complete, complete_interval = item_cluster_bootstrap([share == 1 for share in per_item(items, scores)])
    margin, margin_interval = item_cluster_bootstrap([np.mean([scores[c["comp_id"]][0] - scores[c["comp_id"]][1] for c in i["comparisons"]]) for i in items])
    spread = float(np.std(margins, ddof=1)) if len(margins) > 1 else 0.0
    out = {
        "n_items": len(items),
        "n_comparisons": len(credits),
        "accuracy_tie_split": accuracy,
        "accuracy_strict": round(credits.count(1.0) / len(credits), 4),
        "n_ties": credits.count(0.5),
        "wilson_ci95_tie_split": wilson_ci(sum(credits), len(credits)),
        "item_cluster_boot_ci95": interval,
        "every_comparison_right": complete,
        "every_comparison_right_ci95": complete_interval,
        "mean_margin": margin,
        "mean_margin_ci95": margin_interval,
        "cohen_d_margin": round(float(np.mean(margins)) / spread, 4) if spread > TIE else 0.0,
    }
    order = {o: [[credit(*scores[c["comp_id"]]) for c in i["comparisons"] if c.get("surface_order") == o] for i in items] for o in ("congruent", "incongruent")}
    if all(row for rows in order.values() for row in rows):
        out |= {f"{o}_accuracy": round(float(np.mean([x for row in rows for x in row])), 4) for o, rows in order.items()}
        out["surface_bias_gap"], out["surface_bias_gap_ci95"] = item_cluster_bootstrap([np.mean(a) - np.mean(b) for a, b in zip(*order.values())])
        out["follows_word_order"] = pairs_where([set(a) == {1.0} and set(b) == {0.0} for a, b in zip(*order.values())])
    two_way = [i for i in items if {c["right"] for c in i["comparisons"]} == {"c1", "c2"}]
    if two_way:
        out["same_answer_to_every_query"] = pairs_where([set(picks(i, scores)) in ({"c1"}, {"c2"}) for i in two_way])
    return out


def split_by(items, field):
    return {v: [i for i in items if i.get(field) == v] for v in dict.fromkeys(i[field] for i in items if field in i)}


def summarize(items, scores):
    return {"overall": figures(items, scores),
            **{f"by_{field}": {v: figures(part, scores) for v, part in split_by(items, field).items()} for field in ("category", "subcategory")}}


def compare(items, scores, models):
    """Paired differences over the same pairs, corrected together: the essay's four, and
    every reranker against every embedding model when one of them isn't the essay's."""
    chosen = [t for t in ESSAY_COMPARISONS if t[0] in models and t[1] in models]
    chosen += [(a, b, "") for a in models for b in models
               if models[a].kind == "reranker" and models[b].kind == "embedding" and not (a in ESSAY_MODELS and b in ESSAY_MODELS)]
    tests, flat = {}, []
    for a, b, note in chosen:
        def paired(part):
            flat.append(paired_item_bootstrap_and_perm(per_item(part, scores[a]), per_item(part, scores[b])))
            return flat[-1]
        tests[f"{a}_vs_{b}"] = {"a": a, "b": b, "note": note, "overall": paired(items),
                                "by_category": {c: paired(part) for c, part in split_by(items, "category").items()}}
    for test, q in zip(flat, bh_fdr([t["p_2s_perm"] for t in flat])):
        test["bh_fdr_q"] = q
    return tests


# --- output -----------------------------------------------------------------------

def write_scores(path, items, confirmed, scores):
    """One row per comparison, with the two scores of every model at full precision."""
    with path.open("w", newline="", encoding="utf-8") as f:
        table = csv.writer(f, lineterminator="\n")
        table.writerow(["comp_id", "item_id", "category", "subcategory", "surface_order", "confirmed",
                        *(f"{m}_{side}" for m in scores for side in ("right", "wrong"))])
        for i in items:
            for c in i["comparisons"]:
                table.writerow([c["comp_id"], i["id"], i["category"], i.get("subcategory", ""), c.get("surface_order", ""),
                                "" if confirmed is None else "yes" if i["id"] in confirmed else "no",
                                *(x for m in scores for x in scores[m][c["comp_id"]])])


def print_table(title, summaries):
    first = next(iter(summaries.values()))
    categories = list(first["by_category"]) if len(first["by_category"]) > 1 else []
    by_order, two_way = (k in first["overall"] for k in ("congruent_accuracy", "same_answer_to_every_query"))
    heads = ["score", "95% interval", *categories, *(["order helps", "order hurts"] if by_order else []), "all right", *(["same answer"] if two_way else [])]
    rows = []
    for name, s in summaries.items():
        o = s["overall"]
        rows.append([name, f"{o['accuracy_tie_split']:.3f}", "{:.3f} to {:.3f}".format(*o["item_cluster_boot_ci95"]),
                     *(f"{s['by_category'][c]['accuracy_tie_split']:.3f}" for c in categories),
                     *(f"{o[k]:.3f}" for k in ("congruent_accuracy", "incongruent_accuracy") if by_order), f"{o['every_comparison_right']:.3f}",
                     *([f"{o['same_answer_to_every_query']['share']:.3f}"] if two_way else [])])
    widths = [max(len(r[k]) for r in [[title, *heads], *rows]) for k in range(len(heads) + 1)]
    print()
    for row in [[title, *heads], *rows]:
        print("  ".join(cell.ljust(w) if k == 0 else cell.rjust(w) for k, (cell, w) in enumerate(zip(row, widths))))


def read_floors(values, models):
    """'0.8' asks it of every model, and 'MODEL=0.8' of one."""
    floors = {}
    for value in values:
        name, _, number = value.rpartition("=")
        name = split_kind(name)[1]
        if name and name not in models:
            fail(f"--min-acc names {name}, which isn't in --models.")
        try:
            floors |= {m: float(number) for m in ([name] if name else models)}
        except ValueError:
            fail(f"--min-acc {value}: write a number, or MODEL=NUMBER.")
    return floors


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=list(ESSAY_MODELS), metavar="MODEL",
                        help=f"a Hugging Face id, a local folder, or one of the essay's: {', '.join(ESSAY_MODELS)}. "
                             "Write embedding:ID or reranker:ID if the model's files don't say what it is")
    parser.add_argument("--items", type=Path, default=ITEMS, help="your own pairs, in the format README.md explains")
    parser.add_argument("--audit", type=Path, help="which pairs an auditor confirmed (validate_items.py writes it); the essay's pairs already have theirs")
    parser.add_argument("--out", type=Path, help="write the results here, and every score to a CSV next to it")
    parser.add_argument("--min-acc", nargs="+", default=[], metavar="FLOOR",
                        help="exit with 1 if a model scores below NUMBER, or MODEL=NUMBER for one model, on the confirmed pairs (on all of them if there is no audit)")
    parser.add_argument("--query-prefix", help="text before each query, for embedding models given by id; without it, the model's own prompt")
    parser.add_argument("--passage-prefix", help="the same for the sentences")
    parser.add_argument("--both-orders", action="store_true",
                        help="also run each reranker with the query and the sentence swapped, and add the average of the two as MODEL_sym")
    parser.add_argument("--device", default="auto", help="cpu, cuda or mps; without it, the fastest one available")
    parser.add_argument("--offline", action="store_true", help="don't download anything")
    parser.add_argument("--trust-remote-code", action="store_true", help="let a model run the code in its repository")
    args = parser.parse_args()

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"

    items, items_sha = load_items(args.items)
    uneven = [i["id"] for i in items if words(i["c1"]) != words(i["c2"])]
    if uneven:
        print(f"In {len(uneven)} pairs, starting with {uneven[0]}, the two sentences don't have the same words. "
              "There the words can give the answer away: compare with unigram_overlap.", file=sys.stderr)
    audit = load_audit(args.audit, items_sha)
    confirmed = {i["id"] for i in items} & set(audit["validated_item_ids"]) if audit else None
    groups = {"all_pairs": items}
    if audit and not confirmed:
        print("The audit confirms none of these pairs, so every figure is on all of them.", file=sys.stderr)
    if confirmed:
        groups = {"confirmed_pairs": [i for i in items if i["id"] in confirmed], **groups}

    models = find_models(args.models, args)
    floors = read_floors(args.min_acc, models)
    device = pick_device(args.device)

    scores = score_baselines(items)
    about = {name: {"kind": "baseline"} for name in scores}
    for name, model in models.items():
        print(f"Scoring {name} ({model.kind}) on {device}...", flush=True)
        scores[name], both, used = score_model(items, model, device, args.offline, args.trust_remote_code, args.both_orders)
        about[name] = {"kind": model.kind, "model": model.id, **used}
        if both:
            scores[f"{name}_sym"] = both
            about[f"{name}_sym"] = {**about[name], "note": "Average of the two input orders."}

    summaries = {group: {name: summarize(part, scores[name]) for name in scores} for group, part in groups.items()}
    tests = {group: compare(part, scores, models) for group, part in groups.items()}
    titles = {"confirmed_pairs": f"confirmed pairs ({len(confirmed or ())})", "all_pairs": f"all pairs ({len(items)})"}
    for group, by_model in summaries.items():
        print_table(titles[group], by_model)
        for t in tests[group].values():
            print("  {a} minus {b}: {diff:+.3f} (95% interval {lo:+.3f} to {hi:+.3f}, p = {p:.4f})".format(
                a=t["a"], b=t["b"], diff=t["overall"]["diff"], lo=t["overall"]["ci95"][0], hi=t["overall"]["ci95"][1], p=t["overall"]["p_2s_perm"]))

    if args.out:
        csv_path = args.out.with_name(args.out.stem + "-scores.csv")
        write_scores(csv_path, items, confirmed, scores)
        args.out.write_text(json.dumps({
            "schema": "rag-relational-benchmark-results-v2",
            "items_sha256": items_sha,
            "n_items": len(items),
            "n_confirmed_items": len(confirmed) if confirmed is not None else None,
            "n_comparisons": sum(len(i["comparisons"]) for i in items),
            "device": device,
            "paid_api_calls": 0,
            "bootstrap_resamples": N_BOOT,
            "seed": SEED,
            "every_score": csv_path.name,
            "models": {name: {**about[name], **{group: summaries[group][name] for group in groups}} for name in scores},
            "paired_tests": tests,
            "audit": {k: v for k, v in audit.items() if k in ("validator_model", "n_validated_items", "n_validated_comparisons", "summary_by_category")} if audit else None,
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote {args.out} and {csv_path}")

    if floors:
        group = next(iter(groups))
        print(f"\nfloors, on {titles[group]}")
        below = False
        for name, floor in floors.items():
            reached = summaries[group][name]["overall"]["accuracy_tie_split"]
            below |= reached < floor
            print(f"  {name}: {reached:.3f}, {'below' if reached < floor else 'at or above'} {floor}")
        sys.exit(int(below))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(2)  # 1 means that a model fell below its floor

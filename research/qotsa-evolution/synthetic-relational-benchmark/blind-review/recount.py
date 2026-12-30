"""Recount the blind review of the 210 pairs by four language models. It is not human validation.

  python recount.py                      prints the counts
  python recount.py --out results.json   also writes them

It reads what the models saw (sheets.jsonl), what they answered (answers/), the key, and the
scores already published in ../results-scores.csv. It calls no model and needs only numpy.
"""
from collections import Counter
from itertools import combinations
from pathlib import Path
import argparse
import csv
import json
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import run_benchmark as rb  # noqa: E402

ITEMS_SHA = "51b081e267ab3c415186c20c9051210272df9cc92c974dc50ed1dbc27704fa21"
# Claude was kept apart beforehand: a commit from the day the pairs were written has it as co-author.
MAIN = ("gemini-4-neon", "grok-4.7", "muse-wonder-1.0")
ALL = (*MAIN, "claude-opus")
KNOWN_ERRORS = ("COND_028", "ORDER_057")


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def unblind(items):
    """Each reviewer's verdict on each query: right, wrong, BOTH or NEITHER."""
    queries = {c["comp_id"]: (i, c) for i in items for c in i["comparisons"]}
    with (HERE / "key.csv").open(encoding="utf-8", newline="") as f:
        key = {row["blind_id"]: row for row in csv.DictReader(f)}
    for row in read_jsonl(HERE / "sheets.jsonl"):
        k = key[row["blind_id"]]
        item, query = queries[k["comp_id"]]
        a, b = k["A"], "c2" if k["A"] == "c1" else "c1"
        assert (row["query"], row["A"], row["B"]) == (query["query"], item[a], item[b]), row["blind_id"]
        assert k["expected"] == ("A" if query["right"] == a else "B"), row["blind_id"]
    assert {k["comp_id"] for k in key.values()} == set(queries) and len(key) == len(queries)

    verdicts, defects = {}, Counter()
    for m in ALL:
        answers = read_jsonl(HERE / "answers" / f"{m}.jsonl")
        assert [a["blind_id"] for a in answers] == list(key), m
        for a in answers:
            k = key[a["blind_id"]]
            verdicts[m, k["comp_id"]] = "right" if a["choice"] == k["expected"] else "wrong" if a["choice"] in ("A", "B") else a["choice"]
            defects[a["defect"]] += a["defect"] != "ok"
    return verdicts, {k["comp_id"]: int(k["sheet"]) for k in key.values()}, {d: n for d, n in defects.items() if n}


def agreement(rows):
    """Krippendorff's alpha, Fleiss's kappa and Gwet's AC1 for nominal labels with no gaps."""
    labels = sorted({x for row in rows for x in row}, key=str)
    n, k = len(rows), len(rows[0])
    counts = [[row.count(label) for label in labels] for row in rows]
    totals = [sum(column) for column in zip(*counts)]
    observed = sum(c * (c - 1) for row in counts for c in row) / (n * k * (k - 1))
    shares = [t / (n * k) for t in totals]
    by_chance = sum(s * s for s in shares)
    disagreement = 1 - sum(t * (t - 1) for t in totals) / (n * k * (n * k - 1))
    gwet = sum(s * (1 - s) for s in shares) / (len(labels) - 1)
    return {"krippendorff_alpha": round(1 - (1 - observed) / disagreement, 4), "fleiss_kappa": round((observed - by_chance) / (1 - by_chance), 4),
            "gwet_ac1": round((observed - gwet) / (1 - gwet), 4), "all_agree": round(sum(len(set(row)) == 1 for row in rows) / n, 4)}


def cohen_kappa(a, b):
    n, ca, cb = len(a), Counter(a), Counter(b)
    observed, chance = sum(x == y for x, y in zip(a, b)) / n, sum(ca[x] * cb[x] for x in ca) / n**2
    return round((observed - chance) / (1 - chance), 4)


def by_type(items):
    return dict(Counter(i["category"] for i in items))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    items, sha = rb.load_items()
    assert sha == ITEMS_SHA, "items.json isn't the version that was reviewed"
    audited = set(json.loads(rb.AUDIT.read_text(encoding="utf-8"))["validated_item_ids"])
    verdicts, sheet, defects = unblind(items)
    queries = [c["comp_id"] for i in items for c in i["comparisons"]]
    accepts = {m: {i["id"]: all(verdicts[m, c["comp_id"]] == "right" for c in i["comparisons"]) for i in items} for m in ALL}
    votes = {i["id"]: [sum(verdicts[m, c["comp_id"]] == "right" for m in ALL) for c in i["comparisons"]] for i in items}
    main_votes = {i["id"]: [sum(verdicts[m, c["comp_id"]] == "right" for m in MAIN) for c in i["comparisons"]] for i in items}
    verdict = {p: "unanimous" if min(v) == 4 else "majority" if min(v) == 3 else "rejected" for p, v in votes.items()}
    # The rule fixed beforehand used the three families without Claude. Both give the same sets.
    assert verdict == {p: ("rejected", "rejected", "majority", "unanimous")[min(v)] for p, v in main_votes.items()}
    objectors = {p: [m for m in ALL if not accepts[m][p]] for p in votes}

    sets = {
        "unanimous": [i for i in items if verdict[i["id"]] == "unanimous"],
        "unanimous_or_majority": [i for i in items if verdict[i["id"]] != "rejected"],
        "confirmed_by_the_auditor": [i for i in items if i["id"] in audited],
        "all": items,
        "all_without_the_known_errors": [i for i in items if i["id"] not in KNOWN_ERRORS],
    }
    with (HERE.parent / "results-scores.csv").open(encoding="utf-8", newline="") as f:
        table = list(csv.DictReader(f))
    scores = {m: {r["comp_id"]: (float(r[f"{m}_right"]), float(r[f"{m}_wrong"])) for r in table} for m in rb.ESSAY_MODELS}

    def score(part):
        out = {}
        for m in scores:
            f = rb.figures(part, scores[m])
            out[m] = {"accuracy": f["accuracy_tie_split"], "ci95": f["item_cluster_boot_ci95"], "lost_when_word_order_misleads": f["surface_bias_gap"],
                      "lost_ci95": f["surface_bias_gap_ci95"], "same_answer": f["same_answer_to_every_query"], "follows_word_order": f["follows_word_order"]["pairs"],
                      "same_answer_by_type": {c: [g["same_answer_to_every_query"]["pairs"], len(sub)] for c, sub in rb.split_by(part, "category").items() for g in [rb.figures(sub, scores[m])]}}
        return {"pairs": len(part), "by_type": by_type(part), "models": out,
                "bge_reranker_minus_bge_m3": rb.paired_item_bootstrap_and_perm(rb.per_item(part, scores["bge_reranker_v2_m3"]), rb.per_item(part, scores["bge_m3"]))}

    def panel(models):
        return {"by_query": agreement([[verdicts[m, q] for m in models] for q in queries]), "by_pair": agreement([[accepts[m][p] for m in models] for p in votes])}

    judged = Counter(verdicts.values())
    mirrored = [(f"{i['id']}_Q1{o}", f"{i['id']}_Q2{o}") for i in items for o in "CI"]
    out = {
        "schema": "blind-review-by-models-v1",
        "note": "Four language models judged the pairs. No person has validated them.",
        "items_sha256": sha,
        "judgments": {"total": sum(judged.values()), "picked_a_sentence": judged["right"] + judged["wrong"], "picked_the_expected_one": judged["right"],
                      "picked_neither": judged["NEITHER"], "picked_both": judged["BOTH"], "defects": defects},
        "reviewers": {m: {"pairs_accepted": sum(accepts[m].values()), "queries": dict(Counter(verdicts[m, q] for q in queries)),
                          "share_not_accepted_by_sheets": {f"{a}-{a + 3}": round(sum(verdicts[m, q] != "right" for q in queries if a <= sheet[q] <= a + 3) / 280, 4) for a in (1, 5, 9)},
                          "same_verdict_on_the_mirrored_query": round(sum((verdicts[m, a] == "right") == (verdicts[m, b] == "right") for a, b in mirrored) / len(mirrored), 4)} for m in ALL},
        "pairs": {name: {v: sum(verdict[i["id"]] == v for i in part) for v in ("unanimous", "majority", "rejected")}
                  for name, part in (("all", items), ("confirmed_by_the_auditor", sets["confirmed_by_the_auditor"]), ("not_confirmed_by_the_auditor", [i for i in items if i["id"] not in audited]))},
        "who_objects": {v: {" + ".join(k): n for k, n in Counter(tuple(objectors[p]) for p in votes if verdict[p] == v).most_common()} for v in ("majority", "rejected")},
        "agreement": {"four_families": panel(ALL), "three_families_without_claude": panel(MAIN), "three_families_without_grok": panel([m for m in ALL if m != "grok-4.7"]),
                      "cohen_kappa_by_pair": {f"{a} / {b}": cohen_kappa(list(accepts[a].values()), list(accepts[b].values())) for a, b in combinations(ALL, 2)},
                      "cohen_kappa_with_the_auditor": {m: cohen_kappa(list(accepts[m].values()), [p in audited for p in votes]) for m in ALL}},
        "scores": {name: score(part) for name, part in sets.items()},
        "verdict_by_pair": {p: {"verdict": verdict[p], "votes_by_query": votes[p], "objectors": objectors[p], "confirmed_by_the_auditor": p in audited} for p in votes},
    }

    j, p, w = out["judgments"], out["pairs"]["all"], out["who_objects"]["majority"]
    print(f"{j['picked_the_expected_one']:,} of the {j['picked_a_sentence']:,} times a reviewer picked a sentence, it was the expected one; {j['picked_neither'] + j['picked_both']} times it picked neither or both.")
    print(f"Pairs: {p['unanimous']} unanimous, {p['majority']} by majority (only Grok objects in {w['grok-4.7']}), {p['rejected']} rejected.")
    print(f"Krippendorff's alpha, by query: {out['agreement']['four_families']['by_query']['krippendorff_alpha']}")
    for name, s in out["scores"].items():
        print(f"\n{name}: {s['pairs']} pairs {s['by_type']}")
        for m, f in s["models"].items():
            print(f"  {m:20} {f['accuracy']:.3f} {f['ci95']}  same answer {f['same_answer']['pairs']:3}  " + ", ".join(f"{c} {a}/{b}" for c, (a, b) in f["same_answer_by_type"].items()))
    if args.out:
        args.out.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

"""Are the pairs well made? An inference model from another family checks every comparison.

The protocol runs this before any model is scored. A pair is confirmed when all of
its comparisons pass:
  - query <-> right: both directions P(entailment) >= 0.50 and argmax != contradiction
  - query <-> wrong: NOT mutually entailed (min(P_ent(q->wrong), P_ent(wrong->q)) < 0.50)

  python validate_items.py --out validation-deberta-v3.json
  python validate_items.py --items my-pairs.json --out my-audit.json
  python run_benchmark.py --items my-pairs.json --audit my-audit.json

The auditor makes mistakes too, so read what it rejects. The default one only knows
English; pass another with --model for pairs in other languages.
"""
from pathlib import Path
import argparse
import json
import os

from run_benchmark import ITEMS, load_items, pick_device

MODEL_ID = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
IN_WORDS = {
    "q_to_right_not_entailed": "the right sentence isn't taken to follow from its query",
    "right_to_q_not_entailed": "a query isn't taken to follow from its right sentence",
    "wrong_mutually_entailed": "the wrong sentence is taken as equivalent",
}


def score_pairs(model, tokenizer, pairs, device, batch_size=64):
    import torch
    import torch.nn.functional as F
    probs_all = []
    for i in range(0, len(pairs), batch_size):
        batch = pairs[i : i + batch_size]
        enc = tokenizer(
            [p[0] for p in batch],
            [p[1] for p in batch],
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        ).to(device)
        with torch.no_grad():
            logits = model(**enc).logits
            probs = F.softmax(logits, dim=-1).cpu().tolist()
        probs_all.extend(probs)
    return probs_all


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--items", type=Path, default=ITEMS)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default=MODEL_ID, help="an inference model (NLI) with entailment and contradiction labels")
    parser.add_argument("--device", default="auto", help="cpu, cuda or mps; without it, the fastest one available")
    parser.add_argument("--offline", action="store_true", help="don't download anything")
    args = parser.parse_args()
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    items, items_sha = load_items(args.items)
    device = pick_device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=args.offline)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, local_files_only=args.offline).to(device)
    model.eval()
    id2label = {int(k): v.lower() for k, v in model.config.id2label.items()}
    ent_idx = next(k for k, v in id2label.items() if "entail" in v)
    con_idx = next(k for k, v in id2label.items() if "contra" in v)

    # Four directed checks per comparison
    all_pairs = []
    comp_meta = []
    for it in items:
        for comp in it["comparisons"]:
            q = comp["query"]
            r = it[comp["right"]]
            w = it[comp["wrong"]]
            all_pairs.extend([(q, r), (r, q), (q, w), (w, q)])
            comp_meta.append((it["id"], it["category"], it.get("subcategory", ""), comp["comp_id"], comp.get("surface_order", "")))

    probs = score_pairs(model, tokenizer, all_pairs, device)

    comp_rows = []
    item_pass = {it["id"]: True for it in items}
    item_reasons = {it["id"]: [] for it in items}

    for idx, (iid, cat, sub, cid, sorder) in enumerate(comp_meta):
        p_qr, p_rq, p_qw, p_wq = probs[4 * idx : 4 * idx + 4]
        reasons = []
        if p_qr[ent_idx] < 0.50 or int(max(range(3), key=lambda k: p_qr[k])) == con_idx:
            reasons.append("q_to_right_not_entailed")
        if p_rq[ent_idx] < 0.50 or int(max(range(3), key=lambda k: p_rq[k])) == con_idx:
            reasons.append("right_to_q_not_entailed")
        if min(p_qw[ent_idx], p_wq[ent_idx]) >= 0.50:
            reasons.append("wrong_mutually_entailed")
        passed = len(reasons) == 0
        if not passed:
            item_pass[iid] = False
            item_reasons[iid].append({"comp_id": cid, "reasons": reasons})
        comp_rows.append({
            "item_id": iid,
            "comp_id": cid,
            "category": cat,
            "subcategory": sub,
            "surface_order": sorder,
            "passed": passed,
            "reasons": reasons,
            "p_entail": {
                "q_to_right": round(p_qr[ent_idx], 4),
                "right_to_q": round(p_rq[ent_idx], 4),
                "q_to_wrong": round(p_qw[ent_idx], 4),
                "wrong_to_q": round(p_wq[ent_idx], 4),
            },
        })

    validated_item_ids = [it["id"] for it in items if item_pass[it["id"]]]
    validated_comp_ids = [r["comp_id"] for r in comp_rows if r["passed"]]
    excluded_items = [
        {"id": it["id"], "category": it["category"], "subcategory": it.get("subcategory", ""), "failures": item_reasons[it["id"]]}
        for it in items if not item_pass[it["id"]]
    ]

    summary = {}
    for cat in dict.fromkeys(it["category"] for it in items):
        c_items = [it for it in items if it["category"] == cat]
        c_comps = [r for r in comp_rows if r["category"] == cat]
        summary[cat] = {
            "candidate_items": len(c_items),
            "validated_items": sum(item_pass[it["id"]] for it in c_items),
            "candidate_comparisons": len(c_comps),
            "validated_comparisons": sum(r["passed"] for r in c_comps),
            "strict_item_validated_comparisons": sum(len(it["comparisons"]) for it in c_items if item_pass[it["id"]]),
        }

    out = {
        "schema": "rag-relational-validation-v2",
        "validator_model": args.model,
        "items_sha256": items_sha,
        "n_candidate_items": len(items),
        "n_validated_items": len(validated_item_ids),
        "n_excluded_items": len(excluded_items),
        "n_candidate_comparisons": len(comp_rows),
        "n_validated_comparisons": len(validated_comp_ids),
        "n_strict_item_validated_comparisons": sum(len(it["comparisons"]) for it in items if item_pass[it["id"]]),
        "summary_by_category": summary,
        "validated_item_ids": validated_item_ids,
        "validated_comp_ids": validated_comp_ids,
        "excluded_items": excluded_items,
    }
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"Confirmed {len(validated_item_ids)} of {len(items)} pairs.")
    for cat, row in summary.items():
        print(f"  {cat}: {row['validated_items']} of {row['candidate_items']}")
    for e in excluded_items[:15]:
        print(f"Not confirmed: {e['id']}, because", " and ".join(dict.fromkeys(IN_WORDS[r] for f in e["failures"] for r in f["reasons"])))
    if len(excluded_items) > 15:
        print(f"...and {len(excluded_items) - 15} more in {args.out}")


if __name__ == "__main__":
    main()

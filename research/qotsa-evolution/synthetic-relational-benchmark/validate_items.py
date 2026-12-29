"""Independent validity audit of all 210 items / 840 comparisons using DeBERTa-v3 NLI.

Runs BEFORE any bi-encoder or cross-encoder reranker scoring.
Checks all 4 comparisons per item:
  - query <-> right: both directions P(entailment) >= 0.50 and argmax != contradiction
  - query <-> wrong: NOT mutually entailed (min(P_ent(q->wrong), P_ent(wrong->q)) < 0.50)

Writes validation-deberta-v3.json with full probabilities and locked validated IDs.
"""
from pathlib import Path
import hashlib
import json
import os

import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

HERE = Path(__file__).resolve().parent
ITEMS = HERE / "items.json"
OUT = HERE / "validation-deberta-v3.json"
MODEL_ID = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"


def score_pairs(model, tokenizer, pairs, device, batch_size=64):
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
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    raw = ITEMS.read_text()
    items_sha = hashlib.sha256(raw.encode()).hexdigest()
    data = json.loads(raw)
    items = data["items"]

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID, local_files_only=True).to(device)
    model.eval()
    id2label = {int(k): v.lower() for k, v in model.config.id2label.items()}
    ent_idx = next(k for k, v in id2label.items() if "entail" in v)
    con_idx = next(k for k, v in id2label.items() if "contra" in v)

    # 4 directed NLI checks per comparison x 840 comparisons = 3,360 pairs
    all_pairs = []
    comp_meta = []
    for it in items:
        for comp in it["comparisons"]:
            q = comp["query"]
            r = it[comp["right"]]
            w = it[comp["wrong"]]
            all_pairs.extend([(q, r), (r, q), (q, w), (w, q)])
            comp_meta.append((it["id"], it["category"], it["subcategory"], comp["comp_id"], comp["surface_order"]))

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
        {"id": it["id"], "category": it["category"], "subcategory": it["subcategory"], "failures": item_reasons[it["id"]]}
        for it in items if not item_pass[it["id"]]
    ]

    summary = {}
    for cat in ("roles", "order", "condition"):
        c_items = [it for it in items if it["category"] == cat]
        c_comps = [r for r in comp_rows if r["category"] == cat]
        summary[cat] = {
            "candidate_items": len(c_items),
            "validated_items": sum(item_pass[it["id"]] for it in c_items),
            "candidate_comparisons": len(c_comps),
            "validated_comparisons": sum(r["passed"] for r in c_comps),
            "strict_item_validated_comparisons": 4 * sum(item_pass[it["id"]] for it in c_items),
        }

    out = {
        "schema": "rag-relational-validation-840-deberta-v3-v1",
        "validator_model": MODEL_ID,
        "validator_family": "Microsoft DeBERTa-v3 (NLI)",
        "items_sha256": items_sha,
        "n_candidate_items": len(items),
        "n_validated_items": len(validated_item_ids),
        "n_excluded_items": len(excluded_items),
        "n_candidate_comparisons": len(comp_rows),
        "n_validated_comparisons": len(validated_comp_ids),
        "n_strict_item_validated_comparisons": 4 * len(validated_item_ids),
        "summary_by_category": summary,
        "validated_item_ids": validated_item_ids,
        "validated_comp_ids": validated_comp_ids,
        "excluded_items": excluded_items,
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(f"Validated items (all 4 comps pass): {len(validated_item_ids)}/{len(items)} ({4*len(validated_item_ids)}/{len(comp_rows)} comps)")
    print(f"Validated individual comparisons:   {len(validated_comp_ids)}/{len(comp_rows)}")
    print("By category:", json.dumps(summary, indent=2))
    if excluded_items:
        print(f"First 15 excluded items (of {len(excluded_items)}):")
        for e in excluded_items[:15]:
            print(" ", e)


if __name__ == "__main__":
    main()

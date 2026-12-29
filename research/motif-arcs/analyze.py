"""Create privacy-safe summaries and projections for the four-album study.

Run with the research environment after API outputs and embeddings are present.
Full lyrics and 1024-dimensional vectors remain in the ignored private cache.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
import umap

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
PRIVATE = ROOT / ".research-cache/motif-arcs"
RESULTS = HERE / "results"
FIGURES = ROOT / "static/img/motif-arcs"
OUT = RESULTS / "analysis.json"


def read(path):
    return json.loads(path.read_text())


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def main():
    albums = read(HERE / "albums.json")
    songs = read(RESULTS / "songs.json")
    blocks = read(RESULTS / "blocks.json")
    votes = read(RESULTS / "votes.json")
    rag = read(RESULTS / "rag.json")
    harness = read(RESULTS / "harness.json")
    cases = read(HERE / "harness_cases.json")["cases"]
    recognition = read(RESULTS / "recognition.json")
    song_by_id = {x["song_id"]: x for x in songs}
    album_by_id = {x["id"]: x for x in albums}
    block_by_id = {x["block_id"]: x for x in blocks}

    by_song = defaultdict(dict)
    for vote in votes:
        by_song[vote["song_id"]][vote["provider"]] = vote

    field_vocab = {
        "arc": {"repetition", "qualification", "contrast", "turn", "unresolved", "not_an_argument"},
        "stance": {"invitation", "devotion", "dependence", "possession", "resistance", "withdrawal",
                   "care", "ambivalence", "observation", "other"},
        "voice": {"first_singular", "first_plural", "addressed_you", "third_person", "multiple", "unclear"},
    }
    field_agreement = {}
    for field, allowed in field_vocab.items():
        paired = [
            (x.get("openai", {}).get("parsed") or {}, x.get("anthropic", {}).get("parsed") or {})
            for x in by_song.values()
        ]
        paired = [(a, b) for a, b in paired if a.get(field) in allowed and b.get(field) in allowed]
        agree = sum(a.get(field) == b.get(field) for a, b in paired)
        field_agreement[field] = {
            "n_songs": len(paired), "agree": agree,
            "rate": agree / max(1, len(paired)),
            "ineligible_pairs": 53 - len(paired),
        }

    annotation_validity = {}
    for provider in ("openai", "anthropic"):
        rows = [x for x in votes if x["provider"] == provider]
        errors = Counter(e for x in rows for e in x.get("validation", {}).get("errors", []))
        annotation_validity[provider] = {
            "n": len(rows),
            "valid": sum(x.get("validation", {}).get("valid", False) for x in rows),
            "invalid": sum(not x.get("validation", {}).get("valid", False) for x in rows),
            "error_types": dict(sorted(errors.items())),
        }

    album_rows = []
    track_plot = []
    for album in albums:
        tracks = [x for x in songs if x["album_id"] == album["id"]]
        per_provider = {}
        for provider in ("openai", "anthropic"):
            labels = Counter()
            for song in tracks:
                parsed = by_song[song["song_id"]].get(provider, {}).get("parsed") or {}
                if parsed:
                    labels[parsed.get("arc", "unparsed")] += 1
            per_provider[provider] = dict(sorted(labels.items()))
        album_rows.append({
            "album_id": album["id"], "title": album["title"], "artist": album["artist"],
            "year": album["year"], "tracks": len(tracks),
            "lyrical_tracks": sum(not x.get("is_instrumental") for x in tracks),
            "arc_labels_within_songs": per_provider,
        })
        for song in tracks:
            entry = {
                "song_id": song["song_id"], "album_id": album["id"],
                "title": song["title"], "position": song["position"],
                "is_instrumental": song.get("is_instrumental", False),
            }
            for provider in ("openai", "anthropic"):
                parsed = by_song[song["song_id"]].get(provider, {}).get("parsed") or {}
                entry[provider] = {
                    "arc": parsed.get("arc"), "stance": parsed.get("stance"),
                    "voice": parsed.get("voice"),
                    "motifs": [m.get("label") for m in parsed.get("motifs", []) if isinstance(m, dict)],
                } if parsed else None
            track_plot.append(entry)

    # Recompute citation diagnostics only for parseable answers. The original
    # artifact's all([]) expression counted an empty citation set as a pass.
    parsed_rag = [x for x in rag if isinstance(x.get("parsed"), dict)]
    rag_validity = {}
    for provider in ("openai", "anthropic"):
        rows = [x for x in rag if x["provider"] == provider]
        usable = [x for x in rows if isinstance(x.get("parsed"), dict)]
        has_cites = [x for x in usable if x.get("citation_ids")]
        address_ok = [
            x for x in has_cites
            if all(c in x.get("exposure_ids", []) and c in block_by_id for c in x["citation_ids"])
        ]
        relation_vocab = {"repetition", "qualification", "contrast", "turn", "unresolved", "insufficient"}
        rag_validity[provider] = {
            "n": len(rows), "parseable": len(usable), "unparsed": len(rows) - len(usable),
            "with_citations": len(has_cites), "citations_present_in_exposure": len(address_ok),
            "out_of_contract_relation": sum(x["parsed"].get("relation") not in relation_vocab for x in usable),
        }

    pair = defaultdict(dict)
    for row in rag:
        pair[(row["album_id"], row["question_id"], row["policy"])][row["provider"]] = row
    paired_parseable = [
        v for v in pair.values()
        if isinstance(v.get("openai", {}).get("parsed"), dict)
        and isinstance(v.get("anthropic", {}).get("parsed"), dict)
    ]
    relation_agree = sum(
        x["openai"]["parsed"].get("relation") == x["anthropic"]["parsed"].get("relation")
        for x in paired_parseable
    )
    continuity_agree = sum(
        x["openai"]["parsed"].get("continuity") == x["anthropic"]["parsed"].get("continuity")
        for x in paired_parseable
    )
    unique_conditions = {(x["album_id"], x["question_id"], x["policy"]): x for x in rag}
    rag_policy = {}
    for policy in ("bm25", "dense", "ordered_rag"):
        rows = [x for x in unique_conditions.values() if x["policy"] == policy]
        rag_policy[policy] = {
            "n_conditions": len(rows),
            "expanded": sum(bool(x.get("expanded")) for x in rows),
            "mean_context_bytes": sum(x.get("context_used_utf8_bytes", 0) for x in rows) / max(1, len(rows)),
            "mean_context_budget_bytes": sum(x.get("context_budget", 0) for x in rows) / max(1, len(rows)),
        }
    focus_contexts = [x for x in unique_conditions.values() if x["album_id"] == "beatles1964"]
    focus_track_retrieval = {
        "track": "And I Love Her", "position": 5, "contexts": len(focus_contexts),
        "retrieved_contexts": sum(any(block_by_id.get(bid, {}).get("position") == 5
                                       for bid in x.get("exposure_ids", [])) for x in focus_contexts),
        "by_question": {
            q: sum(any(block_by_id.get(bid, {}).get("position") == 5 for bid in x.get("exposure_ids", []))
                   for x in focus_contexts if x["question_id"] == q)
            for q in sorted({x["question_id"] for x in focus_contexts})
        },
    }

    # Cross-album edges are model-proposed relations, never gold narrative arcs.
    candidate_edges = []
    for row in parsed_rag:
        parsed = row["parsed"]
        if not isinstance(parsed.get("claims"), list):
            continue
        for claim in parsed["claims"]:
            refs = [x for x in claim.get("support_ids", []) if x in block_by_id]
            positions = sorted({block_by_id[x]["position"] for x in refs})
            if len(positions) < 2:
                continue
            candidate_edges.append({
                "album_id": row["album_id"], "question_id": row["question_id"],
                "policy": row["policy"], "provider": row["provider"],
                "relation": parsed.get("relation"), "start": positions[0], "end": positions[-1],
                "source_ids": refs,
            })

    case_by_id = {x["case_id"]: x for x in cases}
    harness_scores = []
    for provider in ("openai", "anthropic"):
        for split in ("dev", "test"):
            for policy in ("full", "dense"):
                rows = [x for x in harness if x["provider"] == provider and x["split"] == split and x["policy"] == policy]
                fields = ("relation", "speaker", "sufficient", "earlier_stance", "later_stance")
                record = {"provider": provider, "split": split, "policy": policy, "n": len(rows)}
                for field in fields:
                    record[field + "_accuracy"] = sum(
                        (x.get("parsed") or {}).get(field) == case_by_id[x["case_id"]]["expected"].get(field)
                        for x in rows
                    ) / max(1, len(rows))
                record["required_address_complete"] = sum(
                    set(case_by_id[x["case_id"]]["expected"].get("required_ids", [])).issubset(
                        (x.get("parsed") or {}).get("support_ids", [])
                    )
                    for x in rows
                ) / max(1, len(rows))
                harness_scores.append(record)

    # The small/large vectors are row-normalized vectors in the private cache.
    # Only the two-dimensional coordinates and summary statistics are exported.
    vector_store = {}
    pca_summary = {}
    projections = {}
    for name in ("small", "large"):
        arr = np.load(PRIVATE / f"{name}.npz")["vectors"].astype(np.float32)
        vector_store[name] = arr
        # Full SVD is cheap for 363 x 1024 and avoids randomized power-iteration
        # instability in some local BLAS builds.
        pca = PCA(n_components=10, svd_solver="full").fit(arr)
        cumulative = np.cumsum(pca.explained_variance_ratio_)
        pca_summary[name] = {
            "dimensions": int(arr.shape[1]), "embedded_unique_blocks": int(arr.shape[0]),
            "pc1": float(pca.explained_variance_ratio_[0]),
            "pc2": float(pca.explained_variance_ratio_[1]),
            "pc3": float(pca.explained_variance_ratio_[2]),
            "first_2_cumulative": float(cumulative[1]),
            "first_3_cumulative": float(cumulative[2]),
            "first_10_cumulative": float(cumulative[-1]),
        }
        reducer = umap.UMAP(
            n_neighbors=15, min_dist=0.2, metric="cosine", random_state=17,
            n_jobs=1, spread=1.0,
        )
        coords = reducer.fit_transform(arr)
        projections[name] = {"coords": coords, "pca": pca_summary[name]}

    small, large = (vector_store["small"].astype(np.float64),
                    vector_store["large"].astype(np.float64))
    sim_small = np.einsum("ik,jk->ij", small, small, optimize=False)
    sim_large = np.einsum("ik,jk->ij", large, large, optimize=False)
    upper = np.triu_indices(len(small), k=1)
    rank_corr = float(spearmanr(sim_small[upper], sim_large[upper]).statistic)
    k = 10
    nn_small = np.argsort(-sim_small, axis=1)[:, 1:k+1]
    nn_large = np.argsort(-sim_large, axis=1)[:, 1:k+1]
    nn_overlap = float(np.mean([len(set(a) & set(b)) / k for a, b in zip(nn_small, nn_large)]))
    block_unique = {}
    for b in blocks:
        block_unique.setdefault(b["unique_index"], b)
    unique_meta = [block_unique[i] for i in range(len(block_unique))]
    album_sizes = Counter(b["album_id"] for b in unique_meta)
    album_neighbors = {}
    for model, neighbors in (("small", nn_small), ("large", nn_large)):
        observed = []
        chance = []
        for i, js in enumerate(neighbors):
            album_id = unique_meta[i]["album_id"]
            observed.append(sum(unique_meta[j]["album_id"] == album_id for j in js) / k)
            chance.append((album_sizes[album_id] - 1) / (len(unique_meta) - 1))
        album_neighbors[model] = {
            "same_album_neighbor_rate_at_10": float(np.mean(observed)),
            "random_expected_rate": float(np.mean(chance)),
        }
    pca_summary["cross_model"] = {
        "pairwise_cosine_spearman": rank_corr,
        "mean_neighbor_overlap_at_10": nn_overlap,
        "album_neighborhoods": album_neighbors,
    }

    anchor = song_by_id["S005"]
    anchor_indices = sorted({b["unique_index"] for b in blocks if b["song_id"] == "S005"})
    anchor_neighbors = {}
    for model, vectors in (("small", small), ("large", large)):
        center = vectors[anchor_indices].mean(axis=0)
        center /= max(float(np.linalg.norm(center)), 1e-12)
        scores = np.einsum("i,ji->j", center.astype(np.float64),
                           vectors.astype(np.float64), optimize=False)
        by_album = {}
        for album in albums:
            if album["id"] == anchor["album_id"]:
                continue
            candidates = [i for i, b in enumerate(unique_meta) if b["album_id"] == album["id"]]
            candidates.sort(key=lambda i: float(scores[i]), reverse=True)
            seen = set(); top = []
            for i in candidates:
                b = unique_meta[i]; track = song_by_id[b["song_id"]]
                if b["song_id"] in seen:
                    continue
                seen.add(b["song_id"])
                top.append({"song_id": b["song_id"], "position": track["position"],
                            "title": track["title"], "similarity": float(scores[i]),
                            "block_id": b["block_id"]})
                if len(top) == 5:
                    break
            by_album[album["id"]] = top
        anchor_neighbors[model] = by_album
    pca_summary["anchor_song"] = anchor["title"]
    pca_summary["anchor_neighbors"] = anchor_neighbors

    coordinate_rows = []
    for block in blocks:
        ix = block["unique_index"]
        row = {k: block[k] for k in ("block_id", "song_id", "album_id", "position", "block_position", "unique_index")}
        for name in ("small", "large"):
            row[name + "_x"] = float(projections[name]["coords"][ix, 0])
            row[name + "_y"] = float(projections[name]["coords"][ix, 1])
        coordinate_rows.append(row)

    # Private receipt ledger is reduced to model-level counts and booked cost.
    ledger_path = PRIVATE / "ledger.json"
    ledger = read(ledger_path) if ledger_path.exists() else {"entries": []}
    api_usage = {}
    for entry in ledger.get("entries", []):
        key = entry["model"]
        api_usage.setdefault(key, {"requests": 0, "settled": 0, "rejected": 0, "not_transmitted": 0, "unknown": 0, "estimated_cost_usd": 0.0})
        group = api_usage[key]
        group["requests"] += 1
        status = entry.get("status")
        if status in group:
            group[status] += 1
        group["estimated_cost_usd"] += entry.get("cost_usd", 0.0) or 0.0

    recognition_stats = {}
    for provider in ("openai", "anthropic"):
        rows = [x for x in recognition if x["provider"] == provider]
        recognition_stats[provider] = {
            "n": len(rows),
            "exact_identifications": sum(x.get("recognized_exact_normalized", False) for x in rows),
            "wrong_or_unknown": sum(not x.get("recognized_exact_normalized", False) for x in rows),
        }

    summary = {
        "study": {
            "songs": len(songs), "lyrical_songs": sum(not x.get("is_instrumental") for x in songs),
            "blocks": len(blocks), "unique_blocks": len(unique_meta),
            "repeat_occurrences": len(blocks) - len(unique_meta),
            "albums": [{k: a[k] for k in ("id", "title", "artist", "year")} for a in albums],
        },
        "annotation_validation": annotation_validity,
        "provider_agreement": field_agreement,
        "album_song_internal_arc_labels": album_rows,
        "rag": {
            "responses": len(rag), "policy_conditions": len(unique_conditions),
            "provider_results": rag_validity, "paired_parseable_conditions": len(paired_parseable),
            "relation_agreement": {"agree": relation_agree, "n": len(paired_parseable)},
            "continuity_agreement": {"agree": continuity_agree, "n": len(paired_parseable)},
            "policies": rag_policy,
            "focus_track_retrieval": focus_track_retrieval,
            "cross_track_candidate_claims": len(candidate_edges),
        },
        "harness": harness_scores,
        "recognition_probe": recognition_stats,
        "embeddings": pca_summary,
        "api_usage": api_usage,
        "interpretation_limits": [
            "Purposive four-album case study; album, artist, language, genre and period are confounded.",
            "Lyrics only; embeddings and paraphrased annotations do not measure sound or aesthetic meaning.",
            "One generator model per provider; provider agreement is not independent human validation.",
            "Song-internal arc labels are annotations; cross-song relations are model-proposed RAG claims without lyric-level gold labels.",
            "The authored held-out harness has two test families and tests synthetic controls, not music interpretation.",
            "A source address can be correct while its paraphrase or claimed relation is unsupported.",
        ],
        "artifact_audit": [
            "Recomputed citation coverage only for parseable answers; the original rag.json flag used all([]), which reports an empty citation list as true.",
            "Fifteen of 106 song annotations fail at least one full-schema check; field agreement uses only pairs whose compared field is in its allowed vocabulary.",
        ],
    }
    dump(OUT, summary)
    dump(RESULTS / "track-plot-data.json", track_plot)
    dump(RESULTS / "embedding-coordinates.json", {
        "method": "UMAP on row-normalized OpenAI text-embedding-3-small and text-embedding-3-large vectors",
        "parameters": {"n_neighbors": 15, "min_dist": 0.2, "metric": "cosine", "random_state": 17},
        "models": ["small", "large"], "rows": coordinate_rows,
    })
    dump(RESULTS / "rag-edge-data.json", candidate_edges)
    print(json.dumps({
        "songs": summary["study"]["songs"], "blocks": summary["study"]["blocks"],
        "annotation_agreement": field_agreement, "rag": summary["rag"],
        "embeddings": pca_summary,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

"""Replay dense retrieval on cached blocks and frozen, previously used tasks."""
from hashlib import sha256
from itertools import combinations
import json
from math import comb
from pathlib import Path
from statistics import mean

import numpy as np


HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
CACHE = STUDY.parents[1] / ".research-cache/qotsa-evolution"
RESULT = HERE / "retrieval-scope.json"
WINDOW = 4


def read_json(path):
    return json.loads(path.read_text())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def query_receipt(short, queries):
    model = f"text-embedding-3-{short}"
    identity = sha256(json.dumps([model, 1024, queries], ensure_ascii=False).encode()).hexdigest()
    return CACHE / "catalogue-embedding-receipts" / f"{identity}.json"


def summarize(indices, blocks, required):
    evidence = {line for index in indices for line in blocks[index]["line_ids"]}
    return {
        "block_ids": [blocks[index]["block_id"] for index in indices],
        "known_anchors_found": len(evidence & required),
        "known_anchors_total": len(required),
        "complete": required <= evidence,
        "lines": sum(len(blocks[index]["line_ids"]) for index in indices),
    }


def uniform_reference(blocks, required):
    """Compute exact expected coverage for four blocks sampled without replacement."""
    total = len(blocks)
    picks = min(WINDOW, total)
    possible_draws = comb(total, picks)
    block_sets = [{i for i, block in enumerate(blocks) if anchor in block["line_ids"]}
                  for anchor in sorted(required)]
    miss_probabilities = [comb(total - len(indices), picks) / possible_draws
                          for indices in block_sets]
    complete_draws = possible_draws
    for size in range(1, len(block_sets) + 1):
        for sets in combinations(block_sets, size):
            complete_draws += (-1) ** size * comb(total - len(set.union(*sets)), picks)
    return {
        "mean_known_anchor_coverage": 1 - mean(miss_probabilities),
        "probability_complete": complete_draws / possible_draws,
    }


def replay():
    lock_path = STUDY / "results/rag-lock.json"
    query_path = STUDY / "retrieval-queries.json"
    rag_path = STUDY / "results/rag.json"
    segments_path = CACHE / "segments.json"
    lock = read_json(lock_path)
    if digest(query_path) != lock["retrieval_query_sha256"]:
        raise ValueError("English queries differ from the frozen retrieval lock")
    tasks = lock["tasks"]
    query_by_task = read_json(query_path)["queries"]
    queries = [query_by_task[task["task_id"]] for task in tasks]
    blocks = read_json(segments_path)
    block_ids = [block["block_id"] for block in blocks]
    rows = []
    inputs = {path.name: digest(path) for path in (lock_path, query_path, rag_path, segments_path)}
    frozen_rows = read_json(rag_path)["rows"]
    for short in ("small", "large"):
        receipt = query_receipt(short, queries)
        query_vectors = np.asarray(read_json(receipt)["vectors"], dtype=np.float64)
        vector_path = CACHE / "analysis" / f"{short}-blocks-1024.npz"
        with np.load(vector_path, allow_pickle=False) as data:
            store = dict(zip(data["ids"].tolist(), data["vectors"], strict=True))
        vectors = np.asarray([store[block_id] for block_id in block_ids])
        if vectors.shape != (len(blocks), 1024) or query_vectors.shape != (len(tasks), 1024):
            raise ValueError("Unexpected cached embedding dimensions")
        if not np.isfinite(query_vectors).all() or not np.allclose(np.linalg.norm(vectors, axis=1), 1):
            raise ValueError("Expected finite queries and unit-normalized cached block vectors")
        query_norms = np.linalg.norm(query_vectors, axis=1, keepdims=True)
        if np.any(query_norms == 0):
            raise ValueError("Expected nonzero cached query vectors")
        query_vectors /= query_norms
        inputs.update({receipt.name: digest(receipt), vector_path.name: digest(vector_path)})
        for task, query_vector in zip(tasks, query_vectors, strict=True):
            required = set(task["required_evidence_ids"])
            all_indices = np.argsort(-np.sum(vectors * query_vector, axis=1), kind="stable").tolist()
            named_indices = [index for index in all_indices if blocks[index]["song_id"] in task["song_ids"]]
            quota_indices = [next(index for index in named_indices if blocks[index]["song_id"] == song)
                             for song in task["song_ids"]]
            quota_indices.extend(index for index in named_indices if index not in quota_indices)
            policies = {
                "catalogue_top4": all_indices[:WINDOW],
                "named_songs_top4": named_indices[:WINDOW],
                "named_songs_quota_top4": quota_indices[:WINDOW],
            }
            replay_lines = {line for index in policies["named_songs_quota_top4"]
                            for line in blocks[index]["line_ids"]}
            frozen_exposure = [set(row["exposure_ids"]) for row in frozen_rows
                               if row["policy"] == f"dense_{short}" and row["task_id"] == task["task_id"]]
            if not frozen_exposure or any(replay_lines != lines for lines in frozen_exposure):
                raise ValueError(f"Replay differs from frozen exposures for {short} / {task['task_id']}")
            rows.append({
                "encoder": short, "task_id": task["task_id"], "named_candidate_blocks": len(named_indices),
                "policies": {name: summarize(indices, blocks, required) for name, indices in policies.items()},
            })

    aggregates = {}
    for short in ("small", "large"):
        aggregates[short] = {}
        for name in rows[0]["policies"]:
            selected = [row["policies"][name] for row in rows if row["encoder"] == short]
            aggregates[short][name] = {
                "complete_tasks": sum(row["complete"] for row in selected),
                "total_tasks": len(selected),
                "mean_known_anchor_coverage": mean(row["known_anchors_found"] / row["known_anchors_total"]
                                                   for row in selected),
                "total_known_anchors_found": sum(row["known_anchors_found"] for row in selected),
                "total_known_anchors": sum(row["known_anchors_total"] for row in selected),
            }

    random = {
        "catalogue": [uniform_reference(blocks, set(task["required_evidence_ids"])) for task in tasks],
        "named_songs": [
            uniform_reference([block for block in blocks if block["song_id"] in task["song_ids"]],
                              set(task["required_evidence_ids"])) for task in tasks
        ],
    }
    return {
        "scope": "Retrospective exposure of reviewer-selected line addresses on six reused English queries.",
        "candidate_blocks": len(blocks),
        "candidate_songs": len({block["song_id"] for block in blocks}),
        "max_blocks": WINDOW,
        "new_api_calls": 0,
        "frozen_named_quota_reproduced": True,
        "input_sha256": inputs,
        "aggregates": aggregates,
        "uniform_random_reference": {
            name: {
                "expected_complete_tasks": sum(row["probability_complete"] for row in reference),
                "mean_known_anchor_coverage": mean(row["mean_known_anchor_coverage"] for row in reference),
            }
            for name, reference in random.items()
        },
        "tasks": rows,
    }


if __name__ == "__main__":
    output = replay()
    RESULT.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(output["aggregates"], indent=2))

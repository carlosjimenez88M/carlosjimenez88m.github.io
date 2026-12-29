# Synthetic Relational Sensitivity Benchmark (210 items, 840 comparisons)

A standalone, zero-API benchmark and RAG regression test measuring whether dense bi-encoders and cross-encoder retrieval rerankers preserve **participant roles**, **temporal/causal order**, and **conditional dependency** when bag-of-words overlap and surface token position are both controlled to exactly `0.500`.

## Design

- **210 original English items** (zero song lyrics):
  - **Roles (70 items / 280 comparisons):** 30 `agent_patient`, 20 `dative_transfer`, 20 `asymmetric_social`.
  - **Order (70 items / 280 comparisons):** 35 `temporal_before_after`, 35 `causal_chain`.
  - **Condition (70 items / 280 comparisons):** 35 `if_then_converse`, 35 `only_if_converse`.
- **Exact word-multiset invariance:** For every item, candidates `c1` and `c2` contain the exact same multiset of lowercase word tokens (`Counter(tokens(c1)) == Counter(tokens(c2))`, asserted in `build_items.py`). Any unigram word-overlap scorer ties on all 840 comparisons (`0.500` tie-split).
- **Surface-position cancellation:** Each item pairs `c1` and `c2` with four queries (two relational states × two paraphrase frames: one `congruent` with the right candidate's left-to-right order, one `incongruent` with it). Any scorer that tracks only surface token order scores `1.000` on congruent frames, `0.000` on incongruent frames, `0.500` overall, and `0.000` on strict 4/4 item accuracy.
- **Independent NLI audit:** `validate_items.py` audits all 840 comparisons with `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` (a distinct model family) prior to retrieval scoring. Both the full 840-comparison set and the strict DeBERTa-validated subset are reported in `results.json`.

## Files

- `protocol.json` — Pre-scoring protocol, hypotheses, metrics, and model list.
- `build_items.py` — Deterministic generator for `items.json` (with exact word-multiset assertions).
- `items.json` — 210 items / 840 comparisons.
- `validate_items.py` — Independent DeBERTa-v3 NLI audit -> `validation-deberta-v3.json`.
- `run_benchmark.py` — Scores baselines, local bi-encoders, and local cross-encoder rerankers -> `results.json`.

## Running as a RAG regression test

```bash
# Score all local models and baselines (zero paid API calls)
python run_benchmark.py --out results.json

# Gate a specific encoder/reranker pair in CI (non-zero exit below threshold)
python run_benchmark.py --models bge_m3 bge_reranker_v2_m3 --min-acc 0.75
```

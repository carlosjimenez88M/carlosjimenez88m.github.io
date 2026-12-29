"""Exact posthoc random-selection reference for the six saved RAG tasks.

No API calls and no changes to the earlier experiment. The reference selects
one uniformly random block per song, then fills uniformly without replacement
to the same four-block budget. Every valid set is enumerated with its correct
probability under this two-stage procedure (not uniform over valid sets).
"""
from pathlib import Path
from itertools import combinations
import hashlib
import json
import math

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
ROOT = STUDY.parents[1]


def main():
    task_path = STUDY / 'results/verified-case-notes.json'
    block_path = ROOT / '.research-cache/qotsa-evolution/segments.json'
    result_path = STUDY / 'results/rag.json'
    tasks = json.loads(task_path.read_text())['retrieval_tasks']
    blocks = json.loads(block_path.read_text())
    saved = json.loads(result_path.read_text())['rows']
    policies = ('bm25', 'dense_small', 'dense_large', 'hybrid_rrf')
    rows = []
    for task in tasks:
        song_ids = task['song_ids']
        candidates = [b for b in blocks if b['song_id'] in song_ids]
        n, selected = len(candidates), min(4, len(candidates))
        groups = {sid: sum(b['song_id'] == sid for b in candidates) for sid in song_ids}
        anchors = set(task['required_evidence_ids'])
        total, coverage, complete = 0., 0., 0.
        for indices in combinations(range(n), selected):
            counts = {sid: sum(candidates[i]['song_id'] == sid for i in indices) for sid in song_ids}
            if not all(counts.values()):
                continue
            weight = math.prod(counts.values()) / math.prod(groups.values()) / math.comb(n - len(song_ids), selected - len(song_ids))
            exposure = {line for i in indices for line in candidates[i]['line_ids']}
            total += weight
            coverage += weight * len(exposure & anchors) / len(anchors)
            complete += weight * (anchors <= exposure)
        assert abs(total - 1.) < 1e-10
        actual = {}
        for policy in policies:
            output = [r for r in saved if r['task_id'] == task['task_id'] and r['policy'] == policy]
            assert len(output) == 2
            values = {(r['diagnostics']['anchor_exposure_fraction'], r['diagnostics']['complete_anchor_exposure']) for r in output}
            assert len(values) == 1, 'Exposure must not depend on answer provider'
            fraction, all_anchors = values.pop()
            actual[policy] = {'anchor_exposure_fraction': fraction, 'complete_anchor_exposure': all_anchors}
        rows.append({'task_id': task['task_id'], 'candidate_blocks': n, 'selected_blocks': selected,
                     'lyric_songs': len(song_ids), 'required_anchors': len(anchors),
                     'all_blocks_selected_by_construction': n == selected,
                     'random_expected_anchor_fraction': coverage, 'random_probability_complete_anchors': complete,
                     'actual': actual})
    aggregate = {'n_tasks': len(rows),
                 'random_expected_mean_anchor_fraction': sum(r['random_expected_anchor_fraction'] for r in rows) / len(rows),
                 'random_expected_complete_tasks': sum(r['random_probability_complete_anchors'] for r in rows),
                 'policies': {p: {'mean_anchor_fraction': sum(r['actual'][p]['anchor_exposure_fraction'] for r in rows) / len(rows),
                                  'complete_tasks': sum(r['actual'][p]['complete_anchor_exposure'] for r in rows)} for p in policies}}
    out = {'schema': 'qotsa-rag-posthoc-random-reference-1',
           'scope': 'Exact exposure reference, not answer quality, entailment accuracy or a held-out retrieval benchmark.',
           'random_policy': 'One uniformly random candidate per song, then remaining slots uniformly without replacement to k=4.',
           'source_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (task_path, block_path, result_path)},
           'rows': rows, 'aggregate': aggregate,
           'warning_es': 'Diagnóstico posterior sobre seis preguntas dirigidas y anclajes seleccionados. R04 recibe los cuatro bloques disponibles: no prueba capacidad selectiva. R05 recibe cuatro de cinco; el azar ya completa sus anclajes con probabilidad0.6. No se alteran las respuestas ni los resultados previos.'}
    path = HERE / 'rag-random-reference.json'
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(aggregate))


if __name__ == '__main__':
    main()

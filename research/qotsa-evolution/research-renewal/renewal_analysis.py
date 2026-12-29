"""Recompute the renewal's descriptive claims from all frozen outputs; no APIs."""
from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import json

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
ROOT = STUDY.parents[1]
DENSE = ('small', 'large', 'e5')


def load(path):
    return json.loads(path.read_text())


def build():
    probe = load(HERE / 'context-probe-results.json')
    readers = load(HERE / 'context-reader-results.json')
    private = load(ROOT / '.research-cache/qotsa-evolution/context-probe/inputs.json')
    controls = load(STUDY / 'control-results.json')
    assert len(probe['rows']) == 240 and len(probe['ablations']) == 180 and len(probe['reordered']) == 30
    assert len(readers['rows']) == 36 and not readers['request_errors']
    assert probe['design_sha256'] == private['design_sha256'] == readers['contract']['context_probe_design_sha256']
    assert probe['prototype_sha256'] == private['prototype_sha256'] == readers['contract']['prototype_sha256']
    dense = [r for r in probe['rows'] if r['encoder'] in DENSE and r['window'] > 0]
    by_case = []
    for cid in ('CP01', 'CP02', 'CP03', 'CP04', 'CP05', 'CP06'):
        group = [r for r in dense if r['case_id'] == cid]
        assert len(group) == 18
        disagreements = []
        for model in DENSE:
            for k in (1, 3, 6):
                rows = [r for r in group if r['encoder'] == model and r['window'] == k]
                if rows[0]['rank_profile_descriptive_only'] != rows[1]['rank_profile_descriptive_only']:
                    disagreements.append({'encoder': model, 'window': k,
                                          'profiles': {r['prototype_set']: r['rank_profile_descriptive_only'] for r in rows}})
        by_case.append({'case_id': cid, 'conditions': 18,
                        'rank_profiles': dict(Counter(r['rank_profile_descriptive_only'] for r in group)),
                        'positive_delta_count': sum(r['delta_margin'] > 0 for r in group),
                        'smallest_absolute_endpoint_margin': min(abs(r[p]['margin_B_minus_A']) for r in group for p in ('early', 'late')),
                        'prototype_rank_disagreements': disagreements,
                        'warning': 'Endpoint ranks under specified descriptions, not accuracy or mutually exclusive meanings.'})
    window_effect = []
    for model in DENSE:
        for family in ('A', 'B'):
            rows = [r for r in dense if r['case_id'] == 'CP02' and r['encoder'] == model and r['prototype_set'] == family]
            first = next(r for r in rows if r['window'] == 1)
            full = next(r for r in rows if r['window'] == 6)
            window_effect.append({'encoder': model, 'prototype_set': family,
                                 'late_margin_one_line': first['late']['margin_B_minus_A'],
                                 'late_margin_six_lines': full['late']['margin_B_minus_A'],
                                 'change_six_minus_one': full['late']['margin_B_minus_A'] - first['late']['margin_B_minus_A']})
    anchor_rows = [r for r in probe['ablations'] if r['encoder'] in DENSE and r['removed_is_anchor']]
    anchor_summary = []
    for cid in ('CP01', 'CP02', 'CP03'):
        group = [r for r in anchor_rows if r['case_id'] == cid]
        anchor_summary.append({'case_id': cid, 'conditions': len(group),
                               'anchor_rank1_margin_count': sum(r['rank_impact_margin_among_six'] == 1 for r in group),
                               'anchor_rank1_cos_B_count': sum(r['rank_impact_cos_B_among_six'] == 1 for r in group),
                               'rows': [{k: r[k] for k in ('encoder', 'prototype_set', 'removed_line_id', 'removed_words',
                                                          'impact_cos_B', 'impact_margin', 'rank_impact_cos_B_among_six',
                                                          'rank_impact_margin_among_six')} for r in group]})
    redundancy = []
    for case in ('CP01', 'CP02', 'CP03'):
        full = next(r for r in private['windows'] if r['case_id'] == case and r['position'] == 'late' and r['window'] == 6)
        groups = defaultdict(list)
        for lid, text in zip(full['line_ids'], full['texts']):
            groups[text].append(lid)
        redundancy.append({'case_id': case, 'source_lines': 6, 'distinct_line_texts': len(groups),
                           'repeated_groups': [{'line_ids': ids, 'multiplicity': len(ids)} for ids in groups.values() if len(ids) > 1],
                           'warning': 'Exact line repetitions; no words exported. A single deletion may leave equivalent repeated wording.'})
    order = []
    for model in DENSE:
        rows = [r for r in probe['reordered'] if r['encoder'] == model]
        order.append({'encoder': model, 'n_cases': 3,
                      'cos_original_reversed_min': min(r['cos_original_reversed'] for r in rows),
                      'cos_original_reversed_max': max(r['cos_original_reversed'] for r in rows),
                      'warning': 'Sensitivity to supplied line order; not a test of whether chronological story meaning must change.'})
    field_errors = [{'case_id': r['case_id'], 'window': r['window'], 'provider': r['provider'],
                     **{k: a[k] for k in ('position', 'prototype_set', 'function', 'field_errors')}}
                    for r in readers['rows'] for a in r['assessments'] if a['field_errors']]
    assert not any(r['validation_errors'] for r in readers['rows'])
    counts = Counter(a['status'] for r in readers['rows'] for a in r['assessments'] if not a['field_errors'])
    phases = {'context_probe_design_sha256': probe['design_sha256'], 'prototype_sha256': probe['prototype_sha256']}
    result = {'schema': 'qotsa-renewal-summary-v1', 'date': '2026-10-28', 'phase': 'New frozen exploratory context experiment after prior catalogue exploration.',
              'provenance': phases,
              'calibration': [{'encoder': r['encoder'], 'preserving_preferred': r['preference_count'], 'n': r['tests']} for r in controls['results']],
              'context': {'unique_texts': probe['n_unique_texts'], 'rows': len(probe['rows']), 'cases': by_case,
                          'ships_window_effect': window_effect, 'anchor_ablation': anchor_summary, 'redundancy': redundancy, 'order_sensitivity': order},
              'readers': {'responses': len(readers['rows']), 'assessments_received': sum(len(r['assessments']) for r in readers['rows']),
                          'assessments_usable_by_address': sum(counts.values()), 'usable_status_counts': dict(counts), 'field_errors': field_errors,
                          'global_relation_field': 'Archived diagnostic only; wording did not operationalize overlapping versus maintained sufficiently. Not used for findings.',
                          'warning': 'Source-indexed interpretations, not semantic entailment validation or a readout of the embedding vectors.'},
              'rag_random_reference': load(HERE / 'rag-random-reference.json')['aggregate'],
              'inference_limit': 'Purposively selected cases, current encoders and fixed descriptions. No historical prevalence, psychological maturity or general model-accuracy estimate.'}
    (HERE / 'renewal-summary.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'probe_rows': len(probe['rows']), 'reader_responses': len(readers['rows']),
                      'reader_assessments': sum(counts.values()), 'field_errors': len(field_errors),
                      'ships_margin_anchor_rank1': next(r['anchor_rank1_margin_count'] for r in anchor_summary if r['case_id'] == 'CP02')}))
    return result


if __name__ == '__main__':
    build()

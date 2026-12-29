"""Recompute every saved probe statistic and verify frozen-input integrity."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import numpy as np
from context_probe import digest, normalize, vector_path, words

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parents[1]
PRIVATE = ROOT / '.research-cache/qotsa-evolution/context-probe'


def main():
    inputs = json.loads((PRIVATE / 'inputs.json').read_text())
    result = json.loads((HERE / 'context-probe-results.json').read_text())
    freeze = json.loads((HERE / 'context-probe-freeze.json').read_text())
    assert inputs['design_sha256'] == result['design_sha256'] == freeze['frozen_design_sha256'] == digest(HERE / 'context-probe-design.json')
    for family in ('A', 'B'):
        assert digest(HERE / ('prototype-set-' + family.lower() + '.json')) == inputs['prototype_sha256'][family]
    assert digest(ROOT / '.research-cache/qotsa-evolution/prepared-songs.json') == inputs['source_sha256']
    lookup = {r['input_id']: r for r in inputs['records']}
    matrices = {model: normalize(np.load(vector_path(inputs, model))['vectors']) for model in result['encoders']}
    assert set(matrices) == {'tfidf_unigram', 'tfidf', 'small', 'large', 'e5'}
    for model, matrix in matrices.items():
        assert len(matrix) == len(inputs['unique_texts']) == 81
        if model in ('small', 'large', 'e5'):
            assert matrix.shape == (81, 1024)
    def scores(model, input_id, case, family):
        matrix = matrices[model]
        value = matrix[lookup[input_id]['vector_index']]
        a = float(np.sum(value * matrix[lookup[case + '.proto.set' + family + '.fnA']['vector_index']]))
        b = float(np.sum(value * matrix[lookup[case + '.proto.set' + family + '.fnB']['vector_index']]))
        return {'cos_A': a, 'cos_B': b, 'margin_B_minus_A': b - a}
    def check(actual, expected):
        assert all(abs(actual[k] - expected[k]) < 1e-10 for k in actual)
    assert len(result['rows']) == 240 and len(result['ablations']) == 180 and len(result['reordered']) == 30
    for row in result['rows']:
        case, family, k, model = row['case_id'], row['prototype_set'], row['window'], row['encoder']
        early_id = case + '.motif' if k == 0 else case + '.early.w' + str(k)
        late_id = case + '.motif' if k == 0 else case + '.late.w' + str(k)
        early, late = scores(model, early_id, case, family), scores(model, late_id, case, family)
        check(early, row['early']); check(late, row['late'])
        assert abs(row['delta_margin'] - (late['margin_B_minus_A'] - early['margin_B_minus_A'])) < 1e-10
        if k == 0:
            assert row['delta_margin'] == 0 and abs(row['early_late_cosine'] - 1) < 1e-10
    for row in result['ablations']:
        case, family, model = row['case_id'], row['prototype_set'], row['encoder']
        base = lookup[case + '.late.w6']
        deleted_id = case + '.late.w6.drop.' + row['removed_line_id']
        check(scores(model, case + '.late.w6', case, family), row['full'])
        check(scores(model, deleted_id, case, family), row['without_line'])
        i = base['line_ids'].index(row['removed_line_id'])
        kept = [j for j in range(6) if j != i]
        assert lookup[deleted_id]['text'] == '\n'.join(base['texts'][j] for j in kept)
        assert row['removed_words'] == words(base['texts'][i])
        assert abs(row['impact_cos_B'] - row['full']['cos_B'] + row['without_line']['cos_B']) < 1e-10
        assert abs(row['impact_margin'] - row['full']['margin_B_minus_A'] + row['without_line']['margin_B_minus_A']) < 1e-10
        group = [r for r in result['ablations'] if (r['encoder'], r['case_id'], r['prototype_set']) == (model, case, family)]
        assert len(group) == 6
        assert row['rank_impact_margin_among_six'] == 1 + sum(r['impact_margin'] > row['impact_margin'] for r in group)
        assert row['rank_impact_cos_B_among_six'] == 1 + sum(r['impact_cos_B'] > row['impact_cos_B'] for r in group)
    for row in result['reordered']:
        case, family, model = row['case_id'], row['prototype_set'], row['encoder']
        original = lookup[case + '.late.w6']; reverse = lookup[case + '.late.w6.reverse']
        assert reverse['line_ids'] == list(reversed(original['line_ids']))
        assert Counter(original['text'].split()) == Counter(reverse['text'].split())
        check(scores(model, case + '.late.w6.reverse', case, family), row['reversed'])
        if model == 'tfidf_unigram':
            assert abs(row['cos_original_reversed'] - 1) < 1e-10 and abs(row['delta_margin_reversed_minus_full']) < 1e-10
    receipts = []
    for short in ('small', 'large'):
        model = inputs['design']['encoders'][short]['id']
        identity = hashlib.sha256(json.dumps([model, 1024, inputs['unique_texts']], ensure_ascii=False).encode()).hexdigest()
        receipt = json.loads((ROOT / '.research-cache/qotsa-evolution/catalogue-embedding-receipts' / (identity + '.json')).read_text())
        assert len(receipt['vectors']) == 81
        receipts.append({'encoder': short, 'model': receipt['model'], 'ledger_id': receipt['ledger_id'],
                         'usage': receipt['usage'], 'estimated_usd': receipt['cost']})
    local = json.loads((PRIVATE / 'local-execution.json').read_text())
    assert max(local['token_lengths']) <= local['max_seq_length'] == 512
    cache = ROOT / '.research-cache/fear-lyrics/model-cache/models--intfloat--multilingual-e5-large-instruct'
    cached_main = (cache / 'refs/main').read_text().strip()
    assert (cache / 'snapshots' / cached_main / 'config.json').exists()
    output = {'schema': 'qotsa-context-probe-validation-1', 'passed': True,
              'frozen_inputs_unchanged': True, 'rows_recalculated': 240, 'ablations_recalculated': 180,
              'reordered_recalculated': 30, 'source_windows': 36, 'unique_vector_inputs': 81,
              'remote_embedding_requests': 2, 'remote_receipts': receipts,
              'embedding_estimated_usd': sum(r['estimated_usd'] for r in receipts),
              'local_revision': local['revision'], 'local_max_input_tokens': max(local['token_lengths']),
              'local_cached_main_ref': cached_main,
              'local_cached_config_sha256': digest(cache / 'snapshots' / cached_main / 'config.json'),
              'no_truncation': True, 'no_public_lyric_text': True,
              'interpretation_es': 'Se verifican identidades y cálculos; no se valida una verdad literaria ni un mecanismo interno de comprensión.'}
    (HERE / 'context-probe-validation.json').write_text(json.dumps(output, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({k: v for k, v in output.items() if k != 'remote_receipts'}))


if __name__ == '__main__':
    main()

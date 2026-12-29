"""Recompute descriptive secondary subtopic counts and retrieval diagnostics."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE / 'results'
PROVIDERS = ('openai', 'anthropic')


def main():
    source = RESULTS / 'subtopic-readings.json'
    readings = json.loads(source.read_text())
    rubric = json.loads((HERE / 'subtopic-rubric.json').read_text())
    songs = json.loads((RESULTS / 'songs.json').read_text())
    albums = json.loads((HERE / 'albums.json').read_text())
    assert len(readings['rows']) == 176 and len(songs) == 88
    assert not readings['request_errors']
    errors = [(r, e) for r in readings['rows'] for e in r['validation_errors']]
    # An out-of-vocabulary mechanism does not invalidate an otherwise usable
    # status or its addresses. Mask that field rather than silently recoding it
    # or repeatedly prompting until a preferred interpretation appears.
    assert all(e.startswith('mechanism:') for _, e in errors)
    field_issues = [{'song_id': r['song_id'], 'provider': r['provider'],
                     'subtopic_id': e.split(':')[1], 'field': 'mechanism', 'action': 'excluded_from_mechanism_counts'}
                    for r, e in errors]
    prepared = json.loads((HERE.parents[1] / '.research-cache/qotsa-evolution/prepared-songs.json').read_text())
    valid_source = {s['song_id']: {l['line_id'] for l in s['lines'] if l['text'].strip() and not l['is_section_label']} for s in prepared}
    blank_refs = []
    for row in readings['rows']:
        for item in row['parsed']['subtopics']:
            for key in ('evidence', 'counterevidence'):
                for address in item[key]:
                    if address not in valid_source[row['song_id']]:
                        blank_refs.append({'song_id': row['song_id'], 'provider': row['provider'],
                                           'subtopic_id': item['id'], 'field': key, 'address': address,
                                           'action': 'excluded_as_empty_or_section_only_source'})
            if item['status'] in ('present', 'ambiguous'):
                assert set(item['evidence']) & valid_source[row['song_id']]
    lookup = {(r['song_id'], r['provider']): {t['id']: t for t in r['parsed']['subtopics']}
              for r in readings['rows']}
    assert len(lookup) == 176
    summary = []
    for subtopic in rubric['subtopics']:
        tid = subtopic['id']
        pairs = [(s, lookup[(s['song_id'], 'openai')][tid], lookup[(s['song_id'], 'anthropic')][tid]) for s in songs]
        per_album = []
        for album in albums:
            selected = [r for r in pairs if r[0]['album_id'] == album['id']]
            providers = {}
            for position, provider in enumerate(PROVIDERS, 1):
                counts = Counter(r[position]['status'] for r in selected)
                providers[provider] = {
                    'n': len(selected), 'present': counts['present'], 'ambiguous': counts['ambiguous'],
                    'absent': counts['absent'], 'present_fraction': counts['present'] / len(selected),
                    'mechanisms_when_present': dict(Counter(r[position]['mechanism'] for r in selected
                        if r[position]['status'] == 'present' and r[position]['mechanism'] in subtopic['mechanisms'])),
                    'invalid_mechanism_when_present': sum(r[position]['status'] == 'present' and r[position]['mechanism'] not in subtopic['mechanisms'] for r in selected),
                    'development_when_present': dict(Counter(r[position]['development'] for r in selected if r[position]['status'] == 'present'))
                }
            per_album.append({'album_id': album['id'], 'album': album['title'], 'year': album['year'],
                              'n': len(selected), 'providers': providers,
                              'present_both': sum(a['status'] == b['status'] == 'present' for _, a, b in selected),
                              'present_either': sum('present' in (a['status'], b['status']) for _, a, b in selected),
                              'same_status': sum(a['status'] == b['status'] for _, a, b in selected)})
        totals = {provider: {status: sum(lookup[(s['song_id'], provider)][tid]['status'] == status for s in songs)
                             for status in ('present', 'ambiguous', 'absent')} for provider in PROVIDERS}
        summary.append({'id': tid, 'label_es': subtopic['label_es'], 'albums': per_album, 'totals': totals,
                        'status_agreement': sum(a['status'] == b['status'] for _, a, b in pairs) / 88,
                        'present_both_ids': [s['song_id'] for s, a, b in pairs if a['status'] == b['status'] == 'present'],
                        'present_either_ids': [s['song_id'] for s, a, b in pairs if 'present' in (a['status'], b['status'])],
                        'discordant_ids': [s['song_id'] for s, a, b in pairs if a['status'] != b['status']]})
    # Descriptive retrieval check using the new paired labels, never a gold
    # benchmark. Remove anchor, then count other consensus songs among k=5.
    geometry = json.loads((RESULTS / 'geometry.json').read_text())
    song_positions = {sid: i for i, sid in enumerate(geometry['song_ids'])}
    diagnostics = []
    for topic in summary:
        positive = {song_positions[sid] for sid in topic['present_both_ids']}
        if len(positive) < 3:
            continue
        for model in geometry['models']:
            if model['view'] != 'full' or model['dimensions'] != 1024 or model['short'] not in ('small', 'large', 'e5'):
                continue
            sim = np.asarray(model['song_similarity_matrix'])
            fractions = []
            for anchor in sorted(positive):
                candidates = sorted((i for i in range(88) if i != anchor), key=lambda i: (-sim[anchor, i], i))[:5]
                fractions.append(sum(i in positive for i in candidates) / 5)
            diagnostics.append({'subtopic_id': topic['id'], 'encoder': model['short'], 'consensus_songs': len(positive),
                                'mean_same_subtopic_among_5_neighbors': float(np.mean(fractions)),
                                'uniform_without_replacement_baseline': (len(positive) - 1) / 87,
                                'warning': 'Same exploratory labels used as reference; not accuracy or independent validation. No album or length adjustment.'})
    repairs = {'initial_rows': None, 'final_rows': len(readings['rows']), 'changed_status_fields': [], 'added_rows': []}
    initial_path = RESULTS / 'subtopic-readings-initial.json'
    if initial_path.exists():
        initial = json.loads(initial_path.read_text())['rows']
        repairs['initial_rows'] = len(initial)
        old = {(r['song_id'], r['provider']): r for r in initial}
        for row in readings['rows']:
            key = row['song_id'], row['provider']
            before = old.get(key, {}).get('parsed')
            if not isinstance(before, dict) or not isinstance(before.get('subtopics'), list):
                repairs['added_rows'].append({'song_id': key[0], 'provider': key[1], 'initial_missing_or_unparseable': True})
                continue
            previous = {t['id']: t for t in before['subtopics']}
            for item in row['parsed']['subtopics']:
                first = previous.get(item['id'], {}).get('status')
                if first != item['status']:
                    repairs['changed_status_fields'].append({'song_id': key[0], 'provider': key[1],
                                                             'subtopic_id': item['id'], 'before': first, 'after': item['status']})
    output = {'schema': 'qotsa-subtopic-secondary-analysis-v1',
              'phase': readings['contract']['phase'], 'n_songs': 88, 'n_readers': 2,
              'n_subtopics': len(summary), 'competitive_cap': None,
              'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
              'rubric_sha256': readings['contract']['rubric_sha256'],
              'warning_es': 'Conteos de juicios exploratorios sobre definiciones fijadas después de la primera lectura. Dos lectores presentes no equivalen a verdad; un cero significa no detección según esta regla.',
              'subtopics': summary, 'descriptive_neighbor_diagnostic': diagnostics,
              'structural_repair_sensitivity': repairs, 'field_validation': {
                  'status_fields_usable': 176 * len(summary), 'unusable_status_fields': 0,
                  'excluded_mechanism_fields': field_issues, 'excluded_empty_source_references': blank_refs}}
    (RESULTS / 'subtopic-analysis.json').write_text(json.dumps(output, ensure_ascii=False, indent=2))
    print(json.dumps({'subtopics': len(summary), 'paired_label_decisions': 88 * len(summary),
                      'exact_status_agreement': sum(t['status_agreement'] for t in summary) / len(summary),
                      'totals': [{'id': t['id'], 'both': len(t['present_both_ids']), **t['totals']} for t in summary]}, ensure_ascii=False))


if __name__ == '__main__':
    main()

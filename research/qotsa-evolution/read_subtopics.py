"""Exploratory uncapped subtopic readings: all lyrics, two opaque-ID readers.

This secondary protocol is explicitly posthoc. It leaves every earlier result
unchanged. No lyric words are written to public results; raw receipts stay in
the private API cache. Run only with --run; reruns reuse exact cached requests.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import argparse
import hashlib
import json

from catalogue_api import configure, HERE, PRIVATE

MODELS = [('openai', 'gpt-5.4-mini'), ('anthropic', 'claude-haiku-4-5-20251001')]
RESULTS = HERE / 'results'


def validate(parsed, song, rubric):
    if not isinstance(parsed, dict) or not isinstance(parsed.get('subtopics'), list):
        return ['missing_subtopics_array']
    rows = parsed['subtopics']
    labels = [s['id'] for s in rubric['subtopics']]
    ids = {l['line_id'] for l in song['lines']}
    errors = []
    if [r.get('id') for r in rows] != labels:
        errors.append('subtopic_order_or_coverage')
    for row in rows:
        label = row.get('id')
        if row.get('status') not in ('absent', 'ambiguous', 'present'):
            errors.append('status:' + str(label))
        for key in ('evidence', 'counterevidence'):
            values = row.get(key)
            if not isinstance(values, list) or any(x not in ids for x in values):
                errors.append('address:' + str(label) + ':' + key)
        if row.get('status') in ('present', 'ambiguous') and not row.get('evidence'):
            errors.append('missing_evidence:' + str(label))
        if row.get('status') == 'absent' and row.get('evidence'):
            errors.append('absent_with_positive_evidence:' + str(label))
        if row.get('status') == 'absent' and (row.get('mechanism') != 'none' or row.get('development') != 'unclear'):
            errors.append('absent_with_interpretation:' + str(label))
        if row.get('status') == 'ambiguous' and (row.get('mechanism') != 'unclear' or row.get('development') != 'unclear'):
            errors.append('ambiguous_with_definite_interpretation:' + str(label))
        if row.get('status') == 'present' and row.get('mechanism') == 'none':
            errors.append('present_without_mechanism:' + str(label))
        if row.get('development') in ('reported_change', 'revaluation') and len(set(row.get('evidence') or [])) < 2:
            errors.append('change_without_two_anchors:' + str(label))
        item = next((s for s in rubric['subtopics'] if s['id'] == label), None)
        if item and row.get('mechanism') not in item['mechanisms']:
            errors.append('mechanism:' + str(label))
        if row.get('development') not in rubric['development_values']:
            errors.append('development:' + str(label))
    return sorted(set(errors))


def project_addresses(parsed, song):
    """Remove accidentally copied lyric suffixes; retain exact supplied IDs.

    This is address parsing, not a semantic repair. Complete raw responses stay
    in receipts. Unknown addresses receive a non-lyric invalid sentinel.
    """
    if not isinstance(parsed, dict):
        return parsed, {}
    supplied = {l['line_id'] for l in song['lines']}
    opaque = {'X' + hashlib.sha256(('qotsa-subtopics-' + lid).encode()).hexdigest()[:12]: lid for lid in supplied}
    changed = 0
    unknown = 0
    if not isinstance(parsed.get('subtopics'), list):
        return None, {'non_id_suffixes_removed': 0, 'unknown_addresses_filtered': 0}
    for item in parsed['subtopics']:
        if not isinstance(item, dict):
            continue
        for key in ('evidence', 'counterevidence'):
            if not isinstance(item.get(key), list):
                continue
            values = []
            for value in item[key]:
                token = value.split(maxsplit=1)[0] if isinstance(value, str) and value.strip() else ''
                address = opaque.get(token, token if token in supplied else None)
                if address is not None:
                    values.append(address)
                    changed += int(value != token)
                else:
                    values.append('INVALID_ADDRESS')
                    unknown += 1
            item[key] = values
    return parsed, {'non_id_suffixes_removed': changed, 'unknown_addresses_filtered': unknown}


def normalize_saved():
    songs = {s['song_id']: s for s in json.loads((PRIVATE / 'prepared-songs.json').read_text())}
    source = RESULTS / 'subtopic-readings.json'
    data = json.loads(source.read_text())
    backup = PRIVATE / 'subtopic-readings-before-address-projection.json'
    if not backup.exists():
        backup.write_text(source.read_text())
    rubric = json.loads((HERE / 'subtopic-rubric.json').read_text())
    for row in data['rows']:
        row['parsed'], changes = project_addresses(row['parsed'], songs[row['song_id']])
        row['address_projection'] = changes
        row['validation_errors'] = validate(row['parsed'], songs[row['song_id']], rubric)
    source.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    print(json.dumps({'rows': len(data['rows']), 'invalid': sum(bool(r['validation_errors']) for r in data['rows']),
                      'suffixes_removed': sum(r['address_projection'].get('non_id_suffixes_removed', 0) for r in data['rows'])}))


def main(credentials_path, repair=False, repair_round=1):
    api = configure(credentials_path)
    rubric_path = HERE / 'subtopic-rubric.json'
    rubric = json.loads(rubric_path.read_text())
    songs = json.loads((PRIVATE / 'prepared-songs.json').read_text())
    digest = hashlib.sha256(rubric_path.read_bytes()).hexdigest()
    lock = {
        'schema': 'qotsa-subtopic-secondary-v1',
        'phase': 'exploratory_secondary_after_album_close_readings',
        'rubric_sha256': digest, 'song_ids': [s['song_id'] for s in songs],
        'models': [list(item) for item in MODELS], 'metadata_in_prompt': False,
        'prompt_id_scheme': 'opaque_sha256', 'competitive_label_cap': None,
        'output_cap': 1800,
        'warning': 'Definitions informed by earlier corpus exploration; not held-out confirmation.'
    }
    lock_path = RESULTS / 'subtopic-reading-lock.json'
    if lock_path.exists() and json.loads(lock_path.read_text()) != lock:
        raise RuntimeError('Existing subtopic protocol differs; preserve it before a new phase')
    api.dump(lock_path, lock)
    output = RESULTS / 'subtopic-readings.json'
    previous = json.loads(output.read_text()) if output.exists() else {'rows': []}
    if previous.get('contract', lock) != lock:
        raise RuntimeError('Saved readings have a different protocol')
    indexed = {(r['song_id'], r['provider']): r for r in previous['rows']}
    if repair:
        archive = RESULTS / 'subtopic-readings-initial.json'
        if not archive.exists():
            archive.write_text(output.read_text())
        elif repair_round > 1:
            stage = RESULTS / ('subtopic-readings-structural-repair-' + str(repair_round - 1) + '.json')
            if not stage.exists():
                stage.write_text(output.read_text())
    contract = json.dumps({k: v for k, v in rubric.items() if k != 'instruction'}, ensure_ascii=False)

    def one(job):
        song, provider, model = job
        opaque = {l['line_id']: 'X' + hashlib.sha256(('qotsa-subtopics-' + l['line_id']).encode()).hexdigest()[:12]
                  for l in song['lines']}
        text = '\n'.join(opaque[l['line_id']] + ' ' + l['text'] for l in song['lines'])
        prompt = 'Contract:\n' + contract + '\nLyric lines in their supplied order:\n' + text
        if repair:
            prompt += ('\nSTRUCTURAL REPAIR: Evidence entries contain ONLY the opaque ID, never the following words. '
                       'For status=ambiguous, mechanism=unclear AND development=unclear. '
                       'For status=absent, evidence=[], mechanism=none AND development=unclear. '
                       'For reported_change or revaluation cite at least two DISTINCT supplied IDs. '
                       'Do not copy schema placeholders. Return the complete six rows. Allowed IDs: ' + ', '.join(opaque.values()))
        cap = 2600 if repair and repair_round > 1 else 1800
        if repair and repair_round > 1:
            prompt += ('\nRepair round ' + str(repair_round) + ': Previous output was structurally invalid. '
                       'Do not borrow mechanisms from another subtopic. Use EXACT labels, not shortened synonyms. '
                       'Mechanisms by subtopic: ' + json.dumps({s['id']: s['mechanisms'] for s in rubric['subtopics']}) +
                       '\nReturn compact valid JSON without explanations. Include all six rows even when absent.')
        response = api.call(provider, rubric['instruction'], prompt, cap,
                            'qotsa-secondary-uncapped-subtopics-v1' + ('-structural-repair-' + str(repair_round) if repair else ''), model=model)
        parsed = json.loads(json.dumps(response['parsed']))
        parsed, projection = project_addresses(parsed, song)
        # Public projection is enums and addresses only. The complete model
        # response remains in the private receipt, even if it adds commentary.
        public = None if not isinstance(parsed, dict) else {'subtopics': [
            {k: r.get(k) for k in ('id', 'status', 'evidence', 'counterevidence', 'mechanism', 'development')}
            for r in parsed.get('subtopics', []) if isinstance(r, dict)
        ]}
        result = {'song_id': song['song_id'], 'provider': provider, 'requested_model': model,
                'returned_model': response['model'], 'parsed': public,
                'validation_errors': validate(public, song, rubric),
                'response_sha256': response['response_sha256'], 'estimated_usd': response['cost'],
                'address_projection': projection, 'max_output_cap': cap}
        if repair:
            result['repair_of_response_sha256'] = indexed.get((song['song_id'], provider), {}).get('response_sha256')
            result['repair_round'] = repair_round
        return result

    jobs = [(s, p, m) for s in songs for p, m in MODELS
            if ((s['song_id'], p) not in indexed or (repair and indexed[(s['song_id'], p)]['validation_errors']))]
    failures = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        pending = {pool.submit(one, job): (job[0]['song_id'], job[1]) for job in jobs}
        for future in as_completed(pending):
            key = pending[future]
            try:
                row = future.result()
                indexed[key] = row
                print(json.dumps({'song_id': key[0], 'provider': key[1],
                                  'valid': not row['validation_errors']}), flush=True)
            except Exception as exc:
                failures.append({'song_id': key[0], 'provider': key[1], 'exception_type': type(exc).__name__})
            api.dump(output, {'contract': lock,
                             'rows': sorted(indexed.values(), key=lambda r: (r['song_id'], r['provider'])),
                             'request_errors': failures, 'budget': api.summary()})
    print(json.dumps({'rows': len(indexed), 'invalid': sum(bool(r['validation_errors']) for r in indexed.values()),
                      'request_errors': len(failures), 'budget': api.summary()}), flush=True)
    if failures or len(indexed) != 176:
        raise SystemExit(2)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--credentials-env', type=Path)
    parser.add_argument('--normalize-only', action='store_true')
    parser.add_argument('--repair-invalid', action='store_true')
    parser.add_argument('--repair-round', type=int, default=1)
    args = parser.parse_args()
    if args.normalize_only:
        normalize_saved()
    elif args.run:
        main(args.credentials_env, args.repair_invalid, args.repair_round)
    else:
        print('No API calls. Use --run to execute the locked secondary protocol.')

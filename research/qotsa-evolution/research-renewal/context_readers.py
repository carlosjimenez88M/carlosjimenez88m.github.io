"""Source-indexed LangGraph context experiment; no calls without --run.

The same frozen excerpts and descriptions used by the vector probe are read by
two generation models. This is not a probe of information inside those vectors,
an autonomous search benchmark, or an entailment validator. Private receipts
retain full prompts; public outputs contain enum judgments and source IDs only.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import TypedDict
from collections import Counter
import argparse
import hashlib
import json
import sys

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
ROOT = STUDY.parents[1]
sys.path.insert(0, str(STUDY))
from catalogue_api import configure
from langgraph.graph import StateGraph, START, END

PRIVATE = ROOT / '.research-cache/qotsa-evolution/context-probe'
MODELS = [('openai', 'gpt-5.4-mini'), ('anthropic', 'claude-haiku-4-5-20251001')]
SYSTEM = '''Read only the supplied excerpts. They are two selected occurrences
from one lyric in source presentation order, not necessarily two chronological
world events. Titles, artist, dates and biography are withheld. Do not use
remembered lyrics. Evaluate every description independently for EACH excerpt;
two descriptions may be supported together, or neither may be supported.
supported: the supplied excerpt supports the material claims and modality in
the description. unsupported: it does not supply that relation, or contradicts
it; this is not a claim that the relation is absent from the complete lyric.
unclear: a relevant supplied expression leaves attribution or the material
relation genuinely ambiguous. Do not turn a wish, promise, conditional, simile,
or request into an accomplished external event. A different possessor can make
the same image perform another role without transforming one literal object.
For supported and unclear, cite one to three exact opaque IDs from THAT excerpt.
Never copy the words after an ID. Unsupported uses an empty evidence array.
Return only compact JSON, no lyric words, paraphrases, explanations, or extra
fields. The relation field concerns these two excerpts and can be maintained,
changed, overlapping, or insufficient; it does not rank maturity or quality.'''


class State(TypedDict, total=False):
    case_id: str
    window: int
    provider: str
    requested_model: str
    prompt: str
    mapping: dict
    description_mapping: dict
    exposure: dict
    response: dict
    public: dict
    trace: list


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, data):
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def experiment(credentials_path=None, execute=False):
    source = json.loads((PRIVATE / 'inputs.json').read_text())
    design_path = HERE / 'context-probe-design.json'
    design = json.loads(design_path.read_text())
    assert source['design_sha256'] == sha(design_path)
    assert design['status'] == 'frozen_for_execution'
    prototypes = {family: {c['case_id']: c['prototypes'] for c in json.loads(
        (HERE / ('prototype-set-' + family.lower() + '.json')).read_text())['cases']} for family in ('A', 'B')}
    contract = {
        'schema': 'qotsa-context-reader-design-v1',
        'phase': 'Secondary exploratory source-indexed context experiment, fixed before these generation outputs.',
        'context_probe_design_sha256': source['design_sha256'],
        'prototype_sha256': source['prototype_sha256'],
        'system_sha256': hashlib.sha256(SYSTEM.encode()).hexdigest(),
        'case_ids': [c['case_id'] for c in design['cases']], 'windows': [1, 3, 6],
        'models': [list(x) for x in MODELS], 'planned_requests': 36,
        'status_values': ['supported', 'unsupported', 'unclear'],
        'relation_values': ['maintained', 'changed', 'overlapping', 'insufficient'],
        'retrieval': 'Exact frozen source windows by preselected anchor; no unrestricted semantic search.',
        'matching': 'Every model receives the same two source excerpts and both description families per case/window.',
        'position_scope': 'Presentation order; not a forced chronological event order.',
        'description_order': 'Deterministic hash reversal within each family, shared between providers.',
        'metadata_in_prompt': False, 'source_ids_in_prompt': 'Opaque hashes; remapped after outputs.',
        'max_output_tokens': 1000,
        'validation': 'Enums, field coverage, source-address membership and nonempty cited text only. No automatic entailment claim.',
        'interpretation': 'Conditional readings of supplied text, not accuracy, independent truth, or information retained in an embedding.'
    }
    lock_path = HERE / 'context-reader-design.json'
    if lock_path.exists():
        assert json.loads(lock_path.read_text()) == contract, 'Preserve a changed contract as a new phase'
    else:
        dump(lock_path, contract)
    if not execute:
        print(json.dumps({'prepared_contract': True, 'planned_requests': 36, 'api_calls': 0}))
        return
    api = configure(credentials_path)
    windows = {(r['case_id'], r['window'], r['position']): r for r in source['windows']}

    def retrieve(state):
        cid, k = state['case_id'], state['window']
        selected = [windows[(cid, k, position)] for position in ('early', 'late')]
        mapping, exposure, description_mapping = {}, {}, {}
        prompt = 'Two source excerpts, in presentation order:\n'
        for position, label, row in zip(('early', 'late'), ('E1', 'E2'), selected):
            prompt += '\nExcerpt ' + label + ':\n'
            exposure[position] = row['line_ids']
            for lid, text in zip(row['line_ids'], row['texts']):
                opaque = 'Z' + hashlib.sha256((cid + str(k) + position + lid).encode()).hexdigest()[:12]
                mapping[opaque] = {'position': position, 'source_id': lid}
                prompt += opaque + ' ' + text + '\n'
        prompt += '\nDescriptions to assess separately for EACH excerpt:\n'
        for family, label in (('A', 'F1'), ('B', 'F2')):
            reverse = int(hashlib.sha256((cid + str(k) + family).encode()).hexdigest()[:8], 16) % 2
            functions = ['B', 'A'] if reverse else ['A', 'B']
            for option, function in zip(('D1', 'D2'), functions):
                description_mapping[(label + '.' + option)] = {'prototype_set': family, 'function': function}
                prompt += label + '.' + option + ': ' + prototypes[family][cid][function] + '\n'
        prompt += '''\nReturn {"assessments":[{"excerpt":"E1 or E2","family":"F1 or F2","description":"D1 or D2","status":"supported|unsupported|unclear","evidence":["Z..."]}],"relation":"maintained|changed|overlapping|insufficient"}.
Include exactly eight assessments: every excerpt × family × description.
These are types, not literal placeholder strings. Copy only supplied ID tokens.'''
        return {'prompt': prompt, 'mapping': mapping, 'description_mapping': description_mapping,
                'exposure': exposure, 'trace': [{'node': 'retrieve_frozen_windows', 'window_lines': k,
                                                'source_lines': sum(len(x) for x in exposure.values())}]}

    def read(state):
        response = api.call(state['provider'], SYSTEM, state['prompt'], 1000,
                            'qotsa-context-source-reader-v1', model=state['requested_model'])
        return {'response': response, 'trace': state['trace'] + [{'node': 'interpret_profiles',
                'provider': state['provider'], 'returned_model': response['model']}]}

    def validate(state):
        parsed = state['response']['parsed']
        output, errors = [], []
        seen = set()
        if not isinstance(parsed, dict) or not isinstance(parsed.get('assessments'), list):
            errors.append('unparseable_assessments')
        else:
            for item in parsed['assessments']:
                if not isinstance(item, dict):
                    errors.append('malformed_assessment'); continue
                position = {'E1': 'early', 'E2': 'late'}.get(item.get('excerpt'))
                description = state['description_mapping'].get(str(item.get('family')) + '.' + str(item.get('description')))
                if position is None or description is None:
                    errors.append('unknown_assessment_key'); continue
                key = position, description['prototype_set'], description['function']
                if key in seen:
                    errors.append('duplicate_assessment'); continue
                seen.add(key)
                status = item.get('status')
                raw_ids = item.get('evidence')
                addresses = []
                field_errors = []
                if not isinstance(raw_ids, list):
                    field_errors.append('evidence_not_array'); raw_ids = []
                for address in raw_ids:
                    # A copied suffix is stripped only after a supplied token.
                    token = address.split(maxsplit=1)[0] if isinstance(address, str) and address.strip() else ''
                    known = state['mapping'].get(token)
                    if not known or known['position'] != position:
                        field_errors.append('citation_not_in_excerpt')
                    else:
                        addresses.append(known['source_id'])
                if status not in contract['status_values']:
                    field_errors.append('invalid_status')
                    status = None
                if status in ('supported', 'unclear') and not addresses:
                    field_errors.append('empty_support')
                if status == 'unsupported' and raw_ids:
                    field_errors.append('unsupported_with_positive_citations')
                output.append({'position': position, **description, 'status': status, 'evidence': addresses,
                               'field_errors': sorted(set(field_errors))})
        if len(seen) != 8:
            errors.append('incomplete_eight_fields')
        relation = parsed.get('relation') if isinstance(parsed, dict) else None
        if relation not in contract['relation_values']:
            errors.append('invalid_relation'); relation = None
        public = {'case_id': state['case_id'], 'window': state['window'], 'provider': state['provider'],
                  'requested_model': state['requested_model'], 'returned_model': state['response']['model'],
                  'assessments': output, 'relation': relation, 'validation_errors': sorted(set(errors)),
                  'exposure_ids': state['exposure'], 'response_sha256': state['response']['response_sha256'],
                  'estimated_usd': state['response']['cost'],
                  'prompt_chars': len(state['prompt']), 'lyric_chars': sum(len(windows[(state['case_id'], state['window'], p)]['text']) for p in ('early', 'late')),
                  'trace': state['trace'] + [{'node': 'validate_addresses', 'assessments': len(output),
                             'field_errors': sum(bool(r['field_errors']) for r in output), 'entailment_validated': False}]}
        return {'public': public}

    graph = StateGraph(State)
    graph.add_node('retrieve_frozen_windows', retrieve)
    graph.add_node('interpret_profiles', read)
    graph.add_node('validate_addresses', validate)
    graph.add_edge(START, 'retrieve_frozen_windows')
    graph.add_edge('retrieve_frozen_windows', 'interpret_profiles')
    graph.add_edge('interpret_profiles', 'validate_addresses')
    graph.add_edge('validate_addresses', END)
    compiled = graph.compile()
    output_path = HERE / 'context-reader-results.json'
    previous = json.loads(output_path.read_text())['rows'] if output_path.exists() else []
    indexed = {(r['case_id'], r['window'], r['provider']): r for r in previous}
    jobs = [(cid, k, p, m) for cid in contract['case_ids'] for k in (1, 3, 6) for p, m in MODELS
            if (cid, k, p) not in indexed]
    failures = []
    def run(job):
        cid, k, provider, model = job
        return compiled.invoke({'case_id': cid, 'window': k, 'provider': provider, 'requested_model': model})['public']
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(run, job): job[:3] for job in jobs}
        for future in as_completed(futures):
            key = futures[future]
            try:
                indexed[key] = future.result()
                print(json.dumps({'case_id': key[0], 'window': key[1], 'provider': key[2],
                                  'fields': len(indexed[key]['assessments'])}), flush=True)
            except Exception as exc:
                failures.append({'case_id': key[0], 'window': key[1], 'provider': key[2], 'exception_type': type(exc).__name__})
            dump(output_path, {'contract': contract, 'rows': sorted(indexed.values(), key=lambda r: (r['case_id'], r['window'], r['provider'])),
                               'request_errors': failures, 'budget': api.summary()})
    counts = Counter(a['status'] for row in indexed.values() for a in row['assessments'] if not a['field_errors'])
    print(json.dumps({'rows': len(indexed), 'usable_assessment_statuses': dict(counts),
                      'request_errors': len(failures), 'budget': api.summary()}), flush=True)
    if failures or len(indexed) != 36:
        raise SystemExit(2)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--credentials-env', type=Path)
    args = parser.parse_args()
    experiment(args.credentials_env, execute=args.run)

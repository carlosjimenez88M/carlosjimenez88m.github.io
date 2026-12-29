"""Fixed context/prototype and line-ablation probe. Dry by default.

Private derived inputs retain lyrics; public outputs contain only source IDs,
lengths and similarity statistics. Paid calls require an explicitly frozen
contract and --remote. No reader/generation calls are made by this module.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import re
import sys

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
ROOT = STUDY.parents[1]
PRIVATE = ROOT / '.research-cache/qotsa-evolution/context-probe'
sys.path.insert(0, str(STUDY))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def words(text):
    return len(re.findall(r"\b[\w’']+\b", text))


def source_window(lines, anchor, k):
    position = next(i for i, line in enumerate(lines) if line['line_id'] == anchor)
    raw_start = position - (k - 1) // 2
    start = max(0, min(raw_start, len(lines) - k))
    selected = lines[start:start + k]
    assert len(selected) == k and any(line['line_id'] == anchor for line in selected)
    return selected, start != raw_start


def prepare():
    design_path = HERE / 'context-probe-design.json'
    design = json.loads(design_path.read_text())
    corpus_path = ROOT / '.research-cache/qotsa-evolution/prepared-songs.json'
    songs = {s['song_id']: s for s in json.loads(corpus_path.read_text())}
    sets = [json.loads((HERE / name).read_text()) for name in design['prototype_files']]
    if design['status'] == 'frozen_for_execution':
        expected = design['locked_inputs']
        assert digest(corpus_path) == expected['source_sha256']
        for name in design['prototype_files']:
            assert digest(HERE / name) == expected['prototype_sha256'][name]
    assert {s['set_id'] for s in sets} == {'A', 'B'}
    prototype_map = {s['set_id']: {c['case_id']: c['prototypes'] for c in s['cases']} for s in sets}
    records = []
    windows = []
    forbidden = re.compile(r'\b(?:fountain|ships|fortress|nicotine|valium|vicodin|marijuana|ecstasy|alcohol|cocaine|qotsa|queens of the stone age)\b', re.I)
    for case in design['cases']:
        cid = case['case_id']
        lines = [l for l in songs[case['song_id']]['lines'] if l['text'].strip() and not l['is_section_label']]
        for position in ('early', 'late'):
            anchor = case[position + '_anchor']
            for k in (1, 3, 6):
                selected, shifted = source_window(lines, anchor, k)
                texts = [l['text'] for l in selected]
                row = {'input_id': cid + '.' + position + '.w' + str(k), 'kind': 'window',
                       'case_id': cid, 'position': position, 'window': k, 'anchor_id': anchor,
                       'line_ids': [l['line_id'] for l in selected], 'texts': texts, 'text': '\n'.join(texts),
                       'boundary_shifted': shifted, 'word_count': words('\n'.join(texts))}
                records.append(row)
                windows.append(row)
        records.append({'input_id': cid + '.motif', 'kind': 'motif', 'case_id': cid,
                        'text': case['motif_control'], 'word_count': words(case['motif_control'])})
        for set_id in ('A', 'B'):
            for function in ('A', 'B'):
                text = prototype_map[set_id][cid][function]
                assert not forbidden.search(text), (cid, set_id, function)
                records.append({'input_id': cid + '.proto.set' + set_id + '.fn' + function,
                                'kind': 'prototype', 'case_id': cid, 'prototype_set': set_id,
                                'function': function, 'text': text, 'word_count': words(text)})
        if cid in design['ablations']['cases']:
            full = next(r for r in windows if r['case_id'] == cid and r['position'] == 'late' and r['window'] == 6)
            for i, removed in enumerate(full['line_ids']):
                kept = [j for j in range(6) if j != i]
                text = '\n'.join(full['texts'][j] for j in kept)
                records.append({'input_id': cid + '.late.w6.drop.' + removed, 'kind': 'ablation',
                                'case_id': cid, 'position': 'late', 'window': 5,
                                'removed_line_id': removed, 'removed_is_anchor': removed == full['anchor_id'],
                                'removed_word_count': words(full['texts'][i]),
                                'line_ids': [full['line_ids'][j] for j in kept], 'text': text, 'word_count': words(text)})
            text = '\n'.join(reversed(full['texts']))
            records.append({'input_id': cid + '.late.w6.reverse', 'kind': 'reordered',
                            'case_id': cid, 'position': 'late', 'window': 6,
                            'line_ids': list(reversed(full['line_ids'])), 'text': text, 'word_count': words(text)})
    assert len(windows) == 36 and len({r['input_id'] for r in records}) == len(records)
    # Identical texts share one input. In particular, the token-only control
    # cannot acquire different vectors merely because its occurrence ID differs.
    unique = list(dict.fromkeys(r['text'] for r in records))
    lookup = {text: i for i, text in enumerate(unique)}
    for row in records:
        row['vector_index'] = lookup[row['text']]
        row['text_sha256'] = hashlib.sha256(row['text'].encode()).hexdigest()
    payload = {'schema': 'qotsa-context-probe-private-inputs-1', 'design': design,
               'design_sha256': digest(design_path), 'source_sha256': digest(corpus_path),
               'prototype_sha256': {s: digest(HERE / ('prototype-set-' + s.lower() + '.json')) for s in ('A', 'B')},
               'records': records, 'windows': windows, 'unique_texts': unique}
    PRIVATE.mkdir(parents=True, exist_ok=True)
    dump(PRIVATE / 'inputs.json', payload)
    manifest = {k: v for k, v in payload.items() if k not in ('records', 'windows', 'unique_texts', 'design')}
    manifest.update({'records': [{k: v for k, v in r.items() if k not in ('text', 'texts')} for r in records],
                     'unique_input_count': len(unique), 'window_count': len(windows), 'no_lyrics_exported': True})
    dump(HERE / 'context-probe-input-manifest.json', manifest)
    return payload


def normalize(matrix):
    import numpy as np
    matrix = np.asarray(matrix, dtype=float)
    assert matrix.ndim == 2 and np.isfinite(matrix).all()
    norms = np.sqrt(np.einsum('ij,ij->i', matrix, matrix))
    assert np.all(norms > 0)
    return matrix / norms[:, None]


def vector_path(payload, short):
    return PRIVATE / (short + '-' + payload['design_sha256'][:12] + '.npz')


def lexical(payload):
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer
    for short, ngrams in [('tfidf_unigram', (1, 1)), ('tfidf', (1, 2))]:
        matrix = TfidfVectorizer(ngram_range=ngrams, min_df=1, sublinear_tf=True).fit_transform(payload['unique_texts']).toarray()
        np.savez_compressed(vector_path(payload, short), vectors=normalize(matrix))


def local(payload):
    import numpy as np
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    import torch
    from sentence_transformers import SentenceTransformer
    torch.set_num_threads(2)
    conf = payload['design']['encoders']['e5']
    model = SentenceTransformer(conf['id'], device='mps' if torch.backends.mps.is_available() else 'cpu',
                               cache_folder=str(ROOT / '.research-cache/fear-lyrics/model-cache'), local_files_only=True)
    model.max_seq_length = conf['max_seq_length']
    texts = [conf['instruction'] + text for text in payload['unique_texts']]
    token_lengths = [len(ids) for ids in model.tokenizer(texts, truncation=False)['input_ids']]
    assert max(token_lengths) <= model.max_seq_length
    vectors = normalize(model.encode(texts, batch_size=8, normalize_embeddings=True, show_progress_bar=False))
    np.savez_compressed(vector_path(payload, 'e5'), vectors=vectors)
    dump(PRIVATE / 'local-execution.json', {'design_sha256': payload['design_sha256'],
         'revision': getattr(model[0].auto_model.config, '_commit_hash', None), 'token_lengths': token_lengths,
         'max_seq_length': model.max_seq_length, 'dimensions': vectors.shape[1]})


def remote(payload, credential_path):
    import numpy as np
    from catalogue_api import configure, embed
    assert payload['design']['status'] == 'frozen_for_execution', 'Root must freeze the reviewed contract before paid execution'
    api = configure(credential_path)
    for short in ('small', 'large'):
        conf = payload['design']['encoders'][short]
        result = embed(payload['unique_texts'], conf['id'], conf['dimensions'])
        np.savez_compressed(vector_path(payload, short), vectors=normalize(result['vectors']))
    dump(PRIVATE / 'remote-budget.json', api.summary())


def analyze(payload):
    import numpy as np
    lookup = {r['input_id']: r for r in payload['records']}
    rows, ablations, reorder = [], [], []
    present_models = []
    for short in ('tfidf_unigram', 'tfidf', 'small', 'large', 'e5'):
        path = vector_path(payload, short)
        if not path.exists():
            continue
        present_models.append(short)
        vectors = normalize(np.load(path)['vectors'])
        assert len(vectors) == len(payload['unique_texts'])
        def vector(input_id):
            return vectors[lookup[input_id]['vector_index']]
        def scores(input_id, cid, set_id):
            value = vector(input_id)
            a = float(np.sum(value * vector(cid + '.proto.set' + set_id + '.fnA')))
            b = float(np.sum(value * vector(cid + '.proto.set' + set_id + '.fnB')))
            return {'cos_A': a, 'cos_B': b, 'margin_B_minus_A': b - a}
        for case in payload['design']['cases']:
            cid = case['case_id']
            for set_id in ('A', 'B'):
                for k in (0, 1, 3, 6):
                    early_id = cid + '.motif' if k == 0 else cid + '.early.w' + str(k)
                    late_id = cid + '.motif' if k == 0 else cid + '.late.w' + str(k)
                    early, late = scores(early_id, cid, set_id), scores(late_id, cid, set_id)
                    profile = ''.join('A' if x['margin_B_minus_A'] < 0 else 'B' if x['margin_B_minus_A'] > 0 else '=' for x in (early, late))
                    rows.append({'encoder': short, 'case_id': cid, 'prototype_set': set_id, 'window': k,
                                 'expected_relation': case['expected'], 'early': early, 'late': late,
                                 'delta_margin': late['margin_B_minus_A'] - early['margin_B_minus_A'],
                                 'early_late_cosine': float(np.sum(vector(early_id) * vector(late_id))),
                                 'rank_profile_descriptive_only': profile,
                                 'early_words': lookup[early_id]['word_count'], 'late_words': lookup[late_id]['word_count']})
                    if k == 0:
                        assert early == late and abs(rows[-1]['early_late_cosine'] - 1) < 1e-8
                if cid in payload['design']['ablations']['cases']:
                    full_id = cid + '.late.w6'
                    full = scores(full_id, cid, set_id)
                    local_rows = []
                    for item in payload['records']:
                        if item['case_id'] != cid or item['kind'] != 'ablation':
                            continue
                        deleted = scores(item['input_id'], cid, set_id)
                        local_rows.append({'encoder': short, 'case_id': cid, 'prototype_set': set_id,
                            'removed_line_id': item['removed_line_id'], 'removed_is_anchor': item['removed_is_anchor'],
                            'removed_words': item['removed_word_count'], 'full': full, 'without_line': deleted,
                            'impact_cos_B': full['cos_B'] - deleted['cos_B'],
                            'impact_margin': full['margin_B_minus_A'] - deleted['margin_B_minus_A']})
                    for item in local_rows:
                        item['rank_impact_cos_B_among_six'] = 1 + sum(other['impact_cos_B'] > item['impact_cos_B'] for other in local_rows)
                        item['rank_impact_margin_among_six'] = 1 + sum(other['impact_margin'] > item['impact_margin'] for other in local_rows)
                    ablations.extend(local_rows)
                    reverse_id = cid + '.late.w6.reverse'
                    reversed_scores = scores(reverse_id, cid, set_id)
                    reorder.append({'encoder': short, 'case_id': cid, 'prototype_set': set_id,
                                    'full': full, 'reversed': reversed_scores,
                                    'delta_margin_reversed_minus_full': reversed_scores['margin_B_minus_A'] - full['margin_B_minus_A'],
                                    'same_words': True, 'same_word_count': lookup[full_id]['word_count'] == lookup[reverse_id]['word_count'],
                                    'cos_original_reversed': float(np.sum(vector(full_id) * vector(reverse_id)))})
    assert present_models, 'No saved vectors for this exact contract; do not publish an empty result.'
    output = {'schema': 'qotsa-context-probe-results-1', 'phase': payload['design']['phase'],
              'design_sha256': payload['design_sha256'], 'prototype_sha256': payload['prototype_sha256'],
              'encoders': present_models, 'n_cases': 6, 'n_unique_texts': len(payload['unique_texts']),
              'warning_es': 'Afinidades y saliencia bajo hipótesis de lectura fijadas; no accuracy, etiquetas oro, comprensión interna ni curva histórica de madurez.',
              'rows': rows, 'ablations': ablations, 'reordered': reorder}
    dump(HERE / 'context-probe-results.json', output)
    print(json.dumps({'encoders': present_models, 'rows': len(rows), 'ablations': len(ablations), 'reordered': len(reorder)}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--lexical', action='store_true')
    parser.add_argument('--local', action='store_true')
    parser.add_argument('--remote', action='store_true')
    parser.add_argument('--analyze', action='store_true')
    parser.add_argument('--credentials-env', type=Path)
    args = parser.parse_args()
    if not any((args.prepare, args.lexical, args.local, args.remote, args.analyze)):
        print('No execution. Use --prepare for derived inputs, --lexical/--local for local vectors, --remote only after explicit root authorization and contract freeze, --analyze for saved vectors.')
        raise SystemExit(0)
    payload = prepare()
    if args.lexical: lexical(payload)
    if args.local: local(payload)
    if args.remote: remote(payload, args.credentials_env)
    if args.analyze: analyze(payload)

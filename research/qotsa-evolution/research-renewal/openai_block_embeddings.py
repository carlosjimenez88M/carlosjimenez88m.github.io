"""Embed the 513 stanza blocks with the OpenAI embedding models available to the key.

Paid step, explicit only. It (1) lists the account's models and keeps those whose id
contains "embedding" (ada-002 excluded as superseded), (2) requests every block at the
model's native dimension, (3) derives Matryoshka prefixes (256, 512, 1024) for the
text-embedding-3 family, where truncating and re-normalizing is the documented
equivalent of the `dimensions` parameter. Vectors stay in the ignored private cache;
the public receipt lists model ids, dimensions, token counts and cost only.

Usage (from the repository root):
  python research/qotsa-evolution/research-renewal/openai_block_embeddings.py --list
  python research/qotsa-evolution/research-renewal/openai_block_embeddings.py --run [--credentials-env PATH]

Costs are appended to the shared ledger and checked against its ceiling before each request.
"""
from pathlib import Path
import argparse
import datetime
import json
import sys
import uuid

import numpy as np
from sklearn.preprocessing import normalize

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ROOT = BASE.parents[1]
PRIVATE = ROOT / '.research-cache/qotsa-evolution'
LEDGER = PRIVATE / 'ledger.json'
RECEIPT = HERE / 'openai-block-embeddings.json'
sys.path.insert(0, str(BASE))
from credentials import load_credentials  # noqa: E402

# USD per million input tokens (OpenAI list prices for the text-embedding-3 family).
PRICES = {'text-embedding-3-small': 0.02, 'text-embedding-3-large': 0.13}
NATIVE = {'text-embedding-3-small': 1536, 'text-embedding-3-large': 3072}
SHORT = {'text-embedding-3-small': 'small', 'text-embedding-3-large': 'large'}
PREFIXES = (256, 512, 1024)
BATCH = 128


def client(override):
    from openai import OpenAI
    values, sources = load_credentials(override)
    if not values['openai']:
        raise SystemExit('No OpenAI credential configured.')
    return OpenAI(api_key=values['openai']), sources['openai']


def embedding_models(api):
    ids = sorted(m.id for m in api.models.list())
    return [i for i in ids if 'embedding' in i and 'ada' not in i]


def ledger_spent():
    data = json.loads(LEDGER.read_text())
    spent = sum(e.get('cost_usd') or e.get('reserved_usd') or 0 for e in data['entries'])
    return data, spent


def ledger_append(entry):
    data = json.loads(LEDGER.read_text())
    data['entries'].append(entry)
    LEDGER.write_text(json.dumps(data, indent=1))


def run(override, extra_models):
    api, source = client(override)
    available = embedding_models(api)
    models = [m for m in available if m in PRICES] + [m for m in extra_models if m in available and m not in PRICES]
    unknown = [m for m in available if m not in PRICES]
    blocks = sorted(json.loads((PRIVATE / 'segments.json').read_text()), key=lambda s: (s['song_id'], s['index']))
    texts = [b['text'] for b in blocks]
    ids = np.array([b['block_id'] for b in blocks])
    receipts = []
    for model in models:
        if model not in PRICES:
            raise SystemExit(f'{model}: no known price; add it to PRICES before running.')
        # Conservative reservation: ~4 characters per token, doubled.
        reserve = 2 * sum(len(t) for t in texts) / 4 / 1e6 * PRICES[model]
        data, spent = ledger_spent()
        if spent + reserve > data['ceiling_usd']:
            raise SystemExit(f'Ceiling would be exceeded: spent {spent:.4f} + {reserve:.4f} > {data["ceiling_usd"]}')
        vectors, tokens = [], 0
        for i in range(0, len(texts), BATCH):
            r = api.embeddings.create(model=model, input=texts[i:i + BATCH])
            vectors.extend(d.embedding for d in r.data)
            tokens += r.usage.prompt_tokens
        cost = tokens / 1e6 * PRICES[model]
        ledger_append({'id': uuid.uuid4().hex, 'model': model, 'purpose': 'qotsa-block-embeddings-native',
                       'reserved_usd': reserve, 'status': 'settled',
                       'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
                       'cost_usd': cost, 'usage': {'prompt_tokens': tokens, 'total_tokens': tokens}})
        X = np.asarray(vectors, float)
        native = X.shape[1]
        short = SHORT.get(model, model.replace('text-embedding-', '').replace('-', '_'))
        np.savez_compressed(PRIVATE / 'analysis' / f'{short}-blocks-native.npz', ids=ids, vectors=normalize(X))
        derived = []
        if model in NATIVE:
            assert native == NATIVE[model], (model, native)
            for d in PREFIXES:
                np.savez_compressed(PRIVATE / 'analysis' / f'{short}-blocks-prefix{d}.npz', ids=ids, vectors=normalize(X[:, :d]))
                derived.append(d)
        receipts.append({'model': model, 'native_dimensions': native, 'blocks': len(texts), 'prompt_tokens': tokens,
                         'cost_usd': round(cost, 6), 'matryoshka_prefixes': derived})
        print(json.dumps(receipts[-1]), flush=True)
    _, spent = ledger_spent()
    RECEIPT.write_text(json.dumps({
        'schema': 'qotsa-openai-block-embeddings-v1',
        'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'credential_source': source,
        'embedding_models_available': available,
        'models_run': receipts,
        'models_without_known_price': unknown,
        'dimension_method': 'native request; prefixes = first d components then L2 normalization',
        'study_total_usd_after': round(spent, 6)}, indent=1))
    print('receipt', RECEIPT.relative_to(BASE), 'study total', round(spent, 4))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--run', action='store_true')
    ap.add_argument('--credentials-env')
    ap.add_argument('--extra-model', action='append', default=[])
    a = ap.parse_args()
    if a.list:
        api, source = client(a.credentials_env)
        print(source, embedding_models(api))
    elif a.run:
        run(a.credentials_env, a.extra_model)
    else:
        ap.print_help()

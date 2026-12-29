"""Check configured API routes without sending lyrics or generating text.

Only key names and a filtered public-model inventory leave the private cache.
Run with --check to contact providers. Reading an inventory is not proof that
an inference request is billable, enabled, or successful.
"""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import argparse
import json
import requests
from credentials import load_credentials

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
PRIVATE = ROOT / '.research-cache/qotsa-evolution'


def inventory(override_path=None):
    credentials, sources = load_credentials(override_path)
    specs = [
        ('openai','OPENAI_API_KEY','https://api.openai.com/v1/models'),
        ('anthropic','ANTROPIC_API_KEY','https://api.anthropic.com/v1/models'),
        ('gemini','GEMINI_API_KEY','https://generativelanguage.googleapis.com/v1beta/models'),
        ('genius','GENIUS_API_KEY','https://api.genius.com/search'),
    ]

    def check(spec):
        provider, variable, url = spec
        key = credentials[provider]
        row = dict(provider=provider, variable=variable, configured=bool(key),
                   credential_source=sources[provider], inference_tested=False)
        if not key:
            return row
        headers = ({'x-api-key':key,'anthropic-version':'2023-06-01'} if provider=='anthropic'
                   else {'x-goog-api-key':key} if provider=='gemini'
                   else {'Authorization':'Bearer '+key})
        params = {'q':'Queens of the Stone Age'} if provider=='genius' else {'limit':100} if provider=='anthropic' else None
        try:
            response = requests.get(url,headers=headers,params=params,timeout=35)
            row['http_status']=response.status_code
            if response.status_code==200:
                body=response.json()
                if provider=='gemini':
                    row['models']=[{'id':m['name'],'methods':m.get('supportedGenerationMethods',[])}
                                   for m in body.get('models',[]) if 'embed' in m.get('name','') or 'flash' in m.get('name','')]
                elif provider=='openai':
                    row['models']=[m['id'] for m in body.get('data',[]) if m['id'].startswith(('text-embedding-','gpt-5.4','gpt-6'))]
                elif provider=='anthropic':
                    row['models']=[m['id'] for m in body.get('data',[]) if m['id'].startswith('claude-')]
                else:
                    row['public_search_hits']=len(body.get('response',{}).get('hits',[]))
                    row['lyrics_endpoint']=False
            # Retain error bodies privately for diagnosis; never print credentials or bodies.
            else:
                (PRIVATE/f'{provider}-inventory-error.txt').write_text(response.text)
        except requests.RequestException as exc:
            row['exception_type']=type(exc).__name__
        return row

    PRIVATE.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows=list(pool.map(check,specs))
    report={'checked_utc':datetime.now(timezone.utc).isoformat(),
            'scope':'Configured endpoints only; no lyrics sent, no paid inference or embedding request.',
            'providers':rows,
            'inference_billing_not_established':True}
    (PRIVATE/'provider-inventory.json').write_text(json.dumps(report,indent=2)+'\n')
    (HERE/'provider-inventory.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--credentials-env',type=Path)
    args=parser.parse_args()
    if args.check:
        inventory(args.credentials_env)
    else:
        print('No network request. Add --check to check the configured routes.')

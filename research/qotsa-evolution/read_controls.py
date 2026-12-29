"""Matched OpenAI/Anthropic readings of the original controls, not lyrics.

The labels and rationales used to design the controls are withheld. A/B order is
counterbalanced. Agreement with this small design is not a literary gold score.
"""
from pathlib import Path
import argparse, hashlib, json
from credentials import load_credentials
from provider_probes import api

HERE=Path(__file__).resolve().parent


def main(override_path):
    source=HERE/'semantic-controls.json'
    controls=json.loads(source.read_text())
    digest=hashlib.sha256(source.read_bytes()).hexdigest()
    assert json.loads((HERE/'controls-lock.json').read_text())['sha256']==digest
    items,expected=[],{}
    for i,c in enumerate(controls['controls']):
        a,b=(c['meaning_preserving'],c['meaning_changing']) if i%2==0 else (c['meaning_changing'],c['meaning_preserving'])
        items.append({'id':c['id'],'anchor':c['anchor'],'A':a,'B':b})
        expected[c['id']]='A' if i%2==0 else 'B'
    system='You compare stated propositions under an ordinary literal reading. Do not invent events. Return compact JSON only.'
    prompt=('For each item select which option most closely preserves the anchor proposition. '
            'Different propositions may both be compatible: this is not a contradiction test. '
            'Use a shared reference time. Return {"items":[{"id":"...","choice":"A|B|undetermined",'
            '"reason":"one short sentence"}]}. Do not use external context.\n'+json.dumps(items))
    credentials,_=load_credentials(override_path)
    api.key=lambda provider:credentials[provider]
    results=[]
    for provider in ('openai','anthropic'):
        r=api.call(provider,system,prompt,1600,'qotsa-original-control-readers-v1')
        rows=(r.get('parsed') or {}).get('items',[])
        valid=len(rows)==len(items) and {x.get('id') for x in rows}==set(expected)
        assert valid,'Incomplete response; preserve receipt and inspect before reporting'
        for x in rows:
            assert x.get('choice') in ('A','B','undetermined')
            x['agrees_with_constructed_preference']=x['choice']==expected[x['id']]
        results.append({'provider':provider,'model':r['model'],
                        'agreement_count':sum(x['agrees_with_constructed_preference'] for x in rows),
                        'items_count':len(rows),'rows':rows,'estimated_usd':r['cost']})
    report={'control_sha256':digest,'scope':'Original sentence controls only; no lyrics or QOTSA findings.',
            'a_b_order':'Preserving A on even-indexed items and B on odd-indexed items; labels/rationales withheld.',
            'agreement_is_validation_truth':False,'results':results,'budget':api.summary()}
    api.dump(HERE/'control-reader-results.json',report)
    print(json.dumps([{k:v for k,v in r.items() if k!='rows'} for r in results],indent=2))
    print(json.dumps(report['budget'],indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',action='store_true');p.add_argument('--credentials-env',type=Path)
    args=p.parse_args()
    if args.run:main(args.credentials_env)
    else:print('No API calls. Add --run to read the frozen original controls.')

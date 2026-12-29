"""Bounded readiness checks on original text, never on song lyrics.

Private receipts and a separate conservative USD 1 stop-loss ledger are used.
No automatic retries. A successful probe establishes availability, not quality.
The legacy helper supplies ledger locking and the verified Haiku request shape.
"""
from pathlib import Path
import argparse,hashlib,importlib.util,json
import requests
from credentials import load_credentials

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
spec=importlib.util.spec_from_file_location('qotsa_budget',ROOT/'research/motif-arcs/api.py')
api=importlib.util.module_from_spec(spec);spec.loader.exec_module(api)
api.PRIVATE=ROOT/'.research-cache/qotsa-evolution'
api.PRIVATE.mkdir(parents=True,exist_ok=True)
api.CEILING=1.0
api.PRICES.update({'gemini-embedding-2':(.20,0),'gemini-3.1-flash-lite':(.25,1.50)})

TEXT='A speaker hopes to leave the room; the text reports no departure.'


def google(model,body):
    purpose='qotsa-readiness-original-text'
    identity=hashlib.sha256(json.dumps([model,body],sort_keys=True).encode()).hexdigest()
    dest=api.PRIVATE/'probes'/(identity+'.json')
    if dest.exists():return json.loads(dest.read_text())['summary']
    serialized=json.dumps(body,ensure_ascii=False)
    rid=api.reserve(model,serialized,128 if ':generateContent' in body.get('_route','') else 0,purpose)
    route=body.pop('_route')
    result={'provider':'gemini','model':model,'lyrics_sent':False,'original_probe_only':True}
    try:
        response=requests.post('https://generativelanguage.googleapis.com/v1beta/models/'+model+route,
                               headers={'x-goog-api-key':api.key('gemini')},json=body,timeout=45)
        result['http_status']=response.status_code
        record={'ledger_id':rid,'request_body':body,'status':response.status_code,'raw':response.text}
        if response.status_code!=200:
            api.settle(rid,'rejected' if 400<=response.status_code<500 else 'unknown')
            result['success']=False
        else:
            d=response.json();usage=d.get('usageMetadata',{})
            result['success']=True
            if 'embedding' in d:
                vector=d['embedding'].get('values',[])
                result['returned_dimensions']=len(vector)
            else:
                output=''.join(p.get('text','') for c in d.get('candidates',[]) for p in c.get('content',{}).get('parts',[]))
                result['parsed']=api.parse_json(output)
            if usage:
                cost=(usage.get('promptTokenCount',0)*api.PRICES[model][0]
                      +(usage.get('candidatesTokenCount',0)+usage.get('thoughtsTokenCount',0))*api.PRICES[model][1])/1e6
                api.settle(rid,'settled',cost,usage);result['estimated_usd']=cost
            else:
                # Missing metering is not zero cost: retain the conservative reserve.
                api.settle(rid,'unknown');result['usage_missing_reserve_retained']=True
    except requests.RequestException as exc:
        api.settle(rid,'unknown');result.update(success=False,exception_type=type(exc).__name__)
        record={'ledger_id':rid,'exception_type':type(exc).__name__}
    record['summary']=result;api.dump(dest,record)
    return result


def main(override_path=None):
    credentials,sources=load_credentials(override_path)
    def credential(provider):
        value=credentials.get(provider)
        if not value:raise RuntimeError('Study credential not configured')
        return value
    api.key=credential
    inventory=json.loads((HERE/'provider-inventory.json').read_text())
    providers={p['provider']:p for p in inventory['providers']}
    previous=json.loads((HERE/'provider-probes.json').read_text()) if (HERE/'provider-probes.json').exists() else {}
    previous_google=next((r for r in previous.get('results',[]) if r.get('provider')=='gemini' and r.get('http_status')==429),None)
    results=[]
    if providers['anthropic'].get('http_status')==200:
        try:
            r=api.call('anthropic','Return only the requested compact JSON.',
                       TEXT+' Return {"departure_observed":false}.',128,'qotsa-readiness-original-text')
            results.append({'provider':'anthropic','model':r['model'],'success':True,'parsed':r['parsed'],
                            'estimated_usd':r['cost'],'lyrics_sent':False})
        except Exception as exc:
            results.append({'provider':'anthropic','success':False,'exception_type':type(exc).__name__,'lyrics_sent':False})
    if previous_google:
        results.append({**previous_google,'reused_previous_status':True,
                        'note':'Unchanged Google credential; no automatic retry of the quota rejection.'})
    elif providers['gemini'].get('http_status')==200:
        r=google('gemini-embedding-2',{'_route':':embedContent','model':'models/gemini-embedding-2',
                    'content':{'parts':[{'text':TEXT}]},'embedContentConfig':{'outputDimensionality':1024,'autoTruncate':False}})
        results.append(r)
        if r['success']:
            results.append(google('gemini-3.1-flash-lite',{'_route':':generateContent',
                  'contents':[{'parts':[{'text':TEXT+' Return only {"departure_observed":false}.'}]}],
                  'generationConfig':{'maxOutputTokens':128}}))
    if providers['openai'].get('http_status')==200:
        for model in ('text-embedding-3-small','text-embedding-3-large'):
            try:
                r=api.embed([TEXT],model,'qotsa-readiness-original-text')
                results.append({'provider':'openai','model':model,'success':True,
                                'returned_dimensions':len(r['vectors'][0]),'estimated_usd':r['cost'],
                                'lyrics_sent':False})
            except Exception as exc:
                results.append({'provider':'openai','model':model,'success':False,
                                'exception_type':type(exc).__name__,'lyrics_sent':False})
        try:
            r=api.call('openai','Return only the requested compact JSON.',
                       TEXT+' Return {"departure_observed":false}.',128,'qotsa-readiness-original-text')
            results.append({'provider':'openai','model':r['model'],'success':True,'parsed':r['parsed'],
                            'estimated_usd':r['cost'],'lyrics_sent':False})
        except Exception as exc:
            results.append({'provider':'openai','success':False,'exception_type':type(exc).__name__,'lyrics_sent':False})
    else:
        results.append({'provider':'openai','success':False,'not_attempted':'Inventory authentication failed; credential refresh needed.','lyrics_sent':False})
    report={'scope':'Availability probes, not evidence about QOTSA lyrics or model accuracy.',
            'credential_sources':sources,'results':results,'budget':api.summary()}
    api.dump(HERE/'provider-probes.json',report)
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true')
    parser.add_argument('--credentials-env',type=Path)
    args=parser.parse_args()
    if args.run:main(args.credentials_env)
    else:print('No API calls. Add --run for the bounded original-text probes.')

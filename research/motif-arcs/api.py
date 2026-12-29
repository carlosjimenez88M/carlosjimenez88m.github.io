"""First-party APIs with a process-safe USD 1 ledger; private raw receipts only.

No automatic retries. A byte-per-token input bound plus maximum output is
reserved before every POST. Unknown billing outcomes retain that reservation.
"""
from __future__ import annotations
import contextlib, datetime, fcntl, hashlib, json, time, uuid
from pathlib import Path
import requests
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[2]
PRIVATE = ROOT / '.research-cache/motif-arcs'
PRIVATE.mkdir(parents=True, exist_ok=True)
MODELS = {'openai': 'gpt-5.4-mini', 'anthropic': 'claude-haiku-4-5-20251001', 'gemini': 'gemini-2.5-flash'}
PRICES = {'gpt-5.4-mini': (.75,4.5), 'claude-haiku-4-5-20251001': (1.,5.),
          'gemini-2.5-flash': (.30,2.5), 'text-embedding-3-small': (.02,0), 'text-embedding-3-large': (.13,0)}
CEILING = 1.0

def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2))
    tmp.replace(path)

@contextlib.contextmanager
def ledger():
    with (PRIVATE/'ledger.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        path=PRIVATE/'ledger.json'
        data=json.loads(path.read_text()) if path.exists() else {'ceiling_usd':CEILING,'entries':[]}
        yield data
        dump(path,data)

def summary():
    with ledger() as data:
        entries=data['entries']
        return {'ceiling_usd':CEILING,'accounted_usd':sum(e.get('cost_usd',0) for e in entries),
                'unsettled_reserved_usd':sum(e['reserved_usd'] for e in entries if e['status'] in ('reserved','unknown')),
                'requests':len(entries),'successful':sum(e['status']=='settled' for e in entries),
                'rejected':sum(e['status']=='rejected' for e in entries),
                'not_transmitted':sum(e['status']=='not_transmitted' for e in entries),
                'unknown':sum(e['status']=='unknown' for e in entries)}

def reserve(model, text, output, purpose):
    # UTF-8 bytes bound byte-level input tokenizers; 256 covers API framing.
    bound=(len(text.encode('utf-8'))+256)*PRICES[model][0]/1e6 + output*PRICES[model][1]/1e6
    rid=uuid.uuid4().hex
    with ledger() as data:
        exposure=sum(e.get('cost_usd',0)+(e['reserved_usd'] if e['status'] in ('reserved','unknown') else 0) for e in data['entries'])
        if exposure+bound>CEILING: raise RuntimeError('Budget reservation refused; ceiling would be exceeded')
        data['entries'].append({'id':rid,'model':model,'purpose':purpose,'reserved_usd':bound,
            'status':'reserved','utc':datetime.datetime.now(datetime.UTC).isoformat()})
    return rid

def settle(rid,status,cost=0,usage=None):
    with ledger() as data:
        entry=next(e for e in data['entries'] if e['id']==rid)
        if status=='settled' and cost>entry['reserved_usd']+1e-9:
            raise RuntimeError('Usage exceeded conservative reservation')
        entry.update(status=status,cost_usd=cost,usage=usage or {})

def key(provider):
    env=dotenv_values(ROOT/'.env')
    name={'openai':'OPENAI_API_KEY','anthropic':'ANTROPIC_API_KEY','gemini':'GEMINI_API_KEY'}[provider]
    # Support the commonly spelled alias without printing either secret.
    value=env.get(name) or (env.get('ANTHROPIC_API_KEY') if provider=='anthropic' else None)
    if not value: raise RuntimeError(f'{provider} credential not configured')
    return value

def parse_json(text):
    text=text.strip()
    if text.startswith('```'):
        text=text.split('\n',1)[1].rsplit('```',1)[0].strip()
    try: return json.loads(text)
    except (ValueError,TypeError): return None

def call(provider,system,prompt,max_output,purpose,model=None):
    """Serialize identical payloads so concurrent policy cells share one receipt."""
    model=model or MODELS[provider]
    identity=hashlib.sha256(json.dumps([provider,model,system,prompt,max_output],ensure_ascii=False).encode()).hexdigest()
    directory=PRIVATE/'receipts';directory.mkdir(parents=True,exist_ok=True)
    with (directory/(identity+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        return _call_unlocked(provider,system,prompt,max_output,purpose,model)

def _call_unlocked(provider,system,prompt,max_output,purpose,model=None):
    model=model or MODELS[provider]
    identity=hashlib.sha256(json.dumps([provider,model,system,prompt,max_output],ensure_ascii=False).encode()).hexdigest()
    dest=PRIVATE/'receipts'/(identity+'.json')
    if dest.exists():
        old=json.loads(dest.read_text())
        if old.get('result') is not None: return old['result']
        raise RuntimeError('Previous unsuccessful request retained; no automatic retry')
    rid=reserve(model,system+prompt,max_output,purpose)
    if provider=='openai':
        url='https://api.openai.com/v1/responses'
        headers={'Authorization':'Bearer '+key(provider)}
        body={'model':model,'instructions':system,'input':prompt,'max_output_tokens':max_output,'reasoning':{'effort':'none'}}
    elif provider=='anthropic':
        url='https://api.anthropic.com/v1/messages'
        headers={'x-api-key':key(provider),'anthropic-version':'2023-06-01'}
        body={'model':model,'system':system,'messages':[{'role':'user','content':prompt}],'max_tokens':max_output,'temperature':0}
    else:
        url='https://generativelanguage.googleapis.com/v1beta/models/'+model+':generateContent'
        headers={'x-goog-api-key':key(provider)}
        body={'systemInstruction':{'parts':[{'text':system}]},'contents':[{'parts':[{'text':prompt}]}],
              'generationConfig':{'maxOutputTokens':max_output,'temperature':0,'thinkingConfig':{'thinkingBudget':0}}}
    started=time.monotonic()
    record={'ledger_id':rid,'request':{'url':url,'body':body},'purpose':purpose}
    try:
        response=requests.post(url,headers=headers,json=body,timeout=120)
        record.update(status_code=response.status_code,headers=dict(response.headers),raw=response.text,latency_s=time.monotonic()-started)
        if response.status_code!=200:
            settle(rid,'rejected' if 400<=response.status_code<500 else 'unknown')
            dump(dest,record)
            raise RuntimeError(f'{provider} request unsuccessful; private receipt retained')
        payload=response.json(); usage=payload.get('usage',payload.get('usageMetadata',{}))
        if provider=='openai':
            output=''.join(c.get('text','') for m in payload.get('output',[]) for c in m.get('content',[]) if c.get('type')=='output_text')
            it,ot=usage.get('input_tokens',0),usage.get('output_tokens',0)
        elif provider=='anthropic':
            output=''.join(c.get('text','') for c in payload.get('content',[]) if c.get('type')=='text')
            it=usage.get('input_tokens',0)+usage.get('cache_read_input_tokens',0)+usage.get('cache_creation_input_tokens',0)
            ot=usage.get('output_tokens',0)
        else:
            output=''.join(c.get('text','') for m in payload.get('candidates',[]) for c in m.get('content',{}).get('parts',[]))
            it=usage.get('promptTokenCount',0); ot=usage.get('candidatesTokenCount',0)+usage.get('thoughtsTokenCount',0)
        if not usage: raise RuntimeError('Usage receipt missing')
        cost=(it*PRICES[model][0]+ot*PRICES[model][1])/1e6
        settle(rid,'settled',cost,usage)
        result={'provider':provider,'model':payload.get('model',payload.get('modelVersion',model)),
            'requested_model':model,'parsed':parse_json(output),'usage':usage,'cost':cost,
            'request_id':response.headers.get('x-request-id',response.headers.get('request-id',payload.get('id'))),
            'response_sha256':hashlib.sha256(output.encode()).hexdigest()}
        record.update(output_text=output,result=result)
        dump(dest,record)
        return result
    except requests.RequestException as exc:
        # DNS failures happen before a request can be transmitted. Other failures
        # retain their full reserve because their billing outcome is unknown.
        no_network='NameResolutionError' in str(exc) or 'Failed to resolve' in str(exc)
        settle(rid,'not_transmitted' if no_network else 'unknown')
        record['exception_type']=type(exc).__name__;record['not_transmitted']=no_network;dump(dest,record)
        raise RuntimeError('Network outcome unknown; reservation retained') from None

def embed(texts,model,purpose):
    identity=hashlib.sha256(json.dumps([model,1024,texts],ensure_ascii=False).encode()).hexdigest()
    dest=PRIVATE/'embeddings'/(identity+'.json')
    if dest.exists():
        previous=json.loads(dest.read_text())
        if 'vectors' in previous: return previous
        raise RuntimeError('Previous embedding request failed; inspect its private receipt before an explicit retry')
    rid=reserve(model,''.join(texts),0,purpose)
    try:
        response=requests.post('https://api.openai.com/v1/embeddings',headers={'Authorization':'Bearer '+key('openai')},
            json={'model':model,'input':texts,'dimensions':1024},timeout=120)
        receipt={'ledger_id':rid,'status_code':response.status_code,'headers':dict(response.headers),'raw':response.text}
        if response.status_code!=200:
            settle(rid,'rejected' if 400<=response.status_code<500 else 'unknown');dump(dest,receipt)
            raise RuntimeError('Embedding request unsuccessful; retained privately')
        payload=response.json(); usage=payload['usage']; cost=usage['prompt_tokens']*PRICES[model][0]/1e6
        settle(rid,'settled',cost,usage)
        receipt.update(vectors=[x['embedding'] for x in sorted(payload['data'],key=lambda x:x['index'])],
            usage=usage,cost=cost,model=payload.get('model',model),request_id=response.headers.get('x-request-id'))
        dump(dest,receipt);return receipt
    except requests.RequestException as exc:
        no_network='NameResolutionError' in str(exc) or 'Failed to resolve' in str(exc)
        settle(rid,'not_transmitted' if no_network else 'unknown')
        dump(dest,{'ledger_id':rid,'network_unknown':not no_network,'not_transmitted':no_network})
        raise RuntimeError('Embedding network request unsuccessful; private receipt retained') from None

def preflight():
    reports=[]
    for provider in ('openai','anthropic','gemini'):
        try:
            if provider=='anthropic':
                response=requests.get('https://api.anthropic.com/v1/models/'+MODELS[provider],
                    headers={'x-api-key':key(provider),'anthropic-version':'2023-06-01'},timeout=60)
                dump(PRIVATE/'anthropic-model-availability.json',{'status':response.status_code,'raw':response.text,'headers':dict(response.headers)})
            result=call(provider,'Return only a compact JSON object.','Original test phrase: a copper bell rests beside a violet window. Return {"ok":true}.',40,'preflight')
            reports.append({'provider':provider,'available':True,'model':result['model'],'usage':result['usage'],'cost':result['cost']})
        except Exception as exc:
            reports.append({'provider':provider,'available':False,'error_type':type(exc).__name__})
    dump(PRIVATE/'preflight.json',reports)
    print(json.dumps({'preflight':reports,'ledger':summary()}))

if __name__=='__main__': preflight()

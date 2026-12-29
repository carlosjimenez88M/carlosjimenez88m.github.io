"""Budgeted catalogue API runtime. No keys or full texts in public output."""
from pathlib import Path
import hashlib, json
import numpy as np
import requests
from credentials import load_credentials
from provider_probes import api

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
PRIVATE=ROOT/'.research-cache/qotsa-evolution'


def configure(override_path=None):
    keys,_=load_credentials(override_path)
    api.key=lambda provider:keys[provider]
    api.CEILING=5.0
    api.PRICES.update({'gpt-5.4':(2.5,15.),'claude-sonnet-4-6':(3.,15.)})
    with api.ledger() as data:
        data['ceiling_usd']=5.0
        data['scope']='User-authorized full eight-album execution; conservative local stop-loss, 2026-10-26.'
    return api


def embed(texts,model,dimensions=None):
    identity=hashlib.sha256(json.dumps([model,dimensions,texts],ensure_ascii=False).encode()).hexdigest()
    dest=PRIVATE/'catalogue-embedding-receipts'/(identity+'.json')
    if dest.exists():
        old=json.loads(dest.read_text())
        if 'vectors' not in old:raise RuntimeError('Previous failed embedding retained; inspect before an explicit retry')
        return old
    # JSON framing included in the conservative reservation.
    body={'model':model,'input':texts}
    if dimensions is not None:body['dimensions']=dimensions
    rid=api.reserve(model,json.dumps(body),0,'qotsa-catalogue-embeddings')
    receipt={'ledger_id':rid,'requested_model':model,'requested_dimensions':dimensions}
    try:
        r=requests.post('https://api.openai.com/v1/embeddings',headers={'Authorization':'Bearer '+api.key('openai')},json=body,timeout=90)
        receipt.update(status_code=r.status_code,raw=r.text)
        if r.status_code!=200:
            api.settle(rid,'rejected' if 400<=r.status_code<500 else 'unknown')
            api.dump(dest,receipt);raise RuntimeError('Embedding unsuccessful; details retained privately')
        data=r.json();usage=data['usage']
        cost=usage['prompt_tokens']*api.PRICES[model][0]/1e6
        api.settle(rid,'settled',cost,usage)
        vectors=[x['embedding'] for x in sorted(data['data'],key=lambda x:x['index'])]
        assert len(vectors)==len(texts) and np.isfinite(np.asarray(vectors)).all()
        receipt.update(vectors=vectors,usage=usage,cost=cost,model=data.get('model',model))
        api.dump(dest,receipt);return receipt
    except requests.RequestException:
        api.settle(rid,'unknown');api.dump(dest,receipt)
        raise RuntimeError('Network outcome unknown; reservation retained') from None


def normalize(x):
    x=np.asarray(x,dtype=np.float64)
    assert np.isfinite(x).all()
    norms=np.linalg.norm(x,axis=1,keepdims=True)
    assert np.all(norms>0)
    return x/norms

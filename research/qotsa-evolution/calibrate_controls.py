"""Compare encoders on frozen original controls, not on QOTSA lyrics.

No automatic retries. Provider receipts and vectors remain private. The public
result contains derived similarities and all failures, never credential values.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse, hashlib, json
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from credentials import load_credentials
from provider_probes import api

HERE=Path(__file__).resolve().parent


def analyze(controls, vectors, name):
    x=np.asarray(vectors,dtype=float)
    assert x.ndim==2 and x.shape[0]==3*len(controls['controls'])
    assert np.isfinite(x).all()
    x=x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
    rows=[]
    for i,c in enumerate(controls['controls']):
        a,p,t=x[3*i:3*i+3]
        # Elementwise reduction avoids platform BLAS warnings on short vectors.
        same,changed=float(np.sum(a*p)),float(np.sum(a*t))
        assert np.isfinite([same,changed]).all() and -1.000001<=min(same,changed)<=max(same,changed)<=1.000001
        rows.append({'test_id':c['id'],'transformation':c['transformation'],
                     'cos_preserving':same,'cos_changing':changed,'margin':same-changed,
                     'preferred_preserving':bool(same>changed)})
    return {'encoder':name,'items':len(x),'dimensions':x.shape[1],
            'preference_count':sum(r['preferred_preserving'] for r in rows),
            'tests':len(rows),'mean_margin':float(np.mean([r['margin'] for r in rows])),
            'rows':rows}


def main(run=False,override_path=None):
    source=HERE/'semantic-controls.json'
    controls=json.loads(source.read_text())
    digest=hashlib.sha256(source.read_bytes()).hexdigest()
    freeze=HERE/'controls-lock.json'
    if freeze.exists():
        assert json.loads(freeze.read_text())['sha256']==digest,'Controls changed after freezing'
    else:
        api.dump(freeze,{'sha256':digest,'frozen_utc':datetime.now(timezone.utc).isoformat(),
                        'scope':'Original diagnostics fixed before obtaining their vectors; not a registered QOTSA result.'})
    texts=[c[field] for c in controls['controls'] for field in ('anchor','meaning_preserving','meaning_changing')]
    # Lexical control deliberately preserves negation words and uses no stop list.
    tfidf=TfidfVectorizer(ngram_range=(1,2),lowercase=True,stop_words=None)
    results=[analyze(controls,tfidf.fit_transform(texts).toarray(),'TF–IDF word 1–2')]
    if run:
        credentials,_=load_credentials(override_path)
        api.key=lambda provider:credentials[provider]
        for model in ('text-embedding-3-small','text-embedding-3-large'):
            receipt=api.embed(texts,model,'qotsa-original-controls-v1')
            result=analyze(controls,receipt['vectors'],model+' · 1024')
            result.update(estimated_usd=receipt['cost'],requested_model=model,
                          returned_model=receipt['model'])
            results.append(result)
    report={'run_utc':datetime.now(timezone.utc).isoformat(),'control_sha256':digest,
            'scope':'Original diagnostic triplets; NO QOTSA lyrics and NO catalogue findings.',
            'criterion':'cos(anchor, preserving) > cos(anchor, changing); ties are not successes.',
            'interpretation':'Preference diagnostic on constructed cases, not general accuracy or proof of narrative comprehension.',
            'results':results,'budget':api.summary()}
    api.dump(HERE/'control-results.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='results'},indent=2))
    print(json.dumps([{k:v for k,v in r.items() if k!='rows'} for r in results],indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='store_true')
    parser.add_argument('--credentials-env',type=Path)
    args=parser.parse_args();main(args.run,args.credentials_env)

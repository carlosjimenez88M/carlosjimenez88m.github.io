"""Second exploratory pass: bind the reading to a specified pair of returns.

The first extension permitted models to choose different returns. This corrects
that task ambiguity after inspection, preserves v1, and is not a held-out test.
"""
import argparse
import concurrent.futures
import hashlib
import json
import numpy as np
from langgraph.graph import StateGraph, START, END
import extension as e
import api

SYSTEM=e.SYSTEM+'''
Additional binding contract: the question names an EARLIER_TARGET and RETURN_TARGET. Evaluate those exact two passages, never substitute another occurrence. Earlier.support_ids must include EARLIER_TARGET and return.support_ids must include RETURN_TARGET when they are exposed. The voice field compares the roles speaking those two TARGET passages, not every voice in the song. If either target is absent, relation MUST be insufficient, voice unclear; mark the absent target reading missing and do not cite absent IDs. Other passages may contextualize the target pair but cannot replace it. A passage containing several voices may require voice=unclear. A promise of permanence is a claim, not evidence of a later accomplished event.'''

def freeze():
    d={'date_local':'2026-10-16','status':'exploratory_revision_after_v1','change':'bind task to earlier and returning source addresses',
       'system':SYSTEM,'policies':list(e.POLICIES),'max_output_tokens':1000,
       'cases_sha256':hashlib.sha256((e.HERE/'extension-cases.json').read_bytes()).hexdigest(),
       'models':{p:api.MODELS[p] for p in ('openai','anthropic')},'prompt_uses_editorial_readings':False,
       'retriever_uses_target_ids':False,'repetitions_per_cell':1}
    dest=e.OUT/'extension-v2-lock.json'
    if dest.exists() and e.read(dest)!=d:raise RuntimeError('v2 frozen design mismatch')
    e.save('extension-v2-lock.json',d)

def make_graph():
    def retrieve(s):
        rank=np.argsort(-np.asarray(s['scores']),kind='stable')[:2].tolist()
        return {'selected':rank,'trace':[{'node':'retrieve_dense_candidates','ids':[s['docs'][i]['block_id'] for i in rank]}]}
    def select(s):
        docs=s['docs'];c=s['case'];selected=s['selected'];policy=s['policy']
        if policy=='endpoints':selected=[i for i,d in enumerate(docs) if d['block_id'] in {c['first'],c['return']}]
        if policy=='ordered_song':selected=list(range(len(docs)))
        selected=sorted(selected,key=lambda i:docs[i]['block_position'])
        return {'selected':selected,'trace':s['trace']+[{'node':'apply_evidence_policy','policy':policy,'ids':[docs[i]['block_id'] for i in selected]}]}
    def bind(s):
        return {'trace':s['trace']+[{'node':'bind_targets','earlier':s['case']['first'],'return':s['case']['return']}]}
    def interpret(s):
        c=s['case'];docs=s['docs'];selected=s['selected'];provider=s['provider'];policy=s['policy']
        prompt=e.query(c)+'\nEARLIER_TARGET: '+c['first']+'\nRETURN_TARGET: '+c['return']
        prompt+='\nEvidence in song presentation order:\n'+'\n\n'.join(docs[i]['block_id']+'\n'+docs[i]['text'] for i in selected)
        rr=api.call(provider,SYSTEM,prompt,1000,'return_extension_v2:'+c['case_id']+':'+policy)
        return {'result':rr,'trace':s['trace']+[{'node':'interpret','provider':provider}]}
    def check(s):
        docs=s['docs'];c=s['case'];selected=s['selected'];exposed=[docs[i]['block_id'] for i in selected]
        rr=s['result']
        rr=dict(rr);rr['parsed'],omitted=e.public_paraphrases(rr.get('parsed'),[docs[i] for i in selected])
        v=e.validation(rr.get('parsed'),exposed,[docs[i] for i in selected]);p=rr.get('parsed') or {}
        coverage=sum(x in exposed for x in [c['first'],c['return']])/2
        binding_errors=[]
        if coverage<1 and p.get('relation')!='insufficient':binding_errors.append('answers_without_both_targets')
        if coverage==1:
            if c['first'] not in p.get('earlier',{}).get('support_ids',[]):binding_errors.append('earlier_target_not_cited')
            if c['return'] not in p.get('return',{}).get('support_ids',[]):binding_errors.append('return_target_not_cited')
        rr.update(target_binding_valid=not binding_errors,target_binding_errors=binding_errors,publication_redacted_fields=omitted)
        return {'result':rr,'validation':v,'trace':s['trace']+[{'node':'check_schema_and_addresses',**v,'target_binding_valid':not binding_errors}]}
    g=StateGraph(e.State)
    steps=[('retrieve_dense_candidates',retrieve),('apply_evidence_policy',select),('bind_targets',bind),('interpret',interpret),('check_schema_and_addresses',check)]
    for name,fn in steps:g.add_node(name,fn)
    g.add_edge(START,steps[0][0])
    for (left,_),(right,_) in zip(steps,steps[1:]):g.add_edge(left,right)
    g.add_edge(steps[-1][0],END)
    return g.compile()

def run():
    freeze();bb=e.blocks();cc=e.cases();qv=np.load(api.PRIVATE/'extension-query-vectors.npy')
    mat=np.load(api.PRIVATE/'small.npz')['vectors'].astype(np.float64);graph=make_graph()
    def worker(job):
        ci,policy,provider=job;c=cc[ci];docs=[d for d in bb if d['song_id']==c['song_id']]
        scores=np.einsum('ij,j->i',mat[[d['unique_index'] for d in docs]],qv[ci]).tolist()
        s=graph.invoke({'case':c,'docs':docs,'scores':scores,'policy':policy,'provider':provider})
        selected=s['selected'];exposed=[docs[i]['block_id'] for i in selected]
        coverage=sum(x in exposed for x in [c['first'],c['return']])/2
        return {'case_id':c['case_id'],'song_id':c['song_id'],'policy':policy,**s['result'],'validation':s['validation'],
                'exposure_ids':exposed,'endpoint_coverage':coverage,
                'editorial_bridge_coverage':sum(x in exposed for x in c['editorial_bridge_ids'])/len(c['editorial_bridge_ids']),
                'exposure_utf8_bytes':sum(len(docs[i]['text'].encode()) for i in selected),
                'trace':s['trace']}
    rows=[];jobs=[(i,p,provider) for i in range(len(cc)) for p in e.POLICIES for provider in ('openai','anthropic')]
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        fs={pool.submit(worker,j):j for j in jobs}
        for f in concurrent.futures.as_completed(fs):
            j=fs[f]
            try:rows.append(f.result())
            except Exception as exc:rows.append({'case_id':cc[j[0]]['case_id'],'policy':j[1],'provider':j[2],'error_type':type(exc).__name__,'validation':{'valid':False,'errors':['request_failed']}})
            e.save('extension-v2-readings.json',sorted(rows,key=lambda x:(x['case_id'],x['policy'],x['provider'])))
            if len(rows)%8==0:print(json.dumps({'v2_completed':len(rows),'planned':48,'ledger':api.summary()}),flush=True)
    print(json.dumps({'cells':len(rows),'valid':sum(x['validation']['valid'] for x in rows),'ledger':api.summary()}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['freeze','run']);a=p.parse_args();{'freeze':freeze,'run':run}[a.stage]()

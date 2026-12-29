"""Actual LangGraph matched evidence experiment on six fixed audit questions.

Every response has private receipts. Public output contains paraphrases, source
addresses and actual traces. Opaque prompt IDs withhold numeric source order.
"""
from pathlib import Path
from typing import TypedDict
from concurrent.futures import ThreadPoolExecutor,as_completed
from collections import Counter
import argparse,hashlib,json,math,random,re
import numpy as np
from langgraph.graph import StateGraph,START,END
from catalogue_api import configure,embed,normalize,HERE,PRIVATE,ROOT

RESULTS=HERE/'results'
POLICIES=['bm25','dense_small','dense_large','hybrid_rrf','ordered_all','shuffled_same','ordered_with_context']


class State(TypedDict,total=False):
    task:dict
    policy:str
    provider:str
    evidence:list
    exposure_ids:list
    prompt:str
    parsed:dict
    trace:list
    response:dict
    diagnostics:dict


def terms(s):return re.findall(r'[a-z]+',s.lower())


def bm25_scores(texts,query):
    tokenized=[terms(t) for t in texts];n=len(texts);avg=sum(map(len,tokenized))/max(n,1)
    dfs=Counter(t for ts in tokenized for t in set(ts));out=[]
    for ts in tokenized:
        counts=Counter(ts);score=0.
        for t in terms(query):
            freq=counts[t];idf=math.log(1+(n-dfs[t]+.5)/(dfs[t]+.5))
            score+=idf*freq*2.5/(freq+1.5*(.25+.75*len(ts)/max(avg,1)))
        out.append(score)
    return np.array(out)


def main(override_path):
    api=configure(override_path)
    cases=json.loads((RESULTS/'verified-case-notes.json').read_text())
    tasks=cases['retrieval_tasks']
    blocks=json.loads((PRIVATE/'segments.json').read_text())
    songs=json.loads((PRIVATE/'prepared-songs.json').read_text())
    songmap={s['song_id']:s for s in songs}
    contexts=json.loads((RESULTS/'external-context.json').read_text())['contexts']
    contextmap={c['album_id']:c for c in contexts if c.get('album_id')}
    query_spec=json.loads((HERE/'retrieval-queries.json').read_text())
    queries=[query_spec['queries'][t['task_id']] for t in tasks]
    stores={};query_vectors={}
    for short,model in [('small','text-embedding-3-small'),('large','text-embedding-3-large')]:
        f=np.load(PRIVATE/'analysis'/f'{short}-blocks-1024.npz')
        stores[short]={sid:vec for sid,vec in zip(f['ids'].tolist(),f['vectors'])}
        query_vectors[short]=normalize(embed(queries,model,1024)['vectors'])
    lock={'cases_sha256':hashlib.sha256((RESULTS/'verified-case-notes.json').read_bytes()).hexdigest(),
          'tasks':tasks,'policies':POLICIES,'retrieval_query_language':'en','answer_question_language':'es',
          'retrieval_query_sha256':hashlib.sha256((HERE/'retrieval-queries.json').read_bytes()).hexdigest(),
          'retrieval_scope':'Only songs in each fixed question, not an unrestricted catalogue search.',
          'retrieved_blocks':4,'pair_diversification':'At least one block per song before filling remaining slots.',
          'ordered_arms':'All blocks; actual context length recorded, not matched to four-block arms.',
          'shuffle':'Same complete blocks shuffled within song with seed42; opaque line IDs prevent numeric order leakage.',
          'maximum_lyric_context_characters':16000,'output_cap':900,
          'required_evidence_status':'Reviewer-selected exposure anchors, not exhaustive relevance or human gold.',
          'source_context_separate':True}
    api.dump(RESULTS/'rag-lock.json',lock)
    def retrieve(state):
        task=state['task'];policy=state['policy'];ti=next(i for i,t in enumerate(tasks) if t['task_id']==task['task_id'])
        candidates=[b for b in blocks if b['song_id'] in task['song_ids']]
        lexical=bm25_scores([b['text'] for b in candidates],queries[ti])
        dense={short:np.array([float(np.sum(stores[short][b['block_id']]*query_vectors[short][ti])) for b in candidates]) for short in stores}
        if policy.startswith('ordered') or policy=='shuffled_same':selected=candidates[:]
        else:
            scores=lexical if policy=='bm25' else dense['small'] if policy=='dense_small' else dense['large']
            if policy=='hybrid_rrf':
                scores=np.zeros(len(candidates))
                for raw in (lexical,dense['large']):
                    order=np.argsort(-raw,kind='stable')
                    for rank,index in enumerate(order):scores[index]+=1/(60+rank+1)
            ordered=np.argsort(-scores,kind='stable').tolist();chosen=[]
            for sid in task['song_ids']:
                ix=next(i for i in ordered if candidates[i]['song_id']==sid);chosen.append(ix)
            for i in ordered:
                if len(chosen)>=min(4,len(candidates)):break
                if i not in chosen:chosen.append(i)
            selected=[candidates[i] for i in chosen]
        # Order selected passages by source in all retrieval arms. Shuffle changes
        # presentation order only; retrieval set is identical to ordered_all.
        rank={sid:i for i,sid in enumerate(task['song_ids'])}
        selected=sorted(selected,key=lambda b:(rank[b['song_id']],b['index']))
        if policy=='shuffled_same':
            rng=random.Random(42);shuffled=[]
            for sid in task['song_ids']:
                local=[b for b in selected if b['song_id']==sid];rng.shuffle(local);shuffled.extend(local)
            selected=shuffled
        lines={l['line_id']:l['text'] for sid in task['song_ids'] for l in songmap[sid]['lines']}
        sourceids=[lid for b in selected for lid in b['line_ids']]
        opaque={lid:'E'+hashlib.sha256((task['task_id']+lid).encode()).hexdigest()[:10] for lid in sourceids}
        labels={sid:f'Text {chr(65+i)}' for i,sid in enumerate(task['song_ids'])}
        prompt='Question: '+task['question_es']+'\nEvidence excerpts (IDs do not encode source position):\n'
        for b in selected:
            prompt+='\n'+labels[b['song_id']]+'\n'+'\n'.join(opaque[lid]+' '+lines[lid] for lid in b['line_ids'])+'\n'
        if policy=='ordered_with_context':
            prompt+='\nSEPARATE EXTERNAL OFFICIAL CONTEXT; not lyric evidence:\n'
            for sid in task['song_ids']:
                s=songmap[sid];c=contextmap.get(s['album_id'])
                if c:prompt+=labels[sid]+': '+c['paraphrase_es']+' Source '+c['id']+' '+c['url']+'\n'
        assert len(prompt)<=16000,'Preserve all text or explicitly revise the context budget'
        prompt+='\nReturn {"relation":"shared_topic|different_valuation|maintained_stance|changed_discourse_position|different_event_status|insufficient", "claim_es":"at most 45 Spanish words", "support_ids":["E..."], "counterreading_es":"at most 30 words", "event_status_es":"distinguish reported, desired, conditional and speech act", "unsupported_inference_es":"at most 20 words", "recognition":"recognized|not_recognized|uncertain"}. No quotations.'
        return {'evidence':selected,'exposure_ids':sourceids,'prompt':prompt,
                'diagnostics':{'opaque_to_source':{v:k for k,v in opaque.items()},'lyric_context_chars':sum(len(lines[l]) for l in sourceids),
                               'prompt_chars':len(prompt),'blocks':len(selected),'lines':len(sourceids)},
                'trace':[{'node':'retrieve','policy':policy,'blocks':len(selected),'lines':len(sourceids)}]}
    def read(state):
        provider=state['provider']
        result=api.call(provider,'Analyze only supplied evidence. Do not use remembered lyrics or biography. A common topic does not prove agreement. Do not turn wishes, conditionals or metaphors into completed external outcomes. Distinguish an actual speech act from its projected fulfillment. Preserve a counterreading; abstain when evidence is missing. Return JSON and Spanish paraphrases only.',state['prompt'],900,'qotsa-fixed-rag-v1')
        return {'response':result,'parsed':result['parsed'], 'trace':state['trace']+[{'node':'read','provider':provider,'model':result['model']}]}
    def validate(state):
        p=state['parsed'] or {};mapping=state['diagnostics']['opaque_to_source'];cites=p.get('support_ids',[])
        sourcecites=[mapping[c] for c in cites if c in mapping]
        required=set(state['task']['required_evidence_ids']);exposed=set(state['exposure_ids'])
        valid=bool(cites) and all(c in mapping for c in cites)
        return {'diagnostics':{**state['diagnostics'],'source_citation_ids':sourcecites,'citation_addresses_valid':valid,
                               'anchor_exposure_count':len(required&exposed),'anchor_total':len(required),'anchor_exposure_fraction':len(required&exposed)/len(required),
                               'complete_anchor_exposure':required.issubset(exposed)},
                'trace':state['trace']+[{'node':'validate','address_valid':valid,'exposed_anchors':len(required&exposed),'total_anchors':len(required)}]}
    g=StateGraph(State);g.add_node('retrieve',retrieve);g.add_node('read',read);g.add_node('validate',validate)
    g.add_edge(START,'retrieve');g.add_edge('retrieve','read');g.add_edge('read','validate');g.add_edge('validate',END);graph=g.compile()
    rows=[];errors=[]
    dest=RESULTS/'rag.json'
    def run(job):
        task,policy,provider=job
        state=graph.invoke({'task':task,'policy':policy,'provider':provider})
        return {'task_id':task['task_id'],'song_ids':task['song_ids'],'policy':policy,'provider':provider,
                'model':state['response']['model'],'parsed':state['parsed'],'diagnostics':{k:v for k,v in state['diagnostics'].items() if k!='opaque_to_source'},
                'exposure_ids':state['exposure_ids'],'trace':state['trace'],'estimated_usd':state['response']['cost']}
    jobs=[(task,policy,provider) for task in tasks for policy in POLICIES for provider in ('openai','anthropic')]
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures={pool.submit(run,j):(j[0]['task_id'],j[1],j[2]) for j in jobs}
        for f in as_completed(futures):
            key=futures[f]
            try:rows.append(f.result())
            except Exception as exc:errors.append({'task_id':key[0],'policy':key[1],'provider':key[2],'error_type':type(exc).__name__})
            api.dump(dest,{'rows':rows,'errors':errors,'budget':api.summary(),'scope':lock})
    summary=[]
    for policy in POLICIES:
        rr=[r for r in rows if r['policy']==policy]
        unique={r['task_id']:r for r in rr}
        summary.append({'policy':policy,'answers':len(rr),'tasks':len(unique),
                        'mean_anchor_exposure':float(np.mean([r['diagnostics']['anchor_exposure_fraction'] for r in unique.values()])),
                        'complete_anchor_tasks':sum(r['diagnostics']['complete_anchor_exposure'] for r in unique.values()),
                        'valid_address_answers':sum(r['diagnostics']['citation_addresses_valid'] for r in rr),
                        'mean_lyric_chars':float(np.mean([r['diagnostics']['lyric_context_chars'] for r in unique.values()]))})
    api.dump(RESULTS/'rag-summary.json',{'policies':summary,'answers':len(rows),'errors':errors,'budget':api.summary(),
                'warning':'Exposure is not entailment; all-text arms have more text, shuffle keeps the same complete evidence set and opaque IDs.'})
    print(json.dumps({'answers':len(rows),'errors':len(errors),'summary':summary,'budget':api.summary()},indent=2))
    if errors:raise SystemExit(2)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',action='store_true');p.add_argument('--credentials-env',type=Path);a=p.parse_args()
    if a.run:main(a.credentials_env)
    else:print('No API calls. Add --run for the six fixed LangGraph retrieval tasks.')

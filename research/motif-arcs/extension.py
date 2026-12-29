"""Exploratory motif-return readings; preserve the original pilot unchanged.

prepare: freeze cases/prompt and embed public queries; run: 48 bounded API cells;
analyze: local metrics only. Full lyric payloads remain in the private cache.
"""
from __future__ import annotations
import argparse
import concurrent.futures
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import TypedDict
import numpy as np
from langgraph.graph import StateGraph, START, END
import api
from study import noquote

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results'
SYSTEM = '''Read only the supplied lyric passages. Song names, artists, and expected readings are withheld. Never identify them or use remembered context. Return one compact JSON object, with short original English paraphrases and NO lyric quotations.
Question: when the specified motif returns, does its use remain stable, become recontextualized by another passage, contrast across distinct voices, or lack enough evidence? Recontextualization can be qualification or new knowledge without a reversal of belief. Similar words alone do not prove either sameness or change. Different voices disagreeing are not one narrator changing their mind. A wish, dream, recalled event, boast, or promise is not automatically an accomplished event. Reading order is not necessarily story chronology.
Return these keys:
{"relation":"stable|recontextualized|voice_contrast|insufficient","voice":"same|distinct|unclear","event":"actual|recalled|hypothetical|quoted|none|unclear","earlier":{"reading":"up to 24 words","support_ids":["exposed IDs"]},"between":{"reading":"up to 30 words, or missing","support_ids":[]},"return":{"reading":"up to 24 words","support_ids":["exposed IDs"]},"counterreading":"up to 28 words"}.
Choose one enum value per field. Cite only exposed IDs. The between field names evidence explaining a changed or unchanged use; it may be in an endpoint block. Use empty IDs when unavailable. Do not force a turn or fabricate intermediate action. Keep the response within 650 tokens.'''
POLICIES = ('dense_top2', 'endpoints', 'ordered_song')

def read(path): return json.loads(path.read_text())
def save(name, obj): api.dump(OUT / name, obj)
def cases(): return read(HERE / 'extension-cases.json')
def blocks(): return read(api.PRIVATE / 'blocks.json')
def query(case):
    return 'Motif: ' + case['motif'] + '. Does its returning use stay stable, gain another meaning, or belong to a different voice? Identify the textual reason and any ambiguity.'

def freeze():
    design = {'date_local':'2026-10-16','status':'exploratory_after_pilot','system':SYSTEM,
              'policies':list(POLICIES),'max_output_tokens':1000,'models':{p:api.MODELS[p] for p in ('openai','anthropic')},
              'cases_sha256':hashlib.sha256((HERE/'extension-cases.json').read_bytes()).hexdigest(),
              'queries':[query(c) for c in cases()], 'dense_index':'original lyric block vectors only; small; no annotation cards',
              'repetitions_per_cell':1,'context_budgets':'2 dense blocks / 2 selected endpoint blocks / all song blocks; unequal'}
    dest=OUT/'extension-lock.json'
    if dest.exists() and read(dest)!=design: raise RuntimeError('Extension frozen design mismatch')
    save('extension-lock.json',design)

def prepare():
    freeze()
    rr=api.embed([query(c) for c in cases()],'text-embedding-3-small','return_extension:public_queries')
    arr=np.asarray(rr['vectors'],dtype=np.float64)
    arr/=np.linalg.norm(arr,axis=1,keepdims=True)
    np.save(api.PRIVATE/'extension-query-vectors.npy',arr)
    print(json.dumps({'prepared':len(arr),'ledger':api.summary()}),flush=True)

def validation(parsed, exposed, docs):
    errors=[]
    if not isinstance(parsed,dict): return {'valid':False,'errors':['unparseable']}
    for k, allowed in {'relation':{'stable','recontextualized','voice_contrast','insufficient'},
                       'voice':{'same','distinct','unclear'},
                       'event':{'actual','recalled','hypothetical','quoted','none','unclear'}}.items():
        if parsed.get(k) not in allowed: errors.append('invalid_'+k)
    allids=[]
    for field in ('earlier','between','return'):
        x=parsed.get(field)
        if not isinstance(x,dict) or not isinstance(x.get('reading'),str) or not isinstance(x.get('support_ids'),list):
            errors.append('invalid_'+field);continue
        ids=x['support_ids'];allids.extend(ids)
        if any(not isinstance(i,str) or i not in exposed for i in ids): errors.append('unexposed_citation')
    if not allids and parsed.get('relation')!='insufficient':errors.append('no_citations')
    if not isinstance(parsed.get('counterreading'),str):errors.append('invalid_counterreading')
    if noquote(parsed,docs):errors.append('lyric_phrase_withheld')
    return {'valid':not errors,'errors':sorted(set(errors))}

def public_paraphrases(parsed, docs):
    """Retain categorical observations; redact only strings echoing source phrases."""
    omitted=[]
    def visit(x,path=''):
        if isinstance(x,dict):return {k:visit(v,path+'.'+k) for k,v in x.items()}
        if isinstance(x,list):return [visit(v,path+f'[{i}]') for i,v in enumerate(x)]
        if isinstance(x,str) and len(x.split())>=6 and noquote({'text':x},docs):
            omitted.append(path);return '[Paraphrase omitted because it echoes source wording.]'
        return x
    return visit(parsed),omitted

class State(TypedDict,total=False):
    docs:list; case:dict; scores:list; policy:str; provider:str; selected:list; trace:list
    result:dict; validation:dict

def make_graph():
    def retrieve(s):
        rank=np.argsort(-np.asarray(s['scores']),kind='stable')[:2].tolist()
        return {'selected':rank,'trace':[{'node':'retrieve_dense_candidates','ids':[s['docs'][i]['block_id'] for i in rank]}]}
    def preserve(s):
        docs=s['docs'];c=s['case']; selected=s['selected']
        if s['policy']=='endpoints': selected=[i for i,d in enumerate(docs) if d['block_id'] in {c['first'],c['return']}]
        if s['policy']=='ordered_song': selected=list(range(len(docs)))
        selected=sorted(selected,key=lambda i:docs[i]['block_position'])
        return {'selected':selected,'trace':s['trace']+[{'node':'apply_evidence_policy','policy':s['policy'],
                                                       'ids':[docs[i]['block_id'] for i in selected]}]}
    def interpret(s):
        docs=[s['docs'][i] for i in s['selected']]
        prompt=query(s['case'])+'\nEvidence in song presentation order:\n'+'\n\n'.join(d['block_id']+'\n'+d['text'] for d in docs)
        result=api.call(s['provider'],SYSTEM,prompt,1000,'return_extension:'+s['case']['case_id']+':'+s['policy'])
        return {'result':result,'trace':s['trace']+[{'node':'interpret','provider':s['provider']}]}
    def check(s):
        docs=[s['docs'][i] for i in s['selected']]
        v=validation(s['result'].get('parsed'),[d['block_id'] for d in docs],docs)
        return {'validation':v,'trace':s['trace']+[{'node':'check_schema_and_addresses',**v}]}
    g=StateGraph(State)
    for name,fn in [('retrieve_dense_candidates',retrieve),('apply_evidence_policy',preserve),('interpret',interpret),('check_schema_and_addresses',check)]:g.add_node(name,fn)
    g.add_edge(START,'retrieve_dense_candidates');g.add_edge('retrieve_dense_candidates','apply_evidence_policy')
    g.add_edge('apply_evidence_policy','interpret');g.add_edge('interpret','check_schema_and_addresses');g.add_edge('check_schema_and_addresses',END)
    return g.compile()

def run():
    freeze();cc=cases();bb=blocks();qv=np.load(api.PRIVATE/'extension-query-vectors.npy')
    mat=np.load(api.PRIVATE/'small.npz')['vectors'].astype(np.float64)
    graph=make_graph();jobs=[(ci,p,provider) for ci in range(len(cc)) for p in POLICIES for provider in ('openai','anthropic')]
    def worker(job):
        ci,policy,provider=job;c=cc[ci];docs=[d for d in bb if d['song_id']==c['song_id']]
        scores=np.einsum('ij,j->i',mat[[d['unique_index'] for d in docs]],qv[ci]).tolist()
        s=graph.invoke({'case':c,'docs':docs,'scores':scores,'policy':policy,'provider':provider})
        rr=dict(s['result'])
        rr['parsed'],omitted=public_paraphrases(rr.get('parsed'),[docs[i] for i in s['selected']])
        checked=validation(rr.get('parsed'),[docs[i]['block_id'] for i in s['selected']],[docs[i] for i in s['selected']])
        exposed=[docs[i]['block_id'] for i in s['selected']]
        return {'case_id':c['case_id'],'song_id':c['song_id'],'policy':policy,**rr,'validation':checked,'publication_redacted_fields':omitted,
                'exposure_ids':exposed,'endpoint_coverage':sum(x in exposed for x in [c['first'],c['return']])/2,
                'editorial_bridge_coverage':sum(x in exposed for x in c['editorial_bridge_ids'])/len(c['editorial_bridge_ids']),
                'exposure_utf8_bytes':sum(len(docs[i]['text'].encode()) for i in s['selected']),
                'trace':s['trace']}
    rr=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        futures={pool.submit(worker,j):j for j in jobs}
        for f in concurrent.futures.as_completed(futures):
            job=futures[f]
            try:rr.append(f.result())
            except Exception as exc:
                rr.append({'case_id':cc[job[0]]['case_id'],'song_id':cc[job[0]]['song_id'],'policy':job[1],
                           'provider':job[2],'error_type':type(exc).__name__,'validation':{'valid':False,'errors':['request_failed']}})
            save('extension-readings.json',sorted(rr,key=lambda x:(x['case_id'],x['policy'],x['provider'])))
            if len(rr)%8==0:print(json.dumps({'completed':len(rr),'planned':len(jobs),'ledger':api.summary()}),flush=True)
    print(json.dumps({'completed':len(rr),'valid':sum(x['validation']['valid'] for x in rr),'ledger':api.summary()}),flush=True)

def normalize(line):
    line=re.sub(r'\([^)]*\)','',line).casefold()
    return ' '.join(re.findall(r'[^\W_]+',line,flags=re.UNICODE))

def analyze(readings_name='extension-readings.json', output_name='extension-analysis.json'):
    cc=cases();bb=blocks();ss=read(OUT/'songs.json');albums=read(HERE/'albums.json')
    rr=read(OUT/readings_name);votes=read(OUT/'votes.json')
    songmap={s['song_id']:s for s in ss};bmap={b['block_id']:b for b in bb}
    profile=[]
    allowed={'bond','autonomy','control','shelter','departure','memory','status','mortality'}
    for a in albums:
        ids={s['song_id'] for s in ss if s['album_id']==a['id'] and not s['is_instrumental']}
        for provider in ('openai','anthropic'):
            rows=[v for v in votes if v['provider']==provider and v['song_id'] in ids]
            motif_support=defaultdict(set); roles=defaultdict(set); arc=Counter();voice=Counter()
            for v in rows:
                p=v.get('parsed') or {}; sid=v['song_id']
                arc[p.get('arc','unparsed')]+=1;voice[p.get('voice','unparsed')]+=1
                for m in p.get('motifs',[]):
                    mids=m.get('support_ids',[])
                    if m.get('label') in allowed and mids and all(i in bmap and bmap[i]['song_id']==sid for i in mids):
                        motif_support[m['label']].add(sid);roles[(m['label'],m.get('role','unknown'))].add(sid)
            profile.append({'album_id':a['id'],'provider':provider,'lyrical_tracks':len(ids),
                'motifs':{m:{'n':len(motif_support[m]),'rate':len(motif_support[m])/len(ids),'song_ids':sorted(motif_support[m])} for m in sorted(allowed)},
                'roles':[{'motif':k[0],'role':k[1],'n':len(v),'song_ids':sorted(v)} for k,v in sorted(roles.items())],
                'arc':dict(arc),'voice':dict(voice)})
    # Normalized line recurrence: text measure, no semantic interpretation implied.
    recurrence=[]
    for s in ss:
        lines=[normalize(line) for b in bb if b['song_id']==s['song_id'] for line in b['text'].splitlines()]
        lines=[x for x in lines if len(x.split())>=3];counts=Counter(lines)
        repeat=sum(n for n in counts.values() if n>=2)
        recurrence.append({'song_id':s['song_id'],'album_id':s['album_id'],'n_lines':len(lines),
                           'repeated_line_occurrences':repeat,'repeat_share':repeat/len(lines) if lines else None})
    summary=[]
    for policy in POLICIES:
        rows=[r for r in rr if r['policy']==policy]
        val=[r for r in rows if r.get('validation',{}).get('valid')]
        agreement=[];voice_agreement=[];event_agreement=[];raw_agreement=[]
        for c in cc:
            rawpair=[r for r in rows if r['case_id']==c['case_id'] and isinstance(r.get('parsed'),dict)]
            if len(rawpair)==2:raw_agreement.append(rawpair[0]['parsed']['relation']==rawpair[1]['parsed']['relation'])
            pair=[r for r in val if r['case_id']==c['case_id']]
            if len(pair)==2:
                agreement.append(pair[0]['parsed']['relation']==pair[1]['parsed']['relation'])
                voice_agreement.append(pair[0]['parsed']['voice']==pair[1]['parsed']['voice'])
                event_agreement.append(pair[0]['parsed']['event']==pair[1]['parsed']['event'])
        summary.append({'policy':policy,'n':len(rows),'valid':len(val),'agreement_n':sum(agreement),'agreement_denominator':len(agreement),
                        'endpoint_complete_cells':sum(r.get('endpoint_coverage')==1 for r in rows),
                        'editorial_bridge_complete_cells':sum(r.get('editorial_bridge_coverage')==1 for r in rows),
                        'median_input_tokens':float(np.median([r.get('usage',{}).get('input_tokens',0) for r in rows])),
                        'voice_agreement_n':sum(voice_agreement),'voice_agreement_denominator':len(voice_agreement),
                        'event_agreement_n':sum(event_agreement),'event_agreement_denominator':len(event_agreement),
                        'target_binding_valid_cells':sum(r.get('target_binding_valid',False) for r in rows),
                        'complete_address_and_binding_contract':sum(r.get('validation',{}).get('valid',False) and r.get('target_binding_valid',False) for r in rows),
                        'unexposed_citation_cells':sum('unexposed_citation' in r.get('validation',{}).get('errors',[]) for r in rows),
                        'missing_target_cells':sum(r.get('endpoint_coverage',1)<1 for r in rows),
                        'substantive_answer_with_missing_target':sum(r.get('endpoint_coverage',1)<1 and (r.get('parsed') or {}).get('relation')!='insufficient' for r in rows),
                        'raw_relation_agreement_n':sum(raw_agreement),'raw_relation_agreement_denominator':len(raw_agreement),
                        'relations':{p:dict(Counter(r['parsed']['relation'] for r in val if r['provider']==p)) for p in ('openai','anthropic')}})
    geometries=[]
    for model in ('small','large'):
        mat=np.load(api.PRIVATE/(model+'.npz'))['vectors'].astype(np.float64)
        for c in cc:
            docs=[b for b in bb if b['song_id']==c['song_id']]
            mat_song=mat[[b['unique_index'] for b in docs]]
            before=mat[bmap[c['first']]['unique_index']];after=mat[bmap[c['return']]['unique_index']]
            first=next(i for i,d in enumerate(docs) if d['block_id']==c['first'])
            last=next(i for i,d in enumerate(docs) if d['block_id']==c['return'])
            segment=mat_song[first:last+1]
            dist=np.sqrt(np.maximum(0,2-2*np.einsum('ij,ij->i',segment[:-1],segment[1:])))
            end=np.linalg.norm(before-after);path=dist.sum()
            mean_delta=np.max(np.abs(mat_song.mean(axis=0)-mat_song[::-1].mean(axis=0)))
            sims=np.einsum('ij,kj->ik',mat_song,mat_song)
            geometries.append({'case_id':c['case_id'],'model':model,'song_id':c['song_id'],'endpoint_cosine':float(np.dot(before,after)),
                               'chord_distance':float(end),'path_distance':float(path),'path_to_chord':float(path/end) if end>1e-12 else None,
                               'order_reverse_mean_max_abs_delta':float(mean_delta),
                               'block_ids':[b['block_id'] for b in docs],'self_similarity':sims.tolist()})
    sensitivity=[]
    for c in cc:
        for p in ('openai','anthropic'):
            cells={r['policy']:r for r in rr if r['case_id']==c['case_id'] and r['provider']==p and r.get('validation',{}).get('valid')}
            sensitivity.append({'case_id':c['case_id'],'provider':p,'relations':{k:v['parsed']['relation'] for k,v in cells.items()},
                                'dense_vs_ordered_changed':cells.get('dense_top2',{}).get('parsed',{}).get('relation')!=cells.get('ordered_song',{}).get('parsed',{}).get('relation') if 'dense_top2' in cells and 'ordered_song' in cells else None,
                                'endpoints_vs_ordered_changed':cells.get('endpoints',{}).get('parsed',{}).get('relation')!=cells.get('ordered_song',{}).get('parsed',{}).get('relation') if 'endpoints' in cells and 'ordered_song' in cells else None})
    out={'status':'exploratory','cases':cc,'profiles':profile,'recurrence':recurrence,'retrieval_summary':summary,
         'n_cells':len(rr),'n_unique_provider_receipts':len({r.get('request_id') for r in rr if r.get('request_id')}),
         'n_unique_input_conditions':len({(r['case_id'],r['provider'],tuple(r.get('exposure_ids',[]))) for r in rr}),
         'geometry':geometries,'policy_sensitivity':sensitivity,'ledger_estimate':api.summary(),
         'citation_check_scope':'schema and address exposure only; no independent entailment adjudication',
         'all_valid':all(r.get('validation',{}).get('valid') for r in rr)}
    save(output_name,out)
    print(json.dumps({'cells':len(rr),'all_valid':out['all_valid'],'retrieval_summary':summary,'ledger':api.summary()},ensure_ascii=False),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','run','analyze']);args=p.parse_args()
    {'prepare':prepare,'run':run,'analyze':analyze}[args.stage]()

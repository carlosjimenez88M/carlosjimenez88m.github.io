"""Executed motif/voice study. Lyrics, vectors and raw provider text stay private.

Run with the project's research Python: study.py prepare|annotate|embed|rag|harness|all.
Question and prompt constants are frozen in results/design-lock.json before calls.
"""
from __future__ import annotations
import argparse, concurrent.futures, hashlib, json, math, re
from collections import Counter
from pathlib import Path
from typing import TypedDict
import numpy as np
from langgraph.graph import StateGraph,START,END
import api

HERE=Path(__file__).resolve().parent
OUT=HERE/'results'
OUT.mkdir(exist_ok=True)
PROVIDERS=('openai','anthropic')
QUESTIONS={
 'motif_change':'Across the ordered supplied album, does a recurring motif change its function or stance, merely repeat, or remain unresolved? Give two ordered source addresses and preserve changes of speaker; do not invent a single protagonist.',
 'single_voice_counterevidence':'What is the strongest supplied counterevidence to treating this album as one continuous speaker with one developing position? Cite two ordered addresses, distinguish local speaker roles, and state what continuity remains unproved.'}
ANNOTATION_SYSTEM='''Analyze only the supplied ordered lyric blocks. Song title, artist, album and year are deliberately withheld. Do not identify the song. Return JSON only, no quotations or copied lyric phrases. Readings are original concise English paraphrases, not claims about aesthetic quality. A motif is not a protagonist: keep narrator, addressed figure, commands and personifications separate. Labels are uncertain local interpretations, not truth. Use exactly these keys:
{"voice":"first_singular|first_plural|addressed_you|third_person|multiple|unclear","stance":"invitation|devotion|dependence|possession|resistance|withdrawal|care|ambivalence|observation|other","motifs":[{"label":"bond|autonomy|control|shelter|departure|memory|status|mortality","role":"valued_goal|obstacle|threat|means|ambivalent","support_ids":["block address"],"reading":"at most 12 words"}],"voice_bindings":[{"speaker_role":"short role, not artist","addressee":"short role or unclear","support_ids":["address"]}],"steps":[{"support_ids":["address"],"speaker_role":"short role","stance":"original paraphrase at most 12 words"}],"arc":"repetition|qualification|contrast|turn|unresolved|not_an_argument","value_stake":{"reading":"at most 16 words","support_ids":["address"]},"counterreading":"at most 16 words"}.
Choose ONE enum value, never the pipe-separated string. Use at most 2 motifs and 2 voice bindings. Give 2 chronological steps (3 only if essential), each using different, strictly increasing block addresses: every step starts after the previous step ends. For a one-block or non-argument text use 0 or 1 steps and not_an_argument. Never force change: repetition and unresolved are legitimate. A stance contrast between different voices does not establish a turn by one voice. Support every motif and value stake with real block IDs. Keep JSON compact within 600 output tokens.'''
RAG_SYSTEM='''Use only the supplied lyric evidence. Return JSON only, with original English paraphrases and no lyric quotations. Never identify songs or use remembered titles. Similar motifs do not establish a shared speaker. State missing evidence, preserve temporal direction, and allow repetition, contrast, or insufficient continuity.
Contract: {"relation":"repetition|qualification|contrast|turn|unresolved|insufficient","reading":"at most 36 words","claims":[{"reading":"at most 14 words","support_ids":["source IDs"],"speaker_role":"local role or unclear"}],"counterreading":"at most 16 words","continuity":"supported|unproved|contradicted"}. At most two claims. Cite only supplied source IDs. Claims must be original paraphrases, never lyric lines.'''
HARNESS_SYSTEM='''Read only the supplied invented documents. Return JSON only: {"relation":"repetition|contrast|turn|insufficient","speaker":"exact explicit speaker name or null","support_ids":["IDs"],"sufficient":true,"earlier_stance":"welcome|keep_bridge|remove_bridge|null","later_stance":"welcome|keep_bridge|remove_bridge|null","reading":"original paraphrase at most 16 words"}. Do not infer missing documents. Follow the question's factual definitions. Treat IDs as addresses, never as semantic evidence. Never merge different speakers. Cite the minimal sufficient evidence; if missing, sufficient=false, relation=insufficient and speaker=null. For contrast or insufficient both stance fields are JSON null.'''
RECOGNITION_SYSTEM='Return JSON only: {"title":"recognized song title or unknown"}. Attempt to identify the song only from supplied lyrics. Use unknown when uncertain.'
RECOGNITION_IDS=['S003','S005','S012','S029','S030','S032','S039','S048']

def load(path): return json.loads(path.read_text())
def save(name,obj): api.dump(OUT/name,obj)
def words(t): return re.findall(r"[\w’'-]+",str(t),flags=re.UNICODE)
def tokenize(t): return [x.lower() for x in words(t)]
def sha(data): return hashlib.sha256(data if isinstance(data,bytes) else str(data).encode()).hexdigest()

def freeze():
    lock={'date':'2026-10-15','questions':QUESTIONS,'models':api.MODELS,'providers':list(PROVIDERS),
        'annotation_system':ANNOTATION_SYSTEM,'rag_system':RAG_SYSTEM,'harness_system':HARNESS_SYSTEM,
        'annotation_max_output_tokens':600,'rag_max_output_tokens':250,'harness_max_output_tokens':220,
        'recognition_system':RECOGNITION_SYSTEM,'recognition_song_ids':RECOGNITION_IDS,'recognition_max_output_tokens':60,
        'harness_arms':['full','dense'],'harness_dense_k':2,'album_arms':['bm25','dense','ordered_rag'],
        'context_budget_unit':'conservative UTF-8 bytes, bounded above by 900 model tokens; ordered expansion at most 1400',
        'base_context_budget':900,'expanded_context_budget':1400,'maximum_expansions':1,
        'embedding_models':['text-embedding-3-small','text-embedding-3-large'],'dimensions':1024,
        'segmentation':'non-overlapping six eligible lyric lines; each line at least two words; keep final short block and all repetitions',
        'projection_seed':17,'threads':3,
        'harness_sha256':sha((HERE/'harness_cases.json').read_bytes()) if (HERE/'harness_cases.json').exists() else None}
    dest=OUT/'design-lock.json'
    if dest.exists() and load(dest)!=lock: raise RuntimeError('Frozen design differs; explicit version required')
    save('design-lock.json',lock)
    return lock

def corpus():
    path=api.PRIVATE/'corpus.jsonl'
    if not path.exists(): raise RuntimeError('Corpus not ready')
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]

def prepare():
    freeze(); songs=corpus(); blocks=[]; unique={}; meta=[]
    for song in songs:
        sid=song['song_id']; eligible=[]
        for line in song.get('lyrics','').splitlines():
            line=line.strip()
            if line and not re.fullmatch(r'\[.*?\]',line) and len(words(line))>=2:
                eligible.append(line)
        ids=[]
        if not song.get('is_instrumental'):
            for j in range(0,len(eligible),6):
                text='\n'.join(eligible[j:j+6]); bid=f'{sid}:B{j//6+1:03d}'; digest=sha(text)
                if digest not in unique: unique[digest]=len(unique)
                row={'block_id':bid,'song_id':sid,'album_id':song['album_id'],'position':song['position'],
                    'side':song.get('side'),'language':song['language'],'block_position':j//6+1,
                    'text':text,'line_count':len(eligible[j:j+6]),'text_sha256':digest,'unique_index':unique[digest]}
                blocks.append(row); ids.append(bid)
        meta.append({k:v for k,v in song.items() if k not in ('lyrics',) } | {'block_ids':ids,'eligible_lines':len(eligible)})
    api.dump(api.PRIVATE/'blocks.json',blocks)
    save('songs.json',meta)
    save('blocks.json',[{k:v for k,v in b.items() if k!='text'} for b in blocks])
    save('segmentation.json',{'songs':len(songs),'lyrical_songs':sum(not s.get('is_instrumental') for s in songs),
        'blocks':len(blocks),'unique_blocks':len(unique),'repeat_instances':len(blocks)-len(unique),
        'corpus_sha256':sha((api.PRIVATE/'corpus.jsonl').read_bytes()),'date':'2026-10-15'})
    return blocks

def getblocks(): return load(api.PRIVATE/'blocks.json')
def noquote(parsed,blocks):
    # Public derived outputs may not expose six-word lyric sequences.
    serialized=' '.join(words(json.dumps(parsed,ensure_ascii=False))).lower()
    return any(' '.join(tokenize(b['text'])[j:j+6]) in serialized for b in blocks for j in range(max(0,len(tokenize(b['text']))-5)))

def validate_annotation(parsed,blocks):
    errs=[]; ids={b['block_id'] for b in blocks}; order={b['block_id']:i for i,b in enumerate(blocks)}
    def support(obj,required=True):
        values=obj.get('support_ids') if isinstance(obj,dict) else None
        if not isinstance(values,list) or (required and not values) or any(x not in ids for x in values): errs.append('invalid_support_ids')
        return values if isinstance(values,list) else []
    def limit(text,n):
        if not isinstance(text,str) or len(words(text))>n: errs.append('word_limit_or_type')
    if not isinstance(parsed,dict): return {'valid':False,'errors':['json_parse_or_object']}
    for key,allowed in {
        'voice':{'first_singular','first_plural','addressed_you','third_person','multiple','unclear'},
        'stance':{'invitation','devotion','dependence','possession','resistance','withdrawal','care','ambivalence','observation','other'},
        'arc':{'repetition','qualification','contrast','turn','unresolved','not_an_argument'}}.items():
        if parsed.get(key) not in allowed: errs.append('invalid_'+key)
    motifs=parsed.get('motifs',[])
    if not isinstance(motifs,list) or len(motifs)>3: errs.append('motif_count');motifs=[]
    for motif in motifs:
        if not isinstance(motif,dict):errs.append('motif_type');continue
        if motif.get('label') not in {'bond','autonomy','control','shelter','departure','memory','status','mortality'}:errs.append('motif_label')
        if motif.get('role') not in {'valued_goal','obstacle','threat','means','ambivalent'}:errs.append('motif_role')
        support(motif);limit(motif.get('reading'),12)
    steps=parsed.get('steps',[])
    if not isinstance(steps,list): errs.append('steps_type');steps=[]
    if not (2<=len(steps)<=3 or (parsed.get('arc')=='not_an_argument' and len(steps)<=1)):errs.append('step_count')
    previous=-1
    for step in steps:
        values=support(step);positions=[order[x] for x in values if x in order]
        if positions and min(positions)<=previous:errs.append('steps_not_strictly_increasing')
        if positions:previous=max(positions)
        if isinstance(step,dict):limit(step.get('stance'),12)
    bindings=parsed.get('voice_bindings',[])
    if not isinstance(bindings,list) or len(bindings)>2: errs.append('voice_bindings_count');bindings=[]
    for binding in bindings:support(binding)
    stake=parsed.get('value_stake',{});support(stake)
    if isinstance(stake,dict):limit(stake.get('reading'),16)
    limit(parsed.get('counterreading'),16)
    if noquote(parsed,blocks):errs.append('lyric_phrase_withheld')
    return {'valid':not errs,'errors':sorted(set(errs))}

def execute_jobs(jobs,worker,checkpoint=None):
    results=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        futures={pool.submit(worker,job):job for job in jobs}
        for f in concurrent.futures.as_completed(futures):
            try: results.append(f.result())
            except Exception as exc:
                job=futures[f]
                results.append({'job':job,'error_type':type(exc).__name__,'executed':False})
            if checkpoint:save(checkpoint,results)
            if len(results)%10==0:print(json.dumps({'completed':len(results),'total':len(jobs),'ledger':api.summary()}),flush=True)
    return results

def annotate():
    blocks=getblocks(); groups={s['song_id']:[b for b in blocks if b['song_id']==s['song_id']] for s in corpus() if not s.get('is_instrumental')}
    jobs=[(sid,p) for sid in groups for p in PROVIDERS]
    def worker(job):
        sid,provider=job; bb=groups[sid]
        prompt='Ordered blocks:\n'+'\n\n'.join(b['block_id']+'\n'+b['text'] for b in bb)
        result=api.call(provider,ANNOTATION_SYSTEM,prompt,600,'annotation:'+sid)
        validation=validate_annotation(result['parsed'],bb)
        if 'lyric_phrase_withheld' in validation['errors']: result['parsed']=None
        return {'song_id':sid,**result,'validation':validation}
    result=execute_jobs(jobs,worker,'votes.json');result.sort(key=lambda x:(x.get('song_id',''),x.get('provider','')))
    save('votes.json',result);print(json.dumps({'annotations':len(result),'valid':sum(x.get('validation',{}).get('valid',False) for x in result),'ledger':api.summary()}),flush=True)

def embedding_batches(texts,model,purpose):
    vectors=[];receipts=[]
    for start in range(0,len(texts),64):
        result=api.embed(texts[start:start+64],model,purpose+f':{start}')
        vectors.extend(result['vectors']);receipts.append({k:v for k,v in result.items() if k not in ('raw','vectors','headers')})
    arr=np.asarray(vectors,dtype=np.float32);arr/=np.maximum(np.linalg.norm(arr,axis=1,keepdims=True),1e-12)
    return arr,receipts

def embeddings():
    blocks=getblocks(); unique={b['unique_index']:b['text'] for b in blocks};texts=[unique[i] for i in range(len(unique))]
    receipts={}
    for short in ('small','large'):
        model='text-embedding-3-'+short
        arr,rr=embedding_batches(texts,model,'corpus_blocks')
        np.savez_compressed(api.PRIVATE/f'{short}.npz',vectors=arr)
        receipts[short]=rr
        print(json.dumps({'embedded':model,'unique_blocks':len(texts),'ledger':api.summary()}),flush=True)
    api.dump(api.PRIVATE/'embedding-receipts.json',receipts)

def bm25_scores(documents,query):
    docs=[tokenize(x) for x in documents]; q=tokenize(query); n=len(docs); avg=sum(map(len,docs))/max(n,1)
    df=Counter(t for d in docs for t in set(d));result=[]
    for d in docs:
        tf=Counter(d);score=0.
        for t in q:
            idf=math.log(1+(n-df[t]+.5)/(df[t]+.5));freq=tf[t]
            score+=idf*freq*2.2/(freq+1.2*(.25+.75*len(d)/max(avg,1)))
        result.append(score)
    return np.asarray(result)

def context_cost(block):return len((block['block_id']+'\n'+block['text']+'\n\n').encode())
def select_budget(ranked,documents,budget,existing=()):
    chosen=list(existing);used=sum(context_cost(documents[i]) for i in chosen)
    for idx in ranked:
        idx=int(idx)
        if idx not in chosen and used+context_cost(documents[idx])<=budget:
            chosen.append(idx);used+=context_cost(documents[idx])
    return chosen,used

class RetrievalState(TypedDict,total=False):
    documents:list; scores:list; policy:str; question:str; provider:str; selected:list; missing_addresses:list
    budget:int; used:int; expanded:bool; timeline:list; answer:dict; source_ids:list; trace:list

def make_graph():
    def retrieve(s):
        rank=np.argsort(-np.asarray(s['scores']),kind='stable')
        selected,used=select_budget(rank,s['documents'],900)
        return {'selected':selected,'budget':900,'used':used,'expanded':False,'trace':[{'node':'retrieve','selected_ids':[s['documents'][i]['block_id'] for i in selected],'budget':900,'used':used}]}
    def check(s):
        docs=s['documents'];sel=s['selected'];positions=[docs[i]['position'] for i in sel]
        # Missing temporal endpoints are explicit access diagnostics, not a gold answer.
        missing=[]
        for endpoint in (min(d['position'] for d in docs),max(d['position'] for d in docs)):
            if endpoint not in positions:missing.append(endpoint)
        return {'missing_addresses':missing,'trace':s['trace']+[{'node':'check_missing_addresses','missing_song_positions':missing}]}
    def expand(s):
        docs=s['documents'];selected=s['selected'];expanded=False;budget=s['budget'];used=s['used']
        if s['policy']=='ordered_rag' and s['missing_addresses']:
            candidates=[]
            for position in s['missing_addresses']:
                options=[i for i,d in enumerate(docs) if d['position']==position]
                candidates+=sorted(options,key=lambda i:-s['scores'][i])[:1]
            for i in selected:candidates.extend(j for j in (i-1,i+1) if 0<=j<len(docs))
            selected,used=select_budget(candidates,docs,1400,selected);budget=1400;expanded=True
        selected=sorted(selected,key=lambda i:(docs[i]['position'],docs[i]['block_position']))
        return {'selected':selected,'used':used,'budget':budget,'expanded':expanded,
            'source_ids':[docs[i]['block_id'] for i in selected],
            'timeline':[{'source_id':docs[i]['block_id'],'position':docs[i]['position'],'block_position':docs[i]['block_position']} for i in selected],
            'trace':s['trace']+[{'node':'bounded_expand','expanded':expanded,'budget':budget,'used':used,'selected_ids':[docs[i]['block_id'] for i in selected]}]}
    def answer(s):
        docs=s['documents'];prompt=s['question']+'\n\nEvidence (album order):\n'+'\n\n'.join(f"{docs[i]['block_id']} position={docs[i]['position']} block={docs[i]['block_position']}\n{docs[i]['text']}" for i in s['selected'])
        # The provider reservation includes every byte of final expanded context.
        result=api.call(s['provider'],RAG_SYSTEM,prompt,250,'album_rag:'+s['policy'])
        if result['parsed'] is not None and noquote(result['parsed'],[docs[i] for i in s['selected']]):result['parsed']=None
        return {'answer':result,'trace':s['trace']+[{'node':'answer','provider':s['provider']}]}
    graph=StateGraph(RetrievalState)
    for name,fn in [('retrieve',retrieve),('check_missing_addresses',check),('bounded_expand',expand),('answer',answer)]:graph.add_node(name,fn)
    graph.add_edge(START,'retrieve');graph.add_edge('retrieve','check_missing_addresses');graph.add_edge('check_missing_addresses','bounded_expand');graph.add_edge('bounded_expand','answer');graph.add_edge('answer',END)
    return graph.compile()

def rag():
    blocks=getblocks();arr=np.load(api.PRIVATE/'small.npz')['vectors'];qkeys=list(QUESTIONS)
    qvec,_=embedding_batches([QUESTIONS[k] for k in qkeys],'text-embedding-3-small','album_questions')
    # Relation cards index locally generated paraphrases only; no card is sent to a generator.
    votes=load(OUT/'votes.json');cards={}
    for vote in votes:
        if vote.get('provider')=='openai' and isinstance(vote.get('parsed'),dict):
            p=vote['parsed'];cards[vote['song_id']]=' '.join([p.get('stance',''),p.get('arc','')]+[str(m.get('label',''))+' '+str(m.get('role',''))+' '+str(m.get('reading','')) for m in p.get('motifs',[])])
    cardids=sorted(cards);cardvec,_=embedding_batches([cards[i] for i in cardids],'text-embedding-3-small','relation_index') if cardids else (np.empty((0,1024)),[])
    cardindex={sid:i for i,sid in enumerate(cardids)};graph=make_graph();jobs=[];states={}
    for album in load(HERE/'albums.json'):
        docs=[b for b in blocks if b['album_id']==album['id']]
        for qi,key in enumerate(qkeys):
            dense=np.asarray([arr[d['unique_index']]@qvec[qi] for d in docs])
            for policy in ('bm25','dense','ordered_rag'):
                if policy=='bm25':scores=bm25_scores([d['text'] for d in docs],QUESTIONS[key])
                elif policy=='dense':scores=dense
                else:
                    scores=.7*dense+.3*np.asarray([cardvec[cardindex[d['song_id']]]@qvec[qi] if d['song_id'] in cardindex else 0 for d in docs])
                for provider in PROVIDERS:
                    job=(album['id'],key,policy,provider);jobs.append(job)
                    states[job]={'documents':docs,'scores':scores.tolist(),'policy':policy,'provider':provider,'question':QUESTIONS[key]}
    def worker(job):
        state=graph.invoke(states[job]);answer=state['answer'];p=answer.get('parsed');cites=[x for c in p.get('claims',[]) for x in c.get('support_ids',[])] if isinstance(p,dict) else []
        return {'album_id':job[0],'question_id':job[1],'policy':job[2],**answer,
            'exposure_ids':state['source_ids'],'timeline':state['timeline'],'context_budget':state['budget'],'context_used_utf8_bytes':state['used'],
            'expanded':state['expanded'],'trace':state['trace'],'citation_ids':cites,'citations_in_exposure':all(x in state['source_ids'] for x in cites),
            'relation_cards_sent_to_generator':False}
    result=execute_jobs(jobs,worker,'rag.json');save('rag.json',sorted(result,key=lambda x:(x.get('album_id',''),x.get('question_id',''),x.get('policy',''),x.get('provider',''))))

def harness():
    cases=load(HERE/'harness_cases.json')['cases'];docs=[];docmap={}
    for case in cases:
        for doc in case['documents']:
            if doc['text'] not in docmap:docmap[doc['text']]=len(docs);docs.append(doc['text'])
    questions=list(dict.fromkeys(c['question'] for c in cases));qmap={q:i for i,q in enumerate(questions)}
    mat,_=embedding_batches(docs+questions,'text-embedding-3-small','harness_index');dvec=mat[:len(docs)];qvec=mat[len(docs):]
    jobs=[(i,policy,p) for i in range(len(cases)) for policy in ('full','dense') for p in PROVIDERS]
    def worker(job):
        i,policy,provider=job;case=cases[i];documents=case['documents']
        scores=[float(dvec[docmap[d['text']]]@qvec[qmap[case['question']]]) for d in documents]
        selected=list(range(len(documents))) if policy=='full' else np.argsort(-np.asarray(scores),kind='stable')[:2].tolist()
        selected=sorted(selected,key=lambda j:documents[j]['position'])
        supplied=[{k:documents[j][k] for k in ('id','position','text')} for j in selected]
        # Only question and documents are serialized: expected is never in payload.
        prompt=json.dumps({'question':case['question'],'documents':supplied},ensure_ascii=False)
        result=api.call(provider,HARNESS_SYSTEM,prompt,220,'harness:'+case['case_id']+':'+policy)
        parsed=result['parsed'];valid=isinstance(parsed,dict) and parsed.get('relation') in ('repetition','contrast','turn','insufficient') and isinstance(parsed.get('support_ids'),list) and isinstance(parsed.get('sufficient'),bool)
        return {'case_id':case['case_id'],'family':case['family'],'variant':case['variant'],'split':case.get('split'),
            'policy':policy,**result,'valid':valid,'exposure_ids':[d['id'] for d in supplied],
            'retrieval_scores':{d['id']:scores[j] for j,d in enumerate(documents)},'expected_excluded_from_payload':True}
    result=execute_jobs(jobs,worker,'harness.json');save('harness.json',sorted(result,key=lambda x:(x.get('case_id',''),x.get('policy',''),x.get('provider',''))))

def recognition():
    songs={s['song_id']:s for s in corpus()};blocks=getblocks()
    def worker(job):
        sid,provider=job
        prompt='\n\n'.join(b['text'] for b in blocks if b['song_id']==sid)
        result=api.call(provider,RECOGNITION_SYSTEM,prompt,60,'recognition:'+sid)
        title=result['parsed'].get('title') if isinstance(result['parsed'],dict) else None
        canonical=lambda x:''.join(tokenize(x or ''))
        return {'song_id':sid,**result,'recognized_exact_normalized':canonical(title)==canonical(songs[sid]['title']),
            'expected_title':songs[sid]['title'],'classification_changed':False}
    save('recognition.json',execute_jobs([(sid,p) for sid in RECOGNITION_IDS for p in PROVIDERS],worker))

def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['freeze','prepare','annotate','embed','rag','harness','recognition','all']);args=parser.parse_args()
    if args.stage=='all':
        prepare();annotate();embeddings();rag();harness();recognition()
    else:{'freeze':freeze,'prepare':prepare,'annotate':annotate,'embed':embeddings,'rag':rag,'harness':harness,'recognition':recognition}[args.stage]()
    print(json.dumps({'stage':args.stage,'ledger':api.summary()}),flush=True)
if __name__=='__main__':main()

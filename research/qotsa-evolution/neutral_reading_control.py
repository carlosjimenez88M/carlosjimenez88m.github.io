"""Post-hoc question-guidance diagnostic on identical saved RAG exposures."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import argparse,hashlib,json
from catalogue_api import configure,HERE,PRIVATE


def main(override_path,repair=False):
    api=configure(override_path);results=HERE/'results'
    rows=json.loads((results/'rag.json').read_text())['rows']
    songs=json.loads((PRIVATE/'prepared-songs.json').read_text())
    linemap={l['line_id']:l['text'] for s in songs for l in s['lines']}
    selected=[r for r in rows if r['task_id'] in ('R03','R05','R06') and r['policy'] in ('dense_large','ordered_all')]
    previous=[]
    output=results/'neutral-control-results.json'
    if repair:
        previous=json.loads(output.read_text())['rows']
        original=results/'neutral-control-results-initial.json'
        if not original.exists():original.write_text(output.read_text())
        bad={(r['task_id'],r['policy'],r['provider']) for r in previous if not r['citation_addresses_valid'] or not r['neutral_parsed']}
        selected=[r for r in selected if (r['task_id'],r['policy'],r['provider']) in bad]
    models={'openai':'gpt-5.4-mini','anthropic':'claude-haiku-4-5-20251001'}
    instruction=('Read only the supplied text. Identify whether any position or situation changes; do not presume a turn. '
                 'Do not rely on remembered lyrics or biography. Separate a speech act, a desire, a conditional, and a reported completed outcome. '
                 'Return Spanish paraphrases, no quotes, in compact JSON.')
    question=('What, if anything, changes from the beginning to the end of each text? Who holds each position? '
              'If two texts are present, compare them without assuming one is more mature. '
              'Return {"change_found":true|false,"claim_es":"at most 65 words","support_ids":["E..."],'
              '"event_status_es":"at most 35 words","counterreading_es":"at most 30 words"}.')
    lock={'selection':'Post-hoc guidance diagnostic: R03/R05/R06, dense_large and ordered_all, identical exposures to the guided questions.',
          'question':question,'tasks':['R03','R05','R06'],'question_contains_target_interpretation':False,
          'limitation':'Retrieval passages still come from the guided queries; isolates answer-question guidance, not autonomous end-to-end discovery.'}
    api.dump(results/'neutral-control-lock.json',lock)
    def one(r):
        ids=r['exposure_ids'];mapping={'E'+hashlib.sha256((r['task_id']+lid).encode()).hexdigest()[:10]:lid for lid in ids}
        inverse={v:k for k,v in mapping.items()};labels={sid:f'Text {chr(65+i)}' for i,sid in enumerate(r['song_ids'])}
        evidence=''
        for sid in r['song_ids']:
            evidence+='\n'+labels[sid]+'\n'+'\n'.join(inverse[lid]+' '+linemap[lid] for lid in ids if lid.startswith(sid))
        prompt=question+'\nEvidence:\n'+evidence
        if repair:prompt+='\nStructural repair: output complete valid JSON, literal true/false, and copy only exact allowed IDs from this evidence. Never quote the lyrics.'
        response=api.call(r['provider'],instruction,prompt,1100 if repair else 750,'qotsa-neutral-guidance-control',model=models[r['provider']])
        p=response['parsed'] or {};cites=p.get('support_ids',[])
        return {'task_id':r['task_id'],'policy':r['policy'],'provider':r['provider'],'model':response['model'],
                'guided_parsed':r['parsed'],'neutral_parsed':p,'exposure_ids':ids,
                'neutral_source_citation_ids':[mapping[c] for c in cites if c in mapping],
                'citation_addresses_valid':bool(cites) and all(c in mapping for c in cites),'estimated_usd':response['cost']}
    out=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for f in as_completed([pool.submit(one,r) for r in selected]):out.append(f.result())
    if repair:
        fixed={(r['task_id'],r['policy'],r['provider']):r for r in out}
        out=[fixed.get((r['task_id'],r['policy'],r['provider']),r) for r in previous]
    api.dump(output,{'design':lock,'rows':out,'structural_repairs':len(selected) if repair else 0,'budget':api.summary()})
    print(json.dumps({'answers':len(out),'valid_address_answers':sum(r['citation_addresses_valid'] for r in out),'budget':api.summary()},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',action='store_true');p.add_argument('--repair-invalid',action='store_true');p.add_argument('--credentials-env',type=Path);a=p.parse_args()
    if a.run:main(a.credentials_env,a.repair_invalid)
    else:print('No API calls. Add --run for the post-hoc identical-evidence question control.')

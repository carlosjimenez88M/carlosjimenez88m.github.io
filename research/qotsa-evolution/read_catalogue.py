"""Matched, source-addressed readings of every lyric plus a fixed stronger subset."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import argparse,hashlib,json
from catalogue_api import configure,HERE,PRIVATE

RESULTS=HERE/'results'
MODELS=[('openai','gpt-5.4-mini'),('anthropic','claude-haiku-4-5-20251001')]


def validate(parsed,song,rubric):
    errors=[]
    if not isinstance(parsed,dict):return ['not_json_object']
    ids={l['line_id'] for l in song['lines']}
    for key in rubric['required_shape']:
        if key not in parsed:errors.append('missing_'+key)
    for r in parsed.get('themes',[]):
        if r.get('label') not in rubric['themes']:errors.append('theme_out_of_vocabulary')
        if not r.get('evidence'):errors.append('empty_theme_evidence')
    for arc in parsed.get('arc_labels',[]):
        if arc not in rubric['arc_labels']:errors.append('arc_out_of_vocabulary')
    for field in ('knowledge_limits','other_perspective','consequences','speech_act_change'):
        value=parsed.get(field,{})
        if not isinstance(value,dict):errors.append('malformed_'+field);continue
        if type(value.get('present')) is not bool:errors.append('boolean_required_'+field)
        if value.get('present') and not value.get('evidence'):errors.append('empty_true_evidence_'+field)
    def walk(obj):
        if isinstance(obj,dict):
            for k,v in obj.items():
                if k in ('evidence','arc_evidence'):
                    if not isinstance(v,list) or any(x not in ids for x in v):errors.append('citation_not_in_exposure')
                else:walk(v)
        elif isinstance(obj,list):
            for x in obj:walk(x)
    walk(parsed)
    stages=parsed.get('stages',[])
    if [x.get('region') for x in stages]!=['beginning','middle','ending']:errors.append('stage_regions')
    # "single" is a lossless lexical alias of "one"; retain raw value in receipt.
    if parsed.get('voice') not in ('one','single','multiple','unclear'):errors.append('voice_out_of_vocabulary')
    if parsed.get('external_outcome') not in ('reported_change','desired_or_promised_change','maintained_state','unclear'):errors.append('outcome_out_of_vocabulary')
    return sorted(set(errors))


def main(override_path,subset=False,repair=False):
    api=configure(override_path)
    songs=json.loads((PRIVATE/'prepared-songs.json').read_text())
    rubric=json.loads((HERE/'annotation-rubric.json').read_text())
    digest=hashlib.sha256((HERE/'annotation-rubric.json').read_bytes()).hexdigest()
    system=rubric['instruction']
    contract=json.dumps({k:rubric[k] for k in ('themes','arc_labels','required_shape','rules')},ensure_ascii=False)
    if subset:
        # Deterministic median-position song of each album, fixed without labels.
        selected=[]
        for aid in dict.fromkeys(s['album_id'] for s in songs):
            rows=[s for s in songs if s['album_id']==aid]
            selected.append(rows[(len(rows)-1)//2])
        songs=selected;models=[('openai','gpt-5.4'),('anthropic','claude-sonnet-4-6')]
    else:models=MODELS
    out=RESULTS/('stronger-readings.json' if subset else 'readings.json')
    previous=json.loads(out.read_text()).get('rows',[]) if out.exists() else []
    # Recompute with opaque IDs when an older date-coded run is present. Keep
    # the complete earlier output as a diagnostic, never silently overwrite it.
    if previous and any(r.get('prompt_id_scheme')!='opaque_sha256' for r in previous):
        archive=RESULTS/('stronger-readings-date-coded-diagnostic.json' if subset else 'readings-date-coded-diagnostic.json')
        if not archive.exists():archive.write_text(out.read_text())
        previous=[]
    if repair and previous:
        archive=RESULTS/('stronger-readings-opaque-initial.json' if subset else 'readings-opaque-initial.json')
        if not archive.exists():archive.write_text(out.read_text())
        byid={s['song_id']:s for s in songs}
        for row in previous:
            row['validation_errors']=validate(row['parsed'],byid[row['song_id']],rubric)
    indexed={(r['song_id'],r['requested_model']):r for r in previous}
    jobs=[(s,p,m) for s in songs for p,m in models]
    if repair:jobs=[j for j in jobs if indexed.get((j[0]['song_id'],j[2]),{}).get('validation_errors')]
    lock={'rubric_sha256':digest,'song_ids':[s['song_id'] for s in songs],
          'models':models,'selection':'Median-position eligible song per album' if subset else 'Every eligible lyric',
          'metadata_in_prompt':False,'prompt_id_scheme':'opaque_sha256','output_cap':1800}
    api.dump(RESULTS/('stronger-reading-lock.json' if subset else 'reading-lock.json'),lock)
    def one(job):
        song,provider,model=job
        opaque={l['line_id']:'E'+hashlib.sha256(('qotsa-reader-'+l['line_id']).encode()).hexdigest()[:10] for l in song['lines']}
        reverse={v:k for k,v in opaque.items()}
        text='\n'.join(opaque[l['line_id']]+' '+l['text'] for l in song['lines'])
        prompt='Annotation contract:\n'+contract+'\nNumbered lyric lines:\n'+text
        if repair:prompt+='\nExplicit structural repair: use only permitted theme and arc labels, literal JSON booleans true/false, and exact line IDs from the supplied text. Return all fields. Do not add knowledge_limits as a theme or speech_act_change as an arc label. Exact allowed IDs: '+', '.join(opaque.values())
        cap=2600 if repair else 1800
        r=api.call(provider,system,prompt,cap,'qotsa-catalogue-readings-v1',model=model)
        parsed=json.loads(json.dumps(r['parsed']))
        def remap(obj):
            if isinstance(obj,dict):
                for key,value in obj.items():
                    if key in ('evidence','arc_evidence') and isinstance(value,list):obj[key]=[reverse.get(x,x) for x in value]
                    else:remap(value)
            elif isinstance(obj,list):
                for value in obj:remap(value)
        remap(parsed)
        errors=validate(parsed,song,rubric)
        return {'song_id':song['song_id'],'provider':provider,'requested_model':model,'returned_model':r['model'],
                'parsed':parsed,'prompt_id_scheme':'opaque_sha256','max_output_cap':cap,'validation_errors':errors,'estimated_usd':r['cost'],
                'exposure_ids':[l['line_id'] for l in song['lines']], 'response_sha256':r['response_sha256']}
    errors=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures={pool.submit(one,j):(j[0]['song_id'],j[2]) for j in jobs}
        for f in as_completed(futures):
            key=futures[f]
            try:
                row=f.result();indexed[key]=row
                print(json.dumps({'song_id':key[0],'model':key[1],'valid':not row['validation_errors']}),flush=True)
            except Exception as exc:
                errors.append({'song_id':key[0],'model':key[1],'exception_type':type(exc).__name__})
            rows=sorted(indexed.values(),key=lambda r:(r['song_id'],r['requested_model']))
            api.dump(out,{'contract':lock,'rows':rows,'request_errors':errors,'budget':api.summary()})
    print(json.dumps({'rows':len(indexed),'invalid':sum(bool(r['validation_errors']) for r in indexed.values()),'request_errors':len(errors),'budget':api.summary()}),flush=True)
    if errors:raise SystemExit(2)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',action='store_true');p.add_argument('--subset',action='store_true');p.add_argument('--repair-invalid',action='store_true');p.add_argument('--credentials-env',type=Path)
    a=p.parse_args()
    if a.run:main(a.credentials_env,a.subset,a.repair_invalid)
    else:print('No API calls. Add --run to execute matched full-catalogue readings.')

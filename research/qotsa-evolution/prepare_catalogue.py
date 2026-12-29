"""Prepare source-addressable lyrics privately and embed the complete census."""
from pathlib import Path
import argparse,hashlib,json,re,os
import numpy as np
from catalogue_api import configure,embed,normalize,PRIVATE,HERE,ROOT

RESULTS=HERE/'results'


def prepare():
    corpus=[json.loads(s) for s in (PRIVATE/'corpus.jsonl').read_text().splitlines()]
    assert len(corpus)==90 and all(r['status'] in ('ok','instrumental') for r in corpus),'Collection must be complete'
    songs=[];segments=[];private_songs=[]
    for r in corpus:
        if r['status']=='instrumental':continue
        sid=r['song_id'];line_rows=[];section='unlabelled'
        for line in r['lines']:
            row={'line_id':f"{sid}L{line['position']:03d}",**line}
            if row['is_section_label']:section=row['text']
            row['section_label']=section;line_rows.append(row)
        lyric_lines=[l for l in line_rows if l['text'].strip() and not l['is_section_label']]
        texts=[l['text'] for l in lyric_lines]
        unique=list(dict.fromkeys(texts))
        full='\n'.join(texts);dedup='\n'.join(unique)
        song={k:r[k] for k in ('song_id','album_id','title','year','position','provider','source_url','lyrics_sha256')}
        song.update(word_count=len(re.findall(r"\b[\w’']+\b",full)),line_count=len(texts),
                    unique_line_count=len(unique),repetition_ratio=1-len(unique)/len(texts),
                    one_word_lines=sum(len(t.split())==1 for t in texts),section_labels=sum(l['is_section_label'] for l in line_rows))
        songs.append(song)
        private_songs.append({**song,'lines':line_rows,'embedding_full':full,'embedding_unique':dedup})
        for i in range(0,len(lyric_lines),6):
            part=lyric_lines[i:i+6]
            segments.append({'block_id':f'{sid}B{i//6+1:03d}','song_id':sid,'index':i//6,
                             'start_position':part[0]['position'],'end_position':part[-1]['position'],
                             'line_ids':[l['line_id'] for l in part],'text':'\n'.join(l['text'] for l in part),
                             'section_labels':list(dict.fromkeys(l['section_label'] for l in part))})
    assert len(songs)==88
    RESULTS.mkdir(exist_ok=True)
    for path,obj in [(RESULTS/'songs.json',songs),(PRIVATE/'prepared-songs.json',private_songs),(PRIVATE/'segments.json',segments)]:
        configure_dump(path,obj)
    return private_songs,segments


def configure_dump(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')


def embeddings(override_path):
    api=configure(override_path)
    songs,blocks=prepare()
    ids=np.array([s['song_id'] for s in songs])
    model_rows=[];receipts=[]
    out=PRIVATE/'analysis';out.mkdir(exist_ok=True)
    for short,model,native in [('small','text-embedding-3-small',1536),('large','text-embedding-3-large',3072)]:
        for view,field in [('full','embedding_full'),('unique_lines','embedding_unique')]:
            path=out/f'{short}-{view}-native.npz'
            receipt=embed([s[field] for s in songs],model)
            x=normalize(receipt['vectors']);assert x.shape==(88,native)
            np.savez_compressed(path,ids=ids,vectors=x)
            model_rows.append({'id':model,'short':short,'view':view,'npz_path':str(path.relative_to(ROOT)),'dimensions':native,'pooling':'whole_text','native':True})
            truncated=out/f'{short}-{view}-1024.npz'
            np.savez_compressed(truncated,ids=ids,vectors=normalize(x[:,:1024]))
            model_rows.append({'id':model,'short':short,'view':view,'npz_path':str(truncated.relative_to(ROOT)),'dimensions':1024,'pooling':'whole_text','native':False,'dimension_method':'native_prefix_then_L2_normalize'})
            receipts.append({'model':model,'view':view,'dimensions':native,'items':88,'tokens':receipt['usage']['prompt_tokens'],'estimated_usd':receipt['cost']})
            print(json.dumps(receipts[-1]),flush=True)
        all_vectors=[]
        for i in range(0,len(blocks),128):
            r=embed([b['text'] for b in blocks[i:i+128]],model,1024)
            all_vectors.extend(r['vectors'])
        np.savez_compressed(out/f'{short}-blocks-1024.npz',ids=np.array([b['block_id'] for b in blocks]),vectors=normalize(all_vectors))
    inputs={'models':model_rows,'corpus_path':str((PRIVATE/'corpus.jsonl').relative_to(ROOT)),
            'songs_path':str((RESULTS/'songs.json').relative_to(ROOT)), 'prepared_path':str((PRIVATE/'prepared-songs.json').relative_to(ROOT)),
            'blocks_path':str((PRIVATE/'segments.json').relative_to(ROOT))}
    configure_dump(PRIVATE/'analysis-inputs.json',inputs)
    configure_dump(RESULTS/'embedding-execution.json',{'scope':'Full verified catalogue; one song per row, no title/year input. Native embeddings and normalized prefixes.','receipts':receipts,'blocks':len(blocks),'budget':api.summary()})
    return inputs


def local_encoder():
    os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
    os.environ.setdefault('HF_HUB_OFFLINE','1')
    import torch
    from sentence_transformers import SentenceTransformer
    torch.set_num_threads(2)
    inputs=json.loads((PRIVATE/'analysis-inputs.json').read_text())
    songs=json.loads((PRIVATE/'prepared-songs.json').read_text())
    model_id='intfloat/multilingual-e5-large-instruct'
    model=SentenceTransformer(model_id,device='mps' if torch.backends.mps.is_available() else 'cpu',cache_folder=str(ROOT/'.research-cache/fear-lyrics/model-cache'),local_files_only=True)
    model.max_seq_length=512
    prefix='Instruct: Represent the themes, speaker positions and situations of this song lyric for semantic comparison.\nQuery: '
    rows=[];chunk_counts={}
    for view,field in [('full','embedding_full'),('unique_lines','embedding_unique')]:
        texts=[];owners=[]
        for s in songs:
            parts=[];chunk=[];tokens=0
            for line in s[field].splitlines():
                count=len(model.tokenizer.encode(line,add_special_tokens=False))
                assert count<450,'A lyric line exceeds the safe local encoder window'
                if tokens+count>430 and chunk:parts.append('\n'.join(chunk));chunk=[];tokens=0
                chunk.append(line);tokens+=count
            if chunk:parts.append('\n'.join(chunk))
            chunk_counts[s['song_id']]=len(parts)
            for part in parts:texts.append(prefix+part);owners.append(s['song_id'])
        assert max(len(t) for t in model.tokenizer(texts,truncation=False)['input_ids'])<=512
        z=np.asarray(model.encode(texts,batch_size=8,normalize_embeddings=True,show_progress_bar=False),dtype=float)
        ids=[s['song_id'] for s in songs]
        x=normalize([z[np.array(owners)==sid].mean(axis=0) for sid in ids])
        path=PRIVATE/'analysis'/f'e5-{view}-1024.npz';np.savez_compressed(path,ids=np.array(ids),vectors=x)
        row={'id':model_id,'short':'e5','view':view,'npz_path':str(path.relative_to(ROOT)),'dimensions':1024,
             'pooling':'mean_of_nonoverlapping_line_chunks_430_content_tokens','instruction':prefix,'native':True,
             'model_revision':getattr(model[0].auto_model.config,'_commit_hash',None),'max_seq_length':512,
             'songs_with_multiple_chunks':sum(c>1 for c in chunk_counts.values()),'max_chunks':max(chunk_counts.values())}
        rows.append(row);print(json.dumps({k:v for k,v in row.items() if k!='instruction'}),flush=True)
    inputs['models']=[r for r in inputs['models'] if r['short']!='e5']+rows
    configure_dump(PRIVATE/'analysis-inputs.json',inputs)
    configure_dump(RESULTS/'local-encoder-execution.json',rows)


def alternative_sources(override_path):
    api=configure(override_path)
    songs=json.loads((PRIVATE/'prepared-songs.json').read_text())
    alternatives={r['song_id']:r for r in [json.loads(s) for s in (PRIVATE/'providers/source-variants.jsonl').read_text().splitlines()]}
    texts=[]
    for s in songs:
        raw=alternatives.get(s['song_id'],{}).get('lyrics',s['embedding_full'])
        text='\n'.join(l.strip() for l in raw.splitlines() if l.strip() and not re.fullmatch(r'\[[^\]]+\]',l.strip()))
        texts.append(text)
    inputs=json.loads((PRIVATE/'analysis-inputs.json').read_text())
    inputs['models']=[m for m in inputs['models'] if m['view']!='source_alternative']
    for short,model,native in [('small','text-embedding-3-small',1536),('large','text-embedding-3-large',3072)]:
        r=embed(texts,model)
        x=normalize(r['vectors'])
        for dim in (1024,native):
            path=PRIVATE/'analysis'/f'{short}-source_alternative-{dim}.npz'
            np.savez_compressed(path,ids=np.array([s['song_id'] for s in songs]),vectors=normalize(x[:,:dim]))
            inputs['models'].append({'id':model,'short':short,'view':'source_alternative','npz_path':str(path.relative_to(ROOT)),
                                    'dimensions':dim,'pooling':'whole_text','native':dim==native,
                                    'alternative_songs':len(alternatives),'primary_retained_for':[s['song_id'] for s in songs if s['song_id'] not in alternatives],
                                    'not_independent_transcription_validation':True})
        print(json.dumps({'model':model,'alternative_songs':len(alternatives),'estimated_usd':r['cost']}),flush=True)
    configure_dump(PRIVATE/'analysis-inputs.json',inputs)
    configure_dump(RESULTS/'source-sensitivity-execution.json',{'alternative_songs':len(alternatives),'total_song_rows':88,
                    'same_source_for_two_songs':[s['song_id'] for s in songs if s['song_id'] not in alternatives],
                    'warning':'Alternative hosting is not an independently verified transcript; some adds radio interstices.','budget':api.summary()})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--embed',action='store_true');p.add_argument('--local',action='store_true');p.add_argument('--source-alternative',action='store_true');p.add_argument('--credentials-env',type=Path)
    a=p.parse_args()
    if a.embed:embeddings(a.credentials_env)
    elif a.local:local_encoder()
    elif a.source_alternative:alternative_sources(a.credentials_env)
    else:
        s,b=prepare();print(json.dumps({'songs':len(s),'blocks':len(b)}))

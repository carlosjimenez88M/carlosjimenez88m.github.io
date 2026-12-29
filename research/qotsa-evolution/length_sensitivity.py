"""Post-hoc equal-length diagnostic: three contiguous 50-word windows per song.

This deliberately tests the observed length confound. Windows do not preserve
the full narrative; no result is described as a new whole-song interpretation.
"""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
from scipy.stats import spearmanr
from catalogue_api import configure,embed,normalize,HERE,PRIVATE


def main(override_path):
    api=configure(override_path)
    songs=json.loads((PRIVATE/'prepared-songs.json').read_text())
    albums=json.loads((HERE/'albums.json').read_text())
    assert min(len(s['embedding_full'].split()) for s in songs)>=50
    seeds=[17,42,73];inputs=[];windows=[]
    for seed in seeds:
        rng=np.random.default_rng(seed)
        for s in songs:
            words=s['embedding_full'].split();start=int(rng.integers(0,len(words)-50+1))
            text=' '.join(words[start:start+50]);inputs.append(text)
            windows.append({'seed':seed,'song_id':s['song_id'],'start_word_0based':start,'words':50,'text_sha256':hashlib.sha256(text.encode()).hexdigest()})
    lock={'selection':'post_hoc_diagnostic_after_observing_length_dispersion_association','seeds':seeds,'windows':windows,
          'limitation':'Equal word count, not equal token count; contiguous fragments do not represent complete arcs.'}
    api.dump(HERE/'results/length-control-lock.json',lock)
    results=[]
    for short,model in [('small','text-embedding-3-small'),('large','text-embedding-3-large')]:
        z=[]
        for i in range(0,len(inputs),128):z.extend(embed(inputs[i:i+128],model,1024)['vectors'])
        z=normalize(z)
        np.savez_compressed(PRIVATE/'analysis'/f'{short}-length50.npz',vectors=z,ids=np.array([f"{w['song_id']}-seed{w['seed']}" for w in windows]))
        for j,seed in enumerate(seeds):
            x=z[j*88:(j+1)*88];albumrows=[]
            for a in albums:
                ii=[i for i,s in enumerate(songs) if s['album_id']==a['id']]
                sub=x[ii];sims=np.einsum('ik,jk->ij',sub,sub,optimize=False)
                dispersion=float((1-sims)[np.triu_indices(len(ii),1)].mean())
                albumrows.append({'album_id':a['id'],'year':a['year'],'n':len(ii),'dispersion':dispersion})
            results.append({'encoder':model,'short':short,'seed':seed,'words_per_song':50,'albums':albumrows,
                            'year_dispersion_spearman':float(spearmanr([a['year'] for a in albumrows],[a['dispersion'] for a in albumrows]).statistic)})
    api.dump(HERE/'results/length-sensitivity.json',{'design':lock,'results':results,'budget':api.summary()})
    print(json.dumps([{k:v for k,v in r.items() if k!='albums'} for r in results],indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',action='store_true');p.add_argument('--credentials-env',type=Path);a=p.parse_args()
    if a.run:main(a.credentials_env)
    else:print('No API calls. Add --run for the post-hoc length diagnostic.')

"""Extract factual track metadata from privately cached official product pages.

No lyric text is read, inferred, or generated. Source-order positions survive
the documented removal of an untitled index and an edition bonus track.
"""
from pathlib import Path
import hashlib,json,re
from bs4 import BeautifulSoup

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
CACHE=ROOT/'.research-cache/qotsa-evolution/metadata'
DESCRIPTORS=[
    ('qotsa1998','Queens of the Stone Age',1998,'1998-09-22',11,'https://qotsa.bandcamp.com/album/queens-of-the-stone-age-1998-version'),
    ('rated2000','Rated R',2000,None,11,'https://interscope.com/products/r-cd'),
    ('deaf2002','Songs for the Deaf',2002,None,14,'https://interscope.com/products/queens-of-the-stone-age-songs-for-the-deaf-vinyl-2lp'),
    ('lullabies2005','Lullabies to Paralyze',2005,None,14,'https://interscope.com/products/lullabies-to-paralyze-cd'),
    ('era2007','Era Vulgaris',2007,None,11,'https://interscope.com/products/era-vulgaris-lp'),
    ('clockwork2013','...Like Clockwork',2013,'2013-06-03',10,'https://qotsa.bandcamp.com/album/like-clockwork'),
    ('villains2017','Villains',2017,'2017-08-25',9,'https://qotsa.bandcamp.com/album/villains'),
    ('roman2023','In Times New Roman...',2023,'2023-06-16',10,'https://qotsa.bandcamp.com/album/in-times-new-roman'),
]


def main():
    albums=[];exceptions=[]
    for key,title,year,date,expected,url in DESCRIPTORS:
        if 'bandcamp' in url:
            source=CACHE/(key+'-tralbum.json');data=json.loads(source.read_text())
            tracks=[(i+1,t['title']) for i,t in enumerate(data['trackinfo'])]
        else:
            source=CACHE/(key+'.txt');data=json.loads(source.read_text())
            lines=BeautifulSoup(data['description'],'html.parser').get_text('\n',strip=True).splitlines()
            tracks=[]
            for line in lines:
                m=re.match(r'^\s*(\d{1,2})[.)]\s*(.+?)\s*$',line)
                if m:tracks.append((int(m.group(1)),m.group(2)))
        kept=[]
        for pos,name in tracks:
            if key=='rated2000' and name.strip().lower()=='untitled':
                exceptions.append({'album_id':key,'source_position':pos,'title':name,
                                   'reason':'Separate untitled physical index; identity/transcript unresolved. Not counted as a new composition.'})
                continue
            if key=='era2007' and name.strip().lower().startswith('running joke'):
                exceptions.append({'album_id':key,'source_position':pos,'title':name,
                                   'reason':'Edition bonus; not part of the 11-track core programme. Retain for sensitivity analysis.'})
                continue
            candidate=name.strip().lower() in {'hispanic impressions','lightning song'}
            core=len(kept)+1;sid=f'Q{year}T{core:02d}'
            kept.append({'song_id':sid,'composition_id':sid,'position':core,'source_position':pos,
                         'title':name,'language':'en','lyric_status':'not_acquired',
                         'eligibility':'instrumental_candidate' if candidate else 'candidate_lyrical',
                         'instrumental_candidate':candidate,'instrumental_verification':'unresolved' if candidate else 'not_classified',
                         'writers':[],'recorded_vocalists':[], 'credits_status':'unresolved',
                         'narrative_speaker':'not_annotated'})
        assert len(kept)==expected,(key,len(kept),expected)
        assert len({t['title'] for t in kept})==expected,key
        albums.append({'id':key,'title':title,'artist':'Queens of the Stone Age','year':year,
                       'release_date':date,'writing_dates_known':False,'language':'en',
                       'version':'Documented core studio programme; edition exceptions retained separately.',
                       'sources':[url], 'metadata_source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
                       'status':'metadata_verified_lyrics_and_credits_pending','tracks':kept})
    assert sum(len(a['tracks']) for a in albums)==90
    (HERE/'albums.json').write_text(json.dumps(albums,ensure_ascii=False,indent=2)+'\n')
    (HERE/'edition-exceptions.json').write_text(json.dumps(exceptions,ensure_ascii=False,indent=2)+'\n')
    boundary={'cutoff_date':'2026-10-26','timezone':'America/Bogota',
              'main_corpus':{'albums':8,'track_records':90,'instrumental_candidates':2,
                             'candidate_lyrical_records':88,'lyrics_acquired':0},
              'future_album':{'title':'Perfecth','release_date':'2026-10-30','status':'announced_not_released_at_cutoff',
                              'sources':['https://qotsa.bandcamp.com/album/perfecth','https://store.qotsa.com/products/perfecth-lp'],
                              'main_analysis_included':False,
                              'prospective_holdout_note':'Three advance singles are already public. Do not call them unseen; reserve only material not accessed at freeze time.'},
              'live_stratum':{'title':'Alive in the Catacombs','year':2025,'main_analysis_included':False,
                              'reason':'Reinterpretations are recording occurrences, not newly written lyric compositions.'}}
    (HERE/'release-boundary.json').write_text(json.dumps(boundary,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'albums':len(albums),'track_records':90,'proposed_lyrical_candidates':88,
                      'instrumental_status':'2 candidates, not yet independently verified',
                      'lyrics_acquired':0,'edition_exceptions':len(exceptions)},indent=2))


if __name__=='__main__':main()

"""Summarize readings with field-specific citation checks, not model votes as truth."""
from collections import Counter
from pathlib import Path
import json,copy
import numpy as np
from scipy.stats import spearmanr

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
RESULTS=HERE/'results'
FLAGS=['knowledge_limits','other_perspective','consequences','speech_act_change']
PROVIDERS=['openai','anthropic']


def clean(row,rubric):
    out=copy.deepcopy(row)
    p=out['parsed'];ids=set(out['exposure_ids']);issues=[]
    if p.get('voice')=='single':p['voice']='one';out['normalization']='single_to_one_lossless_alias'
    def cited(value):return bool(value) and isinstance(value,list) and all(x in ids for x in value)
    validthemes=[]
    for t in p.get('themes',[]):
        if t.get('label') in rubric['themes'] and cited(t.get('evidence')):validthemes.append(t['label'])
        else:issues.append('theme_evidence_or_label')
    out['theme_labels']=list(dict.fromkeys(validthemes))
    out['arc_labels_valid']=[x for x in p.get('arc_labels',[]) if x in rubric['arc_labels']] if cited(p.get('arc_evidence')) else []
    out['flags_valid']={}
    for field in FLAGS:
        f=p.get(field,{})
        if type(f.get('present')) is bool and (not f['present'] or cited(f.get('evidence'))):out['flags_valid'][field]=f['present']
        else:out['flags_valid'][field]=None;issues.append(field+'_evidence_or_type')
    out['field_issues']=issues
    # Stage functions are display-only proposals; no inferred event times.
    for stage in p.get('stages',[]):
        stage['evidence_valid']=cited(stage.get('evidence'))
    return out


def stats(rows,rubric):
    n=len(rows);themes=Counter(t for r in rows for t in r['theme_labels']);arcs=Counter(a for r in rows for a in r['arc_labels_valid'])
    result={'n':n,'themes':{},'arcs':{},'flags':{}}
    for field,counts,keys in [('themes',themes,rubric['themes']),('arcs',arcs,rubric['arc_labels'])]:
        for key in keys:result[field][key]={'count':counts[key],'n':n,'proportion':counts[key]/n if n else None}
    for flag in FLAGS:
        values=[r['flags_valid'][flag] for r in rows if r['flags_valid'][flag] is not None]
        result['flags'][flag]={'count':sum(values),'n':len(values),'proportion':sum(values)/len(values) if values else None,'unusable':n-len(values)}
    result['voice_counts']=dict(Counter(r['parsed'].get('voice') for r in rows))
    return result


def decomposition(rows,songs,rubric):
    """Exact symmetric composition/within-theme decomposition, descriptive only.

    First four vs last four albums is an ordinal split, not a discovered break.
    Within each half albums carry equal weight and songs within album equal.
    Themes split a song's mass equally so the decomposition sums to feature mean.
    """
    album_ids=list(dict.fromkeys(s['album_id'] for s in songs));songmap={s['song_id']:s for s in songs}
    halves=[album_ids[:4],album_ids[4:]];output=[]
    for provider in PROVIDERS:
        rr=[r for r in rows if r['provider']==provider]
        for flag in FLAGS:
            groups=[]
            for aids in halves:
                selected=[r for r in rr if songmap[r['song_id']]['album_id'] in aids and r['theme_labels'] and r['flags_valid'][flag] is not None]
                den=Counter(songmap[r['song_id']]['album_id'] for r in selected)
                p=Counter();numer=Counter();members=Counter()
                for r in selected:
                    weight=1/len(aids)/den[songmap[r['song_id']]['album_id']]
                    for theme in r['theme_labels']:
                        mass=weight/len(r['theme_labels']);p[theme]+=mass;numer[theme]+=mass*r['flags_valid'][flag];members[theme]+=1
                groups.append((p,numer,members))
            common=[t for t in rubric['themes'] if all(g[2][t]>=3 for g in groups)]
            if not common:continue
            weights=[];means=[];massret=[]
            for p,num,mem in groups:
                mass=sum(p[t] for t in common);massret.append(mass)
                weights.append({t:p[t]/mass for t in common});means.append({t:num[t]/p[t] for t in common})
            observed=[sum(weights[g][t]*means[g][t] for t in common) for g in (0,1)]
            composition=sum((weights[1][t]-weights[0][t])*(means[0][t]+means[1][t])/2 for t in common)
            within=sum((means[1][t]-means[0][t])*(weights[0][t]+weights[1][t])/2 for t in common)
            assert abs((observed[1]-observed[0])-composition-within)<1e-9
            output.append({'provider':provider,'flag':flag,'windows':halves,'common_themes':common,
                           'retained_theme_mass':massret,'early':observed[0],'late':observed[1],
                           'difference':observed[1]-observed[0],'composition_component':composition,'within_theme_component':within,
                           'theme_means':means,'theme_weights':weights,
                           'interpretation':'Equal-album descriptive decomposition on shared-theme support; not a causal effect or maturity score.'})
    return output


def main():
    rubric=json.loads((HERE/'annotation-rubric.json').read_text())
    raw=json.loads((RESULTS/'readings.json').read_text())
    rows=[clean(r,rubric) for r in raw['rows']]
    songs=json.loads((RESULTS/'songs.json').read_text());albums=json.loads((HERE/'albums.json').read_text())
    assert len(rows)==176
    indexed={(r['song_id'],r['provider']):r for r in rows}
    assert all((s['song_id'],p) in indexed for s in songs for p in PROVIDERS)
    byalbum=[]
    for a in albums:
        ss={s['song_id'] for s in songs if s['album_id']==a['id']}
        byalbum.append({'album_id':a['id'],'title':a['title'],'year':a['year'],'n_songs':len(ss),
                        'providers':{p:stats([r for r in rows if r['provider']==p and r['song_id'] in ss],rubric) for p in PROVIDERS}})
    agreement={}
    for field in ['theme_labels','arc_labels_valid']:
        values=[]
        for s in songs:
            x=set(indexed[(s['song_id'],'openai')][field]);y=set(indexed[(s['song_id'],'anthropic')][field])
            if x or y:values.append(len(x&y)/len(x|y))
        agreement[field]={'mean_jaccard':float(np.mean(values)),'n':len(values)}
    for flag in FLAGS:
        values=[(indexed[(s['song_id'],'openai')]['flags_valid'][flag],indexed[(s['song_id'],'anthropic')]['flags_valid'][flag]) for s in songs]
        values=[(x,y) for x,y in values if x is not None and y is not None]
        agreement[flag]={'equal':sum(x==y for x,y in values),'n':len(values),'rate':sum(x==y for x,y in values)/len(values)}
    overall={p:stats([r for r in rows if r['provider']==p],rubric) for p in PROVIDERS}
    trends=[]
    for p in PROVIDERS:
        for flag in FLAGS:
            series=[a['providers'][p]['flags'][flag]['proportion'] for a in byalbum]
            rho=float(spearmanr([a['year'] for a in byalbum],series).statistic)
            loo=[]
            for i in range(8):
                ii=[j for j in range(8) if j!=i]
                val=float(spearmanr([byalbum[j]['year'] for j in ii],[series[j] for j in ii]).statistic)
                if np.isfinite(val):loo.append(val)
            trends.append({'provider':p,'field':flag,'album_rates':series,'year_spearman':rho,'leave_one_album_out_range':[min(loo),max(loo)],'n_albums':8})
    stronger_raw=json.loads((RESULTS/'stronger-readings.json').read_text())
    stronger=[]
    for row in stronger_raw['rows']:
        rr=clean(row,rubric)
        primary=indexed[(row['song_id'],row['provider'])]
        x=set(primary['arc_labels_valid']);y=set(rr['arc_labels_valid'])
        stronger.append({'song_id':row['song_id'],'provider':row['provider'],'model':row['returned_model'],
                         'primary_model':primary['returned_model'],'arc_jaccard':len(x&y)/len(x|y) if x or y else None,
                         'primary_arc_labels':sorted(x),'stronger_arc_labels':sorted(y),
                         'primary_external_outcome':primary['parsed']['external_outcome'],'stronger_external_outcome':rr['parsed']['external_outcome']})
    report={'unit':'song, equal weight within each album; multi-label percentages need not sum to 1',
            'warning':'Labels are reader/rubric outputs with address checks, not verified truths or measures of psychological maturity.',
            'providers':overall,'albums':byalbum,'agreement':agreement,'trends_descriptive':trends,
            'decomposition':decomposition(rows,songs,rubric),'stronger_subset':stronger,
            'field_validation':{'unusable_field_count':sum(len(r['field_issues']) for r in rows),'lossless_voice_alias_count':sum('normalization' in r for r in rows)}}
    (RESULTS/'readings-normalized.json').write_text(json.dumps({'rows':rows},ensure_ascii=False,indent=2)+'\n')
    (RESULTS/'readings-analysis.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'rows':len(rows),'agreement':agreement,'field_validation':report['field_validation']},indent=2))


if __name__=='__main__':main()

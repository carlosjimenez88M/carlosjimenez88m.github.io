"""Figures about interpretable returns rather than an inferred album protagonist."""
from __future__ import annotations
import json
import textwrap
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch
import figures as f

HERE=Path(__file__).resolve().parent
RESULTS=HERE/'results'
INK=f.INK;MUTED=f.MUTED;GRID=f.GRID
COLOR={'stable':'#C59531','recontextualized':'#21847E','voice_contrast':'#7255A0','insufficient':'#A6B0BB'}
SHORT={'stable':'stable','recontextualized':'new context','voice_contrast':'voice contrast','insufficient':'insufficient'}

def load(p):return json.loads(p.read_text())

def storyboards(language='en'):
    spanish=language=='es'
    notes=load(HERE/('close-reading-notes.es.json' if spanish else 'close-reading-notes.json'))['cases']
    albums=load(HERE/'albums.json');songs={s['song_id']:s for s in load(RESULTS/'songs.json')}
    cases={c['case_id']:c for c in load(HERE/'extension-cases.json')}
    titles=['The Beatles: constancy, acknowledgment, and changed valuation','Metallica: a command returns after a challenge','Maluma: whose commitment is returning?']
    if spanish:titles=['The Beatles: constancia, reconocimiento y valoración','Metallica: el mandato vuelve después del reclamo','Maluma: ¿de quién es el compromiso que vuelve?']
    groups=[('beatles-returns',titles[0],notes[:4]),('metallica-returns',titles[1],notes[4:6]),('maluma-returns',titles[2],notes[6:])]
    for filename,title,nn in groups:
        n=len(nn);fig,ax=plt.subplots(figsize=(14.2,1.2+n*2.45));ax.set_xlim(0,1);ax.set_ylim(0,1);ax.axis('off')
        ax.text(.015,.995,title,fontsize=18,weight='bold',va='top')
        subtitle='Earlier target · relevant context · specified return. Context may be inside a target; columns are not three successive events.'
        if spanish:subtitle='Primera aparición · contexto pertinente · retorno elegido. El contexto puede estar dentro del retorno; no son tres sucesos consecutivos.'
        ax.text(.015,.955,subtitle,fontsize=8.5,color=MUTED,va='top')
        top=.88;row=.80/n
        for idx,note in enumerate(nn):
            c=cases[note['case_id']];s=songs[c['song_id']];color=f.ALBUM[s['album_id']]
            y=top-idx*row
            ax.text(.015,y,f"{s['title']}  ·  {note['mechanism']}",fontsize=11.4,weight='bold',va='top',color=color)
            cardtop=y-.036;cardh=row*.57
            for j in range(3):
                x=.018+j*.335;w=.305
                ax.add_patch(FancyBboxPatch((x,cardtop-cardh),w,cardh,boxstyle='round,pad=0.009,rounding_size=0.008',
                                           facecolor='#F5F7FA',edgecolor=GRID,linewidth=.8))
                ax.text(x+.009,cardtop-.009,note['stage_titles'][j],fontsize=10,weight='bold',va='top')
                ax.text(x+.009,cardtop-.039,textwrap.fill(note['stage_readings'][j],38),fontsize=9,va='top',linespacing=1.35)
                ax.text(x+.009,cardtop-cardh+.009,' · '.join(note['stage_ids'][j]),fontsize=7.7,color=MUTED,va='bottom')
                if j<2:ax.plot([x+w+.007,x+w+.027],[cardtop-cardh*.5]*2,color=color,lw=1.1,linestyle=':')
            ax.text(.02,cardtop-cardh-.025,textwrap.fill(note['reading'],124),fontsize=9.1,va='top',linespacing=1.25)
        fig.subplots_adjust(left=.025,right=.985,top=.99,bottom=.015)
        f.save(fig,('es/' if spanish else '')+filename+'.svg')

def profiles():
    a=load(RESULTS/'extension-v2-analysis.json');albums=load(HERE/'albums.json')
    motifs=['bond','autonomy','control','shelter','departure','memory','status','mortality']
    fig,axes=plt.subplots(1,4,figsize=(16,7.4),sharey=True)
    fig.suptitle('A shared subject can do different work',x=.07,y=.99,ha='left',fontsize=20,weight='bold')
    fig.text(.07,.94,'Song-level motif presence in the original paired readings · two providers shown, not averaged',color=MUTED,fontsize=10)
    for ax,album in zip(axes,albums):
        pp={p['provider']:p for p in a['profiles'] if p['album_id']==album['id']}
        n=pp['openai']['lyrical_tracks']
        for i,m in enumerate(motifs):
            v=[100*pp[p]['motifs'][m]['rate'] for p in ('openai','anthropic')]
            ax.plot(v,[i,i],color='#BAC5CF',lw=2,zorder=1)
            for provider,y,marker,color in [('openai',i-.1,'o','#257F83'),('anthropic',i+.1,'s','#7255A0')]:
                count=pp[provider]['motifs'][m]['n'];x=100*count/n
                ax.scatter([x],[y],s=32,marker=marker,color=color,zorder=2)
                ax.text(x+3,y,f'{count}/{n}',fontsize=7.8,va='center',color=color)
        ax.set_title(album['title'],loc='left',fontsize=11,weight='bold',color=f.ALBUM[album['id']])
        ax.set_xlim(-5,130);ax.set_xticks([0,50,100],['0%','50%','100%']);ax.set_yticks(range(8),motifs)
        ax.set_ylim(7.6,-.6);ax.grid(axis='x',color=GRID);ax.spines[['top','right','left']].set_visible(False)
        ax.set_xlabel(f"{album['artist']} · {album['year']}",fontsize=9)
    fig.legend(handles=[plt.Line2D([0],[0],marker='o',color='none',markerfacecolor='#257F83',label='OpenAI'),
                        plt.Line2D([0],[0],marker='s',color='none',markerfacecolor='#7255A0',label='Anthropic')],
               loc='lower center',bbox_to_anchor=(.5,.06),ncol=2,frameon=False)
    fig.text(.07,.02,'Fixed annotation categories, not discovered topics. Count once per song and motif; only entries with valid source addresses. Categories can overlap.',color=MUTED,fontsize=8.5)
    fig.subplots_adjust(left=.07,right=.99,top=.85,bottom=.19,wspace=.12)
    f.save(fig,'motif-comparison.svg')

def retrieval_readings():
    cases=load(HERE/'extension-cases.json');songs={s['song_id']:s for s in load(RESULTS/'songs.json')}
    rows=load(RESULTS/'extension-v2-readings.json')
    lookup={(r['case_id'],r['policy'],r['provider']):r for r in rows}
    policies=['dense_top2','endpoints','ordered_song']
    fig,ax=plt.subplots(figsize=(15.3,8.1));ax.set_xlim(-.5,5.5);ax.set_ylim(7.65,-.85)
    fig.suptitle('The target pair is fixed; the evidence changes',x=.045,y=.995,ha='left',fontsize=20,weight='bold')
    fig.text(.045,.945,'Raw relation and target-voice labels · 48 policy/provider cells, 42 distinct input conditions',color=MUTED,fontsize=9.5)
    for i,c in enumerate(cases):
        for j,policy in enumerate(policies):
            for k,p in enumerate(['openai','anthropic']):
                x=j*2+k;r=lookup[(c['case_id'],policy,p)];a=r.get('parsed') or {}
                color=COLOR.get(a.get('relation'),'#EEE');voice=a.get('voice','—')
                failed=not r.get('target_binding_valid') or not r.get('validation',{}).get('valid')
                ax.add_patch(FancyBboxPatch((x-.44,i-.37),.88,.74,boxstyle='round,pad=.01,rounding_size=.06',facecolor=color,edgecolor='#B53438' if failed else 'white',lw=2.3 if failed else 1.5))
                ax.text(x,i-.10,SHORT.get(a.get('relation'),'invalid'),ha='center',va='center',fontsize=8.5,color='white',weight='bold')
                ax.text(x,i+.15,voice+' voice',ha='center',va='center',fontsize=7.7,color='white')
                if failed:ax.text(x+.34,i-.25,'!',color='#B22222',fontsize=12,weight='bold')
        if i in [1,3,5]:ax.axhline(i+.5,color=GRID,lw=1.1)
    labels=[songs[c['song_id']]['title'] for c in cases]
    ax.set_yticks(range(8),labels,fontsize=9)
    ax.set_xticks(range(6),['OpenAI','Anthropic']*3,fontsize=9);ax.xaxis.tick_top();ax.tick_params(length=0)
    for j,name in enumerate(['Dense top 2','Selected endpoints','All retained song blocks']):
        ax.text(j*2+.5,-1.05,name,ha='center',va='bottom',fontsize=10.5,weight='bold',transform=ax.transData)
    ax.spines[:].set_visible(False)
    fig.text(.045,.025,'Red frame: source checks failed. Endpoint retention is designed in. Blocks exclude one-word lines. Input budgets differ; these are not accuracy scores.',color=MUTED,fontsize=8.7)
    fig.subplots_adjust(left=.265,right=.99,top=.83,bottom=.075)
    f.save(fig,'targeted-rag-comparison.svg')

def exposure():
    cc=load(HERE/'extension-cases.json');songs={s['song_id']:s for s in load(RESULTS/'songs.json')}
    rows=load(RESULTS/'extension-v2-readings.json')
    fig,axes=plt.subplots(4,2,figsize=(14,10.3),sharex=True)
    fig.suptitle('Recover the return, then inspect what surrounds it',x=.07,y=.99,ha='left',fontsize=19,weight='bold')
    fig.text(.07,.95,'Each dot is a supplied six-line block. Gold rings mark the selected earlier and returning passages.',color=MUTED,fontsize=9.5)
    for ax,c in zip(axes.flat,cc):
        s=songs[c['song_id']];n=len(s['block_ids'])
        for y,policy,color in [(2,'dense_top2','#5B738E'),(1,'endpoints','#D19042'),(0,'ordered_song','#21847E')]:
            row=next(r for r in rows if r['case_id']==c['case_id'] and r['policy']==policy and r['provider']=='openai')
            ax.scatter(range(1,n+1),[y]*n,s=24,color='#EBEFF4',zorder=1)
            pos=[int(x.split(':B')[1]) for x in row['exposure_ids']]
            ax.scatter(pos,[y]*len(pos),s=32,color=color,zorder=2)
            for address in (c['first'],c['return']):
                ax.scatter([int(address.split(':B')[1])],[y],s=95,facecolors='none',edgecolors='#B57821',lw=1.1,zorder=3)
        ax.set_title(s['title'],loc='left',fontsize=10,weight='bold',color=f.ALBUM[s['album_id']])
        ax.set_yticks([2,1,0],['Dense 2','Endpoints','All blocks'],fontsize=8)
        ax.set_ylim(-.45,2.5);ax.set_xlim(.5,13.5);ax.set_xticks([1,3,5,7,9,11,13]);ax.spines[:].set_visible(False);ax.tick_params(length=0)
    for ax in axes[-1]:ax.set_xlabel('Block position within the song')
    fig.text(.07,.025,'Dense retrieval retains both designated targets in 3 of 8 cases. The other policies preserve them by construction; coverage is not a literary accuracy score.',color=MUTED,fontsize=8.7)
    fig.subplots_adjust(left=.11,right=.99,top=.88,bottom=.09,hspace=.62,wspace=.27)
    f.save(fig,'return-evidence-exposure.svg')

def geometry():
    a=load(RESULTS/'extension-v2-analysis.json');cc={c['case_id']:c for c in a['cases']}
    choices=['love_uncertainty','master_address','puesto_reply'];titles=['Something','Master of Puppets',"Puesto Pa’ Ti"]
    fig,axes=plt.subplots(2,3,figsize=(14,9.8))
    fig.suptitle('A recurrence matrix can locate echoes; it cannot assign the voice',x=.06,y=.995,ha='left',fontsize=18,weight='bold')
    fig.text(.06,.95,'Block-to-block cosine in the original 1,024-dimensional space · outlined cell = the designated target pair',color=MUTED,fontsize=9.5)
    last=None
    for row,model in enumerate(['small','large']):
        for col,(case,title) in enumerate(zip(choices,titles)):
            ax=axes[row,col];g=next(x for x in a['geometry'] if x['case_id']==case and x['model']==model)
            mat=np.asarray(g['self_similarity']);n=len(mat)
            last=ax.imshow(mat,cmap='YlGnBu',vmin=0,vmax=1,origin='upper')
            first=g['block_ids'].index(cc[case]['first']);ret=g['block_ids'].index(cc[case]['return'])
            for x,y in [(first,ret),(ret,first)]:ax.add_patch(Rectangle((x-.5,y-.5),1,1,fill=False,edgecolor='#D06C34',lw=1.8))
            ticks=list(range(0,n,2)) if n>5 else list(range(n))
            ax.set_xticks(ticks,[str(i+1) for i in ticks],fontsize=8);ax.set_yticks(ticks,[str(i+1) for i in ticks],fontsize=8)
            ax.set_title(title+'\ntext-embedding-3-'+model,fontsize=10.5,weight='bold')
            ax.set_xlabel(f"Block position · target cosine {g['endpoint_cosine']:.3f}",fontsize=8.5)
            ax.set_ylabel('Block position',fontsize=8.5)
    fig.subplots_adjust(left=.06,right=.90,top=.87,bottom=.105,hspace=.42,wspace=.24)
    bar=fig.add_axes([.925,.18,.015,.62]);fig.colorbar(last,cax=bar,label='Cosine similarity')
    fig.text(.06,.025,'Each cell compares whole six-line blocks. Negation, speaker changes, and arbitrary block boundaries can all coexist with high semantic similarity.',color=MUTED,fontsize=8.7)
    f.save(fig,'return-embedding-matrices.svg')

def workflow():
    fig,ax=plt.subplots(figsize=(14,7.8));ax.set_xlim(0,1);ax.set_ylim(0,1);ax.axis('off')
    ax.text(.02,.98,'LangGraph: bind the question before interpreting the return',fontsize=19,weight='bold',va='top')
    ax.text(.02,.91,'Executed v2 workflow · every branch records its evidence addresses · generation uses a 1,000-token output cap',fontsize=10,color=MUTED)
    def box(x,y,w,h,title,body,color='#F4F7FA'):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.012,rounding_size=.015',facecolor=color,edgecolor=GRID))
        ax.text(x+.012,y+h-.022,title,fontsize=11,weight='bold',va='top')
        ax.text(x+.012,y+h-.068,body,fontsize=9,va='top',linespacing=1.4)
    def arrow(a,b):ax.annotate('',xy=b,xytext=a,arrowprops={'arrowstyle':'->','color':MUTED,'lw':1.4})
    box(.025,.64,.26,.17,'1 · Retrieve candidates','Motif description → small embedding\nTop 2 original lyric blocks\nNo annotation-card index')
    box(.37,.64,.26,.17,'2 · Apply evidence policy','Dense top 2 / selected endpoints /\nall retained song blocks\nUnequal input budgets')
    box(.715,.64,.26,.17,'3 · Bind the pair','Specify earlier and return IDs\nKeep original presentation order\nMissing target permits abstention')
    arrow((.285,.725),(.355,.725));arrow((.63,.725),(.70,.725))
    box(.715,.31,.26,.20,'4 · Interpret separately','OpenAI and Anthropic\nFunction + target-voice continuity\nContextual reason + counterreading')
    arrow((.845,.64),(.845,.525))
    box(.37,.31,.26,.20,'5 · Check the record','Schema, exposed citation addresses,\nrequired-target binding\nNo automated literary verdict')
    arrow((.715,.41),(.645,.41))
    box(.025,.31,.26,.20,'6 · Offline comparison','Same evidence across providers\nCompare relation and voice fields\nInspect disagreement in the sources')
    arrow((.37,.41),(.30,.41))
    ax.text(.03,.16,'What the graph guarantees',fontsize=11,weight='bold')
    ax.text(.03,.105,'An auditable path from question to exposed evidence to answer. Endpoint retention in two policies is a design choice.\nChronology within the fictional world, voice identity, and interpretive entailment still require critical reading.',fontsize=10,color=MUTED,linespacing=1.5)
    fig.subplots_adjust(left=.015,right=.99,top=.99,bottom=.02);f.save(fig,'targeted-langgraph-workflow.svg')

if __name__=='__main__':
    f.set_style();storyboards();storyboards('es');profiles();retrieval_readings();exposure();geometry();workflow()
    print('Rendered eight comparison figures and three Spanish reading maps.')

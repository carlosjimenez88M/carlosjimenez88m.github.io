"""Author-created bilingual diagnostic. Freeze design before requesting vectors.

prepare/analyze/figures are local. Only embed sends the 56 original sentences
through the existing USD 1 ledger. It never sends additional lyrics.
"""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE / 'results'
DESIGN = HERE / 'convergence-control-design.json'
KINDS = ['base', 'paraphrase', 'negation', 'voice', 'time', 'modality', 'unrelated']


def prepare():
    # Same referents, time, world and observation instant within a comparison.
    # Four semantic families are translated, not eight independent situations.
    templates = [
        ('stay', 'Permanecer', 'es', [
            'Elena quiere quedarse en esta ciudad este año.',
            'El deseo de Elena es permanecer en esta ciudad durante este año.',
            'Elena no quiere quedarse en esta ciudad este año.',
            'Mario quiere quedarse en esta ciudad este año.',
            'Elena quiere quedarse en esta ciudad el año próximo.',
            'Elena podría querer quedarse en esta ciudad este año.',
            'Elena prepara una sopa de verduras esta tarde.']),
        ('stay', 'Staying', 'en', [
            'Elena wants to stay in this city this year.',
            'Elena wishes to remain in this city this year.',
            'Elena does not want to stay in this city this year.',
            'Mario wants to stay in this city this year.',
            'Elena wants to stay in this city next year.',
            'Elena might want to stay in this city this year.',
            'Elena is making vegetable soup this afternoon.']),
        ('apology', 'Aceptar una disculpa', 'es', [
            'Lina acepta hoy la disculpa de Omar.',
            'La disculpa de Omar recibe hoy la aceptación de Lina.',
            'Lina no acepta hoy la disculpa de Omar.',
            'Sara acepta hoy la disculpa de Omar.',
            'Lina aceptó ayer la disculpa de Omar.',
            'Lina podría aceptar hoy la disculpa de Omar.',
            'Lina compara precios de bicicletas esta mañana.']),
        ('apology', 'Accepting an apology', 'en', [
            'Lina accepts Omar’s apology today.',
            'Today Omar’s apology is accepted by Lina.',
            'Lina does not accept Omar’s apology today.',
            'Sara accepts Omar’s apology today.',
            'Lina accepted Omar’s apology yesterday.',
            'Lina might accept Omar’s apology today.',
            'Lina is comparing bicycle prices this morning.']),
        ('permission', 'Permitir la salida', 'es', [
            'El guardia permite a Mira salir de la sala esta noche.',
            'Esta noche Mira tiene permiso del guardia para abandonar la sala.',
            'El guardia no permite a Mira salir de la sala esta noche.',
            'La directora permite a Mira salir de la sala esta noche.',
            'El guardia permitió a Mira salir de la sala anoche.',
            'El guardia podría permitir a Mira salir de la sala esta noche.',
            'El guardia aprende a cultivar tomates en su jardín.']),
        ('permission', 'Permission to leave', 'en', [
            'The guard allows Mira to leave the room tonight.',
            'Tonight Mira has the guard’s permission to exit the room.',
            'The guard does not allow Mira to leave the room tonight.',
            'The director allows Mira to leave the room tonight.',
            'The guard allowed Mira to leave the room last night.',
            'The guard might allow Mira to leave the room tonight.',
            'The guard is learning to grow tomatoes in his garden.']),
        ('return', 'Volver al pueblo', 'es', [
            'El grupo volverá al pueblo el próximo verano.',
            'El verano que viene el grupo regresará al pueblo.',
            'El grupo no volverá al pueblo el próximo verano.',
            'La familia volverá al pueblo el próximo verano.',
            'El grupo volvió al pueblo el verano pasado.',
            'El grupo podría volver al pueblo el próximo verano.',
            'El grupo practica cálculos de geometría en la escuela.']),
        ('return', 'Returning to town', 'en', [
            'The group will return to the town next summer.',
            'Next summer the group will go back to the town.',
            'The group will not return to the town next summer.',
            'The family will return to the town next summer.',
            'The group returned to the town last summer.',
            'The group might return to the town next summer.',
            'The group is practicing geometry calculations at school.']),
    ]
    data = {
        'status': 'authored diagnostic; not an independent benchmark',
        'design_version': 2,
        'hypothesis_before_vectors': 'Topical proximity need not distinguish a paraphrase from negation, changed agent, time or modality.',
        'unit': 'four original semantic families, each translated into English and Spanish',
        'assumption': 'Read each pair at the same observation instant, with fixed referents and world; time variants explicitly change the reference time. Substituted participants are distinct entities, including group/family and guard/director.',
        'relations': {
            'paraphrase': 'author-intended same proposition',
            'negation': 'author-intended incompatible proposition at the same scope',
            'voice': 'changed participant, compatible separate proposition; no agreement between people is established',
            'time': 'different reference time, not contradiction',
            'modality': 'possibility replaces assertion; compatible but different commitment',
            'unrelated': 'different topic; same named participant may remain',
        },
        'metric_before_vectors': 'For each encoder report all base-to-variant cosines, and paired margin cosine(base,paraphrase)-cosine(base,negation). Negative margin is a ranking reversal for this constructed diagnostic, not a general accuracy estimate.',
        'limits': ['8 language templates share 4 semantic families; do not treat 8 as independent trials.',
                   'Negation minimally edits words while paraphrases edit more; lexical overlap is a designed confound to expose, not controlled away.',
                   'No threshold is fitted, no significance test, no model winner, no NLI classifier is evaluated.',
                   'Changed voice here means participant identity, not evidence of a change in the lyric narrator.',
                   'No song lyrics or model-generated labels appear in this control.'],
        'templates': [dict(id=f'{family}_{language}', family=family, label=label,
                           language=language, texts=dict(zip(KINDS, texts)))
                      for family,label,language,texts in templates],
    }
    if DESIGN.exists():
        assert json.loads(DESIGN.read_text()) == data, 'Design is frozen; increment version instead of overwriting.'
    else:
        DESIGN.write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n')
    print('Frozen design:', len(templates), 'templates;', sum(len(t[3]) for t in templates), 'original sentences')


def embed():
    import api
    data = json.loads(DESIGN.read_text())
    texts = [t['texts'][k] for t in data['templates'] for k in KINDS]
    report = {'design_sha256': hashlib.sha256(DESIGN.read_bytes()).hexdigest(), 'models': []}
    for size in ['small', 'large']:
        result = api.embed(texts, 'text-embedding-3-'+size, 'convergence-control-v2-original-sentences')
        vectors = np.asarray(result['vectors'], dtype=np.float64)
        assert vectors.shape == (56,1024)
        np.savez_compressed(api.PRIVATE/f'convergence-control-{size}.npz', vectors=vectors)
        report['models'].append({k: result[k] for k in ['model','usage','cost','request_id']})
    report['ledger'] = api.summary()
    (RESULTS/'convergence-control-receipts.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


def analyze():
    import api
    data = json.loads(DESIGN.read_text())
    receipts = json.loads((RESULTS/'convergence-control-receipts.json').read_text())
    assert receipts['design_sha256'] == hashlib.sha256(DESIGN.read_bytes()).hexdigest()
    rows = []
    for size in ['small','large']:
        v = np.load(api.PRIVATE/f'convergence-control-{size}.npz')['vectors']
        assert np.isfinite(v).all() and np.all(np.linalg.norm(v,axis=1)>0)
        v = v / np.linalg.norm(v, axis=1,keepdims=True)
        for i,t in enumerate(data['templates']):
            group = v[i*len(KINDS):(i+1)*len(KINDS)]
            cos = {kind:float(np.sum(group[0]*group[j])) for j,kind in enumerate(KINDS) if j}
            assert all(np.isfinite(c) and -1.000001 <= c <= 1.000001 for c in cos.values())
            rows.append(dict(template_id=t['id'], family=t['family'], language=t['language'],
                             model=size, cosines=cos, paraphrase_minus_negation=cos['paraphrase']-cos['negation']))
    report = {'status':'small author-created calibration, not a corpus benchmark',
              'design_sha256':receipts['design_sha256'], 'rows':rows,
              'summary':{size:{'negative_margin_templates':sum(r['paraphrase_minus_negation']<0 for r in rows if r['model']==size),
                               'templates':8,
                               'mean_margin':float(np.mean([r['paraphrase_minus_negation'] for r in rows if r['model']==size]))}
                         for size in ['small','large']},
              'limits':data['limits'], 'receipts':receipts}
    (RESULTS/'convergence-control-analysis.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(report['summary'], indent=2))


def figures():
    from figures import set_style,save,INK,MUTED,GRID
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    set_style()
    a=json.loads((RESULTS/'convergence-control-analysis.json').read_text())
    design=json.loads(DESIGN.read_text())
    fig,axes=plt.subplots(1,2,figsize=(13.4,7.4),sharey=True)
    labels=[t['label']+' · '+t['language'].upper() for t in design['templates']]
    for ax,model in zip(axes,['small','large']):
        rows=[r for r in a['rows'] if r['model']==model]
        for i,r in enumerate(rows):
            p=r['cosines']['paraphrase'];n=r['cosines']['negation']
            ax.plot([p,n],[i,i],color=GRID,lw=3,zorder=1)
            ax.scatter(p,i,c='#237b76',s=60,zorder=3)
            ax.scatter(n,i,c='#bb4a5b',s=65,marker='x',lw=2,zorder=4)
            ax.text(1.05,i, f'{p-n:+.3f}',ha='left',va='center',fontsize=9,color=INK,
                    transform=ax.get_yaxis_transform(),clip_on=False)
        ax.set(xlim=(.45,1.0),xticks=[.5,.6,.7,.8,.9],yticks=list(range(8)),yticklabels=labels,
               xlabel='Coseno con la afirmación de partida',title='text-embedding-3-'+model)
        ax.set_ylim(7.6,-.65)
        ax.grid(axis='x',color=GRID)
        ax.spines[['top','right','left']].set_visible(False)
        ax.tick_params(axis='y',length=0)
        ax.text(1.05,-.52,'Margen',ha='left',va='bottom',fontsize=8,color=MUTED,
                transform=ax.get_yaxis_transform(),clip_on=False)
    fig.suptitle('Parecerse más no equivale a decir lo mismo',x=.025,y=.98,ha='left',fontsize=20,weight='bold')
    fig.text(.025,.91,'Control escrito para el estudio: cuatro situaciones, cada una en español e inglés; 1.024 dimensiones.',color=MUTED,fontsize=10)
    fig.legend(handles=[Line2D([],[],color='#237b76',marker='o',ls='',label='Paráfrasis de la afirmación'),
                        Line2D([],[],color='#bb4a5b',marker='x',ls='',label='Negación de la afirmación')],
               loc='upper center',bbox_to_anchor=(.57,.89),frameon=False,ncol=2)
    fig.text(.025,.035,'Un margen negativo indica que la negación quedó más cerca que la paráfrasis. No se ajustó ningún umbral.\nLa negación conserva más palabras: esta prueba expone ese contraste, no lo elimina. No son ocho ensayos independientes.',fontsize=9,color=MUTED,linespacing=1.6)
    fig.subplots_adjust(left=.24,right=.90,top=.77,bottom=.17,wspace=.32)
    save(fig,'convergence-controlled-negation.svg')


if __name__ == '__main__':
    globals()[sys.argv[1]]()

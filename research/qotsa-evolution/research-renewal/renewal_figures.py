#!/usr/bin/env python3
"""Scientific figures for the source-anchored context experiment.

Only complete saved inputs are plotted. Missing experiments produce no sample
data or placeholder figure. Textual schemas are editorial summaries of source
reviews; numerical plots retain every declared case and prototype family.
"""
from __future__ import annotations

from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
OUT = HERE / 'figures'
QA = Path('/private/tmp/qotsa-renewal-qa')
os.environ.setdefault('MPLCONFIGDIR', str(QA / 'matplotlib-cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch, Circle, Rectangle, FancyArrowPatch
from matplotlib.transforms import Bbox

PAPER = '#fbfaf6'
INK = '#25383e'
MUTED = '#61747b'
GRID = '#d6dfdb'
TEAL = '#147c77'
RUST = '#9a6039'
BLUE = '#467e9b'
PURPLE = '#7865a8'
LIGHT = '#edf2ee'
COLORS = {'small': BLUE, 'large': PURPLE, 'e5': TEAL, 'tfidf': '#77796f', 'tfidf_unigram': '#a49c8f'}
MODEL_NAMES = {'small': 'OpenAI small', 'large': 'OpenAI large', 'e5': 'E5 instruct',
               'tfidf': 'TF–IDF 1–2', 'tfidf_unigram': 'TF–IDF 1'}
MEASURE = RendererAgg(1600, 1600, 72)
CAPTIONS = []
SOURCES = set()
LAYOUT_CHECKS = []

plt.rcParams.update({'font.family': 'DejaVu Sans', 'svg.fonttype': 'none',
                     'figure.facecolor': PAPER, 'axes.facecolor': PAPER,
                     'text.color': INK, 'axes.labelcolor': MUTED})


def load(path):
    path = Path(path)
    SOURCES.add(path)
    return json.loads(path.read_text())


@lru_cache(maxsize=20000)
def measured(text, font, weight):
    return MEASURE.get_text_width_height_descent(text, FontProperties(family='DejaVu Sans', size=font, weight=weight), ismath=False)[0]


def wrap(text, width, font=14, weight='normal'):
    lines = []
    for block in str(text).split('\n'):
        line = ''
        for word in block.split():
            candidate = (line + ' ' + word).strip()
            if line and measured(candidate, font, weight) > width:
                lines.append(line); line = word
            else:
                line = candidate
        lines.append(line)
    return '\n'.join(lines)


def text(ops, x, y, value, width, *, font=14, weight='normal', color=INK, gap=0):
    # Leave a small typesetting reserve for fallback-font differences in SVG
    # viewers, while keeping the intended scientific values unchanged.
    value = wrap(value, width*.96, font, weight)
    ops.append({'kind': 'text', 'x': x, 'y': y, 'value': value, 'font': font, 'weight': weight, 'color': color, 'allocated_width': width})
    return y + len(value.splitlines()) * font * 1.35 + gap


def box(ops, x, y, width, height, face=LIGHT, edge=GRID):
    item = {'kind': 'box', 'x': x, 'y': y, 'width': width, 'height': height, 'face': face, 'edge': edge}
    ops.append(item)
    return item


def line(ops, x0, y0, x1, y1, color=GRID, width=1, dashed=False):
    ops.append({'kind': 'line', 'x0': x0, 'y0': y0, 'x1': x1, 'y1': y1, 'color': color, 'width': width, 'dashed': dashed})


def dot(ops, x, y, color, *, radius=4, filled=True, square=False):
    ops.append({'kind': 'dot', 'x': x, 'y': y, 'color': color, 'radius': radius, 'filled': filled, 'square': square})


def save(ops, width, height, name, title, caption, *, mobile=False):
    OUT.mkdir(parents=True, exist_ok=True); QA.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(width / 72, height / 72))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, width); ax.set_ylim(height, 0); ax.axis('off')
    text_artists=[]
    for item in ops:
        k = item['kind']
        if k == 'text':
            artist=ax.text(item['x'], item['y'], item['value'], fontsize=item['font'], fontweight=item['weight'],
                           color=item['color'], va='top', linespacing=1.35, zorder=5)
            text_artists.append((item,artist))
        elif k == 'box':
            ax.add_patch(FancyBboxPatch((item['x'], item['y']), item['width'], item['height'],
                         boxstyle='round,pad=0,rounding_size=6', facecolor=item['face'], edgecolor=item['edge'], linewidth=1, zorder=1))
        elif k == 'line':
            ax.plot([item['x0'], item['x1']], [item['y0'], item['y1']], color=item['color'],
                    linewidth=item['width'], linestyle=(0, (3, 3)) if item['dashed'] else '-', zorder=2)
        elif k == 'dot':
            r = item['radius']
            patch = Rectangle((item['x']-r, item['y']-r), 2*r, 2*r, facecolor=item['color'] if item['filled'] else PAPER,
                              edgecolor=item['color'], linewidth=1.4) if item['square'] else Circle((item['x'], item['y']), r,
                              facecolor=item['color'] if item['filled'] else PAPER, edgecolor=item['color'], linewidth=1.4)
            ax.add_patch(patch)
        elif k == 'arrow':
            ax.add_patch(FancyArrowPatch((item['x0'], item['y0']), (item['x1'], item['y1']), arrowstyle='-|>',
                                        mutation_scale=12, linewidth=1.4, color=item['color'], zorder=3))
        else:
            raise ValueError(k)
    fig.canvas.draw();renderer=fig.canvas.get_renderer();scale=fig.dpi/72
    for item,artist in text_artists:
        bbox=artist.get_window_extent(renderer)
        assert bbox.width/scale<=item['allocated_width']+1.5,(name,'text_width',item['value'])
        assert bbox.x0>=-1 and bbox.x1<=width*scale+1,(name,'horizontal_canvas',item['value'])
        assert bbox.y0>=-1 and bbox.y1<=height*scale+1,(name,'vertical_canvas',item['value'])
    LAYOUT_CHECKS.append({'figure':name+'.svg','text_objects_checked':len(text_artists),'overflow':0})
    svg_path = OUT / (name + '.svg')
    fig.savefig(svg_path, facecolor=PAPER)
    # Browser hosts may not have matplotlib's bundled font. Keep selectable
    # text while supplying a real sans-serif fallback rather than Times.
    svg_path.write_text(svg_path.read_text().replace(
        "font-family: 'DejaVu Sans'", "font-family: 'DejaVu Sans', Arial, Helvetica, sans-serif"))
    fig.savefig(QA / (name + '.png'), facecolor=PAPER, dpi=110)
    if mobile:
        dpi = 400 / (width / 72)
        fig.savefig(QA / (name + '-400.png'), facecolor=PAPER, dpi=dpi)
        if height > 1400:
            span = 1000
            fig.savefig(QA / (name + '-400-top.png'), facecolor=PAPER, dpi=dpi,
                        bbox_inches=Bbox.from_bounds(0, (height-span)/72, width/72, span/72))
            fig.savefig(QA / (name + '-400-bottom.png'), facecolor=PAPER, dpi=dpi,
                        bbox_inches=Bbox.from_bounds(0, 0, width/72, span/72))
    plt.close(fig)
    CAPTIONS.append({'file': name + '.svg', 'title_es': title, 'caption_es': caption, 'mobile': mobile})


def catalogue():
    return {s['song_id']: s for s in load(BASE / 'results/songs.json')}


def narrative_types():
    review = load(HERE / 'narrative-anchor-review.es.json')
    songs = catalogue()
    rows = review['cases'][:3]
    names = {'CP01': 'Revaloración por superposición', 'CP02': 'Cambio de relación figurada', 'CP03': 'Cambio de posesor y función'}
    title = 'Un motivo puede volver de maneras distintas'
    caption = ('Lecturas de anclajes fijadas antes de consultar los nuevos vectores. Las flechas siguen orden de exposición, '
               'sin convertir la imagen en un hecho literal. En la fuente coexisten acceso bloqueado y ahogo; las naves '
               'intensifican una relación; la fortaleza cambia de posesor. La persistencia es otra posibilidad, no un arco incompleto.')
    for mobile in (False, True):
        width = 360 if mobile else 1152
        pad = 17 if mobile else 30
        ops = []; y = text(ops, pad, 22, title, width-2*pad, font=21 if mobile else 27, weight='bold', gap=12)
        y = text(ops, pad, y, 'La pregunta es qué relación cambia, no solo qué palabra se repite.', width-2*pad,
                 font=13.5 if mobile else 15, color=MUTED, gap=22)
        for row in rows:
            song = songs[row['song_id']]
            y = text(ops, pad, y, song['title'] + ' · ' + str(song['year']), width-2*pad,
                     font=15 if mobile else 18, weight='bold', color=TEAL, gap=7)
            y = text(ops, pad, y, names[row['case_id']], width-2*pad,
                     font=13 if mobile else 14, color=RUST, gap=12)
            if mobile:
                for label, reading, address in [('Primer anclaje', row['early_reading_es'], row['early_anchor_id']),
                                                 ('Retorno', row['late_reading_es'], row['late_anchor_id'])]:
                    start = y; panel = box(ops, pad, y, width-2*pad, 1)
                    y = text(ops, pad+12, y+12, label, width-2*pad-24, font=12, weight='bold', color=MUTED, gap=7)
                    y = text(ops, pad+12, y, reading, width-2*pad-24, font=14, gap=8)
                    y = text(ops, pad+12, y, address, width-2*pad-24, font=9.5, color=MUTED, gap=12)
                    panel['height'] = y-start; y += 10
            else:
                col = (width-2*pad-60)/2; start = y; ends = []
                panels = []
                for index, (label, reading, address) in enumerate([('Primer anclaje',row['early_reading_es'],row['early_anchor_id']),
                                                                  ('Retorno',row['late_reading_es'],row['late_anchor_id'])]):
                    x = pad + index*(col+60); panel = box(ops, x, start, col, 1); panels.append(panel)
                    z = text(ops,x+14,start+13,label,col-28,font=12,weight='bold',color=MUTED,gap=8)
                    z = text(ops,x+14,z,reading,col-28,font=15,gap=10)
                    z = text(ops,x+14,z,address,col-28,font=10,color=MUTED,gap=13);ends.append(z)
                end=max(ends)
                for panel in panels:panel['height']=end-start
                ops.append({'kind':'arrow','x0':pad+col+12,'y0':(start+end)/2,'x1':pad+col+48,'y1':(start+end)/2,'color':RUST})
                y=end+12
            y = text(ops,pad,y,row['limits_es'],width-2*pad,font=11.5 if mobile else 12.5,color=MUTED,gap=26)
        y=text(ops,pad,y,'Cuando la función se sostiene',width-2*pad,font=16 if mobile else 18,weight='bold',gap=10)
        for row in review['cases'][3:]:
            song=songs[row['song_id']]
            y=text(ops,pad,y,song['title']+': '+row['early_reading_es'],width-2*pad,font=13 if mobile else 14,gap=9)
        y=text(ops,pad,y+8,caption,width-2*pad,font=10.2 if mobile else 11,color=MUTED,gap=20)
        save(ops,width,y,'renewal-narrative-types'+('-mobile' if mobile else ''),title,caption,mobile=mobile)


def controls():
    results=load(BASE/'control-results.json')['results']
    source=load(BASE/'semantic-controls.json')
    assert len(source['controls'])==12
    by_short={('small' if '3-small' in r['encoder'] else 'large' if '3-large' in r['encoder'] else 'tfidf'):r for r in results}
    assert {k:v['preference_count'] for k,v in by_short.items()}=={'small':9,'large':7,'tfidf':3}
    ids=[c['id'] for c in source['controls']]
    indexed={k:{r['test_id']:r for r in v['rows']} for k,v in by_short.items()}
    labels=['Negación · promesa','Negación · cuantificador','Roles · persuasión','Roles · acusación',
            'Tiempo · ayer / mañana','Tiempo · fecha','Modalidad · contenido','Modalidad · causa',
            'Cumplimiento · devolver','Cumplimiento · pago','Valoración · soledad','Valoración · calles']
    title='Parecerse no basta para conservar una afirmación'
    caption=('Doce tripletas originales, fijadas antes de su ejecución y ajenas a QOTSA. El margen es coseno con la paráfrasis '
             'que conserva la afirmación menos coseno con una alternativa que modifica roles, modalidad, tiempo, cumplimiento '
             'o valoración. Positivo favorece la conservación en ese caso; no es una tasa general de comprensión narrativa. '
             'La alternativa modificada conserva deliberadamente mucho léxico. TF–IDF es una referencia léxica.')
    for mobile in (False,True):
        width=360 if mobile else 1152;pad=17 if mobile else 30;ops=[]
        y=text(ops,pad,22,title,width-2*pad,font=21 if mobile else 27,weight='bold',gap=13)
        y=text(ops,pad,y,'Margen = similitud con conservación − similitud con alteración',width-2*pad,font=13 if mobile else 15,color=MUTED,gap=16)
        if mobile:
            for label,name in [('small','Small'),('large','Large'),('tfidf','TF–IDF')]:
                i=['small','large','tfidf'].index(label);x=pad+i*(width-2*pad)/3
                text(ops,x,y,name,100,font=12.2,color=COLORS[label],gap=0)
                text(ops,x,y+22,str(by_short[label]['preference_count'])+'/12',100,font=22,weight='bold',color=COLORS[label])
            y+=65
            for sid,label in zip(ids,labels):
                start=y;panel=box(ops,pad,y,width-2*pad,1)
                y=text(ops,pad+10,y+10,label,width-2*pad-20,font=13.3,weight='bold',gap=9)
                for i,k in enumerate(('small','large','tfidf')):
                    x=pad+10+i*(width-2*pad-20)/3;value=indexed[k][sid]['margin']
                    text(ops,x,y,MODEL_NAMES[k].replace('OpenAI ','').replace(' 1–2',''),95,font=10,color=MUTED)
                    text(ops,x,y+15,f'{value:+.3f}',95,font=15,weight='bold',color=TEAL if value>0 else RUST)
                y+=42;panel['height']=y-start;y+=8
        else:
            for i,k in enumerate(('small','large','tfidf')):
                x=pad+i*365
                y0=y;text(ops,x,y0,MODEL_NAMES[k]+': '+str(by_short[k]['preference_count'])+'/12',340,font=18,weight='bold',color=COLORS[k])
            y+=54
            left=440;cw=490;lo=-.13;hi=.15
            px=lambda v:left+(v-lo)/(hi-lo)*cw
            text(ops,pad,y,'Transformación construida',340,font=13,weight='bold',color=MUTED)
            text(ops,980,y,'TF–IDF',130,font=13,weight='bold',color=MUTED)
            y+=38;top=y-15;bottom=y+len(ids)*34-12
            for tick in (-.1,-.05,0,.05,.1,.15):
                line(ops,px(tick),top,px(tick),bottom,color=INK if tick==0 else GRID,width=1.2 if tick==0 else .7)
                text(ops,px(tick)-20,bottom+11,f'{tick:+.2f}',45,font=10,color=MUTED)
            for sid,label in zip(ids,labels):
                text(ops,pad,y-7,label,380,font=14)
                a=indexed['small'][sid]['margin'];b=indexed['large'][sid]['margin']
                line(ops,px(a),y-2,px(b),y+5,color=GRID,width=1.6)
                dot(ops,px(a),y-2,BLUE,radius=4.2)
                dot(ops,px(b),y+5,PURPLE,radius=4.2,square=True)
                value=indexed['tfidf'][sid]['margin']
                text(ops,980,y-7,f'{value:+.3f}',110,font=14,color=TEAL if value>0 else RUST)
                y+=34
            y+=40
            dot(ops,440,y,BLUE);text(ops,452,y-7,'small',100,font=11,color=BLUE)
            dot(ops,550,y,PURPLE,square=True);text(ops,562,y-7,'large',100,font=11,color=PURPLE)
            y+=28
        y=text(ops,pad,y+12,caption,width-2*pad,font=10.2 if mobile else 11.5,color=MUTED,gap=20)
        save(ops,width,y,'renewal-controls'+('-mobile' if mobile else ''),title,caption,mobile=mobile)


def probe_lookup(data):
    design_path=HERE/'context-probe-design.json'
    load(design_path)
    assert data['design_sha256']==hashlib.sha256(design_path.read_bytes()).hexdigest()
    for family in ('A','B'):
        path=HERE/('prototype-set-'+family.lower()+'.json');load(path)
        assert data['prototype_sha256'][family]==hashlib.sha256(path.read_bytes()).hexdigest()
    rows=data['rows']
    lookup={(r['case_id'],r['encoder'],r['prototype_set'],int(r['window'])):r for r in rows}
    assert len(lookup)==len(rows)
    expected={(c,m,s,w) for c in ('CP01','CP02','CP03','CP04','CP05','CP06')
              for m in ('small','large','e5','tfidf','tfidf_unigram') for s in ('A','B') for w in (0,1,3,6)}
    assert set(lookup)==expected
    return lookup


def context_affinities(data):
    lookup=probe_lookup(data);review=load(HERE/'narrative-anchor-review.es.json');songs=catalogue()
    title='Qué conserva el contexto cuando la imagen vuelve'
    caption=('Contextos de seis líneas, el máximo fijado en el diseño, para los tres cambios seleccionados. '
             'Cada segmento une las dos redacciones contrastadas del mismo marco; no es un intervalo estadístico. '
             'Se muestran los cosenos con ambos marcos, porque estos pueden coexistir. Círculos vacíos: primer anclaje; '
             'llenos: retorno. Los colores son marcos funcionales, no emociones. Las escalas se leen dentro de cada encoder; '
             'el coseno no es una probabilidad. La figura de escalera conserva también las ventanas de una y tres líneas y las persistencias.')
    models=('small','large','e5','tfidf')
    values=[r[endpoint]['cos_'+function] for r in data['rows']
            if r['encoder'] in models and r['window']==6 and r['case_id'] in ('CP01','CP02','CP03')
            for endpoint in ('early','late') for function in ('A','B')]
    lower=min(0,math.floor(min(values)*10)/10)
    upper=min(1,max(.5,math.ceil(max(values)*10)/10))
    ticks=[v/10 for v in range(round(lower*10),round(upper*10)+1) if v%2==0 or v in (round(lower*10),round(upper*10))]
    names={'CP01':('Acceso bloqueado a renovación','Daño colectivo junto al deseo'),
           'CP02':('Paso sin encuentro','Colisión figurada'),
           'CP03':('Defensa de otro / encierro','Refugio propio ofrecido')}
    for mobile in (False,True):
        width=360 if mobile else 1296;pad=17 if mobile else 30;ops=[]
        y=text(ops,pad,22,title,width-2*pad,font=21 if mobile else 27,weight='bold',gap=12)
        y=text(ops,pad,y,'Afinidad con dos funciones bajo dos maneras de describirlas.',width-2*pad,
               font=13.5 if mobile else 15,color=MUTED,gap=15)
        y=text(ops,pad,y,'Vacío = primer anclaje · lleno = retorno · segmento = redacciones I y II',width-2*pad,
               font=11.2 if mobile else 12.5,color=MUTED,gap=24)
        start=y;endpoints=[]
        for i,case in enumerate(review['cases'][:3]):
            x=pad if mobile else pad+i*(width-2*pad)/3
            col=width-2*pad if mobile else (width-2*pad)/3-22
            z=y if mobile else start
            song=songs[case['song_id']]
            z=text(ops,x,z,song['title'],col,font=17 if mobile else 18,weight='bold',gap=8)
            for j,key in enumerate(('A','B')):
                z=text(ops,x,z,('Marco 1: ' if j==0 else 'Marco 2: ')+names[case['case_id']][j],col,
                       font=12.5 if mobile else 13,color=BLUE if j==0 else RUST,gap=7)
            z+=10
            plot_left=x+24;plot_width=col-42
            for model in models:
                z=text(ops,x,z,MODEL_NAMES[model],col,font=12.5,weight='bold',color=COLORS[model],gap=12)
                top=z
                for tick in ticks:
                    xx=plot_left+(tick-lower)/(upper-lower)*plot_width
                    line(ops,xx,top-2,xx,top+47,color=GRID,width=.7)
                for function,color,dy in [('A',BLUE,0),('B',RUST,28)]:
                    for endpoint,filled,jitter in [('early',False,0),('late',True,10)]:
                        values=[lookup[(case['case_id'],model,s,6)][endpoint]['cos_'+function] for s in ('A','B')]
                        assert all(-1<=v<=1 for v in values)
                        yy=top+dy+jitter
                        xx=[plot_left+(v-lower)/(upper-lower)*plot_width for v in values]
                        line(ops,min(xx),yy,max(xx),yy,color=color,width=1.8)
                        for value in xx:dot(ops,value,yy,color,radius=3.1,filled=filled)
                z=top+59
                for tick in ticks:text(ops,plot_left+(tick-lower)/(upper-lower)*plot_width-8,z,f'{tick:.1f}',30,font=9,color=MUTED)
                z+=27
            z=text(ops,x,z,'Seis líneas alrededor de cada anclaje. '+case['early_anchor_id']+' → '+case['late_anchor_id'],col,
                   font=9.5,color=MUTED,gap=10)
            if case['case_id']=='CP01':
                z=text(ops,x,z,'El retorno conserva los dos marcos en su contexto. Cercanía a ambos no obliga a diagnosticar un error.',col,
                       font=11.2,color=MUTED,gap=10)
            endpoints.append(z)
            if mobile:y=z+26
        y=(max(endpoints) if not mobile else y)+10
        y=text(ops,pad,y,caption,width-2*pad,font=10.2 if mobile else 11.5,color=MUTED,gap=20)
        save(ops,width,y,'renewal-context-affinities'+('-mobile' if mobile else ''),title,caption,mobile=mobile)


def context_ladder(data):
    lookup=probe_lookup(data);review=load(HERE/'narrative-anchor-review.es.json');songs=catalogue()
    title='Cómo cambia la afinidad al ampliar el contexto'
    caption=('Todos los seis casos, ventanas de 1, 3 y 6 líneas y ambas redacciones de prototipos. '
             'Margen = coseno con marco 2 menos coseno con marco 1. Azul: primer anclaje; naranja: retorno. '
             'Trazo continuo y discontinuo: redacciones contrastadas I y II. Cero es igualdad de afinidades, '
             'no frontera de verdad ni de madurez. Un margen positivo no excluye el marco 1. Las persistencias '
             'se refieren a una función acotada y no requieren invariancia de vectores. La ventana 0 idéntica '
             'se conserva en resultados, sin convertir su identidad construida en descubrimiento.')
    models=('small','large','e5','tfidf')
    all_values=[r[e]['margin_B_minus_A'] for r in data['rows'] if r['encoder'] in models and r['window']>0 for e in ('early','late')]
    low=math.floor((min(all_values)-.015)*10)/10;high=math.ceil((max(all_values)+.015)*10)/10
    low=min(low,-.05);high=max(high,.05)
    for mobile in (False,True):
        width=360 if mobile else 1296;pad=17 if mobile else 30;ops=[]
        y=text(ops,pad,22,title,width-2*pad,font=21 if mobile else 27,weight='bold',gap=12)
        y=text(ops,pad,y,'El dibujo conserva las direcciones y las vueltas atrás. No elige la ventana más favorable.',width-2*pad,
               font=13 if mobile else 15,color=MUTED,gap=17)
        y=text(ops,pad,y,'Azul: primer anclaje · naranja: retorno · línea discontinua: segunda redacción',width-2*pad,
               font=11 if mobile else 12.5,color=MUTED,gap=22)
        if not mobile:
            label_w=200;pw=(width-2*pad-label_w)/len(models)
            for j,model in enumerate(models):text(ops,pad+label_w+j*pw,y,MODEL_NAMES[model],pw-10,font=13.5,weight='bold',color=COLORS[model])
            y+=35
        for case in review['cases']:
            song=songs[case['song_id']]
            if mobile:
                y=text(ops,pad,y,song['title'],width-2*pad,font=16,weight='bold',gap=8)
                y=text(ops,pad,y,'Cambio de foco' if case['case_id'] in ('CP01','CP02','CP03') else 'Persistencia acotada',width-2*pad,font=11,color=MUTED,gap=15)
            else:
                text(ops,pad,y+8,song['title'],label_w-18,font=14,weight='bold')
                text(ops,pad,y+64,'Cambio' if case['case_id'] in ('CP01','CP02','CP03') else 'Persistencia',label_w-18,font=11,color=MUTED)
            base=y
            for j,model in enumerate(models):
                x=pad if mobile else pad+label_w+j*pw
                if mobile:
                    y=text(ops,pad,y,MODEL_NAMES[model],width-2*pad,font=12.5,weight='bold',color=COLORS[model],gap=8)
                    chart_top=y
                    chart_left=pad+35;chart_width=width-2*pad-50;chart_height=115
                else:
                    chart_top=base+6;chart_left=x+31;chart_width=pw-48;chart_height=100
                py=lambda value:chart_top+(high-value)/(high-low)*chart_height
                px=lambda index:chart_left+index*chart_width/2
                for value in (low,0,high):
                    line(ops,chart_left,py(value),chart_left+chart_width,py(value),color=INK if value==0 else GRID,width=.9 if value==0 else .6)
                    if mobile or j==0:text(ops,chart_left-30,py(value)-5,f'{value:+.1f}',27,font=9,color=MUTED)
                for endpoint,color in [('early',BLUE),('late',RUST)]:
                    for s in ('A','B'):
                        values=[lookup[(case['case_id'],model,s,w)][endpoint]['margin_B_minus_A'] for w in (1,3,6)]
                        for k in range(2):line(ops,px(k),py(values[k]),px(k+1),py(values[k+1]),color=color,width=1.3,dashed=s=='B')
                        for k,value in enumerate(values):dot(ops,px(k),py(value),color,radius=2.8,filled=s=='A')
                for k,w in enumerate((1,3,6)):text(ops,px(k)-5,chart_top+chart_height+8,str(w),20,font=10,color=MUTED)
                if mobile:y=chart_top+chart_height+33
            y=(y+20 if mobile else base+chart_height+42)
        y=text(ops,pad,y+10,caption,width-2*pad,font=10.2 if mobile else 11.5,color=MUTED,gap=20)
        save(ops,width,y,'renewal-context-ladder'+('-mobile' if mobile else ''),title,caption,mobile=mobile)


def window_paradox(data):
    lookup=probe_lookup(data)
    descriptions={family:next(c for c in load(HERE/('prototype-set-'+family.lower()+'.json'))['cases'] if c['case_id']=='CP02')['prototypes'] for family in ('A','B')}
    title='Más contexto puede devolver el parecido hacia la distancia'
    caption=('Caso fijado CP02, I Sat by the Ocean. El margen es coseno con el perfil de colisión menos coseno con el perfil '
             'de paso sin encuentro. Azul: primer anclaje; naranja: retorno. Trazo continuo y discontinuo: redacciones I y II. '
             'Las ventanas contienen 1, 3 o 6 líneas no vacías y se ajustan al borde de la letra. La ampliación tardía conserva '
             'dos retornos del paso distante junto a una colisión. Que el ranking cambie no prueba información ausente, '
             'ni convierte esos marcos coexistentes en alternativas literarias exclusivas. Redacción I: juego A del protocolo; II: juego B.')
    for mobile in (False,True):
        width=360 if mobile else 1152;pad=17 if mobile else 30;ops=[]
        y=text(ops,pad,22,title,width-2*pad,font=21 if mobile else 27,weight='bold',gap=12)
        y=text(ops,pad,y,'I Sat by the Ocean · el retorno no borra el marco anterior.',width-2*pad,
               font=13.5 if mobile else 15,color=MUTED,gap=18)
        start=y;panel=box(ops,pad,y,width-2*pad,1)
        y=text(ops,pad+13,y+12,'Una línea: colisión. Seis líneas: paso distante, repetido dos veces, y colisión.',width-2*pad-26,
               font=14 if mobile else 17,weight='bold',gap=9)
        y=text(ops,pad+13,y,'Primer anclaje: Q2013T02L012. Retorno: Q2013T02L032. Ventana tardía de seis líneas: L026–L030 y L032.',
               width-2*pad-26,font=10.5 if mobile else 12,color=MUTED,gap=13);panel['height']=y-start
        y=text(ops,pad,y+17,'Azul: primer anclaje · naranja: retorno · línea discontinua: redacción II',width-2*pad,
               font=11 if mobile else 12.5,color=MUTED,gap=19)
        start=y;ends=[]
        for j,model in enumerate(('small','large','e5')):
            col=width-2*pad if mobile else (width-2*pad)/3-20
            x=pad if mobile else pad+j*(width-2*pad)/3
            z=y if mobile else start
            z=text(ops,x,z,MODEL_NAMES[model],col,font=15 if mobile else 17,weight='bold',color=COLORS[model],gap=12)
            chart_top=z;chart_height=150 if mobile else 180;left=x+37;cw=col-53
            lo,hi=-.25,.15
            px=lambda i:left+i*cw/2
            py=lambda value:chart_top+(hi-value)/(hi-lo)*chart_height
            for tick in (-.2,-.1,0,.1):
                line(ops,left,py(tick),left+cw,py(tick),color=INK if tick==0 else GRID,width=1.1 if tick==0 else .7)
                text(ops,left-35,py(tick)-5,f'{tick:+.1f}',31,font=10,color=MUTED)
            for endpoint,color in [('early',BLUE),('late',RUST)]:
                for family in ('A','B'):
                    values=[lookup[('CP02',model,family,k)][endpoint]['margin_B_minus_A'] for k in (1,3,6)]
                    for i in range(2):line(ops,px(i),py(values[i]),px(i+1),py(values[i+1]),color=color,width=1.8,dashed=family=='B')
                    for i,value in enumerate(values):dot(ops,px(i),py(value),color,radius=3.5,filled=family=='A')
            for i,k in enumerate((1,3,6)):text(ops,px(i)-4,chart_top+chart_height+9,str(k),20,font=11,color=MUTED)
            z=text(ops,x,chart_top+chart_height+32,'Líneas de contexto',col,font=10.5,color=MUTED,gap=12)
            late1=[lookup[('CP02',model,s,1)]['late']['margin_B_minus_A'] for s in ('A','B')]
            late6=[lookup[('CP02',model,s,6)]['late']['margin_B_minus_A'] for s in ('A','B')]
            z=text(ops,x,z,'Retorno, 1 línea: '+ ' / '.join(f'{v:+.3f}' for v in late1)+'\nRetorno, 6 líneas: '+ ' / '.join(f'{v:+.3f}' for v in late6),col,
                   font=11,color=MUTED,gap=20)
            ends.append(z)
            if mobile:y=z+17
        y=max(ends)+8 if not mobile else y
        y=text(ops,pad,y,'Las descripciones comparadas, tal como se codificaron en inglés',width-2*pad,font=14 if mobile else 17,
               weight='bold',gap=12)
        for family,roman in (('A','I'),('B','II')):
            y=text(ops,pad,y,'Redacción '+roman,width-2*pad,font=12,weight='bold',color=MUTED,gap=7)
            for function,color,label in [('A',BLUE,'Paso sin encuentro'),('B',RUST,'Colisión')]:
                y=text(ops,pad,y,label+': '+descriptions[family][function],width-2*pad,font=11.5 if mobile else 12.5,color=color,gap=9)
        y=text(ops,pad,y+9,caption,width-2*pad,font=10.2 if mobile else 11.5,color=MUTED,gap=20)
        save(ops,width,y,'renewal-window-paradox'+('-mobile' if mobile else ''),title,caption,mobile=mobile)


def ablation(data):
    rows=data['ablations'];songs=catalogue();design=load(HERE/'context-probe-design.json')
    models=('small','large','e5','tfidf');cases=design['cases'][:3]
    lookup={(r['case_id'],r['encoder'],r['prototype_set'],r['removed_line_id']):r for r in rows}
    assert len(lookup)==len(rows)
    title='Qué línea sostiene la afinidad con el marco del retorno'
    caption=('En cada contexto tardío de seis líneas se elimina una línea cada vez. Impacto = coseno con el marco 2 '
             'del contexto completo menos coseno después de quitar esa línea. Cada segmento une las dos redacciones '
             'contrastadas, no un intervalo estadístico. Naranja identifica el anclaje narrativo fijado antes de los vectores; '
             'gris, las otras líneas. Se conserva cuántas palabras se retiran. Quitar una línea cambia léxico, longitud y '
             'normalización: esta influencia no acredita causalidad literaria ni un mecanismo neuronal.')
    values=[r['impact_cos_B'] for r in rows if r['encoder'] in models]
    lo=math.floor((min(values)-.005)*20)/20;hi=math.ceil((max(values)+.005)*20)/20
    lo=min(lo,-.025);hi=max(hi,.025)
    for mobile in (False,True):
        width=360 if mobile else 1296;pad=17 if mobile else 30;ops=[]
        y=text(ops,pad,22,title,width-2*pad,font=21 if mobile else 27,weight='bold',gap=12)
        y=text(ops,pad,y,'Eliminar no es explicar: medimos sensibilidad del coseno bajo una lectura declarada.',width-2*pad,
               font=13 if mobile else 15,color=MUTED,gap=22)
        for case in cases:
            song=songs[case['song_id']]
            selected=[r for r in rows if r['case_id']==case['case_id'] and r['encoder']=='small' and r['prototype_set']=='A']
            assert len(selected)==6
            selected.sort(key=lambda r:r['removed_line_id'])
            y=text(ops,pad,y,song['title']+' · anclaje '+case['late_anchor'].split('L')[-1],width-2*pad,
                   font=16 if mobile else 18,weight='bold',gap=14)
            base=y
            for j,model in enumerate(models):
                if mobile:
                    y=text(ops,pad,y,MODEL_NAMES[model],width-2*pad,font=12.5,weight='bold',color=COLORS[model],gap=9)
                    chart_top=y;left=pad+95;cw=width-2*pad-110
                else:
                    pw=(width-2*pad)/len(models);x=pad+j*pw
                    text(ops,x,base,MODEL_NAMES[model],pw-10,font=13,weight='bold',color=COLORS[model])
                    chart_top=base+32;left=x+105;cw=pw-122
                px=lambda value:left+(value-lo)/(hi-lo)*cw
                for tick in (lo,0,hi):
                    line(ops,px(tick),chart_top-3,px(tick),chart_top+6*23-4,color=INK if tick==0 else GRID,width=1 if tick==0 else .7)
                    text(ops,px(tick)-16,chart_top+6*23+3,f'{tick:+.2f}',40,font=9,color=MUTED)
                for k,item in enumerate(selected):
                    address=item['removed_line_id'];yy=chart_top+k*23+6
                    color=RUST if item['removed_is_anchor'] else MUTED
                    xx0=pad if mobile else pad+j*pw
                    label='L'+address.split('L')[-1]+' · '+str(item['removed_words'])+' p'
                    text(ops,xx0,yy-6,label,95,font=10.4,weight='bold' if item['removed_is_anchor'] else 'normal',color=color)
                    actual=[lookup[(case['case_id'],model,s,address)]['impact_cos_B'] for s in ('A','B')]
                    line(ops,px(min(actual)),yy,px(max(actual)),yy,color=color,width=1.8)
                    for value in actual:dot(ops,px(value),yy,color,radius=3.0,filled=item['removed_is_anchor'])
                if mobile:y=chart_top+6*23+33
            y=y+17 if mobile else base+32+6*23+49
        y=text(ops,pad,y+4,caption,width-2*pad,font=10.2 if mobile else 11.5,color=MUTED,gap=20)
        save(ops,width,y,'renewal-line-ablation'+('-mobile' if mobile else ''),title,caption,mobile=mobile)


def ablation_diagnostic(data):
    guide=load(HERE/'context-probe-source-guide.es.json')
    assert guide['source_design_sha256']==data['design_sha256']
    lookup={(r['case_id'],r['encoder'],r['prototype_set']):r for r in data['ablations'] if r['removed_is_anchor']}
    title='Una línea puede importar sin dominar el parecido total'
    caption=('Diagnóstico posterior para explicar el ensayo fijado, sin alterar sus métricas. Δcos 2 = coseno completo '
             'con el perfil 2 menos coseno al eliminar el anclaje. Δmargen = margen completo menos margen sin esa línea. '
             'Rango 1/6 significa mayor impacto entre las seis eliminaciones, no comprensión perfecta. I y II son las '
             'redacciones contrastadas. En las naves, el anclaje tiene rango 1 en impacto sobre margen en los seis pares '
             'densos; para coseno 2, small-I queda en rango 2. Fortress ilustra redundancia textual. No son pesos de atención '
             'ni una atribución causal de significado.')
    for mobile in (False,True):
        width=360 if mobile else 1152;pad=17 if mobile else 30;ops=[]
        y=text(ops,pad,22,title,width-2*pad,font=21 if mobile else 27,weight='bold',gap=12)
        y=text(ops,pad,y,'Eliminar un pasaje permite medir su influencia sobre un score, con el resto del contexto todavía presente.',
               width-2*pad,font=13 if mobile else 15,color=MUTED,gap=20)
        y=text(ops,pad,y,'I Sat by the Ocean · colisión junto al retorno del paso distante',width-2*pad,
               font=16 if mobile else 20,weight='bold',color=TEAL,gap=12)
        start=y;panel=box(ops,pad,y,width-2*pad,1)
        y=text(ops,pad+13,y+12,'Q2013T02L032 · 9 palabras retiradas',width-2*pad-26,font=12.2,weight='bold',color=RUST,gap=9)
        y=text(ops,pad+13,y,'La colisión se introduce una vez. El paso distante permanece dos veces en la ventana. '
               'La influencia del anclaje no obliga a que la representación completa prefiera el perfil de colisión.',
               width-2*pad-26,font=13 if mobile else 15,gap=14);panel['height']=y-start
        y+=20
        if not mobile:
            columns=[pad,pad+265,pad+540,pad+805]
            for x,label in zip(columns,['Encoder','Δcos 2 · I / II','Δmargen · I / II','Rangos Δcos 2 / Δmargen']):
                text(ops,x,y,label,250,font=12,weight='bold',color=MUTED)
            y+=34
        for model in ('small','large','e5'):
            a,b=[lookup[('CP02',model,s)] for s in ('A','B')]
            if mobile:
                y=text(ops,pad,y,MODEL_NAMES[model],width-2*pad,font=14,weight='bold',color=COLORS[model],gap=8)
                y=text(ops,pad,y,'Δcos 2: '+f"{a['impact_cos_B']:+.3f} / {b['impact_cos_B']:+.3f}"+
                       ' · rangos '+str(a['rank_impact_cos_B_among_six'])+'/6 y '+str(b['rank_impact_cos_B_among_six'])+'/6',
                       width-2*pad,font=12.5,gap=7)
                y=text(ops,pad,y,'Δmargen: '+f"{a['impact_margin']:+.3f} / {b['impact_margin']:+.3f}"+
                       ' · rangos '+str(a['rank_impact_margin_among_six'])+'/6 y '+str(b['rank_impact_margin_among_six'])+'/6',
                       width-2*pad,font=12.5,gap=17)
            else:
                values=[MODEL_NAMES[model],f"{a['impact_cos_B']:+.3f} / {b['impact_cos_B']:+.3f}",
                        f"{a['impact_margin']:+.3f} / {b['impact_margin']:+.3f}",
                        str(a['rank_impact_cos_B_among_six'])+','+str(b['rank_impact_cos_B_among_six'])+' / '+
                        str(a['rank_impact_margin_among_six'])+','+str(b['rank_impact_margin_among_six'])+' de 6']
                for x,value in zip(columns,values):text(ops,x,y,value,250,font=15,weight='bold' if x==pad else 'normal',color=COLORS[model] if x==pad else INK)
                y+=37
        y+=16
        y=text(ops,pad,y,'Fortress · retirar una oferta no retira todas sus repeticiones',width-2*pad,
               font=16 if mobile else 20,weight='bold',color=TEAL,gap=13)
        frame=next(r for r in guide['rows'] if r['case_id']=='CP03')
        guide_lines={r['line_id']:r for r in frame['lines']}
        for group,color,label in [(['Q2017T04L048','Q2017T04L050','Q2017T04L052'],BLUE,'La oferta de seguridad aparece tres veces'),
                                  (['Q2017T04L049','Q2017T04L051'],RUST,'La condición de derrumbe aparece dos veces')]:
            assert all(guide_lines[address]['exact_text_occurrences_in_window']==len(group) for address in group)
            start=y;panel=box(ops,pad,y,width-2*pad,1)
            y=text(ops,pad+13,y+12,label,width-2*pad-26,font=13.5 if mobile else 16,weight='bold',color=color,gap=8)
            y=text(ops,pad+13,y,' · '.join(group),width-2*pad-26,font=10.1 if mobile else 12,color=MUTED,gap=12)
            panel['height']=y-start;y+=10
        y=text(ops,pad,y,'Quitar L050 deja dos formulaciones idénticas de la oferta. Un impacto pequeño de esa eliminación '
               'no demuestra ausencia de la función protectora.',width-2*pad,font=13 if mobile else 15,gap=15)
        y=text(ops,pad,y,caption,width-2*pad,font=10.2 if mobile else 11.5,color=MUTED,gap=20)
        save(ops,width,y,'renewal-ablation-diagnostic'+('-mobile' if mobile else ''),title,caption,mobile=mobile)


def execution_graph(readers,probe):
    rows=readers['rows'];assert len(rows)==36 and not readers['request_errors']
    nodes=['retrieve_frozen_windows','interpret_profiles','validate_addresses']
    assert all([t['node'] for t in r['trace']]==nodes for r in rows)
    providers={p:len([r for r in rows if r['provider']==p]) for p in ('openai','anthropic')}
    assert providers=={'openai':18,'anthropic':18}
    fields=[a for r in rows for a in r['assessments']]
    assert len(fields)<=288
    invalid=sum(bool(a['field_errors']) for a in fields)
    missing=288-len(fields)
    title='Mismo texto, dos operaciones diferentes'
    caption=('La rama izquierda mide representaciones y cosenos; la derecha muestra los tres nodos del LangGraph ejecutado. '
             'Ambas parten de los mismos contextos fijados: los lectores reciben líneas y perfiles, no vectores. '
             'Los anclajes fueron elegidos editorialmente; no se evaluó descubrimiento autónomo ni recuperación semántica. '
             'Validar una dirección verifica dónde apunta, no que la inferencia esté sostenida por el pasaje. '
             'La revisión semántica de fuentes se realiza aparte del validador automático.')
    vector_nodes=[('Preparar representaciones','small, large y E5; dos referencias TF–IDF. El token aislado es un control adicional.'),
                  ('Comparar con los perfiles','Dos redacciones contrastadas por función. Se conservan ambos cosenos, el margen y todas las ventanas.'),
                  ('Registrar sensibilidades','Eliminar una línea e invertir su orden. Ninguna salida se convierte en una escala de madurez.')]
    reader_nodes=[('retrieve_frozen_windows','18 pares: seis casos × ventanas de 1, 3 y 6 líneas, con anclajes anteriores y posteriores.'),
                  ('interpret_profiles','36 respuestas: 18 de OpenAI mini y 18 de Claude Haiku. Cada perfil se evalúa por separado; pueden coexistir.'),
                  ('validate_addresses',str(len(fields))+' evaluaciones recibidas de 288 previstas; '+str(invalid)+' con errores y '+str(missing)+' faltantes. Esta comprobación no evalúa implicación semántica.')]
    for mobile in (False,True):
        width=360 if mobile else 1152;pad=17 if mobile else 30;ops=[]
        y=text(ops,pad,22,title,width-2*pad,font=21 if mobile else 27,weight='bold',gap=12)
        y=text(ops,pad,y,'Un encoder sitúa textos; un lector evalúa afirmaciones bajo una instrucción. No son el mismo acto de interpretar.',
               width-2*pad,font=13.5 if mobile else 15,color=MUTED,gap=22)
        panel=box(ops,pad,y,width-2*pad,1,face='#e6efeb',edge=TEAL);start=y
        y=text(ops,pad+14,y+13,'Fuentes y perfiles congelados',width-2*pad-28,font=16,weight='bold',color=TEAL,gap=9)
        y=text(ops,pad+14,y,'6 casos · 2 anclajes por letra · ventanas 1 / 3 / 6 · redacciones I y II',width-2*pad-28,
               font=12.5 if mobile else 14,gap=14);panel['height']=y-start
        y+=25
        if mobile:
            for branch,items,color in [('Medición vectorial',vector_nodes,BLUE),('LangGraph: lectura condicionada',reader_nodes,RUST)]:
                y=text(ops,pad,y,branch,width-2*pad,font=17,weight='bold',color=color,gap=12)
                y=text(ops,pad,y,'Esta rama recibe el texto y los perfiles de la entrada común.',width-2*pad,font=11.5,color=MUTED,gap=15)
                for i,(label,body) in enumerate(items):
                    start=y;panel=box(ops,pad,y,width-2*pad,1)
                    z=text(ops,pad+12,y+12,label,width-2*pad-24,font=13,weight='bold',color=color,gap=8)
                    z=text(ops,pad+12,z,body,width-2*pad-24,font=13,gap=13);panel['height']=z-start
                    if i<2:
                        ops.append({'kind':'arrow','x0':width/2,'y0':z+4,'x1':width/2,'y1':z+23,'color':color})
                        y=z+29
                    else:y=z+29
                y+=12
        else:
            col=(width-2*pad-70)/2;start=y;ends=[]
            for branch_index,(branch,items,color) in enumerate([('Medición vectorial',vector_nodes,BLUE),('LangGraph ejecutado',reader_nodes,RUST)]):
                x=pad+branch_index*(col+70)
                z=text(ops,x,start,branch,col,font=18,weight='bold',color=color,gap=16)
                for i,(label,body) in enumerate(items):
                    begin=z;panel=box(ops,x,z,col,1)
                    z=text(ops,x+14,z+13,label,col-28,font=14,weight='bold',color=color,gap=9)
                    z=text(ops,x+14,z,body,col-28,font=14,gap=15);panel['height']=z-begin
                    if i<2:
                        ops.append({'kind':'arrow','x0':x+col/2,'y0':z+4,'x1':x+col/2,'y1':z+24,'color':color})
                    z+=32
                ends.append(z)
            y=max(ends)+8
        panel=box(ops,pad,y,width-2*pad,1,face='#f3ece3',edge='#d6c4ae');start=y
        y=text(ops,pad+13,y+12,'Los lectores no decodifican los vectores.',width-2*pad-26,font=14 if mobile else 17,
               weight='bold',color=RUST,gap=9)
        y=text(ops,pad+13,y,'Que una respuesta conserve un matiz que el ranking no prioriza no demuestra dónde está codificado ese matiz dentro del encoder.',
               width-2*pad-26,font=12.5 if mobile else 14,gap=13);panel['height']=y-start
        y=text(ops,pad,y+20,caption,width-2*pad,font=10.2 if mobile else 11.5,color=MUTED,gap=20)
        save(ops,width,y,'renewal-context-graph'+('-mobile' if mobile else ''),title,caption,mobile=mobile)


def temporal_atlas(data):
    songs=catalogue()
    assert len(data['albums'])==8 and sum(len(a['cases']) for a in data['albums'])==12
    prepared_path=BASE.parents[1]/'.research-cache/qotsa-evolution/prepared-songs.json'
    assert hashlib.sha256(prepared_path.read_bytes()).hexdigest()==data['source_prepared_sha256']
    prepared=json.loads(prepared_path.read_text())
    valid={line['line_id'] for song in prepared for line in song['lines'] if line['text'].strip() and not line['is_section_label']}
    labels={'state_represented':('Cambio declarado',PURPLE),'evaluative_reframing':('Revaloración figurada',RUST),
            'enunciative_reassignment':('Redistribución enunciativa',TEAL),'maintained_position':('Posición sostenida',BLUE),
            'unestablished':('Desarrollo no establecido','#737857')}
    # Editorial scope labels do not recode the frozen development categories.
    # An unresolved focal operation does not erase changes affirmed elsewhere.
    focus_labels={
        'Q2002T08':'Valor deseado; resultado abierto',
        'Q2007T09':'Descarte de la foto pendiente',
        'Q2023T09':'Eliminación del perfume pendiente',
    }
    for album in data['albums']:
        for case in album['cases']:
            assert songs[case['song_id']]['album_id']==album['album_id']
            assert set(case['early']['source_ids']+case['late']['source_ids'])<=valid
    title='Lo que reaparece cambia de operación, con retornos y dudas'
    caption=('Atlas editorial de doce casos distribuidos entre los ocho discos, elegido sin mirar los nuevos vectores. '
             'Cada caso conserva un motivo, una relación, una modalidad y dos anclajes de exposición. No es un censo '
             'de funciones de las 88 letras ni una medida de prevalencia, calidad o madurez. La fecha es la de publicación, '
             'no la de escritura; las filas están espaciadas por legibilidad, sin interpolar años. Las tarjetas describen '
             'el foco de cada contraste: que su resultado siga pendiente no niega otros cambios afirmados en la letra. '
             'Los casos no forman la biografía de un mismo hablante. Los límites y contrapruebas completos están en el atlas de datos.')
    for mobile in (False,True):
        width=360 if mobile else 1296;pad=17 if mobile else 30;ops=[]
        y=text(ops,pad,22,title,width-2*pad,font=21 if mobile else 27,weight='bold',gap=12)
        y=text(ops,pad,y,'Una misma pregunta en cada disco: ¿qué hace el motivo y qué se acredita en ese foco?',
               width-2*pad,font=13.5 if mobile else 15,color=MUTED,gap=22)
        for album in data['albums']:
            if mobile:
                y=text(ops,pad,y,str(album['year'])+' · '+album['title'],width-2*pad,font=16,weight='bold',gap=13)
                start=y
                cols=1;col=width-2*pad;x0=pad
            else:
                start=y;left=205
                text(ops,pad,y+9,str(album['year']),left-30,font=21,weight='bold',color=TEAL)
                text(ops,pad,y+43,album['title'],left-30,font=12.5,weight='bold')
                x0=pad+left;cols=len(album['cases']);col=(width-pad-x0-18*(cols-1))/cols
            ends=[]
            for index,case in enumerate(album['cases']):
                x=x0 if mobile else x0+index*(col+18)
                z=y if mobile else start
                panel=box(ops,x,z,col,1);begin=z
                label,color=labels[case['development_type']]
                label=focus_labels.get(case['song_id'],label)
                z=text(ops,x+13,z+12,case['title'],col-26,font=15 if mobile else 16,weight='bold',gap=7)
                z=text(ops,x+13,z,label,col-26,font=10.8 if mobile else 11.7,weight='bold',color=color,gap=10)
                z=text(ops,x+13,z,case['motif_es'],col-26,font=11.8 if mobile else 12.6,color=MUTED,gap=9)
                z=text(ops,x+13,z,case['operation_es'],col-26,font=13.3 if mobile else 14.2,weight='bold',gap=10)
                z=text(ops,x+13,z,case['modality_es'],col-26,font=11.5 if mobile else 12.3,color=MUTED,gap=10)
                ids=case['early']['source_ids']+case['late']['source_ids']
                z=text(ops,x+13,z,' · '.join(dict.fromkeys(ids)),col-26,font=9.0 if mobile else 9.6,color=MUTED,gap=13)
                panel['height']=z-begin;ends.append(z)
                if mobile:y=z+12
            y=(y+20 if mobile else max(ends)+24)
            line(ops,pad,y-12,width-pad,y-12,color=GRID,width=.7)
        y=text(ops,pad,y+8,caption,width-2*pad,font=10.2 if mobile else 11.5,color=MUTED,gap=20)
        save(ops,width,y,'renewal-temporal-atlas'+('-mobile' if mobile else ''),title,caption,mobile=mobile)


def main():
    CAPTIONS.clear();SOURCES.clear();LAYOUT_CHECKS.clear()
    narrative_types();controls()
    probe=HERE/'context-probe-results.json'
    if probe.exists():
        data=load(probe)
        context_affinities(data);context_ladder(data);window_paradox(data);ablation(data);ablation_diagnostic(data)
        reader_path=HERE/'context-reader-results.json'
        if reader_path.exists():
            reader=load(reader_path)
            if len(reader.get('rows',[]))==36 and not reader.get('request_errors'):
                execution_graph(reader,data)
    atlas_path=HERE/'temporal-argument-atlas.es.json'
    if atlas_path.exists():temporal_atlas(load(atlas_path))
    for item in CAPTIONS:
        stem=item['file'].removesuffix('-mobile.svg').removesuffix('.svg')
        item['suggested_placement']=('methods_support' if stem in ('renewal-context-ladder','renewal-line-ablation','renewal-temporal-atlas') else
                                     'optional_raw_affinity_profile' if stem=='renewal-context-affinities' else 'article')
    (OUT/'captions.json').write_text(json.dumps(CAPTIONS,ensure_ascii=False,indent=2)+'\n')
    manifest={'schema':'qotsa-renewal-figures-1',
              'inputs':{str(p.relative_to(BASE)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(SOURCES)},
              'outputs':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(OUT.glob('*.svg'))},
              'all_outputs_use_saved_inputs':True,'raw_lyrics_exported':False,'layout_checks':LAYOUT_CHECKS,
              'redaction_mapping':{'I':'prototype-set-a.json','II':'prototype-set-b.json'},
              'validation':{'control_triplets':12,'context_rows':240,'ablations':180,'reordered_conditions':30,
                            'reader_responses':36,'reader_fields':288,'atlas_albums':8,'atlas_cases':12}}
    (OUT/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    print('Saved',len(CAPTIONS),'SVG figures, including responsive variants.')


if __name__=='__main__':main()

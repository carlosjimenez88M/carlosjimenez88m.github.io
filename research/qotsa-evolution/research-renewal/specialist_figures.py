"""Explain the measured geometry and narrative reading with saved evidence.

All numerical coordinates come from the saved normalized embeddings. The
literary diagrams are explicitly source-indexed editorial analyses, not
features discovered by an encoder. No network or API calls.
"""
from pathlib import Path
import hashlib
import json
import math
import renewal_figures as v

HERE = Path(__file__).resolve().parent
v.OUT = HERE / 'specialist_figures'
v.QA = Path('/private/tmp/qotsa-specialist-qa')


def number(x, digits=3):
    return f'{x:+.{digits}f}'.replace('.', ',')


def arrow(ops, x0, y0, x1, y1, color):
    ops.append({'kind':'arrow','x0':x0,'y0':y0,'x1':x1,'y1':y1,'color':color})


def measurement_walkthrough(data):
    """One recurring example, with a true projection rather than a UMAP island."""
    points = [p for p in data['points'] if p['case_id']=='CP02' and p['encoder']=='large' and p['prototype_set']=='A']
    points = {(p['position'],p['window']):p for p in points}
    title='Qué medimos cuando representamos una letra'
    caption=('Ejemplo real: I Sat by the Ocean, OpenAI large, redacción I. Cada ventana se codifica de nuevo. '
             'El plano está definido por las dos descripciones; sus coordenadas reconstruyen exactamente las dos '
             'afinidades. No es una capa del modelo ni un mapa completo del significado. Las flechas entre tamaños '
             'representan cambio de entrada, no paso del tiempo dentro de la canción.')
    for mobile in (False,True):
        width=380 if mobile else 1152;pad=18 if mobile else 30;ops=[]
        y=v.text(ops,pad,22,title,width-2*pad,font=22 if mobile else 28,weight='bold',gap=12)
        y=v.text(ops,pad,y,'Un pasaje, un vector y una comparación elegida por nosotros.',width-2*pad,font=14 if mobile else 16,color=v.MUTED,gap=24)
        stages=[
            ('1 · Elegir la entrada','Retorno: una línea de colisión; con seis líneas, reaparece también el paso distante.','Q2013T02L032 · ventana amplia L026–L030 y L032'),
            ('2 · Representarla','La ventana completa entra al encoder. Sale un vector de 1.024 números.','No observamos aquí atención, capas internas o una dimensión llamada «colisión».'),
            ('3 · Formular el contraste','A: paso distante sin encuentro. B: encuentro figurado que daña.','Codificamos también estas dos descripciones y calculamos sus cosenos con el pasaje.'),
        ]
        if mobile:
            for heading,body,foot in stages:
                start=y;panel=v.box(ops,pad,y,width-2*pad,1)
                y=v.text(ops,pad+13,y+13,heading,width-2*pad-26,font=15,weight='bold',color=v.TEAL,gap=8)
                y=v.text(ops,pad+13,y,body,width-2*pad-26,font=14,gap=9)
                y=v.text(ops,pad+13,y,foot,width-2*pad-26,font=11.5,color=v.MUTED,gap=13)
                panel['height']=y-start;y+=14
        else:
            col=(width-2*pad-44)/3;start=y;ends=[];panels=[]
            for i,(heading,body,foot) in enumerate(stages):
                x=pad+i*(col+22);panel=v.box(ops,x,start,col,1);panels.append(panel)
                z=v.text(ops,x+15,start+15,heading,col-30,font=17,weight='bold',color=v.TEAL,gap=12)
                z=v.text(ops,x+15,z,body,col-30,font=15,gap=13)
                z=v.text(ops,x+15,z,foot,col-30,font=11.8,color=v.MUTED,gap=16);ends.append(z)
            y=max(ends)
            for panel in panels:panel['height']=y-start
            y+=30
        y=v.text(ops,pad,y,'4 · Mirar las afinidades, antes de convertirlas en una etiqueta',width-2*pad,font=17 if mobile else 20,weight='bold',gap=12)
        for k in (1,3,6):
            p=points['late',k]
            label=f'{k} línea'+('s' if k!=1 else '')
            value=f'A {number(p["cos_A"])}   B {number(p["cos_B"])}   B−A {number(p["margin_B_minus_A"])}'
            if mobile:
                y=v.text(ops,pad,y,label,width-2*pad,font=14,weight='bold',gap=4)
                y=v.text(ops,pad,y,value,width-2*pad,font=12.5,color=v.RUST,gap=12)
            else:
                y=v.text(ops,pad,y,label+'   ·   '+value,width-2*pad,font=16,gap=11)
        y+=18
        y=v.text(ops,pad,y,'El mismo resultado, como un plano de comparación',width-2*pad,font=17 if mobile else 20,weight='bold',gap=10)
        y=v.text(ops,pad,y,'Cada punto es una ventana. Números: líneas de entrada; azul: primer anclaje; naranja: retorno.',width-2*pad,font=12.5 if mobile else 14,color=v.MUTED,gap=20)
        # Exactly orthogonal sum and difference axes of the two unit prototypes.
        x0=pad+54 if mobile else pad+80
        chartwidth=width-2*pad-75 if mobile else 650
        chartheight=265 if mobile else 330
        top=y;left=x0;bottom=top+chartheight
        xmin,xmax=.30,.46;ymin,ymax=-.24,.09
        px=lambda a:left+(a-xmin)/(xmax-xmin)*chartwidth
        py=lambda b:bottom-(b-ymin)/(ymax-ymin)*chartheight
        for tick in (-.2,-.1,0):
            yy=py(tick);v.line(ops,left,yy,left+chartwidth,yy,color=v.MUTED if tick==0 else v.GRID,width=1 if tick==0 else .6)
            v.text(ops,pad,yy-6,number(tick,1),48,font=10.5,color=v.MUTED)
        for tick in (.32,.38,.44):
            xx=px(tick);v.line(ops,xx,top,xx,bottom,color=v.GRID,width=.5)
            v.text(ops,xx-10,bottom+8,str(tick).replace('.',','),45,font=10.5,color=v.MUTED)
        for position,color in [('early',v.BLUE),('late',v.RUST)]:
            prev=None
            for k in (1,3,6):
                p=points[position,k];xx=px(p['sum_axis_coordinate']);yy=py(p['contrast_axis_coordinate'])
                if prev:arrow(ops,*prev,xx,yy,color)
                v.dot(ops,xx,yy,color,radius=5,filled=k!=3,square=k==6)
                offset={('early',1):(8,-16),('early',3):(-18,-14),('early',6):(-17,4),('late',1):(8,-12),('late',3):(8,-8),('late',6):(-20,-14)}[position,k]
                v.text(ops,xx+offset[0],yy+offset[1],str(k),25,font=12,weight='bold',color=color)
                prev=(xx,yy)
        y=bottom+34
        y=v.text(ops,pad,y,'Horizontal: proyección sobre A+B normalizado. Vertical: proyección sobre B−A normalizado.',width-2*pad,font=11.5 if mobile else 13,color=v.MUTED,gap=12)
        y=v.text(ops,pad,y,'Para cada tamaño, el retorno tiene un margen B−A mayor que el primer anclaje. Con tres y seis líneas ese margen sigue siendo negativo: A conserva la mayor afinidad.',width-2*pad,font=14 if mobile else 16,gap=14)
        y=v.text(ops,pad,y,'El resto del vector permanece fuera de este plano. Este dibujo responde a dos perfiles concretos; no mide cuánto significado total explican.',width-2*pad,font=12 if mobile else 13.5,color=v.MUTED,gap=19)
        y=v.text(ops,pad,y,caption,width-2*pad,font=10.5 if mobile else 11.5,color=v.MUTED,gap=20)
        v.save(ops,width,y,'specialist-measurement-walkthrough'+('-mobile' if mobile else ''),title,caption,mobile=mobile)


def literary_counterpoint(maps):
    cases={c['song_id']:c for c in maps['cases']}
    selected=[cases['Q2007T03'],cases['Q2023T05']]
    groups={'declared':0,'represented':0,'evaluated':0,'projected':1,'conditional':1,'imperative':1,'formally_repeated':2}
    status={'declared':'AFIRMACIÓN','represented':'CAMBIO FIGURADO','evaluated':'VALORACIÓN',
            'projected':'PROYECTO','conditional':'CONDICIÓN','imperative':'EXHORTACIÓN','formally_repeated':'RETORNO FORMAL'}
    colors=[v.TEAL,v.RUST,v.PURPLE]
    title='Decir que se sale y construir una salida son cosas distintas'
    caption=('Lectura editorial posterior a la prueba. Cada nodo remite a pasajes y distingue afirmación, proyecto '
             'o retorno verbal. El orden de columnas sigue la exposición, con separación regular; no representa '
             'duración. Las líneas relacionan pasajes, no prueban causalidad o identidad de todas las voces. '
             'La reiteración de Designer también admite una alusión al repertorio o estilo; no es un diagnóstico del yo.')
    for mobile in (False,True):
        width=380 if mobile else 1152;pad=18 if mobile else 30;ops=[]
        y=v.text(ops,pad,22,title,width-2*pad,font=22 if mobile else 28,weight='bold',gap=12)
        y=v.text(ops,pad,y,'Dos canciones sobre el yo y su precio, sin convertirlas en la biografía de un personaje.',width-2*pad,font=14 if mobile else 16,color=v.MUTED,gap=24)
        for case in selected:
            y=v.text(ops,pad,y,case['title']+' · '+str(case['year']),width-2*pad,font=19 if mobile else 23,weight='bold',gap=18)
            if mobile:
                for node in case['nodes']:
                    lane=groups[node['status']];start=y
                    panel=v.box(ops,pad+10,y,width-2*pad-10,1,face='#ffffff')
                    v.line(ops,pad+10,y,pad+10,y+68,color=colors[lane],width=3,dashed=lane==1)
                    y=v.text(ops,pad+23,y+11,status[node['status']],width-2*pad-36,font=10.5,weight='bold',color=colors[lane],gap=7)
                    y=v.text(ops,pad+23,y,node['label_es'],width-2*pad-36,font=15,weight='bold',gap=8)
                    y=v.text(ops,pad+23,y,' · '.join(node['source_ids']),width-2*pad-36,font=9.4,color=v.MUTED,gap=12)
                    panel['height']=y-start;y+=13
            else:
                start=y;gap=20;col=(width-2*pad-gap*(len(case['nodes'])-1))/len(case['nodes'])
                present=sorted({groups[n['status']] for n in case['nodes']})
                lanes={group:start+44+182*i for i,group in enumerate(present)}
                labels=['Afirmación o valoración','Proyecto, condición o mandato','Lo que vuelve en la forma']
                for j in present:
                    v.text(ops,pad,lanes[j]-29,labels[j],width-2*pad,font=10.8,weight='bold',color=colors[j])
                    v.line(ops,pad,lanes[j]+127,width-pad,lanes[j]+127,color=v.GRID,width=.6,dashed=j==1)
                loc={n['id']:(pad+i*(col+gap),lanes[groups[n['status']]]) for i,n in enumerate(case['nodes'])}
                for edge in case['edges']:
                    ax,ay=loc[edge['from']];bx,by=loc[edge['to']]
                    arrow(ops,ax+col+3,ay+47,bx-3,by+47,colors[groups[next(n for n in case['nodes'] if n['id']==edge['to'])['status']]])
                for node in case['nodes']:
                    x,z=loc[node['id']];lane=groups[node['status']]
                    panel=v.box(ops,x,z,col,94,face='#ffffff',edge=colors[lane])
                    zz=v.text(ops,x+10,z+9,status[node['status']],col-20,font=8.9,weight='bold',color=colors[lane],gap=7)
                    zz=v.text(ops,x+10,zz,node['label_es'],col-20,font=12.5,weight='bold',gap=8)
                    v.text(ops,x,z+101,'L'+str(node['source_position_min']).zfill(3)+(('–L'+str(node['source_position_max']).zfill(3)) if node['source_position_max']!=node['source_position_min'] else ''),col,font=10,color=v.MUTED)
                y=start+len(present)*182+30
            y=v.text(ops,pad,y,case['residue_es'],width-2*pad,font=15 if mobile else 17,weight='bold',gap=13)
            y=v.text(ops,pad,y,case['limit_es'],width-2*pad,font=11.7 if mobile else 13,color=v.MUTED,gap=28)
        y=v.text(ops,pad,y,caption,width-2*pad,font=10.5 if mobile else 11.5,color=v.MUTED,gap=20)
        v.save(ops,width,y,'specialist-declaration-and-return'+('-mobile' if mobile else ''),title,caption,mobile=mobile)


def traces_comparison(maps):
    cases={c['song_id']:c for c in maps['cases']}
    selected=[cases[s] for s in ('Q2005T06','Q2007T09','Q2023T09')]
    # Each selection is a documented editorial grouping, not a model label.
    rows=[
        ('Práctica o transición afirmada',v.TEAL,[['H1','H2'],['S2'],['E1','E2']]),
        ('Lo que requiere una acción o sigue proyectado',v.RUST,[['H3'],['S1','S3'],['E3']]),
        ('Qué vuelve al final',v.PURPLE,[['H4'],['S4','S5'],['E4','E5','E6']]),
    ]
    title='Tres maneras de tratar una huella'
    caption=('Comparación de tres canciones, no prevalencia de sus álbumes. Reproducir una grabación, mandar enterrar '
             'una fotografía y proyectar retirar un perfume son operaciones diferentes. Suture ya combina un acto '
             'figurado pasado y un proyecto en 2007; Emotion sí afirma una transición en 2023. Ninguna flecha '
             'temporal convierte esas voces en el mismo sujeto o garantiza un olvido cumplido.')
    for mobile in (False,True):
        width=380 if mobile else 1152;pad=18 if mobile else 30;ops=[]
        y=v.text(ops,pad,22,title,width-2*pad,font=22 if mobile else 28,weight='bold',gap=12)
        y=v.text(ops,pad,y,'El subtema «ausencia» no distingue estas operaciones. Los pasajes sí.',width-2*pad,font=14 if mobile else 16,color=v.MUTED,gap=24)
        if mobile:
            for i,case in enumerate(selected):
                y=v.text(ops,pad,y,str(case['year'])+' · '+case['title'],width-2*pad,font=18,weight='bold',gap=14)
                for heading,color,sets in rows:
                    y=v.text(ops,pad,y,heading,width-2*pad,font=11,weight='bold',color=color,gap=8)
                    for nid in sets[i]:
                        n=next(n for n in case['nodes'] if n['id']==nid)
                        y=v.text(ops,pad+12,y,n['label_es'],width-2*pad-12,font=14,gap=5)
                        y=v.text(ops,pad+12,y,' · '.join(n['source_ids']),width-2*pad-12,font=9.4,color=v.MUTED,gap=12)
                y=v.text(ops,pad,y,case['residue_es'],width-2*pad,font=12.5,weight='bold',gap=25)
        else:
            col=(width-2*pad-36)/3
            for i,case in enumerate(selected):
                x=pad+i*(col+18)
                v.text(ops,x,y,str(case['year']),col,font=23,weight='bold',color=v.TEAL)
                v.text(ops,x,y+35,case['title'],col,font=18,weight='bold')
            y+=85
            for heading,color,sets in rows:
                y=v.text(ops,pad,y,heading,width-2*pad,font=13,weight='bold',color=color,gap=11)
                start=y;ends=[];panels=[]
                for i,case in enumerate(selected):
                    x=pad+i*(col+18);z=y;panel=v.box(ops,x,z,col,1,face='#ffffff',edge=color);panels.append(panel)
                    z+=14
                    for nid in sets[i]:
                        n=next(n for n in case['nodes'] if n['id']==nid)
                        z=v.text(ops,x+14,z,n['label_es'],col-28,font=15,weight='bold',gap=8)
                        z=v.text(ops,x+14,z,' · '.join(n['source_ids']),col-28,font=9.8,color=v.MUTED,gap=16)
                    ends.append(z)
                y=max(ends)
                for panel in panels:panel['height']=y-start
                y+=24
            for i,case in enumerate(selected):
                x=pad+i*(col+18);v.text(ops,x,y,case['residue_es'],col,font=12.8,color=v.MUTED)
            y+=140
        y=v.text(ops,pad,y,caption,width-2*pad,font=10.5 if mobile else 11.5,color=v.MUTED,gap=20)
        v.save(ops,width,y,'specialist-traces-and-outcomes'+('-mobile' if mobile else ''),title,caption,mobile=mobile)


def access_relations(maps):
    cases={c['song_id']:c for c in maps['cases']}
    records=[
        ('Q2017T04','Oferta condicional','tú','Refugio disponible si caen tus defensas.','F4',v.TEAL,'forward'),
        ('Q2017T07','Deuda exigida por el yo','tú','La proximidad nombra una presa y reclama una deuda.','A4',v.RUST,'backward'),
        ('Q2023T08','Rescate rechazado','auxilio','La advertencia no sustituye la atadura reiterada.','C2',v.PURPLE,'rejected'),
    ]
    title='Compartir cercanía no equivale a distribuir el mismo poder'
    caption=('Relaciones de enunciación extraídas por lectura de pasajes. La flecha de Fortress representa la oferta; '
             'la de Hideaway, la dirección de la deuda que exige el yo; la marca de Sicily, el rechazo expresado '
             'del rescate. No se dibujan conductas verificadas fuera del texto ni se presupone identidad de voces.')
    for mobile in (False,True):
        width=380 if mobile else 1152;pad=18 if mobile else 30;ops=[]
        y=v.text(ops,pad,22,title,width-2*pad,font=22 if mobile else 28,weight='bold',gap=12)
        y=v.text(ops,pad,y,'La relación discrimina lo que una etiqueta como «amor» reuniría.',width-2*pad,font=14 if mobile else 16,color=v.MUTED,gap=24)
        top=y;col=width-2*pad if mobile else (width-2*pad-36)/3;ends=[]
        for i,(sid,label,target,body,nid,color,direction) in enumerate(records):
            case=cases[sid];x=pad if mobile else pad+i*(col+18);start=y if mobile else top
            z=v.text(ops,x,start,case['title']+' · '+str(case['year']),col,font=18,weight='bold',gap=12)
            z=v.text(ops,x,z,label,col,font=13,weight='bold',color=color,gap=15)
            left=x+48;right=x+col-48;cy=z+40
            v.dot(ops,left,cy,color,radius=26,filled=False);v.dot(ops,right,cy,color,radius=26,filled=False)
            v.text(ops,left-9,cy-9,'yo',30,font=15,weight='bold',color=color)
            v.text(ops,right-13 if target=='tú' else right-22,cy-9,target,45,font=15 if target=='tú' else 11,weight='bold',color=color)
            if direction=='backward':arrow(ops,right-29,cy,left+29,cy,color)
            else:arrow(ops,left+29,cy,right-29,cy,color)
            if direction=='rejected':
                middle=(left+right)/2
                v.line(ops,middle-8,cy-10,middle+8,cy+10,color=color,width=2)
                v.line(ops,middle-8,cy+10,middle+8,cy-10,color=color,width=2)
            z=cy+83
            z=v.text(ops,x,z,body,col,font=15,gap=13)
            refs={'Q2017T04':'Q2017T04 L031–L032',
                  'Q2017T07':'Q2017T07 L017–L019 · L032–L033',
                  'Q2023T08':'Q2023T08 L015 · L022–L035'}
            z=v.text(ops,x,z,refs[sid],col,font=10,color=v.MUTED,gap=18)
            ends.append(z)
            if mobile:y=z+20
        if not mobile:y=max(ends)+15
        y=v.text(ops,pad,y,caption,width-2*pad,font=10.5 if mobile else 11.5,color=v.MUTED,gap=20)
        v.save(ops,width,y,'specialist-access-relations'+('-mobile' if mobile else ''),title,caption,mobile=mobile)


def main():
    v.CAPTIONS.clear();v.SOURCES.clear();v.LAYOUT_CHECKS.clear()
    data=v.load(HERE/'narrative-nlp-geometry.json')
    measurement_walkthrough(data)
    maps=v.load(HERE/'literary-state-maps.es.json')
    literary_counterpoint(maps)
    traces_comparison(maps)
    access_relations(maps)
    v.OUT.mkdir(exist_ok=True)
    (v.OUT/'captions.json').write_text(json.dumps(v.CAPTIONS,ensure_ascii=False,indent=2)+'\n')
    manifest={'schema':'qotsa-specialist-visuals-1','inputs':{str(p.relative_to(HERE)):hashlib.sha256(p.read_bytes()).hexdigest() for p in v.SOURCES},
              'outputs':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in v.OUT.glob('*.svg')},
              'layout_checks':v.LAYOUT_CHECKS,'api_calls':0,'raw_lyrics_exported':False}
    (HERE/'specialist-visual-manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    print('Saved',len(v.CAPTIONS),'specialist figures including mobile variants.')


if __name__=='__main__':main()

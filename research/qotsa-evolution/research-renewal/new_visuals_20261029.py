#!/usr/bin/env python3
"""Album-by-album subtopic census from saved two-reader labels; no API calls.

The band is the intersection-to-union of songs marked present by the two
readers. It is neither a confidence interval nor a bound on true prevalence.
"""
from pathlib import Path
import hashlib
import json
import renewal_figures as v

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / 'results/subtopic-analysis.json'
AUDIT = HERE.parent / 'results/subtopic-method-audit.es.json'
v.OUT = HERE / 'specialist_figures'
v.QA = Path('/private/tmp/qotsa-revision-20261029-qa')

LABELS = {
    'ST01': 'Retener o reclamar el vínculo',
    'ST02': 'Ofrecer amparo y protección',
    'ST03': 'Conservar, borrar o revivir una huella',
    'ST04': 'Credibilidad, secreto y promesa',
    'ST05': 'El yo y el éxito como precio',
    'ST06': 'Intervenir sobre el estado interno',
}
ALBUMS = [
    '1998 · Queens of the Stone Age', '2000 · Rated R',
    '2002 · Songs for the Deaf', '2005 · Lullabies to Paralyze',
    '2007 · Era Vulgaris', '2013 · ...Like Clockwork',
    '2017 · Villains', '2023 · In Times New Roman...',
]


def make_panel(ops, topic, x, y, width, mobile):
    font = 14 if mobile else 17
    end = v.text(ops, x, y, topic['id'] + ' · ' + LABELS[topic['id']], width, font=font, weight='bold', gap=10)
    top = end + 14
    left = x + (47 if mobile else 55)
    plot_width = width - (111 if mobile else 136)
    rowstep = 24 if mobile else 27
    right = left + plot_width
    bottom = top + rowstep * 7
    px = lambda f: left + f * plot_width
    for tick in (0, .25, .5, .75, 1):
        xx = px(tick)
        v.line(ops, xx, top-8, xx, bottom+10, color=v.GRID, width=.7)
        v.text(ops, xx-9, bottom+17, str(round(tick*100)), 29, font=9.5, color=v.MUTED)
    for i, album in enumerate(topic['albums']):
        yy = top + i*rowstep
        n = album['n']
        p = album['providers']
        lo, hi = album['present_both']/n, album['present_either']/n
        assert 0 <= lo <= hi <= 1
        for provider in ('openai', 'anthropic'):
            assert sum(p[provider][s] for s in ('present','ambiguous','absent')) == n
            assert album['present_both'] <= p[provider]['present'] <= album['present_either']
        v.text(ops, x, yy-6, str(album['year']), 43, font=10.5 if mobile else 12, color=v.INK)
        v.line(ops, px(lo), yy, px(hi), yy, color='#bdc9c4', width=6)
        v.line(ops, px(lo), yy-6, px(lo), yy+6, color=v.MUTED, width=1)
        v.line(ops, px(hi), yy-6, px(hi), yy+6, color=v.MUTED, width=1)
        v.dot(ops, px(p['openai']['present']/n), yy-5, v.BLUE, radius=3.5)
        v.dot(ops, px(p['anthropic']['present']/n), yy+5, v.RUST, radius=3.5, square=True)
        label = f"{album['present_both']}–{album['present_either']}/{n}"
        v.text(ops, right+12, yy-6, label, 64, font=10 if mobile else 11.5, color=v.MUTED)
    end = bottom+42
    if topic['id']=='ST06':
        end = v.text(ops, x, end, '2017 y 2023: la auditoría de apoyo encontró tres casos claros por disco. El incremento automático no queda confirmado.', width, font=10.8 if mobile else 12, color=v.RUST, gap=5)
    return end


def build():
    data=json.loads(SOURCE.read_text())
    assert data['n_songs']==88 and data['n_readers']==2 and data['n_subtopics']==6
    assert sum(a['n'] for a in data['subtopics'][0]['albums'])==88
    title='Qué cambia entre discos y qué depende del lector'
    caption=('Censo exploratorio de 88 letras en seis relaciones, sin cuota competitiva de etiquetas. '
             'Cada barra va desde las canciones marcadas presentes por ambos lectores hasta las marcadas por al menos uno. '
             'Los símbolos son los recuentos de cada lector; las cifras son intersección–unión/N. '
             'La banda describe desacuerdo observado: no es intervalo de confianza, probabilidad de verdad ni error de muestreo. '
             'No incluye las marcas ambiguas como presentes. Los años corresponden a publicación; no se interpolan años sin disco. '
             'El acuerdo puede compartir errores: la auditoría posterior de ST06 no confirmó su incremento de 2017 a 2023.')
    for mobile in (False,True):
        width=380 if mobile else 1152
        pad=18 if mobile else 30
        ops=[]
        y=v.text(ops,pad,20,title,width-2*pad,font=22 if mobile else 29,weight='bold',gap=10)
        y=v.text(ops,pad,y,'Ocho álbumes · 88 letras · seis preguntas concretas. Marcas de los modelos previas a la auditoría semántica. Las categorías son de la rúbrica; los embeddings no las descubrieron.',width-2*pad,font=13 if mobile else 16,color=v.MUTED,gap=18)
        y=v.text(ops,pad,y,'Cómo leerlo: gris = ambos → al menos uno; azul ● = OpenAI mini; naranja ■ = Claude Haiku. A la derecha: canciones de ambos–de alguno / letras del disco. La banda no es probabilidad ni intervalo de confianza.',width-2*pad,font=11.5 if mobile else 14,color=v.MUTED,gap=16)
        if mobile:
            for topic in data['subtopics']:
                y=make_panel(ops,topic,pad,y,width-2*pad,True)+23
        else:
            col=(width-2*pad-50)/2
            for row in range(3):
                ends=[]
                for column in range(2):
                    ends.append(make_panel(ops,data['subtopics'][row*2+column],pad+column*(col+50),y,col,False))
                y=max(ends)+29
        y=v.text(ops,pad,y,'Eje horizontal: porcentaje de letras del álbum marcado presente. Una canción mueve entre 7,1 y 11,1 puntos. Igual porcentaje en ambos lectores no implica que hayan marcado las mismas canciones.',width-2*pad,font=11.5 if mobile else 13,color=v.MUTED,gap=15)
        y=v.text(ops,pad,y,'Lo que merece seguirse: protección reúne a ambos lectores en 4/9 letras en 2017 y en 1/10 en 2023; la credibilidad/promesa mantiene 7/10 coincidencias en 2023. El vínculo persiste, pero sus operaciones no siguen una única dirección.',width-2*pad,font=12.5 if mobile else 15,color=v.INK,gap=15)
        y=v.text(ops,pad,y,'Álbumes: '+' · '.join(ALBUMS),width-2*pad,font=9.8 if mobile else 11,color=v.MUTED,gap=12)
        y=v.text(ops,pad,y,'Fuente: subtopic-analysis.json y subtopic-method-audit.es.json. Son juicios exploratorios posteriores a la inspección del catálogo; el consenso no valida por sí solo una lectura.',width-2*pad,font=9.5 if mobile else 11,color=v.MUTED,gap=20)
        v.save(ops,width,y,'revision-subtopics-by-album'+('-mobile' if mobile else ''),title,caption,mobile=mobile)
    manifest={
        'schema':'qotsa-new-subtopic-visual-20261029-v1',
        'source_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        'semantic_audit_sha256':hashlib.sha256(AUDIT.read_bytes()).hexdigest(),
        'n_songs':88,'n_readers':2,'n_subtopics':6,
        'band':'intersection_to_union_of_present_song_sets_not_confidence_interval',
        'ambiguous':'not_counted_as_present',
        'inference':'descriptive_exploratory_not_population_or_maturity_inference',
        'figures':v.CAPTIONS,'layout_checks':v.LAYOUT_CHECKS,
    }
    (HERE/'new-visual-manifest-20261029.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'figures':len(v.CAPTIONS),'layout_checks':v.LAYOUT_CHECKS,'qa':str(v.QA)},ensure_ascii=False))


if __name__=='__main__':
    build()

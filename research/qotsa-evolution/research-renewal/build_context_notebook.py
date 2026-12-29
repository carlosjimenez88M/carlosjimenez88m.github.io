"""Build and execute the coherent Spanish research notebook without API calls."""
from pathlib import Path
import os

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ROOT = BASE.parents[1]
os.environ.setdefault('IPYTHONDIR', str(ROOT / '.research-cache/qotsa-evolution/ipython'))
import nbformat
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output


def md(text):
    return nbformat.v4.new_markdown_cell(text.strip())


def code(text):
    return nbformat.v4.new_code_cell(text.strip())


def build():
    cells = [md('''
# Queens of the Stone Age: cómo cambia el sentido de lo que vuelve

Cuaderno ejecutado · prueba de contexto: 28 de octubre de 2026 · revisión crítica y censo visual: 29 de octubre de 2026.

La pregunta unificadora es si una representación distingue un motivo, la relación que le da función y su cambio o persistencia. El archivo tiene 88 letras de ocho álbumes y dos instrumentales. El atlas crítico selecciona doce casos; el experimento utiliza seis canciones. Sus coberturas no son intercambiables.

Este cuaderno reconstruye cálculos y figuras desde resultados y matrices guardadas. **No hace llamadas API.** Las letras, los vectores y los recibos originales permanecen en la caché privada; las salidas publicables muestran metadatos, paráfrasis y resultados derivados. El artículo y la ficha de métodos explican teoría, selección y límites.
'''), code('''
from pathlib import Path
from collections import Counter,defaultdict
import json,hashlib,re
import numpy as np
import pandas as pd
from IPython.display import display,SVG,Markdown
ROOT=Path.cwd()
while ROOT!=ROOT.parent and not (ROOT/'research/qotsa-evolution/results/geometry.json').exists():ROOT=ROOT.parent
BASE=ROOT/'research/qotsa-evolution'; RENEW=BASE/'research-renewal'
PRIVATE=ROOT/'.research-cache/qotsa-evolution'
def load(path):return json.loads(path.read_text())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def figure(name):display(SVG(filename=str(RENEW/'figures'/name)))
albums=load(BASE/'albums.json'); songs=load(BASE/'results/songs.json'); coverage=load(BASE/'execution-coverage.json')
assert len(songs)==88 and len(albums)==8 and coverage['instrumentals']==2 and not coverage['missing']
source=load(PRIVATE/'prepared-songs.json')
source_ids={s['song_id']:{l['line_id'] for l in s['lines'] if l['text'].strip() and not l['is_section_label']} for s in source}
song_lookup={s['song_id']:s for s in songs}
display(pd.DataFrame([{'Álbum':a['title'],'Año':a['year'],'Letras':sum(s['album_id']==a['id'] for s in songs)} for a in albums]))
print('Unidad: una letra por composición; los fragmentos no son canciones históricas independientes.')
'''), md('''
## 1. Motivo, relación, modalidad y desarrollo

La prueba conserva niveles distintos: acontecimiento representado, revaloración figurada, reasignación de papel y persistencia. Fuente y naves admiten superposición contextual. Fortress cambia posesor y función de una familia de imágenes. Una petición o promesa no acredita su cumplimiento. El protocolo permite que dos descripciones estén apoyadas a la vez.
'''), code('''
design=load(RENEW/'context-probe-design.json'); preflight=load(RENEW/'context-probe-preflight-review.es.json')
freeze=load(RENEW/'context-probe-freeze.json'); inputs=load(PRIVATE/'context-probe/inputs.json')
assert design['status']=='frozen_for_execution'
assert inputs['design_sha256']==sha(RENEW/'context-probe-design.json')==freeze['frozen_design_sha256']
assert inputs['source_sha256']==sha(PRIVATE/'prepared-songs.json')
for family in ('A','B'):
    assert inputs['prototype_sha256'][family]==sha(RENEW/('prototype-set-'+family.lower()+'.json'))
assert len(inputs['windows'])==36 and len(inputs['records'])==87 and len(inputs['unique_texts'])==81
for window in inputs['windows']:
    assert len(window['line_ids'])==window['window'] and window['anchor_id'] in window['line_ids']
    case=next(c for c in design['cases'] if c['case_id']==window['case_id'])
    assert set(window['line_ids'])<=source_ids[case['song_id']]
display(pd.DataFrame([{'Caso':c['case_id'],'Canción':song_lookup[c['song_id']]['title'],'Foco':c['focus_es'],'Límite':c['limit_es']} for c in design['cases']]))
figure('renewal-narrative-types.svg')
print('Verificados contrato, fuente, prototipos y 36 ventanas antes de recalcular similitudes.')
'''), md('''
## 2. Calibración: conservar la afirmación no es compartir palabras

Los doce controles originales son anteriores a esta prueba. Se recalcula su margen a partir de las similitudes guardadas y se cuentan todas las preferencias. Dos plantillas por operación no permiten una clasificación general de encoders. Las modificaciones pueden cambiar fuerza, rol o cumplimiento sin ser contradicciones lógicas.
'''), code('''
controls=load(BASE/'control-results.json'); fixed=load(BASE/'semantic-controls.json')
assert controls['control_sha256']==sha(BASE/'semantic-controls.json')
control_table=[]
for model in controls['results']:
    assert len(model['rows'])==12
    preferred=0
    for row in model['rows']:
        margin=row['cos_preserving']-row['cos_changing']
        assert abs(margin-row['margin'])<1e-10
        assert (margin>0)==row['preferred_preserving']
        preferred+=int(margin>0)
    assert preferred==model['preference_count']
    control_table.append({'Encoder':model['encoder'],'Preferencias conservadoras':preferred,'Controles':12})
display(pd.DataFrame(control_table));figure('renewal-controls.svg')
'''), md('''
## 3. Entradas iguales y espacios separados

La prueba usa tres encoders densos a 1.024 dimensiones y dos referencias léxicas. TF–IDF se ajusta sobre todos los textos fijados, sin etiquetas. E5 usa una instrucción neutral registrada para esta fase, distinta de la del atlas del catálogo. No se promedian vectores de espacios distintos ni se comparan sus escalas absolutas.
'''), code('''
probe=load(RENEW/'context-probe-results.json'); summary=load(RENEW/'renewal-summary.json')
assert probe['design_sha256']==inputs['design_sha256'] and probe['prototype_sha256']==inputs['prototype_sha256']
vectors={}
for name in probe['encoders']:
    path=PRIVATE/'context-probe'/(name+'-'+inputs['design_sha256'][:12]+'.npz')
    matrix=np.asarray(np.load(path)['vectors'],dtype=float)
    assert len(matrix)==81 and np.isfinite(matrix).all()
    matrix=matrix/np.linalg.norm(matrix,axis=1,keepdims=True)
    assert np.max(np.abs(np.linalg.norm(matrix,axis=1)-1))<1e-10
    if name in ('small','large','e5'):assert matrix.shape==(81,1024)
    vectors[name]=matrix
lookup={r['input_id']:r for r in inputs['records']}
def vector(model,input_id):return vectors[model][lookup[input_id]['vector_index']]
def scores(model,input_id,cid,family):
    v=vector(model,input_id)
    a=float(v@vector(model,cid+'.proto.set'+family+'.fnA'))
    b=float(v@vector(model,cid+'.proto.set'+family+'.fnB'))
    return a,b,b-a
display(pd.DataFrame([{'Representación':k,'Entradas únicas':len(v),'Dimensiones':v.shape[1]} for k,v in vectors.items()]))
print('Las entradas y sus índices son idénticos; cada espacio conserva su propia geometría.')
'''), md('''
## 4. Toda la escalera de contexto, no una ventana elegida

Se recalculan ambas afinidades, el margen B−A y el contraste tardío−temprano en las 240 condiciones. Un signo no constituye una verdad exclusiva. Los perfiles pueden superponerse y las ventanas cambian también número de palabras. La palabra aislada es idéntica por construcción.
'''), code('''
assert len(probe['rows'])==240
for row in probe['rows']:
    model,cid,family,k=row['encoder'],row['case_id'],row['prototype_set'],row['window']
    for position in ('early','late'):
        input_id=cid+'.motif' if k==0 else cid+'.'+position+'.w'+str(k)
        values=scores(model,input_id,cid,family)
        for key,value in zip(('cos_A','cos_B','margin_B_minus_A'),values):assert abs(value-row[position][key])<1e-10
    assert abs(row['delta_margin']-(row['late']['margin_B_minus_A']-row['early']['margin_B_minus_A']))<1e-10
    if k==0:assert row['early']==row['late'] and abs(row['early_late_cosine']-1)<1e-8
display(pd.DataFrame(summary['context']['ships_window_effect']))
same_winner=[]
for row in probe['rows']:
    if row['case_id']=='CP02' and row['encoder'] in ('small','large') and row['window']==6:
        before=row['early']['margin_B_minus_A'];after=row['late']['margin_B_minus_A']
        assert before<0 and after<0 and row['delta_margin']>0
        same_winner.append({'Encoder':row['encoder'],'Redacción':row['prototype_set'],
                            'cos A temprano':row['early']['cos_A'],'cos A tardío':row['late']['cos_A'],
                            'cos B temprano':row['early']['cos_B'],'cos B tardío':row['late']['cos_B'],
                            'Margen temprano B−A':before,'Margen tardío B−A':after,
                            'Ganador en ambos':'A: paso distante',
                            'Desplazamiento hacia B':row['delta_margin']})
assert len(same_winner)==4
display(Markdown('**Mismo ganador, distinto margen.** En seis líneas, A queda primero en ambos pasajes, mientras aumenta B−A. En small/I también baja cos B: la mejora relativa procede de una caída mayor de cos A. Ranking, margen y afinidad individual son medidas distintas.'))
display(pd.DataFrame(same_winner))
figure('renewal-window-paradox.svg');figure('renewal-context-ladder.svg')
print('240 condiciones recalculadas; no se seleccionó la ventana o redacción de mejor resultado.')
'''), md('''
## 5. Función, superposición y persistencias

Los perfiles AA/AB/BA/BB describen el primer vecino entre dos descripciones, no una puntuación de comprensión. Se muestran desacuerdos de redacción y el menor margen absoluto: un signo diminuto no se convierte en desenlace seguro. El efecto de Fortress no aísla sintaxis porque también cambian palabras y condiciones, aprovechables por TF–IDF.
'''), code('''
dense=[r for r in probe['rows'] if r['encoder'] in ('small','large','e5') and r['window']>0]
profile_rows=[]
for case in design['cases']:
    group=[r for r in dense if r['case_id']==case['case_id']]
    assert len(group)==18
    counts=Counter(r['rank_profile_descriptive_only'] for r in group)
    profile_rows.append({'Caso':case['case_id'],'Canción':song_lookup[case['song_id']]['title'],
                         'Perfiles':dict(counts),'Δ positivo':sum(r['delta_margin']>0 for r in group),
                         'Menor margen absoluto':min(abs(r[p]['margin_B_minus_A']) for r in group for p in ('early','late'))})
assert next(r for r in profile_rows if r['Caso']=='CP03')['Perfiles']=={'AB':18}
assert next(r for r in profile_rows if r['Caso']=='CP06')['Perfiles']=={'AA':18}
display(pd.DataFrame(profile_rows));figure('renewal-context-affinities.svg')
'''), md('''
## 6. Qué aporta retirar una línea

La pérdida de afinidad B y la pérdida de margen B−A son dos medidas. Se recalculan todas las eliminaciones y las inversiones de orden, incluyendo rangos y longitudes. Quitar una línea modifica léxico y normalización; no revela atención ni causalidad interna. En Fortress quedan formulaciones equivalentes después de una eliminación individual.
'''), code('''
assert len(probe['ablations'])==180 and len(probe['reordered'])==30
for row in probe['ablations']:
    model,cid,family=row['encoder'],row['case_id'],row['prototype_set']
    full=scores(model,cid+'.late.w6',cid,family)
    dropped=scores(model,cid+'.late.w6.drop.'+row['removed_line_id'],cid,family)
    assert abs(full[1]-dropped[1]-row['impact_cos_B'])<1e-10
    assert abs(full[2]-dropped[2]-row['impact_margin'])<1e-10
    group=[r for r in probe['ablations'] if r['encoder']==model and r['case_id']==cid and r['prototype_set']==family]
    assert row['rank_impact_cos_B_among_six']==1+sum(r['impact_cos_B']>row['impact_cos_B'] for r in group)
    assert row['rank_impact_margin_among_six']==1+sum(r['impact_margin']>row['impact_margin'] for r in group)
for row in probe['reordered']:
    model,cid,family=row['encoder'],row['case_id'],row['prototype_set']
    actual=float(vector(model,cid+'.late.w6')@vector(model,cid+'.late.w6.reverse'))
    assert abs(actual-row['cos_original_reversed'])<1e-10
    assert row['same_word_count']
    if model=='tfidf_unigram':assert abs(actual-1)<1e-10
display(pd.DataFrame([v for t in summary['context']['anchor_ablation'] for v in t['rows']]))
display(pd.DataFrame(summary['context']['redundancy']))
figure('renewal-ablation-diagnostic.svg');figure('renewal-line-ablation.svg')
print('180 eliminaciones y30comparaciones de orden verificadas; rangos no son una evaluación literaria.')
'''), md('''
## 7. El grafo de lectura no decodifica vectores

Los dos lectores reciben las mismas ventanas y descripciones, sin los vectores. Cada descripción se evalúa independientemente como apoyada, no apoyada o ambigua. La recuperación es por anclajes fijados, no búsqueda autónoma. Los errores de direcciones se conservan y se excluyen solo en sus campos; la etiqueta global relation no se usa por insuficiente operacionalización.
'''), code('''
readers=load(RENEW/'context-reader-results.json')
assert len(readers['rows'])==36 and not readers['request_errors']
assert readers['contract']['context_probe_design_sha256']==inputs['design_sha256']
fields=[]
for row in readers['rows']:
    assert len(row['assessments'])==8 and not row['validation_errors']
    keys={(a['position'],a['prototype_set'],a['function']) for a in row['assessments']};assert len(keys)==8
    assert [t['node'] for t in row['trace']]==['retrieve_frozen_windows','interpret_profiles','validate_addresses']
    for item in row['assessments']:
        assert set(item['evidence'])<=set(row['exposure_ids'][item['position']])
        fields.append({'Caso':row['case_id'],'Ventana':row['window'],'Lector':row['provider'],
                       'Posición':item['position'],'Juego':item['prototype_set'],'Perfil':item['function'],
                       'Estado':item['status'],'Campo utilizable':not item['field_errors']})
frame=pd.DataFrame(fields)
assert len(frame)==288 and int(frame['Campo utilizable'].sum())==286
display(frame.groupby(['Lector','Ventana','Estado','Campo utilizable']).size().rename('Campos').reset_index())
figure('renewal-context-graph.svg')
print('36 respuestas,288 campos y2 máscaras de citas; direcciones válidas no equivalen a apoyo semántico.')
'''), md('''
## 8. Volver a la fuente para revisar los lectores

La auditoría examina todas las respuestas con seis líneas, doce respuestas y 96 campos. Su selección es posterior y no es gold ni una medida general de exactitud. Conserva ambigüedades, aceptaciones fuera del extracto y rechazos de descripciones apoyadas, sin corregir silenciosamente las salidas.
'''), code('''
source_audit=load(RENEW/'context-reader-source-audit.es.json')
display(source_audit['descriptive_audit_counts'])
display(source_audit['clear_content_issues'])
display(Markdown(source_audit['conclusion_es']))
print('La tabla conserva errores de interpretación además de errores de dirección; ningún voto crea verdad.')
'''), md('''
## 9. Doce casos a través de ocho publicaciones

El atlas de fuentes se fijó sin mirar los nuevos vectores. Sigue huellas del vínculo, soluciones y condiciones, autoridad y precio de lo deseado. Cada caso conserva pasajes y contraprueba. La selección no mide frecuencias, no interpola años y no convierte los discos en capítulos de una persona.
'''), code('''
atlas=load(RENEW/'temporal-argument-atlas.es.json')
assert len(atlas['albums'])==8 and sum(len(a['cases']) for a in atlas['albums'])==12
assert atlas['source_prepared_sha256']==sha(PRIVATE/'prepared-songs.json')
all_ids=set().union(*source_ids.values())
refs=set(re.findall(r'Q[0-9]{4}T[0-9]{2}L[0-9]{3}',json.dumps(atlas,ensure_ascii=False)))
assert refs<=all_ids
display(pd.DataFrame([{'Año':a['year'],'Álbum':a['title'],'Canción':c['title'],'Tipo':c['development_type'],
                       'Operación':c['operation_es'],'Límite':c['limit_es']} for a in atlas['albums'] for c in a['cases']]))
figure('renewal-temporal-atlas.svg')
print('Fuentes del atlas verificadas; el número de casos elegidos no es una prevalencia.')
'''), md('''
## 9b. Seis subtemas: del caso escogido al censo de las 88 letras

La tesis del artículo distingue reconocer un coste, declarar una salida y afrontar su resto. Los casos permiten describir esas operaciones; para preguntar cuántas letras reciben una categoría hay que cambiar de unidad. Este censo explora seis relaciones en las ocho publicaciones con dos lectores automáticos y sin cuota competitiva de etiquetas. Las categorías proceden de una rúbrica posterior a la exploración del archivo: no son seis descubrimientos de BERTopic ni una extracción directa de los embeddings.

La tabla conserva **ambos lectores / al menos uno / total de letras**. La distancia entre intersección y unión describe desacuerdo sobre presencia. Otra columna distingue los desacuerdos entre los tres estados —presente, ambiguo y ausente—: ambos recuentos pueden diferir. Un estado ambiguo no cuenta como presencia. Ninguna banda es un intervalo de confianza o probabilidad de verdad; el acuerdo también puede compartir errores.
'''), code('''
subtopics=load(BASE/'results/subtopic-analysis.json')
subtopic_readings=load(BASE/'results/subtopic-readings.json')
subtopic_audit=load(BASE/'results/subtopic-method-audit.es.json')
visual_manifest=load(RENEW/'new-visual-manifest-20261029.json')
assert subtopics['n_songs']==88 and subtopics['n_readers']==2 and subtopics['n_subtopics']==6
assert subtopics['competitive_cap'] is None and subtopic_readings['contract']['competitive_label_cap'] is None
assert subtopics['source_sha256']==sha(BASE/'results/subtopic-readings.json')
assert subtopics['rubric_sha256']==sha(BASE/'subtopic-rubric.json')
assert visual_manifest['source_sha256']==sha(BASE/'results/subtopic-analysis.json')
assert visual_manifest['semantic_audit_sha256']==sha(BASE/'results/subtopic-method-audit.es.json')
judgments={}
for row in subtopic_readings['rows']:
    assert row['song_id'] in song_lookup
    assert len(row['parsed']['subtopics'])==6
    for item in row['parsed']['subtopics']:
        key=(row['song_id'],row['provider'],item['id'])
        assert key not in judgments and item['status'] in ('present','ambiguous','absent')
        judgments[key]=item['status']
assert len(subtopic_readings['rows'])==176 and len(judgments)==1056
census=[]
for subtopic in subtopics['subtopics']:
    for album in subtopic['albums']:
        song_set={s['song_id'] for s in songs if s['album_id']==album['album_id']}
        assert len(song_set)==album['n']
        detections={provider:{sid for sid in song_set if judgments[(sid,provider,subtopic['id'])]=='present'}
                    for provider in ('openai','anthropic')}
        both=len(detections['openai'] & detections['anthropic'])
        either=len(detections['openai'] | detections['anthropic'])
        different_status=sum(judgments[(sid,'openai',subtopic['id'])]!=judgments[(sid,'anthropic',subtopic['id'])]
                             for sid in song_set)
        assert both==album['present_both'] and either==album['present_either']
        assert len(song_set)-different_status==album['same_status']
        for provider in ('openai','anthropic'):
            assert len(detections[provider])==album['providers'][provider]['present']
        census.append({'Año':album['year'],'Álbum':album['album'],'Subtema':subtopic['id'],
                       'Relación':subtopic['label_es'],'N':album['n'],
                       'Mini presentes':len(detections['openai']),'Haiku presentes':len(detections['anthropic']),
                       'Ambos':both,'Al menos uno':either,'Desacuerdo presencia':either-both,
                       'Desacuerdo de estado':different_status,'Ambos–unión / N':f'{both}–{either} / {album["n"]}'})
census_frame=pd.DataFrame(census)
assert len(census_frame)==48
display(Markdown('**Ocho álbumes × seis relaciones.** Cifras originales, verificadas contra los 1.056 estados guardados.'))
display(census_frame.pivot(index=['Año','Álbum'],columns='Subtema',values='Ambos–unión / N'))
display(census_frame[['Año','Subtema','Relación','N','Mini presentes','Haiku presentes','Ambos','Al menos uno','Desacuerdo presencia','Desacuerdo de estado']])
display(SVG(filename=str(RENEW/'specialist_figures/revision-subtopics-by-album.svg')))
print('48 celdas álbum/subtema verificadas; la unión de detecciones no estima presencia verdadera.')
'''), md('''
## 9c. Una curva que dejó de sostener su primera interpretación

El censo sugería un aumento de remedios de 2017 a 2023: mini marcó 3/9 y 6/10; Haiku, 6/9 y 9/10. La revisión posterior examinó las 19 letras completas de esos dos discos y exigió una intervención identificada y un vínculo explícito con modificar un estado interno. Encontró **tres apoyos claros por disco**, además de dos y tres casos de frontera respectivamente. No reemplaza las etiquetas primarias ni valida los otros subtemas o las restantes 69 canciones.

Una fiebre que cede no identifica por sí sola el medio que la hizo ceder. Una petición de curación sí tematiza una intervención aunque no acredite eficacia. Las maneras de prescribir, pedir o impugnar ayuda pueden cambiar sin que haya crecido su presencia estricta. Este caso conecta la medición con la tesis del artículo: estado, operación y resultado deben conservarse separados antes de contar su evolución.
'''), code('''
strict_audit=subtopic_audit['auditoria_semantica_ST06_dos_albumes']
assert strict_audit['no_recodifica_primarios'] and strict_audit['no_es_gold']
assert len(strict_audit['casos'])==19
audit_table=[]
for album in strict_audit['resumen_por_album']:
    cases=[c for c in strict_audit['casos'] if c['year']==album['year']]
    counts=Counter(c['audit_support'] for c in cases)
    assert len(cases)==album['n'] and counts==Counter(album['audit'])
    assert counts['supported']==3
    st06=census_frame[(census_frame['Subtema']=='ST06') & (census_frame['Año']==album['year'])].iloc[0]
    assert int(st06['Mini presentes'])==album['readers']['openai']['present']
    assert int(st06['Haiku presentes'])==album['readers']['anthropic']['present']
    audit_table.append({'Año':album['year'],'N':album['n'],
                        'Mini presentes':album['readers']['openai']['present'],
                        'Haiku presentes':album['readers']['anthropic']['present'],
                        'Apoyos estrictos':counts['supported'],'Frontera':counts['borderline'],
                        'No sostenidos':counts['unsupported'],
                        'Proporción estricta':counts['supported']/album['n'],
                        'Incluyendo todas las fronteras':(counts['supported']+counts['borderline'])/album['n']})
display(pd.DataFrame(audit_table))
display(Markdown(strict_audit['conclusion_es']))
display(Markdown(strict_audit['hallazgo_funcional_es']))
print('Auditoría posterior: 19 letras, no muestra independiente ni recodificación del censo primario.')
'''), md('''
## 10. Referencia aleatoria del RAG anterior

La comparación anterior se conserva como otra fase. Una tarea obtiene todos los bloques disponibles y otra obtiene cuatro de cinco. El azar con la misma diversificación ya completa casi dos de seis tareas. Por ello, exposición de anclajes no se convierte en victoria narrativa de recuperación, y no valida la política de búsqueda sugerida en el nuevo artículo.
'''), code('''
reference=load(RENEW/'rag-random-reference.json')
assert abs(np.mean([r['random_expected_anchor_fraction'] for r in reference['rows']])-reference['aggregate']['random_expected_mean_anchor_fraction'])<1e-12
assert abs(sum(r['random_probability_complete_anchors'] for r in reference['rows'])-reference['aggregate']['random_expected_complete_tasks'])<1e-12
display(pd.DataFrame([{'Tarea':r['task_id'],'Candidatos':r['candidate_blocks'],'Elegidos':r['selected_blocks'],
                       'Azar: fracción anclajes':r['random_expected_anchor_fraction'],
                       'Azar: probabilidad todos':r['random_probability_complete_anchors']} for r in reference['rows']]))
display(reference['aggregate'])
'''), md('''
## 11. Cierre de ejecución y alcance

El estudio separa reconocimiento del coste, decisión y resto. Las comparaciones de huella, declaración y acceso conservan diferencias de modalidad y objetos. Las mediciones vectoriales son contrastes construidos con perfiles visibles; no originan las lecturas ni constituyen un eje de madurez. La revisión por tres especialidades y sus nuevas visualizaciones quedan incorporadas en este cuaderno.
'''), code('''
validation=load(RENEW/'context-probe-validation.json')
assert validation['passed'] and validation['frozen_inputs_unchanged'] and validation['no_truncation']
ledger=load(PRIVATE/'ledger.json')
total=sum(r.get('cost_usd',0) for r in ledger['entries'])
reserved=sum(r['reserved_usd'] for r in ledger['entries'] if r['status'] in ('reserved','unknown'))
assert total<5 and reserved==0
display({'Cobertura lírica':88,'Casos del atlas':12,'Casos del experimento':6,
         'Textos únicos nuevos':81,'Afinidades':240,'Ablaciones':180,'Inversiones':30,
         'Lecturas nuevas':36,'Coste acumulado registrado USD':total,'Reservas pendientes':reserved})
print('Reconstrucción terminada sin llamadas API; las salidas quedan incorporadas en este archivo.')
''')]

    # Secondary analysis uses only the frozen vectors and existing sources.
    # It is explicitly retrospective, not a new preregistered experiment.
    cells[-2:-2] = [md('''
## 10b. La geometría de la pregunta que escribimos

La revisión de NLP reexpresa exactamente los mismos vectores. Los ejes de suma y contraste de dos prototipos unitarios son ortogonales; permiten reconstruir ambas afinidades. No representan dimensiones nativas con nombres literarios. El residuo no es significado perdido. Se conserva cada caso, modelo y redacción para evitar seleccionar solo la geometría llamativa.
'''), code('''
geometry=load(RENEW/'narrative-nlp-geometry.json')
assert len(geometry['bases'])==60 and len(geometry['points'])==360 and len(geometry['paired_displacements'])==180
assert len(geometry['wording_direction_comparisons'])==30
for point in geometry['points']:
    model,cid,family=point['encoder'],point['case_id'],point['prototype_set']
    a=vector(model,cid+'.proto.set'+family+'.fnA');b=vector(model,cid+'.proto.set'+family+'.fnB')
    s=(a+b)/np.linalg.norm(a+b);d=(b-a)/np.linalg.norm(b-a)
    assert abs(s@d)<1e-10
    v=vector(model,point['input_id']);x=float(v@s);y=float(v@d)
    assert abs(x-point['sum_axis_coordinate'])<1e-10 and abs(y-point['contrast_axis_coordinate'])<1e-10
    assert abs(np.linalg.norm(v-x*s-y*d)-point['residual_norm'])<1e-10
    ca=(np.linalg.norm(a+b)*x-np.linalg.norm(b-a)*y)/2
    cb=(np.linalg.norm(a+b)*x+np.linalg.norm(b-a)*y)/2
    assert abs(ca-point['cos_A'])<1e-10 and abs(cb-point['cos_B'])<1e-10
for row in geometry['paired_displacements']:
    model,cid,family,k=row['encoder'],row['case_id'],row['prototype_set'],row['window']
    early=vector(model,cid+'.early.w'+str(k));late=vector(model,cid+'.late.w'+str(k));delta=late-early
    a=vector(model,cid+'.proto.set'+family+'.fnA');b=vector(model,cid+'.proto.set'+family+'.fnB')
    s=(a+b)/np.linalg.norm(a+b);d=(b-a)/np.linalg.norm(b-a)
    assert abs(np.linalg.norm(delta)-row['chord_distance_full'])<1e-10
    projected=float((delta@s)**2+(delta@d)**2)
    if float(delta@delta)>1e-20:
        assert abs(projected/float(delta@delta)-row['squared_displacement_fraction_in_plane'])<1e-9
    else:
        assert row['squared_displacement_fraction_in_plane'] is None
for row in geometry['wording_direction_comparisons']:
    model,cid=row['encoder'],row['case_id'];ds=[]
    for family in ('A','B'):
        d=vector(model,cid+'.proto.set'+family+'.fnB')-vector(model,cid+'.proto.set'+family+'.fnA')
        ds.append(d/np.linalg.norm(d))
    assert abs(float(ds[0]@ds[1])-row['contrast_direction_cosine'])<1e-10
display(pd.DataFrame(geometry['wording_direction_comparisons']))
display(SVG(filename=str(RENEW/'specialist_figures/specialist-measurement-walkthrough.svg')))
print('360 puntos,180 desplazamientos y30 comparaciones de redacciones recalculados sin APIs.')
'''), md('''
## 10c. Lo afirmado, lo proyectado y lo que vuelve

Ocho mapas críticos posteriores al experimento conservan actores, modalidades, niveles y referencias. Designer permite comparar la declaración de no repetirse con su retorno verbal. En Parade se conserva además el pasaje de identidad relacional que sigue a las cadenas cortadas. Emotion afirma una transición figurada y una partida mientras retirar el perfume sigue siendo un proyecto. Suture puede dirigir la fotografía al propio yo; no se presupone el mismo vínculo entre canciones.

Los mapas no son extracción del encoder ni una codificación exhaustiva de88 letras. Sus conexiones son relaciones interpretadas de pasajes, no causalidad o identidad biográfica. Las figuras conservan la separación entre oferta, deuda y rescate rechazado.
'''), code('''
maps=load(RENEW/'literary-state-maps.es.json')
assert maps['source_prepared_sha256']==sha(PRIVATE/'prepared-songs.json')
assert len(maps['cases'])==8
atlas_ids={c['song_id'] for album in atlas['albums'] for c in album['cases']}
map_ids={c['song_id'] for c in maps['cases']}
probe_ids={c['song_id'] for c in design['cases']}
assert len(atlas_ids&map_ids)==5 and len(atlas_ids|map_ids)==15
assert map_ids&probe_ids=={'Q2017T04'}
display({'Atlas':12,'Mapas':8,'Compartidas atlas/mapas':5,'Canciones distintas atlas/mapas':15,
         'Única coincidencia mapas/prueba vectorial':'Fortress'})
nodes=[n for c in maps['cases'] for n in c['nodes']]
edges=[e for c in maps['cases'] for e in c['edges']]
assert len(nodes)==41 and len(edges)==33
for case in maps['cases']:
    ids={n['id'] for n in case['nodes']}
    for node in case['nodes']:assert set(node['source_ids'])<=source_ids[case['song_id']]
    for edge in case['edges']:assert edge['from'] in ids and edge['to'] in ids
display(pd.DataFrame([{'Canción':c['title'],'Año':c['year'],'Resultado y modalidad':c['outcome_es'],'Resto':c['residue_es']} for c in maps['cases']]))
for name in ('specialist-declaration-and-return.svg','specialist-traces-and-outcomes.svg','specialist-access-relations.svg'):
    display(SVG(filename=str(RENEW/'specialist_figures'/name)))
lab=load(RENEW/'narrative-explorer.json')
print('8 casos,41 nodos y33 relaciones de fuente verificados; el explorador conserva resultados guardados.')
''')]

    shell = InteractiveShell.instance()
    count = 0
    for cell in cells:
        if cell.cell_type != 'code':
            continue
        count += 1
        with capture_output() as capture:
            result = shell.run_cell(cell.source, store_history=False)
        error = result.error_before_exec or result.error_in_exec
        if error:
            raise RuntimeError('Notebook failed in code cell ' + str(count)) from error
        outputs = []
        if capture.stdout:
            outputs.append(nbformat.v4.new_output('stream', name='stdout', text=capture.stdout))
        if capture.stderr:
            outputs.append(nbformat.v4.new_output('stream', name='stderr', text=capture.stderr))
        for item in capture.outputs:
            outputs.append(nbformat.v4.new_output('display_data', data=item.data, metadata=item.metadata))
        cell.execution_count, cell.outputs = count, outputs
    notebook = nbformat.v4.new_notebook(cells=cells, metadata={
        'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
        'language_info': {'name': 'python'},
        'research_phase': 'frozen-context-probe-and-retrospective-census-review-2026-10-29'})
    nbformat.validate(notebook)
    target = BASE / 'analisis-qotsa-es.ipynb'
    nbformat.write(notebook, target)
    print('Executed', count, 'code cells;', target.name, '; no API calls.')


if __name__ == '__main__':
    build()

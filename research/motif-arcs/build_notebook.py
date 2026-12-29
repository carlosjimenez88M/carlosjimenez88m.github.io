"""Execute the Spanish critical notebook locally from saved provider results.

No API calls. IPython execution captures rich outputs without opening sockets.
"""
from pathlib import Path
import nbformat
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
OUT=HERE/'analisis-comparativo-es.ipynb'
def md(s):return nbformat.v4.new_markdown_cell(s.strip())
def code(s):return nbformat.v4.new_code_cell(s.strip())

cells=[md('''
# Cuando vuelve el motivo, ¿vuelve también su significado?
## Arcos argumentales puestos a prueba con LangGraph

¿Cuándo una imagen, un estribillo o una postura simplemente se repite y cuándo adquiere otro sentido por lo que ocurrió entre sus apariciones?

La primera versión medía principalmente herramientas. Esta revisión vuelve a las letras: separa el enunciado, su función, la voz que lo sostiene y los hechos o conocimientos que podrían modificarlo. Las comparaciones son cuatro álbumes escogidos y ocho retornos seleccionados después del piloto. No son una muestra representativa ni una confirmación reservada de las hipótesis.

Este cuaderno ejecuta cálculos sobre las salidas y vectores ya guardados. No llama APIs. Las letras completas y recibos permanecen en la caché privada; las figuras públicas contienen metadatos y paráfrasis originales. La ejecución local captura resultados en cada celda.
'''),md('''
## 1. Un cambio de estado y un cambio de lectura

La distinción de [Hühn entre evento y eventfulness](https://www-archiv.fdm.uni-hamburg.de/lhn/node/39.html) ayuda a separar una transformación en el mundo narrado de la importancia que le atribuye un lector. Una promesa no prueba su cumplimiento; una liberación imaginada no prueba una fuga. La posición que reaparece puede seguir siendo la misma mientras el lector dispone de una objeción nueva.

El trabajo de [Margulis sobre repetición](https://collaborate.princeton.edu/en/publications/repetition/) da contexto a la pregunta por cómo se percibe un retorno. Este análisis observa letras; no mide la melodía, la interpretación vocal ni una respuesta de oyentes.
'''),code('''
from pathlib import Path
import json
import pandas as pd
from IPython.display import display, SVG, Markdown
ROOT=Path.cwd()
while ROOT!=ROOT.parent and not (ROOT/'research/motif-arcs/results/extension-v2-analysis.json').exists():
    ROOT=ROOT.parent
BASE=ROOT/'research/motif-arcs'
RESULTS=BASE/'results'
FIG=ROOT/'static/img/motif-arcs'
def load(name):return json.loads((RESULTS/name).read_text())
def figure(name):display(SVG(filename=str(FIG/name)))
a=load('extension-v2-analysis.json')
pilot=load('analysis.json')
readings=load('extension-v2-readings.json')
v1=load('extension-readings.json')
songs=load('songs.json')
songmap={s['song_id']:s for s in songs}
albums=json.loads((BASE/'albums.json').read_text())
cases=json.loads((BASE/'extension-cases.json').read_text())
notes=json.loads((BASE/'close-reading-notes.json').read_text())
display(pd.DataFrame([{'Artista':x['artist'],'Álbum':x['title'],'Año':x['year'],
                       'Pistas':len(x['tracks']),
                       'Con letra':sum(not t['is_instrumental'] for t in x['tracks'])} for x in albums]))
print('54 pistas, 53 letras; 369 bloques ordenados, 363 textos únicos.')
'''),md('''
## 2. Beatles: la diferencia entre perseverar, reconocer y valorar

«And I Love Her» es un control de constancia. El hablante afirma reciprocidad y permanencia, pero no relata una crisis que luego haya superado. Su cercanía al ser amado puede condicionar la afirmación, sin convertirla en un giro consumado. En cambio, «I'm Happy Just to Dance with You» termina haciendo explícito el amor junto al estribillo. No hace falta que desaparezca el límite físico para que el baile adquiera otra función. La posibilidad ya estaba anticipada: es reconocimiento, no una conversión surgida de la nada.

En «Something» corrijo mi interpretación inicial: el compromiso ya estaba formulado en presente. Admitir desconocimiento sobre el crecimiento futuro no demuestra que se retire una garantía. Ambos modelos mantienen la etiqueta estable; el apoyo más sólido es la coexistencia entre apego presente y límite del saber.

«You Never Give Me Your Money» ofrece una revaloración más explícita: la falta de destino ligada al agotamiento de recursos se asocia luego con alivio. Una misma condición puede valorarse como falta de oportunidades o ausencia de obligaciones. No podemos transformar el montaje de escenas en la biografía continua de un solo protagonista sin evidencia adicional.
'''),code('''
figure('es/beatles-returns.svg')
beatles_ids={c['case_id'] for c in cases[:4]}
display(pd.DataFrame([{'Caso':songmap[r['song_id']]['title'],'Proveedor':r['provider'],
                       'Relación':r['parsed']['relation'],'Voz objetivo':r['parsed']['voice'],
                       'Estado del evento':r['parsed']['event']}
                      for r in readings if r['policy']=='ordered_song' and r['case_id'] in beatles_ids]))
'''),md('''
## 3. Metallica: reconocer la dominación no equivale a salir de ella

En «Master of Puppets», una declaración de control rodea un reclamo por promesas incumplidas. El controlador no tiene por qué cambiar de postura para que la voz dependiente cambie la lectura de su retorno. El mandato puede persistir precisamente después de haber sido cuestionado. El arco no necesita regalarle una salida al personaje.

Esto también cuestiona nuestro instrumento: en la primera pasada abierta ambos lectores llamaban recontextualizado al retorno con toda la canción. En la segunda pasada, que fija objetivos y agrega reglas de vinculación y abstención, ambos lo llaman estable. No se aisló el efecto de una sola instrucción; la comparación muestra sensibilidad a la tarea revisada. Conservamos ambas ejecuciones. No elegimos una como verdad porque se acerque más a la hipótesis editorial.

«Welcome Home (Sanitarium)» pone en disputa la supuesta protección y la coerción. La petición de que dejen en paz a quien habla se repite junto a resistencia colectiva y amenaza de violencia. La ira inicial impide una narración sencilla de pasividad seguida por agencia. La garantía institucional de cuidado es una afirmación de una voz; el analista no debe convertirla en un hecho neutral.
'''),code('''
figure('es/metallica-returns.svg')
comparison=[]
for provider in ['openai','anthropic']:
    for version,rows in [('v1 sin objetivos vinculados',v1),('v2 con objetivos vinculados',readings)]:
        r=next(x for x in rows if x['case_id']=='master_address' and x['provider']==provider and x['policy']=='ordered_song')
        comparison.append({'Proveedor':provider,'Contrato':version,'Relación':r['parsed']['relation'],
                           'Voz':r['parsed']['voice'],'IDs expuestos':r['exposure_ids']})
display(pd.DataFrame(comparison))
'''),md('''
## 4. Maluma y Farina: quién tiene derecho a responder

«HP» mantiene el rechazo a buscar pareja después de una traición. La visibilidad ante el ex puede tensionar el deseo de olvidarlo, pero no demuestra que la mujer cambie de postura. La oferta final del observador tampoco prueba que ella la acepte.

En «Puesto Pa' Ti», el compromiso que ofrece una voz recibe una respuesta de otra. La experiencia de abandono y las razones de rechazo importan: el ofrecimiento no compra el derecho a la reconciliación. La fórmula que vuelve se convierte en objeto de disputa. Es el caso más directo de esta selección para observar recontextualización dialógica.

En la primera pasada, los dos lectores con búsqueda densa fundían pasajes de súplica y rechazo en una sola voz que se aproxima a reconciliarse. Estaban de acuerdo y perdían la discusión de la canción. En la segunda, con todos los bloques conservados y objetivos fijos, ambos reconocen roles distintos. El consenso sobre etiquetas no sustituye una comprobación de atribución.
'''),code('''
figure('es/maluma-returns.svg')
for version,rows in [('v1, elección abierta',v1),('v2, par fijo',readings)]:
    display(Markdown('**'+version+'**'))
    display(pd.DataFrame([{'Proveedor':r['provider'],'Contexto':r['policy'],
                           'Relación':r['parsed']['relation'],'Voz':r['parsed']['voice'],
                           'Citas expuestas':r['validation']['valid']}
                          for r in rows if r['case_id']=='puesto_reply']))
'''),md('''
## 5. Lo que comparten los álbumes y lo que no conviene promediar

El perfil cuenta un motivo una vez por canción cuando tiene referencias existentes de esa canción. Son categorías fijadas, no tópicos descubiertos por BERTopic. Los lectores podían escoger motivos salientes: una categoría no elegida no significa ausencia.

Control aparece en 7/7 y 6/7 pistas líricas de Metallica; vínculo aparece en 13/13 y 9/13 de A Hard Day's Night y 14/16 y 9/16 de 11:11. Son puntos de entrada. No definen la función del retorno. Autonomía en Abbey Road varía de 3/17 a 12/17 según el proveedor. En 11:11, ambos suelen escoger control, pero difieren en tratarlo como medio, ambivalencia u obstáculo. Promediarlos ocultaría el problema interpretativo.
'''),code('''
figure('motif-comparison.svg')
profile=[]
for p in a['profiles']:
    for motif in ['bond','control','autonomy']:
        profile.append({'Álbum':next(x['title'] for x in albums if x['id']==p['album_id']),
                        'Proveedor':p['provider'],'Motivo':motif,
                        'Canciones con referencia válida':p['motifs'][motif]['n'],
                        'Pistas líricas':p['lyrical_tracks']})
display(pd.DataFrame(profile))
'''),md('''
## 6. Geometría: los ecos y el orden

Se promedian y normalizan los cuatro bloques únicos de And I Love Her y se conserva el bloque de mayor similitud por pista de Abbey Road. Bajo ese máximo, Something queda primero en ambos tamaños. No es un promedio entre canciones completas; el número de bloques por pista puede afectar este criterio.

Las matrices de recurrencia muestran ecos dentro de la canción. El par elegido de Puesto Pa' Ti tiene coseno 0,896/0,885. Sus bloques mezclan la respuesta negada y la fórmula original: no es una prueba que aísle negación ni demuestra incapacidad general del encoder. Un bloque parecido puede contener una objeción.

Un promedio de embeddings de bloques tampoco conserva su secuencia: invertir el orden conserva el mismo promedio. Esta invariancia pertenece a la agregación, no implica que el encoder ignore el orden de palabras dentro de un bloque.
'''),code('''
figure('and-i-love-her-neighbors.svg')
figure('return-embedding-matrices.svg')
display(pd.DataFrame([{'Caso':songmap[g['song_id']]['title'],'Embedding':g['model'],
                       'Coseno extremos':round(g['endpoint_cosine'],3),
                       'Diferencia máxima de promedio al invertir bloques':g['order_reverse_mean_max_abs_delta']}
                      for g in a['geometry']]))
assert all(g['order_reverse_mean_max_abs_delta'] < 1e-12 for g in a['geometry'])
'''),code('''
figure('pca-variance.svg')
'''),md('''
## 7. Un flujo que vuelve trazable la comparación

El trabajo [ChronoRAG](https://arxiv.org/abs/2508.18748) motiva preservar relaciones temporales en recuperación narrativa; [NAREOR](https://arxiv.org/abs/2104.06669) ayuda a distinguir presentación y secuencia de los sucesos. No importamos sus resultados como si fueran validación de letras.

El grafo v2 recupera candidatos con embeddings small de la letra original, aplica una de tres políticas, vincula el par exacto al enunciado, interpreta y comprueba direcciones. La comparación entre proveedores se hace fuera del grafo. No es un agente autónomo que descubre el puente correcto.

Las tres políticas son dos bloques densos, dos extremos escogidos y toda la canción en orden. No tienen el mismo presupuesto de entrada. Los dos últimos conservan los objetivos por construcción. Que la cobertura sea mayor no es una victoria literaria ni una mejora demostrada a igual costo.
'''),code('''
figure('targeted-langgraph-workflow.svg')
figure('return-evidence-exposure.svg')
'''),md('''
## 8. Una dirección no equivale a haber leído su texto

La búsqueda densa conserva los dos objetivos en 3/8 casos. En ocho de dieciséis respuestas hay una cita a un bloque cuyo texto no fue expuesto. El identificador aparece en la pregunta: los modelos pueden repetirlo sin contar con su evidencia. No atribuimos esto necesariamente a reconocimiento de memoria; observamos el desajuste entre ID y texto suministrado.

De diez respuestas con algún objetivo ausente, siete dan una relación sustantiva a pesar de la instrucción de abstenerse. Dos de las tres abstenciones también citan material ausente. Se trata de un defecto del contrato de evidencia, no de un fallo de descarga.
'''),code('''
rows=[]
for policy in ['dense_top2','endpoints','ordered_song']:
    rr=[r for r in readings if r['policy']==policy]
    missing=[r for r in rr if r['endpoint_coverage']<1]
    agreement=sum(len({r['parsed']['relation'] for r in rr if r['case_id']==c['case_id']})==1 for c in cases)
    rows.append({'Política':policy,'Respuestas':len(rr),
                 'Contrato de citas y objetivos aprobado':sum(r['validation']['valid'] and r['target_binding_valid'] for r in rr),
                 'Citas a texto no expuesto':sum('unexposed_citation' in r['validation']['errors'] for r in rr),
                 'Objetivo ausente':len(missing),
                 'Relación sustantiva con objetivo ausente':sum(r['parsed']['relation']!='insufficient' for r in missing),
                 'Acuerdo bruto entre proveedores':f'{agreement}/8'})
display(pd.DataFrame(rows))
assert rows[0]['Citas a texto no expuesto']==8
assert rows[0]['Relación sustantiva con objetivo ausente']==7
assert rows[0]['Contrato de citas y objetivos aprobado']==7
assert rows[1]['Contrato de citas y objetivos aprobado']==16
assert rows[2]['Contrato de citas y objetivos aprobado']==16
figure('targeted-rag-comparison.svg')
'''),md('''
## 9. Criticar el acuerdo y el instrumento

Con todos los bloques conservados, los dos modelos coinciden en la relación de los ocho casos: cuatro estables y cuatro recontextualizados. En cambio, coinciden en voz objetivo en siete y en el estado del evento sólo en dos. El campo de evento es demasiado amplio: puede referirse a enunciar una postura, a vivir una situación o a realizar un resultado. Su desacuerdo revela un problema del contrato además de posibles errores de lectura.

La primera pasada permitía seleccionar retornos diferentes. La v2 fija objetivos después de detectar esa ambigüedad; por tanto no es confirmación reservada. Conservamos el cambio y ambas salidas. No hacemos una votación que convierta consistencia en verdad.
'''),code('''
full=[r for r in readings if r['policy']=='ordered_song']
for field in ['relation','voice','event']:
    count=sum(len({r['parsed'][field] for r in full if r['case_id']==c['case_id']})==1 for c in cases)
    print(field, f'{count}/8')
print('Celdas v2:',a['n_cells'],'condiciones distintas:',a['n_unique_input_conditions'],
      'recibos de proveedor distintos:',a['n_unique_provider_receipts'])
print('Estimación local acumulada USD:',round(load('convergence-control-receipts.json')['ledger']['accounted_usd'],6))
figure('embeddings-to-rag.svg')
'''),md('''
## Conclusiones

**La comparación más clara de revaloración** está en You Never Give Me Your Money: la misma falta de destino puede ser limitación o alivio. **La prueba más exigente para distinguir reconocimiento y resultado** está en Master of Puppets: el reclamo no basta para demostrar salida ni cambio del controlador. **El caso más directo de disputa sobre una fórmula** está en Puesto Pa' Ti: el retorno tiene que conservar el derecho de otra voz a negarlo. Son criterios distintos; no constituyen un ranking de artistas.

Los controles importan. And I Love Her y HP mantienen su posición; la constancia no es vacuidad artística. I'm Happy Just to Dance with You reconoce algo ya anticipado. Something permite discutir el alcance de un compromiso sin imponer que todo matiz sea un giro.

Los embeddings identifican ecos, pero el coseno de bloques no decide si dos voces están de acuerdo. Promediarlos pierde el orden. El RAG necesita las apariciones concretas y la evidencia que modifica su lectura; citar un identificador suministrado en la pregunta puede esconder que faltó el pasaje. El flujo hace ese defecto visible y separa dirección existente, texto expuesto y apoyo interpretativo.

Este estudio aporta un modo de leer y poner a prueba retornos concretos, con resultados que también cuestionan nuestras categorías. No demuestra una evolución general de la música popular ni convierte las interpretaciones del autor o de dos proveedores en etiquetas de referencia. Su conclusión más defendible es que el significado de un retorno depende de qué función evaluamos, quién habla y qué evidencia permite conectar sus apariciones.
''')]
# Add the source-position review before the conclusions without changing saved API results.
cells.insert(1,md("""
**Nota de la revisión especializada.** Los bloques tienen hasta seis líneas retenidas de dos o más palabras. Se excluyeron líneas de una palabra y rótulos de sección: la condición de todos los bloques no equivale a la letra íntegra. Las políticas modifican cantidad y selección; no hay una condición de texto reordenado. El experimento no aísla el efecto causal del orden ni de un puente.
"""))
cells.insert(-1,md("""
## Auditoría de la ubicación del contexto

Tres listas editoriales antiguas incluían material posterior al retorno: You Never Give Me Your Money, Sanitarium y HP. Las figuras corregidas conservan el par objetivo y no presentan ese material como un suceso intermedio. En el caso del dinero, los extremos son contiguos y la revaloración está dentro del bloque que vuelve. El nombre heredado between en las salidas no garantiza que una cita sea temporalmente intermedia.
"""))
cells.insert(-1,code("""
audit=load('specialist-audit.json')
display(pd.DataFrame([{'Caso':x['case_id'],'Primera aparición':x['first'],'Retorno':x['return'],
                      'Bloques estrictamente intermedios':x['strictly_intervening_blocks'],
                      'Contexto editorial posterior':', '.join(x['legacy_editorial_bridge_ids_by_actual_position']['after_return']) or 'ninguno'}
                     for x in audit['context_positions']]))
assert audit['cases_with_post_return_context']==3
assert not audit['causal_order_effect_tested']
"""))
# The new diagnostic is executed from saved receipts; rebuilding never calls APIs.
for cell in [md('''
## Convergencia: cuatro relaciones que no debemos promediar

La cercanía geométrica, la compatibilidad de proposiciones, el desarrollo de un motivo y el acuerdo entre lectores son observaciones distintas. Las trayectorias comparan cada bloque con un anclaje fijo: subir significa mayor coseno, no aceptar una idea. Las relaciones de voz, tiempo y modalidad necesitan una lectura atribuida. Un mapa editorial las expone como hipótesis discutibles y localizadas en fuentes, sin fingir que sus posiciones fueron aprendidas.
'''),code('''
conv=load('convergence-analysis.json')
figure('convergence-endpoints.svg')
figure('convergence-trajectories.svg')
display(pd.DataFrame(conv['agreement']['summary']).query("policy != 'dense_top2'")
        [['policy','field','agreement_n','eligible_pairs']])
figure('convergence-agreement.svg')
assert conv['agreement']['transition_summary']['relation']['changed_n'] == 2
'''),md('''
De los extremos a todos los bloques, 14/16 etiquetas de relación permanecen iguales. Los dos cambios pertenecen a Puesto Pa’ Ti. El acuerdo de relación pasa de 7/8 a 8/8, el de voz de 8/8 a 7/8 y el de suceso de 3/8 a 2/8. No es un tratamiento aislado del orden ni son repeticiones independientes. El campo de suceso mezcla realización, referencia temporal, modalidad y discurso citado: también debemos corregir el instrumento.
'''),code('''
figure('convergence-theme-overlap.svg')
display(pd.DataFrame(conv['motif_coselection']['by_album_motif'])
        .query("motif in ['bond','control','autonomy']"))
figure('convergence-argument-map.svg')
'''),md('''
## Control nuevo: qué conserva el parecido cuando cambia una afirmación

Se fijaron 56 frases originales antes de obtener vectores, con SHA256 de diseño en recibos: cuatro situaciones traducidas en inglés y español, cada una con afirmación, paráfrasis, negación y cambios de participante, tiempo, modalidad y tema. Los participantes sustituidos son distintos y las negaciones se leen con el mismo alcance y momento. El cambio de tiempo o modalidad no se etiqueta como contradicción. La negación conserva más léxico que la paráfrasis: el diseño expone ese contraste, no lo elimina.

[SemAntoNeg](https://aclanthology.org/2022.blackboxnlp-1.20/) aporta el antecedente de distinguir reformulaciones equivalentes de cambios de significado con negación y antónimos. Este diagnóstico local no reproduce su benchmark ni mide comprensión de canciones.
'''),code('''
import hashlib
control=load('convergence-control-analysis.json')
design_path=BASE/'convergence-control-design.json'
design=json.loads(design_path.read_text())
assert hashlib.sha256(design_path.read_bytes()).hexdigest()==control['design_sha256']
display(pd.DataFrame([{'Plantilla':r['template_id'],'Modelo':r['model'],
                       'Paráfrasis':r['cosines']['paraphrase'],'Negación':r['cosines']['negation'],
                       'Tiempo':r['cosines']['time'],'Modalidad':r['cosines']['modality'],
                       'Margen paráfrasis - negación':r['paraphrase_minus_negation']}
                      for r in control['rows']]))
assert control['summary']['small']['negative_margin_templates']==3
assert control['summary']['large']['negative_margin_templates']==0
for model in ['small','large']:
    assert sum(r['cosines']['modality']>r['cosines']['paraphrase'] for r in control['rows'] if r['model']==model)==7
figure('convergence-controlled-negation.svg')
display(pd.DataFrame([{'Plantilla':t['id'],**t['texts']} for t in design['templates']]))
'''),md('''
Small sitúa la negación por encima de la paráfrasis en 3/8 plantillas, una casi empatada; large conserva el orden esperado en las ocho. Es una diferencia local, sin umbral ajustado ni un ganador general. Ambas configuraciones sitúan el cambio a posibilidad por encima de la paráfrasis en 7/8 plantillas. Una posibilidad y un hecho pueden compartir asunto sin autorizar la misma conclusión.

Las siguientes pruebas deben separar segmentación por intervención, orden de los mismos pasajes, retirada de contexto pertinente y paráfrasis adicionales en casos reservados. El mapa de proposiciones es editorial; la recuperación y el verificador de direcciones están ejecutados. Las nuevas ablaciones todavía son propuestas.
''')]:
    cells.insert(-1,cell)
cells[-1]=md('''
## Conclusiones

The Beatles permiten comparar constancia, reconocimiento y revaloración; Metallica exige distinguir la protesta de la liberación; Maluma con Farina requiere preservar el rechazo de otra voz. Son mecanismos distintos y no un ranking de complejidad artística.

El mayor coseno entre los retornos elegidos pertenece a Puesto Pa’ Ti, donde una respuesta niega el ofrecimiento. Ningún umbral de coseno separa las cuatro etiquetas estables de las cuatro recontextualizadas de los lectores. El control original muestra una diferencia local a favor de large en la ordenación de paráfrasis frente a negación; también muestra que un cambio de modalidad puede seguir muy cerca en ambos tamaños. La geometría orienta el acceso, pero no decide por sí misma quién acepta una propuesta ni qué llega a ocurrir.

El contexto adicional cambia la etiqueta de relación sólo en el dúo, para ambos proveedores; no es un remedio uniforme. El acuerdo global coexiste con divergencias de voz y con un campo de sucesos mal factorizado. Ocho de dieciséis respuestas densas citan texto no expuesto. Conservar las fuentes, la atribución y el alcance de cada afirmación es un resultado más útil que sumar votos o convertir cercanía en acuerdo.
''')
nb=nbformat.v4.new_notebook(cells=cells,metadata={
    'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
    'language_info':{'name':'python','version':'3.12'}})
nbformat.validate(nb)
shell=InteractiveShell.instance();shell.user_ns['__name__']='__main__'
count=0
for cell in nb.cells:
    if cell.cell_type!='code':continue
    count+=1
    with capture_output() as captured:result=shell.run_cell(cell.source,store_history=False)
    if not result.success:raise RuntimeError(f'Cell {count}: {result.error_before_exec or result.error_in_exec}')
    cell.execution_count=count;cell.outputs=[]
    for name,value in [('stdout',captured.stdout),('stderr',captured.stderr)]:
        if value:cell.outputs.append(nbformat.v4.new_output('stream',name=name,text=value))
    for output in captured.outputs:cell.outputs.append(nbformat.v4.new_output('display_data',data=output.data,metadata=output.metadata))
nbformat.write(nb,OUT)
print(f'{OUT}: {count} code cells executed')

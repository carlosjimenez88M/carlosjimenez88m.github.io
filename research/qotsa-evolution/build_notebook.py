"""Execute the Spanish design/calibration notebook using saved results only."""
from pathlib import Path
import nbformat
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output

HERE=Path(__file__).resolve().parent
def md(s):return nbformat.v4.new_markdown_cell(s.strip())
def code(s):return nbformat.v4.new_code_cell(s.strip())


def build():
    cells=[md('''
# Queens of the Stone Age: ¿qué cambia cuando vuelven los mismos asuntos?
## Diseño documental y calibración ejecutada · 26 de octubre de 2026

Este cuaderno prepara un estudio longitudinal del catálogo. **No contiene embeddings de canciones ni conclusiones sobre la maduración de sus letras.** Se ejecutan auditorías del manifiesto y cálculos sobre 36 frases originales. Se muestran las respuestas guardadas de OpenAI y Anthropic; ejecutar este cuaderno no llama APIs.

La pregunta central separa dos posibilidades: cambia la proporción de temas o cambia la postura ante un tema persistente. Un centroide puede desplazarse por cualquiera de ellas. Atribuir una evolución exige después volver a pasajes, voces, tiempos y compromisos, sin identificar al personaje con el compositor.
'''),code('''
from pathlib import Path
import json, hashlib
import pandas as pd
from IPython.display import display, SVG, Markdown
ROOT=Path.cwd()
while ROOT!=ROOT.parent and not (ROOT/'research/qotsa-evolution/albums.json').exists():
    ROOT=ROOT.parent
BASE=ROOT/'research/qotsa-evolution'
def load(name):return json.loads((BASE/name).read_text())
albums=load('albums.json'); boundary=load('release-boundary.json')
tracks=[t for a in albums for t in a['tracks']]
assert len(albums)==8 and len(tracks)==90
assert len({t['song_id'] for t in tracks})==90
assert sum(t['lyric_status']!='not_acquired' for t in tracks)==0
display(pd.DataFrame([{'Álbum':a['title'],'Año':a['year'],'Pistas':len(a['tracks']),
                       'Instrumentales candidatos':sum(t['instrumental_candidate'] for t in a['tracks'])} for a in albums]))
display(boundary['main_corpus'])
'''),md('''
## Ocho publicaciones, sin rellenar los intervalos

Una fecha editorial no es una fecha de escritura. Las ediciones documentadas reúnen 90 pistas y dos posibles instrumentales aún sin verificar. Las otras 88 son candidatas a un corpus lírico, no letras adquiridas. No se construyen nubes de embeddings a partir de títulos.

El anuncio oficial de [Perfecth](https://qotsa.bandcamp.com/album/perfecth) lo sitúa el 30 de octubre, después del corte. Tres adelantos ya son públicos: solo material no accedido antes de fijar hipótesis puede funcionar como comprobación posterior. El anuncio y su marco promocional ya forman parte de la información expuesta.
'''),code("display(SVG(filename=str(BASE/'figures/corpus-timeline.svg')))"),md('''
## Qué hemos comprobado del acceso

El inventario de modelos y una petición de inferencia responden preguntas distintas. La tabla siguiente usa las pruebas guardadas con una frase original. Claude es aquí un lector, no un encoder de Anthropic. El rechazo de cuota de Gemini Embedding 2 no es un resultado de calidad ni una prueba sobre la disponibilidad de su generación.
'''),code('''
probes=load('provider-probes.json')
display(pd.DataFrame([{'Proveedor':r['provider'],'Modelo':r.get('model',''),
                       'Respuesta correcta de API':r['success'],
                       'Dimensiones':r.get('returned_dimensions'),
                       'HTTP':r.get('http_status'),
                       'Letras enviadas':r['lyrics_sent']} for r in probes['results']]))
'''),md('''
## Antes del catálogo: 12 contrastes originales

Cada prueba fija un ancla, una paráfrasis propuesta y una modificación de participante, alcance, tiempo, modalidad, cumplimiento o valoración. El diagnóstico pregunta si `cos(ancla, paráfrasis) > cos(ancla, modificación)`. No toda modificación es una contradicción. Las opciones que cambian el sentido conservan deliberadamente mucho léxico; la comparación es difícil para una bolsa de palabras.

Las frases y la regla se fijaron mediante hash antes de obtener sus vectores. Son dos plantillas por transformación, con longitudes y construcciones diferentes: **no son una estimación de exactitud general**, una comparación representativa de productos ni evidencia de comprensión narrativa de letras.
'''),code('''
controls=load('semantic-controls.json'); result=load('control-results.json')
digest=hashlib.sha256((BASE/'semantic-controls.json').read_bytes()).hexdigest()
assert digest==load('controls-lock.json')['sha256']==result['control_sha256']
display(pd.DataFrame([{'Representación':r['encoder'],'Preferencias previstas':r['preference_count'],
                       'Pruebas':r['tests'],'Dimensiones':r['dimensions']} for r in result['results']]))
rows=[]
for r in result['results']:
    for x in r['rows']:
        rows.append({'Representación':r['encoder'],'Prueba':x['test_id'],
                     'Margen dentro de modelo':x['margin'],'Prefiere paráfrasis':x['preferred_preserving']})
display(pd.DataFrame(rows).pivot(index='Prueba',columns='Representación',values='Prefiere paráfrasis'))
'''),code("display(SVG(filename=str(BASE/'figures/original-controls.svg')))"),md('''
## Qué significa una inversión local

El resultado permite localizar fallos y revisar casos concretos. Un vector puede representar bien un asunto compartido y, al mismo tiempo, no privilegiar su paráfrasis frente a otra proposición sobre ese asunto. No calculamos una escala universal de coseno entre encoders; conservamos las dos similitudes y el margen de cada condición.

El encoder grande puede presentar un margen medio distinto y menos preferencias positivas. Ninguno de esos resúmenes por sí solo lo convierte en vencedor. No se revisan las plantillas después de mirar las salidas ni se extrapola el orden de estos controles al catálogo.
'''),code('''
control_map={x['id']:x for x in controls['controls']}
failures=[x for r in result['results'] if r.get('requested_model')=='text-embedding-3-large'
          for x in r['rows'] if not x['preferred_preserving']]
display(pd.DataFrame([{'Prueba':x['test_id'],'Ancla':control_map[x['test_id']]['anchor'],
                       'Paráfrasis propuesta':control_map[x['test_id']]['meaning_preserving'],
                       'Cambio propuesto':control_map[x['test_id']]['meaning_changing'],
                       'cos paráfrasis':x['cos_preserving'],'cos cambio':x['cos_changing']} for x in failures]))
'''),md('''
## Lectores con la misma evidencia

Los lectores reciben ancla y opciones A/B contrabalanceadas, sin las etiquetas de diseño ni sus justificaciones. Deben escoger la reformulación más cercana y explicar brevemente su decisión. Su coincidencia con la preferencia construida es otro diagnóstico, no una validación independiente de toda nuestra narratología.
'''),code('''
readers=load('control-reader-results.json')
assert readers['control_sha256']==digest
display(pd.DataFrame([{'Proveedor':r['provider'],'Modelo devuelto':r['model'],
                       'Coincidencias con diseño':r['agreement_count'],'Casos':r['items_count']} for r in readers['results']]))
display(pd.DataFrame([{'Proveedor':r['provider'],**x} for r in readers['results'] for x in r['rows']]))
'''),md('''
## Workflow: puertas ejecutadas y análisis pendiente

El esqueleto LangGraph audita manifiesto, comprueba el estado de proveedores y detiene el recorrido si no existen letras verificadas. El diagrama representa el estudio propuesto; no una traza de análisis completo. El RAG principal usará letras sin contexto biográfico; el brazo de documentos oficiales se evaluará separado con la misma pregunta y presupuesto.
'''),code('''
trace=load('workflow-dry-run.json')
display(trace)
display(SVG(filename=str(BASE/'figures/workflow-design.svg')))
'''),md('''
## Conclusiones de esta ejecución

1. El catálogo documental está delimitado y permite impedir que ediciones ampliadas o directos fabriquen una evolución temporal. La cobertura lírica sigue en cero.
2. La calibración demuestra una dificultad concreta: cercanía temática y preservación de la proposición pueden separarse incluso en frases originales sencillas. No permite concluir cómo cambió QOTSA.
3. La investigación del catálogo deberá distinguir mezcla temática, postura dentro de tema, voz y evento realizado. Sus resultados se calcularán en los vectores originales; PCA y UMAP ayudarán a localizar comparaciones.
4. Cada afirmación futura necesitará canciones que la sostengan, contraejemplos y sensibilidad a encoder, repetición y selección de álbumes. Si esos controles retiran el patrón, la conclusión debe cambiar.

El protocolo y la matriz están en `protocol.es.md` y `study-config.json`. Este cuaderno se puede volver a ejecutar desde los recibos y resúmenes guardados, sin exponer claves ni enviar textos.
''')]
    shell=InteractiveShell.instance()
    for n,c in enumerate((c for c in cells if c.cell_type=='code'),1):
        with capture_output() as captured:
            executed=shell.run_cell(c.source,store_history=False)
        if executed.error_before_exec or executed.error_in_exec:
            raise RuntimeError('Notebook execution failed') from (executed.error_before_exec or executed.error_in_exec)
        outputs=[]
        if captured.stdout:outputs.append(nbformat.v4.new_output('stream',name='stdout',text=captured.stdout))
        if captured.stderr:outputs.append(nbformat.v4.new_output('stream',name='stderr',text=captured.stderr))
        for out in captured.outputs:
            outputs.append(nbformat.v4.new_output('display_data',data=out.data,metadata=out.metadata))
        c.execution_count=n;c.outputs=outputs
    notebook=nbformat.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'}})
    nbformat.validate(notebook)
    target=HERE/'diseno-y-calibracion-es.ipynb'
    nbformat.write(notebook,target)
    print(f'Executed {sum(c.cell_type=="code" for c in cells)} code cells; saved {target.name}')


if __name__=='__main__':build()

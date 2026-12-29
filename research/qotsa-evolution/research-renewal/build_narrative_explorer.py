"""Build a public, lyric-free explorer from saved experiment outputs. No API calls."""
from pathlib import Path
import hashlib
import json

HERE = Path(__file__).resolve().parent


def load(name):
    return json.loads((HERE / name).read_text())


def build():
    design = load('context-probe-design.json')
    probe = load('context-probe-results.json')
    readers = load('context-reader-results.json')
    manifest = load('context-probe-input-manifest.json')
    guide = load('context-probe-source-guide.es.json')
    audit = load('context-reader-source-audit.es.json')
    metadata = {
        'CP01': ('Un-Reborn Again', 2017, 'Una aspiración dentro de su coste', 'Acceso a renovación, próximo pero bloqueado.', 'Daño colectivo dentro de la renovación deseada.', 'La figura ya está inmovilizada; la promesa no empieza siendo benigna.', 'El ahogo convive con palabras de proximidad y bloqueo.', 'Los dos marcos pueden coexistir; no exigir una sustitución.'),
        'CP02': ('I Sat by the Ocean', 2013, 'La distancia incorpora una colisión figurada', 'Paso distante, sin encuentro.', 'Proximidad que desemboca en colisión figurada.', 'Las naves pasan sin encontrarse.', 'La colisión aparece entre retornos del paso distante.', 'Una metáfora cambia de relación; no prueba un choque literal.'),
        'CP03': ('Fortress', 2017, 'Cambian el posesor y la función del amparo', 'La defensa del destinatario también lo encierra.', 'La voz ofrece su propio refugio de forma condicional.', 'El espacio del destinatario contiene sus sentimientos.', 'La voz ofrece su espacio si cae el del destinatario.', 'No se transforma un solo edificio ni se representa un rescate cumplido.'),
        'CP04': ('Feel Good Hit of the Summer', 2000, 'Repetir un inventario no construye una acción', 'Enumeración repetida sin secuencia de acciones.', 'Acciones sucesivas con cambio de conducta.', 'Inventario sin un actor o desenlace representados.', 'La enumeración vuelve; el vocabulario circundante puede variar.', 'El perfil B es un contraste; no una segunda lectura ya acreditada.'),
        'CP05': ('Sick, Sick, Sick', 2007, 'Persiste la negativa; no aparece una decisión nueva', 'Mandato contra resistirse y negativa a cambiar.', 'Una decisión posterior modifica la conducta.', 'Mandato y negativa se presentan en el pasaje.', 'La negativa vuelve sin decisión cumplida acreditada.', 'Los contracantos no identifican por sí solos personas independientes.'),
        'CP06': ('Villains of Circumstance', 2017, 'La promesa no equivale a su cumplimiento', 'Compromiso reiterado, con encuentro pendiente.', 'El regreso se ha cumplido.', 'El compromiso se enuncia desde la separación.', 'El compromiso vuelve a enunciarse.', 'Prometer es un acto; su contenido sigue pendiente.'),
    }
    prototype_sets = {s: {r['case_id']: r['prototypes'] for r in load('prototype-set-' + s.lower() + '.json')['cases']} for s in ('A', 'B')}
    cases = []
    for row in design['cases']:
        cid = row['case_id']
        title, year, question, label_a, label_b, early, late, limit = metadata[cid]
        cases.append({**row, 'title': title, 'year': year, 'question_es': question,
                      'labels_es': {'A': label_a, 'B': label_b},
                      'reading_es': {'early': early, 'late': late}, 'reading_limit_es': limit,
                      'prototypes': {s: prototype_sets[s][cid] for s in ('A', 'B')}})
    # The window manifest contains IDs, lengths and hashes, never source lyric text.
    windows = [{k: r[k] for k in ('case_id', 'position', 'window', 'anchor_id', 'line_ids', 'boundary_shifted', 'word_count')}
               for r in manifest['records'] if r['kind'] == 'window']
    # Only expose field-level reader judgments, not private prompts or source text.
    reader_rows = [{k: r[k] for k in ('case_id', 'window', 'provider', 'returned_model', 'assessments', 'trace')}
                   for r in readers['rows']]
    audit_rows = [{'case_id': r['case_id'], 'window': r['window'], 'provider': r['provider'],
                   'assessments': [{k: a[k] for k in ('position', 'prototype_set', 'function', 'audit_source_support', 'reason_es', 'content_alignment')}
                                   for a in r['assessments']]} for r in audit['rows']]
    sources = ('context-probe-design.json', 'context-probe-results.json', 'context-reader-results.json',
               'context-probe-input-manifest.json', 'context-probe-source-guide.es.json',
               'context-reader-source-audit.es.json', 'prototype-set-a.json', 'prototype-set-b.json')
    data = {'schema': 'qotsa-narrative-explorer-v1', 'scope_es': 'Seis contrastes elegidos por lectura previa. Sin estimación de madurez de la discografía.',
            'design_sha256': probe['design_sha256'], 'cases': cases,
            'encoders': {'large': 'OpenAI · text-embedding-3-large · 1024 dimensiones', 'small': 'OpenAI · text-embedding-3-small · 1024 dimensiones', 'e5': 'E5 large instruct · 1024 dimensiones', 'tfidf': 'TF–IDF · unigramas y bigramas', 'tfidf_unigram': 'TF–IDF · unigramas'},
            'rows': probe['rows'], 'ablations': probe['ablations'], 'reordered': probe['reordered'],
            'windows': windows, 'source_guide': guide['rows'], 'readers': reader_rows, 'source_audit': audit_rows,
            'sources_sha256': {n: hashlib.sha256((HERE / n).read_bytes()).hexdigest() for n in sources},
            'calls_made_by_builder': 0, 'raw_lyrics_exported': False}
    (HERE / 'narrative-explorer.json').write_text(json.dumps(data, ensure_ascii=False, separators=(',', ':')) + '\n')
    assert len(data['rows']) == 240 and len(data['ablations']) == 180
    assert len(data['readers']) == 36 and len(data['windows']) == 36
    print(json.dumps({'cases': len(cases), 'rows': len(data['rows']), 'api_calls': 0, 'raw_lyrics_exported': False}))


if __name__ == '__main__':
    build()

# Queens of the Stone Age: análisis ejecutado

Ocho álbumes, **88 letras y dos instrumentales**, con corte documental al 26 de octubre de 2026. El artículo se publicó el 3 de noviembre de 2026, en [español](../../content/post/2026-11-03-qotsa-from-loop-to-arc.es.md) y en [inglés](../../content/post/2026-11-03-qotsa-from-loop-to-arc.md). El 29 de diciembre se partió en dos: ese quedó dedicado a las letras de la banda, y la [prueba con pares de frases](synthetic-relational-benchmark/README.md) tiene su propio ensayo, en [español](../../content/post/2026-12-29-two-opposite-queries-one-answer.es.md) y en [inglés](../../content/post/2026-12-29-two-opposite-queries-one-answer.md). El registro completo de los dos está en los métodos, en [español](metodos.es.md#registro-del-estudio) y en [inglés](methods.md).

- [Borrador en español anterior a la publicación](post.es.md), [notebook ejecutada](analisis-qotsa-es.ipynb) y [explorador interactivo offline](explorer.html).
- [Cobertura actual](execution-coverage.json) y [resumen de ejecución](results/execution-summary.json).
- [Protocolo inicial](protocol.es.md) y [configuración del diseño](study-config.json). Sus estados de cero letras son históricos, anteriores a esta ejecución.

## Reestructuración del 3 de noviembre: del bucle al arco

El [artículo](post.es.md) se reorganizó en torno a la evolución entre discos. El nuevo análisis `research-renewal/arc_development.py` reutiliza las 176 respuestas congeladas de subtemas y estudia el campo de desarrollo por disco, con controles de longitud y repetición, acuerdo entre lectores y mecanismos por periodo. Resultado: [arc-development.json](research-renewal/arc-development.json). Las cuatro figuras nuevas, con versión móvil (`form-by-album`, `arcs-by-album`, `arc-swimlane`, `mechanism-shift`), las genera `research-renewal/arc_development_figures.py`. La tabla de cruces y la descomposición de varianza pasaron a [métodos](metodos.es.md#material-retirado-del-artículo). Las versiones previas del artículo y de métodos se conservan en `research-renewal/*-before-restructure-20261103.es.md`. No se hicieron llamadas a proveedores.

En la segunda pasada del mismo día, el artículo se reescribió con un tono más personal y se añadieron dos análisis locales. El primero, `research-renewal/arc_trajectories.py`, estudia la novedad, la recurrencia y la deriva de las estrofas en seis representaciones (OpenAI small y large ya calculados; E5 large, E5 small y MiniLM ejecutados en local; TF–IDF), con vistas PCA ([resultados](research-renewal/arc-trajectories.json)). El segundo, `research-renewal/topics_timeline.py`, construye la serie temporal de temas y subtemas ([resultados](research-renewal/topics-timeline.json)). Las figuras las genera `research-renewal/trajectory_figures.py`. La primera versión reestructurada se conserva en `research-renewal/*-restructure-v1-20261103.es.md`. Después se pidieron los bloques a los modelos de embeddings de OpenAI a dimensión completa, con `research-renewal/openai_block_embeddings.py --run`: USD 0,0033, con el estudio en USD 3,6118 ([recibo](research-renewal/openai-block-embeddings.json)). Las variantes de dimensión entran en `arc_trajectories.py` y en la figura `openai-dimensions`.

## Revisión del 28 de octubre: lectura comparada y tres especialidades

La revisión del 28 de octubre separa reconocimiento del coste, decisión y resto. [El informe literario](research-renewal/literary-specialist-review.es.md), [la auditoría de NLP](research-renewal/nlp-specialist-review.es.md) y [la revisión de ingeniería](research-renewal/ai-engineer-review.es.md) cuestionan las inferencias anteriores. Los ocho mapas de lectura conservan 41 nodos y 33 relaciones con fuentes, modalidades y alternativas; no son categorías descubiertas por los vectores ni un censo de88 letras.

El nuevo detalle de Designer es la recurrencia de la declaración de no repetirse. La comparación con Parade distingue esa fricción formal de una ruptura figurada afirmada. Las comparaciones de huellas y acceso distinguen prácticas, proyectos y condiciones; Emotion sí afirma una transición. La cronología compara operaciones localizadas, sin estimar una curva de madurez histórica.

El [análisis geométrico adicional](research-renewal/narrative-nlp-geometry.json) reexpresa exactamente los vectores existentes:60 bases,360 puntos,180 desplazamientos y30 comparaciones entre direcciones de redacciones. La pregunta escrita por el analista define la base, no una dimensión nativa de significado. La [auditoría completa de formulaciones](research-renewal/narrative-nlp-wording-audit.es.md) conserva los seis casos y las cinco representaciones.

El [laboratorio interactivo](research-renewal/narrative-explorer.html) permite cambiar caso, representación, redacción y ventana; separa ambas afinidades, su margen, ablación y juicios de lectores. Se integra en el artículo con altura adaptable, tiene enlace independiente y no llama proveedores. Cuatro nuevas figuras con variantes móviles muestran operaciones narrativas y la medición paso a paso, con una secuencia que conecta entradas, comparaciones y resultados.

La notebook vigente tiene **dieciséis celdas ejecutadas**, sin errores. La revisión no añadió peticiones pagadas: el total del estudio sigue en **USD3,6083968**, sin reservas pendientes, bajo el límite de USD5. El artículo tiene seis figuras estáticas y un laboratorio; las vistas técnicas completas permanecen en métodos.

Tres ciclos adicionales de lectura independiente están completos y encadenados por hashes en [su registro](research-renewal/independent-revision-log.json). Incorporaron el pasaje adverso de Parade, el contrarresultado de E5/TF–IDF, el antecedente de2002, el puente medido de Fortress y la diferencia entre ranking y desplazamiento relativo. No añadieron llamadas a proveedores.

### Tres nuevas relecturas: 29 de octubre

El [registro del 29 de octubre](research-renewal/new-revision-log-20261029.json) conserva tres versiones sucesivas revisadas por lectores independientes. El artículo recupera las ocho publicaciones y la figura de seis subtemas con desacuerdo entre lectores. La segunda pasada corrige el orden de Sicily y el foco de los resultados pendientes del atlas, ahora en métodos. La tercera aclara que atlas y mapas reúnen quince canciones distintas, que un margen B−A puede aumentar mientras baja cos B y que dos de seis tareas RAG significa cobertura de anclajes. Los datos congelados se conservan; no se añadieron APIs. El cuaderno vuelve a ejecutarse e incorpora el censo, la auditoría de remedios y esas comprobaciones.

### Relectura centrada en contexto y evolución temática

El [artículo](post.es.md) empieza con una comparación de dos pasajes, sigue con la dispersión entre los seis casos y vuelve al catálogo con una separación entre detección temática y función en el arco. La repetición de recuperación sobre el índice guardado compara las mismas consultas con y sin canciones de referencia preseleccionadas. La gráfica de varianza incluye una exclusión emparejada por canción. El mapa por álbum conserva los desacuerdos de detección y la auditoría de remedios muestra la sensibilidad del recuento a los casos de frontera.

### Prueba de contexto conservada

El [contrato congelado](research-renewal/context-probe-design.json) conserva36 ventanas, dos juegos de perfiles reconciliados,81 entradas únicas,240 afinidades,180 ablaciones y30 inversiones. No se alteró después de mirar las cifras. Tres encoders densos y dos referencias léxicas se mantienen separados. La nueva geometría reutiliza exactamente esas matrices.

LangGraph ejecutó36 lecturas sobre ventanas fijadas. Los lectores no reciben los vectores. De288 campos, dos tienen referencias fuera de extracto y se excluyen solo de sus agregados. El cotejo de las doce respuestas de seis líneas conserva errores de contenido y ambigüedades; no calcula una exactitud general ni verdad por voto. El workflow no demuestra búsqueda autónoma o RAG superior.

## Fase anterior orientada a los álbumes

La versión anterior seguía siete transiciones entre discos y seis subtemas operativos, con diecisiete figuras principales y diecinueve celdas de notebook. Sus archivos ejecutados y el generador se conservan en la caché privada, en editorial-revisions/before-context-renewal/. Los resultados tabulares de esa fase permanecen en results/; no se presentan como la lógica o los hallazgos de la versión vigente.

Los [puentes geométricos](results/album-bridges.json) son exploración posterior; las [lecturas de pasajes](results/album-close-readings.es.json) y la [auditoría de siete transiciones](results/album-transition-audit.json) distinguen frecuencia de selección, posición textual y contrapruebas. No se atribuye continuidad de personajes entre canciones.

La rúbrica pidió hasta tres temas, pero mini produjo cuatro en seis respuestas. Se conservan y se examina su influencia retirando las mismas canciones en ambos lectores. La bandera consecuencias pertenece a la canción completa: repartir su peso entre etiquetas no localiza esas consecuencias en el tema concreto. Su contraste de +19,4/+16,1 puntos se reduce a +15,1/+3,9 sin 2023. Las figuras nuevas y el cierre incorporan estos límites de medición.

La primera revisión reutilizó corpus y peticiones guardadas. La nueva fase añadió una lectura completa de **88 letras × dos lectores × seis subtemas**, sin cupo competitivo, fijada después de explorar el catálogo. La [rúbrica](subtopic-rubric.json), los [resultados](results/subtopic-analysis.json), los [casos documentados](results/subtopic-close-readings.es.json) y la [auditoría](results/subtopic-method-audit.es.json) conservan definiciones, incertidumbres y reparaciones. Los mapas de casos no representan prevalencia; el censo muestra marcas de los lectores y sus desacuerdos.

La auditoría de todas las letras de 2017 y 2023 retiró el supuesto aumento de remedios: frente a las marcas 3/9→6/10 de mini y 6/9→9/10 de Haiku, encontró tres apoyos claros por disco y fronteras abiertas. Se detectó sobreinclusión compartida en Emotion Sickness. También se corrigió la lectura de I Sat by the Ocean: consumo relatado con propósito de borrado no acredita éxito ni fracaso sobre la memoria. Los [cambios editoriales](results/source-interpretation-corrections.es.json) conservan sus versiones; los anclajes fijados y las respuestas originales permanecen intactos.

La fase de subtemas añadió 207 peticiones, incluidas reparaciones, con coste adicional de USD 1,04969525 y **total de USD 3,52060115**, sin reservas pendientes. Un mecanismo fuera del vocabulario se excluye de su agregado; dos referencias vacías no cuentan como soporte. Los 1.056 estados conservan evidencia no vacía cuando es necesaria. Reconstruir las figuras y el cuaderno no llama APIs.

## Ejecución

El censo tiene 90 pistas en ocho programas de estudio: 88 letras obtenidas de LRCLIB y dos instrumentales explícitos. Se compararon 86 con Genius; dos plataformas no son verificaciones independientes. Las fuentes alternativas pueden añadir radio, contracantos o cambiar proposiciones.

Se comparan small/large de OpenAI, dimensiones nativas y prefijos normalizados de 1.024, E5 large instruct local y baselines TF–IDF/LSA. Dieciséis representaciones no equivalen a dieciséis modelos independientes. Las vistas completa, líneas únicas y fuente alternativa conservan una canción como unidad. PCA, UMAP y vecinos se contrastan con las matrices originales; BERTopic conserva outliers y grillas, sin fechas de entrada. Las categorías de los lectores no se llaman descubrimientos de BERTopic.

Las 88 letras se leyeron con OpenAI mini y Claude Haiku. Ocho canciones preseleccionadas por posición mediana se comparan además con GPT-5.4 y Sonnet 4.6. La primera corrida usaba IDs que codificaban año: se archivó y se repitió con códigos opacos, remapeados después a fuentes. Una sola reevaluación no atribuye cada diferencia al año: cambian también forma de IDs y variabilidad. Las letras pueden seguir siendo reconocibles.

LangGraph ejecutó recuperación → lectura → validación de direcciones/exposición: seis tareas, siete políticas, dos lectores, 84 celdas y 70 condiciones distintas por reutilización de peticiones idénticas. La auditoría semántica de casos se hizo después; las direcciones válidas no equivalen a apoyo. Las condiciones de texto completo reciben más caracteres. Los controles posteriores de 50 palabras y pregunta neutral están rotulados como diagnósticos, sin presentarlos como pruebas fijadas antes de ver los resultados.

Letras, vectores, recibos y respuestas originales permanecen en `.research-cache/qotsa-evolution/`, ignorado por Git. Los JSON de lectura son proyecciones: se retiran citas literales accidentales de las paráfrasis sin cambiar etiquetas, cifras o direcciones. `results/public-text-audit.json` registra hashes antes/después; los hashes de la revisión corresponden a originales privados conservados. Las reparaciones de estructura pueden cambiar también la interpretación, y se preservan ambas fases.

## Reconstrucción local sin APIs

Desde la raíz del repositorio, con el entorno de investigación existente:

```sh
.research-cache/fear-lyrics/.venv/bin/python research/qotsa-evolution/research-renewal/renewal_analysis.py
.research-cache/fear-lyrics/.venv/bin/python research/qotsa-evolution/research-renewal/renewal_figures.py
.research-cache/fear-lyrics/.venv/bin/python research/qotsa-evolution/research-renewal/narrative-nlp-geometry.py
.research-cache/fear-lyrics/.venv/bin/python research/qotsa-evolution/research-renewal/literary_state_maps.py
.research-cache/fear-lyrics/.venv/bin/python research/qotsa-evolution/research-renewal/build_narrative_explorer.py
.research-cache/fear-lyrics/.venv/bin/python research/qotsa-evolution/research-renewal/specialist_figures.py
.research-cache/fear-lyrics/.venv/bin/python research/qotsa-evolution/research-renewal/new_visuals_20261029.py
.research-cache/fear-lyrics/.venv/bin/python research/qotsa-evolution/build_analysis_notebook.py
.research-cache/fear-lyrics/.venv/bin/python research/qotsa-evolution/research-renewal/context_variance.py
python3 research/qotsa-evolution/research-renewal/thematic_atlas.py
python3 research/qotsa-evolution/research-renewal/subtopics_exploration.py
python3 research/qotsa-evolution/research-renewal/subtopic_sensitivity.py
.research-cache/fear-lyrics/.venv/bin/python research/qotsa-evolution/research-renewal/arc_scale_sensitivity.py --figures
.research-cache/fear-lyrics/.venv/bin/python research/qotsa-evolution/research-renewal/arc_variance_figures.py
.research-cache/fear-lyrics/.venv/bin/python research/qotsa-evolution/research-renewal/retrieval_scope.py
.research-cache/fear-lyrics/.venv/bin/python research/qotsa-evolution/research-renewal/arc_development.py
.research-cache/fear-lyrics/.venv/bin/python research/qotsa-evolution/research-renewal/arc_development_figures.py
.research-cache/fear-lyrics/.venv/bin/python research/qotsa-evolution/research-renewal/arc_trajectories.py --encode
.research-cache/fear-lyrics/.venv/bin/python research/qotsa-evolution/research-renewal/arc_trajectories.py
.research-cache/fear-lyrics/.venv/bin/python research/qotsa-evolution/research-renewal/cut_sensitivity.py
.research-cache/fear-lyrics/.venv/bin/python research/qotsa-evolution/research-renewal/robustness_checks.py
.research-cache/fear-lyrics/.venv/bin/python research/qotsa-evolution/research-renewal/make_new_figures.py
python3 research/qotsa-evolution/research-renewal/topics_timeline.py
.research-cache/fear-lyrics/.venv/bin/python research/qotsa-evolution/research-renewal/trajectory_figures.py
.research-cache/fear-lyrics/.venv/bin/python research/qotsa-evolution/build_preview.py
```

El cuaderno verifica cálculos sobre vectores privados y muestra salidas guardadas, sin llamar proveedores. Sus salidas permanecen incorporadas para leerlo. Reconstruir toda la geometría/BERTopic con `analyze_catalogue.py` requiere corpus y matrices privadas.

La ejecución vectorial de la fase nueva vive en research-renewal/context_probe.py, con argumentos separados --lexical, --local, --remote y --analyze. El contrato congelado y los hashes son obligatorios antes de --remote. Las lecturas se ejecutan solo con research-renewal/context_readers.py --run y las credenciales autorizadas. Ningún constructor de figuras, cuaderno o preview activa esos pasos de pago.

Servir **solo el directorio aislado de preview**, nunca la raíz del repositorio:

```sh
.research-cache/fear-lyrics/.venv/bin/python -m http.server 1316 --bind 127.0.0.1 --directory .research-cache/qotsa-evolution/preview
```

Artículo: `http://127.0.0.1:1316/local/qotsa-evolution/`; explorador: añadir `explorer.html`. La copia Hugo en `content/local/` mantiene `draft: true`, está ignorada y no se publica.

## Ejecuciones API explícitas

Pasar `--credentials-env "$QOTSA_CREDENTIALS_ENV"` selecciona el archivo externo autorizado para OpenAI y Anthropic; establecer esa variable en el entorno, sin pasar claves por argumentos. Solo se cargan esas dos credenciales de ese archivo; las restantes provienen del `.env` del blog. No se copian secretos entre proyectos.

Orden de ejecución: `collect.py --workers 4`; `prepare_catalogue.py --embed`, después `--local`, después `--source-alternative`; `read_catalogue.py --run` y `--run --subset`; `run_rag.py --run`. La fase secundaria usa `read_subtopics.py --run`; las reparaciones se ejecutaron selectivamente con `--repair-invalid` y una segunda ronda explícita. Los controles `length_sensitivity.py` y `neutral_reading_control.py` requieren `--run`. Las peticiones pagadas usan caché por texto/modelo/parámetros; no hay reintentos automáticos y los resultados financieros desconocidos conservan su reserva.

El límite conservador de la ejecución completa es USD 5. El coste y las reservas finales están en `results/execution-summary.json`; las pruebas iniciales tenían un límite distinto de USD 1. Gemini Embedding 2 conserva su rechazo previo de cuota y no se simularon sus vectores. E5 aporta el encoder independiente disponible.

## Alcance

La separación de grupos es débil y la partición varía con encoder/parámetros. Las lecturas de casos sostienen cambios de roles, valoración y expectativas, con antecedentes y contraejemplos tempranos. No se deriva una trayectoria psicológica ni se identifica al cantante con cada narrador. El artículo termina con esas conclusiones acotadas.

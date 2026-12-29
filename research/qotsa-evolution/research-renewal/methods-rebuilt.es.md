# Métodos y comprobaciones: retorno contextual en QOTSA

Esta ficha acompaña el [artículo](index.html). El archivo documental se cerró el 26 de octubre de 2026; la nueva prueba de contexto y la reescritura son del 28 de octubre. Se conservan los resultados anteriores, sus límites y las correcciones de interpretación. Las mediciones nuevas no se presentan como confirmación reservada de una evolución histórica.

## Escalas de evidencia

| Escala | Unidad y cobertura | Qué permite afirmar |
| --- | --- | --- |
| Catálogo | 90 pistas: 88 letras y dos instrumentales, ocho programas de estudio de 1998–2023 | Geometría y sensibilidades de ese archivo definido |
| Atlas crítico | Doce casos elegidos, uno o dos por publicación | Operaciones y contrapruebas localizables; no prevalencias |
| Prueba de contexto | Seis canciones, dos ocurrencias por canción y tres ventanas | Sensibilidad de representaciones y lecturas a esas entradas |
| Revisión literaria posterior | Ocho casos, 41 nodos y 33 relaciones entre pasajes | Argumentos y alternativas de lectura; no extracción automática o prueba reservada |

El [atlas temporal](research-renewal/temporal-argument-atlas.es.json) se escribió desde las fuentes sin consultar las nuevas salidas vectoriales, después de la exploración previa del catálogo. No es una muestra aleatoria ni una codificación exhaustiva de arcos en las 88 letras. Las fechas son de publicación, no fechas probadas de escritura; dos canciones no forman por defecto una biografía compartida.

Las transcripciones principales proceden de LRCLIB, con direcciones de línea y hashes. Se obtuvieron 86 versiones alternativas de Genius para estudiar sensibilidad. Dos plataformas pueden compartir transcripción o delimitar de otra manera radio, voces y contracantos. Las versiones no se mezclan silenciosamente. Las dos instrumentales conservan su posición y quedan fuera de denominadores de letras. Las palabras sueltas y las repeticiones se retienen.

## Qué se llama desarrollo en esta revisión

Se separan acontecimiento representado, revaloración figurada, reasignación enunciativa y persistencia. La distinción entre secuencia y mediación procede de la [narratología de poesía de Hühn y Sommer](https://www-archiv.fdm.uni-hamburg.de/lhn/node/40.html); la discusión de [Culler sobre apelación lírica](https://press.ici-berlin.org/doi/10.37050/ci-30/culler_problem-of-community.html) impide convertir todo pronombre en una persona estable. El protocolo es una síntesis operativa de esta investigación, no un clasificador publicado que se haya importado.

La investigación de [Bamman y colaboradores](https://anthology.ach.org/volumes/vol0003/measuring-stories-in-contemporary-songs/) mide narratividad mediante agentes, secuencia y mundo, no la estructura interna de los arcos que aquí se discuten. No se ejecutó su clasificador. Tampoco se convierte una curva de sentimiento en una reconstrucción de acontecimientos.

La [revisión previa de anclajes](research-renewal/narrative-anchor-review.es.json) conserva qué nivel puede sostener cada comparación. Fuente y naves permiten superposición de marcos; Fortress cambia posesor y función de una familia de imágenes. En las persistencias se fija un foco, sin afirmar que todo el resto del texto permanezca idéntico.

## Revisión por tres especialidades

La nueva revisión distribuyó tareas entre un especialista en embeddings, NLP y narrativa; un ingeniero de IA; y un investigador y crítico literario. Sus informes se conservan: [NLP y representación](research-renewal/nlp-specialist-review.es.md), [ingeniería y evaluación](research-renewal/ai-engineer-review.es.md) y [lectura crítica](research-renewal/literary-specialist-review.es.md). El artículo se reescribió y volvió a contrastar con los tres. El reparto no crea una validación independiente de todas las interpretaciones ni una verdad por votación.

La investigación adicional separa el [cambio y su relevancia](https://www-archiv.fdm.uni-hamburg.de/lhn/node/39.html), la [re-enunciación lírica](https://press.ici-berlin.org/doi/10.25620/ci-15/giusti_recitation.html), las [preguntas abiertas y el cierre](https://ejournals.bib.uni-wuppertal.de/diegesis/en/article/view/104), y [modalidad y factualidad lingüística](https://aclanthology.org/2025.coling-main.425/). La aplicación a canciones es nuestra lectura; no se ejecutaron esos sistemas ni se midieron respuestas de oyentes.

Los [mapas de estados](research-renewal/literary-state-maps.es.json) son una anotación crítica posterior al experimento: actor y destinatario cuando se pueden establecer, modalidad, nivel, posiciones, resultado y residuo. Sus ocho canciones contienen 41 nodos y 33 aristas. Las referencias se validan contra líneas no vacías, sin exportar versos. La fotografía de Suture puede representar al propio yo; Emotion sí afirma una transición figurada aunque retirar el perfume permanezca como proyecto. La repetición de Designer admite una lectura irónica, pero también una referencia al estilo o repertorio: el dato observable es la recurrencia.

Las figuras distinguen afirmaciones y proyectos. Su separación horizontal es regular y conserva orden de exposición; no es una medida de duración, distancia vectorial o causalidad. Las relaciones de oferta, deuda y rechazo son anotaciones de pasajes, no grupos aprendidos. No se clasifican las 88 letras con estas categorías.

La presentación toma de [Alammar sobre vectores](https://jalammar.github.io/illustrated-word2vec/) y [BERT](https://jalammar.github.io/illustrated-bert/) una progresión de ejemplo, representación y operación. Los gráficos nuevos son propios. No se dibujan capas o atención de las APIs cerradas, ni se convierte Word2vec en la arquitectura del experimento. El [explorador de contexto](research-renewal/narrative-explorer.html) usa resultados guardados y no realiza peticiones a proveedores.

La edición pasó después por tres ciclos sucesivos con lectores de contexto nuevo: [primero](research-renewal/independent-pass-1.es.md), [segundo](research-renewal/independent-pass-2.es.md) y [tercero](research-renewal/independent-pass-3.es.md). Cada lector recibió la versión corregida del ciclo anterior. El [registro](research-renewal/independent-revision-log.json) conserva hashes de entrada y salida, objeciones y cambios. El primer ciclo añadió a Parade el pasaje de identidad y adoración tras las cadenas y corrigió una generalización de modelos; el segundo unió Fortress con su medición y explicó la diferenciación relativa de las naves; el tercero precisó la conclusión histórica y la guía del plano. Los vectores y el contrato congelado no cambiaron.

## Geometría exacta de una pregunta formulada

El [análisis añadido](research-renewal/narrative-nlp-geometry.json) reconstruye las matrices ya calculadas, sin nuevas APIs. Para dos prototipos unitarios A y B define una base ortogonal: `s=(A+B)/||A+B||` y `d=(B−A)/||B−A||`. Una ventana v tiene coordenadas `x=v·s` e `y=v·d`. Las afinidades se recuperan como `cos(v,A)=(||A+B||x−||B−A||y)/2` y `cos(v,B)=(||A+B||x+||B−A||y)/2`.

Se guardan 60 bases, 360 puntos, 180 desplazamientos temprano–tardío y 30 comparaciones entre direcciones de las dos redacciones. El error máximo al reconstruir las afinidades es 2,22×10⁻¹⁶. El residuo es norma ortogonal, no significado ausente, ruido o varianza semántica. Las distancias del plano suelen subestimar las distancias completas. El eje suma no se etiqueta como tema común: esa equivalencia semántica no está probada.

La [auditoría de todas las formulaciones](research-renewal/narrative-nlp-wording-audit.es.json) conserva seis casos y cinco representaciones; [su lectura](research-renewal/narrative-nlp-wording-audit.es.md) explica los alcances. En las naves, el coseno entre direcciones de redacciones es 0,317 en small, 0,208 en large y 0,529 en E5; en Fortress, 0,656, 0,643 y 0,668. Un acuerdo de signo no acredita un eje idéntico ni replicación independiente. El ángulo tampoco clasifica una redacción como correcta o incorrecta.

Para los pasajes temprano y tardío de las naves, ambos de seis líneas, el plano conserva 0,77705 % y 1,97099 % del desplazamiento euclídeo al cuadrado en large. Son las dos redacciones de esa comparación, no las ventanas de una y seis líneas. No son porcentajes de significado explicado ni proporción de información que el modelo conserva.

Esta separación entre tema, operación y resultado dialoga con [SemEval-2026](https://narrative-similarity-task.github.io/) y [COGNAC](https://aclanthology.org/2026.semeval-1.290/). No se importan sus resultados de historias como desempeño de este corpus lírico. Aquí no se entrenó un encoder especializado en arcos.

## Doce controles originales de calibración

[semantic-controls.json](semantic-controls.json) contiene doce tripletas originales, ajenas a QOTSA, fijadas antes de su primera ejecución. La preferencia construida es `cos(ancla, paráfrasis conservadora) > cos(ancla, modificación)`. Hay dos ejemplos de cada operación: alcance de negación, inversión de participantes, referencia temporal, posibilidad frente a aserción, promesa frente a cumplimiento y valoración de una condición.

Una modificación puede fortalecer una afirmación sin contradecirla lógicamente. Estas frases no deben llamarse doce contradicciones ni doce pruebas de tramas completas. Los resultados guardados son 9/12 en small, 7/12 en large y 3/12 en TF–IDF. Los generadores eligieron las alternativas esperadas en sus decisiones, con explicaciones que también pueden contener imprecisiones. No son la misma tarea que un ranking vectorial ni demuestran qué información contiene un vector.

## Contrato de la prueba nueva

El [diseño](research-renewal/context-probe-design.json), la [revisión previa](research-renewal/context-probe-preflight-review.es.json) y el [registro de congelación](research-renewal/context-probe-freeze.json) documentan el cierre antes de calcular los nuevos vectores. La congelación cambió solo el estado del contrato. Las frases, anclajes, ventanas y métricas no se ajustaron después para mejorar el resultado.

Los dos juegos de prototipos se redactaron inicialmente sin mirar el otro. La revisión detectó diferencias de alcance en dos alternativas: una describía un cambio general de conducta y otra añadía curación o autonomía. Se armonizaron antes de ejecutar; el [registro de reconciliación](research-renewal/prototype-preflight-scope-reconciliation.json) conserva la diferencia. Por eso son dos formulaciones contrastadas, no dos especificaciones finales completamente ciegas. Los perfiles opuestos de las persistencias son hipótesis de contraste no observadas, no acontecimientos atribuidos a las letras.

| Caso | Comparación fijada | Límites |
| --- | --- | --- |
| CP01 · Un-Reborn Again | Acceso bloqueado a renovación y ahogo colectivo | Los marcos conviven; no se exige una sustitución exclusiva |
| CP02 · I Sat by the Ocean | Paso sin encuentro y colisión figurada | El contexto tardío también conserva el paso; no hay choque físico demostrado |
| CP03 · Fortress | Defensa del destinatario y refugio propio ofrecido | Posesores distintos; no un objeto único transformado ni rescate cumplido |
| CP04 · Feel Good Hit of the Summer | Operación enumerativa sostenida | No inventar usuario, propósito o resultado del consumo |
| CP05 · Sick, Sick, Sick | Mandato y negativa sostenidos | No identificar una sola voz o una psicología clínica por los paréntesis |
| CP06 · Villains of Circumstance | Compromiso reiterado | La promesa no cumple el regreso |

Se seleccionan exactamente 1, 3 o 6 líneas no vacías y sin encabezados. El anclaje queda incluido: una línea previa para tres; dos previas y tres posteriores para seis. En los bordes se desplaza la ventana completa para mantener el número. Se guardan esos desplazamientos y las palabras de cada entrada. Igualar líneas no iguala palabras ni tokens.

Hay 36 ventanas, seis controles de una palabra, 24 prototipos, 18 eliminaciones de línea y tres inversiones de orden: **87 registros y 81 textos únicos**. Las entradas idénticas comparten un vector, incluida la palabra aislada de ambas posiciones. El [manifiesto](research-renewal/context-probe-input-manifest.json) exporta IDs, longitudes y hashes; las palabras de las letras quedan en la caché privada.

## Encoders, referencias y medidas

Small y large se solicitaron a 1.024 dimensiones para esta prueba. E5 usa los pesos locales cached de multilingual-e5-large-instruct y una instrucción fija de comparar significado, roles y estado de eventos, distinta de la usada en el atlas global. Se registraron como máximo 146 tokens, sin truncamiento. Sus configuraciones y escalas no se tratan como réplicas independientes ni como un experimento causal de instrucción.

Las referencias TF–IDF usan unigramas y unigramas/bigramas, ajustados sobre todos los textos fijados de la prueba sin etiquetas de resultado. Es una referencia léxica transductiva. Todos los vectores se normalizan dentro de su espacio. No se promedian vectores ni cosenos de encoders diferentes.

Se guardan `cos(texto,A)`, `cos(texto,B)` y `m = cos(texto,B) − cos(texto,A)`. La diferencia tardío menos temprano describe un movimiento relativo. No es una probabilidad ni garantiza un aumento de la afinidad B individual. AA, AB, BA y BB resumen qué perfil queda primero en cada posición; no son aciertos o errores literarios. A y B pueden estar apoyados simultáneamente.

![Todas las ventanas y los seis casos, con ambas formulaciones y cada encoder separado.](research-renewal/figures/renewal-context-ladder.svg)

*La palabra aislada es idéntica por construcción. Los cambios de signo y los signos pequeños se conservan. No se selecciona una ventana óptima ni una redacción favorable.*

## Eliminación de líneas y control de orden

En los tres casos de contraste se toma el contexto tardío de seis líneas y se retira cada una por turno. Se calculan tanto la pérdida de afinidad con B como la pérdida del margen B−A, con rango entre las seis eliminaciones y palabras retiradas. Son dos resultados distintos: en las naves el anclaje tiene rango 1 sobre el margen en las seis combinaciones densas; para cos B, small con una redacción le asigna rango 2.

![Todas las eliminaciones, sus longitudes y los impactos registrados.](research-renewal/figures/renewal-line-ablation.svg)

*La ablación modifica léxico, longitud y normalización. No se interpreta como atención del modelo, mecanismo causal interno o importancia universal del pasaje. Una repetición puede mantener disponible la misma relación después de retirar una línea.*

Invertir el orden de las mismas seis líneas aporta un control adicional. La referencia unigramática conserva su representación por construcción; los otros espacios pueden variar. La comparación mide sensibilidad al orden suministrado. El orden de exposición no siempre coincide con la cronología recuperable, por lo que una similitud alta no basta para diagnosticar un error narrativo.

La [validación numérica](research-renewal/context-probe-validation.json) recalculó las 240 filas, 180 ablaciones y 30 comparaciones de orden desde sus matrices privadas. Verificó hashes, dimensiones, valores finitos y ausencia de truncamiento. Verificar esas identidades no valida una interpretación literaria.

## Lectura condicionada y LangGraph

El [contrato de lectura](research-renewal/context-reader-design.json) fijó 36 peticiones: seis casos, tres ventanas y dos proveedores. Cada entrada tiene dos extractos en orden de presentación y dos juegos de descripciones, con las opciones reordenadas por hash. Se ocultan título, artista, año y posiciones numéricas de fuente mediante IDs opacos. Una letra reconocible puede seguir activando asociaciones aprendidas.

El grafo ejecuta tres nodos: recuperación exacta de las ventanas fijadas, interpretación de perfiles y validación de direcciones. Los lectores no reciben los vectores. Cada descripción se evalúa por separado como apoyada, no apoyada o ambigua en ese extracto. No se fuerza exclusividad ni se interpreta no apoyada como ausencia en toda la letra.

Se recibieron 36 respuestas y 288 campos. Dos campos de Haiku citan una dirección fuera del extracto al que correspondían; se conservan y se excluyen de los agregados de campos utilizables. No hubo peticiones fallidas. La etiqueta global `relation` no operacionalizó suficientemente «overlapping» frente a «maintained»; permanece como diagnóstico, fuera de las inferencias. No se recodifica retrospectivamente.

El [cotejo de las doce respuestas de seis líneas](research-renewal/context-reader-source-audit.es.json) vuelve a sus 96 campos con las fuentes y las descripciones congeladas. Encuentra aceptaciones fuera del extracto, rechazos de una descripción respaldada y casos parciales por alcance o atribución. Mini llega a proponer acciones sucesivas en un inventario. La revisión no altera outputs ni calcula exactitud general: no es un conjunto de referencia verdadero o una muestra independiente de desempeño. Una cita válida tampoco demuestra apoyo de todas las cláusulas.

## Por qué no se reutiliza como victoria el RAG anterior

La fase anterior ejecutó seis tareas dirigidas, siete políticas y dos lectores. Sus 84 celdas contienen 70 condiciones distintas de petición; algunas se reutilizan. Las condiciones de texto completo reciben más material y no son una comparación de recuperación a igual presupuesto.

Una nueva [referencia aleatoria exacta](research-renewal/rag-random-reference.json) conserva la diversificación de una selección por canción antes de completar cuatro bloques. Su exposición media esperada de anclajes es 0,5529 y sus tareas completas esperadas, 1,892 de seis. Los recuperadores completan dos. Una tarea tiene exactamente cuatro bloques y los expone todos por construcción; otra recibe cuatro de cinco. El resultado previo no demuestra por sí solo descubrimiento autónomo ni permite ordenar políticas por calidad narrativa.

La prueba nueva es de contexto por anclajes elegidos. La propuesta de buscar pasajes breves y ampliar por fuente es una consecuencia arquitectónica plausible, todavía no una victoria demostrada en búsqueda libre sobre el catálogo.

## El atlas global sigue disponible

La primera exploración conserva tres familias de encoders y dieciséis representaciones de las 88 letras: versiones completas, líneas únicas, fuentes alternativas, dimensiones nativas o prefijos normalizados y referencias léxicas. No son dieciséis modelos independientes. Las nuevas ventanas no se mezclan con esas matrices para producir rangos históricos.

![UMAP del catálogo completo en los tres encoders principales.](empirical_figures/catalogue-umap.svg)

![PCA, varianza retenida y distancias originales entre publicaciones.](empirical_figures/catalogue-pca-distances.svg)

UMAP se ajusta por separado y sus huecos no son distancias literarias. Las tres primeras componentes de PCA retienen 13,46 %, 14,02 % y 15,25 % en small, large y E5 principales. El [explorador](explorer.html) mantiene vecinos calculados en el espacio original y vistas rotables. Una coordenada no representa madurez o empatía.

BERTopic produjo 3, 7 y 4 grupos principales, con siluetas originales de 0,0356, 0,0376 y 0,0152 y particiones sensibles a parámetros. Por eso las funciones de este artículo no se presentan como clústeres narrativos descubiertos. Las etiquetas temáticas y subtemáticas de generadores se conservan como otra fase; sus desacuerdos y sobreinclusiones no se convierten en interpretación de los vectores.

La revisión de remedios ya había retirado un supuesto aumento: frente a marcas crecientes de ambos lectores entre 2017 y 2023, el cotejo localizado de las diecinueve letras encontró tres apoyos claros por disco y fronteras abiertas. Ese diagnóstico permanece en [su auditoría](results/subtopic-method-audit.es.json). La revisión actual cambió además la lectura de la fuente: no empieza como promesa benigna y no reemplaza limpiamente deseo por daño.

## Reproducibilidad y coste

Los [resultados completos](research-renewal/context-probe-results.json), el [resumen recalculado](research-renewal/renewal-summary.json), las [lecturas](research-renewal/context-reader-results.json) y el [cuaderno ejecutado](analisis-qotsa-es.ipynb) permiten revisar las afirmaciones. La reconstrucción del cuaderno y las figuras desde esos archivos no llama APIs. Letras, matrices, prompts y recibos originales permanecen en la caché privada ignorada; se exportan paráfrasis, datos derivados y direcciones.

La fase nueva añadió dos peticiones de embeddings y 36 de lectura, con coste estimado de USD 0,08779565. El estudio acumulado queda en USD 3,6083968, sin reservas pendientes, bajo el límite conservador de USD 5. Los importes proceden del ledger común y de los tokens registrados, no de una promesa de coste futuro.

La prueba no entrena un encoder narrativo. La distinción de [Sterner y colaboradores](https://aclanthology.org/2026.eacl-long.71/) entre conservar argumento y variar superficie es un antecedente pertinente; no se importan su entrenamiento ni sus resultados como rendimiento propio. Aquí se midió afinidad bajo descripciones fijadas y sensibilidad de pasajes concretos.

[Volver a las conclusiones del artículo](index.html#conclusiones).

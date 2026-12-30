# Métodos y comprobaciones: retorno contextual en QOTSA

Esta ficha acompaña dos ensayos: el de [las letras de la banda](https://carlosdanieljimenez.com/es/post/2026-11-03-qotsa-from-loop-to-arc/) y el de [la prueba con pares de frases](https://carlosdanieljimenez.com/es/post/2026-12-29-two-opposite-queries-one-answer/). El archivo documental se cerró el 26 de octubre de 2026; la prueba de contexto es del 28 de octubre. La revisión editorial del 29 de octubre reutiliza sus resultados, añade la comparación visual del censo de subtemas y vuelve a ejecutar el cuaderno sin llamadas API. Se conservan los resultados anteriores, sus límites y las correcciones de interpretación. Las mediciones no se presentan como confirmación reservada de una evolución histórica. La reestructuración del 3 de noviembre reorganiza el artículo en torno a la evolución entre discos. Añade el análisis del campo de desarrollo de la rúbrica, las trayectorias de estrofas en seis representaciones con sus vistas PCA y la serie temporal de temas y subtemas. La tabla de cruces y la descomposición de varianza pasan a esta ficha.

## Escalas de evidencia

| Escala | Unidad y cobertura | Qué permite afirmar |
| --- | --- | --- |
| Catálogo | 90 pistas: 88 letras y dos instrumentales, ocho programas de estudio de 1998–2023 | Geometría y sensibilidades de ese archivo definido |
| Atlas crítico | Doce casos elegidos, uno o dos por publicación | Operaciones y contrapruebas localizables; no prevalencias |
| Prueba de contexto | Seis canciones, dos ocurrencias por canción y tres ventanas | Sensibilidad de representaciones y lecturas a esas entradas |
| Revisión literaria posterior | Ocho casos, 41 nodos y 33 relaciones entre pasajes | Argumentos y alternativas de lectura; no extracción automática o prueba reservada |

El atlas de doce casos y los ocho mapas son selecciones parcialmente coincidentes: comparten cinco canciones y reúnen quince distintas. Coinciden *In My Head*, *Suture Up Your Future*, *Fortress*, *Made to Parade* y *Emotion Sickness*. Los mapas añaden *I'm Designer*, *Hideaway* y *Sicily*. Entre los ocho mapas y los seis casos vectoriales solo coincide *Fortress*. No son muestras anidadas ni la lectura de quince canciones equivale a medirlas todas con la prueba de contexto.

El [atlas temporal](research-renewal/temporal-argument-atlas.es.json) se escribió desde las fuentes sin consultar las nuevas salidas vectoriales, después de la exploración previa del catálogo. No es una muestra aleatoria ni una codificación exhaustiva de arcos en las 88 letras. Las fechas son de publicación, no fechas probadas de escritura; dos canciones no forman por defecto una biografía compartida.

Las transcripciones principales proceden de LRCLIB, con direcciones de línea y hashes. Se obtuvieron 86 versiones alternativas de Genius para estudiar sensibilidad. Dos plataformas pueden compartir transcripción o delimitar de otra manera radio, voces y contracantos. Las versiones no se mezclan silenciosamente. Las dos instrumentales conservan su posición y quedan fuera de denominadores de letras. Las palabras sueltas y las repeticiones se retienen.

## El atlas como material de consulta

![Doce casos ordenados por publicación, con su operación y modalidad.](research-renewal/figures/renewal-temporal-atlas.svg)

*Cada tarjeta recoge una lectura elegida, no la voz representativa del álbum. Los años son fechas de publicación. Los resultados pendientes se nombran por su foco: descarte de la fotografía, retirada del perfume o valor deseado. Esto permite reconocer otros cambios afirmados dentro de la misma letra.*

El [archivo de casos](research-renewal/temporal-argument-atlas.es.json) conserva las categorías originales. La precisión de los rótulos de la figura es editorial y no modifica esa selección congelada ni los prototipos del experimento.

## Qué se llama desarrollo en esta revisión

Se separan acontecimiento representado, revaloración figurada, reasignación enunciativa y persistencia. La distinción entre secuencia y mediación procede de la [narratología de poesía de Hühn y Sommer](https://www-archiv.fdm.uni-hamburg.de/lhn/node/40.html); la discusión de [Culler sobre apelación lírica](https://press.ici-berlin.org/doi/10.37050/ci-30/culler_problem-of-community.html) impide convertir todo pronombre en una persona estable. El protocolo es una síntesis operativa de esta investigación, no un clasificador publicado que se haya importado.

La investigación de [Bamman y colaboradores](https://anthology.ach.org/volumes/vol0003/measuring-stories-in-contemporary-songs/) mide narratividad mediante agentes, secuencia y mundo, no la estructura interna de los arcos que aquí se discuten. No se ejecutó su clasificador. Tampoco se convierte una curva de sentimiento en una reconstrucción de acontecimientos.

La [revisión previa de anclajes](research-renewal/narrative-anchor-review.es.json) conserva qué nivel puede sostener cada comparación. Fuente y naves permiten superposición de marcos; Fortress cambia posesor y función de una familia de imágenes. En las persistencias se fija un foco, sin afirmar que todo el resto del texto permanezca idéntico.

## Revisión por tres especialidades

La nueva revisión distribuyó tareas entre un especialista en embeddings, NLP y narrativa; un ingeniero de IA; y un investigador y crítico literario. Sus informes se conservan: [NLP y representación](research-renewal/nlp-specialist-review.es.md), [ingeniería y evaluación](research-renewal/ai-engineer-review.es.md) y [lectura crítica](research-renewal/literary-specialist-review.es.md). El artículo se reescribió y volvió a contrastar con los tres. El reparto no crea una validación independiente de todas las interpretaciones ni una verdad por votación.

La investigación adicional separa el [cambio y su relevancia](https://www-archiv.fdm.uni-hamburg.de/lhn/node/39.html), la [re-enunciación lírica](https://press.ici-berlin.org/doi/10.25620/ci-15/giusti_recitation.html), las [preguntas abiertas y el cierre](https://ejournals.bib.uni-wuppertal.de/diegesis/en/article/view/104), y [modalidad y factualidad lingüística](https://aclanthology.org/2025.coling-main.425/). La aplicación a canciones es nuestra lectura; no se ejecutaron esos sistemas ni se midieron respuestas de oyentes.

Los [mapas de estados](research-renewal/literary-state-maps.es.json) son una anotación crítica posterior al experimento: actor y destinatario cuando se pueden establecer, modalidad, nivel, posiciones, resultado y residuo. Sus ocho canciones contienen 41 nodos y 33 aristas. Las referencias se validan contra líneas no vacías, sin exportar versos. La fotografía de Suture puede representar al propio yo; Emotion sí afirma una transición figurada aunque retirar el perfume permanezca como proyecto. La repetición de Designer admite una lectura irónica, pero también una referencia al estilo o repertorio: el dato observable es la recurrencia.

Las figuras distinguen afirmaciones y proyectos. Su separación horizontal es regular y conserva orden de exposición; no es una medida de duración, distancia vectorial o causalidad. Las relaciones de oferta, deuda y rechazo son anotaciones de pasajes, no grupos aprendidos. No se clasifican las 88 letras con estas categorías.

El [explorador de contexto](research-renewal/narrative-explorer.html) usa resultados guardados y muestra por separado el texto de entrada, las afinidades y el cálculo.

La edición pasó después por tres ciclos sucesivos con lectores de contexto nuevo: [primero](research-renewal/independent-pass-1.es.md), [segundo](research-renewal/independent-pass-2.es.md) y [tercero](research-renewal/independent-pass-3.es.md). Cada lector recibió la versión corregida del ciclo anterior. El [registro](research-renewal/independent-revision-log.json) conserva hashes de entrada y salida, objeciones y cambios. El primer ciclo añadió a Parade el pasaje de identidad y adoración tras las cadenas y corrigió una generalización de modelos; el segundo unió Fortress con su medición y explicó la diferenciación relativa de las naves; el tercero precisó la conclusión histórica y la guía del plano. Los vectores y el contrato congelado no cambiaron.

El 29 de octubre se hicieron otros tres ciclos sucesivos e independientes: [primero](research-renewal/new-pass-1-20261029.es.md), [segundo](research-renewal/new-pass-2-20261029.es.md) y [tercero](research-renewal/new-pass-3-20261029.es.md). El [registro nuevo](research-renewal/new-revision-log-20261029.json) encadena las versiones. Recuperaron el recorrido de ocho publicaciones y el censo de seis subtemas, corrigieron la secuencia de Sicily y el alcance de los rótulos pendientes, separaron las selecciones de casos y precisaron margen relativo y cobertura de recuperación. La [auditoría visual](research-renewal/new-visual-audit-20261029.es.md) documenta las figuras. No se añadieron peticiones a proveedores ni se recodificaron los resultados para producir una tendencia más atractiva.

## Geometría exacta de una pregunta formulada

El [análisis añadido](research-renewal/narrative-nlp-geometry.json) reconstruye las matrices ya calculadas, sin nuevas APIs. Para dos prototipos unitarios A y B define una base ortogonal: `s=(A+B)/||A+B||` y `d=(B−A)/||B−A||`. Una ventana v tiene coordenadas `x=v·s` e `y=v·d`. Las afinidades se recuperan como `cos(v,A)=(||A+B||x−||B−A||y)/2` y `cos(v,B)=(||A+B||x+||B−A||y)/2`.

Se guardan 60 bases, 360 puntos, 180 desplazamientos temprano–tardío y 30 comparaciones entre direcciones de las dos redacciones. El error máximo al reconstruir las afinidades es 2,22×10⁻¹⁶. El residuo es norma ortogonal, no significado ausente, ruido o varianza semántica. Las distancias del plano suelen subestimar las distancias completas. El eje suma no se etiqueta como tema común: esa equivalencia semántica no está probada.

La [auditoría de todas las formulaciones](research-renewal/narrative-nlp-wording-audit.es.json) conserva seis casos y cinco representaciones; [su lectura](research-renewal/narrative-nlp-wording-audit.es.md) explica los alcances. En las naves, el coseno entre direcciones de redacciones es 0,317 en small, 0,208 en large y 0,529 en E5; en Fortress, 0,656, 0,643 y 0,668. Un acuerdo de signo no acredita un eje idéntico ni replicación independiente. El ángulo tampoco clasifica una redacción como correcta o incorrecta.

Para los pasajes temprano y tardío de las naves, ambos de seis líneas, el plano conserva 0,77705 % y 1,97099 % del desplazamiento euclídeo al cuadrado en large. Son las dos redacciones de esa comparación, no las ventanas de una y seis líneas. No son porcentajes de significado explicado ni proporción de información que el modelo conserva.

Esta separación entre tema, operación y resultado dialoga con [SemEval-2026](https://narrative-similarity-task.github.io/) y [COGNAC](https://aclanthology.org/2026.semeval-1.290/). No se importan sus resultados de historias como desempeño de este corpus lírico. Aquí no se entrenó un encoder especializado en arcos.

Un margen mayor no exige mayor afinidad con B. En las naves, small/I/seis líneas, cos A baja de 0,339411 a 0,293909 y cos B de 0,197083 a 0,192927. B−A aumenta de −0,142328 a −0,100983 porque A cae más. El cuaderno muestra las cuatro comparaciones de seis líneas de small/large con sus afinidades individuales; el artículo conserva esa distinción al hablar de desplazamiento relativo.

## Doce controles originales de calibración

[semantic-controls.json](semantic-controls.json) contiene doce tripletas originales, ajenas a QOTSA, que según el propio archivo se fijaron antes de su primera ejecución. La preferencia construida es `cos(ancla, paráfrasis conservadora) > cos(ancla, modificación)`. Hay dos ejemplos de cada operación: alcance de negación, inversión de participantes, referencia temporal, posibilidad frente a aserción, promesa frente a cumplimiento y valoración de una condición.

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

## Varianza del cambio de margen

Para cada encoder, redacción y tamaño de ventana, el cambio de cada caso es el margen tardío menos el margen temprano. Cada margen es coseno con B menos coseno con A. La varianza descriptiva es el promedio de los seis desvíos cuadrados respecto de la media de esos cambios, con denominador seis. Se comparan los mismos casos entre tamaños. Los perfiles A y B son específicos de cada caso.

La magnitud se expresa en unidades del margen al cuadrado. Describe dispersión entre casos en cada condición, con el encoder y la formulación fijos. La varianza retenida por PCA del catálogo completo responde a otra pregunta geométrica. Los seis casos fueron elegidos para examinar contrastes, por lo que esta comparación describe el panel observado.

Como análisis posterior de sensibilidad, se retira cada canción por turno de las tres ventanas y se recalcula la varianza sobre los cinco contrastes restantes. Se compara la forma de las curvas dentro de cada subconjunto emparejado. El rango de esas exclusiones muestra influencia de casos, sin interpretación probabilística. En la prueba, retirar *Fortress* mueve el máximo de tres a una línea en ocho pares de encoder y redacción.

[Resultados por condición y exclusión](research-renewal/context-variance.json) · [Figura completa](research-renewal/specialist_figures/context-variance.svg).

## Normalización del eje y descomposición

Con vectores unitarios, Δm = (v tardío − v temprano) · (B − A). Dividir Δm entre la norma de B − A da la proyección sobre el eje de longitud uno. Se verifican **180** identidades con los márgenes y los ejes congelados. La normalización controla la separación de las descripciones y conserva direcciones específicas de cada caso. Las comparaciones se realizan por encoder y redacción.

Para cada ventana se descompone la varianza poblacional en la media ponderada de las varianzas dentro de los dos grupos y la varianza ponderada de sus medias. Cada grupo de tres tiene peso de un medio. Los grupos se formaron para contrastar lecturas de cambio y persistencia. En cinco pares caso y ventana, el texto temprano y tardío de los controles es idéntico. La descomposición es descriptiva. El pico a tres líneas con margen bruto en large I depende principalmente de la dispersión dentro de los grupos.

![Descomposición de varianza dentro y entre grupos y sensibilidad a la longitud del eje.](research-renewal/specialist_figures/arc-scale-decomposition.svg)

[Resultados y hashes de insumos](research-renewal/arc-scale-sensitivity.json)

## Eliminación de líneas y control de orden

En los tres casos de contraste se toma el contexto tardío de seis líneas y se retira cada una por turno. Se calculan tanto la pérdida de afinidad con B como la pérdida del margen B−A, con rango entre las seis eliminaciones y palabras retiradas. Son dos resultados distintos: en las naves el anclaje tiene rango 1 sobre el margen en las seis combinaciones densas; para cos B, small con una redacción le asigna rango 2.

![Todas las eliminaciones, sus longitudes y los impactos registrados.](research-renewal/figures/renewal-line-ablation.svg)

*La ablación modifica léxico, longitud y normalización. No se interpreta como atención del modelo, mecanismo causal interno o importancia universal del pasaje. Una repetición puede mantener disponible la misma relación después de retirar una línea.*

Invertir el orden de las mismas seis líneas aporta un control adicional. La referencia unigramática conserva su representación por construcción; los otros espacios pueden variar. La comparación mide sensibilidad al orden suministrado. El orden de exposición no siempre coincide con la cronología recuperable, por lo que una similitud alta no basta para diagnosticar un error narrativo.

| Representación | Coseno mínimo entre original e inversión | Mayor cambio absoluto del margen | Inversiones del perfil ganador |
| --- | ---: | ---: | ---: |
| TF–IDF unigrama | 1,000 | 0,00000 | 0 de 6 |
| TF–IDF unigrama y bigrama | 0,942 | 0,00014 | 0 de 6 |
| Small | 0,958 | 0,03612 | 0 de 6 |
| Large | 0,926 | 0,07031 | 0 de 6 |
| E5 | 0,996 | 0,00570 | 0 de 6 |

Cada fila cruza tres ventanas tardías invertidas con dos formulaciones para evaluar los márgenes. El coseno entre la original y su inversión se repite entre formulaciones. Los máximos son descriptivos. [Resultados de la inversión](research-renewal/context-probe-results.json)

La [validación numérica](research-renewal/context-probe-validation.json) recalculó las 240 filas, 180 ablaciones y 30 comparaciones de orden desde sus matrices privadas. Verificó hashes, dimensiones, valores finitos y ausencia de truncamiento. Verificar esas identidades no valida una interpretación literaria.

## Lectura condicionada y LangGraph

El [contrato de lectura](research-renewal/context-reader-design.json) fijó 36 peticiones: seis casos, tres ventanas y dos proveedores. Cada entrada tiene dos extractos en orden de presentación y dos juegos de descripciones, con las opciones reordenadas por hash. Se ocultan título, artista, año y posiciones numéricas de fuente mediante IDs opacos. Una letra reconocible puede seguir activando asociaciones aprendidas.

El grafo ejecuta tres nodos: recuperación exacta de las ventanas fijadas, interpretación de perfiles y validación de direcciones. Los lectores no reciben los vectores. Cada descripción se evalúa por separado como apoyada, no apoyada o ambigua en ese extracto. No se fuerza exclusividad ni se interpreta no apoyada como ausencia en toda la letra.

Se recibieron 36 respuestas y 288 campos. Dos campos de Haiku citan una dirección fuera del extracto al que correspondían; se conservan y se excluyen de los agregados de campos utilizables. No hubo peticiones fallidas. La etiqueta global `relation` no operacionalizó suficientemente «overlapping» frente a «maintained»; permanece como diagnóstico, fuera de las inferencias. No se recodifica retrospectivamente.

El [cotejo de las doce respuestas de seis líneas](research-renewal/context-reader-source-audit.es.json) vuelve a sus 96 campos con las fuentes y las descripciones congeladas. Encuentra aceptaciones fuera del extracto, rechazos de una descripción respaldada y casos parciales por alcance o atribución. Mini llega a proponer acciones sucesivas en un inventario. La revisión no altera outputs ni calcula exactitud general: no es un conjunto de referencia verdadero o una muestra independiente de desempeño. Una cita válida tampoco demuestra apoyo de todas las cláusulas.

## Por qué no se reutiliza como victoria el RAG anterior

La fase anterior ejecutó seis tareas dirigidas, siete políticas y dos lectores. Sus 84 celdas contienen 70 condiciones distintas de petición; algunas se reutilizan. Las condiciones de texto completo reciben más material y no son una comparación de recuperación a igual presupuesto.

Una nueva [referencia aleatoria exacta](research-renewal/rag-random-reference.json) conserva la diversificación de una selección por canción antes de completar cuatro bloques. Su exposición media esperada de anclajes es 0,5529 y sus tareas completas esperadas, 1,892 de seis. Los recuperadores completan dos. Una tarea tiene exactamente cuatro bloques y los expone todos por construcción; otra recibe cuatro de cinco. El resultado previo no demuestra por sí solo descubrimiento autónomo ni permite ordenar políticas por calidad narrativa.

«Completa» significa aquí que la selección expone todos los anclajes requeridos por esa tarea; no que una respuesta sea correcta. La comparación de dos frente a 1,892 se refiere solo a cobertura completa. Las coberturas parciales conservan sus métricas distintas en el archivo.

La prueba nueva es de contexto por anclajes elegidos. La propuesta de buscar pasajes breves y ampliar por fuente es una consecuencia arquitectónica plausible, todavía no una victoria demostrada en búsqueda libre sobre el catálogo.

## Búsqueda restringida y búsqueda en el catálogo

La repetición local usa las seis consultas originales, los dos encoders densos almacenados y 513 bloques de 88 letras. El ranking por coseno devuelve hasta cuatro bloques. La comparación principal mantiene fijo el ranking y cambia su conjunto de candidatos: canciones indicadas por la tarea o catálogo completo. La variante con cuota se incluye para comprobar las exposiciones del flujo anterior. Un bloque cuenta si contiene una dirección designada; una tarea se completa cuando aparecen todas sus direcciones.

La cobertura parcial media promedia la fracción recuperada de cada consulta. La referencia uniforme se calcula exactamente para cada conjunto de candidatos. En el conjunto restringido, la referencia completa 1,89 tareas en esperanza. Una de las dos tareas completadas devuelve todos sus candidatos por construcción. En el catálogo, ambos encoders recuperan 2 de las 18 direcciones designadas y ninguna tarea completa. El control reutiliza consultas y anclajes conocidos. Los anclajes miden acceso a un conjunto especificado de pasajes y dejan abierta la pertinencia de otros bloques. [Resultados por consulta](research-renewal/retrieval-scope.json)

## El atlas global sigue disponible

La primera exploración conserva tres familias de encoders y dieciséis representaciones de las 88 letras: versiones completas, líneas únicas, fuentes alternativas, dimensiones nativas o prefijos normalizados y referencias léxicas. No son dieciséis modelos independientes. Las nuevas ventanas no se mezclan con esas matrices para producir rangos históricos.

![UMAP del catálogo completo en los tres encoders principales.](empirical_figures/catalogue-umap.svg)

![PCA, varianza retenida y distancias originales entre publicaciones.](empirical_figures/catalogue-pca-distances.svg)

UMAP se ajusta por separado y sus huecos no son distancias literarias. Las tres primeras componentes de PCA retienen 13,46 %, 14,02 % y 15,25 % en small, large y E5 principales. El [explorador](explorer.html) mantiene vecinos calculados en el espacio original y vistas rotables. Una coordenada no representa madurez o empatía.

BERTopic produjo 3, 7 y 4 grupos principales, con siluetas originales de 0,0356, 0,0376 y 0,0152 y particiones sensibles a parámetros. Por eso las funciones de este artículo no se presentan como clústeres narrativos descubiertos. Las etiquetas temáticas y subtemáticas de generadores se conservan como otra fase; sus desacuerdos y sobreinclusiones no se convierten en interpretación de los vectores.

![Detecciones de los seis subtemas por álbum y coincidencias entre lectores.](research-renewal/specialist_figures/revision-subtopics-by-album.svg)

*El extremo inferior cuenta canciones marcadas por ambos lectores. El superior incluye las que marcó al menos uno. La franja muestra desacuerdo de etiquetado en el corpus.*

La revisión de remedios ya había retirado un supuesto aumento: frente a marcas crecientes de ambos lectores entre 2017 y 2023, el cotejo localizado de las diecinueve letras encontró tres apoyos claros por disco y fronteras abiertas. Al contar todos los casos de frontera se pasa de 5/9 a 6/10, frente a 3/9 y 3/10 con el criterio estricto. Los dos recuentos son un contraste de sensibilidad a la regla, no estimaciones independientes. El diagnóstico permanece en [su auditoría](results/subtopic-method-audit.es.json). La revisión actual cambió además la lectura de la fuente: no empieza como promesa benigna y no reemplaza limpiamente deseo por daño.

## Coocurrencia y sensibilidad entre lectores

Para cada etiqueta y disco, el intervalo gráfico va de la intersección de las detecciones positivas a su unión. Los juicios ambiguos se mantienen visibles en el explorador. Cada denominador es el número de letras elegibles del disco. Para una pareja de etiquetas, el índice de Jaccard de cada lector divide el número de canciones que marca con ambas por el número que marca con al menos una. La exploración inicial usó una referencia de independencia global: multiplicar las frecuencias marginales y dividir entre 88 (12,55 y 43,75 coincidencias esperadas para credibilidad y remedio). El artículo usa la referencia condicionada al álbum descrita en el párrafo siguiente (13,79 y 44,19). En ambas, el cociente entre observado y esperado de esa pareja es cercano a uno para los dos lectores. Los modelos pueden compartir sesgos y los desacuerdos no representan un intervalo de confianza.

[Exploración y conteos](research-renewal/subtopics-exploration.json) · [Explorador por canción y evidencia](research-renewal/specialist_figures/subtopics-explorer.html)

El análisis de sensibilidad cuenta primero solo etiquetas positivas y repite el cálculo incluyendo los juicios ambiguos. Para comparar coocurrencias bajo independencia condicional al álbum, se multiplica el número de positivos de cada etiqueta dentro de un disco, se divide entre el número de letras de ese disco y se suman los valores esperados de los ocho álbumes. Se conserva por separado el margen de cada lector. Se trata de una comparación descriptiva de conteos observados y esperados. [Sensibilidad de la regla y tasas por álbum](research-renewal/subtopic-sensitivity.json)

## Arcos por disco: desarrollo y mecanismo

La rúbrica de subtemas pedía a cada lector, para cada subtema presente, un **mecanismo** y un **desarrollo**: `kept`, `attempted`, `reported_change`, `revaluation` o `unclear`. La versión anterior del artículo contaba solo presencias. Este análisis reutiliza las mismas 176 respuestas congeladas (88 letras × 2 lectores), sin nuevas llamadas a proveedores. Lo ejecuta `research-renewal/arc_development.py`, que guarda los hashes de sus insumos en [arc-development.json](research-renewal/arc-development.json).

| Decisión | Definición | Estatus |
| --- | --- | --- |
| Letra con arco | Al menos un subtema presente con desarrollo `attempted`, `reported_change` o `revaluation` | Fijada al diseñar este análisis, después de la exploración |
| Arco estricto | Solo `reported_change` o `revaluation` | Sensibilidad; recuentos pequeños |
| Periodos | 1998–2002, 2005–2007, 2013–2023 | Elegidos después de ver la serie por disco |
| Longitud | Palabras de la transcripción; tercios del catálogo | Control |
| Repetición | Fracción de líneas cantadas que repiten otra línea de la misma letra | Control y descriptor de forma |

**Acuerdo.** κ = 0,34 para «la letra tiene arco». Por subtema, el κ de presencia es 0,48 (retención), 0,56 (amparo), 0,30 (rastros), 0,39 (credibilidad), 0,25 (yo como precio) y 0,29 (remedio). Cuando ambos lectores marcan el mismo subtema (139 pares), coinciden en el desarrollo en 106. La mayoría de esas coincidencias son `kept`/`kept` (96) y solo 12 son arcos para ambos.

**Controles de longitud.** La permutación reasigna los periodos dentro de cada tercio de longitud, con 20.000 permutaciones y semilla fija. El estadístico es la proporción tardía menos la temprana. El resultado es p = 0,0024 (Mini), 0,0272 (Haiku) y 0,0034 (ambos). Los modelos logísticos dan razones de odds por década de 3,68 [1,75–7,70] en Mini y 1,79 [1,03–3,11] en Haiku. Al añadir log(palabras) y repetición bajan a 2,35 [0,98–5,66] y 1,13 [0,57–2,24]. Década, longitud y repetición están correlacionadas en este corpus, y con 88 letras el modelo no puede asignar el efecto a una sola de ellas. El artículo lo presenta como un cambio conjunto de forma y arco, no como un efecto independiente del periodo.

**Mecanismos.** Las proporciones se calculan sobre las etiquetas presentes de cada subtema y periodo, por lector. Los denominadores son pequeños: por ejemplo, Mini marca rastros 4 veces en 1998–2002. Para el amparo, la regresión de Mini no es estimable por separación (cero casos tempranos), por lo que se informa la permutación (p = 0,0012; Haiku, 0,0036). Para credibilidad, el salto posterior a 2000 se mantiene en Mini al ajustar por longitud y repetición: razón de odds 4,90 [1,35–17,78]. En Haiku lo explican la longitud y la repetición.

**Qué no mide.** El desarrollo es un juicio sobre seis subtemas que se escribieron después de explorar el catálogo. La refiguración de una imagen fuera de esos subtemas, como la colisión de *I Sat by the Ocean*, no se registra. Las transcripciones no marcan verso, estribillo o puente, de modo que una repetición estructural y una repetición argumentativa cuentan igual. La autoría vocal está documentada en 11 de las 90 pistas ([auditoría de créditos](results/credits-audit.json)).

Las figuras ([forma](research-renewal/specialist_figures/form-by-album.svg), [arcos](research-renewal/specialist_figures/arcs-by-album.svg), [matriz](research-renewal/specialist_figures/arc-swimlane.svg), [mecanismos](research-renewal/specialist_figures/mechanism-shift.svg)) las genera `research-renewal/arc_development_figures.py`, con versiones de escritorio y de móvil. Los dos colores de lector se validaron con un comprobador de paleta (contraste, separación para daltonismo) y van siempre acompañados de forma de marcador y etiqueta.

## Trayectorias de estrofas: seis representaciones y PCA

Cada letra se corta cada seis líneas no vacías, sin mirar las líneas en blanco de la transcripción (`prepare_catalogue.py`): 513 bloques, entre 2 y 12 por canción y una mediana de 5,5. Aquí se llaman estrofas por comodidad, pero solo 22 coinciden con una estrofa de la transcripción. Hasta el 29 de diciembre de 2026 este documento decía que la letra se dividía en sus estrofas, y no era así; la [sensibilidad al corte](#sensibilidad-al-corte) mide cuánto importa. Cada bloque se representa de seis maneras:

- OpenAI `text-embedding-3-small` y `-large`, a 1.024 dimensiones, con los vectores ya calculados en la fase de catálogo;
- tres modelos locales, ejecutados sin coste: `multilingual-e5-large-instruct` (con instrucción sobre situación, postura y acción), `multilingual-e5-small` y `paraphrase-multilingual-MiniLM-L12-v2`;
- TF–IDF de unigramas y bigramas, ajustado sobre los 513 bloques, como referencia léxica.

Ningún bloque se truncó en los modelos locales. En MiniLM se amplió la ventana de 128 a 256 tokens; el bloque más largo tiene 130. Lo calcula `research-renewal/arc_trajectories.py` (`--encode` para los modelos locales; sin argumentos para el análisis). El resultado, sin texto de las letras, está en [arc-trajectories.json](research-renewal/arc-trajectories.json).

**Medidas**, con distancia = 1 − coseno:

- **novedad**: para cada estrofa a partir de la segunda, la distancia a la estrofa anterior más parecida, dividida por la distancia media entre las estrofas de esa canción;
- **recurrencia**: la proporción de estrofas cuya anterior más parecida está a menos de la mitad de esa distancia media;
- **deriva**: la correlación de rangos entre la separación de dos estrofas en la canción y su distancia, expresada como percentil frente a todas las reordenaciones de las mismas estrofas (exhaustivo hasta seis estrofas; 2.000 órdenes al azar por encima). Un 0,5 indica que el orden no importa;
- **cociente de retorno**: la distancia entre la primera y la última estrofa dividida por la distancia media. Lo descarto como medida de bucle porque el denominador se encoge cuando hay estrofas repetidas, lo que invierte su lectura: su correlación con la repetición literal va de +0,37 a +0,70. Se conserva en el JSON.

Las comparaciones entre periodos usan la mediana tardía menos la temprana y permutan el periodo dentro de tercios de número de estrofas (20.000 permutaciones).

| Representación | Novedad | Recurrencia | Deriva | ρ novedad–repetición literal | Distancia entre discos frente a años |
| --- | ---: | ---: | ---: | ---: | ---: |
| OpenAI small | +0,054 (p = 0,005) | −0,225 (p = 0,001) | +0,024 (p = 0,537) | −0,64 | +0,29 (p = 0,092) |
| OpenAI large | +0,039 (p = 0,014) | −0,225 (p < 0,001) | +0,017 (p = 0,389) | −0,64 | +0,32 (p = 0,081) |
| E5 large instruct | +0,060 (p < 0,001) | −0,250 (p = 0,015) | +0,095 (p = 0,068) | −0,60 | +0,34 (p = 0,068) |
| E5 small | +0,069 (p = 0,003) | −0,082 (p = 0,094) | +0,113 (p = 0,143) | −0,63 | +0,32 (p = 0,069) |
| MiniLM multilingüe | +0,063 (p = 0,001) | −0,167 (p = 0,004) | −0,050 (p = 0,779) | −0,59 | +0,26 (p = 0,117) |
| TF–IDF (léxico) | +0,030 (p = 0,014) | −0,309 (p < 0,001) | +0,042 (p = 0,341) | −0,75 | −0,02 (p = 0,492) |

La última columna da la correlación entre la distancia coseno de los centros de cada disco, en todas las dimensiones, y los años que separan a cada par de discos. Su p sale de las 40.320 permutaciones de las etiquetas de disco. Por canción, la novedad coincide mucho entre representaciones (ρ de 0,77 a 0,97); la deriva algo menos (0,58 a 0,91). En todos los periodos y representaciones, la deriva supera el 0,5 en la mayoría de las letras (prueba binomial, p < 0,0001 en cada representación). La deriva de las 14 letras en que ambos lectores ven arco no difiere en ninguna dirección consistente de la del resto.

**Modelos de OpenAI a dimensión completa.** El 3 de noviembre se pidieron los 513 bloques a `text-embedding-3-small` (1.536 dimensiones) y `text-embedding-3-large` (3.072), los dos modelos de embeddings que lista la cuenta, con `research-renewal/openai_block_embeddings.py`. Fueron 21.822 tokens por modelo y USD 0,0033 en total; el estudio queda en USD 3,6118, bajo el límite de USD 5. El recibo está en [openai-block-embeddings.json](research-renewal/openai-block-embeddings.json). De esos vectores se derivan prefijos de 256, 512 y 1.024 componentes, renormalizados. El prefijo de 1.024 coincide con los vectores pedidos a 1.024 en octubre: coseno mediano 1,000, mínimo 0,997. En las ocho variantes, la novedad sube en los discos tardíos (p entre 0,0001 y 0,025), la recurrencia baja (p ≤ 0,023) y la deriva no cambia (p entre 0,24 y 0,73). La deriva de las letras con arco no difiere de la del resto en ninguna variante (Mann–Whitney, p entre 0,38 y 0,91). La correlación entre años y distancia de discos va de 0,25 a 0,38; solo small a 256 dimensiones baja de 0,05 (p = 0,041), lo que con doce comparaciones no se interpreta. Por canción, la novedad a 256 dimensiones y a dimensión completa correlaciona 0,95 (large) y 0,97 (small).

**PCA.** Hay dos vistas. La primera ajusta una PCA del catálogo sobre los 513 bloques y promedia por disco; las dos primeras componentes retienen entre el 2 % (TF–IDF) y el 10 % (E5 large). La segunda ajusta una PCA sobre las desviaciones de cada bloque respecto de la media de su canción y traslada cada recorrido para que empiece en el origen; el plano retiene un 8 % en E5 large. Son vistas para orientar la lectura. Las pruebas se hacen en las dimensiones completas, y los signos de las componentes son arbitrarios.

### Sensibilidad al corte

`research-renewal/cut_sensitivity.py` repite las pruebas de época y los ejes de las seis canciones con otros trece cortes: las estrofas que marcan las líneas en blanco, bloques de tres a diez líneas y bloques de seis que empiezan de una a cinco líneas más abajo. Cubre E5 large, E5 small, MiniLM y TF–IDF (BGE-M3 solo en los ejes); los dos modelos de OpenAI pedirían llamadas nuevas. El resultado, sin letras, está en [cut-sensitivity.json](cut-sensitivity.json).

- La proporción de líneas repetidas no depende de ningún corte: la mediana baja del 35 % en los tres primeros discos al 21 % en los tres últimos (p = 0,0002).
- La subida de la novedad y la caída de la recurrencia resisten la corrección en las ocho pruebas con bloques de tres y de cuatro líneas, y en siete con el corte publicado. Con cinco o siete líneas quedan dos; con ocho o diez, ninguna. Si el corte de seis líneas empieza más abajo quedan entre una y cuatro, así que el publicado es el más favorable de los seis.
- Con las estrofas de la transcripción, en las 73 letras que las marcan, la dirección es la misma y la corrección queda en el umbral (q desde 0,0502).
- La deriva alta de todas las épocas depende del corte, y lo más probable es que venga de partir estrofas en dos. Con las estrofas de la transcripción, su mediana baja a un percentil de 0,35 a 0,52.
- «Fortress», que en la transcripción no trae líneas en blanco, avanza en los cuatro modelos con los otros once cortes. Este archivo sortea 2.000 ordenaciones; con todas las posibles, o con dos millones al azar en los tres cortes que dan más de diez bloques, resiste la corrección en BGE-M3 con tres de los doce cortes: el publicado, el de tres líneas y el de seis que empieza una línea más abajo.

### Cuánto aguanta cada resultado

`research-renewal/robustness_checks.py` reúne las comprobaciones que siguieron a la revisión del 29 de diciembre de 2026. Todas son posteriores a los resultados. La salida, sin letras, está en [robustness-checks.json](robustness-checks.json).

- **Líneas repetidas.** La mediana baja del 35 % en el primer disco al 17 % en el último. Los tres primeros están por encima de los cinco siguientes.
- **Las 116 pruebas principales corregidas juntas.** La novedad y la recurrencia resisten en cuatro de seis representaciones cada una, y la deriva en ninguna. El recuento es el mismo sin las seis pruebas repetidas y con 2.000.000 de permutaciones en lugar de 20.000.
- **El disco como unidad.** Tres discos contra tres dan 20 repartos, así que p no puede bajar de 0,05, y ninguna medida baja de 0,10. Repartiendo los periodos entre los ocho discos (560 maneras), las líneas repetidas dan p = 0,005, la novedad baja de 0,05 en dos representaciones y la recurrencia en tres, sin corregir. Con la tendencia por orden de publicación son p = 0,008, una y dos.
- **La novedad sin las líneas repetidas.** Queda entre el 24 % y el 60 % de la subida si la repetición entra en la regresión, y entre el 1 % y el 30 % si se borran las líneas ya cantadas y se vuelven a calcular los vectores en las cuatro representaciones locales.
- **«Fortress».** q = 0,0496 con todas las ordenaciones. Sin una estrofa, supera 0,05 en ocho casos de nueve.
- **Prueba de frases.** Resultados en los 70 pares que confirmó el auditor, en los 140 restantes y en los 210; por qué cayó cada par, y el puntaje de E5 large con cuatro instrucciones.
- **Referencia del coseno.** Dos estrofas distintas de una canción quedan en 0,504 y 0,514 en los modelos de OpenAI y en 0,924 en E5 large.

## Temas y subtemas en el tiempo

Los ocho temas proceden de la primera lectura del catálogo, con una rúbrica que, según su propio archivo, se fijó antes de leer (`annotation-rubric.json`); los seis subtemas, de la rúbrica exploratoria posterior. Lo calcula `research-renewal/topics_timeline.py` ([topics-timeline.json](research-renewal/topics-timeline.json)). Cada subtema se asigna al tema con el que más coincide: el mayor cociente P(tema | subtema) / P(tema) dentro de la misma canción y lector, con al menos cinco coincidencias. Así, retención y amparo quedan bajo deseo y apego (1,28 y 1,15), rastros bajo pérdida y separación (1,36), credibilidad bajo alienación social (1,17), el yo como precio bajo intercambio material (3,20) y remedio bajo evasión y alteración (1,77). La asignación describe coincidencias; no es una taxonomía validada.

## Comprobación con la rúbrica previa

La primera rúbrica del catálogo, que según su archivo se fijó antes de cualquier lectura, ya pedía etiquetas de arco. Cuento como movimiento la calificación, la réplica, la revaloración o la transición reportada. Mini pasa de 22 de 34 letras con movimiento en 1998–2002 a 27 de 29 en 2013–2023 (permutación dentro de tercios de longitud: p = 0,013). Haiku pasa de 9 de 34 a 7 de 29 (p = 0,63). El desenlace «cambio deseado o prometido» no cambia de forma clara en ninguno de los dos. El aumento de arcos replica, por tanto, en un lector y no en el otro.

## Material retirado del artículo

La reestructuración llevó aquí dos piezas que contestaban preguntas de versiones anteriores. La primera es la tabla de cruces del perfil A al B al final. Cada celda tiene como denominador tres *encoders* densos por dos redacciones.

| Caso | 1 línea | 3 líneas | 6 líneas |
| --- | ---: | ---: | ---: |
| *Un-Reborn Again* | 3/6 | 1/6 | 3/6 |
| *I Sat by the Ocean* | 6/6 | 1/6 | 0/6 |
| *Fortress* | 6/6 | 6/6 | 6/6 |
| *Feel Good Hit of the Summer* | 0/6 | 0/6 | 0/6 |
| *Sick, Sick, Sick* | 0/6 | 0/6 | 1/6 |
| *Villains of Circumstance* | 0/6 | 0/6 | 0/6 |

El cruce depende de la ventana aunque el desplazamiento tenga el mismo signo. *Un-Reborn Again* tiene Δm positivo en las 18 configuraciones y cruza en 3, 1 y 3 de seis. La métrica principal es Δm. La segunda pieza es la descomposición de la varianza entre casos. Su máximo a tres líneas se debe sobre todo a *Fortress* (81,4 % de la suma de desvíos cuadrados en large, primera redacción), y tres de los seis casos tienen Δm = 0 por construcción en las ventanas de una línea.

![Varianza por ventana, contribuciones por canción y efecto de omitir Fortress.](research-renewal/specialist_figures/arc-variance-decomposition.svg)

La versión previa completa del artículo se conserva en `research-renewal/post-before-restructure-20261103.es.md`.

## Registro del estudio

Hasta el 29 de diciembre de 2026, casi todo este registro iba plegado al final del ensayo. Ese día el ensayo se partió en dos: [Cuando el estribillo desaparece](https://carlosdanieljimenez.com/es/post/2026-11-03-qotsa-from-loop-to-arc/), sobre las letras de la banda, y [Dos consultas opuestas, la misma respuesta](https://carlosdanieljimenez.com/es/post/2026-12-29-two-opposite-queries-one-answer/), sobre la prueba con pares de frases. Aquí están el registro completo y los pasajes técnicos que ya no caben en ninguno de los dos.

### Corpus

Ocho discos de estudio, de *Queens of the Stone Age* (1998) a *In Times New Roman...* (2023): 90 pistas, 88 con letra (transcripciones de LRCLIB; las alternativas de Genius se guardaron para comprobar la sensibilidad). Cortadas cada seis líneas dan 513 bloques, de 2 a 12 por canción, y 87 canciones tienen al menos tres. Las letras, los vectores y las respuestas de los proveedores quedan en una caché privada; los JSON públicos guardan solo identificadores, métricas derivadas, etiquetas y coordenadas de baja dimensión.

### El corte

Hasta el 29 de diciembre de 2026, el ensayo decía que las letras se habían partido en sus líneas en blanco. No fue así: el código corta cada seis líneas y se salta las que están vacías. Solo 22 de los 513 bloques coinciden con una estrofa de la transcripción, y de los 341 cortes que se pueden comprobar, 251 caen dentro de una. Hay 15 letras (4 tempranas y 11 tardías) sin ninguna línea en blanco, y en el corte por estrofas cada una cuenta como un solo bloque y queda fuera de la comparación. La comparación entre discos tempranos y tardíos se repitió con otros trece cortes en E5 large, E5 small, MiniLM y TF–IDF, pero no en los modelos de OpenAI. La tabla da la p unilateral más baja y la más alta de esas cuatro representaciones, cuántas de las ocho pruebas de novedad y recurrencia resisten la corrección (que en cada corte incluye también las cuatro de deriva) y, para todo el catálogo, la mediana de deriva de cada representación. Las permutaciones se sortearon de nuevo, y por eso la fila publicada puede variar en la tercera cifra decimal. Los resultados completos están en [este JSON](cut-sensitivity.json).

| Corte | Bloques | Novedad (p) | Recurrencia (p) | Resisten la corrección | Percentil de deriva |
| --- | :---: | :---: | :---: | :---: | :---: |
| Cada 3 líneas | 985 | < 0,001 a 0,006 | < 0,001 a 0,001 | 8 de 8 | 71–80 |
| Cada 4 líneas | 748 | 0,005 a 0,015 | < 0,001 a 0,011 | 8 de 8 | 70–79 |
| Cada 5 líneas | 609 | 0,013 a 0,142 | 0,002 a 0,460 | 2 de 8 | 73–81 |
| **Cada 6 líneas (el publicado)** | 513 | < 0,001 a 0,015 | < 0,001 a 0,094 | 7 de 8 | 69–81 |
| Cada 6, empezando de 1 a 5 líneas después | 528–591 | 0,002 a 0,550 | < 0,001 a 0,336 | 1 a 4 de 8 | 73–90 |
| Cada 7 líneas | 446 | 0,033 a 0,175 | 0,001 a 0,930 | 2 de 8 | 70–79 |
| Cada 8 líneas | 391 | 0,031 a 0,394 | 0,769 a 0,977 | 0 de 8 | 62–79 |
| Cada 10 líneas | 328 | 0,017 a 0,502 | 0,997 a 1,000 | 0 de 8 | 62–83 |
| Estrofas de la transcripción (73 letras; 71 en la deriva) | 563 | 0,006 a 0,099 | 0,015 a 0,021 | 0 de 8 | 35–52 |
| Esas estrofas, o 6 líneas donde no las hay | 647 | 0,002 a 0,013 | < 0,001 a 0,003 | 8 de 8 | 40–54 |

Las líneas repetidas no dependen del corte: su mediana baja del 35 % en los tres primeros discos al 24 % en 2005–2007 y al 21 % en los tres últimos (p = 0,0002). Del primer disco al último baja del 35 % al 17 %. La letra de «Fortress» no tiene líneas en blanco, y otros once cortes la cambian. Con todos mantiene el signo en los cuatro modelos, aunque en E5 small la ρ llega a bajar a 0,07. En BGE-M3 la p más alta es 0,0302, y la canción resiste la corrección con tres de los doce: el publicado (q = 0,0496), el de tres líneas (0,020) y el de seis que empieza una línea después (0,043).

De la deriva había salido también la afirmación de que en todas las épocas las estrofas vecinas se parecen más que las lejanas. Con los bloques de seis líneas es así: en esas cuatro representaciones, una letra típica queda entre el percentil 69 y el 81 de sus propias versiones barajadas, y el azar la dejaría en el 50. Con las estrofas de la transcripción baja a entre el 35 y el 52. Lo más probable es que el parecido lo pusiera el corte, que parte una estrofa en dos y deja las mitades en bloques vecinos, y la afirmación se retiró. Con ocho líneas se pierden también la novedad y la recurrencia, probablemente porque en un bloque tan largo el estribillo queda mezclado con lo que lo rodea.

### Representaciones

OpenAI `text-embedding-3-small` y `-large` a 1.024 dimensiones (octubre de 2026) y en su dimensión nativa (3 de noviembre de 2026; 21.822 tokens por modelo, USD 0,0033 en total), con prefijos Matryoshka de 512 y 256. En la misma máquina, `multilingual-e5-large-instruct`, `multilingual-e5-small` y `paraphrase-multilingual-MiniLM-L12-v2` (ventana de 256 tokens), más `BAAI/bge-m3`, que se añadió para los ejes y la prueba de frases. TF–IDF usa unigramas y bigramas. Las seis representaciones principales ordenan las canciones casi igual por novedad (ρ de 0,77 a 0,97).

### Trayectorias

La **novedad** de una estrofa es su distancia a la anterior que más se le parece, en proporción a la distancia media entre las estrofas de esa canción. Si queda por debajo de 0,5, la estrofa cuenta como un regreso, y la proporción de regresos es la **recurrencia**. La **deriva** mira si las estrofas más separadas en la letra quedan también más separadas en el espacio de los vectores, y compara el resultado con el de las mismas estrofas barajadas.

| Medida | Qué pregunta | De 1998–2002 a 2013–2023 | Resisten entre 18 pruebas | Resisten entre 116 |
| --- | --- | --- | :---: | :---: |
| Novedad | ¿Cada estrofa trae material nuevo? | Sube en las 6 representaciones (p de < 0,001 a 0,014) | 6 de 6 | 4 de 6 |
| Recurrencia | ¿Una estrofa vuelve a otra anterior? | Baja en las 6 y se distingue del azar en 5 (E5 small: p = 0,094) | 5 de 6 | 4 de 6 |
| Deriva | ¿Las estrofas lejanas se distancian más que las vecinas? | Sin cambio detectable (p de 0,068 a 0,78) | 0 de 6 | 0 de 6 |

Las dos últimas columnas corrigen por haber hecho muchas pruebas a la vez, porque entre tantas alguna puede salir bien por suerte. Una cuenta solo las 18 de esta tabla; la otra, las 116 principales del estudio. Cuantas más líneas repite una letra, menor suele ser su novedad (ρ de −0,59 a −0,75). No se ve que la deriva cambie con los años, ni que sea distinta en las 14 letras en que los dos lectores ven un arco.

Tampoco basta con mirar qué tan lejos acaba una canción. «Feel Good Hit of the Summer» termina casi donde empezó, como uno esperaría, pero «Regular John», la que abre el primer disco, termina más lejos de su comienzo que «Fortress». El plano de abajo hace creer lo contrario porque aplasta más de mil dimensiones en dos y retiene solo el 8 % de la variación.

![Recorridos de estrofas en un plano PCA para tres periodos, todos desde el origen, con seis canciones destacadas](../../static/img/qotsa-evolution/es/trajectory-pca.svg)

*E5 large. Todas las trayectorias parten del origen (punto vacío) y terminan en el punto lleno. El plano retiene solo el 8 % de la variación: es una vista, no la medida.*

La deriva es la correlación de Spearman entre $|i - j|$ y $1 - \cos(v_i, v_j)$, convertida en percentil frente a las reordenaciones de las mismas estrofas (todas, hasta seis estrofas; 2.000 al azar por encima): entre el 74 % y el 82 % de las letras supera el 0,50, entre el 8 % y el 20 % llega a 0,95, y las medianas por periodo van de 0,67 a 0,84. Los periodos se comparan con 20.000 permutaciones dentro de tercios de número de estrofas, y las 18 pruebas de esta familia se corrigen juntas (BH-FDR). La novedad sube en las seis representaciones (p unilateral de < 0,001 a 0,014, q ≤ 0,025; con solo los dos extremos, p de 0,0002 a 0,020). La caída de la recurrencia es significativa en cinco (q ≤ 0,025) y, con solo los dos extremos, en cuatro (E5 large queda en p = 0,051 y E5 small en 0,070). En E5 small su mediana cae a 0 en el periodo medio y luego vuelve a subir. Las 14 letras con arco se comparan con las otras 73 con una prueba bilateral de Mann–Whitney, y su deriva no se distingue de la del resto (p de 0,43 a 0,94). La novedad del final menos la del comienzo sí sube de los discos tempranos a los tardíos en cinco de seis representaciones tras la corrección (en E5 small, q = 0,051), porque los estribillos finales de los primeros hunden la novedad de cierre. Pero en un recorrido limpio de polo a polo vale 0,000 en los dos sentidos, y no distingue las letras con arco (p de 0,57 a 0,98).

### Dimensiones y discos

En los modelos de OpenAI cada estrofa tenía que caber en 1.024 números, y quizá no alcanzan para guardar la relación entre dos pasajes. Los mismos bloques se pidieron entonces en la dimensión completa, 1.536 y 3.072, y se recortaron después hasta 256, algo que esos vectores admiten porque los primeros números de la lista cargan con lo principal.

![Diagrama de puntos con las diferencias de novedad, recurrencia y deriva para text-embedding-3-small y -large a 256, 512, 1024 y la dimensión nativa](../../static/img/qotsa-evolution/es/openai-dimensions.svg)

*Cada fila es un modelo de OpenAI en una dimensión. Punto lleno: p < 0,05. Las 16 diferencias de novedad y recurrencia resisten también la corrección entre las 24 comparaciones de época, que son las de las tres primeras columnas. Punto vacío: sin diferencia detectable.*

Con estas medidas, 256 dimensiones llevan a la misma conclusión que 3.072. Pero ninguna pregunta quién le hace qué a quién. Lo más parecido eran doce tríos de frases (una de partida, otra que dice lo mismo y otra que dice algo distinto). Solo se corrieron a 1.024 dimensiones, y los dos modelos fallaron los dos tríos en que los participantes intercambian papeles. Falta saber si ahí ayudaría un vector más largo, o si el problema viene del entrenamiento, que suele acercar los textos que tratan de lo mismo aunque la relación entre sus actores se invierta.

En las ocho variantes de OpenAI, las 16 diferencias entre épocas en novedad y recurrencia resisten la corrección entre sus 24 pruebas, y la deriva no cambia (p de 0,24 a 0,73). Ninguna de otras 24 pruebas distingue las letras con arco (p de 0,38 a 1,00). Canción por canción, la novedad a 256 dimensiones y en la dimensión nativa correlaciona 0,95 en `large` y 0,97 en `small`. En los modelos neuronales, el centro de un disco queda algo más lejos del de otro cuantos más años los separan (ρ de 0,26 a 0,34; en TF–IDF, −0,02), pero con ocho discos ninguna de esas correlaciones se distingue del azar (permutación exhaustiva, p de 0,07 a 0,12 en los neuronales).

![Seis paneles sitúan el centro de las estrofas de cada disco en las dos primeras componentes principales del catálogo, unidos en orden de publicación](../../static/img/qotsa-evolution/es/catalogue-pca-centroids.svg)

*Cada punto es el centro de las estrofas de un disco. Óxido, violeta y verde: periodos temprano, medio y tardío.*

### Todas las pruebas juntas

Las 116 principales son 18 de trayectorias, 48 de las dimensiones de OpenAI, 14 de los lectores, 12 de los ejes de las canciones y 24 de los del catálogo; seis se repiten, y sin ellas los recuentos de novedad, recurrencia y deriva no cambian. Con todas corregidas a la vez, la novedad queda justo fuera en `large` y TF–IDF (q = 0,052), igual que la recurrencia en E5 large (0,053); en E5 small, la recurrencia da 0,23. De las 16 diferencias entre épocas en las dimensiones de OpenAI quedan 10. Las comprobaciones de este apartado y de los dos que siguen están en [este JSON](robustness-checks.json).

### El disco como unidad

Las pruebas tratan cada canción como independiente, y las canciones vienen en discos. Al comparar los tres primeros con los tres últimos hay solo 20 repartos posibles, p no puede bajar de 0,05 y ninguna medida baja de 0,10, tampoco la de las líneas repetidas. Si se reparten los tres periodos entre los ocho discos hay 560: la caída de las líneas repetidas da p = 0,005; la novedad baja de 0,05 en E5 large (0,046) y E5 small (0,039), y la recurrencia, en `small` (0,018), `large` (0,016) y TF–IDF (0,004). Son p sin corregir. Las canciones de un mismo disco apenas se parecen más entre sí que las de otros discos de su periodo (correlación intraclase de −0,06 a 0,10).

### La novedad sin las líneas repetidas

Con la proporción de líneas repetidas dentro de la regresión, queda entre el 32 % y el 60 % de la subida si se controla el logaritmo del número de estrofas, y entre el 24 % y el 53 % con los tercios que usa el ensayo. La otra prueba borra cada línea que ya salió, corta la letra otra vez y recalcula los vectores: queda el 30 % en E5 large, el 28 % en E5 small, el 4 % en TF–IDF y el 1 % en MiniLM, y en ninguno se distingue del azar (p de 0,078 a 0,94). Los modelos de OpenAI no se volvieron a correr.

### Inversión y ejes

Invertir las 87 letras con al menos tres estrofas cambia en 0,000 la deriva y la distancia relativa entre la primera y la última estrofa, en los cuatro modelos locales. En el recorrido sintético limpio, con seis estrofas entre dos polos a 60°, la deriva es 0,973 en los dos sentidos y la ρ sobre el eje, +1,000 y −1,000 (percentiles 0,999 y 0,001). En 100 recorridos con ruido, de ocho estrofas en 384 dimensiones (σ = 0,04), la deriva media es 0,8985 en los dos sentidos y la ρ media, +0,9998 y −0,9998. Cada polo se define con cuatro frases ancla en inglés, escritas después de leer la canción. La tabla da ρ y, entre paréntesis, p: unilateral en los tres giros esperados y bilateral en los controles, sobre todas las ordenaciones posibles de las estrofas (en «Un-Reborn Again», que tiene doce, sobre dos millones al azar).

| Canción | E5 large | E5 small | MiniLM | BGE-M3 |
| --- | :---: | :---: | :---: | :---: |
| «Fortress» (giro) | 0,617 (0,043) | 0,667 (0,029) | 0,467 (0,106) | 0,833 (0,0041) |
| «Un-Reborn Again» (giro) | 0,315 (0,160) | 0,545 (0,036) | 0,559 (0,032) | 0,280 (0,190) |
| «I Sat by the Ocean» (giro) | 0,300 (0,342) | −0,400 (0,775) | −0,100 (0,608) | 0,100 (0,475) |
| «Feel Good Hit of the Summer» (control) | 0,400 (0,750) | −0,400 (0,750) | 0,400 (0,750) | −0,400 (0,750) |
| «Sick, Sick, Sick» (control) | −0,600 (0,097) | −0,250 (0,521) | −0,100 (0,810) | −0,017 (0,982) |
| «Villains of Circumstance» (control) | 0,257 (0,658) | 0,314 (0,564) | −0,029 (1,000) | 0,371 (0,497) |

De las doce pruebas de giro, solo «Fortress» con BGE-M3 resiste la corrección (q = 0,0496; con 2.000 ordenaciones al azar se había publicado 0,042). Si se le quita la misma estrofa en los cuatro modelos, q va de 0,064 a 0,143 en ocho de los nueve casos y baja a 0,032 cuando falta la cuarta. De las doce de control, cuatro no podían fallar: con las cuatro estrofas de «Feel Good Hit of the Summer», la p bilateral más baja posible es 0,083. Los tres ejes del catálogo no separan épocas con ningún modelo (p bilateral de 0,12 a 0,90). En dos de ellos, de quedarse quieto a ofrecer un trato y de guardar a soltar, las 14 letras con arco avanzan menos que las otras 73 en los cuatro modelos. Esa diferencia resiste la corrección una sola vez, en el eje de guardar a soltar con MiniLM (p = 0,0015, q = 0,036).

Los tres ejes del catálogo van de quedarse quieto a ofrecer un trato con condiciones, de dudar de las apariencias a poner a prueba la confianza y de guardar un rastro a soltarlo. El primero es el que más se parece a la definición de arco. De las ocho diferencias entre las letras con arco y las demás en esos dos ejes, solo una resiste la corrección, así que las otras pueden ser azar. Si no lo son, los ejes y los lectores no están midiendo lo mismo, y estos datos no dicen cuál de los dos se acerca más a un arco.

### Prueba de frases

Los resultados se cuentan en su propio ensayo, [Dos consultas opuestas, la misma respuesta](https://carlosdanieljimenez.com/es/post/2026-12-29-two-opposite-queries-one-answer/), y el código y los datos están en [synthetic-relational-benchmark](synthetic-relational-benchmark/README.md). Son 210 pares de frases con las mismas palabras y la relación invertida. Cada frase se busca con dos consultas: si la llave pasó de Nadia a Omar, una sigue el orden de la frase correcta, *Nadia gave Omar the spare key* (congruente), y la otra dice lo mismo en el orden de la falsa, *Omar received the spare key from Nadia* (incongruente). Uno de los pares es «Fortress» en miniatura: Tessa le ofrece refugio a Devon, o Devon se lo ofrece a Tessa. Quedó fuera de los 70 confirmados porque, con la consulta en pasiva, al auditor le dio lo mismo quién amparaba a quién.

Los papeles incluyen agente y paciente, transferencias y verbos sociales asimétricos; el orden, `before`/`after` y cadenas causales; la condición, `if`/`then` y `only if` (*The vault opens only if two officers enter their keys* y su recíproca). Las dos frases de cada par tienen las mismas palabras, comprobado por código, y la mitad de las 840 comparaciones son congruentes. El auditor fue un modelo de inferencia, `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`. En los 65 pares de condición que no confirmó, lo que más hace es tomar por equivalente la recíproca (129 de las 197 comparaciones rechazadas). En los 56 de orden, no acepta la paráfrasis correcta (107 de 142), y en los 19 de papeles tampoco (39 de 48).

Los 70 pares que confirmó el auditor, que el protocolo pone como conjunto principal:

| Modelo (todos locales) | Tipo | Total, 70 pares [IC 95 %] | Papeles (51) | Orden (14) | Congruente / incongruente (brecha) | Las 4 de un par | Total, los 210 |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Coincidencia de palabras | Referencia | 0,500 [0,500, 0,500] | 0,500 | 0,500 | 0,500 / 0,500 (0,000) | 0,0 % | 0,500 |
| Posición en la frase | Referencia | 0,500 [0,500, 0,500] | 0,500 | 0,500 | 1,000 / 0,000 (+1,000) | 0,0 % | 0,500 |
| TF–IDF (1–2 gramas) | Referencia | 0,514 [0,493, 0,536] | 0,520 | 0,500 | 0,579 / 0,450 (+0,129) | 0,0 % | 0,506 |
| `multilingual-e5-small` | Bi-encoder | 0,582 [0,543, 0,625] | 0,598 | 0,482 | 0,571 / 0,593 (−0,021) | 10,0 % | 0,538 |
| `paraphrase-multilingual-MiniLM-L12-v2` | Bi-encoder | 0,571 [0,529, 0,614] | 0,613 | 0,411 | 0,700 / 0,443 (+0,257) | 4,3 % | 0,550 |
| `BAAI/bge-m3` | Bi-encoder | 0,611 [0,564, 0,657] | 0,642 | 0,429 | 0,857 / 0,364 (+0,493) | 14,3 % | 0,610 |
| `multilingual-e5-large-instruct` | Bi-encoder | 0,732 [0,679, 0,786] | 0,804 | 0,411 | 0,857 / 0,607 (+0,250) | 30,0 % | 0,671 |
| `cross-encoder/ms-marco-MiniLM-L-6-v2` | Reranker | 0,561 [0,507, 0,611] | 0,627 | 0,286 | 0,836 / 0,286 (+0,550) | 5,7 % | 0,556 |
| `BAAI/bge-reranker-v2-m3` | Reranker | **0,932** [0,900, 0,961] | 0,926 | 0,929 | 0,971 / 0,893 (+0,079) | 77,1 % | 0,826 |

En los 14 pares confirmados sobre qué pasó primero, los cuatro modelos de embeddings quedan por debajo del azar, de 0,411 a 0,482. Con los 70 pares de orden, la mitad sobre causas y efectos, van de 0,450 a 0,525. Cuando la consulta cuenta las cosas en el orden de la frase falsa, tres de los cuatro pierden entre 25 y 49 puntos en los 70 pares confirmados, de todas las clases (en los 210, entre 16 y 29). El cuarto, E5 small, no pierde, pero se queda en 0,582. El reranker de BGE acierta las cuatro comparaciones en 54 de los 70 pares.

En los 70 confirmados, el reranker de BGE le saca 0,321 a BGE-M3 (IC 95 % por par, con 10.000 remuestreos, [0,271, 0,371]), y en los otros 140, 0,164 ([0,125, 0,204]). Si se promedian los dos órdenes de entrada llega a 0,961, con 62 de los 70 pares completos. En los cinco pares de condición los modelos de embeddings sacan de 0,600 a 0,900, y con cinco no se puede concluir nada. La otra tabla que pide el protocolo, como comprobación de sensibilidad, usa los 210:

| Los 210 pares | Total [IC 95 %] | Papeles | Orden | Condición | `if` / `only if` | Congruente / incongruente (brecha) | Las 4 de un par |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Coincidencia de palabras | 0,500 [0,500, 0,500] | 0,500 | 0,500 | 0,500 | 0,500 / 0,500 | 0,500 / 0,500 (0,000) | 0,0 % |
| Posición en la frase | 0,500 [0,500, 0,500] | 0,500 | 0,500 | 0,500 | 0,500 / 0,500 | 1,000 / 0,000 (+1,000) | 0,0 % |
| TF–IDF (1–2 gramas) | 0,506 [0,496, 0,515] | 0,518 | 0,500 | 0,500 | 0,500 / 0,500 | 0,533 / 0,479 (+0,055) | 0,0 % |
| `multilingual-e5-small` | 0,538 [0,519, 0,558] | 0,582 | 0,482 | 0,550 | 0,607 / 0,493 | 0,543 / 0,533 (+0,010) | 5,7 % |
| `paraphrase-multilingual-MiniLM-L12-v2` | 0,550 [0,520, 0,580] | 0,604 | 0,450 | 0,596 | 0,800 / 0,393 | 0,631 / 0,469 (+0,162) | 10,5 % |
| `BAAI/bge-m3` | 0,610 [0,582, 0,639] | 0,618 | 0,514 | 0,696 | 0,900 / 0,493 | 0,752 / 0,467 (+0,286) | 15,7 % |
| `multilingual-e5-large-instruct` | 0,671 [0,642, 0,701] | 0,768 | 0,525 | 0,721 | 0,864 / 0,579 | 0,755 / 0,588 (+0,167) | 22,9 % |
| `cross-encoder/ms-marco-MiniLM-L-6-v2` | 0,556 [0,527, 0,586] | 0,618 | 0,468 | 0,582 | 0,771 / 0,393 | 0,769 / 0,343 (+0,426) | 8,1 % |
| `BAAI/bge-reranker-v2-m3` | **0,826** [0,799, 0,852] | 0,907 | 0,761 | 0,811 | 0,921 / 0,700 | 0,900 / 0,752 (+0,148) | 50,0 % |

En los 210, los cuatro modelos de embeddings quedan por debajo de 0,48 en `before`/`after`. Con la condición parece importar la forma de decirla. Si la frase dice *if the server overheats* y la consulta *whenever the server gets too hot*, la marca va en las dos justo antes de la condición; con *only if* la consulta tiene que decirlo de otra manera, y todos los modelos bajan. El reranker de BGE le saca 0,217 a BGE-M3 ([0,183, 0,250]; p = 0,0001, q = 0,00016), y con los dos órdenes promediados llega a 0,850, con el 55,7 % de los pares completos. MS MARCO MiniLM queda a 0,006 de MiniLM ([−0,026, 0,037], p = 0,77).

La instrucción de E5 large era *Given a query, retrieve the passage that expresses the exact same relation*. Con ella saca 0,732 en los 70 pares y 0,671 en los 210. Con la de búsqueda web de sus autores, 0,704 y 0,661; con la de texto parecido, 0,732 y 0,670; sin ninguna, 0,736 y 0,688. Ninguna de esas diferencias se distingue del azar (p de 0,19 a 1). Todo corrió localmente, sin llamadas pagadas y con productos punto de 64 bits; una primera corrida en float16 daba en E5 large 37 empates por redondeo, que movían su puntaje en 0,002.

#### La respuesta repetida y el orden de las palabras

Estos recuentos no estaban en el protocolo. Se hicieron el 29 de diciembre de 2026 sobre los puntajes ya publicados, después de ver los resultados. Un par cuenta como respuesta repetida cuando las cuatro consultas eligen la misma frase (un empate no cuenta), y como guiado por el orden de las palabras cuando las cuatro eligen la frase que nombra las cosas en el orden de la consulta. Los dos dan exactamente dos aciertos de cuatro, así que la exactitud no los distingue. Una moneda repetiría la respuesta en uno de cada ocho pares (1,75 de 14, 8,75 de 70 y 26 de 210) y seguiría el orden de las palabras en uno de cada dieciséis (0,9, 4,4 y 13). Entre paréntesis va el intervalo de Wilson al 95 %, que supone pares independientes y no cuenta que ninguna persona los haya revisado.

La misma respuesta a las cuatro consultas:

| Modelo | 14 de orden, confirmados | Los otros 56 de orden | Los 70 de orden | 70 de papeles | 70 de condición | 70 confirmados | Los 210 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| E5 small | 11 (52–92 %) | 48 | 59 (74–91 %) | 48 (57–78 %) | 59 (74–91 %) | 49 (58–79 %) | 166 (73–84 %) |
| MiniLM | 9 (39–84 %) | 42 | 51 (61–82 %) | 27 (28–50 %) | 35 (39–61 %) | 31 (33–56 %) | 113 (47–60 %) |
| BGE-M3 | 6 (21–67 %) | 30 | 36 (40–63 %) | 5 (3–16 %) | 30 (32–55 %) | 11 (9–26 %) | 71 (28–40 %) |
| E5 large | 9 (39–84 %) | 39 | 48 (57–78 %) | 10 (8–24 %) | 31 (33–56 %) | 13 (11–29 %) | 89 (36–49 %) |
| MS MARCO MiniLM | 1 (1–31 %) | 13 | 14 (12–31 %) | 6 (4–17 %) | 34 (37–60 %) | 8 (6–21 %) | 54 (20–32 %) |
| Reranker de BGE | 0 (0–22 %) | 11 | 11 (9–26 %) | 0 (0–5 %) | 19 (18–39 %) | 0 (0–5 %) | 30 (10–20 %) |

El orden de las palabras en las cuatro:

| Modelo | 14 de orden, confirmados | Los otros 56 de orden | Los 70 de orden | 70 de papeles | 70 de condición | 70 confirmados | Los 210 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| E5 small | 0 (0–22 %) | 2 | 2 (1–10 %) | 1 (0–8 %) | 0 (0–5 %) | 0 (0–5 %) | 3 (0–4 %) |
| MiniLM | 0 (0–22 %) | 5 | 5 (3–16 %) | 10 (8–24 %) | 0 (0–5 %) | 5 (3–16 %) | 15 (4–11 %) |
| BGE-M3 | 0 (0–22 %) | 1 | 1 (0–8 %) | 37 (41–64 %) | 0 (0–5 %) | 26 (27–49 %) | 38 (13–24 %) |
| E5 large | 0 (0–22 %) | 3 | 3 (1–12 %) | 6 (4–17 %) | 0 (0–5 %) | 3 (1–12 %) | 9 (2–8 %) |
| MS MARCO MiniLM | 2 (4–40 %) | 16 | 18 (17–37 %) | 31 (33–56 %) | 0 (0–5 %) | 21 (21–42 %) | 49 (18–30 %) |
| Reranker de BGE | 0 (0–22 %) | 4 | 4 (2–14 %) | 6 (4–17 %) | 0 (0–5 %) | 3 (1–12 %) | 10 (3–9 %) |

Las cuatro bien:

| Modelo | 14 de orden, confirmados | Los otros 56 de orden | Los 70 de orden | 70 de papeles | 70 de condición | 70 confirmados | Los 210 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| E5 small | 0 (0–22 %) | 0 | 0 (0–5 %) | 5 (3–16 %) | 7 (5–19 %) | 7 (5–19 %) | 12 (3–10 %) |
| MiniLM | 0 (0–22 %) | 0 | 0 (0–5 %) | 1 (0–8 %) | 21 (21–42 %) | 3 (1–12 %) | 22 (7–15 %) |
| BGE-M3 | 0 (0–22 %) | 1 | 1 (0–8 %) | 7 (5–19 %) | 25 (26–47 %) | 10 (8–24 %) | 33 (11–21 %) |
| E5 large | 0 (0–22 %) | 2 | 2 (1–10 %) | 21 (21–42 %) | 25 (26–47 %) | 21 (21–42 %) | 48 (18–29 %) |
| MS MARCO MiniLM | 0 (0–22 %) | 0 | 0 (0–5 %) | 2 (1–10 %) | 15 (13–32 %) | 4 (2–14 %) | 17 (5–13 %) |
| Reranker de BGE | 10 (45–88 %) | 9 | 19 (18–39 %) | 50 (60–81 %) | 36 (40–63 %) | 54 (66–85 %) | 105 (43–57 %) |

Los puntos de exactitud que pierde cada modelo cuando la consulta cuenta las cosas en el orden de la frase falsa:

| Modelo | 70 confirmados | Papeles (51) | Orden (14) | Condición (5) | Los 210 | Papeles (70) | Orden (70) | Condición (70) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| E5 small | −2 | −6 | 11 | 0 | 1 | −4 | 6 | 0 |
| MiniLM | 26 | 30 | 18 | 0 | 16 | 34 | 17 | −2 |
| BGE-M3 | 49 | 66 | 7 | 0 | 29 | 68 | 7 | 11 |
| E5 large | 25 | 31 | 11 | 0 | 17 | 32 | 12 | 6 |
| MS MARCO MiniLM | 55 | 61 | 50 | 10 | 43 | 66 | 52 | 9 |
| Reranker de BGE | 8 | 15 | −14 | 0 | 15 | 19 | 15 | 11 |

En los 70 confirmados, MiniLM, BGE-M3 y E5 large pierden entre 25 y 49 puntos; en los 210, entre 16 y 29. En los papeles y en el orden la caída es parecida en los dos conjuntos. Lo que cambia es la mezcla: donde más engaña el orden de las palabras es en los papeles, que son 51 de los 70 y solo un tercio de los 210.

Los 140 pares de orden y de condición se preguntan siempre con las mismas fórmulas, dos por subtipo, y solo los 70 de papeles tienen paráfrasis propias:

| Subtipo | Consulta congruente | Consulta incongruente |
| --- | --- | --- |
| `before` | *First …, and afterward …* | *… only after …* |
| Causa y efecto | *… brought about …* | *… resulted from …* |
| `if` / `then` | *Whenever …, …* | *… whenever …* |
| `only if` | *For … to …, … must …* | *… must … for … to …* |

Con otras fórmulas los recuentos podrían cambiar. Además, en esos pares la consulta congruente usa siempre la primera y la incongruente la segunda, así que la brecha entre las dos mezcla el orden de las palabras con la manera de preguntar.

#### Revisión a ciegas por cuatro modelos

Esto no es validación humana: ninguna persona ha validado ningún par. El 29 de diciembre de 2026, con los resultados ya publicados, cuatro modelos de lenguaje de familias distintas (`gemini-4-neon`, `grok-4.7`, `muse-wonder-1.0` y Claude Opus) juzgaron las 840 comparaciones. Recibían la consulta y las dos frases, en un orden sorteado. No se les mostró el tipo de par, la respuesta esperada, los puntajes ni el veredicto del auditor. Podían elegir una frase, las dos o ninguna. Los criterios, las hojas, las respuestas y el recuento están en [blind-review](synthetic-relational-benchmark/blind-review/README.md).

De los 3.360 juicios, 2.736 eligieron una frase, y 2.734 veces fue la esperada. En los otros 624 respondieron que no servía ninguna (621) o que servían las dos (3), y en 617 el motivo fue que la consulta añadía, omitía o cambiaba algo. Un par pasa por unanimidad si los cuatro modelos eligen la frase esperada en sus cuatro consultas, y por mayoría si en cada consulta la eligen al menos tres:

| Pares | Por unanimidad | Por mayoría | No pasan |
| --- | :---: | :---: | :---: |
| Los 210 | 64 | 112 | 34 |
| Los 70 que confirmó el auditor | 30 | 36 | 4 |
| Los 140 que no confirmó | 34 | 76 | 30 |

La regla escrita antes de empezar usaba solo tres familias, sin Claude, por precaución: un commit del día en que se escribieron los pares lo lleva como coautor, aunque no los toca. Con tres o con cuatro pasan los mismos pares. No consta qué modelo los escribió, así que las otras familias tampoco se pueden descartar.

El acuerdo sobre qué paráfrasis fallan es casi el del azar. Por consulta, el alfa de Krippendorff es de 0,04 con las cuatro familias y de −0,04 sin Claude; por par, de 0,04 y −0,10. El AC1 de Gwet sale más alto (0,68 por consulta), porque casi todas las respuestas son la esperada, y no dice que coincidan en cuáles no lo son. Gemini y Claude son los únicos que coinciden bastante (κ de 0,67 por par). Las demás parejas van de 0,00 a 0,16, y cada modelo con el auditor, de 0,02 a 0,20.

Casi todas las disputas vienen de Grok. Aprobó 66 pares, frente a 174 de Gemini, 190 de Claude y 206 de Muse, y en 109 de los 112 que pasan por mayoría es el único que objeta. Sin él, el alfa sube a 0,25 por consulta y a 0,36 por par. Además cambió de exigencia entre sesiones: no aceptó el 74 % de las consultas en las hojas 1 a 4, el 46 % en las 5 a 8 y el 44 % en las 9 a 12, aunque el orden era aleatorio. Los 64 son, en la práctica, casi todos los que aprobó Grok. El par de la escotilla, con el que abre el ensayo, pasa por mayoría: Grok objeta que cerrarla (*shut*) no es sellarla (*sealed*). Los otros tres que cita el ensayo pasan por unanimidad, también el de Tessa y Devon, que el auditor había dejado fuera.

La exactitud en los 64, y en los 176 que resultan de sumarles los 112, con los puntos que se pierden cuando la consulta cuenta las cosas en el orden de la frase falsa:

| Modelo | 64 por unanimidad [IC 95 %] | 176 con mayoría [IC 95 %] | 70 del auditor | Los 210 | Caída en los 64 | Caída en los 176 | Caída en los 70 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| E5 small | 0,543 [0,500, 0,586] | 0,544 [0,523, 0,567] | 0,582 | 0,538 | −1 | 1 | −2 |
| MiniLM | 0,570 [0,512, 0,629] | 0,551 [0,518, 0,584] | 0,571 | 0,550 | 17 | 18 | 26 |
| BGE-M3 | 0,621 [0,570, 0,672] | 0,611 [0,580, 0,642] | 0,611 | 0,610 | 34 | 30 | 49 |
| E5 large | 0,707 [0,648, 0,762] | 0,675 [0,642, 0,707] | 0,732 | 0,671 | 18 | 17 | 25 |
| MS MARCO MiniLM | 0,578 [0,527, 0,633] | 0,547 [0,516, 0,580] | 0,561 | 0,556 | 44 | 43 | 55 |
| Reranker de BGE | 0,852 [0,805, 0,898] | 0,849 [0,821, 0,876] | 0,932 | 0,826 | 13 | 13 | 8 |

El reranker de BGE le saca 0,230 a BGE-M3 en los 64 ([0,176, 0,285]) y 0,239 en los 176 ([0,205, 0,273]), frente a 0,321 en los 70 del auditor. En los 64, el intervalo de E5 small empieza en 0,500, así que no se distingue con claridad de una moneda.

Los pares en que cada modelo da la misma respuesta a las cuatro consultas:

| Modelo | 64, orden (12) | 64, condición (24) | 64, papeles (28) | 176, orden (48) | 176, condición (62) | 176, papeles (66) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| E5 small | 9 | 22 | 17 | 40 | 52 | 46 |
| MiniLM | 6 | 10 | 13 | 32 | 32 | 25 |
| BGE-M3 | 6 | 14 | 1 | 23 | 29 | 5 |
| E5 large | 10 | 9 | 2 | 35 | 28 | 9 |
| MS MARCO MiniLM | 2 | 13 | 2 | 8 | 31 | 6 |
| Reranker de BGE | 2 | 5 | 0 | 5 | 15 | 0 |

En los 210, el orden es donde más se repite la respuesta, en E5 small a la par de la condición. En los 64 solo se ve con claridad en E5 large. BGE-M3 y E5 small repiten más con la condición, y MiniLM, casi igual en las dos. Con 12 pares de orden no se puede afirmar ni una cosa ni la otra. En los 176, el orden va por delante en MiniLM y E5 large, y las dos clases quedan a la par en BGE-M3 y E5 small.

Quien escribió los criterios ya conocía el ensayo y sus resultados. Gemini, Grok y Muse trabajaron en la misma máquina que el repositorio, con la instrucción de leer solo los criterios y las hojas y sin un bloqueo que lo impidiera; Claude corrió sin herramientas. Los intervalos no cuentan el desacuerdo sobre qué pares son válidos.

#### Errores conocidos en los pares

- **COND_028.** La frase dice que la acidez del suelo baja demasiado (*the soil acidity drops too low*), y las cuatro consultas, que la tierra se vuelve demasiado ácida (*earth becomes overly acidic*), que es lo contrario.
- **ORDER_057.** La frase habla de una sobrecarga del gateway (*the gateway overload*), y las cuatro consultas, de que se satura el servicio de facturación (*the billing service getting overwhelmed*), que es otro componente.

Ninguno está entre los 70 que confirmó el auditor, y ninguno pasó la revisión. Siguen en `items.json` sin corregir, para que las cifras publicadas se puedan reproducir. Sin ellos, la exactitud que más cambia en los 208 restantes es la del reranker de BGE, de 0,826 a 0,829.

### Sondas

Se diseñaron después de ver los resultados y usan los 210 pares. Se entrenan con cinco particiones agrupadas por par, con los escaladores y la regularización ajustados solo en entrenamiento, y un control que no recibe la consulta da 0,500 exacto en los cuatro modelos.

| Exactitud | E5 small | MiniLM | BGE-M3 | E5 large |
| --- | :---: | :---: | :---: | :---: |
| Coseno | 0,538 | 0,550 | 0,610 | 0,671 |
| Coseno ponderado | 0,524 | 0,520 | 0,602 | 0,646 |
| Bilineal, sobre 32 componentes | 0,515 | 0,518 | 0,531 | 0,548 |
| Red siamesa de 128 unidades | 0,523 | 0,540 | 0,633 | 0,693 |
| La misma red, en un subtipo no visto | 0,488 | 0,440 | 0,595 | 0,669 |
| La misma red, solo en el orden | 0,471 | 0,479 | 0,525 | 0,564 |

### Lectores

Mini es GPT-5.4 mini, y Haiku, Claude Haiku 4.5. Buscaron primero ocho temas y después seis subtemas, escritos tras explorar el corpus. Los arcos salen de lo que la letra hace con esos subtemas.

`gpt-5.4-mini` y `claude-haiku-4-5-20251001`, sin título, artista ni año. Los ocho temas y unas primeras etiquetas de arco vienen de la primera rúbrica; los seis subtemas se escribieron después de explorar el catálogo. Las permutaciones son 20.000, dentro de tercios de número de palabras. La regresión logística controla el logaritmo de las palabras y la fracción de líneas repetidas. Las q corrigen 14 pruebas.

| Letras con arco | Mini | Haiku | Los dos |
| --- | :---: | :---: | :---: |
| 1998–2002, 2005–2007, 2013–2023 | 2/34, 2/25, 12/29 | 10/34, 11/25, 18/29 | 2/34, 1/25, 11/29 |
| Barajando los tres periodos, p (q) | 0,002 (0,010) | 0,027 (0,048) | 0,003 (0,010) |
| Solo los dos extremos, p | 0,038 | 0,056 | 0,051 |
| *Odds ratio* por década, solo con el año | 3,68 | 1,79 | no se calculó |
| Controlando longitud y repetición [IC 95 %] | 2,35 [0,975, 5,663] | 1,13 [0,571, 2,240] | 2,20 [0,871, 5,541] |
| La misma, p (q) | 0,057 (0,089) | 0,725 (0,725) | 0,096 (0,122) |
| Primera rúbrica, de 1998–2002 a 2013–2023 | 22/34 a 27/29 (p = 0,013) | 9/34 a 7/29 (p = 0,629) | no se calculó |

De los 33 desacuerdos sobre qué hace la letra con un subtema, los 16 entre «se mantiene» y «se intenta» se reparten así: seis sobre retener a la otra persona, tres sobre el amparo ofrecido, dos sobre la credibilidad y la promesa, dos sobre el remedio, dos sobre los rastros y uno sobre el yo como precio. Mini dejó sin aclarar 10 de sus 153 desarrollos, y Haiku ninguno. Ninguno de los dos marcó el giro de «I Sat by the Ocean», aunque la rúbrica tenía una casilla para la imagen que vuelve con otro papel.

El desacuerdo tiene una forma. Mini ve arco en 16 canciones y Haiku en 39, y 14 de las de Mini están entre las de Haiku. Con totales tan distintos, κ no podía pasar de 0,44: aunque las 16 de Mini estuvieran todas en la lista de Haiku, a esta le sobrarían 23. De los 33 desacuerdos de arriba, 16 son la misma discusión: para uno el subtema se mantiene y para el otro se intenta. En las ocho letras de 2005–2007 que están entre las más largas del catálogo no coinciden en ningún arco; Haiku, por su cuenta, ve cuatro.

Por separado también se equivocan. En otra prueba, Mini recibió las líneas exactas de «Feel Good Hit of the Summer» y dio por respaldada una descripción en la que alguien cambia de conducta paso a paso. Las líneas que citó existen, y son una lista.

En doce de las catorce letras en que los dos ven un arco coinciden también en el subtema. Cuatro cuentan un cambio o le dan otro sentido a una imagen, y lo hacen a medias: en «Emotion Sickness» la fiebre cede, pero nada dice qué la hizo ceder. En otras dos, uno lee un intento donde el otro lee un hecho. Las seis que quedan son intentos sin desenlace: tres prueban un remedio y tres ofrecen amparo.

### Subtemas

![Ocho temas y seis subtemas, disco por disco, sobre un eje de años reales; las filas de los temas son casi planas mientras suben el amparo ofrecido, la credibilidad y los rastros](../../static/img/qotsa-evolution/es/topics-timeline.svg)

*Verde: temas de la primera rúbrica. Óxido: subtemas escritos después, cada uno bajo el tema que más sube, en proporción, cuando ese subtema aparece. Franja sombreada: desacuerdo entre lectores.*

En promedio entre los dos lectores, los rastros de un vínculo suben del 24 % al 43 % de las letras. Dentro de la credibilidad, la duda sobre las apariencias cae a cerca de la mitad en los dos, y crecen dos categorías: las promesas o garantías y las acusaciones o la confianza retirada. En Haiku, los rastros que se borran pasan de 3 a 11 letras y los que se guardan, de 8 a 7; Mini marca pocos. Los dos lectores marcan remedios rechazados, fallidos o costosos en las dos épocas, de «You Would Know» (1998) a «Sicily» (2023), aunque el conteo depende de casos dudosos.

![Diagrama de mancuernas por lector que muestra cómo cambia, entre los discos tempranos y los tardíos, la proporción de mecanismos concretos dentro de credibilidad, rastros y remedio](../../static/img/qotsa-evolution/es/mechanism-shift.svg)

*Contorno: 1998–2002. Relleno: 2013–2023.*

### Lectura cercana y recuperación

En cada una de las seis canciones leídas de cerca se comparó un pasaje temprano y otro tardío con dos descripciones escritas para esa canción: A, la posición inicial, y B, el giro.

![Seis paneles muestran los márgenes temprano y tardío entre dos descripciones de cada canción con ventanas de una, tres y seis líneas](../../static/img/qotsa-evolution/es/arc-endpoints.svg)

*OpenAI large. Círculo vacío: pasaje temprano. Punto lleno: pasaje tardío. A la derecha del cero: más cerca de la descripción B.*

En «Fortress» los dos pasajes caen a lados opuestos con los tres modelos neuronales que se probaron, midan una, tres o seis líneas, y con TF–IDF cuando miden tres o seis. La letra cambia de vocabulario al pasar de levantar muros a ofrecer amparo, y a TF–IDF le basta con eso. El vector nota que el pasaje tardío es distinto; nada indica que note quién protege a quién.

En «I Sat by the Ocean» dos barcos se cruzan en silencio. La línea vuelve dos veces cerca del final, y enseguida llega el choque. Si el pasaje es de una sola línea, los tres modelos separan la distancia del choque. Si es de seis no los separa ninguno, porque el choque queda mezclado con los regresos que lo rodean. En un buscador los pasajes repetidos pueden estorbar, porque le quitan el lugar a otros. Aquí la repetición es parte del sentido: el choque pesa porque sigue a la distancia, y un sistema que quitara los pasajes repetidos antes de indexar podría guardar el golpe sin lo que lo prepara.

Otra pista salió de poner en orden inverso las líneas de tres pasajes de seis. Sus vectores apenas se movieron: para los modelos de OpenAI y para E5 large, un pasaje con las líneas al revés sigue siendo casi el mismo pasaje. Es poco para probar que los embeddings pierden las relaciones: dos tríos de frases, tres pasajes al revés y una letra que se diluye en un bloque ancho. Además, en una canción cambian a la vez las palabras, el tamaño del pasaje y la etiqueta que le puso un lector. Por eso se hizo la prueba de frases.

Los doce tríos son frases originales en inglés. OpenAI `small` acierta 9, `large` 7 y TF–IDF 3, y los tres fallan los dos intercambios de participantes. En los dos que acierta `small` y falla `large`, `small` gana por 0,0007 y 0,0017, y ninguno es de papeles, así que esa diferencia no dice qué modelo es mejor. Los pasajes invertidos son de «Un-Reborn Again», «I Sat by the Ocean» y «Fortress»; el coseno con el original va de 0,958 a 0,966 en `small`, de 0,926 a 0,967 en `large` y de 0,996 a 0,997 en E5 large. La referencia es el coseno medio entre las estrofas distintas de cada canción, y su mediana en el catálogo es 0,504, 0,514 y 0,924. La búsqueda usó seis consultas y cuatro bloques por consulta, y mide si aparece la evidencia, no si una respuesta sería buena. Sobre el catálogo completo, los dos modelos de OpenAI completaron 0 de 6 tareas y encontraron 2 de las 18 líneas de evidencia. Dentro de las canciones correctas completaron 2 de 6, cuando el azar completaría 1,89 en promedio, y una de esas dos no podía fallar, porque solo había cuatro bloques entre los que elegir.

### Lo que el historial no puede probar

En git, ningún diseño aparece antes que sus resultados. Las rúbricas, los tríos y las descripciones A y B entraron el 29 de diciembre de 2026, casi dos meses después de publicado el ensayo; los ejes y la prueba de frases, ese mismo día y en el mismo *commit* que sus resultados. Los tríos y las descripciones llevan fechas de octubre y un *hash*, y la rúbrica de temas dice que se fijó antes de las lecturas, pero eso solo lo dicen los propios archivos.

### Límites

Cada fila es un motivo para no llevar estos resultados más lejos, y lo que haría falta para poder hacerlo.

| Límite | Por qué importa | Qué haría falta |
| --- | --- | --- |
| Catálogo pequeño: 8 discos, 88 letras, 513 bloques | Cada disco aporta entre 9 y 14 canciones, y cualquier tendencia entre discos tiene ocho puntos. Con el disco como unidad, la novedad se distingue del azar en 2 de 6 representaciones | Sumar otras discografías completas y dar la incertidumbre de cada disco |
| Comparaciones múltiples | Los valores p de las tablas originales no estaban corregidos entre representaciones, periodos y medidas; léelos como exploratorios. Bajo BH-FDR, la novedad resiste en 6 de 6 representaciones y la recurrencia en 5 de 6 si se corrigen sus 18 pruebas, y cada una en 4 de 6 si se corrigen las 116. No resisten los arcos cuando se controlan la longitud y la repetición, ni los ejes del catálogo en el sentido esperado | Fijar de antemano las familias de pruebas y publicar los ajustes BH-FDR o Holm junto a los p sin corregir |
| Dirección | La deriva es invariante a la inversión del orden. Probar dirección requiere una medida que cambie de signo al invertir la canción, como proyectar sobre un eje semántico fijado de antemano | Ejes con signo prerregistrados, o modelos de secuencia asimétricos |
| Dos lectores pequeños, sin validación humana | κ de 0,25 a 0,56 según el subtema, y de 0,34 en «tiene arco» con un techo de 0,44. Pesan los sesgos que comparten, la rúbrica escrita después de explorar el corpus y los 16 de 33 desacuerdos entre «se mantiene» y «se intenta» | Que varias personas lean a ciegas las 14 letras acordadas, «Fortress» y las 8 largas de 2005–2007, y digan qué hace la voz en cada estrofa |
| Periodo, longitud y repetición se mueven juntos | Controlar la longitud y la repetición se lleva casi toda la subida de arcos en Haiku (*odds ratio* por década, de 1,79 a 1,13) y deja a Mini y a la coincidencia de ambos por encima de p = 0,05 | Emparejar letras por longitud y repetición, o estudiar bandas donde la forma y la época vayan por separado |
| Bloques de seis líneas, voces mezcladas, sin audio | El corte no sigue las estrofas, y las líneas en blanco de LRCLIB tampoco son etiquetas verificadas de estrofa y estribillo. Solo 11 de las 90 pistas tienen documentada la voz principal, y la grabación lleva un movimiento armónico y dinámico que el texto no tiene | Secciones verificadas, créditos completos por pista y un análisis alineado con el audio |
| Alcance de la prueba de frases | 210 pares sintéticos en inglés, de los que un modelo auditor confirmó 70 y ninguna persona ha validado ninguno; las consultas de cada tipo de par de orden o de condición usan siempre las mismas dos fórmulas; cuatro modelos de embeddings y dos rerankers locales; sondas diseñadas después de ver los resultados, con 168 pares de entrenamiento, y ningún umbral fijado antes | Dos personas que revisen los 140 pares que el auditor no confirmó, documentos de dominio, pares en otros idiomas, incluido el español, modelos comerciales en varias dimensiones y márgenes prerregistrados |

### Lo que falta

Quedan cuatro pasos pendientes, y en los cuatro hacen falta otras personas.

1. Dos o tres personas que no sepan el disco, el año ni lo que dijeron los modelos leen las 14 letras en que coinciden los lectores, «Fortress» y las 8 letras largas de 2005–2007. Antes de preguntarles por un arco, se les pregunta qué hace la voz en cada estrofa: si cuenta, pide, ofrece o promete.
2. El acuerdo se mide con la κ de Cohen o la α de Krippendorff, con intervalos bootstrap, y el de las personas entre sí se publica al lado del de las personas con los modelos.
3. El estudio se repite con modelos más grandes como lectores, en este catálogo y en otras bandas donde la longitud y la época varíen por separado. Los polos de cada eje los escribe alguien que no haya leído las canciones. Las rúbricas, los polos y los márgenes se publican en su propio *commit* antes de correr nada, para que cualquiera pueda comprobar qué fue primero.
4. Dos personas revisan los 140 pares que el auditor no confirmó, y el diseño se lleva a la prosa de un sistema real de búsqueda y generación (RAG). Ahí también se puede ver si pasar de 256 a 3.072 dimensiones cambia algo en los pares, que es lo que la prueba de dimensiones nunca midió.

### Versiones

El ensayo se publicó el 3 de noviembre de 2026 como *From Loop to Arc* y pasó a llamarse *More Dimensions, Same Blind Spot* ese mismo día. A lo largo de sus versiones, el ensayo ha retirado cuatro conclusiones: que los embeddings no perciben la dirección, que el bucle le cedió el paso al arco, que las estrofas vecinas se parecen más que las lejanas y que mi oído parecía haber acertado con «Fortress». También decía que la subida de la novedad resistía la corrección en las seis representaciones, y eso vale solo entre sus 18 pruebas. El detalle está en [Métodos y correcciones](https://carlosdanieljimenez.com/es/research-notes/).

El 29 de diciembre de 2026 pasó a llamarse *Cuando el estribillo desaparece: qué miden los embeddings en 25 años de Queens of the Stone Age*, y ese mismo día se partió en dos. El de la banda conserva la dirección y la fecha, y se titula *Cuando el estribillo desaparece: 25 años de letras de Queens of the Stone Age*. El de la prueba es nuevo. La división no cambió ningún resultado ni retiró otra conclusión, y añadió los recuentos de la respuesta repetida.

### Costo

La lectura original del catálogo y los embeddings de OpenAI costaron USD 3,61 en total, bajo un tope de USD 5. Los ejes, la auditoría, la prueba de frases, las sondas, la prueba de los cortes y las comprobaciones de robustez corrieron localmente, a USD 0,00.

## Reproducibilidad y coste

Los [resultados completos](research-renewal/context-probe-results.json), el [resumen recalculado](research-renewal/renewal-summary.json), las [lecturas](research-renewal/context-reader-results.json) y el [cuaderno ejecutado](analisis-qotsa-es.ipynb) permiten revisar las afirmaciones. La reconstrucción del cuaderno y las figuras desde esos archivos no llama APIs. Letras, matrices, prompts y recibos originales permanecen en la caché privada ignorada; se exportan paráfrasis, datos derivados y direcciones.

La fase nueva añadió dos peticiones de embeddings y 36 de lectura, con coste estimado de USD 0,08779565. El estudio acumulado queda en USD 3,6083968, sin reservas pendientes, bajo el límite conservador de USD 5. Los importes proceden del ledger común y de los tokens registrados, no de una promesa de coste futuro.

La prueba no entrena un encoder narrativo. La distinción de [Sterner y colaboradores](https://aclanthology.org/2026.eacl-long.71/) entre conservar argumento y variar superficie es un antecedente pertinente; no se importan su entrenamiento ni sus resultados como rendimiento propio. Aquí se midió afinidad bajo descripciones fijadas y sensibilidad de pasajes concretos.

[Volver al ensayo sobre las letras](https://carlosdanieljimenez.com/es/post/2026-11-03-qotsa-from-loop-to-arc/).

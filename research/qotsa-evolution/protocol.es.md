# Queens of the Stone Age: protocolo para investigar cambio, persistencia y retorno en las letras

**Versión:** 0.1, diseño previo a la adquisición de letras. **Corte documental:** 26 de octubre de 2026, America/Bogota. **Estado:** protocolo planificado; no hay resultados de embeddings, tópicos, posiciones ni arcos narrativos de este corpus. La configuración y disponibilidad de proveedores se documentan por separado y no constituyen resultados musicales.

Este protocolo consolida [method-review.md](method-review.md), [visualization-plan.md](visualization-plan.md), [albums.json](albums.json), [release-boundary.json](release-boundary.json) y [edition-exceptions.json](edition-exceptions.json). Los dos primeros desarrollan decisiones y fuentes; los tres últimos fijan el alcance documental actual.

## 1. Pregunta y alcance de la interpretación

**¿Qué cambia, qué persiste y qué regresa en los asuntos, las posiciones y las relaciones que representan las letras de Queens of the Stone Age a lo largo de sus discos?**

La intuición de «maduración» abre una pregunta, pero no define una escala ni anticipa un resultado. Mayor tristeza, vocabulario más diverso o más primera persona no equivalen, por sí solos, a una escritura más madura. Para defender esa interpretación habría que explicar qué cambia en la manera de reconocer consecuencias, considerar otras posiciones o revisar un valor, y mostrar también casos que la contradicen.

El encoder produce una representación de los textos. El lector generativo propone interpretaciones. El RAG selecciona qué fuentes recibe ese lector. La validación de citas comprueba acceso y correspondencia documental; no demuestra por sí misma apoyo semántico ni intención del autor. El estudio separará estos productos y evitará convertir coincidencia entre proveedores en una probabilidad de verdad.

Un encoder congelado aplicado a todo el catálogo permite comparar escritos publicados en fechas distintas. No identifica automáticamente un cambio histórico del significado de las palabras ni el desarrollo psicológico de un autor. La investigación sobre cambio léxico advierte que las diferencias contextuales pueden confundirse con diferencias de sentido. [Hamilton et al., ACL 2016](https://aclanthology.org/P16-1141/), [Kutuzov et al., 2022](https://aclanthology.org/2022.nejlt-1.9/).

## 2. Lo que está documentado y lo que falta

El manifiesto actual contiene **8 álbumes y 90 registros de pistas, con 0 letras adquiridas**. Hay **2 candidatos instrumentales aún sin verificación**, no dos exclusiones confirmadas: «Hispanic Impressions» y «Lightning Song». Por eso, los otros **88 registros son candidatos líricos**, no un corpus de 88 letras completas. Los créditos de composición e interpretación siguen pendientes; no se completarán a partir de la identidad general de la banda.

| Álbum | Año documentado | Pistas del programa principal |
| --- | ---: | ---: |
| Queens of the Stone Age | 1998 | 11 |
| Rated R | 2000 | 11 |
| Songs for the Deaf | 2002 | 14 |
| Lullabies to Paralyze | 2005 | 14 |
| Era Vulgaris | 2007 | 11 |
| ...Like Clockwork | 2013 | 10 |
| Villains | 2017 | 9 |
| In Times New Roman... | 2023 | 10 |

Las fuentes y hashes de metadatos están en `albums.json`. En cuatro álbumes solo está fijado el año: no se inventará un día para el análisis. La ausencia de fecha exacta no impide el contraste anual, pero sí debe quedar visible en el eje temporal. Las fechas de escritura no se conocen. El calendario tiene pausas irregulares; orden de álbum y años transcurridos no serán intercambiables.

El índice «Untitled» de *Rated R* queda registrado aparte mientras no se resuelva si añade una composición distinta; «Running Joke» se reserva como bonus de edición. El programa principal no se ampliará silenciosamente cuando un proveedor devuelva una reedición. *Alive in the Catacombs* (2025) queda como estrato de reinterpretaciones, fuera de la trayectoria de nuevas composiciones: una nueva interpretación de la misma letra no es otra letra escrita en ese año.

La frontera temporal merece una decisión explícita: las fuentes oficiales anuncian *Perfecth* para el **30 de octubre de 2026**, cuatro días después del corte. No forma parte de los ocho álbumes del análisis principal. Ya hay tres adelantos públicos, de modo que estos no pueden llamarse material inédito o no visto. [Bandcamp oficial](https://qotsa.bandcamp.com/album/perfecth), [tienda oficial](https://store.qotsa.com/products/perfecth-lp).

## 3. Adquisición y representación: tareas planificadas

### 3.1. Completar el corpus antes de analizar su evolución

Para cada pista se buscará una transcripción verificable correspondiente a su edición, se registrarán URL o identificador del proveedor, fecha de adquisición, hash, estado de completitud y cualquier divergencia entre fuentes. La coincidencia de título no será suficiente. Un instrumental confirmado conservará su lugar en cobertura y secuencia, con elegibilidad lírica falsa; un texto ausente no recibirá esa clasificación.

Se conservarán letras completas, respuestas de proveedores y matrices en caché privada. Los materiales públicos contendrán metadatos, métricas, IDs y paráfrasis analíticas breves. Una fuente alternativa no se tratará como corroboración independiente si reproduce la misma transcripción.

**Puerta de ejecución:** mientras haya 0 letras, solo se pueden producir cobertura documental, cronología y diagramas del diseño. No se calcularán centroides a partir de títulos ni se mostrarán nubes sintéticas como resultados. Antes de comparar proveedores, se fijará la intersección real de canciones procesadas por todas las condiciones; las ausencias se conservarán visibles.

### 3.2. Separar composición, grabación y voz

Se guardarán por separado `composition_id`, edición de grabación, compositores acreditados, intérpretes vocales acreditados y voces inferidas en el texto. El narrador o personaje puede tener una posición distinta del cantante y del autor. Cuando el texto no permita atribuir con seguridad un turno, el campo será indeterminado. La primera lectura no recibirá explicaciones biográficas que induzcan retrospectivamente un desenlace.

### 3.3. Canción como unidad principal

Cada canción aportará peso uno a su álbum. Los bloques permiten localizar evidencia y comparar momentos internos; no multiplican las observaciones independientes. Si una canción tiene veinte bloques y otra tres, no aportará veinte votos frente a tres al retrato del disco.

Se conservarán líneas breves, repeticiones y posiciones originales. Las ventanas de texto tendrán longitud y solapamiento registrados: no se llamarán escenas, versos musicales o cambios de voz por el simple hecho de tener seis líneas. Se prepararán dos vistas obligatorias: texto conservando repeticiones y texto con líneas repetidas deduplicadas dentro de canción. Una tercera vista por secciones se añadirá solo donde la segmentación tenga apoyo documental suficiente. La vista deduplicada será un control de frecuencia; no servirá para reconstruir el arco, porque elimina retornos que pueden ser significativos.

Para sintetizar bloques se normalizarán sus vectores y se promediarán dentro de cada canción antes de resumir el álbum. Se comparará con el embedding de letra íntegra cuando el límite de entrada lo permita, registrando truncamiento. Un promedio pierde orden por construcción: no se usará su invariancia como prueba de que el encoder ignora el orden de palabras.

## 4. Matriz de medición planificada

### 4.1. Representaciones y baselines

La matriz exacta de modelos, dimensiones, formato de tarea, presupuesto y acceso efectivo se congela en la configuración que mantiene el investigador principal. Aquí se fijan los criterios de comparación:

- Mismo texto y unidad para todos los encoders. Comparar al menos dos configuraciones de OpenAI y una familia independiente disponible, con un encoder local como contraste reproducible cuando los recursos lo permitan. Una condición no ejecutada se marca como tal.
- No mezclar vectores de proveedores diferentes en un promedio. Comparar relaciones entre las mismas canciones mediante matrices de disimilitud, rangos, vecinos y CKA; las coordenadas y escalas de coseno no están calibradas entre encoders.
- Fijar un formato para similitud simétrica y otro para recuperación cuando el modelo lo requiera. Los lectores generativos no son un sustituto del encoder de ese proveedor.
- Ejecutar TF–IDF con n-gramas y un resumen LSA como baseline léxico, además de controles de longitud, vocabulario y repetición. Si un patrón se explica igualmente por palabras explícitas, esa explicación se conserva.
- Cada corrida guardará hash del corpus, modelo solicitado y devuelto, dimensiones solicitadas y recibidas, normalización, fecha, versión de biblioteca y semilla pertinente. Las selecciones no se ajustarán hasta obtener una historia deseada.

### 4.2. Temas y tratamiento intratema

BERTopic se ajustará globalmente sin entregar las fechas al clustering. Se conservarán identidad temática, cobertura y no asignados. La fracción de bloques de un tema se calculará primero dentro de cada canción y después se promediará por álbum. Las probabilidades de HDBSCAN no se interpretarán como probabilidades de verdad literaria.

La representación temporal principal usará `global_tuning=False` y `evolution_tuning=False`: se quiere ver vocabulario presente en ese disco, no palabras introducidas por promedios globales o suavizado previo. Una sensibilidad con tuning mostrará cuánto cambia el relato. El procedimiento parte de temas globales; no descubre libremente una ontología nueva por álbum. [BERTopic: documentación](https://maartengr.github.io/BERTopic/getting_started/topicsovertime/topicsovertime.html), [implementación](https://github.com/MaartenGr/BERTopic/blob/master/bertopic/_bertopic.py).

La parte decisiva será separar dos preguntas:

1. **Mezcla temática:** ¿hay más canciones o bloques dedicados a cierto asunto?
2. **Tratamiento dentro del asunto:** cuando ese tema aparece, ¿cambia la posición, el valor protegido, la agencia o el alcance de lo afirmado?

Se compararán medias observadas con resúmenes estandarizados a una mezcla temática común. Si una diferencia desaparece al mantener fijos los pesos temáticos, se interpretará como cambio de mezcla. Si persiste dentro de temas suficientemente representados, se investigará como cambio de tratamiento. No se harán tendencias intratema con uno o dos ejemplos fingiendo que sostienen una ley de la carrera.

### 4.3. Narratología y posiciones

Los lectores recibirán la misma rúbrica y paquetes de evidencia. Se anotarán por separado: quién habla, ante quién, proposición, objeto o motivo, valoración, posición, referencia temporal, modalidad, realización, evidencia y lectura alternativa. Un evento recordado puede haber ocurrido; una posibilidad futura no es un hecho realizado. Una objeción puede ampliar el conflicto sin hacer que la voz dominante cambie.

El esquema permite persistencia, matiz, revaloración, oposición de voces e indeterminación. No se forzará cada canción a tener un giro ni se resumirá su arco mediante sentimiento. La distinción entre cambio representado y significación interpretativa sigue la discusión de eventfulness, sin convertirla en un clasificador automático. [Peter Hühn](https://www-archiv.fdm.uni-hamburg.de/lhn/node/39.html).

## 5. Cinco contrastes falsables

Todos están **planificados y pendientes de ejecución**. Las direcciones de los ejes, las anclas, los casos reservados y las reglas de selección se guardarán antes de inspeccionar sus resultados.

| Contraste | Medición y comparación | Evidencia que retiraría o limitaría la interpretación |
| --- | --- | --- |
| **H1. Existe una trayectoria semántica que no se reduce a repetición o vocabulario.** | Puntuaciones por canción en pocos ejes definidos mediante varias anclas originales; relación con año y orden de álbum; contraste con TF–IDF/LSA, deduplicación y leave-one-album-out. No se fija de antemano que la trayectoria sea positiva. | El signo depende de una ancla o un álbum; desaparece al equilibrar repeticiones; se explica solo por longitud o palabras explícitas. En tal caso no se llama cambio narrativo ni maduración. |
| **H2. Parte del cambio afecta al tratamiento de un tema persistente.** | Comparar mezcla temática y posición intratema; estandarizar a pesos temáticos comunes; verificar canciones y contraejemplos. | La diferencia desaparece al fijar la mezcla, los tópicos son inestables o faltan canciones comparables. El hallazgo será redistribución de asuntos o indeterminación. |
| **H3. La relación entre ideas requiere algo que no proporciona la proximidad por sí sola.** | Diagnóstico reservado de paráfrasis, negación con alcance, participante, tiempo, modalidad y valoración; después pares reales con proposiciones y fuentes. | Los casos supuestamente opuestos no se oponen al fijar voz y tiempo, o las etiquetas no se sostienen en las fuentes. Si el encoder distingue consistentemente las transformaciones reservadas, se acota la advertencia a los fallos observados. |
| **H4. Los cambios centrales son estables entre representaciones.** | RSA, vecinos, CKA y signo de contrastes sobre el mismo corpus; baseline léxico; evaluación global y de las canciones centrales del argumento. | Hay alta concordancia global pero desacuerdo en los casos que sostienen el relato, o la periodización solo aparece en una familia. Se informa dependencia del instrumento. |
| **H5. La evolución admite retornos y el contexto puede ser necesario para reconocerlos.** | Matriz completa de distancias, no solo adyacentes; selección previa de pares recurrentes; paquetes RAG emparejados con extremos, orden, permutación y retirada del puente, cambiando una variable por comparación. | Un supuesto retorno solo existe en UMAP, desaparece al retirar una canción o no sostiene el motivo al leerlo. Si los juicios no responden al contexto alterado, no se atribuye mejora a RAG; se investiga reconocimiento o insensibilidad de la rúbrica. |

Las hipótesis no son cinco conclusiones prometidas. Un resultado nulo o contrario forma parte del argumento y no activa una búsqueda ilimitada de otros prompts.

## 6. Ocho figuras ligadas a preguntas

Las ocho son **figuras analíticas planificadas**, con correspondencia a `visualization-plan.md`. La cronología documental y el diagrama del diseño pueden existir antes de las letras, pero se rotulan como metadatos y arquitectura propuesta, respectivamente.

| Figura | Pregunta y codificación | Dato exigido y límite |
| --- | --- | --- |
| **F1. Atlas paralelo UMAP / PCA 3D.** | ¿Ven distintos encoders vecindades semejantes entre canciones antiguas y recientes? Punto = canción; color = lanzamiento; selección enlaza vecinos en todos los paneles. | Un ajuste global por encoder, corpus común, sensibilidad de semillas/parámetros y trustworthiness. No conectar proyecciones ajustadas por separado ni llamar madurez a PC1. |
| **F2. Desplazamiento y dispersión.** | ¿Se mueve el centro o se ensancha el repertorio? Fechas reales en X; arriba cambio de centro, abajo dispersión interna; puntos individuales y denominadores. | Cálculos en espacio original, peso igual por canción y sensibilidad composicional. Una nube mayor en UMAP no mide diversidad. |
| **F3. Varianza y matriz cronológica.** | ¿Qué ocultan las dos o tres dimensiones del dibujo? Varianza acumulada, matriz álbum×álbum y pares con error de proyección elegido por regla previa. | PCA global centrado y distancias originales. Una línea temporal entre centroides no es una trayectoria mental continua. |
| **F4. Presencia de subtemas.** | ¿Qué asuntos persisten, aparecen o retroceden? Pequeños múltiples por tema en fechas de álbum; fila de no asignados. | Fracciones dentro de canción y después por álbum; BERTopic global, estabilidad y control sin tuning. Un río une categorías, no canciones transformándose en otras. |
| **F5. El mismo asunto, otra posición.** | ¿Cambia qué valor tiene un motivo para quien habla? Matriz motivo×álbum con distribuciones por lector y panel intratema estandarizado. | Proposiciones, roles y apoyo textual; mostrar desacuerdo y contraejemplos. Es la prueba que separa mezcla de tratamiento. |
| **F6. Trayectorias internas.** | ¿Dónde aparece una razón, una objeción o una revisión? Carriles por voz, posiciones originales, actos y enlaces interpretativos junto a self-similarity. | Casos seleccionados mediante regla explícita, fuentes y temporalidad. La matriz de similitud no decide la relación; un contexto posterior no se dibuja como causa anterior. |
| **F7. Acuerdo entre herramientas.** | ¿Qué estructura comparten y en qué canciones divergen? Heatmaps RSA/vecinos/CKA y comparativa de contrastes. | Mismas canciones; pares de distancia no son observaciones independientes. Acuerdo representa estabilidad, no exactitud. |
| **F8. Prueba de acceso y contexto en LangGraph.** | ¿Qué información cambia una lectura y cuál faltó? Workflow ejecutado más mapa caso×condición: texto expuesto, juicio, citas y apoyo. | Paquetes emparejados, ablations que cambian un factor, controles negativos y resultados individuales. Hasta ejecutar el grafo, su imagen dice «diseño», no «arquitectura validada». |

Se calcularán las pruebas en el espacio original o en ejes definidos; UMAP será exploración. Las semillas propuestas en el plan visual son 17/42/73 y vecindades 10/20/40, con `min_dist` 0,1/0,3. Se mostrará sensibilidad sin elegir la combinación más vistosa. AlignedUMAP no se usará inventando correspondencias entre canciones diferentes: requiere relaciones entre observaciones de cortes distintos. [UMAP FAQ](https://umap-learn.readthedocs.io/en/latest/faq.html), [AlignedUMAP](https://umap-learn.readthedocs.io/en/latest/aligned_umap_politics_demo.html).

## 7. Inferencia y lectura de incertidumbre

El catálogo definido puede analizarse como un censo de esas ediciones: sus proporciones son descripciones, no estimaciones de todas las letras posibles de la banda. Las canciones varían de verdad; esa heterogeneidad no debe esconderse con una banda estrecha alrededor de una media.

La referencia temporal son ocho álbumes, no cientos de bloques independientes. Los resúmenes principales serán magnitudes, puntos individuales, direcciones por encoder y sensibilidades leave-one-song-out y leave-one-album-out. Un bootstrap de canciones dentro de álbum describe sensibilidad a composición; no mide error sobre toda una carrera. No se agruparán errores «por artista»: solo hay uno.

Si se calcula una referencia por permutación para la tendencia, se permutarán años completos entre álbumes, manteniendo unidas sus canciones; con ocho momentos se pueden enumerar 8! asignaciones. La intercambiabilidad es una hipótesis del nulo de referencia, no una propiedad aleatoria de la historia de la banda. No se deducirán efectos causales ni se buscarán retrospectivamente rupturas para presentarlas como confirmadas.

Las correlaciones entre entradas de una matriz de distancia se usan descriptivamente; los N(N−1)/2 pares no aportan ese número de grados de libertad. La validación se remuestrea o retira por canción y se reconstruyen las matrices. Las comparaciones múltiples quedan visibles y se limitan las hipótesis principales. CKA y RSA no son pruebas de calidad literaria. [Kornblith et al., ICML 2019](https://proceedings.mlr.press/v97/kornblith19a.html).

## 8. RAG y evaluación de interpretaciones

El workflow planificado será: pregunta fijada → recuperación lexical/densa/híbrida → diversificación y cobertura por álbum → verificación de pasajes → separación de voces y proposiciones → lectura y alternativa → validación de citas y apoyo → comparación → síntesis acotada.

La primera prueba será de recuperación: cobertura de extremos y de la evidencia que una lectura requiere. La segunda será interpretativa: misma pregunta, mismo paquete de texto y presupuesto comparable para cada lector. Se separarán tres verificaciones: el ID existe; el texto fue efectivamente expuesto; el pasaje apoya la afirmación. Solo las dos primeras pueden automatizarse con igualdad de conjuntos sin una evaluación semántica adicional.

Para el orden se comparará idéntico contenido en secuencia original y permutada, manteniendo fijos targets e instrucciones. Para el puente se retirará solo ese contexto y se añadirá un control de longitud similar. Estos experimentos son propuestos, no ablations ya realizadas. Se conservarán respuestas fallidas y desacuerdos. Una réplica entre proveedores puede revelar una rúbrica ambigua; no obliga a elegir un ganador.

## 9. Holdout prospectivo: útil, pero limitado

Antes de incorporar *Perfecth* se congelarán anclas, configuraciones, rúbrica, reglas de selección y métricas. Los tres adelantos públicos se marcarán como disponibles antes del corte. Solo el material no accedido al congelar el diseño puede servir como reserva prospectiva, y se documentará cualquier acceso previo del investigador. Las descripciones promocionales ya públicas no se usarán como etiquetas de evaluación.

Un álbum nuevo es un solo momento adicional, no nueve experimentos independientes sobre una maduración universal. Además, el acceso público y el entrenamiento de modelos dificultan llamarlo completamente ciego. Se evaluará sobre todo la transferencia de reglas fijadas: qué temas y relaciones recupera, qué deja fuera y si la interpretación cambia sin redefinir a posteriori los criterios. No se extrapolará una curva hasta 2026 ni se presentará como resultado antes de adquirir y analizar esos textos. Este protocolo no programa seguimiento automático ni publicación.

## 10. Secuencia de ejecución y criterio de entrega

1. **Congelar alcance y resolver elegibilidad.** Validar los 90 registros, créditos y candidatos instrumentales; archivar manifiesto y excepciones. Resultado: cobertura verificable y denominadores.
2. **Adquirir y validar letras.** Caché privada con fuente, hash y completitud; construir posiciones y vistas alternativas. Resultado: corpus textual real, con faltantes explícitos.
3. **Congelar preguntas y mediciones.** Guardar anclas, controles reservados, rúbrica, matriz efectiva de modelos, reglas de selección y presupuesto. Resultado: diseño previo a embeddings y lecturas.
4. **Ejecutar representaciones y baselines.** Comprobar una salida por unidad, truncamiento, normalización y corpus común. Resultado: geometrías comparables sin mezclar espacios.
5. **Ejecutar temas y lecturas.** BERTopic global, temas temporales sin tuning como base, etiquetas por proposición y fuentes; conservar no asignados y alternativas.
6. **Ejecutar los cinco contrastes.** Publicar métricas y sensibilidades, incluyendo patrones ausentes y discrepancias entre instrumentos.
7. **Ejecutar recuperación y contexto.** Casos y ablations congelados, salida individual y verificación de evidencia; diferenciar interpretación de mera validez del formato.
8. **Construir las ocho figuras y el relato.** Cuaderno ejecutado sin errores, métricas públicas y explorador de evidencia; cada gráfico acompaña una afirmación, su fundamento y su límite.
9. **Revisión crítica.** Intentar retirar cada conclusión con un contraejemplo, una exclusión de álbum y otra segmentación; corregir lo que no resista. La conclusión puede ser que existe cambio de mezcla, que algunos motivos cambian de función, que hay retornos, o que las representaciones discrepan. Ninguno está decidido hoy.

La primera entrega empírica estará completa cuando el lector pueda pasar de una afirmación temporal a las canciones que la sostienen y las que la complican, y distinguir con claridad qué aportó la geometría y qué exigió lectura. Hasta entonces, este documento es un plan de investigación, no un artículo de resultados.

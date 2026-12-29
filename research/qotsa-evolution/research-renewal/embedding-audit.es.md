# Auditoría de embeddings: qué hemos medido y qué faltaba preguntar

Revisión del 28 de octubre de 2026. No modifica vectores, respuestas, anclajes o resultados anteriores. Las únicas ejecuciones de esta auditoría hasta la preparación del nuevo contrato son locales: lectura de artefactos y enumeración de una referencia aleatoria para la exposición RAG. El nuevo experimento de contexto requiere congelación y autorización explícita del agente principal antes de llamar APIs.

## La confusión principal del artículo

Las etiquetas temáticas y narrativas de mini y Haiku **no son una lectura de los vectores**. Los dos modelos recibieron las letras. El encoder recibió también texto y produjo un vector por separado. Que el lector marque posesión o remedio no demuestra que esa distinción esté codificada, accesible o privilegiada en la geometría del encoder. El esquema real es una bifurcación: texto → encoder → vecindades, y texto → lector → hipótesis de significado. En RAG aparece una conexión específica: la geometría selecciona qué texto recibe el lector. Ese lector sigue leyendo pasajes, no decodificando el vector.

Para responder qué aporta un embedding necesitamos una tarea de representación definida: por ejemplo, si favorece una paráfrasis que conserva quién hace qué, si distingue una promesa de su cumplimiento o si la afinidad con una función cambia al añadir contexto. Eso es una conducta observable de la representación y de la regla de comparación. No expone por sí solo su mecanismo interno ni agota el significado de la letra.

## Un resultado fuerte que ya estaba y quedó desplazado

`semantic-controls.json` contiene doce tripletas originales fijadas antes de ejecutarlas. No copian letras ni adaptan canciones particulares. El criterio es comparar dos cosenos: ancla–paráfrasis conservadora frente a ancla–cambio de una relación. El resultado guardado en `control-results.json` es más pertinente para la pregunta del usuario que otra proyección global:

| Operación controlada | Small, preferencia conservadora | Large, preferencia conservadora |
| --- | ---: | ---: |
| Alcance de negación | 2/2 | 2/2 |
| Inversión de participantes | 0/2 | 0/2 |
| Pasado frente a futuro | 2/2 | 2/2 |
| Posibilidad frente a afirmación | 1/2 | 0/2 |
| Promesa frente a cumplimiento | 2/2 | 1/2 |
| Valoración de la misma situación | 2/2 | 2/2 |
| Total | 9/12 | 7/12 |

TF–IDF de palabras y bigramas favorece la paráfrasis conservadora en 3/12. En la tripleta de persuasión, small da 0,954 a la paráfrasis pasiva y 0,967 a la inversión de participantes; large, 0,949 y 0,971. En el ejemplo del tanque, cambiar una posibilidad por una afirmación categórica queda más cerca del ancla que explicitar que se trata de una posibilidad: 0,966 frente a 0,873 en small; 0,970 frente a 0,878 en large.

Estos casos muestran que una gran afinidad puede conservar el asunto y privilegiar una variante que altera la relación relevante para la tarea. Son exactamente las diferencias que importan al pasar de querer amparo a ofrecerlo, o de prometer un regreso a haber regresado. Pero no autorizan afirmar que el encoder ignora todos los roles, que no tiene información de modalidad o que small es superior a large en general. Son dos plantillas por operación, con diferencias de longitud y formulación, sin una muestra de evaluación representativa. El criterio exigido es equivalencia práctica de una proposición; un modelo optimizado para afinidad amplia no está obligado a funcionar como clasificador de implicación.

## Geometría y contexto: límites que deben formularse con precisión

Los textos completos de OpenAI conservan su orden de entrada. No se ha demostrado que esos encoders sean insensibles al orden. Tampoco es correcto afirmar que todo vector único carece de información de secuencia: podría codificarla aunque la comparación por coseno no la haga decisiva para esta tarea.

E5 usa fragmentos de hasta 430 tokens y promedia sus vectores, normalizados de nuevo. Esa agregación es invariante al orden **entre fragmentos**; el transformer dentro de cada fragmento sí recibe un orden. Seis letras completas necesitaron más de un fragmento. No debe extenderse esa pérdida de orden a las 88 letras o a todos los niveles de la representación.

Hay 513 bloques no solapados de seis líneas no vacías, con vectores small/large de 1.024 dimensiones. Son unidades mecánicas, no escenas narrativas anotadas. Una frontera puede separar el motivo de su negación, destinatario o desenlace. Las sensibilidades de repetición, fuente, dimensión y longitud ya calculadas son reutilizables para mostrar cuánto cambia la vecindad al cambiar el documento. No son validaciones semánticas independientes.

PCA/UMAP ayudan a inspeccionar afinidades. Sus ejes no representan cuidado, aceptación, madurez o desarrollo del argumento. Tampoco se entrenaron espacios históricos: son encoders actuales aplicados a letras con fechas de publicación distintas. Una línea que une sus centroides no revela qué comprendía un modelo en cada año.

Los puentes entre discos ordenan pares dentro de dos álbumes adyacentes. Siempre habrá un par primero, incluso si la similitud narrativa es débil. Que *Villains of Circumstance* y *Negative Space* sean vecinos mutuos número uno merece una lectura localizada; no certifica un mismo tipo de relación, una evolución causal o una comprensión de la diferencia entre ausencia y pérdida de confianza.

## El RAG necesita una referencia más exigente

Los seis casos fijados comparan siete políticas, pero la recuperación se restringe a las canciones de la pregunta; no busca libremente en las 88 letras. La consulta ya plantea una interpretación. Los controles de pregunta neutral conservan esas exposiciones guiadas: ayudan a examinar la redacción de la respuesta, sin medir descubrimiento autónomo.

Una dirección válida solo acredita que el pasaje fue expuesto y puede localizarse. No acredita sujeto, modalidad, causalidad o lectura correcta. Los brazos de texto completo reciben en promedio 1.642 caracteres, frente a unos 748–780 de los recuperadores. No son una comparación con el mismo presupuesto. El brazo permutado cambia el orden de bloques de seis líneas dentro de canción; conserva el orden interno de cada bloque y no aísla todos los tipos de secuencia.

Añadí una referencia aleatoria exacta en `rag_random_reference.py` y `rag-random-reference.json`: elegir al azar un bloque por canción y completar hasta cuatro sin reemplazo. Se enumeran los conjuntos con su probabilidad bajo ese procedimiento; no se suponen equiprobables todos los conjuntos válidos.

| Referencia/política | Cobertura media de anclajes | Tareas completas |
| --- | ---: | ---: |
| Azar con misma diversificación | 0,5529 esperada | 1,8921 esperadas |
| BM25 | 0,5833 | 2 |
| Denso small | 0,6667 | 2 |
| Denso large | 0,6250 | 2 |
| Híbrido RRF | 0,6250 | 2 |

R04 tiene cuatro bloques y k=4: toda política recibe el texto completo por construcción. R05 tiene cinco bloques y k=4: el azar completa sus dos anclajes con probabilidad 0,6. Por tanto, el número «2/6 completas» está dominado por condiciones de exposición y no prueba calidad de recuperación ni descubrimiento. La cobertura media distingue algo más a small en estas consultas, sin constituir una evaluación general, una prueba de apoyo de la respuesta o una comparación estadística de poblaciones.

## Investigación primaria que orienta la prueba nueva

[ALIGN-SIM (Mahajan et al., 2024)](https://aclanthology.org/2024.findings-emnlp.436/) propone contrastes sobre distinción semántica, sinónimos, antónimos, paráfrasis sin negación y alteración de orden. En los trece encoders estudiados no encontró cumplimiento de todos los criterios, pese a buenos resultados en evaluaciones convencionales. Su aporte aquí es metodológico: definir relaciones que se quieren preservar y examinar rankings concretos. Sus modelos, datos y puntuaciones no se trasladan a QOTSA.

[Nastase y Merlo (2024)](https://aclanthology.org/2024.repl4nlp-1.15/) examinan estructura lingüística y roles mediante sparsificación dirigida en embeddings de oraciones. Su distinción es útil: que una información sea recuperable en zonas o transformaciones de una representación no significa que domine una distancia global. El fallo de una preferencia por coseno no demuestra ausencia de esa información.

[Fayyaz et al. (2025)](https://arxiv.org/abs/2503.05037) realizan experimentos controlados sobre sesgos de recuperadores densos con datos de extracción de relaciones. Encuentran sensibilidad a longitud, posición, entidades repetidas y coincidencia literal, con consecuencias para RAG. Es una razón para probar controles de texto y recuperación, no evidencia de que sus cifras se reproduzcan con nuestros modelos o letras.

[La tarea de similitud narrativa de SemEval 2026](https://narrative-similarity-task.github.io/) separa tema abstracto, curso de acción y resultado. [COGNAC](https://aclanthology.org/2026.semeval-1.290/) compara componentes y encuentra que una vista del curso de acción funciona bien en su tarea de embeddings; también informa variabilidad de anotación. [Neural Aspect Composition](https://aclanthology.org/2026.semeval-1.341/) descompone relatos en trece aspectos y aprende pesos de combinación. La variación entre sus resultados impide escoger de antemano un aspecto universal. Aquí no se implementaron esos sistemas ni se entrenaron pesos. Su lección de diseño es separar funciones que una representación global puede reunir.

## Nuevo núcleo empírico y qué lo podría refutar

`context-probe-design.json` define seis casos elegidos por lectura previa: tres contrastes funcionales y tres persistencias acotadas. No son una prueba reservada de la historia de la discografía. CP01 compara acceso bloqueado a renovación con daño colectivo que **coexiste** con ese marco; CP02 distancia y colisión figuradas; CP03 posesor y función de una familia de imágenes. Los controles mantienen enumeración, negativa y compromiso sin cumplimiento demostrado.

El runner `context_probe.py` prepara dos posiciones por caso y ventanas de una, tres y seis líneas, además del mismo token aislado para ambas. Dos juegos de descripciones funcionales se redactaron antes de consultar nuevos vectores; su revisión de alcance tiene que quedar documentada antes de congelar. Son hipótesis operativas, no definiciones exhaustivas ni etiquetas oro. La prueba muestra ambas afinidades y su diferencia: no fuerza que A desaparezca para que B se añada.

La sustracción de cada línea del contexto tardío de seis, y su inversión de orden, permiten observar sensibilidad. Para el anclaje se informa su rango de impacto entre las seis líneas, junto a palabras retiradas. La ablación cambia léxico, longitud y normalización; no identifica una causa literaria. La referencia unigramas es invariante a invertir líneas por construcción; el transformer no tiene por qué serlo. Ninguna dirección de cambio se etiqueta automáticamente como comprensión.

Un resultado útil puede consistir en que la adición de contexto haga visible una función antes débil, en que ambas afinidades coexistan o en que el efecto dependa de la descripción elegida. También puede mostrar dilución y falta de estabilidad. Hay que publicar todos los tamaños, casos y formulaciones, sin elegir el panel que mejor cuente el arco. El lector condicionado del grafo, si se ejecuta, debe evaluar cada perfil como sostenido/no sostenido/indeterminado y aceptar ambos. Compararlo con el coseno revela diferencias entre instrumentos, no qué información interna tenía un vector.

La lógica unificadora defendible es: **motivo localizado → hipótesis de función → contexto y contraste controlados → exposición de evidencia → lectura con modalidades → comparación entre publicaciones**. La cronología entra al final, una vez explicado qué significa el cambio que se está comparando. El hallazgo no necesita ser una pendiente de madurez: puede mostrar cómo una continuidad temática esconde transformaciones de relación y cómo algunas supuestas transformaciones son producidas por el instrumento de lectura.

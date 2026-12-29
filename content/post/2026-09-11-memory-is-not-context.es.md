---
author: Carlos Daniel Jiménez
date: 2026-09-11T00:00:00-05:00
lastmod: 2026-09-11T11:02:07-05:00
title: "La memoria no es contexto: presupuestos de tokens, relaciones narrativas y economía de los agentes"
description: "Optimizar el contexto no es optimizar el agente: un estudio crítico de cuatro álbumes sobre recuperación, fallos del verificador y contabilidad de trayectorias completas con LangGraph y MLflow."
categories: ["Engineering", "Music Analysis"]
tags: ["LangGraph", "mlflow", "memory", "evaluation", "narrative", "context-engineering"]
draft: false
images: ["/img/social/memory-is-not-context.png"]
socialImageAlt: "Un contexto final más pequeño puede ocultar una secuencia más cara de llamadas a modelos"
readerGuide:
  summary: "Un contexto final más pequeño puede ocultar una secuencia más cara de llamadas a modelos. Este estudio compara políticas de memoria, sigue la evidencia detrás de sus respuestas y examina casos en los que el verificador acepta una interpretación sin respaldo. La pregunta central de ingeniería es qué cuesta y qué demuestra el proceso de decisión completo."
  scope: "Cuatro álbumes y un verificador en línea falible. La aceptación no es una corrección establecida de forma independiente; el paquete de revisión humana no tiene valoraciones completadas."
  resources:
    - label: "Descargar los materiales del estudio"
      url: "/examples/album-memory-v2-study.zip"
    - label: "Índice de experimentos"
      url: "/es/experiments/"
---

Un agente respondió una pregunta sobre *Infest* con 2.326 tokens de memoria en su contexto final. Llegar a esa respuesta requirió trece llamadas a modelos y 19.831 tokens de entrada y salida. El verificador la aceptó. Una de sus afirmaciones le atribuía a la primera canción evidencia de la cuarta.

Esa ejecución contiene el problema central de este estudio. Un contexto más pequeño puede ocultar un proceso de decisión más caro, y una respuesta aceptada puede ocultar una interpretación sin respaldo. Ninguna de las dos cosas se hace visible si el experimento termina en el prompt final o en la puntuación agregada.

En la [Parte I](/es/post/2026-09-11-langgraph-mlflow-album-memory/) examiné cuánta evidencia sobre un álbum sobrevive con distintas políticas de memoria. Aquí la pregunta se vuelve más exigente: **¿representar relaciones entre canciones, y dejar que un agente amplíe su contexto, mejora la evidencia que puede usar lo suficiente como para justificar el trabajo adicional?**

El resultado cuestiona la hipótesis de ingeniería. También cuestiona el instrumento con el que se evaluó.

## I. Los resultados de un vistazo

Cada configuración responde las mismas 24 preguntas: 20 positivas y cuatro cuyas premisas no están establecidas en las fichas de origen. «Aceptación», más abajo, significa que la respuesta positiva superó la comprobación de un modelo verificador en línea y la de una compuerta estructural. **No** significa una corrección establecida de forma independiente. Los tokens de trayectoria incluyen todas las llamadas de generación, suficiencia y verificación, promediadas sobre las 24 preguntas.

| Política | Respuestas positivas aceptadas | Media de tokens de trayectoria |
| --- | ---: | ---: |
| Fichas de origen completas | 15/20 · 75 % | 2.890 |
| Recuperación por embeddings · tope de 1.200 tokens | 16/20 · 80 % | 2.249 |
| Recuperación por embeddings · tope de 1.600 tokens | 18/20 · 90 % | 2.713 |
| Memoria relacional adaptativa · umbral 3 | 18/20 · 90 % | 10.336 |

**La memoria adaptativa igualó la aceptación de la mejor configuración de embeddings observada y consumió aproximadamente 3,8× sus tokens de trayectoria.** En esas dos cantidades medidas, el retriever más simple domina a este controlador.

Hay dos salvedades inmediatas. La configuración de 1.600 tokens se seleccionó después de inspeccionar la rejilla de presupuestos; es un punto de comparación observado, no un óptimo validado. Más grave aún, el controlador adaptativo usa el verificador en línea para decidir si reintenta. Su puntuación mide el éxito en satisfacer a ese comprobador con una búsqueda acotada. No es una evaluación independiente de la respuesta resultante.

Un filtro determinista de atribución anterior redujo la aceptación adaptativa al 85 % y dejó los embeddings en el 90 %. La revisión más profunda de esta edición encuentra fallos semánticos también en los embeddings. Ninguno de los dos porcentajes debería presentarse como una afirmación de exactitud.

{{< figure src="/img/album-memory-v2/pareto-frontier.svg" alt="Aceptación en línea observada frente a los tokens de la trayectoria completa. Los embeddings a 1.600 y la política adaptativa llegan ambos a 18 de 20, con un uso de recursos sustancialmente distinto." caption="La frontera empírica describe a este evaluador y estas observaciones. No es una frontera validada de corrección interpretativa." >}}

La conclusión útil es, por lo tanto, más estrecha que un ranking de arquitecturas de memoria: **optimizar el contexto no es optimizar el agente.** El tamaño del contexto es un recurso dentro de una trayectoria. El estándar de evidencia debe aplicarse a la respuesta que se produce al final de esa trayectoria, incluidas las relaciones que su prosa afirma.

## II. ¿Por qué usar álbumes para investigar la memoria de un agente?

Mi interés en los arcos musicales y argumentales parte de una distinción que los sistemas de recuperación suelen aplanar: la recurrencia no es desarrollo. Dos canciones pueden hablar de la pérdida sin ocupar etapas sucesivas de una recuperación. Una expresión posterior de gratitud puede convivir con el duelo. Otra voz puede introducir resistencia sin continuar la historia del mismo protagonista.

Un arco argumental exige más que vocabulario compartido. Una posición encuentra un matiz, una alternativa o una contraevidencia. La tarea analítica consiste en identificar esa relación y explicar por qué sus fuentes la respaldan. Un álbum le da al problema un orden explícito y deja su interpretación abierta al desacuerdo.

El corpus contiene *Californication*, *Infest*, *Abbey Road* y *De todas las flores*: 56 unidades de análisis, con *Tightrope* separada de *Thrown Away*. Cada unidad aporta tres afirmaciones de origen parafraseadas, con direcciones como `T04:C2`. El experimento opera sobre esas **168 afirmaciones producidas por un modelo**, heredadas de la Parte I. Son anotaciones *silver*, no una verdad de referencia humana.

Este límite importa. Las entradas no representan armonía, timbre, interpretación, producción ni transiciones. En *Abbey Road*, la música puede llevar la continuidad mientras las letras cambian de personajes. Las paráfrasis en inglés de las letras en español de Natalia Lafourcade introducen otra capa de interpretación. Incluso el contexto completo significa todas las fichas, no toda la evidencia que podría usar quien escucha.

En consecuencia, el estudio pone a prueba cómo maneja un agente una representación analítica acotada. No descubre la narrativa definitiva de un álbum, no valida las anotaciones contra las letras ni establece cuatro topologías musicales generales a partir de cuatro ejemplos elegidos.

La distinción de ingeniería tiene un precedente útil en [LongMemEval](https://arxiv.org/abs/2410.10813), que separa indexación, recuperación y lectura en la memoria conversacional. Tomo prestada esa descomposición, no la validez de su benchmark ni sus resultados. Aquí también necesitamos distinguir entre leer una fuente y defender una relación entre fuentes.

## III. Qué se comparó en realidad

Las políticas de memoria comparten el modelo de respuesta, la pregunta y el archivo de fichas de origen. Lo que cambia es la selección y, en la política adaptativa, el camino recorrido antes de detenerse.

| Política | Selección y representación expuesta |
| --- | --- |
| Completa | Todas las fichas de origen compactas |
| Recientes | Las últimas tres fichas de origen |
| Resumen | El resumen progresivo de la Parte I, con sus limitaciones de procedencia |
| TF-IDF | Fichas enteras ordenadas por relevancia léxica |
| Embeddings | Fichas enteras ordenadas por similitud semántica |
| Relacional | Hipótesis de relación ordenadas, más las fichas que las respaldan |
| Relacional adaptativa | Recuperación relacional que se amplía cuando la evidencia no alcanza o la verificación falla |

Los tres métodos de recuperación con ranking usan topes de memoria de 400, 800, 1.200, 1.600 y 2.400 tokens. Las fichas se empaquetan enteras; la instrucción y la pregunta son entrada adicional. La prosa de las relaciones consume el mismo presupuesto que la evidencia de origen. Las políticas de recientes y de resumen son controles únicos, que no se repiten bajo etiquetas de presupuesto artificiales.

La memoria de relaciones contiene doce aristas generadas por álbum. Cada arista tiene dos direcciones de origen, un tipo (retorno, contraste, transformación o contrapunto) y una explicación interpretativa con una advertencia. Las aristas se construyen antes que las preguntas nuevas y no llevan una confianza numérica. Una arista es una hipótesis derivada de las fichas, no una corroboración independiente de ellas.

{{< figure src="/img/album-memory-v2/relation-memory.svg" alt="Doce hipótesis de relación por álbum, con direcciones de origen, conectan posiciones de canciones y se colorean según el tipo de relación interpretativa." caption="La memoria de relaciones que se probó. La altura del arco es diseño gráfico, no confianza ni fuerza de la evidencia. Las aristas generadas son escasas y pueden omitir la relación que una pregunta necesita." >}}

La recuperación usa `text-embedding-3-small` con espacios de nombres separados para fichas y relaciones en el `InMemoryStore` de LangGraph. El ranking de relaciones también incluye una preferencia fija por los tipos relevantes para la tarea pública. Ninguno de los dos retrievers recibe los ID de la respuesta designada.

El controlador adaptativo empieza en 400 tokens y puede visitar 800, 1.200, 1.600, 2.400 y la memoria relacional completa. Un modelo de suficiencia asigna una puntuación ordinal de cero a cuatro. Con el umbral principal de tres, el controlador genera cuando la evidencia parece suficiente y luego verifica la respuesta. Un fallo puede disparar otra ampliación. El proceso termina en el último nivel; tiene un límite de rondas, pero no un límite estricto de tokens acumulados.

Hay seis preguntas por álbum: adyacencia local, comparación distante, transformación, contradicción, una relación ordenada entre tres canciones y una premisa sin respaldo que exige abstenerse. El contrato de respuesta pide como máximo 90 palabras y cuatro afirmaciones atómicas, cada una con citas a direcciones de origen exactas. Las preguntas y las respuestas esperadas las genera un modelo. Otro modelo cuestionó los casos negativos propuestos contra las fichas completas, lo que mejora el filtrado sin convertirlos en negativos validados por personas.

La rejilla principal contiene 456 trayectorias. Dos umbrales adaptativos adicionales suman 48, para un total de 504. Son **24 preguntas evaluadas repetidas veces con distintas configuraciones**, no 504 ejemplos de investigación independientes. Cada combinación de pregunta y configuración tiene un solo resultado generado; esta rejilla no estima la variación por ejecuciones repetidas de un modelo alojado.

## IV. El evaluador se volvió parte del resultado

El artículo original reconocía un falso positivo. Era necesario, pero insuficiente. Dejaba la impresión de que corregir un solo ID de origen mal asignado podía recuperar un ranking confiable.

Para esta revisión, un asistente de IA Codex revisó las **72 respuestas finales** de contexto completo, recuperación por embeddings a 1.600 tokens y recuperación adaptativa con umbral tres. La revisión leyó la prosa de las respuestas, las afirmaciones estructuradas y las afirmaciones completas de las fichas de origen, y comprobó el respaldo, la atribución, la relación pedida, el alcance temporal, la mesura interpretativa y la abstención. Sus [notas caso por caso](/examples/album-memory-v2/editorial-audit.json) están publicadas.

El [paquete de revisión a ciegas](/examples/album-memory-v2/human-review.html), aparte, contiene **24 respuestas Full + 24 Embedding1600 + 24 Adaptive**, barajadas y sin mostrar las etiquetas de política ni las puntuaciones automáticas. Incluir el baseline económico importa: revisar solo el contexto completo y la memoria adaptativa dejaría sin examinar la comparación que motiva este artículo. El formulario separa el respaldo de la evidencia, la atribución, la relación pedida y qué tan defendible es la narrativa, además de si la respuesta debería haberse abstenido. No se ha recogido ninguna valoración humana.

La auditoría de IA completada es una **revisión editorial post hoc y no ciega**, con acceso previo a los resultados por política. No es una revisión humana, ni un arbitraje independiente, ni un nuevo estándar de referencia. Reporto desacuerdos concretos en lugar de convertir sus juicios en un porcentaje de exactitud de reemplazo. Los hallazgos se pueden inspeccionar precisamente porque las direcciones de origen y los veredictos originales siguen disponibles.

### Una dirección correcta puede respaldar la interpretación equivocada

La respuesta cara de *Infest* le asigna a T01 la manipulación social mientras cita `T04:C2`. El verificador acepta esa asignación inconsistente. Una comprobación explícita de ID la detecta y reduce el resultado adaptativo principal de 18 a 17 positivos aceptados.

Pero mira la respuesta de embeddings a la pregunta de tres canciones sobre Natalia Lafourcade. Su prosa describe T08 como nostalgia y pérdida. La fuente que cita, `T08:C1`, dice que la distancia no disminuye la cercanía. Son proposiciones distintas. El verificador trata de forma explícita la segunda como respaldo de la primera. La dirección de origen es válida, así que el filtro anterior de coincidencia de ID no ve el error.

Esto cambia cómo interpreto el resultado de los embeddings. Siguen siendo el baseline económico según el evaluador registrado; no han demostrado un 90 % de corrección. El fallo está en el vínculo semántico entre la prosa y la evidencia, donde una cita válida en su sintaxis protege poco.

### Las emociones en contraste no refutan un arco lineal

En la pregunta de contradicción sobre Natalia, el contexto completo y los embeddings describen una soledad temprana en T01 seguida de gratitud en T10. La política adaptativa contrasta el dolor en T02 con la celebración en T12. Cualquiera de los dos pares puede ser compatible con una narrativa directa de recuperación. Para cuestionar esa narrativa, la respuesta debe explicar un retorno, una persistencia, una inversión o una coexistencia que la lectura lineal propuesta no pueda explicar bien.

La contraevidencia que afirma la respuesta de embeddings está, por lo tanto, mal argumentada, aunque sus dos direcciones de origen sean sensatas. El problema no se resuelve encontrando más texto relevante. El modelo debe establecer la relación pedida, no repetir la etiqueta de la pregunta.

El verificador agrega otro fallo: rechaza la respuesta de contexto completo sobre Natalia por una supuesta falta de canciones distintas y suficientemente separadas, a pesar del par T01/T10. Las respuestas de contexto completo y de embeddings tienen la misma respuesta principal y la misma lista de afirmaciones, con un texto de limitaciones diferente, y aun así reciben veredictos distintos. Es un problema concreto de consistencia, no una estimación controlada de la varianza estocástica del juez.

### El benchmark puede aportar la cronología equivocada

La referencia de transformación de *Abbey Road* compara la carga en T15 con la renovación en T07, y llama a T07 la canción posterior. Es anterior. Las tres políticas reproducen un lenguaje que sugiere un movimiento de la carga a la esperanza.

La pregunta permite un contraste entre canciones no adyacentes, así que no hay que rechazar el par. El error es convertir ese contraste en una progresión del álbum hacia adelante. Las fichas de origen respaldan posturas opuestas; la secuencia no respalda el orden implícito.

Es un problema de medición previo a las respuestas. Corregir solo las respuestas generadas dejaría intactas una referencia defectuosa y una formulación de la tarea que invita a suponer una dirección. La evaluación futura necesita distinguir **contraste**, **cambio ordenado** y **continuidad de una voz**, en lugar de dejar que «transformación» represente a las tres.

### Afirmaciones con respaldo individual no establecen un argumento de tres canciones

Las respuestas de varios saltos sobre *Californication*, con contexto completo y con embeddings, describen un comienzo, un medio y un final, pero citan cuatro canciones. T02 aporta la identidad; T07 aporta la presión social. Su prosa comprime las dos en un solo papel intermedio.

La compuerta determinista comprueba que haya al menos tres posiciones citadas y una distancia suficiente entre los extremos. No puede establecer qué canción única ocupa el papel intermedio, ni si la prosa sigue el orden citado. Aun así, el modelo verificador acepta las respuestas. Cada cita puede ser cierta a nivel local mientras su composición no logra identificar la estructura pedida.

Un contrato más fuerte nombraría de forma explícita cada papel seleccionado y validaría sus fuentes contra ese papel. Pedir más afirmaciones atómicas, sin más, no impedirá que se recombinen en una frase sin respaldo.

Estos casos sostienen una conclusión metodológica antes que una arquitectónica: el evaluador confunde implicación desde la fuente, adecuación de la relación y plausibilidad narrativa. La investigación sobre [LLM como juez](https://arxiv.org/abs/2306.05685) documenta la utilidad y las limitaciones de la evaluación con modelos; el acuerdo reportado en otras tareas no puede validar este verificador específico para álbumes. Aquí los fallos son visibles en sus propias explicaciones.

## V. ¿Qué preguntas encarecen al controlador?

El agregado oculta dos distinciones relevantes: una política puede recuperar evidencia distante útil y fallar en las preguntas de transformación, y puede gastar mucho en una tarea sin mejorar su aceptación.

{{< figure src="/img/album-memory-v2/task-acceptance-tokens.svg" alt="Dos mapas de calor comparan cuatro políticas en seis tipos de tarea: respuestas aceptadas de cuatro y media de tokens de la trayectoria completa." caption="Cuatro preguntas por celda. Las columnas de tareas positivas usan la aceptación en línea; la columna de abstención usa los rechazos correctos de casos negativos. Una sola respuesta que cambie mueve una celda 25 puntos porcentuales." >}}

En la configuración mostrada de 2.400 tokens, la recuperación relacional obtiene una aceptación de 4/4 en las preguntas distantes y de varios saltos, pero solo 1/4 en transformación y contradicción. Es una razón para investigar la especialización, no evidencia de que un grafo de relaciones mejore en general el razonamiento composicional. Los embeddings también obtienen 4/4 en varios saltos, y la auditoría narrativa identifica debilidades dentro de salidas supuestamente exitosas.

Las preguntas de contradicción consumen en la política adaptativa una media de **15.803 tokens de trayectoria**, frente a **2.773** en los embeddings. Sus respuestas aceptadas son 2/4 y 4/4, respectivamente. Las preguntas adaptativas de varios saltos consumen 11.540 tokens frente a 2.850, con la misma aceptación de 4/4. El proceso adicional no consigue una ventaja medida en esas celdas.

Las preguntas con premisas sin respaldo también son caras para la recuperación adaptativa: 11.813 tokens en promedio, con 3/4 de abstenciones correctas. Buscar más puede ser razonable antes de declarar que falta evidencia, pero esta carga muestra por qué la política de rechazo pertenece a la contabilidad de recursos. El caso negativo de *Californication* también expone un error conceptual: que no haya prueba explícita de que todas las tensiones se resuelven no prueba que todas sigan sin resolverse.

El mapa de calor no establece la dificultad general de las tareas. Cada celda contiene una pregunta por álbum, las configuraciones mostradas se inspeccionaron después de la ejecución y el juez tiene errores documentados. Su papel es diagnóstico: nos dice qué ejecuciones merecen una explicación y qué fortalezas aparentes requieren una revisión independiente.

## VI. MLflow hace inspeccionable la trayectoria; no la valida

La implementación usa `mlflow.langchain.autolog()` y `mlflow.openai.autolog()`, un span raíz `context_allocation`, runs por caso, URI de prompts versionados y recibos exportados del proveedor. [La integración de MLflow con LangGraph](https://mlflow.org/docs/latest/genai/tracing/integrations/listing/langgraph/) permite trazar el grafo y agregar spans hijos. Aquí el resultado congelado también registra las direcciones seleccionadas, las rondas de presupuesto, las salidas del verificador, los modelos y las huellas de los prompts.

Esos registros nos permiten examinar la ejecución de *Infest* que abrió este artículo:

{{< figure src="/img/album-memory-v2/mlflow-infest-trace.png" alt="Traza real de MLflow del caso adaptativo distante de Infest. Trece spans de modelos de chat aparecen en la línea de tiempo de la ejecución; el encabezado registra 19.831 tokens. La primera respuesta de suficiencia identifica que falta evidencia de la segunda mitad." caption="La ejecución original de Infest en MLflow 3.16.0, filtrada a sus trece spans de modelos de chat. La primera llamada, seleccionada, explica por qué la recuperación debe ampliarse; el encabezado cuenta la traza completa. «Success» significa que la ejecución terminó, no que su interpretación fuera correcta." >}}

La captura vuelve concreto el problema de cuándo detenerse: la primera llamada identifica una ausencia real de evidencia, pero esa decisión razonable abre un camino cuyo costo y corrección finales todavía hay que evaluar. La estimación redondeada en dólares de la interfaz no es el análisis de precios con fecha que se discute más abajo.

La primera llamada de suficiencia decide no generar. En los topes siguientes, el controlador genera, verifica y amplía. La memoria final expuesta es de 2.326 tokens, pero ese número omite los contextos anteriores, las instrucciones repetidas, las decisiones de suficiencia, los intentos generados y los veredictos. La trayectoria lógica completa es de 19.831 tokens.

Como contraste, una ejecución distante de *Californication* termina en el primer tope de 400 tokens, expone 330 tokens de memoria y consume 2.305 tokens de trayectoria. La adaptación puede detenerse barato. El problema es la distribución de los caminos que de verdad toma, junto con la confiabilidad de su regla de parada.

{{< figure src="/img/album-memory-v2/trajectory-economics.svg" alt="Media de tokens de trayectoria dividida en suficiencia, generación de respuestas y verificación para cuatro políticas seleccionadas." caption="El control y la verificación son parte del sistema evaluado. Contar solo la generación final favorecería a las políticas que trasladan trabajo a otras llamadas." >}}

Para AI engineering, la traza debería responder preguntas distintas: qué evidencia llegó a cada llamada, qué justificó otra ronda, qué versión del prompt produjo el veredicto y cuánto trabajo precedió a la terminación. La puntuación sola no responde ninguna. A la inversa, una traza completa no puede volver correcto un veredicto sin respaldo.

La revisión sugiere una distinción igual de importante en cómo se almacenan las valoraciones. El veredicto de parada del controlador, una comprobación determinista de atribución, una auditoría post hoc de IA y un juicio humano deberían conservar identidades separadas. [La API de valoraciones de MLflow](https://mlflow.org/docs/latest/genai/assessments/feedback/) registra el feedback con su fuente y su justificación, y distingue entre modelos jueces, código y personas. Una revisión de IA pertenece a una fuente de tipo modelo, no a `HUMAN`.

En este release, la auditoría nueva es un artefacto público separado, vinculado a los ID de los casos originales; **no** se ha insertado en las trazas históricas como feedback humano. Las puntuaciones originales no cambian. Eso preserva lo que el controlador vio en realidad, en lugar de reescribir su ejecución con conocimiento adquirido después.

## VII. Un prompt más pequeño es solo una parte del presupuesto

Uso los tokens de entrada más los de salida como medida principal de recursos porque los recibos hacen auditable esa cantidad. No es una conversión a dinero: el generador y el verificador usan modelos distintos, y la entrada, la entrada en caché y la salida pueden tener precios diferentes.

Un cálculo en dólares con fecha sumaría, por modelo, **entrada sin caché × precio de entrada + entrada en caché × precio de caché + salida × precio de salida**. Primero hay que restar la entrada en caché de la entrada total para no contarla dos veces. La razón de 3,8× en tokens no debe reetiquetarse como una razón de 3,8× en dólares sin ese cálculo.

El experimento también distingue el uso lógico de la trayectoria del gasto único en el proveedor. Las llamadas completadas se pueden reutilizar al reanudar o entre prefijos deterministas. La trayectoria lógica de una política sigue incluyendo las llamadas que su ejecución requiere, aunque la repetición de la investigación haya reutilizado un recibo. La preparación (embeddings, construcción de relaciones y anotación de fichas) se contabiliza aparte. La concurrencia y los recibos reutilizados también impiden una comparación limpia de latencia en producción.

Los tokens por respuesta positiva aceptada de esta carga dividen todos los tokens de trayectoria, incluidos los fallos y las preguntas negativas, entre el número de respuestas positivas aceptadas. Con embeddings a 1.600 son unos 3.617; con la política adaptativa, unos 13.782. El denominador sigue siendo la aceptación del evaluador, así que esta medida hereda sus errores.

La amortización del resumen de la Parte I ilustra otra trampa. Construir cuatro resúmenes usó 27.875 tokens de entrada; dividir entre el ahorro medio en la entrada de las respuestas da aproximadamente 9,1 consultas en total sobre una carga equilibrada de cuatro álbumes, o 2,3 por álbum en promedio. Es un cálculo de reutilización que solo considera la entrada. Un resumen puede recuperar su costo de construcción y perder de todos modos la procedencia que esta tarea requiere.

## VIII. El estado de la conversación sugiere un compromiso, no una victoria de la memoria

El diagnóstico adicional de conversación contiene ocho ejecuciones reales de cuatro turnos: una conversación por álbum con la política completa y otra con la adaptativa. Cada conversación reutiliza su grafo compilado y su ID de hilo. Los turnos posteriores reciben hasta 250 tokens de registros de afirmaciones previas con las dos políticas, y las salidas anteriores se tratan como falibles.

{{< figure src="/img/album-memory-v2/conversation-tradeoff.svg" alt="El contexto completo tiene 11 de 16 turnos de conversación aceptados y unos 3.286 tokens por turno; la política adaptativa tiene 15 de 16 y unos 8.970 tokens por turno." caption="La política adaptativa gana cuatro turnos aceptados en línea en esta carga y consume unas 2,73× los tokens de trayectoria por turno. Estos turnos enlazados no son muestras independientes." >}}

En los 16 turnos por política, la adaptativa usa 90.940 tokens de trayectoria adicionales para cuatro aceptaciones en línea adicionales: **22.735 tokens extra por cada turno aceptado de más**. Es una diferencia descriptiva de esta carga, no un precio causal por mejorar la memoria.

No hay un control conversacional con embeddings ni una ablación emparejada sin historial. Las dos políticas reciben historial, y la adaptativa cambia a la vez la recuperación, la evaluación de suficiencia y los reintentos. En consecuencia, la diferencia observada no puede aislar el valor de la memoria conversacional ni demostrar retención a largo plazo. Se aplican las mismas dependencias del evaluador.

[La documentación de memoria de LangGraph](https://docs.langchain.com/oss/python/langgraph/add-memory) distingue la persistencia de un hilo de la memoria compartida entre sesiones. El experimento usa almacenamiento y checkpoints dentro del proceso; no demuestra una memoria durable de producción. Persistir un archivo también es distinto de elegir qué partes se convierten en entrada del modelo.

## IX. Lo que este estudio deja sin resolver

El límite útil de este experimento ahora está más claro. Expone el costo de decidir qué recuperar y la debilidad de tratar un veredicto de parada como una medida independiente de calidad. Todavía no nos dice qué política de enrutamiento debería reemplazar a este controlador. Agregar aquí otra política exigiría una comparación nueva, y haría demasiado fácil revisar la pregunta alrededor del resultado que llegara después.

La revisión independiente también sigue sin terminar. Un paquete con tres políticas es una base mejor para ese trabajo, pero prepararlo no equivale a recoger juicios. Antes de una afirmación más fuerte sobre corrección, los revisores necesitan examinar la evidencia y también las propias preguntas, incluidos los requisitos narrativos ambiguos y la referencia cronológica defectuosa. Más generaciones no pueden resolver esos defectos por sí solas.

Yo detendría este experimento en ese límite. Su contribución es la distinción entre la evidencia que un agente expone, la interpretación que produce y el proceso total necesario para producirla. El próximo estudio debería empezar con esas distinciones como restricciones de diseño.

## X. Lo que me llevaría

La recuperación por embeddings a 1.600 tokens es el baseline que el próximo diseño de memoria tendrá que superar por mérito propio en esta carga. Su ventaja es una ejecución económica según el comprobador observado. La auditoría me impide tratar esa ventaja como una afirmación validada sobre corrección interpretativa.

El grafo de relaciones sigue siendo valioso como representación de investigación inspeccionable: puede preservar un retorno propuesto, hacer visible una contraevidencia o exponer dónde discrepan dos lecturas. Ese valor no implica que inyectar su prosa mejore a un agente. Una representación útil para quien investiga y una política de contexto eficaz para un generador son preguntas empíricas distintas.

Para el trabajo musical, el fallo con más consecuencias es convertir una comparación en una historia: dos emociones se vuelven una transformación, tres citas se vuelven un arco coherente, o una referencia posterior se vuelve una canción anterior. Una memoria mejor debería preservar las distinciones que hacen discutible una interpretación, incluida la posibilidad de que el arco propuesto no tenga respaldo.

Para AI software engineering, ese requisito va más allá de los prompts. El esquema de las fuentes, la asignación de papeles, la política de parada, el evaluador y el libro de recursos participan todos en el comportamiento del sistema. MLflow ayuda a preservar la evidencia necesaria para examinar esas decisiones; LangGraph hace explícito su flujo de control. Ninguno de los dos sustituye a una pregunta de investigación defendible.

La próxima implementación debería juzgarse por si recupera y atribuye la evidencia requerida con más confiabilidad y a un costo total aceptable. Una memoria más elaborada se gana su complejidad en esa comparación.

La serie puede pasar ahora de la **Parte I: ¿Qué debería recordar un agente?**, sobre memoria y narrativa, por la **Parte II: La memoria no es contexto**, sobre exposición, uso de la evidencia y economía de los agentes, a una **Parte III: Optimizar el contexto no es optimizar el agente**, todavía en planes. Su pregunta de trabajo es *La memoria adaptativa es un problema de enrutamiento: elegir qué debería recuperar un agente con un presupuesto de tokens*. El enrutamiento según la tarea, la recuperación con índice de relaciones y los presupuestos estrictos de trayectoria pertenecen a ese próximo experimento; no son resultados de este.

## Reproducción y registro de revisión

El [paquete del experimento](/examples/album-memory-v2-study.zip) contiene las fichas de origen congeladas, las relaciones, las preguntas, las 504 trayectorias principales y de umbral, 32 turnos de conversación, las exportaciones de uso del proveedor, los scripts de análisis, las figuras y los materiales de revisión. La [tabla completa de resultados](/examples/album-memory-v2/policy_means.csv) conserva la aceptación original y el filtro post hoc de ID. La [tabla por tarea](/examples/album-memory-v2/revision_task_table.csv) respalda el nuevo mapa de calor.

El entorno sigue fijado en MLflow 3.16.0 y LangGraph 1.2.11. La generación usa `gpt-4o-mini`; la preparación, la suficiencia y la verificación usan `gpt-4.1-mini`. Se conservan los ID exactos de los modelos resueltos, las URI de los prompts y los recibos del proveedor. El paquete distingue el análisis offline de nuevas ejecuciones pagadas de la API.

Los controles omitidos siguen siendo informativos dentro de sus contratos: la política de las tres recientes logra 4/20 positivos aceptados; el resumen original no logra ninguno, porque carece de afirmaciones de origen direccionables bajo el requisito de procedencia más estricto. Ese cero no demuestra que un resumen que preserve la procedencia fuera a fallar. La selección del umbral dejando un álbum fuera llega a 18/20 de aceptación en línea con unos 10.905 tokens por consulta, y al 85 % después del filtro anterior de ID. Solo selecciona umbrales; la inspección previa del corpus y la selección del presupuesto de embeddings siguen siendo limitaciones.

**Revisión, 11 de septiembre de 2026:** el argumento se reorganizó alrededor del costo de la trayectoria y la validez del evaluador. Esta versión agrega una auditoría cualitativa de IA de 72 respuestas, figuras por tarea y de conversación, y una captura real de la traza original de *Infest* en MLflow. La reconstrucción de los recibos sigue en los artefactos descargables. El paquete de revisión a ciegas, en blanco, incluye 24 respuestas de cada una de las políticas Full, Embedding1600 y Adaptive. El resumen de resultados está al comienzo, y los protocolos experimentales de seguimiento quedaron reservados para la Parte III. No cambia las salidas históricas de los modelos, no inventa juicios humanos ni presenta como ejecutadas las ablaciones propuestas. Las letras completas, las credenciales, las bases de datos privadas de trazas y la clave de políticas de la revisión a ciegas siguen excluidas.

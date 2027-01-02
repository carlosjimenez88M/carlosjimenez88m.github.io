---
title: "Experimentos y datos"
description: "Revisa las preguntas, el código, los resultados guardados y las limitaciones que hay detrás de los textos."
layout: "page"
hideMeta: true
ShowToc: false
---

La pregunta, el estado de la evidencia y los archivos de cada estudio. La mayoría trabaja con letras de canciones, y donde ninguna persona ha validado un resultado, se dice.

## ¿Qué debería recordar un agente?

**Pregunta:** cuando la lectura de un álbum depende de canciones distantes, ¿qué sobrevive a cada política de memoria?

**Estado:** piloto ejecutado con cuatro álbumes. Fichas de evidencia producidas por un modelo y juicios automáticos; no hay una referencia humana independiente. Es una representación basada en las letras, no un estudio acústico ni de la atención de quien escucha.

Compara el contexto completo, las canciones recientes, un resumen progresivo y la evidencia selectiva. El paquete público incluye paráfrasis con la dirección de su fuente, salidas guardadas, código de agregación y contabilidad de uso. El análisis sin conexión lee las salidas guardadas; la reproducción en vivo llama a los proveedores y tiene un costo de uso.

[Lee la Parte I](/es/post/2026-09-11-langgraph-mlflow-album-memory/) · [Descarga los materiales](/examples/album-memory-study.zip) · [Diseño e instrucciones](https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/tree/master/research/album-memory)

## ¿La memoria adaptativa justifica su costo?

**Pregunta:** ¿los pasos adicionales de recuperación y verificación mejoran el uso de la evidencia lo suficiente para justificar los recursos que consumen?

**Estado:** comparación ejecutada, con una revisión editorial cualitativa posterior. El verificador en línea puede equivocarse; que acepte una respuesta no demuestra de forma independiente que sea correcta. Hay un paquete de revisión humana a ciegas, pero no se reporta ninguna valoración humana completada.

El estudio sigue las trayectorias completas además del contexto final. Incluye fallas de atribución y un problema de cronología en una pregunta de referencia. Esas limitaciones importan al interpretar los promedios por política.

[Lee la Parte II](/es/post/2026-09-11-memory-is-not-context/) · [Descarga los materiales](/examples/album-memory-v2-study.zip) · [Examina el paquete de revisión a ciegas (en inglés)](/examples/album-memory-v2/human-review.html) · [Medias guardadas por política](/examples/album-memory-v2/policy_means.csv) · [Instrucciones](https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/tree/master/research/album-memory-v2)

El paquete de revisión funciona localmente en el navegador y te permite descargar tus valoraciones. No me las envía. Los experimentos de enrutamiento y presupuesto propuestos para la Parte III no se han ejecutado.

## ¿Qué cambia entre el principio y el final de una canción de Maná?

**Pregunta:** ¿cambia algo con regularidad entre el principio y el final de una letra, y qué medidas de texto alcanzan a verlo?

**Estado:** 94 canciones de ocho discos de estudio (1990–2015), 35 para encontrar el patrón y 59 para probarlo con hipótesis escritas antes de medirlas. Se comparan con 256 canciones de otros 32 artistas y con fábulas, cartas, discursos y 297 biografías en español. Un programa anotó los verbos y dos modelos de lenguaje asignaron los temas, todavía sin anotación humana. El audio cubre cinco canciones de 1995. Las medidas nuevas usan modelos locales, sin llamadas de pago; la comparación entre letra y audio reutiliza embeddings de OpenAI de un estudio anterior.

En promedio, los verbos en pasado bajan del 27 % al 9 % entre el principio y el final. Casi dos de cada tres canciones no abren en pasado, y la baja se ve también en el pop y en las biografías. Las órdenes, los ruegos y los futuros suben en los discos de 1990 a 2006 y no en los de 2011 y 2015, un corte que se eligió después de ver los datos. En las 59 de prueba, la mayor parte del cambio está en los cuatro últimos versos distintos. Los archivos públicos contienen medidas, títulos y palabras sueltas; no se publican letras.

[Lee el estudio](/es/post/2026-12-29-mana-first-tell-then-ask/) · [Medidas por canción (CSV)](/research/mana-tell-ask/songs.csv) · [Principio y final de cada clase de texto (JSON)](/research/mana-tell-ask/profiles.json) · [Las dos redes (JSON)](/research/mana-tell-ask/networks.json) · [Código, hipótesis y resultados](https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/tree/master/research/mana-tell-ask)

## ¿Qué miden los embeddings cuando una canción deja de repetirse?

**Pregunta:** a lo largo de 25 años de Queens of the Stone Age, ¿qué captan realmente las representaciones vectoriales de las letras, y pueden decir si una canción avanza hacia algo?

**Estado:** estudio exploratorio del catálogo de ocho discos de estudio (1998–2023), 88 letras cortadas en 513 bloques de seis líneas (dos lectores automáticos, κ = 0,34 para «tiene arco»; seis representaciones del texto; embeddings de OpenAI en cuatro dimensiones; ejes direccionales escritos después de leer las canciones, y correcciones Benjamini–Hochberg por familia y sobre las 116 pruebas principales). Solo letras; todavía sin anotación humana. Cargos originales de proveedores: USD 3,61; todas las corridas locales USD 0,00.

El resultado más firme del catálogo es también el más simple: la proporción de líneas repetidas en una letra típica baja del 35 % en el primer disco al 17 % en el último, y se sostiene cuando se comparan discos y no canciones. La novedad sube en las seis representaciones, y en cinco la recurrencia baja más de lo que daría el azar. Al corregir juntas las 116 pruebas principales, cada una resiste en cuatro, y al descontar las líneas repetidas queda alrededor de la mitad de la subida de la novedad, o menos. Depende además de un corte fino: en las cuatro representaciones que se volvieron a probar se mantiene con bloques de tres o cuatro líneas, y con ocho o más desaparece. La deriva original es simétrica ante la inversión del orden y no puede probar dirección ni con un modelo perfecto. Con un eje propio para cada canción, solo «Fortress» resiste la corrección, por muy poco (q = 0,0496), y ese eje se escribió después de leerla. Los archivos públicos contienen identificadores, métricas derivadas, etiquetas y coordenadas de baja dimensión; no se publican letras ni respuestas crudas de proveedores.

[Lee el estudio](/es/post/2026-11-03-qotsa-from-loop-to-arc/) · [Arcos por álbum y controles (JSON)](/research/qotsa-evolution/arc-development.json) · [Trayectorias de las estrofas (JSON)](/research/qotsa-evolution/arc-trajectories.json) · [Series de tiempo de los temas (JSON)](/research/qotsa-evolution/topics-timeline.json) · [Ejes direccionales y FDR (JSON)](/research/qotsa-evolution/directional-axis-and-fdr.json) · [Sensibilidad al corte (JSON)](/research/qotsa-evolution/cut-sensitivity.json) · [Hasta dónde aguanta cada resultado (JSON)](/research/qotsa-evolution/robustness-checks.json) · [Métodos](https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/blob/master/research/qotsa-evolution/metodos.es.md)

## ¿Dos consultas opuestas reciben la misma respuesta?

**Pregunta:** cuando dos frases tienen las mismas palabras y solo cambia la relación entre ellas, ¿puede distinguirlas un modelo de embeddings o un reranker?

**Estado:** prueba sintética en inglés, con 210 pares de frases (70 de orden, 70 de papeles y 70 de condición) y 840 comparaciones, en cuatro bi-encoders locales, dos rerankers cross-encoder locales y sondas post hoc sobre vectores congelados. Los pares los escribió un modelo de lenguaje, un modelo auditor de otra familia confirmó 70 y ninguna persona los ha validado todavía. Los modelos de OpenAI no se probaron. Todo corrió localmente, a USD 0,00.

En los 210 pares, los cuatro modelos de embeddings eligen la misma frase para las cuatro consultas de un par en entre 71 y 166 de ellos, cuando una moneda lo haría en unos 26; ese recuento se hizo después de ver los resultados. En los 70 confirmados (solapamiento léxico y posición superficial en 0,500) puntúan entre 0,571 y 0,732 y ninguno le gana al azar en el orden, `BAAI/bge-reranker-v2-m3` llega a 0,932 y `ms-marco-MiniLM-L-6-v2` queda en 0,561; en los 210, son de 0,538 a 0,671, 0,826 y 0,556. Cuando la consulta cuenta las cosas en el orden de la frase falsa, tres de los cuatro modelos de embeddings pierden entre 25 y 49 puntos en los 70 pares y entre 16 y 29 en los 210.

[Lee el ensayo](/es/post/2026-12-29-two-opposite-queries-one-answer/) · [Resultados (JSON)](/research/qotsa-evolution/relational-benchmark-results.json) · [Todos los puntajes (CSV)](/research/qotsa-evolution/relational-benchmark-results-scores.csv) · [Sondas post hoc de embeddings (JSON)](/research/qotsa-evolution/relational-probe-results.json) · [Código, para correrlo con tu modelo](https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/tree/master/research/qotsa-evolution/synthetic-relational-benchmark)

## Cuando vuelve un motivo, ¿vuelve su significado?

**Pregunta:** ¿podemos distinguir un eco semántico, una postura que persiste y una idea que otra voz discute?, ¿y un flujo de RAG le entrega al modelo los pasajes que una interpretación necesita?

**Estado:** ocho casos exploratorios de retorno en cuatro álbumes seleccionados (54 pistas, 53 con letra). Los casos se eligieron después de unas primeras lecturas para comparar mecanismos distintos; su distribución describe esa selección, no la frecuencia de cada mecanismo. Lectores separados de OpenAI y Anthropic; sin audio y sin valoraciones humanas.

[Lee el estudio](/es/post/2026-10-16-when-a-motif-returns-embeddings-rag/) · [Explora los ocho retornos (en inglés)](/research/motif-arcs/returns.html) · [Convergencia, divergencia y controles con frases (en inglés)](/research/motif-arcs/convergence.html)

## ¿Cómo cambiaron las canciones sobre el miedo?

**Pregunta:** en las canciones que hablan de miedo, ¿a qué se teme, quién lo siente, cómo responde la canción y qué protege?

**Estado:** muestra intencional de 120 canciones de 1980 a 2026, 12 en inglés y 12 en español por período; 56 tienen miedo explícito o implícito. Dos lecturas anonimizadas de cada canción, hechas por un modelo de lenguaje, y un análisis con embeddings de los pasajes que esas lecturas marcaron y ponderaron. Solo letras, con corte el 11 de octubre de 2026. Los porcentajes describen esta muestra, no toda la música popular.

[Lee el estudio](/es/post/2026-10-11-fear-songs-embeddings/) · [Cómo se les preguntó a los embeddings](/es/post/2026-12-29-ask-the-embedding-before-the-map/) · [Explorador: las 56 canciones y sus arcos](/research/fear-lyrics/story/explorador.html) · [Descarga el código y los resultados públicos](/examples/fear-lyrics-study.zip)

## ¿Qué puede entender la estadística por suerte?

**Pregunta:** ¿cómo deberían influir la clase de referencia, la selección y la unidad de muestreo en lo que concluimos de un resultado favorable, incluida una evaluación de IA?

**Estado:** serie metodológica en tres partes. Incluye lectura de fuentes primarias, cálculos exactos de probabilidad, un reanálisis descriptivo de los conteos públicos de admisión de Berkeley y demostraciones sintéticas. La evaluación factorial de políticas de agentes que se propone no se ha ejecutado; no se afirma ningún benchmark con modelos alojados ni validación humana.

[Parte 1: clases de referencia](/es/post/statistical-luck-reference/) · [Parte 2: ganadores y selección](/es/post/statistical-luck-winners/) · [Parte 3: la suerte en la evaluación de IA](/es/post/statistical-luck-ai-evaluation/) · [Descarga el código y los resultados](/examples/luck-study.zip)

## ¿Qué pasa cuando una letra cambia de idioma?

**Pregunta:** ¿coinciden las similitudes de embeddings con umbral y un modelo juez sobre la continuidad en letras multilingües?

**Estado:** análisis exploratorio de un álbum, revisado el 1 de enero de 2027. Sin contar los 44 pares de líneas idénticas, cuatro de los cinco modelos de embeddings siguen marcando más rupturas donde cambia el idioma; E5 no. Un modelo juez también marca más ahí. El recuento se hizo con los vectores guardados: no se volvió a llamar a ningún modelo y ningún lector humano ha revisado al juez. Las tablas enlazadas cuentan los 382 pares.

[Lee el estudio de Aquamosh](/es/post/2026-05-20-aquamosh-quadrilingual-anatomy/) · [Tabla agregada entre modelos](/examples/editorial-review-2026/cross_model_invariance.csv) · [Tabla de comparación con el juez](/examples/editorial-review-2026/llm_judge_stratified.csv)

## ¿Qué disco sostiene más una idea, según la similitud?

**Pregunta:** ¿cuántos versos seguidos se parecen en *Abbey Road* y en *The Dark Side of the Moon*, y qué canciones deciden la respuesta?

**Estado:** medido desde cero el 1 de enero de 2027 con dos modelos locales y un protocolo escrito antes. Con todas las líneas la media es mayor en *Abbey Road*; sin las repetidas, en *The Dark Side of the Moon*; sin *Eclipse*, otra vez en *Abbey Road*. Entre canciones, la diferencia no se distingue del azar. Las cifras de 2026 quedan como historia, y su conclusión sigue retirada.

[Lee el ensayo](/es/post/2026-02-10-attention-windows-beatles-floyd/) · [Código y resultados](https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/tree/master/research/attention-windows) · [Registro de correcciones](/es/research-notes/)

## ¿Las letras de los Beatles guardan una huella de su álbum?

**Pregunta:** ¿las canciones de un mismo disco se parecen más de lo que daría el azar?

**Estado:** 58 canciones de cuatro álbumes, solo letras. En enero de 2027 un agente de IA repitió la prueba por álbum con los vectores guardados, 20.000 repartos al azar y tres modelos de embeddings. La huella es clara en dos y dudosa en el tercero.

[Lee el ensayo](/es/post/2026-06-16-beatles-lyrical-evolution/) · [Código, vectores y resultados, sin letras](https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/tree/master/tidytuesday/beatles-evolution-analysis)

## ¿Qué pasajes junta un mapa de novelas navideñas?

**Pregunta:** ¿qué fragmentos de autores distintos quedan más cerca, y por qué?

**Estado:** ejercicio de enero de 2026 con novelas en inglés de dominio público. En enero de 2027 un agente de IA reconstruyó los 1.867 fragmentos y leyó seis. El par más cercano son dos listas de precios de editorial.

[Lee el ensayo](/es/post/2026-01-07-literary_mapping/) · [Script y datos de los gráficos](https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/tree/master/research/literary-mapping)

## ¿Por qué el mismo modelo se equivocaba cinco veces más en la API?

**Pregunta:** ¿qué se rompe entre un notebook que funciona y un servicio que responde, y qué prueba lo habría avisado?

**Estado:** proyecto educativo con los precios de vivienda de California del capítulo 2 del libro de Aurélien Géron; no son datos de un cliente. En febrero de 2026 la API preparaba los datos de otra forma que el entrenamiento, y el error medio del mismo modelo era del 107,01 %, frente al 20,40 % con la preparación correcta. Ya está corregido, con una prueba de paridad que lo vigila. El código está en la rama `cap2-end_to_end`; la rama principal solo tiene la presentación.

[Lee la serie desde la Parte 1](/es/post/anatomia-pipeline-mlops-parte-1/) · [El error, en la Parte 3](/es/post/anatomia-pipeline-mlops-parte-3/) · [Código del pipeline](https://github.com/carlosjimenez88M/mlops-hand-on-ML-and-pytorch/tree/cap2-end_to_end/cap2-end_to_end) · [La prueba de paridad](https://github.com/carlosjimenez88M/mlops-hand-on-ML-and-pytorch/blob/cap2-end_to_end/cap2-end_to_end/api/tests/test_serving_parity.py) · [La corrección](https://github.com/carlosjimenez88M/mlops-hand-on-ML-and-pytorch/pull/1)

## ¿Cómo debería llegar a producción un cambio de prompt?

**Pregunta:** ¿qué evidencia debería haber entre un prompt modificado y su publicación?

**Estado:** recorrido educativo con documentación de soporte sintética. Propone un flujo de trabajo de ingeniería; no reporta resultados de clientes ni mejoras medidas en producción.

[Lee el recorrido con MLflow](/es/post/2026-09-08-mlflow-prompt-engineering/) · [Revisa el código de ejemplo](/examples/mlflow_prompt_workflow.py)

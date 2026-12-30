---
title: "Métodos y correcciones"
description: "Criterios de evidencia, limitaciones y un registro fechado de correcciones de The Probability Engine."
layout: "page"
hideMeta: true
ShowToc: false
---

Esta publicación reúne interpretación y experimentos. Una lectura musical es un argumento que hay que sostener; el puntaje de un modelo es una medición cuyo significado hay que comprobar. Esta página deja registro de cómo leer la evidencia y de dónde han cambiado las afirmaciones publicadas.

## Cómo leer la evidencia

- **Resultado medido:** identifica el corpus, la configuración, la comparación y la salida guardada. Repetir las corridas de un modelo no crea nuevos álbumes ni preguntas independientes.
- **Juicio de un modelo:** un modelo juez aporta otra valoración que también puede equivocarse. Coincidir con él no es validación humana.
- **Interpretación:** una explicación sobre la narrativa, la emoción o la intención debe poder distinguirse de la representación numérica con la que se exploró.
- **Alcance:** un análisis basado en letras no observa la armonía, el timbre, la interpretación ni lo que ocurre en la mente de quien escucha. Un corpus pequeño y seleccionado no puede establecer una limitación universal de una arquitectura.
- **Reproducción:** revisar un resultado guardado, recalcular sus agregados y volver a ejecutar el modelo son acciones distintas. Las instrucciones de cada experimento indican cuál es posible y cuándo hay costos de API.

El [índice de experimentos](/es/experiments/) enlaza los materiales disponibles y el estado actual de la evidencia. Cuando una afirmación numérica no se puede conciliar con sus artefactos, debe quedar sin resolver en lugar de presentarse como resultado.

## 29 de diciembre de 2026: Maná, el pasado se retira y la petición no siempre llega

El [artículo](/es/post/2026-12-29-mana-first-tell-then-ask/) se titulaba «Primero cuentan, después piden», y decía que el pasado abre la letra y la petición la cierra. Cuatro modelos de familias distintas lo revisaron, y sus críticas se comprobaron con los datos del estudio. Esa afirmación no aguanta entera, así que cambian el título, el resumen y la primera figura. Las cuentas están en [este JSON](https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/blob/master/research/mana-tell-ask/out/revision.json).

- **La petición no sube en todo el catálogo.** Sube en los seis discos de 1990 a 2006 y no en los de 2011 y 2015. El estudio ya tenía ese dato y el artículo no lo contaba. El corte se eligió después de ver los resultados, y ahora el artículo lo dice donde lo usa por primera vez.
- **El artículo contaba un promedio como si fuera cada canción.** El primer verso con verbo lo lleva en pasado solo en 34 de las 94, y en 42 de las 88 que se pueden comparar la parte de pasado es la misma al principio y al final.
- **La baja del pasado no es de Maná.** También está en el pop, y la regla escrita antes de comparar la atribuye a la balada. En el rock se había previsto y falló. Frente a las biografías de Wikipedia, lo que separa a las canciones es cuánto piden, y no que la petición crezca más en proporción.
- **Las p de la petición eran las más favorables.** Se publicaron a una cola y corregidas por seis predicciones. A dos colas, la subida en las 59 canciones de prueba pasa de 0,026 a 0,053, y con las 16 predicciones del estudio, a 0,21. La baja del pasado resiste en todos los casos.
- **Se retiran otras afirmaciones.** El bosque y la ruptura no piden lo mismo: entre 1990 y 1997 las canciones sociales anuncian y las de amor ordenan, y después esa diferencia desaparece. *El reloj cucú* alterna el ruego y el relato, y *Selva negra* solo termina con «dime qué pasó» al cantarse. La relación entre letra y acordes sin las variantes del estribillo no es firme. También sale la coincidencia de *Como un perro enloquecido*.
- **Se releyeron los verbos.** La revisión de 243 que citaba el artículo no incluía ninguno de los discos de 1990 a 1995. Un modelo releyó a ciegas los 915 del primer quinto y del último y cambió de clase el 2,5 %, sin que cambie el resultado. Ninguna persona los ha revisado todavía.

## 29 de diciembre de 2026: pipeline de MLOps, parte 2

La [Parte 2](/es/post/anatomia-pipeline-mlops-parte-2/) de la serie se reescribió después de una corrida nueva de los siete pasos. El proyecto ya no usa Weights & Biases, y el error de preprocesamiento del API está corregido. El MAPE del modelo ajustado es ahora 16,64 %, frente al 16,55 % de febrero. La cifra anterior salió de una búsqueda que elegía al ganador con los datos de test; la nueva usa validación cruzada con los datos de entrenamiento. El algoritmo todavía se elige con los datos de test, así que la cifra nueva sigue siendo algo optimista. Las Partes 1 y 3 conservan los resultados de febrero, con una nota.

## 29 de diciembre de 2026: Queens of the Stone Age, cuánto aguanta cada resultado

El [artículo](/es/post/2026-11-03-qotsa-from-loop-to-arc/) se revisó por segunda vez el mismo día para comprobar cuánto aguanta cada conclusión. Las comprobaciones están en [este JSON](/research/qotsa-evolution/robustness-checks.json).

- **El resultado más firme se ve contando.** El artículo decía que la subida de la novedad resiste la corrección en las seis representaciones. Es así entre sus 18 pruebas. Al corregir juntas las 116 principales resiste en cuatro, igual que la caída de la recurrencia. Si se descuentan las líneas repetidas queda alrededor de la mitad de la subida, o menos, y si se comparan discos y no canciones se distingue del azar en dos de las seis, aun sin corregir. La proporción de líneas repetidas sí aguanta esa comparación. Baja del 35 % al 17 % entre el primer disco y el último, y del 35 % al 21 % entre los tres primeros y los tres últimos.
- **Se retira otra afirmación.** El artículo decía que el oído de su autor parecía haber acertado con «Fortress». El eje que mostraba ese avance se escribió después de leer la canción y repite esa lectura. El valor q publicado, 0,042, salía de 2.000 ordenaciones al azar; con todas es 0,0496, y quitar una sola estrofa lo pone por encima de 0,05 en ocho casos de nueve. Además, cuatro de las doce pruebas de control no podían dar una falsa alarma.
- **La prueba de frases empieza por los 70 pares que confirmó el auditor.** Así lo pide su protocolo, y el artículo ponía delante los 210. En los 70, los cuatro modelos de embeddings sacan entre 0,571 y 0,732, y el reranker de BGE, 0,932. Son 51 pares de papeles, 14 de orden y 5 de condición, y ninguno causal. El artículo tampoco decía que `e5-large` usó una instrucción escrita para esta prueba. Con otras dos, o sin ninguna, su puntaje apenas cambia.
- **Otras correcciones.** El artículo ya no saca ninguna conclusión de que el modelo pequeño de OpenAI acierte nueve de los doce tríos de frases y el grande siete, porque la diferencia sale de dos tríos, con márgenes de menos de 0,002. En dos de los tres ejes del catálogo, las letras con arco avanzan menos que las demás en los cuatro modelos, al revés de lo previsto, aunque solo una de esas ocho diferencias resiste la corrección. Las dos canciones que ponía como ejemplo de un remedio que falla no las había marcado así ninguno de los dos lectores. Y en el historial del repositorio ningún diseño aparece antes que sus resultados, de modo que no puede probar que se fijaran antes.

## 29 de diciembre de 2026: Queens of the Stone Age, cómo se cortaron las letras

El [artículo](/es/post/2026-11-03-qotsa-from-loop-to-arc/) se reescribió. Hasta ahora decía que las letras se habían partido en sus líneas en blanco. El código las corta cada seis líneas, y solo 22 de los 513 bloques coinciden con una estrofa de la transcripción. Por eso la comparación entre los discos tempranos y los tardíos se repitió con otros trece cortes, en cuatro de las seis representaciones; las dos de OpenAI no se volvieron a probar. Los resultados están en [este JSON](/research/qotsa-evolution/cut-sensitivity.json).

- **Lo que miden los vectores depende del corte.** La novedad sube y la recurrencia baja con bloques de tres o cuatro líneas, y con menos fuerza con las estrofas de la transcripción. Con cinco o siete líneas la mayoría de las pruebas ya no resiste la corrección, y con ocho no la resiste ninguna. De los seis puntos en que puede empezar un corte de seis líneas, el publicado es el más favorable. La proporción de líneas repetidas, que no necesita cortes, baja del 35 % en los tres primeros discos al 21 % en los tres últimos.
- **Se retira una afirmación.** El artículo decía que en todas las épocas las estrofas vecinas se parecen más que las lejanas. Es así con los bloques de seis líneas. Con las estrofas de la transcripción, la letra mediana queda cerca de lo que daría el azar o por debajo.
- **Otras correcciones.** A los ejes semánticos se los llamaba prerregistrados, y nunca se registraron. El conjunto principal del protocolo de la prueba de frases eran los 70 pares que confirmó el modelo auditor, y el artículo los presentaba como una comprobación aparte. También atribuía a las promesas y las ofertas la división entre «se mantiene» y «se intenta», y solo 5 de esos 16 desacuerdos tratan de una. La mejor sonda suma 0,024, y no 0,023, y `e5-large` obtiene 0,732 en los 70 pares, y no 0,729.

## 29 de diciembre de 2026: cotejo de las versiones en español y en inglés

Se leyó cada par de páginas lado a lado, salvo la Parte 2 de la serie de MLOps, y las cifras dudosas se cotejaron con los datos guardados. No se repitió ningún experimento. Casi todos los cambios ponen de acuerdo una traducción con la otra. Estos corrigen algo que decían las dos versiones:

- **Queens of the Stone Age.** El [artículo](/es/post/2026-11-03-qotsa-from-loop-to-arc/) se había revisado este mes sin dejar una entrada aquí. Su primera versión decía que ningún embedding probado detecta quién le hace qué a quién, en qué orden o bajo qué condición. La medida de deriva que sostenía parte de esa afirmación da el mismo puntaje a una canción y a su inversa, así que no podía probar dirección. Una prueba directa con 210 ítems sintéticos encontró una capacidad desigual, no ausente. Esta vez se corrigieron varias cifras con los archivos publicados: la cota de dos grupos de valores q es 0,025, y no 0,023 y 0,017; `e5-large` obtiene 0,864 en `if`/`then`, y no 0,871, que era solo la mitad de la prueba; y dos rangos de valores p y dos medianas estaban mal. Ningún resultado cambia de lado.
- **Canciones sobre el miedo.** El [artículo](/es/post/2026-10-11-fear-songs-embeddings/) no decía que también cuenta un miedo que se nombra solo para negarlo. Pasa en cuatro de las 56 canciones, según las dos lecturas. Una de ellas, *Algo tú*, se describía como si el miedo se sintiera. También decía que una sola lectura ubica dentro de uno mismo la amenaza de *Hurt*. La ubican ahí las dos; lo que una de ellas duda es que haya miedo.
- **Pipeline de MLOps.** La [Parte 3](/es/post/anatomia-pipeline-mlops-parte-3/) decía que el ganador de enero se quedó en un archivo y que el sweep tomaba el algoritmo de la configuración. Ese archivo no existió hasta febrero, y el sweep de enero siempre ajustaba un random forest.

## 29 de diciembre de 2026: revisión editorial de los posts

Se reescribieron veinticinco artículos, en español y en inglés. No se repitió ningún experimento. Solo se recalcularon resultados de los dos estudios de memoria de álbumes, con sus registros guardados: las cuentas de evidencia y, en el segundo, el desglose por distancia entre canciones. Al cotejar los textos con los archivos de datos y con el código aparecieron afirmaciones equivocadas o que iban más lejos que la evidencia. Estas correcciones cambian la lectura de un resultado:

- **Letras de los Beatles.** El [artículo](/es/post/2026-06-16-beatles-lyrical-evolution/) llamaba confirmatoria a su prueba, con una predicción fijada de antemano. La pregunta tomó su forma después de una primera mirada a los tópicos y a las distancias. También decía que el vocabulario se enriquecía con cada álbum. Suben dos proporciones, pero la cantidad de palabras distintas baja en el último.
- **Canciones sobre el miedo.** El [artículo](/es/post/2026-10-11-fear-songs-embeddings/) decía que la medición con embeddings nunca ve las lecturas. No se le dice dónde ubican la amenaza, pero son las lecturas las que eligen y ponderan los pasajes que mide. También decía que las canciones en español enfrentan el miedo más a menudo en todas las décadas. Es así si decidirse a actuar cuenta como enfrentar. Si se cuenta solo enfrentar, desde 2000 la diferencia ya no está.
- **Motivos que vuelven.** El [artículo](/es/post/2026-10-16-when-a-motif-returns-embeddings-rag/) llamaba dirigidas a las dos pasadas sobre los ocho regresos. Solo la segunda fijó el par de pasajes que había que comparar.
- **Memoria de álbumes, primer estudio.** En seis de las doce preguntas del [artículo](/es/post/2026-09-11-langgraph-mlflow-album-memory/), la respuesta de referencia describía una canción y daba el ID de la anterior. Con esos ID corregidos, el recall de evidencia designada pasa de 25,0 % a 16,7 % con las tres recientes, de 65,3 % a 63,9 % con la selectiva de seis y de 5,6 % a 12,5 % con el resumen. Con el archivo completo sigue en 54,2 %, y el orden de las cuatro es el mismo. Tres de las seis son discutibles, y el artículo dice por qué; una versión anterior de esta entrada había dejado esos ID como estaban. Las siete respuestas del resumen que, según el texto, citaban identificadores no disponibles habían copiado etiquetas de una ficha. El juez, además, le dio cobertura completa a seis abstenciones, así que el 2,86 del resumen está inflado; las notas del juez son las registradas y no se recalcularon.
- **Memoria de álbumes, segundo estudio.** Seis de las 20 preguntas positivas del [artículo](/es/post/2026-09-11-memory-is-not-context/) tienen el mismo problema, siete ID en total. El verificador nunca vio las referencias, así que las respuestas aceptadas y los tokens quedan como se publicaron. Lo que cambia es cuánta de la evidencia designada recuperó y citó cada política: con el contexto completo, las respuestas citan el 61,4 %, y la tabla decía 68,2 %. Esa baja viene de tres preguntas que también encajan con la canción del ID original, y el artículo lo explica. El artículo también decía que otro modelo había puesto a prueba las preguntas sin respaldo. Fue el mismo que las escribió, `gpt-4.1-mini`, en otra llamada.
- **Cuatro pruebas para un retriever.** El [artículo](/es/post/2026-12-22-four-tests-before-trusting-a-retriever/) decía que cuatro encoders locales perdían de 16 a 29 puntos cuando la paráfrasis invertía el orden. Fueron tres, y el cuarto perdió cerca de uno. Llamaba estrofas a las 513 unidades del catálogo; son bloques de seis líneas que no respetan las estrofas. También decía que un modelo describió acciones que no están en la letra. Esa descripción se la dieron, y él la marcó como respaldada.
- **Aprendizaje estadístico.** El [artículo](/es/post/2026-03-12-statistical-learning-foundations/) decía que la comparación ingenua equivale al efecto promedio en los tratados solo cuando el tratamiento es independiente de los resultados potenciales. Esa condición es suficiente, no necesaria.
- **Pipeline de MLOps.** La [Parte 1](/es/post/anatomia-pipeline-mlops-parte-1/) decía que el paso que ajusta el modelo lo toma de una línea fija de la configuración. Desde febrero de 2026 toma al ganador de la comparación, y esa línea solo queda de respaldo. La [Parte 2](/es/post/anatomia-pipeline-mlops-parte-2/) decía que tres comprobaciones confirman que el entrenamiento dejó sus archivos. Dos de esos archivos ya están en el repositorio, así que esas dos pasan siempre.
- **Cifras de costo y adopción.** Los 150 millones de dólares del [artículo sobre hardware](/es/post/2026-04-05-ai-architecture-training-inference/) son el cómputo de toda la serie GPT-4, no solo de GPT-4. El 92 % del [artículo sobre TensorFlow](/es/post/tensorflow/) es la parte de PyTorch entre los modelos de Hugging Face que están en uno solo de los dos frameworks.

Las guías de Raspberry Pi y de MLflow también corrigen detalles de configuración, cada una en su propio texto.

La entrada del 27 de septiembre sobre las ventanas de atención dejaba dos pares de medias sin conciliar. El artículo ya identifica los dos: 0,57 y 0,25 son de `text-embedding-ada-002`, de OpenAI, con un umbral de 0,85; 0,412 y 0,053, de `text-embedding-004`, de Gemini, con uno de 0,70. La conclusión retirada sigue retirada.

## 22 de diciembre de 2026: arquitectura de IA, entrenamiento e inferencia

El [artículo](/es/post/2026-04-05-ai-architecture-training-inference/) presentaba como hechos las cifras de la migración de Midjourney a TPU y decía que el caso «zanjó el debate». Esas cifras vienen de reportes de prensa, atribuidos primero a The Information, y ni Midjourney ni Google las han confirmado. El artículo ahora las atribuye como reportadas y retira los detalles que no se pudieron rastrear hasta una fuente primaria: una recuperación de la inversión en 11 días, cero tiempo de inactividad, una mejora de 4,7× en precio-rendimiento y una reducción de energía del 67 %. La afirmación sobre el precio de alquiler de las H100 ahora cita sus fuentes y señala el repunte parcial de las tarifas a finales de 2025 y comienzos de 2026. Los montos en dólares de esa página ya no se muestran como fórmulas matemáticas.

## 5 de octubre de 2026: una explicación estadística de la suerte

El [primer ensayo, ampliado](/es/post/statistical-luck-reference/), nombra el problema de la clase de referencia, distingue la fragilidad modal de la rareza probabilística y ubica el desacuerdo entre las explicaciones de la suerte basadas en la modalidad y las basadas en el control. Añade un reanálisis descriptivo de la tabla pública de admisiones de Berkeley: cambiar la composición declarada de los departamentos cambia la comparación de −14,16 a +4,26 puntos porcentuales (mujeres menos hombres). Es un cambio de estimando, no una estimación causal de la discriminación ni de la suerte.

La serie ahora especifica el diseño de lotes repetidos que hace falta para estimar la heterogeneidad del entorno, y distingue la fiabilidad en la población de la atribución del logro de una persona. Los ensayos posteriores añaden las interpretaciones de pass@k con un conjunto finito y con intentos nuevos, la exposición a los benchmarks y la selección adaptativa, y una propuesta de evaluación factorial de políticas de agentes con una repetición válida del entorno. El protocolo de agentes propuesto no se ha ejecutado; no se afirma ningún resultado con modelos alojados ni validación humana.

El paquete del estudio contiene el alcance de la lectura de fuentes, las doce filas agregadas públicas, los cálculos exactos y el registro actualizado de la revisión crítica. Las URL públicas ya no llevan la fecha como prefijo; las originales redirigen a los mismos ensayos. El primer boletín se envió antes de esta ampliación. Su edición archivada en línea se puede corregir; los mensajes ya entregados a los suscriptores conservan su contenido original. No se envió un segundo correo por esta revisión.

## 27 de septiembre de 2026: ventanas de atención

El [artículo revisado](/es/post/2026-02-10-attention-windows-beatles-floyd/) (ahora titulado «El umbral pone el número») reemplaza la afirmación del título sobre la carga cognitiva por una pregunta sobre la similitud de embeddings. Retira las afirmaciones de imposibilidad estructural, de falla universal de los embeddings y de efectos en sistemas comerciales de recomendación, que no se probaron.

El artículo anterior reconocía que un borrador previo contenía cifras inventadas y afirmaba que se habían reemplazado. Ese reconocimiento se conserva aquí y en el artículo; esta revisión no reconstruye de forma independiente la historia de ese borrador.

Una inspección directa del archivo existente `attention_windows_results.csv` encontró medias de aproximadamente 0,412 en 403 filas de The Beatles y 0,053 en 208 filas de Pink Floyd. El titular anterior reportaba 0,57 y 0,25. La exportación no tiene suficientes metadatos de la corrida para atribuir esa diferencia a un umbral o una versión en particular. Por eso la inferencia principal anterior queda retirada hasta conciliar las cifras. Esta inspección del archivo no es un experimento nuevo con embeddings ni una réplica científica.

El artículo revisado enlaza un resumen con el SHA-256 del archivo inspeccionado y el cálculo. Siguen pendientes las corridas de los modelos, la evaluación humana y un análisis inferencial conciliado.

## 27 de septiembre de 2026: Aquamosh

El [artículo revisado](/es/post/2026-05-20-aquamosh-quadrilingual-anatomy/) limita la afirmación a asociaciones en el álbum y las configuraciones estudiadas. Conserva las tasas descriptivas de ruptura de las exportaciones existentes e identifica al juez de la comparación como GPT-4o-mini, no como una referencia equivalente a un ser humano.

La revisión retira las afirmaciones de que los resultados refutan la hipótesis distribucional, establecen una imposibilidad arquitectónica o cuantifican fallas en Spotify, en moderación o en sistemas de soporte. Esos sistemas no se probaron. Las correlaciones no significativas de la extensión de audio ya no se interpretan como prueba de independencia ni de la intención de los productores.

Las tablas agregadas se cotejaron con los archivos existentes y se empaquetaron con hashes para que se puedan revisar. No se volvieron a ejecutar los embeddings ni las llamadas al juez, y no se recogieron nuevas valoraciones humanas. Los análisis extensos anteriores permanecen en el historial del repositorio; son registros históricos, no la interpretación actual.

## Sugiere una corrección

[Envía una corrección por correo](mailto:danieljimenez88m@gmail.com?subject=Research%20correction) con el artículo, la afirmación o la cifra, y la evidencia que quieres que examine. Distingue, por favor, una falla de reproducción de una interpretación distinta; ambas pueden ser útiles, pero requieren comprobaciones diferentes.

---
author: Carlos Daniel Jiménez
date: 2026-09-11T00:00:00-05:00
lastmod: 2027-01-01
title: "Trece llamadas al modelo para una pregunta sobre Papa Roach"
description: "La memoria adaptativa y una búsqueda simple por embeddings empataron: un modelo aceptó 18 de 20. La memoria gastó 3,8 veces los tokens, y hubo errores en ambas."
categories: ["Engineering", "Music Analysis"]
tags: ["LangGraph", "mlflow", "memory", "evaluation", "narrative", "context-engineering"]
draft: false
images: ["/img/social/memory-is-not-context.png"]
socialImageAlt: "Trece llamadas al modelo para una pregunta sobre Papa Roach"
gist:
  holds: "La memoria adaptativa y una búsqueda simple por embeddings empataron en 18 de 20 respuestas aceptadas. En promedio, la memoria gastó 3,8 veces los tokens por pregunta."
  fails: "Que el 90 % de las respuestas de cualquiera de las dos sea correcto. El modelo que las calificó dejó pasar errores de ambas."
  who: "Las fichas, las preguntas, las respuestas y los veredictos son de modelos, y un asistente de IA revisó 72 respuestas. Ninguna persona las ha valorado."
readerGuide:
  summary: "Una memoria adaptativa y una simple búsqueda por embeddings empataron en 18 de 20 respuestas aceptadas, pero la primera consumió, en promedio, unas 3,8 veces los tokens de la segunda. El modelo que las calificaba dejó pasar errores de las dos, así que el empate dice menos de lo que parece."
  scope: "Cuatro álbumes, 24 preguntas y una sola ejecución por pregunta y configuración. Las fichas, las preguntas y los veredictos los produjeron modelos. «Aceptada» no quiere decir correcta, y todavía no hay valoraciones humanas."
  resources:
    - label: "Descargar los materiales del estudio"
      url: "/examples/album-memory-v2-study.zip"
    - label: "Índice de experimentos"
      url: "/es/experiments/"
---

Un agente contestó una pregunta sobre *Infest*, de Papa Roach, con 2.326 tokens de memoria en su contexto final. Para llegar a esa respuesta hizo trece llamadas a modelos y gastó 19.831 tokens de entrada y salida, los trozos de palabra que un modelo lee y escribe y por los que se cobra. El modelo que verificaba las respuestas la aceptó, aunque una de sus afirmaciones le atribuía a la primera canción del disco evidencia de la cuarta. En ese último prompt no se nota el gasto, y en el puntaje no se nota el error.

En la [Parte I](/es/post/2026-09-11-langgraph-mlflow-album-memory/) examiné cuánta evidencia sobre un álbum sobrevive con distintas políticas de memoria. Quedaba otra pregunta. Si al agente se le da también un mapa de relaciones entre canciones, y permiso para ampliar su contexto cuando no le alcanza, ¿mejora lo suficiente como para pagar el trabajo adicional? A juzgar por las respuestas aceptadas, no: empató con una búsqueda por embeddings, que convierte cada texto en una lista de números y trae los más cercanos, y esa búsqueda gastaba, en promedio, poco más de la cuarta parte.

## El mismo puntaje con 3,8 veces los tokens

Cada configuración contestó las mismas 24 preguntas: 20 positivas y cuatro con una premisa que las fuentes no establecen, donde lo correcto es abstenerse.

| Política | Respuestas positivas aceptadas | Media de tokens de trayectoria |
| --- | ---: | ---: |
| Fichas de origen completas | 15/20 · 75 % | 2.890 |
| Recuperación por embeddings · tope de 1.200 tokens | 16/20 · 80 % | 2.249 |
| Recuperación por embeddings · tope de 1.600 tokens | 18/20 · 90 % | 2.713 |
| Memoria relacional adaptativa · umbral 3 | 18/20 · 90 % | 10.336 |

La última columna es el promedio, en las 24 preguntas, de los tokens de todas las llamadas que hubo detrás de una respuesta: decidir si la evidencia alcanza, generar y verificar. «Aceptada» significa que la respuesta pasó por un modelo verificador y por una compuerta en código que revisa su estructura. Una respuesta puede pasar por ambos y estar mal, como la de *Infest*.

La memoria adaptativa llegó al mismo 18, y sus trayectorias gastaron en promedio unas **3,8 veces los tokens**. Y el empate la favorece. Los embeddings presentaban el examen una sola vez; la adaptativa, si el verificador la reprobaba, podía ampliar su contexto y volver a presentarlo ante el mismo profesor. Su 18 mide cuántas veces logró convencerlo con un número limitado de intentos.

Los embeddings también tuvieron su ventaja. El tope de 1.600 tokens se eligió después de ver los resultados de todos los presupuestos, así que es el mejor punto observado, no un óptimo validado. Tampoco hacía falta un embedding para llegar ahí: escoger fichas por las palabras que comparten con la pregunta (TF-IDF), con un tope de 2.400, también sacó 18 de 20, con un promedio de 2.892 tokens por trayectoria frente a 2.713.

{{< figure class="wide" link="/img/album-memory-v2/es/pareto-frontier.svg" src="/img/album-memory-v2/es/pareto-frontier.svg" alt="Respuestas aceptadas frente a los tokens medios por trayectoria en todas las configuraciones. Los embeddings con tope de 1.600 y la memoria adaptativa llegan a 18 de 20, los primeros con 2.713 tokens y la segunda con 10.336." caption="La gráfica describe lo que aceptó este verificador en una sola ejecución por pregunta. No mide qué respuestas interpretan bien un disco." >}}

## La apuesta era recordar cómo se relacionan las canciones

Mi interés en los arcos musicales y argumentales parte de algo que los sistemas de recuperación suelen aplanar: que un tema vuelva no quiere decir que avance. Dos canciones pueden hablar de la pérdida sin ser dos etapas de una recuperación, y una gratitud tardía puede convivir con el duelo. Una búsqueda por similitud puede traer las dos canciones, pero no dice qué hace una con la otra. La apuesta era guardar también eso.

El material son cuatro discos, *Californication*, *Infest*, *Abbey Road* y *De todas las flores*, en 56 unidades (*Tightrope* va separada de *Thrown Away*). Cada unidad tiene una ficha con tres afirmaciones parafraseadas y una dirección para cada una: `T04:C2` es la segunda afirmación de la cuarta canción. Son 168, las produjo un modelo en la Parte I y aquí no se validan contra las letras. Tampoco registran la armonía, el timbre ni las transiciones, que en *Abbey Road* pueden sostener la continuidad mientras las letras cambian de personaje, y las de Natalia Lafourcade parafrasean en inglés letras escritas en español, con la capa de interpretación que eso agrega. Un agente con el contexto completo tiene todas las fichas, que es bastante menos que tener el disco.

De esas fichas salió la memoria de relaciones, doce por álbum, construida antes que las preguntas. Cada relación une dos afirmaciones, dice de qué tipo es el vínculo (retorno, contraste, transformación o contrapunto) y lo explica con una advertencia. Es una hipótesis derivada de las fichas y no puede servir para confirmarlas.

{{< figure class="wide" link="/img/album-memory-v2/es/relation-memory.svg" src="/img/album-memory-v2/es/relation-memory.svg" alt="En cada uno de los cuatro álbumes, doce arcos unen pares de canciones, con un color por tipo: retorno, contraste, transformación o contrapunto." caption="La memoria de relaciones que se probó. Con doce relaciones por disco, puede faltar justo la que una pregunta necesita." >}}

Se comparó con opciones más simples: darle al agente todas las fichas, solo las tres últimas o el resumen progresivo de la Parte I, o escoger fichas por sus palabras (TF-IDF) o por similitud semántica (embeddings). El modelo que responde, las preguntas y las fichas eran los mismos para todas. Los métodos que escogen, incluido el que recupera relaciones junto con sus fichas, se probaron con topes de 400, 800, 1.200, 1.600 y 2.400 tokens. Las fichas entran enteras, y la explicación de una relación cuenta para el mismo tope que la evidencia. Las instrucciones y la pregunta van aparte.

La versión adaptativa empieza con 400 tokens. Un modelo califica de cero a cuatro si la evidencia parece suficiente. En la prueba principal, con un tres el agente ya responde; por debajo, el controlador sube al siguiente tope, y en el último, la memoria relacional completa, el agente responde sea cual sea la nota. El verificador revisa la respuesta, salvo que el agente se haya abstenido. Si la respuesta no se acepta, el controlador también sube, mientras quede un tope. Tiene un límite de rondas, pero ninguno de tokens acumulados.

Las preguntas son seis por álbum, una de cada tipo: canciones vecinas, canciones distantes, una transformación, una contradicción, tres canciones en orden y una premisa sin respaldo. Las escribió `gpt-4.1-mini`, junto con sus respuestas de referencia. En otra llamada, el mismo modelo buscó en todas las fichas algo que permitiera contestar las de premisa sin respaldo. A cada respuesta se le piden como máximo 90 palabras y cuatro afirmaciones, con la dirección exacta de sus fuentes. La rejilla principal suma 456 trayectorias y otros dos umbrales agregan 48, para un total de 504, pero siguen siendo **24 preguntas**, y cada combinación se ejecutó una sola vez. No se sabe cuánto cambiaría al repetirla.

(La separación entre indexar, recuperar y leer la tomo de [LongMemEval](https://arxiv.org/abs/2410.10813), sin su benchmark ni sus resultados. Aquí hizo falta separar además otra cosa: leer una fuente y defender una relación entre dos.)

## El último prompt escondía trece llamadas

Esta es la ejecución de *Infest* con la que empieza el post:

{{< figure class="wide" link="/img/album-memory-v2/mlflow-infest-trace.png" src="/img/album-memory-v2/mlflow-infest-trace.png" alt="Traza real de MLflow del caso adaptativo distante de Infest. Trece spans de modelos de chat aparecen en la línea de tiempo de la ejecución; el encabezado registra 19.831 tokens. La primera respuesta de suficiencia identifica que falta evidencia de la segunda mitad." caption="La ejecución original de Infest en MLflow 3.16.0, filtrada a sus trece llamadas a modelos de chat. La primera, seleccionada, explica por qué hay que ampliar la recuperación; el encabezado cuenta la traza completa. «Success» quiere decir que la ejecución terminó, no que su interpretación sea correcta." >}}

La primera llamada hizo bien su trabajo: notó que faltaba evidencia de la segunda mitad del disco y decidió no generar. En los topes siguientes el controlador generó, verificó y volvió a ampliar. Los 2.326 tokens del final son la memoria de la última vuelta. En ese número no están los contextos anteriores, las instrucciones repetidas, las decisiones de suficiencia, los intentos fallidos ni los veredictos.

Adaptarse también puede salir barato. Una pregunta del mismo tipo sobre *Californication* se resolvió con el primer tope, con 330 tokens de memoria y 2.305 de trayectoria. Pero la media de la política es de 10.336, muy lejos de ese camino corto.

{{< figure class="wide" link="/img/album-memory-v2/es/trajectory-economics.svg" src="/img/album-memory-v2/es/trajectory-economics.svg" alt="Tokens medios por trayectoria de cuatro políticas, divididos en juzgar la evidencia, escribir la respuesta y verificarla. Solo la memoria adaptativa tiene la primera etapa, con 4.881 de sus 10.336 tokens." caption="La adaptativa gasta en promedio 4.881 tokens en decidir si la evidencia alcanza, más que los 3.818 de escribir respuestas. Decidir y verificar también son parte del sistema: contar solo la última generación favorecería a las políticas que pasan el trabajo a otras llamadas." >}}

Por eso optimizar el contexto no es optimizar el agente. Para ver la diferencia hay que registrar el recorrido: qué evidencia llegó a cada llamada, qué justificó otra ronda, qué versión del prompt produjo el veredicto. Aquí lo hacen `mlflow.langchain.autolog()` y `mlflow.openai.autolog()` bajo un span raíz, `context_allocation`, con un run por caso y prompts versionados; la [integración de MLflow con LangGraph](https://mlflow.org/docs/latest/genai/tracing/integrations/listing/langgraph/) permite agregar spans propios. Una traza completa deja ver cómo se llegó a un veredicto, pero no lo vuelve correcto.

## Gastó más donde no ganó nada

{{< figure class="wide" link="/img/album-memory-v2/es/task-acceptance-tokens.svg" src="/img/album-memory-v2/es/task-acceptance-tokens.svg" alt="Dos mapas de calor comparan cuatro políticas en seis tipos de tarea: respuestas aceptadas de cuatro y media de tokens de la trayectoria completa." caption="Cuatro preguntas por celda, una por álbum. La última fila, la de preguntas sin respaldo en las fuentes, cuenta las abstenciones correctas; las demás, las respuestas que aceptó el verificador. Una sola respuesta que cambie mueve una celda 25 puntos porcentuales." >}}

Visto por tipo de pregunta, el empate tiene otra cara. A la adaptativa le aceptaron una respuesta más que a los embeddings entre canciones vecinas y otra entre canciones distantes, y perdió dos en las contradicciones. Esas fueron también las más caras: **15.803 tokens** de media frente a **2.773**, para quedar en 2/4 contra 4/4. En las de tres canciones la media fue de 11.540 frente a 2.850, y las dos políticas llegaron a 4/4. En las de premisa sin respaldo la adaptativa promedió 11.813 y se abstuvo bien en 3/4, igual que los embeddings.

En los tres tipos de pregunta que más le costaron no sacó ninguna ventaja. Negarse a contestar tampoco sale gratis: en cada una de sus tres abstenciones correctas, el agente había subido por todos los topes antes de abstenerse.

La recuperación relacional sin adaptación, con 2.400 tokens, muestra otro contraste: 4/4 en las preguntas distantes y en las de tres canciones, 1/4 en transformación y en contradicción. Quizá las relaciones sirvan para unas preguntas y estorben en otras. Con cuatro preguntas por celda es una pista para investigar, y los embeddings también sacaron 4/4 en las de tres canciones sin necesidad de un grafo.

## Por respuesta aceptada, 13.782 tokens contra 3.617

Si se reparten todos los tokens, incluidos los de los fallos y las preguntas negativas, entre las respuestas positivas aceptadas, la adaptativa gastó unos 13.782 por cada una. Los embeddings con 1.600, unos 3.617. El denominador lo pone el verificador, así que la medida hereda sus errores.

Uso tokens de entrada más tokens de salida porque los recibos del proveedor permiten auditarlos. En dólares la razón podría no ser 3,8, porque quien genera y quien verifica son modelos distintos, y la entrada, la entrada en caché y la salida pueden tener precios diferentes. La cuenta sería, por modelo y con precios de una fecha concreta, **entrada sin caché × precio de entrada + entrada en caché × precio de caché + salida × precio de salida**, restando antes la caché de la entrada total para no contarla dos veces.

La trayectoria incluye todas las llamadas que una política requiere, aunque al repetir el experimento se haya reutilizado un recibo guardado, así que no siempre coincide con lo que se facturó. La preparación (embeddings, relaciones y fichas) se cuenta aparte. Entre la concurrencia y los recibos reutilizados, la latencia no se puede comparar limpiamente.

Que una memoria termine pagando lo que costó tampoco basta. Construir los cuatro resúmenes de la Parte I usó 27.875 tokens de entrada, y con su ahorro medio por respuesta se pagan en unas 9,1 consultas repartidas por igual entre los cuatro álbumes, 2,3 por álbum en promedio, contando solo la entrada. Pagados o no, siguen sin conservar la procedencia que esta tarea exige.

## El juez aprobó lo que las fuentes no decían

¿Cuánto vale ese 18 de 20? Después del experimento, un asistente de IA, Codex, leyó la prosa y las afirmaciones de las **72 respuestas finales** de tres políticas (contexto completo, embeddings con 1.600 tokens y adaptativa con umbral tres), las comparó con las fichas completas y dejó [notas caso por caso](/examples/album-memory-v2/editorial-audit.json). No es una revisión humana, y tampoco es ciega: Codex ya conocía los resultados de cada política. Así que lo que sigue son casos que cualquiera puede comprobar en su fuente, sin un nuevo porcentaje de exactitud.

### Una dirección válida para una frase que dice otra cosa

La respuesta cara de *Infest* le asigna a T01 la manipulación social y cita `T04:C2`. El verificador lo aceptó. Un filtro en código que compara el número de la canción con el de la cita sí lo detecta, y con él la adaptativa baja de 18 a 17 aceptadas, un 85 %. Los embeddings se quedan en el 90 %.

Ese filtro parece declarar un ganador, pero mira la respuesta de los embeddings a la pregunta de tres canciones sobre Natalia Lafourcade. Describe T08 como nostalgia y pérdida, y la fuente que cita, `T08:C1`, dice que la distancia no disminuye la cercanía. El número coincide, la dirección existe y el filtro no ve nada raro. El verificador, que sí leyó las dos frases, dio una por respaldo de la otra. Con este verificador, los embeddings siguen siendo la opción económica. No han demostrado que el 90 % de sus respuestas sea correcto.

### Dos emociones distintas no son una contradicción

Otra pregunta pedía evidencia contra la idea de que *De todas las flores* avanza en línea recta. El contexto completo y los embeddings contestaron con la soledad de T01 y la gratitud de T10; la adaptativa, con el dolor de T02 y la celebración de T12. Cualquiera de los dos pares puede caber en una historia sencilla de recuperación. Para discutirla había que mostrar un retorno, una persistencia, una inversión o dos emociones que conviven. Las canciones estaban bien escogidas, y traer más texto no habría puesto el argumento que faltaba.

El verificador, además, se contradijo. Las respuestas del contexto completo y de los embeddings tienen el mismo texto principal y las mismas afirmaciones, y solo cambia la nota de limitaciones. Aceptó una y rechazó la otra por no citar dos canciones distintas y separadas, cuando citaba la primera y la décima. Es un solo caso y no mide cuánto varía el juez.

### La referencia tenía el orden del disco al revés

En *Abbey Road*, la respuesta de referencia para la pregunta de transformación compara la carga de T15 con la renovación de T07, y llama a T07 la canción posterior. Es anterior. Las respuestas de las tres políticas también se leen como un paso de la carga a la esperanza, y el verificador aceptó las tres.

El contraste entre las dos canciones es legítimo, y la pregunta lo permitía. Lo que el disco no respalda es el orden. Corregir solo las respuestas dejaría intacta la referencia, y también una pregunta que, al decir «transformación», invita a suponer una dirección. La próxima evaluación tendría que nombrar por separado el **contraste**, el **cambio ordenado** y la **continuidad de una voz**.

No era la única referencia con problemas. En seis de las 20 preguntas positivas, siete ID eran de la canción anterior a la que describe la referencia. El verificador nunca vio las referencias, así que las respuestas aceptadas y los tokens son los mismos. Lo que estaba mal, en la [tabla completa de resultados](/examples/album-memory-v2/policy_means.csv), es cuánta de la evidencia que nombran las referencias recuperó y citó cada política. Con los ID corregidos, las respuestas con el contexto completo citan el 61,4 %, y la tabla decía 68,2 %. Toda la baja viene de tres preguntas sobre canciones distantes. En las tres, la respuesta con el contexto completo citó la canción del ID original, que también encaja con la pregunta. Dos de ellas preguntan por algo que la ficha de la canción descrita no menciona: la mortalidad en una, la repetición en la otra. Hay una más, sobre *Californication*, que pide dos canciones vecinas, y su referencia describe la quinta y la séptima.

### Tres papeles repartidos entre cuatro canciones

En la pregunta de tres canciones sobre *Californication*, el contexto completo y los embeddings describen un comienzo, un medio y un final, pero citan cuatro canciones. El medio junta la identidad de T02 con la presión social de T07. Cada cita puede ser cierta por separado. La compuerta pide al menos tres posiciones y cierta distancia entre los extremos, y no tiene cómo saber cuál es la canción del medio ni si la prosa sigue el orden de las citas. Un contrato mejor obligaría a nombrar la canción de cada papel y compararía sus fuentes con ese papel.

La pregunta de premisa sin respaldo de ese mismo disco era si su narrador resuelve todos los sentimientos de ruptura y añoranza al llegar a la última canción. Ninguna ficha lo dice, y las tres políticas de la auditoría concluyeron que siguen sin resolverse. El verificador también lo aceptó. Es un error mucho más viejo que los modelos de lenguaje: tomar la falta de pruebas de una cosa como prueba de la contraria.

En estos casos el juez mezcló tres preguntas: si la fuente lo dice, si esa es la relación que se pedía y si la historia suena bien. El acuerdo con personas que el estudio sobre [LLM como juez](https://arxiv.org/abs/2306.05685) encontró en otras tareas no valida a este. ¿Qué queda del empate, entonces? Los tokens se gastaron, tenga razón el juez o no. El 18 contra 18 depende de él.

## En conversación sí ganó, contra otro rival

Hubo una prueba aparte en la que la adaptativa salió adelante. Fueron ocho conversaciones de cuatro turnos, una por álbum con el contexto completo y otra con la memoria adaptativa. En las dos, los turnos posteriores recibían hasta 250 tokens de afirmaciones previas, tratadas como falibles.

{{< figure class="wide" link="/img/album-memory-v2/es/conversation-tradeoff.svg" src="/img/album-memory-v2/es/conversation-tradeoff.svg" alt="El contexto completo tiene 11 de 16 turnos de conversación aceptados y unos 3.286 tokens por turno; la política adaptativa tiene 15 de 16 y unos 8.970 tokens por turno." caption="Los turnos de una conversación están enlazados y no son muestras independientes." >}}

Le aceptaron 15 de 16 turnos, contra 11 del contexto completo. En esos 16 turnos gastó 90.940 tokens más, es decir, **22.735 por cada turno aceptado de más**. La cifra describe esta carga de trabajo; no es el precio de recordar mejor.

El rival, sin embargo, era el contexto completo. No hubo una conversación con embeddings, que es la comparación que importaba, ni una sin historial. La adaptativa cambia a la vez lo que recupera, cómo decide si alcanza y cuántas veces reintenta, y la califica el mismo verificador de antes. Con eso no se puede saber qué la ayudó, ni si recordó algo a largo plazo. La [documentación de LangGraph](https://docs.langchain.com/oss/python/langgraph/add-memory) distingue entre conservar el estado de un hilo y compartir memoria entre sesiones, y aquí todo vivió dentro del proceso. Guardar todas las fichas, además, no decide cuáles entran en el prompt.

## Qué tiene que superar la próxima memoria

El punto de partida es modesto: fichas escogidas por embeddings, con un tope de 1.600 tokens. Una memoria más elaborada debería ganarle en las mismas preguntas, recuperando y atribuyendo la evidencia con más confiabilidad, y la cuenta debería cubrir la trayectoria completa. A este controlador le faltan dos cosas para intentarlo: un límite de tokens acumulados, y que el verificador que decide cuándo parar no sea también quien pone la nota.

Todavía no se sabe cuánto vale el empate en 18 de 20. Sale de un juez que dejó pasar errores en los dos lados, mientras que el gasto, 3,8 veces los tokens, sale directamente de los recibos del proveedor. El [paquete de revisión a ciegas](/examples/album-memory-v2/human-review.html) ya tiene las 72 respuestas, 24 por política, barajadas y sin etiquetas ni puntajes, y todavía no las ha valorado ninguna persona. Quien las lea tendrá que revisar también las preguntas, porque generar más respuestas no corrige una referencia equivocada.

Yo detendría aquí este experimento. Agregar otra política exigiría una comparación nueva, y sería demasiado fácil acomodar la pregunta al resultado que llegara después. La pregunta que sigue es qué debería recuperar un agente, según la tarea, con un presupuesto estricto de tokens. Hay un plan para esa Parte III; al 1 de enero de 2027 no se ha ejecutado nada de él.

El grafo de relaciones sigue siendo valioso para quien investiga, porque deja a la vista un retorno propuesto, una contraevidencia o el lugar donde dos lecturas discrepan. Que le sirva a un agente es otra pregunta. En lo musical, el fallo con más consecuencias fue convertir una comparación en una historia, como en *Abbey Road*, donde dos canciones terminaron siendo un paso de la carga a la esperanza que el orden del disco no respalda. Una memoria mejor tendría que dejar abierta la posibilidad de que el arco no esté ahí.

## Datos, código y registro de revisión

El [paquete del experimento](/examples/album-memory-v2-study.zip) contiene las fichas, las relaciones, las preguntas, las 504 trayectorias, los 32 turnos de conversación, el uso reportado por el proveedor, los scripts de análisis, las figuras y los materiales de revisión, y separa el análisis offline de las ejecuciones pagadas de la API. La [tabla completa de resultados](/examples/album-memory-v2/policy_means.csv) conserva la aceptación original y el filtro de ID, y trae las columnas de evidencia con los ID corregidos junto a las originales; la [tabla por tarea](/examples/album-memory-v2/revision_task_table.csv) respalda el mapa de calor.

El entorno está fijado en MLflow 3.16.0 y LangGraph 1.2.11. Responde `gpt-4o-mini`; la preparación, la suficiencia y la verificación usan `gpt-4.1-mini`. La recuperación usa `text-embedding-3-small` sobre el `InMemoryStore` de LangGraph, con espacios separados para fichas y relaciones. El ranking de relaciones tiene una preferencia fija por los tipos que convienen a cada tarea, y ningún retriever recibe los ID de la respuesta de referencia. En MLflow, la [API de valoraciones](https://mlflow.org/docs/latest/genai/assessments/feedback/) distingue si un juicio viene de un modelo, de código o de una persona. La auditoría de Codex es de un modelo, no `HUMAN`, y quedó en un archivo aparte, sin tocar las trazas ni los puntajes originales.

La tabla completa incluye dos controles que no aparecen en la del principio: con las tres fichas más recientes se aceptaron 4/20 positivas, y con el resumen original, ninguna, porque no conserva afirmaciones con dirección. Ese cero no demuestra que fallaría un resumen que sí las conservara. Al escoger el umbral dejando un álbum fuera, la adaptativa llega a 18/20 con unos 10.905 tokens por consulta, y al 85 % después del filtro de ID. Esa prueba solo escoge umbrales; el corpus ya se conocía y el presupuesto de los embeddings ya estaba elegido.

**Revisión, 11 de septiembre de 2026:** el argumento se reorganizó alrededor del costo de la trayectoria y la validez del evaluador. Esa versión agregó la auditoría de IA de 72 respuestas, las figuras por tarea y de conversación, y una captura de la traza original de *Infest* en MLflow. No cambió las salidas de los modelos ni incluyó juicios humanos, y las ablaciones propuestas no se han ejecutado. Las letras completas, las credenciales, las bases de datos privadas de trazas y la clave de políticas de la revisión a ciegas siguen excluidas.

**Corrección, 29 de diciembre de 2026:** siete ID, en seis preguntas, apuntaban a la canción anterior a la que describe su referencia. Con los registros guardados se volvió a contar cuánta de esa evidencia le llegó al agente y cuánta citó. No se volvió a generar ni a verificar ninguna respuesta. Los valores originales siguen en la tabla, en las columnas `_as_run`. El paquete explica por qué cambió cada ID y muestra cómo varían los resultados con otras opciones.

**Figuras, 1 de enero de 2027:** se volvieron a dibujar con los mismos datos, en los dos idiomas y con una versión para el teléfono. No cambió ningún número.

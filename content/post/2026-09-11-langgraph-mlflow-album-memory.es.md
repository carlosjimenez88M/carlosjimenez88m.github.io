---
author: Carlos Daniel Jiménez
date: 2026-09-11T00:00:00-05:00
lastmod: 2027-01-01
title: "Un agente solo vio el final de Abbey Road, y aun así contestó"
description: "Con solo las tres últimas canciones de un álbum, un modelo juez le dio a un agente 3,22 de 4 en cobertura; con todas, 3,28. Ninguna respuesta citó la primera mitad."
categories: ["Engineering", "Music Analysis"]
tags: ["LangGraph", "mlflow", "memory", "narrative", "music", "evaluation"]
draft: false
images: ["/img/social/album-memory.png"]
socialImageAlt: "Un agente solo vio el final de Abbey Road, y aun así contestó"
gist:
  holds: "Con solo las tres últimas canciones, el agente gastó un 74,4 % menos de tokens de entrada por respuesta. La nota de cobertura del juez casi no se movió, aunque ninguna respuesta citó la primera mitad del álbum."
  fails: "Que la nota de cobertura diga qué recuerda un agente. La de respaldo, del mismo juez, sí bajó: de 2,81 a 2,19 sobre 4."
  who: "Las fichas de las canciones las escribió un modelo y las notas las puso otro. Ninguna persona validó ni unas ni otras."
readerGuide:
  summary: "Con solo las tres últimas canciones de un álbum, un agente gastó en promedio un 74,4 % menos de tokens de entrada por respuesta, y un juez automático le puso casi la misma cobertura que con el álbum entero. Ninguna de sus respuestas citó una canción de la primera mitad, aunque cada pregunta se construyó sobre un par con una canción de cada mitad. De ahí sale una propuesta: publicar cada política de memoria con un contrato que diga qué evidencia tiene que sobrevivir."
  scope: "Cuatro álbumes, doce preguntas, fichas de las letras hechas por un modelo y un juez automático. No mide el sonido ni la atención de quien escucha, y ninguna persona validó las fichas. El diseño que se propone al final no está medido aquí."
  resources:
    - label: "Descargar los materiales del estudio"
      url: "/examples/album-memory-study.zip"
    - label: "Índice de experimentos"
      url: "/es/experiments/"
---

Pídele a un agente que relacione dos canciones distantes de un álbum y déjale ver solo las notas de las tres últimas. Contesta siempre, con soltura. Un modelo juez le pone en promedio 3,22 puntos de 4 por cubrir la pregunta. Con el álbum entero delante había sacado 3,28.

Con tres canciones, además, la entrada media por respuesta baja un 74,4 %, contada en tokens, los trozos de palabra que un modelo lee y por los que se cobra. Parecería un buen negocio, hasta que se miran las fuentes: ninguna de sus 36 respuestas cita una canción de la primera mitad. No tenía ninguna, y en ningún caso se abstuvo.

En mi [post anterior sobre MLflow](/es/post/2026-09-08-mlflow-prompt-engineering/) sostuve que un prompt pertenece al proceso de release, porque cambiar una instrucción cambia el comportamiento de la aplicación. Elegir qué recuerda un agente también lo cambia. En mi investigación sobre narrativas musicales, la pregunta pasa a ser cuánto contexto se puede quitar antes de perder la evidencia que conecta dos canciones distantes, y cómo nos enteraríamos.

## Con tres canciones, casi la misma cobertura que con el álbum entero

El piloto se armó con LangGraph, una biblioteca que organiza un agente como un grafo de pasos, y se registró con MLflow, que guarda los prompts, las salidas y las notas de cada ejecución. Usa cuatro álbumes y tres preguntas por álbum: por un retorno distante, por un cambio de postura y por algo que contradiga la idea de una sola historia sin fisuras. Cada pregunta tiene un par designado de canciones, una de cada mitad, separadas por al menos cuatro posiciones. Ocho de las preguntas piden expresamente una canción de cada mitad; las otras cuatro, dos canciones a cuatro posiciones o más. Las tres últimas de un álbum no sirven para ninguno de los dos casos. El agente no lee letras. Lee una ficha de análisis por canción, y entre una política y otra solo cambia lo que le llega de esas fichas:

| Política | Contexto que recibe el generador | Riesgo principal |
| --- | --- | --- |
| Archivo completo | Todas las fichas analíticas | Más tokens de entrada; posible distracción |
| 3 recientes | Solo las últimas tres fichas | La evidencia temprana no está disponible |
| Resumen progresivo | Un resumen actualizado de forma secuencial, con tope de 300 tokens | La compresión puede borrar una distinción o su procedencia |
| Selectiva 6 | La ficha inicial, las dos últimas y las relevantes para la consulta, hasta seis en total | Las anclas fijas consumen capacidad; la recuperación léxica puede pasar por alto paráfrasis |

El prompt, el modelo, la pregunta y el esquema de salida son los mismos para las cuatro. La respuesta debe citar los ID de canciones que estén en su memoria y abstenerse si con ella no puede sostener los dos lados de la pregunta. Con tres repeticiones por pregunta salen 144 respuestas, 36 por política. Las repeticiones miden cuánto varía la salida; los ejemplos siguen siendo doce preguntas.

Un segundo modelo puntúa cada respuesta de 0 a 4 en cobertura (si contesta los dos lados) y en respaldo (si lo que dice se apoya en las fichas). El recall de evidencia designada no depende de él: cuenta qué parte del par previsto aparece entre las citas. Las medias juntan primero las repeticiones de cada pregunta, luego las preguntas de cada álbum, y al final los cuatro álbumes pesan lo mismo.

| Memoria | Tokens de entrada / respuesta | Reducción frente al completo | Recall de evidencia designada | Cobertura según el juez / 4 | Respaldo según el juez / 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Archivo completo | 3.456,6 | — | 54,2 % | 3,28 | 2,81 |
| 3 recientes | 886,3 | 74,4 % | 16,7 % | 3,22 | 2,19 |
| Selectiva 6 | 1.589,7 | 54,0 % | 63,9 % | 3,39 | 2,72 |
| Resumen progresivo | 395,3 | 88,6 % | 12,5 % | 2,86 | 2,03 |

{{< figure class="wide" link="/img/album-memory/es/tokens-coverage.svg" src="/img/album-memory/es/tokens-coverage.svg" alt="Tres paneles comparan cuatro políticas de memoria. La cobertura según el juez va de 2,86 a 3,39 sobre 4 y el respaldo, de 2,03 a 2,81, mientras que la evidencia designada que se citó va del 12,5 % con el resumen progresivo al 63,9 % con la selectiva de seis. Junto a cada política están sus tokens de entrada por respuesta, de 395 a 3.457." caption="Resultados del piloto. Los puntos pequeños son las medias de cada álbum, no intervalos de confianza." >}}

Entre el archivo completo y las tres recientes, la cobertura casi no se mueve. El respaldo sí baja, de 2,81 a 2,19, y es la única de las dos notas que avisa algo. El recall cae más de dos tercios, de 54,2 % a 16,7 %, aunque [una parte de esa caída es discutible](#seis-id-no-cuadraban-con-las-referencias). Con el resumen progresivo queda en 12,5 %, mientras el juez todavía registra un 2,86 en cobertura.

La selectiva de seis es la candidata prometedora: usa más o menos la mitad de los tokens de entrada del archivo completo y cita más evidencia designada, un 63,9 %. Elige las fichas con TF-IDF, que busca palabras en común y les da más peso a las raras, sobre palabras sueltas y pares de palabras, sin otra llamada a un modelo ni un servicio de embeddings, y después las devuelve a su orden en el álbum. No gana en todo. Su respaldo es un poco menor que el del archivo completo, y el recall va del 72,2 % en *De todas las flores* al 50 % en *Californication*. La ficha inicial y las dos últimas ocupan la mitad de los puestos sea cual sea la pregunta, y una búsqueda por palabras puede pasar por alto una paráfrasis. Seis es un número que se fijó para el experimento; nadie lo optimizó, y como unas fichas son más largas que otras, tampoco equivale a un presupuesto de tokens.

## Ninguna de esas respuestas citó las dos mitades

Después de ver uno de los casos agregué un **diagnóstico post hoc**, separado de las métricas planificadas: contar en cuántas respuestas las citas abarcan las dos mitades del álbum. Son el 77,8 % con el archivo completo y el 75,0 % con la selectiva de seis. Con las tres recientes y con el resumen, el 0 %.

En las tres recientes era inevitable, porque las tres últimas canciones están en la segunda mitad. Pero el agente pudo abstenerse, y el juez premió a menudo una comparación armada con canciones del final.

La cuenta tiene sus límites. Que las citas crucen el álbum no prueba que lo afirmado sea correcto. Tampoco es un error seguro que falte el par designado, porque algunas preguntas admiten otros pares defendibles. Pero para saber si faltó una mitad entera del álbum no hace falta interpretar nada.

### Seis ID no cuadraban con las referencias

En seis de las doce preguntas, la respuesta de referencia describía una canción y daba el ID de otra, siempre la anterior. Una pone la gratitud hacia la muerte en T09, y esa ficha es la T10. A la respuesta que citaba la canción descrita no se le contaba. Los seis ID se corrigieron el 29 de diciembre, y el recall de esta página se recalculó con las respuestas guardadas. Las cifras que se publicaron al principio eran 54,2 % con el archivo completo, 25,0 % con las tres recientes, 65,3 % con la selectiva de seis y 5,6 % con el resumen. El juez ya había leído esas referencias con los ID equivocados, y sus notas siguen siendo las registradas.

Tres de las seis son discutibles, dos de *Infest* y una de *Abbey Road*, porque la pregunta también le queda bien a la canción del ID original. La de *Abbey Road* pide canciones que usen la repetición, y de las dos fichas solo la original la menciona. El agente vio la pregunta y su memoria, nunca la referencia. En 27 respuestas a esas preguntas tuvo las dos fichas a la vista: 18 citaron la canción original y una sola, la que describe la referencia. Ahí, un recall más bajo no quiere decir una respuesta peor. Si solo se corrigieran las otras tres, la política de las tres recientes quedaría en 29,2 %; con estas baja a 16,7 %. El orden de las cuatro políticas es el mismo con cualquiera de los dos ID, y la cuenta de las respuestas que citan las dos mitades no depende de los pares designados.

## Las canciones que faltaban nunca llegaron al modelo

Es fácil decir que el agente olvidó el comienzo. En realidad no lo recibió, y se ve en el código. El generador recibe un campo `memory` ya serializado, no el estado completo del grafo:

```python
def answer(state):
    key = (
        f"{state['album']}-{state['policy']}-"
        f"{state['probe']['kind']}-{state['repetition']}"
    )
    result = call(
        "generation",
        key,
        ANSWER_SYSTEM,
        dumps({
            "memory": state["memory"],
            "question": state["probe"]["question"],
        }),
        max_tokens=400,
        temperature=0.3,
    )
    return {
        "answer": result["output"],
        "generation": {k: v for k, v in result.items() if k != "output"},
    }
```

El grafo, mientras tanto, sí tiene el álbum entero. Conecta `ingest → select → answer → validate`, y la ingesta se repite hasta que todas las fichas están guardadas. La política actúa en `select`.

{{< figure class="wide" link="/img/album-memory/es/memory-architecture.svg" src="/img/album-memory/es/memory-architecture.svg" alt="Seis pasos en orden: letras privadas, fichas anónimas, un archivo en LangGraph que guarda todas las fichas, la selección donde actúa la política, una respuesta escrita con lo seleccionado y una revisión del código y de un modelo juez. MLflow registra cada ejecución." caption="El experimento tal como se hizo. Lo que se guarda y lo que le llega al modelo se deciden en pasos distintos." >}}

Cada combinación de álbum, política, pregunta y repetición corre en su propio hilo, para que ningún caso herede la memoria de otro:

```python
graph = build_graph(cards, final_summary)
result = graph.invoke(
    {
        "album": album_id,
        "policy": "selective6",
        "probe": probe,
        "repetition": 0,
        "archive": [],
        "cursor": 0,
    },
    {
        "configurable": {"thread_id": case_id},
        "recursion_limit": 100,
    },
)
```

Son fragmentos del experimento, no una aplicación autónoma. `build_graph`, los prompts y los archivos de entrada están en el código descargable. Cada caso reconstruye su archivo para que el aislamiento quede a la vista, y eso cuesta cómputo local y espacio de checkpoints, pero ninguna llamada más a un modelo. En producción lo normal sería ingerir el álbum una vez y reutilizarlo.

Aquí es donde puede engañar un checkpointer, la pieza que guarda el estado del grafo en cada paso. La [documentación de memoria de LangGraph](https://docs.langchain.com/oss/python/langgraph/add-memory) distingue el estado de un hilo de la memoria que se comparte entre sesiones, y a esa distinción le hace falta otra: **el estado almacenado no es automáticamente una entrada del modelo**. Un checkpoint puede conservar el álbum completo mientras la siguiente llamada ve seis fichas. Agregarlo no ahorra tokens ni garantiza que la evidencia llegue. (El `InMemorySaver` de este piloto, además, vive en el proceso y no sobrevive a un reinicio.)

Tampoco ayuda llamarlo atención. La palabra se usa para la concentración de quien escucha, para los pesos dentro de un transformer y para lo que una aplicación decide ponerle delante al modelo. Las dos primeras no se ven desde la respuesta de una API. La tercera sí: qué fichas llegaron, cuántos tokens reporta el proveedor y qué evidencia quedó en la respuesta.

Con eso alcanza para ubicar cada pérdida. [*LongMemEval*](https://arxiv.org/abs/2410.10813), un benchmark de memoria conversacional, separa indexar, recuperar y leer; tomo prestada la distinción, no sus puntuaciones. El resumen pierde evidencia cuando se escribe, antes de que exista la pregunta. Las tres recientes la pierden al seleccionar. Con el archivo completo llegaron todas las fichas, así que si falta una cita la culpa no es de la memoria. Leer un contexto largo tiene sus propios problemas: [*Lost in the Middle*](https://arxiv.org/abs/2307.03172) encontró, en sus tareas, que el rendimiento dependía de dónde estaba la información. Este piloto no comprobó si aquí pasa lo mismo.

## Una cita válida puede apuntar a la canción equivocada

El caso que motivó ese diagnóstico es de *Abbey Road*. Con la política de las tres recientes, el generador vio T15, T16 y T17. La pregunta pedía una canción de cada mitad en la que la postura pasara del dolor a algo más esperanzado. Respondió con T15 y T16, y como los dos ID estaban en su memoria, la comprobación automática los dio por válidos.

Pero la respuesta dice que en T16 el narrador admira a una mujer. Esa descripción está en la ficha de T17, *Her Majesty*; T16 es *The End*. O sea que falta la primera mitad y, encima, una de las dos canciones está mal atribuida. El juez le puso 3 de 4 en cobertura y 2 de 4 en respaldo, y no marcó que afirmara de más.

Hay dos clases de evidencia ahí, y ninguna alcanza sola. La comprobación determinista sabe si un ID estaba disponible y si el par designado sobrevivió a la selección, pero no lee lo que se afirma. El juez sí lee, con todas las fichas y la respuesta de referencia a la vista, y puede premiar un contraste plausible sin comprobar de dónde salió. No ve la etiqueta de la política, aunque una abstención puede darle una pista, y comparte proveedor con el generador. Ninguno de los dos revisó la **relación entre cada afirmación y su fuente**.

Se pudo reconstruir porque cada caso quedó registrado. La [integración de MLflow con LangGraph](https://mlflow.org/docs/latest/genai/tracing/integrations/listing/langgraph/) guarda las trazas del grafo con `mlflow.langchain.autolog()`, y cada run anota la política, los modelos, la versión del prompt, los ID seleccionados, la salida, los tokens y las notas del juez. Las notas quedaron como salieron, para que la debilidad se siga viendo.

## El resumen de cada álbum perdió algo distinto

El resumen progresivo es la política más barata de leer: 395,3 tokens por respuesta. Al abrir las cuatro memorias finales, cada una falla a su manera:

| Álbum | Qué sobrevivió en el resumen final | Por qué importa |
| --- | --- | --- |
| *Californication* | Referencias explícitas solo a T14 y T15 | Un párrafo narrativo que evolucionaba desplazó la evidencia anterior. |
| *Infest* | T12 y etiquetas de afirmación C1/C2/C3 sin indicar su canción | Etiquetas con sentido local se volvieron ambiguas sin la procedencia de su canción. |
| *Abbey Road* | Una descripción centrada en T17 seguida de una lista con todos los ID de canciones | La presencia de identificadores sugería, en falso, que toda la evidencia estaba disponible. |
| *De todas las flores* | Material de T01 a T06 | El truncado por prefijo preservó el material anterior, mientras las actualizaciones posteriores no sobrevivieron. |

El prompt pide como mucho 180 palabras, y después de cada actualización el código corta el texto a unos 300 tokens, contados con un tokenizador local, y conserva el principio. Si el modelo alarga lo que ya tenía en lugar de reescribirlo, el corte puede llevarse lo nuevo una y otra vez. El resumen final de *De todas las flores* llega al tope de 300 tokens y termina en T06, a mitad del álbum. Es un defecto de este diseño, y otro resumen podría no tenerlo.

El de *Abbey Road* es más traicionero. Conserva los 17 identificadores, y el indicador de disponibilidad reporta que el par designado está completo. Ninguna de sus nueve respuestas citó alguna de las dos canciones designadas para su pregunta. Un resumen puede guardar «T02» y haber perdido lo que decía T02, como el índice de un libro al que le arrancaron las páginas.

Siete de las 36 respuestas con resumen no pasaron la comprobación de ID, todas en *Infest*. No estaban inventando canciones. Junto a T12 citaron C1, C2, C3 o «Caution», que son las etiquetas de las afirmaciones y de la advertencia dentro de una ficha. El resumen las había copiado sin decir de qué canción venían, y el modelo las tomó por fuentes.

El resumen fue también la única política que se abstuvo, nueve veces, aunque sin mucha consistencia. En seis de esas nueve, el juez le puso de todos modos 4 de 4 en cobertura a una respuesta que decía no poder identificar las canciones, así que el 2,86 del resumen está inflado. Son razones para no publicarlo como única memoria con la que interpretar un álbum.

## La evidencia ya venía recortada desde las fichas

Todo lo anterior compara cuánto sobrevive de las fichas, y las fichas ya habían perdido algo antes de empezar. El corpus son 56 unidades:

| Artista | Álbum | Unidades de análisis |
| --- | --- | ---: |
| Red Hot Chili Peppers | *Californication* | 15 |
| Papa Roach | *Infest* | 12 |
| The Beatles | *Abbey Road* | 17 |
| Natalia Lafourcade | *De todas las flores* | 12 |

Las doce de *Infest* son las once canciones de la lista original más la oculta, *Tightrope*, que se indexó aparte. Son cuatro álbumes escogidos para que contrastaran, y no representan la obra completa de nadie.

El recolector busca cada letra en Genius, comprueba que el artista y el título coincidan, y guarda la URL, la posición y un hash. Las letras completas se quedan en una caché privada. Un modelo recibe las líneas numeradas, sin saber de qué álbum ni de quién son, y llena la ficha: la postura, cómo se mueve la canción, qué queda sin resolver, ocho valoraciones temáticas, tres afirmaciones parafraseadas con sus líneas y una advertencia sobre la lectura. Son **anotaciones *silver***, evidencia producida por un modelo, que ninguna persona validó. El «archivo completo» contiene todas las fichas; no contiene todas las lecturas posibles de las letras.

Hay otras pérdidas. Las letras en español se parafrasean en inglés, para que la tarea use un solo idioma. Quitar los metadatos no impide que el modelo reconozca una canción famosa. Y falta la música: ni melodía, ni armonía, ni timbre, ni producción. Dos canciones pueden estar unidas por una transición que la letra no menciona. Natalia Lafourcade [describe *De todas las flores*](https://www.natalialafourcade.com.mx/en/de-todas-las-flores) con sus propias palabras, y dejé ese texto fuera a propósito, porque después habría sido difícil saber si una lectura venía de las letras o de ella.

Las preguntas las escribió otro modelo con las fichas completas, antes de que se ejecutara ninguna respuesta, y un validador rechazó los pares que no cumplían las condiciones. Se le había pedido no dar posiciones y aun así dejó pistas gruesas, como «primera mitad». No revelan ningún ID, y todas las políticas recibieron las mismas preguntas, pero es una desviación del protocolo y quedó registrada.

## Qué tendría que conservar la memoria de cada álbum

Llamo *arco* a una relación entre posiciones de un álbum: algo que vuelve, un contraste, un cambio de postura, una tensión que queda abierta. Un arco argumental pide algo más: una postura que encuentra resistencia. En los dos casos es una hipótesis que hay que sostener con canciones concretas, y dos de ellas pueden hablar con voces distintas o compartir una preocupación sin estar de acuerdo. Leídas así, las fichas sugieren que cada álbum necesita recordar otra cosa.

En *Californication*, la primera ficha habla de salir al mundo y conectar, *This Velvet Glove* de un deseo más íntimo de ser comprendido, y *Road Trippin'* vuelve a la compañía y al viaje. Se puede leer como un cambio de escala. Pero en medio están la crítica social de la canción que da título al álbum y el declive de *Porcelain*. Un agente que solo recordara el final se quedaría con el viaje y perdería la vulnerabilidad que hace interesante el regreso.

A todo *Infest* le queda la palabra «angustia», y con ella no se sabe contra qué va cada canción: desesperación personal en *Last Resort*, ruptura familiar en *Broken Home*, rechazo del materialismo en *Between Angels and Insects*, pérdida de control en *Thrown Away*. *Tightrope* tampoco lo cierra con una resolución simple.

En *Abbey Road* lo que importa es la yuxtaposición. *Maxwell's Silver Hammer* y *Polythene Pam* reciben anotaciones muy distintas, y *Here Comes the Sun* y *Sun King* comparten un registro optimista que no alcanza para explicar cómo está construido el álbum. Hacia el final, *Carry That Weight* registra una carga, *The End* amor y conexión, y después todavía viene *Her Majesty*, con una admiración insegura. Esa coda tiene que quedar, o la historia se cierra una canción antes.

En *De todas las flores*, las fichas pasan por la soledad de *Vine solita*, la añoranza de *Pasan los días*, la sanación de *María la curandera*, la gratitud hacia la muerte en *Muerte* y la despedida de *Que te vaya bonito Nicolás*. Se podría llamar recuperación, si las últimas canciones no cargaran todavía una pérdida. La naturaleza parece cambiar de papel en el camino: desahogo, después remedio, después compañía en el adiós.

{{< figure class="wide" link="/img/album-memory/es/theme-profiles.svg" src="/img/album-memory/es/theme-profiles.svg" alt="Cuatro mapas de calor muestran ocho temas anotados por un modelo, en el orden de las canciones, para Californication, Infest, Abbey Road y De todas las flores. Las valoraciones van de ausente a central." caption="Perfiles temáticos anotados por un modelo. Son lecturas ordinales de las letras, no medidas acústicas ni trayectorias emocionales validadas." >}}

Los números de las fichas no distinguen esto. La escala de tensión les da a menudo el mismo valor a situaciones muy diferentes, y un 3 no dice si la canción confronta, está de duelo o acepta la muerte. Las afirmaciones en texto informan más. De ahí sale lo que valdría la pena guardar: **relaciones con procedencia**, es decir, qué vuelve, qué cambia, qué contradice la lectura propuesta y en qué canciones se apoya cada cosa.

## Que las canciones vecinas se parezcan no hace un arco

Había una manera más sencilla de buscar un arco: medir si cada canción se parece a la siguiente. Se comparó cada par de vecinas con la similitud coseno de sus ocho valoraciones temáticas, y luego se repitió la cuenta con 10.000 órdenes barajados por álbum, con una semilla fija.

| Álbum | Adyacencia observada | Adyacencia media barajada | 95 % central de los órdenes barajados |
| --- | ---: | ---: | ---: |
| *Californication* | 0,830 | 0,795 | 0,756–0,835 |
| *Infest* | 0,851 | 0,832 | 0,795–0,870 |
| *Abbey Road* | 0,623 | 0,633 | 0,560–0,710 |
| *De todas las flores* | 0,781 | 0,756 | 0,701–0,815 |

{{< figure class="wide" link="/img/album-memory/es/order-continuity.svg" src="/img/album-memory/es/order-continuity.svg" alt="El parecido entre canciones vecinas cae dentro del 95 % central de los valores de referencia con orden barajado en cada uno de los cuatro álbumes." caption="La escala empieza en 0,5. Las notas salen de las letras, así que las transiciones musicales entre canciones no cuentan." >}}

Los cuatro álbumes caen dentro del rango central de sus propios barajados. *Californication* queda cerca del borde de arriba y *Abbey Road*, un poco por debajo de su media, pero con cuatro comparaciones exploratorias no se puede escoger la más vistosa y llamarla hallazgo. Estos perfiles apenas separan el orden real de otros posibles, y eso no dice nada sobre la calidad narrativa de los discos.

Un contraste puede sostener un argumento, y un regreso puede importar más que el paso de una canción a la siguiente. Por eso las preguntas del piloto piden evidencia lejana en vez de premiar la curva más suave.

## El 88,6 % no incluye lo que cuesta armar el resumen

Los tokens de este post salen de los recibos del proveedor. `call` guarda cada llamada completada con su modelo, su ID, su uso y su latencia:

```python
def call(kind, key, system, user, model=GEN, max_tokens=1200, temperature=0):
    payload = {
        "kind": kind, "key": key, "system": system, "user": user,
        "model": model, "max_tokens": max_tokens, "temperature": temperature,
    }
    digest = hashlib.sha256(dumps(payload).encode()).hexdigest()
    path = CALLS / f"{digest}.json"
    if path.exists():
        return read(path)
    start = time.monotonic()
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        response_format={"type": "json_object"},
        temperature=temperature,
        max_tokens=max_tokens,
    )
    result = {
        "kind": kind, "key": key, "request_sha256": digest,
        "model": response.model, "request_id": response.id,
        "usage": response.usage.model_dump(),
        "latency_s": time.monotonic() - start,
        "output": json.loads(response.choices[0].message.content),
    }
    write(path, result)
    return result
```

(`read`, `write` y `dumps` son utilidades para JSON, y `GEN` es `gpt-4o-mini`. El formato está ajustado para leerlo mejor.) La clave distingue las repeticiones sin meter su etiqueta en el prompt. Si el experimento se interrumpe, al reanudarlo se reutilizan los recibos, de modo que una ejecución repetida no pasa por evidencia nueva.

| Etapa | Llamadas completadas | Tokens de entrada | Tokens de salida |
| --- | ---: | ---: | ---: |
| Anotaciones de canciones | 56 | 33.886 | 16.424 |
| Actualizaciones progresivas | 56 | 27.875 | 11.815 |
| Construcción y corrección de preguntas | 8 | 27.522 | 3.654 |
| Respuestas de todas las políticas | 144 | 227.805 | 17.758 |
| Juicio sin ver la política | 144 | 482.350 | 10.633 |

La entrada por respuesta incluye la instrucción y la pregunta, y por eso el resumen, con su tope de 300, llega a 395,3 en promedio. La salida cambió mucho menos, entre 119 y 126 tokens en promedio según la política. Las ocho llamadas para preguntas incluyen los conjuntos que hubo que regenerar; una solicitud anterior fue rechazada por el formato JSON, no devolvió recibo y no está contada.

El ahorro del 88,6 % se refiere a la entrada de la respuesta. Para contestar una vez las doce preguntas, el archivo completo usaría 41.479 tokens de entrada. El resumen usaría 4.744, más los 27.875 que costó irlo actualizando: 32.619, un 21,4 % menos, sin contar las anotaciones que comparten todas las políticas. No es un cálculo en dólares, porque faltan la salida, los precios, los descuentos por caché y el juez. Con más preguntas la preparación se reparte mejor. La evidencia que se perdió al escribir el resumen no vuelve por más que se reutilice.

Cuánto cuesta el recorrido completo de un agente es el tema de [la segunda parte](/es/post/2026-09-11-memory-is-not-context/).

## Qué debería prometer una política de memoria antes de publicarse

El post anterior pedía que un prompt llegara a producción con una versión y con evaluaciones detrás. La propuesta es pedirle lo mismo a la memoria, con un contrato escrito antes de ver los resultados. Para esta tarea tendría tres cláusulas:

1. Lo que la pregunta exige tiene que estar en la memoria, con su contenido y no solo con su ID. Si no está, el agente busca otra ficha o se abstiene.
2. Las citas cubren la distancia que pide la pregunta: una canción de cada mitad, o dos separadas por al menos cuatro posiciones.
3. Cada afirmación coincide con la ficha que cita.

Una buena nota del juez no compensa un incumplimiento. Las tres recientes no pasarían de la primera cláusula, tuvieran 3,22 o 4. La segunda, hasta el archivo completo la cumple solo en el 77,8 % de sus respuestas, así que el contrato debe decir también con qué frecuencia se exige cada cosa. La tercera no se midió en este piloto. El caso de *Abbey Road* solo apareció al leer la respuesta.

El próximo agente dejaría el archivo completo fuera del contexto y tendría, junto a las fichas, un registro breve de relaciones: un regreso, un cambio de postura o una contraevidencia, con los ID de las canciones y las afirmaciones que lo sostienen y con su incertidumbre. En *Infest* separaría el rechazo social de la pérdida personal de control; en *De todas las flores*, la sanación de la despedida. Al llegar una pregunta, recuperaría relaciones, abriría sus fichas dentro de un presupuesto de tokens, comprobaría que están las posiciones que hacen falta y, después de escribir, verificaría cada afirmación. MLflow guardaría esas decisiones como parte del run.

Ese diseño **no** está medido aquí; la segunda parte prueba una versión, con relaciones y con un contexto que se amplía. Para adoptarlo tendría que ganarle a la selectiva de seis con preguntas nuevas, ojalá escritas y juzgadas por lectores independientes, y con el presupuesto fijado de antemano. Las preguntas que sirvieron para encontrar estos fallos no pueden ser la única prueba de que se arreglaron.

El juez consumió 482.350 tokens de entrada, más que las 144 respuestas juntas, y su nota de cobertura salió casi igual con el álbum entero (3,28) que con las tres últimas canciones (3,22). Contar de qué mitad venía cada cita no gastó ningún token, y eso sí las separó: más de tres cuartas partes de las respuestas con el archivo completo citaron las dos mitades, y ninguna de las que solo tenían las tres recientes. La tercera cláusula queda abierta. Nadie ha revisado cuántas de las 144 respuestas le atribuyen a una canción lo que dice otra. Y aquí cada pregunta traía su par de canciones designado, que en una aplicación real rara vez viene hecho: alguien que conozca el material tendría que decir, antes de ver las respuestas, qué evidencia pide cada una.

## Para reproducirlo y revisarlo

El [paquete del experimento](/examples/album-memory-study.zip) trae el código, el lockfile, las notas de diseño y ejecución, el manifiesto de procedencia, las 56 fichas, las memorias finales, las preguntas, los seis ID corregidos y el motivo de cada uno, los 144 registros de respuesta, los CSV agregados, los generadores de figuras y un informe de verificación. No incluye las letras completas, las credenciales, la base de datos de MLflow ni las trazas locales. Las figuras de esta página se volvieron a dibujar con los mismos datos el 1 de enero de 2027, en los dos idiomas y con una versión para el teléfono; el paquete conserva los generadores originales. Las [medias por política](/examples/album-memory/policy_means.csv) y las [medias por álbum](/examples/album-memory/album_means.csv) se pueden abrir directamente.

El piloto corrió con MLflow 3.16.0, LangGraph 1.2.11, OpenAI Python 3.10.0 y Python 3.13. `gpt-4o-mini` anotó, resumió y respondió; `gpt-4.1-mini` escribió las preguntas y juzgó. El README explica cómo obtener las letras con tus credenciales y repetir cada etapa. La agregación se puede rehacer sin conexión. Una ejecución nueva puede dar otros resultados, porque los modelos detrás de esos alias y las páginas de origen cambian; por eso se guardaron el modelo resuelto en cada llamada y las salidas.

La verificación revisó los 56 hashes, las 144 combinaciones planificadas, los recibos, los runs y las trazas de MLflow (144 del grafo y 144 del juez), los límites de las líneas citadas en las fichas y el aislamiento de los hilos. Eso establece que el experimento ocurrió como está registrado. Si las interpretaciones son buenas lo tiene que decir alguien que conozca los discos.

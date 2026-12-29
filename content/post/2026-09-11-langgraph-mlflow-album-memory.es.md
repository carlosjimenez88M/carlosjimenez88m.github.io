---
author: Carlos Daniel Jiménez
date: 2026-09-11T00:00:00-05:00
title: "¿Qué debería recordar un agente? Narrativas de álbumes con LangGraph y MLflow"
description: "Un estudio empírico sobre memoria acotada, evidencia distante en las letras y uso de tokens en cuatro álbumes."
categories: ["Engineering", "Music Analysis"]
tags: ["langgraph", "mlflow", "memory", "narrative", "music", "evaluation"]
draft: false
images: ["/img/social/album-memory.png"]
socialImageAlt: "Un relato fluido sobre un álbum puede perder la evidencia que conecta su comienzo con su final"
readerGuide:
  summary: "Un relato fluido sobre un álbum puede perder la evidencia que conecta su comienzo con su final. Este piloto compara el contexto completo, las canciones recientes, un resumen progresivo y una memoria selectiva para examinar qué sobrevive con cada política. Sigue primero el argumento y luego inspecciona las salidas registradas y el código."
  scope: "Cuatro álbumes seleccionados, paráfrasis de las letras producidas por un modelo y juicios automáticos. El estudio no mide el sonido ni la atención humana, y las fichas no son una verdad de referencia validada por personas."
  resources:
    - label: "Descargar los materiales del estudio"
      url: "/examples/album-memory-study.zip"
    - label: "Índice de experimentos"
      url: "/es/experiments/"
---

Un álbum termina. Un agente ha leído todas las letras. Le preguntamos si el final transforma algo que se estableció cerca del comienzo.

El agente puede producir un párrafo convincente casi sin memoria. Ese es justamente el problema. La fluidez nos da muy poca evidencia de que haya recordado las canciones correctas, conservado sus diferencias o resistido la tentación de convertir una colección de voces en una sola historia cómoda.

En mi [post anterior sobre MLflow](/es/post/2026-09-08-mlflow-prompt-engineering/) sostuve que un prompt pertenece al proceso de release porque cambiar una instrucción cambia el comportamiento de la aplicación. Aquí quiero llevar ese argumento a mi investigación sobre narrativas musicales. **La selección de memoria también cambia el comportamiento. Necesita un contrato de evaluación.**

La pregunta práctica es lo bastante estrecha como para ponerla a prueba: cuando una interpretación depende de dos canciones distantes, ¿cuánto contexto podemos quitar antes de perder la evidencia que hace falta para conectarlas?

## I. El álbum es una secuencia, no una sola voz

Una imagen recurrente no establece una trama. Dos canciones pueden compartir una preocupación y discrepar sobre qué hacer con ella. Una expresión posterior de aceptación puede convivir con un conflicto sin resolver en otra parte. Canciones distintas pueden hablar a través de narradores distintos.

Uso *arco* aquí como una relación propuesta entre posiciones de un álbum: recurrencia, contraste, un cambio de postura o una tensión que queda sin resolver. Un arco argumental es más específico: una posición encuentra resistencia, un matiz o una alternativa. Son hipótesis interpretativas que hay que respaldar con evidencia, no propiedades que se vuelven ciertas porque un modelo produzca un resumen sin fisuras.

El corpus reúne a propósito cuatro secuencias de letras diferentes:

| Artista | Álbum | Unidades de análisis |
| --- | --- | ---: |
| Red Hot Chili Peppers | *Californication* | 15 |
| Papa Roach | *Infest* | 12 |
| The Beatles | *Abbey Road* | 17 |
| Natalia Lafourcade | *De todas las flores* | 12 |

En *Infest*, las doce unidades son las once canciones listadas originalmente más la canción oculta *Tightrope*, indexada por separado. Los otros álbumes siguen el orden de canciones especificado. Es una comparación de cuatro álbumes seleccionados, no una afirmación sobre la obra completa de estos artistas.

También hay un límite importante alrededor de la palabra *musical*. Las entradas son letras. Este estudio no observa melodía, armonía, timbre, tempo, producción ni interpretación. Eso importa sobre todo cuando una secuencia logra continuidad con una transición musical y no con un tema repetido en la letra. Un modelo que solo lee letras puede pasar por alto justo lo que hace que dos canciones se sientan conectadas.

La [descripción de *De todas las flores*](https://www.natalialafourcade.com.mx/en/de-todas-las-flores) de Natalia Lafourcade aporta un contexto artístico útil. Mantengo ese contexto fuera del experimento con modelos: si le diera la explicación de una artista a una tarea de interpretación, sería difícil distinguir la evidencia recuperada de las letras de un marco entregado de antemano.

## II. Tres significados de atención

La atención humana, la atención de un transformer y el contexto que selecciona una aplicación operan en niveles distintos. Este experimento mide el tercero.

No puedo recuperar la concentración de quien escucha a partir de la respuesta de una API. Aquí tampoco puedo inspeccionar los pesos de atención de un modelo alojado. Lo que sí puedo observar es qué registros de canciones llegan al generador, cuántos tokens reporta el proveedor y si la respuesta resultante conserva la evidencia que una pregunta exige.

El estudio [*Lost in the Middle*](https://arxiv.org/abs/2307.03172) encontró que la ubicación de la información relevante afectaba el rendimiento en sus experimentos de recuperación y de respuesta a preguntas. Eso motiva poner a prueba el acceso a la memoria; no demuestra que esta tarea con álbumes, estos modelos o todo contexto largo vayan a reproducir ese patrón. Nuestro baseline de contexto completo es necesario precisamente porque puede funcionar bien.

[*LongMemEval*](https://arxiv.org/abs/2410.10813) separa el diseño de la memoria en indexación, recuperación y lectura, y evalúa capacidades que incluyen el razonamiento temporal y la abstención. Tomo prestada la distinción de ingeniería, no las puntuaciones de su benchmark. Interpretar un álbum es otra tarea, y nuestro pequeño conjunto de preguntas no reemplaza ese benchmark.

Un significado operativo útil de la concentración es, por lo tanto, la *asignación*: qué parte del registro disponible pone una aplicación frente a su modelo. Una asignación más pequeña solo es deseable cuando preserva las relaciones que la tarea necesita.

## III. Construir evidencia antes de comprimirla

El recolector obtiene las letras a través de Genius, comprueba el artista y el título devueltos, y registra las URL de origen, las posiciones y los hashes del contenido. Las letras completas permanecen en una caché local privada. Los artefactos públicos del experimento contienen paráfrasis analíticas y referencias, no letras reproducidas.

Cada canción se convierte en una ficha de evidencia anónima. El anotador recibe las líneas de la letra numeradas, sin metadatos de álbum ni de artista. Registra una postura, el movimiento dentro de la canción, la tensión sin resolver, ocho valoraciones temáticas, tres afirmaciones parafraseadas con referencias a líneas y una advertencia sobre la interpretación.

Esas fichas crean una representación común para las cuatro políticas de memoria. También introducen una limitación común: una ficha puede omitir o malinterpretar algo antes de que empiece la comparación de memorias. El archivo completo contiene todas las fichas, no todas las lecturas posibles de las letras. Trato las fichas como **anotaciones *silver***: evidencia producida por un modelo para un experimento acotado, no una verdad de referencia validada por personas.

Las letras en español reciben paráfrasis analíticas en inglés para que la tarea posterior use un solo idioma. Eso agrega pérdida por traducción. Ocultar los metadatos tampoco elimina el reconocimiento: un modelo puede reconocer una letra conocida sin que le digan el título.

El generador de preguntas lee las fichas completas antes de que se ejecute cualquier respuesta. Propone tres preguntas por álbum: un retorno distante, un cambio de postura y una contraevidencia frente a una narrativa única y sin fisuras. Cada pregunta requiere un par designado de canciones que abarque las dos mitades del álbum, separadas por al menos cuatro posiciones. Un validador determinista rechaza los pares que no cumplen esas condiciones. Las preguntas describen relaciones semánticas sin revelarle al modelo que responde los ID de las canciones objetivo.

## IV. Cuatro políticas de memoria, un contrato de respuesta

| Política | Contexto que recibe el generador | Riesgo principal |
| --- | --- | --- |
| Archivo completo | Todas las fichas analíticas | Más tokens de entrada; posible distracción |
| 3 recientes | Solo las últimas tres fichas | La evidencia temprana no está disponible |
| Resumen progresivo | Un resumen actualizado de forma secuencial, con tope de 300 tokens | La compresión puede borrar una distinción o su procedencia |
| Selectiva 6 | La ficha inicial, las dos últimas y las relevantes para la consulta, hasta seis en total | Las anclas fijas consumen capacidad; la recuperación léxica puede pasar por alto paráfrasis |

La recuperación selectiva usa TF-IDF sobre el texto de las fichas, con unigramas y bigramas. No necesita otra llamada a un modelo ni un servicio de embeddings. Después de la selección, las fichas conservan su orden cronológico original. Seis fichas es un ajuste experimental fijo, no un tamaño de memoria universal ya optimizado. Como unas fichas son más largas que otras, un límite de seis tampoco es un presupuesto estricto de tokens.

Todas las políticas reciben el mismo prompt de generación, el mismo modelo, la misma pregunta y el mismo esquema de salida. La respuesta debe citar ID presentes en su memoria y abstenerse si la memoria no puede respaldar los dos lados de la pregunta. Tres repeticiones estocásticas por pregunta dan 144 respuestas entre las cuatro políticas. Esas repeticiones miden la variación de la salida ante las mismas preguntas; no crean 144 ejemplos musicales independientes.

La [documentación de memoria de LangGraph](https://docs.langchain.com/oss/python/langgraph/add-memory) distingue el estado del hilo y la persistencia de la memoria compartida entre sesiones. En esta implementación, el grafo ingiere el archivo, selecciona un contexto, responde y valida las referencias. Cada caso queda aislado con su propio ID de hilo. `InMemorySaver` demuestra checkpoints dentro del proceso en ejecución; no es un almacenamiento durable entre reinicios.

La distinción que importa para los tokens es más sencilla: **el estado almacenado no es automáticamente una entrada del modelo**. La aplicación incluye de forma explícita la memoria seleccionada en la solicitud. Un checkpoint puede preservar un álbum entero mientras la siguiente llamada al modelo ve seis fichas. Agregar un checkpointer, sin más, no crearía ese ahorro.

{{< figure src="/img/album-memory/memory-architecture.svg" alt="Las letras privadas se convierten en fichas de evidencia anónimas. LangGraph almacena las fichas, selecciona la memoria, genera una interpretación y la valida. MLflow registra prompts, trazas, tokens y evaluaciones." caption="El experimento de memoria implementado. El almacenamiento y el contexto de generación son decisiones separadas." >}}

## V. Hacer observable la política de memoria

[La integración de MLflow con LangGraph](https://mlflow.org/docs/latest/genai/tracing/integrations/listing/langgraph/) aporta las trazas del grafo con `mlflow.langchain.autolog()`. El experimento también instrumenta las llamadas al proveedor y registra los prompts de anotación, resumen, pregunta, respuesta y juez. Los runs por caso registran la política, los modelos, la identidad del prompt, los ID seleccionados, la salida, el uso de tokens y las puntuaciones de evaluación.

Dos clases de evidencia deben permanecer separadas. Las comprobaciones deterministas nos dicen si los ID citados estaban disponibles y si el par de evidencia designado sobrevivió a la selección. Un juez con su propio prompt lee las fichas completas y la referencia *silver* para valorar el respaldo y la cobertura. No ve la etiqueta de la política, pero sigue siendo falible y comparte proveedor de modelos con el generador. También puede inferir que el contexto era limitado a partir de la abstención de una respuesta.

La supervivencia de un identificador es una señal especialmente débil en un resumen. Un resumen puede conservar «T02» y perder la afirmación concreta que se necesitaba de esa canción. Por eso la disponibilidad del objetivo no puede sustituir a la cobertura de la respuesta. A la inversa, otro par de canciones puede respaldar una interpretación defendible aunque no coincida con el par designado. El recall de ID exactos es un diagnóstico, no el significado completo de la calidad.

La contabilidad de tokens separa la creación de fichas, las actualizaciones del resumen, la generación de preguntas, las respuestas y los jueces. Comparar solo los tokens de respuesta ocultaría el trabajo necesario para construir la memoria comprimida. Que esa inversión inicial se recupere depende de cuántas preguntas posteriores la reutilicen.

## VI. Lo que sugieren las fichas, y dónde aplanan la música

Las anotaciones ofrecen hipótesis que vale la pena examinar canción por canción. No justifican una trama definitiva para ninguno de estos álbumes.

En *Californication*, la ficha inicial describe un movimiento hacia afuera y una conexión, mientras *This Velvet Glove* describe un deseo más íntimo de comprensión. *Road Trippin'* regresa a la compañía y al viaje. Una lectura posible es un cambio en la escala de la conexión: experiencia amplia, vulnerabilidad interpersonal, excursión compartida. Pero *Californication* introduce la crítica social y *Porcelain* introduce el declive. Conservar esas diferencias importa más que forzar todas las canciones a una progresión del aislamiento a la recuperación. Un agente que recordara solo el final conservaría el viaje y perdería las vulnerabilidades en contraste que hacen que valga la pena hablar de un retorno.

*Infest* pide otra estructura de memoria. Las fichas distinguen la desesperación personal en *Last Resort*, la ruptura familiar en *Broken Home*, el rechazo del materialismo en *Between Angels and Insects* y la pérdida de control en *Thrown Away*. Esas posiciones pueden interactuar sin pertenecer a la misma voz ni resolverse en un solo argumento. *Tightrope*, tratada como una unidad final propia, no recibe una anotación de resolución simple. Una memoria que comprima este álbum en una sola etiqueta emocional borraría la diferencia entre la angustia hacia adentro y la crítica social hacia afuera. El agente necesita preservar los *objetos del conflicto*, no solo su intensidad.

En *Abbey Road*, la yuxtaposición es una advertencia esencial. *Maxwell's Silver Hammer* y *Polythene Pam* reciben anotaciones narrativas muy distintas. *Here Comes the Sun* y *Sun King* comparten un registro optimista, pero eso solo no puede explicar la construcción musical del álbum. Cerca del final, la ficha de *Carry That Weight* registra una carga, la de *The End* registra amor y conexión, y la de *Her Majesty* registra una admiración insegura. Incluso una declaración que parece definitiva tiene algo después. Una política de memoria debería preservar esa coda como evidencia en contra de tratar el final nominal del álbum como su único final.

En *De todas las flores*, las fichas trazan la soledad y un intento de agencia en *Vine solita*, la añoranza en *Pasan los días*, la sanación en *María la curandera*, la gratitud hacia la mortalidad en *Muerte* y la despedida en *Que te vaya bonito Nicolás*. Una hipótesis defendible es que la naturaleza cambia de papel interpretativo a lo largo de la secuencia: medio para la liberación emocional, recurso para la sanación e imagen que acompaña la despedida. Llamar a esto una recuperación sin tropiezos perdería algo. Las canciones posteriores todavía contienen pérdida, y la anotación de gratitud hacia la muerte no debe confundirse con ausencia de tensión.

Estas observaciones sugieren un diseño de memoria basado en **relaciones con procedencia**: qué regresa, qué cambia, qué contradice una lectura propuesta y qué canciones respaldan cada relación. También exponen los límites de nuestra primera representación. La escala de tensión produce con frecuencia la misma valoración para situaciones muy diferentes. Una etiqueta ordinal no puede decirnos si una canción confronta, está de duelo, es ambivalente o acepta la mortalidad. Las afirmaciones en texto informan más que una sola trayectoria dibujada con esos números.

{{< figure src="/img/album-memory/theme-profiles.svg" alt="Cuatro mapas de calor muestran ocho temas anotados por un modelo, en el orden de las canciones, para Californication, Infest, Abbey Road y De todas las flores. Las valoraciones van de ausente a central." caption="Perfiles temáticos anotados por un modelo. Son lecturas ordinales de las letras, no medidas acústicas ni trayectorias emocionales validadas." >}}

### ¿El orden en sí lleva una señal?

Comparé canciones adyacentes con la similitud coseno entre sus ocho valoraciones temáticas, y luego recalculé la adyacencia media en 10.000 órdenes barajados por álbum, con una semilla aleatoria fija. Es un diagnóstico exploratorio de la representación. El barajado conserva las canciones y cambia sus vecinas.

| Álbum | Adyacencia observada | Adyacencia media barajada | 95 % central de los órdenes barajados |
| --- | ---: | ---: | ---: |
| *Californication* | 0,830 | 0,795 | 0,756–0,835 |
| *Infest* | 0,851 | 0,832 | 0,795–0,870 |
| *Abbey Road* | 0,623 | 0,633 | 0,560–0,710 |
| *De todas las flores* | 0,781 | 0,756 | 0,701–0,815 |

Los cuatro valores observados caen dentro de sus respectivos rangos centrales barajados. *Californication* queda cerca del extremo superior, mientras *Abbey Road* cae un poco por debajo de su media barajada. No traduciría ninguno de los dos resultados en un veredicto sobre calidad narrativa. Estos perfiles temáticos gruesos separan poco el orden real de otros órdenes posibles. Cuatro comparaciones exploratorias tampoco permiten elegir la más favorable y presentarla como un hallazgo confirmado.

{{< figure src="/img/album-memory/order-continuity.svg" alt="La similitud temática observada entre canciones adyacentes cae dentro del 95 % central de los valores de referencia con orden barajado en cada uno de los cuatro álbumes." caption="Un diagnóstico descriptivo del orden. Una secuencia temática suave es solo un tipo posible de estructura, y esta representación excluye las transiciones musicales." >}}

La implicación más útil es que **un arco no puede reducirse a que las canciones vecinas se parezcan**. Un contraste puede sostener un argumento. Un retorno distante puede importar más que una transición local. Una transición musical puede ser del todo invisible para estas variables de las letras. Por eso la tarea de memoria pide evidencia a lo largo de un álbum en lugar de premiar la curva temática más suave.

## VII. Una cita válida todavía puede apuntar a la afirmación equivocada

Una respuesta observada sobre *Abbey Road* vuelve concreto el problema. Con la política de las tres recientes, el generador solo vio T15, T16 y T17. Cuando se le pidió comparar una postura anterior con una posterior, respondió con T15 y T16. Los dos identificadores estaban disponibles, así que la comprobación determinista de validez pasó.

Pero la respuesta le atribuyó a T16 la admiración por una mujer. En las fichas reales, esa descripción pertenece a T17, *Her Majesty*. T16 es *The End*. La respuesta tampoco aportó una canción de la primera mitad. Aun así, el juez le asignó una cobertura de 3 sobre 4 y un respaldo de 2 sobre 4, sin marcar que afirmaba de más.

Esta no es una respuesta acertada, rescatada por una interpretación creativa. Es un error de atribución de fuentes combinado con el incumplimiento de la restricción temporal de la pregunta. Demuestra una limitación de la rúbrica del juez tal como se implementó: puede premiar un contraste plausible sin comprobar de forma adecuada de dónde salió ese contraste.

La lección es práctica. Valida la *relación entre afirmación y fuente*, no solo la pertenencia a una lista permitida. Una futura compuerta de release debería exigir evidencia que abarque las posiciones solicitadas y verificar cada afirmación citada contra su ficha. El piloto actual conserva las salidas originales del juez para que esta debilidad siga visible, en lugar de reemplazar en silencio las puntuaciones incómodas.

## VIII. La frontera del código que controla el uso de tokens

El generador recibe un campo `memory` serializado, no el estado completo del grafo. El siguiente fragmento captura esa frontera en el experimento ejecutable:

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

`call` es el envoltorio del experimento para el proveedor, con caché. Con el formato ajustado para leerlo mejor, es así de corto:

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

Su clave distingue las repeticiones reales sin agregar al prompt la etiqueta de la repetición. Las respuestas completadas conservan el identificador del modelo que da el proveedor, el ID de la solicitud, el uso y la latencia. Reanudar el experimento reutiliza esos recibos en lugar de tratar una ejecución repetida como evidencia nueva.

El grafo conecta `ingest → select → answer → validate`; la ingesta se repite en un bucle hasta que todas las fichas están almacenadas. El experimento invoca un hilo separado para cada álbum, política, pregunta y repetición:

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

Son fragmentos del experimento, no una aplicación autónoma: `read`, `write` y `dumps` son pequeñas utilidades para JSON, y `GEN` es `gpt-4o-mini`. `build_graph`, las constantes de los prompts y los archivos de entrada están en el código descargable. Cada comparación reconstruye su archivo para que el aislamiento del estado sea explícito. Un lector desplegado normalmente ingeriría un álbum una sola vez y reutilizaría su archivo persistente; aquí la ingesta repetida cuesta cómputo local y almacenamiento de checkpoints, pero ninguna llamada adicional a un modelo.

El piloto se ejecutó con MLflow 3.16.0, LangGraph 1.2.11, OpenAI Python 3.10.0 y Python 3.13. La generación, la anotación y las actualizaciones del resumen usan `gpt-4o-mini`; la construcción de preguntas y el juicio usan `gpt-4.1-mini`. El lockfile de dependencias registra el resto del entorno. Esos alias de modelos pueden cambiar del lado del servidor, así que los identificadores de modelo resueltos en cada llamada y las salidas en caché también forman parte de la evidencia.

## IX. ¿Qué pasó cuando redujimos el contexto?

Los 144 casos de respuesta se completaron, con sus 144 llamadas al juez correspondientes. MLflow registró 144 trazas del grafo y 144 trazas separadas de llamadas al juez. Las medias siguientes agrupan primero las repeticiones dentro de cada pregunta, luego las preguntas dentro de cada álbum, y después dan el mismo peso a los cuatro álbumes.

| Memoria | Tokens de entrada / respuesta | Reducción frente al completo | Recall de evidencia designada | Cobertura según el juez / 4 | Respaldo según el juez / 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Archivo completo | 3.456,6 | — | 54,2 % | 3,28 | 2,81 |
| 3 recientes | 886,3 | 74,4 % | 25,0 % | 3,22 | 2,19 |
| Selectiva 6 | 1.589,7 | 54,0 % | 65,3 % | 3,39 | 2,72 |
| Resumen progresivo | 395,3 | 88,6 % | 5,6 % | 2,86 | 2,03 |

Los tokens de entrada vienen de los recibos de uso del proveedor e incluyen la instrucción y la pregunta. El tope de 300 tokens del resumen usa una estimación de un tokenizador local; no es una promesa de que la solicitud completa al proveedor contenga 300 tokens. La longitud de la salida cambió mucho menos: las medias por política fueron de unos 119 a 126 tokens de salida por respuesta.

{{< figure src="/img/album-memory/tokens-coverage.svg" alt="Cuatro políticas de memoria comparadas por tokens de entrada en la generación frente a la cobertura juzgada por un modelo y el recall de evidencia designada. La selectiva de seis usa unos 1.590 tokens de entrada y tiene un recall de evidencia del 65 %; el archivo completo usa unos 3.457 y tiene un recall del 54 %." caption="Resultados observados en el piloto. Puntuaciones parecidas del juez esconden diferencias sustanciales en la recuperación de evidencia. Los puntos pequeños muestran medias por álbum, no intervalos de confianza." >}}

La selectiva de seis es aquí una candidata prometedora: usa más o menos la mitad de los tokens de entrada del archivo completo y recupera más evidencia designada en las citas generadas. Eso no es evidencia de una interpretación mejor en todos los aspectos. Su puntuación de respaldo es un poco menor que la del archivo completo, y su rendimiento varía según el álbum. En *Infest*, el recall designado llega al 88,9 %; en *Californication* y *De todas las flores* es del 50 %. Las anclas elegidas al comienzo y al final también consumen la mitad de los espacios, sea cual sea la pregunta.

El resultado de las tres recientes es más preocupante. Su puntuación de cobertura se mantiene cerca de la del baseline completo, pero ninguna de sus respuestas cita una canción de cada mitad del álbum. Con el contexto entregado es inevitable: las tres últimas canciones pertenecen todas a la segunda mitad. El generador nunca se abstiene con esta política. El juez premia a menudo una comparación armada con el final disponible, aunque esa comparación incumpla el requisito de cruzar el álbum.

Agregué un **diagnóstico post hoc**, separado de forma explícita de las métricas principales planificadas, para contar las respuestas cuyas citas abarcan las dos mitades. Llega al 77,8 % con contexto completo, al 75,0 % con la selectiva de seis y al 0 % tanto con las tres recientes como con el resumen. Esta comprobación tampoco puede probar que las afirmaciones citadas sean correctas. Sí puede exponer un fallo temporal que el juez pasó por alto. El recall exacto del objetivo tampoco es una medida exhaustiva: algunas preguntas admiten otros pares de evidencia defendibles.

### El resumen no se limitó a olvidar la canción más antigua

Al inspeccionar las memorias finales aparecen varios mecanismos de fallo distintos:

| Álbum | Qué sobrevivió en el resumen final | Por qué importa |
| --- | --- | --- |
| *Californication* | Referencias explícitas solo a T14 y T15 | Un párrafo narrativo que evolucionaba desplazó la evidencia anterior. |
| *Infest* | T12 y etiquetas de afirmación C1/C2/C3 sin indicar su canción | Etiquetas con sentido local se volvieron ambiguas sin la procedencia de su canción. |
| *Abbey Road* | Una descripción centrada en T17 seguida de una lista con todos los ID de canciones | La presencia de identificadores sugería, en falso, que toda la evidencia estaba disponible. |
| *De todas las flores* | Material de T01 a T06 | El truncado por prefijo preservó el material anterior, mientras las actualizaciones posteriores no sobrevivieron. |

La política de resumen pide no más de 180 palabras y aplica, después de cada actualización, un tope determinista por prefijo de 300 tokens estimados localmente. Esa decisión de implementación importa. Si el modelo amplía el material inicial en lugar de reescribirlo dentro del presupuesto, el tope puede descartar una y otra vez la información nueva. El resultado de Natalia es un fallo de este diseño particular de actualizar y truncar, no una ley general según la cual resumir olvida las canciones recientes.

El resumen de The Beatles ilustra otra trampa. Conserva todos los identificadores, así que el indicador de disponibilidad de ID reporta una cobertura completa del par designado. Sin embargo, sus respuestas generadas no recuperan ninguno de esos ID designados. Un índice sin las afirmaciones correspondientes no es memoria suficiente.

Las respuestas con resumen también citan identificadores no disponibles en siete de 36 casos. Solo la política de resumen llega a abstenerse (nueve veces), pero esa cautela es inconsistente. Estas observaciones son un argumento en contra de publicar este resumen progresivo como única memoria interpretativa.

### Contar el trabajo que cuesta construir la memoria

| Etapa | Llamadas completadas | Tokens de entrada | Tokens de salida |
| --- | ---: | ---: | ---: |
| Anotaciones de canciones | 56 | 33.886 | 16.424 |
| Actualizaciones progresivas | 56 | 27.875 | 11.815 |
| Construcción y corrección de preguntas | 8 | 27.522 | 3.654 |
| Respuestas de todas las políticas | 144 | 227.805 | 17.758 |
| Juicio sin ver la política | 144 | 482.350 | 10.633 |

Las ocho llamadas para preguntas incluyen conjuntos regenerados después de pares de evidencia inválidos. Una solicitud anterior fue rechazada por el formato del modo JSON y no devolvió recibo de uso; no se incluye como generación completada. Las preguntas conservan pistas de posición gruesas, como primera o segunda mitad, a pesar de la instrucción inicial de omitir posiciones. No revelan ningún ID objetivo exacto. Esa desviación del protocolo está registrada, y todas las políticas reciben las mismas preguntas congeladas.

La reducción del 88,6 % del resumen describe la **entrada de la respuesta**, no el costo total. Para una respuesta a cada una de las doce preguntas, el contexto completo consumiría 41.479 tokens de entrada. Las respuestas con resumen consumirían 4.744, pero sus actualizaciones progresivas ya consumieron 27.875: 32.619 en conjunto. Es una reducción del 21,4 % en tokens de entrada antes de sumar el trabajo común de anotación. Los tokens de salida, los precios del proveedor, los descuentos por caché y los costos del juez van aparte; esto no es una estimación de ahorro en dólares. Una mayor reutilización puede amortizar la preparación, pero no puede recuperar evidencia ya descartada.

La etapa del juez consumió más tokens de entrada que todas las políticas de respuesta juntas. Es aceptable en una comparación de investigación pequeña, pero un sistema desplegado no debería volver a ejecutar automáticamente toda esta carga de evaluación por cada pregunta de un usuario. Mantén un conjunto de regresión curado e inspecciona los fallos de producción de forma selectiva.

## X. Una propuesta: recordar relaciones, recuperar evidencia, comprobar la afirmación

El piloto respalda una dirección concreta para el próximo agente. Mantén el archivo completo de fuentes fuera del contexto de generación. Junto a cada ficha de canción, conserva un registro compacto de relaciones: un retorno propuesto, un cambio de postura o una contraevidencia; los ID de las canciones y afirmaciones que lo respaldan; y una incertidumbre explícita. Ese registro es una hipótesis interpretativa, no un reemplazo de sus fichas de origen.

En *Californication*, una relación podría conectar el movimiento amplio y la compañía con un deseo de conexión posterior y más íntimo. En *Infest*, debería distinguir el rechazo social de la pérdida personal de control. En *Abbey Road*, debería preservar los personajes en contraste y la coda. En *De todas las flores*, debería conservar la diferencia entre sanación y despedida. Esas distinciones son las que un resumen emocional genérico tiende a aplanar.

En el momento de la pregunta, el agente propuesto recuperaría registros de relaciones, expandiría sus fichas de origen dentro de un presupuesto de tokens y comprobaría si están representadas las posiciones que la pregunta exige. Si la evidencia no alcanza, recuperaría otra ficha o se abstendría. Después de generar, verificaría cada afirmación contra la ficha que cita. MLflow registraría como parte del run la evidencia seleccionada, la decisión de expandir, el presupuesto de tokens y el resultado de la validación.

Esa extensión **no** se ha medido en este piloto. La selectiva de seis es el punto de partida implementado. La próxima comparación debería probar la recuperación de relaciones contra ese baseline con preguntas nuevas, idealmente escritas y juzgadas por lectores independientes, con el presupuesto de tokens fijado de antemano. Las preguntas que sirvieron para diagnosticar este sistema no deberían ser también la única prueba de que su revisión funciona.

El resultado que llevaría a AI Software Engineering es específico: una política de memoria puede abaratar mucho una respuesta, dejar su calidad aparente casi intacta y, aun así, quitar justo la evidencia que la pregunta requiere. Deberíamos publicar las políticas de memoria con la misma disciplina que los prompts: contratos explícitos, fuentes inspeccionables, casos reproducibles y una evaluación capaz de rechazar una respuesta fluida.

## Reproducir e inspeccionar

El [paquete del experimento](/examples/album-memory-study.zip) incluye el código fuente, el lockfile de dependencias, las notas de diseño y ejecución, el manifiesto público de procedencia, 56 fichas de evidencia, las memorias finales, las preguntas, los 144 registros de respuesta, archivos CSV agregados, los generadores de figuras y un informe de verificación estructural. Se excluyen las letras completas, las credenciales, la base de datos local de MLflow y los artefactos locales de trazas.

Las [medias por política](/examples/album-memory/policy_means.csv) y las [medias por álbum](/examples/album-memory/album_means.csv) se pueden inspeccionar directamente. El README del paquete explica cómo obtener las entradas con tus propias credenciales y volver a ejecutar cada etapa. La agregación offline se puede repetir con las fichas públicas y los recibos incluidos; la regeneración en vivo puede dar resultados diferentes, porque los modelos del proveedor y las páginas de origen pueden cambiar.

La verificación comprobó 56 hashes de origen, las 144 combinaciones planificadas de álbum/política/pregunta/repetición, los recibos del proveedor, los runs completados de MLflow, las trazas del grafo, los límites de las líneas de evidencia y el aislamiento de los hilos. Hugo también construye el artículo y sus figuras. Estas comprobaciones establecen que el experimento se ejecutó como quedó registrado. No convierten sus interpretaciones musicales ni las puntuaciones del modelo juez en una verdad de referencia.

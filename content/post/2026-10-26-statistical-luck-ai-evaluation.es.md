---
author: Carlos Daniel Jiménez
date: 2026-10-19T08:00:00-05:00
publishDate: 2026-10-19T08:00:00-05:00
title: "Un marco estadístico para la suerte en la evaluación de la IA"
description: "Una síntesis práctica para separar las ejecuciones favorables, las mejoras causales, la exposición desigual y el riesgo de despliegue, con un ejemplo reproducible de evaluación agrupada."
categories: ["Applied Statistics", "Engineering"]
tags: ["statistics", "luck", "evaluation", "ai-engineering", "uncertainty"]
series: ["Una explicación estadística de la suerte"]
slug: statistical-luck-ai-evaluation
draft: false
math: true
images: ["/img/luck/evaluation-units.png"]
socialImageAlt: "Cuarenta promedios de usuarios independientes sustentan un intervalo más ancho que el que resulta de tratar por error 480 diferencias repetidas como independientes"
readerGuide:
  summary: "De pass@k al replay contrafactual: especifica la política, muestrea entornos independientes, conserva los intentos y audita al juez. Una demostración con usuarios repetidos muestra por qué la unidad de muestreo cambia la precisión."
  scope: "Una propuesta de síntesis metodológica, no una métrica validada de la suerte. Unas diferencias de puntuación continuas y sintéticas ilustran la incertidumbre de muestreo; no se ejecutó ningún benchmark con modelos alojados."
  resources:
    - label: "Descargar el código, los resultados y las notas de investigación"
      url: "/examples/luck-study.zip"
---

Un agente encuentra una respuesta con respaldo en su tercer intento. Su traza muestra un resultado útil, una llamada exitosa a una herramienta y la aprobación de un juez. ¿Qué mejoró el equipo: la política de memoria, la oportunidad de volver a intentar o las condiciones en que ocurrió esta ejecución?

La pregunta se vuelve práctica cuando una decisión de despliegue depende de la respuesta. Un presupuesto de reintentos es algo sobre lo que podemos intervenir. Una caída temporal de una herramienta es algo que podemos registrar y probar. Un juez permisivo puede hacer que una mala política parezca confiable. Llamar *suerte* a la incertidumbre que queda solo ayuda si nos lleva a un experimento capaz de separar estos mecanismos.

Hasta la cantidad de evidencia necesita examen. Una evaluación puede contener 480 respuestas generadas y aportar, aun así, solo cuarenta historias de usuario independientes.

La distinción suena administrativa hasta que cambia la conclusión. En el experimento sintético que sigue, tratar todas las mediciones repetidas como independientes produce un intervalo tan estrecho que deja fuera el efecto conocido. Respetar al usuario como unidad de muestreo produce un intervalo más ancho que lo incluye. A lo largo de miles de repeticiones, el intervalo estrecho falla mucho más a menudo de lo que promete su etiqueta.

Pensar con cuidado en la suerte cambia lo que conservamos y lo que variamos: el historial completo de intentos, la política que podemos cambiar, los entornos que muestreamos y el evaluador por el que el éxito se convierte en una puntuación.

El primer ensayo examinó las clases de referencia, la fragilidad y las intervenciones factibles. El segundo distinguió las puntuaciones seleccionadas de la variación poblacional reproducible y examinó cómo persiste la ventaja. Aquí armo un marco a partir de esos hallazgos. Es una propuesta metodológica, con condiciones de falla explícitas, no un instrumento validado para medir la suerte.

{{< luck-series >}}

## Separar las preguntas antes de medir

La sorpresa, la reproducibilidad, la robustez, los efectos de una política, la exposición y el riesgo de despliegue piden evidencia distinta.

| Pregunta | Objeto estadístico | Evidencia necesaria |
| --- | --- | --- |
| ¿Fue favorable este resultado en relación con nuestra predicción? | Un exceso, un rango o una cola realizados bajo una distribución predictiva congelada | Una referencia prospectiva defendible y un resultado definido |
| ¿Qué diferencias se reproducen entre ocasiones? | Componentes de varianza poblacional y un coeficiente de confiabilidad propio del diseño | Unidades y ocasiones repetidas, con las perturbaciones compartidas representadas |
| ¿Sobrevive el resultado a cambios creíbles? | Un contraste de políticas a través de perturbaciones especificadas | Variantes emparejadas de las tareas y un conjunto explícito de perturbaciones o una ley de muestreo |
| ¿Cambiar la política mejora los resultados esperados? | Un contraste causal como $\mathbb E[Y(1)-Y(0)]$ | Un diseño de intervención o supuestos de identificación defendibles |
| ¿Quién recibe una exposición o unas condiciones iniciales favorables? | Una distribución del acceso y de los resultados entre grupos definidos | Cobertura del proceso de oportunidades; evidencia causal para afirmar mecanismos |
| ¿Es aceptable la política ante la variación futura? | Pérdida esperada, riesgo de cola y probabilidades de falla especificadas | Evaluación repetida relevante, incertidumbre y una regla de decisión explícita |

Una única «puntuación de suerte» confundiría estas preguntas. Un modelo puede superar las expectativas en una ocasión aunque su política no tenga ninguna ventaja promedio. Una política puede mejorar el promedio y perjudicar a un subgrupo. Un error promedio bajo puede coexistir con una tasa inaceptable de fallas graves.

Para la pregunta causal, los resultados potenciales hacen explícita la comparación. $Y_i(1)$ e $Y_i(0)$ representan lo que experimentaría la unidad $i$ con dos políticas definidas. Por lo general, para un evento dado observamos el resultado de una política, no ambos contrafactuales. La asignación aleatoria puede identificar un contraste promedio con supuestos adecuados; no identifica la contraparte individual que falta por el simple hecho de que la muestra sea grande.

[*Causal Inference: What If*, de Hernán y Robins](https://miguelhernan.org/whatifbook), sobre todo los capítulos 1–3, ofrece las distinciones relevantes. Su enfoque estándar de ajuste para la identificación observacional exige intercambiabilidad, positividad y consistencia para intervenciones bien especificadas; otras estrategias de identificación usan supuestos distintos. En un experimento de IA, cambiar a la vez el modelo, el retriever, el presupuesto y la rúbrica define una intervención en paquete. No puede aislar qué componente ayudó sin un diseño adicional.

Un benchmark pareado tampoco resuelve automáticamente el problema contrafactual de la interacción futura de una persona. Podemos ejecutar ambos sistemas sobre un prompt registrado, pero puede que ninguno reproduzca el comportamiento del usuario en una conversación en vivo. El emparejamiento sustenta una comparación acotada; trasladarla al despliegue exige más supuestos.

## Un marco en siete compromisos

El marco es, a propósito, un conjunto de compromisos y no una fórmula de atribución. Cada paso produce algo que otra persona puede examinar.

**1. Define el resultado y la población.** Registra la unidad, el horizonte y la dirección de la preferencia. La respuesta final de un agente, su trayectoria completa, el costo y las fallas graves son resultados separados. Enuncia los usuarios y las tareas a los que se refiere la afirmación.

**2. Justifica y congela la referencia.** Registra la línea base, el presupuesto, la información, los supuestos predictivos y la incertidumbre estimada antes de la confirmación. Compara referencias y pesos de tareas defendibles. Declarar por adelantado controla la mirada retrospectiva; la relevancia exige evidencia.

**3. Especifica intervenciones y perturbaciones factibles.** Enuncia qué cambia: la memoria, los reintentos, la abstención o el comportamiento de las herramientas. Distingue los cambios de política que el equipo puede hacer de las variaciones del entorno que se usan para someter el resultado a estrés. Conserva los mecanismos que la comparación supone fijos.

**4. Diseña las repeticiones.** Identifica los entornos independientes, las tareas reutilizadas y las repeticiones de generación. Estima los componentes reproducibles y los de la ocasión cuando el diseño lo permita. Un barrido de semillas mide la variación de ejecución condicionada a sus casos. [Bouthillier y colaboradores](https://arxiv.org/html/2103.03098v1) demuestran por qué las múltiples fuentes de varianza de un benchmark merecen un examen separado.

**5. Conserva el desarrollo y la selección.** Guarda las configuraciones, las fallas, las exclusiones, las reglas de parada y las revisiones del evaluador. Confirma el procedimiento seleccionado con evidencia que esa búsqueda no haya tocado, o usa un diseño que tenga en cuenta la inspección. [Cawley y Talbot](https://www.jmlr.org/papers/v11/cawley10a.html) explican cómo la selección se sobreajusta a un criterio ruidoso.

**6. Comprueba el instrumento y los pronósticos.** Congela y audita el evaluador. Evalúa la predicción y la calibración con resultados reservados relevantes, incluidos los subgrupos importantes. El desacuerdo entre jueces y la incertidumbre de muestreo son evidencia distinta sobre la medición.

**7. Enuncia la regla de decisión.** Define la mejora que importaría, las fallas inaceptables y el costo de reunir más evidencia. Informa si la decisión sobrevive a cambios en la referencia, la dependencia y las condiciones objetivo.

Las secciones que siguen convierten esos registros en un diseño de evaluación.

## Qué dice pass@k sobre un intento afortunado

La distinción entre una buena salida y un procedimiento confiable aparece con claridad en la generación de código. [*Evaluating Large Language Models Trained on Code*, de Chen y colaboradores](https://arxiv.org/html/2107.03374v1), sección 3 y apéndice A, estudia pass@k: hay éxito cuando al menos uno de `k` candidatos pasa las pruebas especificadas. Con `n ≥ k` candidatos generados para un problema y `c` candidatos que pasan, su estimador es

$$\widehat{\mathrm{pass@}k}=1-\frac{\binom{n-c}{k}}{\binom{n}{k}}.$$

El cociente cuenta los subconjuntos en que todos fallan entre los distintos subconjuntos de `k` candidatos del grupo registrado. Es cero cuando fallaron menos de `k` candidatos. Para ese grupo fijo, la expresión es una probabilidad exacta con muestreo uniforme sin reemplazo. Con generaciones independientes e idénticamente distribuidas para el problema, también es una estimación insesgada del éxito en `k` intentos nuevos.

El porqué se puede ver sin un cálculo largo. Promedia el indicador de que todos los candidatos fallan sobre cada subconjunto de `k`. Cada subconjunto contiene ensayos independientes con la misma probabilidad de falla, así que cada indicador tiene esperanza `(1 − p)^k`. El promedio de los subconjuntos tiene entonces también esa esperanza; al restarla de uno se obtiene la probabilidad de éxito buscada.

Reemplazar la probabilidad desconocida por `c/n` en la conocida fórmula de ensayos independientes responde una pregunta sutilmente distinta:

$$\widetilde{\mathrm{pass@}k}=1-(1-c/n)^k.$$

Toma un presupuesto de tres intentos, `k = 3`. Diez candidatos con dos salidas que pasan dan **0,5333** con el estimador por subconjuntos y **0,4880** con el plug-in. Para grupos nuevos con una probabilidad real de 0,20 por intento, sus valores esperados son 0,4880 y **0,45056**, respectivamente, por sumas finitas exactas. El plug-in no lineal está sesgado hacia abajo para `k > 1`. Las [notas de cálculo](/examples/luck-study.zip) dan la demostración y distinguen este sesgo de muestreo del error de una estimación individual.

Calcula el estimador por separado para cada problema y después promedia según los pesos de tarea declarados. No transformes el pass@1 promedio del benchmark en pass@k: dos problemas con el mismo peso, uno imposible y otro seguro, promedian 0,50 con cualquier presupuesto positivo. Aplicar la fórmula de dos intentos a su probabilidad promedio da, en cambio, 0,75. La heterogeneidad de la dificultad cambia el objetivo.

Un agente adaptativo que lee una prueba fallida antes de reparar su respuesta cambia el proceso entre un intento y otro. Una caída del servicio o una caché compartidas también pueden acoplarlos. La fórmula por subconjuntos sigue describiendo el grupo registrado, pero los intentos nuevos e independientes son otro objetivo. Evalúa trayectorias adaptativas completas con su política especificada. El estimador también exige `k ≤ n`.

Por último, «existía un candidato correcto» presupone un evaluador capaz de reconocerlo. Si el producto debe elegir una respuesta sin pruebas ocultas, informa la tasa de éxito de la respuesta seleccionada además de la disponibilidad de candidatos. Incluye todas las llamadas, la latencia y el costo. Una política que da más oportunidades para un intento favorable puede ser útil, pero su beneficio pertenece al procedimiento con ese presupuesto.

## Llamar «reservado» a un conjunto de prueba es una afirmación sobre el proceso

Un archivo de benchmark puede no estar en el script de ajuste de hoy y haber influido de todos modos en el sistema. La exposición en el entrenamiento, las explicaciones de respuestas copiadas, el desarrollo del evaluador y el refinamiento repetido de los prompts son vías distintas por las que una prueba nominal deja de representar evidencia desconocida.

[La prueba de contaminación de Oren y colaboradores](https://arxiv.org/html/2310.17623v2) usa las verosimilitudes de la secuencia canónica frente a secuencias barajadas, con garantías bajo un supuesto de intercambiabilidad. Entre los límites que declara están la incertidumbre sobre la intercambiabilidad de los benchmarks reales y la contaminación más allá de la exposición literal. Por lo tanto, un resultado negativo de una prueba así no certifica una generalización limpia. En la práctica, yo conservaría la procedencia del dataset y las notas de exposición, separaría de la confirmación el desarrollo de los prompts y del juez, y usaría tareas objetivo recién recogidas cuando sea posible.

Hay una segunda vía que no requiere que nadie entrene con las respuestas. Después de observar las fallas, podemos redefinir el timeout, quitar tareas incómodas, reemplazar al juez o cambiar lo que cuenta como respaldo. [El *garden of forking paths* (jardín de senderos que se bifurcan) de Gelman y Loken](https://stat.columbia.edu/~gelman/research/unpublished/p_hacking.pdf) explica por qué las decisiones que dependen de los datos pueden crear un problema de multiplicidad incluso cuando solo se hace un análisis final. La consecuencia para la ingeniería es registrar esas decisiones como desarrollo y confirmar después el procedimiento resultante con evidencia que no las haya guiado.

Esto no vuelve ilegítimo todo uso de datos existentes. Una comprobación predictiva a posteriori o un análisis exploratorio de errores puede usarlos para preguntar dónde falla un modelo. El paso engañoso es presentar esa misma evidencia adaptativa como una confirmación intacta de la revisión que ayudó a producir.

## Un ejemplo desarrollado: usuarios repetidos y falsa precisión

Supón que comparamos dos políticas con una diferencia de puntuación continua y pareada. Hay $n=40$ usuarios muestreados de forma independiente, $k=3$ tareas por usuario y $r=4$ generaciones repetidas por tarea. Eso da 480 diferencias, $D_{itr}$, generadas como

$$D_{itr}=\Delta+U_i+V_{it}+E_{itr},$$

donde $\Delta=0.02$, $U_i\sim N(0,0.06^2)$, $V_{it}\sim N(0,0.04^2)$ y $E_{itr}\sim N(0,0.04^2)$. Todos los componentes son independientes, salvo que el componente de un usuario se comparte entre sus tareas y el de una tarea entre sus generaciones.

Son **unidades de puntuación continuas y sintéticas**, no diferencias de accuracy observadas ni probabilidades. El modelo nos da a propósito la media poblacional verdadera para que podamos comprobar la cobertura del intervalo. Es lo bastante simple como para derivar la incertidumbre de forma exacta:

$$\operatorname{Var}(\bar D)=\frac{\sigma_U^2}{n}+\frac{\sigma_V^2}{nk}+\frac{\sigma_E^2}{nkr}.$$

La derivación se obtiene al promediar cada componente independiente. El componente de un usuario aparece doce veces, pero tiene coeficiente $1/n$ en la gran media. El de una tarea aparece cuatro veces, con coeficiente $1/(nk)$. Solo el componente de generación recibe el promediado completo de $1/(nkr)$. Al sustituir las varianzas estipuladas se obtiene una desviación estándar de **0,01033** para la gran media entre paneles nuevos.

Aumentar las generaciones reduce solo el último término. Más tareas reducen el término central y el último. Más usuarios independientes reducen los tres. Esta aritmética da una razón concreta de por qué una evaluación puede generar más texto sin agregar mucha información sobre el desempeño con usuarios nuevos.

Para un panel fijo, semilla 20261005, la diferencia media observada es **0,03481**. Promedia las doce diferencias de cada usuario y construye un intervalo $t$ de Student a partir de los cuarenta promedios de usuario independientes. Con este modelo gaussiano, esos promedios son independientes y tienen la misma distribución normal, así que el cálculo con $t_{39}$ tiene su justificación habitual.

| Cálculo | Error estándar estimado | Intervalo del 95 % |
| --- | ---: | --- |
| Cuarenta promedios de usuario independientes | 0,01302 | [0,00847; 0,06116] |
| Suponer por error 480 diferencias independientes | 0,00439 | [0,02621; 0,04342] |

La segunda fila usa el error estándar ordinario a nivel de fila y un multiplicador normal de 1,96. Su problema es el supuesto de independencia, no una pequeña diferencia entre los multiplicadores $t$ y normal.

{{< figure src="/img/luck/evaluation-units.svg" alt="El intervalo a nivel de usuario incluye la diferencia media sintética conocida, 0,02; el intervalo a nivel de fila, que supone independencia por error, la excluye." caption="Un panel sintético. La misma media estimada adquiere una precisión aparente muy distinta según qué observaciones se traten como independientes." >}}

En 4.000 paneles recién generados, los intervalos a nivel de usuario contuvieron la media verdadera el **94,65 %** de las veces. Los intervalos ingenuos lo hicieron el **50,28 %** de las veces. Los errores estándar de Monte Carlo aproximados de esas estimaciones de cobertura son de 0,36 y 0,79 puntos porcentuales. Son frecuencias de simulación con nuestro proceso estipulado, no estimaciones de cobertura para un producto real.

Hay un problema de interpretación más sutil. En este panel en particular, ambos intervalos están por encima de cero, así que corregir la dependencia no invierte su conclusión sobre la dirección. Cambia la precisión y que el intervalo cubra o no el efecto verdadero. Si se hubiera declarado que una ganancia significativa para el despliegue era de 0,025 unidades de puntuación, el límite inferior ingenuo la superaría y el del nivel de usuario no. Ese umbral es una regla de decisión ilustrativa, no una inferida de los datos.

El método a nivel de usuario también tiene límites. Las sesiones compartidas entre usuarios, las organizaciones que se superponen o una perturbación común del evaluador pueden invalidar la independencia de los usuarios. Con cantidades desiguales de tareas, ponderar por igual las medias de los usuarios y ponderar por igual todas las respuestas apuntan a cantidades distintas. Con resultados no normales y pocos grupos, la cómoda justificación exacta desaparece. Y ningún intervalo corrige una muestra no representativa ni una rúbrica que premia respuestas sin respaldo.

## Un protocolo para políticas, entornos y replay

Ahora dale al equipo una intervención concreta. Supón que un agente de soporte puede usar memoria recuperada y puede reintentar una operación fallida de una herramienta. Prueba un diseño factorial pequeño: memoria desactivada o activada, cruzada con un presupuesto de reintentos de una o tres llamadas. Eso da cuatro políticas especificadas, no cuatro descripciones post hoc de la ejecución que haya salido bien. Mantén fijos el modelo, las instrucciones de la tarea y las reglas del resultado para que los contrastes aíslen estos cambios y su interacción.

Para cada entorno de evaluación muestreado de forma independiente, ejecuta las cuatro políticas desde el mismo snapshot inicial, restaura el estado entre ejecuciones y aleatoriza el orden de las políticas. Un entorno incluye el caso del usuario, la versión de la base de conocimiento, el estado de la cuenta y el proceso estipulado para las fallas de las herramientas. Dentro de este bloque, empareja las ejecuciones con entradas aleatorias planificadas cuando el entorno lo permita. Entre bloques, muestrea entornos nuevos. Repetir muchas veces un snapshot favorable mide la variabilidad de ejecución condicionada a ese snapshot; no estima el desempeño en casos nuevos.

| Capa del diseño | Qué congelar o variar a propósito | Evidencia que se conserva |
| --- | --- | --- |
| Política | Memoria desactivada o activada × presupuesto de reintentos de una o tres llamadas; reglas fijas de parada y selección | Hash de la política, intentos completos, salida seleccionada, costo e infracciones |
| Entorno independiente | Casos nuevos y estados iniciales de un procedimiento de muestreo declarado | Identidad del caso, hash del snapshot, peso de muestreo, usuario u organización compartidos |
| Entradas aleatorias dentro de un bloque | Cintas separadas para las fallas de herramientas, las respuestas simuladas y la generación cuando se pueda controlar | Claves de los eventos, valores de las entradas aleatorias, salidas reales del modelo y resultados de las herramientas |
| Evaluador | Rúbrica y configuración del juez congeladas; etiquetas ocultas y orden de respuestas balanceado | Cada juicio, los desacuerdos sin resolver, la evidencia de referencia y la auditoría humana |

Estima el contraste pareado de la memoria en cada presupuesto de reintentos, el contraste de los reintentos en cada configuración de memoria, y su interacción. Promedia sobre la distribución objetivo de entornos, con la incertidumbre agrupada en el nivel que se muestrea de forma independiente. Las repeticiones del juez y las generaciones adicionales siguen siendo mediciones dentro de ese diseño. La variación por entorno compartido de la parte I y las diferencias de puntuación correlacionadas de la parte II nos dicen por qué esas repeticiones no deben contarse como mundos nuevos.

### Probar la fragilidad con un conjunto declarado de perturbaciones

Antes de la confirmación, especifica variaciones plausibles: redacciones equivalentes de una tarea, una degradación acotada de la recuperación, retrasos definidos o un patrón documentado de fallas de herramientas. Aplica las mismas variantes a todas las políticas e informa qué contrastes sobreviven. Un conjunto fijo permite resúmenes de sensibilidad y del peor caso sobre ese conjunto. Estimar una probabilidad de falla exige una ley de muestreo y unos pesos que conecten las variaciones con las condiciones objetivo. Probar unas cuantas perturbaciones convenientes no da ni una garantía universal de robustez ni una frecuencia para mundos cercanos imaginados.

### Qué puede conservar una semilla

Una sola semilla no es el estado completo del mundo de un agente. Si una política hace una llamada adicional, puede consumir un número aleatorio de más; la siguiente extracción puede entonces gobernar un evento distinto en la otra rama. Usa flujos aleatorios separados para mecanismos separados y, cuando tenga sentido, indexa la aleatoriedad del entorno por una identidad estable del evento y no por la siguiente posición de un generador global. Documenta el acoplamiento: debe preservar el proceso marginal del entorno de cada política, y puede aumentar o reducir la varianza del contraste. Cuando las historias divergen tanto que los eventos no se pueden emparejar, reconoce esa limitación en lugar de obligar a dos llamadas sin relación a compartir una extracción.

La generación alojada introduce otro límite. [Los experimentos de inferencia de Thinking Machines Lab](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) muestran cómo cambiar el tamaño del lote puede alterar los resultados numéricos sin que cambie la solicitud individual. La semilla de muestreo de quien hace la llamada no puede controlar todas las condiciones del servicio. Registra las salidas devueltas, los identificadores del modelo, los parámetros de la solicitud, las marcas de tiempo y cualquier revisión del servicio disponible. Informa la fidelidad de reproducción observada; no infieras una reproducibilidad exacta solo porque la temperatura sea cero o las semillas coincidan.

### Reproducir la evidencia, intervenir en un entorno válido

Para un timeout registrado, conserva la solicitud, los argumentos, la versión de la herramienta, la respuesta o excepción, el tiempo transcurrido y el estado antes y después de la llamada. Reproducir esas entradas registradas sirve para verificar el entorno de pruebas. No revela, por sí solo, qué habría hecho otra política.

Una intervención puede reemplazar ese timeout por una respuesta exitosa, cambiar la regla de reintentos o quitar un elemento de memoria no confiable. Restaura un estado inicial válido, aplica la intervención enunciada y vuelve a ejecutar las decisiones posteriores en varias continuaciones. Reutiliza una respuesta registrada de una herramienta solo cuando coincidan su solicitud y el estado relevante. Si la nueva política hace otra pregunta o modifica la cuenta, usa un sandbox con estado o un simulador especificado de forma explícita que pueda producir una respuesta válida. Darle la siguiente respuesta de la rama anterior puede fabricar un contrafactual que el entorno nunca podría producir.

Un preprint reciente, [*Causal Agent Replay*, de Shah](https://arxiv.org/html/2606.08275v1), explora esas distribuciones de continuaciones con validación causal sintética y herramientas simuladas; es una lectura adicional, no una validación empírica de este protocolo.

Volver a ejecutar los pasos posteriores también cambia la aleatoriedad posterior, a menos que un acoplamiento defendible la mantenga fija. Enuncia si el contraste apunta al efecto total de una política sobre continuaciones nuevas o a una intervención más condicional. Un simulador puede identificar contrastes con sus propios mecanismos. No puede reconstruir la trayectoria no observada de un usuario real que recibió otra respuesta. Valida los comportamientos importantes del simulador con interacciones reservadas y después confirma las ganancias de política con consecuencias mediante asignación prospectiva en vivo, cuando corresponda.

### Evitar que el juez se convierta en otro ganador seleccionado

Congela el modelo, el prompt, la rúbrica, el material de referencia y la regla de agregación del juez antes de la confirmación. Oculta las etiquetas de las políticas. Balancea el orden de las salidas pareadas, conserva los juicios replicados y decide por adelantado cómo se tratarán los empates y los desacuerdos. [El estudio sobre jueces de Zheng y colaboradores](https://arxiv.org/html/2306.05685v4) documenta sesgos de posición y de verbosidad en sus condiciones; repetir un juez puede estimar su variabilidad sin eliminar sus errores sistemáticos.

Prefiere comprobaciones ejecutables para los cambios de estado de las herramientas y respaldo verificable en las fuentes cuando correspondan al resultado. Audita una muestra a ciegas frente a una revisión humana independiente. Mantén visibles y separados la incertidumbre del desempeño, el desacuerdo del evaluador y los conteos de fallas graves. Eso le deja al equipo algo sobre lo que puede actuar: un contraste de políticas, un mecanismo de falla probado por intervención y un registro de cuánto del resultado sobrevive a los cambios de entorno.

## Pronosticar la incertidumbre con honestidad

Si un sistema informa una probabilidad $q$ para un evento binario $Y$, la pérdida de Brier es $(q-Y)^2$. Con una probabilidad verdadera del evento $p$,

$$\mathbb E[(q-Y)^2]=p(1-p)+(q-p)^2.$$

El primer término es la variación irreducible del resultado con este modelo de Bernoulli. El segundo penaliza el alejamiento de la probabilidad verdadera. La pérdida esperada tiene un mínimo único en $q=p$.

Esa pequeña derivación recoge el propósito de una regla de puntuación propia. [Gneiting y Raftery](https://sites.stat.washington.edu/people/raftery/Research/PDF/Gneiting2007jasa.pdf) dan la teoría más amplia: evaluar las distribuciones predictivas con reglas que premien, en esperanza, las probabilidades honestas. Que un evento raro ocurra una vez no vuelve equivocado el pronóstico anterior. A la inversa, acertar un resultado no vuelve confiable un pronóstico con exceso de confianza.

En la práctica, $p$ es desconocida. Hacen falta predicciones reservadas repetidas, incertidumbre y comprobaciones de calibración; la dependencia y las poblaciones cambiantes las complican. La confianza verbal de un modelo de lenguaje tampoco es automáticamente una probabilidad calibrada de un evento. Necesitamos un evento definido y evidencia que conecte la probabilidad informada con ese evento.

## Qué entrega la investigación

El producto es un contraste de políticas en condiciones declaradas, una estimación de qué variación se reproduce y evidencia sobre las fallas que cambia una intervención factible. Un coeficiente de confiabilidad poblacional es un estimando de varianza legítimo. Llamar habilidad a su componente persistente, o dividir el logro de una persona en partes merecidas y accidentales, exige otro argumento.

La conclusión práctica es dejar que la pregunta determine el diseño. Usa referencias justificadas para la sorpresa, ocasiones repetidas para la reproducibilidad, perturbaciones especificadas para la fragilidad e intervenciones para los efectos de una política. El lenguaje de la suerte es útil cuando mantiene visibles las condiciones contingentes e impulsa estas investigaciones.

Para un equipo que construye agentes, una ejecución afortunada establece una posibilidad que vale la pena examinar. La decisión de despliegue depende de con qué frecuencia el procedimiento completo ayuda a los usuarios previstos, cuánto cuesta y cómo se comporta en los entornos donde falla.

El [paquete del estudio](/examples/luck-study.zip) contiene todos los cálculos, los resúmenes de los datos sintéticos, las figuras, las notas sobre las fuentes y las decisiones de la revisión crítica.

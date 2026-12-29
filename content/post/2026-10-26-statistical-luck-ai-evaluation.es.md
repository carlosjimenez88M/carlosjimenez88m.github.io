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
  summary: "Una evaluación puede juntar 480 respuestas y saber solo lo que saben cuarenta usuarios. Este ensayo muestra en una simulación qué pasa cuando se cuentan mal, revisa otras maneras de confundir una ejecución afortunada con una mejora y termina en siete decisiones para escribir antes de ejecutar nada."
  scope: "Una propuesta metodológica, no una métrica validada de la suerte. Las diferencias de puntuación son sintéticas y continuas, y no se ejecutó ningún benchmark con modelos alojados."
  resources:
    - label: "Descargar el código, los resultados y las notas de investigación"
      url: "/examples/luck-study.zip"
---

Un agente encuentra una respuesta con respaldo en su tercer intento. La traza se ve bien: el resultado es útil, la llamada a la herramienta funcionó y el juez aprueba. El equipo quiere saber qué fue lo que mejoró. Pudo ser la política de memoria, o que ahora el agente puede volver a intentar, o las condiciones en que le tocó correr esa vez.

La pregunta se vuelve práctica el día que un despliegue depende de la respuesta. El presupuesto de reintentos lo decide el equipo, y la caída temporal de una herramienta se puede registrar y provocar en una prueba. Un juez permisivo, por su lado, puede hacer que una mala política parezca confiable. La palabra *suerte* ayuda solo si nos lleva a un experimento capaz de separar estas cosas.

Este ensayo intenta armar ese experimento. Del primero toma la referencia, la fragilidad y las intervenciones factibles; del segundo, los ganadores y las ventajas que persisten. Empieza por algo que parece administrativo, que es contar cuánta evidencia tenemos.

{{< luck-series >}}

## 480 respuestas, cuarenta usuarios

Supón que comparamos dos políticas con una diferencia de puntuación continua y pareada. Hay $n=40$ usuarios muestreados de forma independiente, $k=3$ tareas por usuario y $r=4$ generaciones por tarea. Son 480 diferencias, $D_{itr}$, generadas así:

$$D_{itr}=\Delta+U_i+V_{it}+E_{itr},$$

donde $\Delta=0{,}02$ es la ventaja verdadera, $U_i\sim N(0;\,0{,}06^2)$ es lo propio de cada usuario, $V_{it}\sim N(0;\,0{,}04^2)$ lo de cada tarea y $E_{itr}\sim N(0;\,0{,}04^2)$ lo de cada generación. Los componentes son independientes, pero el de un usuario se repite en todas sus tareas y el de una tarea, en todas sus generaciones.

Son **unidades de puntuación continuas y sintéticas**, no porcentajes de acierto ni probabilidades que alguien haya observado. Como las inventamos, conocemos la media verdadera y podemos comprobar si un intervalo la encuentra. El modelo es además lo bastante simple para derivar la incertidumbre exacta:

$$\operatorname{Var}(\bar D)=\frac{\sigma_U^2}{n}+\frac{\sigma_V^2}{nk}+\frac{\sigma_E^2}{nkr}.$$

Sale de promediar cada componente por separado. El de un usuario aparece doce veces, pero su coeficiente en la media global es $1/n$. El de una tarea aparece cuatro veces, con $1/(nk)$. Solo el de la generación se reparte entre todas las respuestas, con $1/(nkr)$. Con las varianzas estipuladas, la desviación estándar de la media global entre paneles nuevos es **0,01033**.

La fórmula ayuda a decidir en qué gastar. Pedir más generaciones encoge solo el último término, agregar tareas encoge el del medio y el último, y sumar usuarios independientes encoge los tres. Una evaluación puede producir mucho más texto y seguir sabiendo casi lo mismo sobre cómo le irá a un usuario nuevo.

En un panel fijo, con la semilla 20261005, la diferencia media observada es **0,03481**, y su intervalo se puede calcular de dos maneras. En la primera se promedian las doce diferencias de cada usuario y se construye un intervalo $t$ de Student con los cuarenta promedios; en este modelo gaussiano son independientes y tienen la misma distribución normal, así que el cálculo con $t_{39}$ está justificado. En la segunda se toman las 480 filas como si fueran independientes, con el error estándar ordinario y un multiplicador normal de 1,96.

| Cálculo | Error estándar estimado | Intervalo del 95 % |
| --- | ---: | --- |
| Cuarenta promedios de usuario independientes | 0,01302 | [0,00847; 0,06116] |
| Suponer por error 480 diferencias independientes | 0,00439 | [0,02621; 0,04342] |

{{< figure src="/img/luck/evaluation-units.svg" alt="El intervalo a nivel de usuario incluye la diferencia media sintética conocida, 0,02; el intervalo a nivel de fila, que supone independencia por error, la excluye." caption="Un panel sintético. La media estimada es la misma en los dos intervalos; la precisión que aparenta depende de qué observaciones se tomen como independientes." >}}

Los dos intervalos rodean la misma media, pero el segundo es tan estrecho que deja fuera el efecto verdadero, 0,02. Lo que falla es el supuesto de independencia; entre el multiplicador $t$ y el normal hay poca diferencia. Y no fue mala suerte de ese panel. En 4.000 paneles nuevos, los intervalos por usuario contuvieron la media verdadera el **94,65 %** de las veces, muy cerca de lo que promete su etiqueta, y los ingenuos, el **50,28 %**. (Los errores estándar de Monte Carlo son de unos 0,36 y 0,79 puntos porcentuales. Son frecuencias de esta simulación, no estimaciones de cobertura para un producto real.)

Corregir la dependencia no siempre cambia la conclusión. En este panel los dos intervalos están por encima de cero, así que la dirección es la misma, y lo que cambia es cuánta precisión creemos tener. Si hubiéramos declarado que solo una ganancia de 0,025 justifica el despliegue, el límite inferior ingenuo la superaría y el otro no. (Ese umbral es un ejemplo de regla de decisión; no sale de los datos.)

Contar por usuario también puede fallar. Las sesiones compartidas, las organizaciones que se superponen o un choque común que afecte al evaluador pueden romper la independencia entre usuarios. Si unos tienen más tareas que otros, darle el mismo peso a cada usuario y dárselo a cada respuesta estiman cantidades distintas. Con resultados no normales y pocos grupos se pierde la cómoda justificación exacta. Y con el intervalo correcto, una muestra que no representa a los usuarios o una rúbrica que premia respuestas sin respaldo siguen estando mal.

## Qué compra un tercer intento

Volvamos al agente que acertó a la tercera. La generación de código tiene una métrica para eso, pass@k: hay éxito si al menos uno de `k` candidatos pasa las pruebas especificadas. [Chen y colaboradores](https://arxiv.org/html/2107.03374v1) la estudian en la sección 3 y el apéndice A de *Evaluating Large Language Models Trained on Code*. Con `n ≥ k` candidatos generados para un problema y `c` que pasan, su estimador es

$$\widehat{\mathrm{pass@}k}=1-\frac{\binom{n-c}{k}}{\binom{n}{k}}.$$

El cociente es la proporción de subconjuntos de `k` candidatos en los que fallan todos, y vale cero cuando fallaron menos de `k`. Uno menos ese cociente es, para los candidatos que tenemos registrados, la probabilidad exacta de que pase al menos uno si sacamos `k` al azar y sin reemplazo. Si además las generaciones son independientes y tienen la misma distribución, también estima sin sesgo el éxito en `k` intentos nuevos. No hace falta una cuenta larga para verlo: cada subconjunto reúne ensayos independientes con la misma probabilidad de falla, así que el indicador de que fallen todos tiene esperanza `(1 − p)^k`, y el promedio de los subconjuntos también.

Tienta un atajo, que es poner `c/n` en la fórmula conocida de los ensayos independientes:

$$\widetilde{\mathrm{pass@}k}=1-(1-c/n)^k.$$

La diferencia es pequeña y no es inocente. Con un presupuesto de tres intentos, `k = 3`, y diez candidatos de los que pasan dos, el estimador por subconjuntos da **0,5333** y el atajo, **0,4880**. Para grupos nuevos con una probabilidad real de 0,20 por intento, sus valores esperados son 0,4880 y **0,45056**, por sumas finitas exactas; en cuanto `k > 1`, el atajo se queda corto en promedio. Las [notas de cálculo](/examples/luck-study.zip) dan la demostración y distinguen ese sesgo del error de una estimación concreta.

Partir del promedio del benchmark tampoco funciona. Dos problemas con el mismo peso, uno imposible y otro seguro, promedian 0,50 con cualquier presupuesto, y la fórmula de dos intentos aplicada a ese promedio da 0,75. Cuando la dificultad es desigual hay que calcular pass@k en cada problema y promediar después, con los pesos declarados.

Un agente que lee la prueba fallida antes de reparar su respuesta ya está en otro proceso, y una caída del servicio o una caché compartidas también atan unos intentos con otros. La fórmula sigue describiendo el grupo registrado. Para saber cómo le iría a un agente así hay que evaluar trayectorias adaptativas completas, con su política especificada. (El estimador exige además `k ≤ n`.)

La métrica da por hecho, por último, que alguien sabe reconocer al candidato correcto. Si el producto tiene que elegir una respuesta sin pruebas ocultas, informa con qué frecuencia acierta la elegida, además de con qué frecuencia había una buena, e incluye todas las llamadas, la latencia y el costo. Un tercer intento puede valer lo que cuesta, y entonces el beneficio es del procedimiento con ese presupuesto, no de la respuesta que salió bien.

## Un conjunto de prueba puede dejar de ser nuevo

Un benchmark puede no aparecer en el script de ajuste de hoy y haber influido de todos modos en el sistema: por la exposición en el entrenamiento, por explicaciones de respuestas copiadas, durante el desarrollo del evaluador o a fuerza de refinar los prompts. Decir que se guardó solo para la prueba es afirmar algo sobre todo ese proceso, y hay que poder sostenerlo.

[Oren y colaboradores](https://arxiv.org/html/2310.17623v2) proponen una prueba de contaminación que compara la verosimilitud de la secuencia canónica con la de secuencias barajadas, con garantías bajo un supuesto de intercambiabilidad. Ellos mismos señalan que no se sabe si los benchmarks reales cumplen ese supuesto y que la contaminación puede ir más allá de la exposición literal, así que un resultado negativo no certifica una generalización limpia. En la práctica, yo conservaría la procedencia del dataset y las notas de exposición, separaría de la confirmación el desarrollo de los prompts y del juez, y usaría tareas objetivo recién recogidas cuando sea posible.

Un conjunto de prueba también se gasta sin que nadie entrene con él. Vemos las fallas y redefinimos el timeout, quitamos tareas incómodas, reemplazamos al juez o cambiamos lo que cuenta como respaldo. [Gelman y Loken](https://stat.columbia.edu/~gelman/research/unpublished/p_hacking.pdf) lo llaman *garden of forking paths*, el jardín de senderos que se bifurcan, y explican por qué unas decisiones que dependen de los datos crean un problema de multiplicidad aunque al final se haga un solo análisis. A un equipo de ingeniería le toca registrar esas decisiones como desarrollo y confirmar después el procedimiento con evidencia que no las haya guiado.

Los datos que ya existen se pueden seguir usando. Una comprobación predictiva a posteriori o un análisis exploratorio de errores los necesitan para preguntar dónde falla un modelo. El problema es presentar esa misma evidencia como confirmación intacta de la revisión que ayudó a producir.

## Cada pregunta pide su evidencia

Una única «puntuación de suerte» revolvería todo lo anterior. Un modelo puede superar las expectativas un día sin que su política tenga ninguna ventaja promedio. Una política puede mejorar el promedio y perjudicar a un subgrupo, y un error promedio bajo puede convivir con una tasa inaceptable de fallas graves. Cada pregunta tiene su propio objeto estadístico:

| Pregunta | Objeto estadístico | Evidencia necesaria |
| --- | --- | --- |
| ¿Fue favorable este resultado en relación con nuestra predicción? | Un exceso, un rango o una cola realizados bajo una distribución predictiva congelada | Una referencia prospectiva defendible y un resultado definido |
| ¿Qué diferencias se reproducen entre ocasiones? | Componentes de varianza poblacional y un coeficiente de confiabilidad propio del diseño | Unidades y ocasiones repetidas, con los choques compartidos representados |
| ¿Sobrevive el resultado a cambios creíbles? | Un contraste de políticas a través de perturbaciones especificadas | Variantes emparejadas de las tareas y un conjunto explícito de perturbaciones o una ley de muestreo |
| ¿Cambiar la política mejora los resultados esperados? | Un contraste causal como $\mathbb E[Y(1)-Y(0)]$ | Un diseño de intervención o supuestos de identificación defendibles |
| ¿Quién recibe una exposición o unas condiciones iniciales favorables? | Una distribución del acceso y de los resultados entre grupos definidos | Cobertura del proceso de oportunidades; evidencia causal para afirmar mecanismos |
| ¿Es aceptable la política ante la variación futura? | Pérdida esperada, riesgo de cola y probabilidades de falla especificadas | Evaluación repetida relevante, incertidumbre y una regla de decisión explícita |

La cuarta, la causal, merece una pausa. En el lenguaje de los resultados potenciales, $Y_i(1)$ e $Y_i(0)$ son lo que experimentaría la unidad $i$ con cada una de las dos políticas, y para un mismo evento solemos ver solo uno. La asignación aleatoria puede identificar el contraste promedio, con supuestos adecuados, pero el resultado que le falta a cada unidad no aparece por grande que sea la muestra. [*Causal Inference: What If*, de Hernán y Robins](https://miguelhernan.org/whatifbook), explica en los capítulos 1–3 lo que su enfoque estándar de ajuste les exige a los datos observacionales: intercambiabilidad, positividad y consistencia, para intervenciones bien especificadas. (Otras estrategias de identificación usan otros supuestos.) Si en un experimento de IA cambias a la vez el modelo, el retriever, el presupuesto y la rúbrica, estás probando el paquete, y sin un diseño adicional no sabrás qué pieza ayudó.

Un benchmark pareado tampoco resuelve el contrafactual de una persona. Podemos pasar el mismo prompt registrado por los dos sistemas, pero puede que ninguno reproduzca lo que el usuario habría hecho en una conversación en vivo. Emparejar sostiene una comparación acotada, y para llevarla al despliegue hacen falta más supuestos.

## Un experimento con cuatro políticas

Pongamos un caso. Un agente de soporte puede usar memoria recuperada y puede reintentar una operación que falló en una herramienta. Un diseño factorial pequeño cruza la memoria, desactivada o activada, con un presupuesto de una o tres llamadas. Salen cuatro políticas especificadas de antemano, que es muy distinto de describir después la ejecución que salió bien. El modelo, las instrucciones de la tarea y las reglas del resultado quedan fijos, para que los contrastes aíslen estos dos cambios y su interacción.

Los entornos de evaluación se muestrean de forma independiente, y en cada uno corren las cuatro políticas desde el mismo snapshot inicial, en orden aleatorio y con el estado restaurado entre una y otra. Un entorno incluye el caso del usuario, la versión de la base de conocimiento, el estado de la cuenta y el proceso estipulado para las fallas de las herramientas. Dentro de ese bloque, empareja las ejecuciones con entradas aleatorias planificadas cuando el entorno lo permita; entre bloques, muestrea entornos nuevos. Si repites muchas veces un snapshot favorable, sabrás cuánto varía la ejecución en ese snapshot, y seguirás sin saber cómo le irá en casos nuevos.

| Capa del diseño | Qué congelar o variar a propósito | Evidencia que se conserva |
| --- | --- | --- |
| Política | Memoria desactivada o activada × presupuesto de reintentos de una o tres llamadas; reglas fijas de parada y selección | Hash de la política, intentos completos, salida seleccionada, costo e infracciones |
| Entorno independiente | Casos nuevos y estados iniciales de un procedimiento de muestreo declarado | Identidad del caso, hash del snapshot, peso de muestreo, usuario u organización compartidos |
| Entradas aleatorias dentro de un bloque | Cintas separadas para las fallas de herramientas, las respuestas simuladas y la generación cuando se pueda controlar | Claves de los eventos, valores de las entradas aleatorias, salidas reales del modelo y resultados de las herramientas |
| Evaluador | Rúbrica y configuración del juez congeladas; etiquetas ocultas y orden de respuestas balanceado | Cada juicio, los desacuerdos sin resolver, la evidencia de referencia y la auditoría humana |

De ahí se estiman el contraste de la memoria en cada presupuesto de reintentos, el de los reintentos con y sin memoria, y la interacción entre los dos. Se promedian sobre la distribución objetivo de entornos, con la incertidumbre agrupada en el nivel que se muestreó de forma independiente. Las repeticiones del juez y las generaciones adicionales son mediciones dentro de ese diseño y no cuentan como mundos nuevos, por lo que ya vimos con el entorno compartido del primer ensayo y con las 480 respuestas de este.

### Perturbaciones decididas de antemano

Antes de la confirmación, especifica variaciones plausibles: redacciones equivalentes de una tarea, una degradación acotada de la recuperación, retrasos definidos o un patrón documentado de fallas de herramientas. Aplícaselas por igual a todas las políticas e informa qué contrastes sobreviven. Con un conjunto fijo puedes hablar de sensibilidad, y del peor caso, dentro de ese conjunto. Para estimar una probabilidad de falla hacen falta además una ley de muestreo y unos pesos que conecten las variaciones con las condiciones objetivo; unas cuantas perturbaciones convenientes no dan para tanto.

### Lo que una semilla no guarda

Si una política hace una llamada adicional, puede consumir un número aleatorio de más, y la siguiente extracción gobernará un evento distinto en la otra rama. La semilla es la misma y los mundos ya no lo son. Usa flujos aleatorios separados para mecanismos separados y, cuando tenga sentido, ata la aleatoriedad del entorno a una identidad estable de cada evento, en lugar de a la siguiente posición de un generador global. Documenta ese acoplamiento, que debe preservar el proceso marginal del entorno de cada política y puede aumentar o reducir la varianza del contraste. A veces las historias divergen tanto que los eventos no se pueden emparejar. En ese caso, reconoce el límite antes que obligar a dos llamadas sin relación a compartir una extracción.

Con un modelo alojado hay otro límite. [Los experimentos de inferencia de Thinking Machines Lab](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) muestran cómo cambiar el tamaño del lote puede alterar los resultados numéricos sin que cambie la solicitud, así que la semilla de quien hace la llamada no controla todas las condiciones del servicio. Registra las salidas devueltas, los identificadores del modelo, los parámetros de la solicitud, las marcas de tiempo y la revisión del servicio, si está disponible, e informa la fidelidad de reproducción que observaste. No la des por exacta solo porque la temperatura es cero o las semillas coinciden.

### Volver a ejecutar en un entorno válido

De un timeout registrado, conserva la solicitud, los argumentos, la versión de la herramienta, la respuesta o excepción, el tiempo transcurrido y el estado antes y después de la llamada. Reproducir esas entradas sirve para verificar el harness de pruebas, pero todavía no revela qué habría hecho otra política.

Para averiguarlo hay que intervenir. Se restaura un estado inicial válido, se cambia la regla de reintentos, o la que decide qué hacer con una memoria no confiable, y se vuelven a ejecutar las decisiones posteriores en varias continuaciones, con las mismas condiciones de falla. (También se puede quitar un elemento de la memoria, o reemplazar el timeout por una respuesta exitosa, pero eso contesta otra pregunta: qué habría pasado con otra memoria, o sin la falla.) La respuesta registrada de una herramienta se reutiliza solo cuando coinciden la solicitud y el estado relevante. Si la nueva política hace otra pregunta o modifica la cuenta, usa un sandbox con estado, o un simulador especificado de forma explícita, que pueda producir una respuesta válida. Darle la siguiente respuesta de la rama anterior puede fabricar un contrafactual que el entorno nunca habría producido.

(Hay un preprint reciente, [*Causal Agent Replay*, de Shah](https://arxiv.org/html/2606.08275v1), que explora esas distribuciones de continuaciones con validación causal sintética y herramientas simuladas. Lo dejo como lectura; no valida empíricamente este protocolo.)

Volver a ejecutar los pasos posteriores también vuelve a sortear su aleatoriedad, a menos que un acoplamiento defendible la mantenga fija. Di si el contraste apunta al efecto total de una política sobre continuaciones nuevas o a una intervención más condicional. Un simulador puede identificar contrastes con sus propios mecanismos, pero no reconstruir la trayectoria de un usuario real que recibió otra respuesta. Valida sus comportamientos importantes con interacciones que no se usaron para ajustarlo y, cuando corresponda, confirma con una asignación prospectiva en vivo las mejoras que importan.

### El juez se congela con todo lo demás

Una rúbrica elegida porque favorece a una política en resultados que ya vimos convierte al juez en otro ganador seleccionado. Congela su modelo, su prompt, la rúbrica, el material de referencia y la regla de agregación antes de la confirmación. Oculta las etiquetas de las políticas, balancea el orden de las salidas pareadas, conserva los juicios replicados y decide por adelantado qué harás con los empates y los desacuerdos. [Zheng y colaboradores](https://arxiv.org/html/2306.05685v4) documentan sesgos de posición y de verbosidad en sus condiciones. Repetir un juez permite estimar cuánto varía; sus errores sistemáticos se repiten con él.

Prefiere comprobaciones ejecutables para los cambios de estado de las herramientas, y respaldo verificable en las fuentes, cuando correspondan al resultado. Audita una muestra a ciegas contra una revisión humana independiente. Y mantén a la vista, por separado, la incertidumbre del desempeño, el desacuerdo del evaluador y los conteos de fallas graves, porque se arreglan de maneras distintas.

## Que el sistema diga cuánto duda

El propio sistema puede declarar su incertidumbre, y también eso se evalúa. Si informa una probabilidad $q$ para un evento binario $Y$, la pérdida de Brier es $(q-Y)^2$, y con una probabilidad verdadera $p$,

$$\mathbb E[(q-Y)^2]=p(1-p)+(q-p)^2.$$

El primer término es la variación del resultado, irreducible en este modelo de Bernoulli. El segundo penaliza alejarse de la probabilidad verdadera, de modo que la pérdida esperada tiene un mínimo único en $q=p$. En promedio, lo mejor es informar la probabilidad que uno cree: eso es lo que define a una regla de puntuación propia, y [Gneiting y Raftery](https://sites.stat.washington.edu/people/raftery/Research/PDF/Gneiting2007jasa.pdf) dan la teoría general para distribuciones predictivas. Que un evento raro ocurra una vez no vuelve equivocado el pronóstico anterior, ni acertar un resultado vuelve confiable un pronóstico con exceso de confianza.

En la práctica no conocemos $p$. Hacen falta predicciones repetidas sobre casos que el sistema no haya visto, con su incertidumbre, y comprobaciones de calibración que la dependencia y las poblaciones cambiantes complican. Y la seguridad con que habla un modelo de lenguaje no es automáticamente una probabilidad calibrada: necesitamos un evento definido y evidencia que conecte una cosa con la otra.

## Siete decisiones que se escriben antes

De todo lo anterior salen siete cosas que el equipo puede dejar por escrito:

1. **Qué se mide, y en quién.** La unidad, el horizonte, qué resultado se prefiere y a qué usuarios y tareas se refiere la afirmación. La respuesta final de un agente, su trayectoria completa, el costo y las fallas graves son resultados separados.
2. **Contra qué se compara.** La línea base, el presupuesto, la información, los supuestos predictivos y la incertidumbre estimada. Congelarlos antes de la confirmación impide que el resultado elija su propia referencia. Si son los que importan es otra cosa: hay que probar también otras referencias y otros pesos de tareas que sean defendibles.
3. **Qué se cambia.** La memoria, los reintentos, la abstención o el comportamiento de las herramientas, sin mezclarlos con las variaciones del entorno que sirven para someter el resultado a estrés. Y qué mecanismos supone fijos la comparación.
4. **Qué se repite.** Los entornos independientes, las tareas reutilizadas y las repeticiones de generación, para estimar lo que se reproduce y lo que es de la ocasión cuando el diseño lo permita. Un barrido de semillas mide solo la variación de ejecución en sus casos; [Bouthillier y colaboradores](https://arxiv.org/html/2103.03098v1) demuestran por qué las fuentes de varianza de un benchmark merecen examinarse por separado.
5. **Qué se guarda.** Las configuraciones, las fallas, las exclusiones, las reglas de parada y las revisiones del evaluador. El procedimiento seleccionado se confirma con evidencia que esa búsqueda no haya tocado, o con un diseño que tenga en cuenta la inspección: [Cawley y Talbot](https://www.jmlr.org/papers/v11/cawley10a.html) explican cómo la selección se sobreajusta a un criterio ruidoso.
6. **Quién juzga, y quién revisa al juez.** El evaluador congelado, la muestra con que se audita y los casos, ajenos al desarrollo, en los que se comprueban la predicción y la calibración, incluidos los subgrupos que importan. El desacuerdo entre jueces no es incertidumbre de muestreo, y las dos cosas se informan aparte.
7. **Qué se decidirá.** La mejora que importaría, las fallas inaceptables, el costo de reunir más evidencia y si la decisión sobrevive a cambios en la referencia, la dependencia y las condiciones objetivo.

## Lo que el equipo podría contestar

Con ese diseño, el equipo del agente que acertó a la tercera podría decir cuánto aporta la memoria y cuánto los reintentos, qué parte de la variación se reproduce y qué fallas evita un cambio que está en sus manos. No podría decir cuánto de aquel acierto fue mérito. La confiabilidad indica qué parte de la variación persiste; llamar habilidad a esa parte, o dividir el logro de una persona en una porción merecida y otra accidental, exige otro argumento.

Una ejecución afortunada muestra una posibilidad que vale la pena examinar. Para desplegar hace falta saber con qué frecuencia el procedimiento completo ayuda a los usuarios previstos, cuánto cuesta y cómo se comporta en los entornos donde falla. Y si la evidencia no alcanza, hay que mirar de dónde viene la incertidumbre antes de pedirle más generaciones al modelo. En este ejemplo viene sobre todo de los usuarios, y sumar usuarios, aunque cueste más, es lo único que encoge los tres términos de la fórmula.

El [paquete del estudio](/examples/luck-study.zip) contiene todos los cálculos, los resúmenes de los datos sintéticos, las figuras, las notas sobre las fuentes y las decisiones de la revisión crítica.

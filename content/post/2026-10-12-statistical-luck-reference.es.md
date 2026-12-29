---
author: Carlos Daniel Jiménez
date: 2026-10-05T09:00:00-05:00
publishDate: 2026-10-05T09:00:00-05:00
lastmod: 2026-10-05T10:29:17-05:00
title: "¿Qué puede entender la estadística por suerte?"
description: "Que algo sorprenda y que sea afortunado son juicios distintos. Una explicación estadística de la suerte debe examinar la distribución de referencia, las oportunidades observadas y el límite de lo que se controla."
categories: ["Applied Statistics"]
tags: ["statistics", "luck", "uncertainty", "evaluation"]
series: ["Una explicación estadística de la suerte"]
slug: statistical-luck-reference
draft: false
math: true
images: ["/img/luck/reference-distributions.png"]
socialImageAlt: "Tres distribuciones de referencia asignan distintas probabilidades de cola superior a quince éxitos en veinte intentos"
readerGuide:
  summary: "Un resultado necesita una comparación justificada. Este ensayo conecta las clases de referencia, la sorpresa, la fragilidad y el control, y luego muestra cómo los datos reales y los mejores diseños experimentales afinan esas preguntas."
  scope: "Lectura de fuentes primarias, cálculos exactos de probabilidad y un análisis reproducible de los conteos públicos de admisiones de Berkeley. Sensibilidad a la referencia, diseño con lotes repetidos y contrastes de intervención."
  resources:
    - label: "Descargar el código, los resultados y las notas de investigación"
      url: "/examples/luck-study.zip"
---

Quince éxitos en veinte intentos. Antes de saber nada más, dan ganas de admirar a quien los consiguió. Al enterarnos de que la tasa de éxito habitual es de un medio, quizá empecemos a hablar de buena fortuna. Al enterarnos de que es de siete décimos, el mismo registro parece bastante menos excepcional.

En el conteo observado no cambió nada. Lo que cambió fue la historia que estábamos dispuestos a contar antes de verlo.

Ahí tiene que empezar una explicación estadística de la suerte. Un resultado no trae consigo su propia distribución de probabilidad. Nosotros ponemos la población, el conjunto de información, el modelo y el juicio sobre qué resultados importan. Si esas decisiones quedan ocultas, la palabra *suerte* puede hacer que una explicación suene precisa y dejar sin especificar sus compromisos más importantes.

Este es el primero de tres ensayos. Quiero encontrar una representación estadística útil de la suerte, poner a prueba cómo la distorsionan la selección y la ventaja acumulada, y después preguntar qué debería cambiar en la evaluación del machine learning y de los sistemas de IA. Busco una forma defendible de razonar, no un número que divida una vida en porciones merecidas e inmerecidas.

{{< luck-series >}}

## El problema de la clase de referencia

La elección tiene un nombre establecido: el **problema de la clase de referencia**. Una misma unidad pertenece a varias poblaciones, y cada una puede sustentar una probabilidad distinta. En [*The Logic of Chance* de Venn, capítulo IX](https://www.gutenberg.org/cache/epub/57359/pg57359-images.html), el problema aparece en la pertenencia de una persona a clases que se superponen. [El análisis de Hájek](https://www.fitelson.org/probability/hajek_rc.pdf) examina la propuesta de Reichenbach de usar la clase más estrecha que tenga estadísticas confiables, y las dificultades que deja: las clases relevantes no tienen por qué estar anidadas, y la confiabilidad necesita justificación.

Para una predicción, elige mecanismos comparables y una población relevante para la decisión, y después prueba la sensibilidad a alternativas defendibles. Declarar la comparación por adelantado la protege de la mirada retrospectiva. Su relevancia todavía necesita un argumento. Un modelo de línea base con los mismos tokens, el desempeño humano y el proceso que un agente reemplazaría responden preguntas distintas, aunque usen la misma puntuación.

## Una palabra que hace varios trabajos distintos

Usamos *suerte* para una sorpresa favorable, para las circunstancias que alguien no controla y para las consecuencias de asumir un riesgo. Esos significados se superponen, pero no son equivalentes.

Una persona puede heredar un acceso confiable a la educación. Esa ventaja puede ser muy predecible a partir de sus circunstancias y, aun así, estar fuera de su control. Un sistema puede dar una respuesta inesperadamente buena porque su evaluación omitió un subgrupo fácil. Esa sorpresa puede reflejar un modelo defectuoso del experimento. Una decisión cuidadosa puede tener un mal resultado sin haber sido una mala decisión.

[La discusión de Frank Knight sobre riesgo e incertidumbre](https://www.econlib.org/library/Knight/knRUP.html?chapter_num=9) es útil aquí: un cálculo de probabilidad presupone que podemos dar cuenta, de manera defendible, de las posibilidades relevantes. Su distinción advierte contra tratar una situación única y mal comprendida como si fuera una apuesta conocida y repetida. En esta serie voy a expresar de todos modos las creencias inciertas con probabilidades. Es una decisión de modelado contemporánea, acompañada de la advertencia de Knight sobre su justificación.

También hay una pregunta ética que la probabilidad no resuelve. El comienzo de [«Moral Luck», de Thomas Nagel](https://www.cambridge.org/core/books/abs/mortal-questions/moral-luck/A3EEA631B0CA6F1A322A56E85FB77DB4), pone el juicio moral en tensión con las consecuencias que el agente no controla. Lo tomo como un límite de esta serie: describir la distribución de las consecuencias no puede decidir, por sí solo, qué merece una persona.

Las explicaciones contemporáneas agregan otra distinción. [La explicación modal de Pritchard](https://escholarship.org/content/qt4560725q/qt4560725q.pdf) pregunta con qué facilidad pudo no haber ocurrido un evento en alternativas cercanas, con las condiciones iniciales relevantes fijas. La cercanía modal se refiere a la similitud; no es en sí misma una probabilidad. [Riggs defiende una explicación basada en el control](https://academic.oup.com/book/32937/chapter-abstract/278522547) frente al enfoque modal. Son explicaciones rivales, no dos definiciones intercambiables.

Para una investigación aplicada voy a hacer tres preguntas relacionadas: qué tan inesperado fue el resultado bajo una referencia justificada, qué tan frágil es ante perturbaciones especificadas y creíbles, y qué acciones factibles podrían cambiarlo. Una prueba de perturbación vuelve concreta la segunda pregunta. Llamar probabilidad a su frecuencia de fallas exige una distribución de muestreo explícita sobre las perturbaciones, algo más que juzgar que las alternativas son cercanas.

Para mantener esas preguntas a la vista, considera un resultado generado por

$$Y=g(A,X,U).$$

Aquí $A$ denota una acción especificada, $X$ las circunstancias que decidimos representar y $U$ las entradas restantes. Llamar «suerte» a todo $U$ sería prematuro. Puede incluir una habilidad no medida, el error de un instrumento, una restricción institucional omitida o un evento realmente impredecible. Incluso el límite entre $A$ y $X$ depende del actor y del horizonte de tiempo: un equipo de despliegue puede cambiar un protocolo de evaluación este mes, pero no puede cambiar qué usuarios existían el año pasado.

Esta representación se vuelve útil cuando especificamos los procesos y las intervenciones que debe describir.

## La sorpresa y el control son dos preguntas distintas

Una desviación favorable respecto de un pronóstico aporta evidencia sobre la sorpresa. El control práctico se refiere a qué acciones y circunstancias podía cambiar el actor. Voy a mantener separadas las dos preguntas: **¿qué tan favorable e inesperado fue el resultado bajo la predicción declarada?** Y **¿qué circunstancias con consecuencias estaban fuera del control práctico de este actor?** Sus respuestas pueden nutrir una explicación de la suerte, pero ninguna proporciona la otra.

Una posición inicial con muchos recursos puede ser predecible y, aun así, estar fuera del control de quien la recibe. La mejora deliberada de un equipo puede sorprender a un observador cuyo pronóstico omitió el cambio de procedimiento. En el primer caso, que haya poca sorpresa predictiva no borra la buena fortuna. En el segundo, la sorpresa no la demuestra. Estas clasificaciones dependen del actor, de las acciones factibles y del horizonte de tiempo; el control suele ser parcial, no binario.

{{< figure src="/img/luck/prediction-and-control.svg" alt="Un diagrama conceptual separa si una entrada o circunstancia es esperada bajo la referencia de si está dentro del control práctico de un actor." caption="Fuentes hipotéticas de variación, no clasificaciones causales de resultados completos. La predicción se refiere a un conjunto de información; el control práctico, a un actor y a un horizonte de tiempo. Muchos casos reales tienen un control mixto." >}}

Para la parte estadística, declara el resultado y la predicción antes de observar. Para la parte del control, describe el proceso y busca evidencia sobre sus mecanismos. Uso buena o mala suerte para las contingencias favorables o desfavorables que quedan fuera del control práctico, y trato las cantidades que siguen como descripciones de la predicción. Este uso de trabajo no agota los significados filosóficos de la suerte.

## Medir el exceso predictivo

Sea $I_0$ la información disponible antes de observar y $M$ los supuestos del modelo. Primero declara la distribución predictiva

$$Y\mid A,I_0,M \sim F_0.$$

Si los valores más altos son preferibles y la esperanza existe, una cantidad descriptiva elemental es

$$D=y-\mathbb E[Y\mid A,I_0,M].$$

Llamo a $D$ el **exceso predictivo**. Responde cuánto superó el resultado su expectativa declarada, en las unidades del resultado. Una versión estandarizada divide por la desviación estándar predictiva cuando esa cantidad es finita y distinta de cero. Ninguna de las dos es una proporción causal del éxito, y un exceso positivo no es automáticamente buena suerte. Cambiar el modelo puede cambiar ambas.

Un percentil responde otra pregunta. Para un resultado discreto uso el rango de distribución media

$$R(y)=\Pr(Y\lt y\mid A,I_0,M)+\tfrac12\Pr(Y=y\mid A,I_0,M).$$

El peso de un medio trata los empates de forma simétrica; los rangos discretos resultantes no son exactamente uniformes. Una probabilidad de cola superior $\Pr(Y\ge y\mid A,I_0,M)$ describe la frecuencia de resultados al menos así de altos bajo la referencia. Su dirección debe elegirse de antemano; la atribución causal es un estimando aparte.

Cuando los valores más altos no siempre son mejores, define primero la utilidad o la pérdida. La misma respuesta puede ser rápida y dañina, cara y exacta, o aceptable para un usuario e inservible para otro. Un percentil de una métrica conveniente no es automáticamente un percentil de un resultado deseable.

## El mismo registro bajo tres referencias

Supón que los veinte intentos son independientes, cada uno con una probabilidad de éxito conocida $p$. Entonces $K\sim\operatorname{Binomial}(20,p)$, con media $20p$ y varianza $20p(1-p)$. La cola superior es una suma finita exacta:

$$\Pr(K\ge15)=\sum_{k=15}^{20}{20\choose k}p^k(1-p)^{20-k}.$$

| Probabilidad de éxito declarada | Éxitos esperados | Exceso observado en 15 | Probabilidad de 15 o más |
| --- | ---: | ---: | ---: |
| 0,50 | 10 | 5 | 2,07 % |
| 0,60 | 12 | 3 | 12,56 % |
| 0,70 | 14 | 1 | 41,64 % |

{{< figure src="/img/luck/reference-distributions.svg" alt="Tres distribuciones binomiales apiladas para veinte intentos con probabilidades de éxito 0,5, 0,6 y 0,7. Las barras de quince o más éxitos están resaltadas; sus probabilidades son 2,07, 12,56 y 41,64 por ciento." caption="Las barras naranjas muestran todo el evento de cola superior, K ≥ 15. Las distribuciones son referencias estipuladas, no estimaciones de la habilidad de las personas." >}}

La aritmética es sencilla. Lo difícil es elegir la referencia. ¿Debemos comparar a esta persona con principiantes, con profesionales experimentados o con gente que tiene un acceso parecido a las herramientas? ¿Debe compararse un sistema de IA con otro sistema bajo el mismo presupuesto, o con el proceso que reemplazaría? Esas elecciones expresan la pregunta que estamos haciendo. No se pueden recuperar solo a partir del número quince.

Hay otra trampa. Si estimamos $p$ con estos mismos veinte resultados y después juzgamos qué tan sorprendentes fueron bajo el valor ajustado, dejamos que la observación reescriba su propia expectativa. Para una evaluación prospectiva, ajusta con evidencia anterior, conserva la incertidumbre y congela la referencia antes de que lleguen los nuevos resultados.

Las oportunidades de notar un resultado también pertenecen a esa referencia. Con $p=0.50$, un grupo **preseleccionado** tiene una probabilidad del 2,07 % de lograr quince o más éxitos. Entre cien grupos independientes probados con esas mismas reglas, la probabilidad de que *al menos uno* alcance ese umbral es del **87,65 %**:

$$\Pr(\text{al menos un grupo alcanza el umbral})=1-(1-0.0206947)^{100}\approx0.8765.$$

El conteo no se volvió menos real. El proceso de observación pasó de seguir un grupo fijo a buscar entre cien. Este es el tipo de problema del denominador que subraya [el estudio de las coincidencias de Diaconis y Mosteller](https://www.stat.berkeley.edu/~aldous/157/Papers/diaconis_mosteller.pdf): la improbabilidad aparente depende de las oportunidades y las definiciones que produjeron el evento que notamos. Nuestro ejemplo numérico es un cálculo propio, no un resultado de su artículo. La dependencia entre grupos lo cambiaría.

## Una comparación real que cambia con la referencia

La [tabla pública UCBAdmissions de R](https://search.r-project.org/R/refmans/datasets/html/UCBAdmissions.html) registra 4.526 solicitudes a seis departamentos grandes de Berkeley en 1973, un subconjunto de las admisiones de la universidad. [El estudio original de Bickel, Hammel y O'Connell](https://doi.org/10.1126/science.187.4175.398) examinó cómo las distintas mezclas de departamentos complican las comparaciones agregadas. Uso los conteos publicados para un reanálisis descriptivo.

La tabla registra 1.198 admisiones entre 2.691 solicitudes con la etiqueta Male (hombre) y 557 entre 1.835 con la etiqueta Female (mujer). Esas tasas marginales son del 44,52 % y del 30,35 %. Ahora haz otra pregunta: ¿qué comparación resulta si ambos grupos se resumen con la **misma composición de departamentos**?

Para cada departamento d, toma su proporción de las 4.526 solicitudes como peso común. Aplica esos pesos a las tasas de admisión observadas de cada grupo en cada departamento:

$$r_s^{\mathrm{common}}=\sum_d w_dp_{sd},\qquad
w_d=\frac{N_{\mathrm{Male},d}+N_{\mathrm{Female},d}}{4526}.$$

| Composición de referencia | Tasa de admisión, hombres | Tasa de admisión, mujeres | Mujeres menos hombres |
| --- | ---: | ---: | ---: |
| La mezcla real de departamentos de cada grupo | 44,52 % | 30,35 % | −14,16 puntos porcentuales |
| Los mismos pesos combinados por departamento | 38,73 % | 43,00 % | +4,26 puntos porcentuales |

{{< figure src="/img/luck/reference-class-case.svg" alt="Tasas de admisión de Berkeley con las mezclas reales de departamentos y con pesos combinados comunes; el contraste agregado de mujeres menos hombres pasa de menos 14,16 a más 4,26 puntos porcentuales, mientras que las diferencias dentro de los departamentos tienen ambos signos." caption="Conteos publicados de la cohorte de 1973 en seis departamentos; la estandarización con pesos combinados es nuestra. La composición de referencia cambia la comparación descriptiva. Las tasas de cada departamento no cambian." >}}

La dirección cambia porque las preguntas son distintas. Las tasas marginales describen las mezclas reales de solicitudes; la estandarización compara los grupos con una mezcla común declarada. Ninguna reemplaza automáticamente a la otra. Una investigación sobre equidad debe justificar la composición que usa, sobre todo cuando el acceso y la desigualdad previa pueden influir en la elección de departamento.

Estos agregados no contienen calificaciones individuales ni decisiones de admisión contrafactuales. La inversión demuestra la importancia de la referencia; no demuestra que no hubiera discriminación ni mide la suerte de nadie. La comparación también varía por departamento: las tasas de las mujeres son más altas en A, B, D y F, y las de los hombres en C y E. El [análisis descargable](/examples/luck-study.zip) conserva las doce filas agregadas y calcula ambos resúmenes con aritmética racional exacta. Predecir lo que pasará con futuros aspirantes exigiría un modelo aparte de la comparabilidad entre cohortes.

## La incertidumbre sobre la probabilidad cambia la predicción

Supón que unos datos anteriores contenían doce éxitos en veinte ensayos. Supón también que, condicionados al mismo $p$, fijo pero desconocido, los ensayos anteriores y los posteriores son extracciones de Bernoulli independientes. Con una distribución a priori uniforme declarada, $p\sim\operatorname{Beta}(1,1)$, la distribución a posteriori es $p\mid\text{datos previos}\sim\operatorname{Beta}(13,9)$. Para un lote *nuevo* de veinte ensayos, integra sobre esa distribución a posteriori:

$$\Pr(K=k\mid\text{datos previos})={20\choose k}\frac{B(k+13,20-k+9)}{B(13,9)}.$$

La probabilidad predictiva de quince o más es del **19,09 %**. Compararla solo con el resultado plug-in anterior, 12,56 %, mezclaría dos cambios. La media a posteriori es $13/22$, un poco menos de 0,60. Podemos mostrar el cálculo intermedio:

| Tratamiento de la probabilidad | Media de éxitos en el nuevo lote | Probabilidad de 15 o más |
| --- | ---: | ---: |
| Fijar p en la proporción anterior, 0,60 | 12,00 | 12,56 % |
| Fijar p en la media a posteriori, 13/22 | 11,82 | 10,95 % |
| Integrar sobre la distribución a posteriori Beta(13; 9) | 11,82 | 19,09 % |

Las dos últimas filas tienen la misma media. Su diferencia aísla la consecuencia de conservar la incertidumbre a posteriori en lugar de tratar su media como conocida. Las varianzas de sus conteos son **4,83** y **8,83**, respectivamente. En términos más generales, para una media a posteriori $m$ y una varianza $v$, la varianza de $n$ nuevos ensayos de Bernoulli condicionales es

$$\operatorname{Var}(K\mid\text{datos previos})=nm(1-m)+n(n-1)v.$$

El segundo término expresa la incertidumbre que comparten las predicciones. No es una nueva interacción física entre los ensayos. Una varianza mayor tampoco implica que toda probabilidad de cola elegida deba aumentar; el aumento que se ve aquí corresponde a esta cola superior en particular.

{{< figure src="/img/luck/posterior-predictive.svg" alt="Las predicciones binomiales que fijan p en 13/22 y las predicciones beta-binomiales que integran Beta(13; 9) tienen la misma media, pero probabilidades de cola superior de 10,95 y 19,09 por ciento." caption="Mantén fija la media para examinar qué cambia al integrar sobre una probabilidad incierta. El evento sombreado es obtener quince o más éxitos en el nuevo lote." >}}

La distribución a priori uniforme y la verosimilitud con probabilidad fija son compromisos sobre ambos lotes. La sensibilidad a la distribución a priori y los cambios en la población forman parte de la evaluación de la predicción.

## Cuando se comparte un entorno

La dependencia abre otra vía hacia predicciones más amplias. Imagina que cada lote tiene su propio entorno, $P\sim\operatorname{Beta}(2.4,1.6)$, y que los veinte ensayos son independientes solo *condicionados* a ese entorno. Su probabilidad marginal de éxito sigue siendo $0.60$, pero el entorno compartido induce una correlación de $0.20$. La varianza del conteo es

$$\operatorname{Var}(K)=np(1-p)\{1+(n-1)\rho\}=23.04,$$

frente a 4,80 con independencia incondicional. Las matemáticas de la beta-binomial se parecen al cálculo anterior. Su interpretación es distinta: un modelo representa la incertidumbre sobre un parámetro fijo; el otro representa entornos cambiantes que comparte un lote. Una distribución de resultados amplia no nos dice, por sí sola, qué mecanismo la produjo.

{{< figure src="/img/luck/shared-environment.svg" alt="Los ensayos independientes Binomial(20; 0,6) se concentran cerca de doce éxitos; un entorno compartido Beta(2,4; 1,6) ensancha la distribución y conserva esa media." caption="Ambos modelos esperan doce éxitos. La exposición compartida cambia cuánta variación sobrevive a la agregación. Las varianzas de sus conteos son 4,80 y 23,04." >}}

Para la evaluación de IA, imagina respuestas recogidas durante la misma caída del servicio, la misma sesión o un lote de prompts inusualmente fácil. Pueden compartir condiciones que la aritmética de los ensayos independientes ignora. El ejemplo muestra un mecanismo que vale la pena investigar; la correlación elegida no es una estimación para ningún sistema desplegado.

## ¿Qué datos distinguirían los mecanismos?

Un solo conteo es un mal diseño para aprender sobre la variación entre lotes. Los lotes repetidos cambian la pregunta. Reúne lotes independientes, con sus entornos registrados y varios ensayos por lote, y conserva sus identidades en lugar de juntar todos los éxitos. Un modelo jerárquico puede representar

$$K_b\mid P_b\sim\operatorname{Binomial}(n,P_b),\qquad
P_b\sim\operatorname{Beta}(\alpha,\beta),\qquad
\mu=\mathbb E[P_b],\quad\tau^2=\operatorname{Var}(P_b).$$

Para lotes de igual tamaño, la varianza observable del conteo es

$$\operatorname{Var}(K_b)=n\mu(1-\mu)+n(n-1)\tau^2.$$

El primer término es la variación ordinaria de Bernoulli; el segundo es la variación en exceso que se comparte dentro de un lote. Con este modelo de beta común e independencia condicional, muchos lotes independientes con al menos dos ensayos cada uno nos permiten estimar tanto la media como ese exceso. Un ajuste por verosimilitud o bayesiano informa entonces la **heterogeneidad entre lotes** y la **incertidumbre sobre la media poblacional** como objetos separados. Más lotes mejoran nuestra estimación de la media; no vuelven idénticos unos entornos que de verdad son distintos. Con un solo ensayo por lote, estas observaciones binarias no contienen información interna del lote que permita identificar el componente adicional.

Este diseño distingue los modelos estipulados de p fijo y de entorno variable. Explicar la variación como una caída del servicio, como dificultad de las tareas o como drift exige los registros y el diseño correspondientes. Cruzar las mismas tareas con varios entornos ayuda a separar la mezcla de tareas de los efectos del entorno. En la evaluación de IA, conserva los identificadores de tarea y de sesión, las marcas de tiempo, las versiones de las herramientas y las ocasiones de repetición. Esos campos determinan qué comparación jerárquica pueden sostener los datos.

## Convertir el control en una pregunta de intervención

El control se vuelve operativo cuando nombramos un cambio factible. Sea A una política elegida antes del resultado, X las condiciones previas a la acción y U las entradas externas. Tratar la ecuación como un modelo estructural exige un compromiso más: el mecanismo del resultado sigue siendo aplicable cuando fijamos la acción de otra manera. Entonces

$$Y(a)=g(a,X,U),\qquad
\Delta=\mathbb E[Y\mid\operatorname{do}(A=a_1)]-
\mathbb E[Y\mid\operatorname{do}(A=a_0)].$$

La intervención fija una acción; condicionar solo selecciona las unidades que casualmente la tomaron. [La explicación de Pearl de los modelos causales estructurales](https://ftp.cs.ucla.edu/pub/stat_ser/r350.pdf) da un lenguaje formal a esta distinción. Define las políticas factibles, el presupuesto, el resultado y la población antes de estimar su contraste. La asignación aleatoria aporta evidencia sobre los efectos de una política. Las comparaciones observacionales necesitan una explicación defendible de los factores de confusión y de la superposición en las condiciones previas a la acción.

Para un agente, el cambio factible puede ser su política de reintentos. Evalúa políticas alternativas en entornos muestreados de forma independiente, con ejecuciones pareadas cuando un entorno de pruebas controlado lo permita. Inyecta una falla especificada de una herramienta y mide si la recuperación depende de la política. Ese experimento puede mostrar qué fallas cambia una acción y qué variación del entorno persiste bajo cada acción. El tercer ensayo desarrolla el protocolo de replay y sus supuestos.

Hemos pasado de declarar un límite alrededor del control a probar consecuencias concretas de cambiar las acciones. Es una evaluación causal de una intervención factible, no una partición universal de la agencia de una persona.

## Comprobar la referencia y aprender de ella

Un modelo declarado se vuelve creíble mediante comprobaciones que correspondan al uso que se le quiere dar. Para la predicción prospectiva, reserva lotes nuevos y compara sus frecuencias de eventos y la cobertura de sus intervalos con los pronósticos. Examina los subgrupos y las condiciones de despliegue relevantes; una buena calibración promedio puede esconder una mala referencia para la decisión que tienes entre manos.

El diagnóstico del modelo hace una pregunta relacionada. [La evaluación predictiva a posteriori de Gelman, Meng y Stern](https://stat.columbia.edu/~gelman/research/published/A6n41.pdf) compara las discrepancias observadas con datos replicados que genera el modelo ajustado. En el ejemplo de los lotes, conserva la identidad de cada lote en esas réplicas e inspecciona su dispersión o su agrupamiento. Ajustar y comprobar con los mismos datos es legítimo para este fin diagnóstico. Su área de cola se interpreta de otra manera que una probabilidad de sorpresa prospectiva o que un valor p frecuentista ordinario, con calibración uniforme.

Una falla orienta la siguiente investigación: quizá cambió la mezcla de tareas, los entornos varían o el pronóstico omitió una restricción conocida. Una mejor información puede explicar más variación sin cambiar las circunstancias mismas. Mejorar la predicción y tener control práctico siguen siendo logros distintos.

## Qué nos permite investigar esta explicación

Una explicación estadística de la suerte se vuelve útil cuando produce preguntas que un estudio puede responder. Enuncia la población y justifica su relevancia. Mide el resultado frente a la predicción prospectiva. Prueba cómo cambia el resultado ante perturbaciones creíbles. Usa observaciones repetidas para aprender qué variación persiste, e intervenciones para aprender qué cambian las acciones factibles.

Estas operaciones proporcionan estimandos distintos. La sorpresa favorable describe una realización en relación con una predicción. La reproducibilidad describe la variación entre unidades y ocasiones. El efecto de una política compara distribuciones bajo intervención. Mantenerlos separados permite que la investigación sea ambiciosa sin que una probabilidad de cola haga las veces de explicación causal.

El mismo resultado puede parecer excepcional bajo una referencia y ordinario bajo otra. La respuesta es examinar por qué cada comparación merece guiar la decisión. Esa es una tarea sustantiva de la estadística, con consecuencias para cómo evaluamos personas, modelos y procedimientos.

El [paquete del estudio](/examples/luck-study.zip) contiene los cálculos, la tabla pública de admisiones y su procedencia, las notas sobre las fuentes y el registro de la revisión crítica. El próximo ensayo examina qué revela un ganador seleccionado sobre el desempeño persistente y la variación favorable de la ocasión.

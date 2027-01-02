---
author: Carlos Daniel Jiménez
date: 2026-10-05T09:00:00-05:00
publishDate: 2026-10-05T09:00:00-05:00
lastmod: 2027-01-01
title: "Acertar quince de veinte puede ser una rareza o un día cualquiera"
description: "Acertar quince de veinte tiene un 2 % de probabilidad si lo habitual es la mitad, y un 42 % si es siete de cada diez. La suerte depende de cuál elijas."
categories: ["Applied Statistics"]
tags: ["statistics", "luck", "uncertainty", "evaluation"]
series: ["Una explicación estadística de la suerte"]
slug: statistical-luck-reference
draft: false
math: true
images: ["/img/luck/reference-distributions-es.png"]
socialImageAlt: "Acertar quince de veinte puede ser una rareza o un día cualquiera"
readerGuide:
  summary: "Quince aciertos en veinte intentos pueden ser una rareza o algo corriente, según con qué los compares. Este ensayo calcula cuánto mueve esa elección una probabilidad y, en un caso real, hasta el signo de una diferencia, y se pregunta qué habría que declarar antes de llamar suerte a un resultado."
  scope: "Cálculos exactos de probabilidad, lectura de fuentes primarias y un análisis reproducible de los conteos públicos de admisiones de Berkeley en 1973. Aquí no se mide la suerte de nadie. El argumento lo revisaron agentes de IA, no otra persona."
  resources:
    - label: "Descargar el código, los resultados y las notas de investigación"
      url: "/examples/luck-study.zip"
---

Alguien acierta quince de veinte. Dan ganas de admirarlo, y todavía no sabemos nada más. Si nos cuentan que lo habitual es acertar la mitad de las veces, empezamos a hablar de buena fortuna; si lo habitual es siete de cada diez, el mismo registro parece casi corriente.

El quince no ha cambiado. Cambió la historia que estábamos dispuestos a contar antes de verlo, y esa historia la ponemos nosotros: con qué población lo comparamos, qué sabíamos de antemano, qué modelo lo describe, qué resultados nos importaban. Cuando nada de eso se dice, la palabra *suerte* le presta a una explicación una precisión que no tiene.

Este es el primero de tres ensayos. Busco una manera defendible de hablar de la suerte con estadística, que no es lo mismo que un número para dividir una vida en una parte merecida y otra inmerecida. El segundo ensayo pone a prueba la idea cuando solo vemos a los ganadores, y el tercero pregunta qué debería cambiar en la evaluación del machine learning y de los sistemas de IA.

{{< luck-series >}}

## El mismo quince, tres probabilidades

Supón que los veinte intentos son independientes y que conocemos la probabilidad de éxito de cada uno, $p$. Entonces $K\sim\operatorname{Binomial}(20,p)$, con media $20p$ y varianza $20p(1-p)$, y la probabilidad de llegar a quince o más se calcula sumando seis términos:

$$\Pr(K\ge15)=\sum_{k=15}^{20}{20\choose k}p^k(1-p)^{20-k}.$$

| Probabilidad de éxito declarada | Éxitos esperados | Exceso observado en 15 | Probabilidad de 15 o más |
| --- | ---: | ---: | ---: |
| 0,50 | 10 | 5 | 2,07 % |
| 0,60 | 12 | 3 | 12,56 % |
| 0,70 | 14 | 1 | 41,64 % |

{{< figure src="/img/luck/reference-distributions-es.svg" alt="Tres distribuciones binomiales apiladas para veinte intentos con probabilidades de éxito 0,5, 0,6 y 0,7. Las barras de quince o más éxitos están resaltadas; sus probabilidades son 2,07, 12,56 y 41,64 por ciento." caption="En naranja, todos los resultados de quince aciertos o más (K ≥ 15). Las distribuciones son referencias estipuladas y no estiman la habilidad de nadie." >}}

La cuenta es fácil. Cuesta más elegir la fila. ¿Comparamos a esta persona con principiantes, con profesionales de experiencia o con gente que tuvo un acceso parecido a las herramientas? ¿Comparamos un sistema de IA con otro del mismo presupuesto o con el proceso al que vendría a reemplazar? Cada fila contesta una pregunta distinta, y el quince no nos va a decir cuál es la nuestra.

Tampoco es difícil hacerse trampa sin querer. Podríamos estimar $p$ con estos mismos veinte resultados y después preguntarnos qué tan sorprendentes fueron, y entonces el resultado habría escrito su propia expectativa. Para juzgar hacia adelante hay que ajustar el modelo con evidencia anterior, conservar la incertidumbre de ese ajuste y congelar la referencia antes de que lleguen los datos nuevos.

También podríamos olvidar cuántas veces miramos. Con $p=0{,}50$, un grupo **elegido de antemano** tiene una probabilidad del 2,07 % de lograr quince o más. Si probamos cien grupos independientes con las mismas reglas, la probabilidad de que *al menos uno* llegue es del **87,65 %**:

$$\Pr(\text{al menos un grupo alcanza el umbral})=1-(1-0{,}0206947)^{100}\approx0{,}8765.$$

El quince de ese grupo es tan real como el otro, solo que dejamos de seguir a un grupo y nos pusimos a buscar entre cien. [Diaconis y Mosteller](https://www.stat.berkeley.edu/~aldous/157/Papers/diaconis_mosteller.pdf) insisten en ese denominador en su estudio de las coincidencias: qué tan improbable nos parece algo depende de cuántas oportunidades hubo de notarlo y de qué habríamos aceptado como coincidencia. (La cuenta de los cien grupos es de este ensayo, no de su artículo, y cambiaría si los grupos dependieran unos de otros.)

## En Berkeley la diferencia cambia de signo

Con datos reales, la referencia puede hacer más que mover un porcentaje. La [tabla pública UCBAdmissions de R](https://search.r-project.org/R/refmans/datasets/html/UCBAdmissions.html) registra 4.526 solicitudes a seis departamentos grandes de Berkeley en 1973, una parte de las que recibió la universidad. [El estudio original, de Bickel, Hammel y O'Connell](https://doi.org/10.1126/science.187.4175.398), examinó cómo la mezcla de departamentos complica las comparaciones agregadas. Vuelvo a los conteos publicados solo para describirlos.

De 2.691 solicitudes con la etiqueta Male (hombre) se admitieron 1.198, y de 1.835 con la etiqueta Female (mujer), 557. Son el 44,52 % y el 30,35 %. ¿Qué quedaría de esa distancia si los dos grupos se resumieran con la **misma mezcla de departamentos**? Para saberlo, cada departamento d pesa lo que representa entre las 4.526 solicitudes, y esos pesos comunes se aplican a las tasas de admisión que tuvo cada grupo:

$$r_s^{\mathrm{common}}=\sum_d w_dp_{sd},\qquad
w_d=\frac{N_{\mathrm{Male},d}+N_{\mathrm{Female},d}}{4526}.$$

| Composición de referencia | Tasa de admisión, hombres | Tasa de admisión, mujeres | Mujeres menos hombres |
| --- | ---: | ---: | ---: |
| La mezcla real de departamentos de cada grupo | 44,52 % | 30,35 % | −14,16 puntos porcentuales |
| Los mismos pesos combinados por departamento | 38,73 % | 43,00 % | +4,26 puntos porcentuales |

{{< figure src="/img/luck/reference-class-case-es.svg" alt="Tasas de admisión de Berkeley con las mezclas reales de departamentos y con pesos combinados comunes; el contraste agregado de mujeres menos hombres pasa de menos 14,16 a más 4,26 puntos porcentuales, mientras que las diferencias dentro de los departamentos tienen ambos signos." caption="Conteos publicados de la cohorte de 1973 en seis departamentos, con una estandarización propia que usa los pesos combinados. Las tasas de cada departamento son las mismas en los dos resúmenes; lo que cambia es cuánto pesa cada una." >}}

Las mujeres pasan de estar catorce puntos por debajo a estar cuatro por encima, y no se movió una sola solicitud. Se movió la pregunta: las primeras tasas describen las solicitudes tal como se repartieron, y las segundas comparan a los dos grupos bajo una mezcla común. Ninguna sustituye a la otra. Quien investigue la equidad tiene que justificar qué composición usa, sobre todo porque el acceso y la desigualdad previa pueden influir en el departamento al que se postula cada quien.

El cambio de signo no demuestra que no hubiera discriminación. En la tabla no están las calificaciones de nadie, ni lo que se habría decidido en otras circunstancias, y dentro de los departamentos las diferencias van en los dos sentidos: la tasa de las mujeres es más alta en A, B, D y F, y la de los hombres, en C y E. El [análisis descargable](/examples/luck-study.zip) conserva las doce filas y calcula los dos resúmenes con aritmética racional exacta. Para predecir qué pasaría con futuros aspirantes haría falta otro modelo, uno que defienda que las cohortes son comparables.

## Elegir la clase de referencia es argumentar

Esta dificultad tiene nombre, el **problema de la clase de referencia**. Una misma persona pertenece a varias poblaciones a la vez, y cada una puede sostener una probabilidad distinta; así lo planteó [Venn](https://www.gutenberg.org/cache/epub/57359/pg57359-images.html) en el capítulo IX de *The Logic of Chance*. Reichenbach propuso quedarse con la clase más estrecha que tenga estadísticas confiables. [Hájek](https://www.fitelson.org/probability/hajek_rc.pdf) examina lo que esa salida deja sin resolver, porque las clases relevantes no siempre caben una dentro de otra y también hay que justificar que una estadística sea confiable.

Para una predicción, busca mecanismos comparables y una población que importe para la decisión, y prueba cuánto cambia el resultado con otras alternativas defendibles. Declarar la comparación por adelantado la protege de la mirada retrospectiva, pero todavía hay que argumentar que es la adecuada. Una línea base con los mismos tokens, el desempeño de una persona y el proceso que un agente reemplazaría contestan preguntas distintas, aunque las tres se midan con la misma puntuación.

## Sorprender y controlar son dos cosas

Le decimos *suerte* a una sorpresa favorable, a las circunstancias que uno no controla y a lo que pasa cuando uno se arriesga. Son significados que se superponen sin ser equivalentes. Quien hereda un buen acceso a la educación tiene una ventaja muy predecible a partir de sus circunstancias, y aun así no la controla. Un sistema puede sorprender con una buena respuesta porque su evaluación había omitido un subgrupo fácil, y ahí la sorpresa habla de un experimento mal planteado. Una decisión cuidadosa, en fin, puede salir mal sin haber sido una mala decisión.

Para no confundirlos ayuda escribir qué entra en un resultado:

$$Y=g(A,X,U).$$

Aquí $A$ es una acción concreta, $X$ son las circunstancias que decidimos representar y $U$ es todo lo demás. Sería apresurado llamar «suerte» a todo $U$, porque ahí puede haber una habilidad que nadie midió, el error de un instrumento, una restricción institucional que olvidamos o un evento de verdad impredecible. Hasta la frontera entre $A$ y $X$ se mueve según quién actúe y en qué plazo. Un equipo de despliegue puede cambiar su protocolo de evaluación este mes, pero no qué usuarios existían el año pasado.

Sobre ese resultado se pueden hacer dos preguntas. Una es **qué tan favorable e inesperado fue según la predicción declarada**, y para contestarla hay que declarar el resultado y la predicción antes de observar. La otra es **qué circunstancias con consecuencias quedaban fuera del control práctico de quien actuaba**, y esa pide describir el proceso, buscar evidencia sobre sus mecanismos y averiguar qué acciones factibles podrían cambiar lo que pasa. Empezar con muchos recursos puede ser predecible y seguir fuera del control de quien los recibe, y no por eso deja de ser buena fortuna. La mejora deliberada de un equipo, en cambio, puede sorprender a quien hizo el pronóstico sin saber que el procedimiento había cambiado, y esa sorpresa no prueba fortuna alguna. El control, además, suele ser parcial.

{{< figure src="/img/luck/prediction-and-control-es.svg" alt="Un diagrama conceptual separa si una entrada o circunstancia es esperada bajo la referencia de si está dentro del control práctico de un actor." caption="Fuentes de variación hipotéticas. Lo que se puede predecir depende de la información que se tenga; lo que se puede controlar, de quién actúa y en qué plazo. En muchos casos reales el control es parcial." >}}

La pregunta de la sorpresa tiene una condición que [Frank Knight](https://www.econlib.org/library/Knight/knRUP.html?chapter_num=9) dejó escrita: un cálculo de probabilidad supone que podemos dar cuenta, de manera defendible, de las posibilidades relevantes, y una situación única y mal comprendida no es una apuesta conocida que se repite. En esta serie expreso de todos modos las creencias inciertas con probabilidades. Es una decisión de modelado contemporánea, y su advertencia sigue en pie.

La del control tiene un límite, que tomo del comienzo de [«Moral Luck», de Thomas Nagel](https://www.cambridge.org/core/books/abs/mortal-questions/moral-luck/A3EEA631B0CA6F1A322A56E85FB77DB4). Ahí el juicio moral está en tensión con las consecuencias que el agente no controla, y describir cómo se distribuyen esas consecuencias no decide, por sí solo, qué merece una persona.

Tampoco hay acuerdo sobre qué es la suerte. [Riggs](https://academic.oup.com/book/32937/chapter-abstract/278522547) defiende una explicación basada en el control. [Pritchard](https://escholarship.org/content/qt4560725q/qt4560725q.pdf) prefiere preguntar con qué facilidad pudo no haber ocurrido un evento en alternativas cercanas, si se dejan fijas las condiciones iniciales relevantes, y con «cercanas» se refiere a parecidas, no a probables. Son explicaciones rivales, así que no se pueden usar como si fueran dos definiciones de lo mismo.

Para una investigación aplicada sumo una tercera pregunta, vecina de la de Pritchard: qué tan frágil es el resultado ante perturbaciones concretas y creíbles. Se puede contestar perturbando el sistema y contando las fallas. Esa frecuencia todavía no es una probabilidad; para llamarla así hay que decir de qué distribución salieron las perturbaciones, y que nos parezcan cercanas no alcanza.

En lo que sigue llamo buena o mala suerte a lo favorable o desfavorable que queda fuera del control práctico, y leo las cantidades estadísticas como descripciones de la predicción. No cubre todo lo que los filósofos llaman suerte.

## Cuánto se alejó de lo esperado

Sea $I_0$ la información que había antes de observar y $M$ los supuestos del modelo. Primero se declara la distribución predictiva:

$$Y\mid A,I_0,M \sim F_0.$$

Si los valores más altos son preferibles y la esperanza existe, la descripción más elemental de un resultado es

$$D=y-\mathbb E[Y\mid A,I_0,M].$$

Llamo a $D$ el **exceso predictivo**: cuánto superó el resultado lo que se esperaba de él, en sus propias unidades. El de nuestros quince aciertos es 5, 3 o 1, según la fila de la primera tabla. También se puede dividir por la desviación estándar predictiva, si es finita y distinta de cero. Un exceso positivo no es buena suerte por sí solo: no dice qué parte del éxito se debe a cada causa, y otro modelo puede cambiarlo.

Un percentil contesta otra pregunta, la del lugar que ocupa el resultado entre los que la referencia consideraba posibles. Para un resultado discreto uso el rango de distribución media:

$$R(y)=\Pr(Y\lt y\mid A,I_0,M)+\tfrac12\Pr(Y=y\mid A,I_0,M).$$

El peso de un medio reparte los empates de forma simétrica, y los rangos que resultan no son exactamente uniformes. La probabilidad de cola, $\Pr(Y\ge y\mid A,I_0,M)$, dice con qué frecuencia produce la referencia resultados al menos así de altos. Hay que elegir su dirección de antemano, y de las causas no dice nada: para eso hay que estimar otra cosa.

Cuando más alto no siempre es mejor, primero hay que definir la utilidad o la pérdida. La misma respuesta puede ser rápida y dañina, cara y exacta, o aceptable para un usuario e inservible para otro, y nada de eso se nota en un buen percentil de una métrica cómoda.

## No conocer la probabilidad ensancha el pronóstico

Hasta aquí $p$ se conocía. Supón ahora que solo tenemos unos datos anteriores, doce éxitos en veinte ensayos, y que $p$ es fija pero desconocida; condicionados a ella, los ensayos de antes y los de después son extracciones de Bernoulli independientes. Partamos de una distribución a priori uniforme, $p\sim\operatorname{Beta}(1,1)$, que antes de ver los datos trata como igual de plausibles todos los valores de $p$. Después de verlos, lo que creemos sobre $p$, la distribución a posteriori, es $p\mid\text{datos previos}\sim\operatorname{Beta}(13,9)$. Para predecir un lote *nuevo* de veinte ensayos hay que integrar sobre ella:

$$\Pr(K=k\mid\text{datos previos})={20\choose k}\frac{B(k+13,20-k+9)}{B(13,9)}.$$

La probabilidad de quince o más resulta ser del **19,09 %**. Comparar ese número con el 12,56 % de la primera tabla mezclaría dos cambios, porque la media a posteriori es $13/22$, un poco menos de 0,60. El paso intermedio los separa:

| Tratamiento de la probabilidad | Media de éxitos en el nuevo lote | Probabilidad de 15 o más |
| --- | ---: | ---: |
| Fijar p en la proporción anterior, 0,60 | 12,00 | 12,56 % |
| Fijar p en la media a posteriori, 13/22 | 11,82 | 10,95 % |
| Integrar sobre la distribución a posteriori Beta(13; 9) | 11,82 | 19,09 % |

Las dos últimas filas esperan la misma cantidad de éxitos. Lo único que cambia entre ellas es si damos esa media por conocida o conservamos la duda, y al conservarla la varianza del conteo pasa de **4,83** a **8,83**. En general, para una media a posteriori $m$ y una varianza $v$, la varianza de $n$ ensayos nuevos, de Bernoulli y condicionales, es

$$\operatorname{Var}(K\mid\text{datos previos})=nm(1-m)+n(n-1)v.$$

El segundo término es la incertidumbre que comparten todas las predicciones. Los ensayos no empezaron a influirse unos a otros; lo que los mueve juntos es lo que ignoramos sobre $p$. (Una varianza mayor no agranda cualquier probabilidad de cola. En este caso agranda la superior.)

{{< figure src="/img/luck/posterior-predictive-es.svg" alt="Las predicciones binomiales que fijan p en 13/22 y las predicciones beta-binomiales que integran Beta(13; 9) tienen la misma media, pero probabilidades de cola superior de 10,95 y 19,09 por ciento." caption="Las dos predicciones tienen la misma media. La segunda, además, admite que la probabilidad no se conoce. Lo sombreado son quince o más éxitos en el lote nuevo." >}}

La distribución uniforme de partida y la probabilidad fija son compromisos sobre los dos lotes. Qué pasaría con otra distribución a priori, o con una población que haya cambiado, hay que comprobarlo antes de confiar en la predicción.

## Un entorno compartido también lo ensancha

Ahora imagina que cada lote tiene su propio entorno, $P\sim\operatorname{Beta}(2{,}4;\,1{,}6)$, y que los veinte ensayos son independientes solo *condicionados* a él. En promedio la probabilidad de éxito sigue siendo $0{,}60$, pero compartir el entorno crea una correlación de $0{,}20$, y la varianza del conteo es

$$\operatorname{Var}(K)=np(1-p)\{1+(n-1)\rho\}=23{,}04,$$

frente a 4,80 si los ensayos fueran independientes sin más. Las fórmulas se parecen a las del apartado anterior y cuentan otra historia. Allá había una sola probabilidad, que no conocíamos; aquí hay una por entorno, y cambian. Con mirar lo ancha que es una distribución no alcanza para saber cuál de las dos la produjo.

{{< figure src="/img/luck/shared-environment-es.svg" alt="Los ensayos independientes Binomial(20; 0,6) se concentran cerca de doce éxitos; un entorno compartido Beta(2,4; 1,6) ensancha la distribución y conserva esa media." caption="Los dos modelos esperan doce éxitos. Cuando los ensayos comparten entorno, sus resultados suben y bajan juntos: las varianzas de los conteos son 4,80 y 23,04." >}}

En una evaluación de IA, piensa en respuestas recogidas durante la misma caída del servicio, en la misma sesión o con un lote de prompts más fácil de lo normal. Comparten condiciones que la aritmética de los ensayos independientes no ve. La correlación de este ejemplo está puesta a mano y no estima la de ningún sistema desplegado, pero el mecanismo es uno que vale la pena buscar.

## Qué datos separarían las dos historias

Un solo conteo sirve de poco para eso. Hacen falta lotes repetidos e independientes, cada uno con su entorno anotado y con varios ensayos, y hay que conservar la identidad de cada lote en lugar de juntar todos los éxitos. Un modelo jerárquico los representa así:

$$K_b\mid P_b\sim\operatorname{Binomial}(n,P_b),\qquad
P_b\sim\operatorname{Beta}(\alpha,\beta),\qquad
\mu=\mathbb E[P_b],\quad\tau^2=\operatorname{Var}(P_b).$$

Con lotes del mismo tamaño, la varianza que se observa en los conteos es

$$\operatorname{Var}(K_b)=n\mu(1-\mu)+n(n-1)\tau^2.$$

El primer término es la variación ordinaria de Bernoulli y el segundo, el exceso que comparten los ensayos de un mismo lote. Con este modelo de beta común e independencia condicional, muchos lotes independientes de al menos dos ensayos permiten estimar la media y también ese exceso, e informar por separado la **heterogeneidad entre lotes** y la **incertidumbre sobre la media poblacional**. Reunir más lotes nos acerca a la media, pero no vuelve iguales unos entornos que son distintos. Si cada lote tuviera un solo ensayo, no quedaría dentro de él información con la que identificar el segundo término.

Con bastantes lotes, este diseño distingue los dos modelos que planteamos, una probabilidad fija y otra que cambia con el entorno. Para atribuirle la variación a una caída del servicio, a la dificultad de las tareas o al drift (un sistema que cambia con el tiempo) hay que haber registrado esas cosas, y cruzar las mismas tareas con varios entornos ayuda a separarlas. Por eso, cuando evalúes IA, guarda los identificadores de tarea y de sesión, las marcas de tiempo, las versiones de las herramientas y la ocasión de cada repetición. De esos campos depende qué comparaciones podrás hacer después.

## Del control a la intervención

El control se vuelve una pregunta práctica cuando nombramos un cambio que podríamos hacer. Sea A una política elegida antes del resultado, X las condiciones previas a la acción y U las entradas externas. Leer la ecuación del principio como un modelo estructural pide un compromiso más: que el mecanismo del resultado siga siendo válido cuando fijamos la acción de otra manera. Entonces

$$Y(a)=g(a,X,U),\qquad
\Delta=\mathbb E[Y\mid\operatorname{do}(A=a_1)]-
\mathbb E[Y\mid\operatorname{do}(A=a_0)].$$

Fijar una acción es distinto de seleccionar a quienes casualmente la tomaron, y [Pearl](https://ftp.cs.ucla.edu/pub/stat_ser/r350.pdf) le da a esa diferencia un lenguaje formal con los modelos causales estructurales. Antes de estimar el contraste, define qué políticas son factibles, con qué presupuesto, para qué resultado y en qué población. La asignación aleatoria aporta evidencia sobre el efecto de una política. Una comparación observacional tiene que explicar, de manera defendible, los factores de confusión y la superposición de las condiciones previas.

En un agente, ese cambio puede ser su política de reintentos. Prueba varias en entornos muestreados de forma independiente, con ejecuciones pareadas cuando un banco de pruebas controlado lo permita; inyecta una falla concreta en una herramienta y mide si la recuperación depende de la política. Así se ve qué fallas cambia una acción y qué variación del entorno persiste con cada una. Lo que se obtiene es el efecto causal de una intervención factible. Cuánto de lo que pasó fue obra de una persona es otra cuestión, y el experimento no la contesta. El protocolo para volver a ejecutar un caso registrado, con sus supuestos, está en el tercer ensayo.

## La referencia también se comprueba

Un modelo declarado se vuelve creíble con comprobaciones que se parezcan al uso que le vamos a dar. Si es para predecir, reserva lotes nuevos y compara los pronósticos con la frecuencia de los eventos y con la cobertura de los intervalos. Mira también los subgrupos y las condiciones de despliegue relevantes, porque una buena calibración promedio puede esconder una mala referencia para la decisión que tienes delante.

Si es para diagnosticar el modelo, la pregunta cambia un poco. [Gelman, Meng y Stern](https://stat.columbia.edu/~gelman/research/published/A6n41.pdf) comparan las discrepancias observadas con las de unos datos replicados por el propio modelo ajustado. En el ejemplo de los lotes, eso significa conservar la identidad de cada uno en las réplicas y mirar cómo se dispersan o se agrupan. Aquí es legítimo ajustar y comprobar con los mismos datos, aunque el área de cola que resulta no se lee como una probabilidad de sorpresa prospectiva ni como un valor p frecuentista ordinario, con calibración uniforme.

Una comprobación que falla da una pista de dónde seguir: quizá cambió la mezcla de tareas, los entornos varían o el pronóstico omitió una restricción conocida. Con mejor información se puede explicar más variación sin que las circunstancias cambien en nada. Eso mejora la predicción, y por sí solo no nos da más control.

## El quince no se movió {#antes-de-decir-suerte}

Sacar quince o más de veinte tiene una probabilidad del 2,07 % si la tasa habitual es la mitad, y del 41,64 % si es de siete en diez. Si se busca entre cien grupos con tasa de un medio, la probabilidad de que alguno llegue es del 87,65 %. No conocer la tasa también mueve la cifra: con la misma media, pasar de una probabilidad conocida a una incierta la lleva del 10,95 % al 19,09 %. Y en Berkeley la elección de la referencia cambió el signo de una diferencia, de −14,16 a +4,26 puntos, sin mover una sola solicitud.

Por eso, antes de que alguien llame suerte a un resultado, yo pediría ver la referencia, escrita con anticipación, y en cuántos sitios buscó. Con eso sabremos qué tan sorprendente fue. De sus causas no dice nada; para eso hay que repetir, e intervenir donde se pueda.

Sorprenderse y tener el control siguen siendo preguntas distintas, y ninguna cifra de este ensayo contesta las dos. Tampoco hay acuerdo sobre qué es la suerte: Riggs la explica por el control, y Pritchard, por lo fácil que habría sido que la cosa no ocurriera. Esta serie trabaja con un significado y deja esa discusión donde estaba.

El [paquete del estudio](/examples/luck-study.zip) contiene los cálculos, la tabla pública de admisiones y su procedencia, las notas sobre las fuentes y el registro de la revisión crítica, hecha por agentes de IA. El próximo ensayo pregunta cuánto de lo que vemos en un ganador es desempeño que se repite y cuánto le debe a la ocasión.

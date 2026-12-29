---
author: Carlos Daniel Jiménez
date: 2026-10-12T08:00:00-05:00
publishDate: 2026-10-12T08:00:00-05:00
title: "Por qué los ganadores pueden parecer más hábiles de lo que son"
description: "La selección, la supervivencia y el refuerzo cambian lo que el éxito puede decirnos. Demostraciones sintéticas y evidencia experimental muestran los límites de aprender de los ganadores."
categories: ["Applied Statistics"]
tags: ["statistics", "luck", "selection-bias", "machine-learning", "evaluation"]
series: ["Una explicación estadística de la suerte"]
slug: statistical-luck-winners
draft: false
math: true
images: ["/img/luck/selection-and-regression.png"]
socialImageAlt: "Seleccionar el mejor resultado observado separa cada vez más su puntuación de su desempeño esperado al repetir"
readerGuide:
  summary: "El ganador puede ser mejor, y la puntuación ganadora puede exagerar de todos modos cuánto mejor es. Este ensayo separa la selección de la habilidad y después examina cómo los primeros resultados pueden cambiar las oportunidades posteriores."
  scope: "Modelos sintéticos de selección gaussiana y de urnas, junto con evidencia acotada de estudios sobre mercados culturales y financiamiento científico. No hay un modelo calibrado del éxito a lo largo de una vida."
  resources:
    - label: "Descargar el código, los resultados y las notas de investigación"
      url: "/examples/luck-study.zip"
---

Busca entre cien candidatos y quédate con el ganador. En el experimento sintético que sigue, la puntuación ganadora promedia 88,1 a lo largo de las repeticiones de ese proceso. Una prueba nueva de cada candidato seleccionado promedia 75,6.

Esa brecha podría sugerir una replicación fallida o un informe deshonesto. Aquí no hace falta ninguna de las dos cosas. Todos los candidatos se evaluaron con las mismas reglas. El problema fue que solo recordamos el mejor primer resultado.

El éxito es evidencia, pero el proceso que lo hace visible es parte de esa evidencia. Un leaderboard, una colección de empresas que sobrevivieron y un estante de discos famosos son vistas filtradas. Leer el resultado visible como una medida transparente de la calidad subyacente es pedirle más de lo que puede sostener.

En el primer ensayo sostuve que una descripción estadística de la suerte necesita una referencia predictiva declarada y un límite alrededor del control. Aquí examino qué pasa cuando la referencia se construye a partir de los ganadores, o cuando ganar cambia el proceso mismo.

{{< luck-series >}}

## Un ganador puede ser mejor y estar sobrevalorado

Considera una población sintética de candidatos. Cada uno tiene un desempeño medio estable $\theta_j$, y su primera puntuación medida contiene variación propia de la ocasión:

$$\theta_j\sim N(70,4^2),\qquad Y_j=\theta_j+\varepsilon_j,\qquad\varepsilon_j\sim N(0,6^2).$$

Todas las medias latentes y los errores son independientes. Una medición nueva usa el mismo $\theta_j$ y un error independiente nuevo. Las unidades son una puntuación continua inventada; este no es un modelo ajustado al talento de las personas ni a porcentajes acotados de accuracy.

El modelo normal conjunto da una esperanza condicional exacta:

$$\mathbb E[\theta_j\mid Y_j=y]=70+\lambda(y-70),\qquad\lambda=\frac{4^2}{4^2+6^2}=\frac4{13}.$$

Una forma de derivarla es notar que $\operatorname{Cov}(\theta,Y)=16$ y $\operatorname{Var}(Y)=52$, y usar después la media condicional de una normal bivariada. La misma expresión es la puntuación nueva esperada. Una primera observación de 88 predice una media de repetición de aproximadamente 75,54, no de 88.

La regresión hacia la media poblacional se sigue del diseño con repeticiones independientes. El candidato no se volvió menos capaz; la primera puntuación sigue aportando evidencia, con una media a posteriori por encima de 70.

Simulé 20.000 experimentos de selección independientes para cada tamaño del grupo de candidatos. En cada experimento se seleccionó al candidato con la primera puntuación más alta, y se le hizo una medición nueva.

| Candidatos considerados | Media de la primera puntuación ganadora | Media del desempeño latente seleccionado | Media de la puntuación nueva |
| --- | ---: | ---: | ---: |
| 1 | 69,99 | 70,02 | 70,07 |
| 5 | 78,36 | 72,56 | 72,54 |
| 20 | 83,45 | 74,13 | 74,12 |
| 100 | 88,11 | 75,60 | 75,64 |

{{< figure src="/img/luck/selection-and-regression.svg" alt="Cuando el número de candidatos aumenta de uno a cien, la puntuación observada ganadora sube más rápido que el desempeño latente y el de repetición del candidato seleccionado." caption="Resultados sintéticos, semilla 20261005. Buscar entre más candidatos encuentra candidatos más fuertes y, a la vez, selecciona un ruido de medición más favorable." >}}

Buscar mejora la media latente seleccionada. La observación ganadora exagera la ganancia porque la selección también encuentra ruido favorable de la ocasión.

Para candidatos independientes, $\Pr(\max_jY_j\le t)=F(t)^m$. Aumentar $m$ hace más probable un máximo impresionante, incluso sin cambiar la distribución de los candidatos. En este modelo gaussiano en particular,

$$\mathbb E[Y_{j^*}-\theta_{j^*}]=(1-\lambda)\mathbb E[Y_{j^*}-70].$$

Esa identidad se obtiene al condicionar en todas las primeras puntuaciones y usar la media condicional anterior; $j^*$ es el índice seleccionado. Describe el optimismo promedio de la selección. No nos dice qué fracción del logro de un ganador se debe a la suerte. Otra estructura de dependencia, otro nivel de ruido u otra población de candidatos cambian la respuesta.

## Un porcentaje poblacional responde otra pregunta

Negarse a dividir un logro en partes merecidas y accidentales no debería ocultar un estimando poblacional legítimo: **¿cuánta de la variación entre las unidades medidas es reproducible?** La teoría de la confiabilidad hace esta pregunta directamente. [Shrout y Fleiss (1979)](https://pubmed.ncbi.nlm.nih.gov/18839484/) distinguen formas de la correlación intraclase según el diseño de la medición y la aplicación prevista.

Para mediciones repetidas independientes con el modelo anterior,

$$Y_{ir}=\mu+B_i+\varepsilon_{ir},\qquad
\operatorname{Var}(Y_{ir})=\sigma_B^2+\sigma_\varepsilon^2,\qquad
\operatorname{Cov}(Y_{i1},Y_{i2})=\sigma_B^2.$$

Aquí B es una diferencia persistente entre unidades, y los errores son independientes entre ocasiones y unidades, con medias condicionales iguales a cero. La correlación entre dos mediciones de la misma unidad, muestreada al azar, es

$$\mathrm{ICC}=\frac{\sigma_B^2}{\sigma_B^2+\sigma_\varepsilon^2}.$$

En nuestra población estipulada de candidatos, esto es 16/52, o **30,77 %**. Para un promedio de cinco mediciones independientes, la confiabilidad correspondiente es 16/(16+36/5), o **68,97 %**. Son proporciones de la varianza de medición en esta población, no proporciones de la puntuación de ningún candidato. Las observaciones repetidas permiten estimar los componentes: la covarianza entre ocasiones estima el componente persistente, y la mitad de la varianza de las diferencias pareadas estima el ruido de la ocasión. En un estudio gaussiano balanceado, los cuadrados medios habituales dentro de las unidades y entre ellas dan la misma descomposición.

La interpretación es sustancial, pero específica. Las diferencias persistentes pueden incluir formación, recursos, un sesgo estable del evaluador u otras condiciones duraderas, además de la habilidad. Llamar «habilidad» al numerador necesita evidencia sobre qué es lo que persiste. Las perturbaciones compartidas de una ocasión exigen un componente adicional. Cambiar el rango de la población o el número de mediciones promediadas cambia la confiabilidad. Una población más estrecha, de finalistas, no tiene por qué tener la ICC del grupo original de candidatos.

Esta es la distinción útil: un contrafactual individual pregunta qué le habría pasado a esta unidad con otro proceso; un componente de varianza poblacional pregunta qué diferencias se reproducen con el diseño de medición especificado. Podemos estimar lo segundo sin fingir que resolvimos lo primero.

## El registro de los intentos es parte del resultado

En ML, los candidatos pueden ser hiperparámetros, prompts, checkpoints, políticas de memoria o rúbricas de evaluación. Si se prueba cada uno y se informa la puntuación observada más alta, el procedimiento de búsqueda seleccionó variación favorable de la evaluación junto con cualquier mejora real.

[El análisis de la selección de modelos de Cawley y Talbot](https://www.jmlr.org/papers/v11/cawley10a.html) muestra por qué la optimización puede sobreajustarse a un criterio de selección ruidoso. Su implicación práctica aquí es evaluar el *procedimiento de selección*, con un conjunto de prueba resguardado de esa búsqueda o con un diseño anidado apropiado. Volver una y otra vez al conjunto de prueba supuestamente independiente lo convierte de nuevo en parte de la búsqueda.

Los errores de los candidatos suelen estar correlacionados porque todos comparten ejemplos o infraestructura. Por eso nuestro experimento gaussiano independiente ofrece una ilustración, no un factor de corrección para un leaderboard real. La dependencia puede cambiar el beneficio de la búsqueda y su optimismo. Para investigar ese cambio hay que conservar los intentos fallidos y la regla de selección.

[El análisis de diseño de Gelman y Carlin](https://stat.columbia.edu/~gelman/research/published/retropower_final.pdf) agrega otra advertencia: cuando las estimaciones son ruidosas en relación con los efectos plausibles, seleccionar resultados estadísticamente significativos puede exagerar la magnitud y, a veces, elegir el signo equivocado. Sus preguntas sobre los errores de tipo M y de tipo S se refieren al muestreo repetido con tamaños de efecto supuestos. Un ganador observado de gran tamaño es un mal sustituto de la información externa sobre esos tamaños.

Una evaluación debería conservar tanto la oportunidad de encontrar un resultado impresionante como evidencia que esa búsqueda no haya tocado.

## Los sobrevivientes son una población seleccionada

Imagina dos cantidades normales estándar independientes, $S$ y $U$, y una regla de inclusión $S+U>2$. Podríamos llamarlas capacidad persistente y circunstancia favorable, pero esos nombres son interpretaciones de un modelo de juguete. Antes de la selección su correlación es cero. Entre los casos seleccionados, un $S$ más bajo necesita en general un $U$ más alto para cruzar el umbral.

En 200.000 casos simulados, la correlación en la población completa fue de aproximadamente −0,001; entre los 15.684 casos incluidos, fue de −0,733. La selección creó una asociación fuerte donde no existía ninguna en la población generadora.

Este es un mecanismo de colisionador (*collider*): la inclusión depende de dos entradas a la vez. Explica cómo estudiar solo los casos exitosos puede distorsionar las relaciones entre sus características. **No** demuestra que a las personas exitosas con un atributo les falte otro. El umbral y la distribución se eligieron para demostrar una posibilidad, no se estimaron a partir de historias humanas.

[El trabajo de Jerker Denrell sobre el submuestreo del fracaso](https://pubsonline.informs.org/doi/10.1287/orsc.14.2.227.15164) examina un problema de aprendizaje relacionado: las prácticas asociadas a los sobrevivientes visibles pueden parecer más eficaces de lo que son en el conjunto de todos los intentos. El valor de una estrategia debe evaluarse sobre sus intentos, incluidos los fracasos que no están en el registro visible.

El denominador ausente importa. Una historia sobre el fundador que concentró todo en una idea arriesgada nos dice poco sobre todas las personas que hicieron lo mismo y desaparecieron del registro. También necesitamos condiciones iniciales, exposición y costo del fracaso comparables. Si no, la biografía observada está haciendo el trabajo de un experimento que nunca ocurrió.

## Los primeros resultados pueden cambiar las probabilidades posteriores

En el experimento de selección, la variación favorable de la primera ocasión no pasa a una repetición independiente. La nueva medición sigue conteniendo variación nueva. Otros procesos, en cambio, conservan una ventaja temprana porque cambian las oportunidades futuras.

Toma dos alternativas, A y B, con pesos iniciales de uno y uno. Elige una alternativa con probabilidad proporcional a su peso actual y después suma uno al peso elegido. Tras $a$ selecciones de A y $b$ de B,

$$\Pr(\text{la siguiente es A}\mid a,b)=\frac{1+a}{2+a+b}.$$

Esta urna de Pólya es un modelo mínimo de refuerzo. Ambas alternativas empiezan de forma simétrica. No hay ninguna diferencia de calidad incorporada. Sin embargo, un éxito temprano cambia las probabilidades posteriores.

Las matemáticas también revelan un límite para nuestra interpretación. Para una secuencia ordenada con $a$ selecciones de A y $b$ de B, su probabilidad es

$$\frac{B(1+a,1+b)}{B(1,1)}.$$

Se obtiene exactamente la misma probabilidad de la secuencia si primero extraemos un $P\sim\operatorname{Beta}(1,1)$ fijo y después hacemos selecciones de Bernoulli independientes condicionadas a $P$. Una secuencia observada no puede distinguir por sí sola el mecanismo de retroalimentación de esta urna de esa mezcla con propensión latente. Sus distribuciones predictivas coinciden, aunque sus historias causales sean distintas.

En la interpretación de la urna, la proporción de A a largo plazo tiene una distribución uniforme en $[0,1]$. Con selecciones independientes y equitativas, converge a un medio. Con 500 selecciones en 20.000 mundos, las desviaciones estándar simuladas de la proporción fueron 0,2894 y 0,0224, respectivamente. La simulación de la urna usa la representación beta-binomial exacta de arriba, en lugar de iterar cada extracción.

{{< figure src="/img/luck/reinforcement.svg" alt="Probabilidades exactas de la proporción de A después de quinientas selecciones: las extracciones independientes y equitativas se concentran cerca de un medio, mientras que en la urna reforzada simétrica todos los conteos de cero a quinientos son igual de probables." caption="Probabilidades exactas del modelo para 500 extracciones. Este contraste ilustra la persistencia de la variación temprana; no identifica el refuerzo a partir de una distribución de mercado observada." >}}

Después de que A gana la primera extracción, su proporción final esperada en la extracción 500 pasa a ser $(1+499\times2/3)/500=0.6673$. Ese cálculo es una consecuencia de las reglas de esta urna. No es una ventaja medida que haya disfrutado un artista, una empresa o un modelo reales.

Una intervención revela por qué importan las dos historias causales. **Obliga a que la primera selección sea A**, en lugar de observar que A ganó por casualidad. En la urna, aplica también su actualización de pesos habitual: las extracciones futuras empiezan entonces con pesos (2; 1), lo que da una proporción final esperada de A de 0,6673. En el modelo de propensión fija, forzar la primera selección no aporta información sobre el P ya extraído ni lo cambia. La proporción final esperada es entonces $(1+499\times1/2)/500=0.501$.

Observar la primera victoria y forzarla son operaciones distintas. Las historias observables coinciden en los dos modelos sin modificar; sus respuestas a esta intervención especificada, no. Para inferir refuerzo en un proceso real necesitamos evidencia que tenga que ver con el mecanismo, no solo una distribución con ganadores desiguales.

## Qué agrega la evidencia experimental

El [experimento Music Lab de Salganik, Dodds y Watts](https://www.princeton.edu/~mjs3/salganik_dodds_watts06_full.pdf) es valioso porque creó mercados culturales paralelos en lugar de limitarse a describir un ranking existente. Los participantes encontraron canciones desconocidas en distintas condiciones de información social. En el conjunto de sus experimentos, una influencia social más fuerte aumentó la desigualdad e hizo menos predecible el éxito entre mundos paralelos. Su condición de elección independiente aporta una referencia conductual del atractivo, no una definición objetiva del valor artístico. El entorno tampoco puede establecer la magnitud de la retroalimentación en las plataformas de streaming actuales.

[El estudio de Bol, de Vaan y van de Rijt sobre financiamiento científico](https://doi.org/10.1073/pnas.1719557115) usa un punto de corte del financiamiento para comparar a los solicitantes cercanos al umbral. Aporta evidencia de una ventaja acumulativa en el financiamiento en ese contexto local, incluidas diferencias de participación posterior. La interpretación causal depende de los supuestos del diseño de regresión discontinua. No es un porcentaje general del éxito científico que se deba a la suerte, ni evidencia de que todos los ganadores y no ganadores fueran idénticos.

Cada estudio conecta un mecanismo con un diseño y una población que pueden ponerlo a prueba. Su fuerza viene de esa especificidad.

La simulación [*Talent versus Luck*, de Pluchino, Biondo y Rapisarda](https://arxiv.org/html/1802.07068v3), hace otra pregunta: qué resultados pueden seguirse de encuentros estipulados y recompensas que se acumulan. Es útil como experimento mental generativo. Su distribución de talento, sus oportunidades y sus reglas de actualización del capital son supuestos. Una concentración de riqueza simulada no puede validar esos supuestos ni estimar la contribución de la suerte a la riqueza real.

Por lo tanto, la selección, la exposición y el refuerzo deben investigarse por separado, con evidencia apropiada para cada uno. Un modelo generativo puede hacer explícito un mecanismo sin mostrar que haya generado el mundo que observamos.

## Una conclusión que no borra la habilidad

La selección encuentra a la vez candidatos más fuertes y ruido favorable. La confiabilidad estima cuánta variación se reproduce entre ocasiones. Los cambios experimentales en la exposición pueden distinguir mecanismos que las historias ordinarias dejan como equivalentes desde el punto de vista observacional. Son preguntas complementarias; juntas hacen que el éxito sea más informativo que una puntuación ganadora por sí sola.

Un resultado impresionante merece que expliquemos cómo se hizo visible: conserva el historial de intentos, enuncia la regla de selección, busca una repetición independiente e investiga el mecanismo que dio forma a la exposición posterior. Esos son también los ingredientes necesarios para evaluar un sistema de IA sin confundir su ejecución más afortunada con su comportamiento esperado.

El [paquete del estudio](/examples/luck-study.zip) incluye el código, los resultados numéricos completos y las notas sobre fuentes y supuestos. Todas las cantidades simuladas de este ensayo son sintéticas; los estudios citados conservan sus propias poblaciones y límites de identificación.

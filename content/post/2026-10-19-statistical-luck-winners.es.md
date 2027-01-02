---
author: Carlos Daniel Jiménez
date: 2026-10-12T08:00:00-05:00
publishDate: 2026-10-12T08:00:00-05:00
lastmod: 2027-01-01
title: "Nadie empeoró: por qué el mejor de cien baja en la segunda prueba"
description: "En una simulación, el mejor de cien candidatos promedió 88,1 en la primera prueba y 75,6 en la segunda. Nadie empeoró: parte de la primera puntuación era un buen día."
categories: ["Applied Statistics"]
tags: ["statistics", "luck", "selection-bias", "machine-learning", "evaluation"]
series: ["Una explicación estadística de la suerte"]
slug: statistical-luck-winners
draft: false
math: true
images: ["/img/luck/selection-and-regression-es.png"]
socialImageAlt: "Nadie empeoró: por qué el mejor de cien baja en la segunda prueba"
readerGuide:
  summary: "En promedio, el mejor de cien no es tan bueno como su puntuación. Este ensayo mide esa distancia en una simulación, muestra cómo un filtro puede inventar una relación entre dos cosas que no la tenían y mira qué estudios consiguen separar una ventaja duradera de un buen comienzo."
  scope: "Las poblaciones y las urnas son inventadas. Los estudios sobre mercados culturales y financiamiento científico son de otros autores y valen para sus propios contextos. Nada de esto calcula cuánta suerte hay en una carrera real."
  resources:
    - label: "Descargar el código, los resultados y las notas de investigación"
      url: "/examples/luck-study.zip"
---

Toma cien candidatos, puntúa a cada uno una sola vez y quédate con el mejor. Si repites ese concurso muchas veces, como en la simulación que sigue, la puntuación ganadora promedia 88,1. Ahora hazle a cada ganador una segunda prueba. El promedio baja a 75,6.

Nadie hizo trampa, y los ganadores siguen siendo tan buenos como eran. Lo que pasó es que la primera vez nos quedamos con el número más alto, y en ese número venía también un buen día.

Un leaderboard (una tabla pública que ordena sistemas por su puntuación), las empresas que sobrevivieron y una lista de discos clásicos se parecen en eso: cuando llegamos a mirarlos, la elección ya está hecha. A veces solo infla la cifra del ganador. A veces hace aparecer una relación entre dos cosas que no tenían ninguna. Y hay casos en que ganar pronto cambia lo que viene después, de modo que el primer éxito ayuda a producir el segundo. Si solo miras al ganador, las tres situaciones se confunden, y cada una se reconoce con una evidencia distinta.

En el primer ensayo sostuve que, para hablar de suerte con números, hay que declarar con qué predicción se compara y qué quedaba fuera del control de quien actuaba. Aquí la referencia es el grupo del que salió el ganador, incluidos los que perdieron, a los que no solemos ver.

{{< luck-series >}}

## Un ganador puede ser mejor y estar sobrevalorado

Imagina una población de candidatos. Cada uno tiene un desempeño medio estable, $\theta_j$, y la puntuación que le anotamos le suma lo que haya traído ese día:

$$\theta_j\sim N(70,4^2),\qquad Y_j=\theta_j+\varepsilon_j,\qquad\varepsilon_j\sim N(0,6^2).$$

Las medias y los errores se sortean por separado, y en una segunda prueba el $\theta_j$ se conserva mientras el error se sortea de nuevo. Los números son inventados: el modelo no está ajustado al talento de nadie, ni serviría para porcentajes de acierto, que tienen techo.

Supón que un candidato saca 88. ¿Qué deberías esperar la próxima vez? Como la media del candidato y su error son normales e independientes, la respuesta tiene una fórmula exacta:

$$\mathbb E[\theta_j\mid Y_j=y]=70+\lambda(y-70),\qquad\lambda=\frac{4^2}{4^2+6^2}=\frac4{13}.$$

(Se deriva de $\operatorname{Cov}(\theta,Y)=16$ y $\operatorname{Var}(Y)=52$ con la media condicional de una normal bivariada, y vale también para la puntuación esperada al repetir.) Da alrededor de 75,54. El 88 es buena evidencia de que el candidato está por encima de la media, que es 70, pero también es de esperar que trajera bastante error favorable, que no tiene por qué volver. Es la regresión hacia la media, y ocurre sin que nadie empeore.

Para ver qué hace la búsqueda, repetí la selección 20.000 veces con cada tamaño del grupo. En cada una ganaba el candidato con la primera puntuación más alta, y a ese ganador se le hacía una medición nueva. El desempeño latente es $\theta$, la media estable, que una simulación puede ver y una prueba real no:

| Candidatos considerados | Media de la primera puntuación ganadora | Media del desempeño latente seleccionado | Media de la puntuación nueva |
| --- | ---: | ---: | ---: |
| 1 | 69,99 | 70,02 | 70,07 |
| 5 | 78,36 | 72,56 | 72,54 |
| 20 | 83,45 | 74,13 | 74,12 |
| 100 | 88,11 | 75,60 | 75,64 |

{{< figure src="/img/luck/selection-and-regression-es.svg" alt="Cuando el número de candidatos aumenta de uno a cien, la puntuación observada ganadora sube más rápido que el desempeño latente y el de repetición del candidato seleccionado." caption="Resultados sintéticos, semilla 20261005. Entre más candidatos hay más candidatos buenos y también más días buenos, y el elegido suele traer las dos cosas." >}}

Buscar sirve. Al pasar de un candidato a cien, el desempeño latente del elegido sube en promedio de 70,02 a 75,60. Su puntuación sube mucho más, de 69,99 a 88,11, porque en un grupo más grande también hay más días buenos de donde escoger. La diferencia entre las dos columnas estima el optimismo que agrega la selección; con un solo candidato no hay nada que elegir, y su valor esperado es cero.

Se puede decir con más precisión. Si las primeras puntuaciones son independientes y siguen la misma distribución, $\Pr(\max_jY_j\le t)=F(t)^m$, así que aumentar $m$ hace más probable un máximo impresionante aunque la población no haya mejorado en nada. Y en este modelo gaussiano el exceso promedio cumple una identidad exacta:

$$\mathbb E[Y_{j^*}-\theta_{j^*}]=(1-\lambda)\mathbb E[Y_{j^*}-70].$$

El índice $j^*$ señala al elegido. La identidad sale de condicionar en todas las primeras puntuaciones y describe el promedio de muchas selecciones, no a un ganador en particular. Con otro ruido, o con candidatos que dependen unos de otros, el exceso también sería otro.

## Menos de un tercio de la varianza se repite

Con un solo ganador no hay manera de separar lo suyo de lo del día. Al grupo sí se le puede hacer otra pregunta, **cuánta de la variación que medimos volvería a aparecer** si midiéramos otra vez. De eso se ocupa la teoría de la confiabilidad. [Shrout y Fleiss (1979)](https://pubmed.ncbi.nlm.nih.gov/18839484/) distinguen varias formas de la correlación intraclase, según cómo se diseñó la medición y para qué se va a usar.

Supongamos que medimos varias veces a cada unidad y que el error de una ocasión no tiene que ver con el de las otras:

$$Y_{ir}=\mu+B_i+\varepsilon_{ir},\qquad
\operatorname{Var}(Y_{ir})=\sigma_B^2+\sigma_\varepsilon^2,\qquad
\operatorname{Cov}(Y_{i1},Y_{i2})=\sigma_B^2.$$

Aquí B es una diferencia duradera entre unidades, y los errores tienen media condicional cero y son independientes entre ocasiones y entre unidades. La correlación entre dos mediciones de una misma unidad, elegida al azar, es

$$\mathrm{ICC}=\frac{\sigma_B^2}{\sigma_B^2+\sigma_\varepsilon^2}.$$

En nuestra población son 16/52, o **30,77 %**. Menos de un tercio de la varianza de una medición corresponde a diferencias que persisten; el resto es del día. Promediar cinco mediciones sube la confiabilidad a 16/(16+36/5), un **68,97 %**, de modo que la cifra depende también de cuántas veces se mida. Y se puede estimar repitiendo la prueba: la covarianza entre ocasiones estima lo que dura, y la mitad de la varianza de las diferencias pareadas, el ruido.

Lo que persiste no es necesariamente habilidad. Puede venir de la formación, de los recursos o de un evaluador con un sesgo estable, y para llamarlo habilidad hay que mostrar qué lo produce. Si un mal día les toca a todos, el modelo necesita otro término. Y el 30,77 % es de este grupo: si los finalistas se parecen más entre sí y el ruido es el mismo, su confiabilidad será menor.

## El registro de los intentos es parte del resultado

En machine learning los candidatos pueden ser hiperparámetros (los ajustes que se eligen antes de entrenar), prompts, checkpoints (las copias que se guardan mientras se entrena), políticas de memoria o rúbricas de evaluación. Si los pruebas todos y publicas la puntuación más alta, publicas la mejora real, si la hubo, junto con el ruido favorable que la búsqueda recogió por el camino.

[Cawley y Talbot](https://www.jmlr.org/papers/v11/cawley10a.html) analizan cómo la optimización puede sobreajustarse a un criterio de selección ruidoso. En la práctica, lo que hay que evaluar es el *procedimiento de selección* completo, con un conjunto de prueba que la búsqueda no haya tocado o con un diseño anidado apropiado. Y ese conjunto deja de ser independiente en cuanto lo que muestra guía el siguiente intento.

Mi experimento muestra el problema, pero no trae un factor para corregir un leaderboard real. Los candidatos de verdad comparten ejemplos o infraestructura, sus errores suelen estar correlacionados, y eso puede cambiar tanto lo que se gana al buscar como lo que se exagera. Para reconstruir una búsqueda concreta hacen falta los intentos fallidos y la regla que eligió al ganador, y por eso vale la pena guardarlos aunque nadie los pida.

[Gelman y Carlin](https://stat.columbia.edu/~gelman/research/published/retropower_final.pdf) agregan otra razón para desconfiar de un resultado enorme. Cuando las estimaciones son ruidosas frente a los efectos que cabría esperar, quedarse con las estadísticamente significativas puede exagerar su tamaño y, a veces, equivocar el signo. (Los llaman errores de tipo M y de tipo S, y los definen sobre un muestreo repetido, con tamaños de efecto supuestos.) Antes de creer una cifra espectacular, conviene preguntarse qué tamaños eran plausibles con lo que ya se sabía.

## La selección puede inventar una relación

Toma ahora dos cantidades que no tienen nada que ver, $S$ y $U$, normales estándar e independientes, y deja entrar solo los casos en que $S+U>2$. Si hace falta un nombre, llámalas capacidad duradera y circunstancia favorable, sabiendo que es un modelo de juguete y que el umbral está elegido para que el efecto se note.

En 200.000 casos simulados, la correlación en la población completa fue de alrededor de −0,001. Entre los 15.684 que entraron fue de −0,733. Entre $S$ y $U$ no pasó nada. Lo que ocurre es que para entrar con poca capacidad hizo falta mucha circunstancia, y al revés, así que entre los admitidos una parece compensar a la otra.

En estadística se dice que la admisión es un colisionador (*collider*): depende de las dos cosas a la vez, y al mirar solo a los admitidos aparece una asociación que la población no tiene. Quien estudia únicamente a los que tuvieron éxito corre ese riesgo, porque la relación que encuentre entre sus rasgos puede ser obra del filtro.

[Jerker Denrell](https://pubsonline.informs.org/doi/10.1287/orsc.14.2.227.15164) estudió un problema emparentado. Las prácticas de los sobrevivientes visibles pueden parecer más eficaces de lo que son, porque en el registro faltan quienes las intentaron y fracasaron. El fundador que lo apostó todo a una idea arriesgada nos dice poco sobre las personas que hicieron lo mismo y desaparecieron. Para juzgar la estrategia habría que contarlas también, y comparar de dónde partieron, cuánta exposición tuvieron y qué les costó fracasar. Sin eso, una biografía está haciendo el trabajo de un experimento que nunca ocurrió.

## Dos historias distintas dejan el mismo rastro

En el experimento del principio, el buen día del ganador no pasaba a la segunda prueba. Otros procesos sí conservan una ventaja temprana, porque ganar cambia las oportunidades que vienen después. El modelo mínimo es la urna de Pólya. Toma dos alternativas, A y B, cada una con peso uno; elige una con probabilidad proporcional a su peso y súmale uno al peso de la elegida. Después de $a$ selecciones de A y $b$ de B,

$$\Pr(\text{la siguiente es A}\mid a,b)=\frac{1+a}{2+a+b}.$$

A y B empiezan iguales, sin ninguna diferencia de calidad, y aun así un éxito temprano inclina lo que sigue. Si al final A domina, parece natural contar que su éxito se alimentó de sí mismo, y en esta urna es cierto. Pero hay otra historia que habría dejado exactamente el mismo rastro. Una secuencia concreta, con $a$ elecciones de A y $b$ de B, tiene probabilidad

$$\frac{B(1+a,1+b)}{B(1,1)}.$$

Es la misma que tendría si nada se reforzara: si al principio se hubiera sorteado una propensión fija $P\sim\operatorname{Beta}(1,1)$ y después se eligiera cada vez, de forma independiente, con esa misma $P$. En la urna, el primer éxito de A cambia la probabilidad del segundo. En la otra historia no cambia nada; solo nos da una pista sobre una $P$ que ya estaba decidida. Cada secuencia es igual de probable en una historia que en la otra, de modo que mirar lo que pasó no alcanza para saber cuál de ellas lo produjo.

Sí se nota que ninguna equivale a lanzar muchas veces una moneda justa. En cada extracción por separado, A tiene una probabilidad de un medio, pero las extracciones dependen unas de otras, y a la larga la proporción de A puede terminar en cualquier parte: su distribución es uniforme en $[0,1]$. Con elecciones independientes y equitativas, esa proporción converge a un medio. Tras 500 selecciones en 20.000 mundos simulados, las desviaciones estándar fueron 0,2894 y 0,0224. (La simulación de la urna usa la representación beta-binomial exacta en lugar de iterar cada extracción.)

{{< figure src="/img/luck/reinforcement-es.svg" alt="Probabilidades exactas de la proporción de A después de quinientas selecciones: las extracciones independientes y equitativas se concentran cerca de un medio, mientras que en la urna reforzada simétrica todos los conteos de cero a quinientos son igual de probables." caption="Probabilidades exactas del modelo para 500 extracciones. En la urna, lo que pasa al principio se queda; con elecciones independientes y equitativas, se diluye en el promedio." >}}

¿Cómo se distinguen, entonces? Observar no ayuda: si A gana la primera extracción, las dos historias esperan la misma proporción de A al llegar a la 500, $(1+499\times2/3)/500=0{,}6673$. Una forma de separarlas es intervenir y **obligar a que la primera elección sea A**, en lugar de esperar a que A gane. En la urna, con su actualización habitual, los pesos pasan a (2; 1) y la proporción esperada sigue siendo 0,6673. En la historia de la propensión fija, una A forzada no dice nada sobre la $P$ que ya se sorteó ni la cambia, y la proporción esperada es $(1+499\times1/2)/500=0{,}501$.

Por eso unos ganadores muy desiguales no bastan para afirmar que un proceso real se alimenta de sí mismo. Hace falta evidencia sobre el mecanismo, y dos estudios enseñan cómo conseguirla.

## Mundos paralelos y puntos de corte

El [experimento Music Lab](https://www.princeton.edu/~mjs3/salganik_dodds_watts06_full.pdf), de Salganik, Dodds y Watts, creó mercados paralelos en lugar de describir uno que ya existía. Los participantes encontraban canciones desconocidas en distintas condiciones de información social. Donde la influencia de los demás era más fuerte, el éxito resultó más desigual y más difícil de predecir de un mundo a otro. Una condición en la que cada quien elegía por su cuenta sirvió de referencia para saber cuánto atraía cada canción, que no es lo mismo que su valor artístico.

[Bol, de Vaan y van de Rijt](https://doi.org/10.1073/pnas.1719557115) no podían crear mundos, así que buscaron un borde. Compararon a los solicitantes de financiamiento científico que quedaron cerca de un punto de corte, un poco por encima o un poco por debajo, y encontraron una ventaja acumulativa en el financiamiento que vino después, en parte porque quienes quedaron justo por debajo se presentaron menos a la ayuda de mitad de carrera. La lectura causal descansa en los supuestos de la regresión discontinua y vale cerca de ese borde.

La simulación [*Talent versus Luck*](https://arxiv.org/html/1802.07068v3), de Pluchino, Biondo y Rapisarda, responde otra pregunta: cómo queda repartida la riqueza si se estipulan ciertos encuentros y se deja que las recompensas se acumulen. Es un experimento mental útil, y muestra que un mecanismo así puede concentrarla. No dice si las fortunas reales se formaron de ese modo, porque el reparto del talento y las reglas para acumular los pusieron los autores.

## Mejores candidatos, y con ellos mejor ruido {#qué-pedirle-a-un-ganador}

Pasar de un candidato a cien subió la puntuación ganadora unos 18 puntos, y menos de 6 eran desempeño latente. El resto se va en la segunda prueba, de 88,1 a 75,6. En una búsqueda real, esa distancia se ve cuando el ganador repite la prueba con algo que la búsqueda no haya tocado, y los intentos que perdieron son la única constancia de cuánto se buscó.

Una segunda prueba no lo descubre todo. La urna que se refuerza sola y la propensión fijada desde el principio dejaron el mismo rastro, secuencia por secuencia, y lo que las separó fue forzar la primera elección: 0,6673 contra 0,501. Un ganador al que la victoria le abrió oportunidades que los demás no tuvieron plantea el mismo problema, porque quien presenta la segunda prueba ya es alguien que ganó. Para descontar esas oportunidades hay que saber qué habría pasado sin esa victoria, y una comparación como la del punto de corte es una manera de averiguarlo. Donde no la hay, no sabemos cuánto puso el buen comienzo.

El [paquete del estudio](/examples/luck-study.zip) trae el código, los resultados numéricos completos y las notas sobre fuentes y supuestos.

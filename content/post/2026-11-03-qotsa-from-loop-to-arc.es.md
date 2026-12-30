---
author: Carlos Daniel Jiménez
date: 2026-11-03T00:00:00-06:00
lastmod: 2026-12-29
title: "Cuando el estribillo desaparece: qué miden los embeddings en 25 años de Queens of the Stone Age"
description: "En 88 letras de Queens of the Stone Age, los embeddings registran que el estribillo se va. La medida que usé para saber si las canciones avanzan, en cambio, da el mismo número cuando se leen al revés."
categories: ["Engineering", "Music Analysis"]
tags: ["embeddings", "RAG", "evaluation", "lyrics", "narrative", "PCA", "OpenAI", "rerankers"]
draft: false
math: true
images: ["/img/social/qotsa-loop-to-arc.png"]
socialImageAlt: "Cuando el estribillo desaparece: qué miden los embeddings en 25 años de Queens of the Stone Age."
readerGuide:
  summary: "En el primer disco, el 35 % de las líneas de una letra típica repite otra; en el último, el 17 %. Es el resultado más firme del estudio, y para verlo basta con contar. Los embeddings lo registran como novedad: sube en las seis representaciones y resiste en cuatro cuando se corrigen juntas las 116 pruebas, pero si se descuentan las líneas repetidas queda alrededor de la mitad de la subida, o menos. Si después las canciones avanzan hacia algo es más difícil de saber. La medida que se usó para averiguarlo da el mismo número cuando se leen al revés, y con otra que sí distingue los dos sentidos solo «Fortress» pasa la corrección, por muy poco y sobre un eje escrito después de leerla. Dos lectores automáticos coinciden en pocos arcos antes de 2013. La prueba de frases compara 210 pares con las mismas palabras y la relación invertida. En los 70 que confirmó un auditor automático, cuatro modelos de embeddings sacan entre 0,571 y 0,732, y en el orden ninguno le gana al azar, que es 0,500; un reranker llega a 0,932 y otro se queda en 0,561."
  scope: "Ocho discos de estudio y 88 letras, cortadas cada seis líneas en 513 bloques que aquí se llaman estrofas: la letra escrita, sin las grabaciones y todavía sin anotación humana. Lo que dice del catálogo es exploratorio, porque los periodos y varias categorías se eligieron después de ver los datos, y cuando se comparan discos y no canciones lo que mejor se sostiene es el conteo de líneas repetidas. La prueba de frases es sintética, en inglés, y corrió en cuatro modelos de embeddings y dos rerankers locales; 51 de sus 70 pares confirmados preguntan quién le hace qué a quién."
  resources:
    - label: "Arcos por disco, mecanismos y controles (JSON)"
      url: "/research/qotsa-evolution/arc-development.json"
    - label: "Trayectorias de estrofas, PCA y comparación de embeddings (JSON)"
      url: "/research/qotsa-evolution/arc-trajectories.json"
    - label: "Series temporales de temas y subtemas (JSON)"
      url: "/research/qotsa-evolution/topics-timeline.json"
    - label: "Ejes direccionales, auditoría de inversión y correcciones FDR (JSON)"
      url: "/research/qotsa-evolution/directional-axis-and-fdr.json"
    - label: "Sensibilidad a dónde se cortan las letras (JSON)"
      url: "/research/qotsa-evolution/cut-sensitivity.json"
    - label: "Hasta dónde aguanta cada resultado (JSON)"
      url: "/research/qotsa-evolution/robustness-checks.json"
    - label: "Resultados del benchmark relacional sintético de 210 ítems (JSON)"
      url: "/research/qotsa-evolution/relational-benchmark-results.json"
    - label: "Puntajes de la prueba de frases, comparación por comparación (CSV)"
      url: "/research/qotsa-evolution/relational-benchmark-results-scores.csv"
    - label: "Resultados de sondas post hoc sobre embeddings congelados (JSON)"
      url: "/research/qotsa-evolution/relational-probe-results.json"
---

Escuchando a Queens of the Stone Age de corrido, tuve la impresión de que sus canciones pasan de girar a avanzar. «Feel Good Hit of the Summer» (2000) es una lista de sustancias que da vueltas como un riff, sin un antes ni un después. En «Fortress» (2017), una imagen cambia de dueño: primero la fortaleza es la defensa del otro; después la voz ofrece la suya, por si aquella cae. La canción deja de describir un estado y empieza a proponer un trato.

Quise comprobarlo en las 88 letras de sus ocho discos de estudio, de 1998 a 2023. La primera mitad de la impresión, que las canciones dejan de girar, aparece con solo contar líneas repetidas. Para la segunda, que avanzan, usé una medida que no encontró nada, y en la primera versión de este ensayo le eché la culpa a los embeddings. Me había saltado una comprobación muy simple: leer cada canción al revés, de la última estrofa a la primera. La medida da exactamente el mismo número.

Un número que contradice lo que oyes puede venir de una fórmula mal elegida, de un modelo que no entiende o de un oído que se entusiasmó. Yo culpé al modelo sin haber revisado la fórmula.

## Lo que se va es el estribillo

El estudio trabaja con la letra escrita, tal como la transcribe LRCLIB. Es texto mudo: no están las guitarras, ni el groove, ni la manera de cantar, ni quién canta, que en los primeros discos a veces es Nick Oliveri o Mark Lanegan y en los últimos es sobre todo Josh Homme. Sí queda cuántas veces se repite una línea, y para contar eso no hace falta ningún modelo.

En los tres primeros discos, más de un tercio de las líneas de una letra típica repite otra línea. Es la herencia del desert rock, donde la voz es un instrumento rítmico más y el estribillo funciona como un mantra. Desde *Lullabies to Paralyze* (2005) la repetición baja y las estrofas cargan con la exposición. Ningún disco posterior repite tanto como aquellos tres, y en el último, *In Times New Roman...* (2023), se repite el 17 % de las líneas, la mitad que en el debut. *Villains* (2017), producido con Mark Ronson y construido sobre el groove, trae de regreso parte de la repetición y a la vez tiene las letras más largas: la música recupera el bucle y las palabras siguen argumentando.

{{< figure class="wide" link="/img/qotsa-evolution/es/form-by-album.svg" src="/img/qotsa-evolution/es/form-by-album.svg" alt="Palabras por letra y fracción de líneas repetidas en cada disco; la mediana de palabras sube y la repetición baja, con un repunte en Villains" caption="Cada punto es una letra. La mediana de palabras sube de 132 en el debut a 243 en Villains; la repetición baja de 0,35 a 0,17, con un repunte en 2017." >}}

Contar líneas iguales se queda corto, porque una estrofa puede volver con otras palabras. Para eso sirven los embeddings. Un modelo convierte cada pasaje en una lista de números, un vector, y los pasajes que le resultan parecidos reciben listas parecidas, así que preguntar si una estrofa vuelve es medir la distancia entre dos puntos. Las letras pasaron por los dos modelos de OpenAI (`text-embedding-3-small` y `-large`), por tres modelos abiertos que corren localmente (E5 large, E5 small y MiniLM) y por TF–IDF, que pondera palabras y no sabe nada de significados.

Antes hubo que cortarlas, y se cortaron cada seis líneas. Salieron 513 bloques que aquí llamo estrofas por comodidad, aunque solo 22 coinciden con una estrofa de la transcripción. La **novedad** de una estrofa es su distancia a la anterior que más se le parece, en proporción a la distancia media entre las estrofas de esa canción. Si queda por debajo de 0,5, la estrofa cuenta como un regreso, y la proporción de regresos es la **recurrencia**.

En casi cualquier canción la novedad baja conforme avanza la letra, porque cada vez hay más estrofas a las que parecerse. En los discos de 1998 a 2002 baja mucho más en el último cuarto, cuando el estribillo final cierra el bucle. En los de 2013 a 2023, las últimas estrofas siguen trayendo algo nuevo.

{{< figure class="wide" link="/img/qotsa-evolution/es/novelty-profile.svg" src="/img/qotsa-evolution/es/novelty-profile.svg" alt="Seis paneles, uno por representación, muestran que la novedad de las estrofas baja a lo largo de la canción; en los discos tempranos es donde más cae en el último cuarto" caption="Novedad: distancia de cada estrofa a la anterior más parecida, dividida por la distancia media entre pares de la canción. Un valor bajo indica retorno a material ya cantado." >}}

Las seis representaciones ven subir la novedad de los discos tempranos a los tardíos, y en cinco los regresos caen más de lo que explicaría el azar (en la sexta, E5 small, también caen, pero con p = 0,094). Lo más elocuente de ese acuerdo es que TF–IDF esté en él. Cuantas más líneas repite una letra, menor suele ser su novedad (ρ de −0,59 a −0,75), y cuando un método que solo pondera palabras coincide con cinco modelos neuronales, lo que todos ven está en la superficie. Si se descuentan las líneas repetidas queda alrededor de la mitad de la subida, o menos. Y si se borran antes de medir, en las cuatro representaciones en que se probó queda menos de un tercio.

¿Y si las letras se cortan por otro lado? En las cuatro representaciones en que se probó, el resultado se mantiene con bloques de tres y de cuatro líneas, y se debilita con las estrofas que marca la transcripción. Con cinco o siete líneas empieza a perderse, y con ocho ya no está. Es probable que en un bloque tan largo el estribillo quede mezclado con lo que lo rodea. Tampoco da lo mismo dónde empieza el corte de seis líneas: si arranca un poco más abajo, el resultado pierde fuerza, y el que publiqué es el más favorable.

El conteo de líneas repetidas no depende de nada de eso y cae igual, del 35 % en los tres primeros discos al 21 % en los tres últimos. También es lo que mejor aguanta cuando se comparan discos y no canciones, una prueba más difícil de pasar, porque discos hay solo ocho: ahí, aun sin corregir, la novedad se distingue del azar en solo dos de las seis representaciones, y la recurrencia en tres. El resultado más firme del estudio es entonces que **las letras repiten menos líneas**, y para encontrarlo bastaba con contarlas. Llamarlas estribillo es una interpretación, porque la transcripción no lo marca. Los vectores registran lo mismo cuando el corte es lo bastante fino, y añaden poco. Elegí los periodos después de ver la serie completa, así que esta comparación, como todas las que hago entre discos, es exploratoria.

## La canción al revés da el mismo número

Si las canciones dejan de volver, ¿van hacia alguna parte? Intenté responderlo con una medida a la que llamé **deriva**. Toma todas las parejas de estrofas y mira si las que están más separadas en la letra quedan también más separadas en el espacio de los vectores, y después compara el resultado con el de las mismas estrofas barajadas. Parecía razonable: una canción que avanza debería alejarse de su comienzo más que su versión en desorden.

Para tener con qué contrastarla, dos modelos de lenguaje leyeron cada letra sin título, banda ni año y marcaron en cuáles se intenta algo, se cuenta un cambio o una imagen vuelve con otro sentido. A eso lo llamo arco.

| Medida | Qué pregunta | De 1998–2002 a 2013–2023 | Resisten entre 18 pruebas | Resisten entre 116 |
| --- | --- | --- | :---: | :---: |
| Novedad | ¿Cada estrofa trae material nuevo? | Sube en las 6 representaciones (p de < 0,001 a 0,014) | 6 de 6 | 4 de 6 |
| Recurrencia | ¿Una estrofa vuelve a otra anterior? | Baja en las 6 y se distingue del azar en 5 (E5 small: p = 0,094) | 5 de 6 | 4 de 6 |
| Deriva | ¿Las estrofas lejanas se distancian más que las vecinas? | Sin cambio detectable (p de 0,068 a 0,78) | 0 de 6 | 0 de 6 |

Las dos últimas columnas corrigen por haber hecho muchas pruebas a la vez, porque entre tantas alguna puede salir bien por suerte. Una cuenta solo las 18 de esta tabla; la otra, las 116 principales del estudio. No se ve que la deriva cambie con los años, ni que sea distinta en las 14 letras en que los dos lectores ven un arco. Leí ese resultado nulo como señal de que los embeddings no perciben la dirección.

La deriva pregunta si las estrofas se alejan entre sí cuanto más separadas están en la canción. No pregunta hacia dónde va la canción: la distancia coseno y la separación entre estrofas son simétricas, así que una canción y su inversión exacta obtienen la misma deriva —y la obtendrían igual incluso con un encoder perfecto—. Un resultado nulo aquí, por tanto, no muestra que los embeddings ignoren la dirección; muestra que esta medida no puede ponerla a prueba.

Piensa en la tabla de distancias de un mapa de carreteras: dice cuántos kilómetros hay entre cada par de pueblos, y le dice lo mismo al que va que al que vuelve. En las 87 letras con al menos tres estrofas, darle la vuelta a la canción cambia la deriva en 0,000 con los cuatro modelos locales en que se comprobó (los tres de antes y BGE-M3). En una canción sintética, hecha de seis vectores que pasan poco a poco de un polo a otro, vale 0,973 en los dos sentidos.

Tampoco basta con mirar qué tan lejos acaba una canción. «Feel Good Hit of the Summer» termina casi donde empezó, como uno esperaría, pero «Regular John», la que abre el primer disco, termina más lejos de su comienzo que «Fortress». El plano de abajo hace creer lo contrario porque aplasta más de mil dimensiones en dos y retiene solo el 8 % de la variación.

{{< figure class="wide" link="/img/qotsa-evolution/es/trajectory-pca.svg" src="/img/qotsa-evolution/es/trajectory-pca.svg" alt="Recorridos de estrofas en un plano PCA para tres periodos, todos desde el origen, con seis canciones destacadas" caption="E5 large. Todas las trayectorias parten del origen (punto vacío) y terminan en el punto lleno. El plano retiene solo el 8 % de la variación: es una vista, no la medida." >}}

De la deriva había sacado también una afirmación más pequeña: que en todas las épocas las estrofas vecinas se parecen más que las lejanas. Con los bloques de seis líneas es así. En las cuatro representaciones que se volvieron a probar, una letra típica queda entre el percentil 69 y el 81 de sus propias versiones barajadas, y el azar la dejaría en el 50. Pero con las estrofas de la transcripción baja a entre el 35 y el 52. Lo más probable es que el parecido lo pusiera el corte, que parte una estrofa en dos y deja las mitades en bloques vecinos. Retiro esa afirmación.

## La única canción que pasa la prueba lo hace sobre un eje escrito después de leerla

Para hablar de dirección hace falta una medida que distinga la ida de la vuelta. Una manera es fijar dos polos, descritos con frases propias y sin citar las letras, y mirar si las estrofas caminan de uno al otro. En la canción sintética, esa proyección da +1,000 al derecho y −1,000 al revés.

{{< figure class="wide" link="/img/qotsa-evolution/es/directional-axis-check.svg" src="/img/qotsa-evolution/es/directional-axis-check.svg" alt="El panel izquierdo muestra deriva idéntica hacia adelante y hacia atrás en canciones sintéticas mientras la proyección sobre un eje invierte el signo; el panel derecho muestra seis canciones de QOTSA, cada una sobre un eje escrito después de leerla, en cuatro encoders locales" caption="Izquierda: trayectorias sintéticas de polo a polo al derecho y al revés. Derecha: ρ de Spearman del orden de estrofas sobre el eje de cada canción, escrito después de leerla, en cuatro encoders locales. Puntos rellenos: p < 0,05, unilateral para los giros esperados y bilateral para los controles." >}}

La primera prueba fue con seis canciones leídas de cerca, cada una con su propio eje. En tres se esperaba un giro, y las otras tres eran controles. Ninguna de las doce pruebas de control dio una falsa alarma, aunque cuatro no podían darla: son las de «Feel Good Hit of the Summer», que tiene solo cuatro estrofas. En «I Sat by the Ocean» no aparece un rumbo, porque su choque cabe en una sola línea rodeada de estrofas que vuelven. «Un-Reborn Again» se inclina hacia su giro en los cuatro modelos, y en ninguno resiste la corrección por las doce pruebas de giro.

«Fortress» la resiste en uno solo. Avanza hacia el refugio ofrecido en los cuatro, y lo sigue haciendo con los otros once cortes que se le pudieron probar. Pero la p corregida, q, solo baja del límite de 0,05 en BGE-M3, y por muy poco: 0,0496. De los doce cortes lo consigue con tres, y si a la canción se le quita una estrofa, en ocho de los nueve casos deja de conseguirlo.

El avance de «Fortress» tampoco confirma mi lectura por su cuenta. Esa lectura, la que abre este ensayo, ya estaba publicada cuando el eje entró al repositorio, y los dos polos del eje la repiten con otras palabras: uno describe a quien se encierra detrás de un muro, y el otro, a quien ofrece refugio por si ese muro cae. La prueba muestra que la letra pasa de un vocabulario al otro en el orden en que yo la había leído. Para que dijera algo más haría falta un eje escrito por alguien que no conociera la canción.

En el catálogo completo no aparece nada así. Ahí se probaron tres ejes más amplios: de quedarse quieto a ofrecer un trato con condiciones, de dudar de las apariencias a poner a prueba la confianza y de guardar un rastro a soltarlo. Ninguno separa los discos tempranos de los tardíos. El primero es el que más se parece a la definición de arco. Aun así, en los cuatro modelos, las catorce letras en que los dos lectores ven uno avanzan por ese eje menos que las demás, al revés de lo previsto, y con el tercero pasa lo mismo. De esas ocho diferencias solo una resiste la corrección, así que las otras pueden ser azar. Si no lo son, los ejes y los lectores no están midiendo lo mismo, y estos datos no dicen cuál de los dos se acerca más a un arco.

## El vector nota que algo cambió

¿Y si al vector le faltaba espacio? En los modelos de OpenAI cada estrofa tenía que caber en 1.024 números, y quizá no alcanzan para guardar la relación entre dos pasajes. Los mismos bloques se pidieron entonces en la dimensión completa, 1.536 y 3.072, y se recortaron después hasta 256, algo que esos vectores admiten porque los primeros números de la lista cargan con lo principal.

{{< figure class="wide" link="/img/qotsa-evolution/es/openai-dimensions.svg" src="/img/qotsa-evolution/es/openai-dimensions.svg" alt="Diagrama de puntos con las diferencias de novedad, recurrencia y deriva para text-embedding-3-small y -large a 256, 512, 1024 y la dimensión nativa" caption="Cada fila es un modelo de OpenAI en una dimensión. Punto lleno: p < 0,05. Las 16 diferencias de novedad y recurrencia resisten también la corrección entre las 24 comparaciones de época, que son las de las tres primeras columnas. Punto vacío: sin diferencia detectable." >}}

Con estas medidas, **256 dimensiones llevan a la misma conclusión que 3.072**. Pero ninguna pregunta quién le hace qué a quién. Lo más parecido eran doce tríos de frases (una de partida, otra que dice lo mismo y otra que dice algo distinto). Solo se corrieron a 1.024 dimensiones, y los dos modelos fallaron los dos tríos en que los participantes intercambian papeles. Falta saber si ahí ayudaría un vector más largo, o si el problema viene del entrenamiento, que suele acercar los textos que tratan de lo mismo aunque la relación entre sus actores se invierta.

Otra pista vino de las seis canciones leídas de cerca. En cada una se comparó un pasaje temprano y otro tardío con dos descripciones escritas para esa canción: A, la posición inicial, y B, el giro.

{{< figure class="wide" link="/img/qotsa-evolution/es/arc-endpoints.svg" src="/img/qotsa-evolution/es/arc-endpoints.svg" alt="Seis paneles muestran los márgenes temprano y tardío entre dos descripciones de cada canción con ventanas de una, tres y seis líneas" caption="OpenAI large. Círculo vacío: pasaje temprano. Punto lleno: pasaje tardío. A la derecha del cero: más cerca de la descripción B." >}}

En «Fortress» los dos pasajes caen a lados opuestos con los tres modelos neuronales que se probaron, midan una, tres o seis líneas, y con TF–IDF cuando miden tres o seis. La letra cambia de vocabulario al pasar de levantar muros a ofrecer amparo, y a TF–IDF le basta con eso. El vector nota que el pasaje tardío es distinto; nada indica que note quién protege a quién.

En «I Sat by the Ocean» dos barcos se cruzan en silencio. La línea vuelve dos veces cerca del final, y enseguida llega el choque. Si el pasaje es de una sola línea, los tres modelos separan la distancia del choque. Si es de seis no los separa ninguno, porque el choque queda mezclado con los regresos que lo rodean. En un buscador los pasajes repetidos pueden estorbar, porque le quitan el lugar a otros. Aquí la repetición es parte del sentido: el choque pesa porque sigue a la distancia, y un sistema que quitara los pasajes repetidos antes de indexar podría guardar el golpe sin lo que lo prepara.

La última pista salió de poner en orden inverso las líneas de tres pasajes de seis. Sus vectores apenas se movieron: el coseno con el original, que vale 1 cuando los dos vectores coinciden, quedó entre 0,926 y 0,967 en los modelos de OpenAI y entre 0,996 y 0,997 en E5 large. Como referencia, dos estrofas distintas de una misma canción quedan alrededor de 0,51 en los de OpenAI y de 0,92 en E5 large, así que para los tres un pasaje con las líneas al revés sigue siendo casi el mismo pasaje.

Estos resultados sugieren que los embeddings pueden perder las relaciones entre pasajes: quién actúa sobre quién, en qué orden y bajo qué condición. Es poco para probarlo: dos tríos de frases, tres pasajes al revés y una letra que se diluye en un bloque ancho. Además, en una canción cambian a la vez las palabras, el tamaño del pasaje y la etiqueta que le puso un lector. Hacía falta un texto en el que lo único distinto fuera la relación.

## Con las mismas palabras, el vector casi no distingue qué pasó primero

*Nadia handed the backup key to Omar. Omar handed the backup key to Nadia.* Las dos frases tienen exactamente las mismas palabras, y al final la llave está en manos distintas.

La prueba son 210 pares como ese, en inglés y sin una sola línea de canciones. En 70 se invierten los papeles, en 70 el orden (qué pasó antes, qué causó qué) y en 70 la condición (*if*, *only if*). Uno de ellos es «Fortress» en miniatura: Tessa le ofrece refugio a Devon, o Devon se lo ofrece a Tessa. Cada frase se busca con dos consultas. Si la llave pasó de Nadia a Omar, una sigue el orden de la frase correcta, *Nadia gave Omar the spare key* (congruente), y la otra dice lo mismo en el orden de la falsa, *Omar received the spare key from Nadia* (incongruente). Son cuatro comparaciones por par, 840 en total, y los atajos no sirven: si se cuentan palabras las dos frases empatan siempre, y si se mira a quién o qué se nombra primero se acierta la mitad.

Para saber si los pares estaban bien hechos, un modelo de otra familia revisó las cuatro comparaciones de cada uno, y en 70 de los 210 las dio todas por buenas. El protocolo pone esos 70 como conjunto principal, y la tabla empieza por ellos. El auditor también se equivoca, a veces justo en lo que se quiere medir: el par de Tessa y Devon quedó fuera porque, con la frase en pasiva, le dio lo mismo quién amparaba a quién. De los 70, 51 son de papeles, 14 de orden y 5 de condición, y no quedó ninguna de las 35 cadenas de causa y efecto.

{{< figure class="wide" link="/img/qotsa-evolution/es/relational-benchmark.svg" src="/img/qotsa-evolution/es/relational-benchmark.svg" alt="Los paneles izquierdos muestran la exactitud total, en los pares de papeles y en los de orden, para tres referencias, cuatro modelos de embeddings y dos rerankers; el panel derecho compara la exactitud cuando el orden de las palabras ayuda y cuando estorba" caption="Punto lleno: los 70 pares que confirmó el auditor, con un intervalo del 95 % por par. Aro tenue: los 210. A la derecha, los mismos 70 con el orden de las palabras a favor (lleno) y en contra (vacío)." >}}

| Modelo (todos locales) | Tipo | Total, 70 pares [IC 95 %] | Papeles (51) | Orden (14) | Congruente / incongruente (brecha) | Las 4 de un par | Total, los 210 |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Coincidencia de palabras | Referencia | 0,500 [0,500, 0,500] | 0,500 | 0,500 | 0,500 / 0,500 (0,000) | 0,0 % | 0,500 |
| Posición en la frase | Referencia | 0,500 [0,500, 0,500] | 0,500 | 0,500 | 1,000 / 0,000 (+1,000) | 0,0 % | 0,500 |
| TF–IDF (1–2 gramas) | Referencia | 0,514 [0,493, 0,536] | 0,520 | 0,500 | 0,579 / 0,450 (+0,129) | 0,0 % | 0,506 |
| `multilingual-e5-small` | Bi-encoder | 0,582 [0,543, 0,625] | 0,598 | 0,482 | 0,571 / 0,593 (−0,021) | 10,0 % | 0,538 |
| `paraphrase-multilingual-MiniLM-L12-v2` | Bi-encoder | 0,571 [0,529, 0,614] | 0,613 | 0,411 | 0,700 / 0,443 (+0,257) | 4,3 % | 0,550 |
| `BAAI/bge-m3` | Bi-encoder | 0,611 [0,564, 0,657] | 0,642 | 0,429 | 0,857 / 0,364 (+0,493) | 14,3 % | 0,610 |
| `multilingual-e5-large-instruct` | Bi-encoder | 0,732 [0,679, 0,786] | 0,804 | 0,411 | 0,857 / 0,607 (+0,250) | 30,0 % | 0,671 |
| `cross-encoder/ms-marco-MiniLM-L-6-v2` | Reranker | 0,561 [0,507, 0,611] | 0,627 | 0,286 | 0,836 / 0,286 (+0,550) | 5,7 % | 0,556 |
| `BAAI/bge-reranker-v2-m3` | Reranker | **0,932** [0,900, 0,961] | 0,926 | 0,929 | 0,971 / 0,893 (+0,079) | 77,1 % | 0,826 |

Los cuatro modelos de embeddings (*bi-encoders*, porque codifican cada texto por su lado) sacan entre 0,571 y 0,732, donde 0,500 es el azar. El mejor, E5 large, recibió una instrucción escrita para esta prueba, buscar el pasaje que expresa exactamente la misma relación. Sin ella también queda primero: con otras dos instrucciones de sus autores, o con ninguna, saca entre 0,704 y 0,736. En los 14 pares confirmados sobre qué pasó primero, como *The crew sealed the hatch before the pressure dropped* y su inverso, los cuatro quedan por debajo del azar, de 0,411 a 0,482. Con los 70 pares de orden, la mitad sobre causas y efectos, van de 0,450 a 0,525. Y cuando la consulta cuenta las cosas en el orden de la frase falsa, tres de los cuatro pierden entre 25 y 49 puntos. El cuarto, E5 small, no pierde, pero se queda en 0,582.

Cabía una objeción seria: quizá la relación está en el vector y el coseno no sabe leerla. Ya vistos esos resultados, se entrenaron tres clasificadores pequeños sobre los mismos vectores para ver si alguno la encontraba. Sobre los 210 pares, el mejor sumó 0,024, y el orden no pasó de 0,564. Con 168 pares para entrenar no se puede descartar que otro, con muchos más datos, la encuentre.

Lo que sí movió el resultado fue dejar que el modelo leyera juntas la consulta y la frase, que es lo que hace un *reranker*. El de BGE, construido sobre la misma base que BGE-M3, lleva el total de 0,611 a 0,932 y el orden de 0,429 a 0,929, y acierta las cuatro comparaciones en 54 de los 70 pares. El auditor también lee las dos frases juntas, así que pudo confirmar los pares más fáciles para un reranker. En los 140 que no confirmó la ventaja es la mitad, pero sigue ahí: 0,773 frente a 0,609. Y no cualquier reranker sirve. MS MARCO MiniLM, ligero y muy usado en producción, se queda en 0,561: cuando el orden de las palabras le ayuda saca 0,836, y cuando le estorba, 0,286, muy por debajo del azar.

Las frases son sintéticas, limpias y en inglés, y la mayoría de los pares confirmados pregunta quién le hace qué a quién. Los modelos corren localmente, y nadie fijó de antemano un puntaje para aprobar. Con esos límites, la sospecha sobre los vectores tiene por fin una prueba que las canciones no podían darle.

## Dejar el estribillo no bastó

Queda la impresión del principio. Todavía no la ha revisado ninguna persona, solo los dos modelos que marcaron los arcos, GPT-5.4 mini y Claude Haiku 4.5 (Mini y Haiku). Buscaron primero ocho temas y después seis subtemas, escritos tras explorar el corpus. Los arcos salen de lo que la letra hace con esos subtemas.

Coinciden poco: sobre si una canción tiene arco, su κ es de 0,34, donde 0 es lo que daría el azar y 1 el acuerdo perfecto. Y aunque coincidieran más, son dos modelos entrenados con textos parecidos, y su acuerdo no reemplaza el juicio de una persona. Por separado también se equivocan. En otra prueba, Mini recibió las líneas exactas de «Feel Good Hit of the Summer» y dio por respaldada una descripción en la que alguien cambia de conducta paso a paso. Las líneas que citó existen, y son una lista.

Con esa reserva, los dos coinciden en un arco en 2 de las 34 letras de 1998–2002 y en 11 de las 29 de 2013–2023. Dan ganas de unir las dos mitades y decir que el bucle le cedió el paso al arco, y así se tituló la primera versión de este ensayo, *From Loop to Arc*. Los discos de en medio no lo permiten. En *Lullabies to Paralyze* y *Era Vulgaris* las últimas estrofas ya vuelven mucho menos sobre lo cantado, y en sus 25 letras los lectores coinciden en un solo arco. En las ocho que están entre las más largas del catálogo no coinciden en ninguno. Haiku, por su cuenta, ve once en esas 25 y cuatro en esas ocho, así que una versión más gradual sigue en pie. *Villains*, en cambio, es el disco con más arcos acordados (5 en 9 letras) y también el que más se repite desde 2005: el 29 % de las líneas en una letra típica, no tan lejos del 35 % del debut.

{{< figure class="wide" link="/img/qotsa-evolution/es/arcs-by-album.svg" src="/img/qotsa-evolution/es/arcs-by-album.svg" alt="Porcentaje de letras con arco por disco y lector, en aumento en los discos tardíos, con una comparación por tercios de longitud de la letra" caption="Un arco es un subtema definido a posteriori que se marca como intentado, cambiado o revalorado en lugar de mantenerse." >}}

Sea lo que sea lo que cambió hacia 2013, dejar el estribillo no bastó para traerlo. Hay una explicación que la forma no ve: *...Like Clockwork* llegó después de una operación con complicaciones y de una depresión de Homme, las dos bien documentadas. Y hay una más aburrida, que las letras tardías son más largas. Al controlar a la vez la longitud y la repetición, el aumento deja de distinguirse del azar en los dos lectores (p = 0,057 en Mini y 0,725 en Haiku). Con la primera rúbrica, que según su propio archivo se fijó antes de leer el catálogo, Mini ve subir los arcos, de 22 de 34 letras a 27 de 29. Haiku no: pasa de 9 de 34 a 7 de 29.

## A una promesa no le falta nada

Los temas de las canciones casi no cambian. En promedio entre los dos lectores, el deseo y el apego aparecen en alrededor del 60 % de las letras en los dos extremos de los 25 años, y el poder y el control pasan de la mitad casi siempre. Lo que crece está en los subtemas, escritos después de leer y por eso exploratorios: el amparo ofrecido sube del 4 % al 29 % de las letras, y la credibilidad y la promesa, del 50 % al 79 %. En «Fortress» están los dos.

{{< figure class="wide" link="/img/qotsa-evolution/es/topics-timeline.svg" src="/img/qotsa-evolution/es/topics-timeline.svg" alt="Ocho temas y seis subtemas, disco por disco, sobre un eje de años reales; las filas de los temas son casi planas mientras suben el amparo ofrecido, la credibilidad y los rastros" caption="Verde: temas de la primera rúbrica. Óxido: subtemas escritos después, cada uno bajo el tema que más sube, en proporción, cuando ese subtema aparece. Franja sombreada: desacuerdo entre lectores." >}}

El desacuerdo entre los lectores tiene una forma. Mini ve arco en 16 canciones y Haiku en 39, y 14 de las de Mini están entre las de Haiku. Con totales tan distintos, κ no podía pasar de 0,44: aunque las 16 de Mini estuvieran todas en la lista de Haiku, a esta le sobrarían 23. Y de las 33 veces en que los dos ven el mismo subtema y discrepan sobre qué hace la letra con él, 16 son la misma discusión: para uno se mantiene y para el otro se intenta.

En «Fortress» lo que está en disputa es una oferta. Haiku ve en ella tres intentos (el amparo, la promesa y el esfuerzo por retener a la otra persona). Mini ve las mismas posiciones, quietas, y por eso la canción no entra en la matriz de abajo. La canción cuyo cambio de dueño me parece más claro es justo la que divide a los lectores.

{{< figure class="wide" link="/img/qotsa-evolution/es/arc-swimlane.svg" src="/img/qotsa-evolution/es/arc-swimlane.svg" alt="Matriz de subtemas por disco con las catorce letras en que ambos lectores ven un arco; señala arcos abiertos, cambios afirmados y desacuerdos sobre el tipo" caption="Círculo vacío: arco abierto (una oferta o un intento). Lleno: cambio tratado como ocurrido. Medio círculo: los lectores coinciden en el subtema, pero discrepan en el tipo de desarrollo." >}}

En doce de las catorce letras de la matriz los lectores coinciden también en el subtema. Cuatro cuentan un cambio o le dan otro sentido a una imagen, y lo hacen a medias: en «Emotion Sickness» la fiebre cede, pero nada dice qué la hizo ceder. En otras dos, uno lee un intento donde el otro lee un hecho. Las seis que quedan son intentos sin desenlace: tres prueban un remedio y tres ofrecen amparo, como «Villains of Circumstance», que promete volver y nunca vuelve. Yo las había llamado arcos abiertos, como si les faltara un final. A las que ofrecen algo ya no creo que les falte. Una promesa queda hecha en cuanto se dice, y cumplirla ocurre fuera de la canción. El trato de «Fortress» está entero en la letra, aunque la letra no diga qué contestó la otra persona.

## Qué todavía necesita ojos humanos

Quedan cuatro pasos pendientes, y en los cuatro hacen falta otras personas.

1. Dos o tres personas que no sepan el disco, el año ni lo que dijeron los modelos leen las 14 letras de la matriz, «Fortress» y las 8 letras largas de 2005–2007. Antes de preguntarles por un arco, se les pregunta qué hace la voz en cada estrofa: si cuenta, pide, ofrece o promete.
2. El acuerdo se mide con la κ de Cohen o la α de Krippendorff, con intervalos bootstrap, y el de las personas entre sí se publica al lado del de las personas con los modelos.
3. El estudio se repite con modelos más grandes como lectores, en este catálogo y en otras bandas donde la longitud y la época varíen por separado. Los polos de cada eje los escribe alguien que no haya leído las canciones. Las rúbricas, los polos y los márgenes se publican en su propio *commit* antes de correr nada, para que cualquiera pueda comprobar qué fue primero.
4. Dos personas revisan los 140 pares que el auditor no confirmó, y el diseño se lleva a la prosa de un sistema real de búsqueda y generación (RAG). Ahí también se puede ver si pasar de 256 a 3.072 dimensiones cambia algo en los pares, que es lo que la prueba de dimensiones nunca midió.

## Antes de creerle a un número, dale la vuelta al texto

Lee «Fortress» de la última estrofa a la primera. La voz empieza ofreciendo su fortaleza y termina contando que la otra persona se encierra en la suya. La canción empieza por proponer un trato y acaba describiendo un estado. Es otra canción, y la deriva no se entera. Da el mismo número en los dos sentidos, y lo daría con 256 dimensiones, con 3.072 o con un modelo perfecto, porque una distancia es la misma desde cualquiera de sus dos extremos. Un trato no. Hay quien ofrece y quien recibe, y hay un antes.

Esa ceguera era de la medida, y yo se la cargué a los vectores. De ellos sé bastante menos: con frases de laboratorio, cuatro modelos locales casi no distinguen qué pasó primero.

Las pruebas todavía no confirman lo que oí en «Fortress»: el eje que la ve avanzar se escribió después de leerla, y ese avance solo resiste la corrección en un modelo de cuatro, por muy poco. Con la banda, mi oído se apuró. Oí un solo cambio donde parece haber dos, separados por ocho años: desde 2005 las letras repiten menos, y los arcos en que coinciden los dos lectores no abundan hasta 2013. Todavía no sé qué trajo el segundo.

La próxima vez que una métrica te dé un resultado, pregúntate qué tendría que pasar para que diera otro. Dale el mismo texto con los pasajes en orden inverso. Si por construcción el número no puede moverse, esa medida no distingue la ida de la vuelta, y alargar el vector no lo arregla. Corta después el texto en fragmentos de otro tamaño y mira si el hallazgo sigue ahí. A los modelos, tanto al que hace los vectores como al reranker, dales pares como el de la llave: las mismas palabras, la relación invertida, y todo escrito con la prosa de tu propio sistema. El [código de la prueba](https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/tree/master/research/qotsa-evolution/synthetic-relational-benchmark) está listo para recibirlos, y conviene correrla, porque estas tasas no se trasladan solas a manuales técnicos, normativas internas o notas clínicas. Y antes de fiarte de tu propia lectura, pide la de alguien que no sepa qué esperabas encontrar. Si vas a medir con un eje, que los polos los escriba alguien que no haya leído el texto.

Darle la vuelta a un texto es una línea de código. Escribir los pares lleva bastante más, y al final puede tocarte retirar algo que ya habías publicado. Este ensayo ha retirado cuatro conclusiones, y la dirección de esta página todavía lleva una de ellas: *from loop to arc*.

<details>
<summary><strong>Registro del experimento y límites prácticos</strong></summary>

**Corpus.** Ocho discos de estudio, de *Queens of the Stone Age* (1998) a *In Times New Roman...* (2023): 90 pistas, 88 con letra (transcripciones de LRCLIB; las alternativas de Genius se guardaron para comprobar la sensibilidad). Cortadas cada seis líneas dan 513 bloques, de 2 a 12 por canción, y 87 canciones tienen al menos tres. Las letras, los vectores y las respuestas de los proveedores quedan en una caché privada; los JSON públicos guardan solo identificadores, métricas derivadas, etiquetas y coordenadas de baja dimensión.

**El corte.** Hasta el 29 de diciembre de 2026, el ensayo decía que las letras se habían partido en sus líneas en blanco. No fue así: el código corta cada seis líneas y se salta las que están vacías. Solo 22 de los 513 bloques coinciden con una estrofa de la transcripción, y de los 341 cortes que se pueden comprobar, 251 caen dentro de una. Hay 15 letras (4 tempranas y 11 tardías) sin ninguna línea en blanco, y en el corte por estrofas cada una cuenta como un solo bloque y queda fuera de la comparación. La comparación entre discos tempranos y tardíos se repitió con otros trece cortes en E5 large, E5 small, MiniLM y TF–IDF, pero no en los modelos de OpenAI. La tabla da la p unilateral más baja y la más alta de esas cuatro representaciones, cuántas de las ocho pruebas de novedad y recurrencia resisten la corrección (que en cada corte incluye también las cuatro de deriva) y, para todo el catálogo, la mediana de deriva de cada representación. Las permutaciones se sortearon de nuevo, y por eso la fila publicada puede variar en la tercera cifra decimal. Los resultados completos están en [este JSON](/research/qotsa-evolution/cut-sensitivity.json).

| Corte | Bloques | Novedad (p) | Recurrencia (p) | Resisten la corrección | Percentil de deriva |
| --- | :---: | :---: | :---: | :---: | :---: |
| Cada 3 líneas | 985 | < 0,001 a 0,006 | < 0,001 a 0,001 | 8 de 8 | 71–80 |
| Cada 4 líneas | 748 | 0,005 a 0,015 | < 0,001 a 0,011 | 8 de 8 | 70–79 |
| Cada 5 líneas | 609 | 0,013 a 0,142 | 0,002 a 0,460 | 2 de 8 | 73–81 |
| **Cada 6 líneas (el publicado)** | 513 | < 0,001 a 0,015 | < 0,001 a 0,094 | 7 de 8 | 69–81 |
| Cada 6, empezando de 1 a 5 líneas después | 528–591 | 0,002 a 0,550 | < 0,001 a 0,336 | 1 a 4 de 8 | 73–90 |
| Cada 7 líneas | 446 | 0,033 a 0,175 | 0,001 a 0,930 | 2 de 8 | 70–79 |
| Cada 8 líneas | 391 | 0,031 a 0,394 | 0,769 a 0,977 | 0 de 8 | 62–79 |
| Cada 10 líneas | 328 | 0,017 a 0,502 | 0,997 a 1,000 | 0 de 8 | 62–83 |
| Estrofas de la transcripción (73 letras; 71 en la deriva) | 563 | 0,006 a 0,099 | 0,015 a 0,021 | 0 de 8 | 35–52 |
| Esas estrofas, o 6 líneas donde no las hay | 647 | 0,002 a 0,013 | < 0,001 a 0,003 | 8 de 8 | 40–54 |

Las líneas repetidas no dependen del corte: su mediana baja del 35 % en los tres primeros discos al 24 % en 2005–2007 y al 21 % en los tres últimos (p = 0,0002). Del primer disco al último baja del 35 % al 17 %. La letra de «Fortress» no tiene líneas en blanco, y otros once cortes la cambian. Con todos mantiene el signo en los cuatro modelos, aunque en E5 small la ρ llega a bajar a 0,07. En BGE-M3 la p más alta es 0,0302, y la canción resiste la corrección con tres de los doce: el publicado (q = 0,0496), el de tres líneas (0,020) y el de seis que empieza una línea después (0,043).

**Representaciones.** OpenAI `text-embedding-3-small` y `-large` a 1.024 dimensiones (octubre de 2026) y en su dimensión nativa (3 de noviembre de 2026; 21.822 tokens por modelo, USD 0,0033 en total), con prefijos Matryoshka de 512 y 256. En la misma máquina, `multilingual-e5-large-instruct`, `multilingual-e5-small` y `paraphrase-multilingual-MiniLM-L12-v2` (ventana de 256 tokens), más `BAAI/bge-m3`, que se añadió para los ejes y la prueba de frases. TF–IDF usa unigramas y bigramas. Las seis representaciones principales ordenan las canciones casi igual por novedad (ρ de 0,77 a 0,97).

**Trayectorias.** La deriva es la correlación de Spearman entre \(|i - j|\) y \(1 - \cos(v_i, v_j)\), convertida en percentil frente a las reordenaciones de las mismas estrofas (todas, hasta seis estrofas; 2.000 al azar por encima): entre el 74 % y el 82 % de las letras supera el 0,50, entre el 8 % y el 20 % llega a 0,95, y las medianas por periodo van de 0,67 a 0,84. Los periodos se comparan con 20.000 permutaciones dentro de tercios de número de estrofas, y las 18 pruebas de esta familia se corrigen juntas (BH-FDR). La novedad sube en las seis representaciones (p unilateral de < 0,001 a 0,014, q ≤ 0,025; con solo los dos extremos, p de 0,0002 a 0,020). La caída de la recurrencia es significativa en cinco (q ≤ 0,025) y, con solo los dos extremos, en cuatro (E5 large queda en p = 0,051 y E5 small en 0,070). En E5 small su mediana cae a 0 en el periodo medio y luego vuelve a subir. Las 14 letras con arco se comparan con las otras 73 con una prueba bilateral de Mann–Whitney, y su deriva no se distingue de la del resto (p de 0,43 a 0,94). La novedad del final menos la del comienzo sí sube de los discos tempranos a los tardíos en cinco de seis representaciones tras la corrección (en E5 small, q = 0,051), porque los estribillos finales de los primeros hunden la novedad de cierre. Pero en un recorrido limpio de polo a polo vale 0,000 en los dos sentidos, y no distingue las letras con arco (p de 0,57 a 0,98).

**Dimensiones y discos.** En las ocho variantes de OpenAI, las 16 diferencias entre épocas en novedad y recurrencia resisten la corrección entre sus 24 pruebas, y la deriva no cambia (p de 0,24 a 0,73). Ninguna de otras 24 pruebas distingue las letras con arco (p de 0,38 a 1,00). Canción por canción, la novedad a 256 dimensiones y en la dimensión nativa correlaciona 0,95 en `large` y 0,97 en `small`. En los modelos neuronales, el centro de un disco queda algo más lejos del de otro cuantos más años los separan (ρ de 0,26 a 0,34; en TF–IDF, −0,02), pero con ocho discos ninguna de esas correlaciones se distingue del azar (permutación exhaustiva, p de 0,07 a 0,12 en los neuronales).

{{< figure class="wide" link="/img/qotsa-evolution/es/catalogue-pca-centroids.svg" src="/img/qotsa-evolution/es/catalogue-pca-centroids.svg" alt="Seis paneles sitúan el centro de las estrofas de cada disco en las dos primeras componentes principales del catálogo, unidos en orden de publicación" caption="Cada punto es el centro de las estrofas de un disco. Óxido, violeta y verde: periodos temprano, medio y tardío." >}}

**Todas las pruebas juntas.** Las 116 principales son 18 de trayectorias, 48 de las dimensiones de OpenAI, 14 de los lectores, 12 de los ejes de las canciones y 24 de los del catálogo; seis se repiten, y sin ellas los recuentos de novedad, recurrencia y deriva no cambian. Con todas corregidas a la vez, la novedad queda justo fuera en `large` y TF–IDF (q = 0,052), igual que la recurrencia en E5 large (0,053); en E5 small, la recurrencia da 0,23. De las 16 diferencias entre épocas en las dimensiones de OpenAI quedan 10. Las comprobaciones de este apartado y de los dos que siguen están en [este JSON](/research/qotsa-evolution/robustness-checks.json).

**El disco como unidad.** Las pruebas tratan cada canción como independiente, y las canciones vienen en discos. Al comparar los tres primeros con los tres últimos hay solo 20 repartos posibles, p no puede bajar de 0,05 y ninguna medida baja de 0,10, tampoco la de las líneas repetidas. Si se reparten los tres periodos entre los ocho discos hay 560: la caída de las líneas repetidas da p = 0,005; la novedad baja de 0,05 en E5 large (0,046) y E5 small (0,039), y la recurrencia, en `small` (0,018), `large` (0,016) y TF–IDF (0,004). Son p sin corregir. Las canciones de un mismo disco apenas se parecen más entre sí que las de otros discos de su periodo (correlación intraclase de −0,06 a 0,10).

**La novedad sin las líneas repetidas.** Con la proporción de líneas repetidas dentro de la regresión, queda entre el 32 % y el 60 % de la subida si se controla el logaritmo del número de estrofas, y entre el 24 % y el 53 % con los tercios que usa el ensayo. La otra prueba borra cada línea que ya salió, corta la letra otra vez y recalcula los vectores: queda el 30 % en E5 large, el 28 % en E5 small, el 4 % en TF–IDF y el 1 % en MiniLM, y en ninguno se distingue del azar (p de 0,078 a 0,94). Los modelos de OpenAI no se volvieron a correr.

**Inversión y ejes.** Invertir las 87 letras con al menos tres estrofas cambia en 0,000 la deriva y la distancia relativa entre la primera y la última estrofa, en los cuatro modelos locales. En el recorrido sintético limpio, con seis estrofas entre dos polos a 60°, la deriva es 0,973 en los dos sentidos y la ρ sobre el eje, +1,000 y −1,000 (percentiles 0,999 y 0,001). En 100 recorridos con ruido, de ocho estrofas en 384 dimensiones (σ = 0,04), la deriva media es 0,8985 en los dos sentidos y la ρ media, +0,9998 y −0,9998. Cada polo se define con cuatro frases ancla en inglés, escritas después de leer la canción. La tabla da ρ y, entre paréntesis, p: unilateral en los tres giros esperados y bilateral en los controles, sobre todas las ordenaciones posibles de las estrofas (en «Un-Reborn Again», que tiene doce, sobre dos millones al azar).

| Canción | E5 large | E5 small | MiniLM | BGE-M3 |
| --- | :---: | :---: | :---: | :---: |
| «Fortress» (giro) | 0,617 (0,043) | 0,667 (0,029) | 0,467 (0,106) | 0,833 (0,0041) |
| «Un-Reborn Again» (giro) | 0,315 (0,160) | 0,545 (0,036) | 0,559 (0,032) | 0,280 (0,190) |
| «I Sat by the Ocean» (giro) | 0,300 (0,342) | −0,400 (0,775) | −0,100 (0,608) | 0,100 (0,475) |
| «Feel Good Hit of the Summer» (control) | 0,400 (0,750) | −0,400 (0,750) | 0,400 (0,750) | −0,400 (0,750) |
| «Sick, Sick, Sick» (control) | −0,600 (0,097) | −0,250 (0,521) | −0,100 (0,810) | −0,017 (0,982) |
| «Villains of Circumstance» (control) | 0,257 (0,658) | 0,314 (0,564) | −0,029 (1,000) | 0,371 (0,497) |

De las doce pruebas de giro, solo «Fortress» con BGE-M3 resiste la corrección (q = 0,0496; con 2.000 ordenaciones al azar se había publicado 0,042). Si se le quita la misma estrofa en los cuatro modelos, q va de 0,064 a 0,143 en ocho de los nueve casos y baja a 0,032 cuando falta la cuarta. De las doce de control, cuatro no podían fallar: con las cuatro estrofas de «Feel Good Hit of the Summer», la p bilateral más baja posible es 0,083. Los tres ejes del catálogo no separan épocas con ningún modelo (p bilateral de 0,12 a 0,90). En dos de ellos, de quedarse quieto a ofrecer un trato y de guardar a soltar, las 14 letras con arco avanzan menos que las otras 73 en los cuatro modelos. Esa diferencia resiste la corrección una sola vez, en el eje de guardar a soltar con MiniLM (p = 0,0015, q = 0,036).

**Prueba de frases.** Los papeles incluyen agente y paciente, transferencias y verbos sociales asimétricos; el orden, `before`/`after` y cadenas causales; la condición, `if`/`then` y `only if` (*The vault opens only if two officers enter their keys* y su recíproca). Las dos frases de cada par tienen las mismas palabras, comprobado por código, y la mitad de las 840 comparaciones son congruentes. El auditor fue un modelo de inferencia, `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`. En los 65 pares de condición que no confirmó, lo que más hace es tomar por equivalente la recíproca (129 de las 197 comparaciones rechazadas). En los 56 de orden, no acepta la paráfrasis correcta (107 de 142), y en los 19 de papeles tampoco (39 de 48).

En los 70 confirmados, el reranker de BGE le saca 0,321 a BGE-M3 (IC 95 % por par, con 10.000 remuestreos, [0,271, 0,371]), y en los otros 140, 0,164 ([0,125, 0,204]). Si se promedian los dos órdenes de entrada llega a 0,961, con 62 de los 70 pares completos. En los cinco pares de condición los modelos de embeddings sacan de 0,600 a 0,900, y con cinco no se puede concluir nada. La otra tabla que pide el protocolo, como comprobación de sensibilidad, usa los 210:

| Los 210 pares | Total [IC 95 %] | Papeles | Orden | Condición | `if` / `only if` | Congruente / incongruente (brecha) | Las 4 de un par |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Coincidencia de palabras | 0,500 [0,500, 0,500] | 0,500 | 0,500 | 0,500 | 0,500 / 0,500 | 0,500 / 0,500 (0,000) | 0,0 % |
| Posición en la frase | 0,500 [0,500, 0,500] | 0,500 | 0,500 | 0,500 | 0,500 / 0,500 | 1,000 / 0,000 (+1,000) | 0,0 % |
| TF–IDF (1–2 gramas) | 0,506 [0,496, 0,515] | 0,518 | 0,500 | 0,500 | 0,500 / 0,500 | 0,533 / 0,479 (+0,055) | 0,0 % |
| `multilingual-e5-small` | 0,538 [0,519, 0,558] | 0,582 | 0,482 | 0,550 | 0,607 / 0,493 | 0,543 / 0,533 (+0,010) | 5,7 % |
| `paraphrase-multilingual-MiniLM-L12-v2` | 0,550 [0,520, 0,580] | 0,604 | 0,450 | 0,596 | 0,800 / 0,393 | 0,631 / 0,469 (+0,162) | 10,5 % |
| `BAAI/bge-m3` | 0,610 [0,582, 0,639] | 0,618 | 0,514 | 0,696 | 0,900 / 0,493 | 0,752 / 0,467 (+0,286) | 15,7 % |
| `multilingual-e5-large-instruct` | 0,671 [0,642, 0,701] | 0,768 | 0,525 | 0,721 | 0,864 / 0,579 | 0,755 / 0,588 (+0,167) | 22,9 % |
| `cross-encoder/ms-marco-MiniLM-L-6-v2` | 0,556 [0,527, 0,586] | 0,618 | 0,468 | 0,582 | 0,771 / 0,393 | 0,769 / 0,343 (+0,426) | 8,1 % |
| `BAAI/bge-reranker-v2-m3` | **0,826** [0,799, 0,852] | 0,907 | 0,761 | 0,811 | 0,921 / 0,700 | 0,900 / 0,752 (+0,148) | 50,0 % |

En los 210, los cuatro modelos de embeddings quedan por debajo de 0,48 en `before`/`after`. Con la condición parece importar la forma de decirla. Si la frase dice *if the server overheats* y la consulta *whenever the server gets too hot*, la marca va en las dos justo antes de la condición; con *only if* la consulta tiene que decirlo de otra manera, y todos los modelos bajan. El reranker de BGE le saca 0,217 a BGE-M3 ([0,183, 0,250]; p = 0,0001, q = 0,00016), y con los dos órdenes promediados llega a 0,850, con el 55,7 % de los pares completos. MS MARCO MiniLM queda a 0,006 de MiniLM ([−0,026, 0,037], p = 0,77).

La instrucción de E5 large era *Given a query, retrieve the passage that expresses the exact same relation*. Con ella saca 0,732 en los 70 pares y 0,671 en los 210. Con la de búsqueda web de sus autores, 0,704 y 0,661; con la de texto parecido, 0,732 y 0,670; sin ninguna, 0,736 y 0,688. Ninguna de esas diferencias se distingue del azar (p de 0,19 a 1). Todo corrió localmente, sin llamadas pagadas y con productos punto de 64 bits; una primera corrida en float16 daba en E5 large 37 empates por redondeo, que movían su puntaje en 0,002.

**Sondas.** Se diseñaron después de ver los resultados y usan los 210 pares. Se entrenan con cinco particiones agrupadas por par, con los escaladores y la regularización ajustados solo en entrenamiento, y un control que no recibe la consulta da 0,500 exacto en los cuatro modelos.

| Exactitud | E5 small | MiniLM | BGE-M3 | E5 large |
| --- | :---: | :---: | :---: | :---: |
| Coseno | 0,538 | 0,550 | 0,610 | 0,671 |
| Coseno ponderado | 0,524 | 0,520 | 0,602 | 0,646 |
| Bilineal, sobre 32 componentes | 0,515 | 0,518 | 0,531 | 0,548 |
| Red siamesa de 128 unidades | 0,523 | 0,540 | 0,633 | 0,693 |
| La misma red, en un subtipo no visto | 0,488 | 0,440 | 0,595 | 0,669 |
| La misma red, solo en el orden | 0,471 | 0,479 | 0,525 | 0,564 |

**Lectores.** `gpt-5.4-mini` y `claude-haiku-4-5-20251001`, sin título, artista ni año. Los ocho temas y unas primeras etiquetas de arco vienen de la primera rúbrica; los seis subtemas se escribieron después de explorar el catálogo. Las permutaciones son 20.000, dentro de tercios de número de palabras. La regresión logística controla el logaritmo de las palabras y la fracción de líneas repetidas. Las q corrigen 14 pruebas.

| Letras con arco | Mini | Haiku | Los dos |
| --- | :---: | :---: | :---: |
| 1998–2002, 2005–2007, 2013–2023 | 2/34, 2/25, 12/29 | 10/34, 11/25, 18/29 | 2/34, 1/25, 11/29 |
| Barajando los tres periodos, p (q) | 0,002 (0,010) | 0,027 (0,048) | 0,003 (0,010) |
| Solo los dos extremos, p | 0,038 | 0,056 | 0,051 |
| *Odds ratio* por década, solo con el año | 3,68 | 1,79 | no se calculó |
| Controlando longitud y repetición [IC 95 %] | 2,35 [0,975, 5,663] | 1,13 [0,571, 2,240] | 2,20 [0,871, 5,541] |
| La misma, p (q) | 0,057 (0,089) | 0,725 (0,725) | 0,096 (0,122) |
| Primera rúbrica, de 1998–2002 a 2013–2023 | 22/34 a 27/29 (p = 0,013) | 9/34 a 7/29 (p = 0,629) | no se calculó |

De los 33 desacuerdos sobre qué hace la letra con un subtema, los 16 entre «se mantiene» y «se intenta» se reparten así: seis sobre retener a la otra persona, tres sobre el amparo ofrecido, dos sobre la credibilidad y la promesa, dos sobre el remedio, dos sobre los rastros y uno sobre el yo como precio. Mini dejó sin aclarar 10 de sus 153 desarrollos, y Haiku ninguno. Ninguno de los dos marcó el giro de «I Sat by the Ocean», aunque la rúbrica tenía una casilla para la imagen que vuelve con otro papel.

**Subtemas.** En promedio entre los dos lectores, los rastros de un vínculo suben del 24 % al 43 % de las letras. Dentro de la credibilidad, la duda sobre las apariencias cae a cerca de la mitad en los dos, y crecen dos categorías: las promesas o garantías y las acusaciones o la confianza retirada. En Haiku, los rastros que se borran pasan de 3 a 11 letras y los que se guardan, de 8 a 7; Mini marca pocos. Los dos lectores marcan remedios rechazados, fallidos o costosos en las dos épocas, de «You Would Know» (1998) a «Sicily» (2023), aunque el conteo depende de casos dudosos.

{{< figure class="wide" link="/img/qotsa-evolution/es/mechanism-shift.svg" src="/img/qotsa-evolution/es/mechanism-shift.svg" alt="Diagrama de mancuernas por lector que muestra cómo cambia, entre los discos tempranos y los tardíos, la proporción de mecanismos concretos dentro de credibilidad, rastros y remedio" caption="Contorno: 1998–2002. Relleno: 2013–2023." >}}

**Lectura cercana y recuperación.** Los doce tríos son frases originales en inglés. OpenAI `small` acierta 9, `large` 7 y TF–IDF 3, y los tres fallan los dos intercambios de participantes. En los dos que acierta `small` y falla `large`, `small` gana por 0,0007 y 0,0017, y ninguno es de papeles, así que esa diferencia no dice qué modelo es mejor. Los pasajes invertidos son de «Un-Reborn Again», «I Sat by the Ocean» y «Fortress»; el coseno con el original va de 0,958 a 0,966 en `small`, de 0,926 a 0,967 en `large` y de 0,996 a 0,997 en E5 large. La referencia es el coseno medio entre las estrofas distintas de cada canción, y su mediana en el catálogo es 0,504, 0,514 y 0,924. La búsqueda usó seis consultas y cuatro bloques por consulta, y mide si aparece la evidencia, no si una respuesta sería buena. Sobre el catálogo completo, los dos modelos de OpenAI completaron 0 de 6 tareas y encontraron 2 de las 18 líneas de evidencia. Dentro de las canciones correctas completaron 2 de 6, cuando el azar completaría 1,89 en promedio, y una de esas dos no podía fallar, porque solo había cuatro bloques entre los que elegir.

**Lo que el historial no puede probar.** En git, ningún diseño aparece antes que sus resultados. Las rúbricas, los tríos y las descripciones A y B entraron el 29 de diciembre de 2026, casi dos meses después de publicado el ensayo; los ejes y la prueba de frases, ese mismo día y en el mismo *commit* que sus resultados. Los tríos y las descripciones llevan fechas de octubre y un *hash*, y la rúbrica de temas dice que se fijó antes de las lecturas, pero eso solo lo dicen los propios archivos.

**Límites.** Cada fila es un motivo para no llevar estos resultados más lejos, y lo que haría falta para poder hacerlo.

| Límite | Por qué importa | Qué haría falta |
| --- | --- | --- |
| Catálogo pequeño: 8 discos, 88 letras, 513 bloques | Cada disco aporta entre 9 y 14 canciones, y cualquier tendencia entre discos tiene ocho puntos. Con el disco como unidad, la novedad se distingue del azar en 2 de 6 representaciones | Sumar otras discografías completas y dar la incertidumbre de cada disco |
| Comparaciones múltiples | Los valores p de las tablas originales no estaban corregidos entre representaciones, periodos y medidas; léelos como exploratorios. Bajo BH-FDR, la novedad resiste en 6 de 6 representaciones y la recurrencia en 5 de 6 si se corrigen sus 18 pruebas, y cada una en 4 de 6 si se corrigen las 116. No resisten los arcos cuando se controlan la longitud y la repetición, ni los ejes del catálogo en el sentido esperado | Fijar de antemano las familias de pruebas y publicar los ajustes BH-FDR o Holm junto a los p sin corregir |
| Dirección | La deriva es invariante a la inversión del orden. Probar dirección requiere una medida que cambie de signo al invertir la canción, como proyectar sobre un eje semántico fijado de antemano | Ejes con signo prerregistrados, o modelos de secuencia asimétricos |
| Dos lectores pequeños, sin validación humana | κ de 0,25 a 0,56 según el subtema, y de 0,34 en «tiene arco» con un techo de 0,44. Pesan los sesgos que comparten, la rúbrica escrita después de explorar el corpus y los 16 de 33 desacuerdos entre «se mantiene» y «se intenta» | Que varias personas lean a ciegas las 14 letras acordadas, «Fortress» y las 8 largas de 2005–2007, y digan qué hace la voz en cada estrofa |
| Periodo, longitud y repetición se mueven juntos | Controlar la longitud y la repetición se lleva casi toda la subida de arcos en Haiku (*odds ratio* por década, de 1,79 a 1,13) y deja a Mini y a la coincidencia de ambos por encima de p = 0,05 | Emparejar letras por longitud y repetición, o estudiar bandas donde la forma y la época vayan por separado |
| Bloques de seis líneas, voces mezcladas, sin audio | El corte no sigue las estrofas, y las líneas en blanco de LRCLIB tampoco son etiquetas verificadas de estrofa y estribillo. Solo 11 de las 90 pistas tienen documentada la voz principal, y la grabación lleva un movimiento armónico y dinámico que el texto no tiene | Secciones verificadas, créditos completos por pista y un análisis alineado con el audio |
| Alcance de la prueba de frases | 210 pares sintéticos en inglés, de los que un modelo auditor confirmó 70 y ninguna persona ha revisado el resto; cuatro modelos de embeddings y dos rerankers locales; sondas diseñadas después de ver los resultados, con 168 pares de entrenamiento, y ningún umbral fijado antes | Dos personas que revisen los 140 pares que el auditor no confirmó, documentos de dominio, pares en otros idiomas, incluido el español, modelos comerciales en varias dimensiones y márgenes prerregistrados |

**Versiones.** El ensayo se publicó el 3 de noviembre de 2026 como *From Loop to Arc* y pasó a llamarse *More Dimensions, Same Blind Spot* ese mismo día. A lo largo de sus versiones, el ensayo ha retirado cuatro conclusiones: que los embeddings no perciben la dirección, que el bucle le cedió el paso al arco, que las estrofas vecinas se parecen más que las lejanas y que mi oído parecía haber acertado con «Fortress». También decía que la subida de la novedad resistía la corrección en las seis representaciones, y eso vale solo entre sus 18 pruebas. El detalle está en [Métodos y correcciones](/es/research-notes/).

**Costo.** La lectura original del catálogo y los embeddings de OpenAI costaron USD 3,61 en total, bajo un tope de USD 5. Los ejes, la auditoría, la prueba de frases, las sondas, la prueba de los cortes y las comprobaciones de robustez corrieron localmente, a USD 0,00.

</details>

---
author: Carlos Daniel Jiménez
date: 2026-11-03T00:00:00-06:00
lastmod: 2026-12-29
title: "Cuando el estribillo desaparece: qué miden los embeddings en 25 años de Queens of the Stone Age"
description: "En 88 letras de Queens of the Stone Age, seis representaciones del texto registran la caída del estribillo, mientras una métrica simétrica de deriva no puede probar dirección. Una prueba de 210 ítems con roles, orden y condición invertidos separa después qué conservan cuatro bi-encoders y dos rerankers locales."
categories: ["Engineering", "Music Analysis"]
tags: ["embeddings", "RAG", "evaluation", "lyrics", "narrative", "PCA", "OpenAI", "rerankers"]
draft: false
math: true
images: ["/img/social/qotsa-loop-to-arc.png"]
socialImageAlt: "Cuando el estribillo desaparece: qué miden los embeddings en 25 años de Queens of the Stone Age."
readerGuide:
  summary: "En las seis representaciones, las letras tardías traen más material nuevo de una estrofa a otra. En cinco de las seis, también regresan menos a estrofas anteriores. Lo que eso registra es, sobre todo, que el estribillo se va, y para verlo hay que cortar las letras en trozos cortos: con bloques de ocho líneas desaparece en las cuatro representaciones en que se probó. Si después las canciones avanzan hacia algo es más difícil de saber, porque la medida que se usó para averiguarlo da el mismo número cuando se leen al revés, y dos lectores automáticos coinciden en pocos arcos antes de 2013, ocho años después de que el bucle se abre. En 210 pares de frases con las mismas palabras y la relación invertida, cuatro modelos de embeddings sacan entre 0,538 y 0,671 y en el orden rondan el azar, que es 0,500; un reranker llega a 0,826 y otro se queda en 0,556."
  scope: "Ocho discos de estudio y 88 letras, cortadas cada seis líneas en 513 bloques que aquí se llaman estrofas: la letra escrita, sin las grabaciones y todavía sin anotación humana. Lo que dice del catálogo es exploratorio, porque los periodos y varias categorías se eligieron después de ver los datos. La prueba de frases es sintética, en inglés, y corrió en cuatro modelos de embeddings y dos rerankers locales."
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
    - label: "Resultados del benchmark relacional sintético de 210 ítems (JSON)"
      url: "/research/qotsa-evolution/relational-benchmark-results.json"
    - label: "Resultados de sondas post hoc sobre embeddings congelados (JSON)"
      url: "/research/qotsa-evolution/relational-probe-results.json"
---

Escuchando a Queens of the Stone Age de corrido, tuve la impresión de que sus canciones pasan de girar a avanzar. «Feel Good Hit of the Summer» (2000) es una lista de sustancias que da vueltas como un riff, sin un antes ni un después. En «Fortress» (2017), una imagen cambia de dueño: primero la fortaleza es la defensa del otro; después la voz ofrece la suya, por si aquella cae. La canción deja de describir un estado y empieza a proponer un trato.

Quise comprobarlo en las 88 letras de sus ocho discos de estudio, de 1998 a 2023. La primera mitad de la impresión, que las canciones dejan de girar, aparece con solo contar líneas repetidas. Para la segunda, que avanzan, usé una medida que no encontró nada, y en la primera versión de este ensayo le eché la culpa a los embeddings. Me había saltado una comprobación muy simple: leer cada canción al revés, de la última estrofa a la primera. La medida da exactamente el mismo número.

Un número que contradice lo que oyes puede venir de una fórmula mal elegida, de un modelo que no entiende o de un oído que se entusiasmó. Yo culpé al modelo sin haber revisado la fórmula.

## Lo que se va es el estribillo

El estudio trabaja con la letra escrita, tal como la transcribe LRCLIB. Es texto mudo: no están las guitarras, ni el groove, ni la manera de cantar, ni quién canta, que en los primeros discos a veces es Nick Oliveri o Mark Lanegan y en los últimos es sobre todo Josh Homme. Sí queda cuántas veces se repite una línea, y para contar eso no hace falta ningún modelo.

En los tres primeros discos, más de un tercio de las líneas de una letra típica repite otra línea. Es la herencia del desert rock, donde la voz es un instrumento rítmico más y el estribillo funciona como un mantra. Desde *Lullabies to Paralyze* (2005) la repetición baja y las estrofas cargan con la exposición. *Villains* (2017), producido con Mark Ronson y construido sobre el groove, trae de regreso la repetición y a la vez tiene las letras más largas: la música recupera el bucle y las palabras siguen argumentando.

{{< figure class="wide" link="/img/qotsa-evolution/es/form-by-album.svg" src="/img/qotsa-evolution/es/form-by-album.svg" alt="Palabras por letra y fracción de líneas repetidas en cada disco; la mediana de palabras sube y la repetición baja, con un repunte en Villains" caption="Cada punto es una letra. La mediana de palabras sube de 132 en el debut a 243 en Villains; la repetición baja de 0,35 a 0,17, con un repunte en 2017." >}}

Contar líneas iguales se queda corto, porque una estrofa puede volver con otras palabras. Para eso sirven los embeddings. Un modelo convierte cada pasaje en una lista de números, un vector, y los pasajes que le resultan parecidos reciben listas parecidas, así que preguntar si una estrofa vuelve es medir la distancia entre dos puntos. Las letras pasaron por los dos modelos de OpenAI (`text-embedding-3-small` y `-large`), por tres modelos abiertos que corren localmente (E5 large, E5 small y MiniLM) y por TF–IDF, que pondera palabras y no sabe nada de significados.

Antes hubo que cortarlas, y se cortaron cada seis líneas. Salieron 513 bloques que aquí llamo estrofas por comodidad, aunque solo 22 coinciden con una estrofa de la transcripción. La **novedad** de una estrofa es su distancia a la anterior que más se le parece, en proporción a la distancia media entre las estrofas de esa canción. Cuando queda por debajo de la mitad de esa media cuenta como un regreso, y la proporción de regresos es la **recurrencia**.

En casi cualquier canción la novedad baja conforme avanza la letra, porque cada vez hay más estrofas a las que parecerse. En los discos de 1998 a 2002 baja mucho más en el último cuarto, cuando el estribillo final cierra el bucle. En los de 2013 a 2023, las últimas estrofas siguen trayendo algo nuevo.

{{< figure class="wide" link="/img/qotsa-evolution/es/novelty-profile.svg" src="/img/qotsa-evolution/es/novelty-profile.svg" alt="Seis paneles, uno por representación, muestran que la novedad de las estrofas baja a lo largo de la canción; en los discos tempranos es donde más cae en el último cuarto" caption="Novedad: distancia de cada estrofa a la anterior más parecida, dividida por la distancia media entre pares de la canción. Un valor bajo indica retorno a material ya cantado." >}}

Las seis representaciones ven subir la novedad de los discos tempranos a los tardíos, y en cinco los regresos caen más de lo que explicaría el azar (en la sexta, E5 small, también caen, pero con p = 0,094). Lo más elocuente de ese acuerdo es que TF–IDF esté en él. La novedad sigue de cerca a la simple proporción de líneas repetidas (ρ de −0,59 a −0,75), y cuando un método que solo pondera palabras coincide con cinco modelos neuronales, lo que todos ven está en la superficie.

¿Y si las letras se cortan por otro lado? En las cuatro representaciones en que se probó, el resultado se mantiene con bloques de tres y de cuatro líneas, y se debilita con las estrofas que marca la transcripción. Con cinco o siete líneas empieza a perderse, y con ocho ya no está. Es probable que en un bloque tan largo el estribillo quede mezclado con lo que lo rodea. Tampoco da lo mismo dónde empieza el corte de seis líneas: si arranca un poco más abajo, el resultado pierde fuerza, y el que publiqué es el más favorable.

El conteo de líneas repetidas no depende de nada de eso y cae igual, del 35 % al 21 % en una letra típica. Lo que los vectores registran a lo largo de 25 años es entonces **el abandono del estribillo**, y solo cuando el corte es lo bastante fino para verlo. Es el resultado más sólido del estudio, y es modesto. Elegí los periodos después de ver la serie completa, así que esta comparación, como todas las que hago entre discos, es exploratoria.

## La canción al revés da el mismo número

Si las canciones dejan de volver, ¿van hacia alguna parte? Intenté responderlo con una medida a la que llamé **deriva**. Toma todas las parejas de estrofas y mira si las que están más separadas en la letra quedan también más separadas en el espacio de los vectores, y después compara el resultado con el de las mismas estrofas barajadas. Parecía razonable: una canción que avanza debería alejarse de su comienzo más que su versión en desorden.

Para tener con qué contrastarla, dos modelos de lenguaje leyeron cada letra sin título, banda ni año y marcaron en cuáles se intenta algo, se cuenta un cambio o una imagen vuelve con otro sentido. A eso lo llamo arco.

| Medida | Qué pregunta | De 1998–2002 a 2013–2023 | Resisten la corrección |
| --- | --- | --- | --- |
| Novedad | ¿Cada estrofa trae material nuevo? | Sube en las 6 representaciones (p de < 0,001 a 0,014) | 6 de 6 |
| Recurrencia | ¿Una estrofa vuelve a otra anterior? | Baja en las 6 y se distingue del azar en 5 (E5 small: p = 0,094) | 5 de 6 |
| Deriva | ¿Las estrofas lejanas se distancian más que las vecinas? | Sin cambio detectable (p de 0,068 a 0,78) | 0 de 6 |

La última columna corrige por haber hecho 18 pruebas a la vez, porque entre tantas alguna puede salir bien por suerte. No se ve que la deriva cambie con los años, ni que sea distinta en las 14 letras en que los dos lectores ven un arco. Leí ese resultado nulo como señal de que los embeddings no perciben la dirección.

La deriva pregunta si las estrofas se alejan entre sí cuanto más separadas están en la canción. No pregunta hacia dónde va la canción: la distancia coseno y la separación entre estrofas son simétricas, así que una canción y su inversión exacta obtienen la misma deriva —y la obtendrían igual incluso con un encoder perfecto—. Un resultado nulo aquí, por tanto, no muestra que los embeddings ignoren la dirección; muestra que esta medida no puede ponerla a prueba.

Piensa en la tabla de distancias de un mapa de carreteras: dice cuántos kilómetros hay entre cada par de pueblos, y le dice lo mismo al que va que al que vuelve. En las 87 letras con al menos tres estrofas, darle la vuelta a la canción cambia la deriva en 0,000 con los cuatro modelos locales en que se comprobó (los tres de antes y BGE-M3). En una canción sintética, hecha de seis vectores que pasan poco a poco de un polo a otro, vale 0,973 en los dos sentidos.

Tampoco basta con mirar qué tan lejos acaba una canción. «Feel Good Hit of the Summer» termina casi donde empezó, como uno esperaría, pero «Regular John», la que abre el primer disco, termina más lejos de su comienzo que «Fortress». El plano de abajo hace creer lo contrario porque aplasta más de mil dimensiones en dos y retiene solo el 8 % de la variación.

{{< figure class="wide" link="/img/qotsa-evolution/es/trajectory-pca.svg" src="/img/qotsa-evolution/es/trajectory-pca.svg" alt="Recorridos de estrofas en un plano PCA para tres periodos, todos desde el origen, con seis canciones destacadas" caption="E5 large. Todas las trayectorias parten del origen (punto vacío) y terminan en el punto lleno. El plano retiene solo el 8 % de la variación: es una vista, no la medida." >}}

De la deriva había sacado también una afirmación más pequeña: que en todas las épocas las estrofas vecinas se parecen más que las lejanas. Con los bloques de seis líneas es así. En las cuatro representaciones que se volvieron a probar, una letra típica queda entre el percentil 69 y el 81 de sus propias versiones barajadas, y el azar la dejaría en el 50. Pero con las estrofas de la transcripción baja a entre el 35 y el 52. Lo más probable es que el parecido lo pusiera el corte, que parte una estrofa en dos y deja las mitades en bloques vecinos. Retiro esa afirmación.

## Con una medida que cambia de signo queda una sola canción

Para hablar de dirección hace falta una medida que distinga la ida de la vuelta. Una manera es fijar de antemano dos polos, descritos con frases propias y sin citar las letras, y mirar si las estrofas caminan de uno al otro. En la canción sintética, esa proyección da +1,000 al derecho y −1,000 al revés.

{{< figure class="wide" link="/img/qotsa-evolution/es/directional-axis-check.svg" src="/img/qotsa-evolution/es/directional-axis-check.svg" alt="El panel izquierdo muestra deriva idéntica hacia adelante y hacia atrás en canciones sintéticas mientras la proyección sobre un eje fijo invierte el signo; el panel derecho muestra seis canciones de QOTSA proyectadas sobre ejes fijados de antemano en cuatro encoders locales" caption="Izquierda: trayectorias sintéticas de polo a polo al derecho y al revés. Derecha: ρ de Spearman del orden de estrofas sobre el eje de cada canción, fijado de antemano, en cuatro encoders locales. Puntos rellenos: permutación unilateral p < 0,05." >}}

La primera prueba fue con seis canciones leídas de cerca, cada una con su propio eje. En tres se esperaba un giro, y las otras tres eran controles. «Fortress» avanza hacia el refugio ofrecido en los cuatro modelos, y lo sigue haciendo con los otros once cortes que se le pudieron probar. En uno de los modelos, BGE-M3, el resultado resiste además la corrección (ρ = 0,83; q = 0,042, donde q es la p ya corregida), aunque solo con el corte publicado y con el de tres líneas. «Un-Reborn Again» también se inclina hacia su giro en los cuatro, y en ninguno la resiste. En «I Sat by the Ocean» no aparece un rumbo, porque su choque cabe en una sola línea rodeada de estrofas que vuelven. Los controles no dieron falsas alarmas, aunque uno, con solo cuatro estrofas, tampoco podía darlas.

En el catálogo completo no aparece nada así. Ahí se probaron tres ejes más amplios, también fijados de antemano: de quedarse quieto a ofrecer un trato con condiciones, de dudar de las apariencias a poner a prueba la confianza y de guardar un rastro a soltarlo. Ninguno separa los discos tempranos de los tardíos ni distingue, en el sentido esperado, las catorce letras en que los dos lectores ven un arco. En MiniLM esas catorce se mueven más bien hacia guardar, al contrario de lo previsto, y esa diferencia sí resiste la corrección. El estudio no dice por qué.

## El vector nota que algo cambió

¿Y si al vector le faltaba espacio? En los modelos de OpenAI cada estrofa tenía que caber en 1.024 números, y quizá no alcanzan para guardar la relación entre dos pasajes. Los mismos bloques se pidieron entonces en la dimensión completa, 1.536 y 3.072, y se recortaron después hasta 256, algo que esos vectores admiten porque los primeros números de la lista cargan con lo principal.

{{< figure class="wide" link="/img/qotsa-evolution/es/openai-dimensions.svg" src="/img/qotsa-evolution/es/openai-dimensions.svg" alt="Diagrama de puntos con las diferencias de novedad, recurrencia y deriva para text-embedding-3-small y -large a 256, 512, 1024 y la dimensión nativa" caption="Cada fila es un modelo de OpenAI en una dimensión. Punto lleno: p < 0,05 (las 16 diferencias de novedad y recurrencia por época también sobreviven a BH-FDR). Punto vacío: sin diferencia detectable." >}}

Para estas medidas, **256 dimensiones se comportan igual que 3.072**. Pero ninguna pregunta quién le hace qué a quién. Lo más parecido eran doce tríos de frases (una de partida, otra que dice lo mismo y otra que dice algo distinto), que solo se corrieron a 1.024 dimensiones. El modelo pequeño acertó nueve y el grande siete, y los dos fallaron los dos tríos en que los participantes intercambian papeles. Falta saber si ahí ayudaría un vector más largo, o si el problema viene del entrenamiento, que suele acercar los textos que tratan de lo mismo aunque la relación entre sus actores se invierta.

Otra pista vino de las seis canciones leídas de cerca. En cada una se comparó un pasaje temprano y otro tardío con dos descripciones escritas antes de correr los modelos: A, la posición inicial, y B, el giro.

{{< figure class="wide" link="/img/qotsa-evolution/es/arc-endpoints.svg" src="/img/qotsa-evolution/es/arc-endpoints.svg" alt="Seis paneles muestran los márgenes temprano y tardío entre dos descripciones de cada canción con ventanas de una, tres y seis líneas" caption="OpenAI large. Círculo vacío: pasaje temprano. Punto lleno: pasaje tardío. A la derecha del cero: más cerca de la descripción B." >}}

En «Fortress» los dos pasajes caen a lados opuestos con los tres modelos neuronales que se probaron, midan una, tres o seis líneas, y con TF–IDF cuando miden tres o seis. La letra cambia de vocabulario al pasar de levantar muros a ofrecer amparo, y a TF–IDF le basta con eso. El vector nota que el pasaje tardío es distinto; nada indica que note quién protege a quién.

En «I Sat by the Ocean» dos barcos se cruzan en silencio. La línea vuelve dos veces cerca del final, y enseguida llega el choque. Si el pasaje es de una sola línea, los tres modelos separan la distancia del choque. Si es de seis no los separa ninguno, porque el choque queda mezclado con los regresos que lo rodean. En un buscador los pasajes repetidos pueden estorbar, porque le quitan el lugar a otros. Aquí la repetición es parte del sentido: el choque pesa porque sigue a la distancia, y un sistema que quitara los pasajes repetidos antes de indexar podría guardar el golpe sin lo que lo prepara.

La última pista salió de poner en orden inverso las líneas de tres pasajes de seis. Sus vectores apenas se movieron: el coseno con el original, que vale 1 cuando los dos vectores coinciden, quedó entre 0,926 y 0,967 en los modelos de OpenAI y entre 0,996 y 0,997 en E5 large.

Estos resultados sugieren que los embeddings pueden perder las relaciones entre pasajes: quién actúa sobre quién, en qué orden y bajo qué condición. Es poco para probarlo: dos tríos de frases, tres pasajes al revés y una letra que se diluye en un bloque ancho. Además, en una canción cambian a la vez las palabras, el tamaño del pasaje y la etiqueta que le puso un lector. Hacía falta un texto en el que lo único distinto fuera la relación.

## Con las mismas palabras, el vector casi no distingue qué pasó primero

*Nadia handed the backup key to Omar. Omar handed the backup key to Nadia.* Las dos frases tienen exactamente las mismas palabras, y al final la llave está en manos distintas.

La prueba son 210 pares como ese, en inglés y sin una sola línea de canciones. En 70 se invierten los papeles, en 70 el orden (qué pasó antes, qué causó qué) y en 70 la condición (*if*, *only if*). Uno de ellos es «Fortress» en miniatura: Tessa le ofrece refugio a Devon, o Devon se lo ofrece a Tessa. Cada frase se busca con dos consultas. Si la llave pasó de Nadia a Omar, una sigue el orden de la frase correcta, *Nadia gave Omar the spare key* (congruente), y la otra dice lo mismo en el orden de la falsa, *Omar received the spare key from Nadia* (incongruente). Son cuatro comparaciones por par, 840 en total, y los atajos no sirven: si se cuentan palabras las dos frases empatan siempre, y si se mira a quién o qué se nombra primero se acierta la mitad.

{{< figure class="wide" link="/img/qotsa-evolution/es/relational-benchmark.svg" src="/img/qotsa-evolution/es/relational-benchmark.svg" alt="Los paneles izquierdos muestran la exactitud total y por roles, orden y condición para referencias, cuatro bi-encoders locales y dos rerankers cross-encoder locales; el panel derecho muestra la brecha entre marcos congruentes e incongruentes" caption="210 ítems sintéticos en inglés (840 comparaciones). Izquierda: exactitud con IC del 95 % bootstrap agrupado por ítem en el total. Derecha: punto lleno = marco congruente; punto vacío = marco incongruente." >}}

| Modelo (todos locales) | Tipo | Total [IC 95 %] | Roles | Orden | Condición | Congruente / incongruente (brecha) | Las 4 de un par |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Coincidencia de palabras | Referencia | 0,500 [0,500, 0,500] | 0,500 | 0,500 | 0,500 | 0,500 / 0,500 (0,000) | 0,0 % |
| Posición en la frase | Referencia | 0,500 [0,500, 0,500] | 0,500 | 0,500 | 0,500 | 1,000 / 0,000 (+1,000) | 0,0 % |
| TF–IDF (1–2 gramas) | Referencia | 0,506 [0,496, 0,515] | 0,518 | 0,500 | 0,500 | 0,533 / 0,479 (+0,055) | 0,0 % |
| `multilingual-e5-small` | Bi-encoder | 0,538 [0,519, 0,558] | 0,582 | 0,482 | 0,550 | 0,543 / 0,533 (+0,010) | 5,7 % |
| `paraphrase-multilingual-MiniLM-L12-v2` | Bi-encoder | 0,550 [0,520, 0,580] | 0,604 | 0,450 | 0,596 | 0,631 / 0,469 (+0,162) | 10,5 % |
| `BAAI/bge-m3` | Bi-encoder | 0,610 [0,582, 0,639] | 0,618 | 0,514 | 0,696 | 0,752 / 0,467 (+0,286) | 15,7 % |
| `multilingual-e5-large-instruct` | Bi-encoder | 0,671 [0,642, 0,701] | 0,768 | 0,525 | 0,721 | 0,755 / 0,588 (+0,167) | 22,9 % |
| `cross-encoder/ms-marco-MiniLM-L-6-v2` | Reranker | 0,556 [0,527, 0,586] | 0,618 | 0,468 | 0,582 | 0,769 / 0,343 (+0,426) | 8,1 % |
| `BAAI/bge-reranker-v2-m3` | Reranker | **0,826** [0,799, 0,852] | 0,907 | 0,761 | 0,811 | 0,900 / 0,752 (+0,148) | 50,0 % |

Los cuatro modelos de embeddings (*bi-encoders*, porque codifican cada texto por su lado) sacan entre 0,538 y 0,671, donde 0,500 es el azar. Los dos grandes conservan algo de la relación, y los dos pequeños apenas se separan del azar. En los pares de orden, como *The crew sealed the hatch before the pressure dropped* y su inverso, los cuatro se quedan casi en la moneda al aire, de 0,450 a 0,525. Y cuando la consulta cuenta las cosas en el orden de la frase falsa, tres de los cuatro pierden entre 16 y 29 puntos. El cuarto, E5 small, pierde uno, pero ya estaba cerca del azar.

Con la condición parece importar la forma de decirla. Si la frase dice *if the server overheats* y la consulta *whenever the server gets too hot*, la marca va en las dos justo antes de la condición, y BGE-M3 llega a 0,900. Con *only if*, que la consulta tiene que decir de otra manera, baja a 0,493.

Cabía una objeción seria: quizá la relación está en el vector y el coseno no sabe leerla. Ya vistos esos resultados, se entrenaron tres clasificadores pequeños sobre los mismos vectores para ver si alguno la encontraba. El mejor sumó 0,024, y el orden no pasó de 0,564. Con 168 pares para entrenar no se puede descartar que otro, con muchos más datos, la encuentre.

Lo que sí movió el resultado fue dejar que el modelo leyera juntas la consulta y la frase, que es lo que hace un *reranker*. El de BGE, construido sobre la misma base que BGE-M3, lleva el total de 0,610 a 0,826 y el orden de 0,514 a 0,761. Aun así, acierta las cuatro comparaciones de un mismo par solo la mitad de las veces. Y no cualquiera sirve. MS MARCO MiniLM, ligero y muy usado en producción, se queda en 0,556: cuando el orden de las palabras le ayuda saca 0,769, y cuando le estorba, 0,343, bastante menos que una moneda.

La tabla muestra los 210 pares, aunque el conjunto principal del protocolo eran 70: aquellos en que un modelo de otra familia, antes de puntuar nada, confirmó las cuatro relaciones. Ese auditor también se equivoca, y da por equivalentes muchas condicionales invertidas. En sus 70 pares la distancia en el orden es mayor (los cuatro modelos de embeddings sacan entre 0,411 y 0,482, y el reranker de BGE, 0,929), pero solo 14 de ellos son de orden.

Son frases sintéticas, limpias y en inglés, modelos que corren localmente y una prueba sin un puntaje de aprobado fijado de antemano. Con esos límites, la sospecha sobre los vectores tiene por fin una prueba que las canciones no podían darle.

## Dejar el estribillo no bastó

Queda la impresión del principio. Todavía no la ha revisado ninguna persona, solo los dos modelos que marcaron los arcos, GPT-5.4 mini y Claude Haiku 4.5 (Mini y Haiku). Buscaron ocho temas con una rúbrica fijada antes de empezar y después seis subtemas, escritos tras explorar el corpus. Los arcos salen de lo que la letra hace con esos subtemas.

Coinciden poco: sobre si una canción tiene arco, su κ es de 0,34, donde 0 es lo que daría el azar y 1 el acuerdo perfecto. Y aunque coincidieran más, son dos modelos entrenados con textos parecidos, y su acuerdo no reemplaza el juicio de una persona. Por separado también se equivocan. En otra prueba, Mini recibió las líneas exactas de «Feel Good Hit of the Summer» y dio por respaldada una descripción en la que alguien cambia de conducta paso a paso. Las líneas que citó existen, y son una lista.

Con esa reserva, los dos coinciden en un arco en 2 de las 34 letras de 1998–2002 y en 11 de las 29 de 2013–2023. Dan ganas de unir las dos mitades y decir que el bucle le cedió el paso al arco, y así se tituló la primera versión de este ensayo, *From Loop to Arc*. Los discos de en medio no lo permiten. En *Lullabies to Paralyze* y *Era Vulgaris* las últimas estrofas ya vuelven mucho menos sobre lo cantado, y en sus 25 letras los lectores coinciden en un solo arco. En las ocho que están entre las más largas del catálogo no coinciden en ninguno. Haiku, por su cuenta, ve once en esas 25 y cuatro en esas ocho, así que una versión más gradual sigue en pie. *Villains*, en cambio, es el disco con más arcos acordados (5 en 9 letras) y también el que más se repite desde 2005: el 29 % de las líneas en una letra típica, no tan lejos del 35 % del debut.

{{< figure class="wide" link="/img/qotsa-evolution/es/arcs-by-album.svg" src="/img/qotsa-evolution/es/arcs-by-album.svg" alt="Porcentaje de letras con arco por disco y lector, en aumento en los discos tardíos, con una comparación por tercios de longitud de la letra" caption="Un arco es un subtema definido a posteriori que se marca como intentado, cambiado o revalorado en lugar de mantenerse." >}}

Sea lo que sea lo que cambió hacia 2013, dejar el estribillo no bastó para traerlo. Hay una explicación que la forma no ve: *...Like Clockwork* llegó después de una operación con complicaciones y de una depresión de Homme, las dos bien documentadas. Y hay una más aburrida, que las letras tardías son más largas. Al controlar a la vez la longitud y la repetición, el aumento deja de distinguirse del azar en los dos lectores (p = 0,057 en Mini y 0,725 en Haiku). Con la única rúbrica fijada antes de leer el catálogo, Mini ve subir los arcos, de 22 de 34 letras a 27 de 29. Haiku no: pasa de 9 de 34 a 7 de 29.

## A una promesa no le falta nada

Los temas de las canciones casi no cambian. En promedio entre los dos lectores, el deseo y el apego aparecen en alrededor del 60 % de las letras en los dos extremos de los 25 años, y el poder y el control pasan de la mitad casi siempre. Lo que crece está en los subtemas, escritos después de leer y por eso exploratorios: el amparo ofrecido sube del 4 % al 29 % de las letras, y la credibilidad y la promesa, del 50 % al 79 %. En «Fortress» están los dos.

{{< figure class="wide" link="/img/qotsa-evolution/es/topics-timeline.svg" src="/img/qotsa-evolution/es/topics-timeline.svg" alt="Ocho temas y seis subtemas, disco por disco, sobre un eje de años reales; las filas de los temas son casi planas mientras suben el amparo ofrecido, la credibilidad y los rastros" caption="Verde: temas de la rúbrica fijada antes de leer. Óxido: subtemas post hoc, agrupados bajo el tema con el que más coinciden. Franja sombreada: desacuerdo entre lectores." >}}

El desacuerdo entre los lectores tiene una forma. Mini ve arco en 16 canciones y Haiku en 39, y 14 de las de Mini están entre las de Haiku. Con totales tan distintos, κ no podía pasar de 0,44: aunque las 16 de Mini estuvieran todas en la lista de Haiku, a esta le sobrarían 23. Y de las 33 veces en que los dos ven el mismo subtema y discrepan sobre qué hace la letra con él, 16 son la misma discusión: para uno se mantiene y para el otro se intenta.

En «Fortress» lo que está en disputa es una oferta. Haiku ve en ella tres intentos (el amparo, la promesa y el esfuerzo por retener a la otra persona). Mini ve las mismas posiciones, quietas, y por eso la canción no entra en la matriz de abajo. La canción cuyo cambio de dueño me parece más claro es justo la que divide a los lectores.

{{< figure class="wide" link="/img/qotsa-evolution/es/arc-swimlane.svg" src="/img/qotsa-evolution/es/arc-swimlane.svg" alt="Matriz de subtemas por disco con las catorce letras en que ambos lectores ven un arco; señala arcos abiertos, cambios afirmados y desacuerdos sobre el tipo" caption="Círculo vacío: arco abierto (una oferta o un intento). Lleno: cambio tratado como ocurrido. Medio círculo: los lectores coinciden en el subtema, pero discrepan en el tipo de desarrollo." >}}

En doce de las catorce letras de la matriz los lectores coinciden también en el subtema. Cuatro cuentan un cambio o le dan otro sentido a una imagen, y lo hacen a medias: en «Emotion Sickness» la fiebre cede, pero nada dice qué la hizo ceder. En otras dos, uno lee un intento donde el otro lee un hecho. Las seis que quedan son intentos sin desenlace: tres prueban un remedio y tres ofrecen amparo, como «Villains of Circumstance», que promete volver y nunca vuelve. Yo las había llamado arcos abiertos, como si les faltara un final. A las que ofrecen algo ya no creo que les falte. Una promesa queda hecha en cuanto se dice, y cumplirla ocurre fuera de la canción. El trato de «Fortress» está entero en la letra, aunque la letra no diga qué contestó la otra persona.

## Qué todavía necesita ojos humanos

Quedan cuatro pasos pendientes, y el primero necesita personas.

1. Dos o tres personas que no sepan el disco, el año ni lo que dijeron los modelos leen las 14 letras de la matriz, «Fortress» y las 8 letras largas de 2005–2007. Antes de preguntarles por un arco, se les pregunta qué hace la voz en cada estrofa: si cuenta, pide, ofrece o promete.
2. El acuerdo se mide con la κ de Cohen o la α de Krippendorff, con intervalos bootstrap, y el de las personas entre sí se publica al lado del de las personas con los modelos.
3. El estudio se repite, prerregistrado, con modelos más grandes como lectores, en este catálogo y en otras bandas donde la longitud y la época varíen por separado. Las rúbricas y los márgenes quedan sellados con un *hash* antes de correr nada, para que se note si alguien los cambia.
4. El diseño de los 210 pares se lleva a la prosa de un sistema real de búsqueda y generación (RAG). Ahí también se puede ver si pasar de 256 a 3.072 dimensiones cambia algo en los pares, que es lo que la prueba de dimensiones nunca midió.

## Antes de creerle a un número, dale la vuelta al texto

Lee «Fortress» de la última estrofa a la primera. La voz empieza ofreciendo su fortaleza y termina contando que la otra persona se encierra en la suya. La canción empieza por proponer un trato y acaba describiendo un estado. Es otra canción, y la deriva no se entera. Da el mismo número en los dos sentidos, y lo daría con 256 dimensiones, con 3.072 o con un modelo perfecto, porque una distancia es la misma desde cualquiera de sus dos extremos. Un trato no. Hay quien ofrece y quien recibe, y hay un antes.

Esa ceguera era de la medida, y yo se la cargué a los vectores. De ellos sé bastante menos: con frases de laboratorio, cuatro modelos locales casi no distinguen qué pasó primero.

Mi oído parece haber acertado con «Fortress», la única canción cuyo avance resiste, en un modelo de cuatro, una medida que podía haber dicho lo contrario. Con la banda se apuró. Oí un solo cambio donde parece haber dos, separados por ocho años: desde 2005 las últimas estrofas vuelven mucho menos sobre lo cantado, y los arcos en que coinciden los dos lectores no abundan hasta 2013. Todavía no sé qué trajo el segundo.

La próxima vez que una métrica te dé un resultado, pregúntate qué tendría que pasar para que diera otro. Dale el mismo texto con los pasajes en orden inverso. Si por construcción el número no puede moverse, esa medida no distingue la ida de la vuelta, y alargar el vector no lo arregla. Corta después el texto en fragmentos de otro tamaño y mira si el hallazgo sigue ahí. A los modelos, tanto al que hace los vectores como al reranker, dales pares como el de la llave: las mismas palabras, la relación invertida, y todo escrito con la prosa de tu propio sistema. El [código de la prueba](https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/tree/master/research/qotsa-evolution/synthetic-relational-benchmark) está listo para recibirlos, y conviene correrla, porque estas tasas no se trasladan solas a manuales técnicos, normativas internas o notas clínicas. Y antes de fiarte de tu propia lectura, pide la de alguien que no sepa qué esperabas encontrar.

Darle la vuelta a un texto es una línea de código. Escribir los pares lleva bastante más, y al final puede tocarte retirar algo que ya habías publicado. Este ensayo ha retirado tres conclusiones, y la dirección de esta página todavía lleva una de ellas: *from loop to arc*.

<details>
<summary><strong>Registro del experimento y límites prácticos</strong></summary>

**Corpus.** Ocho discos de estudio, de *Queens of the Stone Age* (1998) a *In Times New Roman...* (2023): 90 pistas, 88 con letra (transcripciones de LRCLIB; las alternativas de Genius se guardaron para comprobar la sensibilidad). Cortadas cada seis líneas dan 513 bloques, de 2 a 12 por canción, y 87 canciones tienen al menos tres. Las letras, los vectores y las respuestas de los proveedores quedan en una caché privada; los JSON públicos guardan solo identificadores, métricas derivadas, etiquetas y coordenadas de baja dimensión.

**El corte.** Hasta esta versión, el ensayo decía que las letras se habían partido en sus líneas en blanco. No fue así: el código corta cada seis líneas y se salta las que están vacías. Solo 22 de los 513 bloques coinciden con una estrofa de la transcripción, y de los 341 cortes que se pueden comprobar, 251 caen dentro de una. Hay 15 letras (4 tempranas y 11 tardías) sin ninguna línea en blanco, y en el corte por estrofas cada una cuenta como un solo bloque y queda fuera de la comparación. La comparación entre discos tempranos y tardíos se repitió con otros trece cortes en E5 large, E5 small, MiniLM y TF–IDF, pero no en los modelos de OpenAI. La tabla da la p unilateral más baja y la más alta de esas cuatro representaciones, cuántas de las ocho pruebas de novedad y recurrencia resisten la corrección (que en cada corte incluye también las cuatro de deriva) y, para todo el catálogo, la mediana de deriva de cada representación. Las permutaciones se sortearon de nuevo, y por eso la fila publicada puede variar en la tercera cifra decimal. Los resultados completos están en [este JSON](/research/qotsa-evolution/cut-sensitivity.json).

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

Las líneas repetidas no dependen del corte: su mediana baja del 35 % al 24 % en 2005–2007 y al 21 % en los últimos discos (p = 0,0002). La letra de «Fortress» no tiene líneas en blanco, y otros once cortes la cambian. Con todos mantiene el signo en los cuatro modelos, aunque en E5 small la ρ llega a bajar a 0,07. En BGE-M3 la p no pasa de 0,035, pero, aparte del corte publicado, solo resiste la corrección con el de tres líneas (q = 0,024).

**Representaciones.** OpenAI `text-embedding-3-small` y `-large` a 1.024 dimensiones (octubre de 2026) y en su dimensión nativa (3 de noviembre de 2026; 21.822 tokens por modelo, USD 0,0033 en total), con prefijos Matryoshka de 512 y 256. En la misma máquina, `multilingual-e5-large-instruct`, `multilingual-e5-small` y `paraphrase-multilingual-MiniLM-L12-v2` (ventana de 256 tokens), más `BAAI/bge-m3`, que se añadió para los ejes y la prueba de frases. TF–IDF usa unigramas y bigramas. Las seis representaciones principales ordenan las canciones casi igual por novedad (ρ de 0,77 a 0,97).

**Trayectorias.** La deriva es la correlación de Spearman entre \(|i - j|\) y \(1 - \cos(v_i, v_j)\), convertida en percentil frente a las reordenaciones de las mismas estrofas (todas, hasta seis estrofas; 2.000 al azar por encima): entre el 74 % y el 82 % de las letras supera el 0,50, entre el 8 % y el 20 % llega a 0,95, y las medianas por periodo van de 0,67 a 0,84. Los periodos se comparan con 20.000 permutaciones dentro de tercios de número de estrofas, y las 18 pruebas principales se corrigen juntas (BH-FDR). La novedad sube en las seis representaciones (p unilateral de < 0,001 a 0,014, q ≤ 0,025; con solo los dos extremos, p de 0,0002 a 0,020). La caída de la recurrencia es significativa en cinco (q ≤ 0,025) y, con solo los dos extremos, en cuatro (E5 large queda en p = 0,051 y E5 small en 0,070). En E5 small su mediana cae a 0 en el periodo medio y luego vuelve a subir. Las 14 letras con arco se comparan con las otras 73 con una prueba bilateral de Mann–Whitney. La novedad del final menos la del comienzo sí sube de los discos tempranos a los tardíos en cinco de seis representaciones tras la corrección (en E5 small, q = 0,051), porque los estribillos finales de los primeros hunden la novedad de cierre. Pero en un recorrido limpio de polo a polo vale 0,000 en los dos sentidos, y no distingue las letras con arco (p de 0,57 a 0,98).

**Dimensiones y discos.** En las ocho variantes de OpenAI, las 16 diferencias entre épocas en novedad y recurrencia resisten la corrección (24 pruebas), y la deriva no cambia (p de 0,24 a 0,73). Ninguna de otras 24 pruebas distingue las letras con arco (p de 0,38 a 1,00). Canción por canción, la novedad a 256 dimensiones y en la dimensión nativa correlaciona 0,95 en `large` y 0,97 en `small`. En los modelos neuronales, el centro de un disco queda algo más lejos del de otro cuantos más años los separan (ρ de 0,26 a 0,34; en TF–IDF, −0,02), pero con ocho discos ninguna de esas correlaciones se distingue del azar (permutación exhaustiva, p de 0,07 a 0,12 en los neuronales).

{{< figure class="wide" link="/img/qotsa-evolution/es/catalogue-pca-centroids.svg" src="/img/qotsa-evolution/es/catalogue-pca-centroids.svg" alt="Seis paneles sitúan el centro de las estrofas de cada disco en las dos primeras componentes principales del catálogo, unidos en orden de publicación" caption="Cada punto es el centro de las estrofas de un disco. Óxido, violeta y verde: periodos temprano, medio y tardío." >}}

**Inversión y ejes.** Invertir las 87 letras con al menos tres estrofas cambia en 0,000 la deriva y la distancia relativa entre la primera y la última estrofa, en los cuatro modelos locales. En el recorrido sintético limpio, con seis estrofas entre dos polos a 60°, la deriva es 0,973 en los dos sentidos y la ρ sobre el eje, +1,000 y −1,000 (percentiles 0,999 y 0,001). En 100 recorridos con ruido, de ocho estrofas en 384 dimensiones (σ = 0,04), la deriva media es 0,8985 en los dos sentidos y la ρ media, +0,9998 y −0,9998. Cada polo se define con cuatro frases ancla en inglés, fijadas antes de mirar las proyecciones. La tabla da ρ y, entre paréntesis, p: unilateral en los tres giros esperados y bilateral en los controles.

| Canción | E5 large | E5 small | MiniLM | BGE-M3 |
| --- | :---: | :---: | :---: | :---: |
| «Fortress» (giro) | 0,617 (0,055) | 0,667 (0,032) | 0,467 (0,098) | 0,833 (0,0035) |
| «Un-Reborn Again» (giro) | 0,315 (0,148) | 0,545 (0,035) | 0,559 (0,032) | 0,280 (0,178) |
| «I Sat by the Ocean» (giro) | 0,300 (0,342) | −0,400 (0,775) | −0,100 (0,608) | 0,100 (0,475) |
| «Feel Good Hit of the Summer» (control) | 0,400 (0,750) | −0,400 (0,750) | 0,400 (0,750) | −0,400 (0,750) |
| «Sick, Sick, Sick» (control) | −0,600 (0,091) | −0,250 (0,523) | −0,100 (0,815) | −0,017 (0,980) |
| «Villains of Circumstance» (control) | 0,257 (0,658) | 0,314 (0,564) | −0,029 (1,000) | 0,371 (0,497) |

De las doce pruebas de giro, solo «Fortress» con BGE-M3 resiste la corrección (q = 0,042). De las doce de control, cuatro no podían fallar: con las cuatro estrofas de «Feel Good Hit of the Summer», la p bilateral más baja posible es 0,083. Los tres ejes del catálogo no separan épocas con ningún modelo (p bilateral de 0,12 a 0,90) ni, en el sentido esperado, las 14 letras con arco de las otras 73. En el de guardar a soltar, las letras con arco quedan más cerca de guardar en los cuatro modelos, y en MiniLM esa diferencia resiste la corrección (p = 0,0015, q = 0,036).

**Prueba de 210 pares.** Los papeles incluyen agente y paciente, transferencias y verbos sociales asimétricos; el orden, `before`/`after` y cadenas causales; la condición, `if`/`then` y `only if` (*The vault opens only if two officers enter their keys* y su recíproca). Las dos frases de cada par tienen las mismas palabras, comprobado por código, y la mitad de las 840 comparaciones son congruentes. Los cuatro modelos de embeddings quedan por debajo de 0,48 en `before`/`after`. En `if`/`then`, E5 large llega a 0,864; en `only if`, MiniLM baja a 0,393. E5 large acierta las cuatro comparaciones en 48 de los 210 pares. El reranker de BGE le saca 0,217 a BGE-M3 (IC 95 % por par, con 10.000 remuestreos, [0,183, 0,250]; p = 0,0001, q = 0,00016), y si se promedian los dos órdenes de entrada llega a 0,850, con el 55,7 % de los pares completos. MS MARCO MiniLM queda a 0,006 de MiniLM ([−0,026, 0,037], p = 0,77).

El conjunto principal del protocolo eran los pares validados. Antes de puntuar, un modelo de inferencia de otra familia, `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`, auditó los pares y confirmó las cuatro implicaciones en 70. El auditor también falla: da por equivalentes muchas condicionales invertidas. En esos 70 pares (280 comparaciones), el reranker de BGE llega a 0,932, E5 large a 0,732, BGE-M3 a 0,611 y MS MARCO MiniLM a 0,561. Todo corrió localmente, sin llamadas pagadas y con productos punto de 64 bits; una primera corrida en float16 daba en E5 large 37 empates por redondeo, que movían su puntaje en 0,002.

**Sondas.** Se diseñaron después de ver la tabla principal. Usan cinco particiones agrupadas por par, con los escaladores y la regularización ajustados solo en entrenamiento, y un control que no recibe la consulta da 0,500 exacto en los cuatro modelos.

| Exactitud | E5 small | MiniLM | BGE-M3 | E5 large |
| --- | :---: | :---: | :---: | :---: |
| Coseno | 0,538 | 0,550 | 0,610 | 0,671 |
| Coseno ponderado | 0,524 | 0,520 | 0,602 | 0,646 |
| Bilineal, sobre 32 componentes | 0,515 | 0,518 | 0,531 | 0,548 |
| Red siamesa de 128 unidades | 0,523 | 0,540 | 0,633 | 0,693 |
| La misma red, en un subtipo no visto | 0,488 | 0,440 | 0,595 | 0,669 |
| La misma red, solo en el orden | 0,471 | 0,479 | 0,525 | 0,564 |

**Lectores.** `gpt-5.4-mini` y `claude-haiku-4-5-20251001`, sin título, artista ni año. Los ocho temas y unas primeras etiquetas de arco se fijaron antes de leer el catálogo; los seis subtemas, después de explorarlo. Las permutaciones son 20.000, dentro de tercios de número de palabras. La regresión logística controla el logaritmo de las palabras y la fracción de líneas repetidas. Las q corrigen 14 pruebas.

| Letras con arco | Mini | Haiku | Los dos |
| --- | :---: | :---: | :---: |
| 1998–2002, 2005–2007, 2013–2023 | 2/34, 2/25, 12/29 | 10/34, 11/25, 18/29 | 2/34, 1/25, 11/29 |
| Barajando los tres periodos, p (q) | 0,002 (0,010) | 0,027 (0,048) | 0,003 (0,010) |
| Solo los dos extremos, p | 0,038 | 0,056 | 0,051 |
| *Odds ratio* por década, solo con el año | 3,68 | 1,79 | no se calculó |
| Controlando longitud y repetición [IC 95 %] | 2,35 [0,975, 5,663] | 1,13 [0,571, 2,240] | 2,20 [0,871, 5,541] |
| La misma, p (q) | 0,057 (0,089) | 0,725 (0,725) | 0,096 (0,122) |
| Rúbrica fijada antes, de 1998–2002 a 2013–2023 | 22/34 a 27/29 (p = 0,013) | 9/34 a 7/29 (p = 0,629) | no se calculó |

De los 33 desacuerdos sobre qué hace la letra con un subtema, los 16 entre «se mantiene» y «se intenta» se reparten así: seis sobre retener a la otra persona, tres sobre el amparo ofrecido, dos sobre la credibilidad y la promesa, dos sobre el remedio, dos sobre los rastros y uno sobre el yo como precio. Mini dejó sin aclarar 10 de sus 153 desarrollos, y Haiku ninguno. Ninguno de los dos marcó el giro de «I Sat by the Ocean», aunque la rúbrica tenía una casilla para la imagen que vuelve con otro papel.

**Subtemas.** En promedio entre los dos lectores, los rastros de un vínculo suben del 24 % al 43 % de las letras. Dentro de la credibilidad, la duda sobre las apariencias cae a cerca de la mitad en los dos, y crecen dos categorías: las promesas o garantías y las acusaciones o la confianza retirada. En Haiku, los rastros que se borran pasan de 3 a 11 letras y los que se guardan, de 8 a 7; Mini marca pocos. El remedio que falla vuelve en las dos épocas, de «Better Living Through Chemistry» a «Straight Jacket Fitting», aunque su conteo depende de casos dudosos.

{{< figure class="wide" link="/img/qotsa-evolution/es/mechanism-shift.svg" src="/img/qotsa-evolution/es/mechanism-shift.svg" alt="Diagrama de mancuernas por lector que muestra cómo cambia, entre los discos tempranos y los tardíos, la proporción de mecanismos concretos dentro de credibilidad, rastros y remedio" caption="Contorno: 1998–2002. Relleno: 2013–2023." >}}

**Lectura cercana y recuperación.** Los doce tríos son frases originales en inglés, fijadas antes de correr los modelos. OpenAI `small` acierta 9, `large` 7 y TF–IDF 3, y los tres fallan los dos intercambios de participantes. Los pasajes invertidos son de «Un-Reborn Again», «I Sat by the Ocean» y «Fortress»; el coseno con el original va de 0,958 a 0,966 en `small`, de 0,926 a 0,967 en `large` y de 0,996 a 0,997 en E5 large. La búsqueda usó seis consultas y cuatro bloques por consulta, y mide si aparece la evidencia, no si una respuesta sería buena. Sobre el catálogo completo, los dos modelos de OpenAI completaron 0 de 6 tareas y encontraron 2 de las 18 líneas de evidencia. Dentro de las canciones correctas completaron 2 de 6, cuando el azar completaría 1,89 en promedio, y una de esas dos no podía fallar, porque solo había cuatro bloques entre los que elegir.

**Límites.** Cada fila es un motivo para no llevar estos resultados más lejos, y lo que haría falta para poder hacerlo.

| Límite | Por qué importa | Qué haría falta |
| --- | --- | --- |
| Catálogo pequeño: 8 discos, 88 letras, 513 bloques | Cada disco aporta entre 9 y 14 canciones, y cualquier tendencia entre discos tiene ocho puntos | Sumar otras discografías completas y dar la incertidumbre de cada disco |
| Comparaciones múltiples | Los valores p de las tablas originales no estaban corregidos entre representaciones, periodos y medidas; léelos como exploratorios. Bajo BH-FDR resisten la novedad (6 de 6) y la recurrencia (5 de 6). No resisten los arcos cuando se controlan la longitud y la repetición, ni los ejes del catálogo en el sentido esperado | Fijar de antemano las familias de pruebas y publicar los ajustes BH-FDR o Holm junto a los p sin corregir |
| Dirección | La deriva es invariante a la inversión del orden. Probar dirección requiere una medida que cambie de signo al invertir la canción, como proyectar sobre un eje semántico fijado de antemano | Ejes con signo prerregistrados, o modelos de secuencia asimétricos |
| Dos lectores pequeños, sin validación humana | κ de 0,25 a 0,56 según el subtema, y de 0,34 en «tiene arco» con un techo de 0,44. Pesan los sesgos que comparten, la rúbrica escrita después de explorar el corpus y los 16 de 33 desacuerdos entre «se mantiene» y «se intenta» | Que varias personas lean a ciegas las 14 letras acordadas, «Fortress» y las 8 largas de 2005–2007, y digan qué hace la voz en cada estrofa |
| Periodo, longitud y repetición se mueven juntos | Controlar la longitud y la repetición se lleva casi toda la subida de arcos en Haiku (*odds ratio* por década, de 1,79 a 1,13) y deja a Mini y a la coincidencia de ambos por encima de p = 0,05 | Emparejar letras por longitud y repetición, o estudiar bandas donde la forma y la época vayan por separado |
| Bloques de seis líneas, voces mezcladas, sin audio | El corte no sigue las estrofas, y las líneas en blanco de LRCLIB tampoco son etiquetas verificadas de estrofa y estribillo. Solo 11 de las 90 pistas tienen documentada la voz principal, y la grabación lleva un movimiento armónico y dinámico que el texto no tiene | Secciones verificadas, créditos completos por pista y un análisis alineado con el audio |
| Alcance de la prueba de frases | 210 pares sintéticos en inglés, cuatro modelos de embeddings y dos rerankers locales, sondas diseñadas después de ver los resultados, con 168 pares de entrenamiento y ningún umbral fijado antes | Documentos de dominio, pares en otros idiomas, incluido el español, modelos comerciales en varias dimensiones y márgenes prerregistrados |

**Versiones.** El ensayo se publicó el 3 de noviembre de 2026 como *From Loop to Arc* y pasó a llamarse *More Dimensions, Same Blind Spot* ese mismo día. A lo largo de sus versiones, el ensayo ha retirado tres conclusiones: que los embeddings no perciben la dirección, que el bucle le cedió el paso al arco y que las estrofas vecinas se parecen más que las lejanas.

**Costo.** La lectura original del catálogo y los embeddings de OpenAI costaron USD 3,61 en total, bajo un tope de USD 5. Los ejes, la auditoría, la prueba de frases y las sondas y la prueba de los cortes corrieron localmente, a USD 0,00.

</details>

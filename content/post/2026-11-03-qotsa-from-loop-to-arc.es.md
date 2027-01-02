---
author: Carlos Daniel Jiménez
date: 2026-11-03T00:00:00-06:00
lastmod: 2027-01-01
title: "El estribillo pierde terreno: 25 años de letras de Queens of the Stone Age"
description: "En 88 letras de Queens of the Stone Age, las líneas repetidas bajan del 35 % en los tres primeros discos al 21 % en los tres últimos. La medida que usé para saber si las canciones avanzan, en cambio, da el mismo número cuando se leen al revés."
categories: ["Music Analysis", "Engineering"]
tags: ["Queens of the Stone Age", "lyrics", "narrative", "embeddings", "evaluation"]
draft: false
images: ["/img/social/qotsa-loop-to-arc.png"]
socialImageAlt: "El estribillo pierde terreno: 25 años de letras de Queens of the Stone Age."
gist:
  holds: "Las letras repiten menos líneas: del 35 % en los tres primeros discos al 21 % en los tres últimos. Se ve contando, sin IA."
  fails: "Que las canciones avancen hacia algo. La medida que usé da el mismo número con la letra al revés, y solo una canción pasa otra prueba, por muy poco."
  who: "La impresión de partida es mía. Los arcos los marcaron dos modelos de lenguaje, y su acuerdo es débil. Ninguna persona los ha revisado."
  listen:
    - { label: "Feel Good Hit of the Summer", url: "https://music.apple.com/us/album/feel-good-hit-of-the-summer/1440751505?i=1440751510" }
    - { label: "Fortress", url: "https://music.apple.com/us/album/fortress/1586488985?i=1586489514" }
    - { label: "Villains of Circumstance", url: "https://music.apple.com/us/album/villains-of-circumstance/1586488985?i=1586489524" }
readerGuide:
  summary: "En el primer disco, el 35 % de las líneas de una letra típica repite otra; en el último, el 17 %. Es el resultado más firme del estudio, y para verlo basta con contar: los embeddings registran lo mismo y añaden poco. Que además las canciones avancen hacia algo es una lectura, y todavía no está probada. La medida que se usó para averiguarlo da el mismo número cuando se leen al revés. Con otra que sí distingue los dos sentidos solo «Fortress» pasa la corrección, por muy poco, en un modelo de cuatro y sobre un eje escrito después de leerla. Dos lectores automáticos coinciden en pocos arcos antes de 2013."
  scope: "Ocho discos de estudio y 88 letras, cortadas cada seis líneas en 513 bloques que aquí se llaman estrofas: la letra escrita, sin las grabaciones y todavía sin anotación humana. Lo que dice del catálogo es exploratorio, porque los períodos y varias categorías se eligieron después de ver los datos, y cuando se comparan discos y no canciones lo que mejor se sostiene es el conteo de líneas repetidas. La prueba con pares de frases que salió de este estudio tiene su propio ensayo."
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
---

Escuchando a Queens of the Stone Age de corrido, tuve la impresión de que sus canciones pasan de girar a avanzar. «Feel Good Hit of the Summer» (2000) es una lista de sustancias que da vueltas como un riff, sin un antes ni un después. En «Fortress» (2017), una imagen cambia de dueño: primero la fortaleza es la defensa del otro; después la voz ofrece la suya, por si aquella cae. La canción deja de describir un estado y empieza a proponer un trato.

Quise comprobarlo en las 88 letras de sus ocho discos de estudio, de 1998 a 2023. La primera mitad de la impresión, que las canciones dejan de girar, aparece con solo contar líneas repetidas. Para la segunda, que avanzan, usé una medida que no encontró nada, y en la primera versión de este ensayo le eché la culpa a los embeddings. Me había saltado una comprobación muy simple: leer cada canción al revés, de la última estrofa a la primera. La medida da exactamente el mismo número.

Un número que contradice lo que oyes puede venir de una fórmula mal elegida, de un modelo que no entiende o de un oído que se entusiasmó. Yo culpé al modelo sin haber revisado la fórmula.

<span id="lo-que-se-va-es-el-estribillo"></span>

## El estribillo ocupa menos sitio

El estudio trabaja con la letra escrita, tal como la transcribe LRCLIB, una base abierta de letras. Es texto mudo: no están las guitarras, ni el groove, ni la manera de cantar, ni quién canta, que en los primeros discos a veces es Nick Oliveri o Mark Lanegan y en los últimos es sobre todo Josh Homme. Sí queda cuántas veces se repite una línea, y para contar eso no hace falta ningún modelo.

En los tres primeros discos, más de un tercio de las líneas de una letra típica repite otra línea (la típica es aquí la mediana: la mitad repite más y la mitad, menos). Yo lo oigo como herencia del desert rock, con la voz como un instrumento rítmico más y el estribillo como un mantra. Es mi oído, no algo que la letra pueda probar. Desde *Lullabies to Paralyze* (2005) la repetición baja y las estrofas cargan con la exposición. Ningún disco posterior repite tanto como aquellos tres, y en el último, *In Times New Roman...* (2023), se repite el 17 % de las líneas, la mitad que en el debut. *Villains* (2017), producido con Mark Ronson y construido sobre el groove, trae de regreso parte de la repetición y a la vez tiene las letras más largas: la música recupera el bucle y las palabras siguen argumentando.

{{< figure class="wide" link="/img/qotsa-evolution/es/form-by-album.svg" src="/img/qotsa-evolution/es/form-by-album.svg" alt="Palabras por letra y fracción de líneas repetidas en cada disco; la mediana de palabras sube y la repetición baja, con un repunte en Villains" caption="Cada punto es una letra. La mediana de palabras sube de 132 en el debut a 243 en Villains; la repetición baja de 0,35 a 0,17, con un repunte en 2017." >}}

El resultado más firme del estudio es entonces que **las letras repiten menos líneas**: del 35 % en los tres primeros discos al 21 % en los tres últimos. También es lo que mejor aguanta cuando se comparan discos y no canciones, una prueba más difícil de pasar, porque discos hay solo ocho. Llamar estribillo a esas líneas es una interpretación, ya que la transcripción no lo marca. Elegí los períodos después de ver la serie completa, así que esta comparación, como todas las que hago entre discos, es exploratoria.

## Los embeddings ven lo mismo y añaden poco

Contar líneas iguales se queda corto, porque una estrofa puede volver con otras palabras. Para eso sirven los embeddings: un modelo convierte cada pasaje en una lista de números, un vector, y los pasajes que le resultan parecidos reciben listas parecidas. Las letras se cortaron cada seis líneas, en 513 bloques que aquí llamo estrofas por comodidad, aunque solo 22 coinciden con una de la transcripción. Pasaron por cinco modelos neuronales, dos de OpenAI y tres abiertos, y por TF–IDF, que pondera palabras y no sabe nada de significados.

La **novedad** de una estrofa es su distancia a la anterior que más se le parece. En casi cualquier canción baja conforme avanza la letra, porque cada vez hay más estrofas a las que parecerse. En los discos de 1998 a 2002 baja mucho más en el último cuarto, cuando el estribillo final cierra el bucle. En los de 2013 a 2023 también baja, pero las últimas estrofas conservan más de nuevo.

{{< figure class="wide" link="/img/qotsa-evolution/es/novelty-profile.svg" src="/img/qotsa-evolution/es/novelty-profile.svg" alt="Seis paneles, uno por representación, muestran que la novedad de las estrofas baja a lo largo de la canción; en los discos tempranos es donde más cae en el último cuarto" caption="Novedad: distancia de cada estrofa a la anterior más parecida, dividida por la distancia media entre pares de la canción. Un valor bajo indica retorno a material ya cantado." >}}

Las seis representaciones ven subir la novedad de los discos tempranos a los tardíos, y en cinco las estrofas que regresan caen más de lo que explicaría el azar. Lo más elocuente de ese acuerdo es que TF–IDF esté en él. Cuando un método que solo pondera palabras coincide con cinco modelos neuronales, lo que todos ven está en la superficie. Si se descuentan las líneas repetidas queda alrededor de la mitad de la subida, o menos.

Y depende de por dónde se corte la letra, algo que al conteo le da igual. En las cuatro representaciones en que se probó, la subida se mantiene con bloques de tres y de cuatro líneas, se debilita con las estrofas de la transcripción, empieza a perderse con cinco o siete líneas, y con ocho ya no está. Si el corte de seis arranca un poco más abajo pierde fuerza, y el que publiqué es el más favorable. El estudio tiene 116 pruebas principales, y entre tantas algunas salen bien por azar. Al corregir por eso, la novedad resiste en cuatro de las seis representaciones; al comparar discos y no canciones, aun sin corregir, se distingue del azar en dos. Los vectores registran lo mismo que el conteo cuando el corte es lo bastante fino, y añaden poco.

## La canción al revés da el mismo número

Si las canciones dejan de volver, ¿van hacia alguna parte? Intenté responderlo con una medida a la que llamé **deriva**. Toma todas las parejas de estrofas y mira si las que están más separadas en la letra quedan también más separadas en el espacio de los vectores. Parecía razonable: una canción que avanza debería alejarse de su comienzo más que su versión en desorden. No se ve que la deriva cambie con los años, y leí ese resultado nulo como señal de que los embeddings no perciben la dirección.

Me equivoqué. La deriva usa dos distancias, una entre vectores y otra entre lugares de la letra, y las dos son iguales de A a B que de B a A. Por eso una canción y su inversión exacta sacan la misma deriva, y la sacarían hasta con un modelo perfecto. No encontrar nada con esta medida no dice si los embeddings notan la dirección.

Piensa en la tabla de distancias de un mapa de carreteras: dice cuántos kilómetros hay entre cada par de pueblos, y le dice lo mismo al que va que al que vuelve. En las 87 letras con al menos tres estrofas, darle la vuelta a la canción cambia la deriva en 0,000 con los cuatro modelos en que se comprobó.

De la deriva había sacado también una afirmación más pequeña: que en todas las épocas las estrofas vecinas se parecen más que las lejanas. Con los bloques de seis líneas es así, y con las estrofas de la transcripción deja de verse. Lo más probable es que el parecido lo pusiera el corte, que parte una estrofa en dos y deja las mitades en bloques vecinos. Retiro esa afirmación.

<span id="con-las-mismas-palabras-el-vector-casi-no-distingue-qué-pasó-primero"></span><span id="el-vector-nota-que-algo-cambió"></span>Qué registra un vector cuando cambia el orden es otra pregunta, y una canción no puede contestarla, porque de una estrofa a otra cambia todo a la vez. La prueba que la hace, con pares de frases que tienen las mismas palabras, tiene ahora su propio ensayo: [Dos consultas opuestas, la misma respuesta](/es/post/2026-12-29-two-opposite-queries-one-answer/). Lo que se probó con vectores más largos está en [los métodos del estudio](https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/blob/master/research/qotsa-evolution/metodos.es.md#dimensiones-y-discos).

## La única canción que pasa la prueba lo hace sobre un eje escrito después de leerla

Para hablar de dirección hace falta una medida que distinga la ida de la vuelta. Una manera es fijar dos polos, descritos con frases propias y sin citar las letras, y mirar si las estrofas caminan de uno al otro. En una canción sintética, hecha de seis vectores que pasan poco a poco de un polo a otro, esa proyección da +1,000 al derecho y −1,000 al revés. La deriva da 0,973 en los dos sentidos.

{{< figure class="wide" link="/img/qotsa-evolution/es/directional-axis-check.svg" src="/img/qotsa-evolution/es/directional-axis-check.svg" alt="El panel izquierdo muestra deriva idéntica hacia adelante y hacia atrás en canciones sintéticas mientras la proyección sobre un eje invierte el signo; el panel derecho muestra seis canciones de QOTSA, cada una sobre un eje escrito después de leerla, en cuatro encoders locales" caption="Con canciones sintéticas, la deriva da 0,973 al derecho y al revés, y el eje cambia de +1,00 a −1,00. Con las seis canciones de la banda: ρ de Spearman, de −1 a 1, del orden de estrofas sobre el eje de cada canción, escrito después de leerla, en cuatro encoders locales. Puntos rellenos: p < 0,05, unilateral para los giros esperados y bilateral para los controles." >}}

Se probó con seis canciones leídas de cerca, tres en las que se esperaba un giro y tres de control. Ninguna de las doce pruebas de control dio una falsa alarma, aunque cuatro no podían darla: son las de «Feel Good Hit of the Summer», que tiene solo cuatro estrofas. «Un-Reborn Again» se inclina hacia su giro y no resiste la corrección en ningún modelo. En «I Sat by the Ocean» no aparece un rumbo. Dos barcos se cruzan en silencio, la línea vuelve dos veces y enseguida llega el choque, que cabe en una sola línea y se diluye entre los regresos. La repetición que confunde a la medida es parte del sentido, porque el choque pesa por la distancia que lo precede.

«Fortress» es la única que resiste. Avanza hacia el refugio ofrecido en los cuatro modelos, y lo sigue haciendo con los otros once cortes que se le pudieron probar. Pero al corregir por las doce pruebas de giro, tres canciones en cuatro modelos, solo pasa en uno, BGE-M3, y por muy poco: su valor corregido, q, es de 0,0496, y el límite es 0,05. De los doce cortes lo consigue con tres, y si a la canción se le quita una estrofa, en ocho de los nueve casos deja de conseguirlo.

Ese avance tampoco confirma mi lectura por su cuenta. La lectura que abre este ensayo ya estaba publicada cuando el eje entró al repositorio, y los dos polos la repiten con otras palabras: uno describe a quien se encierra detrás de un muro, y el otro, a quien ofrece refugio por si ese muro cae. La prueba muestra que la letra pasa de un vocabulario al otro en el orden en que yo la había leído, y para notar ese cambio de palabras basta TF–IDF. Nada indica que el vector note quién protege a quién. Para que la prueba dijera algo más haría falta un eje escrito por alguien que no conociera la canción.

En el catálogo completo no aparece nada así: se probaron tres ejes más amplios, y ninguno separa los discos tempranos de los tardíos.

## Dejar el estribillo no bastó

Queda la impresión del principio. Todavía no la ha revisado ninguna persona, solo dos modelos de lenguaje, GPT-5.4 mini y Claude Haiku 4.5 (Mini y Haiku), que leyeron cada letra sin título, banda ni año. Marcaron en cuáles se intenta algo, se cuenta un cambio o una imagen vuelve con otro sentido, y a eso lo llamo arco. Dan la misma respuesta en 61 de las 88 letras, aunque el azar solo daría unas 47. Su κ, que mide eso, es de 0,34, donde 0 es lo que daría el azar y 1 el acuerdo perfecto. Y aunque coincidieran más, son dos modelos de lenguaje que pueden compartir sesgos, y su acuerdo no reemplaza el juicio de una persona.

Con esa reserva, los dos ven un arco en catorce letras: 2 de las 34 de 1998–2002, 11 de las 29 de 2013–2023 y una sola en medio. Dan ganas de unir las dos mitades y decir que el bucle le cedió el paso al arco, y así se tituló la primera versión de este ensayo, *From Loop to Arc*. Los discos de en medio no lo permiten. En *Lullabies to Paralyze* y *Era Vulgaris* la repetición ya había bajado, y ese único arco es todo lo que los lectores ven a la vez en sus 25 letras. Haiku, por su cuenta, ve once, así que una versión más gradual sigue en pie. *Villains*, en cambio, es el disco con más arcos acordados (5 en 9 letras) y también el que más se repite desde 2005: el 29 % de las líneas en una letra típica, no tan lejos del 35 % del debut.

{{< figure class="wide" link="/img/qotsa-evolution/es/arcs-by-album.svg" src="/img/qotsa-evolution/es/arcs-by-album.svg" alt="Porcentaje de letras con arco por disco y lector, en aumento en los discos tardíos, con una comparación por tercios de longitud de la letra" caption="Un arco es un subtema definido a posteriori que se marca como intentado, cambiado o revalorado en lugar de mantenerse." >}}

Sea lo que sea lo que cambió hacia 2013, dejar el estribillo no bastó para traerlo. Hay una explicación que la forma no ve: *...Like Clockwork* llegó después de que Homme pasara por una operación de rodilla con complicaciones y por una depresión, [como él mismo contó entonces](https://www.rte.ie/entertainment/2013/0601/454022-qotsa-frontman-talks-depression-and-firing/). Y hay una más aburrida, que las letras tardías son más largas. Entre letras de longitud parecida el aumento sigue ahí, pero viene sobre todo de las largas, y de las 34 tempranas solo cuatro lo son. Al descontar a la vez la longitud y la repetición, deja de distinguirse del azar en los dos lectores. Con otra rúbrica, escrita antes, Mini ve subir los arcos y Haiku no. Los ejes del catálogo tampoco lo respaldan: en dos de los tres, las catorce letras avanzan menos que las demás, al revés de lo previsto, aunque casi todas esas diferencias pueden ser azar.

## A una promesa no le falta nada

Los temas generales de las canciones cambian poco. En promedio entre los dos lectores, el deseo y el apego aparecen en alrededor del 60 % de las letras, lo mismo en los tres primeros discos que en los tres últimos, y el poder y el control van del 59 % al 69 %. Lo que crece está en los subtemas, escritos después de leer y por eso exploratorios: el amparo ofrecido sube del 4 % al 29 % de las letras, y la credibilidad y la promesa, del 50 % al 79 %. En «Fortress» están los dos.

Ahí lo que está en disputa es una oferta. Haiku ve en «Fortress» tres intentos (el amparo, la promesa y el esfuerzo por retener a la otra persona). Mini ve las mismas posiciones, quietas, y por eso la canción no está entre las catorce en que los dos coinciden. La canción cuyo cambio de dueño me parece más claro es justo la que divide a los lectores.

{{< figure class="wide" link="/img/qotsa-evolution/es/arc-swimlane.svg" src="/img/qotsa-evolution/es/arc-swimlane.svg" alt="Matriz de subtemas por disco con las catorce letras en que ambos lectores ven un arco; señala arcos abiertos, cambios afirmados y desacuerdos sobre el tipo" caption="Las catorce letras. Círculo vacío: arco abierto (una oferta o un intento). Lleno: cambio tratado como ocurrido. Medio círculo: los lectores discrepan en el tipo de desarrollo o, en «Go With the Flow» y «I Appear Missing», en el subtema." >}}

Seis de esas catorce son intentos sin desenlace: tres prueban un remedio y tres ofrecen amparo, como «Villains of Circumstance», que promete volver y nunca vuelve. Yo las había llamado arcos abiertos, como si les faltara un final. A las que ofrecen algo ya no creo que les falte. Una promesa queda hecha en cuanto se dice, y cumplirla ocurre fuera de la canción. El trato de «Fortress» está entero en la letra, aunque la letra no diga qué contestó la otra persona.

## Al revés, «Fortress» es otra canción

Lee «Fortress» de la última estrofa a la primera. La voz empieza ofreciendo su fortaleza y termina contando que la otra persona se encierra en la suya. La canción empieza por proponer un trato y acaba describiendo un estado. Es otra canción, y la deriva no se entera. Da el mismo número en los dos sentidos, y lo daría con 256 dimensiones, con 3.072 o con un modelo perfecto, porque una distancia es la misma desde cualquiera de sus dos extremos. Un trato no. Hay quien ofrece y quien recibe, y hay un antes.

Esa ceguera era de la medida, y yo se la cargué a los vectores. Con la banda, mi oído se apuró. Oí un solo cambio donde parece haber dos, separados por ocho años: desde 2005 las letras repiten menos, y los arcos en que coinciden los dos lectores no abundan hasta 2013. Todavía no sé qué trajo el segundo. Y las pruebas no confirman lo que oí en «Fortress». La deriva no podía contradecirme, y el eje que la ve avanzar se escribió después de leerla.

La próxima vez que una medida te diga algo sobre un texto, pregúntate qué tendría que pasar para que dijera otra cosa. Dale el mismo texto con los pasajes en orden inverso. Si el número no se mueve, averigua si con algún texto podría moverse; con la deriva, con ninguno. Corta después el texto en fragmentos de otro tamaño y mira si el hallazgo sigue ahí. Y antes de fiarte de tu propia lectura, pide la de alguien que no sepa qué esperabas encontrar. Si vas a medir con un eje, que los polos los escriba alguien que no haya leído el texto.

<span id="qué-todavía-necesita-ojos-humanos"></span>A este estudio le falta justo eso: dos o tres personas que no sepan el disco, el año ni lo que dijeron los modelos. Leerían las catorce letras, «Fortress» y las ocho más largas de 2005–2007, y antes de preguntarles por un arco habría que preguntarles qué hace la voz en cada estrofa, si cuenta, pide, ofrece o promete.

Darle la vuelta a un texto es una línea de código. Encontrar a esas personas lleva bastante más, y al final puede tocarte retirar algo que ya habías publicado. Este ensayo ha retirado cuatro conclusiones, y la dirección de esta página todavía lleva una de ellas: *from loop to arc*.

*El registro completo (los cortes, los ejes, los lectores, los intervalos, los límites, las versiones y el costo) está en [los métodos del estudio](https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/blob/master/research/qotsa-evolution/metodos.es.md#registro-del-estudio), y los cambios, en [Métodos y correcciones](/es/research-notes/).*

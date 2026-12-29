---
author: Carlos Daniel Jiménez
date: 2026-12-29T00:00:00-06:00
title: "Primero cuentan, después piden: el arco de 94 canciones de Maná"
description: "En las letras de Maná el pasado abre la canción y las órdenes, los ruegos y el futuro la cierran. Una red de palabras y la distancia entre embeddings no podían verlo, y de ahí sale una propuesta: probar cada medida con una copia, con el texto al revés y con un vecino que debería decir que no."
categories: ["Music Analysis", "Engineering"]
tags: ["Maná", "lyrics", "narrative", "embeddings", "widyr", "tidygraph", "evaluation", "MIR"]
draft: false
primary_line: narrative-arcs
bridge_line: ai-engineering
images: ["/img/social/mana-tell-ask.png"]
socialImageAlt: "Primero cuentan, después piden: el arco de 94 canciones de Maná."
readerGuide:
  summary: "Las letras de Maná tienden a empezar contando lo que pasó y a terminar pidiendo, ordenando o anunciando. El patrón apareció en 35 canciones y se mantuvo en otras 59. Una biografía de Wikipedia también deja el pasado, pero lo cambia por el presente; en las canciones, el lugar que deja lo ocupa la petición. Una red de palabras y la distancia entre embeddings no lo veían, por razones que se pueden comprobar en cualquier texto."
  scope: "Letras de ocho discos de estudio (1990–2015), comparadas con pop, rock, fábulas, cartas, discursos y biografías en español. La petición se concentra en los últimos versos: sin ellos queda una cuarta parte de la subida. Los verbos los anotó un programa y los temas, dos modelos de lenguaje; ninguna persona los ha revisado. El sonido cubre cinco canciones del disco de 1995."
  resources:
    - label: "Medidas por canción: verbos, giro, temas y «nosotros» (CSV)"
      url: "/research/mana-tell-ask/songs.csv"
    - label: "Principio y final de cada clase de texto (JSON)"
      url: "/research/mana-tell-ask/profiles.json"
    - label: "Las dos redes, sin letras (JSON)"
      url: "/research/mana-tell-ask/networks.json"
---

«Te lloré todo un río», canta Maná, y en el verso siguiente: «Ahora llórame un mar». El verbo es el mismo, pero cambió de trabajo. *Lloré* cuenta una pena que ya pasó; *llórame* se la cobra a quien la causó. En la coda, mientras la voz repite que un río le lloró, lo único nuevo que dice son dos órdenes: «Piérdete en tu mar» y «Llórame, llórame, llórame».

La canción es *Te lloré un río*, de 1992, y lo que hace en dos versos lo hacen, tomadas en conjunto y de principio a fin, las letras de la banda. En las 94 canciones de sus ocho discos de estudio entre 1990 y 2015, el 27 % de los verbos del primer quinto está en pasado; en el último quinto queda el 9 %. Las órdenes, los ruegos y los futuros van al revés, del 13 % al 28 %. Primero cuentan y después piden.

Yo buscaba otra cosa. Al escuchar *Cuando los ángeles lloran*, el disco de 1995, mi impresión era que la naturaleza herida y el amor perdido hablaban el mismo idioma, el de la lluvia y el llanto. Quise medirlo con una red de palabras, con embeddings y con el audio tratado como serie de tiempo. La red y el audio encontraban, sobre todo, el estribillo, y a la distancia entre embeddings le da igual qué va primero. Algo de ese idioma común sí existe, pero está en los verbos.

## El pasado abre la letra y la petición la cierra

La cuenta es sencilla. Cada verso entra una sola vez, donde aparece por primera vez, para que el estribillo no vote cada vez que vuelve. Un programa anota el tiempo y el modo de cada verbo, y la letra se parte en cinco. El patrón apareció en los tres primeros discos, los de 1990, 1992 y 1995. Antes de contar un solo verbo de los cinco siguientes quedó escrito qué tenía que pasar en ellos: el pasado debía bajar y las peticiones, subir. Pasó, con menos fuerza.

{{< figure class="wide" link="/img/mana-tell-ask/es/tell-ask-profile.svg" src="/img/mana-tell-ask/es/tell-ask-profile.svg" alt="Dos gráficos de líneas. En las 35 canciones de 1990 a 1995 los verbos en pasado bajan del 31 al 7 por ciento y las órdenes, ruegos y futuros suben del 10 al 28. En las 59 de 1997 a 2015, el pasado baja del 24 al 11 y las peticiones suben del 14 al 27" caption="En las 59 canciones de prueba, el pasado baja y las peticiones suben más de lo que saldría al barajar los bloques de versos de cada letra (p = 0,004 y p = 0,026, corregidos)." >}}

El caso más literal es también uno de los más conocidos. *¿Dónde jugarán los niños?* (1992) abre con lo que «cuenta el abuelo», que de niño jugaba entre árboles, y llega a un estribillo que pregunta por el futuro.

«Pedir» es aquí una palabra ancha. Junta las órdenes y los ruegos, que pasan del 8 % al 16 % de los verbos, con los futuros, que van del 5 % al 12 % y pueden ser una promesa o una amenaza. Y casi toda la subida está en el cierre. Si a cada letra se le quitan los cuatro últimos versos, las peticiones ganan 4 puntos en lugar de 15, y en las 59 canciones nuevas lo que queda no se distingue del azar (p = 0,23). El pasado se va retirando a lo largo de la letra; la petición espera, sobre todo, al final.

Tampoco lo hacen todas. En 90 letras se puede medir ese giro, de contar a pedir: 63 lo dan, 25 van en la dirección contraria y dos se quedan en medio. *En el muelle de San Blás* (1997) cuenta desde «Ella despidió a su amor» hasta «Sola, sola se quedó», y en ningún momento le pide nada a nadie. *No te rindas* (2011) abre anunciando «Va a amanecer» y no tiene un solo verbo en pasado.

## Una enciclopedia también deja el pasado, pero no pide nada

El arco no es propiedad de Maná. Aparece también, más tenue, en 128 canciones de pop y balada y en 128 de rock en español. Ni siquiera hace falta que haya música. Hacia 1135, [un manual anónimo de Bolonia](https://medieval.ucdavis.edu/20B/Ars.Dictandi.html) enseñaba a escribir cartas en cinco partes; la tercera era la *narratio*, donde se cuentan los hechos, y la cuarta la *petitio*, donde se pide lo que uno venía a pedir. La [oración colecta](http://www.liturgiaetsacramenta.info/texts/tl%20misa.pdf) de la misa suele hacer lo mismo en una frase: recuerda algo que Dios hizo y enseguida dice «concédenos».

Faltaba saber si la cuenta distingue al que pide del que solo deja de contar. Para eso hacía falta un texto que cuente mucho y no le pida nada a nadie, y las biografías de Wikipedia son justo eso. Con la regla escrita antes de medir, la prueba puso al lado de las canciones 297 biografías en español, 109 cartas y 19 discursos.

El primer resultado fue incómodo. El puntaje del giro mira con qué regularidad baja lo que se cuenta y sube lo que se pide, y con él una biografía gira tanto como una canción. Cuando el artículo llega a las obras y al legado, los verbos pasan al presente, y el pasado pierde 13 puntos, no muy lejos de los 16 que pierde en Maná.

La diferencia aparece al preguntar qué ocupa el lugar que el pasado deja. En la enciclopedia lo ocupa el presente; las órdenes y los futuros rondan el 1 % de los verbos al empezar y también al terminar. En Maná lo ocupa casi entero la petición. En las cartas, en los discursos y en las fábulas de Samaniego la petición también crece, acompañada por el subjuntivo, que en español sirve igualmente para pedir, o por el presente de la moraleja.

{{< figure class="wide" link="/img/mana-tell-ask/es/what-replaces-the-past.svg" src="/img/mana-tell-ask/es/what-replaces-the-past.svg" alt="Barras de lo que pierden y ganan los verbos entre el principio y el final de siete clases de texto. En Maná el pasado pierde 16 puntos y las órdenes, ruegos y futuros ganan 15; en las biografías de Wikipedia el pasado pierde 13 y el presente gana 11, sin cambio en las peticiones" caption="Solo entran los textos con verbos en el primer quinto y en el último. Entre Maná y las biografías hay 15 puntos de diferencia en lo que gana la petición (p < 0,001). Esta cuenta se hizo después de ver que el puntaje del giro no las separaba, así que es exploratoria." >}}

Jonathan Culler [describió en 1977](https://doi.org/10.2307/464857) dos fuerzas en la poesía: la que narra y la que invoca, la que le habla a alguien que quizá no puede contestar. Una pérdida contada es irreversible; al invocarla, la voz la saca de esa línea de tiempo y la trae a su presente. En *El reloj cucú*, del disco de 1995, alguien recuerda que su papá le besó la frente y le apagó la luz. Papá se fue, y la voz le ruega al reloj, «Prende la luz, que tengo miedo», y le pregunta al cielo, que «no contesta nada». Las letras de Maná suelen poner las dos fuerzas así, una detrás de la otra.

Dan ganas de concluir que cuentan *para* pedir. Eso no salió. Si el relato preparara la petición, las canciones que más cuentan al principio pedirían más al final. En Maná no hay rastro de esa relación, en el pop queda en duda y en el rock va al revés. El orden está ahí, y todavía no sé por qué.

## La red de palabras encuentra la canción y pierde el verbo

Empecé por lo más simple que conozco que funciona. [widyr](https://github.com/juliasilge/widyr), un paquete de R, mide cuánto coinciden dos palabras en las mismas estrofas, y una prueba exacta decide qué uniones pasan del azar. En el disco de 1995 quedan 28, y dibujadas parecen temas: la selva negra, la lluvia en el corazón, los ángeles que caen.

{{< figure class="wide" link="/img/mana-tell-ask/es/word-network-1995.svg" src="/img/mana-tell-ask/es/word-network-1995.svg" alt="Diez grupos de palabras separados, cada uno con el título de su canción. Solo dos, en rojo, cruzan canciones: pasar, qué y decir, y vivir y casa" caption="66 palabras de 116 estrofas distintas, con corrección por las 2.145 parejas posibles. Al juntar las estrofas casi iguales, que son variantes del estribillo, de las 28 uniones quedan seis." >}}

Son canciones. Veinticinco de las 28 uniones viven dentro de una sola letra, y en los dos discos anteriores ocurre algo parecido. La prueba trata las estrofas como si fueran intercambiables, pero las de una misma canción comparten el estribillo y sus variaciones. Uno le pregunta si dos palabras se asocian, y ella contesta si son de la misma canción.

Una de las tres que cruzan se parece a lo que yo había oído. *Pasar* y *qué* se juntan en «¿qué pasó?», que está en *Selva negra*, ante el bosque atacado, y en *No ha parado de llover*, ante una ruptura. Como prueba no alcanza: si se respeta de qué canción viene cada estrofa y se cuentan todas las parejas que se miraron, deja de ser significativa (q = 0,25). Vuelvo a ella más abajo.

Con [tidygraph](https://tidygraph.data-imaginist.com/) la red se puede armar al revés: los nodos son las 94 canciones, y cada una va unida a las tres que más vocabulario comparten con ella. Salen ocho grupos, y dan ganas de ponerles nombre. No se lo puse, porque se deshacen. Si se sortean de nuevo las palabras y se rehace la red, de cada cien parejas que compartían grupo siguen juntas 23, y por puro azar seguirían 13.

{{< figure class="wide" link="/img/mana-tell-ask/es/song-network-resampled.svg" src="/img/mana-tell-ask/es/song-network-resampled.svg" alt="Una red de 94 canciones con ocho grupos de color y, al lado, los grupos de dos sorteos de palabras, cuyas filas mezclan los colores originales" caption="Vocabulario compartido (TF-IDF) y comunidades de Louvain. Son grupos de canciones que usan palabras parecidas en esta red concreta, y no temas del repertorio." >}}

A las dos redes les falta además lo único que aquí importaba, y les falta desde antes de empezar. Para contar *lloré* y *llórame* como la misma palabra, cada una se reduce a su lema, *llorar*. Es un paso de rutina. Con él, los dos versos del comienzo pasan a decir casi lo mismo: se conserva de qué habla la letra y se borra quién habla, a quién y cuándo.

## La distancia no tiene antes ni después

Un embedding recibe la estrofa entera, con sus tiempos verbales, y la convierte en un punto. Para buscar un arco con esos puntos se suele medir si las estrofas se alejan unas de otras conforme avanza el texto. En Maná se alejan, y aun así la medida no encuentra el giro: *Te lloré un río* tiene el segundo más fuerte de las 90 letras y queda en el puesto 72 de 94 por distancia.

El motivo es geométrico. De la primera estrofa a la última hay la misma distancia que de la última a la primera, así que la canción leída al revés da exactamente el mismo número. Ya me había pasado con las letras de [Queens of the Stone Age](/es/post/2026-11-03-qotsa-from-loop-to-arc/).

A los mismos vectores se les puede hacer una pregunta que sí tenga dirección. Dieciséis pares de frases con el mismo contenido marcan un eje: de un lado «cerró la puerta», del otro «cierra la puerta, por favor». Cada estrofa cae más cerca de un extremo o del otro, y así los embeddings siguen a los verbos canción por canción (correlación de 0,66). La distancia casi no los sigue (0,19).

{{< figure class="wide" link="/img/mana-tell-ask/es/distance-vs-question.svg" src="/img/mana-tell-ask/es/distance-vs-question.svg" alt="Dos diagramas de dispersión con 90 canciones. La distancia entre estrofas apenas se relaciona con el giro de los verbos, correlación 0,19; la pregunta contar o pedir sí, 0,66" caption="Los mismos tres modelos de embeddings en los dos paneles; solo cambia lo que se les pregunta." >}}

La pregunta traía su propia trampa. A las biografías de Wikipedia les dice que sí con la misma fuerza que a las canciones: confunde pedir con dejar de contar. Se intentó separar las dos cosas con frases que ni cuentan ni piden, como «la puerta está cerrada», y las biografías siguieron subiendo hacia «pedir». Por eso este ensayo se apoya en los verbos, contados uno por uno, y no en los embeddings.

## La música vuelve con el estribillo

Del disco de 1995 había audio de cinco canciones, y la pregunta era si dos estrofas que se parecen en la letra también suenan parecido. El resultado más llamativo venía de *Selva negra*: la armonía se movía justo donde el texto se repetía. Salía igual en las cuatro maneras de calcularlo, pero las cuatro promediaban los acordes de cada estrofa, y en ese promedio el estribillo no se reconocía a sí mismo: dos copias suyas se parecían 0,77, y dos pasajes distintos, 0,76. Con los acordes en su orden son 0,90 y 0,79, y el resultado cambia de signo.

Medidas así, letra y música van juntas, y lo que las une es sobre todo el estribillo. Sin las copias exactas la relación se sostiene. Al descartar también las variantes, las estrofas que comparten la mitad de sus palabras o más, baja de 0,37 a 0,24 en los acordes y de 0,32 a 0,06 en el timbre.

{{< figure class="wide" link="/img/mana-tell-ask/es/lyrics-and-music.svg" src="/img/mana-tell-ask/es/lyrics-and-music.svg" alt="Dos líneas que bajan a medida que se quitan repeticiones. Con los acordes la correlación va de 0,37 a 0,34, 0,24 y 0,16; con el timbre, de 0,32 a 0,24, 0,06 y −0,07" caption="Cada punto es una de las cinco canciones y la línea es su promedio. Los pasos que quitan variantes se decidieron después de ver los primeros resultados." >}}

El paso de contar a pedir, en cambio, no se oye, al menos con lo que se midió: ni la altura de la voz, ni su presencia, ni la energía, ni el brillo lo acompañan de forma clara en estas cinco canciones. Queda una coincidencia. La letra que más gira de todo el disco, *Como un perro enloquecido*, es también la única de las cinco que no va sobre un pulso fijo, y la canta [el baterista](https://es.wikipedia.org/wiki/Cuando_los_%C3%A1ngeles_lloran). Una sola canción no alcanza para decir más.

## El bosque y la ruptura piden lo mismo

Vuelvo a la impresión con la que empecé. En las palabras no se sostiene. La lluvia o el llanto están en cinco de las doce canciones de 1995, contra cuatro de doce en el disco anterior, y *Selva negra* no nombra ninguno de los dos. Con una lista más amplia, de mares, ríos y ahogados, que se ajustó después de leer las letras, son siete y ocho.

{{< figure class="wide" link="/img/mana-tell-ask/es/lines-1995.svg" src="/img/mana-tell-ask/es/lines-1995.svg" alt="Las doce canciones de 1995 como filas de casillas, una por verso, coloreadas según el verso cuente en pasado, pida u ordene, tenga otro verbo o ninguno" caption="Cada casilla es un verso distinto, en el orden en que aparece. Nueve de las doce letras van de contar a pedir." >}}

En los verbos se sostiene mejor. Las canciones sociales de la banda giran al menos tanto como las de amor. *Selva negra* es casi una fábula: alguien «iba de excursión», se encuentra una hormiga, ella le cuenta que le quieren quitar su tierra, y más adelante la voz le da una orden, «pícales la panza». La que da título al disco empieza con «A Chico Mendes lo mataron», por [el líder cauchero](https://www.britannica.com/biography/Chico-Mendes) asesinado en la Amazonia en 1988. Cuenta su muerte en pasado y tiene solo dos futuros: que el ángel «no volverá» y, al final, «lloverá».

En todo el disco, además, solo dos canciones dicen «dime»: *Selva negra*, la del bosque, y *No ha parado de llover*, la de la ruptura. Las dos llegan a la misma frase, «dime qué pasó», y *Selva negra* termina con ella. Es una orden que pide un relato, las dos mitades del arco juntas. Esto se vio al releer las letras, así que es una lectura y no una prueba, pero se parece mucho a lo que yo creía oír.

Lo que esas canciones no dicen es quién tendría que contestar. En las doce canciones sociales que la banda grabó entre 1990 y 1997 no hay un solo verbo en «nosotros»; de las diez que van de 2002 a 2015, seis lo tienen. En los noventa el «nosotros» estaba en otra parte: en el amor de *Oye mi amor*, «vamos juntando las almas», o en la familia de *El reloj cucú*, «crecimos juntos».

{{< figure class="wide" link="/img/mana-tell-ask/es/we-in-social-songs.svg" src="/img/mana-tell-ask/es/we-in-social-songs.svg" alt="Lista de las 22 canciones sociales. De las doce entre 1990 y 1997, ninguna tiene un verbo en nosotros; de las diez entre 2002 y 2015, seis" caption="El corte de 1997 se eligió después de ver los datos. Con el otro modelo que asignó temas son 0 de 9 y 5 de 12. *Somos más americanos* es una versión de Los Tigres del Norte." >}}

Son pocas letras, y otra banda podría dar un cero parecido una de cada ocho veces. La pregunta me sigue pareciendo buena: ¿a quién le toca cuidar el bosque en una canción que le da órdenes a una hormiga?

## Antes de creerle a una medida, dale tres textos

De todo esto sale una propuesta, y no es solo para canciones. Antes de creerle a una medida sobre textos, sean letras, contratos o la memoria de un agente, dale tres de los que ya sepas la respuesta.

El primero es una **copia**: el mismo estribillo, o el mismo párrafo, más adelante. La medida tiene que reconocerlo; los acordes promediados no pudieron, y con ellos se cayó el resultado que parecía más estable. Después hay que quitar lo repetido y volver a contar: de las 28 uniones de la red quedaron seis. En un buscador de documentos, ese estribillo es la plantilla o el aviso legal que vuelve en cada página.

El segundo es el mismo texto **al revés**. Si buscas algo con dirección, el número tiene que cambiar. La distancia entre estrofas da lo mismo en los dos sentidos, y la red de palabras también.

El tercero es un **vecino** que debería decir que no, un texto parecido en casi todo salvo en lo que buscas. Lleva a textos enteros los pares de frases de [Cuatro pruebas antes de confiar en un retriever](/es/post/2026-12-22-four-tests-before-trusting-a-retriever/), y es el que más cambió este ensayo. Las biografías mostraron que el puntaje del giro y el eje de los embeddings les decían que sí también a ellas, y obligaron a contar qué ocupaba el lugar del pasado.

Las tres pruebas son baratas. Lo que viene después no lo es: alguien tiene que leer los verbos uno por uno, y hasta ahora solo lo ha hecho una máquina. El programa sabe que «lloverá» está en futuro. Si es una promesa, una amenaza o un duelo, lo tiene que decidir alguien que escuche la canción.

<details>
<summary><strong>Método, límites y reproducción</strong></summary>

**Quién hizo qué.** Los análisis los corrieron agentes de IA con modelos locales, y modelos de otras familias los revisaron. Que coincidan no equivale a una validación. Las letras vienen de LRCLIB, transcritas por usuarios; el repositorio no las incluye y aquí solo se citan fragmentos.

**El giro.** Cada letra se corta en bloques de cuatro versos distintos. El giro mide cuánto crece, de un bloque al siguiente, la parte de los verbos que piden menos la parte de los que cuentan, y se compara con los mismos bloques barajados: cero es el azar y la unidad es una desviación típica. En las 59 canciones nuevas el pasado baja 0,48 y las peticiones suben 0,32. Sin el último bloque quedan en 0,29 (p = 0,054) y 0,17 (p = 0,23); en las 94 juntas, en 0,38 (p = 0,002) y 0,23 (p = 0,04). Órdenes y futuros por separado suben en el conjunto, y en las 59 nuevas ninguno de los dos es claro por su cuenta. El resultado se mantiene con otra transcripción y sin el estribillo. Los verbos los anotó spaCy con reglas propias; un modelo de lenguaje revisó 243 y encontró seis errores.

**Lo que se predijo y falló.** De las 16 predicciones que el estudio de las letras dejó escritas, fallaron siete, entre ellas que las canciones sociales giraran más en Maná que en el rock. Las del giro se cumplieron; se fijaron cuando las letras nuevas ya se habían leído para asignarles tema, antes de medir sus verbos. En la comparación con otros textos también falló una parte de la regla. En las cartas, la mitad del eje de los embeddings que mide «pedir» debía subir, y no lo hizo con claridad (p = 0,09). Con las entradillas de 305 biografías se esperaba que el eje entero subiera, y bajó. Con los artículos completos se esperaba que la mitad que mide «pedir» no subiera, y subió como en las canciones; tampoco debían subir las órdenes y los futuros, y pasaron del 0,9 % al 1,3 % de los verbos.

**Los otros textos.** El pop y el rock son las ocho primeras canciones que iTunes devuelve para 32 artistas, mientras que Maná entró con discos completos. Con aquella regla solo siete canciones suyas se pueden medir, y su giro medio es de 0,11, casi nada; artista por artista, Maná no se separa de los demás. Las fábulas, las cartas y los discursos son de Wikisource. La mayoría de las cartas son chilenas y del siglo XIX, y 31 vienen de solo dos autores; con el autor como unidad el resultado es el mismo. De cada biografía, un artículo destacado de Wikipedia, entraron 20 frases a la misma distancia.

**Las redes.** Un azar que solo reparte las palabras dentro de cada canción no deja ninguna de las 28 uniones, pero apenas seis de las 2.145 parejas podían llegar por su cuenta al umbral, así que ese cero dice poco. Entre las 301 parejas que podían cruzar canciones, 15 bajan de p = 0,05. La prueba es discreta y se esperaban unas cinco; el exceso es casi todo de variantes del estribillo, y ninguna pareja sobrevive a la corrección. En la red de canciones, compartir tema o persona gramatical acerca más que compartir disco, y aun así todo eso explica un 7 % del parecido.

**El sonido.** Son cinco pistas de doce, en AAC de 128 kbps y de una edición moderna, así que no hay nada que decir sobre la dinámica del disco. El [prerregistro](https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/blob/master/research/mana-angeles/PREREGISTRATION.md) para las siete que faltan queda sin evaluar, y una de sus hipótesis venía del resultado falso de *Selva negra*.

**Los temas y el «nosotros».** Los temas los asignaron dos modelos de lenguaje, que coinciden bien en los tres primeros discos (κ = 0,81) y regular en los demás (κ = 0,52). El cero de los noventa tiene además un antecedente en contra: una canción anterior, *Queremos paz* (1987), ya lo llevaba en el título.

El [código, las hipótesis con fecha y los datos sin letras](https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/tree/master/research/mana-tell-ask) están en el repositorio.

</details>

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
  summary: "Las letras de Maná tienden a empezar contando lo que pasó y a terminar pidiendo, ordenando o anunciando. El patrón apareció en un grupo de 35 canciones y se mantuvo, con menos fuerza, en otras 59. Una biografía de Wikipedia también deja el pasado, pero lo cambia por el presente; en las canciones, las órdenes, los ruegos y los futuros ocupan el lugar que deja. Una red de palabras y la distancia entre embeddings no lo veían, por razones que se pueden comprobar en cualquier texto."
  scope: "Letras de ocho discos de estudio (1990–2015), comparadas con pop, rock, fábulas, cartas, discursos y biografías en español. La petición se concentra al final: sin los cuatro últimos versos queda una cuarta parte de la subida. Los verbos los anotó un programa y los temas, dos modelos de lenguaje; ninguna persona los ha revisado. El audio cubre cinco canciones del disco de 1995."
  resources:
    - label: "Medidas por canción: verbos, giro, temas y «nosotros» (CSV)"
      url: "/research/mana-tell-ask/songs.csv"
    - label: "Principio y final de cada clase de texto (JSON)"
      url: "/research/mana-tell-ask/profiles.json"
    - label: "Las dos redes, sin letras (JSON)"
      url: "/research/mana-tell-ask/networks.json"
---

«Te lloré todo un río», canta Maná, y en el verso siguiente: «Ahora llórame un mar». El verbo es el mismo, pero cambió de trabajo. *Lloré* cuenta una pena que ya pasó; *llórame* se la cobra a quien la causó. En la coda, mientras la voz repite que un río le lloró, lo único nuevo que dice son dos órdenes: «Piérdete en tu mar» y «Llórame, llórame, llórame».

La canción es *Te lloré un río*, de 1992, y las letras de la banda, tomadas en conjunto, hacen de principio a fin lo que ella hace en dos versos. En las 94 canciones de sus ocho discos de estudio entre 1990 y 2015, en promedio, el 27 % de los verbos del primer quinto está en pasado; en el último quinto queda el 9 %. Las órdenes, los ruegos y los futuros van al revés, del 13 % al 28 %. Primero cuentan y después piden.

Yo buscaba otra cosa. Al escuchar *Cuando los ángeles lloran*, el disco de 1995, mi impresión era que la naturaleza herida y el amor perdido hablaban el mismo idioma, el de la lluvia y el llanto. Quise medirlo con una red de palabras, con embeddings, que convierten cada estrofa en un punto de un mapa, y con el audio. La red y el audio encontraban, sobre todo, el estribillo, y a la distancia entre esos puntos le da igual qué va primero. Algo de ese idioma común sí existe, pero está en los verbos.

## El pasado abre la letra y la petición la cierra

La cuenta es sencilla. Cada verso entra una sola vez, donde aparece por primera vez, para que el estribillo no vote cada vez que vuelve. Un programa anota el tiempo y el modo de cada verbo, y la letra se parte en cinco. El patrón apareció en los tres primeros de esos discos, los de 1990, 1992 y 1995. Antes de contar un solo verbo de los cinco siguientes quedó escrito qué tenía que pasar en ellos: el pasado debía bajar y las peticiones, subir. Pasó, con menos fuerza.

{{< figure class="wide" link="/img/mana-tell-ask/es/tell-ask-profile.svg" src="/img/mana-tell-ask/es/tell-ask-profile.svg" alt="Dos gráficos de líneas. En las 35 canciones de 1990 a 1995 los verbos en pasado bajan del 31 al 7 por ciento y las órdenes, ruegos y futuros suben del 10 al 28. En las 59 de 1997 a 2015, el pasado baja del 24 al 11 y las peticiones suben del 14 al 27" caption="En las 59 canciones de prueba, el pasado baja y las peticiones suben más de lo que saldría si el orden diera igual (p = 0,004 y p = 0,026)." >}}

El caso más literal es también uno de los más conocidos. *¿Dónde jugarán los niños?* (1992) abre con lo que «cuenta el abuelo», que de niño jugaba entre árboles, y llega a un estribillo que pregunta por el futuro.

«Pedir» es aquí una palabra ancha. Junta las órdenes y los ruegos, que pasan del 8 % al 16 % de los verbos, con los futuros, que van del 5 % al 12 % y pueden ser una promesa o una amenaza. Y la mayor parte de la subida está en el cierre. Si a cada letra se le quitan los cuatro últimos versos distintos, las peticiones ganan 4 puntos en lugar de 15; el pasado, que empieza a retirarse antes, todavía pierde 10 de sus 16. En las 59 canciones de los cinco discos siguientes queda menos: las peticiones suben 2 puntos, el pasado baja 3, y las dos cosas pueden ser azar.

Tampoco lo hacen todas. En cuatro letras el giro no se puede medir: en tres el programa no encontró ni pasado ni petición, y en la otra puso todos los verbos en pasado. De las otras 90, 63 van de contar a pedir, 25 van al revés y dos se quedan en medio. En 30 de esas 63 se ven las dos mitades, menos pasado y más petición; en el resto manda una sola. *En el muelle de San Blas* (1997) cuenta desde «Ella despidió a su amor» hasta «Sola, sola se quedó», y en ningún momento le pide nada a nadie. *No te rindas* (2011) abre anunciando «Va a amanecer» y no tiene un solo verbo en pasado.

## Una enciclopedia también deja el pasado, pero no acaba pidiendo

El arco no es exclusivo de Maná. Aparece también, más tenue, en 128 canciones de pop y balada y en 128 de rock en español. Ni siquiera hace falta que haya música. Hacia 1135, [un manual anónimo de Bolonia](https://medieval.ucdavis.edu/20B/Ars.Dictandi.html) enseñaba a escribir cartas en cinco partes; la tercera era la *narratio*, donde se cuentan los hechos, y la cuarta la *petitio*, donde se pide lo que uno venía a pedir. La [oración colecta](http://www.liturgiaetsacramenta.info/texts/tl%20misa.pdf) de la misa hace a menudo lo mismo en una frase: recuerda algo que Dios hizo, o cómo es, y enseguida dice «concédenos».

Faltaba saber si la cuenta distingue al que pide del que solo deja de contar. Para eso hacía falta un texto que cuente mucho y no tenga nada que pedir, como una biografía de Wikipedia. Con la regla escrita antes de medir, se compararon las canciones con 297 biografías en español, 109 cartas y 19 discursos.

El puntaje del giro no separó las biografías de las canciones. Junta las dos mitades en una resta, lo que se pide menos lo que se cuenta, y sube con solo que el pasado baje, así que una biografía saca casi la misma nota que una canción. Hacia el final, donde más de la mitad de los artículos trae secciones sobre el legado, los honores o la imagen pública, los verbos pasan al presente, y el pasado pierde 13 puntos, no muy lejos de los 16 que pierde en Maná.

La diferencia aparece al preguntar qué ocupa el lugar que el pasado deja. En la enciclopedia lo ocupa el presente; las órdenes y los futuros rondan el 1 % de los verbos al empezar y también al terminar. En Maná lo ocupan las órdenes y los futuros, casi a partes iguales. En las cartas, en los discursos y en las fábulas de Samaniego la petición también crece, acompañada por el subjuntivo, que en español sirve igualmente para pedir, o por el presente de la moraleja.

{{< figure class="wide" link="/img/mana-tell-ask/es/what-replaces-the-past.svg" src="/img/mana-tell-ask/es/what-replaces-the-past.svg" alt="Barras de lo que pierden y ganan los verbos entre el principio y el final de siete clases de texto. En Maná el pasado pierde 16 puntos y las órdenes, ruegos y futuros ganan 15; en las biografías de Wikipedia el pasado pierde 13 y el presente gana 11, y las peticiones apenas cambian" caption="Solo entran los textos con verbos en el primer quinto y en el último. Entre Maná y las biografías hay 15 puntos de diferencia en lo que gana la petición (p < 0,001). Esta cuenta se hizo después de ver que el puntaje del giro no las separaba, así que es exploratoria." >}}

Jonathan Culler [describió en 1977](https://doi.org/10.2307/464857) dos fuerzas en la poesía: la que narra y la que invoca, la que le habla a alguien que quizá no puede contestar. Una pérdida contada es irreversible; al invocarla, la voz la saca de esa línea de tiempo y la trae a su presente. En *El reloj cucú*, del disco de 1995, alguien recuerda que su papá le besó la frente y le apagó la luz. Papá se fue, y la voz le ruega al reloj, «Prende la luz, que tengo miedo», y le pregunta al cielo, que «no contesta nada». Las letras de Maná suelen poner las dos fuerzas así, una detrás de la otra.

Dan ganas de concluir que cuentan *para* pedir. Eso no salió. Si el relato preparara la petición, cabría esperar que las canciones que más cuentan al principio fueran las que más piden al final. En Maná esa relación no aparece, en el pop queda en duda y en el rock va al revés. El orden está ahí, y todavía no sé por qué.

## La red de palabras encuentra la canción y pierde el verbo

Antes de contar verbos empecé por lo más simple que conozco que funciona, una red de palabras. [widyr](https://github.com/juliasilge/widyr), un paquete de R, mide cuánto coinciden dos palabras en las mismas estrofas, y una prueba estadística decide qué uniones superan el azar. En el disco de 1995 quedan 28, y dibujadas parecen temas: la selva negra, la lluvia en el corazón, los ángeles que caen.

{{< figure class="wide" link="/img/mana-tell-ask/es/word-network-1995.svg" src="/img/mana-tell-ask/es/word-network-1995.svg" alt="Diez grupos de palabras separados, cada uno con el título de su canción. Solo dos, en rojo, cruzan canciones: pasar, qué y decir, y vivir y casa" caption="66 palabras de 116 estrofas distintas; la prueba descuenta que se compararon 2.145 parejas. Al juntar las estrofas casi iguales, que son variantes del estribillo, de las 28 uniones quedan seis." >}}

Son canciones. Veinticinco de las 28 uniones viven dentro de una sola letra, y en los dos discos anteriores ocurre algo parecido. La prueba trata las estrofas como si fueran intercambiables, pero las de una misma canción comparten el estribillo y sus variaciones. Uno le pregunta si dos palabras se asocian, y ella contesta si son de la misma canción.

Una de las tres que cruzan se parece a lo que yo había oído. *Pasar* y *qué* se juntan en «¿qué pasó?», que está en *Selva negra*, ante el bosque atacado, y en *No ha parado de llover*, ante una ruptura. Como prueba no alcanza: al tener en cuenta de qué canción viene cada estrofa y cuántas parejas se probaron, ya no se distingue del azar.

Con [tidygraph](https://tidygraph.data-imaginist.com/) se puede armar otra red, en la que los nodos son las 94 canciones y cada una va unida a las tres que más vocabulario comparten con ella. Salen ocho grupos, y lo natural sería ponerles nombre. No se lo puse, porque se deshacen. Si la red se rehace con una muestra al azar de esas mismas palabras, de cada cien parejas que compartían grupo siguen juntas, en promedio, 23; por azar serían 13.

{{< figure class="wide" link="/img/mana-tell-ask/es/song-network-resampled.svg" src="/img/mana-tell-ask/es/song-network-resampled.svg" alt="Una red de 94 canciones con ocho grupos de color y, al lado, los grupos que salen con otras dos muestras de palabras, cuyas filas mezclan los colores originales" caption="Canciones agrupadas por las palabras distintivas que comparten. Son grupos de esta red concreta, y no temas del repertorio." >}}

A las dos redes les falta además lo único que aquí importaba, y les falta desde antes de empezar. Para contar *lloré* y *llórame* como la misma palabra, cada una se reduce a su forma de diccionario, *llorar*. Es un paso de rutina. Con él, los dos versos del comienzo pasan a decir casi lo mismo: se conserva de qué habla la letra y se borra quién habla, a quién y cuándo.

## La distancia no tiene antes ni después

Un embedding recibe la estrofa entera, con sus tiempos verbales, y la convierte en un punto de un mapa donde lo parecido queda cerca. Para buscar un arco en ese mapa se suele medir si las estrofas se alejan unas de otras conforme avanza el texto. En Maná se alejan, y aun así la medida no encuentra el giro: *Te lloré un río* tiene el segundo giro más fuerte de las 90 letras y, por distancia, queda en el puesto 72 de 94.

El motivo es geométrico. Entre dos estrofas hay la misma distancia en los dos sentidos, así que la canción leída al revés da el mismo número. Ya me había pasado con las letras de [Queens of the Stone Age](/es/post/2026-11-03-qotsa-from-loop-to-arc/).

A esos mismos puntos se les puede hacer una pregunta que sí tenga dirección. Dieciséis pares de frases, cada uno sobre una misma situación, marcan un eje: de un lado «cerró la puerta», del otro «cierra la puerta, por favor». Cada estrofa cae más cerca de un extremo o del otro, y así los embeddings siguen a los verbos canción por canción (correlación de 0,66). La distancia casi no los sigue (0,19).

{{< figure class="wide" link="/img/mana-tell-ask/es/distance-vs-question.svg" src="/img/mana-tell-ask/es/distance-vs-question.svg" alt="Dos diagramas de dispersión con 90 canciones. La distancia entre estrofas apenas se relaciona con el giro de los verbos, correlación 0,19; la pregunta contar o pedir sí, 0,66" caption="Los mismos tres modelos de embeddings en los dos paneles; solo cambia lo que se les pregunta." >}}

La pregunta traía su propia trampa. A las biografías de Wikipedia les dice que sí con una fuerza parecida: confunde pedir con dejar de contar. Se intentó separar las dos cosas con frases que ni cuentan ni piden, como «la puerta está cerrada», y las biografías siguieron subiendo hacia «pedir». Por eso este ensayo se apoya en los verbos, contados uno por uno, y no en los embeddings.

## La música vuelve con el estribillo

Del disco de 1995 había audio de cinco canciones, y la pregunta era si dos estrofas que se parecen en la letra también suenan parecido. El resultado más llamativo venía de *Selva negra*: cuanto más se parecían dos estrofas en la letra, menos se parecían en los acordes. Salía igual en cuatro cálculos distintos, pero los cuatro resumían los acordes de cada estrofa en un promedio, y así el estribillo no se reconocía a sí mismo: sus copias, o casi copias, sacaban 0,77 de parecido sobre 1, y el resto de los pasajes, 0,76. Con los acordes en su orden son 0,90 y 0,79, y el resultado se invierte.

Medidas así, letra y música van juntas, y lo que las une es sobre todo el estribillo. Sin las copias exactas la relación se sostiene. Al descartar también las variantes, las estrofas que comparten la mitad de sus palabras o más, la correlación baja de 0,37 a 0,24 en los acordes y de 0,32 a 0,06 en el timbre.

{{< figure class="wide" link="/img/mana-tell-ask/es/lyrics-and-music.svg" src="/img/mana-tell-ask/es/lyrics-and-music.svg" alt="Dos líneas que bajan a medida que se quitan repeticiones. Con los acordes la correlación va de 0,37 a 0,34, 0,24 y 0,16; con el timbre, de 0,32 a 0,24, 0,06 y −0,07" caption="Cada punto es una de las cinco canciones y la línea es su promedio. Los pasos que quitan variantes se decidieron después de ver los primeros resultados." >}}

El paso de contar a pedir, en cambio, no se oye, al menos con lo que se midió: ni la altura de la voz, ni su presencia, ni la energía, ni el brillo lo acompañan de forma clara en estas cinco canciones. Queda una coincidencia. La letra que más gira de todo el disco, *Como un perro enloquecido*, es también la única de las cinco que no lleva un tempo casi fijo, y la canta [el baterista](https://es.wikipedia.org/wiki/Cuando_los_%C3%A1ngeles_lloran). Una sola canción no alcanza para decir más.

## El bosque y la ruptura piden lo mismo

La impresión con la que empecé no se sostiene en las palabras. La lluvia o el llanto están en cinco de las doce canciones de 1995, contra cuatro de doce en el disco anterior, y *Selva negra* no nombra ninguno de los dos. Con una lista más amplia, de mares, ríos y ahogados, que se ajustó después de leer las letras, son siete contra ocho.

{{< figure class="wide" link="/img/mana-tell-ask/es/lines-1995.svg" src="/img/mana-tell-ask/es/lines-1995.svg" alt="Las doce canciones de 1995 como filas de casillas, una por verso, coloreadas según el verso cuente en pasado, pida u ordene, tenga otro verbo o ninguno" caption="Cada casilla es un verso distinto, en el orden en que aparece. En nueve de las doce letras el giro va de contar a pedir; en seis se ven las dos mitades." >}}

En los verbos se sostiene mejor. Las canciones sociales de la banda también giran, en promedio algo más que las de amor, aunque esa diferencia puede ser azar. *Selva negra* es casi una fábula: alguien «iba de excursión», se encuentra una hormiga, ella le cuenta que le quieren quitar su tierra, y más adelante la voz le da una orden, «pícales la panza». La que da título al disco empieza con «A Chico Mendes lo mataron», por [el líder cauchero](https://www.britannica.com/biography/Chico-Mendes) asesinado en la Amazonia en 1988. Cuenta su muerte en pasado y solo usa dos futuros distintos: que el ángel «no volverá» y, al final, «lloverá».

En todo el disco, además, solo dos canciones dicen «dime»: *Selva negra*, la del bosque, y *No ha parado de llover*, la de la ruptura. Las dos llegan a la misma frase, «dime qué pasó», y *Selva negra* termina con ella: «dime qué pasó / en la selva negra». Es una orden que pide un relato, las dos mitades del arco juntas. Esto se vio al releer las letras, así que es una lectura y no una prueba, pero se parece mucho a lo que yo creía oír.

Lo que esas canciones no dicen es quién tendría que contestar. En las doce canciones sociales que la banda grabó entre 1990 y 1997 no hay un solo verbo en «nosotros»; de las diez que van de 2002 a 2015, seis lo tienen. En los noventa el «nosotros» estaba en otra parte: en el amor de *Oye mi amor*, «vamos juntando las almas», o en la familia de *El reloj cucú*, «crecimos juntos».

{{< figure class="wide" link="/img/mana-tell-ask/es/we-in-social-songs.svg" src="/img/mana-tell-ask/es/we-in-social-songs.svg" alt="Lista de las 22 canciones sociales. De las doce entre 1990 y 1997, ninguna tiene un verbo en nosotros; de las diez entre 2002 y 2015, seis" caption="El corte de 1997 se eligió después de ver los datos. Con el otro modelo que asignó temas son 0 de 9 y 5 de 12. *Somos más americanos* es una versión de Los Tigres del Norte." >}}

Son pocas letras y, por lo que varían entre sí las bandas de rock comparadas, otra podría dar un cero así una de cada diez veces. La pregunta me sigue pareciendo buena: ¿a quién le toca cuidar el bosque en una canción que le da órdenes a una hormiga?

## Antes de creerle a una medida, dale tres textos

De las medidas que fallaron por el camino sale una propuesta, y no es solo para canciones. Antes de creerle a una medida sobre textos, sean letras, contratos o la memoria de un agente, dale tres en los que ya sepas qué debe salir.

El primero es una **copia**: el mismo estribillo, o el mismo párrafo, más adelante. Una medida de parecido tiene que reconocerlo; los acordes promediados no pudieron, y con ellos se cayó el resultado que parecía más estable. Después hay que quitar lo repetido y volver a contar: de las 28 uniones de la red quedaron seis. En un buscador de documentos, ese estribillo es la plantilla o el aviso legal que vuelve en cada página.

El segundo es el mismo texto **al revés**, con sus partes en orden inverso. Si el original va hacia algún lado y la medida lo ve, el número tiene que cambiar. La distancia entre estrofas da lo mismo en los dos sentidos, y la red de palabras también.

El tercero es un **vecino** que debería decir que no: un texto que tenga lo que podría confundir a la medida, pero no lo que buscas. Lleva a textos enteros los pares de frases de [Cuatro pruebas antes de confiar en un retriever](/es/post/2026-12-22-four-tests-before-trusting-a-retriever/), y es el que más cambió este ensayo. Las biografías dejan el pasado sin ponerse a pedir, y tanto el puntaje del giro como el eje de los embeddings les decían que sí. Obligaron a contar qué ocupaba el lugar del pasado.

Las tres pruebas son baratas. Lo que viene después no lo es: alguien tiene que leer los verbos uno por uno. Hasta ahora solo lo ha hecho una máquina, que en *El reloj cucú* tomó siempre por presente el ruego de «Prende la luz». Y aunque acierte al decir que «lloverá» está en futuro, alguien que escuche la canción tiene que decidir si es una promesa, una amenaza o un duelo.

<details>
<summary><strong>Método, límites y reproducción</strong></summary>

**Quién hizo qué.** Los análisis los corrieron agentes de IA, y modelos de otras familias los revisaron. Que coincidan no equivale a una validación. Las medidas nuevas usan modelos locales; la comparación entre letra y audio reutiliza los embeddings de OpenAI (`text-embedding-3-large`) del estudio anterior del disco. En lo demás, «los embeddings» son la media de BGE-M3, E5 y Qwen3. Las letras vienen de LRCLIB, transcritas por usuarios; el repositorio no las incluye, y aquí solo se citan fragmentos, con la ortografía corregida.

**El giro.** Cada letra se corta en bloques de unos cuatro versos distintos. El giro mide cuánto crece, a lo largo de esos bloques, la parte de los verbos que piden menos la parte de los que cuentan, y se compara con los mismos bloques barajados: cero es el azar y la unidad es una desviación estándar. No todas las letras sirven para las dos pruebas. De las 59 nuevas, 43 permiten medir el pasado, con un puntaje medio de −0,48, y 54 las peticiones, con 0,32; los p de la primera figura son los de esas dos pruebas, corregidos por las seis predicciones de su grupo. Sin el último bloque los puntajes quedan en −0,29 (p = 0,054) y 0,17 (p = 0,23), y el giro completo, en 0,29 (p = 0,03); en las 94 juntas, sin ese bloque, son −0,38 (p = 0,002) y 0,23 (p = 0,04). Por separado, en las 94 la subida de las órdenes es clara (p = 0,006) y la de los futuros, menos (p = 0,055); en las 59 nuevas no es clara ninguna (p = 0,14 y p = 0,54). El resultado se mantiene sin el estribillo y con otra transcripción, que cambia palabras en 29 letras. Los porcentajes son promedios por canción. Los verbos los anotó spaCy con reglas propias; un modelo de lenguaje revisó 243 y encontró seis errores.

**Lo que se predijo y falló.** De las 16 predicciones escritas para el estudio de las letras fallaron siete, entre ellas que las canciones sociales giraran más en Maná que en el rock. Las del giro se cumplieron en las 59 nuevas; se fijaron cuando esas letras ya se habían leído para asignarles tema, antes de medir sus verbos. En quince canciones de los ochenta, el pasado solo se puede medir en siete, y también baja (p = 0,03); las peticiones, en ocho, y no suben con claridad (p = 0,37). En la comparación con otros textos falló otra parte de la regla. En las cartas, el tramo del eje que va de lo neutro a pedir debía subir, y no lo hizo con claridad (p = 0,09). Con los párrafos iniciales de 305 biografías se esperaba que el eje entero subiera, y bajó. En el cuerpo de los artículos, de los que 297 llegan a las 20 frases que pedía la regla, se esperaba que ese tramo no subiera, y subió como en las canciones; tampoco debían subir las órdenes y los futuros, y pasaron del 0,9 % al 1,3 % de los verbos. Las dos reglas de las biografías se escribieron cuando otra revisión ya había visto en 29 de ellas que el eje confundía dejar de contar con pedir, y la segunda, después del primer resultado.

**Lo que se decidió después.** Varias cuentas se hicieron con los datos ya vistos y sirven para explorar, no para confirmar: qué ocupa el lugar del pasado, qué queda sin los cuatro últimos versos distintos, las órdenes y los futuros por separado, y si las canciones que más cuentan son las que más piden. Esta última es una correlación de rangos que descuenta lo que ya pedían en la primera mitad, y da −0,01 en Maná (p = 0,91), 0,17 en el pop (p = 0,06) y −0,32 en el rock (p < 0,001).

**Los otros textos.** El pop y el rock son las ocho primeras canciones distintas que iTunes devuelve para cada uno de 32 artistas, con letra en español y sin versiones en vivo ni remezclas, mientras que Maná entró con discos completos. Con aquella regla solo siete canciones suyas se pueden medir, y su giro medio es de 0,11, casi nada; artista por artista, Maná no se separa de los demás. Las fábulas, las cartas y los discursos son de Wikisource. La mayoría de las cartas son del siglo XIX, muchas son chilenas y 31 vienen de solo dos autores; con el autor como unidad el resultado es el mismo. De cada biografía, un artículo destacado de Wikipedia en español, se tomaron 20 frases repartidas de principio a fin, sin las listas de obras ni las notas. Los puntajes siguen parejos si esas 20 frases se juntan en siete bloques, los de una canción mediana: 0,58 las biografías y 0,56 las canciones.

**Las redes.** Si el azar solo reparte las palabras dentro de cada canción, no queda ninguna de las 28 uniones, pero apenas seis de las 2.145 parejas podían llegar por su cuenta al umbral, así que ese cero dice poco. Entre las 301 parejas que podían cruzar canciones, 15 bajan de p = 0,05, cuando en esta prueba, que es discreta, se esperaban unas cinco. Ninguna sobrevive a la corrección, y la de *pasar* y *qué* queda en q = 0,25. La mitad del exceso viene de variantes del estribillo: al juntarlas son 10, y esa pareja sube a q = 1. La red de canciones usa TF-IDF y comunidades de Louvain. Qué acerca a dos canciones se midió aparte, con todas las parejas: en TF-IDF, compartir tema pesa más que compartir disco; en los embeddings, usar la tercera persona en una proporción parecida también. Contando el largo de las letras, esos cuatro factores explican el 3 % del parecido en el primer caso y el 7 % en el segundo.

**El sonido.** Son cinco pistas de doce, en AAC de 128 kbps y probablemente de una edición moderna, así que no hay nada que decir sobre la dinámica del disco. En *Selva negra*, «copias, o casi copias» son 15 pares de estrofas con la letra igual o casi igual, contra 156 pares del resto. Con los acordes en orden, la correlación entre letra y acordes es de 0,39 (p = 0,01), y con los promedios, de −0,31; sin contar las copias son 0,30, que por sí sola no es clara (p = 0,10), y −0,42. En *Como un perro enloquecido* el pulso se aparta de un tempo fijo unos 124 milisegundos, y en las otras cuatro, entre 5 y 7. El [prerregistro](https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/blob/master/research/mana-angeles/PREREGISTRATION.md) para las siete que faltan queda sin evaluar, y una de sus hipótesis venía del resultado falso de *Selva negra*.

**Los temas y el «nosotros».** Los temas los asignaron dos modelos de lenguaje, que coinciden bien en los tres primeros discos (κ = 0,81) y de forma moderada en los demás (κ = 0,52). El giro medio es de 0,76 en las canciones sociales y de 0,53 en las de amor (p = 0,34). El cero de los noventa tiene además un antecedente en contra: una canción anterior, *Queremos paz* (1987), ya lo llevaba en el título.

El [código, las hipótesis con fecha y los datos sin letras](https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/tree/master/research/mana-tell-ask) están en el repositorio.

</details>

---
author: Carlos Daniel Jiménez
date: 2026-10-12T11:45:00-06:00
lastmod: 2027-01-01
title: "El miedo pasa de la calle a la mente en 120 canciones de 1980 a 2026"
description: "De las canciones de los ochenta con miedo en esta muestra elegida a mano, siete de cada diez lo ponen en la calle, el Estado o una guerra. En los 2020 el lugar más frecuente es la mente, aunque eso se apoya en dos canciones."
categories: ["Music Analysis", "Engineering"]
tags: ["embeddings", "music", "lyrics", "narrative", "semantic-axes", "evaluation"]
draft: false
images: ["/research/fear-lyrics/story/fear-locus-periods.png"]
socialImageAlt: "El miedo pasa de la calle a la mente en 120 canciones de 1980 a 2026"
gist:
  holds: "En esta muestra, la amenaza pasa de la calle a la propia mente, y el miedo, que era sobre todo de otro, pasa a ser sobre todo de quien canta."
  fails: "Que sea una tendencia de toda la música popular: son 120 canciones elegidas a propósito, y 56 tienen miedo. Sin las 24 que elegí por su miedo, la dirección se mantiene y el cambio puede ser azar."
  who: "Cada letra la leyeron dos veces agentes de Claude, sin artista, título ni año, aunque reconocieron casi todas. Ninguna persona ha revisado esas lecturas."
  listen:
    - { label: "Thriller", url: "https://music.apple.com/us/album/thriller/269572838?i=269573303" }
    - { label: "Hurt", url: "https://music.apple.com/us/album/hurt/1440837096?i=1440838114" }
    - { label: "Ansiedad", url: "https://music.apple.com/us/album/ansiedad/1862321496?i=1862321497" }
readerGuide:
  summary: "En 120 canciones de 1980 a 2026, la amenaza pasa de la calle a la propia mente, y el miedo, que era sobre todo de otro, pasa a ser sobre todo de quien canta. Un modelo de embeddings ve parte de esa mudanza cuando se le pregunta dónde está la amenaza, y sigue mal lo que ocurre dentro de cada canción."
  scope: "120 canciones elegidas a propósito, mitad en inglés y mitad en español; 56 tienen miedo. Solo letras, sin audio, con corte el 11 de octubre de 2026. Los porcentajes describen esta muestra, y las lecturas las hizo un modelo de lenguaje que reconoce casi todas las canciones."
  resources:
    - label: "Código y resultados públicos"
      url: "/examples/fear-lyrics-study.zip"
    - label: "Explorador: las 56 canciones, sus lecturas y sus arcos"
      url: "/research/fear-lyrics/story/explorador.html"
---

En *Thriller*, de 1982, el miedo es de otro. La voz le habla a un «tú», y lo que se acerca es un monstruo. En *Ansiedad*, de 2020, Carla Morrison canta un miedo propio, y la amenaza está en su cabeza.

Dos canciones bien escogidas prueban cualquier cosa, así que busqué ese cambio en 120, doce en inglés y doce en español por cada período entre 1980 y 2026. De las que tienen miedo en los ochenta, siete de cada diez ponen la amenaza en la calle, el Estado o la guerra. En las de 2020–26, el lugar más frecuente es la propia mente, con dos de las siete que tienen miedo.

Lejos de criticar o alabar una época en particular, me interesa ver qué sentimientos perduran de una década a otra y cuáles cambian de forma, que es parte de lo que me atrae de seguir la evolución de una banda cuando escucho sus discos. El miedo, como en las películas, anduvo primero de puertas hacia afuera y terminó como un mantra que se repite adentro. Aquí intento convertir esa impresión en algo que se pueda contrastar.

Se contrasta de dos maneras. Un modelo de lenguaje lee cada letra, y un modelo de embeddings convierte cada pasaje en una lista de números, de modo que los que le resultan parecidos quedan cerca en una especie de mapa. El mapa muestra parte de la mudanza, pero antes muestra otra cosa, que es el idioma. Si vienes por la ingeniería, esa parte tiene [su propio post](/es/post/2026-12-29-ask-the-embedding-before-the-map/).

## Quien lee no ve el título, pero casi siempre lo reconoce

Elegí las canciones antes de ver resultados: candidatas asociadas al miedo, casos ambiguos y controles sin un miedo evidente. Son éxitos con difusión muy desigual, repartidos en cinco períodos (1980–89, 1990–99, 2000–09, 2010–19 y 2020–26, que está incompleto). Como la lista la armé yo, el número de canciones con miedo que tiene cada década no dice nada de la década. Lo que sí se puede comparar es cómo es el miedo en las que lo tienen.

Las leyeron seis procesos, subagentes de Claude Opus 5.5 en Claude Code. Cada letra les llegó sin artista, título ni año, con los bloques en orden y los estribillos repetidos marcados, y tuvo dos lecturas separadas. Cada lectura anota si hay miedo, explícito o implícito, y si se afirma o se niega; dónde está la amenaza, quién teme, cómo responde y qué protege; y en qué estado queda la voz en cada bloque, de la amenaza al control. El protocolo está publicado [en español](https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/blob/master/research/fear-lyrics/story-reading-protocol.md) y [en inglés](https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/blob/master/research/fear-lyrics/story-reading-protocol.en.md).

Las dos lecturas coinciden en si hay miedo en el 95 % de las canciones (κ = 0,90, una medida en la que 0 es el acuerdo que daría el azar y 1 el perfecto). En las 50 donde ambas lo encuentran, coinciden en el lugar de la amenaza en el 94 % (κ = 0,92) y en la forma del arco en el 82 % (κ = 0,76). Los seis lectores son el mismo asistente con el mismo protocolo, no seis personas, así que ese acuerdo mide la consistencia del procedimiento, no la independencia de criterio. Otras seis canciones tienen miedo según una sola de sus lecturas, y las 56 juntas son las que sigo aquí. También cuenta un miedo que se nombra solo para negarlo; en cuatro de las 56, las dos lecturas lo oyen así.

Quitar el título, además, no impide reconocer *Thriller* o *Anti-Hero*. En una prueba aparte, con los mismos bloques anonimizados, el mismo modelo nombró 110 de los 120 títulos (92 %), entre ellos los de todas las canciones con miedo de 1980 a 2019. El riesgo está en la variable que más importa: un modelo que «sabe» que una canción de 2019 trata de salud mental puede encontrar salud mental en ella. Las cuatro canciones con miedo que no reconoció son de 2020–26 (*Ansiedad*, *Tengo Un Pensamiento*, *Algo tú* y *Die With a Smile*), muy pocas para repetir el análisis solo con ellas.

Por eso hay una segunda medición. Cada bloque de letra se convierte en un vector con `multilingual-e5-large-instruct`, un modelo local, así que en este paso ninguna letra sale de la máquina. Un embedding codifica el texto del bloque y está menos expuesto a todo lo que se ha escrito sobre la canción. No sabe dónde pusieron los lectores la amenaza. Lo que sí toma de ellos es qué pasajes cuentan como miedo y cuánto pesa cada uno. Y ninguna de las dos mediciones es independiente de mí: el corpus lo elegí yo, y las preguntas para el espacio de embeddings, que redactó una IA y revisé yo, se escribieron conociendo la hipótesis.

## La amenaza se muda de la calle a la cabeza, con un regreso en los 2010

{{< figure class="wide" link="/research/fear-lyrics/story/fear-locus-timeline.svg" src="/research/fear-lyrics/story/fear-locus-timeline.svg" alt="Línea de tiempo de 1980 a 2026 con las 56 canciones con miedo ubicadas en seis filas según el lugar de la amenaza, de la sociedad a la propia mente" caption="Cada punto es una canción con miedo, en el año de su primera edición. La fila indica dónde sitúan la amenaza las dos lecturas anonimizadas; un punto hueco indica que solo una lectura ve miedo o que difieren en el lugar." >}}

Cada fila es un lugar donde puede estar el peligro. La de arriba, la amenaza colectiva, se concentra en los ochenta y noventa. La de abajo, la propia mente, está vacía hasta 1994 y se puebla a partir de 2000.

{{< figure class="wide" link="/research/fear-lyrics/story/fear-locus-periods.svg" src="/research/fear-lyrics/story/fear-locus-periods.svg" alt="Barras apiladas por período: dónde está la amenaza y cómo responde la voz en las canciones con miedo" caption="Composición de las canciones con miedo en cada período. Igual peso para inglés y español; una canción con dos lecturas distintas aporta mitad a cada categoría." >}}

Los porcentajes dan el mismo peso al inglés y al español. Entre paréntesis va el número de canciones que los sostiene, con mitades cuando las dos lecturas difieren. Es un número pequeño: hay entre 6,5 y 13,5 canciones con miedo por período.

En los ochenta el miedo tiene domicilio afuera. El 70 % de las canciones con miedo (9,5 de 13,5) pone la amenaza en la sociedad, el Estado o la calle, y otro 15 % (2) en algo sobrenatural, el monstruo de *Thriller* y la luna de *Hijo de la Luna*. *Sunday Bloody Sunday* canta la violencia sectaria en Irlanda del Norte. *Livin' on a Prayer*, *Fast Car* y, debajo de su alegría obligada, *Don't Worry, Be Happy* tienen de fondo deudas, desalojos y trabajo perdido. En *Somebody's Watching Me* la vigilancia entra a la casa y se vuelve paranoia. En español están la noche urbana de *Escuela de calor*, la Buenos Aires de la que se huye en *En la ciudad de la furia* y la mujer a la que declaran loca en *Dr. Psiquiatra*. La voz huye, se resigna o cuida a alguien; enfrenta en menos de un tercio de los casos.

En los noventa la calle sigue ahí, en *Zombie*, *Matador* y *Gangsta's Paradise*, pero crece a su lado el miedo a una pérdida (37 %; 2,5 de 8,5), como en *Don't Speak*. Y por primera vez en el corpus la amenaza se asoma dentro de uno mismo, en *Losing My Religion* y en *Hurt*. Se asoma apenas. En la primera, solo una de las dos lecturas la ve ahí; en la segunda la ven las dos, pero una no está segura de que haya miedo. *Losing My Religion*, que es de 1991, quedó en la fila de la pérdida, y la de la mente empieza con *Hurt*.

En los 2000 el enemigo duerme en casa. La amenaza colectiva cae al 11 % (2 de 12,5) y domina otra persona (37 %; 5 canciones). En tres de las cinco es la pareja: *Toxic*, *Time Is Running Out* y *Malo*, de Bebe, que salió en 2004, el mismo año en que España aprobó su ley integral contra la violencia de género. En *Numb* es alguien que controla y exige; en *Stan*, un fan obsesivo. Al mismo tiempo el nu-metal y el rock gótico meten al monstruo en la cabeza con *Crawling* y *Bring Me to Life*, y el pop hace lo mismo en *Disturbia*. En América Latina las crisis se responden con esperanza o con plegaria: *Color Esperanza*, cuyo disco salió en noviembre de 2001, semanas antes del estallido argentino, y *A Dios Le Pido*.

Si la historia fuera una línea recta, la calle habría seguido vaciándose. En los 2010 vuelve, al 25 % (3,5 de 12), con *Alright*, *This Is America*, *Latinoamérica* y *Stressed Out*, y en las tres primeras la voz enfrenta en plural, como «nosotros». En paralelo, la salud mental llega al centro del pop con *Demons*, *Chandelier* y *bury a friend*, que Billie Eilish describió como escrita [desde el monstruo debajo de su cama, que es ella misma](https://www.rollingstone.com/music/music-news/billie-eilish-bury-a-friend-video-new-lp-786599/). En *Thriller* el monstruo venía por alguien; aquí es quien canta.

De 2020 a 2026 la propia mente es el lugar más frecuente, con el 35 % de lo que tiene un lugar identificado (32,5 % si se cuenta una lectura que lo dejó como incierto). Son dos canciones de 6,5, *Ansiedad* y *Anti-Hero*. Una más o una menos movería mucho ese porcentaje, y es el más frágil de los cinco períodos. *Your Power* y *Ay Mamá* hablan del cuerpo y del poder ajeno. En *Tengo Un Pensamiento* el miedo está de paso, un instante dentro de una canción de amor; en *Algo tú*, la voz lo nombra solo para negarlo. *Die With a Smile* también es de amor, y solo una de sus lecturas oye miedo.

En la muestra completa, la amenaza colectiva cae **12,9 puntos porcentuales por década** (p = 0,01) y la interior sube **8,2** (p = 0,02). En estas pendientes, una canción en la que solo una lectura oye miedo cuenta la mitad, y cada idioma tiene su propio nivel de partida. La p dice con qué frecuencia saldría una pendiente al menos así de fuerte si se barajaran los años dentro de cada idioma. También son dos de las 18 pendientes que se probaron; al corregir por esa cantidad de intentos, la p se convierte en una q de 0,065 y 0,084.

### En inglés la mente aparece en los noventa; en español, con *Ansiedad*

En inglés y en español el recorrido no es el mismo. En inglés, la mente entra por el rock (*Hurt*, *Crawling*, *Bring Me to Life*) y pasa al pop, de *Disturbia* a *Anti-Hero*. Desde 2000 ocupa alrededor de un tercio de las canciones con miedo. En español no aparece hasta 2020. Antes, el miedo íntimo pasa por la casa y la pareja (*Malo*, *La Puerta Violeta*) o por la pérdida (*Miedo*, *A Dios Le Pido*).

En español también es más frecuente que la voz enfrente la amenaza o decida actuar: desde 2000 hace una de las dos cosas entre el 57 % y el 71 % de las canciones con miedo (de 2 a 2,5 de las 3,5 a 4 de cada período), frente al 40–44 % en inglés, y la diferencia aparece en todas las décadas. Si se cuenta solo enfrentar, desde 2000 ya no está. Con tan pocas canciones esto describe casos y no estima nada. ¿Llegó tarde al español el miedo a la propia cabeza, o mi lista no lo recogió? En los noventa solo hay dos canciones en español con miedo, y con dos no se puede saber.

## El miedo deja de ser de otro

El lugar de la amenaza es la mitad del cambio. La otra mitad es quién la siente, y para verla conviene contar primero lecturas, sin ponderar por idioma. En los ochenta, solo el 33 % (9 de 27) le atribuye el miedo a la voz que canta. Buena parte del resto se lo da a un «tú» al que se le habla (30 %; 8), como en *Thriller*, o a los personajes de una historia (26 %; 7), como en *Cruz de Navajas* o *Hijo de la Luna*. En los 2000 el miedo es de quien canta en el 80 % de las lecturas (20 de 25). En los 2010, el 42 % (10 de 24) encuentra un «nosotros»: el miedo vuelve a ser colectivo, y ahora lo canta quien lo sufre.

Si se cuentan canciones, con el mismo peso para cada idioma y sumando «yo» y «nosotros», el miedo es de quien canta en el 40 % de las de los ochenta (5,5 de 13,5) y en todas las de 2010–19 (12 de 12). Desde 2000 son, en conjunto, unas ocho de cada diez. Es una subida de **12,7 puntos por década** (p = 0,005; q = 0,065), la p más baja del estudio.

Sentir el miedo no es lo mismo que confesarlo. Los lectores anotaron también cómo responde la voz, y la confesión no tiene una tendencia clara (p = 0,29): ninguna en los ochenta, alrededor de un cuarto de las canciones en los noventa, en los 2000 y en 2020–26, y solo el 6 % en 2010–19.

Los estudios que cuentan palabras apuntan en una dirección parecida. [DeWall y colaboradores](https://uknow.uky.edu/research/hit-songs-offer-window-societys-psyche) vieron aumentar «yo», «me» y «mi» (en inglés, *I*, *me* y *my*) en canciones del top 10 de Billboard entre 1980 y 2007, mientras que «nosotros», que mi cuenta sí incluye, se hizo menos frecuente. [Parada-Cabaleiro y colaboradores](https://www.nature.com/articles/s41598-024-55742-x), con 353.320 letras en inglés de 1970 a 2020, contaron pronombres de todo tipo y encontraron más en cuatro de los cinco géneros que compararon. Esas letras también se volvieron más repetitivas y más negativas. Leer las letras agrega de quién es el miedo cuando esa primera persona aparece.

## La salud mental ya estaba en los ochenta, y venía de afuera

{{< figure class="wide" link="/research/fear-lyrics/story/fear-subtopics-context.svg" src="/research/fear-lyrics/story/fear-subtopics-context.svg" alt="Mapa de calor de once subtemas del miedo por período y barras con el AUC de los embeddings para reconocer cada subtema" caption="Izquierda: porcentaje de canciones con miedo cuyo contexto incluye cada subtema, según los lectores (una canción puede tener varios). Derecha: si una pregunta al espacio de embeddings distingue las canciones con ese subtema." >}}

Guerra, policía, calle, pobreza y terror alcanzan su porcentaje más alto en los ochenta o en los noventa. Todos menos la guerra vuelven en los 2010, y en las 6,5 canciones de 2020–26 no queda ninguno. La salud mental, en cambio, está en todas las décadas. En los ochenta (22 %; 3 de 13,5) es algo que el mundo le hace a uno: la alienación de *Mad World*, la paranoia de *Somebody's Watching Me*, el encierro psiquiátrico de *Dr. Psiquiatra*. Desde 2000 (31–44 %) lo más frecuente es que ataque la propia mente: así es en 8 de las 14 canciones que al menos una lectura relaciona con la salud mental. En otras, como *Numb* y *La Puerta Violeta*, sigue siendo otra persona. Una lista de temas diría que estas canciones siempre hablaron de salud mental, y se perdería que el agresor cambió.

El amor también está siempre, entre el 35 % y el 43 %. Es el contexto más estable del miedo en esta muestra, y vuelve a aparecer cuando la pregunta es otra: qué tiene miedo de perder quien canta.

{{< figure class="wide" link="/research/fear-lyrics/story/fear-values.svg" src="/research/fear-lyrics/story/fear-values.svg" alt="Seis paneles de barras con el valor en juego por período: estar a salvo, la vida de otros, el vínculo amoroso, el propio yo, dignidad, sanar" caption="Valor en juego según las paráfrasis de los lectores, codificado con reglas explícitas de palabras clave. Una canción puede proteger varias cosas." >}}

En los ochenta, después del amor, lo que más está en juego es estar a salvo, es decir, la privacidad, el refugio, sobrevivir la noche (43 %; 6 de 13,5), y en 2020–26 eso desaparece. En los 2000 crece el propio yo: el autocontrol, la identidad, sentirse vivo (22 %; 4 canciones, todas en inglés), con *Crawling* y *Bring Me to Life*. En 2010–19 la dignidad, la libertad y la voz llegan al 71 %, con *Alright*, *This Is America*, *La Puerta Violeta* y *Take Me to Church*. Son 7 de 12 canciones, todas las que hay en español y 3,5 de las 8,5 en inglés; el porcentaje queda por encima de esa proporción porque cada idioma pesa igual. Sanar y ser aceptado es casi exclusivo de la última década (32 %; 2 de 6,5): poder hablar y respirar en *Ansiedad*, ser querida a pesar de los defectos en *Anti-Hero*.

Lo que se protege pasa de estar a salvo a la dignidad y, en la última década, a sanar. El vínculo amoroso atraviesa todo el recorrido, entre el 35 % y el 57 %, y es lo que más se protege en cuatro de las cinco décadas. Estos valores se codificaron con reglas de palabras clave sobre las paráfrasis de los mismos lectores, así que no valen como prueba aparte.

## Puede que desde 2000 más canciones logren atravesar el miedo {#puede-que-más-canciones-logren-atravesar-el-miedo}

Hasta aquí cada canción fue un punto en una década. Pero una canción dura unos minutos, y la voz no siempre termina donde empezó. Que las letras tienen arco ya se sabe: [Alberhasky y Durkee](https://doi.org/10.1371/journal.pone.0303188), con 12.280 letras, encontraron que montan la escena, avanzan la trama y concentran la tensión a la mitad, como los relatos que estudiaron [Boyd, Blackburn y Pennebaker](https://www.science.org/doi/10.1126/sciadv.aba2196). La pregunta aquí es más estrecha: qué le pasa al miedo en ese recorrido. Las tiras muestran el estado que cada lector le asignó a cada bloque, de la amenaza (rojo) al control (azul), en el orden en que suena.

{{< figure class="wide" link="/research/fear-lyrics/story/fear-story-strips.svg" src="/research/fear-lyrics/story/fear-story-strips.svg" alt="Tiras de colores para doce canciones de 1982 a 2022 que muestran el estado de la voz bloque a bloque según dos lecturas" caption="Cada fila son dos tiras, una por lectura anonimizada, en el orden de la letra con los estribillos repetidos incluidos. Rojo: amenaza o miedo; azul oscuro: desafío o agencia; azules más claros: deseo, cuidado o celebración." >}}

En *Thriller* y *Somebody's Watching Me* el miedo crece; la primera termina en amenaza y la segunda, en súplica. *Crawling*, *bury a friend* y *Anti-Hero* alternan rojo y rosa sin salir nunca, con el estribillo como obsesión. *Malo* y *La Puerta Violeta* pasan del rojo al azul. *Lose Yourself* también, después de abrir con una reflexión. *Ansiedad* llega al azul y cierra con una confesión más, en las dos lecturas.

{{< figure class="wide" link="/research/fear-lyrics/story/fear-arcs.svg" src="/research/fear-lyrics/story/fear-arcs.svg" alt="Trayectorias medianas de seis formas de arco y su composición por período" caption="Arriba: cómo se mueve cada forma de arco a lo largo de la letra. Abajo: qué proporción de las canciones con miedo tiene cada forma en cada período." >}}

De los ochenta a los 2000, alrededor de un tercio de las canciones con miedo escala hasta el final (4,5 de 13,5, 2 de 8,5 y 4 de 12,5). Desde 2010 lo hace entre el 6 % y el 10 % (1 de 12 y 0,5 de 6,5). El giro a la agencia, en el que la voz pasa del miedo a enfrentar o decidir, casi no existe antes de 2000 (0,5 de 13,5 canciones y luego ninguna). Llega al 37 % en 2000–09 y al 42 % en 2010–19, con 3,5 canciones en cada período, y baja al 22 % en 2020–26 (1,5 de 6,5).

Esos porcentajes se apoyan en el español, que pesa lo mismo que el inglés con muchas menos canciones: en esas dos décadas el giro está en 4,5 de las 7 en español y en 2,5 de las 17,5 en inglés. Si se cuentan canciones sin ese peso, es más común el bucle, en el que el miedo vuelve sin resolverse, con 5 en cada década. Por década, la escalada pierde 7,7 puntos y el giro gana 6,5, con p = 0,06 y 0,08 y q = 0,155 en los dos casos. Eso alcanza para sospechar que desde 2000 más canciones encuentran cómo atravesar el miedo, y no para afirmarlo.

El miedo episódico, que aparece una vez y no se desarrolla, tiene mejor respaldo. Llega al 38 % en 2020–26, con tres canciones de 6,5, todas en español (*Tengo Un Pensamiento*, *Algo tú* y *Ay Mamá*), y sube 6,9 puntos por década (p = 0,01; q = 0,065).

El bucle es lo que se queda, al menos en inglés. Son bucles el 48 % de las canciones con miedo de los ochenta (6,5 de 13,5), cerca de la mitad en cada idioma, y alrededor del 30 % en cada década siguiente. Pero desde los noventa ese 30 % es casi todo inglés: son bucles 15 de sus 26,5 canciones, contra media canción de 13 en español. Un estribillo también es una forma de no poder salir.

## Al preguntarle dónde está la amenaza, un embedding también ve parte de la mudanza {#lo-que-ven-los-embeddings-y-lo-que-no}

Todo lo anterior salió de un lector que reconoce el 92 % de las canciones. ¿Encontró la mudanza en las letras, o ya la traía aprendida? Las dos cosas no se pueden separar. Lo que sí se puede ver es si la mudanza aparece en los pasajes que eligió, con un modelo de embeddings que no sabe dónde puso el lector la amenaza. Ese modelo no contesta a la primera. Si se le deja solo, separa las canciones por idioma; sin el idioma, lo que queda cerca son pasajes que comparten una escena o un estribillo. Hay que preguntarle, con frases de ejemplo para las dos respuestas: una amenaza de afuera o de adentro, una voz que huye o que enfrenta. Cómo se le pregunta y hasta dónde creerle tiene [su propio post](/es/post/2026-12-29-ask-the-embedding-before-the-map/). Lo que importa aquí es que la pregunta funciona: entre una canción que los lectores ubican adentro y otra que ubican afuera, el eje las ordena bien el 89 % de las veces (AUC 0,89, intervalo del 90 % de 0,79 a 0,96).

{{< figure class="wide" link="/research/fear-lyrics/story/fear-compass.svg" src="/research/fear-lyrics/story/fear-compass.svg" alt="Dispersión de las 56 canciones con miedo en dos ejes semánticos, coloreadas por el lugar de la amenaza, y medias por período con intervalos" caption="Los ejes se construyeron sin saber dónde pusieron la amenaza los lectores; el color lo muestra. Las canciones que los lectores leen como «adentro» suelen quedar a la derecha. Al lado o debajo, las medias por período: el desplazamiento afuera→adentro, con el regreso de la calle en los 2010." >}}

Sin saber dónde pusieron la amenaza los lectores, el eje se desplaza hacia adentro **+0,23 desviaciones estándar por década** (p = 0,01; q = 0,065). Las cuatro versiones que se probaron (tres modelos, uno de ellos con instrucción y sin ella) van en la misma dirección, entre +0,20 y +0,27 (p ≤ 0,024), y el recorrido repite el zigzag de las lecturas: avanza en los 2000, retrocede en los 2010 y vuelve a avanzar. Eso apunta a que la mudanza está en el texto de los pasajes que eligió el lector, y no solo en lo que ya sabía. Pero las dos mediciones no coinciden en todo. Por idioma, el eje se mueve con claridad solo en español (+0,35, p = 0,01; en inglés, +0,15, p = 0,25), y la amenaza interior de los lectores sube más en inglés (10,9 puntos por década contra 4,3). El eje de huir o enfrentar, en cambio, apenas se mueve (p = 0,21).

Dentro de una canción ayuda mucho menos. Ahí, ese segundo eje tiene una correlación de 0,15 en promedio con el estado que los lectores le dieron a la voz, en 116 canciones, así que lo que este ensayo dice de los arcos se apoya solo en las lecturas.

## Parte del contraste lo puse yo al elegir

De las 56 canciones con miedo, 24 están en el corpus porque las elegí por su miedo. Sin ellas quedan 32. La amenaza interior sube entonces 3,5 puntos por década en vez de 8,2, la colectiva baja 10,9 y el eje de afuera hacia adentro se mueve +0,20 desviaciones estándar. La dirección es la misma, pero los valores p quedan entre 0,07 y 0,37. Una parte del contraste vino de mi selección, y lo que sostengo es la dirección del cambio, no su tamaño. Los estudios que cuentan palabras apoyan esa dirección en lo que ellos miden, que son los pronombres y el tono, no el lugar de la amenaza.

Otras comprobaciones salen mejor. Con solo las 50 canciones en las que ambas lecturas ven miedo, las tendencias se mantienen o se refuerzan: +9,2 puntos por década la interior (p = 0,01) y −13,5 la colectiva (p = 0,008). Con la corrección de Benjamini–Hochberg sobre las 18 pendientes, los cinco resultados más fuertes (la primera persona, la amenaza colectiva, el eje de afuera hacia adentro, el miedo episódico y la amenaza interior) quedan con q entre 0,065 y 0,084, que alcanza si se acepta que alrededor de uno de cada diez resultados dados por buenos sea falso, y no si se acepta uno de cada veinte. La escalada, el giro a la agencia y el enfrentar o decidir como respuesta tienen p > 0,05 y siguen siendo una sospecha.

Y todo esto es letra. No hay aquí audio, ni interpretación, ni público, y el año en que una canción se publica no es el año en que se escucha. Para conocer el tamaño del cambio haría falta sacar las canciones de listas de éxitos sin mirar de qué hablan, y que personas leyeran al menos una parte.

## El miedo se mudó adentro, y el amor se quedó

En los ochenta de esta muestra, el miedo solía pasar afuera y la canción lo contaba. En los 2020 el lugar más frecuente es adentro, y quien teme suele ser quien canta. Entre una cosa y la otra no hay una línea recta, porque en los 2010 la calle volvió, y en tres de las cuatro canciones que la trajeron la voz la enfrenta como «nosotros». Lo que perdura es el amor, como aquello que se teme perder, y, en las canciones en inglés, el estribillo que da vueltas sin resolver nada.

Puede que el lector ya supiera una parte, porque supo nombrar 110 de las 120 canciones. De las que tienen miedo solo se le escaparon cuatro. Una es *Ansiedad*, una de las dos con que empieza este ensayo, y también ahí las dos lecturas pusieron la amenaza en su propia mente. Es, además, la primera canción en español de mi lista donde la amenaza está ahí; en inglés asomaba desde los noventa. Sigo sin saber si ese miedo llegó tarde al español o si mi lista no recogió las canciones que ya lo tenían.

<details>
<summary><strong>Método, datos y reproducción</strong></summary>

- **Corpus.** 120 letras con hashes de integridad, procedentes de LRCLIB y Genius. Las letras permanecen en una caché privada; los materiales públicos contienen IDs, categorías, puntuaciones y paráfrasis breves sin citas. Año: primera edición comercial de la grabación incluida.
- **Lectura.** [Protocolo](https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/blob/master/research/fear-lyrics/story-reading-protocol.md) ([versión en inglés](https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/blob/master/research/fear-lyrics/story-reading-protocol.en.md)). Seis procesos lectores (subagentes de Claude Opus 5.5 en Claude Code, muestreo por defecto, sin fijar la temperatura), 40 casos cada uno y asignación aleatoria (semilla 20261012), de modo que cada canción tiene dos lecturas de lectores distintos. Prueba de reconocimiento: con los mismos bloques anonimizados, el mismo modelo nombró 110 de los 120 títulos. Un validador comprueba el esquema, los IDs y el orden de los pasos del arco. Agregación por voto fraccional.
- **Bloques.** Hasta ocho líneas y al menos cuatro palabras, en orden: 1.333 bloques con repeticiones, 1.137 únicos.
- **Embeddings.** `intfloat/multilingual-e5-large-instruct` (1.024 dimensiones, local), con instrucción de miedo y sin ella. MiniLM multilingüe y E5 small como comparación. Idioma retirado por centrado (para vecindarios y agrupamiento) o por proyección de dos direcciones estimadas con anclas paralelas (para ejes y conceptos).
- **Ejes y conceptos.** `semantic-anchors.json`, escrito antes de proyectar las letras. Validación interna (anclas fuera de muestra) y externa (AUC frente a las lecturas, con intervalos bootstrap del 90 % y diferencias pareadas entre encoders).
- **Tendencias.** Medias por período con igual peso por idioma. Pendiente por década por mínimos cuadrados ponderados, con efectos de idioma. Valor p por 10.000 permutaciones de años dentro de cada idioma, con q de Benjamini–Hochberg sobre las 18 pendientes. Intervalos bootstrap del 90 % remuestreando canciones.
- **Reproducir.** `embed_instruct.py` → `fear_story.py` → `visualize_story.py`. Los resultados públicos quedan en `results/story-v3`.

</details>

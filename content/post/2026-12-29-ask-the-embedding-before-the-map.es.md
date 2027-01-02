---
author: Carlos Daniel Jiménez
date: 2026-12-29T07:00:00-06:00
lastmod: 2027-01-01
title: "Mi mapa de canciones tenía dos islas: el español y el inglés"
description: "El mapa de 120 letras, la mitad en inglés y la mitad en español, mostraba el idioma. Un eje hecho con frases de ejemplo mostró lo que tapaba: dónde pone la amenaza cada canción."
categories: ["Engineering", "Music Analysis"]
tags: ["embeddings", "multilingual", "semantic-axes", "UMAP", "BERTopic", "evaluation", "lyrics"]
draft: false
images: ["/research/fear-lyrics/story/fear-language-geometry.png"]
socialImageAlt: "Mi mapa de canciones tenía dos islas: el español y el inglés"
gist:
  holds: "El mapa ordenaba las canciones por idioma. Con frases de ejemplo sí se pudo preguntar si la amenaza estaba adentro o afuera."
  fails: "Que el modelo siga lo que ocurre dentro de cada canción: de un bloque a otro casi no sigue a la voz."
  who: "Las frases de ejemplo las redactó una IA y las revisé yo. La lectura con la que se comparan la hizo un modelo de lenguaje, Claude Opus 5.5, que reconoce casi todas las canciones, y ninguna persona la ha revisado."
readerGuide:
  summary: "Con los dos modelos E5, las 120 canciones tenían a sus cinco vecinas más cercanas en su mismo idioma. Retirar la media de cada idioma baja esa proporción al azar en el más grande, y aun así el mapa no muestra dónde pone la amenaza cada canción. Un eje hecho con frases de ejemplo sí: entre una canción con la amenaza adentro y otra con la amenaza afuera, coincide con una lectura hecha aparte el 89 % de las veces. Dentro de una misma canción, el vector casi no sigue a la voz."
  scope: "Solo letras, en inglés y en español, de 120 canciones elegidas a mano; las pruebas sobre el lugar de la amenaza usan las 56 que tienen miedo, y la que va bloque a bloque, 116. La lectura de referencia la hizo un modelo de lenguaje que reconoce casi todas las canciones, sin lectores humanos. Con MiniLM el idioma pesó mucho menos."
  resources:
    - label: "Código y resultados públicos"
      url: "/examples/fear-lyrics-study.zip"
    - label: "El ensayo de donde sale: El miedo pasa de la calle a la mente"
      url: "/es/post/2026-10-11-fear-songs-embeddings/"
---

Toma 120 canciones, la mitad en inglés y la mitad en español, convierte cada una en un vector con un modelo multilingüe y busca las cinco más cercanas a cada una. Con los dos modelos E5 de esta prueba, todas esas vecinas, el 100 %, están en el mismo idioma que la canción. Una canción en inglés sobre una guerra no tiene entre sus cinco ni una sola en español, traten de lo que traten las que hay en español.

Un vector es aquí una lista de números que representa un texto; también se le llama embedding, y el modelo está entrenado para que los textos de significado parecido queden cerca. Estos eran para otra cosa: averiguar dónde pone la amenaza cada letra, en la calle o en la cabeza de quien canta. Es la pregunta de [El miedo pasa de la calle a la mente](/es/post/2026-10-11-fear-songs-embeddings/), donde un modelo de lenguaje lee las letras y los embeddings ayudan a comprobar lo que encontró. Hasta el 29 de diciembre de 2026, esto era una sección de ese ensayo. Tiene su propio post porque lo mismo te puede pasar con textos donde no hay ningún miedo: sale un mapa con dos islas bien separadas, y las islas son los dos idiomas.

## Las dos islas son los dos idiomas

Cada letra se parte en bloques de hasta ocho líneas, y cada bloque se convierte en un vector. El modelo principal es `multilingual-e5-large-instruct`, que corre en local, así que en este paso ninguna letra sale de la máquina; E5 small y MiniLM multilingüe están para comparar. El intento más natural es dejar que los temas salgan solos, con BERTopic, una herramienta que agrupa textos según lo cerca que están sus vectores. Cuando lo probé, los grupos resultaron ser sobre todo idioma y vocabulario. Los mapas de abajo están hechos con UMAP, que aplana los vectores a dos dimensiones para poder dibujarlos.

{{< figure class="wide" link="/research/fear-lyrics/story/fear-language-geometry.svg" src="/research/fear-lyrics/story/fear-language-geometry.svg" alt="Tres proyecciones UMAP de los mismos bloques: con E5 small y E5 large aparecen dos islas por idioma; al retirar la media de cada idioma se mezclan" caption="Con los dos modelos E5, sin corrección, los cinco vecinos más cercanos de cada canción están en su mismo idioma. En el grande, retirar la media de cada idioma devuelve esa proporción al azar." >}}

Con E5 small y con E5 large, el **100 %** de los cinco vecinos más próximos de cada canción está en su mismo idioma. Con MiniLM es el 62 %, así que cuánto pesa el idioma depende del modelo. El grande recibe además una instrucción, *representa qué teme quien habla, de dónde viene la amenaza y cómo responde*, y ni con ella se corrige. Lo que funciona es retirar la media de cada idioma, como proponen [Libovický, Rosa y Fraser](https://aclanthology.org/2020.findings-emnlp.150/): la proporción baja al 51 %, es decir, al azar (en E5 small se queda en 57 %). Un análisis de letras en dos idiomas que use uno de esos dos modelos y se salte este paso descubrirá, con mucha confianza, que el inglés y el español son distintos.

## Sin el idioma, el mapa junta escenas y estribillos

Para saber si el mapa sirve para la pregunta hace falta una respuesta con la que compararlo. Aquí la dan seis lectores que son el mismo modelo de lenguaje, Claude Opus 5.5: cada letra tuvo [dos lecturas separadas](/es/post/2026-10-11-fear-songs-embeddings/#quien-lee-no-ve-el-título-pero-casi-siempre-lo-reconoce), sin artista, título ni año, que anotan si hay miedo, dónde está la amenaza y cómo responde la voz. Oyeron miedo en 56 canciones, en 50 de ellas con las dos lecturas, y en el 94 % de esas 50 las dos coinciden en el lugar de la amenaza. En una prueba aparte, el mismo modelo supo nombrar 110 de los 120 títulos. Así que lo que sigue mide cuánto se parecen los vectores a ese lector, que no es lo mismo que acertar. A los vectores no se les dice dónde pusieron la amenaza los lectores, pero son las lecturas las que eligen los pasajes y deciden cuánto pesa cada uno.

{{< figure class="wide" link="/research/fear-lyrics/story/fear-map-vs-question.svg" src="/research/fear-lyrics/story/fear-map-vs-question.svg" alt="Izquierda: UMAP de 320 pasajes de miedo coloreados por el lugar de la amenaza, mezclados. Derecha: las canciones sobre el eje afuera-adentro, ordenadas por zona" caption="Los mismos pasajes de miedo, ya sin la señal de idioma. El mapa libre muestra tendencias sin fronteras; el eje ordena las zonas que marcaron los lectores, con solapamiento. Muestra 9 canciones adentro y la tabla de abajo cuenta 10: en Losing My Religion las lecturas se reparten entre la propia mente y perder un vínculo, y la figura la pone entre las dos." >}}

Quitar el idioma no hace aparecer el miedo. El agrupamiento libre de canciones se vuelve inestable: al repetirlo remuestreando las canciones, los grupos coinciden entre sí en torno a 0,4, en una escala donde 1 es idéntico y 0 es azar (ARI). Y apenas se parecen a las categorías de los lectores, cerca de 0,3 donde 1 sería la misma clasificación (NMI). Los vecinos de un pasaje comparten escena, vocabulario o estribillo, pero no el lugar de la amenaza: un clasificador de 10 vecinos acierta la zona en el 59 % de los pasajes, y contestar siempre «afuera» acierta en el 65 %. UMAP y BERTopic siguen siendo buenos para explorar. Nadie les pidió que dijeran dónde está la amenaza.

## Con frases de ejemplo en cada polo, el eje separa afuera de adentro {#con-dos-polos-escritos-a-mano-el-eje-separa-afuera-de-adentro}

Preguntar, en un espacio de embeddings, es escribir ejemplos de las dos respuestas. Cada dimensión tiene dos polos de frases ancla, que redactó una IA y revisé yo, mitad en inglés y mitad en español, como traducciones paralelas: 16 por polo para dónde está la amenaza y para cómo responde la voz, 12 para si el miedo es de un «yo» o de un «nosotros». *Tengo miedo del extraño que sigue espiando mi casa* está en un polo y *me asustan mis propios pensamientos; no confío en mí* en el otro. En la segunda dimensión, *tengo miedo, así que me escondo y espero a que pase* frente a *tengo miedo, pero me levanto y lo enfrento*: el miedo es el mismo y solo cambia la respuesta. El eje es la diferencia entre los polos, una idea que viene de la [geometría de la cultura de Kozlowski, Taddy y Evans](https://arxiv.org/abs/1803.09288) y de [SemAxis](https://arxiv.org/abs/1806.05521), y cada letra se proyecta sobre él. La tabla dice con qué frecuencia el eje ordena bien un par de canciones que los lectores separaron; 0,5 es el azar. La segunda columna prueba si el eje del «yo» frente al «nosotros» separa las canciones de amenaza colectiva de las demás. En la tercera, enfrentar incluye decidir actuar, y huir incluye paralizarse, suplicar y resignarse.

| AUC frente a las lecturas [intervalo del 90 %] | Afuera → adentro | Amenaza colectiva | Huir → enfrentar |
| --- | ---: | ---: | ---: |
| MiniLM multilingüe | 0,77 [0,61–0,91] | 0,77 [0,65–0,88] | 0,54 [0,38–0,70] |
| E5 small | 0,79 [0,64–0,92] | 0,73 [0,61–0,84] | 0,69 [0,54–0,83] |
| E5 large instruct, sin instrucción | 0,85 [0,74–0,94] | 0,80 [0,69–0,89] | 0,69 [0,54–0,84] |
| **E5 large instruct, con instrucción de miedo** | **0,89 [0,79–0,96]** | **0,85 [0,74–0,93]** | **0,72 [0,57–0,85]** |
| Canciones comparadas | 10 adentro frente a 34 afuera | 22 colectivas frente a 34 | 22 enfrentan frente a 17 huyen |

El eje de afuera hacia adentro clasifica bien el 100 % de las frases ancla que quedaron fuera al construirlo, y con las canciones llega a **0,89**. Los intervalos son anchos porque son 56 canciones, y solo 10 tienen la amenaza adentro. En comparaciones pareadas, remuestreando las mismas canciones para cada modelo, el modelo grande con instrucción supera a MiniLM en los tres ejes y a E5 small en dos. Contra el mismo modelo sin instrucción gana entre 0,02 y 0,05, y los intervalos de esa diferencia incluyen el cero (+0,035 [−0,012, +0,085] en el eje de afuera hacia adentro), así que no puedo afirmar que la instrucción ayude.

Hay tres cosas más que limitan ese 0,89. Dos de esas 10 canciones, *Losing My Religion* y *Hurt*, tienen solo una de sus dos lecturas contada como adentro. De las 56, 24 se eligieron por su miedo. Y cuando se escribieron las frases ancla yo ya sabía qué cambio buscaba, aunque todavía no se había proyectado ni una letra.

En el ensayo sobre el miedo, este eje es el que pone a prueba al lector: con los años se mueve hacia adentro, [igual que las lecturas](/es/post/2026-10-11-fear-songs-embeddings/#lo-que-ven-los-embeddings-y-lo-que-no), 0,23 desviaciones estándar por década (p = 0,01). Por sí solo parece difícil de atribuir al azar; al contar que se probaron 18 pendientes, la evidencia es más débil (q = 0,065).

## Reconoce una guerra y se pierde con la pobreza

Con los temas se puede preguntar igual. Los lectores también anotaron qué rodea al miedo en cada canción, como la guerra, la calle o la familia, y cada tema recibió una frase en cada idioma, sin polo contrario. La parte derecha de la figura dice si las canciones que marcaron los lectores quedan más cerca de esa frase. La izquierda, por períodos, es del ensayo sobre el miedo.

{{< figure class="wide" link="/research/fear-lyrics/story/fear-subtopics-context.svg" src="/research/fear-lyrics/story/fear-subtopics-context.svg" alt="Mapa de calor de once subtemas del miedo por período y barras con el AUC de los embeddings para reconocer cada subtema" caption="Izquierda: porcentaje de canciones con miedo cuyo contexto incluye cada subtema, según los lectores (una canción puede tener varios). Derecha: si una pregunta al espacio de embeddings distingue las canciones con ese subtema." >}}

Lo que el modelo reconoce mejor son escenas. Distingue la guerra (AUC 0,99, con solo 4 canciones), el control en la pareja (0,82; «Violencia de género» en la figura), la calle y el crimen (0,81) y los monstruos (0,80). Con la pobreza (0,50), la fama (0,53) y la familia (0,54) queda casi en el azar. Son grupos pequeños, de 4 a 22 canciones, y no calculé intervalos para ellos. Lo de la familia depende además del modelo, porque MiniLM la lleva a 0,74. La pobreza no sale con ninguno: va de 0,36 a 0,59. A una guerra se la reconoce por lo que nombra. La pobreza, en una canción, muchas veces es el fondo de otra historia, y puede que por eso se le escape; se podría comprobar escribiendo anclas de pobreza con escenas concretas, como un desalojo o un despido.

## El vector ubica una letra, pero no la sigue

Una canción puede abrir con miedo y cerrar con desafío. Los lectores también anotaron eso, bloque a bloque, como el estado de la voz, de la amenaza al control, y un vector que siguiera la canción se movería con él por el eje de huir o enfrentar. En el conjunto, la correlación entre los dos es de 0,32. Dentro de una misma canción baja, en promedio, a **0,15**, en las 116 canciones que permiten la comparación. El vector ubica una letra y casi no se entera de cuándo cambia el estado de la voz, que es lo que distingue a *Ansiedad* de *Anti-Hero*: las dos le temen a la propia cabeza, y solo en la primera la voz llega a decidir algo. Eso todavía hay que leerlo.

## El idioma salió solo, y por la amenaza hubo que preguntar {#quitar-el-idioma-preguntar-y-volver-a-leer}

Nadie les preguntó a estos modelos por el idioma, y con los dos E5 fue lo primero que mostró el mapa. La pregunta era dónde está la amenaza, y el mapa no la contestó ni con el idioma ni sin él. Hicieron falta 32 frases de ejemplo, 16 para cada respuesta, y quien lea el 0,89 tiene derecho a discutir qué cuentan como «afuera» y qué como «adentro». Si tus textos vienen en dos idiomas, antes de leer algo en las islas cuenta cuántos vecinos cercanos comparten el suyo.

La pobreza se les escapa a todos los modelos, y todavía no he probado a preguntar por ella como un desalojo o un despido. Por la amenaza, en cambio, el modelo grande sí contesta, y reconoce lo que *Ansiedad* y *Anti-Hero* tienen en común: de las 56 canciones con miedo, las pone segunda y séptima por lo adentro que está la amenaza. En el eje de huir o enfrentar las tiene al revés: deja más cerca de enfrentar a *Anti-Hero*, cuando los lectores solo oyeron decidir algo a la voz de *Ansiedad*.

<details>
<summary><strong>Método, datos y reproducción</strong></summary>

- **Corpus y lecturas.** 120 letras procedentes de LRCLIB y Genius, que permanecen en una caché privada; los materiales públicos contienen IDs, categorías, puntuaciones y paráfrasis breves sin citas. Cómo se eligieron y se leyeron las canciones está en [el ensayo sobre el miedo](/es/post/2026-10-11-fear-songs-embeddings/#quien-lee-no-ve-el-título-pero-casi-siempre-lo-reconoce).
- **Bloques.** Hasta ocho líneas y al menos cuatro palabras, en orden: 1.333 bloques con repeticiones, 1.137 únicos.
- **Embeddings.** `intfloat/multilingual-e5-large-instruct` (1.024 dimensiones, local), con instrucción de miedo y sin ella. MiniLM multilingüe y E5 small como comparación. Idioma retirado por centrado (para vecindarios y agrupamiento) o por proyección de dos direcciones estimadas con anclas paralelas (para ejes y conceptos). La segunda manera deja más idioma: el 70 % de los vecinos todavía lo comparte, frente al 51 % con el centrado.
- **Vecinos.** El vector de cada canción es la media de sus bloques; sus cinco vecinos más cercanos, por similitud coseno.
- **Ejes y conceptos.** `semantic-anchors.json`, escrito antes de proyectar las letras. Validación interna (anclas fuera de muestra) y externa (AUC frente a las lecturas, con intervalos bootstrap del 90 % y diferencias pareadas entre encoders).
- **Reproducir.** `embed_instruct.py` → `fear_story.py` → `visualize_story.py`. Los resultados públicos quedan en `results/story-v3`.

</details>

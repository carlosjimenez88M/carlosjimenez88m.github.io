---
author: Carlos Daniel Jiménez
date: 2026-06-16
lastmod: 2027-01-01
title: "¿Se notan las cuatro eras de los Beatles en sus letras? Apenas"
description: "Comparé las letras de 58 canciones de los Beatles con tres modelos de embeddings. Guardan una huella débil de su álbum, que no alcanza para devolver cada canción a su disco."
categories: ["Music Analysis", "LLMs"]
tags: ["llms", "nlp", "music-analysis", "embeddings", "BERTopic", "topic-modeling", "vector-database", "graph-theory", "computational-musicology"]
series:
  - NLP
  - LLMs
  - Embeddings
  - Musicología computacional
images: ["/img/social/beatles-detectable.png"]
socialImageAlt: "¿Se notan las cuatro eras de los Beatles en sus letras? Apenas"
editorialNote:
  date: "1 de enero de 2027"
  text: "La prueba de los álbumes se repitió sobre los vectores guardados, con 20.000 repartos al azar y en los tres modelos. Con Gemini, dos de las tres medidas no se distinguen del azar, y este ensayo no lo decía. Los versos repetidos explican por qué Abbey Road salía primero en parecido entre líneas seguidas. Las figuras se rehicieron en cada idioma."
gist:
  holds: "Las letras guardan una huella de su álbum, más fuerte que el azar: clara en dos de los tres modelos, marginal en el tercero."
  fails: "Que las canciones se agrupen por disco: en los tres modelos, entre el 68 % y el 73 % de los enlaces entre canciones parecidas cruza de uno a otro. El azar daría cerca del 76 %."
  who: "Las letras escritas las compararon programas y modelos de embeddings, y la revisión de enero de 2027 la corrió un agente de IA. Las lecturas de canciones concretas las redactó también una IA y las revisé yo. No se midió la música."
  listen:
    - { label: "In My Life", url: "https://music.apple.com/us/album/in-my-life-2026-mix/6790866923?i=6790867218" }
    - { label: "Eleanor Rigby", url: "https://music.apple.com/us/album/eleanor-rigby-2022-mix/1642995371?i=1642995456" }
    - { label: "A Day in the Life", url: "https://music.apple.com/us/album/a-day-in-the-life/1441164604?i=1441165168" }
readerGuide:
  summary: "Las letras de cuatro discos de los Beatles guardan una huella del álbum al que pertenecen, demasiado débil para que las canciones se agrupen por disco. Alrededor de siete de cada diez enlaces entre canciones parecidas cruzan de un álbum a otro. La huella es clara en dos modelos y marginal en el tercero, y las canciones que hacen de puente cambian con el modelo."
  scope: "58 canciones de cuatro álbumes, solo las letras. Los grupos, la red y los temas de las figuras salen de un modelo de embeddings; las pruebas sobre los álbumes se repitieron con otros dos. Nada de esto mide la música."
  resources:
    - label: "Código, vectores y resultados, sin letras"
      url: "https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/tree/master/tidytuesday/beatles-evolution-analysis"
---

*Drive My Car* abre *Rubber Soul*. Le pedí a un modelo de OpenAI las tres letras más parecidas entre las otras 57 canciones de este corpus. Las tres están en discos posteriores: dos en *Revolver* y una en *Sgt. Pepper's*.

La historia que conocemos haría esperar otra cosa. Cuenta que los Beatles pasaron por cuatro eras, la introspección folk-rock de *Rubber Soul*, los experimentos de estudio de *Revolver*, la cima psicodélica de *Sgt. Pepper's* y la síntesis madura de *Abbey Road*, y que cada disco es un mundo. En la producción, en los arreglos y en la manera en que se recibieron esos discos, la historia es cierta. Mi pregunta es si también está en las letras.

Está, pero apenas. Un modelo de *embeddings* convierte cada letra en una lista de números, un punto de un espacio donde los textos parecidos deberían quedar cerca. Ahí las canciones de un mismo disco quedan un poco más juntas de lo que las pondría el azar, y no tanto como para formar cuatro grupos.

## Si cada disco es un mundo, sus canciones deberían ser vecinas

El relato de las cuatro eras se puede convertir en una predicción. Si cada álbum ocupa su propio territorio, sus canciones tienen que parecerse más entre sí que a las de los otros tres, y al agrupar las 58 por parecido deberían reaparecer los discos. La pregunta tomó esta forma después de una primera mirada a los tópicos y a las distancias, así que no es una predicción registrada de antemano. Detrás hay una duda que recorre toda esta serie, con [los Beatles y Pink Floyd](/es/post/2026-02-10-attention-windows-beatles-floyd/) y con [*Aquamosh*](/es/post/2026-05-20-aquamosh-quadrilingual-anatomy/): qué alcanza a ver un embedding en una letra y qué se le escapa.

| Álbum | Año | Canciones | Líneas | Palabras |
|---|---|---|---|---|
| Rubber Soul | 1965 | 14 | 464 | 2.922 |
| Revolver | 1966 | 14 | 455 | 2.399 |
| Sgt. Pepper's Lonely Hearts Club Band | 1967 | 13 | 544 | 3.094 |
| Abbey Road | 1969 | 17 | 403 | 2.255 |
| **Total** | | **58** | **1.866** | **10.670** |

Las letras vienen de la API de Genius, con la librería `lyricsgenius`. Buscar por álbum no funcionó: `Sgt. Pepper's` volvió como una colección de 216 «pistas» que mezclaba canciones de *Abbey Road*, *Hey Jude* y *Komm, gib mir deine Hand*. Por eso las descargué canción por canción, con las listas de las ediciones del Reino Unido y sin variantes mono, estéreo ni de lujo. Después les quité los marcadores de sección (`[Chorus]`) y los restos de la página (`NNNEmbed`, «Contributors»).

Cada canción completa, y también cada línea por separado, se convirtió en un vector de 3.072 números con `text-embedding-3-large`, de OpenAI. Los 58 vectores de canción quedaron en ChromaDB, una base de datos que busca los más cercanos por coseno, la medida de cuánto apuntan dos vectores hacia el mismo lado:

```python
def embed_texts(client, texts, batch=64):
    out = []
    for i in range(0, len(texts), batch):
        chunk = [t.replace("\n", " ") for t in texts[i:i+batch]]
        resp = client.embeddings.create(input=chunk, model="text-embedding-3-large", dimensions=3072)
        out.extend([d.embedding for d in resp.data])
    return np.asarray(out, dtype=np.float32)

coll = chromadb.PersistentClient(path=CHROMA).create_collection(
    "beatles_songs", metadata={"hnsw:space": "cosine"})
coll.add(ids=ids, embeddings=song_emb.tolist(), metadatas=metas)
```

La consulta sobre *Drive My Car* devolvió esto:

```
Nearest neighbours of 'Drive My Car' (Rubber Soul):
   And Your Bird Can Sing      Revolver        cos_dist=0.421
   Got to Get You into My Life Revolver        cos_dist=0.438
   A Day in the Life           Sgt. Pepper's   cos_dist=0.449
```

Los otros dos modelos, que aparecen más adelante, ponen segunda a *Girl*, que es del mismo disco. Una canción sola no decide nada. Hay que preguntarles lo mismo a las 58.

## El disco deja huella, pero las canciones no forman cuatro grupos

Para dibujar las 58 canciones usé t-SNE, un método que aplana los vectores en dos dimensiones e intenta mantener juntas a las que se parecen:

{{< figure class="wide" src="/img/beatles-four-albums/song-map-es.svg" alt="Mapa de las 58 canciones, un punto por cada una, con el color de su disco. Los colores de los cuatro discos aparecen mezclados por todo el mapa" caption="Proyección t-SNE de los vectores de OpenAI, calculada de nuevo en enero de 2027 con los mismos ajustes." >}}

Los colores se mezclan. Un mapa plano deforma las distancias, así que cuentan más los números que se calculan sobre los vectores completos. El **silhouette** compara cuánto se parece cada canción a las de su disco y cuánto a las del disco ajeno más cercano: se acerca a 1 cuando las canciones están mucho más cerca de su propio grupo y ronda el cero cuando las dos distancias son parecidas. El de los álbumes da −0,011.

La otra prueba necesita una red. Cada canción es un nodo, y dos canciones se unen si cualquiera de ellas está entre las cinco más parecidas a la otra. Salen 231 aristas, con el coseno como peso, y ninguna canción queda aislada del resto. (Exigir que el parecido fuera mutuo habría dejado solo 59.) Sobre esa red, la **modularidad** Q mide cuánto del peso de las aristas se queda dentro de los grupos, por encima de lo que cabría esperar según lo conectada que está cada canción en total:

```python
G = build_knn_graph(cosine_similarity(song_emb), songs, k=5)
comms = nx.community.louvain_communities(G, weight="weight", seed=42)
Q_comm  = nx.community.modularity(G, comms, weight="weight")              # 0.348
Q_album = nx.community.modularity(G, album_partition, weight="weight")    # 0.060
ari = adjusted_rand_score(album_labels, community_labels)                 # 0.090
```

La partición por discos da 0,060, casi nada. Falta saber si ese casi nada es ruido. Para eso se barajaron 20.000 veces las etiquetas de álbum y se repitió el cálculo. El p es la proporción de repartos al azar que lo hicieron igual o mejor que los discos de verdad:

| Medida | Observado | Con etiquetas barajadas | p |
|---|---|---|---|
| Silhouette de los álbumes | −0,011 | −0,024 ± 0,005 | 0,003 |
| Modularidad Q por álbum | 0,060 | −0,018 ± 0,025 | 0,002 |
| Proporción de aristas entre álbumes distintos | 0,688 | 0,761 ± 0,025 | 0,004 |

Las tres medidas se apartan del azar en la misma dirección: las canciones de un disco se buscan un poco más de lo que se buscarían por casualidad. El tamaño de ese poco es lo que cambia la conclusión. El 69 % de las aristas une canciones de álbumes distintos, cuando el azar habría dado un 76 %. Un p de 0,003 dice que barajar las etiquetas rara vez da un silhouette así. No dice que con él se pueda clasificar una canción.

Parte de la huella es una canción grabada dos veces. El *reprise* de *Sgt. Pepper's* vuelve sobre la canción que abre el disco, y cada una es la vecina más cercana de la otra. Sin el *reprise*, el silhouette baja a −0,016 y su p sube a 0,034. La huella se debilita, pero sigue ahí.

Los centroides, que resumen cada disco en el promedio de sus canciones, tampoco cuentan una marcha hacia adelante. Entre un álbum y el siguiente la distancia es casi constante: 0,094, 0,109 y 0,101. Los dos más alejados son *Rubber Soul* y *Sgt. Pepper's* (similitud de 0,861), que se llevan dos años. *Revolver* y *Abbey Road*, que se llevan tres, están entre los más próximos (0,903).

## Las canciones sí se agrupan, y los grupos cruzan los discos

Ahora no impongas los álbumes y deja que Louvain busque los grupos. Louvain es un algoritmo que recorre una red en busca de la división con la Q más alta, así que su 0,348 parte con ventaja, y aquí no se comparó con redes al azar. Lo informativo es lo poco que sus cinco grupos coinciden con los discos. El índice de Rand ajustado (ARI), que vale 1 cuando dos particiones son idénticas y ronda el cero cuando coinciden por casualidad, da 0,090.

{{< figure class="wide" src="/img/beatles-four-albums/groups-by-record-es.svg" alt="Los cinco grupos que encontró Louvain, con un cuadro por canción del color de su disco. Todos mezclan tres o cuatro discos" caption="Ningún grupo pertenece a un solo disco. Dos se inclinan hacia lo temprano o hacia lo tardío." >}}

El calendario asoma en los dos grupos más grandes. Uno reúne ocho canciones de *Rubber Soul* y cinco de *Revolver*, sin ninguna de *Abbey Road*. Otro junta siete de *Sgt. Pepper's* y ocho de *Abbey Road*, sin ninguna de *Rubber Soul*. Lo temprano y lo tardío se separan un poco; los discos, no.

Todo esto podría ser una manía del modelo de OpenAI, así que la prueba se repitió con `gemini-embedding-001`, de Google, y con `all-mpnet-base-v2`, un modelo abierto y más pequeño:

| Métrica | OpenAI `3-large` | Google `gemini-embedding-001` | `all-mpnet-base-v2` |
|---|---|---|---|
| Silhouette de los álbumes | −0,011 (p = 0,003) | −0,016 (p = 0,041) | −0,015 (p = 0,004) |
| El mismo, sin el *reprise* | −0,016 (p = 0,034) | −0,018 (p = 0,111) | −0,016 (p = 0,008) |
| Modularidad Q por álbum | 0,060 (p = 0,002) | 0,013 (p = 0,161) | 0,066 (p = 0,001) |
| Proporción de aristas entre álbumes | 0,688 (p = 0,004) | 0,733 (p = 0,182) | 0,683 (p = 0,003) |
| Modularidad Q de Louvain | 0,348 | 0,435 | 0,378 |
| ARI entre los grupos de Louvain y los álbumes | 0,090 | 0,028 | 0,057 |

{{< figure class="wide" src="/img/beatles-four-albums/links-vs-chance-es.svg" alt="Proporción de enlaces que unen canciones de discos distintos: 69 % con OpenAI, 73 % con Gemini y 68 % con all-mpnet-base-v2. El azar da 76 %. Solo el valor de Gemini cae dentro de la banda que contiene el 95 % de los repartos al azar" caption="El punto de Gemini queda dentro de la banda: en esta medida, su huella no se distingue de un reparto cualquiera." >}}

En los tres modelos el silhouette ronda el cero y la mayoría de las aristas cruza de un disco a otro, así que ninguno separa los álbumes. La huella es menos firme. El modelo de OpenAI y el abierto la encuentran en las tres medidas. Con Gemini solo el silhouette supera al azar, por poco, y sin el *reprise* ya no lo supera.

## Los puentes entre discos dependen del modelo

Con tantas aristas entre discos, la pregunta siguiente es qué canciones unen una zona de la red con otra.

{{< figure class="wide" src="/img/beatles-four-albums/song-network-es.svg" alt="Red de las 58 canciones, con el color de su disco. Los dos puntos más grandes, los de mayor betweenness, son A Day in the Life y Got to Get You into My Life" caption="Dibujada con los vectores de OpenAI. La posición en el plano no significa nada por sí sola." >}}

La [versión interactiva](/tidytuesday/2026-06-16-beatles-evolution/beatles_song_graph.html) muestra el título, el álbum y la comunidad de cada canción al pasar el cursor. Los nodos grandes son los que tienen más **betweenness**, es decir, aquellos por los que pasan más de los caminos más cortos entre las demás. (Cuanto más se parecen dos canciones, más corta es la arista que las une.) Con el modelo de OpenAI, dos canciones se despegan del resto:

| Canción | Álbum | Betweenness | Proporción de aristas hacia otros álbumes |
|---|---|---|---|
| A Day in the Life | Sgt. Pepper's | 0,262 | 0,62 |
| Got to Get You into My Life | Revolver | 0,253 | 0,78 |
| And Your Bird Can Sing | Revolver | 0,080 | 0,75 |
| Girl | Rubber Soul | 0,061 | 0,77 |
| With a Little Help from My Friends | Sgt. Pepper's | 0,054 | 0,64 |
| You Never Give Me Your Money | Abbey Road | 0,048 | 0,73 |

Es una coincidencia tentadora, porque las dos se dejan oír como bisagras. *Got to Get You into My Life* es el puente hacia afuera. McCartney disfraza de canción de amor una oda a la marihuana y la envuelve en metales a lo Stax y Motown. Conserva las palabras del romance pop, y por ahí se conecta con lo anterior, mientras abre la puerta a otros géneros y a un subtexto contracultural.

*A Day in the Life* es el puente hacia adentro, y está construida como un puente. Las estrofas de Lennon, que parten de noticias del periódico, chocan con el fragmento doméstico de McCartney, y de una parte a la otra se pasa por un crescendo orquestal de 24 compases. Se puede oír como la última gran colaboración entre los dos, y también como un manifiesto del collage que después, en el *White Album* y en el medley de *Abbey Road*, deja los pedazos uno al lado del otro.

Esa lectura, que redactó una IA y revisé yo, se apoya en la historia de las canciones. El grafo no la descubrió, y los otros modelos no la repiten. Con OpenAI las dos canciones encabezan la lista para cualquier número de vecinos entre 3 y 8, aunque los puestos de abajo se mueven. Con Gemini ninguna de las dos queda entre las cinco primeras, y las tres que mandan son *For No One*, *Here, There and Everywhere* y *You Never Give Me Your Money*. Con el modelo abierto gana *You Never Give Me Your Money*, *Got to Get You into My Life* queda cuarta y *A Day in the Life* vuelve a faltar. Esas listas usan cinco vecinos por canción, y con cinco ninguna llega a las cinco primeras en los tres modelos. La que más se acerca es *You Never Give Me Your Money*, sexta con OpenAI. Con tres vecinos o con ocho sí entra en las tres listas. *For No One* y *Here, There and Everywhere* son baladas, así que tampoco sobrevive la idea más general de que los puentes sean las canciones más eclécticas.

## *Sgt. Pepper's* se mantiene junto y *Abbey Road* se dispersa

Que las canciones no formen cuatro grupos no dice qué discos se mantienen más unidos. Aquí hay dos medidas sobre canciones y dos sobre líneas, con el modelo de OpenAI:

| Álbum | Similitud media entre sus canciones | Canciones cuya vecina más cercana está en el mismo disco | Similitud media entre líneas seguidas | La misma, sin parejas idénticas |
|---|---|---|---|---|
| Rubber Soul | 0,459 | 7 de 14 | 0,359 | 0,338 |
| Revolver | 0,450 | 3 de 14 | 0,354 | 0,325 |
| Sgt. Pepper's | 0,481 | 8 de 13 | 0,335 | 0,313 |
| Abbey Road | 0,399 | 2 de 17 | 0,414 | 0,337 |

En *Sgt. Pepper's*, ocho de las 13 canciones tienen a su vecina más cercana en el mismo álbum, y dos de esas ocho son la canción del título y su *reprise*. Es lo que uno esperaría de un disco conceptual, y con los otros dos modelos también tiene la proporción más alta. Su ventaja en similitud media, corta aquí, desaparece con los dos.

*Abbey Road* tiene la similitud media más baja en los tres modelos. Solo dos de sus 17 canciones tienen a la vecina más cercana en casa, y cinco con cada uno de los otros modelos. Encaja con un disco cuya segunda cara reúne retazos de autores distintos, *Mean Mr. Mustard* y *Polythene Pam* de Lennon entre ellos, y que se cierra con *Her Majesty*, un descarte de McCartney.

Entre una línea y la siguiente, *Abbey Road* parece el disco más unido, con 0,414. Es efecto de la repetición. En 45 de sus 386 parejas de líneas seguidas el verso es el mismo, contra 14 a 19 en los otros discos. Sin esas parejas baja a 0,337, igual que *Rubber Soul*. Los versos repetidos también decidieron quién ganaba cuando [lo comparé con *The Dark Side of the Moon*](/es/post/2026-02-10-attention-windows-beatles-floyd/).

## Los temas tampoco siguen el calendario

Quizá la evolución esté en los asuntos de las canciones y no en su parecido general. Para buscarla usé BERTopic, un modelo de tópicos: junta líneas parecidas y llama tópico a cada grupo. Cada disco tiene entre 403 y 544 líneas, muy pocas para un modelo propio, así que se ajustó uno solo sobre las 1.866 y los cuatro se pueden comparar con los mismos tópicos. (PCA redujo los vectores y HDBSCAN los agrupó; UMAP, lo habitual en BERTopic, no corría en este entorno. `gpt-4o-mini` puso los nombres de los tópicos.)

{{< figure class="wide" src="/img/beatles-four-albums/topics-by-record-es.svg" alt="Tabla de los doce tópicos con más peso por disco. Ambition and Heartbreak encabeza los cuatro, con 35, 42, 33 y 43 por ciento de las líneas agrupadas" caption="El modelo que puso los nombres, en inglés, les dio el mismo a dos grupos distintos: Love and relationships." >}}

| Álbum | Tópicos presentes | Peso del tópico principal | Entropía de tópicos (0–1) |
|---|---|---|---|
| Rubber Soul | 14 | 0,346 | 0,795 |
| Revolver | 13 | 0,420 | 0,766 |
| Sgt. Pepper's | 17 | 0,330 | 0,822 |
| Abbey Road | 19 | 0,429 | 0,719 |

La entropía mide qué tan repartidas están las líneas de un disco entre sus tópicos: 0 si cayeran todas en uno, 1 si se repartieran por igual. Si las letras se hubieran ido diversificando, subiría disco a disco. Sube y baja. *Sgt. Pepper's* es el que más reparte sus líneas y *Abbey Road*, el último, el que más las concentra: el 43 % de sus líneas agrupadas cae en un solo tópico, repartido en 14 canciones.

Ese tópico, *Ambition and Heartbreak*, es el principal en los cuatro álbumes y reúne 303 de las 805 líneas que el modelo logró agrupar. El otro 57 % de las líneas quedó sin tópico. Con un instrumento así puedo decir que no aparece una tendencia, y poco más. Los nombres tampoco son evidencia: *violence and desperation* y *unity and togetherness* están hechos únicamente de líneas de *Come Together*.

## Dos proporciones del vocabulario suben con cada disco; en las canciones, la subida no se distingue del ruido

De todo lo medido, dos proporciones del vocabulario suben disco a disco. No dependen de ningún embedding: se cuentan sobre el texto, con todas las letras de cada disco juntas:

| Álbum | Palabras distintas / total (TTR) | Proporción de hápax |
|---|---|---|
| Rubber Soul | 0,156 | 0,364 |
| Revolver | 0,208 | 0,411 |
| Sgt. Pepper's | 0,231 | 0,531 |
| Abbey Road | 0,235 | 0,538 |

La **TTR** (*type-token ratio*) divide las palabras distintas entre el total, y por eso depende también de lo largo que sea el texto. Los **hápax** son las que aparecen una sola vez, y su proporción se toma aquí sobre las palabras distintas: en *Sgt. Pepper's* y en *Abbey Road*, más de la mitad del vocabulario se usa una vez en todo el disco. Lo que sube es la proporción. El número de palabras distintas no: *Abbey Road* tiene menos que *Sgt. Pepper's*. La correlación con el orden de publicación es de 0,93 para la TTR y de 0,95 para los hápax, redondeadas. Son cuatro puntos, y con cuatro puntos cualquier subida sostenida da una correlación alta.

{{< figure class="wide" src="/img/beatles-four-albums/words-used-once-es.svg" alt="Proporción de hápax por disco, que sube de 0,36 a 0,54, sobre la de cada una de las 58 canciones, muy dispersas y solapadas entre discos" caption="La línea negra junta todas las letras de un disco. Cada punto es una canción, y los puntos se solapan de un disco a otro." >}}

Los puntos bajan a la canción, y ahí la subida se pierde entre la dispersión. Una regresión sobre las 58, que descuenta la longitud porque una letra larga repite más palabras, da esto. β es cuánto cambia la proporción de un disco al siguiente:

| Medida | β | Intervalo del 95 % | p |
|---|---|---|---|
| TTR | +0,002 | −0,025 a +0,029 | 0,88 |
| Proporción de hápax | +0,034 | −0,012 a +0,079 | 0,15 |

Con 58 canciones, ninguna de las dos pendientes se distingue del ruido. Quien se quede con las cuatro cifras por álbum dirá que los Beatles escribían letras cada vez más ricas. Las canciones no permiten afirmarlo, y tampoco descartan un efecto pequeño.

## Quizá las palabras dejaron de circular

Las dos proporciones pueden subir de un disco a otro sin que ninguna canción se enriquezca. Basta con que compartan menos palabras entre sí. Tengo una hipótesis de por qué ocurriría, y tiene que ver con la manera en que escribían.

Hasta mediados de los sesenta, Lennon y McCartney componían *eyeball to eyeball*, frente a frente, terminando uno los versos del otro. Un método así recircula el lenguaje: las mismas palabras y las mismas rimas pasan de una canción a otra porque salen del mismo banco. La banda dejó las giras en 1966, y después de la India, en 1968, cada autor escribía por separado y traía piezas que los demás grababan casi como músicos de sesión. El banco común se habría partido en bancos privados. *Rubber Soul*, con la TTR más baja, sería todavía el disco del banco común, y *Abbey Road*, el de los autores que ya no se mezclan.

Los datos son compatibles con esa historia y no la prueban. Comprobarla exigiría medir cuántas palabras comparten las canciones de cada disco, descontando su longitud, y comparar esas canciones según quién las escribió. Además, el divorcio creativo pertenece a 1968 y a un álbum que no está en este corpus.

## Un vector por canción no sabe qué hacen las palabras

Que los álbumes no se separen en este espacio tampoco significa que las letras no cambiaran. Un modelo como este aprende de la compañía que frecuentan las palabras, según la vieja idea de Firth (1957). Eso debería servirle para reconocer el registro, ese inglés del pop británico que comparten los cuatro discos, y menos para notar lo que el autor hace con él. Buena parte del giro de 1966 y 1967 ocurrió ahí.

Con el modelo de OpenAI, *Got to Get You into My Life* tiene como vecinas más cercanas a *Here, There and Everywhere*, *In My Life* e *If I Needed Someone*. (La primera y la última también quedan entre las tres más cercanas con los otros dos modelos.) Son canciones de amor, y por las palabras está bien ubicada. La marihuana no deja rastro en esa lista. Frege distinguía entre el sentido de una expresión y aquello a lo que se refiere. En esta canción «you» se refiere a la marihuana, y nada en las palabras lo dice.

En otras canciones lo nuevo está en el procedimiento. *Being for the Benefit of Mr. Kite!* sale casi palabra por palabra de un cartel de circo de 1843. «I read the news today» puede dar una noticia o abrir un collage, y como frase suelta tendrá el mismo vector en los dos casos.

El modelo reduce cada canción a un solo punto, y ahí pueden perderse sus cortes internos. Los centroides promedian después esos puntos. Parte de la continuidad que veo entre los discos puede venir de ahí, y el caso para ponerla a prueba sería *Happiness Is a Warm Gun*, tres fragmentos soldados con cambios de compás, que quedó fuera porque pertenece al *White Album*.

## La huella está, y no alcanza para agrupar las canciones por disco {#antes-de-hablar-de-una-era-pregunta-si-se-separa-de-las-demás}

«Las canciones de un disco están más cerca de lo que daría el azar» y «las canciones se agrupan por disco» parecen la misma afirmación. Con estas 58 canciones, la primera se cumple con claridad en dos de los tres modelos, y la segunda en ninguno. Lo que sí repiten los tres tiene que ver con cada disco por separado. *Sgt. Pepper's*, el disco conceptual, tiene la mayor proporción de canciones con la vecina más cercana en casa, y *Abbey Road*, con su segunda cara de retazos, la similitud media más baja.

La parte más bonita no sobrevivió. Dos canciones bisagra, una de 1966 y otra de 1967, en el centro de la red, eran el cierre perfecto, y bastó preguntarle a otro modelo para perderlo: con Gemini ninguna de las dos aparece entre las cinco primeras. Se pueden seguir oyendo como bisagras. Ya no puedo decir que el grafo lo confirme.

La primera versión de este ensayo terminaba diciendo que la evolución es real, solo que no está donde las portadas nos dicen que miremos. Estas letras no me dejan decir tanto. Las proporciones del vocabulario, lo único que subía disco a disco, no se distinguen del ruido cuando se cuenta canción por canción. Para hacerle a la música las mismas dos preguntas habría que comparar el audio, y eso no lo he hecho. Si la evolución está en los arreglos, en la producción o en la armonía, las letras no la traen.

---

*Anteriores en la serie: [La ventaja de Pink Floyd sobre los Beatles cabe en «Eclipse»](/es/post/2026-02-10-attention-windows-beatles-floyd/) · [Plastilina Mosh cambia de idioma a mitad de verso](/es/post/2026-05-20-aquamosh-quadrilingual-anatomy/).*

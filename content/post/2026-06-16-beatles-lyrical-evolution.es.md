---
author: Carlos Daniel Jiménez
date: 2026-06-16
title: "Detectables, pero no separables: cuatro álbumes de los Beatles en el espacio de los embeddings (1965–1969)"
description: "Modelado de tópicos, embeddings y grafos de canciones sobre cuatro álbumes de los Beatles: las letras conservan un rastro débil del álbum al que pertenecen, pero no alcanza para separarlos."
categories: ["Music Analysis", "LLMs"]
tags: ["llms", "nlp", "music-analysis", "embeddings", "BERTopic", "topic-modeling", "vector-database", "graph-theory", "computational-musicology"]
series:
  - NLP
  - LLMs
  - Embeddings
  - Musicología computacional
images: ["/img/social/beatles-detectable.png"]
socialImageAlt: "Detectables, pero no separables: cuatro álbumes de los Beatles en el espacio de los embeddings (1965–1969)"
gist:
  holds: "Las letras guardan una huella de su álbum, más fuerte que el azar."
  fails: "Que las canciones se agrupen por disco: casi siete de cada diez enlaces entre canciones parecidas cruzan de uno a otro."
  who: "Todo sale de programas y modelos de embeddings sobre la letra escrita. No se midió la música."
  listen:
    - { label: "In My Life", url: "https://music.apple.com/us/album/in-my-life-2026-mix/6790866923?i=6790867218" }
    - { label: "Eleanor Rigby", url: "https://music.apple.com/us/album/eleanor-rigby-2022-mix/1642995371?i=1642995456" }
    - { label: "A Day in the Life", url: "https://music.apple.com/us/album/a-day-in-the-life/1441164604?i=1441165168" }
readerGuide:
  summary: "Las letras de cuatro discos de los Beatles guardan una huella del álbum al que pertenecen, más fuerte de lo que daría el azar y demasiado débil para que las canciones se agrupen por disco. Casi siete de cada diez enlaces entre canciones parecidas cruzan de un álbum a otro, y las canciones que hacen de puente cambian con el modelo de embeddings."
  scope: "58 canciones de cuatro álbumes, solo las letras. Las figuras, las comunidades y la geometría por disco salen de un modelo de embeddings; las conclusiones sobre los álbumes se repitieron con otros dos. Nada de esto mide la música."
---

*Drive My Car* abre *Rubber Soul*. Entre las otras 57 canciones de este corpus, las tres letras que más se le parecen están en discos posteriores: dos en *Revolver* y una en *Sgt. Pepper's*.

La historia que conocemos haría esperar otra cosa. Cuenta que los Beatles pasaron por cuatro eras, la introspección folk-rock de *Rubber Soul*, los experimentos de estudio de *Revolver*, la cima psicodélica de *Sgt. Pepper's* y la síntesis madura de *Abbey Road*, y que cada disco es un mundo. En la producción, en los arreglos y en la manera en que se recibieron esos discos, la historia es cierta. Mi pregunta es si también está en las letras.

Está, pero apenas. En el espacio donde se compararon estas letras, las canciones de un mismo disco quedan un poco más cerca de lo que las pondría el azar, y no tanto como para formar cuatro grupos.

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

Cada canción completa, y también cada línea por separado, se convirtió en un vector de 3.072 dimensiones con `text-embedding-3-large`. Los 58 vectores de canción quedaron en una colección de ChromaDB que compara por coseno:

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
coll.add(ids=ids, embeddings=song_emb.tolist(), metadatas=metas, documents=texts)
```

La consulta sobre *Drive My Car* devolvió esto:

```
Nearest neighbours of 'Drive My Car' (Rubber Soul):
   And Your Bird Can Sing      Revolver        cos_dist=0.421
   Got to Get You into My Life Revolver        cos_dist=0.438
   A Day in the Life           Sgt. Pepper's   cos_dist=0.449
```

Una canción sola no decide nada. Hay que preguntarles lo mismo a las 58.

## El disco deja huella, pero las canciones no forman cuatro grupos

Llevadas a un plano, las 58 canciones se ven así:

![A la izquierda, proyección t-SNE de las 58 canciones, con los colores de los cuatro álbumes mezclados. A la derecha, matriz de similitud entre los centroides de los álbumes](/tidytuesday/2026-06-16-beatles-evolution/fig3_semantic_map.png)

Los colores se mezclan. Un mapa en dos dimensiones deforma las distancias, así que cuentan más los números que se calculan sobre los vectores completos. El **silhouette** compara cuánto se parece cada canción a las de su disco y cuánto a las del disco ajeno más cercano: se acerca a 1 cuando las canciones están mucho más cerca de su propio grupo y ronda el cero cuando las dos distancias son parecidas. El de los álbumes da −0,011.

La otra prueba necesita una red. Cada canción es un nodo, y dos canciones se unen si cualquiera de ellas está entre las cinco más parecidas a la otra. Salen 231 aristas, con el coseno como peso, y ninguna canción queda aislada del resto. (Exigir que el parecido fuera mutuo habría dejado solo 59.) Sobre esa red, la **modularidad** Q mide cuánto del peso de las aristas se queda dentro de los grupos, por encima de lo que cabría esperar según lo conectada que está cada canción en total:

```python
G = build_knn_graph(cosine_similarity(song_emb), songs, k=5)
comms = nx.community.louvain_communities(G, weight="weight", seed=42)
Q_comm  = nx.community.modularity(G, comms, weight="weight")              # 0.348
Q_album = nx.community.modularity(G, album_partition, weight="weight")    # 0.060
ari = adjusted_rand_score(album_labels, community_labels)                 # 0.090
```

La partición por discos da 0,060, casi nada. Falta saber si ese casi nada es ruido. Para eso se barajaron 1.000 veces las etiquetas de álbum y se repitió el cálculo:

| Medida | Observado | Con etiquetas barajadas | p |
|---|---|---|---|
| Silhouette de los álbumes | −0,011 | −0,024 ± 0,005 | 0,004 |
| Modularidad Q por álbum | 0,060 | −0,017 ± 0,026 | 0,007 |
| Proporción de aristas entre álbumes distintos | 0,688 | 0,761 ± 0,024 | z = −3,0 |

![Barras que comparan el silhouette y la modularidad por álbum observados con sus medias al barajar las etiquetas. Los dos valores observados están cerca de cero y por encima de esas medias](/tidytuesday/2026-06-16-beatles-evolution/fig6_permutation.png)

Las tres medidas se apartan del azar en la misma dirección: las canciones de un disco se buscan un poco más de lo que se buscarían por casualidad. El tamaño de ese poco es lo que cambia la conclusión. El 69 % de las aristas une canciones de álbumes distintos, cuando el azar habría dado un 76 %. Un p de 0,004 dice que barajar las etiquetas rara vez da un silhouette así. No dice que con él se pueda clasificar una canción.

Los centroides, que resumen cada disco en un punto, tampoco cuentan una marcha hacia adelante. Entre un álbum y el siguiente la distancia es casi constante: 0,094, 0,109 y 0,101. Los dos más alejados son *Rubber Soul* y *Sgt. Pepper's* (similitud de 0,861), que se llevan dos años. *Revolver* y *Abbey Road*, que se llevan tres, están entre los más próximos (0,903).

## Las canciones sí se agrupan, y los grupos cruzan los discos

Si en lugar de imponer los álbumes dejas que el algoritmo de Louvain busque los grupos, encuentra una partición con Q = 0,348. Louvain parte con ventaja, porque su trabajo es justamente buscar la división con la Q más alta, y aquí ese 0,348 no se comparó con redes al azar. Lo informativo es lo poco que sus grupos coinciden con los discos: el índice de Rand ajustado (ARI), que vale 1 cuando dos particiones son idénticas y ronda el cero cuando coinciden por casualidad, da 0,090. La información mutua normalizada (NMI) da 0,208.

![A la izquierda, composición por álbum de las cinco comunidades de Louvain. A la derecha, modularidad de la partición por álbum (0,060) y de la partición de Louvain (0,348)](/tidytuesday/2026-06-16-beatles-evolution/fig4_community_composition.png)

El calendario asoma en dos de esos grupos. Uno reúne ocho canciones de *Rubber Soul* y cinco de *Revolver*, sin ninguna de *Abbey Road*. Otro junta siete de *Sgt. Pepper's* y ocho de *Abbey Road*, sin ninguna de *Rubber Soul*. Lo temprano y lo tardío se separan un poco; los discos, no.

Todo esto podría ser una manía del modelo de OpenAI, así que la prueba se repitió con `gemini-embedding-001`, de Google, y con `all-mpnet-base-v2`, un modelo abierto y más pequeño:

| Métrica | OpenAI `3-large` (3.072 d) | Google `gemini-embedding-001` (3.072 d) | `all-mpnet-base-v2` (768 d) |
|---|---|---|---|
| Silhouette (separabilidad de los álbumes) | −0,011 (p=0,006) | −0,016 (p=0,044) | −0,015 (p=0,008) |
| Modularidad Q de la partición por álbum | 0,060 | **0,013** | 0,066 |
| Modularidad Q de Louvain | 0,348 | 0,435 | 0,378 |
| ARI comunidad↔álbum | 0,090 | 0,028 | 0,057 |
| Fracción de aristas entre álbumes | 0,688 | 0,733 | 0,683 |
| Acuerdo con OpenAI (ρ de Spearman) | — | 0,665 | 0,613 |

La réplica usó 500 permutaciones, y por eso el p del silhouette de OpenAI es aquí 0,006 y no 0,004; el valor observado es el mismo. En los tres modelos el silhouette ronda el cero y sale mayor que al barajar, y entre el 68 % y el 73 % de las aristas cruza de un disco a otro. Tres modelos no representan a todos los que existen, pero el resultado no es una rareza de OpenAI. Gemini separa todavía menos los álbumes, con una Q de 0,013, y sus centroides se mueven unos 0,022 por paso, cuando los de OpenAI se movían cerca de 0,10.

## Los puentes entre discos dependen del modelo

Con tantas aristas entre discos, la pregunta siguiente es qué canciones unen una zona de la red con otra.

![Red de similitud entre las 58 canciones. El color indica el álbum y el tamaño del nodo, su betweenness; cinco canciones llevan su nombre](/tidytuesday/2026-06-16-beatles-evolution/fig5_song_graph.png)

La [versión interactiva](/tidytuesday/2026-06-16-beatles-evolution/beatles_song_graph.html) muestra el título, el álbum y la comunidad de cada canción al pasar el cursor. Los nodos grandes son los que tienen más **betweenness**, es decir, aquellos por los que pasan más de los caminos más cortos entre las demás. (Cuanto más se parecen dos canciones, más corta es la arista que las une.) Con el modelo de OpenAI, dos canciones se despegan del resto:

| Canción | Álbum | Betweenness | Proporción de aristas hacia otros álbumes |
|---|---|---|---|
| A Day in the Life | Sgt. Pepper's | 0,262 | 0,62 |
| Got to Get You into My Life | Revolver | 0,253 | 0,78 |
| And Your Bird Can Sing | Revolver | 0,080 | 0,75 |
| Girl | Rubber Soul | 0,061 | 0,77 |
| With a Little Help from My Friends | Sgt. Pepper's | 0,054 | 0,64 |
| You Never Give Me Your Money | Abbey Road | 0,048 | 0,73 |

Es una coincidencia tentadora, porque las dos se dejan oír como bisagras. En *Got to Get You into My Life* veo el puente hacia afuera. McCartney disfraza de canción de amor una oda a la marihuana y la envuelve en metales a lo Stax y Motown. Conserva las palabras del romance pop, y por ahí se conecta con lo anterior, mientras abre la puerta a otros géneros y a un subtexto contracultural.

*A Day in the Life* es el puente hacia adentro, y está construida como un puente. Las estrofas de Lennon, que parten de noticias del periódico, chocan con el fragmento doméstico de McCartney, y los unen un crescendo orquestal de 24 compases y el acorde final de piano. El *ready-made* y la *musique concrète* entran en el pop de masas. La oigo como la última gran colaboración entre los dos, y también como un manifiesto del collage que después, en el *White Album* y en el medley de *Abbey Road*, deja los pedazos uno al lado del otro.

Esa lectura se apoya en la historia de las canciones. El grafo no la descubrió, y los otros modelos no la repiten. Con OpenAI las dos canciones encabezan la lista para cualquier número de vecinos entre 3 y 8, aunque los puestos de abajo se mueven. Con Gemini ninguna de las dos queda entre las cinco primeras, y las tres que mandan son *For No One*, *Here, There and Everywhere* y *You Never Give Me Your Money*. Con el modelo abierto gana *You Never Give Me Your Money*, *Got to Get You into My Life* queda cuarta y *A Day in the Life* vuelve a faltar. Ninguna canción llega a las cinco primeras en los tres. *For No One* y *Here, There and Everywhere* son baladas, así que tampoco sobrevive la idea más general de que los puentes sean las canciones más eclécticas.

## *Sgt. Pepper's* se mantiene junto y *Abbey Road* se dispersa

Que las canciones no formen cuatro grupos no dice qué discos se mantienen más unidos. Aquí hay dos medidas sobre canciones y una sobre líneas:

| Álbum | Similitud media entre sus canciones | Canciones cuya vecina más cercana está en el mismo disco | Similitud media entre líneas seguidas de una canción |
|---|---|---|---|
| Rubber Soul | 0,459 | 0,500 | 0,359 |
| Revolver | 0,450 | 0,214 | 0,354 |
| Sgt. Pepper's | 0,481 | 0,615 | 0,335 |
| Abbey Road | 0,399 | 0,118 | 0,414 |

En *Sgt. Pepper's*, ocho de las 13 canciones tienen a su vecina más cercana en el mismo álbum. Es lo que uno esperaría de un disco conceptual, aunque su ventaja en similitud media sobre *Rubber Soul* es corta. En *Abbey Road* solo ocurre con dos de 17. Encaja con un disco cuya segunda cara reúne retazos de autores distintos, *Mean Mr. Mustard* y *Polythene Pam* de Lennon entre ellos, y que se cierra con *Her Majesty*, un descarte de McCartney.

La última columna va en sentido contrario. *Abbey Road* tiene la similitud media más baja entre canciones y la más alta entre una línea de la canción y la siguiente. El número no dice por qué, y una letra que repite el mismo verso también lo hace subir.

## Los temas tampoco siguen el calendario

Quizá la evolución esté en los asuntos de las canciones y no en su parecido general. Cada disco tiene entre 403 y 544 líneas, muy pocas para un modelo de tópicos propio, así que se ajustó un solo BERTopic sobre las 1.866 y los cuatro se pueden comparar con los mismos tópicos. (El NumPy 2.4 del entorno dejaba fuera `numba` y con él UMAP, así que la reducción se hizo con PCA y la agrupación con HDBSCAN, ambos de scikit-learn; `gpt-4o-mini` puso los nombres de los tópicos.)

![Mapa de calor con el peso de los doce tópicos principales en cada álbum, junto a la entropía de tópicos por álbum](/tidytuesday/2026-06-16-beatles-evolution/fig1_topic_profile.png)

| Álbum | Tópicos presentes | Peso del tópico principal | Entropía de tópicos (0–1) |
|---|---|---|---|
| Rubber Soul | 14 | 0,346 | 0,795 |
| Revolver | 13 | 0,420 | 0,766 |
| Sgt. Pepper's | 17 | 0,330 | 0,822 |
| Abbey Road | 19 | 0,429 | 0,719 |

Si las letras se hubieran ido diversificando, la entropía subiría disco a disco. Sube y baja. *Sgt. Pepper's* es el más variado y *Abbey Road*, el último, el más concentrado: el 43 % de sus líneas agrupadas cae en un solo tópico, repartido en 14 canciones.

Ese tópico, *Ambition and Heartbreak*, es el principal en los cuatro álbumes y reúne 303 de las 805 líneas que el modelo logró agrupar. Con un instrumento así puedo decir que no aparece una tendencia, y poco más. Cerca del 57 % de las líneas quedó sin tópico, y los nombres no bastan como evidencia: *violence and desperation* y *unity and togetherness* están hechos únicamente de líneas de *Come Together*.

## Dos proporciones del vocabulario suben con cada disco; en las canciones, la subida no se distingue del ruido

De todo lo medido, solo dos proporciones del vocabulario suben disco a disco. No dependen de ningún embedding, porque se cuentan sobre el texto, con todas las letras de cada disco juntas:

| Álbum | Palabras distintas / total (TTR) | Proporción de hápax |
|---|---|---|
| Rubber Soul | 0,156 | 0,364 |
| Revolver | 0,208 | 0,411 |
| Sgt. Pepper's | 0,231 | 0,531 |
| Abbey Road | 0,235 | 0,538 |

La **TTR** divide las palabras distintas entre el total, y por eso depende también de lo largo que sea el texto. Los **hápax** son las que aparecen una sola vez, y su proporción se toma aquí sobre las palabras distintas: en *Sgt. Pepper's* y en *Abbey Road*, más de la mitad del vocabulario se usa una vez en todo el disco. Lo que sube es la proporción. El número de palabras distintas no: *Abbey Road* tiene menos que *Sgt. Pepper's*. La correlación con el orden de publicación es de 0,93 para la TTR y de 0,95 para los hápax, redondeadas. Son cuatro puntos, y con cuatro puntos cualquier subida sostenida da una correlación alta.

![A la izquierda, TTR y proporción de hápax por álbum, ambas en ascenso. A la derecha, la proporción de hápax de cada canción, muy dispersa dentro de cada álbum](/tidytuesday/2026-06-16-beatles-evolution/fig2_lexical_diversification.png)

El panel derecho baja a la canción y ahí la subida se pierde entre la dispersión. Una regresión sobre las 58, que descuenta la longitud porque una letra larga repite más palabras, da esto:

| Medida | β (orden de publicación) | p | 
|---|---|---|
| TTR ~ orden + log(tokens) | +0,002 | **0,88** (n.s.) |
| Proporción de hápax ~ orden + log(tokens) | +0,034 | **0,15** (n.s.) |

Con 58 canciones, ninguna de las dos pendientes se distingue del ruido. Quien se quede con las cuatro cifras por álbum dirá que los Beatles escribían letras cada vez más ricas. Las canciones no permiten afirmarlo, y tampoco descartan un efecto pequeño.

## Quizá las palabras dejaron de circular

Las dos proporciones pueden subir de un disco a otro sin que ninguna canción se enriquezca. Basta con que compartan menos palabras entre sí. Lo tomo como una hipótesis sobre la manera en que escribían.

Hasta mediados de los sesenta, Lennon y McCartney componían *eyeball to eyeball*, frente a frente, terminando uno los versos del otro. Un método así recircula el lenguaje: las mismas palabras y las mismas rimas pasan de una canción a otra porque salen del mismo banco. La banda dejó las giras en 1966, y después de la India, en 1968, cada autor escribía por separado y traía piezas que los demás grababan casi como músicos de sesión. El banco común se habría partido en bancos privados. *Rubber Soul*, con la TTR más baja, sería todavía el disco del banco común, y *Abbey Road*, el de los autores que ya no se mezclan.

Los datos son compatibles con esa historia y no la prueban. Comprobarla exigiría medir cuántas palabras comparten las canciones de cada disco, descontando su longitud, y comparar esas canciones según quién las escribió. Además, el divorcio creativo pertenece a 1968 y a un álbum que no está en este corpus.

## Un vector por canción no sabe qué hacen las palabras

Que los álbumes no se separen en este espacio tampoco significa que las letras no cambiaran. Un modelo como este aprende de la compañía que frecuentan las palabras, según la vieja idea de Firth (1957), y con eso reconoce bien el registro, ese inglés del pop británico que comparten los cuatro discos. Le cuesta más lo que el autor hace con él, y buena parte del giro de 1966 y 1967 ocurrió ahí.

*Got to Get You into My Life* tiene como vecinas más cercanas a *Here, There and Everywhere*, *In My Life* e *If I Needed Someone*. Son canciones de amor, y por las palabras está bien ubicada. La marihuana no deja rastro en esa lista. Frege distinguía entre el sentido de una expresión y aquello a lo que se refiere, y aquí el modelo se queda con el primero. Con *I Am the Walrus*, que Lennon escribió en parte para burlar a los críticos que diseccionaban sus letras, yo esperaría que viera un vocabulario raro dentro del mismo registro. No está en estos cuatro discos y no calculé su embedding.

En otras canciones lo nuevo está en el procedimiento. *Being for the Benefit of Mr. Kite!* sale casi palabra por palabra de un cartel de circo de 1843. «I read the news today» puede dar una noticia o abrir un collage, y como frase suelta tendrá el mismo vector en los dos casos.

El modelo reduce cada canción a un solo punto, y ahí pueden perderse sus cortes internos. Los centroides promedian después esos puntos. Parte de la continuidad que veo entre los discos puede venir de ahí, y el caso para ponerla a prueba sería *Happiness Is a Warm Gun*, tres fragmentos soldados con cambios de compás, que quedó fuera porque pertenece al *White Album*.

## Antes de hablar de una era, pregunta si se separa de las demás

«Las canciones de un disco están más cerca de lo que daría el azar» y «las canciones se agrupan por disco» parecen la misma afirmación. En este espacio de embeddings, con estas 58 canciones, la primera se cumple y la segunda no. Propongo hacer las dos preguntas por separado antes de decir que un disco o una época es un mundo aparte, y publicar el tamaño del efecto junto al valor p. Si la tendencia aparece en cuatro cifras por álbum, hay que buscarla también en las canciones. Y si la historia descansa en una canción concreta, conviene ver si otro modelo la elige.

Aquí ese último paso me costó la parte más bonita. Dos canciones bisagra, una de 1966 y otra de 1967, en el centro de la red, eran el cierre perfecto, y con Gemini ninguna de las dos aparece entre las cinco primeras. Sigo oyéndolas como bisagras. Ya no puedo decir que el grafo me dé la razón.

Las letras no traen los arreglos, la producción ni la armonía. Lo que sigue es poner embeddings de audio al lado de los de texto y repetir las mismas dos preguntas.

---

*Anteriores en la serie: [El umbral pone el número: similitud entre embeddings en los Beatles y Pink Floyd](/es/post/2026-02-10-attention-windows-beatles-floyd/) · [Cuando las letras cambian de idioma: un estudio de Aquamosh con embeddings](/es/post/2026-05-20-aquamosh-quadrilingual-anatomy/).*

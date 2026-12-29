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
readerGuide:
  summary: "¿Forman cuatro álbumes de los Beatles regiones distintas en una representación de sus letras? Este análisis combina modelado de tópicos, geometría de embeddings y grafos de canciones para examinar los límites entre álbumes y los cambios de vocabulario."
  scope: "Cuatro álbumes seleccionados y representaciones de letras que dependen del modelo. Las etiquetas de tópicos y la separación geométrica no son una explicación completa de la evolución musical ni de la intención de los artistas."
---

## Resumen

Este estudio sigue la evolución de las letras de los Beatles a lo largo de cuatro álbumes, **Rubber Soul (1965)**, **Revolver (1966)**, **Sgt. Pepper's Lonely Hearts Club Band (1967)** y **Abbey Road (1969)**, con un pipeline de modelado de tópicos asistido por LLM (BERTopic), una base de datos vectorial (OpenAI `text-embedding-3-large` indexado en ChromaDB), geometría de embeddings y teoría de grafos. El estudio le plantea una pregunta falsable a la **narrativa crítica canónica**, según la cual los Beatles pasaron por cuatro eras estilísticas discretas: comprueba si los álbumes ocupan territorios *separables* en el espacio semántico de las letras.

**Hallazgo central (basado en datos, falsable):** los cuatro álbumes son **detectables estadísticamente, pero inseparables en la práctica** en el espacio semántico de las letras. El silhouette de las etiquetas de álbum sobre los embeddings de canción es ≈ 0 (−0,011) y, aun así, está significativamente por encima de una distribución nula con etiquetas barajadas (μ nula = −0,024, p = 0,004 con 1.000 permutaciones); la modularidad de la partición por álbum en el grafo de similitud entre canciones es Q = 0,060, también por encima del azar (μ nula = −0,017, p = 0,007) pero casi cero en términos absolutos. Frente a eso, **la detección de comunidades de Louvain encuentra una estructura transversal real con Q = 0,348** que **no** respeta los límites entre álbumes (ARI entre comunidad y álbum = 0,090, NMI = 0,208; el 69 % de las aristas conecta canciones de álbumes distintos). La única señal monótona es **léxica**: agregada por álbum, la razón tipo-token (TTR) sube de 0,156 a 0,235 (r = +0,93 frente al orden de publicación) y la proporción de hápax, de 0,364 a 0,538 (r = +0,95). Pero es un **efecto de agregación**: al nivel de la canción (n = 58, OLS con control de longitud) la tendencia se disuelve (β_orden: p = 0,15 para los hápax, p = 0,88 para la TTR). La evolución es real, pero es **un solo registro semántico que se difunde poco a poco**, no una secuencia de eras temáticas separables.

---

## La versión corta

- **El modelado de tópicos por álbum** (BERTopic sobre un espacio de tópicos compartido, con embeddings de OpenAI y etiquetas de `gpt-4o-mini`) es el punto de entrada descriptivo, pero **la concentración temática no sigue una tendencia monótona** (*Sgt. Pepper's* es el álbum *más* diverso en tópicos; *Abbey Road*, el *más* concentrado). La evolución no vive en la mezcla de tópicos.
- **Base de datos vectorial + geometría de embeddings**: canciones convertidas en embeddings con `text-embedding-3-large` (3.072 dimensiones) e indexadas en ChromaDB. *Drive My Car*, la canción que abre el álbum más temprano, tiene sus vecinos más cercanos en álbumes *posteriores*. Pertenecer a un álbum no es lo que organiza el espacio.
- **Los álbumes son detectables, pero no separables**: silhouette ≈ 0 (p = 0,004), modularidad de la partición por álbum en el grafo Q = 0,06 (p = 0,007). Real, pero insignificante.
- **Teoría de grafos (la pieza central)**: una red de similitud entre canciones con comunidades de Louvain a Q = 0,35 que **atraviesan los álbumes** (ARI = 0,09). La estructura que existe es un gradiente *suave* entre lo temprano (*Rubber Soul* + *Revolver*) y lo tardío (*Sgt. Pepper's* + *Abbey Road*), y la mayoría de las aristas une canciones de álbumes distintos. Qué canciones funcionan como **puentes** depende del modelo de embeddings: *A Day in the Life* y *Got to Get You into My Life* encabezan la lista con el de OpenAI, pero no con los otros dos.
- **La diversificación léxica es real por álbum (r > 0,93), pero no por canción (p > 0,14)**: los álbumes posteriores *reutilizan menos palabras entre sus canciones*; es difusión, no enriquecimiento.
- **El arco**: *Sgt. Pepper's* es el único álbum con cohesión interna genuina (geometría de álbum conceptual); *Abbey Road* es el más fragmentado por dentro (el medley como retazos cosidos).

---

## Qué hace este post

Este análisis hace cuatro cosas. **Primero**, empieza donde pedía el encargo, el *modelado de tópicos por álbum* con **BERTopic**, y muestra con honestidad por qué, en un corpus tan pequeño, el modelado de tópicos es un punto de entrada descriptivo y no el método que sostiene el peso. **Segundo**, convierte cada canción y cada línea en un embedding con `text-embedding-3-large` de OpenAI, las indexa en una **base de datos vectorial** (ChromaDB) y mide la *geometría* de la evolución. **Tercero**, construye el **grafo de similitud entre canciones** y usa teoría de grafos (comunidades de Louvain, modularidad, betweenness) para preguntar si la estructura semántica respeta los límites entre álbumes (no los respeta). **Cuarto**, somete las dos afirmaciones que sostienen el argumento a **escrutinio estadístico**: regresiones por canción y pruebas de permutación, porque cuatro medias de álbum no pueden sostener una inferencia por sí solas.

El diseño es **confirmatorio, no exploratorio**: la hipótesis a prueba es la propia narrativa crítica heredada, y su afirmación central se traduce en una predicción geométrica especificada de antemano. El resultado tiene más matices, y es más honesto, de lo que habría sido repetir esa narrativa.

---

## Por qué importa

La historia heredada de los Beatles es la de una evolución espectacular: la introspección folk-rock de *Rubber Soul*, la experimentación de estudio de *Revolver*, la cima psicodélica y conceptual de *Sgt. Pepper's*, la síntesis madura de *Abbey Road*. Esa historia es cierta al nivel de la producción, los arreglos y la recepción cultural. La pregunta de este post es más estrecha y se puede poner a prueba: **¿aparece esa evolución en las letras, como estructura semántica que separa los álbumes?**

Esto importa más allá de los fans de los Beatles. Es una prueba limpia de lo que los embeddings distribucionales *pueden* y *no pueden* ver en un cuerpo de textos famoso por su evolución, la misma pregunta epistémica que recorre esta serie ([Beatles y Pink Floyd](/es/post/2026-02-10-attention-windows-beatles-floyd/); [Aquamosh](/es/post/2026-05-20-aquamosh-quadrilingual-anatomy/)). Si incluso la «evolución» canónica de los Beatles es, en el plano semántico de las letras, una difusión lenta dentro de un solo registro y no una marcha entre mundos separables, ese es un hallazgo de fondo tanto sobre la música como sobre el instrumento de medición.

---

## Diseño de la investigación: poner a prueba el canon, no salir a pescar una historia

La historia popular y crítica de los Beatles nos entrega una hipótesis fuerte y falsable que no tuve que inventar: que la banda pasó por cuatro eras estilísticas discretas (introspección folk-rock, experimento de estudio, psicodelia, síntesis madura) y que cada álbum es un mundo propio. Tomo esa **narrativa canónica como la hipótesis a prueba (H1)** y traduzco su afirmación central a la geometría: si las eras son discretas, los cuatro álbumes deben ocupar territorios *separables* en el espacio semántico de las letras, es decir, un silhouette positivo de las etiquetas de álbum, una estructura de comunidades alineada con los álbumes y una modularidad de la partición por álbum muy por encima del azar. Esas señales se fijan **antes** de la prueba, y cada una se contrasta con un nulo de permutación.

El análisis es, por tanto, **confirmatorio, no exploratorio**: intento falsar una afirmación pública preexistente contra la geometría de la información de las letras, no excavar en los datos en busca del patrón que por casualidad contengan. La forma fuerte de H1 queda **rechazada** (los álbumes son detectables estadísticamente, pero inseparables en la práctica) y solo sobrevive una forma residual débil. Una observación secundaria, que la tendencia léxica de los álbumes se disuelve por canción, es genuinamente **abductiva**; la señalo como tal en lugar de disfrazarla de predicción. Lo importante es distinguir las dos cosas: la afirmación principal es una falsación del canon, y el hilo abductivo queda marcado como lo que en realidad es, una coda que genera hipótesis.

---

## Metodología

### Recolección de datos

**Álbumes (en orden cronológico, la columna vertebral del arco):**

| Álbum | Año | Canciones | Líneas | Palabras |
|---|---|---|---|---|
| Rubber Soul | 1965 | 14 | 464 | 2.922 |
| Revolver | 1966 | 14 | 455 | 2.399 |
| Sgt. Pepper's Lonely Hearts Club Band | 1967 | 13 | 544 | 3.094 |
| Abbey Road | 1969 | 17 | 403 | 2.255 |
| **Total** | | **58** | **1.866** | **10.670** |

**Fuente:** la API de Genius, mediante la librería `lyricsgenius`. La búsqueda por álbum no es confiable con los Beatles: mezcla recopilatorios, sencillos y versiones en otros idiomas (`Sgt. Pepper's` volvió como una colección de 216 «pistas» que mezclaba canciones de *Abbey Road*, *Hey Jude* y *Komm, gib mir deine Hand*). Por eso descargo **canción por canción según las listas canónicas del Reino Unido**, lo que es completamente reproducible. Las letras se limpian de marcadores de sección (`[Chorus]`) y de ruido del CMS (`NNNEmbed`, «Contributors»).

### Embeddings + base de datos vectorial

La letra completa de cada canción y cada línea por separado se convierten en embeddings con **`text-embedding-3-large`** de OpenAI (3.072 dimensiones), se guardan en caché en disco, y los 58 vectores de canción se indexan en una colección persistente de **ChromaDB** con espacio coseno.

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

La base de datos vectorial da una primera pista de inmediato. Al consultar los vecinos más cercanos de *Drive My Car*, la canción que abre el álbum **más temprano**, devuelve canciones de álbumes **posteriores**:

```
Nearest neighbours of 'Drive My Car' (Rubber Soul):
   And Your Bird Can Sing      Revolver        cos_dist=0.421
   Got to Get You into My Life Revolver        cos_dist=0.438
   A Day in the Life           Sgt. Pepper's   cos_dist=0.449
```

Pertenecer a un álbum no es lo que organiza el espacio. El resto del post lo cuantifica.

> **Nota de ingeniería.** Con el NumPy 2.4 de este entorno, `numba` (y por lo tanto UMAP) no está disponible, así que BERTopic corre sobre un backend de **PCA + HDBSCAN** de scikit-learn y todas las proyecciones en 2D usan t-SNE/PCA de scikit-learn. Las etiquetas de los tópicos vienen de `gpt-4o-mini`, de OpenAI; Gemini aparece solo como modelo de embeddings, en la réplica de la §4.

---

## 1 · Modelado de tópicos por álbum (BERTopic): el punto de entrada descriptivo

Los álbumes son pequeños (~400–540 líneas), así que un HDBSCAN por álbum es inestable. Ajusto **un solo** modelo BERTopic sobre las 1.866 líneas con los embeddings de OpenAI ya calculados, un **vocabulario de tópicos compartido** en el que los álbumes se pueden comparar directamente, y luego leo la distribución de cada álbum sobre los tópicos compartidos. `gpt-4o-mini` etiqueta los tópicos de forma automática a partir de sus palabras principales y de líneas de ejemplo.

El paisaje de tópicos que resulta es legible: *Ambition and Heartbreak*, *Sgt. Pepper's Band*, *dreamlike imagery* (Lucy in the Sky), *yellow submarine*, *Doctor theme*, *Morning greetings* (Good Morning Good Morning). Las etiquetas son la conjetura de un modelo y merecen desconfianza: *violence and desperation* y *unity and togetherness* están hechas, ambas, solo de líneas de *Come Together*. En un corpus tan pequeño, ~57 % de las líneas cae en el grupo de atípicos de HDBSCAN y queda *fuera* del perfil por álbum. Eso no elimina el megatópico genérico: un tópico amplio, etiquetado *Ambition and Heartbreak*, reúne 303 de las 805 líneas agrupadas y es el tópico principal de los cuatro álbumes, con entre el 33 % y el 43 % de sus líneas agrupadas.

![Modelado de tópicos por álbum](/tidytuesday/2026-06-16-beatles-evolution/fig1_topic_profile.png)

**Concentración temática por álbum (entropía de tópicos normalizada sobre las líneas agrupadas):**

| Álbum | Tópicos presentes | Peso del tópico principal (el mismo en los cuatro) | Entropía de tópicos (0–1) |
|---|---|---|---|
| Rubber Soul | 14 | 0,346 | 0,795 |
| Revolver | 13 | 0,420 | 0,766 |
| **Sgt. Pepper's** | 17 | 0,330 | **0,822** (el más diverso) |
| **Abbey Road** | 19 | 0,429 | **0,719** (el más concentrado) |

**Hallazgo clave (NEGATIVO, e instructivo):** la concentración temática **no sigue una tendencia monótona** en el tiempo. Si la intuición de una «complejidad creciente» fuera un hecho de la distribución de tópicos, la entropía subiría hacia *Abbey Road*. En cambio, *Sgt. Pepper's* es el más *diverso* en tópicos y *Abbey Road* el más *concentrado*, esto último porque el 43 % de sus líneas agrupadas cae en ese único tópico amplio, repartido en 14 de sus canciones. **El modelado de tópicos nos dice que la evolución no vive en la mezcla de tópicos.** Además, aquí es un instrumento débil: con 13–17 canciones por álbum y la mayoría de las líneas sin asignar, no puede producir una trayectoria temática estable. Así que pasemos a la geometría.

---

## 2 · Geometría de embeddings: donde vive de verdad la evolución

Es mucho más robusta que el modelado de tópicos en este corpus. Por álbum, en orden cronológico, mido la cohesión interna (coseno medio entre pares de sus canciones), la dispersión (distancia al centroide), la pureza de álbum del vecino más cercano (NN), la deriva del centroide, la diversidad léxica y la repetición dentro de cada canción.

| Álbum | Cohesión interna | Pureza NN (k=1) | TTR | Proporción de hápax | Coseno entre líneas adyacentes |
|---|---|---|---|---|---|
| Rubber Soul | 0,459 | 0,500 | 0,156 | 0,364 | 0,359 |
| Revolver | 0,450 | 0,214 | 0,208 | 0,411 | 0,354 |
| Sgt. Pepper's | **0,481** | **0,615** | 0,231 | 0,531 | 0,335 |
| Abbey Road | **0,399** | **0,118** | 0,235 | 0,538 | **0,414** |

Dos cosas saltan a la vista.

**(a) La riqueza léxica sube de forma monótona, al nivel del álbum.** La razón tipo-token sube 0,156 → 0,208 → 0,231 → 0,235 (r de Pearson = **+0,93** frente al orden de publicación); la proporción de hápax (la parte de las palabras que se usa exactamente una vez) sube 0,364 → 0,411 → 0,531 → 0,538 (r = **+0,95**). Agregado por álbum, el vocabulario de los Beatles se vuelve cada vez más rico y menos repetitivo.

**(b) La cohesión del álbum *no* es monótona: es un pico de *Sgt. Pepper's*.** *Sgt. Pepper's* tiene la cohesión interna más alta (0,481) *y* la pureza de vecino más cercano más alta (0,615): sus canciones son vecinas más cercanas unas de otras mucho más de lo que daría el azar, **la geometría de un álbum conceptual**. *Abbey Road* tiene la pureza *más baja* (0,118): solo ~1 de cada 9 de sus canciones tiene su vecino más cercano en el mismo disco; es **el álbum más heterogéneo por dentro**, justo como debería ser un medley de fragmentos estilísticos.

![La diversificación léxica y su salvedad](/tidytuesday/2026-06-16-beatles-evolution/fig2_lexical_diversification.png)

El panel derecho de arriba es la salvedad honesta, que desarrollo en la §4: la fuerte tendencia léxica al nivel del álbum es un fenómeno de **agregación**.

### El mapa semántico: los álbumes se entremezclan

Al proyectar los 58 embeddings de canción en 2D (t-SNE, coseno) y llevar los centroides de los álbumes a una matriz de similitud:

![Mapa semántico y deriva de los centroides](/tidytuesday/2026-06-16-beatles-evolution/fig3_semantic_map.png)

Los álbumes **no ocupan territorios distintos**: los colores se intercalan. La matriz de similitud entre centroides muestra una deriva constante de ~0,10 por paso entre álbumes (Rubber Soul→Revolver 0,094, Revolver→Sgt. Pepper's 0,109, Sgt. Pepper's→Abbey Road 0,101), **sin aceleración**. Es revelador que los dos centroides de álbum más *distantes* sean **Rubber Soul ↔ Sgt. Pepper's (0,861)**, mientras que **Revolver ↔ Abbey Road (0,903)** están entre los *más cercanos*: la cronología no es el eje dominante. La deriva es real, pero es una difusión lenta y pareja.

---

## 3 · Teoría de grafos: la red de similitud entre canciones (la pieza central)

Construyo un grafo: nodos = 58 canciones, aristas = kNN de unión (k=5), peso de la arista = coseno. Dos canciones se unen cuando **cualquiera** de las dos está entre los cinco vecinos más cercanos de la otra; un grafo mutuo, que exige ambas condiciones, conservaría solo 59 de estas aristas. El grafo es conexo (una componente, densidad 0,14, 231 aristas). Después ejecuto la **detección de comunidades de Louvain** y comparo su modularidad con la de la partición por álbum.

```python
G = build_knn_graph(cosine_similarity(song_emb), songs, k=5)
comms = nx.community.louvain_communities(G, weight="weight", seed=42)
Q_comm  = nx.community.modularity(G, comms, weight="weight")              # 0.348
Q_album = nx.community.modularity(G, album_partition, weight="weight")    # 0.060
ari = adjusted_rand_score(album_labels, community_labels)                 # 0.090
```

| Partición | Modularidad Q | Interpretación |
|---|---|---|
| **Por álbum** (el disco) | **0,060** | casi ninguna estructura de comunidades según los álbumes |
| **Louvain** (semántica) | **0,348** | estructura de comunidades real y fuerte, pero no por álbum |

**Alineación de las comunidades con los álbumes:** ARI = 0,090, NMI = 0,208, casi independencia. Y **el 69 % de todas las aristas conecta canciones de álbumes distintos** (significativamente *por debajo* de la tasa de azar del 76 %, ver §4; hay, entonces, una leve atracción dentro del álbum, pero en el grafo dominan los enlaces entre álbumes).

![Las comunidades atraviesan los álbumes](/tidytuesday/2026-06-16-beatles-evolution/fig4_community_composition.png)

La composición de las comunidades revela la poca estructura que existe: un **gradiente suave entre lo temprano y lo tardío**, no límites entre álbumes. La comunidad 0 es sobre todo **Rubber Soul (8) + Revolver (5)**, con **cero** canciones de *Abbey Road*; la comunidad 2 es sobre todo **Sgt. Pepper's (7) + Abbey Road (8)**, con cero de *Rubber Soul*. El material más temprano y el más tardío se separan suavemente; los discos en sí, no.

### El grafo y sus puentes

![El grafo de similitud entre canciones de los Beatles](/tidytuesday/2026-06-16-beatles-evolution/fig5_song_graph.png)

> **Versión interactiva (la pieza central, al estilo de Jay Alammar):** [`beatles_song_graph.html`](/tidytuesday/2026-06-16-beatles-evolution/beatles_song_graph.html). Cada canción es un nodo sobre el que puedes pasar el cursor (título, álbum, comunidad, betweenness); el tamaño codifica su papel de puente; el color, la comunidad de Louvain.

Las **canciones puente** son las que tienen la centralidad de intermediación (betweenness) más alta. Este es el ranking con `text-embedding-3-large`; con los dos modelos de la §4 cambia:

| Canción | Álbum | Betweenness | Proporción de aristas hacia otros álbumes |
|---|---|---|---|
| **A Day in the Life** | Sgt. Pepper's | 0,262 | 0,62 |
| **Got to Get You into My Life** | Revolver | 0,253 | 0,78 |
| And Your Bird Can Sing | Revolver | 0,080 | 0,75 |
| Girl | Rubber Soul | 0,061 | 0,77 |
| With a Little Help from My Friends | Sgt. Pepper's | 0,054 | 0,64 |
| You Never Give Me Your Money | Abbey Road | 0,048 | 0,73 |

*A Day in the Life* y *Got to Get You into My Life* son las dos canciones que mantienen unida esta versión del grafo: cada una dirige la mayoría de sus conexiones a *otros* álbumes. Hay aquí una lectura musicológica agradable: *A Day in the Life* es en sí misma un collage de dos fragmentos sin relación (las estrofas de Lennon, como un noticiero, y la parte central de McCartney, «Woke up, fell out of bed»), y *Got to Get You into My Life* es un pastiche de soul y Motown que anuncia el eclecticismo posterior de la banda. En este grafo, las dos canciones más centrales son también dos de las más promiscuas en estilo. Eso es una lectura del ranking de un modelo, no una propiedad del catálogo.

### Los puentes, humanizados: una lectura del grafo de OpenAI

La betweenness no premia a una canción por tener muchos vecinos, sino por *estar entre mundos*, por quedar en los caminos más cortos que el resto del catálogo tiene que recorrer. Que las dos canciones con mayor betweenness sean *Got to Get You into My Life* (1966) y *A Day in the Life* (1967) es una coincidencia tentadora: las dos se dejan oír fácilmente como bisagras en el giro de la banda del pop de consumo al arte introspectivo. Lo que sigue es comentario musical sobre esa coincidencia. El grafo no la descubrió, y los otros dos modelos no la repiten.

***Got to Get You into My Life* es el puente hacia afuera.** McCartney disfraza de canción de amor una oda a la marihuana y la envuelve en metales de soul a lo Stax/Motown. Hace a la vez dos cosas que el grafo siente: conserva la **superficie léxica** del romance pop (y por eso se conecta con el cluster de *Rubber Soul*) y abre la puerta al **eclecticismo de géneros** y al **subtexto contracultural**. Como corresponde, el grafo la ubica en la comunidad más *mezclada* de todas, con canciones de *Rubber Soul*, *Revolver*, *Sgt. Pepper's* y *Abbey Road* juntas, y dirige el 78 % de sus aristas a otros álbumes. Es la articulación entre la banda que imita el pop estadounidense y la banda que empieza a citarlo y transformarlo.

***A Day in the Life* es el puente hacia adentro, y un puente por construcción.** La canción *es* estructuralmente un puente: las estrofas existenciales de Lennon, hechas de recortes de periódico («he blew his mind out in a car»; los cuatro mil agujeros), chocan con el fragmento doméstico de McCartney («Woke up, fell out of bed»), fundidos por un crescendo orquestal de 24 compases y el acorde final de piano. El *ready-made* y la *musique concrète* entran en el pop de masas. La canción más central en esta versión de la red es aquella cuya forma misma consiste en unir cosas sin relación.

Leídas juntas, las dos canciones sugieren una evolución del **cerebro colectivo** Lennon–McCartney: de componer *eyeball to eyeball*, frente a frente y con el gancho como meta, a ensamblar fragmentos de autores cada vez más independientes. *A Day in the Life* es la última gran colaboración verdadera (la canción de Lennon y el fragmento de McCartney, *fundidos* de verdad) y, al mismo tiempo, el primer manifiesto del método de collage que hacia 1968–70 (el *White Album*, el medley de *Abbey Road*) se endurece hasta volverse yuxtaposición. Ese es el momento en que la colaboración se convierte en *montaje*: el cerebro colectivo deja de pensar al unísono y empieza a editarse a sí mismo. La historia de las canciones apoya ese relato; la betweenness no lo mide.

*(Una salvedad que exige la prueba entre arquitecturas: el ranking de betweenness depende del modelo. Con `text-embedding-3-large` encabezan estas dos canciones. Con Gemini, las primeras son *For No One*, *Here, There and Everywhere* y *You Never Give Me Your Money*; con el modelo abierto, *You Never Give Me Your Money* queda primera y *Got to Get You into My Life* cuarta, mientras que *A Day in the Life* no llega a las cinco primeras en ninguno de los dos. *For No One* y *Here, There and Everywhere* son baladas, no collages, así que el patrón de canciones bisagra eclécticas tampoco sobrevive. Lo que sí se sostiene en los tres modelos es más modesto: entre el 68 % y el 73 % de las aristas une canciones de álbumes distintos.)*

---

## 4 · Robustez estadística

Cuatro medias de álbum no pueden sostener una inferencia. Pongo a prueba como corresponde las dos afirmaciones que sostienen el argumento.

### C1: ¿es real la diversificación léxica *por canción*?

La tendencia por álbum (r > 0,93) es espectacular, pero la TTR está sesgada por la longitud, y la agregación por álbum puede fabricar monotonía. Hago una regresión de la diversidad léxica por canción sobre el orden de publicación en las 58 canciones, con control de `log(tokens)`:

| Medida | β (orden de publicación) | p | 
|---|---|---|
| TTR ~ orden + log(tokens) | +0,002 | **0,88** (n.s.) |
| Proporción de hápax ~ orden + log(tokens) | +0,034 | **0,15** (n.s.) |

**La tendencia por canción no es significativa.** La fuerte señal al nivel del álbum es un **efecto de agregación**: los álbumes posteriores no están hechos de canciones más ricas una por una, sino que **reutilizan menos palabras *entre* sus canciones**. El vocabulario del álbum crece porque sus canciones se solapan menos entre sí, no porque alguna letra en particular se haya vuelto más sofisticada. Es el tipo de resultado que desaparece si solo miras el agregado, y es la comprobación de honestidad más importante del post.

### C2: ¿son separables los álbumes? (pruebas de permutación, 1.000 barajadas)

| Prueba | Observado | Nulo (etiquetas barajadas) | p | Veredicto |
|---|---|---|---|---|
| Silhouette de las etiquetas de álbum | −0,011 | −0,024 ± 0,005 | **0,004** | real, pero ≈ 0 |
| Modularidad Q de la partición por álbum | 0,060 | −0,017 ± 0,026 | **0,007** | real, pero ≈ 0 |
| Fracción de aristas entre álbumes | 0,688 | 0,761 ± 0,024 | (z = −3,0) | por debajo del azar |

![Pruebas de permutación](/tidytuesday/2026-06-16-beatles-evolution/fig6_permutation.png)

El veredicto es cuidadoso: **la identidad del álbum es detectable estadísticamente, pero insignificante en la práctica.** Las dos medidas de separabilidad quedan apenas por encima de sus nulos barajados (p < 0,01), y la fracción de aristas entre álbumes está significativamente *por debajo* del azar, así que *sí* hay una leve atracción gravitatoria de la pertenencia al álbum. Pero en la escala absoluta (silhouette ≈ 0, Q = 0,06 frente a una Q transversal de 0,35), esa atracción es un error de redondeo al lado de la estructura semántica de todo el catálogo. **Detectables, no separables.**

### Robustez entre arquitecturas

Una sola familia de embeddings es un único punto de fallo, así que repliqué las afirmaciones estructurales en otras dos arquitecturas: **`gemini-embedding-001`, de Google** (3.072 dimensiones), y **`all-mpnet-base-v2`** (un sentence-transformer abierto de 768 dimensiones, entrenado de forma contrastiva, con la cuarta parte del tamaño de los otros). Tres modelos de tres linajes de entrenamiento. Esta réplica usa 500 permutaciones en lugar de las 1.000 de la prueba anterior, y por eso su valor p para el mismo silhouette de OpenAI sale 0,006 y no 0,004: el valor observado es idéntico y solo cambian los sorteos aleatorios.

| Métrica | OpenAI `3-large` (3.072 d) | Google `gemini-embedding-001` (3.072 d) | `all-mpnet-base-v2` (768 d) |
|---|---|---|---|
| Silhouette (separabilidad de los álbumes) | −0,011 (p=0,006) | −0,016 (p=0,044) | −0,015 (p=0,008) |
| Modularidad Q de la partición por álbum | 0,060 | **0,013** | 0,066 |
| Modularidad Q de Louvain | 0,348 | 0,435 | 0,378 |
| ARI comunidad↔álbum | 0,090 | 0,028 | 0,057 |
| Fracción de aristas entre álbumes | 0,688 | 0,733 | 0,683 |
| Acuerdo con OpenAI (ρ de Spearman) | — | 0,665 | 0,613 |

Los hallazgos sobre los álbumes sobreviven en los tres; de hecho, **Gemini respalda la tesis con más fuerza que OpenAI**: ve todavía menos estructura de álbum (modularidad por álbum Q = 0,013, ARI = 0,028), todavía más conectividad entre álbumes (73 %) y una deriva de centroides casi plana (~0,022 por paso frente a los ~0,10 de OpenAI). Los dos modelos de frontera coinciden en la geometría de similitud **gruesa** (ρ de Spearman = 0,67 sobre todos los pares de canciones), pero divergen en el **detalle**: el ranking de puentes no es estable entre modelos. Cuatro canciones llegan a las cinco primeras en dos de los tres: *Girl* y *And Your Bird Can Sing* (OpenAI y Gemini), *Got to Get You into My Life* (OpenAI y el modelo abierto) y *You Never Give Me Your Money* (tercera en Gemini, primera en el modelo abierto). Ninguna lo logra en los tres, y *A Day in the Life* solo con OpenAI. Las afirmaciones que sostienen el argumento (inseparabilidad de los álbumes, estructura de comunidades transversal, modularidad por álbum casi nula) son invariantes a la arquitectura; la métrica más frágil, el ranking de betweenness, y la magnitud fina de la deriva dependen del modelo. Los hallazgos léxicos (TTR, hápax) se calculan a partir del texto crudo y son del todo independientes de la elección de embeddings.

*(Las etiquetas de los tópicos siguen siendo de `gpt-4o-mini`, de OpenAI: en el momento del análisis, el endpoint de chat de Gemini había superado su cuota gratuita, aunque su endpoint de embeddings estaba disponible.)*

---

## El instrumento y sus puntos ciegos

Antes de sintetizar, dos salvedades sobre el instrumento de medición. No son notas al pie: son parte constitutiva de cómo debe leerse el resultado.

### Los límites de la geometría de la información frente al subtexto del pop

Un silhouette de ≈ 0 no es lo mismo que decir «las letras no cambiaron». Es una afirmación sobre *qué capa del significado* puede ver el instrumento. `text-embedding-3-large` se entrena sobre la hipótesis distribucional, *conocerás una palabra por las compañías que frecuenta* (Firth, 1957), lo que lo convierte en un excelente detector del **registro** (el hecho general de que los cuatro álbumes hablan el mismo inglés del pop británico de los sesenta) y en un mal detector de la **pragmática** (lo que el letrista está *haciendo* con ese registro). El giro psicodélico de 1966–67 es casi por completo una intervención en la segunda capa, que es justo la que la geometría no puede resolver.

Tres de las maniobras características del período son invisibles por construcción para un modelo distribucional:

- **Ironía / doble referencia.** *Got to Get You into My Life*, uno de los dos puentes del grafo de OpenAI, lleva la superficie léxica de una canción de amor mientras su referente real es la marihuana. El embedding la ubica, correctamente *para su sentido*, entre canciones de amor (sus vecinas más cercanas son *Here, There and Everywhere*, *In My Life* e *If I Needed Someone*) y es, por lo tanto, estructuralmente incapaz de registrar el giro semántico. Es la distinción de Frege entre *Sinn* y *Bedeutung*: el modelo captura el modo de presentación, no la cosa oculta que se presenta.
- **Sinsentido deliberado.** El caso más claro está fuera de este corpus: Lennon escribió *I Am the Walrus* (1967, que no está en *Sgt. Pepper's* ni en los otros tres álbumes) en parte para derrotar a los críticos que diseccionaban sus letras. Es lenguaje diseñado para llevar *sentido* (cadencia, asociación sonora) sin una referencia estable, y un modelo de coocurrencia no tiene representación para la *ausencia intencional de referente*. Yo esperaría que codificara el resultado como vocabulario inusual dentro del mismo registro, no como la ruptura de paradigma que fue; no calculé el embedding de esa canción.
- **Collage de texto encontrado.** *Being for the Benefit of Mr. Kite!* está tomada casi palabra por palabra de un cartel de circo de 1843; las estrofas de *A Day in the Life* son recortes de periódico. La innovación no es léxica sino **arquitectónica** (el procedimiento del *ready-made*), y la arquitectura es precisamente lo que descarta un único vector con pooling.

El punto ciego más profundo es que las *mismas palabras* cambian de oficio. «I read the news today» puede informar de un hecho o abrir un collage; la cadena es la misma, así que su vector por sí solo es el mismo, haga el trabajo que haga. El modelo informa con fidelidad de la estabilidad del **léxico** y sigue ciego a la transformación de la **arquitectura del significado**. La réplica entre arquitecturas lo vuelve concreto: OpenAI y Gemini coinciden en la geometría gruesa (ρ de Spearman = 0,67) pero discrepan en la estructura fina; ambos ven el registro compartido y ninguno ve el subtexto. Cuando la geometría dice «un solo registro que se difunde poco a poco», es precisa sobre la única capa que la vanguardia dejó intacta, y guarda silencio sobre la capa que hizo estallar.

### La ilusión de continuidad: la compresión vectorial frente a la ruptura del contexto histórico

Este análisis supone que la proximidad vectorial sigue la continuidad temática. Ese supuesto esconde un mecanismo que vale la pena hacer explícito, porque introduce en el propio instrumento un sesgo *hacia* la continuidad.

`text-embedding-3-large` devuelve un **único** vector de 3.072 dimensiones por entrada: reúne en un solo punto las activaciones contextuales de todos los tokens. En una letra de 200 palabras, ese promedio borra la fricción interna: cambios de métrica, quiebres de registro, yuxtaposición. *Happiness Is a Warm Gun* (del *White Album*, así que no está entre las 58 canciones medidas aquí) es el caso límite: tres fragmentos sin relación, soldados a través de compases cambiantes. Un vector con pooling comprimiría esa colisión deliberada en un punto liso, *intermedio*, que no corresponde a ninguna de las tres secciones; la ruptura se desvanecería en la media. Dentro del corpus, el medley de *Abbey Road*, leído como fragmentos, corre la misma suerte: la fricción *es* la obra, y el pooling la disuelve.

Esta compresión es **asimétrica** en la longitud. El centroide de un álbum promedia 13–17 vectores de canción que ya son promedios, y lo tira todo hacia la media del corpus. Por eso, cuando la separabilidad de los álbumes se derrumba a ≈ 0, la lectura honesta no es «los álbumes son idénticos» sino **«el doble promedio (token → canción → álbum) aplana las rupturas hasta que solo sobrevive el registro compartido»**. La continuidad es en parte un artefacto del operador de agregación.

También hay una brecha entre dos tipos de memoria. El vector codifica estadísticas de coocurrencia **estáticas y panhistóricas** aprendidas en el entrenamiento, no la **memoria cultural de los sesenta**: la jerga contracultural («turn off your mind»), el sinsentido usado como táctica para despistar a los críticos, los códigos privados de la banda. Para el modelo, «Lucy in the sky with diamonds» es imaginería onírica genérica, sin acceso a la lectura del LSD, al dibujo de Julian Lennon ni a la *Alicia* de Carroll. Como su memoria es el inglés agregado de la web, lo que en 1967 fue una **ruptura de paradigma** (importar el inconsciente, el ready-made, la ironía como método) se lee como **variación léxica dentro de un registro estable**. El modelo no se equivoca sobre lo que mide. Quien analiza se equivocaría si confundiera la *ausencia de una señal de ruptura* con la *ausencia de ruptura*.

---

## Discusión: el arco

Junta las piezas y el arco de la evolución no es el que aparece en las portadas de los álbumes.

1. **No hay una secuencia de mundos separables en las letras.** En el espacio de embeddings, los cuatro álbumes se intercalan; la identidad del álbum no explica casi nada de la geometría (silhouette ≈ 0; Q_álbum = 0,06). La estructura dominante, Louvain con Q = 0,35, atraviesa sin más los límites entre álbumes.

2. **Lo que cambia es una difusión lenta y pareja dentro de un solo registro.** Los centroides derivan ~0,10 por paso sin aceleración; el par más distante no es adyacente (*Rubber Soul* ↔ *Sgt. Pepper's*). En lo léxico, los álbumes se diversifican (r > 0,93), pero como efecto de agregación (canciones que comparten menos palabras), no como enriquecimiento por canción (p > 0,14).

3. **La única identidad genuina al nivel del álbum es la de *Sgt. Pepper's*, como cohesión interna y no como distinción externa.** Tiene la cohesión interna y la pureza de vecino más cercano más altas: la geometría medible de un álbum conceptual cuyas canciones se refieren unas a otras. *Abbey Road*, en cambio, es el disco más fragmentado por dentro: el medley como un tejido literal de retazos semánticos, la pureza NN más baja del catálogo.

4. **Las conexiones cruzan los álbumes; las canciones puente dependen del modelo.** En las tres arquitecturas, entre el 68 % y el 73 % de las aristas une canciones de álbumes distintos. *A Day in the Life* y *Got to Get You into My Life* tienen la betweenness más alta solo con `text-embedding-3-large`; los otros dos modelos ponen primero otras canciones.

### La difusión léxica como huella de una coautoría que se disuelve

La tendencia léxica al nivel del álbum (r > 0,93) y su derrumbe por canción (p > 0,14) solo son paradójicos hasta que los lees juntos. El vocabulario agregado de un álbum solo puede crecer, sin que ninguna canción se enriquezca, si las canciones **comparten cada vez menos palabras entre sí**. En *Sgt. Pepper's*, más de la mitad de los *tipos* de palabra del álbum son hápax, usados exactamente una vez en todo el disco. Cada canción trae su propio léxico y apenas lo recircula con sus vecinas.

Esa es la huella cuantitativa de un cambio en el *proceso de escritura*, no en el vocabulario de ningún autor. Hasta mediados de los sesenta, Lennon y McCartney componían *eyeball to eyeball*, en una habitación, terminando cada uno los versos del otro, y ese método recircula el lenguaje: las mismas palabras, fórmulas y rimas migran de canción en canción porque salen en tiempo real de un mismo banco mental. La firma léxica es una reutilización alta entre canciones, pocos hápax y una TTR baja por álbum: el régimen de *Rubber Soul* y, ya desvaneciéndose, de *Revolver*. Después de que la banda dejó las giras en 1966, y de forma decisiva después de la India en 1968, el método se invirtió: cada autor escribía **por separado** y traía piezas terminadas que los demás grababan detrás de él como músicos de sesión. El banco de palabras compartido se fragmentó en bancos privados; cada canción importaba el vocabulario de su autor sin recircularlo: muchos hápax, TTR alta por álbum y **ni una sola letra más rica por sí misma**.

Su punto final está dentro del corpus. El medley de *Abbey Road* es literalmente un tejido de fragmentos sin relación, de autores distintos (los retazos de Lennon *Mean Mr. Mustard* / *Polythene Pam*, el descarte de McCartney *Her Majesty*), ensamblados en una suite, y *Abbey Road* es, en los datos, el álbum con la **pureza de vecino más cercano más baja** (0,118): sus canciones son las que menos se parecen entre sí en todo el catálogo. El disco como organismo se ha vuelto el disco como antología.

Por eso la métrica mide **fragmentación, no enriquecimiento**. Un estadístico de vocabulario agregado por álbum no puede, por sí sola, distinguir «un autor que madura» de «varios autores que dejaron de mezclarse»; pero cruzarlo con el nivel de la canción sí puede, y lo hace: el efecto vive en el agregado y se desvanece en la unidad. Lo que cambió no fue la riqueza de los Beatles, sino la **topología social de su escritura**. La tasa creciente de hápax es la firma de un léxico colectivo que se astilla en léxicos privados. Las palabras dejaron de circular porque la colaboración también dejó de hacerlo. (El divorcio creativo completo, el de las sesiones en estudios separados, pertenece a 1968, justo fuera de estos cuatro álbumes; los datos no le ponen fecha exacta a la ruptura, trazan la trayectoria cuyo punto final visible aquí es *Abbey Road*.)

Esto concuerda con la lección recurrente de la serie. Los embeddings distribucionales ven la **superficie y la estructura** con gran fidelidad (señalan de inmediato la autosimilitud de *Sgt. Pepper's* y la fragmentación de *Abbey Road*), pero leen las letras de los Beatles como **una sola habla compartida**, el mismo registro de amor, anhelo, personajes y dicción del pop inglés, dentro del cual todo lo demás es una deriva lenta. La famosa «evolución» es, de manera abrumadora, cuestión de *producción, arreglos y sonido*, dimensiones para las que un análisis hecho solo con letras es estructuralmente ciego (una continuación multimodal, con embeddings de audio junto a los de texto, es el siguiente paso natural).

---

## Limitaciones

1. **Solo letras.** La evolución de los Beatles es más espectacular en los arreglos, la producción y la armonía, y nada de eso lo ve un embedding de texto. Que los álbumes sean casi inseparables *en sus letras* no dice nada sobre si son separables *en su sonido*.
2. **Corpus pequeño.** 58 canciones / 1.866 líneas son muy pocas para modelos de tópicos estables por álbum; lo mitigué con un espacio de tópicos compartido y me apoyo en la geometría y las pruebas de permutación para la inferencia.
3. **Tres modelos de embeddings, un análisis principal.** Las afirmaciones estructurales se replicaron en Gemini y en un modelo abierto (§4), y se sostienen. Las figuras, la composición de las comunidades y la geometría por álbum de la §2 y la §3 siguen viniendo solo de `text-embedding-3-large`, y tres modelos no son una muestra de todas las arquitecturas.
4. **Alcance de las listas canónicas.** Usé las listas de canciones de los álbumes del Reino Unido; las variantes mono/estéreo y las ediciones de lujo quedaron excluidas por diseño.
5. **La betweenness en un grafo kNN** es sensible a k. Con `text-embedding-3-large`, *A Day in the Life* y *Got to Get You into My Life* son las dos primeras para todo k de 3 a 8 (intercambian lugares en k = 4), pero los puestos inferiores y los valores absolutos se mueven.

---

## Conclusión

Cuando les pido a los datos un mapa de cómo evolucionan las letras de los Beatles a lo largo de *Rubber Soul*, *Revolver*, *Sgt. Pepper's* y *Abbey Road*, rechazan la historia ordenada. Los álbumes son **detectables, pero no separables**: una señal de álbum real y casi nula (silhouette y modularidad, ambos con p < 0,01 y ambos ≈ 0) yace bajo una estructura semántica de comunidades mucho más fuerte que ignora por completo los límites entre álbumes (Q = 0,35, ARI = 0,09, 69 % de aristas entre álbumes). La evolución de las letras es **un solo registro que se difunde poco a poco**: el vocabulario se reparte entre las canciones (r > 0,93 por álbum, pero n.s. por canción), los centroides derivan de forma pareja, *Sgt. Pepper's* es el único álbum cuyas canciones tienen verdadera cohesión y *Abbey Road* es el que se fragmenta a propósito. La mayoría de las conexiones cruza de un álbum a otro, pero ninguna canción mantiene unido el catálogo por sí sola: cuáles funcionan como puentes cambia con el modelo de embeddings.

La evolución es real. Solo que no está donde las portadas de los álbumes nos dicen que miremos.

---

*Anteriores en la serie: [El umbral pone el número: similitud entre embeddings en los Beatles y Pink Floyd](/es/post/2026-02-10-attention-windows-beatles-floyd/) · [Cuando las letras cambian de idioma: un estudio de Aquamosh con embeddings](/es/post/2026-05-20-aquamosh-quadrilingual-anatomy/).*

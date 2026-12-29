---
math: true
author: Carlos Daniel Jiménez
date: 2026-01-07
title: "Novelas navideñas en el espacio de los embeddings: un mapa que dice dónde leer"
description: "Una exploración de novelas navideñas con embeddings, PCA y t-SNE: los grupos más claros vienen de los libros y los autores, no de los temas, y el mayor parecido entre autores resulta ser publicidad editorial."
categories: ["Literary Analysis", "LLMs"]
tags: ["llms", "nlp", "literary-analysis", "semantic-mapping"]
series:
  - NLP
  - LLMs
  - Embeddings
readerGuide:
  summary: "¿Cómo podría ayudar una representación vectorial a examinar el desarrollo de una historia? Esta exploración combina preparación de texto, proyecciones semánticas y mapas narrativos para proponer lecturas de novelas navideñas."
  scope: "Análisis literario exploratorio. La distancia geométrica y la varianza proyectada necesitan interpretación; no son mediciones directas de la emoción ni de la trama."
---



## Objetivo del post

- Proceso de limpieza de datos y análisis preliminar
- Seguir cómo se mueve un texto a lo largo de su extensión, con un PCA sobre embeddings
- Encontrar qué fragmentos de autores distintos se parecen más, y qué significa ese parecido



## Intención

Entender el comportamiento de una historia al nivel de su varianza es un reto del que se ocupa la ingeniería de la atención. Por eso, usar métodos menos conocidos, como el **arco narrativo vectorial** combinado con un **mapa literario**, es una ruta interesante para abordar problemas cada vez más comunes.

Los problemas que resuelve esta dupla van desde definir categorías más precisas en las preferencias de los usuarios (por ejemplo, *rock bohemio* o *terror psicológico lento*) y entender su huella digital emocional, hasta detectar plagio por inspiración, como en el caso de Coldplay contra Joe Satriani por la canción «Viva la Vida», donde los grafos pueden señalar pares que vale la pena comparar. El veredicto sigue siendo de quien los lee o los escucha.

En general, esta técnica se discute y se divulga poco por su enfoque híbrido, ya que exige rigor estadístico para verificar la pureza de los clusters con los que se construyen los mapas t-SNE en el contexto de los embeddings.



## La geometría del significado

El significado puede representarse como una ubicación física en un espacio multidimensional si transformamos fragmentos de texto en **embeddings**.

### Las matemáticas

Si $w$ es nuestro texto, la función de embedding $f$ lo transforma en un vector $v$:

$$v = f(w) \in \mathbb{R}^d$$

Donde $d$ es la dimensión del modelo (en el caso de `text-embedding-004`, $d=768$).

Los embeddings tienen propiedades algebraicas. Si el modelo es bueno, la operación matemática:

$$\text{Vector}(\text{Rey}) - \text{Vector}(\text{Hombre}) + \text{Vector}(\text{Mujer}) \approx \text{Vector}(\text{Reina})$$

Este es el ejemplo clásico de word2vec: sugiere que algunas relaciones (género, jerarquía) pueden aparecer como **direcciones** en el espacio. Es una aproximación, no una ley, y aquí no la pongo a prueba.

Estos significados tienen propiedades interesantes, de modo que al usar una medida de similitud:

### La fórmula

Dados dos vectores de texto $A$ y $B$, su similitud es:

$$\text{similitud}(A, B) = \cos(\theta) = \frac{A \cdot B}{\|A\| \|B\|} = \frac{\sum_{i=1}^{n} A_i B_i}{\sqrt{\sum_{i=1}^{n} A_i^2} \sqrt{\sum_{i=1}^{n} B_i^2}}$$

Obtenemos:

- Si el resultado es **1**: apuntan en la misma dirección, son gemelos semánticos para el modelo
- Si es **0**: son ortogonales (sin relación)
- Si es **-1**: apuntan en direcciones opuestas. Eso no equivale a significados opuestos: los antónimos como *caliente* y *frío* suelen quedar cerca, porque aparecen en contextos parecidos

Hasta aquí hemos mencionado algunos conceptos clásicos de la teoría de NLP y LLMs. Ahora viene la parte interesante: analizar la influencia gramatical en una red. Los grafos semánticos sirven para transformar una serie de documentos o textos en fragmentos que describen aristas capaces de evaluar la similitud semántica, y de ahí resulta qué textos son vecinos. Una arista dice que dos fragmentos se parecen; no dice que uno haya influido en el otro:

$$E_{ij} = \begin{cases} \text{similitud}(V_i, V_j) & \text{si similitud}(V_i, V_j) > \text{umbral} \\ 0 & \text{si similitud}(V_i, V_j) \leq \text{umbral} \end{cases}$$



## La teoría de Vonnegut

En 1981, Kurt Vonnegut propuso una idea central sobre las obras literarias: aunque cada historia es única, los patrones emocionales son reconocibles (en un eje Y, que llamaremos **posición semántica**) y repetitivos (en un eje X, que llamaremos **tiempo narrativo**). Vonnegut dibujaba en ese eje Y la buena y la mala fortuna. Aquí lo reemplazo por una posición calculada a partir de embeddings, y es una sustitución importante: el eje calculado no sabe qué es la fortuna. Algunos de los patrones que encontró con esta teoría son:

- **«Hombre en un hoyo»**: el protagonista empieza bien, cae en problemas y luego sale de ellos
- **«Chico conoce chica»**: empieza normal, mejora con el encuentro romántico, cae con la separación y vuelve a subir con el reencuentro
- **«De mal en peor»**: empieza mal y termina peor, como en las obras de Kafka
- **«Cenicienta»**: sube, cae y luego sube todavía más alto; es la historia arquetípica

Ahora bien, lo que nos llama la atención es cómo esto complementa el **arco narrativo**, en el que los eventos se mapean según la emoción.

Para que lo anterior tenga sentido, desarrollemos el siguiente ejercicio, basado en un **tidytuesday** propuesto por la comunidad de R.



## Implementación

### Carga de librerías

Empecemos por cargar las librerías que usaremos en el ejercicio y por definir algunos estándares de visualización de datos:

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_similarity
import os
import google.generativeai as genai
import warnings
warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")
plt.rcParams['figure.dpi'] = 100
plt.rcParams['font.size'] = 10

genai.configure(api_key=os.environ['GEMINI_API_KEY'])
```

Una advertencia antes de seguir: ejecuté esto en enero de 2026. `text-embedding-004` ya no aparece entre los modelos que lista Google, así que para repetir el ejercicio tendrás que cambiar de modelo, y los números cambiarán con él. Todas las salidas de este post vienen de la ejecución original.

### Carga de datos y feature engineering

A continuación cargamos las bases de datos, aplicamos el tratamiento de feature engineering, una limpieza mínima y, por último, la concatenación:

```python
BASE = ('https://raw.githubusercontent.com/rfordatascience/tidytuesday/'
        'main/data/2025/2025-12-30/')
christmas_novel_authors = pd.read_csv(BASE + 'christmas_novel_authors.csv')
christmas_novel_text = pd.read_csv(BASE + 'christmas_novel_text.csv')
christmas_novels = pd.read_csv(BASE + 'christmas_novels.csv')

christmas_novel_text['text'] = christmas_novel_text['text'].replace(r'^\s*$', np.nan, regex=True)

full_dataset = christmas_novels\
    .merge(christmas_novel_text, left_on='gutenberg_id', 
           right_on='gutenberg_id')\
    .dropna(subset=['text'])\
    .reset_index(drop=True)\
    .merge(christmas_novel_authors,
           left_on='gutenberg_author_id', 
           right_on='gutenberg_author_id', 
           how='left').reset_index(drop=True)
 
full_dataset['birthdate'] = full_dataset['birthdate'].astype('Int64')
full_dataset['deathdate'] = full_dataset['deathdate'].astype('Int64')
full_dataset['author_age_at_death'] = full_dataset['deathdate'] - full_dataset['birthdate']
```

### Limpieza del texto

Para la limpieza del texto aplicamos una función construida con expresiones regulares, así:

```python
def clean_gutenberg_keep_punctuation(text):
    text = re.sub(r'\[illustration:.*?\]', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\[transcriber\'?s? note:.*?\]', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\[.*?\]', '', text)
    text = re.sub(r'-{3,}', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'_', ' ', text)
    text = re.sub(r'<.*?>', ' ', text)
    text = re.sub(r'"', ' ', text)
    text = re.sub(r'\* \* \* \* \*', ' ', text)
    return text.strip()
```

Fíjate en que esto es muy específico de los textos que tenemos entre manos. Al concatenar, ayudará a evitar que entre ruido en los textos y nos permitirá trabajar con embeddings más puros.

```python
grp_novel_text = (
    full_dataset
    .assign(text=full_dataset['text'].fillna('').astype(str))
    .groupby(['gutenberg_id','title','author','author_age_at_death'])['text']
    .apply(lambda x: ' '.join(s.strip() for s in x if s.strip()))
    .reset_index()
)

grp_novel_text['text'] = grp_novel_text['text'].apply(clean_gutenberg_keep_punctuation)
grp_novel_text['text'] = grp_novel_text['text'].str.replace(r'\s+', ' ', regex=True).str.lower().str.strip()
grp_novel_text['word_count'] = grp_novel_text['text'].apply(lambda x: len(x.split()))
grp_novel_text
```

Estas son las primeras filas:

![Primeras 11 filas de la tabla limpia, con id, título, autor, edad del autor al morir, texto y número de palabras: A Christmas Carol tiene 28.546 palabras y The Christmas Books of Mr. M.A. Titmarsh tiene 71.611](/tidytuesday/img1.png)

La tabla tiene 39 filas, pero no 39 novelas distintas. *Rosemary* y *Angel Unawares* aparecen dos veces porque tienen dos autores, y *A Christmas Carol* viene en dos ediciones diferentes. Tenlo presente: va a importar cuando miremos el mapa.

La intención de calcular la edad de los autores al morir era buscar alguna correlación entre la extensión de la narración y la edad (hay un estudio de Rablen y Oswald que sugiere que los ganadores del Premio Nobel viven un poco más que los nominados):

```python
grp_novel_text[['author_age_at_death','word_count']].corr()
```

```
                     author_age_at_death  word_count
author_age_at_death             1.000000   -0.070052
word_count                     -0.070052    1.000000
```

Con una correlación de −0,07 y tan pocos autores, no hay señal de una relación.



## Creación de embeddings

Ya tenemos una base de datos estructurada, a la que quiero añadir un paso más: agregar o transformar el texto en embeddings. En este caso trabajaré con `models/text-embedding-004`. Como los modelos tienen un límite de cuánto texto leen de una vez, dividiré cada novela en bloques de 3.000 caracteres, lo que además me permite seguir cómo se mueve una historia de un bloque al siguiente.

Sin caer en romanticismos, elegí este modelo de embeddings por las siguientes razones:

**i) Elasticidad dimensional**: estos modelos se entrenan para que las primeras dimensiones del vector concentren la información más útil, y puedes acortarlo sin perderlo todo (también se les conoce como **embeddings «Matryoshka»**).

**ii)** Como usaré grafos para buscar la idea o el segmento de texto que mejor describe el cluster de documentos, quería un modelo con buenos resultados en tareas de similitud semántica, como las que mide el benchmark **MTEB**.

```python
def get_embedding_safe(text):
    try:
        result = genai.embed_content(
            model="models/text-embedding-004",
            content=text
        )
        return result['embedding']
    except:
        return None
 
def split_text(text, chunk_size=3000, overlap=100):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start += (chunk_size - overlap) 
    return chunks

all_chunks = []
print("Processing books...")
for index, row in grp_novel_text.iterrows():
    book_chunks = split_text(row['text'])
    for i, chunk in enumerate(book_chunks):
        all_chunks.append({
            'book_title': row['title'],
            'author': row['author'],
            'chunk_id': i,
            'text_chunk': chunk
        })

df_chunks = pd.DataFrame(all_chunks)
print(f"Done! From {len(grp_novel_text)} books we created {len(df_chunks)} analyzable fragments.")

df_chunks['embedding'] = df_chunks['text_chunk'].apply(get_embedding_safe)
df_chunks
```

```
Processing books...
Done! From 39 books we created 1867 analyzable fragments.
```

![Tabla con una fila por fragmento: título, autor, número de fragmento, texto y los primeros valores de su embedding, empezando por A Christmas Carol](/tidytuesday/img2.png)

## En busca de los clusters óptimos

Ahora viene una parte importante: después de tener los embeddings, toca buscar su significado. La idea general es descubrir qué existe en esta taxonomía de textos y significados. Recuerda que los embeddings son mapas de conceptos donde el movimiento significa algo, y es aquí donde su geometría cobra sentido.

Planteemos una hipótesis sobre la novela navideña: abarca géneros que van del terror a la representación religiosa de la unidad. Al fragmentar el texto y conservar cierta memoria elástica dentro de los chunks, podríamos encontrar momentos, y cada momento podría obedecer a un subgénero. Veamos si los vectores están de acuerdo:

```python
matrix = np.vstack(df_chunks['embedding'].values)
inertia = []
silhouette_scores = []
K_range = range(2, 13)

for k in K_range:
    kmeans = KMeans(n_clusters=k, 
                    random_state=42, 
                    n_init=10)
    kmeans.fit(matrix)
    
    inertia.append(kmeans.inertia_)
    score = silhouette_score(matrix, kmeans.labels_)
    silhouette_scores.append(score)

fig, ax1 = plt.subplots(figsize=(10, 5))

color = 'tab:red'
ax1.set_xlabel('Number of Clusters (k)')
ax1.set_ylabel('Inertia (Lower is better)', color=color)
ax1.plot(K_range, inertia, marker='o', color=color)
ax1.tick_params(axis='y', labelcolor=color)

ax2 = ax1.twinx() 
color = 'tab:blue'
ax2.set_ylabel('Silhouette Score (Higher is better)', color=color)
ax2.plot(K_range, silhouette_scores, marker='x', color=color)
ax2.tick_params(axis='y', labelcolor=color)

plt.title('Analysis to find optimal K: Elbow vs Silhouette')
plt.grid(True)
plt.show()
```

![Inercia y silhouette para k de 2 a 12, con rótulos en español: la inercia baja sin un codo claro, y el silhouette va de 0,027 en k=2 a un mínimo de 0,019 en k=3 y sube hasta 0,057 en k=12](/img/literary-mapping/clusters-elbow-silhouette.png)

La respuesta es menos ordenada que la hipótesis. La inercia baja sin un codo claro, y el silhouette nunca pasa de 0,057 en una escala que llega hasta 1. En otras palabras, **no hay grupos bien separados**: los fragmentos forman un continuo. Dentro de eso, k=12 obtiene el puntaje más alto y k=3 el más bajo, así que los datos tampoco están pidiendo 4 clusters.

Usaré `k=4` de todos modos, sabiendo que es una decisión mía y no un hallazgo: cuatro grupos son lo bastante pocos para leerlos uno por uno y ver qué contiene cada uno. El mapa sale de un t-SNE, que intenta mantener cerca los fragmentos parecidos:

## Cartografía literaria con t-SNE

```python
K_OPTIMO = 4  # An editorial choice, not the optimum

kmeans_final = KMeans(n_clusters=K_OPTIMO, random_state=42, n_init=10)
df_chunks['cluster'] = kmeans_final.fit_predict(matrix)


print("Running t-SNE for dimensionality reduction...")
tsne = TSNE(n_components=2, random_state=42, perplexity=30, init='random')
proyeccion_2d = tsne.fit_transform(matrix)

df_chunks['x'] = proyeccion_2d[:, 0]
df_chunks['y'] = proyeccion_2d[:, 1]

plt.figure(figsize=(12, 8))
scatter = plt.scatter(df_chunks['x'], df_chunks['y'], 
                     c=df_chunks['cluster'], cmap='viridis', alpha=0.6, s=10)
plt.colorbar(scatter, label='Cluster ID')

for i in range(0, len(df_chunks), 100): 
    plt.text(df_chunks['x'].iloc[i], df_chunks['y'].iloc[i], 
             df_chunks['book_title'].iloc[i][:15], fontsize=8, alpha=0.7)

plt.title(f'Semantic Map of Books (t-SNE with {K_OPTIMO} clusters)')
plt.xlabel('t-SNE Dimension 1')
plt.ylabel('t-SNE Dimension 2')
plt.show()
```

![Mapa t-SNE de los 1.867 fragmentos coloreados por cluster, con rótulos en español: el cluster 3 forma una isla con las etiquetas de A Christmas Carol, el cluster 1 agrupa a Rosemary y Angel Unawares, entre otros, y los clusters 0 y 2 se reparten en muchas islas](/img/literary-mapping/tsne-four-clusters.png)

Para saber qué hay en cada grupo, imprimí tres fragmentos al azar por cluster:

```python
for k in range(K_OPTIMO):
    print(f"\n--- CLUSTER {k} ---")
    samples = df_chunks[df_chunks['cluster'] == k].sample(3)
    for text in samples['text_chunk']:
        print(f"- {text[:150]}...")
```

```
--- CLUSTER 0 ---
- n. in his own house it had always remained a mute tragedy: each of the two who bore the yoke of it made no willing sign; each turned toward their worl...
- life for evermore; the floor was swept and watered, the lamps were trimmed, fuel was heaped upon the fire; and the warehouse was as snug, and warm, an...
- y. i told her—” “i don’t want to hear your infernal lies.” “but it might be convenient for you to know. i told her,” mcvay chuckled, “that i was emplo...

--- CLUSTER 1 ---
- r away. you mustn't try to hide your feelings from me, dear, the man you mustn't try to hide your feelings from me, dear, the man said. troubles will ...
- s going to be! there never had been one like it before, in the history of the world; but--the best of it was--there was before, in the history of the ...
-  in the sheltered rose-garden of the palace. but with the early nights of january a sudden frost seized the town in its icy grip, and, almost before w...

--- CLUSTER 2 ---
- success of the work at home, and that the cause of home missions is the cause of our country also; for that cause we would labor and give as both patr...
- ured? not all dishonoured, for within it is its own vitality which nothing can dishonour. through all the curious variations which it receives at our ...
- d mary chavah, aloud. ... he could come alone with a tag all right and i could send his things by freight. he ain't got much. you couldn't help but li...

--- CLUSTER 3 ---
- wards the door; and he, nothing loath to go, accompanied her. a terrible voice in the hall cried, bring down master scrooge's box, there! and in the h...
- nd seeing that it looked upon him with a face in which in some strange way there were fragments of all the faces it had shown him, wrestled with it. l...
- hould like to have given him something: that's all. the ghost smiled thoughtfully, and waved its hand: saying as it did so, let us see another christm...
```

Dan ganas de bautizar cada territorio, y la primera vez lo hice: el continente de lo sobrenatural, el valle de lágrimas, la colina del deber, el jardín del romance. Pero tres fragmentos al azar no sostienen un nombre, y el mapa sugiere algo más mundano:

- **El cluster 3** es, ante todo, *A Christmas Carol*. Los fantasmas están ahí, pero también está el hecho de que el corpus tiene la misma novela en dos ediciones. Un texto que aparece dos veces arma su propia isla.
- **El cluster 1** incluye *Rosemary* y *Angel Unawares*, dos libros de la misma pareja de autores que además aparecen dos veces cada uno.
- **Los clusters 0 y 2** reúnen todo lo demás, repartido en muchas islas pequeñas.

Dicho de otro modo, lo que este mapa separa mejor son **libros y autores**, más que temas. Es razonable: los nombres, los lugares y el estilo de un autor pesan mucho en 3.000 caracteres. Para hablar de temas tendría que quitar los duplicados, leer muchos más fragmentos por grupo y comprobar si otra persona les pone el mismo nombre.

Pero la pregunta que sigue es: ¿cómo seguimos el movimiento de cada historia y, por último, cuáles se parecen entre sí?



## El comportamiento de una historia

```python
from sklearn.decomposition import PCA

matrix = np.vstack(df_chunks['embedding'].values) 

pca = PCA(n_components=1, random_state=42)
narrative_axis = pca.fit_transform(matrix)

df_chunks['vonnegut_axis'] = narrative_axis

book1 = "A Christmas Carol in Prose; Being a Ghost Story of Christmas"  # The classic
book2 = "Mr. Blake's Walking-Stick: A Christmas Story for Boys and Girls"  # The flat

y1 = df_chunks[df_chunks['book_title'] == book1]['vonnegut_axis'].values
y2 = df_chunks[df_chunks['book_title'] == book2]['vonnegut_axis'].values

def smooth(y, box_pts):
    box = np.ones(box_pts)/box_pts
    y_smooth = np.convolve(y, box, mode='same')
    return y_smooth

plt.figure(figsize=(14, 6))

plt.plot(smooth(y1, 5), label='A Christmas Carol (Dynamic Arc)', color='#E63946', linewidth=3)
plt.plot(smooth(y2, 5), label="Mr. Blake's Walking-Stick (Flat Arc)", color='#457B9D', linestyle='--', linewidth=2)

plt.title('The Shape of Stories (Vonnegut Vectorial Analysis)', fontsize=16)
plt.xlabel('Narrative Time (Book Progress)', fontsize=12)
plt.ylabel('Emotional State (Principal Component 1)', fontsize=12)
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()
```

![Primera componente principal a lo largo de dos libros, con rótulos en español: A Christmas Carol oscila entre cerca de -0,28 y -0,14 en 54 fragmentos, y Mr. Blake's Walking-Stick entre cerca de -0,15 y -0,09 en 17](/img/literary-mapping/narrative-arcs.png)

A esta imagen la llamé **dinamismo narrativo**: la línea roja recorre un rango amplio a lo largo del libro, y la azul se mueve en una banda más estrecha. Visto así, *A Christmas Carol* cambia de región semántica más que *Mr. Blake's Walking-Stick*.

Ahora, lo que el gráfico **no** dice, aunque su eje Y lo prometa:

- **No es emoción.** La primera componente principal es la dirección en la que más difieren los 1.867 fragmentos. Nadie le dijo qué es la alegría o el miedo. Podría ser el tono, la época, el diálogo frente a la descripción, o simplemente de qué libro se trata. Para llamarla estado emocional tendría que compararla con fragmentos anotados por personas.
- **Los libros no tienen la misma extensión.** Uno tiene 54 fragmentos y el otro 17, así que la línea roja tiene más oportunidades de moverse.
- **Los extremos engañan.** `np.convolve` con `mode='same'` rellena con ceros lo que falta en los bordes. Como todos los valores son negativos, eso tira hacia arriba de los dos primeros y los dos últimos puntos de cada línea. La subida final de *A Christmas Carol*, que encajaría tan bien con la redención de Scrooge, es al menos en parte ese artefacto.

Por lo tanto, este método no determina qué vale la pena leer ni qué libro es aburrido. Sí ayuda a ubicar los pasajes donde el texto cambia, para ir a leerlos.

> **Nota importante**: con `n_components=1` me quedo con una sola dirección de 768. Es cómodo para dibujar, pero deja fuera la mayor parte de lo que representa el modelo.



## Inspiración a partir de grafos

Los pasos anteriores nos dejan dos cosas: un mapa que separa libros y autores mejor que temas, y una línea por libro que marca dónde cambia el texto, sin decir qué cambia. Falta comparar los libros entre sí.

Para eso busco los pares de fragmentos cuyos vectores están más cerca entre dos autores. El embedding no cuenta palabras compartidas, pero la cercanía tampoco dice por qué se parecen dos fragmentos: puede ser una idea, un estilo o, como veremos, un catálogo de precios. Los pasos son:

1. Elegir los cinco autores con más fragmentos
2. Comparar todos los fragmentos de cada par de autores
3. Quedarse con el par de fragmentos más parecido de cada par de autores

Con esto podemos encontrar lugares donde dos autores se acercan y decidir si vale la pena leerlos juntos. No prueba influencia: para eso hacen falta fechas, cartas, lecturas. Y siempre habrá un par más parecido, incluso entre autores que nunca se leyeron.

```python
import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

top_authors = df_chunks['author'].value_counts().head(5).index.tolist()
df_top = df_chunks[df_chunks['author'].isin(top_authors)].copy()
matrix_top = matrix[df_top.index] 

print(f"Analyzing connections between: {top_authors}")

sim_matrix_top = cosine_similarity(matrix_top)

G = nx.Graph()
connections_found = []

for i in range(len(top_authors)):
    for j in range(i + 1, len(top_authors)):
        auth_A = top_authors[i]
        auth_B = top_authors[j]
        
        idxs_A = np.where(df_top['author'] == auth_A)[0]
        idxs_B = np.where(df_top['author'] == auth_B)[0]
        
        sub_sim = sim_matrix_top[np.ix_(idxs_A, idxs_B)]
        
        max_idx_flat = np.argmax(sub_sim)
        r_local, c_local = np.unravel_index(max_idx_flat, sub_sim.shape)
        
        max_score = sub_sim[r_local, c_local]
        
        global_idx_A = idxs_A[r_local]
        global_idx_B = idxs_B[c_local]
        
        node_id_A = df_top.index[global_idx_A]
        G.add_node(node_id_A, label=auth_A, text=df_top.iloc[global_idx_A]['text_chunk'], type='fragment')
        
        node_id_B = df_top.index[global_idx_B]
        G.add_node(node_id_B, label=auth_B, text=df_top.iloc[global_idx_B]['text_chunk'], type='fragment')
        
        G.add_edge(node_id_A, node_id_B, weight=max_score)
        
        connections_found.append({
            'Auth1': auth_A,
            'Auth2': auth_B,
            'Score': max_score,
            'Text1': df_top.iloc[global_idx_A]['text_chunk'][:100],
            'Text2': df_top.iloc[global_idx_B]['text_chunk'][:100]
        })

plt.figure(figsize=(12, 8))
pos = nx.circular_layout(G)

colors = [hash(G.nodes[n]['label']) for n in G.nodes()]
nx.draw_networkx_nodes(G, pos, node_size=500, node_color=colors, cmap=plt.cm.Pastel1)

weights = [G[u][v]['weight'] * 5 for u, v in G.edges()]
nx.draw_networkx_edges(G, pos, width=weights, edge_color='#333333', alpha=0.6)

labels = {n: G.nodes[n]['label'] for n in G.nodes()}
nx.draw_networkx_labels(G, pos, labels, font_size=10, font_weight='bold')

edge_labels = {(u, v): f"{d['weight']:.2f}" for u, v, d in G.edges(data=True)}
nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=8)

plt.title("Maximum Inter-Author Inspiration Map (Top Matches)", fontsize=15)
plt.axis('off')
plt.show()

for c in connections_found:
    print(f"\n {c['Auth1']} <--> {c['Auth2']} (Similarity: {c['Score']:.4f})")
    print(f"    {c['Auth1']}: {c['Text1']}...")
    print(f"    {c['Auth2']}: {c['Text2']}...")
```

```
Analyzing connections between: ['McIntosh, Maria J. (Maria Jane)', 'Thackeray, William Makepeace', 'Finley, Martha', 'Allen, James Lane', 'Hale, Edward Everett']
```

![Grafo de los diez pares de autores unidos por sus fragmentos más parecidos, con similitudes entre 0,75 (Thackeray y Finley) y 0,81 (McIntosh y Hale)](/img/literary-mapping/author-connections.png)

## Evidencia de similitud (textos reales)

Estos son los diez pares, con los primeros 100 caracteres de cada fragmento:

### 🔗 McIntosh, Maria J. ↔ Thackeray, William Makepeace
**Similitud: 0,7623**

- **McIntosh**: «d have done had her fingers trembled less. can you sing? elevated above all apprehension by the indi...»
- **Thackeray**: «, struck me with a terror which i cannot describe, and impressed me with the fact of the vast progre...»

### 🔗 McIntosh, Maria J. ↔ Finley, Martha
**Similitud: 0,7740**

- **McIntosh**: «e interrupted, for all were busy in preparing for this important day. miss donaldson was superintend...»
- **Finley**: «tiful. i'm sure everybody thinks so. don't they, papa? as far as my knowledge goes, he answered, smi...»

### 🔗 McIntosh, Maria J. ↔ Allen, James Lane
**Similitud: 0,7815**

- **McIntosh**: «could have been so rigid in his observance of a soldier's duty, yet so inexpressibly tender as a man...»
- **Allen**: «, it slipped from his hand and there was a loud clangor. she stepped quickly out upon the stone befo...»

### 🔗 McIntosh, Maria J. ↔ Hale, Edward Everett
**Similitud: 0,8113** *(¡la más alta!)*

- **McIntosh**: «th, $3; cloth, gilt leaves, $4; morocco extra, $6. cheaper edition, with portrait and 4 plates. im. ...»
- **Hale**: «by mrs. harriet beecher stowe, mrs. a. d. t. whitney, miss lucretia hale, rev. e. e. hale, f. b. per...»

### 🔗 Thackeray, William Makepeace ↔ Finley, Martha
**Similitud: 0,7520**

- **Thackeray**: «davison! who is it? cried out miss raby, starting and turning as white as a sheet. i told her it wa...»
- **Finley**: «ry nice old fellow, returned the little girl with an arch look and smile. so i'll hang mine up. and ...»

### 🔗 Thackeray, William Makepeace ↔ Allen, James Lane
**Similitud: 0,7663**

- **Thackeray**: «me, and pledge a hand to all young friends, as fits the merry christmas time. on life's wide scene y...»
- **Allen**: «will be gratified. i know where i shall be, said the little soul whose earthly ideal was the quietin...»

### 🔗 Thackeray, William Makepeace ↔ Hale, Edward Everett
**Similitud: 0,7928**

- **Thackeray**: «the christmas books of mr. m. a. titmarsh by william makepeace thackeray contents. christmas stories...»
- **Hale**: «known to be seen sitting in this place, and the punishment would have been well bestowed. but tom mu...»

### 🔗 Finley, Martha ↔ Allen, James Lane
**Similitud: 0,7778**

- **Finley**: «ry nice old fellow, returned the little girl with an arch look and smile. so i'll hang mine up. and ...»
- **Allen**: «s, and she disliked santa claus because he resembled the deacon: she held them responsible for resem...»

### 🔗 Finley, Martha ↔ Hale, Edward Everett
**Similitud: 0,7945**

- **Finley**: «ry nice old fellow, returned the little girl with an arch look and smile. so i'll hang mine up. and ...»
- **Hale**: «ld walk back from the stable, and rather walk than not, indeed. to which we assented, having gained ...»

### 🔗 Allen, James Lane ↔ Hale, Edward Everett
**Similitud: 0,7855**

- **Allen**: «re most rapidly dying out in this civilization--the shadow of that romance which for ages was the ea...»
- **Hale**: «n those virgins arose and trimmed their lamps. and i will light them, said she aloud. that will save...»


## Cómo interpretar los hallazgos

### 1. El hallazgo «estructural»: cuando la IA lee el formato y no la historia

**El caso:** McIntosh y Hale (similitud: 0,8113, la más alta)

**Texto de McIntosh:** «...th, $3; cloth, gilt leaves, $4; morocco extra, $6. cheaper edition...»  
**Texto de Hale:** «...by mrs. harriet beecher stowe... rev. e. e. hale, f. b. per...»

#### ¿Qué pasó aquí?

Una persona diría que no se parecen. Uno habla de dinero y encuadernación («cloth», «gilt»); el otro es una lista de nombres de autores («Stowe», «Hale»).

Para el embedding (004), sin embargo, son el par más cercano de todos.

#### Una interpretación posible:

El modelo parece haber agrupado por **formato**. Los dos son fragmentos no narrativos: catálogos, listas cortas, nombres propios o cifras. Ninguno tiene la prosa fluida de una novela.

**La lección práctica:** la similitud más alta entre estos autores no es una idea compartida, es **publicidad editorial** que sobrevivió a la limpieza. Antes de buscar inspiración entre libros hay que quitar portadas, índices y catálogos. El embedding, dicho sea de paso, resultó ser una buena forma de encontrarlos.



### 2. El hallazgo «tonal»: cuando la IA detecta solemnidad

**El caso:** Allen y Hale (similitud: 0,7855)

**Texto de Allen:** «...shadow of that romance which for ages was the ea...»  
**Texto de Hale:** «...virgins arose and trimmed their lamps. and i will light them...»

#### ¿Qué pasó aquí?

Allen habla de un «romance antiguo». Hale cita una parábola bíblica (la de las vírgenes y las lámparas).

El embedding los pone cerca, con 0,7855. La pregunta es por qué.

#### Una interpretación posible:

En lo que vemos no hay palabras importantes en común, así que quizá el modelo está reaccionando a un tono: antigüedad, solemnidad, espiritualidad. Es una lectura agradable, pero es mía. El número no explica sus razones, y solo estamos mirando 100 de los 3.000 caracteres de cada fragmento. Para sostenerla tendría que leer los fragmentos completos y comprobar que los pares solemnes quedan más cerca que otros, no solo este.



## Conclusión: un mapa que te dice dónde leer

Empecé este ejercicio con ganas de ver la forma de las historias, tal como la dibujaba Vonnegut. Lo que obtuve es más modesto y, creo, más útil: un mapa que dice dónde mirar y que hay que comprobar leyendo.

### Tres cosas que me llevo

#### 1. El mapa agrupa libros antes que temas

Las islas más claras son de libros repetidos y de autores con un estilo fuerte. Si quieres temas, primero quita lo que identifica al libro.

#### 2. El modelo también ve el empaque

El par más parecido entre los cinco autores fue un catálogo de precios y una lista de colaboradores. No se equivocó: respondió a la pregunta de la similitud con lo primero que hacía parecidos a esos textos. El error sería mío si lo llamara inspiración.

#### 3. La similitud abre una pregunta, no la responde

Un coseno alto entre Thackeray y McIntosh no dice que uno haya leído al otro. Dice «compara estos dos pasajes». El resto es trabajo de historiador.

### Hacia dónde lo llevaría

Son ideas que no he probado, y cada una necesitaría su propia validación:

- **Recomendación por movimiento**: buscar libros cuyo recorrido por el espacio semántico se parezca al de uno que te gustó, más allá del género.
- **Revisión de textos largos**: marcar los puntos donde un manuscrito cambia de región de golpe, para que alguien decida si es un buen giro o un hilo perdido.
- **Seguir un tema en el tiempo**: ver cómo cambia entre décadas la forma de hablar de la Navidad, con un corpus diseñado para eso.

Y antes que cualquiera de ellas, tres correcciones pendientes a esta: quitar los duplicados, limpiar los catálogos y comparar el eje narrativo con emociones anotadas por personas.

Toda historia tiene una forma, decía Vonnegut. Todavía lo creo. Lo que aprendí aquí es que **dibujar una línea no es lo mismo que haber encontrado esa forma**.



## Recursos

**Dataset**: [Christmas Novels, TidyTuesday, 30 de diciembre de 2025](https://github.com/rfordatascience/tidytuesday/blob/main/data/2025/2025-12-30/readme.md)  
**Modelos usados**: `text-embedding-004` (Google), `scikit-learn`, `networkx`  
**Inspiración teórica**: Kurt Vonnegut (1981), *Palm Sunday*, donde describe las formas de las historias


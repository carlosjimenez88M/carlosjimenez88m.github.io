---
math: true
author: Carlos Daniel Jiménez
date: 2026-01-07
lastmod: 2027-01-01
title: "Buscaba la forma de las novelas navideñas y salieron listas de precios"
description: "Puse en un mapa fragmentos de novelas navideñas para ver qué autores se parecían más. El primer lugar resultó ser dos listas de precios de editorial."
categories: ["Literary Analysis", "LLMs"]
tags: ["llms", "nlp", "literary-analysis", "semantic-mapping"]
series:
  - NLP
  - LLMs
  - Embeddings
images: ["/img/social/literary-mapping.png"]
socialImageAlt: "Buscaba la forma de las novelas navideñas y salieron listas de precios"
editorialNote:
  date: "1 de enero de 2027"
  text: "Los 1.867 fragmentos se reconstruyeron desde los mismos archivos públicos, y los que se comentan aquí se abrieron completos. El par más cercano son dos catálogos de editorial, otro par comparte un apellido, y el código había perdido tres libros sin avisar. Los gráficos se rehicieron en cada idioma."
gist:
  holds: "El mapa reconoce libros, y restos de la edición. Señala pares de pasajes que conviene abrir y leer."
  fails: "Que mida emociones, temas o inspiración entre autores. Nada de eso se midió. Tampoco forma grupos claros: ninguna división, de 2 a 12 grupos, separa bien los fragmentos."
  who: "Un ejercicio mío de enero de 2026, con un modelo de Google y novelas en inglés de dominio público. Un agente de IA reconstruyó los fragmentos y leyó seis en enero de 2027. Nadie más ha anotado los pasajes."
readerGuide:
  summary: "Un mapa de embeddings hecho con 37 libros navideños. Lo que se reconoce en él son libros concretos, y el parecido más alto entre los cinco autores con más fragmentos es el de dos listas de precios de editorial. Sirve para saber qué pasajes abrir, y hay que abrirlos."
  scope: "Análisis exploratorio de un corpus pequeño y con libros repetidos, ejecutado en enero de 2026 con un modelo que la API de Gemini ya no ofrece. Ni la distancia entre fragmentos ni la curva de cada libro miden la emoción o la trama."
  resources:
    - label: "Script que reconstruye los fragmentos y datos de los gráficos"
      url: "https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/tree/master/research/literary-mapping"
---

Kurt Vonnegut decía que toda historia tiene una forma, y la dibujaba: la buena y la mala fortuna en un eje, el tiempo en el otro. Yo quería ver esas formas en una colección de novelas navideñas. Las corté en 1.867 fragmentos, convertí cada uno en un vector (una lista de números) y busqué, entre los cinco autores con más fragmentos, los pasajes donde dos de ellos se acercaban más. El primer lugar se lo llevaron dos listas de precios: los catálogos que las editoriales habían impreso al final de los libros.

Para contar cómo llegó hasta ahí un catálogo hay que armar el mapa desde el principio, con los tropiezos incluidos. Uso dos herramientas juntas. El **arco narrativo vectorial** sigue un texto de principio a fin dentro del espacio de los embeddings, y el **mapa literario** pone todos los fragmentos en un mismo plano. Esperaba sacar de ahí algo más fino que el género y una manera de señalar obras que vale la pena comparar. Solo obtuve lo segundo, y con condiciones.

## De la fortuna de Vonnegut a una posición en el espacio

En *Palm Sunday* (1981), Vonnegut volvió sobre una idea suya: cada historia es única, pero sus patrones emocionales se reconocen y se repiten. El «hombre en un hoyo» empieza bien, cae en problemas y sale de ellos. En «chico conoce chica» todo mejora con el encuentro, se hunde con la separación y vuelve a subir con el reencuentro. Las historias de Kafka van «de mal en peor». Y «Cenicienta», la historia arquetípica, sube, cae y luego sube todavía más alto.

Yo conservo su eje horizontal, el **tiempo narrativo**, y cambio el vertical. Donde él ponía la fortuna pongo una **posición semántica** calculada a partir de embeddings, y esa posición no sabe qué es la fortuna.

Un embedding convierte un fragmento de texto en un punto de un espacio de alta dimensión. Si $w$ es el texto, la función $f$ lo transforma en un vector $v$:

$$v = f(w) \in \mathbb{R}^d$$

donde $d$ es la dimensión del modelo, 768 en `text-embedding-004`.

Lo que uso es el ángulo. Para el modelo, dos textos se parecen cuando sus vectores, $A$ y $B$, apuntan hacia el mismo lado, y eso lo mide el coseno.

Un **1** quiere decir que apuntan en la misma dirección. Un **0**, que forman un ángulo recto y el modelo no les encuentra parecido. Y un **−1**, que apuntan en direcciones opuestas, lo que no equivale a significados opuestos: los antónimos como *caliente* y *frío* suelen quedar cerca, porque aparecen en contextos parecidos.

## De 39 filas a 1.867 fragmentos

El corpus sale de un **tidytuesday**, el ejercicio de datos que la comunidad de R propone cada semana. Las librerías y los estándares de visualización son estos:

<details>
<summary>Ver el código</summary>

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

</details>

Ejecuté esto en enero de 2026, y desde entonces la API de Gemini retiró `text-embedding-004`. Para repetir el ejercicio tendrás que cambiar de modelo, y los números cambiarán con él. Las salidas de este post vienen de la ejecución original, y los gráficos se rehicieron a partir de ella.

El corpus viene en tres tablas. Al unirlas calculo también la edad de cada autor al morir, por una curiosidad que pruebo más abajo:

<details>
<summary>Ver el código</summary>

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

</details>

La limpieza es una función con expresiones regulares, muy específica de los textos que tenemos entre manos. Quita los separadores y lo que viene entre corchetes, como las ilustraciones o las notas del transcriptor, para que los embeddings salgan más limpios:

<details>
<summary>Ver el código</summary>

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

</details>

Después reúno el texto en una fila por cada libro y autor, lo limpio y cuento sus palabras:

<details>
<summary>Ver el código</summary>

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

</details>

Estas son las cuatro primeras filas:

| Título | Autor | Edad al morir | Palabras |
|---|---|---:|---:|
| A Christmas Carol in Prose; Being a Ghost Story of Christmas | Dickens, Charles | 58 | 28.546 |
| The Old Peabody Pew | Wiggin, Kate Douglas Smith | 67 | 13.388 |
| The Christmas Books of Mr. M.A. Titmarsh | Thackeray, William Makepeace | 52 | 71.611 |
| The Lost Word | Van Dyke, Henry | 81 | 9.296 |

La tabla tiene 39 filas, pero no 39 novelas distintas. *Rosemary* y *Angel Unawares* aparecen dos veces porque tienen dos autores, y *A Christmas Carol* viene en dos ediciones diferentes. Tenlo presente: va a importar cuando miremos el mapa.

También faltan tres libros. El código agrupa por la edad del autor al morir, y pandas descarta sin avisar las filas donde ese dato está vacío. A los autores de *Shakespeare's Christmas Gift to Queen Bess*, *Christmas Holidays at Merryvale* y *The Fairies and the Christmas Child* les falta alguna fecha en el archivo. Salió a la luz en la revisión de enero de 2027, un año después de ejecutar esto.

Lo de la edad venía de un estudio de Rablen y Oswald, que sugiere que los ganadores del Premio Nobel viven un poco más que los nominados. Quería ver si en esta colección la longevidad de los autores se notaba en la extensión de sus textos:

<details>
<summary>Ver el código</summary>

```python
grp_novel_text[['author_age_at_death','word_count']].corr()
```

</details>

<details>
<summary>Ver la salida</summary>

```
                     author_age_at_death  word_count
author_age_at_death             1.000000   -0.070052
word_count                     -0.070052    1.000000
```

</details>

No se ve nada: −0,07 en 39 filas, con algunos autores y algunos libros repetidos. Lo dejo escrito porque fue parte del ejercicio, y porque esa curiosidad es la que me costó tres libros.

Falta transformar el texto en embeddings, y para eso trabajaré con `models/text-embedding-004`. Como los modelos tienen un límite de cuánto leen de una vez, dividí cada novela en bloques de hasta 3.000 caracteres, cada uno con los últimos 100 del anterior. Así puedo seguir, además, cómo se mueve una historia de un bloque al siguiente.

Elegí este modelo porque iba a comparar fragmentos entre sí, y daba buenos resultados en similitud semántica en **MTEB**, una prueba pública que compara modelos de embeddings.

<details>
<summary>Ver el código</summary>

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

</details>

<details>
<summary>Ver la salida</summary>

```
Processing books...
Done! From 39 books we created 1867 analyzable fragments.
```

</details>

Cada fila es ahora un fragmento, con su libro, su autor, su lugar en el libro y los 768 números de su embedding.

## Cuatro grupos, para poder leerlos

Mi hipótesis era que la novela navideña abarca géneros que van del terror al relato religioso, y que cada momento de un libro podría corresponder a un subgénero. Si era así, los fragmentos tendrían que formar grupos. Los busqué con k-means, que reparte los fragmentos en tantos grupos como le pidas, y probé de dos a doce:

<details>
<summary>Ver el código</summary>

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

</details>

{{< figure class="wide" src="/img/literary-mapping/silhouette-by-k-es.svg" alt="Silhouette medio según el número de grupos: 0,027 con dos, un mínimo de 0,019 con tres, 0,023 con cuatro y un máximo de 0,057 con doce" caption="Rehecho en enero de 2027 a partir del gráfico original, cuyos números no había guardado." >}}

La respuesta es menos ordenada que la hipótesis. El **silhouette** compara qué tan cerca está cada fragmento de su propio grupo y del grupo ajeno más próximo. Podría llegar a 1 y no pasa de 0,057, así que ninguna de estas divisiones separa bien los fragmentos. El puntaje más alto es el de k=12, justo donde dejé de probar, y el más bajo el de k=3. (La inercia, la otra curva que dibuja el código, suma lo lejos que quedan los fragmentos del centro de su grupo. Baja sin un codo claro, el quiebre que sugeriría un número.) Los datos no me estaban pidiendo cuatro grupos.

Usaré `k=4` de todos modos, sabiendo que es una decisión mía y no un hallazgo, porque cuatro grupos son lo bastante pocos para leerlos uno por uno y ver qué contiene cada uno.

## Las islas más claras son libros

El mapa sale de un t-SNE, que aplana las 768 dimensiones en dos e intenta mantener cerca los fragmentos parecidos:

<details>
<summary>Ver el código</summary>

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

</details>

{{< figure class="wide" src="/img/literary-mapping/book-islands-es.svg" alt="Mapa t-SNE de los 1.867 fragmentos en cuatro colores. El grupo 3 es una isla con las dos ediciones de A Christmas Carol, el grupo 1 reúne Rosemary y Angel Unawares, entre otros, y los grupos 0 y 2 se reparten en muchas islas" caption="La imagen es la de enero de 2026, con el título y la leyenda rehechos. Las etiquetas pequeñas son las originales, cortadas a 15 caracteres." >}}

Para ver qué había en cada grupo, imprimí el comienzo de tres fragmentos al azar por grupo (el código los llama *clusters*):

<details>
<summary>Ver el código</summary>

```python
for k in range(K_OPTIMO):
    print(f"\n--- CLUSTER {k} ---")
    samples = df_chunks[df_chunks['cluster'] == k].sample(3)
    for text in samples['text_chunk']:
        print(f"- {text[:150]}...")
```

</details>

<details>
<summary>Ver la salida</summary>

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

</details>

Dan ganas de bautizar cada territorio, y la primera vez lo hice: el continente de lo sobrenatural, el valle de lágrimas. Pero tres fragmentos al azar no alcanzan para poner un nombre, y el mapa sugiere algo más mundano.

El grupo 3 es, ante todo, *A Christmas Carol*. Los fantasmas están ahí, pero también está el hecho de que el corpus trae la misma novela en dos ediciones, y es fácil que un texto que aparece dos veces arme su propia isla. En el grupo 1 están, entre otros, *Rosemary* y *Angel Unawares*, dos libros de la misma pareja de autores que también aparecen dos veces cada uno. Mira, además, el primer fragmento que salió de ese grupo: «you mustn't try to hide your feelings from me, dear» está escrito dos veces seguidas. En el archivo del tidytuesday, cada línea de esos dos libros viene dos veces seguidas, de modo que la repetición también está dentro de los fragmentos y borrar las filas que sobran no bastaría para corregirla. Los grupos 0 y 2 reúnen casi todo lo demás, repartido en muchas islas pequeñas.

Lo que se reconoce en este mapa, entonces, son libros. Es razonable: en 3.000 caracteres pesan mucho los nombres, los lugares y el estilo de quien escribe. Para hablar de temas tendría que quitar los duplicados, leer muchos más fragmentos por grupo y comprobar si otra persona les pone el mismo nombre.

<span id="parte-de-la-redención-de-scrooge-es-relleno-de-ceros"></span>

## La subida final de Scrooge era relleno de ceros

¿Y la forma de las historias? Para dibujarla, proyecto todos los fragmentos sobre una sola dirección, la primera componente principal, y sigo por ella dos libros de principio a fin:

<details>
<summary>Ver el código</summary>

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

plt.plot(smooth(y1, 5), label='A Christmas Carol', color='#E63946', linewidth=3)
plt.plot(smooth(y2, 5), label="Mr. Blake's Walking-Stick", color='#457B9D', linestyle='--', linewidth=2)

plt.title('Two novels along one direction of the map', fontsize=16)
plt.xlabel('Narrative Time (Book Progress)', fontsize=12)
plt.ylabel('First principal component (not emotion)', fontsize=12)
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()
```

</details>

{{< figure class="wide" src="/img/literary-mapping/carol-corrected-es.svg" alt="Primera componente principal a lo largo de dos libros. Corregida, A Christmas Carol oscila entre cerca de -0,28 y -0,14 en 54 fragmentos y termina cerca de -0,27; el gráfico de 2026 terminaba en -0,16. Mr. Blake's Walking-Stick se mueve entre cerca de -0,19 y -0,09 en 17" caption="Curvas leídas del gráfico de 2026, con los bordes corregidos. Ya no tengo los números originales." >}}

A esta imagen la llamé **dinamismo narrativo**. La línea roja, la de *A Christmas Carol*, recorre un rango amplio a lo largo del libro; la azul, la de *Mr. Blake's Walking-Stick*, se mueve en una banda más estrecha. En el gráfico de 2026 la roja subía al final, y eso encajaba muy bien con la redención de Scrooge. Es el tramo punteado de la derecha.

La explicación es más prosaica. Para suavizar las curvas, cada punto se promedia con sus vecinos, de cinco en cinco, y en los bordes no hay vecinos suficientes. `np.convolve` con `mode='same'` trata esos huecos como ceros, y la suma se divide entre cinco de todos modos. Como aquí las sumas son negativas, los ceros tiran hacia arriba de los dos primeros y los dos últimos puntos de cada línea. El gráfico original terminaba en −0,28, −0,22 y −0,16. Si se divide solo entre los fragmentos que de verdad hay, esos tres puntos quedan cerca de −0,28, −0,28 y −0,27, y la subida desaparece.

El eje vertical tampoco mide lo que yo quería. En la primera versión de este ensayo decía «Emotional State», y el rótulo estaba mal: la primera componente principal es la dirección en la que más difieren los 1.867 fragmentos, y nadie le dijo qué es la alegría o el miedo. Podría ser el tono, la época, el diálogo frente a la descripción o, simplemente, de qué libro se trata. De las 768 direcciones me quedo con una, que es cómoda para dibujar pero deja fuera la mayor parte de lo que el modelo representa. La comparación, además, es dispareja: un libro tiene 54 fragmentos y el otro 17, así que la línea roja tiene más oportunidades de moverse.

Con esta curva no sabría decir qué vale la pena leer ni qué libro es aburrido. Me sirve para ubicar los pasajes donde el texto cambia, e ir a leerlos.

<span id="el-par-más-cercano-parece-publicidad"></span>

## El par más cercano son dos listas de precios

Para comparar autores tomo los cinco con más fragmentos y enlazo cada pareja por los dos pasajes cuyos vectores quedan más cerca. Siempre habrá un par más parecido, incluso entre autores que nunca se leyeron.

<details>
<summary>Ver el código</summary>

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

plt.title("Closest pair of fragments between every two authors", fontsize=15)
plt.axis('off')
plt.show()

for c in connections_found:
    print(f"\n {c['Auth1']} <--> {c['Auth2']} (Similarity: {c['Score']:.4f})")
    print(f"    {c['Auth1']}: {c['Text1']}...")
    print(f"    {c['Auth2']}: {c['Text2']}...")
```

</details>

<details>
<summary>Ver la salida</summary>

```
Analyzing connections between: ['McIntosh, Maria J. (Maria Jane)', 'Thackeray, William Makepeace', 'Finley, Martha', 'Allen, James Lane', 'Hale, Edward Everett']
```

</details>

{{< figure class="wide" src="/img/literary-mapping/closest-pairs-es.svg" alt="Las diez parejas de autores ordenadas por el parecido de sus dos fragmentos más cercanos, de 0,81 en McIntosh y Hale, que son dos listas de precios, a 0,75 en Thackeray y Finley" caption="Los diez cosenos que imprimió la ejecución original." >}}

*La primera versión de este gráfico se titulaba «mapa de inspiración». Nada aquí mide si un autor inspiró a otro.*

Estas son las diez parejas, con los primeros 100 caracteres de cada fragmento, en el inglés de las novelas:

<details>
<summary>Ver la salida</summary>

```
 McIntosh, Maria J. (Maria Jane) <--> Thackeray, William Makepeace (Similarity: 0.7623)
    McIntosh, Maria J. (Maria Jane): d have done had her fingers trembled less. can you sing? elevated above all apprehension by the indi...
    Thackeray, William Makepeace: , struck me with a terror which i cannot describe, and impressed me with the fact of the vast progre...

 McIntosh, Maria J. (Maria Jane) <--> Finley, Martha (Similarity: 0.7740)
    McIntosh, Maria J. (Maria Jane): e interrupted, for all were busy in preparing for this important day. miss donaldson was superintend...
    Finley, Martha: tiful. i'm sure everybody thinks so. don't they, papa? as far as my knowledge goes, he answered, smi...

 McIntosh, Maria J. (Maria Jane) <--> Allen, James Lane (Similarity: 0.7815)
    McIntosh, Maria J. (Maria Jane): could have been so rigid in his observance of a soldier's duty, yet so inexpressibly tender as a man...
    Allen, James Lane: , it slipped from his hand and there was a loud clangor. she stepped quickly out upon the stone befo...

 McIntosh, Maria J. (Maria Jane) <--> Hale, Edward Everett (Similarity: 0.8113)
    McIntosh, Maria J. (Maria Jane): th, $3; cloth, gilt leaves, $4; morocco extra, $6. cheaper edition, with portrait and 4 plates. im. ...
    Hale, Edward Everett: by mrs. harriet beecher stowe, mrs. a. d. t. whitney, miss lucretia hale, rev. e. e. hale, f. b. per...

 Thackeray, William Makepeace <--> Finley, Martha (Similarity: 0.7520)
    Thackeray, William Makepeace:  davison! who is it? cried out miss raby, starting and turning as white as a sheet. i told her it wa...
    Finley, Martha: ry nice old fellow, returned the little girl with an arch look and smile. so i'll hang mine up. and ...

 Thackeray, William Makepeace <--> Allen, James Lane (Similarity: 0.7663)
    Thackeray, William Makepeace: me, and pledge a hand to all young friends, as fits the merry christmas time. on life's wide scene y...
    Allen, James Lane: will be gratified. i know where i shall be, said the little soul whose earthly ideal was the quietin...

 Thackeray, William Makepeace <--> Hale, Edward Everett (Similarity: 0.7928)
    Thackeray, William Makepeace: the christmas books of mr. m. a. titmarsh by william makepeace thackeray contents. christmas stories...
    Hale, Edward Everett: known to be seen sitting in this place, and the punishment would have been well bestowed. but tom mu...

 Finley, Martha <--> Allen, James Lane (Similarity: 0.7778)
    Finley, Martha: ry nice old fellow, returned the little girl with an arch look and smile. so i'll hang mine up. and ...
    Allen, James Lane: s, and she disliked santa claus because he resembled the deacon: she held them responsible for resem...

 Finley, Martha <--> Hale, Edward Everett (Similarity: 0.7945)
    Finley, Martha: ry nice old fellow, returned the little girl with an arch look and smile. so i'll hang mine up. and ...
    Hale, Edward Everett: ld walk back from the stable, and rather walk than not, indeed. to which we assented, having gained ...

 Allen, James Lane <--> Hale, Edward Everett (Similarity: 0.7855)
    Allen, James Lane: re most rapidly dying out in this civilization--the shadow of that romance which for ages was the ea...
    Hale, Edward Everett: n those virgins arose and trimmed their lamps. and i will light them, said she aloud. that will save...
```

</details>

El más alto, con 0,8113, junta a McIntosh con Hale. En enero de 2026 este ensayo se guio solo por esos primeros 100 caracteres. Un fragmento parecía hablar de encuadernación y el otro, ser una lista de colaboradores, y concluyó que los había juntado el formato. En enero de 2027 un agente de IA reconstruyó los fragmentos desde los mismos archivos y abrió los dos completos. Son lo mismo: catálogos de libros, título tras título, con el tamaño, la encuadernación y el precio. «Cloth, gilt leaves», dice uno. «Cloth, gilt», dice el otro. Detrás de cada uno viene su precio.

Las editoriales imprimían esas páginas al final de los libros, y en el de McIntosh también al principio, y mi limpieza las dejó pasar. Ocupan, enteros o en parte, diez fragmentos de 168 en McIntosh (dos al principio y ocho al final) y cinco de 120 en Hale, contando las reseñas de prensa. El coseno acertó, porque nada en estos libros se parece más a un catálogo que otro catálogo. El error sería mío si lo llamara inspiración. Antes de buscar ideas compartidas entre libros hay que quitar portadas, índices y catálogos.

<span id="un-tono-solemne-quizás"></span>

## Otro par comparte un apellido

El mismo agente de IA abrió completos otros dos pares. El segundo de la lista, Finley y Hale con 0,7945, sigue sin abrirse, igual que los otros seis. El tercero, Thackeray y Hale con 0,7928, no llama la atención en los primeros 100 caracteres. Más adelante, el fragmento de Thackeray presenta a «the Mulligan (of Ballymulligan)», y el de Hale trata de un muchacho llamado Tom Mulligan. Son dos personajes distintos de dos autores distintos. No puedo probar que los juntara el apellido, porque el modelo ya no está disponible para repetir la prueba sin él, pero es lo primero que quitaría.

Allen y Hale, con 0,7855, tentaban más. El fragmento de Allen empieza a mitad de una frase sobre el antiguo idilio de la humanidad con la naturaleza, el que alimentó su religión y sus mitos y que se está extinguiendo («that romance which for ages was…»). El de Hale empieza con la parábola de las vírgenes y sus lámparas. En esos comienzos, la primera versión de este ensayo oyó un tono compartido, antiguo y solemne. El resto lo desmiente. En Allen, dos hermanos corren por el campo con frío y hablan de su padre. En Hale, una madre enciende una lámpara en plena nevada y espera con sus hijos a que el padre vuelva en barco. Lo que comparten los dos pasajes es el invierno, los niños y un padre del que se habla y al que no se ve.

## El mapa dice dónde leer

La primera versión de este ensayo, de enero de 2026 y en inglés, terminaba con la frase «The map finally matches the territory»: el mapa, por fin, coincide con el territorio. También decía que podíamos dibujar la forma de una historia con la misma precisión con que medimos las galaxias. Al revisar la curva, la subida final resultó ser de ceros, y al abrir el par más cercano aparecieron dos editoriales vendiendo libros.

Todavía le creo a Vonnegut que toda historia tiene una forma, y aquí aún no he visto ninguna. Para escribir «estado emocional» en ese eje tendría que quitar los duplicados, los de las filas y los de las líneas, limpiar los catálogos y comparar la curva con fragmentos en los que varias personas hayan anotado la emoción. Ninguna de las tres cosas está hecha.

Lo que el mapa sí me dio es un índice. Un coseno alto dice «compara estos dos pasajes». Si un autor leyó a otro es trabajo de historiador, con fechas, cartas y registros de quién leyó qué. Siete de los diez pares siguen cerrados, empezando por Finley y Hale, el segundo más cercano. En los tres que se abrieron completos había más de lo que dejaban ver los primeros cien caracteres: encuadernaciones y precios, un apellido, un invierno con niños y un padre al que no se ve.

## Recursos

**Dataset**: [Christmas Novels, TidyTuesday, 30 de diciembre de 2025](https://github.com/rfordatascience/tidytuesday/blob/main/data/2025/2025-12-30/readme.md)  
**Modelos usados**: `text-embedding-004` (Google), `scikit-learn`, `networkx`  
**Inspiración teórica**: Kurt Vonnegut (1981), *Palm Sunday*, donde describe las formas de las historias

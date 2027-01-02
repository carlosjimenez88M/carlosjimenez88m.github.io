---
math: true
author: Carlos Daniel Jiménez
date: 2026-01-07
lastmod: 2027-01-01
title: "I Looked for the Shape of Christmas Novels and Got Price Lists"
description: "I mapped fragments of Christmas novels to see which authors came closest. The top match turned out to be two publishers' price lists."
categories: ["Literary Analysis", "LLMs"]
tags: ["llms", "nlp", "literary-analysis", "semantic-mapping"]
series:
  - NLP
  - LLMs
  - Embeddings
aliases:
  - /tidytuesday/2026-01-07-literary_mapping/
images: ["/img/social/literary-mapping.png"]
socialImageAlt: "I Looked for the Shape of Christmas Novels and Got Price Lists"
editorialNote:
  date: "January 1, 2027"
  text: "The 1,867 fragments were rebuilt from the same public files, and the ones discussed here were opened in full. The closest pair is two publishers' catalogs, another pair shares a surname, and the code had dropped three books without warning. The charts were redrawn in each language."
gist:
  holds: "The map recognizes books, and leftovers from the edition. It points to pairs of passages worth opening and reading."
  fails: "That it measures emotions, themes, or inspiration between authors. None of that was measured. Nor does it form clear groups: no split into 2 to 12 groups separates the fragments well."
  who: "An exercise of mine from January 2026, with a Google model and public-domain novels in English. An AI agent rebuilt the fragments and read six of them in January 2027. No one else has marked the passages."
readerGuide:
  summary: "An embedding map made from 37 Christmas books. What you can recognize on it is particular books, and the closest match among the five authors with the most fragments is two publishers' price lists. It's good for deciding which passages to open, and you do have to open them."
  scope: "An exploratory analysis of a small corpus with repeated books, run in January 2026 with a model the Gemini API no longer offers. Neither the distance between fragments nor the curve of each book measures emotion or plot."
  resources:
    - label: "Script that rebuilds the fragments, and the data behind the charts"
      url: "https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/tree/master/research/literary-mapping"
---

Kurt Vonnegut used to say that every story has a shape, and he would draw it, with good and ill fortune on one axis and time on the other. I wanted to see those shapes in a collection of Christmas novels. So I cut the books into 1,867 fragments, turned each one into a vector (a list of numbers), and took the five authors with the most fragments to find out where any two of them came closest. First place went to two price lists: the catalogs that the publishers had printed at the back of the books.

To explain what a price list is doing there I have to build the map from scratch, mishaps included. I use two tools together. A **vector narrative arc** follows a single text from beginning to end through the space of embeddings, and a **literary map** lays all the fragments out on one plane. I hoped for something finer than genre, and for a way to point at works worth comparing. I got only the second, and it comes with conditions.

## From Vonnegut's fortune to a position in space

In *Palm Sunday* (1981), Vonnegut went back to an old idea of his: every story is unique, but its emotional patterns are recognizable, and they repeat. The "man in a hole" starts out fine, gets into trouble, and climbs out again. In "boy meets girl" everything improves when they meet, sinks when they separate, and picks up again when they reunite. Kafka's stories go "from bad to worse." And "Cinderella," the archetypal story, rises, falls, and then rises even higher.

I keep his horizontal axis, **narrative time**, and change the vertical one. Where he had fortune I put a **semantic position** calculated from embeddings, and that position has no idea what fortune is.

An embedding turns a piece of text into a point in a high-dimensional space. If $w$ is the text, the function $f$ maps it to a vector $v$:

$$v = f(w) \in \mathbb{R}^d$$

where $d$ is the model's dimension, 768 for `text-embedding-004`.

What I use is the angle. To the model, two texts are alike when their vectors, $A$ and $B$, point the same way, which is what cosine measures.

A **1** means they point in the same direction. A **0** means they're at right angles, and the model finds no resemblance. A **−1** means they point in opposite directions, which isn't the same as having opposite meanings: antonyms like *hot* and *cold* usually sit close together, because they show up in similar contexts.

## From 39 rows to 1,867 fragments

The corpus comes from **TidyTuesday**, the R community's weekly data exercise. These are the libraries and a few visualization defaults:

<details>
<summary>Show the code</summary>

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

I ran this in January 2026, and since then the Gemini API has retired `text-embedding-004`. To repeat the exercise you'll need a different model, and the numbers will change with it. The outputs in this post come from the original run, and the charts were redrawn from it.

The corpus comes in three tables. While joining them I also work out how old each author was at death, out of a curiosity I test further down:

<details>
<summary>Show the code</summary>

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

The cleanup is a function built from regular expressions, and it's very specific to these texts. It strips separators and anything in square brackets, such as illustration tags or transcriber's notes, to give the embeddings cleaner text:

<details>
<summary>Show the code</summary>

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

Then I gather the text into one row per book and author, clean it, and count the words:

<details>
<summary>Show the code</summary>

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

These are the first four rows:

| Title | Author | Age at death | Words |
|---|---|---:|---:|
| A Christmas Carol in Prose; Being a Ghost Story of Christmas | Dickens, Charles | 58 | 28,546 |
| The Old Peabody Pew | Wiggin, Kate Douglas Smith | 67 | 13,388 |
| The Christmas Books of Mr. M.A. Titmarsh | Thackeray, William Makepeace | 52 | 71,611 |
| The Lost Word | Van Dyke, Henry | 81 | 9,296 |

The table has 39 rows, but not 39 different novels, and that's going to matter on the map. *Rosemary* and *Angel Unawares* appear twice because they have two authors, and *A Christmas Carol* comes in two different editions.

Three books are also missing. The code groups by the author's age at death, and pandas drops the rows where that value is empty without a word. The authors of *Shakespeare's Christmas Gift to Queen Bess*, *Christmas Holidays at Merryvale*, and *The Fairies and the Christmas Child* have a date missing in the file. It came to light in the January 2027 review, a year after I ran this.

The business about age came from a study by Rablen and Oswald, which suggests that Nobel Prize winners live a little longer than nominees. I wanted to see whether, in this collection, an author's longevity showed in the length of their texts:

<details>
<summary>Show the code</summary>

```python
grp_novel_text[['author_age_at_death','word_count']].corr()
```

</details>

<details>
<summary>Show the output</summary>

```
                     author_age_at_death  word_count
author_age_at_death             1.000000   -0.070052
word_count                     -0.070052    1.000000
```

</details>

There's nothing to see: −0.07 over 39 rows, with some authors and some books repeated. I'm leaving it in because it was part of the exercise, and because that curiosity is what cost me three books.

What's left is turning the text into embeddings, and for that I'll use `models/text-embedding-004`. Models can only read so much at a time, so I split each novel into blocks of up to 3,000 characters, each one starting with the last 100 of the block before. That also lets me follow how a story moves from one block to the next.

I picked this model because I was going to compare fragments with one another, and it did well on semantic similarity in **MTEB**, a public benchmark that compares embedding models.

<details>
<summary>Show the code</summary>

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
<summary>Show the output</summary>

```
Processing books...
Done! From 39 books we created 1867 analyzable fragments.
```

</details>

Each row is now a fragment, with its book, its author, its place in the book, and the 768 numbers of its embedding.

## Four groups, so I could read them

My hypothesis was that the Christmas novel spans genres, from horror to the religious story, and that each moment in a book might belong to a subgenre. If so, the fragments ought to form groups. I looked for them with k-means, which splits the fragments into as many groups as you ask for, and tried from two to twelve:

<details>
<summary>Show the code</summary>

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

{{< figure class="wide" src="/img/literary-mapping/silhouette-by-k-en.svg" alt="Mean silhouette by number of groups: 0.027 with two, a minimum of 0.019 with three, 0.023 with four and a maximum of 0.057 with twelve" caption="Redrawn in January 2027 from the original chart, whose numbers I hadn't saved." >}}

The answer is messier than the hypothesis. The **silhouette** compares how close each fragment is to its own group and to the nearest other one. It could go as high as 1 and never gets past 0.057, so none of these splits separates the fragments well. The highest score belongs to k=12, right where I stopped trying, and the lowest to k=3. (Inertia, the other curve the code draws, adds up how far the fragments are from the center of their group. It falls without a clear elbow, the bend that would suggest a number.) The data weren't asking me for four groups.

I'll use `k=4` anyway, knowing it's my decision and not a finding, because four groups are few enough to read one at a time and see what each of them contains.

## The clearest islands are books

The map comes from t-SNE, which flattens the 768 dimensions into two and tries to keep similar fragments close together:

<details>
<summary>Show the code</summary>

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

{{< figure class="wide" src="/img/literary-mapping/book-islands-en.svg" alt="t-SNE map of the 1,867 fragments in four colors. Group 3 is an island with the two editions of A Christmas Carol, group 1 gathers Rosemary and Angel Unawares, among others, and groups 0 and 2 spread over many islands" caption="The picture is the one from January 2026, with its title and key redone. The small labels are the originals, cut off at 15 characters." >}}

To see what was in each group, I printed the beginning of three random fragments per group (the code calls them *clusters*):

<details>
<summary>Show the code</summary>

```python
for k in range(K_OPTIMO):
    print(f"\n--- CLUSTER {k} ---")
    samples = df_chunks[df_chunks['cluster'] == k].sample(3)
    for text in samples['text_chunk']:
        print(f"- {text[:150]}...")
```

</details>

<details>
<summary>Show the output</summary>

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

It's tempting to name each territory, and the first time around I did: the continent of the supernatural, the valley of tears. But three random fragments aren't enough to justify a name, and the map suggests something more mundane.

Group 3 is, above all, *A Christmas Carol*. The ghosts are in there, but so is the fact that the corpus has the same novel in two editions, and a text that appears twice can easily form its own island. Group 1 has, among others, *Rosemary* and *Angel Unawares*, two books by the same writing duo that also appear twice each. And look at the first fragment printed for that group: "you mustn't try to hide your feelings from me, dear" is written twice in a row. In the TidyTuesday file, every line of those two books comes twice in a row, so the repetition is inside the fragments as well, and deleting the extra rows wouldn't be enough to fix it. Groups 0 and 2 gather nearly everything else, scattered over many small islands.

What you can recognize on this map, then, is books. That's reasonable, since names, places, and an author's style count for a lot in 3,000 characters. To talk about themes I'd have to remove the duplicates, read many more fragments per group, and check whether another person would give them the same name.

<span id="part-of-scrooges-redemption-is-zero-padding"></span>

## Scrooge's final climb was zero-padding

And the shape of the stories? To draw it, I project every fragment onto a single direction, the first principal component, and follow two books along it from beginning to end:

<details>
<summary>Show the code</summary>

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

{{< figure class="wide" src="/img/literary-mapping/carol-corrected-en.svg" alt="First principal component along two books. Corrected, A Christmas Carol swings between about -0.28 and -0.14 over 54 fragments and ends near -0.27; the 2026 chart ended at -0.16. Mr. Blake's Walking-Stick moves between about -0.19 and -0.09 over 17" caption="Curves read from the 2026 chart, with the edges corrected. I no longer have the original numbers." >}}

I called this picture **narrative dynamism**. The red line, *A Christmas Carol*, covers a wide range over the course of the book; the blue one, *Mr. Blake's Walking-Stick*, stays within a narrower band. In the 2026 chart, the red line climbed at the end, which went very nicely with Scrooge's redemption. It's the dotted stretch on the right.

The explanation is more prosaic. To smooth the curves, each point is averaged with its neighbors, five at a time, and at the edges there aren't enough neighbors. `np.convolve` with `mode='same'` treats those gaps as zeros, and the sum gets divided by five all the same. Since the sums here are negative, the zeros pull up the first two and last two points of each line. The original chart ended at −0.28, −0.22, and −0.16. If you divide only by the fragments that are really there, those three points land near −0.28, −0.28, and −0.27, and the climb is gone.

The vertical axis doesn't measure what I wanted either. In the first version of this essay it said "Emotional State," and that label was wrong: the first principal component is the direction in which the 1,867 fragments differ the most, and nobody told it what joy or fear is. It could be tone, period, dialogue as opposed to description, or simply which book we're in. Out of 768 directions I keep one, which is convenient for drawing but leaves out most of what the model represents. The comparison is lopsided, too: one book has 54 fragments and the other 17, so the red line gets more chances to move.

I couldn't use this curve to tell you what's worth reading or which book is boring. It helps me find the passages where the text changes, so I can go and read them.

<span id="the-closest-pair-looks-like-advertising"></span>

## The closest pair is two price lists

For the comparison between authors I take the five with the most fragments and join each pair through the two passages whose vectors are closest. There will always be a closest pair, even between authors who never read each other.

<details>
<summary>Show the code</summary>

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
<summary>Show the output</summary>

```
Analyzing connections between: ['McIntosh, Maria J. (Maria Jane)', 'Thackeray, William Makepeace', 'Finley, Martha', 'Allen, James Lane', 'Hale, Edward Everett']
```

</details>

{{< figure class="wide" src="/img/literary-mapping/closest-pairs-en.svg" alt="The ten pairs of authors ranked by how alike their two closest fragments are, from 0.81 for McIntosh and Hale, which are two price lists, to 0.75 for Thackeray and Finley" caption="The ten cosines printed by the original run." >}}

*The first version of this chart was titled an "inspiration map." Nothing here measures whether one author inspired another.*

These are the ten pairs, with the first 100 characters of each fragment:

<details>
<summary>Show the output</summary>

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

The highest, at 0.8113, pairs McIntosh with Hale. In January 2026 this essay went by those first 100 characters alone. One fragment seemed to be about bindings and the other looked like a list of contributors, so it concluded that the format had brought them together. In January 2027 an AI agent rebuilt the fragments from the same files and opened both in full. They're the same thing: book catalogs, title after title, with the format, the binding, and the price. "Cloth, gilt leaves," says one. "Cloth, gilt," says the other. Each is followed by its price.

The publishers printed those pages at the back of the books, and in McIntosh's also at the front, and my cleanup left them in. They fill, whole or in part, ten fragments out of 168 in McIntosh (two at the front, eight at the back) and five out of 120 in Hale, counting the press notices. The cosine was right, because nothing in these books is more like a catalog than another catalog. The mistake would be mine if I called it inspiration. Before looking for ideas that books share, take out the title pages, the tables of contents, and the catalogs.

<span id="a-solemn-tone-perhaps"></span>

## Another pair shares a surname

The same AI agent opened two more pairs in full. The second on the list, Finley and Hale at 0.7945, hasn't been opened, and neither have the other six. The third, Thackeray and Hale at 0.7928, doesn't look odd in the first 100 characters. Further in, Thackeray's fragment introduces "the Mulligan (of Ballymulligan)," and Hale's is about a boy named Tom Mulligan. They're two different characters by two different authors. I can't prove that the surname is what brought them together, since the model is no longer available to try without it, but it's the first thing I'd remove.

Allen and Hale, at 0.7855, were more tempting. Allen's fragment opens in the middle of a sentence about humanity's ancient romance with nature, the one behind its religion and its myths, now dying out ("that romance which for ages was…"). Hale's opens with the parable of the virgins and their lamps. From those openings, the first version of this essay heard a shared tone, ancient and solemn. The rest undoes it. In Allen, a brother and sister run across the fields in the cold, talking about their father. In Hale, a mother lights a lamp in a snowstorm and waits with her children for their father to come home by boat. What the two passages share is winter, children, and a father who is talked about and never seen.

## The map says where to read

The first version of this essay, from January 2026, ended with the sentence "The map finally matches the territory." It also said that we could draw the shape of a story with the same precision we measure galaxies. When the curve was checked, its final climb was made of zeros, and when the closest pair was opened, it was two publishers selling books.

I still believe Vonnegut that every story has a shape, and I haven't seen one here yet. To write "emotional state" on that axis I'd have to remove the duplicates, both the rows and the lines, clear out the catalogs, and compare the curve with fragments in which several people have marked the emotion. None of the three is done.

What the map did give me is an index. A high cosine says "compare these two passages." Whether one author read another is work for a historian, with dates, letters, and records of who read what. Seven of the ten pairs are still closed, starting with Finley and Hale, the second closest. In the three that were opened whole there was more than the first hundred characters let on: bindings and prices, a surname, a winter with children and a father nobody sees.

## Resources

**Dataset**: [Christmas Novels, TidyTuesday, December 30, 2025](https://github.com/rfordatascience/tidytuesday/blob/main/data/2025/2025-12-30/readme.md)  
**Models used**: `text-embedding-004` (Google), `scikit-learn`, `networkx`  
**Theoretical inspiration**: Kurt Vonnegut (1981), *Palm Sunday*, where he describes the shapes of stories

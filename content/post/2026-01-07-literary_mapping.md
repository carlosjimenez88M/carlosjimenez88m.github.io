---
math: true
author: Carlos Daniel Jiménez
date: 2026-01-07
lastmod: 2027-01-01
title: "Christmas Novels on an Embedding Map: The Closest Pair Looks Like Advertising"
description: "I mapped fragments of Christmas novels to see which authors came closest. The top match looks like publishers' advertising, not literature."
categories: ["Literary Analysis", "LLMs"]
tags: ["llms", "nlp", "literary-analysis", "semantic-mapping"]
series:
  - NLP
  - LLMs
  - Embeddings
aliases:
  - /tidytuesday/2026-01-07-literary_mapping/
images: ["/img/social/literary-mapping.png"]
socialImageAlt: "Christmas Novels on an Embedding Map: The Closest Pair Looks Like Advertising"
gist:
  holds: "The map recognizes books, and sometimes leftovers from the edition. It points to pairs of passages worth opening and reading."
  fails: "That it measures emotions, themes, or inspiration between authors. None of that was measured. It doesn't separate genres either."
  who: "An exercise of mine from January 2026, with a Google model and public-domain novels in English. No one else has read or marked the passages."
readerGuide:
  summary: "An embedding map made from 39 Christmas texts, some of them repeated. What you can recognize on it is particular books rather than themes, and the closest match among the five authors with the most fragments looks like publishers' material. It's good for deciding which passages are worth opening."
  scope: "An exploratory analysis of a small corpus with repeated books, run in January 2026 with a model the Gemini API no longer offers. Distance and projected variance need interpretation; they don't measure emotion or plot."
---

Kurt Vonnegut used to say that every story has a shape, and he would draw it, with good and ill fortune on one axis and time on the other. I wanted to see those shapes in a collection of Christmas novels. So I cut the books into 1,867 fragments, turned each one into a vector, and took the five authors with the most fragments to find out where any two of them came closest. First place went to what looks like advertising: a price list for bindings on one side, a list of contributors on the other.

To explain what a price list is doing there I have to build the map from scratch, mishaps included. I use two tools together. A **vector narrative arc** follows a single text from beginning to end through the space of embeddings, and a **literary map** lays all the fragments out on one plane. They promise a finer category than genre, something like *bohemian rock* or *slow psychological horror*, and a way to point at works worth comparing, as with Coldplay and Joe Satriani over "Viva la Vida." What the resemblance means is up to the people who read them or listen to them.

## From Vonnegut's fortune to a position in space

In *Palm Sunday* (1981), Vonnegut went back to an old idea of his: every story is unique, but its emotional patterns are recognizable, and they repeat. The "man in a hole" starts out fine, gets into trouble, and climbs out again. In "boy meets girl" everything improves when they meet, sinks when they separate, and picks up again when they reunite. Kafka's stories go "from bad to worse." And "Cinderella," the archetypal story, rises, falls, and then rises even higher.

I keep his horizontal axis, **narrative time**, and change the vertical one. Where he had fortune I put a **semantic position** calculated from embeddings, and that position has no idea what fortune is.

An embedding turns a piece of text into a point in a high-dimensional space. If $w$ is the text, the function $f$ maps it to a vector $v$:

$$v = f(w) \in \mathbb{R}^d$$

where $d$ is the model's dimension, 768 for `text-embedding-004`.

What I use is the angle. To the model, two texts are alike when their vectors, $A$ and $B$, point the same way, which is what cosine measures.


A **1** means they point in the same direction; as far as the model is concerned, they're semantic twins. A **0** means they're orthogonal, and the model finds no resemblance. A **−1** means they point in opposite directions, which isn't the same as having opposite meanings: antonyms like *hot* and *cold* usually sit close together, because they show up in similar contexts.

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

I ran this in January 2026, and since then the Gemini API has retired `text-embedding-004`. To repeat the exercise you'll need a different model, and the numbers will change with it. All the outputs in this post come from the original run.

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

These are the first rows:

![First 11 rows of the cleaned table, with id, title, author, author's age at death, text and word count: A Christmas Carol has 28,546 words and The Christmas Books of Mr. M.A. Titmarsh has 71,611](/tidytuesday/img1.png)

The table has 39 rows, but not 39 different novels, and that's going to matter on the map. *Rosemary* and *Angel Unawares* appear twice because they have two authors, and *A Christmas Carol* comes in two different editions.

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

There's nothing to see: −0.07 over 39 rows, with few authors and some repeated books. I'm leaving it in because it was part of the exercise too.

What's left is turning the text into embeddings, and for that I'll use `models/text-embedding-004`. Models can only read so much at a time, so I split each novel into blocks of up to 3,000 characters, each one starting with the last 100 of the block before. That also lets me follow how a story moves from one block to the next.

I picked this model for two reasons, neither of them romantic. The first is that it's elastic. These are "Matryoshka" embeddings, trained so that the first dimensions of the vector hold the most useful information, and you can shorten it without losing everything. The second is that I was going to be comparing fragments with one another, and I wanted a model that did well on semantic similarity, one of the things the **MTEB** benchmark measures.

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

![Table with one row per fragment: title, author, fragment number, text and the first values of its embedding, starting with A Christmas Carol](/tidytuesday/img2.png)

## Four groups, so I could read them

Embeddings are concept maps, and moving around in them is supposed to mean something. My hypothesis was that the Christmas novel spans genres, from horror to the religious representation of unity, that every book has its distinct moments, and that each moment might belong to a subgenre. If so, the fragments ought to form groups:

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

![Inertia and silhouette for k from 2 to 12, with labels in Spanish: inertia falls without a clear elbow, and silhouette goes from 0.027 at k=2 to a minimum of 0.019 at k=3 and rises to 0.057 at k=12](/img/literary-mapping/clusters-elbow-silhouette.png)

The answer is messier than the hypothesis. None of the partitions I tried, from two groups to twelve, separates the fragments well on average: inertia falls without a clear elbow, and silhouette, which could go as high as 1, never gets past 0.057. The highest score belongs to k=12, right where I stopped trying, and the lowest to k=3. The data weren't asking me for four clusters.

I'll use `k=4` anyway, knowing it's my decision and not a finding, because four groups are few enough to read one at a time and see what each of them contains.

## The clearest islands are books

The map comes from t-SNE, which tries to keep similar fragments close together:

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

![t-SNE map of the 1,867 fragments colored by cluster, with labels in Spanish: cluster 3 forms an island with the A Christmas Carol labels, cluster 1 groups Rosemary and Angel Unawares, among others, and clusters 0 and 2 spread over many islands](/img/literary-mapping/tsne-four-clusters.png)

To see what was in each group, I printed the beginning of three random fragments per cluster:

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

It's tempting to name each territory, and the first time around I did: the continent of the supernatural, the valley of tears, the hill of duty, the garden of romance. But three random fragments aren't enough to justify a name, and the map suggests something more mundane.

Cluster 3 is, above all, *A Christmas Carol*. The ghosts are in there, but so is the fact that the corpus has the same novel in two editions, and a text that appears twice can easily form its own island. Cluster 1 has, among others, *Rosemary* and *Angel Unawares*, two books by the same writing duo that also appear twice each. And look at the first fragment printed for that group: "you mustn't try to hide your feelings from me, dear" is written twice in a row. In the TidyTuesday file, every line of those two books is duplicated, so the repetition is inside the fragments as well, and deleting the extra rows wouldn't be enough to fix it. Clusters 0 and 2 gather nearly everything else, scattered over many small islands.

What you can recognize on this map, then, is books. That's reasonable, since names, places, and an author's style count for a lot in 3,000 characters. To talk about themes I'd have to remove the duplicates, read many more fragments per group, and check whether another person would give them the same name.

## Part of Scrooge's redemption is zero-padding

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

![First principal component along two books, with the last two points marked as padding: A Christmas Carol oscillates between about -0.28 and -0.14 over 54 fragments, and Mr. Blake's Walking-Stick between about -0.15 and -0.09 over 17](/img/literary-mapping/narrative-arcs-en.png)

I called this picture **narrative dynamism**. The red line, *A Christmas Carol*, covers a wide range over the course of the book; the blue one, *Mr. Blake's Walking-Stick*, stays within a narrower band. And at the end the red line climbs, which would go very nicely with Scrooge's redemption.

The explanation is more prosaic. To smooth the curves, each point is averaged with its neighbors, five at a time, and at the edges there aren't enough neighbors. `np.convolve` with `mode='same'` treats those gaps as zeros, and the sum gets divided by five all the same. Since the sums here are negative, the zeros pull up the first two and last two points of each line. If you divide only by the fragments that are really there, the last three points of *A Christmas Carol* land near −0.28, −0.28, and −0.27; the chart, read by eye, shows −0.28, −0.22, and −0.16. Nearly all of the climb is padding.

The vertical axis doesn't measure what I wanted either. In the first version of this essay it said "Emotional State," and that label was wrong: the first principal component is the direction in which the 1,867 fragments differ the most, and nobody told it what joy or fear is. It could be tone, period, dialogue as opposed to description, or simply which book we're in. Out of 768 directions I keep one, which is convenient for drawing but leaves out most of what the model represents. The comparison is lopsided, too: one book has 54 fragments and the other 17, so the red line gets more chances to move.

I couldn't use this curve to tell you what's worth reading or which book is boring. It helps me find the passages where the text changes, so I can go and read them.

## The closest pair looks like advertising

Cosine lets you weave a network, with a node for every fragment and an edge between any two that pass a threshold:

$$E_{ij} = \begin{cases} \text{similarity}(V_i, V_j) & \text{if similarity}(V_i, V_j) > \text{threshold} \\ 0 & \text{if similarity}(V_i, V_j) \leq \text{threshold} \end{cases}$$

I use a simpler version here. I take the five authors with the most fragments and join each pair through the two passages whose vectors are closest. The embedding doesn't count shared words, so closeness can come from an idea, from a style, or, in this case, from a price catalog. And there will always be a closest pair, even between authors who never read each other.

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

![The ten pairs of authors ranked by how alike their two closest fragments are, from 0.81 (McIntosh and Hale, which look like publishers' lists) to 0.75 (Thackeray and Finley)](/img/literary-mapping/author-connections-en.png)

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

The highest, at 0.8113, pairs McIntosh with Hale. Read as prose, they're nothing alike: one fragment is about money and bindings ("cloth," "gilt leaves"), and the other is a list of names that begins with Harriet Beecher Stowe. To the model, no other pair among these authors is as close.

Both look like publishers' material that survived the cleanup, one listing editions and prices, the other contributors. Neither has the fluid prose of a novel, and maybe that, the format, is what the model picked up on. The number isn't wrong, because it answered the question about similarity. The mistake would be mine if I called it inspiration.

For anyone repeating this, there's a practical lesson: before looking for ideas that books share, take out the title pages, the tables of contents, and the catalogs. The embedding, by the way, found one without being asked.

## A solemn tone, perhaps

Another pair is more tempting. Allen and Hale come out at 0.7855. Allen's fragment talks about an old romance ("that romance which for ages was…"), and Hale's recalls the parable of the virgins and their lamps. Why are they close?

In the part we can see, there are no important words in common, so perhaps the model is reacting to a tone: antiquity, solemnity, spirituality. It's an appealing reading, but it's mine, and we can only see the first 100 characters of each fragment here. To support it I'd have to read the fragments in full and check that solemn pairs, not just this one, end up closer than others.

## The map says where to read

I started this exercise wanting to see the shape of stories, the way Vonnegut drew it. What I got is more modest and, I think, more useful: an index. A high cosine between Finley and Hale doesn't say that one read the other. It says "compare these two passages," and the rest is work for a historian, with dates, letters, and records of who read what.

Using it that way takes three fixes: remove the duplicates, both the rows and the lines; clear out the catalogs; and compare the narrative axis with fragments in which several people have marked the emotion.

After that there are other things I'd like to try, and each of them would need its own validation. Recommending books by the way they travel through semantic space, whatever their genre. Pointing out where a manuscript suddenly changes region, so that someone can decide whether it's a good twist or a lost thread. Following how people's way of talking about Christmas changes from one decade to the next, with a corpus designed for that.

Every story has a shape, Vonnegut said, and I still believe it. Drawing a line isn't enough to find it. If the curve ever lines up with what those people marked, I'll be able to write "emotional state" on the axis.

## Resources

**Dataset**: [Christmas Novels, TidyTuesday, December 30, 2025](https://github.com/rfordatascience/tidytuesday/blob/main/data/2025/2025-12-30/readme.md)  
**Models used**: `text-embedding-004` (Google), `scikit-learn`, `networkx`  
**Theoretical inspiration**: Kurt Vonnegut (1981), *Palm Sunday*, where he describes the shapes of stories

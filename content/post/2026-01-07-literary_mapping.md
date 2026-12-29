---
math: true
author: Carlos Daniel Jiménez
date: 2026-01-07
title: "Christmas Novels in Embedding Space: A Map That Tells You Where to Read"
description: "An exploration of Christmas novels with embeddings, PCA, and t-SNE: the clearest groups come from books and authors, not themes, and the closest match between authors turns out to be editorial advertising."
categories: ["Literary Analysis", "LLMs"]
tags: ["llms", "nlp", "literary-analysis", "semantic-mapping"]
series:
  - NLP
  - LLMs
  - Embeddings
aliases:
  - /tidytuesday/2026-01-07-literary_mapping/
readerGuide:
  summary: "How might a vector representation help examine the development of a story? This exploration combines text preparation, semantic projections, and narrative maps to propose readings of Christmas novels."
  scope: "Exploratory literary analysis. Geometric distance and projected variance need interpretation; they are not direct measurements of emotion or plot."
---




## Post Objective

- Data cleaning and preliminary analysis process
- Following how a text moves along its length, with a PCA over embeddings
- Finding which fragments of different authors are most similar, and what that similarity means



## Intention

Understanding a story's behavior at the level of its variance is a challenge addressed by attentional engineering. Therefore, using lesser-known methods such as the **vector narrative arc** combined with a **literary map** constitutes an interesting route to address increasingly common problems.

The problems this duo solves range from defining more precise categories in user preferences (for example, *bohemian rock* or *slow psychological horror*), understanding their emotional digital footprint, to detecting plagiarism by inspiration—as in the Coldplay vs. Joe Satriani case with the song "Viva la Vida"—where graphs can point to pairs worth comparing. The verdict still belongs to someone who reads or listens to them.

Generally, this technique is not widely discussed or popularized given its hybrid approach, since it entails statistical rigor in verifying the purity of the clusters with which t-SNE maps are constructed in the context of embeddings.



## The Geometry of Meaning

Meaning can be represented as a physical location in multidimensional space by transforming text fragments into **Embeddings**.

### The Mathematics

If $w$ is our text, the embedding function $f$ transforms it into a vector $v$:

$$v = f(w) \in \mathbb{R}^d$$

Where $d$ is the model's dimension (in the case of `text-embedding-004`, $d=768$).

Embeddings have algebraic properties. If the model is good, the mathematical operation:

$$\text{Vector}(\text{King}) - \text{Vector}(\text{Man}) + \text{Vector}(\text{Woman}) \approx \text{Vector}(\text{Queen})$$

This is the classic word2vec example: it suggests that some relations (gender, hierarchy) can appear as **directions** in space. It is an approximation, not a law, and I do not test it here.

These meanings have interesting properties such that when using a similarity measure:

### The Formula

Given two text vectors $A$ and $B$, their similarity is:

$$\text{similarity}(A, B) = \cos(\theta) = \frac{A \cdot B}{\|A\| \|B\|} = \frac{\sum_{i=1}^{n} A_i B_i}{\sqrt{\sum_{i=1}^{n} A_i^2} \sqrt{\sum_{i=1}^{n} B_i^2}}$$

We obtain:

- If the result is **1**: They point in the same direction, semantic twins for the model
- If it's **0**: They are orthogonal (unrelated)
- If it's **-1**: They point in opposite directions. That is not the same as opposite meanings: antonyms like *hot* and *cold* usually end up close, because they appear in similar contexts

Up to this point, we've mentioned some classic concepts from NLP and LLM theory. From here comes the interesting part: analyzing grammatical influence in a network. Semantic graphs work to transform a series of documentations or texts into fragments that describe edges that can evaluate semantic similarity, resulting in which texts are neighbors. An edge says that two fragments are similar; it does not say that one influenced the other:

$$E_{ij} = \begin{cases} \text{similarity}(V_i, V_j) & \text{if similarity}(V_i, V_j) > \text{threshold} \\ 0 & \text{if similarity}(V_i, V_j) \leq \text{threshold} \end{cases}$$



## Vonnegut's Theory

Kurt Vonnegut in 1981 proposed a central idea about literary works: although each story is unique, emotional patterns are recognizable (on a Y-axis, which we'll call **semantic position**) and repetitive (on an X-axis, which we'll call **Narrative Time**). Vonnegut drew good and ill fortune on that Y-axis. Here I replace it with a position calculated from embeddings, and that is an important substitution: the calculated axis does not know what fortune is. Some of the patterns he found based on this theory are:

- **"Man in a Hole"**: The protagonist starts well, falls into problems, and then gets out of them
- **"Boy Meets Girl"**: Starts normal, improves with the romantic encounter, drops with separation, and rises again with reunion
- **"From Bad to Worse"**: Starts bad and ends worse—as in Kafka's works
- **"Cinderella"**: Rises, falls, and then rises even higher—the archetypal story

Now, what catches our attention is how this complements the **Narrative Arc** where events are mapped by emotion.

For the above to make sense, let's develop the following exercise based on a **tidytuesday** proposed by the R community.



## Implementation

### Loading Libraries

Let's start by loading the libraries we'll use for the exercise and predefining some data visualization standards:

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

One warning before continuing: I ran this in January 2026. `text-embedding-004` no longer appears among the models Google lists, so to repeat the exercise you will have to change the model, and the numbers will change with it. All the outputs in this post come from the original run.

### Data Loading and Feature Engineering

Next, we load the databases, apply feature engineering treatment, minimal data cleaning, and finally concatenation:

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

### Text Cleaning

Now for the text cleaning part, we applied a function built with regular expressions as follows:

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

Note that this is very specific to the texts we're dealing with, so when concatenating, this will help prevent noise from being included in the texts, allowing us to work with purer embeddings.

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

These are the first rows:

![First 11 rows of the cleaned table, with id, title, author, author's age at death, text and word count: A Christmas Carol has 28,546 words and The Christmas Books of Mr. M.A. Titmarsh has 71,611](/tidytuesday/img1.png)

The table has 39 rows, but not 39 different novels. *Rosemary* and *Angel Unawares* appear twice because they have two authors, and *A Christmas Carol* comes in two different editions. Keep this in mind: it will matter when we look at the map.

The intention of calculating authors' age at death was to look for some correlation between narrative length and age (there is a study by Rablen and Oswald suggesting that Nobel Prize winners live a little longer than nominees):

```python
grp_novel_text[['author_age_at_death','word_count']].corr()
```

```
                     author_age_at_death  word_count
author_age_at_death             1.000000   -0.070052
word_count                     -0.070052    1.000000
```

With a correlation of −0.07 and so few authors, there is no sign of a relationship.



## Creating Embeddings

Now we have a structured database, to which I intend to add one more step: aggregate or transform the text into embeddings. In this case, I'll work with `models/text-embedding-004`. Since models have a limit on how much text they read at once, I'll split each novel into blocks of 3,000 characters, which also lets me follow how a story moves from one block to the next.

Without falling into romances, I selected this embedding model for the following reasons:

**i) Dimensional Elasticity**: these models are trained so that the first dimensions of the vector concentrate the most useful information, and you can shorten it without losing everything (also known as **"Matryoshka" Embeddings**).

**ii)** Since graphs will be used to search for the idea or text segment that best describes the document cluster, I wanted a model with good results in semantic similarity tasks, such as the ones the **MTEB** benchmark measures.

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

![Table with one row per fragment: title, author, fragment number, text and the first values of its embedding, starting with A Christmas Carol](/tidytuesday/img2.png)

## Finding Optimal Clusters

Now comes an important part: after having embeddings, comes the search for their meaning. The general idea is to discover what exists in this taxonomy of texts and meanings. Remember that embeddings are concept maps where movement means something, and this is where their geometry makes sense.

Let's have a hypothesis about the Christmas Novel: it spans genres from horror to the religious representation of unity. By fragmenting the text and preserving certain elastic memory within chunks, we could find moments, and each moment could obey a subgenre. Let's see whether the vectors agree:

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

![Inertia and silhouette for k from 2 to 12, with labels in Spanish: inertia falls without a clear elbow, and silhouette goes from 0.027 at k=2 to a minimum of 0.019 at k=3 and rises to 0.057 at k=12](/img/literary-mapping/clusters-elbow-silhouette.png)

The answer is less tidy than the hypothesis. Inertia falls without a clear elbow, and silhouette never goes above 0.057 on a scale that reaches 1. In other words, **there are no well-separated groups**: the fragments form a continuum. Within that, k=12 scores highest and k=3 lowest, so the data are not asking for 4 clusters either.

I'll use `k=4` anyway, knowing that it's my choice and not a finding: four groups are few enough to read one by one and see what each one contains. The map comes from a t-SNE, which tries to keep similar fragments close:

## Literary Cartography with t-SNE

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

![t-SNE map of the 1,867 fragments colored by cluster, with labels in Spanish: cluster 3 forms an island with the A Christmas Carol labels, cluster 1 groups Rosemary and Angel Unawares, among others, and clusters 0 and 2 spread over many islands](/img/literary-mapping/tsne-four-clusters.png)

To know what is in each group, I printed three random fragments per cluster:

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

It's tempting to baptize each territory, and I did it the first time: the continent of the supernatural, the valley of tears, the hill of duty, the garden of romance. But three random fragments don't support a name, and the map suggests something more mundane:

- **Cluster 3** is, above all, *A Christmas Carol*. The ghosts are there, but so is the fact that the corpus has the same novel in two editions. A text that appears twice makes its own island.
- **Cluster 1** includes *Rosemary* and *Angel Unawares*, two books by the same couple of authors that also appear twice each.
- **Clusters 0 and 2** gather everything else, spread over many small islands.

In other words, what this map separates best is **books and authors**, more than themes. That's reasonable: names, places and an author's style weigh a lot in 3,000 characters. To talk about themes I would have to remove the duplicates, read many more fragments per group and check whether another person gives them the same name.

But the question that follows is: how do we follow the movement of each story and, finally, which ones resemble each other?



## The Behavior of a Story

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

![First principal component along two books, with labels in Spanish: A Christmas Carol oscillates between about -0.28 and -0.14 over 54 fragments, and Mr. Blake's Walking-Stick between about -0.15 and -0.09 over 17](/img/literary-mapping/narrative-arcs.png)

I called this image **Narrative Dynamism**: the red line travels a wide range along the book, and the blue one moves in a narrower band. Seen like that, *A Christmas Carol* changes semantic region more than *Mr. Blake's Walking-Stick*.

Now, what the graph does **not** say, although its Y-axis promises it:

- **It's not emotion.** The first principal component is the direction in which the 1,867 fragments differ the most. Nobody told it what joy or fear is. It could be tone, era, dialogue versus description, or simply which book it is. To call it emotional state I would have to compare it with fragments annotated by people.
- **The books don't have the same length.** One has 54 fragments and the other 17, so the red line has more opportunities to move.
- **The ends are misleading.** `np.convolve` with `mode='same'` fills with zeros what is missing at the edges. As all the values are negative, that pulls the first two and last two points of each line up. The final rise of *A Christmas Carol*, which would fit so well with Scrooge's redemption, is at least partly that artifact.

Therefore, this method doesn't determine what's worth reading or which book is boring. It does help to locate passages where the text changes, and to go and read them.

> **Important note**: with `n_components=1` I keep a single direction out of 768. It's convenient for drawing, but it leaves out most of what the model represents.



## Graph-Based Inspiration

The previous steps leave us with two things: a map that separates books and authors better than themes, and a line per book that marks where the text changes, without saying what changes. What's missing is to compare the books with each other.

For that, I look for the pairs of fragments whose vectors are closest between two authors. The embedding doesn't count shared words, but closeness doesn't say why two fragments are alike either: it may be an idea, a style or, as we'll see, a price catalog. The steps are:

1. Choosing the five authors with the most fragments
2. Comparing all the fragments of each pair of authors
3. Keeping the most similar pair of fragments for each pair of authors

With this, we can find places where two authors get close and decide whether it's worth reading them together. It doesn't prove influence: for that you need dates, letters, readings. And there will always be a most similar pair, even among authors who never read each other.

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

![Graph of the ten pairs of authors joined by their most similar fragments, with similarities between 0.75 (Thackeray and Finley) and 0.81 (McIntosh and Hale)](/img/literary-mapping/author-connections.png)

## Evidence of Similarity (Real Texts)

These are the ten pairs, with the first 100 characters of each fragment:

### 🔗 McIntosh, Maria J. ↔ Thackeray, William Makepeace
**Similarity: 0.7623**

- **McIntosh**: "d have done had her fingers trembled less. can you sing? elevated above all apprehension by the indi..."
- **Thackeray**: ", struck me with a terror which i cannot describe, and impressed me with the fact of the vast progre..."

### 🔗 McIntosh, Maria J. ↔ Finley, Martha
**Similarity: 0.7740**

- **McIntosh**: "e interrupted, for all were busy in preparing for this important day. miss donaldson was superintend..."
- **Finley**: "tiful. i'm sure everybody thinks so. don't they, papa? as far as my knowledge goes, he answered, smi..."

### 🔗 McIntosh, Maria J. ↔ Allen, James Lane
**Similarity: 0.7815**

- **McIntosh**: "could have been so rigid in his observance of a soldier's duty, yet so inexpressibly tender as a man..."
- **Allen**: ", it slipped from his hand and there was a loud clangor. she stepped quickly out upon the stone befo..."

### 🔗 McIntosh, Maria J. ↔ Hale, Edward Everett
**Similarity: 0.8113** *(The highest!)*

- **McIntosh**: "th, $3; cloth, gilt leaves, $4; morocco extra, $6. cheaper edition, with portrait and 4 plates. im. ..."
- **Hale**: "by mrs. harriet beecher stowe, mrs. a. d. t. whitney, miss lucretia hale, rev. e. e. hale, f. b. per..."

### 🔗 Thackeray, William Makepeace ↔ Finley, Martha
**Similarity: 0.7520**

- **Thackeray**: "davison! who is it? cried out miss raby, starting and turning as white as a sheet. i told her it wa..."
- **Finley**: "ry nice old fellow, returned the little girl with an arch look and smile. so i'll hang mine up. and ..."

### 🔗 Thackeray, William Makepeace ↔ Allen, James Lane
**Similarity: 0.7663**

- **Thackeray**: "me, and pledge a hand to all young friends, as fits the merry christmas time. on life's wide scene y..."
- **Allen**: "will be gratified. i know where i shall be, said the little soul whose earthly ideal was the quietin..."

### 🔗 Thackeray, William Makepeace ↔ Hale, Edward Everett
**Similarity: 0.7928**

- **Thackeray**: "the christmas books of mr. m. a. titmarsh by william makepeace thackeray contents. christmas stories..."
- **Hale**: "known to be seen sitting in this place, and the punishment would have been well bestowed. but tom mu..."

### 🔗 Finley, Martha ↔ Allen, James Lane
**Similarity: 0.7778**

- **Finley**: "ry nice old fellow, returned the little girl with an arch look and smile. so i'll hang mine up. and ..."
- **Allen**: "s, and she disliked santa claus because he resembled the deacon: she held them responsible for resem..."

### 🔗 Finley, Martha ↔ Hale, Edward Everett
**Similarity: 0.7945**

- **Finley**: "ry nice old fellow, returned the little girl with an arch look and smile. so i'll hang mine up. and ..."
- **Hale**: "ld walk back from the stable, and rather walk than not, indeed. to which we assented, having gained ..."

### 🔗 Allen, James Lane ↔ Hale, Edward Everett
**Similarity: 0.7855**

- **Allen**: "re most rapidly dying out in this civilization--the shadow of that romance which for ages was the ea..."
- **Hale**: "n those virgins arose and trimmed their lamps. and i will light them, said she aloud. that will save..."


## Interpreting the Findings

### 1. The "Structural" Finding: When AI Reads Format, Not Story

**The Case:** McIntosh vs. Hale (similarity: 0.8113, the highest)

**McIntosh text:** "...th, $3; cloth, gilt leaves, $4; morocco extra, $6. cheaper edition..."  
**Hale text:** "...by mrs. harriet beecher stowe... rev. e. e. hale, f. b. per..."

#### What happened here?

A human would say they're not similar. One talks about money and binding ("cloth", "gilt"); the other is a list of author names ("Stowe", "Hale").

For the embedding (004), however, they are the closest pair of all.

#### A possible interpretation:

The model seems to have grouped by **format**. Both are non-narrative fragments: catalogs, short lists, proper names, or figures. Neither has the fluid prose of a novel.

**The practical lesson:** the highest similarity among these authors is not a shared idea, it's **editorial advertising** that survived the cleaning. Before looking for inspiration between books, you have to remove title pages, indexes and catalogs. The embedding, incidentally, turned out to be a good way to find them.



### 2. The "Tonal" Finding: When AI Detects Solemnity

**The Case:** Allen vs. Hale (similarity: 0.7855)

**Allen text:** "...shadow of that romance which for ages was the ea..."  
**Hale text:** "...virgins arose and trimmed their lamps. and i will light them..."

#### What happened here?

Allen talks about "ancient romance." Hale cites a biblical parable (the virgins and the lamps).

The embedding puts them close, with 0.7855. The question is why.

#### A possible interpretation:

There are no important words in common in what we see, so perhaps the model is reacting to a tone: antiquity, solemnity, spirituality. It's a pleasant reading, but it's mine. The number doesn't explain its reasons, and we're only looking at 100 of the 3,000 characters of each fragment. To support it I would have to read the complete fragments and check that solemn pairs come out closer than others, not only this one.



## Conclusion: A Map That Tells You Where to Read

I started this exercise wanting to see the shape of stories, as Vonnegut drew it. What I got is more modest and, I think, more useful: a map that says where to look, and that has to be checked by reading.

### Three things I take away

#### 1. The map groups books before themes

The clearest islands belong to repeated books and to authors with a strong style. If you want themes, first take away what identifies the book.

#### 2. The model also sees the packaging

The most similar pair among the five authors was a price catalog and a list of contributors. It didn't make a mistake: it answered the question of similarity with the first thing that made those texts similar. The mistake would be mine if I called it inspiration.

#### 3. Similarity opens a question, it doesn't answer it

A high cosine between Thackeray and McIntosh doesn't say that one read the other. It says "compare these two passages". The rest is a historian's work.

### Where I would take it

These are ideas I haven't tested, and each would need its own validation:

- **Recommendation by movement**: looking for books whose path through semantic space resembles that of one you liked, beyond genre.
- **Reviewing long texts**: marking the points where a manuscript changes region abruptly, so that someone can decide whether it's a good turn or a lost thread.
- **Following a theme over time**: seeing how the way of talking about Christmas changes between decades, with a corpus designed for that.

And before any of them, three pending corrections to this one: remove the duplicates, clean the catalogs, and compare the narrative axis with emotions annotated by people.

Every story has a shape, Vonnegut said. I still believe it. What I learned here is that **drawing a line is not the same as having found that shape**.



## Resources

**Dataset**: [Christmas Novels, TidyTuesday, December 30, 2025](https://github.com/rfordatascience/tidytuesday/blob/main/data/2025/2025-12-30/readme.md)  
**Models used**: `text-embedding-004` (Google), `scikit-learn`, `networkx`  
**Theoretical inspiration**: Kurt Vonnegut (1981), *Palm Sunday*, where he describes the shapes of stories


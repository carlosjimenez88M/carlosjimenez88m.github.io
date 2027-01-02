---
author: Carlos Daniel Jiménez
date: 2026-06-16
title: "Detectable, Not Separable: Four Beatles Albums in Embedding Space (1965–1969)"
description: "Topic modeling, embeddings, and song graphs on four Beatles albums: the lyrics carry a faint trace of the album they belong to, but not enough to tell the albums apart."
categories: ["Music Analysis", "LLMs"]
tags: ["llms", "nlp", "music-analysis", "embeddings", "BERTopic", "topic-modeling", "vector-database", "graph-theory", "computational-musicology"]
series:
  - NLP
  - LLMs
  - Embeddings
  - Computational Musicology
aliases:
  - /tidytuesday/2026-06-16-beatles-evolution/
images: ["/img/social/beatles-detectable.png"]
socialImageAlt: "Detectable, Not Separable: Four Beatles Albums in Embedding Space (1965–1969)"
gist:
  holds: "The lyrics carry a trace of their album, stronger than chance."
  fails: "That the songs cluster by record: almost seven in ten links between similar songs cross from one to another."
  who: "It all comes from programs and embedding models run on the written lyrics. The music wasn't measured."
  listen:
    - { label: "In My Life", url: "https://music.apple.com/us/album/in-my-life-2026-mix/6790866923?i=6790867218" }
    - { label: "Eleanor Rigby", url: "https://music.apple.com/us/album/eleanor-rigby-2022-mix/1642995371?i=1642995456" }
    - { label: "A Day in the Life", url: "https://music.apple.com/us/album/a-day-in-the-life/1441164604?i=1441165168" }
readerGuide:
  summary: "The lyrics on four Beatles records carry a trace of the album they belong to, stronger than chance would give and too weak for the songs to group by record. Almost seven in ten links between similar songs cross from one album to another, and the songs that act as bridges change with the embedding model."
  scope: "58 songs from four albums, lyrics only. The figures, the communities, and the per-album geometry come from one embedding model; the conclusions about the albums were repeated with two more. None of this measures the music."
---

*Drive My Car* opens *Rubber Soul*. Among the other 57 songs in this corpus, the three with the most similar lyrics are all on later records: two on *Revolver* and one on *Sgt. Pepper's*.

The story we all know would lead you to expect something else. It says the Beatles went through four eras, the folk-rock introspection of *Rubber Soul*, the studio experiments of *Revolver*, the psychedelic peak of *Sgt. Pepper's*, and the mature synthesis of *Abbey Road*, and that each record is a world. In the production, the arrangements, and the way those albums were received, the story is true. What I want to know is whether it's in the lyrics too.

It is, barely. In the space where these lyrics were compared, songs from the same record sit a little closer together than chance would put them, and not close enough to form four groups.

## If each record is a world, its songs should be neighbors

The four-era story can be turned into a prediction. If each album holds its own territory, its songs have to resemble one another more than they resemble songs from the other three, and grouping all 58 by similarity should give you the records back. The question took this shape after a first look at the topics and the distances, so it isn't a prediction registered in advance. Behind it is a doubt that runs through this whole series, in [the Beatles and Pink Floyd](/post/2026-02-10-attention-windows-beatles-floyd/) and in [*Aquamosh*](/post/2026-05-20-aquamosh-quadrilingual-anatomy/): how much of a lyric an embedding can see, and what gets past it.

| Album | Year | Songs | Lines | Words |
|---|---|---|---|---|
| Rubber Soul | 1965 | 14 | 464 | 2,922 |
| Revolver | 1966 | 14 | 455 | 2,399 |
| Sgt. Pepper's Lonely Hearts Club Band | 1967 | 13 | 544 | 3,094 |
| Abbey Road | 1969 | 17 | 403 | 2,255 |
| **Total** | | **58** | **1,866** | **10,670** |

The lyrics come from the Genius API, through the `lyricsgenius` library. Searching by album didn't work: `Sgt. Pepper's` came back as a collection of 216 "tracks" that mixed in songs from *Abbey Road*, *Hey Jude*, and *Komm, gib mir deine Hand*. So I fetched them song by song, following the UK track listings and leaving out mono, stereo, and deluxe variants. Then I stripped the section markers (`[Chorus]`) and the leftovers from the page (`NNNEmbed`, "Contributors").

Each full song, and each line on its own, became a 3,072-dimension vector through `text-embedding-3-large`. The 58 song vectors went into a ChromaDB collection that compares them by cosine:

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

The query for *Drive My Car* returned this:

```
Nearest neighbours of 'Drive My Car' (Rubber Soul):
   And Your Bird Can Sing      Revolver        cos_dist=0.421
   Got to Get You into My Life Revolver        cos_dist=0.438
   A Day in the Life           Sgt. Pepper's   cos_dist=0.449
```

One song doesn't settle anything. All 58 have to answer the same question.

## The record leaves a trace, but the songs don't form four groups

Laid out on a plane, the 58 songs look like this:

![Left, a t-SNE projection of the 58 songs, with the colors of the four albums mixed together. Right, a similarity matrix between the album centroids](/tidytuesday/2026-06-16-beatles-evolution/fig3_semantic_map.png)

The colors mix. A two-dimensional map distorts distances, though, so the numbers computed on the full vectors count for more. The **silhouette** compares how close each song is to the songs on its own record and to those on the nearest other record. It approaches 1 when the songs are much closer to their own group, and stays near zero when the two distances are about the same. For the albums, it's −0.011.

The other test needs a network. Every song is a node, and two songs are joined if either one is among the five most similar to the other. That makes 231 edges, weighted by cosine, with no song cut off from the rest. (Requiring the similarity to be mutual would have left only 59.) On that network, the **modularity** Q measures how much of the edge weight stays inside the groups, beyond what you'd expect from how strongly each song is connected overall:

```python
G = build_knn_graph(cosine_similarity(song_emb), songs, k=5)
comms = nx.community.louvain_communities(G, weight="weight", seed=42)
Q_comm  = nx.community.modularity(G, comms, weight="weight")              # 0.348
Q_album = nx.community.modularity(G, album_partition, weight="weight")    # 0.060
ari = adjusted_rand_score(album_labels, community_labels)                 # 0.090
```

Dividing the songs by record gives 0.060, next to nothing. The question is whether that next-to-nothing is noise, so the album labels were shuffled 1,000 times and the calculation repeated:

| Measure | Observed | With shuffled labels | p |
|---|---|---|---|
| Album silhouette | −0.011 | −0.024 ± 0.005 | 0.004 |
| Album modularity Q | 0.060 | −0.017 ± 0.026 | 0.007 |
| Share of edges between different albums | 0.688 | 0.761 ± 0.024 | z = −3.0 |

![Bars comparing the observed silhouette and album modularity with their means under shuffled labels. Both observed values are close to zero and above those means](/tidytuesday/2026-06-16-beatles-evolution/fig6_permutation.png)

All three measures move away from chance in the same direction: songs from the same record seek each other out a little more than they would by accident. The size of that "little" is what changes the conclusion. Of all the edges, 69% join songs from different albums, where chance would have given 76%. A p of 0.004 says that shuffling the labels rarely gives a silhouette like that one. It doesn't say you could use it to place a song.

The centroids, which reduce each record to a single point, don't describe a march forward either. The distance from one album to the next is almost constant: 0.094, 0.109, and 0.101. The two that lie farthest apart are *Rubber Soul* and *Sgt. Pepper's* (similarity 0.861), released two years apart. *Revolver* and *Abbey Road*, with three years between them, are among the closest (0.903).

## The songs do form groups, and the groups cut across the records

Suppose you don't impose the albums and let the Louvain algorithm look for the groups. It finds a partition with Q = 0.348. Louvain has a head start, since its whole job is to search for the division with the highest Q, and that 0.348 wasn't compared with random networks here. What's informative is how little its groups coincide with the records. The adjusted Rand index (ARI), which is 1 when two partitions are identical and close to zero when they agree by accident, comes to 0.090. Normalized mutual information (NMI) is 0.208.

![Left, the album composition of the five Louvain communities. Right, the modularity of the album partition (0.060) and of the Louvain partition (0.348)](/tidytuesday/2026-06-16-beatles-evolution/fig4_community_composition.png)

The calendar does show through in two of those groups. One holds eight songs from *Rubber Soul* and five from *Revolver*, with none from *Abbey Road*. Another has seven from *Sgt. Pepper's* and eight from *Abbey Road*, with none from *Rubber Soul*. Early and late pull apart a little. The records don't.

All of this could be a quirk of OpenAI's model, so the test was run again with Google's `gemini-embedding-001` and with `all-mpnet-base-v2`, a smaller open model:

| Metric | OpenAI `3-large` (3072d) | Google `gemini-embedding-001` (3072d) | `all-mpnet-base-v2` (768d) |
|---|---|---|---|
| Silhouette (album separability) | −0.011 (p=0.006) | −0.016 (p=0.044) | −0.015 (p=0.008) |
| Album-partition modularity Q | 0.060 | **0.013** | 0.066 |
| Louvain modularity Q | 0.348 | 0.435 | 0.378 |
| Community↔album ARI | 0.090 | 0.028 | 0.057 |
| Cross-album edge fraction | 0.688 | 0.733 | 0.683 |
| Agreement with OpenAI (Spearman ρ) | — | 0.665 | 0.613 |

The replication used 500 permutations, which is why the p for OpenAI's silhouette is 0.006 here instead of 0.004; the observed value is the same. In all three models the silhouette sits near zero and comes out higher than it does with shuffled labels, and between 68% and 73% of the edges cross from one record to another. Three models don't stand in for every model there is, but the result isn't an OpenAI oddity. Gemini separates the albums even less, with a Q of 0.013, and its centroids move about 0.022 per step, where OpenAI's moved close to 0.10.

## Which songs bridge the records depends on the model

With so many edges running between records, the next question is which songs join one part of the network to another.

![Similarity network of the 58 songs. Color shows the album and node size shows betweenness; five songs are labeled](/tidytuesday/2026-06-16-beatles-evolution/fig5_song_graph.png)

The [interactive version](/tidytuesday/2026-06-16-beatles-evolution/beatles_song_graph.html) shows each song's title, album, and community when you hover over it. The large nodes have the highest **betweenness**, meaning that more of the shortest paths between other songs run through them. (The more alike two songs are, the shorter the edge that joins them.) With OpenAI's model, two songs pull away from the rest:

| Song | Album | Betweenness | Share of edges to other albums |
|---|---|---|---|
| A Day in the Life | Sgt. Pepper's | 0.262 | 0.62 |
| Got to Get You into My Life | Revolver | 0.253 | 0.78 |
| And Your Bird Can Sing | Revolver | 0.080 | 0.75 |
| Girl | Rubber Soul | 0.061 | 0.77 |
| With a Little Help from My Friends | Sgt. Pepper's | 0.054 | 0.64 |
| You Never Give Me Your Money | Abbey Road | 0.048 | 0.73 |

It's a tempting coincidence, because both are easy to hear as hinges. In *Got to Get You into My Life* I see the bridge outward. McCartney disguises an ode to marijuana as a love song and wraps it in Stax and Motown brass. It keeps the words of pop romance, which tie it to the earlier songs, while it opens the door to other genres and to a countercultural subtext.

*A Day in the Life* is the bridge inward, and it's built like one. Lennon's verses, which start from newspaper stories, collide with McCartney's domestic fragment, and what joins them is a 24-bar orchestral crescendo and the final piano chord. The *ready-made* and *musique concrète* enter mass-market pop. I hear it as the last great collaboration between the two of them, and also as a manifesto for the collage that later, on the White Album and in the *Abbey Road* medley, leaves the pieces side by side.

That reading rests on the history of the songs. The graph didn't discover it, and the other models don't repeat it. With OpenAI, the two songs lead the list for any number of neighbors from 3 to 8, although the lower places shift. With Gemini, neither one makes the top five, and the three in front are *For No One*, *Here, There and Everywhere*, and *You Never Give Me Your Money*. With the open model, *You Never Give Me Your Money* wins, *Got to Get You into My Life* comes fourth, and *A Day in the Life* is missing again. No song makes the top five in all three. *For No One* and *Here, There and Everywhere* are ballads, so the broader idea that the bridges are the most eclectic songs doesn't survive either.

## *Sgt. Pepper's* holds together and *Abbey Road* scatters

That the songs don't form four groups doesn't tell you which records hold together better. Here are two measures on songs and one on lines:

| Album | Mean similarity among its songs | Songs whose nearest neighbor is on the same record | Mean similarity between consecutive lines of a song |
|---|---|---|---|
| Rubber Soul | 0.459 | 0.500 | 0.359 |
| Revolver | 0.450 | 0.214 | 0.354 |
| Sgt. Pepper's | 0.481 | 0.615 | 0.335 |
| Abbey Road | 0.399 | 0.118 | 0.414 |

On *Sgt. Pepper's*, eight of the 13 songs have their nearest neighbor on the same album. That's what you'd hope for from a concept record, although its lead over *Rubber Soul* in mean similarity is slim. On *Abbey Road* it happens with only two of 17. It fits a record whose second side gathers scraps by different authors, Lennon's *Mean Mr. Mustard* and *Polythene Pam* among them, and which closes with *Her Majesty*, a McCartney offcut.

The last column runs the other way. *Abbey Road* has the lowest average similarity between songs and the highest between one line of a song and the next. The number doesn't say why, and a lyric that repeats the same line pushes it up too.

## The topics don't follow the calendar either

Maybe the evolution is in what the songs are about, and overall similarity misses it. Each record has only 403 to 544 lines, too few for a topic model of its own, so a single BERTopic was fitted over all 1,866 and the four records can be compared on the same topics. (NumPy 2.4 in this environment ruled out `numba`, and UMAP with it, so PCA did the reduction and HDBSCAN the clustering, both from scikit-learn; `gpt-4o-mini` named the topics.)

![Heatmap of the weight of the twelve main topics on each album, next to the topic entropy per album](/tidytuesday/2026-06-16-beatles-evolution/fig1_topic_profile.png)

| Album | Topics present | Weight of the top topic | Topic entropy (0–1) |
|---|---|---|---|
| Rubber Soul | 14 | 0.346 | 0.795 |
| Revolver | 13 | 0.420 | 0.766 |
| Sgt. Pepper's | 17 | 0.330 | 0.822 |
| Abbey Road | 19 | 0.429 | 0.719 |

If the lyrics had been growing more diverse, entropy would climb from record to record. It goes up and down. *Sgt. Pepper's* is the most varied, and *Abbey Road*, the last one, is the most concentrated: 43% of its clustered lines fall in a single topic, spread over 14 songs.

That topic, *Ambition and Heartbreak*, is the largest on all four albums and holds 303 of the 805 lines the model managed to cluster. With an instrument like this I can say that no trend shows up, and not much more. About 57% of the lines were left without a topic, and the names aren't evidence on their own: *violence and desperation* and *unity and togetherness* are both made up entirely of lines from *Come Together*.

## Two vocabulary ratios rise with each record; in the songs, the rise can't be told from noise

Of everything measured, only two vocabulary ratios climb from record to record. They don't depend on any embedding, because they're counted on the text, with all the lyrics of each record pooled together:

| Album | Distinct words / total (TTR) | Hapax ratio |
|---|---|---|
| Rubber Soul | 0.156 | 0.364 |
| Revolver | 0.208 | 0.411 |
| Sgt. Pepper's | 0.231 | 0.531 |
| Abbey Road | 0.235 | 0.538 |

The **TTR**, or type-token ratio, divides the distinct words by the total, so it also depends on how long the text is. **Hapaxes** are the words that appear only once, and here their ratio is taken over the distinct words: on *Sgt. Pepper's* and *Abbey Road*, more than half of the vocabulary is used once on the entire record. What climbs is the ratio. The number of distinct words doesn't: *Abbey Road* has fewer than *Sgt. Pepper's*. The correlation with release order is 0.93 for TTR and 0.95 for hapaxes, both rounded. That's four points, and with four points any steady climb gives a high correlation.

![Left, TTR and hapax ratio by album, both rising. Right, the hapax ratio of each song, widely scattered within every album](/tidytuesday/2026-06-16-beatles-evolution/fig2_lexical_diversification.png)

The right panel goes down to the song, and there the climb gets lost in the scatter. A regression over all 58, which accounts for length because a long lyric repeats more words, gives this:

| Measure | β (release order) | p | 
|---|---|---|
| TTR ~ order + log(tokens) | +0.002 | **0.88** (n.s.) |
| Hapax ratio ~ order + log(tokens) | +0.034 | **0.15** (n.s.) |

With 58 songs, neither slope can be told from noise. Anyone who stops at the four album figures will say the Beatles wrote richer and richer lyrics. The songs don't support that claim, and they don't rule out a small effect.

## Maybe the words stopped circulating

Both ratios can rise from one record to the next without any song getting richer. It's enough for the songs to share fewer words. I take that as a hypothesis about how they wrote.

Until the mid-sixties, Lennon and McCartney composed *eyeball to eyeball*, finishing each other's lines. A method like that recirculates language: the same words and the same rhymes pass from song to song because they come out of the same bank. The band stopped touring in 1966, and after India, in 1968, each author wrote separately and brought in pieces that the others recorded almost as session players. The common bank would have split into private ones. *Rubber Soul*, with the lowest TTR, would still be the record of the common bank, and *Abbey Road* the record of authors who no longer blend.

The data are compatible with that story and don't prove it. Testing it would mean measuring how many words the songs on each record share, allowing for their length, and comparing them by who wrote them. The creative divorce, besides, belongs to 1968 and to an album that isn't in this corpus.

## One vector per song can't tell what the words are doing

Albums that don't separate in this space are no proof that the lyrics stood still. A model like this one learns from the company words keep, Firth's old idea (1957), and that makes it good at recognizing register, the British-pop English that all four records share. It has a harder time with what the author does with that English, and much of the turn of 1966 and 1967 happened there.

The nearest neighbors of *Got to Get You into My Life* are *Here, There and Everywhere*, *In My Life*, and *If I Needed Someone*. Those are love songs, and going by the words it's in the right place. The marijuana leaves no trace on that list. Frege distinguished between the sense of an expression and the thing it refers to, and here the model keeps the first. As for *I Am the Walrus*, which Lennon wrote in part to defeat the critics dissecting his lyrics, I would expect it to register as odd vocabulary within the same register. It isn't on any of these four records, and I didn't embed it.

In other songs the novelty is the procedure. *Being for the Benefit of Mr. Kite!* comes almost word for word from an 1843 circus poster. "I read the news today" can report an event or open a collage, and as a line on its own it will have the same vector either way.

The model reduces each song to a single point, and the breaks inside the song can get lost in it. The centroids then average those points. Part of the continuity I see between the records may come from there, and the case to test it on would be *Happiness Is a Warm Gun*, three fragments welded together across changing time signatures, which stayed out because it belongs to the White Album.

## Before you call it an era, ask whether it separates from the rest

"Songs from the same record are closer than chance would put them" and "the songs group by record" sound like the same claim. In this embedding space, with these 58 songs, the first holds and the second doesn't. I propose asking the two questions separately before saying that a record or a period is a world apart, and publishing the size of the effect next to the p-value. If a trend shows up in four album figures, look for it in the songs as well. And if the story rests on one particular song, check whether another model picks it.

That last step cost me the prettiest part. Two hinge songs, one from 1966 and one from 1967, at the center of the network, made a perfect ending, and with Gemini neither one is in the top five. I still hear them as hinges. I can no longer say the graph agrees with me.

Lyrics don't carry the arrangements, the production, or the harmony. What comes next is to put audio embeddings beside the text ones and ask the same two questions again.

---

*Previous in series: [The Threshold Sets the Number: Embedding Similarity in the Beatles and Pink Floyd](/post/2026-02-10-attention-windows-beatles-floyd/) · [When Lyrics Change Language: An Embedding Study of Aquamosh](/post/2026-05-20-aquamosh-quadrilingual-anatomy/).*

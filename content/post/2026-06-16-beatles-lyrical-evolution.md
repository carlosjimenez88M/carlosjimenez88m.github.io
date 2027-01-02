---
author: Carlos Daniel Jiménez
date: 2026-06-16
lastmod: 2027-01-01
title: "Do the Beatles' Four Eras Show Up in Their Lyrics? Barely"
description: "I compared the lyrics of 58 Beatles songs with three embedding models. They carry a faint trace of their album, and not enough to sort the songs back into records."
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
socialImageAlt: "Do the Beatles' Four Eras Show Up in Their Lyrics? Barely"
editorialNote:
  date: "January 1, 2027"
  text: "The album test was run again on the saved vectors, with 20,000 shuffles and in all three models. With Gemini, two of its three measures can't be told from chance, which this essay didn't say. Repeated lines explain why Abbey Road came first in similarity between consecutive lines. The figures were redrawn in each language."
gist:
  holds: "The lyrics carry a trace of their album, stronger than chance: clear in two of the three models, marginal in the third."
  fails: "That the songs cluster by record: in the three models, between 68% and 73% of the links between similar songs cross from one to another. Chance would give about 76%."
  who: "Programs and embedding models compared the written lyrics, and an AI agent ran the January 2027 recheck. An AI also drafted the readings of particular songs, and I checked them. The music wasn't measured."
  listen:
    - { label: "In My Life", url: "https://music.apple.com/us/album/in-my-life-2026-mix/6790866923?i=6790867218" }
    - { label: "Eleanor Rigby", url: "https://music.apple.com/us/album/eleanor-rigby-2022-mix/1642995371?i=1642995456" }
    - { label: "A Day in the Life", url: "https://music.apple.com/us/album/a-day-in-the-life/1441164604?i=1441165168" }
readerGuide:
  summary: "The lyrics on four Beatles records carry a trace of the album they belong to, too weak for the songs to group by record. Around seven in ten links between similar songs cross from one album to another. The trace is clear in two models and marginal in the third, and the songs that act as bridges change with the model."
  scope: "58 songs from four albums, lyrics only. The groups, the network, and the topics in the figures come from one embedding model; the tests on the albums were repeated with two more. None of this measures the music."
  resources:
    - label: "Code, vectors, and results, without lyrics"
      url: "https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/tree/master/tidytuesday/beatles-evolution-analysis"
---

*Drive My Car* opens *Rubber Soul*. I asked an OpenAI model which three lyrics, among the other 57 songs in this corpus, are most like it. All three are on later records: two on *Revolver* and one on *Sgt. Pepper's*.

The story we all know would lead you to expect something else. It says the Beatles went through four eras, the folk-rock introspection of *Rubber Soul*, the studio experiments of *Revolver*, the psychedelic peak of *Sgt. Pepper's*, and the mature synthesis of *Abbey Road*, and that each record is a world. In the production, the arrangements, and the way those albums were received, the story is true. What I want to know is whether it's in the lyrics too.

It is, barely. An *embedding* model turns each lyric into a list of numbers, a point in a space where similar texts should land close together. In that space, songs from the same record sit a little closer than chance would put them, and not close enough to form four groups.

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

Each full song, and each line on its own, became a vector of 3,072 numbers through OpenAI's `text-embedding-3-large`. The 58 song vectors went into ChromaDB, a database that finds the nearest ones by cosine, the measure of how closely two vectors point the same way:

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

The query for *Drive My Car* returned this:

```
Nearest neighbours of 'Drive My Car' (Rubber Soul):
   And Your Bird Can Sing      Revolver        cos_dist=0.421
   Got to Get You into My Life Revolver        cos_dist=0.438
   A Day in the Life           Sgt. Pepper's   cos_dist=0.449
```

The two other models I bring in further on put *Girl*, from the same record, in second place. One song doesn't settle anything. All 58 have to answer the same question.

## The record leaves a trace, but the songs don't form four groups

To draw the 58 songs I used t-SNE, a method that flattens the vectors into two dimensions and tries to keep neighbors together:

{{< figure class="wide" src="/img/beatles-four-albums/song-map-en.svg" alt="Map of the 58 songs, one dot each, colored by record. The colors of the four records are mixed all over the map" caption="t-SNE projection of the OpenAI vectors, recomputed in January 2027 with the same settings." >}}

The colors mix. A flat map distorts distances, though, so the numbers computed on the full vectors count for more. The **silhouette** compares how close each song is to the songs on its own record and to those on the nearest other record. It approaches 1 when the songs are much closer to their own group, and stays near zero when the two distances are about the same. For the albums, it's −0.011.

The other test needs a network. Every song is a node, and two songs are joined if either one is among the five most similar to the other. That makes 231 edges, weighted by cosine, with no song cut off from the rest. (Requiring the similarity to be mutual would have left only 59.) On that network, the **modularity** Q measures how much of the edge weight stays inside the groups, beyond what you'd expect from how strongly each song is connected overall:

```python
G = build_knn_graph(cosine_similarity(song_emb), songs, k=5)
comms = nx.community.louvain_communities(G, weight="weight", seed=42)
Q_comm  = nx.community.modularity(G, comms, weight="weight")              # 0.348
Q_album = nx.community.modularity(G, album_partition, weight="weight")    # 0.060
ari = adjusted_rand_score(album_labels, community_labels)                 # 0.090
```

Dividing the songs by record gives 0.060, next to nothing. The question is whether that next-to-nothing is noise. To find out, the album labels were shuffled 20,000 times and the calculation repeated. The p is the share of shuffles that did as well as the real records, or better:

| Measure | Observed | With shuffled labels | p |
|---|---|---|---|
| Album silhouette | −0.011 | −0.024 ± 0.005 | 0.003 |
| Album modularity Q | 0.060 | −0.018 ± 0.025 | 0.002 |
| Share of edges between different albums | 0.688 | 0.761 ± 0.025 | 0.004 |

All three measures move away from chance in the same direction: songs from the same record seek each other out a little more than they would by accident. The size of that "little" is what changes the conclusion. Of all the edges, 69% join songs from different albums, where chance would have given 76%. A p of 0.003 says that shuffling the labels rarely gives a silhouette like that one. It doesn't say you could use it to place a song.

Part of the trace is one song recorded twice. The reprise of *Sgt. Pepper's* goes back to the title song, and each is the other's nearest neighbor. Without the reprise, the silhouette drops to −0.016 and its p rises to 0.034. The trace gets fainter, but it's still there.

The centroids, which reduce each record to the average of its songs, don't describe a march forward either. The distance from one album to the next is almost constant: 0.094, 0.109, and 0.101. The two that lie farthest apart are *Rubber Soul* and *Sgt. Pepper's* (similarity 0.861), released two years apart. *Revolver* and *Abbey Road*, with three years between them, are among the closest (0.903).

## The songs do form groups, and the groups cut across the records

Suppose you don't impose the albums and let Louvain look for the groups. Louvain is an algorithm that searches a network for the division with the highest Q, so its 0.348 comes with a head start, and here it wasn't compared with random networks. What's informative is how little its five groups coincide with the records. The adjusted Rand index (ARI), which is 1 when two partitions are identical and close to zero when they agree by accident, comes to 0.090.

{{< figure class="wide" src="/img/beatles-four-albums/groups-by-record-en.svg" alt="The five groups Louvain found, with one square per song colored by record. All of them mix three or four records" caption="No group belongs to a single record. Two of them lean early or late." >}}

The calendar does show through in the two largest groups. One holds eight songs from *Rubber Soul* and five from *Revolver*, with none from *Abbey Road*. Another has seven from *Sgt. Pepper's* and eight from *Abbey Road*, with none from *Rubber Soul*. Early and late pull apart a little. The records don't.

All of this could be a quirk of OpenAI's model, so the test was run again with Google's `gemini-embedding-001` and with `all-mpnet-base-v2`, a smaller open model:

| Metric | OpenAI `3-large` | Google `gemini-embedding-001` | `all-mpnet-base-v2` |
|---|---|---|---|
| Album silhouette | −0.011 (p = 0.003) | −0.016 (p = 0.041) | −0.015 (p = 0.004) |
| The same, without the reprise | −0.016 (p = 0.034) | −0.018 (p = 0.111) | −0.016 (p = 0.008) |
| Album modularity Q | 0.060 (p = 0.002) | 0.013 (p = 0.161) | 0.066 (p = 0.001) |
| Share of edges between albums | 0.688 (p = 0.004) | 0.733 (p = 0.182) | 0.683 (p = 0.003) |
| Louvain modularity Q | 0.348 | 0.435 | 0.378 |
| ARI between Louvain's groups and the albums | 0.090 | 0.028 | 0.057 |

{{< figure class="wide" src="/img/beatles-four-albums/links-vs-chance-en.svg" alt="Share of links that join songs from different records: 69% with OpenAI, 73% with Gemini and 68% with all-mpnet-base-v2. Chance gives 76%. Only Gemini's value falls inside the band that holds 95% of the shuffles" caption="Gemini's dot sits inside the band: on this measure, its trace can't be told from a random split." >}}

In all three models the silhouette sits near zero and most edges cross from one record to another, so none of them separates the albums. The trace is less firm. OpenAI's model and the open one find it on all three measures. With Gemini, only the silhouette clears chance, by a narrow margin, and without the reprise it doesn't either.

## Which songs bridge the records depends on the model

With so many edges running between records, the next question is which songs join one part of the network to another.

{{< figure class="wide" src="/img/beatles-four-albums/song-network-en.svg" alt="Network of the 58 songs, colored by record. The two largest dots, those with the highest betweenness, are A Day in the Life and Got to Get You into My Life" caption="Drawn with OpenAI's vectors. Position on the plane has no meaning of its own." >}}

The [interactive version](/tidytuesday/2026-06-16-beatles-evolution/beatles_song_graph.html) shows each song's title, album, and community when you hover over it. The large nodes have the highest **betweenness**, meaning that more of the shortest paths between other songs run through them. (The more alike two songs are, the shorter the edge that joins them.) With OpenAI's model, two songs pull away from the rest:

| Song | Album | Betweenness | Share of edges to other albums |
|---|---|---|---|
| A Day in the Life | Sgt. Pepper's | 0.262 | 0.62 |
| Got to Get You into My Life | Revolver | 0.253 | 0.78 |
| And Your Bird Can Sing | Revolver | 0.080 | 0.75 |
| Girl | Rubber Soul | 0.061 | 0.77 |
| With a Little Help from My Friends | Sgt. Pepper's | 0.054 | 0.64 |
| You Never Give Me Your Money | Abbey Road | 0.048 | 0.73 |

It's a tempting coincidence, because both are easy to hear as hinges. *Got to Get You into My Life* is the bridge outward. McCartney disguises an ode to marijuana as a love song and wraps it in Stax and Motown brass. It keeps the words of pop romance, which tie it to the earlier songs, while it opens the door to other genres and to a countercultural subtext.

*A Day in the Life* is the bridge inward, and it's built like one. Lennon's verses, which start from newspaper stories, collide with McCartney's domestic fragment, and what carries one into the other is a 24-bar orchestral crescendo. It can be heard as the last great collaboration between the two of them, and also as a manifesto for the collage that later, on the White Album and in the *Abbey Road* medley, leaves the pieces side by side.

That reading, which an AI drafted and I checked, rests on the history of the songs. The graph didn't discover it, and the other models don't repeat it. With OpenAI, the two songs lead the list for any number of neighbors from 3 to 8, although the lower places shift. With Gemini, neither one makes the top five, and the three in front are *For No One*, *Here, There and Everywhere*, and *You Never Give Me Your Money*. With the open model, *You Never Give Me Your Money* wins, *Got to Get You into My Life* comes fourth, and *A Day in the Life* is missing again. Those lists use five neighbors per song, and with five no song makes the top five in all three. The closest is *You Never Give Me Your Money*, sixth with OpenAI. With three neighbors or with eight, it does make all three lists. *For No One* and *Here, There and Everywhere* are ballads, so the broader idea that the bridges are the most eclectic songs doesn't survive either.

## *Sgt. Pepper's* holds together and *Abbey Road* scatters

That the songs don't form four groups doesn't tell you which records hold together better. Here are two measures on songs and two on lines, with OpenAI's model:

| Album | Mean similarity among its songs | Songs whose nearest neighbor is on the same record | Mean similarity between consecutive lines | The same, without identical pairs |
|---|---|---|---|---|
| Rubber Soul | 0.459 | 7 of 14 | 0.359 | 0.338 |
| Revolver | 0.450 | 3 of 14 | 0.354 | 0.325 |
| Sgt. Pepper's | 0.481 | 8 of 13 | 0.335 | 0.313 |
| Abbey Road | 0.399 | 2 of 17 | 0.414 | 0.337 |

On *Sgt. Pepper's*, eight of the 13 songs have their nearest neighbor on the same album, and two of those eight are the title song and its reprise. It's what you'd hope for from a concept record, and it also has the highest share with the other two models. Its lead in mean similarity, slim here, disappears with both of them.

*Abbey Road* has the lowest mean similarity in all three models. Only two of its 17 songs have their nearest neighbor at home, and five with each of the other models. It fits a record whose second side gathers scraps by different authors, Lennon's *Mean Mr. Mustard* and *Polythene Pam* among them, and which closes with *Her Majesty*, a McCartney offcut.

Between one line and the next, *Abbey Road* seems to be the record that holds together best, with 0.414. That's repetition. In 45 of its 386 consecutive pairs the same line comes twice, against 14 to 19 on the other records. Without those pairs it falls to 0.337, level with *Rubber Soul*. Repeated lines also decided the winner when I [compared it with *The Dark Side of the Moon*](/post/2026-02-10-attention-windows-beatles-floyd/).

## The topics don't follow the calendar either

Maybe the evolution is in what the songs are about, and overall similarity misses it. To look for it I used BERTopic, a topic model: it groups similar lines and calls each group a topic. Each record has only 403 to 544 lines, too few for a model of its own, so a single one was fitted over all 1,866 and the four records can be compared on the same topics. (PCA reduced the vectors and HDBSCAN grouped them; UMAP, BERTopic's usual choice, didn't run in this environment. `gpt-4o-mini` named the topics.)

{{< figure class="wide" src="/img/beatles-four-albums/topics-by-record-en.svg" alt="Table of the twelve heaviest topics by record. Ambition and Heartbreak leads on all four, with 35, 42, 33 and 43 percent of the clustered lines" caption="The model that wrote the names gave two different groups the same one, Love and relationships." >}}

| Album | Topics present | Weight of the top topic | Topic entropy (0–1) |
|---|---|---|---|
| Rubber Soul | 14 | 0.346 | 0.795 |
| Revolver | 13 | 0.420 | 0.766 |
| Sgt. Pepper's | 17 | 0.330 | 0.822 |
| Abbey Road | 19 | 0.429 | 0.719 |

Entropy measures how evenly a record's lines are spread over its topics: 0 if they all fell into one, 1 if they were split equally. If the lyrics had been growing more diverse, it would climb from record to record. It goes up and down. *Sgt. Pepper's* spreads its lines the most, and *Abbey Road*, the last one, concentrates them the most: 43% of its clustered lines fall in a single topic, spread over 14 songs.

That topic, *Ambition and Heartbreak*, is the largest on all four albums and holds 303 of the 805 lines the model managed to cluster. The other 57% of the lines were left without a topic. With an instrument like this I can say that no trend shows up, and not much more. The names aren't evidence either: *violence and desperation* and *unity and togetherness* are both made up entirely of lines from *Come Together*.

## Two vocabulary ratios rise with each record; in the songs, the rise can't be told from noise

Of everything measured, two vocabulary ratios climb from record to record. They don't depend on any embedding: they're counted on the text, with all the lyrics of each record pooled together:

| Album | Distinct words / total (TTR) | Hapax ratio |
|---|---|---|
| Rubber Soul | 0.156 | 0.364 |
| Revolver | 0.208 | 0.411 |
| Sgt. Pepper's | 0.231 | 0.531 |
| Abbey Road | 0.235 | 0.538 |

The **TTR**, or type-token ratio, divides the distinct words by the total, so it also depends on how long the text is. **Hapaxes** are the words that appear only once, and here their ratio is taken over the distinct words: on *Sgt. Pepper's* and *Abbey Road*, more than half of the vocabulary is used once on the entire record. What climbs is the ratio. The number of distinct words doesn't: *Abbey Road* has fewer than *Sgt. Pepper's*. The correlation with release order is 0.93 for TTR and 0.95 for hapaxes, both rounded. That's four points, and with four points any steady climb gives a high correlation.

{{< figure class="wide" src="/img/beatles-four-albums/words-used-once-en.svg" alt="Hapax ratio by record, rising from 0.36 to 0.54, over the ratio of each of the 58 songs, which are widely scattered and overlap across records" caption="The black line pools all the lyrics of a record. Each dot is a song, and the dots overlap from one record to the next." >}}

The dots go down to the song, and there the climb gets lost in the scatter. A regression over all 58, which accounts for length because a long lyric repeats more words, gives this. β is how much the ratio changes from one record to the next:

| Measure | β | 95% interval | p |
|---|---|---|---|
| TTR | +0.002 | −0.025 to +0.029 | 0.88 |
| Hapax ratio | +0.034 | −0.012 to +0.079 | 0.15 |

With 58 songs, neither slope can be told from noise. Anyone who stops at the four album figures will say the Beatles wrote richer and richer lyrics. The songs don't support that claim, and they don't rule out a small effect.

## Maybe the words stopped circulating

Both ratios can rise from one record to the next without any song getting richer. It's enough for the songs to share fewer words. I have a hypothesis about why they would, and it has to do with how they wrote.

Until the mid-sixties, Lennon and McCartney composed *eyeball to eyeball*, finishing each other's lines. A method like that recirculates language: the same words and the same rhymes pass from song to song because they come out of the same bank. The band stopped touring in 1966, and after India, in 1968, each author wrote separately and brought in pieces that the others recorded almost as session players. The common bank would have split into private ones. *Rubber Soul*, with the lowest TTR, would still be the record of the common bank, and *Abbey Road* the record of authors who no longer blend.

The data are compatible with that story and don't prove it. Testing it would mean measuring how many words the songs on each record share, allowing for their length, and comparing them by who wrote them. The creative divorce, besides, belongs to 1968 and to an album that isn't in this corpus.

## One vector per song can't tell what the words are doing

Albums that don't separate in this space are no proof that the lyrics stood still. A model like this one learns from the company words keep, Firth's old idea (1957). That should make it good at recognizing register, the British-pop English that all four records share, and worse at noticing what the author does with it. Much of the turn of 1966 and 1967 happened there.

With OpenAI's model, the nearest neighbors of *Got to Get You into My Life* are *Here, There and Everywhere*, *In My Life*, and *If I Needed Someone*. (The first and the last also make the top three with the other two models.) Those are love songs, and going by the words it's in the right place. The marijuana leaves no trace on that list. Frege distinguished between the sense of an expression and the thing it refers to. In this song "you" refers to marijuana, and nothing in the words says so.

In other songs the novelty is the procedure. *Being for the Benefit of Mr. Kite!* comes almost word for word from an 1843 circus poster. "I read the news today" can report an event or open a collage, and as a line on its own it will have the same vector either way.

The model reduces each song to a single point, and the breaks inside the song can get lost in it. The centroids then average those points. Part of the continuity I see between the records may come from there, and the case to test it on would be *Happiness Is a Warm Gun*, three fragments welded together across changing time signatures, which stayed out because it belongs to the White Album.

## The trace is there, and it isn't enough to group the songs by record {#before-you-call-it-an-era-ask-whether-it-separates-from-the-rest}

"Songs from the same record are closer than chance would put them" and "the songs group by record" sound like the same claim. With these 58 songs, the first holds clearly in two of the three models, and the second in none. What all three do repeat is about the records one at a time. *Sgt. Pepper's*, the concept record, has the highest share of songs whose nearest neighbor is at home, and *Abbey Road*, with its second side of scraps, has the lowest mean similarity.

The prettiest part didn't survive. Two hinge songs, one from 1966 and one from 1967, at the center of the network, made a perfect ending, and asking another model was enough to lose it: with Gemini neither one is in the top five. They can still be heard as hinges. I can no longer say the graph confirms it.

The first version of this essay ended by saying that the evolution is real, just not where the album covers tell us to look. These lyrics don't let me say that much. The vocabulary ratios, the only thing that climbed from record to record, can't be told from noise once you count song by song. To ask the same two questions of the music you'd need to compare the audio, and I haven't done that. If the evolution is in the arrangements, the production, or the harmony, the lyrics don't carry it.

---

*Previous in series: [Pink Floyd's Lead over the Beatles Fits Inside “Eclipse”](/post/2026-02-10-attention-windows-beatles-floyd/) · [Plastilina Mosh Switches Languages Mid-Line](/post/2026-05-20-aquamosh-quadrilingual-anatomy/).*

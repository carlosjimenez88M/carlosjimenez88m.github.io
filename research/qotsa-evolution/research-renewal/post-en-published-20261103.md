---
author: Carlos Daniel Jiménez
date: 2026-11-03T00:00:00-06:00
title: "From Loop to Arc: What Changes, and What Doesn't, in the Lyrics of Queens of the Stone Age"
description: "Eighty-eight lyrics, eight studio albums, two automated readers, and six text representations: QOTSA's obsessions barely move in twenty-five years, the refrain that closes the circle disappears, and the direction a song takes once it stops returning is visible only to a reader."
categories: ["Music Analysis", "Engineering"]
tags: ["embeddings", "music", "lyrics", "narrative", "PCA", "OpenAI", "evaluation"]
draft: false
images: ["/img/social/qotsa-loop-to-arc.png"]
socialImageAlt: "From loop to arc: what changes, and what doesn't, in the lyrics of Queens of the Stone Age."
readerGuide:
  summary: "Do Queens of the Stone Age songs move from circling to advancing? Topics stay stable across eight albums; the form changes, as songs abandon the closing refrain. Every embedding model detects that, and none detects the direction a song takes. The arcs that readers do find are mostly open: offers and promises without an outcome."
  scope: "Eight studio albums (1998–2023), 88 lyrics, 513 stanzas. Two automated readers (gpt-5.4-mini, claude-haiku-4-5), six text representations plus OpenAI's embedding models at full and reduced dimensions, and close readings of selected songs. Exploratory; lyrics only, no audio."
  resources:
    - label: "Album-level arcs, mechanisms and controls (JSON)"
      url: "/research/qotsa-evolution/arc-development.json"
    - label: "Stanza trajectories, PCA and embedding comparisons (JSON)"
      url: "/research/qotsa-evolution/arc-trajectories.json"
    - label: "Topic and subtopic time series (JSON)"
      url: "/research/qotsa-evolution/topics-timeline.json"
---

Some songs go nowhere, and that is fine. "Feel Good Hit of the Summer" (2000) is a list of substances that circles back on itself again and again, with no before and no after. It works the way a riff works: it holds the pulse and tells you nothing. Seventeen years later, in "Fortress," an image changes owners halfway through the lyric. First the fortress is someone else's defense; then the voice offers its own, in case that one falls. The song stops describing a state and starts proposing a deal.

Listening to the catalog straight through, I had the impression that this contrast was not an anecdote but a slow shift, from songs that circle to songs that advance. This essay tries to test that impression across **the 88 lyrics on the band's eight studio albums**, from 1998 to 2023. I used two automated readers, six different ways of turning text into vectors, and close readings of a handful of songs.

The impression turned out to be only partly right. The band's obsessions barely move in twenty-five years. What changes is the form: the lyrics abandon the refrain that closes the circle, and every model I tried detects that. What **no model detects** is where a song goes once it stops coming back. That direction, someone offering something to someone else on certain terms, appears only when a person reads. And it almost always stays open.

## How I read the catalog

I worked with three instruments, each with its own blind spot.

**Two automated readers**, `gpt-5.4-mini` and `claude-haiku-4-5` (Mini and Haiku from here on), read each lyric without its title, artist, or year. They did so twice. In the first pass they assigned broad **topics** from a rubric fixed before anything was read. In the second they assessed six finer **subtopics**, defined after exploring the corpus. For each subtopic they also recorded its **mechanism** and its **development** within the song: whether it is sustained, attempted, changed, or revalued. The two readers often disagree: their agreement on whether a song "has an arc" is only κ = 0.34. So I always show them separately and accept a change only when both move in the same direction.

**Six vector representations** of every stanza:

- OpenAI's two most recent embedding models, `text-embedding-3-small` and `text-embedding-3-large`, at 1,024 dimensions and also at their full dimension (1,536 and 3,072);
- three open models I ran locally (E5 large, E5 small, and MiniLM);
- a purely lexical baseline (TF–IDF).

If a pattern appears in all of them, it does not depend on any one model. If it also appears in TF–IDF, it is probably about words rather than meaning.

**Close reading** of a few songs, to see what lies behind each number.

All of this is exploratory. I chose the periods I use (1998–2002, 2005–2007, 2013–2023) after seeing the series, and the subtopic rubric was written after exploring the corpus. The details are in the experiment record at the end.

## What doesn't change

{{< figure class="wide" link="/img/qotsa-evolution/topics-timeline.svg" src="/img/qotsa-evolution/topics-timeline.svg" alt="Eight topics and six subtopics, album by album, on an axis of real years; topic rows are nearly flat while offered shelter, credibility and traces rise" caption="Each row is a time series. Green: topics from the rubric fixed before reading. Rust: subtopics, attached to the topic they co-occur with most. The shaded ribbon shows the disagreement between the two readers." >}}

The first thing the timeline shows is constancy. **Desire and attachment** appears in about 60% of the lyrics at both the beginning and the end of the run. **Power and control** stays above half almost throughout. QOTSA sings about wanting and dominating in 1998 and is still doing so in 2023. If the question were "what are these songs about?", the answer would barely change in twenty-five years.

The rows that move are the subtopics. They do not measure what a lyric is about, but what it does with its topic:

- **Offered shelter** is practically absent from the early albums (4% on average across the two readers) and reaches 29% on the later ones, peaking on *Villains*.
- **Credibility and promise** goes from 50% to 79%.
- **Traces of a bond**, from 24% to 43%.

All three sit under topics that do not move (desire, loss, alienation). The band does not change its obsessions. It changes how it inhabits them.

## Form: from mantra to stanza

{{< figure class="wide" link="/img/qotsa-evolution/form-by-album.svg" src="/img/qotsa-evolution/form-by-album.svg" alt="Words per lyric and share of repeated lines for each album; median words rise and repetition falls, with a rebound on Villains" caption="Each dot is a lyric. Median words rise from 132 on the debut to 243 on Villains; repetition falls from 0.36 to 0.17, with a rebound in 2017." >}}

On the first three albums, more than a third of the sung lines repeat another line of the same song. It is the legacy of the desert rock the band grew out of: the voice is one more rhythmic instrument, and the refrain is closer to a mantra than to a conclusion. From *Lullabies to Paralyze* onward, repetition drops and the verses begin to carry exposition.

*Villains* is a revealing exception. It is the album made with producer Mark Ronson, built on groove: repetition comes back, and the lyrics reach their greatest length. The music recovers the loop while the lyric keeps arguing.

{{< figure class="wide" link="/img/qotsa-evolution/novelty-profile.svg" src="/img/qotsa-evolution/novelty-profile.svg" alt="Six panels, one per representation, show stanza novelty falling across the song; on the early albums it falls furthest in the last quarter" caption="Novelty: how far each stanza moves from the most similar earlier stanza. A low value means the stanza returns to something already sung." >}}

Line repetition is a crude measure, so I asked the vectors the same question: how much new material does each stanza bring relative to the ones before it? In every era, novelty falls as the song goes on, which is natural, since there is more earlier material to resemble. But on the 1998–2002 albums it drops much further in the last quarter: the ending returns to what has already been said, and **the loop closes**. On the later albums, the final stanzas keep bringing something new.

The pattern appears in **all six representations**, with p-values ranging from below 0.001 to 0.015. The songs one model finds novel are the ones the others find novel too (correlations between 0.77 and 0.97). It shows up even in TF–IDF, and it correlates strongly with literal line repetition. It is the study's most solid result, and it should be read within its limits: what the vectors measure is, above all, **the abandonment of the refrain**.

## What the vector sees, and what it doesn't

If the later songs no longer return, do they move toward something? To find out, I traced each lyric's path through its stanzas and measured a **drift**: whether the distance between two stanzas grows the farther apart they are in the song. I compared it with reorderings of those same stanzas (all of them, for short songs). A song with a direction should move away from its beginning more than any shuffled version of itself.

{{< figure class="wide" link="/img/qotsa-evolution/trajectory-pca.svg" src="/img/qotsa-evolution/trajectory-pca.svg" alt="Stanza paths in a PCA plane for three periods, all starting at the origin, with six highlighted songs" caption="E5 large. Every trajectory starts at the origin (hollow dot) and ends at the filled dot. The plane retains only 8% of the variation: it is a view, not the measurement." >}}

| Measure | What it asks | Does it change between 1998–2002 and 2013–2023? |
| --- | --- | --- |
| Stanza novelty | Does it bring new material? | Rises in all 6 representations |
| Recurrence | Does it return to an earlier stanza? | Falls in 5 of 6 |
| Drift | Does it move steadily away from its beginning? | Unchanged in all of them (p between 0.07 and 0.78) |
| Songs in which both readers see an arc | Do they drift more than the rest? | No, in no consistent direction |

The table surprised me. Drift does not increase over the years because **it was always there**: in every era, between two-thirds and nine in ten lyrics move away from their beginning more than a random order would. What disappears is the return. And the songs in which both readers see an arc do not have, for any model, a geometry different from the rest.

The PCA plane makes this fairly visible. "Feel Good Hit of the Summer" ends practically where it began: the loop in its purest form. But "Regular John," the song that opens the first album, moves away from its beginning almost as far as "Fortress" or "I Sat by the Ocean," and they all zigzag. In the way a vector understands distance, moving away is not the same as making an argument.

One reasonable suspicion remained: that this was a problem of resolution. If a text is compressed into 1,024 numbers, perhaps the relation between passages gets lost along the way. To check, I sent the same 513 stanzas to OpenAI's two most recent embedding models at full dimension (1,536 for small, 3,072 for large) and then truncated the vectors to 512 and 256. It cost a third of a cent.

{{< figure class="wide" link="/img/qotsa-evolution/openai-dimensions.svg" src="/img/qotsa-evolution/openai-dimensions.svg" alt="Dot plot of novelty, recurrence and drift differences for text-embedding-3-small and -large at 256, 512, 1024 and native dimensions" caption="Each row is one model at one dimension. Filled dot: difference with p < 0.05. Hollow dot: no detectable difference." >}}

The answer is clear. In all eight variants, novelty rises and recurrence falls on the later albums, and drift does not change. No variant distinguishes the songs in which the readers see an arc (p between 0.38 and 0.91). At 256 dimensions, the large model ranks songs by novelty almost exactly as it does at 3,072 (ρ = 0.95). Dimension is not the bottleneck: at full resolution the large model sees exactly what the truncated small one sees. What is missing is not detail in the vector, but a representation that keeps track of who does what to whom, and in what order.

{{< figure class="wide" link="/img/qotsa-evolution/catalogue-pca-centroids.svg" src="/img/qotsa-evolution/catalogue-pca-centroids.svg" alt="Six panels place the center of each album's stanzas on the catalog's first two principal components, connected in release order" caption="Each dot is the center of one album's stanzas. Rust, violet and green: early, middle and late periods." >}}

At the scale of the catalog, something similar happens. In the five neural models, the distance between two albums grows slightly with the years that separate them (ρ between 0.26 and 0.34). With only eight albums, none of those values is conclusive, and TF–IDF sees nothing: the drift, if it exists, is one of meaning rather than vocabulary. Each model draws a different path. One detail does repeat, though. *In Times New Roman...* (2023) turns out to be the album closest to *Era Vulgaris*, *...Like Clockwork*, and *Villains* in almost every representation, as if the last album were the center of gravity of the late period. In most models, the 2002 and 2005 albums are also each other's nearest neighbors.

## What the readers read: more arcs, almost all of them open

{{< figure class="wide" link="/img/qotsa-evolution/arcs-by-album.svg" src="/img/qotsa-evolution/arcs-by-album.svg" alt="Share of lyrics with an arc by album and reader, rising on the later albums, with a comparison by thirds of lyric length" caption="An arc is a subtopic that, within the song, is attempted, changed or revalued rather than sustained." >}}

Where the vectors see no direction, the readers do see more arcs on the later albums. In 1998–2002, Mini and Haiku agree on an arc in 2 of 34 lyrics; in 2013–2023, in 11 of 29. *Villains* is the peak: 5 of 9. The increase holds up when lyrics of equal length are compared, although it is concentrated in the long ones. In other words, the arc appears together with the form that gives it room, and with 88 songs the two cannot be separated.

I owe the reader an awkward caveat. The first rubric, fixed before the catalog was read, also asked for arc labels. Under it, Mini reproduces the increase (from 22 of 34 to 27 of 29 lyrics with some movement; p = 0.013), but Haiku does not see it. The trend depends partly on the reader and on how the question is put. That is why I hold it as a strong lead, not as a fact.

{{< figure class="wide" link="/img/qotsa-evolution/arc-swimlane.svg" src="/img/qotsa-evolution/arc-swimlane.svg" alt="Matrix of subtopics by album with the fourteen lyrics in which both readers see an arc, marking open arcs, asserted changes and disagreements about type" caption="Hollow circle: an open arc (an offer or an attempt). Filled: a change the lyric treats as having happened. Half circle: the readers agree on the subtopic but not on the type of development." >}}

The most interesting question is what kind of arc it is. Of the twelve lyrics in which both readers also agree on the subtopic, **half are open arcs**: something is offered, promised, or attempted, and the lyric does not say whether it happens. "Villains of Circumstance" promises to come back, but does not. "Head Like a Haunted House" and "Fairweather Friends" offer shelter with no outcome. Only four lyrics treat the change as having happened, and it tends to be only a partial change: in "Emotion Sickness" the fever breaks, but nothing says what broke it.

"Fortress" is not in the matrix, and its absence says a lot. Haiku sees three open arcs in it (an offer of shelter, a promise, and an attempt to hold on); Mini sees the same positions, but standing still. The song whose change of ownership seems clearest to me is exactly the one that divides the readers. A conditional offer can be read as a fixed position or as a movement, depending on whether one looks at the condition or at what is offered. I don't take that as a measurement failure: it is how these lyrics build their arcs.

## Topics change their mechanism

{{< figure class="wide" link="/img/qotsa-evolution/mechanism-shift.svg" src="/img/qotsa-evolution/mechanism-shift.svg" alt="Dumbbell chart by reader showing how the share of specific mechanisms within credibility, traces and remedy changes between the early and late albums" caption="Outline: 1998–2002. Filled: 2013–2023." >}}

If the frequency of the topics barely changes, what changes inside them? The mechanisms give a concrete answer.

- **Credibility moves from appearance to trust.** On the early albums, doubt about what is real and what is a mask dominates. On the later ones that doubt falls by about half, and promises, accusations, and the withdrawal of trust grow. The question stops being *what is true* and becomes *whom can you believe*.
- **Traces get erased.** The traces of a bond go from being kept or replayed to being discarded: the photograph in "Suture Up Your Future," the perfume in "Emotion Sickness." Mostly Haiku sees this turn; Mini detects few traces.
- **The failed remedy does not change.** From "Better Living Through Chemistry" to "Straight Jacket Fitting," trying to act on an inner state does not work or exacts a price. It is the catalog's constant, and it is what makes the change visible: what is transformed is not the distrust of the cure, but whom one asks. One caution: the *number* of remedies per album is not reliable, because, in a line-by-line audit of the 2017 and 2023 albums, the difference flips sign depending on how borderline cases are counted.

## Two songs up close

The gap between what the models measure and what a lyric does is easier to see in two cases than in eighty-eight. In six songs I chose an early and a late passage and compared them with two descriptions written in advance: A, the initial position, and B, the transformation.

{{< figure class="wide" link="/img/qotsa-evolution/arc-endpoints.svg" src="/img/qotsa-evolution/arc-endpoints.svg" alt="Six panels show early and late margins between two descriptions for each song at windows of one, three and six lines" caption="OpenAI large. Hollow circle: early passage. Filled dot: late passage. Right of zero: closer to the transformation (B)." >}}

In **"Fortress"**, the two passages fall on opposite sides of zero in all eighteen dense configurations. It looks like a win, but TF–IDF separates them too, and OpenAI's models failed the controls in which who acts on whom is swapped. The vector notices that the late passage is different. There is no evidence that it notices who is protecting whom.

In **"I Sat by the Ocean"**, two ships pass in silence. The image returns twice near the end, and right after it comes the collision. With a single line of context, all three dense representations see the shift from distance to collision, under both wordings of the descriptions. With six lines, none of them does, because the window also takes in the earlier returns of the distance image, and the vector averages them with the collision. The collision means something *because* it follows the distance; that relation of order is exactly what averaging loses. Neither catalog reader records this arc, because the rubric has no place for an image that changes meaning.

## What I take away

**The obsessions stay; the terms change.** For twenty-five years, QOTSA sings about desiring and dominating. What shifts is the mode: from doubting the world to negotiating with someone, from keeping traces to erasing them, from laying claim to offering shelter. It is a change of verbs more than of nouns.

**The most solid finding is about form, not meaning.** The abandonment of the loop appears in six different representations, at every dimension of OpenAI's models, and in the count of literally repeated lines. The early songs return to the refrain the way a riff returns; the later ones keep bringing in material to the very end. I find it significant that the most robust conclusion is a formal one. Before they change what they say, the lyrics change how they say it: they become discursive.

**The arc that appears is open.** When the readers see movement, it is almost always an offer or a promise without an outcome. The lyric stops at the offer. So I would not say the later songs *tell* more; I would say they **negotiate** more, because they stage someone proposing a deal to someone else, with conditions attached. That the remedy always fails gives the gesture more weight: if the cure does not work, what is left is to ask, to offer, and to promise.

**What escapes the machines is the relation between passages.** Three different tests fail in the same place:

- stanza drift does not distinguish the songs with an arc, not even with OpenAI's largest model at 3,072 dimensions;
- the vectors do not know who is protecting whom;
- the ships' collision dissolves as soon as the window includes the distance that gives it meaning.

A vector summarizes a text, but an arc is a relation between two moments of that text, with an actor, an addressee, and a condition. That convergence of failures is, for me, the study's methodological finding. Going further would take a different representation: segmenting each lyric into verse, chorus, and bridge; extracting, section by section, who acts, on whom, in what mode, and with what outcome; and validating the result against a human reading of the fourteen lyrics in the matrix and of "Fortress."

**Limits.** The automated readers are two small models that agree only modestly. The subtopic rubric and the periods were fixed after looking at the data, and the first rubric replicates the rise in arcs for only one of the two readers. On the early albums, several tracks are sung by Nick Oliveri or Mark Lanegan, so a single album mixes voices; only 11 of the 90 tracks have a documented lead vocalist. And I worked with transcriptions, without the music, without the vocal performance, and without section markers.

<details>
<summary><strong>Experiment record and practical limits</strong></summary>

**Corpus.** Eight studio albums from *Queens of the Stone Age* (1998) to *In Times New Roman...* (2023): 90 tracks, 88 with lyrics. Transcriptions come from LRCLIB, with Genius alternatives kept for sensitivity checks. Each lyric is split into its typographic stanzas: 513 blocks, between 2 and 12 per song. The transcriptions carry no verse or chorus labels, so a block is not a verified musical section. Lyrics, vectors, and raw provider responses remain in a private cache; the public files contain identifiers, derived metrics, labels, and low-dimensional coordinates only.

**Readers.** `gpt-5.4-mini` and `claude-haiku-4-5-20251001`, blind to title, artist, and year. The first rubric (eight topics plus arc labels) was fixed before any catalog reading; the six-subtopic rubric, with mechanism and development fields, was written after exploring the corpus. Cohen's κ for subtopic presence ranges from 0.25 to 0.56; for "has an arc," 0.34. When both readers mark the same subtopic (139 pairs), they agree on its development in 106, mostly sustained/sustained. Each subtopic is attached to the topic with the highest co-occurrence lift within the same song and reader; that nesting is descriptive, not a validated taxonomy.

**Arc tests.** A lyric has an arc if at least one present subtopic is attempted, reported as changed, or revalued. Period comparisons permute the period labels within thirds of word count (20,000 permutations): p = 0.002 (Mini), 0.027 (Haiku), 0.003 (both). In logistic models with log word count and repetition as continuous covariates, the odds ratio per decade drops from 3.7 to 2.4 for Mini and from 1.8 to 1.1 for Haiku: period, length, and repetition are entangled in this corpus.

**Representations.** OpenAI `text-embedding-3-small` and `-large` at 1,024 dimensions (October 2026) and at native dimension (3 November 2026; 21,822 tokens per model, USD 0.0033 in total), plus Matryoshka prefixes of 256 and 512 (the first d components, re-normalized). The 1,024 prefix matches the vectors requested at 1,024 in October (median cosine 1.000, minimum 0.997). Local models: `multilingual-e5-large-instruct` (with an instruction about situation, stance and action), `multilingual-e5-small`, and `paraphrase-multilingual-MiniLM-L12-v2` (window raised to 256 tokens so no stanza is truncated). TF–IDF uses unigrams and bigrams fitted on the 513 blocks.

**Trajectory measures** (distance = 1 − cosine). *Novelty*: distance from each stanza to its most similar earlier stanza, divided by the song's mean pairwise distance. *Recurrence*: share of stanzas whose nearest earlier stanza is closer than half that mean. *Drift*: rank correlation between stanza separation and distance, expressed as a percentile against every reordering of the same stanzas (exhaustive up to six stanzas; 2,000 random orders above that). A first-to-last "return ratio" was discarded because repeated stanzas shrink its denominator and invert its reading (correlation with literal repetition +0.37 to +0.70). Period comparisons permute labels within thirds of stanza count. Album distance versus year gap uses all 40,320 permutations of the eight album labels.

**PCA.** Two views, used for orientation only: a catalog PCA on all blocks, averaged by album (the first two components retain 2% to 10% of the variance), and a within-song PCA on each block's deviation from its song mean, with paths translated to start at the origin (8% in E5 large). All tests use the full dimensions; component signs are arbitrary.

**Close-reading probe.** Six songs, two fixed anchors each, windows of one, three, and six lines, two independently drafted and then reconciled sets of descriptions, three dense encoders and two TF–IDF baselines, all frozen before the vectors were computed. Line deletion and order inversion served as controls. Twelve calibration triplets unrelated to QOTSA, fixed before their first run (negation scope, participant swap, tense, possibility versus assertion, promise versus fulfillment, conditional valuation), tested sensitivity to who does what; OpenAI's models failed both participant-swap triplets. The previous article's variance analysis was dropped here: its peak at three lines came almost entirely from "Fortress."

**Cost.** The whole study, including earlier reading and embedding phases, comes to USD 3.61 in estimated provider charges, under a USD 5 ceiling.

</details>

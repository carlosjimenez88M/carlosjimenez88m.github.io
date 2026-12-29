---
author: Carlos Daniel Jiménez
date: 2026-11-03T00:00:00-06:00
lastmod: 2026-12-29
title: "More Dimensions, Same Blind Spot: What Embeddings Miss in 25 Years of Queens of the Stone Age"
description: "Eight embedding variants detect when a lyric stops repeating itself. None detects the relation between passages that makes an argument: who does what to whom, in what order, under what condition. Adding dimensions does not fix it. Queens of the Stone Age is the test bed."
categories: ["Engineering", "Music Analysis"]
tags: ["embeddings", "RAG", "evaluation", "lyrics", "narrative", "PCA", "OpenAI"]
draft: false
images: ["/img/social/qotsa-loop-to-arc.png"]
socialImageAlt: "More dimensions, same blind spot: what embeddings miss in 25 years of Queens of the Stone Age."
readerGuide:
  summary: "Embeddings capture what a text is about and whether it repeats material. They lose the relation between passages: who acts on whom, in what order, under what condition. Raising the dimension did not help on any of the four measures where I compared sizes. The case study is 88 Queens of the Stone Age lyrics, read by two LLM readers and six text representations."
  scope: "Eight studio albums (1998–2023), 88 lyrics, 513 stanzas. Two automated readers (gpt-5.4-mini, claude-haiku-4-5), six text representations, OpenAI's embedding models at four dimensions each, and close readings of selected songs. Exploratory; lyrics only, no audio; no human annotation yet."
  resources:
    - label: "Album-level arcs, mechanisms and controls (JSON)"
      url: "/research/qotsa-evolution/arc-development.json"
    - label: "Stanza trajectories, PCA and embedding comparisons (JSON)"
      url: "/research/qotsa-evolution/arc-trajectories.json"
    - label: "Topic and subtopic time series (JSON)"
      url: "/research/qotsa-evolution/topics-timeline.json"
---

> **TL;DR, ordered by how much I trust each finding**
> - **Solid:** every embedding I tested (6 representations, 8 OpenAI dimension variants) detects that later lyrics stop returning to earlier stanzas. That is mostly the refrain disappearing.
> - **Solid, and negative:** they do see lyrics drift away from their start, but they see it in every era, and none of them tells apart the songs where readers see an argument. On those measures, 256 dimensions see what 3,072 see.
> - **Strong lead:** the band's topics barely move in 25 years; how it handles them does. Songs with an arc rise from 2 of 34 to 11 of 29.
> - **Exploratory:** of the twelve arcs whose subject both readers agree on, across all periods, half are open: offers and promises the lyric never resolves.

Embeddings are good at telling you what a text is about. They are also good at noticing when a text repeats itself. What they lose is the relation between two passages: who does what to whom, in what order, and on what condition. Giving the vector more dimensions did not help it find the songs that depend on that relation.

I did not set out to show that. I set out to answer a music question. Listening to Queens of the Stone Age straight through, I had the impression that their songs move from circling to advancing. "Feel Good Hit of the Summer" (2000) is a list of substances that loops like a riff, with no before or after. In "Fortress" (2017), an image changes owners: first the fortress is someone else's defense, then the voice offers its own in case that one falls. The song stops describing a state and starts proposing a deal.

Testing that impression on **88 lyrics from eight studio albums** turned into a test of the tools. The part about the tools is the one that matters if you build retrieval systems or agent memory.

## The instruments

I used three, each with its own blind spot.

**Two automated readers.** `gpt-5.4-mini` and `claude-haiku-4-5` (Mini and Haiku) read each lyric without title, artist or year. They assigned broad **topics** from a rubric fixed in advance, then six finer **subtopics** defined after exploring the corpus, each with a **mechanism** and a **development**: sustained, attempted, changed, or revalued.

The readers often disagree: on whether a song "has an arc," κ = 0.34. (κ measures agreement beyond chance: 0 is chance, 1 is perfect.) I show them separately and accept a change only when both move the same way.

**Six vector representations** of every stanza: OpenAI's two most recent embedding models, `text-embedding-3-small` and `-large`; three open models run locally (E5 large, E5 small, MiniLM); and a purely lexical baseline, TF–IDF. If a pattern shows up in all six, it does not depend on one model. If it also shows up in TF–IDF, it is probably about words rather than meaning.

**Close reading** of a few songs. Everything is exploratory: I chose the periods (1998–2002, 2005–2007, 2013–2023) after seeing the series. The limits are in a table near the end.

## What the vectors see: the loop disappears

{{< figure class="wide" link="/img/qotsa-evolution/form-by-album.svg" src="/img/qotsa-evolution/form-by-album.svg" alt="Words per lyric and share of repeated lines for each album; median words rise and repetition falls, with a rebound on Villains" caption="Each dot is a lyric. Median words rise from 132 on the debut to 243 on Villains; repetition falls from 0.36 to 0.17, with a rebound in 2017." >}}

On the first three albums, more than a third of the sung lines repeat another line. That is the desert-rock legacy: the voice is one more rhythmic instrument, and the refrain is a mantra. From *Lullabies to Paralyze* onward, repetition drops and verses carry exposition. *Villains*, made with producer Mark Ronson and built on groove, brings repetition back while its lyrics are the longest: the music recovers the loop while the words keep arguing.

{{< figure class="wide" link="/img/qotsa-evolution/novelty-profile.svg" src="/img/qotsa-evolution/novelty-profile.svg" alt="Six panels, one per representation, show stanza novelty falling across the song; on the early albums it falls furthest in the last quarter" caption="Novelty: how far each stanza moves from the most similar earlier stanza. A low value means the stanza returns to something already sung." >}}

Line counts are crude, so I asked the vectors. A stanza's **novelty** is its distance to the most similar earlier stanza in the same song; low novelty means it returns to something already sung. Novelty falls as any song goes on. On the 1998–2002 albums it falls much further in the last quarter: the ending goes back to what was said, and **the loop closes**. On the later albums, the final stanzas keep bringing something new.

All six representations agree, song by song (correlations of 0.77 to 0.97), TF–IDF included. This is the study's most solid result, and a modest one: what the vectors measure is, above all, **the abandonment of the refrain**.

## What the vectors miss: direction

If later songs stop returning, do they go somewhere? I traced each lyric's path through its stanzas and measured its **drift**: whether stanzas get farther apart the more separated they are in the song. I compared each song with reshuffled versions of itself. A song with a direction should move away from its start more than its shuffled copies.

{{< figure class="wide" link="/img/qotsa-evolution/trajectory-pca.svg" src="/img/qotsa-evolution/trajectory-pca.svg" alt="Stanza paths in a PCA plane for three periods, all starting at the origin, with six highlighted songs" caption="E5 large. Every trajectory starts at the origin (hollow dot) and ends at the filled dot. The plane retains only 8% of the variation: it is a view, not the measurement." >}}

| Measure | What it asks | Change from 1998–2002 to 2013–2023 |
| --- | --- | --- |
| Novelty | Does each stanza bring new material? | Rises in all 6 representations |
| Recurrence | Does a stanza return to an earlier one? | Falls in 5 of 6 |
| Drift | Does the song move steadily away from its start? | No change in any (p between 0.07 and 0.78) |
| Songs where both readers see an arc | Do they drift more than the rest? | No, in no consistent direction |

The p-values come from permutation tests: shuffle the period labels thousands of times and count how often chance alone produces a gap as large as the real one.

The table surprised me. Drift does not rise over the years because **it was always there**. In every era, between two-thirds and nine in ten lyrics move away from their start more than chance would. What disappears is the return.

The PCA plane makes this visible. "Feel Good Hit of the Summer" ends almost where it began: the loop in its purest form. But "Regular John," which opens the first album, travels nearly as far as "Fortress" or "I Sat by the Ocean." They all zigzag. For a vector, moving away is not the same as making an argument.

## More dimensions, same blind spot

One suspicion remained: maybe 1,024 numbers are too few to keep the relation between passages. So I sent the same 513 stanzas to OpenAI's two most recent embedding models at full dimension (1,536 for small, 3,072 for large) and then cut the vectors down to 512 and 256. It cost a third of a cent.

{{< figure class="wide" link="/img/qotsa-evolution/openai-dimensions.svg" src="/img/qotsa-evolution/openai-dimensions.svg" alt="Dot plot of novelty, recurrence and drift differences for text-embedding-3-small and -large at 256, 512, 1024 and native dimensions" caption="Each row is one model at one dimension. Filled dot: difference with p < 0.05. Hollow dot: no detectable difference." >}}

The answer is clear. In all eight variants, novelty rises, recurrence falls, and drift does not change. No variant separates the songs where the readers see an arc (p between 0.38 and 0.91). At 256 dimensions, the large model ranks songs by novelty almost exactly as it does at 3,072 (ρ = 0.95, a rank correlation).

For these four measures, dimension is not the bottleneck. I did not repeat the role-swap controls described below at other sizes: they ran at 1,024 dimensions only. My reading is that what is missing is a representation that records who does what to whom, and in what order.

{{< figure class="wide" link="/img/qotsa-evolution/catalogue-pca-centroids.svg" src="/img/qotsa-evolution/catalogue-pca-centroids.svg" alt="Six panels place the center of each album's stanzas on the catalog's first two principal components, connected in release order" caption="Each dot is the center of one album's stanzas. Rust, violet and green: early, middle and late periods." >}}

Across the catalog, albums released further apart sit slightly further apart in the five neural models (ρ between 0.26 and 0.34): not conclusive with eight albums, and invisible to TF–IDF. One detail repeats: *In Times New Roman...* (2023) is the album closest to *Era Vulgaris*, *...Like Clockwork* and *Villains* in almost every representation.

## Two songs up close

The gap is easiest to see in two cases. In six songs I took an early and a late passage. I compared each with two descriptions written in advance: A, the starting position, and B, the transformation.

{{< figure class="wide" link="/img/qotsa-evolution/arc-endpoints.svg" src="/img/qotsa-evolution/arc-endpoints.svg" alt="Six panels show early and late margins between two descriptions for each song at windows of one, three and six lines" caption="OpenAI large. Hollow circle: early passage. Filled dot: late passage. Right of zero: closer to the transformation (B)." >}}

**"Fortress."** The two passages fall on opposite sides of zero in all eighteen dense configurations. It looks like a win. But TF–IDF separates them too, and OpenAI's models failed the two control cases where only the roles are swapped. The vector notices that the late passage is different. There is no evidence it notices who is protecting whom.

**"I Sat by the Ocean."** Two ships pass in silence. The image returns twice near the end, and right after it comes the collision. With one line of context, all three dense models see the shift from distance to collision. With six lines, none does. The wider window also takes in the returns of the distance image, and the vector averages them with the collision. The collision means something *because* it follows the distance. That order is exactly what averaging destroys. Neither catalog reader records this arc either: their rubric has no slot for an image that changes meaning.

## What the readers see: more arcs, half of them open

{{< figure class="wide" link="/img/qotsa-evolution/arcs-by-album.svg" src="/img/qotsa-evolution/arcs-by-album.svg" alt="Share of lyrics with an arc by album and reader, rising on the later albums, with a comparison by thirds of lyric length" caption="An arc is a subtopic that, within the song, is attempted, changed or revalued rather than sustained." >}}

Where the vectors see no direction, the readers see more arcs on the later albums: both agree on an arc in 2 of 34 lyrics from 1998–2002 and in 11 of 29 from 2013–2023, with *Villains* at 5 of 9. Shuffling the periods only among lyrics in the same third of length, the rise is still larger than chance would give (p = 0.002 for Mini, 0.027 for Haiku). But thirds are coarse, and the rise lives mostly in the long lyrics: when length and repetition enter a model as continuous values, almost nothing of Haiku's increase is left (its odds ratio per decade goes from 1.8 to 1.1). The arc arrives with the form that gives it room, and with 88 songs the two cannot be pulled apart.

One awkward caveat: under the first rubric, fixed before reading, Mini reproduces the rise (p = 0.013) and Haiku does not. I treat the trend as a strong lead, not a fact.

{{< figure class="wide" link="/img/qotsa-evolution/arc-swimlane.svg" src="/img/qotsa-evolution/arc-swimlane.svg" alt="Matrix of subtopics by album with the fourteen lyrics in which both readers see an arc, marking open arcs, asserted changes and disagreements about type" caption="Hollow circle: an open arc (an offer or an attempt). Filled: a change the lyric treats as having happened. Half circle: the readers agree on the subtopic but not on the type of development." >}}

What kind of arc is it? In twelve lyrics both readers also agree on the subtopic, and **half are open arcs**: something is offered, promised or attempted, and the lyric never says whether it happens. "Villains of Circumstance" promises to come back, and does not. That is six lyrics. Four more treat a change as done, and even then partially: in "Emotion Sickness" the fever breaks, but nothing says what broke it. In the remaining two, "Battery Acid" and "Made to Parade," the readers disagree on whether the change is attempted or has happened.

"Fortress" is missing from the matrix. Haiku sees three open arcs in it (an offer of shelter, a promise, an attempt to hold on); Mini sees the same positions, standing still. The song whose change seems clearest to me is the one that splits the readers. A conditional offer can read as a position or as a movement. That is not a bug; it is how these lyrics build their arcs.

## What the band changes, and what it keeps

{{< figure class="wide" link="/img/qotsa-evolution/topics-timeline.svg" src="/img/qotsa-evolution/topics-timeline.svg" alt="Eight topics and six subtopics, album by album, on an axis of real years; topic rows are nearly flat while offered shelter, credibility and traces rise" caption="Each row is a time series. Green: topics from the rubric fixed before reading. Rust: subtopics, attached to the topic they co-occur with most. The shaded ribbon shows the disagreement between the two readers." >}}

The topics barely move. **Desire and attachment** appears in about 60% of the lyrics at both ends of the run; **power and control** stays above half almost throughout. The subtopics move, and they measure what a lyric does with its topic:

- **Offered shelter** goes from almost absent (4% on average across readers) to 29%, peaking on *Villains*.
- **Credibility and promise** goes from 50% to 79%.
- **Traces of a bond** go from 24% to 43%.

{{< figure class="wide" link="/img/qotsa-evolution/mechanism-shift.svg" src="/img/qotsa-evolution/mechanism-shift.svg" alt="Dumbbell chart by reader showing how the share of specific mechanisms within credibility, traces and remedy changes between the early and late albums" caption="Outline: 1998–2002. Filled: 2013–2023." >}}

Inside those subtopics, the mechanisms shift:

- **Credibility moves from appearance to trust.** Doubt about what is real falls by about half; promises, accusations and withdrawn trust grow. The question becomes *whom can you believe*.
- **Traces get erased** rather than kept: the photograph in "Suture Up Your Future," the perfume in "Emotion Sickness." Mostly Haiku sees this; Mini detects few traces.
- **The failed remedy stays.** From "Better Living Through Chemistry" to "Straight Jacket Fitting," acting on an inner state does not work or costs something. (The *count* of remedies is unreliable: a line-by-line audit of 2017 and 2023 flips the sign of the difference depending on how borderline cases are counted.)

## What this means if you build RAG or agent memory

Each point below rests on a result above. None of the fixes has been tested here.

- **Refrains dominate the geometry.** Stanza novelty tracks literal repetition (ρ from −0.59 to −0.75). Repeated chunks will crowd retrieval results. Deduplicate repeated sections before indexing, and chunk by section rather than by fixed length.
- **Wider windows can erase order.** The ships' collision is visible at one line and gone at six in all three dense models. Store small units with their position and fetch neighbors explicitly.
- **Do not assume roles survive the vector.** OpenAI's models failed both participant-swap controls. There were only two, so this is a warning and not a failure rate. TF–IDF also separated the two "Fortress" passages. If your memory must know who promised what to whom, extract actor, action, addressee and condition as fields before indexing.
- **Test retrievers on the passages a claim needs.** With four passages per query, catalog-wide search completed 0 of 6 tasks and found 2 of 18 required passages. Restricted to the right songs, it completed 2 of 6, about what random picks give (1.89), and one of those two had only four candidates, so it could not fail. Measure coverage of required evidence against a random baseline, and add participant-swap pairs to your eval set.
- **Separate "the evidence arrived" from "the claim holds."** One reader, given the right lines from "Feel Good Hit of the Summer," still accepted successive actions and a change of behavior in what is a list. Valid citations did not stop an unsupported claim.
- **Do not count on more dimensions.** 256 behaved like 3,072 on the four measures I compared: novelty, recurrence, drift, and telling apart the songs with an arc. The role controls were not part of that comparison.

## Limits, and what would fix them

| Limitation | Why it matters | How to fix it |
| --- | --- | --- |
| Small n: 8 albums, 88 lyrics, 513 stanzas | Album-level trends rest on 9 to 14 songs each; catalog drift has eight points | More artists or full discographies; report per-album uncertainty |
| Two small LLM readers (κ 0.25–0.56 per subtopic, 0.34 for "has an arc"), used as reference without human validation | The arc counts may reflect the readers, not the lyrics | Human annotation of a subset, plus larger readers (plan below) |
| Subtopic rubric and periods defined post hoc | Garden of forking paths: the contrast may have been chosen because it looked good | Preregister hypotheses, periods and metrics before new data |
| Period, length and repetition move together | Later lyrics are longer and less repetitive, so era effects and form effects are confounded (odds ratios shrink when length enters) | Match lyrics on length and repetition, or add other bands where they vary independently |
| Stanzas are typographic blocks, not verified musical sections | A "return" may be a layout artifact; refrains are not labeled | Section labels from sources that mark verse and chorus, checked by ear |
| The first rubric replicates the arc rise in only one reader | The trend depends on how the question is asked | Same check with human annotators and larger readers |
| Mixed voices and text only | Early tracks are sung by Nick Oliveri or Mark Lanegan; only 11 of 90 tracks have a documented lead vocalist; no audio or performance | Credit metadata per track; audio-aligned analysis |

## A cheap validation plan for the next round

1. **Human annotation.** Two annotators, ideally three, label the 14 lyrics in the matrix plus "Fortress." They work blind to album, year and model outputs. Each labels subtopic, development and mechanism, and, for each section, actor, action, addressee, condition and outcome.
2. **Agreement.** Cohen's κ for two annotators, Krippendorff's α if there are three, with bootstrap intervals. Report human–human agreement next to human–model agreement. If humans also land near κ = 0.34, the question is ill-posed, not just the models.
3. **Preregistration.** Before seeing new labels, freeze hypotheses (for example: at least half of agreed arcs are open; later albums have more arcs at matched length), periods, metrics and analysis code, with hashes, as this project already does for its probes.
4. **Larger readers.** Rerun the subtopic rubric on all 88 lyrics with larger models available to the same accounts, and check whether κ rises and whether they agree better with the human labels. The models and a cost ceiling will be fixed and published before that run.
5. **Retriever test.** Turn the participant-swap controls and the required-passage tasks into a small benchmark for section-level chunking and structured extraction. This benchmark has not been built yet; no result is reported here.

I have not yet measured how long annotation takes per lyric. A timed pilot on two lyrics will set that budget before recruiting annotators.

## What I take away

**About the band.** The obsessions stay; the terms change. QOTSA sings about desiring and dominating for twenty-five years, but moves from doubting the world to negotiating with someone. The later songs do not *tell* more; they **negotiate** more, and their offers often stay open. Before the lyrics change what they say, they change how they say it: the loop gives way to the stanza.

**About the tools.** Three different tests fail in the same place. Drift does not separate the songs with an arc, even at 3,072 dimensions. In two role-swap controls, the vectors did not keep who acts on whom. The ships' collision dissolves once the window includes the distance that gives it meaning. A vector summarizes a text; an arc is a relation between two moments of it, with an actor, an addressee and a condition. That convergence is what I would want an engineer to take from a study about a rock band.

<details>
<summary><strong>Experiment record and practical limits</strong></summary>

**Corpus.** Eight studio albums from *Queens of the Stone Age* (1998) to *In Times New Roman...* (2023): 90 tracks, 88 with lyrics. Transcriptions come from LRCLIB, with Genius alternatives kept for sensitivity checks. Each lyric is split into its typographic stanzas: 513 blocks, between 2 and 12 per song. Lyrics, vectors and raw provider responses stay in a private cache; the public files contain identifiers, derived metrics, labels and low-dimensional coordinates only.

**Readers.** `gpt-5.4-mini` and `claude-haiku-4-5-20251001`, blind to title, artist and year. The first rubric (eight topics plus arc labels) was fixed before any catalog reading; the six-subtopic rubric, with mechanism and development fields, was written after exploring the corpus. Cohen's κ for subtopic presence ranges from 0.25 to 0.56; for "has an arc," 0.34. When both readers mark the same subtopic (139 pairs), they agree on its development in 106, mostly sustained/sustained. Each subtopic is attached to the topic with the highest co-occurrence lift within the same song and reader; that nesting is descriptive, not a validated taxonomy.

**Arc tests.** A lyric has an arc if at least one present subtopic is attempted, reported as changed, or revalued. Period comparisons use permutation tests: period labels are shuffled 20,000 times within thirds of word count, and p is the share of shuffles that produce a gap at least as large as the observed one. Results: p = 0.002 (Mini), 0.027 (Haiku), 0.003 (both). In logistic models with log word count and repetition as continuous covariates, the odds ratio per decade drops from 3.7 to 2.4 for Mini and from 1.8 to 1.1 for Haiku: period, length and repetition are entangled in this corpus. Under the first, pre-fixed rubric, Mini goes from 22 of 34 to 27 of 29 lyrics with movement (p = 0.013) and Haiku from 9 of 34 to 7 of 29.

**Representations.** OpenAI `text-embedding-3-small` and `-large` at 1,024 dimensions (October 2026) and at native dimension (3 November 2026; 21,822 tokens per model, USD 0.0033 in total), plus Matryoshka prefixes of 256 and 512 (the first d components, re-normalized). The 1,024 prefix matches the vectors requested at 1,024 in October (median cosine 1.000, minimum 0.997). Local models: `multilingual-e5-large-instruct` (with an instruction about situation, stance and action), `multilingual-e5-small`, and `paraphrase-multilingual-MiniLM-L12-v2` (window raised to 256 tokens so no stanza is truncated). TF–IDF uses unigrams and bigrams fitted on the 513 blocks.

**Trajectory measures** (distance = 1 − cosine). *Novelty*: distance from each stanza to its most similar earlier stanza, divided by the song's mean pairwise distance. *Recurrence*: share of stanzas whose nearest earlier stanza is closer than half that mean. *Drift*: rank correlation between stanza separation and distance, as a percentile against every reordering of the same stanzas (exhaustive up to six stanzas; 2,000 random orders above that). Period comparisons permute labels within thirds of stanza count. Novelty rises in all six representations with p from below 0.001 to 0.015; recurrence falls in five of six at p < 0.05; drift does not change (p from 0.07 to 0.78). In the eight OpenAI dimension variants, novelty rises (p from 0.0001 to 0.025), recurrence falls (p ≤ 0.023) and drift does not change (p from 0.24 to 0.73); arc songs vs. the rest, Mann–Whitney p from 0.38 to 0.91. Per song, novelty at 256 dimensions and at full dimension correlates at 0.95 (large) and 0.97 (small). A first-to-last "return ratio" was discarded because repeated stanzas shrink its denominator and invert its reading (correlation with literal repetition +0.37 to +0.70). Album distance versus year gap uses all 40,320 permutations of the eight album labels; in the neural models ρ is 0.26 to 0.34 with p between 0.07 and 0.12. In most models, the 2002 and 2005 albums are each other's nearest neighbors.

**PCA.** Two views, for orientation only: a catalog PCA on all blocks, averaged by album (the first two components retain 2% to 10% of the variance), and a within-song PCA on each block's deviation from its song mean, with paths translated to start at the origin (8% in E5 large). All tests use the full dimensions; component signs are arbitrary.

**Close-reading probe.** Six songs, two fixed anchors each, windows of one, three and six lines, two independently drafted and then reconciled sets of descriptions, three dense encoders and two TF–IDF baselines, all frozen before the vectors were computed. Line deletion and order inversion served as controls. Twelve calibration triplets unrelated to QOTSA, fixed before their first run (negation scope, participant swap, tense, possibility versus assertion, promise versus fulfillment, conditional valuation), tested sensitivity to who does what: the preserving paraphrase won in 9 of 12 for small, 7 of 12 for large and 3 of 12 for TF–IDF, and OpenAI's models failed both participant-swap triplets. The earlier variance analysis was dropped: its peak at three lines came almost entirely from "Fortress."

**Retrieval check.** Six earlier queries with designated anchor passages, ranked by cosine with up to four passages each. Over the full catalog (513 passages), both OpenAI models completed 0 of 6 tasks and recovered 2 of 18 anchors. Restricted to the relevant songs, they completed 2 of 6, against an expected 1.89 for random selection; one of those tasks had exactly four candidates, so it was complete by construction. A separate reader audit found a reader adding successive actions to the list in "Feel Good Hit of the Summer" while citing valid lines.

**Cost.** The whole study, including earlier reading and embedding phases, comes to USD 3.61 in estimated provider charges, under a USD 5 ceiling.

</details>

---
author: Carlos Daniel Jiménez
date: 2026-11-03T00:00:00-06:00
lastmod: 2026-12-29
title: "When the Refrain Drops Out: What Embeddings Measure in 25 Years of Queens of the Stone Age"
description: "Across 88 Queens of the Stone Age lyrics, embeddings do register the refrain dropping out. But the score I used to ask whether the songs move forward gives the same number when they're read backwards."
categories: ["Engineering", "Music Analysis"]
tags: ["embeddings", "RAG", "evaluation", "lyrics", "narrative", "PCA", "OpenAI", "rerankers"]
draft: false
math: true
images: ["/img/social/qotsa-loop-to-arc.png"]
socialImageAlt: "When the refrain drops out: what embeddings measure in 25 years of Queens of the Stone Age."
readerGuide:
  summary: "On the first album, 35% of the lines in a typical lyric repeat another line; on the last, 17%. That's the study's firmest result, and counting is enough to see it. Embeddings register it as novelty: it rises in all six representations and survives in four when all 116 tests are corrected together, but discount the repeated lines and about half of the rise is left, or less. Whether the songs then move toward something is harder to say. The measure used to find out gives the same number when they're read backwards, and with one that can tell the two directions apart, only “Fortress” passes correction, by a hair and on an axis written after reading it. Two automated readers agree on few arcs before 2013. The sentence test compares 210 pairs with the same words and the relation reversed. On the 70 that an automated auditor confirmed, four embedding models score between 0.571 and 0.732, and on order none of them beats chance, which is 0.500; one reranker reaches 0.932 and another stays at 0.561."
  scope: "Eight studio albums and 88 lyrics, cut every six lines into 513 blocks that the essay calls stanzas: the written words, without the recordings and with no human annotation yet. What it says about the catalog is exploratory, because the periods and several categories were chosen after seeing the data, and when albums rather than songs are compared, the count of repeated lines is what holds up best. The sentence test is synthetic, in English, and ran on four local embedding models and two local rerankers; 51 of its 70 confirmed pairs ask who does what to whom."
  resources:
    - label: "Album-level arcs, mechanisms and controls (JSON)"
      url: "/research/qotsa-evolution/arc-development.json"
    - label: "Stanza trajectories, PCA and embedding comparisons (JSON)"
      url: "/research/qotsa-evolution/arc-trajectories.json"
    - label: "Topic and subtopic time series (JSON)"
      url: "/research/qotsa-evolution/topics-timeline.json"
    - label: "Directional axes, reversal audit and FDR corrections (JSON)"
      url: "/research/qotsa-evolution/directional-axis-and-fdr.json"
    - label: "Sensitivity to where the lyrics are cut (JSON)"
      url: "/research/qotsa-evolution/cut-sensitivity.json"
    - label: "How far each result holds (JSON)"
      url: "/research/qotsa-evolution/robustness-checks.json"
    - label: "210-item synthetic relational benchmark results (JSON)"
      url: "/research/qotsa-evolution/relational-benchmark-results.json"
    - label: "Scores from the sentence test, comparison by comparison (CSV)"
      url: "/research/qotsa-evolution/relational-benchmark-results-scores.csv"
    - label: "Post-hoc frozen-embedding probe results (JSON)"
      url: "/research/qotsa-evolution/relational-probe-results.json"
---

Listening to Queens of the Stone Age straight through, I had the impression that their songs move from circling to advancing. "Feel Good Hit of the Summer" (2000) is a list of substances that loops like a riff, with no before or after. In "Fortress" (2017), an image changes owners: first the fortress is someone else's defense, then the voice offers its own in case that one falls. The song stops describing a state and starts proposing a deal.

I wanted to check it against the 88 lyrics on their eight studio albums, from 1998 to 2023. The first half of the impression, that the songs stop circling, shows up as soon as you count repeated lines. For the second half, that they advance, I used a measure that found nothing, and in the first version of this essay I blamed the embeddings. I'd skipped a very simple check: read each song backwards, from the last stanza to the first. The measure gives exactly the same number.

A number that contradicts what you hear can come from the wrong formula, from a model that doesn't understand, or from an ear that got carried away. I blamed the model before I'd checked the formula.

## What drops out is the refrain

The study works from the written lyric, as LRCLIB transcribes it. The text is mute. It has no guitars, no groove, and no delivery, and it doesn't name the singer, who is sometimes Nick Oliveri or Mark Lanegan on the early albums and mostly Josh Homme on the later ones. What it does keep is how often a line comes back, and you don't need a model to count that.

On the first three albums, more than a third of the lines in a typical lyric repeat another line. That's the desert-rock inheritance: the voice is another rhythm instrument, and the refrain behaves like a mantra. From *Lullabies to Paralyze* (2005) on, repetition drops and the verses carry the exposition. No later album repeats as much as any of those three, and on the last one, *In Times New Roman...* (2023), 17% of the lines repeat, half as many as on the debut. *Villains* (2017), produced with Mark Ronson and built on groove, brings some of the repetition back and also has the longest lyrics: the music recovers the loop while the words keep arguing.

{{< figure class="wide" link="/img/qotsa-evolution/form-by-album.svg" src="/img/qotsa-evolution/form-by-album.svg" alt="Words per lyric and share of repeated lines for each album; median words rise and repetition falls, with a rebound on Villains" caption="Each dot is a lyric. Median words rise from 132 on the debut to 243 on Villains; repetition falls from 0.35 to 0.17, with a rebound in 2017." >}}

Counting identical lines only goes so far, because a stanza can come back in different words. That's what embeddings are for. A model turns each passage into a list of numbers, a vector, and passages it finds similar get similar lists, so asking whether a stanza returns comes down to measuring the distance between two points. The lyrics went through OpenAI's two models (`text-embedding-3-small` and `-large`), three open models that run locally (E5 large, E5 small, and MiniLM), and TF–IDF, which weights words and knows nothing about meaning.

First they had to be cut, and they were cut every six lines. That makes 513 blocks, which I'll call stanzas for convenience, though only 22 of them match a stanza in the transcription. A stanza's **novelty** is its distance to the earlier stanza it most resembles, relative to the average distance between stanzas in that song. Below 0.5, the stanza counts as a return, and the share of returns is **recurrence**.

In almost any song, novelty falls as the lyric goes on, because there are more and more earlier stanzas to resemble. On the albums from 1998 to 2002 it falls much further in the last quarter, when the closing refrain shuts the loop. On the ones from 2013 to 2023, the last stanzas are still bringing something new.

{{< figure class="wide" link="/img/qotsa-evolution/novelty-profile.svg" src="/img/qotsa-evolution/novelty-profile.svg" alt="Six panels, one per representation, show stanza novelty falling across the song; on the early albums it falls furthest in the last quarter" caption="Novelty: distance from each stanza to the most similar earlier stanza, scaled by the song's mean pairwise distance. Low novelty means returning to material already sung." >}}

All six representations see novelty rise from the early albums to the late ones, and in five, recurrence falls by more than chance would explain (in the sixth, E5 small, it falls too, but with p = 0.094). The most telling thing about that agreement is that TF–IDF is part of it. The more lines a lyric repeats, the lower its novelty tends to be (ρ from −0.59 to −0.75), and when a method that only weights words agrees with five neural models, what they're all seeing is on the surface. Discount the repeated lines, and about half of the rise is left, or less. Delete them before measuring, and less than a third is left in the four representations where that was tried.

What if you cut the lyrics somewhere else? In the four representations where that was tried, the result holds with blocks of three and four lines, and it weakens with the stanzas marked in the transcription. With five or seven lines it starts to slip, and with eight it's gone, probably because a block that long mixes the refrain with whatever surrounds it. It also matters where the six-line cut begins. Start it a little further down and the result loses strength; the one I published is the most favorable.

The count of repeated lines depends on none of that, and it falls all the same, from 35% on the first three albums to 21% on the last three. It's also what holds up best when albums are compared instead of songs, a harder test to pass, because there are only eight of them: there, even uncorrected, novelty stands out from chance in only two of the six representations, and recurrence in three. So the study's firmest result is that **the lyrics repeat fewer lines**, and counting them was enough to find it. Calling them the refrain is an interpretation, because the transcription doesn't mark one. The vectors register the same thing when the cut is fine enough, and they add little. I chose the periods after seeing the whole series, so this comparison, like every other one I make between albums, is exploratory.

## The song backwards gives the same number

If the songs stop coming back, are they going somewhere? I tried to answer that with a measure I called **drift**. It takes every pair of stanzas and asks whether the ones that sit further apart in the lyric also sit further apart in vector space, and then compares the result with what the same stanzas give when they're shuffled. It seemed reasonable: a song that advances should move away from its beginning more than a scrambled version of itself.

To have something to check it against, two language models read each lyric with no title, band, or year and marked the ones where something is attempted, a change is reported, or an image comes back with a different meaning. I call that an arc.

| Measure | What it asks | From 1998–2002 to 2013–2023 | Survive among 18 tests | Survive among 116 |
| --- | --- | --- | :---: | :---: |
| Novelty | Does each stanza bring new material? | Rises in all 6 representations (p from < 0.001 to 0.014) | 6 of 6 | 4 of 6 |
| Recurrence | Does a stanza return to an earlier one? | Falls in all 6, and by more than chance in 5 (E5 small: p = 0.094) | 5 of 6 | 4 of 6 |
| Drift | Are distant stanzas farther apart than neighboring ones? | No detectable change (p from 0.068 to 0.78) | 0 of 6 | 0 of 6 |

The last two columns correct for running many tests at once, because with that many, one can come out well by luck. One counts only the 18 in this table; the other, the study's 116 main tests. There's no sign that drift changes over the years, or that it's any different in the 14 lyrics where both readers see an arc. I read that null as evidence that embeddings can't perceive direction.

Drift asks whether stanzas grow further apart as they sit further apart in the song. It does not ask where the song is heading: cosine distance and stanza separation are both symmetric, so a song and its exact reversal get the same drift — and would get the same drift even with a perfect encoder. A null result here therefore does not show that embeddings ignore direction. It shows that this measure cannot test it.

Think of the mileage chart in a road atlas: it tells you how far apart any two towns are, and it says the same thing whether you're going or coming back. Across the 87 lyrics with at least three stanzas, turning the song around changes drift by 0.000 in the four local models where this was checked (the three from before, plus BGE-M3). In a synthetic song, made of six vectors that go step by step from one pole to another, it's 0.973 both ways.

Looking at how far a song ends up from where it started doesn't help either. "Feel Good Hit of the Summer" ends almost where it began, as you'd expect, but "Regular John," the song that opens the first album, ends farther from its beginning than "Fortress" does. The plane below suggests the opposite, because it flattens more than a thousand dimensions into two and keeps only 8% of the variation.

{{< figure class="wide" link="/img/qotsa-evolution/trajectory-pca.svg" src="/img/qotsa-evolution/trajectory-pca.svg" alt="Stanza paths in a PCA plane for three periods, all starting at the origin, with six highlighted songs" caption="E5 large. Every trajectory starts at the origin (hollow dot) and ends at the filled dot. The plane retains only 8% of the variation: it is a view, not the measurement." >}}

I'd also drawn a smaller claim from drift: that in every era, neighboring stanzas resemble each other more than distant ones. With six-line blocks they do. In the four representations that were tested again, a typical lyric lands between the 69th and 81st percentile of its own shuffled versions, where chance would leave it at the 50th. With the transcription's own stanzas, though, it falls to somewhere between the 35th and the 52nd. Most likely the cut was supplying the resemblance, by splitting a stanza in two and leaving the halves in neighboring blocks. I'm withdrawing that claim.

## The only song that passes the test does so on an axis written after reading it

To talk about direction you need a measure that can tell going from coming back. One way is to set two poles, each described in original sentences rather than lyrics, and see whether the stanzas walk from one to the other. On the synthetic song, that projection gives +1.000 forwards and −1.000 backwards.

{{< figure class="wide" link="/img/qotsa-evolution/directional-axis-check.svg" src="/img/qotsa-evolution/directional-axis-check.svg" alt="Left panel shows identical drift forward and reversed on synthetic songs while projection onto an axis flips sign; right panel shows six QOTSA close-reading songs, each on an axis written after reading it, across four local encoders" caption="Left: synthetic pole-to-pole trajectories played forward and backward. Right: Spearman ρ of stanza order along each song's axis, written after reading it, in four local encoders. Filled dots mark p < 0.05: one-sided for the expected turns, two-sided for the controls." >}}

The first test ran on six closely read songs, each with its own axis. Three were expected to turn, and the other three were controls. None of the twelve control tests raised a false alarm, although four of them couldn't have: they belong to "Feel Good Hit of the Summer," which has only four stanzas. "I Sat by the Ocean" shows no heading, because its collision fits in a single line surrounded by stanzas that keep coming back. "Un-Reborn Again" leans toward its turn in all four models, and in none of them does it survive correction over the twelve turn tests.

"Fortress" survives it in just one. It moves toward the offered shelter in all four, and it keeps doing so under the eleven other cuts that could be tried on it. But the corrected p-value, q, gets below the 0.05 limit only in BGE-M3, and by a hair: 0.0496. It manages that with three of the twelve cuts, and if one stanza is dropped from the song, in eight cases out of nine it no longer does.

Nor does the progress in "Fortress" confirm my reading by itself. That reading, the one this essay opens with, was already published when the axis entered the repository, and the axis's two poles say the same thing in other words: one describes someone shut in behind a wall, the other someone offering shelter in case that wall falls. The test shows that the lyric passes from one vocabulary to the other in the order I had read it in. For it to say more than that, somebody who doesn't know the song would have to write the axis.

Across the whole catalog, nothing like that shows up. Three broader axes were tried there: from keeping still to offering a deal with conditions, from doubting appearances to testing trust, and from keeping a trace to letting it go. None of them separates the early albums from the late ones. The first comes closest to the definition of an arc. Even so, in all four models, the fourteen lyrics where both readers see one move along it less than the rest do, the opposite of what was predicted, and the same happens with the third. Of those eight differences only one survives correction, so the rest may be chance. If they aren't, the axes and the readers aren't measuring the same thing, and these data can't say which of the two comes closer to an arc.

## The vector notices that something changed

Maybe the vector was short on room. In OpenAI's models each stanza had to fit in 1,024 numbers, and that might not be enough to hold the relation between two passages. So the same blocks were requested at full dimension, 1,536 and 3,072, and then cut down as far as 256, which these vectors allow because the first numbers in the list carry most of the load.

{{< figure class="wide" link="/img/qotsa-evolution/openai-dimensions.svg" src="/img/qotsa-evolution/openai-dimensions.svg" alt="Dot plot of novelty, recurrence and drift differences for text-embedding-3-small and -large at 256, 512, 1024 and native dimensions" caption="Each row is one OpenAI model at one dimension. Filled dot: p < 0.05. All 16 differences in novelty and recurrence also survive correction among the 24 comparisons between eras, which are the first three columns. Hollow dot: no detectable difference." >}}

On these measures, **256 dimensions lead to the same conclusion as 3,072**. But none of them asks who does what to whom. The closest thing was a set of twelve sentence triplets (a starting sentence, one that says the same thing, and one that says something different). Those were only run at 1,024 dimensions, and both models missed the two triplets in which the participants trade places. Whether a longer vector would help there is still an open question. So is whether the trouble comes from training, which tends to pull together texts about the same thing even when the relation between their actors is reversed.

Another clue came from the six closely read songs. In each one, an early passage and a late one were compared with two descriptions written for that song: A, the starting position, and B, the turn.

{{< figure class="wide" link="/img/qotsa-evolution/arc-endpoints.svg" src="/img/qotsa-evolution/arc-endpoints.svg" alt="Six panels show early and late margins between two descriptions for each song at windows of one, three and six lines" caption="OpenAI large. Hollow circle: early passage. Filled dot: late passage. Right of zero: closer to description B." >}}

In "Fortress," the two passages land on opposite sides with all three neural models that were tried, at one, three, or six lines, and with TF–IDF at three or six. The lyric changes vocabulary when it goes from putting up walls to offering shelter, and for TF–IDF that's enough. The vector notices that the late passage is different; nothing suggests it notices who is protecting whom.

In "I Sat by the Ocean," two ships pass in silence. The line returns twice near the end, and right after it comes the collision. If the passage is a single line, all three models separate the distance from the collision. If it's six lines, none of them does, because the collision gets mixed in with the repeated lines around it. In a search engine, repeated passages can get in the way, because they crowd out others. Here the repetition is part of the meaning: the collision carries weight because it follows the distance, and a system that stripped out repeated passages before indexing could keep the blow without what sets it up.

The last clue came from putting the lines of three six-line passages in reverse order. Their vectors barely moved: cosine with the original, which is 1 when the two are the same, stayed between 0.926 and 0.967 in OpenAI's models and between 0.996 and 0.997 in E5 large. For scale, two different stanzas of the same song sit around 0.51 in OpenAI's models and 0.92 in E5 large, so to all three, a passage with its lines reversed is still almost the same passage.

These results suggest that embeddings may lose the relations between passages: who acts on whom, in what order, under what condition. It's thin proof: two sentence triplets, three reversed passages, and one lyric that dissolves in a wider block. And in a song, the words, the size of the passage, and the label a reader gave it all change at once. What was missing was a text where the relation was the only thing that changed.

## With the same words, the vector can barely tell what happened first

*Nadia handed the backup key to Omar. Omar handed the backup key to Nadia.* The two sentences have exactly the same words, and the key ends up in different hands.

The test is 210 pairs like that one, in English and without a single line from a song. In 70 the roles are reversed, in 70 the order (what happened first, what caused what), and in 70 the condition (*if*, *only if*). One of them is "Fortress" in miniature: Tessa offers shelter to Devon, or Devon offers it to Tessa. Each sentence is looked up with two queries. If the key went from Nadia to Omar, one follows the order of the right sentence, *Nadia gave Omar the spare key* (congruent), and the other says the same thing in the order of the wrong one, *Omar received the spare key from Nadia* (incongruent). That makes four comparisons per pair, 840 in all, and shortcuts are no help: if you count words, the two sentences always tie, and if you go by who or what is named first, you get half of them right.

To find out whether the pairs were well made, a model from another family checked the four comparisons in each one, and in 70 of the 210 it accepted all four. The protocol makes those 70 the primary set, and the table leads with them. The auditor slips too, sometimes on the very thing being measured: the pair with Tessa and Devon was left out because, with the sentence in the passive, it made no difference to the auditor who was sheltering whom. Of the 70, 51 are about roles, 14 about order, and 5 about condition, and none of the 35 cause-and-effect chains made it in.

{{< figure class="wide" link="/img/qotsa-evolution/relational-benchmark.svg" src="/img/qotsa-evolution/relational-benchmark.svg" alt="Left panels show accuracy overall, on the role pairs, and on the order pairs for three baselines, four embedding models and two rerankers; the right panel compares accuracy when word order helps and when it hurts" caption="Filled dot: the 70 pairs the auditor confirmed, with a 95% interval by pair. Faint ring: all 210. On the right, the same 70 with word order helping (filled) and hurting (hollow)." >}}

| Model (all local) | Type | Overall, 70 pairs [95% CI] | Roles (51) | Order (14) | Congruent / incongruent (gap) | All 4 of a pair | Overall, all 210 |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Word overlap | Baseline | 0.500 [0.500, 0.500] | 0.500 | 0.500 | 0.500 / 0.500 (0.000) | 0.0% | 0.500 |
| Position in the sentence | Baseline | 0.500 [0.500, 0.500] | 0.500 | 0.500 | 1.000 / 0.000 (+1.000) | 0.0% | 0.500 |
| TF–IDF (1–2 grams) | Baseline | 0.514 [0.493, 0.536] | 0.520 | 0.500 | 0.579 / 0.450 (+0.129) | 0.0% | 0.506 |
| `multilingual-e5-small` | Bi-encoder | 0.582 [0.543, 0.625] | 0.598 | 0.482 | 0.571 / 0.593 (−0.021) | 10.0% | 0.538 |
| `paraphrase-multilingual-MiniLM-L12-v2` | Bi-encoder | 0.571 [0.529, 0.614] | 0.613 | 0.411 | 0.700 / 0.443 (+0.257) | 4.3% | 0.550 |
| `BAAI/bge-m3` | Bi-encoder | 0.611 [0.564, 0.657] | 0.642 | 0.429 | 0.857 / 0.364 (+0.493) | 14.3% | 0.610 |
| `multilingual-e5-large-instruct` | Bi-encoder | 0.732 [0.679, 0.786] | 0.804 | 0.411 | 0.857 / 0.607 (+0.250) | 30.0% | 0.671 |
| `cross-encoder/ms-marco-MiniLM-L-6-v2` | Reranker | 0.561 [0.507, 0.611] | 0.627 | 0.286 | 0.836 / 0.286 (+0.550) | 5.7% | 0.556 |
| `BAAI/bge-reranker-v2-m3` | Reranker | **0.932** [0.900, 0.961] | 0.926 | 0.929 | 0.971 / 0.893 (+0.079) | 77.1% | 0.826 |

The four embedding models (*bi-encoders*, because they encode each text on its own) score between 0.571 and 0.732, where 0.500 is chance. The best one, E5 large, was given an instruction written for this test: retrieve the passage that expresses the exact same relation. It comes first without it too: with two other instructions from its authors, or with none, it scores between 0.704 and 0.736. On the 14 confirmed pairs about what happened first, such as *The crew sealed the hatch before the pressure dropped* and its reverse, all four fall below chance, from 0.411 to 0.482. Over all 70 order pairs, half of them about cause and effect, they run from 0.450 to 0.525. And when the query tells things in the order of the wrong sentence, three of the four lose between 25 and 49 points. The fourth, E5 small, loses none, but it stays at 0.582.

There was a serious objection: maybe the relation is in the vector and cosine doesn't know how to read it. With those results already in hand, three small classifiers were trained on the same vectors to see whether one of them could find it. Over all 210 pairs, the best added 0.024, and order never got past 0.564. With 168 pairs to train on, another one with far more data might still manage it.

What did move the result was letting the model read the query and the sentence together, which is what a *reranker* does. BGE's reranker, built on the same base as BGE-M3, takes the overall score from 0.611 to 0.932 and order from 0.429 to 0.929, and it gets all four comparisons right in 54 of the 70 pairs. The auditor reads both sentences together too, so it may have confirmed the pairs that are easiest for a reranker. On the 140 it didn't confirm, the lead is half as large, but it's still there: 0.773 against 0.609. And not just any reranker will do. MS MARCO MiniLM, light and widely used in production, stays at 0.561: when word order helps, it scores 0.836, and when it gets in the way, 0.286, well below chance.

The sentences are synthetic, clean, and in English, and most of the confirmed pairs ask who does what to whom. The models all run locally, and nobody fixed a passing score in advance. With those limits, the suspicion about the vectors finally has a test that the songs couldn't give it.

## Dropping the refrain wasn't enough

That leaves the impression I started with. No person has checked it yet, only the two models that marked the arcs, GPT-5.4 mini and Claude Haiku 4.5 (Mini and Haiku from here on). They looked for eight topics first, and then for six subtopics written after exploring the corpus. The arcs come from what a lyric does with those subtopics.

They don't agree much: on whether a song has an arc, their κ is 0.34, where 0 is what chance would give and 1 is perfect agreement. And even if they agreed more, they're two models trained on similar texts, and their agreement is no substitute for a person's judgment. On their own they slip too. In another test, Mini was given the exact lines of "Feel Good Hit of the Summer" and accepted as supported a description in which someone changes their conduct step by step. The lines it cited exist, and they're a list.

With that reservation, the two agree on an arc in 2 of the 34 lyrics from 1998–2002 and in 11 of the 29 from 2013–2023. It's tempting to join the two halves and say that the loop gave way to the arc, and that's what the first version of this essay was called, *From Loop to Arc*. The albums in between won't allow it. On *Lullabies to Paralyze* and *Era Vulgaris* the last stanzas already circle back far less, and across their 25 lyrics the readers agree on a single arc. In the eight that are among the longest in the catalog, they agree on none. Haiku on its own sees eleven in those 25 and four in those eight, so a more gradual version is still standing. *Villains*, meanwhile, is the album with the most agreed arcs (5 in 9 lyrics) and also the one that repeats itself most since 2005: 29% of the lines in a typical lyric, not so far from the debut's 35%.

{{< figure class="wide" link="/img/qotsa-evolution/arcs-by-album.svg" src="/img/qotsa-evolution/arcs-by-album.svg" alt="Share of lyrics with an arc by album and reader, rising on the later albums, with a comparison by thirds of lyric length" caption="An arc is a post-hoc subtopic marked as attempted, changed, or revalued rather than sustained." >}}

Whatever changed around 2013, dropping the refrain wasn't enough to bring it. There's one explanation that form can't see: *...Like Clockwork* came after Homme went through an operation with complications and a depression, both well documented. And there's a duller one, which is that the later lyrics are longer. Once length and repetition are both controlled for, the rise can't be told apart from chance in either reader (p = 0.057 for Mini and 0.725 for Haiku). Under the first rubric, which its own file says was fixed before the catalog was read, Mini sees arcs rise, from 22 of 34 lyrics to 27 of 29. Haiku doesn't: it goes from 9 of 34 to 7 of 29.

## A promise isn't missing anything

The songs' topics hardly change. Averaging the two readers, desire and attachment appear in roughly 60% of the lyrics at both ends of the 25 years, and power and control stays above half almost throughout. What grows is in the subtopics, written after reading and therefore exploratory: offered shelter rises from 4% to 29% of the lyrics, and credibility and promise from 50% to 79%. "Fortress" has both.

{{< figure class="wide" link="/img/qotsa-evolution/topics-timeline.svg" src="/img/qotsa-evolution/topics-timeline.svg" alt="Eight topics and six subtopics, album by album, on an axis of real years; topic rows are nearly flat while offered shelter, credibility and traces rise" caption="Green: topics from the first rubric. Rust: subtopics written later, each under the topic that rises most, in proportion, when that subtopic appears. Shaded ribbon: disagreement between the two readers." >}}

The disagreement between the readers has a shape. Mini sees an arc in 16 songs and Haiku in 39, and 14 of Mini's are among Haiku's. With totals that far apart, κ couldn't have gone above 0.44: even if all 16 of Mini's were on Haiku's list, that list would have 23 left over. And of the 33 times both see the same subtopic and differ on what the lyric does with it, 16 are the same argument: for one it's kept, for the other it's attempted.

In "Fortress," what's in dispute is an offer. Haiku sees three attempts in it (the shelter, the promise, and the effort to hold on to the other person). Mini sees the same positions, standing still, and that's why the song isn't in the matrix below. The song whose change of owner seems clearest to me is exactly the one that splits the readers.

{{< figure class="wide" link="/img/qotsa-evolution/arc-swimlane.svg" src="/img/qotsa-evolution/arc-swimlane.svg" alt="Matrix of subtopics by album with the fourteen lyrics in which both readers see an arc, marking open arcs, asserted changes and disagreements about type" caption="Hollow circle: an open arc (an offer or attempt). Filled: a change treated as having happened. Half circle: readers agree on the subtopic but disagree on development type." >}}

In twelve of the fourteen lyrics in the matrix, the readers also agree on the subtopic. Four report a change or give an image a different meaning, and only partway: in "Emotion Sickness" the fever breaks, but nothing says what broke it. In two more, one reads an attempt where the other reads a fact. The remaining six are attempts with no outcome: three try a remedy and three offer shelter, like "Villains of Circumstance," which promises to come back and never does. I had called them open arcs, as if they were missing an ending. For the ones that offer something, I no longer think anything is missing. A promise is made the moment it's spoken, and keeping it happens outside the song. The deal in "Fortress" is all there in the lyric, even though the lyric never says what the other person answered.

## What still needs human eyes

Four steps are still ahead, and all four need other people.

1. Two or three people who don't know the album, the year, or what the models said read the 14 lyrics in the matrix, "Fortress," and the 8 long lyrics from 2005–2007. Before anyone asks them about an arc, they're asked what the voice is doing in each stanza: telling, asking, offering, or promising.
2. Agreement is measured with Cohen's κ or Krippendorff's α, with bootstrap intervals, and agreement among the people is published next to their agreement with the models.
3. The study is repeated with larger models as readers, on this catalog and on other bands where length and era vary separately. Someone who hasn't read the songs writes the poles of each axis. The rubrics, poles, and margins are published in a commit of their own before anything runs, so that anyone can check what came first.
4. Two people review the 140 pairs the auditor didn't confirm, and the design is carried over to the prose of a real retrieval-augmented generation (RAG) system. That's also the place to see whether going from 256 to 3,072 dimensions changes anything on the pairs, which is what the dimension test never measured.

## Before you trust a number, turn the text around

Read "Fortress" from the last stanza to the first. The voice starts by offering its fortress and ends by telling us the other person is shut away in theirs. The song begins by proposing a deal and winds up describing a state. It's a different song, and drift can't tell. It gives the same number both ways, and it would with 256 dimensions, with 3,072, or with a perfect model, because a distance is the same from either end. A deal isn't. Someone offers and someone receives, and there's a before.

That blindness belonged to the measure, and I pinned it on the vectors. I know a good deal less about them: on laboratory sentences, four local models can barely tell what happened first.

The tests still don't confirm what I heard in "Fortress": the axis that sees it move forward was written after reading it, and that movement survives correction in only one model out of four, barely. About the band, my ear was too quick. I heard one change where there seem to be two, eight years apart: from 2005 on, the lyrics repeat less, and the arcs both readers agree on don't become common until 2013. I still don't know what brought the second one.

The next time a metric hands you a result, ask what would have to happen for it to come out differently. Run it on the same text with the passages in reverse order. If the way it's built means the number can't move, that measure can't tell going from coming back, and a longer vector won't fix it. Then cut the text into pieces of another size and see whether the finding is still there. The models, both the one that makes the vectors and the reranker, need pairs like the one with the key: the same words, the relation reversed, written in your own system's prose. The [test code](https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/tree/master/research/qotsa-evolution/synthetic-relational-benchmark) is ready for them, and it's worth running, because these rates don't carry over by themselves to technical manuals, company policies, or clinical notes. And before you rely on your own reading, get one from somebody who doesn't know what you were hoping to find. If you're going to measure along an axis, have somebody who hasn't read the text write its poles.

Reversing a text takes one line of code. Writing the pairs takes a good deal longer, and at the end of it you may have to take back something you've already published. This essay has taken back four conclusions, and the address of this page still carries one of them: *from loop to arc*.

<details>
<summary><strong>Experiment record and practical limits</strong></summary>

**Corpus.** Eight studio albums, from *Queens of the Stone Age* (1998) to *In Times New Roman...* (2023): 90 tracks, 88 of them with lyrics (LRCLIB transcriptions; the Genius alternatives were kept to check sensitivity). Cut every six lines, they make 513 blocks, 2 to 12 per song, and 87 songs have at least three. The lyrics, the vectors, and the providers' responses stay in a private cache; the public JSON files hold only identifiers, derived metrics, labels, and low-dimensional coordinates.

**The cut.** Until 29 December 2026, the essay said the lyrics had been split at their blank lines. They hadn't: the code cuts every six lines and skips the empty ones. Only 22 of the 513 blocks match a stanza in the transcription, and of the 341 cuts that can be checked, 251 fall inside one. Fifteen lyrics (4 early, 11 late) have no blank lines at all, and in the cut by stanzas each counts as a single block and stays out of the comparison. The comparison between early and late albums was repeated with thirteen other cuts in E5 large, E5 small, MiniLM, and TF–IDF, but not in OpenAI's models. The table gives the lowest and highest one-sided p of those four representations, how many of the eight novelty and recurrence tests survive correction (which for each cut also covers the four drift tests), and, over the whole catalog, each representation's median drift. The permutations were drawn again, so the published row can differ in the third decimal. The full results are in [this JSON](/research/qotsa-evolution/cut-sensitivity.json).

| Cut | Blocks | Novelty (p) | Recurrence (p) | Survive correction | Drift percentile |
| --- | :---: | :---: | :---: | :---: | :---: |
| Every 3 lines | 985 | < 0.001 to 0.006 | < 0.001 to 0.001 | 8 of 8 | 71–80 |
| Every 4 lines | 748 | 0.005 to 0.015 | < 0.001 to 0.011 | 8 of 8 | 70–79 |
| Every 5 lines | 609 | 0.013 to 0.142 | 0.002 to 0.460 | 2 of 8 | 73–81 |
| **Every 6 lines (published)** | 513 | < 0.001 to 0.015 | < 0.001 to 0.094 | 7 of 8 | 69–81 |
| Every 6, starting 1 to 5 lines later | 528–591 | 0.002 to 0.550 | < 0.001 to 0.336 | 1 to 4 of 8 | 73–90 |
| Every 7 lines | 446 | 0.033 to 0.175 | 0.001 to 0.930 | 2 of 8 | 70–79 |
| Every 8 lines | 391 | 0.031 to 0.394 | 0.769 to 0.977 | 0 of 8 | 62–79 |
| Every 10 lines | 328 | 0.017 to 0.502 | 0.997 to 1.000 | 0 of 8 | 62–83 |
| The transcription's stanzas (73 lyrics; 71 for drift) | 563 | 0.006 to 0.099 | 0.015 to 0.021 | 0 of 8 | 35–52 |
| Those stanzas, or 6 lines where there are none | 647 | 0.002 to 0.013 | < 0.001 to 0.003 | 8 of 8 | 40–54 |

Repeated lines don't depend on the cut: their median falls from 35% on the first three albums to 24% in 2005–2007 and 21% on the last three (p = 0.0002). From the first album to the last, it falls from 35% to 17%. The lyric of "Fortress" has no blank lines, and eleven other cuts change it. Under all of them it keeps its sign in the four models, although in E5 small ρ gets as low as 0.07. In BGE-M3 the largest p is 0.0302, and the song survives correction under three of the twelve: the published one (q = 0.0496), the three-line one (0.020), and the six-line one that starts a line later (0.043).

**Representations.** OpenAI `text-embedding-3-small` and `-large` at 1,024 dimensions (October 2026) and at native dimension (3 November 2026; 21,822 tokens per model, USD 0.0033 in total), with Matryoshka prefixes of 512 and 256. Locally, `multilingual-e5-large-instruct`, `multilingual-e5-small`, and `paraphrase-multilingual-MiniLM-L12-v2` (256-token window), plus `BAAI/bge-m3`, added for the axes and the sentence test. TF–IDF uses unigrams and bigrams. The six main representations rank the songs almost identically on novelty (ρ from 0.77 to 0.97).

**Trajectories.** Drift is the Spearman correlation between \(|i - j|\) and \(1 - \cos(v_i, v_j)\), turned into a percentile against reorderings of the same stanzas (all of them up to six stanzas, 2,000 random ones above that): between 74% and 82% of the lyrics exceed 0.50, between 8% and 20% reach 0.95, and the medians by period run from 0.67 to 0.84. Periods are compared with 20,000 permutations within thirds of stanza count, and the 18 tests in this family are corrected together (BH-FDR). Novelty rises in all six representations (one-sided p from < 0.001 to 0.014, q ≤ 0.025; with only the two ends, p from 0.0002 to 0.020). The fall in recurrence is significant in five (q ≤ 0.025) and, with only the two ends, in four (E5 large lands at p = 0.051 and E5 small at 0.070). In E5 small its median drops to 0 in the middle period and then climbs again. The 14 lyrics with an arc are compared with the other 73 by a two-sided Mann–Whitney test, and their drift can't be told apart from the rest (p from 0.43 to 0.94). Late-minus-early novelty does rise from the early albums to the late ones in five of six representations after correction (in E5 small, q = 0.051), because the closing refrains of the early albums pull their final novelty down. But on a clean path from pole to pole it equals 0.000 both ways, and it doesn't pick out the lyrics with an arc (p from 0.57 to 0.98).

**Dimensions and albums.** Across OpenAI's eight variants, the 16 differences between eras in novelty and recurrence survive correction among their 24 tests, and drift doesn't shift (p from 0.24 to 0.73). None of another 24 tests picks out the lyrics with an arc (p from 0.38 to 1.00). Song by song, novelty at 256 dimensions correlates with novelty at native dimension at 0.95 in `large` and 0.97 in `small`. In the neural models, the center of one album sits somewhat farther from another's the more years separate them (ρ from 0.26 to 0.34; in TF–IDF, −0.02), but with eight albums none of those correlations can be told apart from chance (exhaustive permutation, p from 0.07 to 0.12 in the neural ones).

{{< figure class="wide" link="/img/qotsa-evolution/catalogue-pca-centroids.svg" src="/img/qotsa-evolution/catalogue-pca-centroids.svg" alt="Six panels place the center of each album's stanzas on the catalog's first two principal components, connected in release order" caption="Each dot is the center of one album's stanzas. Rust, violet and green: early, middle and late periods." >}}

**All the tests together.** The 116 main tests are 18 on trajectories, 48 on OpenAI's dimensions, 14 on the readers, 12 on the song axes, and 24 on the catalog axes; six appear twice, and without them the counts for novelty, recurrence, and drift don't change. With all of them corrected at once, novelty lands just outside in `large` and TF–IDF (q = 0.052), and so does recurrence in E5 large (0.053); in E5 small, recurrence comes out at 0.23. Of the 16 differences between eras across OpenAI's dimensions, 10 are left. The checks in this paragraph and the next two are in [this JSON](/research/qotsa-evolution/robustness-checks.json).

**Albums as the unit.** The tests treat every song as independent, and songs come in albums. The first three albums against the last three can be split in only 20 ways, so p can't go below 0.05, and no measure gets below 0.10, repeated lines included. Spreading the three periods over the eight albums gives 560: the fall in repeated lines has p = 0.005; novelty goes below 0.05 in E5 large (0.046) and E5 small (0.039), and recurrence in `small` (0.018), `large` (0.016), and TF–IDF (0.004). These p-values are uncorrected. Songs on the same album are hardly more alike than songs on other albums from their period (intraclass correlation from −0.06 to 0.10).

**Novelty without the repeated lines.** With the share of repeated lines in the regression, between 32% and 60% of the rise is left when the log of the stanza count is controlled for, and between 24% and 53% with the thirds this essay uses. The other test deletes every line that has already appeared, cuts the lyric again, and recomputes the vectors: 30% is left in E5 large, 28% in E5 small, 4% in TF–IDF, and 1% in MiniLM, and in none of them can it be told apart from chance (p from 0.078 to 0.94). OpenAI's models weren't rerun.

**Reversal and axes.** Reversing the 87 lyrics with at least three stanzas changes both drift and the relative distance between first and last stanza by 0.000, in all four local models. On the clean synthetic path, six stanzas between two poles 60° apart, drift is 0.973 both ways and ρ along the axis is +1.000 and −1.000 (percentiles 0.999 and 0.001). Over 100 noisy paths of eight stanzas in 384 dimensions (σ = 0.04), mean drift is 0.8985 both ways and mean ρ is +0.9998 and −0.9998. Each pole is defined by four anchor sentences in English, written after reading the song. The table gives ρ and, in parentheses, p: one-sided for the three expected turns and two-sided for the controls, over every possible order of the stanzas (for "Un-Reborn Again," which has twelve, over two million random ones).

| Song | E5 large | E5 small | MiniLM | BGE-M3 |
| --- | :---: | :---: | :---: | :---: |
| "Fortress" (turn) | 0.617 (0.043) | 0.667 (0.029) | 0.467 (0.106) | 0.833 (0.0041) |
| "Un-Reborn Again" (turn) | 0.315 (0.160) | 0.545 (0.036) | 0.559 (0.032) | 0.280 (0.190) |
| "I Sat by the Ocean" (turn) | 0.300 (0.342) | −0.400 (0.775) | −0.100 (0.608) | 0.100 (0.475) |
| "Feel Good Hit of the Summer" (control) | 0.400 (0.750) | −0.400 (0.750) | 0.400 (0.750) | −0.400 (0.750) |
| "Sick, Sick, Sick" (control) | −0.600 (0.097) | −0.250 (0.521) | −0.100 (0.810) | −0.017 (0.982) |
| "Villains of Circumstance" (control) | 0.257 (0.658) | 0.314 (0.564) | −0.029 (1.000) | 0.371 (0.497) |

Of the twelve turn tests, only "Fortress" with BGE-M3 survives correction (q = 0.0496; with 2,000 random orders, 0.042 had been published). With the same stanza removed in all four models, q runs from 0.064 to 0.143 in eight of the nine cases and drops to 0.032 when the fourth is missing. Of the twelve control tests, four couldn't have failed: with the four stanzas of "Feel Good Hit of the Summer," the lowest possible two-sided p is 0.083. The three catalog axes don't separate the eras with any model (two-sided p from 0.12 to 0.90). On two of them, from keeping still to offering a deal and from keeping to letting go, the 14 lyrics with an arc advance less than the other 73 in all four models. That difference survives correction only once, on the axis from keeping to letting go with MiniLM (p = 0.0015, q = 0.036).

**The sentence test.** Roles cover agent and patient, transfers, and asymmetric social verbs; order covers `before`/`after` and causal chains; condition covers `if`/`then` and `only if` (*The vault opens only if two officers enter their keys* and its converse). The two sentences in each pair have the same words, verified in code, and half of the 840 comparisons are congruent. The auditor was an inference model, `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`. On the 65 condition pairs it didn't confirm, what it mostly does is take the converse as equivalent (129 of the 197 rejected comparisons). On the 56 order pairs, it doesn't accept the correct paraphrase (107 of 142), and the same goes for the 19 role pairs (39 of 48).

On the 70 confirmed pairs, BGE's reranker beats BGE-M3 by 0.321 (95% CI by pair, over 10,000 resamples, [0.271, 0.371]), and on the other 140, by 0.164 ([0.125, 0.204]). When the two input orders are averaged, it reaches 0.961, with 62 of the 70 pairs complete. On the five condition pairs, the embedding models score between 0.600 and 0.900, and five pairs aren't enough to conclude anything. The other table the protocol asks for, as a sensitivity check, uses all 210:

| All 210 pairs | Overall [95% CI] | Roles | Order | Condition | `if` / `only if` | Congruent / incongruent (gap) | All 4 of a pair |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Word overlap | 0.500 [0.500, 0.500] | 0.500 | 0.500 | 0.500 | 0.500 / 0.500 | 0.500 / 0.500 (0.000) | 0.0% |
| Position in the sentence | 0.500 [0.500, 0.500] | 0.500 | 0.500 | 0.500 | 0.500 / 0.500 | 1.000 / 0.000 (+1.000) | 0.0% |
| TF–IDF (1–2 grams) | 0.506 [0.496, 0.515] | 0.518 | 0.500 | 0.500 | 0.500 / 0.500 | 0.533 / 0.479 (+0.055) | 0.0% |
| `multilingual-e5-small` | 0.538 [0.519, 0.558] | 0.582 | 0.482 | 0.550 | 0.607 / 0.493 | 0.543 / 0.533 (+0.010) | 5.7% |
| `paraphrase-multilingual-MiniLM-L12-v2` | 0.550 [0.520, 0.580] | 0.604 | 0.450 | 0.596 | 0.800 / 0.393 | 0.631 / 0.469 (+0.162) | 10.5% |
| `BAAI/bge-m3` | 0.610 [0.582, 0.639] | 0.618 | 0.514 | 0.696 | 0.900 / 0.493 | 0.752 / 0.467 (+0.286) | 15.7% |
| `multilingual-e5-large-instruct` | 0.671 [0.642, 0.701] | 0.768 | 0.525 | 0.721 | 0.864 / 0.579 | 0.755 / 0.588 (+0.167) | 22.9% |
| `cross-encoder/ms-marco-MiniLM-L-6-v2` | 0.556 [0.527, 0.586] | 0.618 | 0.468 | 0.582 | 0.771 / 0.393 | 0.769 / 0.343 (+0.426) | 8.1% |
| `BAAI/bge-reranker-v2-m3` | **0.826** [0.799, 0.852] | 0.907 | 0.761 | 0.811 | 0.921 / 0.700 | 0.900 / 0.752 (+0.148) | 50.0% |

Over all 210, the four embedding models fall below 0.48 on `before`/`after`. On condition, the wording seems to matter. If the sentence says *if the server overheats* and the query says *whenever the server gets too hot*, both put the marker right before the condition; with *only if*, the query has to put it another way, and every model drops. BGE's reranker beats BGE-M3 by 0.217 ([0.183, 0.250]; p = 0.0001, q = 0.00016), and with the two input orders averaged it reaches 0.850, with 55.7% of the pairs complete. MS MARCO MiniLM is 0.006 away from MiniLM ([−0.026, 0.037], p = 0.77).

E5 large's instruction was *Given a query, retrieve the passage that expresses the exact same relation*. With it, the model scores 0.732 on the 70 pairs and 0.671 on all 210. With its authors' web-search instruction, 0.704 and 0.661; with their similar-text one, 0.732 and 0.670; with none, 0.736 and 0.688. None of those differences can be told apart from chance (p from 0.19 to 1). Everything ran locally, with no paid calls and with 64-bit dot products; an initial float16 run gave E5 large 37 rounding ties, which moved its score by 0.002.

**Probes.** They were designed after seeing the results, and they use all 210 pairs. They're trained with five folds grouped by pair, with scalers and regularization fitted on training data only, and a control that never sees the query scores exactly 0.500 in all four models.

| Accuracy | E5 small | MiniLM | BGE-M3 | E5 large |
| --- | :---: | :---: | :---: | :---: |
| Cosine | 0.538 | 0.550 | 0.610 | 0.671 |
| Weighted cosine | 0.524 | 0.520 | 0.602 | 0.646 |
| Bilinear, over 32 components | 0.515 | 0.518 | 0.531 | 0.548 |
| Siamese network with 128 units | 0.523 | 0.540 | 0.633 | 0.693 |
| Same network, on an unseen subtype | 0.488 | 0.440 | 0.595 | 0.669 |
| Same network, on order only | 0.471 | 0.479 | 0.525 | 0.564 |

**Readers.** `gpt-5.4-mini` and `claude-haiku-4-5-20251001`, with no title, artist, or year. The eight topics and a first set of arc labels come from the first rubric; the six subtopics were written after exploring the catalog. There are 20,000 permutations, within thirds of word count. The logistic regression controls for log word count and the share of repeated lines. The q-values correct for 14 tests.

| Lyrics with an arc | Mini | Haiku | Both |
| --- | :---: | :---: | :---: |
| 1998–2002, 2005–2007, 2013–2023 | 2/34, 2/25, 12/29 | 10/34, 11/25, 18/29 | 2/34, 1/25, 11/29 |
| Shuffling all three periods, p (q) | 0.002 (0.010) | 0.027 (0.048) | 0.003 (0.010) |
| Only the two ends, p | 0.038 | 0.056 | 0.051 |
| Odds ratio per decade, year only | 3.68 | 1.79 | not computed |
| Controlling for length and repetition [95% CI] | 2.35 [0.975, 5.663] | 1.13 [0.571, 2.240] | 2.20 [0.871, 5.541] |
| Same, p (q) | 0.057 (0.089) | 0.725 (0.725) | 0.096 (0.122) |
| First rubric, 1998–2002 to 2013–2023 | 22/34 to 27/29 (p = 0.013) | 9/34 to 7/29 (p = 0.629) | not computed |

Of the 33 disagreements over what a lyric does with a subtopic, the 16 between "kept" and "attempted" break down like this: six about holding on to the other person, three about offered shelter, two about credibility and promise, two about the remedy, two about traces, and one about the self as a price. Mini left 10 of its 153 developments unclear, and Haiku none. Neither reader marked the turn in "I Sat by the Ocean," though the rubric had a box for an image that comes back in a different role.

**Subtopics.** Averaging the two readers, traces of a bond rise from 24% to 43% of the lyrics. Within credibility, doubting appearances falls by about half in both, while two categories grow: promises or assurances, and accusations or withdrawn trust. In Haiku, erased traces go from 3 lyrics to 11 and kept ones from 8 to 7; Mini marks few. The two readers mark rejected, failed, or costly remedies in both eras, from "You Would Know" (1998) to "Sicily" (2023), though the count depends on borderline cases.

{{< figure class="wide" link="/img/qotsa-evolution/mechanism-shift.svg" src="/img/qotsa-evolution/mechanism-shift.svg" alt="Dumbbell chart by reader showing how the share of specific mechanisms within credibility, traces and remedy changes between the early and late albums" caption="Outline: 1998–2002. Filled: 2013–2023." >}}

**Close reading and retrieval.** The twelve triplets are original English sentences. OpenAI `small` gets 9 right, `large` 7, and TF–IDF 3, and all three miss both participant swaps. On the two that `small` gets right and `large` misses, `small` wins by 0.0007 and 0.0017, and neither is about roles, so the difference doesn't say which model is better. The reversed passages come from "Un-Reborn Again," "I Sat by the Ocean," and "Fortress"; cosine with the original runs from 0.958 to 0.966 in `small`, from 0.926 to 0.967 in `large`, and from 0.996 to 0.997 in E5 large. The reference is the mean cosine between the different stanzas of each song, and its median over the catalog is 0.504, 0.514, and 0.924. The search used six queries and four blocks per query, and it measures whether the evidence turns up, not whether an answer would be good. Over the full catalog, OpenAI's two models completed 0 of 6 tasks and found 2 of the 18 evidence lines. Within the right songs they completed 2 of 6, where chance would complete 1.89 on average, and one of those two couldn't fail, because there were only four blocks to choose from.

**What the history can't prove.** In git, no design appears before its results. The rubrics, the triplets, and descriptions A and B went in on 29 December 2026, almost two months after the essay was published; the axes and the sentence test went in the same day, in the same commit as their results. The triplets and the descriptions carry October dates and a hash, and the topic rubric says it was fixed before the readings, but only the files themselves say so.

**Limits.** Each row is a reason not to take these results any further, and what it would take to do so.

| Limit | Why it matters | What it would take |
| --- | --- | --- |
| Small catalog: 8 albums, 88 lyrics, 513 blocks | Each album contributes 9 to 14 songs, and any trend across albums has eight points. With albums as the unit, novelty stands out from chance in 2 of 6 representations | Add other complete discographies and report each album's uncertainty |
| Multiple comparisons | The p-values in the original tables were uncorrected across representations, periods, and measures; read them as exploratory. Under BH-FDR, novelty survives in 6 of 6 representations and recurrence in 5 of 6 when their 18 tests are corrected, and each in 4 of 6 when all 116 are. Arcs don't once length and repetition are controlled for, and neither do the catalog axes in the expected direction | Fix the families of tests in advance and publish BH-FDR or Holm adjustments beside the uncorrected p-values |
| Direction | Drift is invariant to order reversal. Testing direction needs a measure that changes sign when the song is reversed, such as projection onto a semantic axis fixed in advance | Preregistered signed axes, or asymmetric sequence models |
| Two small readers, no human validation | κ from 0.25 to 0.56 depending on the subtopic, and 0.34 for "has an arc" with a ceiling of 0.44. The biases they share, the rubric written after exploring the corpus, and the 16 of 33 disagreements between "kept" and "attempted" all weigh on the counts | Several people reading blind the 14 agreed lyrics, "Fortress," and the 8 long ones from 2005–2007, and saying what the voice does in each stanza |
| Period, length, and repetition move together | Controlling for length and repetition takes away almost all of Haiku's rise in arcs (odds ratio per decade, from 1.79 to 1.13) and leaves Mini and the arcs both agree on above p = 0.05 | Match lyrics on length and repetition, or study bands where form and era come apart |
| Six-line blocks, mixed voices, no audio | The cut doesn't follow the stanzas, and LRCLIB's blank lines aren't verified verse and chorus labels either. Only 11 of the 90 tracks have a documented lead vocal, and the recording carries harmonic and dynamic movement that the text doesn't have | Verified sections, full credits per track, and an analysis aligned with the audio |
| Scope of the sentence test | 210 synthetic pairs in English, of which an auditing model confirmed 70 and no person has reviewed the rest; four embedding models and two rerankers run locally; probes designed after seeing the results, with 168 training pairs; and no threshold fixed beforehand | Two people reviewing the 140 pairs the auditor didn't confirm, domain documents, pairs in other languages, including Spanish, commercial models at several dimensions, and preregistered margins |

**Versions.** The essay was published on 3 November 2026 as *From Loop to Arc* and renamed *More Dimensions, Same Blind Spot* the same day. Across its versions, the essay has withdrawn four conclusions: that embeddings can't perceive direction, that the loop gave way to the arc, that neighboring stanzas resemble each other more than distant ones, and that my ear seemed to have been right about "Fortress." It also said the rise in novelty survived correction in all six representations, which holds only among its own 18 tests. The details are in [Methods & corrections](/research-notes/).

**Cost.** The original reading of the catalog and OpenAI's embeddings cost USD 3.61 in total, under a USD 5 ceiling. The axes, the audit, the sentence test, the probes, the test of the cuts, and the robustness checks ran locally, at USD 0.00.

</details>

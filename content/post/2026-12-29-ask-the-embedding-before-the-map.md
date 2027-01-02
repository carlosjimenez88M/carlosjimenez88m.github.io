---
author: Carlos Daniel Jiménez
date: 2026-12-29T07:00:00-06:00
lastmod: 2027-01-01
title: "My Map of Songs Had Two Islands: English and Spanish"
description: "The map of 120 lyrics, half in English and half in Spanish, was showing their language. An axis built from example sentences showed what it hid: where each song puts the threat."
categories: ["Engineering", "Music Analysis"]
tags: ["embeddings", "multilingual", "semantic-axes", "UMAP", "BERTopic", "evaluation", "lyrics"]
draft: false
images: ["/research/fear-lyrics/story/en/fear-language-geometry.png"]
socialImageAlt: "My Map of Songs Had Two Islands: English and Spanish"
gist:
  holds: "The map sorted the songs by language. Example sentences did make it possible to ask whether the threat was inside or outside."
  fails: "That the model follows what happens inside each song: from block to block it barely follows the voice."
  who: "An AI drafted the example sentences, and I checked them. The reading they're compared with came from a language model, Claude Opus 5.5, that recognizes nearly all the songs, and no person has reviewed it."
readerGuide:
  summary: "With both E5 models, all 120 songs had their five nearest neighbors in their own language. Removing each language's mean brings that down to chance in the larger one, and the map still doesn't show where a song puts the threat. An axis built from example sentences does: given one song with the threat inside and one with it outside, it agrees with a separate reading 89% of the time. Inside a single song, the vector barely follows the voice."
  scope: "Lyrics only, in English and Spanish, from 120 songs chosen by hand; the tests on where the threat is use the 56 that carry fear, and the one that goes block by block uses 116. The reading used as a reference comes from a language model that recognizes almost every song, with no human readers. With MiniLM the language weighed much less."
  resources:
    - label: "Code and public results"
      url: "/examples/fear-lyrics-study.zip"
    - label: "The essay this comes from: Fear Moves from the Street to the Mind"
      url: "/post/2026-10-11-fear-songs-embeddings/"
---

Take 120 songs, half in English and half in Spanish, turn each one into a vector with a multilingual model, and look up the five closest to each one. With the two E5 models tested here, all of those neighbors, 100%, are in the same language as the song. An English song about a war doesn't have a single Spanish one among its five, whatever the Spanish ones are about.

A vector here is a list of numbers that stands for a text, also called an embedding; the model is trained so that texts with similar meanings end up close together. These were meant for something else: finding out where each lyric puts the threat, out in the street or in the singer's own head. That's the question in [Fear Moves from the Street to the Mind](/post/2026-10-11-fear-songs-embeddings/), where a language model reads the lyrics and the embeddings help check what it found. Until December 29, 2026, this was a section of that essay. It has its own post because the same thing can happen with texts that have no fear in them: you get a map with two clean islands, and the islands are the two languages.

## The two islands are the two languages

Each lyric is cut into blocks of up to eight lines, and each block becomes a vector. The main model is `multilingual-e5-large-instruct`, which runs locally, so no lyric leaves the machine at this step; E5 small and multilingual MiniLM are there for comparison. The most natural attempt is to let the topics come out on their own, with BERTopic, a tool that groups texts by the closeness of their vectors. When I tried it, the groups turned out to be mostly language and vocabulary. The maps below are made with UMAP, which flattens the vectors to two dimensions so they can be drawn.

{{< figure class="wide" link="/research/fear-lyrics/story/en/fear-language-geometry.svg" src="/research/fear-lyrics/story/en/fear-language-geometry.svg" alt="Three UMAP projections of the same blocks: with E5 small and E5 large two islands appear by language; removing each language's mean mixes them" caption="With the two E5 models, uncorrected, the five nearest neighbors of every song are in its own language. In the large one, removing each language's mean brings that share back to chance." >}}

With E5 small and with E5 large, **100%** of each song's five nearest neighbors are in its own language. With MiniLM it's 62%, so how much the language weighs depends on the model. The large one also takes an instruction, *represent what the speaker fears, where the threat comes from, and how they respond*, and that alone doesn't fix it. What works is removing each language's mean, as [Libovický, Rosa, and Fraser](https://aclanthology.org/2020.findings-emnlp.150/) propose: the share drops to 51%, which is chance (E5 small stays at 57%). An analysis of lyrics in two languages that uses one of those two models and skips this step will discover, with great confidence, that English and Spanish are different.

## Without the language, the map gathers scenes and choruses

To know whether the map helps with the question, you need an answer to compare it with. Here the answer comes from six readers that are all the same language model, Claude Opus 5.5: each lyric got [two separate readings](/post/2026-10-11-fear-songs-embeddings/#the-reader-cant-see-the-title-but-it-almost-always-knows-the-song), without artist, title, or year, that note whether there's fear, where the threat is, and how the voice responds. They heard fear in 56 songs, in 50 of them in both readings, and in 94% of those 50 the two agree on where the threat is. In a separate test, the same model could name 110 of the 120 titles. So what follows measures how closely the vectors match that reader, which isn't the same as being right. The vectors aren't told where the readers put the threat, but it's the readings that choose the passages and decide how much each one weighs.

{{< figure class="wide" link="/research/fear-lyrics/story/en/fear-map-vs-question.svg" src="/research/fear-lyrics/story/en/fear-map-vs-question.svg" alt="Left: UMAP of 320 fear passages colored by where the threat sits, mixed. Right: the songs on the outside-inside axis, ordered by zone" caption="The same fear passages, without the language signal. The free map shows tendencies without borders; the axis orders the zones the readers marked, with overlap. It shows 9 songs inside and the table below counts 10: on Losing My Religion the readings split between inside and losing a bond, so the figure puts it in between." >}}

Taking the language out doesn't make the fear appear. Free clustering of the songs becomes unstable: repeated on resampled songs, the groups match each other at about 0.4 on a scale where 1 is identical and 0 is chance (ARI). And they hardly resemble the readers' categories, about 0.3 where 1 would be the same classification (NMI). A passage's neighbors share a scene, a vocabulary, or a chorus, but not the place of the threat: a 10-nearest-neighbor classifier gets the zone right in 59% of the passages, and always answering "outside" gets 65%. UMAP and BERTopic are still good for exploring. Nobody asked them where the threat was.

## With example sentences at each pole, the axis tells outside from inside {#with-two-poles-written-by-hand-the-axis-tells-outside-from-inside}

Asking an embedding space a question means writing examples of both answers. For each dimension there are two poles of anchor sentences, which an AI drafted and I checked, half in English and half in Spanish, as parallel translations: 16 per pole for where the threat is and for how the voice responds, 12 for whether the fear belongs to an "I" or a "we." *I'm afraid of the stranger who keeps spying on my house* is at one pole and *I'm scared of my own thoughts; I can't trust myself* at the other. In the second dimension, it's *I'm scared, so I hide and wait for it to pass* against *I'm scared, but I stand up and face it*: the fear is the same, and only the answer changes. The axis is the difference between the poles, an idea that comes from [Kozlowski, Taddy, and Evans's geometry of culture](https://arxiv.org/abs/1803.09288) and from [SemAxis](https://arxiv.org/abs/1806.05521), and every lyric gets projected onto it. The table says how often the axis correctly orders a pair of songs that the readers had separated; 0.5 is chance. The second column tests whether the axis of "I" against "we" separates the songs whose threat is collective from the rest. In the third, confronting includes deciding to act, and fleeing includes freezing, pleading, and giving up.

| AUC against the readings [90% interval] | Outside → inside | Collective threat | Flee → confront |
| --- | ---: | ---: | ---: |
| Multilingual MiniLM | 0.77 [0.61–0.91] | 0.77 [0.65–0.88] | 0.54 [0.38–0.70] |
| E5 small | 0.79 [0.64–0.92] | 0.73 [0.61–0.84] | 0.69 [0.54–0.83] |
| E5 large instruct, no instruction | 0.85 [0.74–0.94] | 0.80 [0.69–0.89] | 0.69 [0.54–0.84] |
| **E5 large instruct, with fear instruction** | **0.89 [0.79–0.96]** | **0.85 [0.74–0.93]** | **0.72 [0.57–0.85]** |
| Songs compared | 10 inside vs 34 outside | 22 collective vs 34 other | 22 confront vs 17 flee |

The outside-to-inside axis gets 100% of the anchor sentences held out while building it, and with the songs it reaches **0.89**. The intervals are wide because there are 56 songs, and only 10 of them have the threat inside. In paired comparisons, resampling the same songs for each model, the large model with the instruction beats MiniLM on all three axes and E5 small on two. Against the same model without the instruction it gains between 0.02 and 0.05, and the intervals for that difference include zero (+0.035 [−0.012, +0.085] on the outside-to-inside axis), so I can't claim the instruction helps.

Three more things limit that 0.89. Two of those 10 songs, *Losing My Religion* and *Hurt*, have only one of their two readings counted as inside. Of the 56, 24 were picked for their fear. And when the anchor sentences were written I already knew which change I was looking for, though not a single lyric had been projected yet.

In the fear essay, this axis is what checks the reader: over the years it moves inward, [the same way the readings do](/post/2026-10-11-fear-songs-embeddings/#what-embeddings-see-and-what-they-miss), by 0.23 standard deviations per decade (p = 0.01). On its own that looks unlikely to be chance; once you count that 18 slopes were tested, the evidence is weaker (q = 0.065).

## It recognizes a war and loses track of poverty

You can ask about topics the same way. The readers had also noted what surrounds the fear in each song, such as war, the street, or the family, and each topic got one sentence in each language, with no opposite pole. The right-hand side of the figure says whether the songs the readers marked come out closer to that sentence. The left-hand side, by period, belongs to the fear essay.

{{< figure class="wide" link="/research/fear-lyrics/story/en/fear-subtopics-context.svg" src="/research/fear-lyrics/story/en/fear-subtopics-context.svg" alt="Heatmap of eleven fear subtopics by period and bars with the embeddings' AUC for recognizing each subtopic" caption="Left: share of fear songs whose context includes each subtopic, according to the readers (a song can have several). Right: whether a question to the embedding space distinguishes the songs with that subtopic." >}}

What the model recognizes best is scenes. It can tell war (AUC 0.99, with only 4 songs), control in a relationship (0.82; "Gender violence" in the figure), street and crime (0.81), and monsters (0.80). With poverty (0.50), fame (0.53), and family (0.54) it's close to guessing. These are small groups, from 4 to 22 songs, and I didn't compute intervals for them. Family also depends on the model, since MiniLM gets it to 0.74. Poverty doesn't come out with any: it runs from 0.36 to 0.59. You recognize a war by what it names. Poverty, in a song, is often the background of another story, and that may be why it slips past; one way to check would be to write poverty anchors as concrete scenes, like an eviction or a layoff.

## The vector places a lyric but doesn't follow it

A song can open in fear and end in defiance. The readers noted that too, block by block, as the state of the voice from threat to control, and a vector that followed the song would move with it along the axis for fleeing or confronting. Overall, the correlation between the two is 0.32. Within a single song it falls, on average, to **0.15**, over the 116 songs that allow the comparison. The vector places a lyric and hardly notices when the voice changes state, which is what separates *Ansiedad* from *Anti-Hero*: both are afraid of their own head, and only in the first does the voice come to decide something. For that, someone still has to read.

## The language showed up uninvited, and the threat had to be asked for {#remove-the-language-ask-and-go-back-to-reading}

Nobody asked these models about language, and with both E5 models it was the first thing the map showed. The question was where the threat is, and the map didn't answer it with the language in or with the language out. It took 32 example sentences, 16 for each answer, and anyone reading the 0.89 is entitled to argue with what they count as "outside" and "inside." If your own texts come in two languages, count how many nearest neighbors share one before you read anything into the islands.

Poverty slips past every model, and I haven't yet tried asking for it as an eviction or a layoff. About the threat, though, the large model does answer, and it recognizes what *Ansiedad* and *Anti-Hero* have in common: of the 56 songs with fear, it ranks them second and seventh for how far inside the threat is. On the axis from fleeing to confronting it has them backwards: it puts *Anti-Hero* closer to confronting, when the readers heard the voice decide something only in *Ansiedad*.

<details>
<summary><strong>Method, data, and reproduction</strong></summary>

- **Corpus and readings.** 120 lyrics from LRCLIB and Genius, which stay in a private cache; the public materials contain IDs, categories, scores, and short paraphrases without quotations. How the songs were chosen and read is in [the fear essay](/post/2026-10-11-fear-songs-embeddings/#the-reader-cant-see-the-title-but-it-almost-always-knows-the-song).
- **Blocks.** Up to eight lines and at least four words, in order: 1,333 blocks with repetitions, 1,137 unique.
- **Embeddings.** `intfloat/multilingual-e5-large-instruct` (1,024 dimensions, local), with and without the fear instruction. Multilingual MiniLM and E5 small for comparison. Language removed by centering (for neighborhoods and clustering) or by projecting out two directions estimated from parallel anchors (for axes and concepts). The second way leaves more language behind: 70% of neighbors still share it, against 51% with centering.
- **Neighbors.** Each song's vector is the mean of its blocks; its five nearest neighbors, by cosine similarity.
- **Axes and concepts.** `semantic-anchors.json`, written before projecting the lyrics. Internal validation (held-out anchors) and external validation (AUC against the readings, with 90% bootstrap intervals and paired differences between encoders).
- **Reproduce.** `embed_instruct.py` → `fear_story.py` → `visualize_story.py --lang en`. Public results are in `results/story-v3`.

</details>

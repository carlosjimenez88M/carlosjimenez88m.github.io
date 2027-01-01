---
math: true
author: Carlos Daniel Jiménez
date: 2026-02-10
lastmod: 2026-12-29
title: "The Threshold Sets the Number: Embedding Similarity in the Beatles and Pink Floyd"
description: "An exploratory reading of lyrical similarity: the same two albums, two embedding models, a threshold that moves every number, and the limits of interpreting a metric as attention."
categories: ["Music Analysis", "LLMs"]
tags: ["llms", "nlp", "music-analysis", "embeddings", "computational-musicology"]
series: ["NLP", "LLMs", "Embeddings", "Computational Musicology"]
editorialNote:
  date: "December 29, 2026"
  text: "The provenance of the two sets of means is resolved: they come from two model and threshold configurations. The earlier headline inference about thematic coherence stays withdrawn. The figures are read from saved exports; there is no new model run or independent validation."
images: ["/img/social/threshold-sets-number.png"]
socialImageAlt: "The Threshold Sets the Number: Embedding Similarity in the Beatles and Pink Floyd"
readerGuide:
  summary: "At a threshold of 0.75, similarity windows run about nine lines on both albums; at 0.85, less than one. The threshold sets the size of the number, and a few songs supply much of it. What's worth publishing is the whole curve, with those songs next to it."
  scope: "One Beatles album and one Pink Floyd album, lyrics only, with figures read from saved results. Nobody's attention was measured, and the conclusion about thematic coherence that led the earlier version stays withdrawn."
  resources:
    - label: "File inspection and hashes"
      url: "/examples/editorial-review-2026/provenance.json"
    - label: "Later memory experiments"
      url: "/experiments/"
---

Go through the lyrics of *Abbey Road* and *The Dark Side of the Moon* one line at a time, and ask how many of the lines that follow still resemble the one you're on. With a similarity threshold of 0.75, the average answer is 9.22 lines for the Beatles and 8.80 for Pink Floyd. With 0.85, it's 0.57 and 0.25. The lyrics are the same, and so is the embedding model. Only the threshold moved.

I had set out looking for something else. An album can come back to an idea through different words, voices, and images, and I expected a measure of sustained themes to reflect my reading of Pink Floyd's record. The numbers favored the Beatles, and an earlier version of this article drew a conclusion from them that I no longer stand behind. To explain why, I have to start with what the measure counts.

## A window is a run of similar lines

I called it an **attention window**: the number of following lines that stay above a similarity threshold relative to an anchor line. For normalized line embeddings $e_i$, it looks like this:

$$W_i(\theta) = \max\{k : \operatorname{sim}(e_i,e_{i+j}) > \theta \text{ for every }j=1,\ldots,k\}.$$

The run ends at the first line that misses the threshold, and it never leaves the song. If the very next line misses, or there are no lines left, the window is zero.

The name promises too much. Nothing here measures a listener's attention, or the attention weights of a transformer. The formula counts how many lines in a row resemble the first one, with no idea what the song is about, and its result depends on choices that have to be written down: the threshold, the normalization, how repeated lines are treated, and the comparison operator.

## From 0.75 to 0.80, the windows shrink to less than an eighth

The saved sweep for `text-embedding-ada-002` covers five thresholds over the same 403 Beatles lines and 208 Pink Floyd lines. Each cell is the mean window, in lines:

| Threshold $\theta$ | The Beatles | Pink Floyd |
|---:|---:|---:|
| 0.75 | 9.22 | 8.80 |
| 0.80 | 1.13 | 0.91 |
| 0.85 | 0.57 | 0.25 |
| 0.90 | 0.45 | 0.05 |
| 0.95 | 0.35 | 0.01 |

![Line chart of mean window length against the ada-002 similarity threshold from 0.75 to 0.95. Both albums fall from about nine lines at 0.75 to about one at 0.80 and below 0.6 from 0.85 on. The Beatles line stays slightly above Pink Floyd's, inside wide overlapping bands.](/img/attention-windows/fig9_threshold_sensitivity_ada002.png)
*Mean window by threshold with ada-002. The bands are one standard deviation of the line-level values, not confidence intervals. Their negative part has no meaning, because a window can't be shorter than zero.*

The Beatles' mean is higher at all five thresholds, and by how much depends on which one you pick. At 0.75 the two albums are almost level. At 0.95 the ratio between them passes 30, because Pink Floyd's mean is nearly zero. "2.3 times longer" is a statement about $\theta = 0.85$. Pick another threshold and the same two records give you a different one.

## At 0.85, one song supplies a third of the total and another more than half

The 403 Beatles lines come from 17 songs, and the 208 Pink Floyd lines from seven. At $\theta = 0.85$, the Beatles' windows add up to 228 lines, and *The End* accounts for 79 of them. Pink Floyd's add up to 52, and 31 belong to *Eclipse*. Even the heaviest song can change with the threshold: at 0.75, on *Abbey Road*, it's *Come Together*.

Hundreds of lines look like a large sample, but lines from the same song depend on one another, and in the end there's one album per band. With that much weight in so few places, this doesn't tell you how either band writes.

## The conclusion I withdrew

The earlier version went further. It took 0.57 against 0.25 and concluded that embeddings systematically fail to capture thematic coherence in progressive rock, and it carried the idea over to the services that recommend music. That conclusion is withdrawn and shouldn't be cited as a finding. The numbers describe one model and one rule applied to two albums, and there was never a check that they measured narrative coherence.

That article also acknowledged that a previous draft contained invented figures, and stated that they had been replaced with computed results. That stays on record here. The September 27 revision didn't reconstruct the full history of the draft, and it didn't go back over the whole analysis.

Two pairs of means had been circulating as well, and they seemed to contradict each other. They're two configurations of the same measurement, not a calculation error:

| Configuration | Threshold | The Beatles (403 lines) | Pink Floyd (208 lines) |
|---|---:|---:|---:|
| OpenAI `text-embedding-ada-002` | 0.85 | 0.57 | 0.25 |
| Gemini `text-embedding-004` | 0.70 | 0.412 | 0.053 |

The headline used the first row. The second is in `attention_windows_results.csv`, a file with no model or threshold column, which is why the pair couldn't be traced from it alone. The missing labels were in the files saved next to it, the threshold sweep and the summary exports. Knowing where each number comes from settles the arithmetic and leaves the conclusion as withdrawn as it was.

To follow the trail, there's the [inspection summary and source hash of the Gemini export](/examples/editorial-review-2026/provenance.json), the [inspection script](https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/blob/master/scripts/audit_editorial_exports.py), and the [earlier article in the repository history](https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/blob/29082f64450113a170e77f65c3c72427872fcdba/content/post/2026-02-10-attention-windows-beatles-floyd.md), which still contains the claims that no longer hold.

## When the number contradicts your reading, either one can be wrong

I read a sustained theme in Pink Floyd, and the measure gave the longer windows to the Beatles. So who's mistaken? The measure has a weak spot: repeating the anchor line can hold the window open while the idea goes nowhere. It's also deaf. A theme can carry on in the harmony, or in the passage from one song to the next, and the lyrics record neither. And mine is one reading, which another listener can dispute.

Two different means can't separate those possibilities. That would take a study designed to tell them apart, one that didn't assume the preferred reading was right.

A retrieval system runs into the same thing: it can find the right source and still conclude something the source doesn't say. The [album-memory pilot](/post/2026-09-11-langgraph-mlflow-album-memory/) works on that problem, and [Memory Is Not Context](/post/2026-09-11-memory-is-not-context/) looks at the resources an answer uses and where its verifier fails. Neither one validates the inference about these two records.

## Publish the curve, and next to it the songs that weigh most

A mean that depends on a threshold shouldn't go out alone. Publish the whole curve, so people can see how much of the number comes from the rule, and next to it the songs that weigh most, so anyone who disagrees can go and read them. Once the embeddings exist, the sweep only repeats comparisons. What you lose is the headline: where "2.3 times longer" used to fit, you now have five rows, and the songs behind each one.

Saying something about narrative takes a good deal more, and that work is still pending. The threshold would have to be chosen on one set of examples and checked on another. For that check, several readers, each working alone, would mark whether an idea returns, contrasts with an earlier one, changes stance, or has nothing to do with it. Ambiguous cases belong in there too, and where the readers disagree, their disagreement is part of the result. The lines of a song depend on one another, and the analysis has to allow for that. The sweep would be repeated with the other models, and even then the conclusion would reach only the albums in the sample.

Before any of that comes some less glamorous work. The editions, the song boundaries, the line breaks, and the counts need to be fixed in a manifest. The embeddings and the tables need to be computed again, because the ones here are read from saved results. And every file should carry its own model, dimensions, preprocessing, threshold, and code version. If that CSV had come with two more columns, the two pairs of means would never have looked like a contradiction.

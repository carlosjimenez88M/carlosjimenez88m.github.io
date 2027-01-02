---
math: true
author: Carlos Daniel Jiménez
date: 2026-02-10
lastmod: 2027-01-01
title: "Pink Floyd's Lead over the Beatles Fits Inside “Eclipse”"
description: "I measured how many lines in a row stay alike on Abbey Road and The Dark Side of the Moon. The Beatles win, until you remove the repeats. Without one song, they win again."
categories: ["Music Analysis", "LLMs"]
tags: ["llms", "nlp", "music-analysis", "embeddings", "computational-musicology"]
series: ["NLP", "LLMs", "Embeddings", "Computational Musicology"]
editorialNote:
  date: "January 1, 2027"
  text: "Essay rewritten with a new measurement, made from scratch with two other models. The 2026 figures remain at the end, as history. The conclusion that version drew about thematic coherence is still withdrawn."
images: ["/img/social/threshold-sets-number.png"]
socialImageAlt: "Pink Floyd's Lead over the Beatles Fits Inside “Eclipse”"
readerGuide:
  summary: "The mean run of similar lines is longer on Abbey Road with all lines, longer on The Dark Side of the Moon without the repeated ones, and longer on Abbey Road again if Eclipse is removed too."
  scope: "One album per band, 17 songs and 7, and only the words. The questions and thresholds were fixed before measuring; the check without Eclipse was done after seeing the results. No one has marked by hand whether the lines share a theme."
  resources:
    - label: "Protocol, written before measuring"
      url: "https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/blob/master/research/attention-windows/protocol.md"
    - label: "Code and results, without lyrics"
      url: "https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/tree/master/research/attention-windows"
    - label: "Where the 2026 figures come from"
      url: "/examples/editorial-review-2026/provenance.json"
gist:
  holds: "Repeated lines decide who wins. With them, the mean is longer on Abbey Road; without them, on The Dark Side of the Moon, in both models."
  fails: "That one band sustains its ideas longer than the other. With the song as the unit, the difference between the albums can't be told from chance."
  who: "The question and the listening are mine. An AI agent wrote and ran the measurement, under a protocol fixed beforehand. No one else has reviewed the lines."
  listen:
    - label: "The End"
      url: "https://music.apple.com/us/album/the-end/1441164426?i=1441164602"
    - label: "Eclipse"
      url: "https://music.apple.com/us/album/eclipse/1065973699?i=1065973712"
---

Take a line from *Abbey Road* and count how many of the next ones resemble it before one stops doing so. Do that with every line on the album, and then with *The Dark Side of the Moon*. Which of the two holds on to an idea for longer?

I would have bet on Pink Floyd, an album that keeps coming back to time, money, and madness. The numbers made the Beatles the winners. I removed the repeated lines and Pink Floyd won. I removed a single song and the Beatles won again.

{{< figure class="wide" src="/img/attention-windows/winner-changes-en.svg" alt="Mean window of the two albums in three cases. With all lines, Abbey Road's is longer; without repeated lines, The Dark Side of the Moon's; without repeats or Eclipse, Abbey Road's again. The same happens in BGE-M3 and in MiniLM." caption="Each dot is one album's mean. I computed the last row after seeing the other two." >}}

## A window is a run of similar lines

An *embedding* turns each line into a point on a map, and two similar lines sit close together. A line's **window** is the number of following lines, without skipping any, that stay close to it. It ends at the first one that moves away, and it never leaves the song.

The lyrics come from LRCLIB, a public database, and I measured them with two open models, BGE-M3 and MiniLM. What counts as "close" still has to be decided, and that's the threshold. I used each model's own: the similarity that only 5% of the pairs of lines from different songs exceed (its 95th percentile). I also tried 25%, 10%, and 1%. I call these four relative thresholds, because their value changes with the model. I tried fixed ones too, from 0.50 to 0.95, the same for both models.

In 2026 I called this an "attention window," and the name promised too much. It doesn't measure a listener's attention, or the mechanism that language models call by that name.

## *The End* repeats, and the measure counts it as an idea

With all lines, the mean window on *Abbey Road* is 1.69 lines and on *The Dark Side of the Moon*, 0.83 (BGE-M3). More than a third of the Beatles' total comes from *The End*, which sings "love you" over and over. A line is a perfect match for its copy, so the run stays open even when nothing new is said.

If I keep only the first time each line appears, the Beatles drop to 0.48 and Pink Floyd stays at 0.85. It happens with both models and all four relative thresholds. With high fixed thresholds (from 0.80 in BGE-M3 and from 0.60 in MiniLM) the Beatles stay ahead, but there each mean is about a tenth of a line or less.

That was closer to my own reading, which is exactly why I distrusted it.

## Pink Floyd's lead fits inside *Eclipse*

*Eclipse* gives 103 of the 140 lines that Pink Floyd's windows add up to without repeats. It's a list: "all that you touch," "all that you see," and so on almost to the end. No line equals another, but nearly all of them start the same way, and the model sees them together.

Without *Eclipse*, Pink Floyd drops to 0.27 and the Beatles win again, also with both models and all four relative thresholds. This count wasn't in the plan; I made it when I saw how much the song weighed.

Should it be removed, then? I wouldn't. *Eclipse* closes the album by gathering up everything that came before, and that list really is a sustained idea. The one in *The End* may be too, in its own way. The measure can't tell them apart: it sees similar lines, and not whether they insist, enumerate, or move forward.

## Two albums aren't enough to talk about two bands

The runs aren't an accident. If I shuffle the lines within each song, they get shorter on both albums. In 15 of the 16 comparisons I made, fewer than 5% of the shuffles reached the real mean. The order does matter.

The difference between the albums is another matter. A line depends on the ones beside it, so the fair comparison is between songs, and there are 17 against 7. I reassigned the album labels at random ten thousand times, and differences like the observed one, or larger, came up between 43% and 80% of the time, depending on the model and the threshold. This can't tell us that one band sustains its ideas longer than the other.

To know whether an idea returns, several people would have to read the lines, each on their own, and mark whether the second repeats, contrasts with, or continues the first. That is still to be done.

## Each album leans on one song {#before-you-publish-a-mean-remove-what-weighs-the-most}

I would have bet on time, money, and madness, and those themes hardly show up in this measure. Without the repeats, all the windows in *Time* add up to 12 lines and the ones in *Money* to 10, against 103 in *Eclipse* (BGE-M3). What put Pink Floyd ahead was the list that closes the album. Two recounts, one without the duplicates and one without the song that weighs the most, changed the winner twice, and the same can happen to any average of similarity between texts.

*The End* and *Eclipse* also sit in nearly the same place. *Eclipse* is the last song on its record, and after *The End* there's only *Her Majesty*. One repeats two words and the other begins almost every line the same way. To the measure, each of them is one long idea.

## What the 2026 version said

The first version compared 0.57 lines for the Beatles with 0.25 for Pink Floyd and concluded that embeddings fail to capture the thematic coherence of progressive rock. That conclusion is withdrawn. It also warned of an earlier draft with invented figures. That draft can't be reconstructed, which is why in January 2027 I measured everything again.

The new measurement doesn't replicate the old one: it uses other models and a different split of the lines, 452 and 173 instead of 403 and 208. The earlier figures stay here for anyone who needs them.

<details>
<summary>The 2026 figures and where they come from</summary>

The window, written as a formula:

$$W_i(\theta) = \max\{k : \operatorname{sim}(e_i,e_{i+j}) > \theta \text{ for every }j=1,\ldots,k\}.$$

The saved sweep for `text-embedding-ada-002`, in lines:

| Threshold $\theta$ | The Beatles | Pink Floyd |
|---:|---:|---:|
| 0.75 | 9.22 | 8.80 |
| 0.80 | 1.13 | 0.91 |
| 0.85 | 0.57 | 0.25 |
| 0.90 | 0.45 | 0.05 |
| 0.95 | 0.35 | 0.01 |

Another saved sweep of the same model, from 0.50 to 0.70, puts Pink Floyd ahead: 17.30 against 15.13, the same at all five thresholds. Within a song, no pair of lines falls that low, so every window runs to the end of the song and only counts the lines that are left.

The values vary a lot from line to line: at 0.85, the standard deviation is 1.48 for the Beatles and 0.97 for Pink Floyd, several times the difference between the means.

Two pairs of means circulated that seemed to contradict each other. They are two configurations of the same measurement:

| Configuration | Threshold | The Beatles (403 lines) | Pink Floyd (208 lines) |
|---|---:|---:|---:|
| OpenAI `text-embedding-ada-002` | 0.85 | 0.57 | 0.25 |
| Gemini `text-embedding-004` | 0.70 | 0.412 | 0.053 |

To follow the trail, there's the [inspection summary and source hash of the Gemini export](/examples/editorial-review-2026/provenance.json), the [inspection script](https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/blob/master/scripts/audit_editorial_exports.py), and the [earlier article in the repository history](https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/blob/29082f64450113a170e77f65c3c72427872fcdba/content/post/2026-02-10-attention-windows-beatles-floyd.md), which still contains the claims that no longer hold.

</details>

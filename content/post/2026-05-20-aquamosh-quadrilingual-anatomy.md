---
author: Carlos Daniel Jiménez
date: 2026-05-20
lastmod: 2027-01-01
title: "Plastilina Mosh Switches Languages Mid-Line"
description: "In Plastilina Mosh's Aquamosh, four of five embedding models still see more breaks where the language changes once identical lines are set aside."
categories: ["Music Analysis", "LLMs"]
tags: ["llms", "nlp", "music-analysis", "embeddings", "computational-musicology", "code-switching", "audio-embedding", "labse", "OpenAI", "google-clap"]
series: ["NLP", "LLMs", "Embeddings", "Computational Musicology"]
images: ["/img/social/aquamosh.png"]
socialImageAlt: "Plastilina Mosh Switches Languages Mid-Line"
editorialNote:
  date: "January 1, 2027"
  text: "This revision sets apart the 44 pairs in which both lines are identical. Without them the gap shrinks in all five models and disappears in E5, so \"all five models break more\" no longer stands as the finding. The September 27, 2026 revision had withdrawn the claims of architectural impossibility and human-equivalent validation. Neither one called a model again or collected human ratings."
gist:
  holds: "With identical lines set aside, four of the five embedding setups mark more breaks where the lyrics change language. E5 doesn't."
  fails: "That the change of language is the cause, or that the embeddings are wrong: a model judge marks more breaks there too."
  who: "The judge was GPT-4o-mini. No human reader has settled the cases where they disagree."
  listen:
    - { label: "Aquamosh", url: "https://music.apple.com/us/album/aquamosh/723460360?i=723460722" }
    - { label: "Mr. P. Mosh", url: "https://music.apple.com/us/album/mr-p-mosh/723460360?i=723460842" }
readerGuide:
  summary: "On Aquamosh, five embedding models flag more breaks where the lyrics change language. Part of that comes from repeated lines, which never count as a break; without them the gap shrinks in all five and disappears in one. A judge model, told not to count language alone as a change of topic, also finds more breaks there. The pairs still waiting to be read are the ones where the two disagree."
  scope: "One album, 382 pairs of consecutive lines (44 of them identical), one threshold per model, and an automated judge, with no human readers. The association is descriptive: it doesn't measure a causal effect of language or how often another application would fail."
  resources:
    - label: "Cross-model table"
      url: "/examples/editorial-review-2026/cross_model_invariance.csv"
    - label: "Judge comparison"
      url: "/examples/editorial-review-2026/llm_judge_stratified.csv"
    - label: "Provenance"
      url: "/examples/editorial-review-2026/provenance.json"
---

Take two consecutive lines from *Aquamosh*, the Plastilina Mosh album, and check how similar an embedding model thinks they are. (An embedding turns a text into a list of numbers, so that two texts can be compared by how close their numbers are.) When both lines are in the same language, OpenAI's model calls the thread broken in 36% of pairs. When the language changes, it's 70%.

Part of that gap has a dull explanation: songs repeat themselves. In 44 of the 183 pairs in one language, the two lines are identical, and a line never breaks with its own copy. Set those pairs aside and the 36% becomes 47%. Three of the other four models also keep a smaller difference, and in the fourth, E5, it's gone.

For the difference that remains, the obvious suspicion is that the embedding mistakes a new language for a new subject. Maybe it does. But GPT-4o-mini read the same pairs, with explicit instructions not to treat a language switch alone as a change of topic, and it found more breaks there too, though by less: 51% within a language, without the identical lines, and 60% across a switch.

A song can switch languages and keep the same joke going, or stay in one language and wander off to another subject. If two such different procedures notice more cuts in the same places, some of those cuts may really be in the lyrics. The ones only OpenAI's embedding sees are fewer, and few enough to read one by one.

## Without the identical lines, four of the five models still break more

The analysis starts from 392 lines in ten transcribed tracks and pairs each line with the next one in its track. That gives 382 pairs: 183 where both lines have the same detected language, and 199 where they don't. For each pair it computes cosine similarity, which measures how close the two lists of numbers are, and compares it with a threshold specific to the model. Anything below the threshold counts as a *break*.

That's a big word for a small measurement. The threshold is the median similarity of randomly sampled pairs plus one standard deviation, so a break only means that two lines aren't clearly more alike than two lines drawn at random. Whether the story broke there is a separate question.

| Break rate | Same language, all | Same language, no identical lines | Language switch | Ratio, no identical lines |
|---|---:|---:|---:|---:|
| OpenAI `text-embedding-3-large` | 0.361 | 0.475 | 0.698 | 1.47× |
| LaBSE | 0.410 | 0.540 | 0.648 | 1.20× |
| BGE-M3 | 0.426 | 0.561 | 0.774 | 1.38× |
| Multilingual E5-large | 0.372 | 0.489 | 0.487 | 1.00× |
| Multilingual MPNet | 0.410 | 0.540 | 0.734 | 1.36× |

The first and third columns are rounded from the [cross-model CSV](/examples/editorial-review-2026/cross_model_invariance.csv), which also has the thresholds, from 0.320 for OpenAI to 0.856 for E5. The second column leaves out the 44 pairs of identical lines. All of them fall on the same-language side, because the detector gives the same line the same label. With every pair counted, the ratio between switches and same-language pairs ran from 1.31 for E5 to 1.94 for OpenAI, and that's what I had published. Without the identical lines it runs from 1.00 to 1.47.

{{< figure class="wide" link="/img/aquamosh/break-rates-en.svg" src="/img/aquamosh/break-rates-en.svg" alt="Break rate for five embedding models, with same-language pairs shown with and without identical lines, against language switches. E5 is at 49% in both groups once identical lines are left out; OpenAI goes from 47% to 70%." caption="Leaving out the identical lines moves the same-language rate toward the switch rate in all five models. In E5 they meet." >}}

Using one rule for every model makes the procedure clear, but it doesn't make the thresholds equally good, so the table can't tell you which model is more accurate. It can't explain why E5 loses the whole gap, either. These models differ in several ways at once, and training is only one of them.

## Most switches run through a mixed-language line

{{< figure class="wide" link="/img/aquamosh/language-by-track-en.svg" src="/img/aquamosh/language-by-track-en.svg" alt="Number of lyric lines per track by detected language. Afroman is by far the longest track, mostly Spanish and mixed; Monster Truck and Mr. P. Mosh lean to English; French appears in only two tracks; there are mixed lines in nine of the ten." caption="Detected language of each line, by track. Mixed lines are the largest group: 147 of 392." >}}

"Language switch" suggests a line in Spanish followed by a line in English. On this album that's uncommon. In 157 of the 199 switch pairs, at least one of the two lines already combines languages, according to the detector. In another 22, one line has no language it could identify. Only 20 go from one clear language to another. Something similar happens on the other side: in 65 of the 183 same-language pairs, what the two lines share is the label "mixed." A different way of handling those lines would produce different groups.

Language can also change at the same moment as the singer, the topic, or the section of the song, and the table doesn't separate any of that. Two of the album's twelve tracks are missing because they had no transcribed lyrics.

There's one clue about where the difference comes from. If you count each distinct line once per track and compare all of them with each other, neighbors or not, OpenAI breaks in 60% when they share a language and 74% when they don't; E5, in 59% and 74%. So at least part of it also shows up between lines that don't follow one another, and it may say more about the lines themselves than about a thread that gets cut. It's still one album.

## The judge finds more breaks there too

GPT-4o-mini was asked, pair by pair, whether the second line continued the theme, image, or action of the first. Its answers were compared with two of the five models, OpenAI's and LaBSE. Neither CSV lists the judge's own breaks, but the two together give them. The cross-model one has the share of pairs where each embedding breaks. The [comparison file](/examples/editorial-review-2026/llm_judge_stratified.csv) has the share where only the embedding does, which you subtract, and the share where only the judge does, which you add. The judge comes out at 71 of 183 same-language pairs and 120 of 199 switches, whether you start from OpenAI's rows or LaBSE's.

From one group to the other, the judge goes up 21.5 points. OpenAI goes up 33.8. The identical lines weigh on the judge too. It never breaks on them, and neither do the embeddings. Without them it breaks in 71 of 139 same-language pairs, 51%, and its difference falls from 21.5 points to 9. OpenAI's falls to 22. Seen that way, the judge backs up less than half of OpenAI's gap.

There are at least two ways to read the judge's increase. Perhaps the subject of *Aquamosh* really does change more often when the language does, and both the judge and the embeddings pick up on it. Or perhaps the judge couldn't set language aside either, even though the prompt told it to. Nothing in the saved files lets us choose.

A judge model is another measurement, and it needs the same scrutiny as the first one. Research on [LLM-as-a-judge](https://arxiv.org/abs/2306.05685) found both useful agreement and biases on the tasks it evaluated, which doesn't validate this judge on multilingual lyrics.

## The disagreements are what's left to read

The file has a field called `false_break_rate`: pairs where the embedding says break and the judge says continuity, divided by all the pairs in the group. The name assumes the judge is right. Here I call it **break/continuity disagreement**:

| Configuration | Same-language disagreement | Switch disagreement | Switch / same |
|---|---:|---:|---:|
| OpenAI `text-embedding-3-large` | 0.060 | 0.191 | 3.18× |
| LaBSE | 0.098 | 0.131 | 1.33× |

For OpenAI that's 11 pairs within a language and 38 at switches; for LaBSE, 18 and 26. (The ratios in the table use the unrounded values.) None of them can be a pair of identical lines, because the embedding doesn't break there. Over the 139 same-language pairs that aren't identical, disagreement is 0.079 for OpenAI, so its ratio comes down to 2.4, and 0.129 for LaBSE, practically the same as at switches.

Disagreement runs the other way too, when the judge breaks and the embedding doesn't. Compared with the judge, OpenAI breaks slightly less within a language, 66 times to 71, and quite a bit more at switches, 139 to 120.

The same file stores how often the two labels match, along with Cohen's kappa, which discounts the agreement you'd expect by chance:

| Configuration | Pairs | n | Agreement | Kappa |
|---|---|---:|---:|---:|
| OpenAI `text-embedding-3-large` | All | 382 | 0.780 | 0.560 |
| | Same language | 183 | 0.852 | 0.685 |
| | Switch | 199 | 0.714 | 0.376 |
| LaBSE | All | 382 | 0.804 | 0.607 |
| | Same language | 183 | 0.825 | 0.636 |
| | Switch | 199 | 0.784 | 0.540 |

Agreement drops at language switches for both models, and much further for OpenAI's. In all 44 identical pairs both say the thread continues, and that inflates the same-language rows. Without them OpenAI's agreement there is 81%, still above its 71% at switches; LaBSE's is 77%, slightly below its 78% at switches, so for LaBSE there is no drop. This is agreement with one particular judge. Nobody measured how well human readers would agree.

A percentage can't tell you what's going on inside those 38 pairs. Both the embedding and the judge boil each one down to yes or no, so a line that holds an image gets the same label as one that develops an argument. Someone would have to open those pairs and ask, in each one, what supports the embedding's reading, what supports the judge's, and which distinction the rubric missed.

## The first version claimed more than one album can show

The first version of this post announced that *Aquamosh* falsified the distributional hypothesis, the idea that words used in similar contexts have similar meanings. It treated GPT-4o-mini as equivalent to a human reference and extended the results to commercial recommendation, moderation, and support systems. One album and one automated judge can't carry that, and those claims are withdrawn. The text is still available in the [repository history](https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/blob/29082f64450113a170e77f65c3c72427872fcdba/content/post/2026-05-20-aquamosh-quadrilingual-anatomy.md).

The project also explored associations between language and semantic field, track-level regressions, projections onto cultural axes, critics' writing, and audio embeddings. Those files are still in the repository, but this version doesn't vouch for all of their numbers or for what was concluded from them. A coordinate on an axis named "irony" isn't a measurement of irony, and the lack of a significant correlation between lyrics and audio doesn't prove they're independent.

## Hold the relationship still and change only the language

I would begin with a set of multilingual pairs reviewed by people, one that separates continuation, contrast, unrelated content, and uncertain cases. Where possible, each pair would come in two versions, one with a language switch and one without, and someone would check that the meaning survived the translation. If breaks go up when language is the only thing that changed, then it's fair to talk about an effect of language.

The same pairs could test the judge, with bilingual readers working independently, a rubric written for this task, and an agreed way to settle disagreements. Thresholds would be fixed before anyone looked at the test results, and the current rule would be compared with alternatives on the same task and the same cost accounting. Saying anything broader would take more songs, artists, and genres.

*Aquamosh* itself would supply few clean pairs for that. Only 20 of its 199 switches go from one clear language to another, and 157 have a mixed line on at least one side. Plastilina Mosh often changes language inside the line, and a measure that compares whole lines can't see it happen.

What the album does leave is 38 switches of language where OpenAI's embedding says the thread breaks and the judge says it goes on. They're few enough to read one by one, if you read well in more than one language and can leave some of them marked "uncertain." Nobody has read them yet, so I can't tell you which side was right.

## Where the numbers come from

The [provenance file](/examples/editorial-review-2026/provenance.json) identifies the source files by SHA-256 hash, and an [inspection script](https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/blob/master/scripts/audit_editorial_exports.py) packages them without asking the judge for anything new. The tables hold aggregate statistics, with no lyrics or audio. The judge's counts without the identical lines come from a pair-by-pair file that isn't published because it contains the lyrics. The counts of mixed lines aren't in the tables either. They come from the language label on each line, the `lang_v2` column of the project's `corpus_lines_v2.parquet`. What leaves out the identical lines, and the comparison of all the lines within a track, was computed on January 1, 2027 from the vectors saved in [the project folder](https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/tree/master/tidytuesday/aquamosh-analysis/data/embeddings), with the same thresholds. Two lines count as identical when their vectors are the same in all five models, allowing for differences of about 0.0001 per coordinate in OpenAI's. In the comparison within each track, a repeated line counts once, which leaves 1,418 same-language pairs and 1,842 with a switch. Counting every repetition, and leaving out only the pairs of identical lines, lowers E5 to 47% and 59% and leaves OpenAI at 62% and 74%. The gap is still there.

That's enough to check that the numbers in this post match what was saved. Repeating the experiment is a different job. You'd need appropriate access to the lyrics, a documented environment, frozen preprocessing and thresholds, and new calls to the models. None of that was done for this revision.

The [album-memory experiments](/experiments/) go in another direction, from comparing neighboring lines to asking what evidence an agent can retrieve and support in an answer.

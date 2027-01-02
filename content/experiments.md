---
title: "Experiments & data"
description: "Inspect the questions, code, recorded results, and limitations behind the writing."
layout: "page"
hideMeta: true
ShowToc: false
---

The question, the state of the evidence, and the files behind each study. Most of them work with lyrics, and where no person has validated a result, it says so.

## What should an agent remember?

**Question:** When a reading of an album depends on distant songs, what survives different memory policies?

**Status:** Executed four-album pilot. Model-produced evidence cards and automated judgments; no independent human ground truth. This is a lyric-based representation, not an acoustic or listener-attention study.

Compare full context, recent tracks, a rolling summary, and selective evidence. The public package includes source-addressed paraphrases, recorded outputs, aggregation code, and usage accounting. Offline analysis reads recorded outputs; live reproduction makes provider calls and incurs usage costs.

[Read Part I](/post/2026-09-11-langgraph-mlflow-album-memory/) · [Download materials](/examples/album-memory-study.zip) · [Design and instructions](https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/tree/master/research/album-memory)

## Does adaptive memory justify its cost?

**Question:** Do additional retrieval and verification steps improve evidence use enough to justify their resource use?

**Status:** Executed comparison with a subsequent qualitative editorial review. The online verifier is fallible; acceptance is not independent correctness. A blind human-review packet is available, but no completed human ratings are reported.

The study follows complete trajectories as well as final context. It includes failures of attribution and a chronology problem in a reference question. Those limitations matter when interpreting the policy averages.

[Read Part II](/post/2026-09-11-memory-is-not-context/) · [Download materials](/examples/album-memory-v2-study.zip) · [Inspect the blind review packet](/examples/album-memory-v2/human-review.html) · [Recorded policy means](/examples/album-memory-v2/policy_means.csv) · [Instructions](https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/tree/master/research/album-memory-v2)

The review packet runs locally in the browser and lets you download your ratings. It does not submit them to me. The proposed Part III routing and budget experiments have not been executed.

## What changes between the beginning and the end of a Maná song?

**Question:** Does anything change regularly between the beginning and the end of a lyric, and which measures of text can see it?

**Status:** 94 songs from eight studio albums (1990–2015), 35 to find the pattern and 59 to test it with hypotheses written before they were measured. They're compared with 256 songs by 32 other artists and with fables, letters, speeches, and 297 biographies in Spanish. A program tagged the verbs and two language models assigned the themes; no human annotation yet. The audio covers five songs from 1995. The new measures use local models, with no paid calls; the comparison between lyrics and audio reuses OpenAI embeddings from an earlier study.

On average, past-tense verbs fall from 27% to 9% between the beginning and the end. Almost two in three songs don't open in the past, and the fall also shows up in pop and in biographies. Orders, pleas, and futures rise on the albums from 1990 to 2006 and not on those from 2011 and 2015, a cut that was chosen after seeing the data. In the 59 test songs, most of the change is in the last four distinct lines. Public files contain measures, titles, and single words; no lyrics are published.

[Read the study](/post/2026-12-29-mana-first-tell-then-ask/) · [Measures by song (CSV)](/research/mana-tell-ask/songs.csv) · [Beginning and end of each kind of text (JSON)](/research/mana-tell-ask/profiles.json) · [Both networks (JSON)](/research/mana-tell-ask/networks.json) · [Code, hypotheses, and results](https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/tree/master/research/mana-tell-ask)

## What do embeddings measure when a song stops repeating?

**Question:** Across 25 years of Queens of the Stone Age, what do vector representations of the lyrics actually capture, and can they tell whether a song moves toward something?

**Status:** Exploratory catalog study of eight studio albums (1998–2023), 88 lyrics cut into 513 six-line blocks (two automated readers, κ = 0.34 for "has an arc"; six text representations; OpenAI embeddings at four dimensions; directional axes written after reading the songs, and Benjamini–Hochberg corrections by family and over the 116 main tests). Lyrics only; no human annotation yet. Original provider charges: USD 3.61; all local follow-up runs USD 0.00.

The firmest catalog result is also the simplest: the share of repeated lines in a typical lyric falls from 35% on the first album to 17% on the last, and it holds when albums are compared instead of songs. Novelty rises in all six representations, and in five recurrence falls by more than chance would explain. With the 116 main tests corrected together, each survives in four, and once repeated lines are discounted, about half of the rise in novelty is left, or less. It also depends on a fine enough cut: in the four representations retested, it holds with blocks of three or four lines and is gone with eight or more. The original drift metric is symmetric under order reversal and cannot test direction even with a perfect model. With an axis of its own for each song, only "Fortress" survives correction, barely (q = 0.0496), and that axis was written after reading it. Public files contain identifiers, derived metrics, labels, and low-dimensional coordinates; no lyrics or raw provider outputs are published.

[Read the study](/post/2026-11-03-qotsa-from-loop-to-arc/) · [Album-level arcs and controls (JSON)](/research/qotsa-evolution/arc-development.json) · [Stanza trajectories (JSON)](/research/qotsa-evolution/arc-trajectories.json) · [Topic time series (JSON)](/research/qotsa-evolution/topics-timeline.json) · [Directional axes & FDR (JSON)](/research/qotsa-evolution/directional-axis-and-fdr.json) · [Sensitivity to the cut (JSON)](/research/qotsa-evolution/cut-sensitivity.json) · [How far each result holds (JSON)](/research/qotsa-evolution/robustness-checks.json) · [Methods](https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/blob/master/research/qotsa-evolution/methods.md)

## Do opposite queries get the same answer?

**Question:** When two sentences have the same words and only the relation between them changes, can an embedding model or a reranker tell them apart?

**Status:** Synthetic test in English, with 210 pairs of sentences (70 on order, 70 on roles, 70 on condition) and 840 comparisons, on four local bi-encoders, two local cross-encoder rerankers, and post-hoc frozen-embedding probes. A language model wrote the pairs, an auditing model from another family confirmed 70, and no person has validated them yet. OpenAI's models weren't tested. Everything ran locally, at USD 0.00.

On all 210 pairs, the four embedding models pick the same sentence for all four queries of a pair in 71 to 166 of them, where a coin would in about 26; that count was made after seeing the results. On the 70 confirmed pairs (word overlap and surface position both at 0.500), they score 0.571 to 0.732 and none beats chance on order, `BAAI/bge-reranker-v2-m3` reaches 0.932, and `ms-marco-MiniLM-L-6-v2` stays at 0.561; on all 210, those figures are 0.538 to 0.671, 0.826, and 0.556. When the query tells things in the order of the wrong sentence, three of the four embedding models lose 25 to 49 points on the 70 pairs and 16 to 29 on the 210.

[Read the essay](/post/2026-12-29-two-opposite-queries-one-answer/) · [Results (JSON)](/research/qotsa-evolution/relational-benchmark-results.json) · [Every score (CSV)](/research/qotsa-evolution/relational-benchmark-results-scores.csv) · [Post-hoc embedding probes (JSON)](/research/qotsa-evolution/relational-probe-results.json) · [Code, to run on your own model](https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/tree/master/research/qotsa-evolution/synthetic-relational-benchmark)

## When a motif returns, does its meaning return?

**Question:** Can we distinguish a semantic echo, a position that persists, and an idea contested by another voice, and does a RAG workflow give the model the passages an interpretation needs?

**Status:** Eight exploratory cases of recurrence across four selected albums (54 tracks, 53 with lyrics). The cases were chosen after initial readings to compare different mechanisms; their distribution describes that selection, not how often each mechanism occurs. Separate OpenAI and Anthropic readers; no audio and no human ratings.

[Read the study](/post/2026-10-16-when-a-motif-returns-embeddings-rag/) · [Explore the eight returns](/research/motif-arcs/returns.html) · [Convergence, divergence, and sentence controls](/research/motif-arcs/convergence.html)

## How did songs about fear change?

**Question:** In songs that talk about fear, what is feared, who feels it, how does the song respond, and what does it protect?

**Status:** Purposive sample of 120 songs from 1980 to 2026, 12 in English and 12 in Spanish per period; 56 carry explicit or implied fear. Two anonymized readings of each song by a language model, and an embedding analysis of the passages those readings marked and weighted. Lyrics only, cutoff October 11, 2026. The percentages describe this sample, not all popular music.

[Read the study](/post/2026-10-11-fear-songs-embeddings/) · [How the embeddings were asked](/post/2026-12-29-ask-the-embedding-before-the-map/) · [Explorer: the 56 songs and their arcs](/research/fear-lyrics/story/en/explorer.html) · [Download code and public results](/examples/fear-lyrics-study.zip)

## What can statistics mean by luck?

**Question:** How should a reference class, selection, and the sampling unit shape what we conclude from a favorable result, including an AI evaluation?

**Status:** A three-part methodological series. It includes primary-source reading, exact probability calculations, a descriptive reanalysis of public Berkeley admissions counts, and synthetic demonstrations. The proposed factorial agent-policy evaluation has not been run; no hosted-model benchmark or human validation is claimed.

[Part 1: reference classes](/post/statistical-luck-reference/) · [Part 2: winners and selection](/post/statistical-luck-winners/) · [Part 3: luck in AI evaluation](/post/statistical-luck-ai-evaluation/) · [Download code and results](/examples/luck-study.zip)

## What happens when lyrics change language?

**Question:** Do thresholded embedding similarities and a model judge agree about continuity in multilingual lyrics?

**Status:** Exploratory analysis of one album, revised on January 1, 2027. With the 44 pairs of identical lines set aside, four of the five embedding models still mark more breaks where the language changes; E5 doesn't. A model judge marks more breaks there too. The recount used the saved vectors: no model was called again, and no human reader has checked the judge. The linked tables count all 382 pairs.

[Read the Aquamosh study](/post/2026-05-20-aquamosh-quadrilingual-anatomy/) · [Cross-model aggregate table](/examples/editorial-review-2026/cross_model_invariance.csv) · [Judge comparison table](/examples/editorial-review-2026/llm_judge_stratified.csv)

## Which album holds an idea longer, according to similarity?

**Question:** How many lines in a row stay alike on *Abbey Road* and *The Dark Side of the Moon*, and which songs decide the answer?

**Status:** Measured from scratch on January 1, 2027 with two local models and a protocol written beforehand. With all lines the mean is longer on *Abbey Road*; without the repeated ones, on *The Dark Side of the Moon*; without *Eclipse*, on *Abbey Road* again. Between songs, the difference can't be told from chance. The 2026 figures remain as history, and their conclusion is still withdrawn.

[Read the essay](/post/2026-02-10-attention-windows-beatles-floyd/) · [Code and results](https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/tree/master/research/attention-windows) · [Correction log](/research-notes/)

## Do the Beatles' lyrics keep a trace of their album?

**Question:** Are songs from the same record more alike than chance would make them?

**Status:** 58 songs from four albums, lyrics only. In January 2027 an AI agent ran the album test again on the saved vectors, with 20,000 shuffles and three embedding models. The trace is clear in two and marginal in the third.

[Read the essay](/post/2026-06-16-beatles-lyrical-evolution/) · [Code, vectors, and results, without lyrics](https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/tree/master/tidytuesday/beatles-evolution-analysis)

## Which passages does a map of Christmas novels bring together?

**Question:** Which fragments by different authors come closest, and why?

**Status:** An exercise from January 2026 with public-domain novels in English. In January 2027 an AI agent rebuilt the 1,867 fragments and read six. The closest pair is two publishers' price lists.

[Read the essay](/post/2026-01-07-literary_mapping/) · [Script and chart data](https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/tree/master/research/literary-mapping)

## Why was the same model five times more wrong in the API?

**Question:** What breaks between a notebook that works and a service that answers, and which test would have warned us?

**Status:** An educational project on the California housing prices from chapter 2 of Aurélien Géron's book; not client data. In February 2026 the API prepared the data differently from training, and the same model's mean error was 107.01%, against 20.40% with the right preparation. It's fixed now, with a parity test watching it. The code is on the `cap2-end_to_end` branch; the main branch only holds the introduction.

[Read the series from Part 1](/post/anatomia-pipeline-mlops-part-1-en/) · [The error, in Part 3](/post/anatomia-pipeline-mlops-part-3-en/) · [Pipeline code](https://github.com/carlosjimenez88M/mlops-hand-on-ML-and-pytorch/tree/cap2-end_to_end/cap2-end_to_end) · [The parity test](https://github.com/carlosjimenez88M/mlops-hand-on-ML-and-pytorch/blob/cap2-end_to_end/cap2-end_to_end/api/tests/test_serving_parity.py) · [The fix](https://github.com/carlosjimenez88M/mlops-hand-on-ML-and-pytorch/pull/1)

## How should a prompt change reach production?

**Question:** What evidence belongs between a changed prompt and a release?

**Status:** Educational walkthrough using synthetic support documentation. It proposes an engineering workflow; it does not report client results or measured production improvements.

[Read the MLflow walkthrough](/post/2026-09-08-mlflow-prompt-engineering/) · [Inspect the example code](/examples/mlflow_prompt_workflow.py)

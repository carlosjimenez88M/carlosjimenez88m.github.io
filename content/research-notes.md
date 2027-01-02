---
title: "Methods & corrections"
description: "Evidence standards, limitations, and a dated correction log for this blog."
layout: "page"
hideMeta: true
ShowToc: false
---

When I get something wrong, I correct it here with a date and link the essay it changes. First, how I read the evidence.

## Reading the evidence

- **Measured result:** identify the corpus, configuration, comparison, and recorded output. Repeated model runs do not create new independent albums or questions.
- **Model judgment:** a judge model supplies another fallible assessment. Agreement with it is not human validation.
- **Interpretation:** an account of narrative, emotion, or intention must remain distinguishable from the numerical representation used to explore it.
- **Scope:** a lyric-based analysis does not observe harmony, timbre, performance, or listener cognition. A small selected corpus cannot establish a universal limitation of an architecture.
- **Reproduction:** inspecting a saved result, recomputing its aggregates, and rerunning the model are different actions. The experiment instructions specify which is possible and when API costs apply.

[Experiments & data](/experiments/) links the available materials and current evidence status. When a numerical claim cannot be reconciled with its artifacts, it should remain unresolved rather than be promoted as a result.

## January 1, 2027: a new measurement, new titles, and several figures

- **The Beatles and Pink Floyd, measured again.** [The essay](/post/2026-02-10-attention-windows-beatles-floyd/) relied on saved figures from 2026 and warned of an earlier draft with invented ones. That draft can't be reconstructed, so the measurement was made from scratch, with two other models and a [protocol written beforehand](https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/blob/master/research/attention-windows/protocol.md). The album with the longer mean changes when repeated lines are removed, and again when *Eclipse* is. It isn't a replication of 2026, and the conclusion about thematic coherence is still withdrawn.
- **Queens of the Stone Age.** [The title](/post/2026-11-03-qotsa-from-loop-to-arc/) said the refrain disappears. On average it falls from 35% to 21% of the lyric, and the title now says it loses ground. One figure said open arcs predominate; there are six, and now it says so.
- **Christmas novels.** [Two charts](/post/2026-01-07-literary_mapping/) had false labels: one said "emotional state" and the other, "inspiration map." Neither measured that. The labels were corrected. An AI agent also rebuilt the fragments, and two errors came out: the code had dropped three books without warning, and the climb at the end of *A Christmas Carol* came from how the curve was smoothed. Corrected, the climb is gone. The closest pair is two publishers' price lists.
- **Lyrics about fear.** [A legend](/post/2026-10-11-fear-songs-embeddings/) had two colors wrong, and several labels in the English version were still in Spanish or missing. The essay also said that fear came to be confessed in the first person. The readings support that the singer is more often the one who feels it, not that it's confessed: confession shows no clear trend (p = 0.29). The data didn't change.
- **Memory is not context.** [The essay](/post/2026-09-11-memory-is-not-context/) didn't say that a word-based search also had 18 of 20 answers accepted by the model, at a similar cost. Now it does.
- **Aquamosh.** [The essay](/post/2026-05-20-aquamosh-quadrilingual-anatomy/) said all five embedding models break more where the language changes. In 44 same-language pairs the two lines are identical, and those never count as a break. Without them the gap shrinks in all five models and disappears in E5. The model judge's falls too, from 21.5 points to 9.
- **Four Beatles albums.** [The essay](/post/2026-06-16-beatles-lyrical-evolution/) didn't say that with Gemini two of its three album measures can't be told from chance. And *Abbey Road* came first in similarity between consecutive lines because of its repeated lines.
- **Songs about fear, two more claims.** War, police, the street, poverty, and horror don't simply vanish after the nineties: all but war come back in the 2010s, and none appears in the 6.5 songs of 2020–26. And the loop lasts through the decades mostly in English.
- **Maná.** [The essay](/post/2026-12-29-mana-first-tell-then-ask/) said the fall of the past survives every correction. It survives correcting for the number of tests, but in the 59 test songs, without the last four distinct lines, it could be chance. It also compared "olvido" across 41 artists without saying that their list and code aren't in the repository.
- **Returning motifs.** [The essay](/post/2026-10-16-when-a-motif-returns-embeddings-rag/) said the two models broadly see the same thing. They share 54 of the 138 song-motif pairs that at least one of them picked, 39%.
- **Four tests for a retriever.** [The essay](/post/2026-12-22-four-tests-before-trusting-a-retriever/) said four embedding models fell below chance on 14 pairs about order. They scored between 0.411 and 0.482, and 14 pairs aren't enough to say that. It also said the evidence lines were marked beforehand, which the history can't show.
- **Statistical learning.** [The essay](/post/2026-03-12-statistical-learning-foundations/) gave a 16-point gain from measuring the petals by comparing two different splits. On identical folds it's 15.3 points, or 18 with shuffling.
- **MLOps, Part 1.** [The essay](/post/anatomia-pipeline-mlops-part-1-en/) placed the 16.98% in January. It was saved in February, and the registered model's run isn't in the W&B chart.
- **MLOps, Part 4.** [The essay](/post/anatomia-pipeline-mlops-part-4-en/) showed averages for the whole dataset as training data. The training ones are 3.88 and 207,195.
- **Edge computing.** [The article](/post/edge-computing/) recommended starting with the Jetson Nano, a kit NVIDIA has retired.
- **Who did what.** The essays on lyrics and novels open with what holds, what doesn't, and who did each part. The Maná essay didn't say clearly that AI agents ran the counts.

## December 29, 2026: the sentence pairs, reviewed by four models {#december-29-2026--the-sentence-pairs-reviewed-by-four-models}

Four language models from different families (Gemini, Grok, Muse, and Claude) reviewed blind the 210 pairs in [Two Opposite Queries, One Answer](/post/2026-12-29-two-opposite-queries-one-answer/). That isn't human validation, which is still pending. The sheets, the answers, and the recount are in [the repository](https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/tree/master/research/qotsa-evolution/synthetic-relational-benchmark/blind-review). No published figure changes.

- **The expected answers hold up; the paraphrases are in doubt.** When the models picked one of the two sentences, it was the expected one 2,734 times out of 2,736. On which queries are bad paraphrases, they agreed barely more than chance would. All four accepted 64 pairs, and a majority accepted another 112; in 109 of those 112, the only one to object was Grok.
- **Where the answer repeats most is now qualified.** The essay said order is where it happens most. That holds over all 210 pairs, and can't be claimed on the 64 that all four accepted.
- **On those 64, BGE's reranker scores lower than on the auditor's 70:** 0.852 against 0.932. Over all 210 it scores 0.826.
- **Two pairs are badly written.** COND_028 and ORDER_057 stay in the data, so the figures can be reproduced, and are noted in [the methods](https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/blob/master/research/qotsa-evolution/methods.md#known-errors-in-the-pairs). Neither is among the 70.

## December 29, 2026: Queens of the Stone Age, one essay becomes two {#december-29-2026--queens-of-the-stone-age-one-essay-becomes-two}

The [essay](/post/2026-11-03-qotsa-from-loop-to-arc/) was about two things at once. Now it's only about the band's lyrics, at the same address and with the same date, and the test with pairs of sentences has its own essay, [Two Opposite Queries, One Answer](/post/2026-12-29-two-opposite-queries-one-answer/). The record that was folded at the end, along with the passages that fit in neither, is in [the study's methods](https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/blob/master/research/qotsa-evolution/methods.md). No result changed, and no other conclusion is withdrawn.

- **A new count.** The second essay counts the pairs in which a model gives all four queries the same answer, although two of them ask for one sentence and two for the other. It comes from the scores already published. It wasn't in the protocol, and it was made after seeing the results.
- **Two drops, two sets.** When the query tells things in the order of the wrong sentence, three of the four embedding models lose 25 to 49 points on the 70 pairs the auditor confirmed, and 16 to 29 on all 210. The ranges differ because of the mix: roles, where word order misleads most, are 51 of the 70 and a third of the 210. [Four Tests Before You Trust a Retriever](/post/2026-12-22-four-tests-before-trusting-a-retriever/) now gives both side by side.
- **A limit that hadn't been stated.** The 140 pairs about order and condition always use the same query templates, two for each type of pair. With other wordings the results might be different.
- **Still pending.** No person has validated the pairs.

## December 29, 2026: Maná, the past recedes and the request doesn't always arrive {#december-29-2026--maná-the-past-recedes-and-the-request-doesnt-always-arrive}

The [essay](/post/2026-12-29-mana-first-tell-then-ask/) was titled "First They Tell, Then They Ask," and said that the past opens the lyric and the request closes it. Four models from different families reviewed it, and their criticisms were checked against the study's data. That claim doesn't hold in full, so the title, the summary and the first figure change. The counts are in [this JSON](https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/blob/master/research/mana-tell-ask/out/revision.json).

- **The request doesn't rise across the whole catalog.** It rises on the six albums from 1990 to 2006 and not on those from 2011 and 2015. The study already had that result and the essay didn't report it. The cut was chosen after seeing the results, and the essay now says so where it first uses it.
- **The essay told an average as if it were every song.** The first line with a verb puts it in the past in only 34 of the 94, and in 42 of the 88 that can be compared the share of past is the same at the beginning and at the end.
- **The fall of the past isn't Maná's.** It's in pop too, and the rule written down before comparing attributes it to the ballad. In rock it had been predicted, and the prediction failed. Compared with Wikipedia biographies, what sets the songs apart is how much they ask, not a request that grows more in proportion.
- **The p-values for the request were the most favorable ones.** They were published one-sided and corrected for six predictions. Two-sided, the rise in the 59 test songs goes from 0.026 to 0.053, and with the study's 16 predictions, to 0.21. The fall of the past holds in every case.
- **Other claims are withdrawn.** The forest and the break-up don't ask for the same thing: between 1990 and 1997 the social songs announce and the love songs give orders, and after that the difference disappears. "El reloj cucú" alternates plea and story, and "Selva negra" ends with "dime qué pasó" only as sung. The relation between words and chords without the variants of the refrain isn't firm. The coincidence about "Como un perro enloquecido" is gone too.
- **The verbs were reread.** The check of 243 verbs the essay cited had none from the 1990 to 1995 albums. A model reread blind the 915 in the first and last fifths and changed the class of 2.5%, which leaves the result as it was. No person has reviewed them yet.

## December 29, 2026: MLOps pipeline, Part 2 {#december-29-2026--mlops-pipeline-part-2}

[Part 2](/post/anatomia-pipeline-mlops-part-2-en/) of the series was rewritten after a new run of the seven steps. The project no longer uses Weights & Biases, and the API's preprocessing error is fixed. The tuned model's MAPE is now 16.64%, against 16.55% in February. The earlier figure came from a search that chose its winner on the test data; the new search uses cross-validation on the training data. The algorithm is still chosen on the test data, so the new figure remains somewhat optimistic. Parts 1 and 3 keep the February results, with a note.

## December 29, 2026: Queens of the Stone Age, how far each result holds {#december-29-2026--queens-of-the-stone-age-how-far-each-result-holds}

The [article](/post/2026-11-03-qotsa-from-loop-to-arc/) was revised a second time the same day, to check how far each conclusion holds. The checks are in [this JSON](/research/qotsa-evolution/robustness-checks.json).

- **Counting is enough to see the firmest result.** The article said the rise in novelty survives correction in all six representations. It does among its own 18 tests. With the 116 main tests corrected together, it survives in four, and so does the fall in recurrence. Once repeated lines are discounted, about half of the rise is left, or less, and when albums are compared instead of songs, it stands out from chance in two of the six, even uncorrected. The share of repeated lines does hold up in that comparison. It falls from 35% to 17% between the first album and the last, and from 35% to 21% between the first three and the last three.
- **One more claim is withdrawn.** The article said its author's ear seemed to have been right about "Fortress." The axis that showed the song moving forward was written after reading it, and it repeats that reading. The published q-value, 0.042, came from 2,000 random orders; over all of them it's 0.0496, and dropping a single stanza puts it above 0.05 in eight cases out of nine. Four of the twelve control tests also couldn't have raised a false alarm.
- **The sentence test leads with the 70 pairs the auditor confirmed.** Its protocol asks for that, and the article put all 210 first. On the 70, the four embedding models score between 0.571 and 0.732, and BGE's reranker 0.932. They are 51 pairs about roles, 14 about order, and 5 about condition, with no causal ones. The article also didn't say that `e5-large` was given an instruction written for this test. With two others, or with none, its score barely changes.
- **Other corrections.** The article no longer draws any conclusion from OpenAI's small model getting nine of the twelve sentence triplets right and the large one seven, because the difference comes from two of them, by margins under 0.002. On two of the three catalog axes, the lyrics with an arc advance less than the rest in all four models, the opposite of what was predicted, although only one of those eight differences survives correction. Neither reader had marked the two songs it gave as examples of a failed remedy that way. And in the repository's history no design appears before its results, so it can't prove that any was fixed beforehand.

## December 29, 2026: Queens of the Stone Age, how the lyrics were cut {#december-29-2026--queens-of-the-stone-age-how-the-lyrics-were-cut}

The [article](/post/2026-11-03-qotsa-from-loop-to-arc/) was rewritten. Until now it said the lyrics had been split at their blank lines. The code cuts every six lines, and only 22 of the 513 blocks match a stanza in the transcription. The comparison between early and late albums was therefore repeated with thirteen other cuts, in four of the six representations; OpenAI's two were not retested. The results are in [this JSON](/research/qotsa-evolution/cut-sensitivity.json).

- **What the vectors measure depends on the cut.** Novelty rises and recurrence falls with blocks of three or four lines, and more weakly with the transcription's stanzas. With five or seven lines most of the tests no longer survive correction, and with eight none does. Of the six places where a six-line cut can start, the published one is the most favorable. The share of repeated lines, which needs no cut, falls from 35% on the first three albums to 21% on the last three.
- **One claim is withdrawn.** The article said that in every era neighboring stanzas resemble each other more than distant ones. That is true of the six-line blocks. With the transcription's stanzas, the median lyric is near or below what chance would give.
- **Other corrections.** The semantic axes were called preregistered, and they were never registered. The protocol's primary set for the sentence test was the 70 pairs confirmed by the auditing model, and the article reported them as a side check. It also blamed promises and offers for the split between "kept" and "attempted," and only 5 of those 16 disagreements concern one. The best probe gains 0.024, not 0.023, and `e5-large` scores 0.732 on the 70 pairs, not 0.729.

## December 29, 2026: English and Spanish versions compared {#december-29-2026--english-and-spanish-versions-compared}

Every pair of pages was read side by side, except Part 2 of the MLOps series, and disputed figures were checked against the saved data. No experiment was rerun. Most changes bring one translation back in line with the other. These correct something both versions said:

- **Queens of the Stone Age.** The [article](/post/2026-11-03-qotsa-from-loop-to-arc/) was revised earlier this month without an entry here. Its first version said no embedding tested detects who does what to whom, in what order, or under what condition. The drift measure behind part of that claim gives the same score to a song and its reversal, so it could not test direction. A direct test on 210 synthetic items found the ability uneven, not absent. This time, several figures were corrected against the published files: the upper bound of two sets of q-values is 0.025, not 0.023 and 0.017; `e5-large` scores 0.864 on `if`/`then`, not 0.871, which was only half of the test; and two p-value ranges and two medians were off. No result changes sides.
- **Songs about fear.** The [article](/post/2026-10-11-fear-songs-embeddings/) didn't say that a fear named only to be denied also counts. That happens in four of the 56 songs, according to both readings. One of them, *Algo tú*, was described as if the fear were felt. The article also said that only one reading places the threat of *Hurt* inside the self. Both do; what one of them doubts is whether there is fear.
- **MLOps pipeline.** [Part 3](/post/anatomia-pipeline-mlops-part-3-en/) said the January winner stayed in a file, and that the sweep took its algorithm from the configuration. That file didn't exist until February, and the January sweep always tuned a random forest.

## December 29, 2026: editorial revision of the posts {#december-29-2026--editorial-revision-of-the-posts}

Twenty-five articles were rewritten, in English and Spanish. No experiment was rerun. Only the two album memory studies had results recomputed, from their saved runs: the evidence counts and, in the second, the breakdown by track distance. Checking the prose against the data files and the code turned up claims that were wrong or went further than the evidence. These corrections change how a result should be read:

- **Beatles lyrics.** The [article](/post/2026-06-16-beatles-lyrical-evolution/) called its test confirmatory, with a prediction fixed in advance. The question took its shape after a first look at the topics and the distances. The article also said the vocabulary became richer with each album. Two ratios rise, but the number of distinct words falls on the last one.
- **Songs about fear.** The [article](/post/2026-10-11-fear-songs-embeddings/) said the embedding measurement never sees the readings. It isn't told where they place the threat, but the readings choose and weight the passages it measures. The article also said songs in Spanish confront fear more often in every decade. That holds when deciding to act counts as confronting. With confronting alone, the gap is gone from 2000 on.
- **Returning motifs.** The [article](/post/2026-10-16-when-a-motif-returns-embeddings-rag/) described both passes over the eight returns as targeted. Only the second fixed the pair of passages to compare.
- **Album memory, first study.** In six of the twelve questions of the [article](/post/2026-09-11-langgraph-mlflow-album-memory/), the reference answer described one song and gave the ID of the one before it. With those IDs corrected, designated evidence recall goes from 25.0% to 16.7% for the recent three, from 65.3% to 63.9% for selective six, and from 5.6% to 12.5% for the summary. The full archive stays at 54.2%, and the order of the four is the same. Three of the six are debatable, and the article says why; an earlier version of this entry had left those IDs as they were. The seven summary answers said to cite unavailable identifiers had copied labels from a card. The judge also gave full coverage to six abstentions, so the summary's 2.86 is inflated; the judge's scores are the recorded ones and were not recalculated.
- **Album memory, second study.** Six of the 20 positive questions in the [article](/post/2026-09-11-memory-is-not-context/) have the same problem, seven IDs in all. The verifier never saw the references, so the accepted answers and the tokens stay as published. What changes is how much of the designated evidence each policy retrieved and cited: with full context, the answers cite 61.4% of it, and the table said 68.2%. That drop comes from three questions that also fit the song with the original ID, and the article explains them. The article also said a separate model challenged the unsupported questions. It was the model that wrote them, `gpt-4.1-mini`, in a separate call.
- **Four tests for a retriever.** The [article](/post/2026-12-22-four-tests-before-trusting-a-retriever/) said four local encoders lost 16 to 29 points when a paraphrase reversed the order. Three did, and the fourth lost about one. Those losses are over all 210 items of the test; the article now leads with the 70 the auditor confirmed, as the Queens of the Stone Age one does, and there the three lose 25 to 49 points and the fourth loses none. It called the catalog's 513 units stanzas; they are blocks of six lines that ignore stanza breaks. It also said a model described actions that aren't in the lyric. The model was given that description and marked it as supported.
- **Statistical learning.** The [article](/post/2026-03-12-statistical-learning-foundations/) said the naive comparison equals the average effect on the treated only when treatment is independent of the potential outcomes. That condition is sufficient, not necessary. The passage is now in [a post of its own](/post/2026-12-29-what-happens-if-you-intervene/). It also said that KNN's variance is at its maximum with a single neighbor. On Iris it's higher when every flower votes: there are equally many of each species, so a different sample can change which one wins. And it gave the PAC bound without saying that it holds for a hypothesis that gets every training example right.
- **MLOps pipeline.** [Part 1](/post/anatomia-pipeline-mlops-part-1-en/) said the tuning step takes its model from a fixed line in the configuration. Since February 2026 it takes the winner of the comparison, and that line is only the fallback. [Part 2](/post/anatomia-pipeline-mlops-part-2-en/) said three checks confirm that training left its files. Two of those files are already in the repository, so those two checks always pass.
- **Cost and adoption figures.** The $150 million in the [hardware article](/post/2026-04-05-ai-architecture-training-inference/) is the compute for the whole GPT-4 series, not for GPT-4 alone. The 92% in the [TensorFlow article](/post/tensorflow/) is PyTorch's share of the Hugging Face models available in just one of the two frameworks.

The Raspberry Pi and MLflow guides also correct setup details, each in its own text.

The September 27 entry on Attention Windows left two pairs of means unreconciled. The article now identifies both: 0.57 and 0.25 come from OpenAI `text-embedding-ada-002` at a threshold of 0.85, and 0.412 and 0.053 from Gemini `text-embedding-004` at 0.70. The withdrawn conclusion stays withdrawn.

## December 22, 2026: AI architecture, training and inference {#december-22-2026--ai-architecture-training-and-inference}

The [article](/post/2026-04-05-ai-architecture-training-inference/) previously stated Midjourney's TPU migration figures as fact and called the case one that "settled the debate." Those figures come from press reports, first attributed to The Information, and Midjourney and Google have not confirmed them. The article now attributes them as reported and removes the details that could not be traced to a primary source: an 11-day payback, zero downtime, a 4.7× price-performance gain, and a 67% energy reduction. The H100 rental-price claim now cites its sources and notes the partial rebound in rental rates in late 2025 and early 2026. Dollar amounts on that page no longer render as math.

## October 5, 2026: a statistical account of luck {#october-5-2026--a-statistical-account-of-luck}

The [expanded first essay](/post/statistical-luck-reference/) names the reference-class problem, distinguishes modal fragility from probabilistic rarity, and locates the disagreement between modal and control accounts of luck. It adds a descriptive reanalysis of the public Berkeley admissions table: changing the declared department composition changes the comparison from −14.16 to +4.26 percentage points (Female minus Male). This is a change of estimand, not a causal estimate of discrimination or luck.

The series now specifies the repeated-batch design needed to estimate environmental heterogeneity and distinguishes population reliability from attribution of an individual's achievement. The later essays add the finite-pool and fresh-attempt interpretations of pass@k, benchmark exposure and adaptive selection, and a proposed factorial agent-policy evaluation with valid environment replay. The proposed agent protocol has not been run; no hosted-model result or human validation is claimed.

The study package contains source-reading scopes, the twelve public aggregate rows, exact calculations, and the revised critical-review record. Public URLs now omit date prefixes; the original URLs redirect to the same essays. The first newsletter was sent before this expansion. Its online archived edition can be revised; messages already delivered to subscribers retain their original content. No second email was sent for this revision.

## September 27, 2026: attention windows {#september-27-2026--attention-windows}

The [revised article](/post/2026-02-10-attention-windows-beatles-floyd/) (titled "The Threshold Sets the Number" until January 1, 2027) replaces the title's cognitive-load claim with a question about embedding similarity. It withdraws claims of structural impossibility, universal embedding failure, and effects on commercial recommendation systems that were not tested.

The earlier article acknowledged that a previous draft contained invented figures and stated that they had been replaced. That acknowledgment is retained here and in the article; this revision does not independently reconstruct that draft history.

A direct inspection of the existing `attention_windows_results.csv` found means of approximately 0.412 for 403 Beatles rows and 0.053 for 208 Pink Floyd rows. The previous headline reported 0.57 and 0.25. The export lacks enough run metadata to attribute that difference to a particular threshold or version. The earlier headline inference is therefore withdrawn pending reconciliation. This file inspection is not a new embedding experiment or scientific replication.

The revised article links a summary with the inspected file's SHA-256 and the calculation. Model runs, human evaluation, and a reconciled inferential analysis remain outstanding.

## September 27, 2026: Aquamosh {#september-27-2026--aquamosh}

The [revised article](/post/2026-05-20-aquamosh-quadrilingual-anatomy/) narrows the claim to associations in the studied album and configurations. It retains descriptive break rates from the existing exports and identifies the comparison judge as GPT-4o-mini, not a human-equivalent reference.

The revision withdraws claims that the results falsify the distributional hypothesis, establish an architectural impossibility, or quantify failure in Spotify, moderation, or support systems. Those systems were not tested. Non-significant correlations in the audio extension are no longer interpreted as proof of independence or producer intention.

Aggregate tables were checked against existing files and packaged with hashes for inspection. Embeddings and judge calls were not rerun, and no new human ratings were collected. The previous long-form analyses remain in repository history; they are historical records, not the current interpretation.

## Suggest a correction

[Email a correction](mailto:danieljimenez88m@gmail.com?subject=Research%20correction) with the article, the claim or figure, and the evidence you would like me to examine. Please distinguish a reproduction failure from a different interpretation; both can be useful, but they require different checks.

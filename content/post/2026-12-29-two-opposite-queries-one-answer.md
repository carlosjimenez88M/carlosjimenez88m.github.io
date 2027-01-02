---
author: Carlos Daniel Jiménez
date: 2026-12-29T18:00:00-06:00
lastmod: 2027-01-01
title: "Two Opposite Queries, One Answer"
description: "When two sentences differ only in what happened first, four embedding models often give opposite queries the same answer. One reranker does much better, another barely does, and you can run the test on yours."
categories: ["Engineering"]
tags: ["embeddings", "rerankers", "RAG", "evaluation", "retrieval", "testing"]
draft: false
primary_line: ai-engineering
bridge_line: narrative-arcs
images: ["/img/social/two-opposite-queries.png"]
socialImageAlt: "Two Opposite Queries, One Answer"
gist:
  holds: "Between two sentences with the same words, four embedding models often picked the same one for opposite queries. One reranker, a model that reads the query and the sentence together, helped a lot; the other, hardly at all."
  fails: "A rate you can apply to your documents. You have to run the test on your own sentences."
  who: "A model wrote the sentences and five others reviewed them. No person has validated them."
readerGuide:
  summary: "On 210 pairs of sentences with the same words and the relation reversed, written by a model and not yet validated by any person, four embedding models often picked the same sentence for all four queries of a pair, even though two asked for one and two for the other: in 71 to 166 pairs, depending on the model, when a coin would in about 26. On the 70 pairs about order it happened in 36 to 59. On the 14 of those that an automated auditor confirmed it happened in 6 to 11; with so few pairs, the 95% interval for that 6 runs from 21% to 67%. Reading the query and the sentence together helped one reranker a lot, to 82.6% of the 840 comparisons, and the other hardly at all, at 55.6%."
  scope: "This is about these four embedding models and these two rerankers, all running locally, and not about embeddings in general; OpenAI's weren't tested. The sentences are synthetic and in English, and the queries for the order and condition pairs always use the same few templates. The count of repeated answers was made after seeing the results. Your documents may give other rates, and finding them takes running the test on your own sentences."
  resources:
    - label: "Test results on the 70 confirmed pairs and on all 210 (JSON)"
      url: "/research/qotsa-evolution/relational-benchmark-results.json"
    - label: "The scores, comparison by comparison (CSV)"
      url: "/research/qotsa-evolution/relational-benchmark-results-scores.csv"
    - label: "Classifiers trained on the same vectors (JSON)"
      url: "/research/qotsa-evolution/relational-probe-results.json"
    - label: "Instructions, unconfirmed pairs, and other checks (JSON)"
      url: "/research/qotsa-evolution/robustness-checks.json"
---

*The crew sealed the hatch before the pressure dropped. The pressure dropped before the crew sealed the hatch.* The two sentences have the same words. In the first, the hatch was already shut when the pressure fell. In the second, it wasn't.

An embedding model turns each text into a list of numbers, a vector, and a search engine returns whichever one lands closest to the query. Closeness here is the cosine between the two vectors: the higher, the closer. BGE-M3, one of the four that were tested, got four queries about the hatch. The first two ask for the first sentence, and the other two for the second:

| Query | Closeness to the first sentence | Closeness to the second | Right? |
| --- | :---: | :---: | :---: |
| *First the crew shut the hatch, and afterward the pressure fell* | 0.871 | **0.914** | No |
| *The pressure fell only after the crew shut the hatch* | 0.881 | **0.924** | No |
| *First the pressure fell, and afterward the crew shut the hatch* | 0.861 | **0.910** | Yes |
| *The crew shut the hatch only after the pressure fell* | 0.883 | **0.907** | Yes |

It returns the second one every time. When the query switches to saying the opposite, the numbers hardly move, so the model gives all four the same answer and gets two of them right. On this pair, the other three embedding models do the same. Is that bad luck with one sentence, or do they do it often?

## 210 pairs where counting words won't help

The question comes from a study of mine on [25 years of Queens of the Stone Age lyrics](/post/2026-11-03-qotsa-from-loop-to-arc/). In it, three passages had their lines put in reverse order, and to the three models that read them they were still almost the same passage. There were also twelve sets of three sentences (one, another that says the same thing, and another that says something different), and both of OpenAI's models missed the two where the participants trade places. That's thin evidence, but it suggests that embeddings may lose the relations between passages: who acts on whom, in what order, under what condition. A song can't settle it, because from one passage to the next the words, the length, and the topic all change at once. What was missing was a text where the relation was the only thing that changed.

The test is 210 pairs like the one about the hatch, synthetic and in English. In 70 the order is reversed (what happened first, what caused what), in 70 the roles (who hands the key to whom), and in 70 the condition (*if*, *only if*). The two sentences in a pair have exactly the same words, and each one is looked up with two queries: one names things in that sentence's order, and the other in the order of the opposite one. That makes 840 comparisons, and shortcuts are no help. Counting words always ends in a tie, and going by whatever is named first gets half of them right. Both score 0.500, the same as a coin.

## The pairs are still waiting for a person

A language model wrote the sentences, and one from another family checked whether each query says the same thing as its own sentence and not the same as the opposite one. It accepted all four comparisons in 70 of the 210 pairs: 51 about roles, 14 about order, and 5 about condition. Of the 35 about cause and effect, it accepted none. The auditor slips too. *Tessa offered shelter to Devon during the blackout* was left out, along with its reverse, because with the query in the passive it made no difference to the auditor who was sheltering whom.

**No person has validated the pairs yet**, neither the 70 nor the rest. Four language models from different families (Gemini, Grok, Muse, and Claude) [reviewed all 210](https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/tree/master/research/qotsa-evolution/synthetic-relational-benchmark/blind-review) after the results were published, without seeing the expected answer or the auditor's verdict. When they picked one of the two sentences, it was almost always the expected one: 2,734 times out of 2,736. The other 624 times they didn't pick, nearly always because the query changed some detail of the sentence. They agreed barely more than chance would on which queries those were (Krippendorff's alpha of 0.04, where 0 is chance and 1 is full agreement). All four accepted 64 complete pairs. Another 112 got a majority, and in 109 of those only Grok objected. The remaining 34 didn't pass. There's no record of which model wrote the sentences, so it may be from the same family as one of the four.

Two pairs turned out to be badly written, one about order and one about condition: their queries say something different from their sentences. Neither is among the 70. They're still in the 210 so that the published figures can be reproduced, and without them no model's accuracy moves by as much as 0.004.

Two people still have to review the 140 the auditor didn't confirm. Until then, the main results come twice: on the 70 confirmed pairs, which the test's design puts first, and on all 210.

## When the order changes, all four often repeat the answer

A coin would pick the same sentence for all four queries in one pair out of eight, about 26 of the 210. BGE-M3 does it in 71, E5 large in 89, MiniLM in 113, and E5 small in 166.

{{< figure class="wide" link="/img/qotsa-evolution/same-answer.svg" src="/img/qotsa-evolution/same-answer.svg" alt="Bars showing what each model does on the 70 order pairs, the 70 role pairs, and the 70 condition pairs: all four queries right, the same sentence for all four, following the word order, or any other combination" caption="All 210 pairs. Gray is any other combination; for the BGE reranker, that almost always means three of the four right." >}}

Over all 210 pairs, order is where it happens most, tied with condition in E5 small. The same can't be said of the 64 that Gemini, Grok, Muse, and Claude all accepted. BGE-M3 repeats its answer in 6 of 12 order pairs and in 14 of 24 condition pairs, and E5 small in 9 of 12 and in 22 of 24. That's too few to know where it happens most, though the four embedding models still repeat it often on order, in 6 to 10 of the 12.

This table counts the order pairs where each model repeats its answer, with its 95% interval, the range of rates that so few pairs are compatible with:

| Model | The 14 the auditor confirmed | All 70 |
| --- | :---: | :---: |
| E5 small | 11 (52–92%) | 59 (74–91%) |
| MiniLM | 9 (39–84%) | 51 (61–82%) |
| BGE-M3 | 6 (21–67%) | 36 (40–63%) |
| E5 large | 9 (39–84%) | 48 (57–78%) |
| A coin, on average | 1.75 | 8.75 |

Fourteen pairs written by a model and checked by no person are enough to show that this happens, but not to say how often. The pattern is the same over all 70, and also in the 56 that the auditor left out, taken on their own. The order pairs are always queried with the same templates (the ones with *before*, with *First…, and afterward…* and *… only after…*), and other wordings might change the count. It also wasn't in the design: it was made from the published scores, after the results had been seen.

## When the roles change, BGE-M3 follows whoever is named first

*Nadia handed the backup key to Omar. Omar handed the backup key to Nadia.* The key ends up in different hands. Given the query *Omar received the spare key from Nadia*, which says the same thing as the first sentence, BGE-M3 returns the second, the one that also starts with Omar. In 37 of the 70 role pairs it does that with all four queries, when a coin would in about 4, and in only 5 does it repeat its answer. The same model fails in two different ways, depending on what changes in the sentence.

Word order misleads three of the four. When the query tells things in the opposite order from the right sentence, MiniLM, BGE-M3, and E5 large lose accuracy: **between 25 and 49 percentage points on the 70 pairs the auditor confirmed, and between 16 and 29 on all 210.** The mix explains the gap between those ranges. Word order misleads most when the roles change, and roles are 51 of the 70 but only a third of the 210. In the other two types, the query in the opposite order also uses a different template, so part of the drop may come from that. E5 small barely changes, because it hardly ever follows that order. It repeats its answer.

Repeating the answer and following the word order both get exactly two out of four, and in the average you can't tell them apart. On the 70 confirmed pairs the four models score between 0.571 and 0.732; on all 210, between 0.538 and 0.671. A 0.6 doesn't tell you whether the model is wavering, repeating itself, or copying the query's word order. To find out, you have to look at the four answers in each pair together.

{{< figure class="wide" link="/img/qotsa-evolution/relational-benchmark.svg" src="/img/qotsa-evolution/relational-benchmark.svg" alt="Left panels show accuracy overall, on the role pairs, and on the order pairs for three baselines, four embedding models and two rerankers; the right panel compares accuracy when word order helps and when it hurts" caption="Filled dot: the 70 pairs the auditor confirmed, with a 95% interval by pair. Faint ring: all 210. On the right, or below on a phone, the same 70 with word order helping (filled) and hurting (hollow)." >}}

With conditions, how you say it seems to matter. On the 35 pairs with *if*, like *If the server overheats, the scheduler pauses new jobs*, the queries use *whenever* and the four score between 0.607 and 0.900. On the 35 with *only if* they drop to between 0.393 and 0.579, but there the way of asking changes too. The auditor confirmed 5 of the 70, so for now this is only a lead.

## Reading the query and the sentence together helped one reranker and not the other

An embedding model encodes each text on its own. A *reranker* gets the query and the sentence at the same time and scores the two as a unit. BGE's, built on the same base as BGE-M3, gets all four queries right in 105 of the 210 pairs; BGE-M3 does in 33. Accuracy goes from 0.611 to 0.932 on the 70 confirmed pairs, and from 0.610 to 0.826 on all 210. The first figure may be generous, because the auditor reads both sentences together too, and it may have confirmed the pairs that are easiest for a reranker. On the 140 it didn't confirm, the lead is half as large but still there: 0.773 against 0.609. On the 64 that Gemini, Grok, Muse, and Claude all accepted, it's 0.852 against 0.621.

Reading them together guarantees nothing. MS MARCO MiniLM, a light reranker, stays at 0.561 on the 70 pairs and 0.556 on the 210. On the confirmed ones, it's right 84% of the time when word order helps and 29% when it gets in the way. Its average is almost the same as that of MiniLM, the embedding model, and they fail for different reasons: MiniLM repeats its answer in 113 pairs, while MS MARCO repeats it in 54 and follows the query's word order in 49.

## Neither another reading of the vector nor another instruction changed it

Maybe the relation is in the vector, and distance doesn't know how to read it. With the results already in hand, three small classifiers were trained to pick the right sentence from the same vectors. The best one added 0.024 to the accuracy, and on order none of them got past 0.564. With 168 pairs to train on, another one with far more data might still find it.

The instruction doesn't explain it either. E5 large, the best of the four, reads a sentence before each query that tells it what to look for. With the one written for this test (retrieve the passage that expresses the exact same relation), it scores 0.732 on the 70 pairs. With two instructions from its authors, or with none, it scores between 0.704 and 0.736.

What about a longer vector? That wasn't tried on the pairs. In the lyrics study, OpenAI's models [led to the same conclusion with 256 numbers per passage as with 3,072](https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/blob/master/research/qotsa-evolution/methods.md#dimensions-and-albums), but on measures that don't ask who does what to whom.

## Try it on your model, with your own sentences

All of that is what six models did with laboratory sentences. The test runs on your machine with any model from Hugging Face or from a local folder, and makes no paid calls. You need Python 3.12 or later. Once they've been downloaded, the six models in this essay take about a minute on a Mac with an M5 chip.

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/carlosjimenez88M/carlosjimenez88m.github.io
cd carlosjimenez88m.github.io
git sparse-checkout set research/qotsa-evolution/synthetic-relational-benchmark
cd research/qotsa-evolution/synthetic-relational-benchmark
pip install -r requirements.txt

python run_benchmark.py --models BAAI/bge-m3 BAAI/bge-reranker-v2-m3
```

In the table it prints, look at four columns before the average. `same answer` is the share of pairs in which the model repeats itself, `order helps` and `order hurts` show whether it's going by word order, and `all right` is the share of pairs in which it gets everything right.

Then swap the test's sentences for yours, in a file like this one, `my-pairs.json`:

```json
[
  {
    "id": "backup",
    "c1": "Stop the service before you restore the backup.",
    "c2": "Restore the backup before you stop the service.",
    "comparisons": [
      {"query": "First shut the service down, and then recover the backup.", "right": "c1", "surface_order": "congruent"},
      {"query": "Recover the backup only after the service is shut down.", "right": "c1", "surface_order": "incongruent"},
      {"query": "First recover the backup, and then shut the service down.", "right": "c2", "surface_order": "congruent"},
      {"query": "Shut the service down only after the backup is recovered.", "right": "c2", "surface_order": "incongruent"}
    ]
  }
]
```

`surface_order` says whether the query names things in the right sentence's order (`congruent`) or in the other one's (`incongruent`).

```bash
python run_benchmark.py --models ./my-model --items my-pairs.json --out my-results.json
```

That one pair brings out all three behaviors, as the hatch does: E5 small gives the same answer to all four queries, MS MARCO follows the word order, and the BGE reranker gets everything right. One pair will show you the problem, but it won't choose a model for you. With the 14 above, BGE-M3's rate could be anywhere from 21% to 67%; with 70, from 40% to 63%.

Always write all four queries, two per sentence and in both orders, because with fewer you can't see which of the two ways the model is failing. They don't have to be in English. And have somebody who knows the documents check them, because a loose paraphrase costs the model points it didn't deserve to lose. `validate_items.py` does a first automatic pass, in English only, with the same auditor that got Tessa and Devon wrong. The [README](https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/tree/master/research/qotsa-evolution/synthetic-relational-benchmark) explains how to use it and which options some models need.

Once you've picked a model, the same test can keep an eye on it in continuous integration, the checks that run each time the code changes:

```bash
python run_benchmark.py --models ./my-model --items my-pairs.json --min-acc 0.85
```

That command fails if your model drops below 0.85 on your pairs. The 0.85 is an example: nobody set a passing score in advance, and yours depends on what a mistake costs you.

## The average hid two different failures {#this-test-picks-one-part-four-tests-checks-the-whole-system}

Over all 210 pairs BGE-M3 scores 0.610, and that number hides two ways of failing. When the order changes, it gives all four queries the same answer in 36 of 70 pairs. When the roles change, it follows whoever is named first in 37 of 70. The reranker built on the same base goes up to 0.826, and it gets all four queries about the hatch right. The other reranker stays at 0.556, so reading the query and the sentence together isn't enough by itself.

A model can pass this whole test and the system can still fail, because the passage never arrived. [Four Tests for a RAG System That Cites What It Hasn't Read](/post/2026-12-22-four-tests-before-trusting-a-retriever/) goes through the rest: whether the passages an answer needs arrived, whether the citations point to something the model received, whether the evidence supports what's being claimed. Its third test uses pairs like these, and this essay is the long version of it.

No person has validated the pairs yet. The relation may still be in the vector: the best classifier added only 0.024, but it had just 168 pairs to train on. And the question came from song lyrics, where the words, the length, and the topic change along with the relation. These sentences don't say how much of that a search engine misses in a song.

*The tables by type of pair, the intervals, the classifiers, the model versions, and what the git history can't prove are in [the study's methods](https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/blob/master/research/qotsa-evolution/methods.md#sentence-test).*

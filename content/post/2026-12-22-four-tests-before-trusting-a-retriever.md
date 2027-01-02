---
author: Carlos Daniel Jiménez
date: 2026-12-22T08:00:00-06:00
lastmod: 2027-01-01
title: "Four Tests for a RAG System That Cites What It Hasn't Read"
description: "In 8 of 16 answers, a model cited a passage it had never been given, and every ID was real. Four checks that catch what an average score hides."
categories: ["Engineering"]
tags: ["RAG", "evaluation", "embeddings", "retrieval", "testing"]
draft: false
images: ["/img/social/four-tests-retriever.png"]
socialImageAlt: "Four Tests for a RAG System That Cites What It Hasn't Read"
gist:
  holds: "A citation can point to a real passage the model never received. It happened in 8 of 16 answers, and comparing each citation with what went into the prompt catches it."
  fails: "The failure rates as a forecast for your system: they come from small studies with hand-picked songs and synthetic sentences."
  who: "I chose the songs. Models wrote the answers and the 210 pairs of sentences, and no person has validated the pairs."
readerGuide:
  summary: "Four tests for a retriever, each one prompted by a failure in two studies of song lyrics: passages that never arrived, citations of text the model wasn't given, vectors that put \"might accept\" closer to \"accepts\" than a faithful paraphrase, and a model that accepted a reading its lines don't support."
  scope: "The evidence comes from small, hand-picked corpora (88 Queens of the Stone Age lyrics and eight recurrence cases across four albums) and from a synthetic test in English, run on local models only: 210 pairs, of which an automated auditor confirmed 70 and no person has validated any yet. The tests transfer to other systems; the failure rates don't."
  resources:
    - label: "Checklist for your own system (Markdown)"
      url: "/examples/retriever-checklist.md"
---

In my [motif study](/post/2026-10-16-when-a-motif-returns-embeddings-rag/), eight of sixteen answers, from two language models, cited a passage the model had never been given. The question named the IDs of the two passages it had to relate. The retriever, the part of the system that picks which passages the model gets to read, didn't know those IDs and often brought back others. In all eight, the model cited one of the IDs in the question without having its text. Every one of those citations pointed to a real passage in the corpus, so a check that only confirmed the IDs existed would have passed them all.

Two things went wrong there at once. A passage the answer needed didn't arrive, and the citation made it look as if it had. The four tests come from misses like this one, in two studies of how songs develop an argument. The retriever kept returning real passages from the right corpus while the evidence a specific claim needed was missing. The corpora are small and I chose them by hand, so the numbers describe those runs. The tests are the part you can take with you.

## 1. Count the passages the answer needs

For the [Queens of the Stone Age study](/post/2026-11-03-qotsa-from-loop-to-arc/) there were six queries, with 18 lines marked as the evidence they needed, and a search that retrieved four blocks of lyrics for each ([details](https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/blob/master/research/qotsa-evolution/methods.md#close-reading-and-retrieval)). Over the full catalog of 513 six-line blocks, which ignore stanza breaks, each of the two OpenAI embedding models, which turn a text into a list of numbers and search by closeness, brought back 2 of the 18 lines and completed 0 of 6 queries: none got all of its lines. With the search restricted to the right songs, they completed 2 of 6. That looks like progress until you learn that picking blocks at random from those same songs would complete 1.89 on average. And one of the two had exactly four candidates, so it couldn't fail.

Relevance tells you whether what came back is about the question. To find out whether it's enough to answer it, list the passages a correct answer has to use, measure what share of them reaches the model, and put that next to the share a random selection of the same size would get. A retriever that barely beats chance on that list can still look fine on average relevance.

## 2. Check each citation against what the model was given

The prompts behind that opening case included an explicit instruction to abstain. Ten responses were written without at least one of the required passages, and seven of those answered anyway.

So check the answer once it's written. Log the exact set of passages that went into each prompt, and fail any answer that cites something outside it, even if the citation exists in your corpus.

## 3. Add pairs that change who does what, or whether it happened

Saying that someone might accept an apology isn't saying that they accept it. Yet in the motif study, turning an assertion into a possibility ("accepts" into "might accept") scored *higher* similarity than a faithful paraphrase in seven of eight sentence templates, with each of the two embedding models. In the calibration for the QOTSA study, OpenAI's models failed both cases where the participants trade places (there were only two): who acts on whom had changed, and the vector didn't move enough.

Two swaps are very few. A later test has 210 synthetic pairs, in English, that flip roles, order, or condition. A separate model audited them and fully confirmed 70, most of them about roles, and no person has validated them yet. The two candidates in each pair have exactly the same words, and only the relation tells them apart. For "Smoke entered the corridor only after the warning bell rang," one candidate is "The alarm sounded before the smoke reached the hallway" and the other is "The smoke reached the hallway before the alarm sounded." Guessing scores 0.5.

| | On the 70 confirmed pairs | On all 210 |
| --- | :---: | :---: |
| Four local embedding models | 0.571 to 0.732 | 0.538 to 0.671 |
| What three of them lose when the query tells things in the opposite order from the right answer, as this one does | 25 to 49 percentage points | 16 to 29 percentage points |
| The fourth, E5 small, in that same case | Gains 2 points (0.582 overall) | Loses 1 point (0.538 overall) |
| The reranker `BAAI/bge-reranker-v2-m3` | 0.932 | 0.826 |
| The reranker `cross-encoder/ms-marco-MiniLM-L-6-v2` | 0.561 | 0.556 |

On the 14 confirmed pairs about order, all four embedding models scored below 0.5, from 0.411 to 0.482, though 14 pairs are too few to say by how much. A reranker reads the query and the candidate together, and only one of the two helped a lot. OpenAI's models weren't included. [Two Opposite Queries, One Answer](/post/2026-12-29-two-opposite-queries-one-answer/) tells how the pairs were built and what each model does when it fails, and it has the code to run the test on yours. That essay is for choosing the model that ranks your passages. The four tests here are for the whole system, once that model is in place.

Take a sample of your passages and write two versions of each: a faithful paraphrase, and a near copy that swaps the participants, negates the claim, or turns a fact into a possibility. Change the order in some of the paraphrases, so that word order doesn't give the answer away. The retriever should rank the paraphrase higher. If it doesn't, extract actor, action, addressee, and condition as fields before you index. If you'd rather add a reranker, put it through the same pairs first.

Would a larger vector be enough? These studies can't say: the sentences scored with OpenAI's models ran at 1,024 dimensions only, and in the test with 210 pairs each model used a single size. Your own pairs can answer the question before you pay for more dimensions.

## 4. Grade the evidence and the claim separately

"Feel Good Hit of the Summer" is essentially a list. One of the study's models was given the right lines and a description to check against them, in which someone changes their behavior through successive actions. It marked the description as supported and cited lines it did have. Those actions aren't in the lyric. The first two tests would have let it through, because the evidence arrived and the citations were valid.

A similarity threshold can't stand in for that judgment, either. In the motif study, two models agreed on which returns were stable and which were recontextualized, meaning that what surrounded the motif had changed its sense. The cosine ranges of the two groups overlapped, and no threshold separated them. So record two things for every answer: whether the evidence it needed was there, and whether that evidence supports each claim.

## Only one of the four can be left to code {#start-with-the-second-one-which-is-the-cheapest}

Checking citations only takes a log of what went into each prompt, and code does the rest, so that's where I'd start. The other three need someone who knows the documents, to decide which passages are indispensable, write the pairs, and judge whether a claim holds up. To run them on your own system, <a href="/examples/retriever-checklist.md" download>download the checklist</a>: it has the four in the order I'd do them, with the citation check in code and room for your results. If you'd rather go through them with someone, that's what I do in an [AI reliability diagnostic](/work-with-me/).

None of the four covers for the others. In the eight answers from the opening, every ID was real and the model had never been given the text. In "Feel Good Hit of the Summer" the right lines did arrive, the citations were valid, and the claim still wasn't in them. How often either one happens in your system is something these studies can't tell you. They do tell you where to look.

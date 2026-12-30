---
author: Carlos Daniel Jiménez
date: 2026-12-22T08:00:00-06:00
title: "Four Tests Before You Trust a Retriever"
description: "Four checks, drawn from two lyric studies, that catch retrieval failures an average relevance score is not built to show."
categories: ["Engineering"]
tags: ["RAG", "evaluation", "embeddings", "retrieval", "testing"]
draft: false
readerGuide:
  summary: "Four tests for a retriever, each one prompted by a failure in two studies of song lyrics: passages that never arrived, citations of text the model wasn't given, vectors that put \"might accept\" closer to \"accepts\" than a faithful paraphrase, and a model that accepted a reading its lines don't support."
  scope: "The evidence comes from small, hand-picked corpora (88 Queens of the Stone Age lyrics and eight recurrence cases across four albums) and from a synthetic test in English, run on local models only, whose main figures come from the 70 items out of 210 that an automated auditor confirmed. The tests transfer to other systems; the failure rates don't."
---

In my [motif study](/post/2026-10-16-when-a-motif-returns-embeddings-rag/), the model was told the IDs of the two passages it had to relate. The retriever that had to find them wasn't. In eight of sixteen dense-retrieval responses, the model cited an ID whose text it had never been given. Every one of those citations pointed to a real passage in the corpus, so a check that only confirmed the IDs existed would have passed them all.

Two things went wrong there at once. A passage the answer needed didn't arrive, and the citation made it look as if it had. The four tests come from misses like this one, in two studies of how songs develop an argument. The retriever kept returning real passages from the right corpus while the evidence a specific claim needed was missing. The corpora are small and I chose them by hand, so the numbers describe those runs. The tests are the part you can take with you.

## 1. Count the passages the answer needs

For the [Queens of the Stone Age study](/post/2026-11-03-qotsa-from-loop-to-arc/) I wrote six queries, with 18 lines marked beforehand as the evidence they needed, and retrieved four blocks of lyrics for each. Over the full catalog of 513 six-line blocks, which ignore stanza breaks, each of the two OpenAI embedding models brought back 2 of the 18 lines and completed 0 of 6 queries: none got all of its lines. With the search restricted to the right songs, they completed 2 of 6. That looks like progress until you learn that picking blocks at random from those same songs would complete 1.89 on average. And one of the two had exactly four candidates, so it couldn't fail.

Relevance tells you whether what came back is about the question. To find out whether it's enough to answer it, list the passages a correct answer has to use, measure what share of them reaches the model, and put that next to the share a random selection of the same size would get. A retriever that barely beats chance on that list can still look fine on average relevance.

## 2. Check each citation against what the model was given

The prompts behind that opening case included an explicit instruction to abstain. Ten responses were written without at least one of the required passages, and seven of those answered anyway.

So check the answer once it's written. Log the exact set of passages that went into each prompt, and fail any answer that cites something outside it, even if the citation exists in your corpus.

## 3. Add pairs that change who does what, or whether it happened

Saying that someone might accept an apology isn't saying that they accept it. Yet in the motif study, turning an assertion into a possibility ("accepts" into "might accept") scored *higher* similarity than a faithful paraphrase in seven of eight templates, with each encoder. In the calibration for the QOTSA study, OpenAI's models failed both cases where the participants trade places (there were only two): who acts on whom had changed, and the vector didn't move enough.

Two swaps are very few. A later benchmark has 210 synthetic items, in English, that flip roles, order, or condition. A separate model audited them and fully confirmed 70, most of them about roles; the figures here come from those 70 unless noted. The two candidates in each item have exactly the same words, and only the relation tells them apart. For "Smoke entered the corridor only after the warning bell rang," one candidate is "The alarm sounded before the smoke reached the hallway" and the other is "The smoke reached the hallway before the alarm sounded." Guessing scores 0.5. Four local embedding models scored between 0.571 and 0.732 overall, and on the 14 items about order all four fell below chance. Across the 70, three of them lost 25 to 49 points when the query told things in the opposite order from the right answer, as this one does. The fourth, E5 small, lost none, but it stayed at 0.582. Over all 210 items the four score between 0.538 and 0.671, and those three lose 16 to 29 points.

Rerankers read the query and the candidate together, and one of the two tested helped a lot: `BAAI/bge-reranker-v2-m3` reached 0.932. The other, `cross-encoder/ms-marco-MiniLM-L-6-v2`, stayed at 0.561. Over all 210 they score 0.826 and 0.556. OpenAI's models weren't included.

Take a sample of your passages and write two versions of each: a faithful paraphrase, and a near copy that swaps the participants, negates the claim, or turns a fact into a possibility. Change the order in some of the paraphrases, so that word order doesn't give the answer away. The retriever should rank the paraphrase higher. If it doesn't, extract actor, action, addressee, and condition as fields before you index. If you'd rather add a reranker, put it through the same pairs first.

Would a larger vector be enough? The pairs scored with OpenAI's models can't say, because they ran at 1,024 dimensions only, and the benchmark didn't vary the size either. I did compare sizes in the QOTSA study, and 256 dimensions behaved like 3,072, but on other measures: how much each block repeats earlier ones, whether distant blocks sit farther apart than adjacent ones, and whether that identifies the songs with an arc. Your own pairs can answer the question before you pay for more dimensions.

## 4. Grade the evidence and the claim separately

"Feel Good Hit of the Summer" is essentially a list. One of the study's models was given the right lines and a description to check against them, in which someone changes their behavior through successive actions. It marked the description as supported and cited lines it did have. Those actions aren't in the lyric. The first two tests would have let it through, because the evidence arrived and the citations were valid.

A similarity threshold can't stand in for that judgment, either. In the motif study, two models agreed on which returns were stable and which were recontextualized, meaning that what surrounded the motif had changed its sense. The cosine ranges of the two groups overlapped, and no threshold separated them. So record two things for every answer: whether the evidence it needed was there, and whether that evidence supports each claim.

## Start with the second one, which is the cheapest

Checking citations only takes a log of what went into each prompt, and code does the rest. The other three need someone who knows the documents, to decide which passages are indispensable, write the pairs, and judge whether a claim holds up. The failure rates in these studies can't tell you how often this happens in your system. They do tell you where to look.

If your system cites passages you can't trace, this is the kind of check I run in an [AI reliability diagnostic](/work-with-me/).

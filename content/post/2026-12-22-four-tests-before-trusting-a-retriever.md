---
author: Carlos Daniel Jiménez
date: 2026-12-22T08:00:00-06:00
title: "Four Tests Before You Trust a Retriever"
description: "Four checks, drawn from two lyric studies, that catch retrieval failures an average relevance score is not built to show."
categories: ["Engineering"]
tags: ["RAG", "evaluation", "embeddings", "retrieval", "testing"]
draft: false
readerGuide:
  summary: "A short checklist derived from two published studies. Each test names the failure it catches, the evidence behind it, and how to run it on your own system."
  scope: "The evidence comes from small, selected lyric corpora: 88 Queens of the Stone Age lyrics and eight recurrence cases across four albums. The tests transfer to other systems; the failure rates do not."
---

Asked about two passages it had not been given, a model answered anyway. In my [motif study](/post/2026-10-16-when-a-motif-returns-embeddings-rag/), the question named both required passage IDs. In eight of sixteen dense-retrieval responses, the answer cited an ID whose text never reached the model. Every citation pointed to a real passage in the corpus, so a check that only confirmed the IDs existed would have passed all of them.

That is the pattern behind the four tests below. Each comes from a failure I observed while studying how songs develop an argument. In both studies, the retriever returned real passages from the right corpus while the specific evidence a claim needed was missing. The corpora are small and chosen by hand, so the numbers describe those runs. The tests are what carries over.

## 1. Measure coverage of the evidence a claim needs

Relevance scores tell you whether retrieved passages are about the question. They do not tell you whether the passages a correct answer depends on arrived.

**What I saw.** In the [Queens of the Stone Age study](/post/2026-11-03-qotsa-from-loop-to-arc/), I wrote six queries with designated anchor passages and retrieved four passages per query. Over the full catalog of 513 passages, both OpenAI embedding models completed 0 of 6 tasks and found 2 of 18 required passages. Restricted to the right songs, they completed 2 of 6, against 1.89 expected from random selection, and one of those two had exactly four candidates, so it was complete by construction.

**How to run it.** For each test question, list the passages a correct answer must use. Report the share of those passages that reach the model, and compare that share with a random baseline of the same size. A retriever that barely beats random on required evidence can still look fine on average relevance.

## 2. Check citations against what the model actually received

**What I saw.** The case in the opening: half of the dense-condition answers cited the ID of a passage that was never supplied. Of the ten responses missing at least one required passage, seven still gave a substantive answer despite an explicit instruction to abstain.

**How to run it.** Log the exact set of passages in each prompt. Fail any answer that cites something outside that set, even if the citation exists in your corpus. An instruction to abstain is not a guarantee, so the check has to run after generation.

## 3. Add pairs that change who does what, and whether it happened

Embeddings are good at topic and poor at roles and modality. Your evaluation set should contain the distinctions your users care about.

**What I saw.** In calibration triplets for the QOTSA study, OpenAI's embedding models failed both participant-swap cases (there were only two): swapping who acts on whom did not move the vector enough. A subsequent 210-item (840-comparison) synthetic English test of flipped roles, order, and condition with exact word identity and order-balanced paraphrases gave four local bi-encoders 0.538 to 0.671 overall (near chance on order; when paraphrases flipped surface order, three of them lost 16 to 29 points and the fourth, E5 small, lost one), `BAAI/bge-reranker-v2-m3` 0.826, and `cross-encoder/ms-marco-MiniLM-L-6-v2` 0.556. In the motif study, replacing an assertion with a possibility ("might accept" instead of "accepted") scored *higher* similarity than a faithful paraphrase in seven of eight templates for each encoder. The OpenAI triplets ran at 1,024 dimensions only, so they do not tell whether a larger vector would do better. I did compare sizes in the QOTSA study, but on stanza-trajectory measures: how much each stanza repeats earlier ones, whether distant stanzas sit farther apart than adjacent ones (a symmetric score), and whether that identifies the songs with an arc. There, 256 dimensions behaved like 3,072.

**How to run it.** For a sample of passages, write a faithful paraphrase and a minimally changed version that swaps the participants, negates the claim, or turns a fact into a possibility. A usable retriever ranks the paraphrase above the altered version. If it does not, extract actor, action, addressee, and condition as fields before indexing, instead of hoping a larger vector keeps them.

## 4. Separate "the evidence arrived" from "the claim holds"

Retrieval success is necessary, not sufficient. A model can receive the right lines and still overreach.

**What I saw.** One reader in the QOTSA study was given the right lines of "Feel Good Hit of the Summer," a song that is essentially a list. It still described successive actions and a change of behavior that the lyric does not contain. Its citations were valid. In the motif study, no cosine threshold separated the returns both readers called stable from those they called transformed: the similarity ranges overlapped.

**How to run it.** Score two things separately for each answer: whether the required evidence was present, and whether each claim is supported by that evidence. Do not let a similarity threshold stand in for the second judgment.

## What this does not tell you

These tests come from lyrics, not from your documents, so the failure rates above say nothing about how often they occur in your system. They tell you where to look.

If your system cites passages you cannot trace, this is the kind of check I run in an [AI reliability diagnostic](/work-with-me/).

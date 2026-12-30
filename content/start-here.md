---
title: "Start here"
layout: "page"
description: "Three ways into The Probability Engine: understand a question, inspect an experiment, or apply the method to your AI system."
hideMeta: true
ShowToc: false
---

I research music through embeddings and narrative arcs, and study how AI systems interpret meaning and remember evidence. Close reading, listening, and computational experiments help me examine how ideas develop across songs and albums. I also help engineering teams evaluate their own systems and decide what to change. Choose the path that fits what you want to do.

## Understand a question

**What must an agent remember to explain an album?** Start with [What Should an Agent Remember?](/post/2026-09-11-langgraph-mlflow-album-memory/). It compares ways of retaining evidence across four albums and explains why a fluent summary can still lose the relationship a question asks about. You can follow the argument without running code.

Then read [Memory Is Not Context](/post/2026-09-11-memory-is-not-context/): a smaller final context can conceal many additional model calls, and an automated verifier can accept an unsupported interpretation.

For the musical questions behind this work, read [When the Refrain Drops Out](/post/2026-11-03-qotsa-from-loop-to-arc/). It follows the lyrics of Queens of the Stone Age over 25 years and audits what vector metrics actually measure. [The Evolution of Songs About Fear](/post/2026-10-11-fear-songs-embeddings/) follows 120 songs from 1980 to 2026. Then explore [Narrative Arcs & Embeddings](/narrative-arcs/).

If you evaluate AI systems, the series [A Statistical Account of Luck](/post/statistical-luck-reference/) asks when a favorable result is evidence of skill, and what that means for [pass@k and agent evaluation](/post/statistical-luck-ai-evaluation/).

## Inspect an experiment

The [experiment index](/experiments/) links the study designs, code, recorded outputs, and review materials. Each entry says whether it is a measured study, an exploratory analysis, or an educational walkthrough.

Begin with the album-memory experiments. You can inspect published results without making paid API calls. Repeating live model runs is a separate step with its own requirements and costs.

Read the [methods and corrections notes](/research-notes/) alongside the results. Model-generated judgments are not independent human validation, and a result on selected albums is not a finding about every artist or application.

## Apply the method

For a team operating an AI application, start with [Prompts Are Release Artifacts](/post/2026-09-08-mlflow-prompt-engineering/). It connects observed failures, versioned prompts, evaluation, and release decisions using a synthetic support-documentation example. To choose an embedding model or a reranker, [Two Opposite Queries, One Answer](/post/2026-12-29-two-opposite-queries-one-answer/) has a test you can run on pairs from your own documents, and [Four Tests Before You Trust a Retriever](/post/2026-12-22-four-tests-before-trusting-a-retriever/) checks the system around it.

If your team needs to investigate retrieval, memory, or unsupported answers, read about the [AI reliability and evaluation diagnostic](/work-with-me/), with options for architecture review, optimization, and ongoing technical guidance.

## Explore the wider archive

- [Narrative Arcs & Embeddings](/narrative-arcs/) — narrative, multilingual lyrics, and computational interpretation.
- [AI Software Engineering](/ai-engineering/) — evaluation, prompts, infrastructure, and production systems.
- [Edge AI & Raspberry Pi](/edge-ai/) — inference and constraints on smaller devices.
- [All writing](/post/) — the complete chronological archive.

[Receive new essays by email](/follow/) or follow the [RSS feed](/index.xml).

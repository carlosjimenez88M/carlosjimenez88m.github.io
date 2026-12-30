---
title: "AI Software Engineering"
layout: "hub"
line: ai-engineering
description: "Building AI systems that can be evaluated, understood, and operated in production."
hubDescription: "Evaluation, retrieval, agent memory, prompts, and MLOps."
---

A model is one component of an AI application. The work around it includes context, interfaces, tools, evaluation, infrastructure, and the decisions that determine how it behaves when something fails.

That is one of the three lines of this blog. I write about the engineering needed to make those systems observable, testable, and useful under real constraints.

## Suggested starting points

- [Two Opposite Queries, One Answer](/post/2026-12-29-two-opposite-queries-one-answer/): four embedding models and two rerankers on 210 pairs of sentences with the same words and the relation reversed, and how to run the test on your own model.
- [When the Refrain Drops Out](/post/2026-11-03-qotsa-from-loop-to-arc/): auditing vector metrics across 25 years of Queens of the Stone Age, including one that gives the same number when a song is read backwards.
- [Four Tests Before You Trust a Retriever](/post/2026-12-22-four-tests-before-trusting-a-retriever/): four checks for retrieval failures that an average score hides.
- [A Statistical Framework for Luck in AI Evaluation](/post/statistical-luck-ai-evaluation/): pass@k, sampling units, and separating a favorable run from a real improvement.
- [Memory Is Not Context](/post/2026-09-11-memory-is-not-context/) — distinguish the final prompt from the complete agent trajectory, and verifier acceptance from independently supported answers.
- [MLflow for AI Engineering: Prompts Are Release Artifacts](/post/2026-09-08-mlflow-prompt-engineering/) — version prompts, evaluate changes, inspect traces, and make controlled releases.
- [Anatomy of an MLOps Pipeline, Part 1](/post/anatomia-pipeline-mlops-part-1-en/) — orchestration and reproducible pipelines; continue with [tracing a prediction back to its data](/post/anatomia-pipeline-mlops-part-2-en/), [testing and production readiness](/post/anatomia-pipeline-mlops-part-3-en/), and [what to watch once it's deployed](/post/anatomia-pipeline-mlops-part-4-en/).
- [Choosing Hardware for AI Inference](/post/2026-04-05-ai-architecture-training-inference/) — hardware and the operational constraints around inference.
- [Statistical Learning: Foundations](/post/2026-03-12-statistical-learning-foundations/) — estimation, bias, and variance behind the evaluation work.

For constrained hardware and autonomous workflows, see [Edge AI & Raspberry Pi](/edge-ai/). The first line of the blog is [narrative arcs and embeddings](/narrative-arcs/): how songs and albums develop ideas, and what computational methods can tell us about that structure.

For code, recorded outputs, and scope notes, visit [Experiments & materials](/experiments/). If your team needs to investigate its own retrieval, memory, or evaluation workflow, read about the [memory and evidence diagnostic](/work-with-me/).

---
title: "AI Engineering"
layout: "hub"
line: ai-engineering
description: "Where AI systems fail without raising an error, and the tests that catch it."
hubDescription: "Evaluation, retrieval, agent memory, prompts, and MLOps."
groups:
  - title: "Retrieval and memory"
    essays: [2026-12-22-four-tests-before-trusting-a-retriever, 2026-12-29-two-opposite-queries-one-answer, 2026-09-11-memory-is-not-context]
  - title: "Is the improvement real?"
    essays: [2026-10-26-statistical-luck-ai-evaluation, 2026-10-19-statistical-luck-winners, 2026-10-12-statistical-luck-reference, 2026-12-29-what-happens-if-you-intervene, 2026-03-12-statistical-learning-foundations]
  - title: "From the notebook to production"
    essays: [anatomia-pipeline-mlops-part-1-en, anatomia-pipeline-mlops-part-2-en, anatomia-pipeline-mlops-part-3-en, anatomia-pipeline-mlops-part-4-en, 2026-09-08-mlflow-prompt-engineering, 2026-04-05-ai-architecture-training-inference]
---

Here I measure where AI systems fail: a retriever that didn't deliver the passages an answer needed, an agent that didn't abstain, an API that served the same model at five times the error.

Several of the tests began with a song. The code and recorded outputs are in [Experiments & data](/experiments/), and those of the MLOps pipeline are in [their own repository](https://github.com/carlosjimenez88M/mlops-hand-on-ML-and-pytorch/tree/cap2-end_to_end/cap2-end_to_end).

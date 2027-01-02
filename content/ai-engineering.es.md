---
title: "Ingeniería de IA"
layout: "hub"
line: ai-engineering
description: "Dónde fallan los sistemas de IA sin lanzar un error, y las pruebas que lo detectan."
hubDescription: "Evaluación, recuperación, memoria de agentes, prompts y MLOps."
groups:
  - title: "Recuperación y memoria"
    essays: [2026-12-22-four-tests-before-trusting-a-retriever, 2026-12-29-two-opposite-queries-one-answer, 2026-09-11-memory-is-not-context]
  - title: "¿La mejora es real?"
    essays: [2026-10-26-statistical-luck-ai-evaluation, 2026-10-19-statistical-luck-winners, 2026-10-12-statistical-luck-reference, 2026-12-29-what-happens-if-you-intervene, 2026-03-12-statistical-learning-foundations]
  - title: "Del notebook a producción"
    essays: [anatomia-pipeline-mlops-parte-1, anatomia-pipeline-mlops-parte-2, anatomia-pipeline-mlops-parte-3, anatomia-pipeline-mlops-parte-4, 2026-09-08-mlflow-prompt-engineering, 2026-04-05-ai-architecture-training-inference]
---

Aquí mido dónde fallan los sistemas de IA: un retriever que no entregó los pasajes que la respuesta necesitaba, un agente que no se abstuvo, una API que servía el mismo modelo con cinco veces el error.

Varias de las pruebas nacieron de una canción. El código y las salidas guardadas están en [Experimentos y datos](/es/experiments/), y el del pipeline de MLOps, en [su propio repositorio](https://github.com/carlosjimenez88M/mlops-hand-on-ML-and-pytorch/tree/cap2-end_to_end/cap2-end_to_end).

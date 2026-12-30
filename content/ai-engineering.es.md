---
title: "Ingeniería de software de IA"
layout: "hub"
line: ai-engineering
description: "Construir sistemas de IA que se puedan evaluar, entender y operar en producción."
hubDescription: "Evaluación, recuperación, memoria de agentes, prompts y MLOps."
---

Un modelo es solo un componente de una aplicación de IA. El trabajo que lo rodea incluye el contexto, las interfaces, las herramientas, la evaluación, la infraestructura y las decisiones que determinan cómo se comporta cuando algo falla.

Aquí mido dónde fallan esos sistemas: un retriever que no entrega los pasajes que la respuesta necesita, un agente que no se abstiene, una API que sirve el mismo modelo con cinco veces el error.

## Por dónde empezar

- [Cuatro pruebas antes de confiar en un retriever](/es/post/2026-12-22-four-tests-before-trusting-a-retriever/): cuatro pruebas para detectar fallas de recuperación que un puntaje promedio esconde.
- [Dos consultas opuestas, la misma respuesta](/es/post/2026-12-29-two-opposite-queries-one-answer/): cuatro modelos de embeddings y dos rerankers en 210 pares de frases con las mismas palabras y la relación invertida, y cómo correr la prueba con tu propio modelo.
- [Cuando el estribillo desaparece](/es/post/2026-11-03-qotsa-from-loop-to-arc/): auditoría de métricas vectoriales en 25 años de Queens of the Stone Age, entre ellas una que da el mismo número cuando la canción se lee al revés.
- [Un marco estadístico para la suerte en la evaluación de la IA](/es/post/statistical-luck-ai-evaluation/): pass@k, unidades de muestreo y cómo distinguir una corrida favorable de una mejora real.
- [La memoria no es contexto](/es/post/2026-09-11-memory-is-not-context/): distingue el prompt final de la trayectoria completa del agente, y la aceptación de un verificador de una respuesta respaldada de forma independiente.
- [MLflow para AI Engineering: los prompts son artefactos de release](/es/post/2026-09-08-mlflow-prompt-engineering/): versionar prompts, evaluar cambios, inspeccionar trazas y publicar de forma controlada.
- [Anatomía de un Pipeline MLOps, parte 1](/es/post/anatomia-pipeline-mlops-parte-1/): orquestación y pipelines reproducibles; sigue con [cómo ir de una predicción a sus datos](/es/post/anatomia-pipeline-mlops-parte-2/) y con [las pruebas y la preparación para producción](/es/post/anatomia-pipeline-mlops-parte-3/).
- [Cómo elegir hardware para inferencia de IA](/es/post/2026-04-05-ai-architecture-training-inference/): el hardware y las restricciones operativas de la inferencia.
- [Aprendizaje estadístico: fundamentos](/es/post/2026-03-12-statistical-learning-foundations/): estimación, sesgo y varianza detrás del trabajo de evaluación.

Para hardware limitado y flujos autónomos, visita [Edge AI y Raspberry Pi](/es/edge-ai/). La otra mitad del blog es [música y texto](/es/narrative-arcs/): cómo desarrollan ideas las canciones y los álbumes, y qué pueden decir los métodos computacionales sobre esa estructura.

El código, las salidas guardadas y las notas de alcance están en [Experimentos y materiales](/es/experiments/).

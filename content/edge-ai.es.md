---
title: "Edge AI y Raspberry Pi"
layout: "hub"
line: edge-ai
aliases: ["/edge-agentic-ai/"]
description: "Machine learning cerca del dispositivo: inferencia, decisiones de hardware y MLOps en una Raspberry Pi."
hubDescription: "Inferencia, decisiones de hardware y MLOps en dispositivos pequeños."
---

## Por qué importa

Casi todo lo que se escribe sobre IA da por sentado que hay cómputo abundante en la nube, conectividad estable y un único sistema centralizado.

Me interesa otra clase de problema: qué pasa cuando la inteligencia tiene que ejecutarse cerca del dispositivo, con presupuestos de hardware más ajustados, o dentro de flujos donde componentes autónomos deben coordinarse bajo restricciones reales. Ahí el **machine learning en el borde** y la **IA agéntica** pasan a ser parte de la misma conversación.

En el borde, las preguntas son de latencia, temperatura, memoria, energía, funcionamiento sin conexión, superficie de despliegue y economía de la inferencia. En los sistemas agénticos, pasan a ser de transferencia de contexto, coordinación, observabilidad, recuperación ante fallos y arquitectura de software entre componentes semiautónomos.

Dicho de otro modo, una línea está limitada por el hardware y la otra, por la cognición distribuida. Las dos son problemas de ingeniería.

## Ruta de lectura

Empieza por [Cómo elegir hardware para inferencia de IA](/es/post/2026-04-05-ai-architecture-training-inference/). Después pasa al borde:

- [Edge computing y edge ML: ¿Raspberry Pi 5 o Jetson Nano?](/es/post/edge-computing/)
- [La Raspberry Pi 5 de 16 GB como servidor](/es/post/mlops-servers-raspberry/)
- [MLOps en una Raspberry Pi 5](/es/post/mlops_raspberrypi5/)

## Preguntas abiertas

- **ML en el borde como ingeniería de producción:** ¿qué prácticas de despliegue, monitoreo y actualización resisten en dispositivos pequeños?
- **Inferencia con restricciones:** ¿cuándo se justifica el costo de la inferencia local, y a qué se renuncia?
- **Agentes más allá de las demos:** ¿cómo se comportan la coordinación, el monitoreo y la recuperación cuando fallan los pasos?
- **El cruce:** ¿qué cambia cuando la memoria y la inferencia de un agente se ejecutan cerca del dispositivo?

Los textos de esta sección son notas prácticas anteriores, no estudios con mediciones. Para memoria de agentes y costos de trayectoria medidos de punta a punta, lee [La memoria no es contexto](/es/post/2026-09-11-memory-is-not-context/).

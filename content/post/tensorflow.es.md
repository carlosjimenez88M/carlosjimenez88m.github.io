---
title: "Por qué TensorFlow perdió terreno frente a PyTorch"
date: 2025-05-12
draft: false
description: "Reflexiones sobre TensorFlow en el contexto del motor de la IA moderna y del rol cambiante de los científicos de datos"
categories: ["MLOps", "Edge Computing"]
tags: ["tensorflow", "pytorch", "mlflow", "edge-ai", "deep-learning"]
images: ["/img/social/tensorflow-pytorch.png"]
socialImageAlt: "Por qué TensorFlow perdió terreno frente a PyTorch"
---

Tengo las tres ediciones de *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow*, de Aurélien Géron, y vuelvo a ellas con frecuencia, en mi trabajo como MLOps engineer, cuando optimizo modelos, y también cuando enseño. De ese libro me quedaron dos preguntas. ¿Cómo sabes cuándo un modelo llegó a su techo de rendimiento? ¿Y cómo lo actualizas cuando cambia la distribución de los datos? Ahí conocí también TensorFlow, que me acompañó en mis primeros proyectos de edge machine learning, un área que me sigue apasionando.

Esto es lo que pasó con ese framework en las búsquedas de Google entre mayo de 2020 y mayo de 2025. La línea azul es TensorFlow y la roja, PyTorch:

![Gráfica de Google Trends con las búsquedas de mayo de 2020 a mayo de 2025: TensorFlow (azul) empieza por delante, ambos van casi al mismo nivel durante 2021 y 2022, y PyTorch (rojo) toma ventaja en 2023, llega a su pico en 2024 y baja al final, mientras TensorFlow sigue cayendo](/img/comparative.png)

TensorFlow iba por delante en 2020, los dos estuvieron casi al mismo nivel durante 2021 y 2022, y PyTorch tomó una ventaja clara durante 2023. ¿Cómo pierde tanto terreno un framework bien documentado y con Google detrás?

## Entre la idea y el experimento había demasiados roces

TensorFlow 1.x trabajaba con grafos estáticos, que hacían difícil el debugging, y a su sintaxis le faltaba la claridad del Python idiomático, así que aprenderlo costaba. TensorFlow 2.x resolvió muchos de esos problemas, pero los proyectos de TF1 no migraban sin fricciones, y eso creó más roces en la comunidad. PyTorch tenía grafos dinámicos, se escribía como Python y era fácil de depurar. Cuando estás prototipando, lo que más importa es cuánto pasa entre una idea y su primer experimento, y ahí llevaba ventaja.

La falta de compatibilidad hacia atrás y la complejidad interna pesaron, pero para mí el punto de quiebre fue la falta de elegancia pythónica. En un campo dominado por desarrolladores de Python, eso se volvió un defecto crítico.

## En 2022, los modelos publicados ya estaban en PyTorch

De los modelos de Hugging Face que estaban en uno solo de los dos frameworks, casi el 92 % estaba en PyTorch y cerca del 8 %, en TensorFlow, según [un análisis de AssemblyAI](https://www.assemblyai.com/blog/pytorch-vs-tensorflow-in-2023). En las ocho publicaciones científicas que revisó, PyTorch pasó en unos pocos años de cerca del 7 % a casi el 80 % de los papers que usan uno de los dos. Si querías partir de un modelo ya publicado, sobre todo en NLP y después con los LLMs, lo más probable era que lo encontraras en PyTorch, y las horas de pasarlo a otro framework se las quitabas a los experimentos.

[El mismo análisis](https://www.assemblyai.com/blog/pytorch-vs-tensorflow-in-2023) le daba la ventaja a TensorFlow en despliegue, por TensorFlow Serving y TensorFlow Lite. Tener mejores herramientas para llegar a producción no le bastó para conservar a quienes investigaban.

## OpenAI eligió por la velocidad y por el código compartido

Los porcentajes dicen hacia dónde se fue la gente, pero no por qué. De un caso, al menos, hay una explicación escrita. En [enero de 2020](https://openai.com/index/openai-pytorch/), OpenAI anunció que estandarizaba su trabajo en PyTorch. Hasta entonces elegía el framework de cada proyecto según sus puntos fuertes, y tener uno solo haría más fácil que el equipo creara y compartiera implementaciones de sus modelos. La razón principal era hacer más productiva la investigación a gran escala con GPU: en su trabajo con modelos generativos, el tiempo entre una iteración y la siguiente había pasado de semanas a días.

Ninguna de las dos razones tiene que ver con cuál les gustaba más. Y dejaron una puerta abierta, porque usarían otro framework cuando hubiera un motivo técnico concreto.

## Google también se estaba yendo hacia JAX

En paralelo, Google empezó a concentrar sus esfuerzos en JAX y Flax, más orientados a la investigación. JAX todavía no ha logrado una adopción masiva, pero con él Google se fue alejando de TensorFlow como su plataforma de deep learning por defecto. Se notaba en dos detalles: el canal oficial de TensorFlow en YouTube publicaba mucho menos, y los lanzamientos más recientes de la investigación de Google ya se construían con JAX.

Keras también cambió. Desde la versión 3 funciona sobre TensorFlow, PyTorch o JAX, y herramientas como Keras Tuner se pueden usar con cualquiera de los tres. Si lo que te gusta es Keras, cambiar de motor ya no te obliga a dejarlo.

## PyTorch también baja, y América Latina sigue buscando TensorFlow

Hay algo que me llamó la atención en la primera gráfica: PyTorch también cae al final, después de su pico en 2024. No sé si tiene algo que ver con Rust, o si los investigadores y desarrolladores tienen menos publicaciones, considerando que estamos en una época en la que los lanzamientos o versiones de modelos son cosa de todos los días. Habría que averiguarlo.

El mapa por país me llamó todavía más la atención:

![Mapa de Google Trends por país: TensorFlow (azul) lidera en la mayor parte de América Latina, la India, Indonesia, España, Turquía, Ucrania y varios países africanos; PyTorch (rojo) lidera en Estados Unidos, Canadá, Rusia, China y Australia. La lista de regiones con más interés en TensorFlow muestra Ecuador, Colombia, Irak, Indonesia y Perú](/img/tf2.png)

TensorFlow, en azul, sigue liderando las búsquedas en la mayor parte de América Latina, en los países africanos con datos, en la India y en parte de Europa del Este, como Ucrania. Los cinco lugares con más interés en él son Ecuador, Colombia, Irak, Indonesia y Perú. Son búsquedas, no uso en la industria, pero algo se puede inferir de ahí, y valdría la pena analizar quién lo sigue buscando y por qué. Estos son los datos, y hay que compartirlos.

## En un equipo, el gusto viene después

Como en todo, hubo darwinismo tecnológico. A TensorFlow no le faltaba potencial; las necesidades del ecosistema cambiaron más rápido que el framework, y con los LLMs, los sistemas agénticos y el RAG, poder experimentar rápido vale todavía más. Su futuro podría estar en áreas de nicho como la domótica y el edge AI.

Por eso, antes de elegir un framework para un equipo, yo preguntaría dos cosas: cuánto tarda ese equipo en pasar de una idea a un experimento que corre, y qué stack comparte ya. Puede que a mí me guste trabajar con TensorFlow, pero en entornos de producción esa elección podría salir cara si no está alineada con el stack común. Seguir esta regla también cuesta: a veces hay que renunciar a la herramienta que uno prefiere.

Eso es todo por esta entrada. ¡Espero que hayas disfrutado estas reflexiones!

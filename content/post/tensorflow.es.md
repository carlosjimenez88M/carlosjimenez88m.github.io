---
title: "Por qué TensorFlow perdió terreno frente a PyTorch"
date: 2025-05-12
draft: false
description: "Reflexiones sobre TensorFlow en el contexto del motor de la IA moderna y del rol cambiante de los científicos de datos"
categories: ["MLOps", "Edge Computing"]
tags: ["tensorflow", "pytorch", "mlflow", "edge-ai", "deep-learning"]
---

### Reflexiones sobre TensorFlow en el contexto del motor de la IA moderna y del rol cambiante de los científicos de datos

A lo largo de mi camino en el mundo de los datos he visto muchos cambios: algunas herramientas pierden popularidad mientras otras se llevan los reflectores. R, por ejemplo, se ha vuelto más de nicho y lo usan sobre todo estadísticos y académicos. Flask, que fue una opción común para API ligeras, le fue cediendo el lugar a FastAPI gracias a la modularidad de este y a su soporte para funciones asíncronas, que redefinieron cómo se diseñan y despliegan las API.

Aunque vale la pena señalar esos cambios, el post de hoy se centra en TensorFlow, no solo como framework, sino como caso de estudio de cómo la necesidad de experimentar rápido y de contar con entornos de prueba está cambiando el panorama de la IA. En el fondo, es una reflexión sobre la innovación y sobre la importancia de las herramientas que están cerca del deployment y que, aun así, no exigen un poder de cómputo enorme para empezar a construir.

### El libro con el que empezó todo
Un libro que influyó mucho en mi carrera como científico de datos es *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow*, de Aurélien Géron. De hecho, tengo las tres ediciones, y vuelvo a ellas con frecuencia tanto en mi trabajo como MLOps engineer, cuando optimizo modelos, como en mi papel de educador.

Gracias a este libro pude interiorizar conceptos críticos como:

* ¿Cómo sabes cuándo un modelo llegó a su techo de rendimiento?

* ¿Cómo actualizas un modelo cuando cambia la distribución de los datos?

Esa base me llevó al mundo del deep learning, que sigue dominando el mercado hoy, sobre todo con el auge de los LLMs.

### TensorFlow: un camino que me marcó
Ese libro también me presentó TensorFlow, un framework robusto y bien documentado, respaldado por Google. Resultó invaluable en mis primeros proyectos de edge machine learning, un área que me sigue apasionando.

Pero no todo fue fácil. TensorFlow 1.x tenía varios inconvenientes importantes: los grafos estáticos hacían difícil el debugging, a la sintaxis le faltaba la claridad del Python idiomático y la curva de aprendizaje era empinada. TensorFlow 2.x resolvió muchos de esos problemas, pero no ofreció una migración sin fricciones para los proyectos de TF1, y eso creó más roces dentro de la comunidad.

Su complejidad técnica y su arquitectura fuertemente acoplada terminaron por frenar una adopción más amplia, sobre todo en un ecosistema de desarrollo dominado por Python.

### El ascenso de PyTorch
En las búsquedas de Google, TensorFlow iba por delante en 2020, los dos estuvieron casi al mismo nivel durante 2021 y 2022, y PyTorch tomó una ventaja clara durante 2023 (la gráfica está al final del post). Varios factores contribuyeron a este cambio:

1. NLP y LLMs: la mayoría de los modelos en Hugging Face se construyeron con PyTorch.

2. Investigación académica: entre los papers que usan uno de los dos frameworks, PyTorch pasó de cerca del 7 % a casi el 80 % en unos pocos años, según [AssemblyAI](https://www.assemblyai.com/blog/pytorch-vs-tensorflow-in-2023).

3. Startups e innovación: la ejecución con grafos dinámicos de PyTorch, su diseño plenamente pythónico y su facilidad de debugging lo convirtieron en la opción preferida para el prototipado rápido, donde lo que más importa es el tiempo entre una idea y su primer experimento.

### 2022: el punto de inflexión
Para 2022, PyTorch ya era claramente el framework dominante entre los modelos publicados. En el [mismo análisis de AssemblyAI](https://www.assemblyai.com/blog/pytorch-vs-tensorflow-in-2023), de los modelos en Hugging Face:

* Casi el 92 % estaba disponible solo para PyTorch.

* Cerca del 8 % estaba disponible solo para TensorFlow.

OpenAI ya había [anunciado en enero de 2020](https://openai.com/index/openai-pytorch/) que estandarizaba su trabajo en PyTorch. Incluso en campos como la visión por computadora, PyTorch se consolidó como el framework preferido.

### El giro de Google hacia JAX

En paralelo, Google empezó a concentrar sus esfuerzos en JAX/Flax, un framework más orientado a la investigación. Aunque JAX todavía no ha logrado una adopción masiva ni ha destacado en competencias de modelos, su aparición marcó un giro estratégico: Google empezó a alejarse de TensorFlow como su plataforma de deep learning por defecto.

Una señal reveladora: el canal oficial de TensorFlow en YouTube redujo mucho su frecuencia de publicación, y los lanzamientos más recientes de la investigación de Google ya se construían con JAX.

### El nuevo papel de Keras: más allá de TensorFlow
Un último punto que vale la pena señalar es la evolución de Keras. Con la versión 3 ya no es exclusivo de TensorFlow. Ahora es multibackend y admite PyTorch, JAX y, por supuesto, TensorFlow. Este cambio permite usar herramientas como Keras Tuner en distintos frameworks, y favorece flujos de trabajo de desarrollo más flexibles e independientes del framework.

### Por qué TensorFlow perdió terreno (mi perspectiva)
En conjunto, estos cambios llevaron al declive gradual de TensorFlow tanto en investigación como en producción. A pesar de la potente infraestructura de TPU de Google, que funciona bien con TensorFlow, el mercado y la comunidad de investigación en general tomaron otra dirección.

Para mí, el punto de quiebre no fue solo la falta de compatibilidad hacia atrás o la complejidad interna: fue la falta de elegancia pythónica. En un campo dominado por desarrolladores de Python, eso se volvió un defecto crítico.

Puede que la batalla se haya perdido no porque a TensorFlow le faltara potencial, sino porque las necesidades del ecosistema evolucionaron más rápido que el propio framework.


### Un dato curioso
Hay algo que me llamó la atención, y voy a presentar dos gráficas. La primera muestra las búsquedas según Google Trends de mayo de 2020 a mayo de 2025, donde la línea azul es TensorFlow y la roja es PyTorch. Ya había hablado del declive del framework, y se ve cómo cae el interés en él a partir de 2023, pero lo que más me llama la atención es que PyTorch también baja al final, después de su pico en 2024. No sé si tiene algo que ver con Rust, o si los investigadores y desarrolladores tienen menos publicaciones, considerando que estamos en una época en la que los lanzamientos o versiones de modelos son cosa de todos los días.

![Gráfica de Google Trends con las búsquedas de mayo de 2020 a mayo de 2025: TensorFlow (azul) empieza por delante, ambos van casi al mismo nivel durante 2021 y 2022, y PyTorch (rojo) toma ventaja en 2023, llega a su pico en 2024 y baja al final, mientras TensorFlow sigue cayendo](/img/comparative.png)

En la segunda gráfica, también obtenida de Google Trends, hubo algo que me llamó todavía más la atención: TensorFlow (en azul) sigue liderando las búsquedas en la mayor parte de América Latina, en los países africanos con datos, en la India y en parte de Europa del Este, como Ucrania. Los cinco lugares con más interés en él son Ecuador, Colombia, Irak, Indonesia y Perú. Son búsquedas, no uso en la industria, pero algo se puede inferir de ahí, y valdría la pena analizar quién lo sigue buscando y por qué.

![Mapa de Google Trends por país: TensorFlow (azul) lidera en la mayor parte de América Latina, la India, Indonesia, España, Turquía, Ucrania y varios países africanos; PyTorch (rojo) lidera en Estados Unidos, Canadá, Rusia, China y Australia. La lista de regiones con más interés en TensorFlow muestra Ecuador, Colombia, Irak, Indonesia y Perú](/img/tf2.png)


### Reflexiones finales
* El deep learning llegó a una etapa en la que la flexibilidad de los grafos y la eficiencia computacional se volvieron factores decisivos en la adopción de un framework.

* Como en todo, se impuso el darwinismo tecnológico: impulsadas por los LLMs, los sistemas agénticos y las arquitecturas basadas en RAG, la velocidad de experimentación y la agilidad para desarrollar modelos se volvieron más valiosas que la potencia bruta.

* Las startups y la industria en su conjunto abrieron el camino hacia la innovación y, aunque TensorFlow libró muchas batallas dignas, su futuro podría estar en áreas de nicho como la domótica y el edge AI.

* La idea clave es esta: en machine learning, la velocidad de desarrollo y la estandarización en todo el equipo pesan más que las preferencias personales. Puede que a mí me guste trabajar con TensorFlow, pero en entornos de producción esa elección podría salir cara si no está alineada con el stack común del equipo.

Eso es todo por esta entrada.
¡Espero que hayas disfrutado estas reflexiones!

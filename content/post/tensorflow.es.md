---
title: "El TensorFlow que conocí en el libro de Géron cedió terreno a PyTorch"
date: 2025-05-12
lastmod: 2027-01-01
draft: false
description: "En 2022, casi el 92 % de los modelos de Hugging Face disponibles en uno solo de los dos frameworks estaba en PyTorch. Por qué, y qué preguntar antes de elegir."
categories: ["MLOps", "Edge Computing"]
tags: ["tensorflow", "pytorch", "mlflow", "edge-ai", "deep-learning"]
images: ["/img/social/tensorflow-pytorch.png"]
socialImageAlt: "El TensorFlow que conocí en el libro de Géron cedió terreno a PyTorch"
readerGuide:
  summary: "Un ensayo de mayo de 2025. Todavía sirve para entender por qué tanto trabajo publicado está en PyTorch, y qué preguntar antes de que un equipo elija framework."
  scope: "Un ensayo de opinión de mayo de 2025, con búsquedas de Google hasta ese mes y conteos de modelos y papers de un análisis de AssemblyAI. Las búsquedas no son uso. Aquí no medí ninguno de los dos frameworks."
---

Tengo las tres ediciones de *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow*, de Aurélien Géron, y vuelvo a ellas con frecuencia, en mi trabajo como MLOps engineer, cuando optimizo modelos, y también cuando enseño. De ese libro me quedaron dos preguntas. ¿Cómo sabes cuándo un modelo llegó a su techo de rendimiento? ¿Y cómo lo actualizas cuando cambia la distribución de los datos? Ahí conocí también TensorFlow, que me acompañó en mis primeros proyectos de edge machine learning, un área que me sigue apasionando.

Esto es lo que pasó con ese framework en las búsquedas de Google entre mayo de 2020 y mayo de 2025. La línea azul es TensorFlow y la roja, PyTorch:

{{< figure class="wide" src="/img/comparative.png" alt="Gráfica de Google Trends con las búsquedas de mayo de 2020 a mayo de 2025: TensorFlow (azul) empieza por delante, ambos van casi al mismo nivel durante 2021 y 2022, y PyTorch (rojo) toma ventaja en 2023, llega a su pico en 2024 y baja al final, mientras TensorFlow sigue cayendo" caption="Google Trends, búsquedas de mayo de 2020 a mayo de 2025." >}}

Son búsquedas relativas: 100 es el punto más alto del período. La línea vertical, a comienzos de 2022, marca un cambio en la forma en que Google recoge los datos, así que el salto que hay al lado puede venir en parte de ahí. TensorFlow iba por delante en 2020, los dos estuvieron casi al mismo nivel durante 2021 y 2022, y PyTorch tomó una ventaja clara durante 2023. ¿Cómo pierde tanto terreno un framework bien documentado y con Google detrás?

## Entre la idea y el experimento había demasiados roces

TensorFlow 1.x trabajaba con grafos estáticos, que hacían difícil el debugging, y a su sintaxis le faltaba la claridad del Python idiomático, así que aprenderlo costaba. TensorFlow 2.x resolvió muchos de esos problemas, pero los proyectos de TF1 no migraban sin fricciones, y eso creó más roces en la comunidad. PyTorch tenía grafos dinámicos, se escribía como Python y era fácil de depurar. Cuando estás prototipando, lo que más importa es cuánto pasa entre una idea y su primer experimento, y ahí llevaba ventaja.

La falta de compatibilidad hacia atrás y la complejidad interna pesaron, pero para mí el punto de quiebre fue la falta de elegancia pythónica. En un campo donde casi todos escriben Python, eso pesó mucho.

## En 2022, los modelos publicados ya estaban en PyTorch

De los modelos de Hugging Face que estaban en uno solo de los dos frameworks, casi el 92 % estaba en PyTorch y cerca del 8 %, en TensorFlow, según [un análisis de AssemblyAI](https://www.assemblyai.com/blog/pytorch-vs-tensorflow-in-2023). En las ocho publicaciones científicas que revisó, PyTorch pasó en unos pocos años de cerca del 7 % a casi el 80 % de los papers que usan uno de los dos. Si querías partir de un modelo ya publicado, sobre todo en NLP y después con los LLMs, lo más probable era que lo encontraras en PyTorch, y las horas de pasarlo a otro framework se las quitabas a los experimentos.

[El mismo análisis](https://www.assemblyai.com/blog/pytorch-vs-tensorflow-in-2023) le daba la ventaja a TensorFlow en despliegue, por TensorFlow Serving y TensorFlow Lite. Tener mejores herramientas para llegar a producción no le bastó para conservar a quienes investigaban.

## OpenAI eligió por la velocidad y por el código compartido

Los porcentajes dicen hacia dónde se fue la gente, pero no por qué. De un caso, al menos, hay una explicación escrita. En [enero de 2020](https://openai.com/index/openai-pytorch/), OpenAI anunció que estandarizaba su trabajo en PyTorch. Hasta entonces elegía el framework de cada proyecto según sus puntos fuertes, y tener uno solo haría más fácil que el equipo creara y compartiera implementaciones de sus modelos. La razón principal era hacer más productiva la investigación a gran escala con GPU: en su trabajo con modelos generativos, el tiempo entre una iteración y la siguiente había pasado de semanas a días.

Ninguna de las dos razones tiene que ver con cuál les gustaba más. Y dejaron una puerta abierta, porque usarían otro framework cuando hubiera un motivo técnico concreto.

Esas dos razones, convertidas en preguntas, son lo que yo le preguntaría a un equipo que va a elegir framework: cuánto tarda en pasar de una idea a un experimento que corre, y qué stack comparte ya.

## Google también se estaba yendo hacia JAX

En paralelo, Google llevaba cada vez más de su investigación a JAX, su librería de cálculo numérico en GPU, y a Flax, que le agrega redes neuronales. En mayo de 2025 JAX no había logrado una adopción masiva. Lo que yo veía desde fuera eran dos detalles: el canal oficial de TensorFlow en YouTube publicaba mucho menos, y los lanzamientos más recientes de la investigación de Google se construían con JAX. Lo leí como un alejamiento de TensorFlow. Aquí no cito una declaración de Google, porque no la tengo.

Keras también cambió. Desde la versión 3 funciona sobre TensorFlow, PyTorch o JAX, y herramientas como Keras Tuner se pueden usar con cualquiera de los tres. Si lo que te gusta es Keras, cambiar de motor ya no te obliga a dejarlo.

## PyTorch también baja, y América Latina sigue buscando TensorFlow

Hay algo que me llamó la atención en la primera gráfica: PyTorch también cae al final, después de su pico en 2024. No sé si tiene algo que ver con Rust, o con que investigadores y desarrolladores publiquen menos ahora que salen versiones nuevas de modelos todos los días. Habría que averiguarlo.

El mapa por país me llamó todavía más la atención:

{{< figure class="wide" src="/img/tf2.png" alt="Mapa de Google Trends por país: TensorFlow (azul) lidera en la mayor parte de América Latina, la India, Indonesia, España, Turquía, Ucrania y varios países africanos; PyTorch (rojo) lidera en Estados Unidos, Canadá, Rusia, China y Australia. La lista de regiones con más interés en TensorFlow muestra Ecuador, Colombia, Irak, Indonesia y Perú" caption="Google Trends por región, ordenado por interés en TensorFlow." >}}

TensorFlow, en azul, sigue liderando las búsquedas en la mayor parte de América Latina, en los países africanos con datos, en la India y en parte de Europa del Este, como Ucrania. Los cinco lugares con más interés en él son Ecuador, Colombia, Irak, Indonesia y Perú. Son búsquedas, no uso en la industria.

## En un equipo, el gusto viene después

A TensorFlow no le faltaba potencial. Tenía a Google detrás, buena documentación y mejores herramientas para llegar a producción, y aun así perdió terreno. Como yo lo leo, la distancia se abrió antes, entre la idea y el primer experimento: lo que la gente necesitaba cambió más rápido que el framework. No es la primera herramienta que veo apagarse. R se quedó sobre todo con estadísticos y académicos, y Flask le ha ido dejando su lugar a FastAPI. El futuro de TensorFlow podría estar en áreas como la domótica y los modelos que corren en dispositivos pequeños.

Puede que a mí me guste trabajar con TensorFlow, pero en entornos de producción esa elección podría salir cara si no está alineada con el stack común.

Lo que todavía no sé explicar es el mapa. Colombia, de donde soy, es el segundo lugar con más interés en TensorFlow, entre Ecuador e Irak. Pueden ser estudiantes que siguen un curso de hace años o equipos que mantienen vivo un sistema que ya tenían, y las búsquedas no los distinguen.

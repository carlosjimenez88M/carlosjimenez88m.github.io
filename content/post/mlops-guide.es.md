---
title: "Por dónde empezar con MLOps si vienes de un notebook"
date: 2024-06-15
lastmod: 2027-01-01
draft: false
description: "Un índice de los posts de MLOps del blog: pipelines, MLflow y Raspberry Pi, con una línea sobre lo que cubre cada uno."
categories: ["MLOps"]
tags: ["mlops", "machine-learning", "deployment", "mlflow"]
images: ["/img/social/mlops-guide.png"]
socialImageAlt: "Por dónde empezar con MLOps si vienes de un notebook"
---

Un mismo modelo, probado con los mismos 4.128 distritos, se equivoca en promedio un 20,40 % si recibe los datos preparados como en el entrenamiento, y un 107,01 % si se los prepara la API a su manera. En el camino no salta ningún error. MLOps, el trabajo de llevar un modelo a producción y mantenerlo funcionando, se ocupa de distancias como esa.

Los posts de esta página son de entre 2024 y 2026, tienen distinta profundidad y no hace falta leerlos todos. Empieza por la sección que más se parezca a tu situación. Si vienes de un notebook y no sabes cuál es la tuya, lee las dos primeras en orden.

## Quieres repetir una ejecución y que dé lo mismo

Empieza por [Un artefacto es un contrato entre dos pasos](/es/post/artifacts-designs/). Es el ejemplo más pequeño del blog: un script que entrena un clasificador con el dataset Iris, sus parámetros declarados con `argparse` y un archivo `MLproject` que dice cómo ejecutarlo. La idea que conviene llevarse es que un artefacto es un contrato entre dos pasos. Basta con que sepas leer Python.

## Ya tienes los pasos y necesitas que sean un sistema

La serie *Anatomía de un Pipeline MLOps* lleva un modelo de precios de viviendas desde la descarga de los datos hasta las predicciones servidas por una API. Da por hecho que sabes entrenar modelos, es larga y las Partes 1, 3 y 4 describen el repositorio como estaba en febrero de 2026. La primera vez, léela en orden:

1. [Parte 1: ganó gradient boosting y se registró un random forest](/es/post/anatomia-pipeline-mlops-parte-1/). Siete pasos, cada uno en su carpeta, y lo que dejan por escrito: cómo se rellenaron los datos que faltaban, qué modelo ganó la comparación guardada y cuál se registró.
2. [Parte 2: el último eslabón entre un precio y sus datos no coincidía](/es/post/anatomia-pipeline-mlops-parte-2/). Cómo volver de una respuesta de la API al modelo, la búsqueda y los datos, con una corrida de diciembre de 2026.
3. [Parte 3: el mismo precio con 880 habitaciones que con 80](/es/post/anatomia-pipeline-mlops-parte-3/). De dónde sale el 107,01 %, cómo vuelve a 20,40 % y qué prueba lo habría detectado.
4. [Parte 4: el chequeo de drift compara el dataset consigo mismo](/es/post/anatomia-pipeline-mlops-parte-4/). Qué guardar desde el primer request para saber si un modelo desplegado sigue funcionando, y cómo arranca la API con MLflow caído.

Si ya tienes un modelo detrás de una API, ve directo a la Parte 3 y compara cómo preparas los datos al entrenar y cómo los preparas al servir.

## Tu modelo es un LLM y lo que cambia es el prompt

Un LLM es un modelo de lenguaje, y el prompt son las instrucciones que le das. Lee primero [Nota perfecta en MLflow, con una de tres respuestas equivocada](/es/post/2026-09-08-mlflow-prompt-engineering/). Trata de cómo versionar un prompt, evaluarlo y decidir qué evidencia necesita antes de publicarse. Usa MLflow 3.16.0 y documentación sintética, así que enseña un flujo de trabajo y no reporta mejoras medidas en producción.

Otros dos posts de septiembre de 2026 aplican MLflow a un experimento con agentes, y van juntos. [Un agente solo vio el final de Abbey Road, y aun así contestó](/es/post/2026-09-11-langgraph-mlflow-album-memory/) compara cuatro formas de darle memoria a un agente en 144 respuestas sobre álbumes de música. [Trece llamadas al modelo para una pregunta sobre Papa Roach](/es/post/2026-09-11-memory-is-not-context/) es la segunda parte y sigue el costo completo de una respuesta: 2.326 tokens (trozos de texto) de memoria en el contexto final, de un total de 19.831 en trece llamadas.

[En MLflow, un juez que dice «sí» a todo también pone un 1,0](/es/post/mlflow_genai/), de octubre de 2025, es la visión general anterior, con fragmentos cortos sobre tracing, evaluación y versionado. Sirve para conocer rápido el vocabulario. Para trabajo actual, usa los de septiembre de 2026.

## Quieres una máquina propia para practicar

Una Raspberry Pi 5 alcanza para tener MLflow y Docker en casa. [Una Raspberry Pi 5 detrás del iPad](/es/post/mlops_raspberrypi5/) es la instalación, paso a paso, con los comandos revisados en diciembre de 2026, hasta abrir VS Code desde un iPad. Después, [Qué cabe en una Raspberry Pi 5 de 16 GB y cómo medir su velocidad](/es/post/mlops-servers-raspberry/) explica qué cabe en 16 GB y cómo medir a qué velocidad escribe ahí un modelo de lenguaje. Esa placa costaba 120 dólares cuando lo escribí y cuesta 385 desde noviembre de 2026. Estos dos se pueden leer en cualquier momento; el resto de la página no depende de ellos.

## Vas a elegir un framework para un equipo

[El TensorFlow que conocí en el libro de Géron cedió terreno a PyTorch](/es/post/tensorflow/) se lee por separado. Repasa lo que le pasó a TensorFlow entre 2020 y 2025, y saca del caso de OpenAI dos preguntas para hacerse antes de elegir: cuánto tarda tu equipo en pasar de una idea a un experimento corriendo y qué stack comparte ya.

## Con qué tropiezan una y otra vez estos posts

La distancia del comienzo de esta página no es la única que llegó sin dar un error. En la Parte 1 de la serie, el random forest de enero entró al registro sin que nadie preguntara qué algoritmo había ganado. En la Parte 2, el rastro de un precio a sus datos se cortó en el último eslabón. En la Parte 4, el chequeo de drift compara dos partes del mismo dataset, así que no tiene nada que encontrar. Ninguno de los tres avisó, y los dos primeros salieron a la luz al comparar un registro con otro.

En diciembre de 2026 quedaban dos huecos abiertos en el código: el algoritmo se elegía con los datos de test, y la API no guardaba los requests que contestaba.

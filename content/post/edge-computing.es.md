---
author: Carlos Daniel Jiménez
title: "Raspberry Pi 5 o Jetson Nano: vatios parecidos, trabajos distintos"
date: 2024-10-14
lastmod: 2027-01-01
description: "Una comparación de 2024 entre dos placas pequeñas. NVIDIA ya retiró el kit de la Jetson Nano; lo que todavía sirve es cómo elegir entre una CPU rápida y una GPU con CUDA."
categories: ["Edge Computing"]
tags: ["raspberry-pi", "jetson-nano", "edge-ai", "iot"]
series:
  - edge computing
images: ["/img/social/edge-computing.png"]
socialImageAlt: "Raspberry Pi 5 o Jetson Nano: vatios parecidos, trabajos distintos"
editorialNote:
  date: "1 de enero de 2027"
  text: "NVIDIA da por terminado el [Jetson Nano Developer Kit](https://developer.nvidia.com/embedded/lifecycle), y el módulo figura como disponible hasta enero de 2027. Si vas a comprar una placa hoy, mira en su lugar la familia Jetson Orin. El razonamiento sobre CPU, GPU y memoria no ha cambiado."
readerGuide:
  summary: "Una comparación de octubre de 2024. Todavía ayuda a decidir si tu modelo necesita una CPU rápida o una GPU con CUDA, pero no qué placa comprar hoy."
  scope: "Una introducción de octubre de 2024, hecha con especificaciones de los fabricantes y una medición de Raspberry Pi. No comparo la velocidad de las dos placas con un mismo modelo."
---

Una Raspberry Pi 5 gasta unos 10 W cuando su CPU trabaja a fondo. Para la Jetson Nano, NVIDIA especifica entre 5 y 10. Uno esperaría que dos placas con un consumo tan parecido fueran intercambiables, pero cada una tiene su fuerte en un lugar distinto: la Pi, en una CPU rápida; la Nano, en una GPU de 128 núcleos CUDA que acompaña a una CPU más antigua. CUDA es la plataforma de NVIDIA para usar sus procesadores gráficos (GPU) en cálculos generales, como los de una red neuronal.

![Una placa base tipo Jetson, una tarjeta Wi-Fi M.2 con su cable de antena y herramientas sobre un tapete de escritorio](/img/legacy/edge-computing.jpeg)

Los científicos de datos solemos tener tres posibilidades para llevar un producto a producción: la nube, el edge computing y la variante más reciente, el edge machine learning. Estas dos placas sirven para las dos últimas, y para elegir entre ellas hay que saber primero dónde va a calcular el modelo.

## El edge empieza cuando el modelo ya aprendió

En una [conferencia de febrero de 1947](https://www.vordenker.de/downloads/turing-vorlesung.pdf), Alan Turing dijo: «Lo que queremos es una máquina que pueda aprender de la experiencia». Ese aprendizaje suele quedar resuelto antes de que la placa entre en escena. Primero un ETL (extraer, transformar y cargar) produce los datos de los que el modelo va a aprender; después el modelo se entrena; y al final viene la inferencia, cuando alguien lo usa para tomar una decisión. Esa última parte es la que el edge saca de la nube.

La nube es lo más popular porque te ahorra comprar GPU y montar un centro de datos. Empieza a complicarse cuando no puedes contar con la conexión a internet, cuando la energía es poca o cuando importa en qué condiciones se captura la información. En la Escuela de Medicina de Yale, por ejemplo, construí un sistema que transcribía las consultas médicas en un dispositivo local, para que el audio no saliera del consultorio. El **edge computing** procesa los datos cerca del dispositivo que los captura, algo que se conecta con la visión por computadora, el procesamiento de lenguaje (NLP), la clasificación de audio y los dispositivos conectados (IoT). El **edge machine learning** es correr ahí un modelo, con GPU o sin ella. Con una GPU hay más operaciones por segundo disponibles, y ahí entra la Jetson Nano.

## La Raspberry Pi 5 corre el modelo en la CPU

Su CPU es una ARM Cortex-A76 de cuatro núcleos a 2,4 GHz, un salto claro frente a las Pi anteriores. También trae una GPU, la VideoCore VII, pero está diseñada para gráficos y no tiene CUDA, así que los modelos normalmente corren en la CPU o en un acelerador externo.

Para desarrollar software y para IoT funciona bien. También se usa en visión por computadora, aunque su potencia es limitada. Un acelerador de inferencia externo ayuda con modelos de detección como YOLO, que encuentran objetos en una imagen; las tareas más complejas de deep learning le quedan grandes. En 2024 sugería aquí el Coral TPU. Antes de comprar uno, comprueba que su librería admita tu versión de Python: [en la Pi 5 hizo falta un entorno con Python 3.9](https://www.jeffgeerling.com/blog/2023/pcie-coral-tpu-finally-works-on-raspberry-pi-5/), más antiguo que el del sistema.

## La Jetson Nano lo corre en 128 núcleos CUDA

La GPU de la Nano es una Maxwell de 128 núcleos con CUDA, hecha para calcular en paralelo, y la placa está diseñada para deep learning y para DeepStream, la herramienta de NVIDIA para analizar video. La CPU es una ARM Cortex-A57 de cuatro núcleos a 1,43 GHz, más antigua y más lenta que la de la Pi 5. Lo vas a notar si es la CPU la que frena tu trabajo.

El otro límite es la memoria, de 4 GB. Con modelos pequeños de deep learning, sobre todo de visión por computadora, alcanza. Para los modelos de lenguaje (LLMs) se queda corta; ahí yo miraría una placa de la clase Jetson Orin, como la Orin Nano Super de 8 GB.

## Los vatios y la caché no las separan

Raspberry Pi midió en la Pi 5 [unos 3 W en reposo y 10 W con carga intensa de CPU](https://www.raspberrypi.com/news/reducing-raspberry-pis-carbon-footprint-with-the-right-low-power-modes/), con el ventilador puesto. Lo de la Nano, [de 5 a 10 W](https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-nano/product-development/), es la especificación del fabricante para el módulo. Una medición y una especificación no se comparan al detalle, pero alcanzan para ver que las dos están en un rango parecido.

Con la caché, la memoria pequeña y rápida que la CPU tiene a mano, pasa algo similar. La Nano tiene 2 MB de nivel 2 (L2). La Pi 5 también tiene 2 MB, repartidos en 512 KB por núcleo, y agrega una caché de nivel 3 (L3) compartida. Las dos corren Linux.

## Lo que las fichas técnicas no decidieron {#empieza-por-tu-carga-de-trabajo-y-mídela}

Dos placas con casi el mismo consumo y los mismos 2 MB de caché L2 terminan sirviendo para trabajos distintos, y las separa una sola pregunta: dónde va a calcular el modelo. Si la CPU puede con él, o si vas a desarrollar software o a montar algo de IoT, es la Raspberry Pi 5. Si es un modelo pequeño de deep learning que aprovecha CUDA y cabe en 4 GB, una Jetson Nano que ya tengas te sirve.

La comparación entre los chips envejeció mejor que mis recomendaciones. En 2024, este post recomendaba la Nano para todo tipo de IA, modelos de lenguaje incluidos, y el Coral TPU para acelerar la Pi. Para esos modelos 4 GB son pocos, NVIDIA ya retiró el kit de la Nano, y el Coral necesitó en la Pi un Python más antiguo que el del sistema.

Sobre la velocidad digo ahora menos que entonces. Aquella primera versión daba también los cuadros por segundo de las dos placas con YOLO, sin decir con qué tamaño de modelo, a qué resolución ni dónde se habían medido, y por eso ya no están. Ninguna ficha técnica trae tu combinación, y este post tampoco la mide. Si comprara hoy, miraría una Jetson Orin, y compraría una sola hasta que mi propio modelo hubiera corrido en ella.

¡Hasta la próxima!

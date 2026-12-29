---
author: Carlos Daniel Jiménez
title: "Edge computing y edge ML: ¿Raspberry Pi 5 o Jetson Nano?"
date: 2024-10-14
description: "Una breve introducción al edge computing y al edge machine learning, y para qué sirve cada placa."
categories: ["Edge Computing"]
tags: ["raspberry-pi", "jetson-nano", "edge-ai", "iot"]
series:
  - edge computing
---

![Una placa base tipo Jetson, una tarjeta Wi-Fi M.2 con su cable de antena y herramientas sobre un tapete de escritorio](/img/legacy/edge-computing.jpeg)

### Introducción

Los científicos de datos solemos tener tres posibilidades para llevar nuestros productos a producción: la nube, el edge computing o la variante más reciente, el edge machine learning. Para presentar estos conceptos y dar contexto a este post, voy a empezar por la base: la computación de IA.

### La computación de IA y el rigor de las matemáticas

Una promesa de la computación es hacer que las máquinas aprendan, y ese es el trabajo del científico de datos. Cuando se aplica un modelo a unos datos, la idea de Alan Turing de 1947 sigue siendo muy relevante. En una [conferencia de febrero de ese año](https://www.vordenker.de/downloads/turing-vorlesung.pdf) dijo: «Lo que queremos es una máquina que pueda aprender de la experiencia» (train set), un concepto que hoy se ha popularizado como métodos basados en datos.

Este aprendizaje automático consiste en reconstruir un problema y sus condiciones a partir de un resultado, para establecer una fórmula matemática que lleve a inferencias y permita replicar los mismos resultados (test set) y obtener otros nuevos. Aquí entra en juego la IA, definida como el proceso matemático que hace posibles las operaciones de los modelos de machine learning, que después se pueden implementar mediante software acelerado.

Pero antes de entrar en el software acelerado, que es el tema principal aquí, es esencial entender tres principios clave de la computación de IA para desarrollar un sistema eficiente:

- **ETL**: es un proceso clásico de la ingeniería de datos. Más que explicar qué es, quiero subrayar que tiene que producir un artefacto, uno que le dé al modelo un conjunto de conocimientos.
- **Modelado**: aquí se pone interesante la parte del entrenamiento. Se trata de entender los requisitos del modelo, tanto para entrenarlo como para usarlo en un sistema (sea en tiempo real o de forma programada).
- **Inferencia**: una vez establecidas las reglas y los requisitos, pasamos al proceso en el que se construye un sistema para que el modelo se pueda usar y consumir en la toma de decisiones, de acuerdo con su propósito.

Dicho de forma más simple, la mayoría de nuestros modelos, sobre todo los que vienen del deep learning, deben correr en GPU. Estas tarjetas gráficas manejan muchas más operaciones matemáticas por segundo que las CPU, y de ahí viene el término «software acelerado», que se refiere a la capacidad de crear máquinas capaces de manejar un gran volumen de operaciones por segundo.

Ahora bien, esto plantea varias consideraciones para el proceso de inferencia, como la disponibilidad de internet, la alimentación eléctrica y las condiciones en que se captura la información. Por eso la computación de IA ha dado lugar a varias soluciones:

- **Soluciones en la nube**: son las más populares, porque eliminan la necesidad de tener máquinas con GPU o infraestructura de centro de datos para generar las operaciones o soluciones que necesitan los productos de machine learning.
- **Edge computing**: el procesamiento ocurre cerca de los dispositivos que capturan la información (esto se conecta con retos como NLP, visión por computadora o clasificación de audio, y se puede ver como parte del IoT).
- **Edge machine learning**: parecido al edge computing, pero con capacidad de procesamiento gráfico para acelerar el número de operaciones por unidad de tiempo.

En los dos últimos puntos podemos hablar de dos tipos de dispositivos: la Raspberry Pi y la Jetson Nano.

### Raspberry Pi (computadora de placa única)

- Se ha popularizado hace poco en el edge machine learning, en particular para visión por computadora (aunque su potencia es limitada) y para desarrollo de software.
- La versión Raspberry Pi 5 tiene una CPU ARM Cortex-A76 de cuatro núcleos a 2,4 GHz, un salto claro de rendimiento frente a los modelos anteriores en tareas relacionadas con soluciones de ML.
- Tiene una **caché de nivel 2 (L2) de 512 KB por núcleo** y una **caché de nivel 3 (L3)** compartida: esto mejora la velocidad de acceso a los datos y reduce los tiempos de procesamiento, lo que la hace muy práctica para crear soluciones de MLOps.
- Incluye una GPU VideoCore VII integrada, diseñada para gráficos. No tiene CUDA, así que los modelos normalmente corren en la CPU o en un acelerador externo.
- Este dispositivo es perfecto para el desarrollo de software y las soluciones de IoT, aunque no para tareas más complejas de deep learning.

La Raspberry Pi es ideal para contextos de desarrollo de software y, con aceleradores de inferencia como el Coral TPU, las soluciones basadas en Yolo pueden funcionar bien. Cuántos cuadros por segundo obtienes depende del modelo, de su tamaño y de la resolución de la imagen, así que mídelo con tu propio caso.

### Jetson Nano (edge machine learning)

- Su ventaja es la GPU: 128 núcleos Maxwell con CUDA, diseñada para computación en paralelo. Esta es la principal diferencia de arquitectura frente a la Raspberry Pi 5.
- Su CPU es una ARM Cortex-A57 de cuatro núcleos a 1,43 GHz, más antigua y más lenta que la de la Raspberry Pi 5, y tiene 4 GB de memoria.
- Incluye una **caché L2 de 2 MB**: permite un acceso más rápido a los datos y reduce los tiempos de espera durante el procesamiento de tareas intensivas, algo útil en la inferencia de machine learning porque mejora la velocidad con que el modelo toma decisiones.
- En consumo, las dos están en un rango parecido: NVIDIA especifica [de 5 a 10 W](https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-nano/product-development/) para la Jetson Nano, y Raspberry Pi midió [unos 3 W en reposo y 10 W con carga intensa de CPU](https://www.raspberrypi.com/news/reducing-raspberry-pis-carbon-footprint-with-the-right-low-power-modes/) en la Pi 5.
- Una de sus características más notables es que está diseñada para soluciones centradas en deep learning y DeepStream.

Esta placa es una compañera confiable para modelos pequeños de deep learning y, en particular, para visión por computadora. Para los LLMs, sus 4 GB de memoria se quedan cortos; ahí yo miraría una placa de la clase Jetson Orin, como la Orin Nano Super de 8 GB.

En conclusión, todos estos dispositivos de computación de IA dependen de Linux (que es esencial para MLOps), y cada uno tiene sus particularidades. La Raspberry Pi es adecuada para el desarrollo de software, mientras que la Jetson Nano es crucial para la programación de IA y para MLOps en despliegues intensivos. Estos dos mundos convergen poco a poco en usabilidad y portabilidad, mientras la nube sigue innovando.

Espero que hayas disfrutado este post. ¡Hasta la próxima!

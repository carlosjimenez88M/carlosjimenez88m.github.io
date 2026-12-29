---
author: Carlos Daniel Jiménez
date: 2026-04-05
lastmod: 2026-12-29
editorialNote:
  date: "22 de diciembre de 2026"
  text: "Las cifras de Midjourney con TPU ahora se atribuyen a reportes de prensa en lugar de presentarse como hechos, se eliminaron los detalles que no se pudieron rastrear hasta una fuente primaria, y la afirmación sobre el precio de la H100 ahora cita sus fuentes y menciona el repunte de 2026."
title: "Cómo elegir hardware para inferencia de IA: CPU, GPU, TPU o edge"
draft: false
description: "Un análisis técnico de las ventajas y los costos de CPU, GPU, TPU y hardware de Edge AI para cargas de entrenamiento e inferencia, con datos de costos reales y una mirada a fondo a la Raspberry Pi 5 + Hailo-10H."
categories: ["Engineering", "LLMOps"]
tags: ["cpu", "gpu", "tpu", "edge-ai", "inference", "deep-learning", "nvidia", "hardware", "raspberry-pi", "gcp", "hailo", "edge-computing"]
readerGuide:
  summary: "Entrenar un modelo y servirlo imponen restricciones distintas. Este panorama compara CPU, GPU, TPU y dispositivos edge según su memoria, latencia, throughput y costo de operación."
  scope: "Un panorama de arquitectura con fecha. Antes de comprar, hay que verificar las capacidades del hardware, las afirmaciones de los fabricantes y los precios vigentes, y medir con tu propia carga de trabajo."
---

CPU · GPU · TPU · Edge Computing

*El problema no es que la IA sea cara. Es que durante años la gente pagó por entrenar modelos como si ese fuera el costo principal, cuando el costo real, el que nunca se detiene, es servir cada respuesta.*

## TL;DR

- La inferencia puede terminar costando mucho más que el entrenamiento: una estimación para GPT-4 la sitúa en unas **15 veces** el costo de entrenarlo (la fuente está más abajo). Optimizar el entrenamiento e ignorar la inferencia es optimizar el problema equivocado.
- **CPU (Intel Xeon AMX)**: la elección correcta cuando el modelo vive junto a los datos. La latencia de red anula cualquier ganancia de cómputo que obtengas al pasar a un clúster de GPU.
- **GPU de NVIDIA (Blackwell/Hopper + TensorRT-LLM)**: sigue siendo la opción por defecto para investigación y producción heterogénea. CUDA es un foso de 20 años. No te amarres a precios de pico.
- **Google TPU v6/v7**: la respuesta correcta para inferencia predecible y de alto volumen. Según se reportó, Midjourney redujo su factura mensual de inferencia en cerca de dos tercios al pasar a TPU (la empresa no ha confirmado las cifras; ver más abajo). La barrera para migrar desde CUDA es más baja que antes.
- **Edge AI**: los límites los pone la termodinámica, no los algoritmos. En una Pi 5, el Hailo-10H empieza a responder antes (320 ms de TTFT frente a 2.039 ms en la CPU, según la medición del propio fabricante), pero no escribe más rápido el resto de la respuesta: ese ritmo lo marca el ancho de banda de memoria.
- El hardware correcto no es el más potente. Es el que ajusta la topología del problema a la arquitectura del silicio sin desperdiciar energía ni presupuesto.

---

## Introducción

En 2023, Nvidia publicó un artículo titulado [What Is AI Computing?](https://blogs.nvidia.com/blog/what-is-ai-computing/), centrado en el manejo de cálculos intensivos, útil sobre todo para el diseño de embeddings y los procesos de optimización en Machine Learning, y en avanzar hacia la aceleración por hardware para encontrar patrones en cantidades inmensas de datos y así actualizar los supuestos de los modelos de ML o de IA. Todo esto suele ejecutarse en GPU.

Quedémonos con la GPU como vehículo de la aceleración de cómputo. En el contexto del Deep Learning esto importa sobre todo cuando las arquitecturas de los modelos son complejas (y difíciles de mover si trabajas con TF), principalmente porque se apoyan en ecuaciones de álgebra lineal, que dictan cómo se procesa la información de forma jerárquica. La entropía cobra entonces un significado especial para quienes estudian el comportamiento de la varianza en los modelos, algo genuinamente interesante desde el punto de vista científico. La idea es esta: con mayores volúmenes de datos y de cómputo, una varianza que antes aparecía distorsionada puede llegar a interpretarse correctamente cuando se normaliza sobre una nueva ola de datos de la misma fuente. Eso es lo que hace del data drift una disciplina que vale la pena dominar.

Con esto queda preparado el terreno para hablar de desarrollo de software acelerado, es decir, procesos matemáticos más rápidos, mediante hardware especializado: las TPU, las CPU (en ciertos casos, que explicaré más adelante) y la GPU clásica.

## I. El problema que nadie quiso ver

La industria le construyó templos al entrenamiento. Clústeres de GPU, papers sobre escalamiento, récords de benchmarks. Pero el entrenamiento es un evento: ocurre, termina y el capital invertido queda fijo. La inferencia, en cambio, **nunca termina: puede usarse indefinidamente**. Escala con cada usuario, cada token, cada prompt enviado a las tres de la mañana.

Una estimación de Barclays Research, [reportada por Primitiva](https://primitiva.substack.com/p/all-you-need-to-know-about-inference), da una idea de la escala: entrenar GPT-4 costó unos 150 millones de dólares, y se proyectaba que su factura acumulada de inferencia llegaría a 2.300 millones de dólares a finales de 2024, unas **15 veces** más. Es una sola estimación para un solo modelo de uso muy intenso, y la proporción depende de cuánto se use el tuyo. Pero es la ecuación que determina si un proyecto de IA es financieramente viable.

| | **~15×** inferencia frente a entrenamiento en GPT-4, en costo acumulado (estimación de Barclays) · *El «iceberg oculto»: el entrenamiento es solo la punta visible* | |
| --- | --- | --- |

Por eso el diseño de centros de datos ha pasado de ser una disciplina de cómputo a una de *termodinámica y finanzas*. Elegir entre CPU, GPU, TPU o acelerador edge no es ante todo una decisión técnica, sino presupuestaria. Una arquitectura mal elegida no solo es lenta: es ruinosa.

## II. La CPU: modesta pero indispensable

Decir que las CPU «volvieron» a la IA es inexacto. Nunca se fueron. Lo que cambió es que el argumento para usarlas en inferencia dejó de ser pragmático y pasó a ser matemáticamente sólido.

### Advanced Matrix Extensions (AMX): el cambio real

Los procesadores Intel Xeon de sexta generación, Granite Rapids, integran las **Advanced Matrix Extensions (AMX)** directamente en cada núcleo. A diferencia de AVX-512, que opera sobre vectores unidimensionales, AMX implementa un motor de multiplicación de matrices bidimensional dentro del propio núcleo. El resultado práctico: en MLPerf Inference v6.0, un servidor Lenovo con dos procesadores Xeon 6787P y sin GPU sirvió Llama 3.1 8B a [unos 282 tokens por segundo](https://lenovopress.lenovo.com/lp2414-sr650-v4-scalable-enterprise-ai-performance-in-mlperf-60) en el escenario Server. Eso cubre un tráfico modesto; no reemplaza un clúster de GPU.

El cuello de botella histórico no era el cómputo sino la memoria. Los sistemas Granite Rapids con módulos MRDIMM a 8.800 MT/s e interconexiones UPI 2.0 a 24 GT/s alivian ese problema, aunque no alcanzan el ancho de banda de la HBM de una GPU. PyTorch 2.6 agrega soporte nativo de Float16 para x86, con lo que reduce a la mitad el consumo de memoria durante la inferencia y acelera la ejecución mediante **torch.compile** + el backend Inductor, sin reescribir código.

### Cuándo tiene sentido una CPU

| | **Regla práctica**: *Si el modelo vive junto a los datos (base de datos, ERP, sistema de registros), moverlo a un clúster de GPU introduce una latencia de red que destruye cualquier ganancia de cómputo. Gana procesar en el mismo socket.* |
| --- | --- |

En cargas esporádicas, la GPU pasa la mayor parte del tiempo ociosa mientras el reloj de facturación corre: Cast AI midió una [utilización promedio de GPU del 5 %](https://cast.ai/reports/kubernetes-optimization-report/) en los clústeres de Kubernetes que analizó. Una CPU que ya pagas para ejecutar el resto de la aplicación no tiene ese problema. El argumento del TCO es directo: si no puedes saturar la GPU, no hay justificación para alquilarla.

## III. La GPU: el foso de software que nadie ha cruzado

El verdadero poder de NVIDIA no está en sus transistores. Está en veinte años de CUDA, un ecosistema de compiladores, bibliotecas y documentación que ningún competidor ha replicado en profundidad. Cambiar de GPU es cambiar de hardware. Escapar de CUDA es cambiar de cultura de ingeniería.

### Blackwell: los números y lo que significan

El chip B200, tal como se vende en servidores HGX, opera con 180 GB de HBM3e (NVIDIA anunció 192 GB) y 7,7 TB/s de ancho de banda de memoria, y alcanza 4.500 TFLOPS en FP8 denso, algo más del doble que la H200. El rack completo GB200 NVL72 agrupa 72 aceleradores que funcionan como una sola entidad. El precio de entrada: densidades de potencia tan extremas que la **refrigeración líquida directa** es un requisito mínimo, no una opción. Los centros de datos construidos para refrigeración por aire se están volviendo físicamente obsoletos.

**GPU para centros de datos: estado actual (2026)**

| **Chip** | **VRAM** | **Ancho de banda** | **TFLOPS, FP8 denso** | **Diferenciador** |
| --- | --- | --- | --- | --- |
| **[NVIDIA B200](https://lenovopress.lenovo.com/lp2226-thinksystem-nvidia-b200-180gb-1000w-gpu) (Blackwell)** | 180 GB HBM3e | 7,7 TB/s | 4.500 | Máxima flexibilidad, CUDA |
| **[NVIDIA H200](https://www.nvidia.com/en-us/data-center/h200/) (Hopper)** | 141 GB HBM3e | 4,8 TB/s | ~1.979 | Clústeres ya establecidos |
| **[NVIDIA H100](https://www.nvidia.com/en-us/data-center/h100/) (referencia)** | 80 GB HBM3 | 3,35 TB/s | ~1.979 | Mercado secundario activo |

Las páginas de NVIDIA suelen mostrar la cifra con sparsity, que es el doble (3.958 para la H100 y la H200). La H100 y la H200 comparten el mismo cómputo; lo que cambia entre ellas es la memoria, y eso es lo que más nota la inferencia con modelos grandes.

### El problema que los benchmarks no muestran

Las GPU se diseñaron para el entrenamiento: topologías dinámicas, grafos de cómputo cambiantes, flexibilidad total. En inferencia determinista a gran escala, esa flexibilidad se convierte en sobrecarga. **Ramificación dinámica, copias redundantes entre host y dispositivo por PCIe, eficiencia energética medida en «tokens por vatio»**: aquí la GPU pierde terreno frente al hardware especializado.

| | **Volatilidad económica: un caso real** · *Los precios de alquiler de la H100 cayeron entre un 56 % y un 75 %: de unos 8 dólares por hora en el pico a entre 2 y 3,50 dólares por hora, aproximadamente ([Introl](https://introl.com/blog/gpu-cloud-price-collapse-h100-64-percent-drop-2025), [Latent Space](https://latent.space/p/gpu-bubble)). Las tarifas repuntaron en parte a finales de 2025 y comienzos de 2026. Las empresas atadas a contratos largos firmados en el pico pagaron muy por encima de las tarifas de mercado posteriores.* |
| --- | --- |

### TensorRT-LLM y PagedAttention: los verdaderos diferenciadores

TensorRT fusiona capas de la red, aplica autotuning de kernels y calibra formatos de baja precisión (INT8, FP4) con una degradación mínima de la exactitud. Triton Inference Server separa las fases de prefill y decode, una optimización de arquitectura que cambia de raíz la ecuación de latencia bajo carga alta. PagedAttention elimina la fragmentación de la KV-cache. No son detalles de implementación: son la razón por la que la GPU sigue siendo la elección por defecto en investigación y en entornos de producción heterogéneos.

## IV. TPU: cuando la inferencia masiva cambia la aritmética

Google construyó las TPU para sus propios sistemas (búsqueda, recomendación, traducción), porque en ese contexto la inferencia nunca se detiene. El diseño surgió de una necesidad operativa, no de un ejercicio académico. Esa diferencia de origen explica por qué las TPU son estructuralmente distintas de las GPU y por qué esa distinción importa.

### El arreglo sistólico: una arquitectura honesta

Las TPU reemplazaron las unidades de control genéricas por **arreglos sistólicos**: mallas de unidades aritmético-lógicas por las que los datos fluyen de forma sincronizada y que calculan productos punto sin acceder a la memoria en cada operación. El resultado es una eficiencia energética por operación que las GPU de propósito general no pueden igualar con cargas de inferencia continuas.

La generación Trillium (TPU v6) agrega **SparseCore v3**: aceleradores dedicados exclusivamente a las tablas de embeddings, que dominan los sistemas RAG y las cargas de recomendación. Una ventaja de 2x a 3x sobre el hardware genérico en esas tareas específicas. La TPU v7 (Ironwood) escala hasta pods de **9.216 chips** interconectados por fibra óptica con conmutación dinámica de circuitos, que redirige el tráfico en milisegundos cuando fallan nodos.

### Midjourney: un caso reportado

Es fácil construir argumentos de TCO con supuestos convenientes. La migración de Midjourney es el ejemplo real más citado, pero sus números vienen de reportes de prensa, no de Midjourney ni de Google.

| | **~65 %** de ahorro mensual reportado: migración a TPU v6e (Midjourney, 2025) · *Reportado: de unos 2,1 millones de dólares a menos de 700.000 dólares al mes. La empresa no lo ha confirmado.* | |
| --- | --- | --- |

Según información atribuida primero a [The Information](https://www.theinformation.com/articles/midjourney-profitable-chasing-hardware-dreams-can-survive-google) y repetida por fuentes secundarias como [36Kr](https://eu.36kr.com/en/p/3826038055932547), Midjourney trasladó su clúster principal de inferencia de GPU de NVIDIA a TPU v6e en 2025, y el gasto mensual en inferencia bajó de unos 2,1 millones de dólares a menos de 700.000 dólares. Las fuentes secundarias agregan otros detalles (una recuperación de la inversión en 11 días, ninguna interrupción para los usuarios, una mejora de 4,7× en precio-rendimiento) que no pude rastrear hasta una fuente primaria, así que no me apoyo en ellos. Toma todas estas cifras como reportadas, no como verificadas.

Lo que demuestra este caso no es que las TPU siempre ganen. Es que depender de un solo proveedor de GPU puede salir caro, y que la alternativa es viable técnica y comercialmente.

### JAX y PyTorch/XLA: la barrera de migración ya no existe

La duda histórica frente a las TPU era el código CUDA heredado. En 2026, ese muro ha caído. **JAX sobre XLA** opera con «análisis del programa completo»: el compilador inspecciona toda la red antes de ejecutarla, fusiona cientos de operaciones en superoperadores y elimina transferencias de datos redundantes. Con primitivas como *pmap* o *shard_map*, el código escrito para un chip escala a miles sin rehacer la ingeniería.

Para quienes prefieren no abandonar PyTorch, **PyTorch/XLA 2.6** permite orquestar TPU con cambios mínimos. El nuevo operador *scan* (inspirado en *jax.lax.scan*) elimina los tiempos de compilación desproporcionados que causan los bucles de decode en modelos grandes. Torchax y vLLM completan el puente. El argumento «no podemos migrar por el código» ya no es cierto en la mayoría de los casos.

## V. Edge AI: el límite es la física, no el algoritmo

Mientras la industria construye centros de datos del tamaño de ciudades pequeñas, hay aplicaciones en las que depender de la nube es un error de diseño. Un vehículo autónomo cuyo frenado depende de la latencia de la red no es un sistema de IA: es un sistema de apuestas. Robótica quirúrgica, inspección industrial en entornos sin conectividad, vigilancia perimetral que no puede sacar datos de su sitio: todo eso exige cómputo local.

El campo ha madurado y ya no intenta comprimir LLM de cien mil millones de parámetros en dispositivos en miniatura. El consenso actual gira alrededor de **SLM y VLM especializados**, diseñados para operar con presupuestos de potencia que van de unos pocos vatios a unas pocas decenas de vatios.

### El muro que no es software

Los límites del edge no los impone una incapacidad algorítmica. Los impone la termodinámica. Un dron de inspección funciona con batería: cada vatio extra de cómputo reduce el tiempo de misión. Un chasis sin ventilador acumula calor bajo carga sostenida y entra en thermal throttling: caen los FPS y se incumplen los SLA de latencia. No hay parche de software para la segunda ley de la termodinámica.

Las respuestas técnicas de la industria merecen atención: **DVFS (Dynamic Voltage and Frequency Scaling)** combinado con **redes de salida temprana (early exit)**, en las que el modelo detiene el cómputo en capas poco profundas si la confianza supera un umbral y apaga de inmediato el acelerador. La **arquitectura IMX500 de Sony** va más lejos: calcula directamente en el plano focal del sensor y elimina la transferencia de fotogramas sin procesar entre la cámara y el procesador. Alcanza la mayor densidad de cómputo posible porque quita el bus más lento del sistema.

### El ecosistema de aceleradores: una selección quirúrgica

**Aceleradores edge: comparación práctica (2026)**

| **Plataforma** | **Rendimiento** | **Consumo típico** | **Caso de uso honesto** |
| --- | --- | --- | --- |
| **NVIDIA Jetson AGX Orin** | 275 TOPS | 15–60 W | Robótica industrial, fusión de sensores, cuando CUDA es un requisito firme |
| **Axelera Metis M.2 Max** | Hasta 214 TOPS | 5–11 W (configurable) | Varias cámaras de alta resolución, VLM, IoT visual a escala |
| **NVIDIA Jetson Orin Nano** | 40–67 TOPS | 7–25 W | Drones, cámaras autónomas, herencia CUDA en formato pequeño |
| **SiMa.ai MLSoC** | 50 TOPS | 10–15 W | Edge industrial donde cada miliamperio cuenta |
| **Hailo-10H** | 40 TOPS (INT4) | 2,5 W típico, 8 W TDP | SLM locales, prefill rápido, IA generativa privada |
| **Hailo-8 / 8L** | 26 / 13 TOPS | 2,5 / 1,5 W típico | Visión siempre activa, cámaras inteligentes de bajo costo |

El Jetson AGX Orin es el procesador adecuado para aplicaciones en las que la herencia CUDA no es negociable y el presupuesto de energía permite 60 W. **SiMa.ai** se destaca en energía por inferencia: en MLPerf Inference v3.0, ResNet-50 Single Stream, usó [15,29 mJ frente a 22,19 mJ del AGX Orin](https://sima.ai/blog/sima-ai-wins-mlperf-closed-edge-resnet50-benchmark-against-industry-ml-leader/). **Hailo-10H** puede ejecutar un modelo de lenguaje pequeño completo en el chip, pero su ventaja más clara es la fase de prefill, donde el cómputo es denso y predecible, el punto fuerte del ASIC.

## VI. Raspberry Pi 5 + Hailo-10H: potencia real con un cuello de botella real

La Raspberry Pi 5 hizo algo importante en términos de arquitectura que sus predecesoras no podían hacer: expuso un bus PCIe nativo al exterior. Eso la cambió de categoría. No es solo una placa educativa: es una plataforma embebida con una interconexión directa a hardware especializado, sin el cuello de botella del puente USB.

En el primer trimestre de 2026, Raspberry Pi lanzó la **AI HAT+ 2**: una placa de expansión que acopla el chip Hailo-10H a la Pi, entrega 40 TOPS en formato INT4 y, esto es crucial, trae **8 GB de memoria LPDDR4X propia en la placa**. La memoria dedicada es lo que hace posibles aquí los modelos de lenguaje: los pesos del modelo y su KV-cache se quedan en la HAT, sin quitarle RAM a la Pi ni competir por ella con la CPU.

### El cuello de botella que 40 TOPS no pueden esconder

Aquí es donde importa la honestidad técnica. La Raspberry Pi 5 tiene dos caminos PCIe:

**Bus 0002 (x4):** cuatro carriles hacia el south bridge RP1, reservados para USB 3.0, Gigabit Ethernet y GPIO. No está disponible para periféricos externos.

**Bus 0001 (x1):** el único camino disponible para el conector FFC externo y, por lo tanto, para la HAT. Oficialmente es PCIe Gen 2.0 x1; Raspberry Pi no certifica la Pi 5 para Gen 3.0, aunque la AI HAT+ 2 funciona a esa velocidad.

| | **~1 GB/s** máximo teórico entre la Raspberry Pi 5 y el Hailo-10H · *PCIe Gen 3.0 x1 · 8,0 GT/s · en cada dirección* | |
| --- | --- | --- |

Ese enlace importa cuando cargas un modelo o mueves imágenes y video. Pero no es lo que limita la generación de texto, porque los pesos y la KV-cache ya están en la HAT y por el bus solo cruzan los tokens. El límite es el **ancho de banda de memoria**: para escribir cada token, el chip tiene que leer prácticamente todos los pesos del modelo, y la LPDDR4X de la HAT da unos 17 GB/s, parecido a la RAM de la propia Pi. Ahí los 40 TOPS no ayudan. El cuello de botella es la memoria, no la aritmética.

| | **Nota técnica**: *La AI HAT+ 2 aplica Gen 3.0 automáticamente, así que no necesitas `dtparam=pciex1_gen=3` en config.txt. El driver y el runtime HailoRT vienen en el paquete `hailo-h10-all` (instala también `dkms`), que no puede coexistir con `hailo-all`, el paquete de las placas Hailo-8 ([documentación oficial](https://www.raspberrypi.com/documentation/computers/ai.html)).* |
| --- | --- |

### Dónde funciona y dónde no

La combinación Pi 5 + Hailo-10H funciona bien para el **prefill en bloque**: procesar el contexto de entrada, embeddings de texto o audio, detección visual. Son operaciones densas y predecibles que el chip puede absorber internamente. En el benchmark de la propia Hailo, [publicado por Raspberry Pi](https://www.raspberrypi.com/news/when-and-why-you-might-need-the-raspberry-pi-ai-hat-plus-2/), el *Time to First Token* (TTFT) de Qwen2.5-1.5B a 4 bits baja de **2.039 ms** (solo CPU con llama.cpp) a **320 ms** en el Hailo-10H. Es la cifra del fabricante, no una medición independiente.

Donde **no** gana es al escribir el resto de la respuesta. Un estudio independiente, [Edge-LLM-Bench](https://dl.acm.org/doi/pdf/10.1145/3812836.3814998), midió 7,8 tokens por segundo para Qwen2-1.5B en el Hailo-10H frente a 12,7 en la CPU de la Pi 5. A cambio, el Hailo usó menos energía por token (660 mJ frente a 1.101 mJ) y dejó la CPU libre para otro trabajo. **Por eso la HAT conviene para prompts largos con respuestas cortas, o para una Pi que tiene otras cosas que hacer mientras el modelo escribe.** Si solo quieres que el texto salga más rápido, la CPU puede bastar.

**TTFT reportado por Hailo: solo CPU frente a Hailo-10H (Qwen2.5-1.5B, 96 tokens de contexto)**

| **Configuración** | **TTFT (ms)** | **Diferencia** |
| --- | --- | --- |
| **llama.cpp en CPU (solo Raspberry Pi 5)** | 2.039 ms | Baseline |
| **Hailo-10H (memoria LPDDR4X dedicada)** | 320 ms | −84 % · 6,4× más rápido |

### Casos de uso industriales que funcionan hoy

Estos dos productos usan el Hailo-8, el chip de visión de la misma familia, dentro de su propio hardware y no en una Raspberry Pi. Muestran lo que este tipo de acelerador hace bien:

**Husqvarna Automower**: los robots cortacésped 430X y 450X NERA [usan un Hailo-8](https://hailo.ai/resources/industries/robotics/smarter-autonomy-at-the-edge-husqvarna-automower-with-hailo-8/) para procesar la visión en la propia máquina.

**Cámaras industriales de B&R**: sus cámaras inteligentes [usan un Hailo-8](https://www.br-automation.com/en/about-us/press-room/ai-enhanced-machine-vision-09-11-2022/) para ejecutar deep learning dentro de la cámara, por ejemplo para leer texto en productos.

### Lo que tendría que resolver la Raspberry Pi 6

Dos cambios serían los que más ayudarían en el próximo ciclo: memoria más rápida y en mayor cantidad (32 GB), y una ranura M.2 con más carriles PCIe. El primero es el que aceleraría la generación de texto; el segundo acortaría la carga de los modelos y ayudaría con el video. Sin ellos, la HAT+ 2 seguirá siendo una herramienta útil con un techo estructural claro.

## VII. Conclusiones sin eufemismos

Hay cuatro preguntas que determinan la selección de hardware, y solo una de ellas es técnica:

**1. ¿El modelo vive junto a los datos?** CPU con AMX. El costo de mover datos por la red supera cualquier ventaja del cómputo especializado.

**2. ¿Se necesita máxima flexibilidad para investigación activa o producción heterogénea?** GPU de NVIDIA, con TensorRT-LLM y vLLM. El ecosistema CUDA es un monopolio de facto, y en muchos contextos es el recurso adecuado. Eso sí, no te comprometas a precios de pico.

**3. ¿El producto es inferencia a gran escala, predecible y de alto volumen?** TPU. La migración reportada de Midjourney sugiere que el cambio puede rendir frutos, pero mide tu propia carga de trabajo antes de comprometerte.

**4. ¿El cómputo tiene que ocurrir en el dispositivo, sin nube y con restricciones de energía?** Edge AI con el acelerador apropiado. Pi 5 + Hailo-10H para proyectos de bajo costo con un presupuesto de unos pocos vatios. Jetson AGX Orin cuando CUDA es un requisito firme y el presupuesto de energía permite 60 W.

Lo que la industria aprendió en 2026, y debió aprender antes, es que el hardware correcto no es el más potente. Es el que ajusta la topología del problema a la arquitectura del silicio sin desperdiciar energía ni presupuesto en capacidades que nunca se usarán. La IA ubicua no vendrá de centros de datos más grandes. Vendrá de hardware más honesto.

## Referencia rápida: árbol de decisión de hardware

**Guía de selección por perfil de carga de trabajo**

| **Si tu caso es…** | **Elección principal** | **Razón principal** |
| --- | --- | --- |
| Inferencia junto a una base de datos o un ERP | CPU + AMX (Xeon 6) | Evita la latencia de red, menor TCO sin GPU ociosa |
| Investigación, modelos cambiantes, CUDA heredado | GPU NVIDIA (Blackwell/Hopper) | Máxima flexibilidad, ecosistema TensorRT maduro |
| Inferencia masiva, alto volumen, batch predecible | Google TPU v6/v7 | Puede bajar el costo por solicitud a escala; mídelo con tu propia carga de trabajo |
| Visión en el edge, robótica pesada, CUDA obligatorio | NVIDIA Jetson AGX Orin | 275 TOPS, ecosistema JetPack completo |
| Edge industrial eficiente, 10–15 W | SiMa.ai MLSoC | Baja energía por inferencia en visión (MLPerf v3.0) |
| SLM local, privacidad, prefill rápido, bajo costo | Raspberry Pi 5 + Hailo-10H | 320 ms de TTFT (reportado por Hailo), 8 GB de memoria dedicada, 0 dólares en la nube |

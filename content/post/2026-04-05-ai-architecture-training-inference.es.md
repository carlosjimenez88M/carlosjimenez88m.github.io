---
author: Carlos Daniel Jiménez
date: 2026-04-05
lastmod: 2027-01-01
editorialNote:
  date: "1 de enero de 2027"
  text: "Se agregaron otros dos estudios sobre el acelerador de la Raspberry Pi, y uno contradice el primer ejemplo del ensayo. El 22 de diciembre de 2026, las cifras de Midjourney se atribuyeron a la prensa, se quitaron los detalles sin fuente primaria y los precios de la H100 recibieron sus fuentes."
title: "CPU, GPU, TPU o edge: cuando la IA escribe, suele mandar la memoria"
draft: false
description: "En una Raspberry Pi 5, un acelerador de 40 TOPS escribió más despacio que la CPU en un estudio independiente y más rápido en otro. Cómo comparar chips si el límite es la memoria."
categories: ["Engineering", "LLMOps"]
tags: ["cpu", "gpu", "tpu", "edge-ai", "inference", "deep-learning", "nvidia", "hardware", "raspberry-pi", "gcp", "hailo", "edge-computing"]
images: ["/img/social/inference-hardware.png"]
socialImageAlt: "CPU, GPU, TPU o edge: cuando la IA escribe, suele mandar la memoria"
readerGuide:
  summary: "Un acelerador puede calcular mucho más que la CPU y aun así escribir más despacio, porque al generar texto el límite suele ponerlo la memoria. Este recorrido por CPU, GPU, TPU y dispositivos edge mira en qué se le van el tiempo y el dinero a cada uno."
  scope: "Publicado en abril de 2026 y revisado en enero de 2027, con datos de fabricantes, prensa y estudios. Antes de comprar, verifica los precios y las fichas técnicas, y mide tu propia carga de trabajo. Todas las mediciones son de otros."
---

Una Raspberry Pi 5 con un acelerador Hailo-10H encima dispone de 40 TOPS, cuarenta billones de operaciones por segundo, para correr un modelo de lenguaje pequeño. En la prueba del fabricante, con Qwen2.5-1.5B, el primer token (una palabra o un pedazo de palabra) llega en 320 milisegundos; la CPU de la placa, sola, tarda 2.039. Uno esperaría que el resto de la respuesta saliera con la misma prisa. Pero [un estudio independiente](https://dl.acm.org/doi/pdf/10.1145/3812836.3814998) puso a escribir a un modelo hermano, Qwen2-1.5B, y encontró lo contrario: 7,8 tokens por segundo en el acelerador y 12,7 en la CPU.

Las dos cosas pueden ser ciertas a la vez. Son pruebas distintas, y cada una cronometra un momento del trabajo: la primera, cuánto tarda en empezar la respuesta; la segunda, a qué ritmo sale. En una placa tan pequeña se ve bien en qué se le va el tiempo al modelo, y eso es lo que hay que saber antes de elegir entre un rack de NVIDIA, un pod de Google y el servidor que ya tienes.

## <span id="el-acelerador-empieza-antes-y-escribe-más-despacio"></span>El acelerador empieza antes y, en un estudio, escribe más despacio

Un modelo de lenguaje responde en dos tiempos. Primero lee el prompt, una fase que se llama *prefill* y en la que puede procesar muchos tokens en paralelo: es cálculo denso y predecible, justo lo que un acelerador sabe hacer. Después escribe (el *decode*), y ahí avanza de token en token, porque cada uno depende del anterior y para producirlo hay que pasar por casi todos los pesos del modelo. Imagina a un copista de mano velocísima que, antes de anotar cada palabra, tiene que repasar un libro entero. A partir de cierto punto, lo que lo frena es cuánto tarda en pasar las páginas.

En la Raspberry Pi, las páginas pasan a la velocidad de la memoria. La placa que trae el Hailo, la AI HAT+ 2, llegó en el primer trimestre de 2026 con 40 TOPS en INT4 y 8 GB de LPDDR4X propia, donde se quedan los pesos y la KV-cache (lo que el modelo guarda del texto que lleva) sin quitarle RAM a la Pi. Esa memoria entrega, como máximo teórico, unos 17 GB/s, parecido a la RAM de la propia Pi. El estudio hace la cuenta: un modelo de 1.500 millones de parámetros a 4 bits pesa unos 0,75 GB, y si hay que leerlo completo para cada token, a esa velocidad salen como mucho unos 22 por segundo. Con más TOPS, el techo sería el mismo.

| **Qué se mide** | **CPU de la Pi 5** | **Hailo-10H** | **Quién lo midió** |
| --- | ---: | ---: | --- |
| Primer token (TTFT), Qwen2.5-1.5B a 4 bits, 96 tokens de contexto | 2.039 ms | 320 ms (−84 %) | [Hailo, publicado por Raspberry Pi](https://www.raspberrypi.com/news/when-and-why-you-might-need-the-raspberry-pi-ai-hat-plus-2/) |
| Escritura, Qwen2-1.5B | 12,7 tokens/s | 7,8 tokens/s | [Edge-LLM-Bench](https://dl.acm.org/doi/pdf/10.1145/3812836.3814998) |
| Energía del sistema por token, promedio de los modelos probados | 1.101 mJ | 660 mJ | Edge-LLM-Bench |

La primera fila es la medición del fabricante contra llama.cpp en la CPU, y ahí el Hailo llega al primer token 6,4 veces más rápido. El estudio no pudo confirmarla, porque el servidor de Hailo acumula la respuesta antes de entregarla y no deja ver cuándo salió el primer token. Las otras dos filas sí son suyas. Al escribir, la CPU fue más rápida en los cuatro modelos de 1.500 millones de parámetros que probaron; con uno de 1.000 millones no hubo una diferencia clara.

Otro estudio encontró lo contrario. [Renney y colaboradores](https://arxiv.org/html/2604.24785) midieron entre 1,5 y 6,3 tokens por segundo en el Hailo con modelos de 1.500 millones de parámetros, y cerca de 0,3 en la CPU. Dividen por el tiempo total, espera incluida, pero la espera no explica una CPU unas cuarenta veces más lenta que la del primer estudio, y el artículo no lo explica. [Un tercero](https://arxiv.org/html/2603.23640v1) no probó la CPU y obtuvo 6,9 en el Hailo con Qwen2.5-1.5B. El Hailo llega a 7,8, 6,3 y 6,9 tokens por segundo en los tres; lo que decide quién gana es la cifra de la CPU, que cambia mucho de un montaje a otro. En tu placa, mide las dos cosas.

Las dos velocidades quedan por debajo del techo. Ese techo ayuda a entender que los 40 TOPS no se noten al escribir, pero no dice por qué el Hailo va además detrás de la CPU. Los autores apuntan al costo de pasar datos entre la Pi y la placa, que no midieron por separado. El tercer estudio se lo atribuye, en cambio, a la memoria de la placa, y dice que el enlace no parece ser el límite. Ninguno de los dos aisló la causa.

Esos datos viajan por un solo carril. La Raspberry Pi 5 expuso hacia afuera un bus PCIe nativo, algo que la Pi 4 no hacía, y con él habla directamente con hardware especializado sin pasar por el puente USB. Por dentro tiene dos caminos. Uno de cuatro carriles, el dominio PCI 0002, va al chip RP1, del que cuelgan USB 3.0, Gigabit Ethernet y GPIO; el otro, el 0001, tiene un solo carril y llega al conector externo y a la HAT. Oficialmente es PCIe Gen 2.0. Raspberry Pi no certifica la Pi 5 para Gen 3.0, aunque la AI HAT+ 2 activa esa velocidad, 8,0 GT/s, con un máximo teórico de alrededor de 1 GB/s en cada dirección. El carril se nota cuando cargas un modelo o mueves imágenes y video. Al escribir debería pesar mucho menos, porque los pesos ya están en la HAT y no tienen que cruzarlo por cada token. Eso es un razonamiento a partir del diseño, y concuerda mejor con el tercer estudio que con el primero.

Por eso la HAT tiene sentido cuando el prompt es largo y la respuesta corta, o cuando la Pi tiene otras cosas que hacer mientras el modelo escribe: le deja la CPU libre y, en promedio, gasta bastante menos energía por token. También es candidata para embeddings de texto o audio (convertirlos en números que se puedan comparar) y para detección visual, que son cálculo denso, aunque ninguna de estas pruebas los midió. Si lo único que quieres es que el texto salga más rápido, prueba primero la CPU.

En la próxima Raspberry Pi, lo que más ayudaría es la memoria: más cantidad (32 GB) y, sobre todo, más velocidad, que es lo que aceleraría la escritura cuando el modelo corre en la CPU. Una ranura M.2 con más carriles PCIe podría acortar la carga de los modelos y dejarle más ancho de banda al video. A la HAT, en cambio, esa RAM no le cambiaría el techo, porque trabaja con la suya.

> **Nota de instalación.** La AI HAT+ 2 activa Gen 3.0 por su cuenta, de modo que no necesitas `dtparam=pciex1_gen=3` en `config.txt`. El driver y el runtime HailoRT vienen en el paquete `hailo-h10-all` (instala antes `dkms`), que no puede coexistir con `hailo-all`, el de las placas Hailo-8 ([documentación oficial](https://www.raspberrypi.com/documentation/computers/ai.html)).

## La H100 y la H200 calculan lo mismo

En un centro de datos pasa algo parecido, con más ceros. En 2023, Nvidia publicó [What Is AI Computing?](https://blogs.nvidia.com/blog/what-is-ai-computing/), donde cuenta cómo la GPU se volvió el motor de la IA. Un modelo es una pila de capas de álgebra lineal, y dentro de cada capa las multiplicaciones pueden hacerse en paralelo, así que es natural pensar que la mejor GPU es la que más multiplica. Para servir un modelo grande hay que mirar también la memoria:

| **Chip** | **VRAM** | **Ancho de banda** | **TFLOPS, FP8 denso** | **Diferenciador** |
| --- | --- | --- | --- | --- |
| **[NVIDIA B200](https://lenovopress.lenovo.com/lp2226-thinksystem-nvidia-b200-180gb-1000w-gpu) (Blackwell)** | 180 GB HBM3e | 7,7 TB/s | 4.500 | Máxima flexibilidad, CUDA |
| **[NVIDIA H200](https://www.nvidia.com/en-us/data-center/h200/) (Hopper)** | 141 GB HBM3e | 4,8 TB/s | ~1.979 | Clústeres ya establecidos |
| **[NVIDIA H100](https://www.nvidia.com/en-us/data-center/h100/) (referencia)** | 80 GB HBM3 | 3,35 TB/s | ~1.979 | Mercado secundario activo |

La cifra de FP8 es la densa. Las páginas de NVIDIA suelen mostrar la que aprovecha *sparsity*, que es el doble (3.958 para la H100 y la H200). Con cualquiera de las dos, las tarjetas empatan. Lo que las separa es la memoria, que pasa de 80 a 141 GB y de 3,35 a 4,8 TB/s, y es lo que más nota la inferencia con modelos grandes, por la misma razón que en la Raspberry Pi.

La HBM es memoria apilada junto al chip, mucho más rápida que la RAM común de un servidor. La B200 pasa del doble de la H200 en FP8 densa y trae 180 GB de HBM3e tal como se vende en servidores HGX (NVIDIA anunció 192 GB). En el rack completo, el GB200 NVL72, 72 aceleradores funcionan como uno solo y concentran tanta potencia que la refrigeración líquida directa es un requisito mínimo. Un centro de datos pensado para enfriarse con aire tiene que adaptarse antes de recibirlo.

## Servir el modelo es la factura que no termina

Entrenar un modelo cuesta mucho, pero se paga una vez. Servirlo cuesta cada vez que alguien lo usa, también a las tres de la mañana, y si el hardware se alquila por hora, cuesta incluso cuando no lo usa nadie.

Una estimación de Barclays Research, [reportada por Primitiva](https://primitiva.substack.com/p/all-you-need-to-know-about-inference), da una idea de la escala: el cómputo para entrenar la serie GPT-4 costó unos 150 millones de dólares, y se proyectaba que la factura acumulada de inferencia de GPT-4 llegaría a 2.300 millones a finales de 2024, unas **15 veces** ese costo. Es una sola estimación, para un modelo de uso muy intenso, y la proporción del tuyo dependerá de cuánto se use. Vale la pena hacer esa cuenta antes de elegir el hardware.

Parte de la factura suele pagar máquinas quietas. Cast AI midió una [utilización promedio de GPU del 5 %](https://cast.ai/reports/kubernetes-optimization-report/) en los clústeres de Kubernetes que analizó: con un tráfico esporádico, la tarjeta pasa la mayor parte del tiempo ociosa mientras el reloj de facturación corre. Y el precio de cada hora también se mueve. Una H100 pasó de unos 8 dólares por hora en el pico a entre 2 y 3,50, una caída de entre el 56 % y el 75 % ([Introl](https://introl.com/blog/gpu-cloud-price-collapse-h100-64-percent-drop-2025), [Latent Space](https://latent.space/p/gpu-bubble)), y las tarifas repuntaron en parte a finales de 2025 y comienzos de 2026. Las empresas que firmaron contratos largos en el pico pagaron muy por encima del mercado que vino después.

## Junto a los datos, la CPU se ahorra el viaje

Piensa en un modelo que trabaja pegado a una base de datos, a un ERP o a un sistema de registro. Si lo mudas a un clúster de GPU, cada consulta tiene que salir a la red y volver. Cuando ese viaje tarda más de lo que la GPU ahorra calculando, sale mejor quedarse en el mismo servidor, con la CPU que ya pagas para correr el resto de la aplicación.

Las CPU nunca se fueron de la IA, aunque se hable de su regreso, y las de hoy traen hardware pensado para esto. Los Xeon 6 con núcleos P, Granite Rapids, llevan en cada uno de esos núcleos las Advanced Matrix Extensions (AMX), que multiplican matrices donde AVX-512 trabajaba con vectores. En MLPerf Inference v6.0, un servidor Lenovo con dos Xeon 6787P y ninguna GPU sirvió Llama 3.1 8B a [unos 282 tokens por segundo](https://lenovopress.lenovo.com/lp2414-sr650-v4-scalable-enterprise-ai-performance-in-mlperf-60) en el escenario Server, sumando todas las consultas que atendía a la vez. Alcanza para un tráfico modesto, no para reemplazar un clúster de GPU.

También aquí el límite histórico es la memoria. Los módulos MRDIMM a 8.800 MT/s lo alivian, sin llegar al ancho de banda de la HBM de una GPU, y las interconexiones UPI 2.0 a 24 GT/s llevan los datos de un procesador al otro. El software ayuda por otro lado. PyTorch 2.6 pasó a beta el soporte de Float16 en x86, también con `torch.compile` y el backend Inductor, y un número en Float16 ocupa la mitad de los bytes que en Float32, así que hay la mitad que leer.

## En la GPU uno se queda por el software

La gente se queda en NVIDIA por CUDA, veinte años de compiladores, bibliotecas y documentación que ningún competidor ha igualado. Para cambiar de tarjeta basta con comprar otra; para salir de CUDA, el equipo tiene que aprender otra manera de trabajar.

Buena parte de ese software trabaja sobre los dos tiempos de la Raspberry Pi. TensorRT, además de fusionar capas y ajustar los kernels, permite usar formatos de baja precisión (INT8, FP4) que sacrifican poca exactitud y dejan menos bytes que leer por cada token. PagedAttention, que viene del proyecto abierto vLLM, evita casi toda la fragmentación de la KV-cache. Y Triton Inference Server puede separar el prefill del decode, de modo que un prompt largo estorbe menos a quienes ya están recibiendo su respuesta.

Todo eso sirve para modelos muy distintos entre sí, y por eso la GPU es la opción por defecto en investigación. Cuando la inferencia es masiva y siempre igual, parte de esa flexibilidad sobra: pesan la ramificación dinámica y las copias redundantes por PCIe entre el host y la tarjeta, y un chip especializado puede sacar más tokens de cada vatio.

## La TPU está pensada para un tráfico que no para

Google construyó las TPU para sus propios sistemas, la búsqueda, la recomendación y la traducción, donde la inferencia no se detiene nunca, y ese origen explica el diseño. Las multiplicaciones de matrices pasan por arreglos sistólicos, mallas de unidades aritmético-lógicas por las que los datos avanzan sincronizados, de modo que los productos punto se calculan sin volver a la memoria externa en cada operación. La apuesta es que, con cargas continuas, cada operación gaste menos energía que en una GPU de propósito general.

Se nota también en las dos generaciones que se ofrecían cuando escribí esto, en abril de 2026. Trillium (TPU v6) agrega SparseCore v3, un acelerador dedicado a las tablas de embeddings que mueven los sistemas de recomendación, e Ironwood, la v7, llega a pods de 9.216 chips unidos por una red óptica que puede reconfigurarse para esquivar algunas fallas, algo útil cuando el servicio no puede parar. Ese mismo mes Google [anunció la octava](https://blog.google/innovation-and-ai/infrastructure-and-cloud/google-cloud/eighth-generation-tpu-agentic-era/), dividida en un chip para entrenar, la TPU 8t, y otro para inferencia, la TPU 8i. Aquí no se comparan.

El ejemplo más citado de una mudanza a TPU es el de Midjourney, y hay que leerlo despacio, porque con supuestos convenientes cualquier argumento de costo sale bien. Según información atribuida primero a [The Information](https://www.theinformation.com/articles/midjourney-profitable-chasing-hardware-dreams-can-survive-google) y repetida por fuentes secundarias como [36Kr](https://eu.36kr.com/en/p/3826038055932547), en 2025 la empresa trasladó su clúster principal de inferencia de GPU de NVIDIA a TPU v6e, y el gasto mensual en inferencia bajó de unos 2,1 millones de dólares a menos de 700.000, una reducción de cerca de dos tercios. Los números vienen de la prensa, no de Midjourney ni de Google. Con esa reserva, el caso sugiere que depender de un solo proveedor de GPU puede salir caro y que la alternativa es viable.

La duda histórica era el código escrito para CUDA, y esa barrera es hoy más baja. XLA compila de una vez el cálculo que JAX captura, fusiona cientos de operaciones en superoperadores y elimina transferencias redundantes, y con primitivas como *pmap* o *shard_map* el mismo código se reparte entre muchos chips con pocos cambios. Quien prefiera quedarse en PyTorch tiene Torchax, vLLM y PyTorch/XLA 2.6, cuyo operador *scan* (inspirado en *jax.lax.scan*) evita las compilaciones interminables que causaban los bucles de decode en modelos grandes. «No podemos migrar por el código» ya no sirve como respuesta automática.

## En el edge lo que falta es energía

Hay aplicaciones que no pueden esperar a la nube, y no todas por lo mismo. A un vehículo autónomo o a un robot quirúrgico se lo impide la latencia; a una inspección industrial, la falta de conexión; a una cámara de vigilancia, que sus datos no pueden salir del sitio. El campo se ha ido alejando de la idea de meter modelos de cien mil millones de parámetros en dispositivos en miniatura, y trabaja con modelos de lenguaje pequeños (SLM) y modelos que además leen imágenes (VLM), que funcionan con unos pocos vatios o unas pocas decenas.

Esos vatios son todo lo que hay. Un dron de inspección vive de una batería, y cada vatio que gasta en calcular se lo quita al vuelo. Un chasis sin ventilador tiene que disipar el calor por sí solo; si bajo carga sostenida no lo logra, el chip baja su propia velocidad (*thermal throttling*), caen los cuadros por segundo y la latencia prometida queda en riesgo.

Quedan dos caminos, calcular menos o mover menos datos. Para lo primero, una red de salida temprana se detiene en las primeras capas si su confianza ya supera un umbral, y DVFS (*Dynamic Voltage and Frequency Scaling*) baja el voltaje y la frecuencia del chip cuando la tarea no pide más. Para lo segundo, el sensor IMX500 de Sony ejecuta la inferencia en su propio chip, apilado con el de los píxeles, y puede entregar el resultado en lugar del fotograma.

| **Plataforma** | **Rendimiento** | **Consumo típico** | **Dónde encaja** |
| --- | --- | --- | --- |
| **NVIDIA Jetson AGX Orin** | 275 TOPS | 15–60 W | Robótica industrial, fusión de sensores, cuando CUDA es un requisito firme |
| **Axelera Metis M.2 Max** | Hasta 214 TOPS | 5–11 W (configurable) | Varias cámaras de alta resolución, VLM, IoT visual a escala |
| **NVIDIA Jetson Orin Nano** | 40–67 TOPS | 7–25 W | Drones, cámaras autónomas, herencia CUDA en formato pequeño |
| **SiMa.ai MLSoC** | 50 TOPS | 10–15 W | Edge industrial donde cada miliamperio cuenta |
| **Hailo-10H** | 40 TOPS (INT4) | 2,5 W típico, 8 W TDP | SLM locales, prefill rápido, IA generativa privada |
| **Hailo-8 / 8L** | 26 / 13 TOPS | 2,5 / 1,5 W típico | Visión siempre activa, cámaras inteligentes de bajo costo |

Los TOPS son el máximo que declara cada fabricante, no siempre con la misma precisión numérica, así que por sí solos no ordenan los chips. SiMa.ai se destaca por la energía que gasta en cada inferencia: en MLPerf Inference v3.0, con ResNet-50 en Single Stream, usó [15,29 mJ frente a los 22,19 mJ del AGX Orin](https://sima.ai/blog/sima-ai-wins-mlperf-closed-edge-resnet50-benchmark-against-industry-ml-leader/). La familia Hailo aparece sobre todo en visión. Los robots cortacésped Automower 430X y 450X NERA de Husqvarna [usan un Hailo-8](https://hailo.ai/resources/industries/robotics/smarter-autonomy-at-the-edge-husqvarna-automower-with-hailo-8/) para procesarla en la propia máquina, y las cámaras inteligentes de B&R [usan otro](https://www.br-automation.com/en/about-us/press-room/ai-enhanced-machine-vision-09-11-2022/) para ejecutar deep learning dentro de la cámara, por ejemplo para leer texto en productos. En los dos casos el chip va montado en el hardware del fabricante, sin una Raspberry Pi de por medio.

## Cuatro preguntas antes de comprar

Ninguna de estas arquitecturas gana siempre. Antes de comparar precios, contesta cuatro preguntas sobre tu propia carga de trabajo.

**¿El modelo vive junto a los datos?** Empieza las pruebas en una CPU con AMX, en esa misma máquina, sobre todo si el tráfico es poco y no podrías mantener ocupada una GPU.

**¿Investigas, o usas a la vez modelos muy distintos?** Una GPU de NVIDIA, con TensorRT-LLM y vLLM. CUDA es un monopolio de facto y, en muchos contextos, también el recurso adecuado. Lo que hay que evitar es comprometerse cuando el precio está en lo más alto.

**¿Es inferencia a gran escala, predecible y sin pausas?** Una TPU, después de probarla con tu propia carga. Lo que se cuenta de Midjourney sugiere que el cambio puede valer la pena.

**¿Tiene que ocurrir en el dispositivo, sin nube y con la energía contada?** Un acelerador edge: una Pi 5 con Hailo-10H si el proyecto es de bajo costo y hay unos pocos vatios, un Jetson AGX Orin si CUDA es un requisito y puedes gastar hasta 60 W.

Con eso tienes un candidato. Antes de pagarlo, pon a correr tu modelo con tus prompts y anota por separado cuánto tarda en leer, a qué ritmo escribe, cuánta energía gasta y cuántas horas pasa sin que nadie le pregunte nada.

## Referencia rápida

| **Si tu caso es…** | **Elección principal** | **Razón principal** |
| --- | --- | --- |
| Inferencia junto a una base de datos o un ERP | CPU + AMX (Xeon 6) | Se ahorra el viaje por la red y, con poco tráfico, no deja una GPU ociosa |
| Investigación, modelos cambiantes, CUDA heredado | GPU NVIDIA (Blackwell/Hopper) | Máxima flexibilidad, ecosistema TensorRT maduro |
| Inferencia masiva, alto volumen, batch predecible | Google TPU v6/v7 | Puede bajar el costo por solicitud a escala; mídelo con tu propia carga de trabajo |
| Visión en el edge, robótica pesada, CUDA obligatorio | NVIDIA Jetson AGX Orin | 275 TOPS, ecosistema JetPack completo |
| Edge industrial eficiente, 10–15 W | SiMa.ai MLSoC | Baja energía por inferencia en visión (MLPerf v3.0) |
| SLM local, privacidad, prefill rápido, bajo costo | Raspberry Pi 5 + Hailo-10H | 320 ms de TTFT (reportado por Hailo), 8 GB de memoria dedicada, sin factura de nube |

## La cifra de la CPU sigue sin explicación

De la Raspberry Pi al centro de datos, los TOPS y los TFLOPS dijeron menos que la memoria. La H100 y la H200 empatan en unos 1.979 TFLOPS en FP8 denso, y lo que las separa es cuánto guardan y a qué velocidad lo leen. En la Pi, el primer estudio pone el techo de un modelo de 1.500 millones de parámetros en unos 22 tokens por segundo, y con más TOPS sería el mismo. Comparar TOPS habría dado por ganador al que escribía más despacio.

Las cifras más altas del Hailo se parecen en los tres estudios: 7,8, 6,3 y 6,9 tokens por segundo. La CPU pasa de 12,7 en el primero a cerca de 0,3 en el segundo, y ese salto decide quién gana. El segundo estudio cuenta la espera en su promedio, pero la espera no alcanza para una diferencia de unas cuarenta veces, y el artículo no explica el resto. Todas estas mediciones son de otros, así que aquí no puedo resolverlo. Quien tenga una Pi 5 con el HAT puede ayudar si cronometra el mismo modelo en la CPU y en el Hailo y anota el montaje.

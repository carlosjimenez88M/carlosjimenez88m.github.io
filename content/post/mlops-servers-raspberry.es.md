---
title: "Qué cabe en una Raspberry Pi 5 de 16 GB y cómo medir su velocidad"
date: 2025-03-10
lastmod: 2027-01-01
draft: false
description: "Qué cabe en una Raspberry Pi 5 de 16 GB, cómo prepararla como servidor casero y cómo medir a qué velocidad escribe un modelo de lenguaje. No da una velocidad propia."
categories: ["Edge Computing", "MLOps"]
tags: ["raspberry-pi", "mlflow", "edge-ai", "llms", "deployment"]
images: ["/img/social/raspberry-pi-server.png"]
socialImageAlt: "Qué cabe en una Raspberry Pi 5 de 16 GB y cómo medir su velocidad"
editorialNote:
  date: "1 de enero de 2027"
  text: "Este post es de marzo de 2025, cuando la placa de 16 GB costaba 120 dólares. Desde noviembre de 2026 cuesta [385 dólares](https://raspberrypi.com/news/price-rises-for-some-16gb-raspberry-pi-products/), así que el precio ya no juega a su favor. El tamaño de los modelos y la forma de medirlos siguen valiendo."
readerGuide:
  summary: "Una guía de marzo de 2025. Todavía sirve para calcular qué modelos caben en 16 GB y cómo medir su velocidad, si ya tienes la placa."
  scope: "El tamaño de los modelos es el de los archivos publicados, y el resto de la memoria es una estimación. Aquí no se midió ninguna velocidad de inferencia. Llama 2 ya es un modelo viejo; lo uso como ejemplo de tamaño."
---

En enero de 2025 llegó al mercado la Raspberry Pi 5 con más memoria, la de 16 GB de RAM, a 120 dólares. Con esa memoria puedes cargar Llama 2 13B, un modelo de lenguaje (LLM) de 13 mil millones de parámetros, en una versión comprimida. En una Pi de 8 GB, el archivo del modelo, de 7,9 GB, se la llevaría casi toda. Eso no lo hace rápido: cuanto más grande es el modelo, más despacio escribe en la CPU de la Pi.

Yo uso estos dispositivos como servidores, para probar deployments y evaluar la eficiencia a nivel de código, y quiero explorar qué cambia con esa memoria en MLOps y en las pruebas con LLMs.

## Un servidor es un cerebro al que entras por SSH

La Raspberry Pi es una microcomputadora de placa única. Con acceso por SSH, y sin importar qué periféricos le pongas, hace de cerebro computacional, que es, en esencia, la definición de un servidor. Tú sigues trabajando en tu computadora de siempre, con macOS o Windows, y tienes un Linux real a una sesión de distancia.

En casa sirve para muchas cosas. Con `cron` puedes programar tus tareas de Python en segundo plano. Como NAS (*Network-Attached Storage*) comparte archivos por NFS, y donde el internet es limitado o no llega puede ser el servidor multimedia. Para experimentos de domótica es muy útil.

Si haces tus API con FastAPI, la Pi es un entorno ligero donde desplegarlas, y desde la misma sesión SSH vigilas la aplicación por sus logs. Con Docker para los contenedores y Kubernetes para orquestarlos, se vuelve un buen lugar para depurar imágenes y procesos a pequeña escala y para correr tus pruebas unitarias. Los deployments se pueden monitorear con Grafana.

## El modelo llega entrenado de otra máquina

Mi área de trabajo es Machine Learning DevOps Engineering (MLOps), que toma las prácticas de DevOps y las extiende a todo el ciclo de vida de un modelo, para que el deployment sea automático, estable y pueda crecer. En la Pi, ese ciclo empieza con el modelo ya entrenado. Su CPU, una ARM Cortex-A76 de 4 núcleos a 2,4 GHz, no está optimizada para cómputo intensivo de ML.

Un acelerador como el Coral Edge TPU puede ejecutar algunos modelos más rápido, pero solo ayuda con la inferencia: lo máximo que hace en entrenamiento es [reentrenar la última capa](https://coral.ai/docs/edgetpu/faq/). Para trabajos más pesados, la alternativa es otra máquina al lado de la Pi. DIGITS, de NVIDIA, que ahora se vende como [DGX Spark](https://www.nvidia.com/en-us/products/workstations/dgx-spark/), es una computadora completa con su propia GPU.

Como el modelo viene de fuera, hay que saber siempre qué versión está corriendo. Automatizar el deployment facilita versionar los modelos y ordenar los releases. Con `mlflow run .` se ejecuta un proyecto de MLflow, que puede incluir ese paso, y con Docker la API y el modelo se prueban y se distribuyen juntos. Para visión por computadora, NLP y series de tiempo, está LiteRT, el nuevo nombre de TensorFlow Lite, hecho para correr modelos pequeños en equipos modestos. Donde la memoria empieza a pesar es en los LLMs.

## Con 16 GB cabe un modelo de 13B

Con 8 GB, la Pi puede ejecutar modelos de 8B, ocho mil millones de parámetros, si están **cuantizados**, es decir, guardados con menos bits por parámetro, unos 4 en este caso. Llama 3.1 8B, en el formato Q4_K_M, es un archivo de 4,9 GB. Con 16 GB caben modelos como Llama 2 13B, también cuantizados: 7,9 GB en Q4_K_M y 9,2 GB en Q5_K_M.

El modelo no es lo único que hay en memoria. También están el contexto y el sistema operativo, así que un 13B puede ocupar unos 10 GB, y lo que sobre es para tus otros servicios.

Los 16 GB resuelven el espacio, pero la velocidad baja cuando el modelo crece. Cuánto baja, y si te sirve así, se sabe midiendo en tu propia Pi.

## Prepárala para que el calor no la frene

Instala Raspberry Pi OS de 64 bits, mejor en la versión Lite, sin escritorio, para dejarle más RAM al modelo. Si vienes de una Pi anterior, olvídate de repartir la memoria con la GPU: [en la Pi 5 esos ajustes no tienen efecto](https://www.raspberrypi.com/documentation/computers/config_txt.html).

La Pi 5 consume más y se calienta bajo carga, por ejemplo con inferencia continua. Si se calienta demasiado baja su velocidad (*thermal throttling*), y con ella la de tus respuestas. Ponle un disipador con ventilador o una carcasa con ventilación activa, y aliméntala con una fuente de 5V/5A, como la oficial USB-C de 27 W. Con una de 3 A, la Pi limita la corriente que les da a los dispositivos USB, y ahí puede estar tu SSD.

Pon el gobernador de la CPU en «performance»:

  ```bash
  echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
  ```

El cambio dura hasta el siguiente reinicio.

Para el disco, un SSD por USB 3.0 lee y escribe más rápido que una tarjeta microSD, y un NVMe M.2 con un adaptador PCIe rinde todavía más. Evita el swap mientras puedas: un modelo de 7B cuantizado debería caber entero en los 16 GB. Si uno de 13B te deja corto junto a tus otros servicios, activa zram swap (`sudo apt install zram-tools`).

## Instala primero lo que pide la prueba

Para medir la velocidad bastan el sistema actualizado y las herramientas de compilación. Python, Docker y Kubernetes son para lo que montes después.

### El sistema y las herramientas

```bash
sudo apt update && sudo apt upgrade -y
```

```bash
sudo apt install -y build-essential git wget cmake python3-pip python3-venv
```

### Las dependencias de Python

Raspberry Pi OS no deja que `pip` instale en el Python del sistema, así que primero crea un entorno virtual:

```bash
python3 -m venv ~/llmops
source ~/llmops/bin/activate
pip install mlflow wandb llama-cpp-python fastapi uvicorn
```

### Docker y Kubernetes, si los vas a usar

Docker, para el deployment:

```bash
curl -fsSL https://get.docker.com -o get-docker.sh
sudo sh get-docker.sh
sudo usermod -aG docker $USER
```

Kubernetes (k3s), para la orquestación. Raspberry Pi OS arranca sin los cgroups de memoria que k3s necesita, así que añade `cgroup_memory=1 cgroup_enable=memory` al final de la línea que hay en `/boot/firmware/cmdline.txt` y reinicia antes de instalarlo:

```bash
curl -sfL https://get.k3s.io | sudo sh -
```

## Mide cuántos tokens por segundo escribe tu Pi

Empieza con Llama 2 7B, que es más pequeño que el de 13B y se descarga ya cuantizado, en formato GGUF:

```bash
mkdir -p ~/models && cd ~/models
wget -O llama2-7b-chat.Q4_K_S.gguf https://huggingface.co/TheBloke/Llama-2-7b-Chat-GGUF/resolve/main/llama-2-7b-chat.Q4_K_S.gguf
```

Compila llama.cpp, que está optimizado para inferencia en CPU:

```bash
cd ~
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
cmake -B build
cmake --build build --config Release -j 4
```

Y haz la prueba:

```bash
./build/bin/llama-cli -m ~/models/llama2-7b-chat.Q4_K_S.gguf -p "Hello, can you introduce yourself?" -n 50 --single-turn
```

Verás cómo se carga el modelo, su respuesta (cortada en 50 tokens por `-n 50`) y, al final, dos velocidades en tokens por segundo (un token es un trozo de texto, a menudo más corto que una palabra): la de leer el prompt y la de escribir la respuesta. La segunda te dice si el modelo es usable en tu Pi. Aquí no hay una salida guardada para mostrarte, así que este post no da ninguna cifra.

Cincuenta tokens son pocos. Si vas a atender solicitudes seguidas, sube ese número y mira si la velocidad se mantiene cuando la placa se calienta, antes de planear un servicio encima.

## Los 16 GB resuelven el espacio y dejan abierta la velocidad

Quería explorar qué cambia con esa memoria, y sobre el papel cambia lo que cabe. Llama 2 13B pasa de llenar casi por completo una placa de 8 GB a dejar unos 6 GB libres en esta. La CPU es la de cualquier Pi 5, y cuanto más grande es el modelo, más despacio escribe en ella. Si el de 7B ya te parece lento, el de 13B lo será más, aunque quepa.

Por eso el uso que puedo defender sin una medición es el más modesto: un modelo pequeño corriendo junto a MLflow, la API y tus demás servicios. Eso pide espacio, y espacio es lo que trajo esta placa.

Falta la cifra que la prueba imprime al final. Este post da tamaños y ninguna velocidad, y desde noviembre de 2026 la placa cuesta más del triple que cuando lo escribí. Si ya tienes una, ese número te cuesta una descarga y una compilación.

## Referencias

- [Sitio oficial de Raspberry Pi](https://www.raspberrypi.com)
- [Documentación de MLflow](https://mlflow.org/docs/latest/index.html)
- [Modelos en Hugging Face](https://huggingface.co/TheBloke/Llama-2-7b-Chat-GGUF)
- [llama.cpp en GitHub](https://github.com/ggml-org/llama.cpp)

---
title: "La Raspberry Pi 5 de 16 GB como servidor para MLOps y LLMs locales"
date: 2025-03-10
draft: false
description: "Una guía para configurar una Raspberry Pi 5 de 16 GB como servidor casero para MLOps y modelos de lenguaje locales."
categories: ["Edge Computing", "MLOps"]
tags: ["raspberry-pi", "mlflow", "edge-ai", "llms", "deployment"]
---


Hace menos de dos meses llegó al mercado la versión más potente de la Raspberry Pi 5, con 16 GB de RAM. Aunque su precio (120 USD) es un punto válido de discusión, yo uso estos dispositivos como servidores para probar deployments y evaluar la eficiencia a nivel de código, así que quiero explorar su utilidad desde la **perspectiva de las ciencias de la computación**, en el contexto de **MLOps y las pruebas con LLMs**.

## Utilidad de la Raspberry Pi

Empecemos con algunas aplicaciones comunes para ir armando ideas:

- **Servidor web:** muy útil para quienes usan **FastAPI** y necesitan un entorno ligero donde desplegar.
- **Pruebas de deployment y automatización de tareas:** quienes usan Python pueden programar tareas en segundo plano con `cron`.
- **Servidor de desarrollo:** entra a la Pi por SSH y haz deployments en un **entorno Linux** para vigilar el estado de la aplicación mediante logs.
- **AI Hat:** con un acelerador como el **Coral Edge TPU** puede ejecutar modelos más rápido, pero solo para **inferencia**: lo máximo que hace el Coral en entrenamiento es [reentrenar la última capa de un modelo](https://coral.ai/docs/edgetpu/faq/). Los modelos se entrenan en otra máquina y se despliegan aquí.
  - La **Pi 5 tiene una CPU ARM Cortex-A76 de 4 núcleos a 2,4 GHz**, pero **no está optimizada para cómputo intensivo de ML**.
  - Para trabajos más pesados, la alternativa es otra máquina al lado de la Pi, no un complemento para ella. **DIGITS, de NVIDIA**, que ahora se vende como [DGX Spark](https://www.nvidia.com/en-us/products/workstations/dgx-spark/), es una computadora completa con su propia GPU.
  - La **RAM sigue siendo un cuello de botella** para ciertos deployments.

## La Raspberry Pi como servidor

Como la Raspberry Pi es una **microcomputadora de placa única**, funciona como un **servidor doméstico** que se puede aprovechar en **edge computing**. Sin importar los periféricos que uses para ampliar sus funciones, el acceso por SSH le permite actuar como un **cerebro computacional**, que es, en esencia, la definición de un servidor.

Es lo mejor de los dos mundos: sigues trabajando en tu computadora de siempre (macOS o Windows) y tienes un entorno Linux real a una sesión SSH de distancia.

Al usar la **Pi como cerebro computacional**, quienes desarrollan pueden **experimentar y controlar las aplicaciones, los datos y los procesos** que corren en ella.

Además, configurar la **Pi como servidor NAS (Network-Attached Storage)** permite **compartir archivos por NFS**, centralizar la seguridad de los datos o incluso usarla como **servidor multimedia** en zonas con acceso limitado a internet o sin él. Esto es muy útil para **experimentos de domótica**.

Desde la **perspectiva del servidor de aplicaciones**, que es el foco de este post, interesan sobre todo los **servidores basados en API**. Al usar la Pi para **DevOps**, sirve como **herramienta para probar tecnología a pequeña escala**. Combinada con **Docker para la contenerización** y **Kubernetes para la orquestación**, ofrece un **entorno eficiente de debugging** para probar imágenes y procesos, sobre todo para hacer **pruebas unitarias** serias. Además, **se puede usar Grafana** para monitorear los deployments.

## La Raspberry Pi en MLOps

Mi área de trabajo actual es **Machine Learning DevOps Engineering (MLOps)**. Mientras **DevOps** se concentra en las prácticas de ingeniería de software, **MLOps** las extiende a la gestión de todo el **ciclo de vida de los modelos de ML**. El rol de los **Machine Learning DevOps Engineers** es asegurar la **automatización, la escalabilidad y la estabilidad** en el deployment de modelos.

Usar la Raspberry Pi para el **deployment de modelos entrenados** pone de relieve la **importancia de llevar el control de versiones y gestionar el ciclo de vida**. Aquí **el foco es la inferencia**, sobre todo para **LLMs que requieren bastante RAM**.

- **Con 8 GB de RAM**, la Pi puede ejecutar **modelos de 8B de parámetros** si están cuantizados a unos 4 bits (Llama 3.1 8B en Q4_K_M es un archivo de 4,9 GB).
- **Con 16 GB de RAM**, caben modelos como **Llama 2 13B**, también cuantizados (7,9 GB en Q4_K_M, 9,2 GB en Q5_K_M).

El modelo no es lo único que hay en memoria: deja espacio para el contexto y el sistema operativo. Y que quepa en la RAM no lo hace rápido; cuanto más grande es el modelo, más lento escribe en la CPU de la Pi.

Además, **TensorFlow Lite** se puede usar de forma eficiente para **visión por computadora, NLP y modelos de series de tiempo**.

Desde la **perspectiva de MLOps**, los deployments automatizados (por ejemplo, `mlflow run .`) facilitan el **versionado de modelos y unas políticas de release eficientes**. Con **Docker**, las API y los modelos se pueden **desplegar, distribuir y probar**, lo que asegura **artefactos optimizados** que evitan la sobrecarga del servidor. El **control de la temperatura** es crucial para la confiabilidad del servicio, sobre todo con **solicitudes de alta intensidad**.


## Raspberry Pi 5 (16 GB) en LLMOps

Para montar un **entorno de LLMOps**, sigue estos pasos:

### 1. Instala Raspberry Pi OS de 64 bits.
### 2. Optimiza el rendimiento:

- **Refrigeración y alimentación:** la **Raspberry Pi 5** consume más energía y se calienta bajo carga (por ejemplo, con inferencia continua). Usa una **fuente de 5V/5A** (la oficial USB-C de 27 W; con una fuente de 3 A, la Pi limita la corriente que les da a los dispositivos USB, como un SSD) y una **refrigeración adecuada** (disipador + ventilador o una carcasa con ventilación activa) para evitar el *thermal throttling*.
- **Gobernador de la CPU en «performance»:**

  ```bash
  echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
  ```

  El cambio dura hasta el siguiente reinicio.

- **Optimiza el uso de la RAM:** instala **Raspberry Pi OS Lite**, sin escritorio, para dejar más RAM a los **modelos LLM**. El reparto de memoria para la GPU de los modelos anteriores no aplica: [en la Pi 5 esos ajustes no tienen efecto](https://www.raspberrypi.com/documentation/computers/config_txt.html).
- **Almacenamiento rápido:** usa un **SSD por USB 3.0** en lugar de una tarjeta microSD para tener **velocidades de lectura y escritura más altas**. La Pi 5 admite **almacenamiento NVMe M.2 mediante adaptadores PCIe** para un **rendimiento de disco todavía mejor**.
- **Evita el swap:** con **16 GB de RAM**, un **modelo de 7B de parámetros** cuantizado debería caber entero en memoria. Si los modelos más grandes (por ejemplo, **13B, ~10 GB de RAM**) te dejan corto junto a tus otros servicios, activa **zram swap** (`sudo apt install zram-tools`).

## Dependencias para LLMs

### 1. Actualiza el sistema:
```bash
sudo apt update && sudo apt upgrade -y
```

### 2. Instala las herramientas esenciales:
```bash
sudo apt install -y build-essential git wget cmake python3-pip python3-venv
```

### 3. Instala las dependencias de Python:

Raspberry Pi OS no deja que `pip` instale en el Python del sistema, así que primero crea un entorno virtual:

```bash
python3 -m venv ~/llmops
source ~/llmops/bin/activate
pip install mlflow wandb llama-cpp-python fastapi uvicorn
```

### 4. Instala Docker (opcional, para deployment):
```bash
curl -fsSL https://get.docker.com -o get-docker.sh
sudo sh get-docker.sh
sudo usermod -aG docker $USER
```

### 5. Instala Kubernetes (k3s) para orquestación (opcional):
```bash
curl -sfL https://get.k3s.io | sudo sh -
```

## Ejecutar Llama 2 en la Raspberry Pi

### 1. Descarga un modelo Llama 2 **cuantizado** (formato GGUF):
```bash
mkdir -p ~/models && cd ~/models
wget -O llama2-7b-chat.Q4_K_S.gguf https://huggingface.co/TheBloke/Llama-2-7b-Chat-GGUF/resolve/main/llama-2-7b-chat.Q4_K_S.gguf
```

### 2. Compila **llama.cpp** (optimizado para inferencia en CPU):
```bash
cd ~
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
cmake -B build
cmake --build build --config Release -j 4
```

### 3. Haz una prueba de inferencia:
```bash
./build/bin/llama-cli -m ~/models/llama2-7b-chat.Q4_K_S.gguf -p "Hello, can you introduce yourself?" -n 50 --single-turn
```

Verás cómo se carga el modelo, su respuesta (cortada en 50 tokens por `-n 50`) y, al final, la velocidad en tokens por segundo para leer el prompt y para escribir la respuesta. La segunda cifra te dice si el modelo es usable en tu Pi. No tengo una salida guardada para mostrarte aquí, así que no doy cifras propias.

## Referencias

- [Sitio oficial de Raspberry Pi](https://www.raspberrypi.com)
- [Documentación de MLflow](https://mlflow.org/docs/latest/index.html)
- [Modelos en Hugging Face](https://huggingface.co/TheBloke/Llama-2-7b-Chat-GGUF)
- [llama.cpp en GitHub](https://github.com/ggml-org/llama.cpp)

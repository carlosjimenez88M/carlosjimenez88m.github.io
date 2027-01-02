---
title: "What Fits on a 16 GB Raspberry Pi 5, and How to Time It"
date: 2025-03-10
lastmod: 2027-01-01
draft: false
description: "What fits in a 16 GB Raspberry Pi 5, how to set it up as a home server, and how to measure a language model's writing speed on it. It doesn't report a speed of its own."
categories: ["Edge Computing", "MLOps"]
tags: ["raspberry-pi", "mlflow", "edge-ai", "llms", "deployment"]
images: ["/img/social/raspberry-pi-server.png"]
socialImageAlt: "What Fits on a 16 GB Raspberry Pi 5, and How to Time It"
editorialNote:
  date: "January 1, 2027"
  text: "This post is from March 2025, when the 16 GB board cost 120 dollars. Since November 2026 it costs [385 dollars](https://raspberrypi.com/news/price-rises-for-some-16gb-raspberry-pi-products/), so the price no longer argues in its favor. The sizes of the models and the way to measure them still apply."
readerGuide:
  summary: "A guide from March 2025. It still helps you work out which models fit in 16 GB and how to measure their speed, if you already have the board."
  scope: "Model sizes are those of the published files, and the rest of the memory is an estimate. No inference speed was measured here. Llama 2 is an old model by now; I use it as an example of size."
---

In January 2025, the Raspberry Pi 5 with the most memory hit the market: 16 GB of RAM, for $120. That's enough memory to load Llama 2 13B, a language model (LLM) with 13 billion parameters, in a compressed version. On an 8 GB Pi, the model file alone, at 7.9 GB, would take nearly all of it. That doesn't make it fast: the larger the model, the slower it writes on the Pi's CPU.

I use these devices as servers, for deployment testing and for evaluating efficiency at the code level, and I want to explore what that memory changes for MLOps and for testing LLMs.

## A server is a brain you reach over SSH

The Raspberry Pi is a single-board microcomputer. Give it SSH access and, whatever peripherals you attach, it can act as a computational brain, which is essentially the definition of a server. You keep working on your usual computer, macOS or Windows, and have a real Linux environment one session away.

There's plenty for it to do around the house. If you use Python, `cron` will run your background tasks on a schedule. As a NAS (network-attached storage) it shares files over NFS, and where internet access is limited or missing it can be the multimedia server. It's particularly useful for home automation experiments.

If you build your APIs with FastAPI, the Pi gives you a lightweight place to deploy them, and you can watch the application's logs from the same SSH session. With Docker for the containers and Kubernetes to orchestrate them, it becomes a good place to debug images and processes on a small scale, and to run your unit tests. Grafana can monitor the deployments.

## The model arrives already trained

I work in Machine Learning DevOps Engineering (MLOps), which takes the practices of DevOps and extends them to the entire lifecycle of a model, so that deployment is automated, stable, and able to grow. On the Pi, that cycle picks up after training. Its CPU, a 4-core ARM Cortex-A76 at 2.4 GHz, isn't optimized for ML-intensive computation.

An accelerator such as the Coral Edge TPU can run some models faster, but it only helps with inference: the most it does in training is [retrain the last layer](https://coral.ai/docs/edgetpu/faq/). For heavier work, the alternative is another machine next to the Pi. NVIDIA's DIGITS, now sold as [DGX Spark](https://www.nvidia.com/en-us/products/workstations/dgx-spark/), is a complete computer with its own GPU.

Since the model comes from somewhere else, you always need to know which version is running. Automating the deployment makes it easier to version models and keep releases in order. `mlflow run .` runs an MLflow project, which can include that step, and with Docker you can test and distribute the API and the model together. For computer vision, NLP, and time series, there's LiteRT, the new name of TensorFlow Lite, made for running small models on modest hardware. LLMs are where memory starts to matter.

## With 16 GB, a 13B model fits

With 8 GB, the Pi can run models of 8B, eight billion parameters, if they're **quantized**, meaning stored with fewer bits per parameter, about 4 in this case. Llama 3.1 8B, in the Q4_K_M format, is a 4.9 GB file. With 16 GB you can fit models like Llama 2 13B, also quantized: 7.9 GB in Q4_K_M, 9.2 GB in Q5_K_M.

The model isn't the only thing in memory. The context and the operating system are there too, so a 13B can take up around 10 GB, and what's left is for your other services.

The 16 GB take care of space, but the speed drops as the model grows. How far it drops, and whether you can live with it, is something you find out by measuring on your own Pi.

## Set it up so heat doesn't slow it down

Install the 64-bit Raspberry Pi OS, preferably the Lite version, without a desktop, to leave more RAM for the model. If you're coming from an earlier Pi, forget about splitting memory with the GPU: [on the Pi 5 those settings have no effect](https://www.raspberrypi.com/documentation/computers/config_txt.html).

The Pi 5 draws more power and heats up under load, with continuous inference for instance. If it gets too hot it slows itself down (*thermal throttling*), and your answers slow down with it. Give it a heatsink and fan, or a case with active ventilation, and feed it from a 5V/5A supply, such as the official 27W USB-C one. With a 3A supply, the Pi limits the current it gives to USB devices, and your SSD may be one of them.

Set the CPU governor to "performance":

  ```bash
  echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
  ```

The change lasts until the next reboot.

For storage, an SSD over USB 3.0 reads and writes faster than a microSD card, and an M.2 NVMe drive on a PCIe adapter does better still. Avoid swap while you can: a quantized 7B model should fit entirely in the 16 GB. If a 13B leaves you short next to your other services, enable zram swap (`sudo apt install zram-tools`).

## Install what the test needs first

To measure speed, all you need is an updated system and the build tools. Python, Docker, and Kubernetes are for whatever you set up afterward.

### The system and the tools

```bash
sudo apt update && sudo apt upgrade -y
```

```bash
sudo apt install -y build-essential git wget cmake python3-pip python3-venv
```

### The Python dependencies

Raspberry Pi OS doesn't let `pip` install into the system Python, so create a virtual environment first:

```bash
python3 -m venv ~/llmops
source ~/llmops/bin/activate
pip install mlflow wandb llama-cpp-python fastapi uvicorn
```

### Docker and Kubernetes, if you're going to use them

Docker, for deployment:

```bash
curl -fsSL https://get.docker.com -o get-docker.sh
sudo sh get-docker.sh
sudo usermod -aG docker $USER
```

Kubernetes (k3s), for orchestration. Raspberry Pi OS starts without the memory cgroups k3s needs, so add `cgroup_memory=1 cgroup_enable=memory` to the end of the line in `/boot/firmware/cmdline.txt` and reboot before you install it:

```bash
curl -sfL https://get.k3s.io | sudo sh -
```

## Measure how many tokens per second your Pi writes

Start with Llama 2 7B, which is smaller than the 13B and downloads already quantized, in GGUF format:

```bash
mkdir -p ~/models && cd ~/models
wget -O llama2-7b-chat.Q4_K_S.gguf https://huggingface.co/TheBloke/Llama-2-7b-Chat-GGUF/resolve/main/llama-2-7b-chat.Q4_K_S.gguf
```

Compile llama.cpp, which is optimized for CPU inference:

```bash
cd ~
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
cmake -B build
cmake --build build --config Release -j 4
```

And run the test:

```bash
./build/bin/llama-cli -m ~/models/llama2-7b-chat.Q4_K_S.gguf -p "Hello, can you introduce yourself?" -n 50 --single-turn
```

You'll see the model load, its reply (cut at 50 tokens by `-n 50`), and, at the end, two speeds in tokens per second (a token is a piece of text, often shorter than a word): one for reading the prompt and one for writing the reply. The second tells you whether the model is usable on your Pi. There's no saved output to show you here, so this post doesn't give a figure.

Fifty tokens isn't many. If you're going to handle one request after another, raise that number and see whether the speed holds once the board heats up, before you plan a service on top of it.

## The 16 GB settle the space and leave the speed open

I wanted to explore what that memory changes, and on paper it changes what fits. Llama 2 13B goes from nearly filling an 8 GB board to leaving about 6 GB free on this one. The CPU is the one in any Pi 5, and the larger the model, the slower it writes on it. If the 7B already feels slow, the 13B will be slower, even though it fits.

That's why the use I can defend without a measurement is the modest one: a small model running next to MLflow, the API, and the rest of your services. What that needs is room, and room is what this board added.

What's missing is the figure the test prints at the end. This post gives sizes and no speeds, and since November 2026 the board costs more than three times what it did when I wrote it. If you already have one, a download and a build will get you that number.

## References

- [Raspberry Pi Official Website](https://www.raspberrypi.com)
- [MLflow Documentation](https://mlflow.org/docs/latest/index.html)
- [Hugging Face Models](https://huggingface.co/TheBloke/Llama-2-7b-Chat-GGUF)
- [llama.cpp GitHub](https://github.com/ggml-org/llama.cpp)

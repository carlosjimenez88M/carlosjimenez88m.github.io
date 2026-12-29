---
title: "Raspberry Pi 5 (16 GB) as a Server for MLOps and Local LLMs"
date: 2025-03-10
draft: false
description: "A setup guide for a Raspberry Pi 5 with 16 GB as a home server for MLOps and local language models."
categories: ["Edge Computing", "MLOps"]
tags: ["raspberry-pi", "mlflow", "edge-ai", "llms", "deployment"]
---


Less than two months ago, the most powerful version of the Raspberry Pi 5 hit the market, featuring 16GB of RAM. While its price ($120 USD) is a valid discussion point, as someone who uses these devices as servers for deployment testing and efficiency evaluation at the code level, I want to explore its utility from a **computer science perspective** in the context of **MLOps and LLMs testing**.

## Raspberry Pi Utility

Let's start with some common applications to build on ideas:

- **Web Server:** Particularly useful for **FastAPI** users who need a lightweight, deployable environment.
- **Deployment Testing and Task Automation:** Python users can use `cron` to schedule background execution tasks.
- **Development Server:** Access the Pi via SSH and run deployments in a **Linux environment** to monitor application status via logs.
- **AI Hat:** With an accelerator such as the **Coral Edge TPU**, it can run models faster, but only for **inference**: the most the Coral does in training is [retrain the last layer of a model](https://coral.ai/docs/edgetpu/faq/). Models are trained on another machine and deployed here.
  - The **Pi 5 features a 4-core ARM Cortex-A76 CPU at 2.4 GHz**, but it is **not optimized for ML-intensive computations**.
  - For heavier work, the alternative is another machine next to the Pi, not an add-on for it. **NVIDIA's DIGITS**, now sold as [DGX Spark](https://www.nvidia.com/en-us/products/workstations/dgx-spark/), is a complete computer with its own GPU.
  - **RAM remains a bottleneck** for certain deployments.

## Raspberry Pi as a Server

Since the Raspberry Pi is a **single-board microcomputer**, it serves as a **domestic server** that can be leveraged in **Edge Computing**. Regardless of the peripherals used to enhance its functionality, SSH access allows it to act as a **computational brain**—essentially, the definition of a server.

It’s the best of both worlds: you keep working on your usual computer (macOS or Windows) and have a real Linux environment one SSH session away.

By using the **Pi as the computational brain**, developers can **experiment, control applications, data, and processes** running on it.

Additionally, setting up the **Pi as a NAS (Network-Attached Storage)** server allows for **file sharing via NFS**, centralizing data security, or even functioning as a **multimedia server** in areas with limited or no internet access. This is particularly useful for **home automation experiments**.

From an **application server perspective**, which is the focus of this post, **API-based servers** are of primary interest. By using the Pi for **DevOps**, it serves as a **low-scale technology testing tool**. When combined with **Docker for containerization** and **Kubernetes for orchestration**, it provides an **efficient debugging environment** for image and process testing—especially for serious **unit testing**. Additionally, **Grafana can be used** to monitor deployments.

## Raspberry Pi in MLOps

My current area of work is **Machine Learning DevOps Engineering (MLOps)**. While **DevOps** focuses on software engineering practices, **MLOps** extends this to managing the entire **ML model lifecycle**. The role of **Machine Learning DevOps Engineers** is to ensure **automation, scalability, and stability** in model deployment.

Using the Raspberry Pi for **trained model deployment** highlights the **importance of version tracking and lifecycle management**. The **focus here is inference**, especially for **LLMs that require significant RAM**.

- **With 8GB RAM**, the Pi can run **8B parameter models** if they are quantized to about 4 bits (Llama 3.1 8B in Q4_K_M is a 4.9 GB file).
- **With 16GB RAM**, models like **Llama 2 13B** fit, also quantized (7.9 GB in Q4_K_M, 9.2 GB in Q5_K_M).

The model isn't the only thing in memory: leave room for the context and the operating system. And fitting in RAM doesn't make it fast; the larger the model, the slower it writes on the Pi's CPU.

Additionally, **TensorFlow Lite** can be used for **Computer Vision, NLP, and time series models** efficiently.

From an **MLOps perspective**, automated deployments (e.g., `mlflow run .`) facilitate **model versioning and efficient release policies**. Using **Docker**, APIs and models can be **deployed, distributed, and tested**, ensuring **optimized artifacts** that prevent server overload. **Temperature control** is crucial for service reliability—especially for **high-intensity requests**.


## Raspberry Pi 5 (16GB) in LLMOps

To set up an **LLMOps environment**, follow these steps:

### 1. Install the 64-bit Raspberry Pi OS.
### 2. Optimize performance:

- **Cooling & Power:** The **Raspberry Pi 5** consumes more power and heats up under load (e.g., continuous inference). Use a **5V/5A power supply** (the official 27W USB-C one; with a 3A supply the Pi limits the current it gives to USB devices, such as an SSD) and **adequate cooling** (heatsink + fan or active ventilation case) to avoid *thermal throttling*.
- **CPU Governor to "performance":**

  ```bash
  echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
  ```

  The change lasts until the next reboot.

- **Optimize RAM Usage:** Install **Raspberry Pi OS Lite**, without a desktop, to leave more RAM for the **LLM models**. The GPU memory split of earlier models doesn't apply: [on the Pi 5 those settings have no effect](https://www.raspberrypi.com/documentation/computers/config_txt.html).
- **Fast Storage:** Use an **SSD via USB 3.0** instead of a microSD card for **faster read/write speeds**. The Pi 5 supports **M.2 NVMe storage via PCIe adapters** for **even better disk performance**.
- **Avoid Swap:** With **16GB RAM**, a quantized **7B parameter model** should fit entirely in memory. If larger models (e.g., **13B, ~10GB RAM**) leave you short next to your other services, enable **zram swap** (`sudo apt install zram-tools`).

## Dependencies for LLMs

### 1. System Update:
```bash
sudo apt update && sudo apt upgrade -y
```

### 2. Install essential tools:
```bash
sudo apt install -y build-essential git wget cmake python3-pip python3-venv
```

### 3. Install Python dependencies:

Raspberry Pi OS doesn't let `pip` install into the system Python, so create a virtual environment first:

```bash
python3 -m venv ~/llmops
source ~/llmops/bin/activate
pip install mlflow wandb llama-cpp-python fastapi uvicorn
```

### 4. Install Docker (optional for deployment):
```bash
curl -fsSL https://get.docker.com -o get-docker.sh
sudo sh get-docker.sh
sudo usermod -aG docker $USER
```

### 5. Install Kubernetes (k3s) for orchestration (optional):
```bash
curl -sfL https://get.k3s.io | sudo sh -
```

## Running Llama 2 on Raspberry Pi

### 1. Download a **quantized** Llama 2 model (GGUF format):
```bash
mkdir -p ~/models && cd ~/models
wget -O llama2-7b-chat.Q4_K_S.gguf https://huggingface.co/TheBloke/Llama-2-7b-Chat-GGUF/resolve/main/llama-2-7b-chat.Q4_K_S.gguf
```

### 2. Compile **llama.cpp** (optimized for CPU inference):
```bash
cd ~
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
cmake -B build
cmake --build build --config Release -j 4
```

### 3. Run an inference test:
```bash
./build/bin/llama-cli -m ~/models/llama2-7b-chat.Q4_K_S.gguf -p "Hello, can you introduce yourself?" -n 50 --single-turn
```

You will see the model load, its reply (cut at 50 tokens by `-n 50`) and, at the end, the speed in tokens per second for reading the prompt and for writing the reply. The second figure tells you whether the model is usable on your Pi. I have no saved output to show you here, so I give no figures of my own.

## References

- [Raspberry Pi Official Website](https://www.raspberrypi.com)
- [MLflow Documentation](https://mlflow.org/docs/latest/index.html)
- [Hugging Face Models](https://huggingface.co/TheBloke/Llama-2-7b-Chat-GGUF)
- [llama.cpp GitHub](https://github.com/ggml-org/llama.cpp)



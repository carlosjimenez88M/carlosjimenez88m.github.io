---
author: Carlos Daniel Jiménez
date: 2026-04-05
lastmod: 2026-12-29
editorialNote:
  date: "December 22, 2026"
  text: "The Midjourney TPU figures are now attributed to press reports rather than stated as fact, details that could not be traced to a primary source were removed, and the H100 price claim now cites its sources and notes the 2026 rebound."
title: "Choosing Hardware for AI Inference: CPU, GPU, TPU, or Edge"
draft: false
description: "A technical breakdown of CPU, GPU, TPU, and Edge AI hardware tradeoffs for training and inference workloads — with real-world cost data and a deep dive into Raspberry Pi 5 + Hailo-10H."
categories: ["Engineering", "LLMOps"]
tags: ["cpu", "gpu", "tpu", "edge-ai", "inference", "deep-learning", "nvidia", "hardware", "raspberry-pi", "gcp", "hailo", "edge-computing"]
readerGuide:
  summary: "Training and serving a model impose different constraints. This overview compares CPUs, GPUs, TPUs, and edge devices through memory, latency, throughput, and operating cost."
  scope: "A dated architecture overview. Hardware capabilities, vendor claims, and prices require current verification and workload-specific measurement before a purchase."
---

CPU · GPU · TPU · Edge Computing

*The problem is not that AI is expensive. It's that for years, people paid to train models as if that were the main cost — when the real cost, the one that never stops, is serving every response.*

## TL;DR

- Inference can end up costing far more than training: one estimate for GPT-4 puts it at about **15x** (source below). Optimizing for training while ignoring inference is optimizing the wrong problem.
- **CPU (Intel Xeon AMX)**: the correct choice when the model lives alongside the data. Network latency kills any compute gain from moving to a GPU cluster.
- **NVIDIA GPU (Blackwell/Hopper + TensorRT-LLM)**: still the default for research and heterogeneous production. CUDA is a 20-year moat. Don't lock in at peak prices.
- **Google TPU v6/v7**: the right answer for high-volume, predictable inference. Midjourney reportedly cut its monthly inference bill by about two thirds after moving to TPUs (figures unconfirmed by the company; see below). The CUDA migration barrier is lower than it used to be.
- **Edge AI**: thermodynamics, not algorithms, sets the limits. On a Pi 5, the Hailo-10H starts answering sooner (320 ms TTFT against 2,039 ms on the CPU, by the vendor's own measurement), but it doesn't write the rest of the answer faster: memory bandwidth sets that pace.
- The right hardware is not the most powerful. It is the one that matches the problem topology to the silicon architecture without wasting energy or budget.

---

## Introduction

In 2023, Nvidia published a post titled [What Is AI Computing?](https://blogs.nvidia.com/blog/what-is-ai-computing/) focused on handling intensive computations — particularly useful for embedding design and optimization processes in Machine Learning — and advancing toward hardware acceleration to find patterns in immense amounts of data, thereby updating the assumptions of ML or AI models. All of this typically runs on GPUs.

Let's hold onto the GPU as the vehicle for compute acceleration. In the context of Deep Learning, this matters especially when model architectures are complex (and difficult to move if you're working with TF), primarily because they are grounded in linear algebra equations, which dictate how information is hierarchically processed. Entropy then takes on special significance for those studying variance behavior over models — genuinely interesting from a scientific standpoint. The point is this: with greater volumes of data and computation, variance that was once distorted can eventually be correctly interpreted when normalized over a new wave of data from the same source. That is what makes data drift a discipline worth mastering.

This sets the stage for discussing accelerated software development — faster mathematical processes — through specialized hardware: TPUs, CPUs (in certain cases, which I'll expand on), and the classic GPU.

## I. The Problem Nobody Wanted to See

The industry built temples to training. GPU clusters, scaling papers, benchmark records. But training is an event: it happens, it ends, and the capital invested becomes fixed. Inference, on the other hand, **never ends — it can be used indefinitely**. It scales with every user, every token, every prompt sent at three in the morning.

A Barclays Research estimate, [reported by Primitiva](https://primitiva.substack.com/p/all-you-need-to-know-about-inference), gives an idea of the scale: GPT-4 cost about $150 million to train, and its cumulative inference bill was projected to reach $2.3 billion by the end of 2024, about **15 times** more. It is one estimate for one very heavily used model, and the ratio depends on how much yours is used. But it is the equation that determines whether an AI project is financially viable.

| | **~15×** inference vs. training for GPT-4, in cumulative cost (Barclays estimate) · *The 'hidden iceberg': training is only the visible tip* | |
| --- | --- | --- |

This is why data center design has migrated from a compute discipline to one of *thermodynamics and finance*. The choice between CPU, GPU, TPU, or edge accelerator is not primarily a technical decision — it is a budgetary one. A mismatched architecture is not just slow — it is ruinous.

## II. The CPU: Modest but Indispensable

Saying that CPUs "returned" to AI is inaccurate. They never left. What changed is that the argument for using them in inference stopped being pragmatic and became mathematically sound.

### Advanced Matrix Extensions (AMX): The Real Shift

Sixth-generation Intel Xeon processors — Granite Rapids — integrate **Advanced Matrix Extensions (AMX)** directly into each core. Unlike AVX-512, which operates on one-dimensional vectors, AMX implements a two-dimensional matrix multiplication engine embedded within the core itself. The practical result: in MLPerf Inference v6.0, a Lenovo server with two Xeon 6787P processors and no GPU served Llama 3.1 8B at [about 282 tokens per second](https://lenovopress.lenovo.com/lp2414-sr650-v4-scalable-enterprise-ai-performance-in-mlperf-60) in the Server scenario. That covers modest traffic; it does not replace a GPU cluster.

The historical bottleneck was not compute but memory. Granite Rapids systems with MRDIMM modules at 8,800 MT/s and UPI 2.0 interconnects at 24 GT/s ease that problem, although they don't reach the bandwidth of a GPU's HBM. PyTorch 2.6 adds native Float16 support for x86, halving memory consumption during inference and accelerating execution via **torch.compile** + the Inductor backend — without rewriting any code.

### When a CPU Makes Sense

| | **Rule of thumb** — *If the model lives alongside the data — database, ERP, record system — moving it to a GPU cluster introduces network latency that destroys any compute gain. Processing on the same socket wins.* |
| --- | --- |

For sporadic workloads, the GPU sits idle most of the time while the billing clock runs: Cast AI measured an [average GPU utilization of 5%](https://cast.ai/reports/kubernetes-optimization-report/) in the Kubernetes clusters it analyzed. A CPU you already pay for to run the rest of the application does not have that problem. The TCO argument is straightforward: if you cannot saturate the GPU, there is no justification for renting it.

## III. The GPU: The Software Moat Nobody Has Crossed

NVIDIA's real power is not in its transistors. It is in twenty years of CUDA — an ecosystem of compilers, libraries, and documentation that no competitor has replicated in depth. Switching GPU hardware means switching hardware. Escaping CUDA means switching engineering culture.

### Blackwell: The Numbers and What They Mean

The B200 chip, as sold in HGX servers, operates with 180 GB of HBM3e (NVIDIA announced 192 GB), 7.7 TB/s of memory bandwidth, and reaches 4,500 TFLOPS in dense FP8 — a bit more than double the H200. The full GB200 NVL72 rack clusters 72 accelerators that function as a single entity. The entry price: power densities so extreme that **direct liquid cooling** is a minimum requirement, not an option. Data centers built for air cooling are becoming physically obsolete.

**Data Center GPUs — Current State (2026)**

| **Chip** | **VRAM** | **Bandwidth** | **TFLOPS, dense FP8** | **Differentiator** |
| --- | --- | --- | --- | --- |
| **[NVIDIA B200](https://lenovopress.lenovo.com/lp2226-thinksystem-nvidia-b200-180gb-1000w-gpu) (Blackwell)** | 180 GB HBM3e | 7.7 TB/s | 4,500 | Maximum flexibility, CUDA |
| **[NVIDIA H200](https://www.nvidia.com/en-us/data-center/h200/) (Hopper)** | 141 GB HBM3e | 4.8 TB/s | ~1,979 | Established clusters |
| **[NVIDIA H100](https://www.nvidia.com/en-us/data-center/h100/) (reference)** | 80 GB HBM3 | 3.35 TB/s | ~1,979 | Active secondary market |

NVIDIA's pages usually show the figure with sparsity, which is double (3,958 for the H100 and H200). The H100 and the H200 share the same compute; what changes between them is the memory, and that is what inference with large models notices most.

### The Problem Benchmarks Don't Show

GPUs were designed for training: dynamic topologies, changing computational graphs, total flexibility. In large-scale, deterministic inference, that flexibility becomes overhead. **Dynamic branching, redundant host-device copies over PCIe, energy efficiency measured in 'tokens per watt'** — here the GPU loses ground to specialized hardware.

| | **Economic volatility — a real case** · *H100 rental prices fell between 56% and 75%: from roughly $8/hour at the peak to about $2–3.50/hour ([Introl](https://introl.com/blog/gpu-cloud-price-collapse-h100-64-percent-drop-2025), [Latent Space](https://latent.space/p/gpu-bubble)). Rates partly rebounded in late 2025 and early 2026. Companies locked into long contracts at the peak paid well above later market rates.* |
| --- | --- |

### TensorRT-LLM and PagedAttention: The Real Differentiators

TensorRT fuses network layers, applies kernel autotuning, and calibrates low-precision formats (INT8, FP4) with minimal accuracy degradation. Triton Inference Server separates the prefill and decode phases — an architectural optimization that fundamentally changes the latency equation under high load. PagedAttention eliminates KV-cache fragmentation. These are not implementation details: they are why the GPU remains the default choice for research and heterogeneous production environments.

## IV. TPU: When Massive Inference Changes the Arithmetic

Google built TPUs for its own systems — search, recommendation, translation — because in that context inference never stops. The design emerged from an operational necessity, not an academic exercise. That difference in origin explains why TPUs are structurally distinct from GPUs, and why that distinction matters.

### The Systolic Array: An Honest Architecture

TPUs replaced generic control units with **systolic arrays**: grids of arithmetic-logic units where data flows synchronously, computing dot products without accessing memory on every operation. The result is energy efficiency per operation that general-purpose GPUs cannot match under continuous inference loads.

The Trillium generation (TPU v6) adds **SparseCore v3** — accelerators dedicated exclusively to embedding tables, which dominate RAG systems and recommendation workloads. A 2x to 3x advantage over generic hardware on those specific tasks. The TPU v7 (Ironwood) scales up to pods of **9,216 chips** interconnected via fiber optics with dynamic circuit switching, rerouting traffic in milliseconds under node failures.

### Midjourney: A Reported Case

TCO arguments are easy to construct with convenient assumptions. Midjourney's migration is the most cited real-world example, but its numbers come from press reports, not from Midjourney or Google.

| | **~65%** reported monthly savings — TPU v6e migration (Midjourney, 2025) · *Reported: from about $2.1M to under $700K/month. Not confirmed by the company.* | |
| --- | --- | --- |

According to reporting first attributed to [The Information](https://www.theinformation.com/articles/midjourney-profitable-chasing-hardware-dreams-can-survive-google) and repeated by secondary sources such as [36Kr](https://eu.36kr.com/en/p/3826038055932547), Midjourney moved its main inference cluster from NVIDIA GPUs to TPU v6e in 2025, and monthly inference spend fell from about $2.1 million to under $700,000. Secondary sources add further details (an 11-day payback, no user downtime, a 4.7× price-performance gain) that I could not trace to a primary source, so I do not rely on them. Treat all of these figures as reported, not verified.

What this case demonstrates is not that TPUs always win. It is that GPU vendor lock-in can be expensive, and that the alternative is technically and commercially viable.

### JAX and PyTorch/XLA: The Migration Barrier No Longer Exists

The historical hesitation around TPUs was legacy CUDA code. In 2026, that wall has come down. **JAX over XLA** operates with 'whole-program analysis': the compiler inspects the entire network before execution, fuses hundreds of operations into super-operators, and eliminates redundant data transfers. With primitives like *pmap* or *shard_map*, code written for one chip scales to thousands without re-engineering.

For those who prefer not to abandon PyTorch: **PyTorch/XLA 2.6** enables TPU orchestration with minimal changes. The new *scan* operator (inspired by *jax.lax.scan*) eliminates disproportionate compile times caused by decode loops in large models. Torchax and vLLM complete the bridge. The "we can't migrate because of the code" argument is, in most cases, no longer true.

## V. Edge AI: The Limit Is Physics, Not the Algorithm

While the industry builds data centers the size of small cities, there are applications where depending on the cloud is a design error. An autonomous vehicle that needs network latency to brake is not an AI system — it is a betting system. Surgical robotics, industrial inspection in environments without connectivity, perimeter surveillance that cannot exfiltrate data — all of these demand local compute.

The field has matured and moved away from trying to compress hundred-billion-parameter LLMs into miniature devices. The current consensus orbits around **specialized SLMs and VLMs**, designed to operate within power budgets that go from a few watts to a few tens of watts.

### The Wall That Isn't Software

Edge limits are not imposed by algorithmic incapacity. They are imposed by thermodynamics. An inspection drone runs on battery: every extra watt of compute reduces mission time. A fanless chassis accumulates heat under sustained load and enters thermal throttling — FPS drops, latency SLAs are violated. There is no software patch for the second law of thermodynamics.

The industry's technical responses deserve attention: **DVFS (Dynamic Voltage and Frequency Scaling)** coupled with **early exit networks** — the model stops compute at shallow layers if confidence exceeds a threshold, immediately powering down the accelerator. **Sony's IMX500 architecture** goes further: it computes directly on the sensor's focal plane, eliminating raw frame transfers between camera and processor. It achieves the highest possible computational density by removing the slowest bus in the system.

### The Accelerator Ecosystem: Surgical Selection

**Edge Accelerators — Practical Comparison (2026)**

| **Platform** | **Performance** | **Typical Power** | **Honest Use Case** |
| --- | --- | --- | --- |
| **NVIDIA Jetson AGX Orin** | 275 TOPS | 15–60 W | Industrial robotics, sensor fusion, when CUDA is a hard requirement |
| **Axelera Metis M.2 Max** | Up to 214 TOPS | 5–11 W (configurable) | High-resolution multi-camera, VLMs, visual IoT at scale |
| **NVIDIA Jetson Orin Nano** | 40–67 TOPS | 7–25 W | Drones, autonomous cameras, CUDA heritage in small form factor |
| **SiMa.ai MLSoC** | 50 TOPS | 10–15 W | Industrial edge where every milliampere counts |
| **Hailo-10H** | 40 TOPS (INT4) | 2.5 W typical, 8 W TDP | Local SLMs, fast prefill, private generative AI |
| **Hailo-8 / 8L** | 26 / 13 TOPS | 2.5 / 1.5 W typical | Always-on vision, low-cost smart cameras |

The Jetson AGX Orin is the right processor for applications where CUDA heritage is non-negotiable and the energy budget allows 60W. **SiMa.ai** stands out in energy per inference: in MLPerf Inference v3.0, ResNet-50 Single Stream, it used [15.29 mJ against 22.19 mJ for the AGX Orin](https://sima.ai/blog/sima-ai-wins-mlperf-closed-edge-resnet50-benchmark-against-industry-ml-leader/). **Hailo-10H** can run a complete small language model on the chip, but its clearest advantage is the prefill phase, where compute is dense and predictable — the ASIC's strong suit.

## VI. Raspberry Pi 5 + Hailo-10H: Real Power with a Real Bottleneck

The Raspberry Pi 5 did something architecturally important that its predecessors could not: it exposed a native PCIe bus to the outside world. That changed its category. It is not just an educational board — it is an embedded platform with a direct interconnect to specialized hardware, without the USB bridge bottleneck.

In Q1 2026, Raspberry Pi launched the **AI HAT+ 2**: an expansion board that couples the Hailo-10H chip to the board, delivering 40 TOPS in INT4 format and — crucially — **8 GB of its own LPDDR4X memory on the board**. The dedicated memory is what makes language models possible here: the model's weights and its KV-cache stay on the HAT, without taking RAM from the Pi or competing with the CPU for it.

### The Bottleneck That 40 TOPS Cannot Hide

This is where technical honesty matters. The Raspberry Pi 5 has two PCIe paths:

**Bus 0002 (x4):** four lanes to the RP1 south bridge, reserved for USB 3.0, Gigabit Ethernet, and GPIO. Not available for external peripherals.

**Bus 0001 (x1):** the only path available for the external FFC connector — and therefore for the HAT. Officially it is PCIe Gen 2.0 x1; Raspberry Pi doesn't certify the Pi 5 for Gen 3.0, although the AI HAT+ 2 runs at that speed.

| | **~1 GB/s** theoretical maximum between the Raspberry Pi 5 and the Hailo-10H · *PCIe Gen 3.0 x1 · 8.0 GT/s · in each direction* | |
| --- | --- | --- |

That link matters when you load a model or move images and video. But it is not what limits text generation, because the weights and the KV-cache are already on the HAT and only the tokens cross the bus. The limit is **memory bandwidth**: to write each token, the chip has to read practically all the model's weights, and the HAT's LPDDR4X gives about 17 GB/s, similar to the Pi's own RAM. The 40 TOPS don't help there. The bottleneck is the memory, not the arithmetic.

| | **Technical note** — *The AI HAT+ 2 applies Gen 3.0 automatically, so you don't need `dtparam=pciex1_gen=3` in config.txt. The driver and the HailoRT runtime come in the `hailo-h10-all` package (install `dkms` too), which can't coexist with `hailo-all`, the package for the Hailo-8 boards ([official documentation](https://www.raspberrypi.com/documentation/computers/ai.html)).* |
| --- | --- |

### Where It Works — and Where It Doesn't

The Pi 5 + Hailo-10H combination works well for **bulk prefill** — processing input context, text or audio embeddings, visual detection. These are dense, predictable operations that the chip can absorb internally. In Hailo's own benchmark, [published by Raspberry Pi](https://www.raspberrypi.com/news/when-and-why-you-might-need-the-raspberry-pi-ai-hat-plus-2/), *Time to First Token* (TTFT) for Qwen2.5-1.5B at 4 bits drops from **2,039 ms** (CPU-only with llama.cpp) to **320 ms** on the Hailo-10H. It is the vendor's figure, not an independent measurement.

Where it **does not** win: writing the rest of the answer. An independent study, [Edge-LLM-Bench](https://dl.acm.org/doi/pdf/10.1145/3812836.3814998), measured 7.8 tokens per second for Qwen2-1.5B on the Hailo-10H against 12.7 on the Pi 5's CPU. In exchange, the Hailo used less energy per token (660 mJ against 1,101 mJ) and left the CPU free for other work. **So the HAT suits long prompts with short answers, or a Pi that has other things to do while the model writes.** If you only want text to come out faster, the CPU can be enough.

**TTFT reported by Hailo — CPU only vs. Hailo-10H (Qwen2.5-1.5B, 96 context tokens)**

| **Configuration** | **TTFT (ms)** | **Difference** |
| --- | --- | --- |
| **llama.cpp on CPU (Raspberry Pi 5 only)** | 2,039 ms | Baseline |
| **Hailo-10H (dedicated LPDDR4X memory)** | 320 ms | −84% · 6.4× faster |

### Industrial Use Cases That Work Today

These two products use the Hailo-8, the vision chip of the same family, inside their own hardware and not on a Raspberry Pi. They show what this kind of accelerator does well:

**Husqvarna Automower**: the 430X and 450X NERA robotic mowers [use a Hailo-8](https://hailo.ai/resources/industries/robotics/smarter-autonomy-at-the-edge-husqvarna-automower-with-hailo-8/) to process vision on the machine itself.

**B&R industrial cameras**: their smart cameras [use a Hailo-8](https://www.br-automation.com/en/about-us/press-room/ai-enhanced-machine-vision-09-11-2022/) to run deep learning inside the camera, for example to read text on products.

### What Raspberry Pi 6 Would Need to Solve

Two changes would help most in the next cycle: faster memory, and more of it (32 GB), and an M.2 slot with more PCIe lanes. The first is what would speed up text generation; the second would shorten model loading and help with video. Without them, the HAT+ 2 will remain a useful tool with a clear structural ceiling.

## VII. Conclusions Without Euphemisms

There are four questions that determine hardware selection, and only one of them is technical:

**1. Does the model live alongside the data?** CPU with AMX. The cost of moving data across the network exceeds any advantage from specialized compute.

**2. Is maximum flexibility needed for active research or heterogeneous production?** NVIDIA GPU, with TensorRT-LLM and vLLM. The CUDA ecosystem is a de facto monopoly, and in many contexts it is the right resource. Just don't commit at peak prices.

**3. Is the product large-scale, predictable, high-volume inference?** TPU. The reported Midjourney migration suggests the switch can pay off, but measure your own workload before committing.

**4. Must compute happen on-device, without cloud, under energy constraints?** Edge AI with the appropriate accelerator. Pi 5 + Hailo-10H for low-cost projects with a budget of a few watts. Jetson AGX Orin when CUDA is a hard requirement and the energy budget allows 60W.

What the industry learned in 2026 — and should have learned earlier — is that the right hardware is not the most powerful. It is the one that matches the problem topology to the silicon architecture without wasting energy or budget on capabilities that will never be used. Ubiquitous AI will not come from larger data centers. It will come from more honest hardware.

## Quick Reference: Hardware Decision Tree

**Selection Guide by Workload Profile**

| **If your case is…** | **Primary choice** | **Main reason** |
| --- | --- | --- |
| Inference next to a database or ERP | CPU + AMX (Xeon 6) | Avoids network latency, lower TCO without idle GPU |
| Research, changing models, legacy CUDA | GPU NVIDIA (Blackwell/Hopper) | Maximum flexibility, mature TensorRT ecosystem |
| Massive inference, high volume, predictable batch | Google TPU v6/v7 | Can lower the cost per request at scale; measure it with your own workload |
| Edge vision, heavy robotics, CUDA required | NVIDIA Jetson AGX Orin | 275 TOPS, complete JetPack ecosystem |
| Efficient industrial edge, 10–15 W | SiMa.ai MLSoC | Low energy per inference in vision (MLPerf v3.0) |
| Local SLM, privacy, fast prefill, low cost | Raspberry Pi 5 + Hailo-10H | 320 ms TTFT (reported by Hailo), 8 GB dedicated memory, $0 cloud |

---
author: Carlos Daniel Jiménez
date: 2026-04-05
lastmod: 2027-01-01
editorialNote:
  date: "January 1, 2027"
  text: "Two more studies of the Raspberry Pi accelerator were added, and one of them contradicts the essay's first example. On December 22, 2026, the Midjourney figures were attributed to press reports, details without a primary source were removed, and the H100 prices were given their sources."
title: "CPU, GPU, TPU, or Edge: When AI Writes, Memory Is Usually the Limit"
draft: false
description: "On a Raspberry Pi 5, a 40 TOPS accelerator wrote slower than the CPU in one independent study and faster in another. How to compare chips when memory is the limit."
categories: ["Engineering", "LLMOps"]
tags: ["cpu", "gpu", "tpu", "edge-ai", "inference", "deep-learning", "nvidia", "hardware", "raspberry-pi", "gcp", "hailo", "edge-computing"]
images: ["/img/social/inference-hardware.png"]
socialImageAlt: "CPU, GPU, TPU, or Edge: When AI Writes, Memory Is Usually the Limit"
readerGuide:
  summary: "An accelerator can out-calculate a CPU many times over and still write more slowly, because generating text usually runs into the limits of memory. This tour of CPUs, GPUs, TPUs, and edge devices looks at where the time and the money go in each."
  scope: "Published in April 2026 and revised in January 2027, with vendor data, press reports, and published studies. Check current prices and spec sheets, and measure your own workload, before you buy. All the measurements are other people's."
---

Put a Hailo-10H accelerator on a Raspberry Pi 5 and you have 40 TOPS, forty trillion operations a second, to spend on a small language model. In the vendor's benchmark, with Qwen2.5-1.5B, the first token (a word or a piece of one) arrives in 320 milliseconds; the Pi's own CPU takes 2,039. You'd expect the rest of the answer to follow just as quickly. But when [an independent study](https://dl.acm.org/doi/pdf/10.1145/3812836.3814998) timed a sibling model, Qwen2-1.5B, while it was writing, it found the opposite: 7.8 tokens per second on the accelerator, 12.7 on the CPU.

Both results can be true. They're separate tests, and each one clocks a different moment of the work: the first, how long the answer takes to start; the second, how fast it comes out. A board this small makes it easy to see where the model spends its time, and that's what you need to know before choosing between a rack of NVIDIA cards, a Google pod, and the server you already own.

## <span id="the-accelerator-starts-sooner-and-writes-slower"></span>The accelerator starts sooner and, in one study, writes slower

A language model answers in two stages. First it reads the prompt. That stage is called *prefill*, and since many tokens can go through in parallel, it's dense, predictable arithmetic, the kind an accelerator was made for. Then it writes. *Decode* moves one token at a time, because each token depends on the one before it, and producing each of them means going through nearly all of the model's weights. Imagine a scribe who writes at lightning speed but has to page through an entire book before setting down each word. Past a certain point, what slows him down is turning the pages.

On the Raspberry Pi, the pages turn at the speed of memory. The board that carries the Hailo, the AI HAT+ 2, came out in the first quarter of 2026 with 40 TOPS in INT4 and 8 GB of its own LPDDR4X, where the weights and the KV-cache (what the model stores about the text so far) live without taking RAM from the Pi. The theoretical peak of that memory is about 17 GB/s, close to what the Pi's own RAM can do. The study does the math: a 1.5-billion-parameter model at 4 bits weighs about 0.75 GB, and if all of it has to be read for every token, you get at most about 22 tokens per second at that speed. More TOPS wouldn't raise the ceiling.

| **What is measured** | **Pi 5 CPU** | **Hailo-10H** | **Who measured it** |
| --- | ---: | ---: | --- |
| First token (TTFT), Qwen2.5-1.5B at 4 bits, 96 context tokens | 2,039 ms | 320 ms (−84%) | [Hailo, published by Raspberry Pi](https://www.raspberrypi.com/news/when-and-why-you-might-need-the-raspberry-pi-ai-hat-plus-2/) |
| Writing, Qwen2-1.5B | 12.7 tokens/s | 7.8 tokens/s | [Edge-LLM-Bench](https://dl.acm.org/doi/pdf/10.1145/3812836.3814998) |
| System energy per token, average across the models tested | 1,101 mJ | 660 mJ | Edge-LLM-Bench |

The first row is the vendor's own measurement, taken against llama.cpp on the CPU, and it has the Hailo reaching the first token 6.4 times faster. The study couldn't confirm it, because Hailo's server buffers its output and hides the moment the first token comes out. The other two rows are the study's. The CPU wrote faster on all four of the 1.5-billion-parameter models they tried; on a 1-billion model there was no clear difference.

Another study found the opposite. [Renney and colleagues](https://arxiv.org/html/2604.24785) measured between 1.5 and 6.3 tokens per second on the Hailo with models of 1.5 billion parameters, and about 0.3 on the CPU. They divide by the total time, waiting included, but the wait doesn't explain a CPU some forty times slower than in the first study, and the paper doesn't explain it. [A third one](https://arxiv.org/html/2603.23640v1) didn't test the CPU and got 6.9 on the Hailo with Qwen2.5-1.5B. The Hailo reaches 7.8, 6.3, and 6.9 tokens per second in the three; what decides who wins is the CPU's figure, which changes a great deal from one setup to the other. On your own board, measure both.

Both speeds fall short of the ceiling. The ceiling helps explain why 40 TOPS don't show up in the writing, but not why the Hailo should end up behind the CPU as well. The authors point to the cost of moving data between the Pi and the board, which they didn't measure on its own. The third study blames the memory on the board instead, and says the link doesn't seem to be the limit. Neither one isolated the cause.

That data travels over a single lane. The Raspberry Pi 5 exposed a native PCIe bus, which the Pi 4 didn't, so it can talk to specialized hardware directly instead of going through the USB bridge. Inside there are two paths. One with four lanes, PCI domain 0002, runs to the RP1 chip, which handles USB 3.0, Gigabit Ethernet, and GPIO; the other, domain 0001, has a single lane and reaches the external connector and the HAT. Officially that's PCIe Gen 2.0. Raspberry Pi doesn't certify the Pi 5 for Gen 3.0, although the AI HAT+ 2 turns it on, for 8.0 GT/s and a theoretical maximum of about 1 GB/s in each direction. You'll notice that lane when you load a model or move images and video. It should matter much less while text is being written, since the weights are already on the HAT and don't have to cross it for every token. That's reasoning from the design, and it agrees better with the third study than with the first.

So the HAT makes sense when the prompt is long and the answer short, or when the Pi has other work to do while the model writes: it leaves the CPU free and, on average, uses a good deal less energy per token. It's also a candidate for text or audio embeddings (turning them into numbers that can be compared) and for visual detection, which are dense arithmetic too, though none of these tests measured them. If all you want is faster text, try the CPU first.

In the next Raspberry Pi, what would help most is memory: more of it (32 GB) and, above all, faster, because that's what would speed up the writing when the model runs on the CPU. An M.2 slot with more PCIe lanes could shorten loading times and leave more bandwidth for video. The HAT's ceiling wouldn't move with that RAM, though, because it uses its own.

> **Installation note.** The AI HAT+ 2 turns on Gen 3.0 by itself, so you don't need `dtparam=pciex1_gen=3` in `config.txt`. The driver and the HailoRT runtime come in the `hailo-h10-all` package (install `dkms` first), which can't coexist with `hailo-all`, the package for the Hailo-8 boards ([official documentation](https://www.raspberrypi.com/documentation/computers/ai.html)).

## The H100 and the H200 tie on arithmetic

Data centers have a version of the same problem, with more zeros. In 2023, Nvidia published [What Is AI Computing?](https://blogs.nvidia.com/blog/what-is-ai-computing/), an account of how the GPU became the engine of AI. A model is a stack of layers of linear algebra, and within each layer the multiplications can run in parallel, so it's natural to assume that the best GPU is the one that multiplies the most. To serve a large model, you have to look at the memory as well:

| **Chip** | **VRAM** | **Bandwidth** | **TFLOPS, dense FP8** | **Differentiator** |
| --- | --- | --- | --- | --- |
| **[NVIDIA B200](https://lenovopress.lenovo.com/lp2226-thinksystem-nvidia-b200-180gb-1000w-gpu) (Blackwell)** | 180 GB HBM3e | 7.7 TB/s | 4,500 | Maximum flexibility, CUDA |
| **[NVIDIA H200](https://www.nvidia.com/en-us/data-center/h200/) (Hopper)** | 141 GB HBM3e | 4.8 TB/s | ~1,979 | Established clusters |
| **[NVIDIA H100](https://www.nvidia.com/en-us/data-center/h100/) (reference)** | 80 GB HBM3 | 3.35 TB/s | ~1,979 | Active secondary market |

The FP8 figure is the dense one. NVIDIA's pages usually show the one that takes advantage of sparsity, which is double (3,958 for the H100 and the H200). Either way, the two cards are even. What separates them is memory, up from 80 to 141 GB and from 3.35 to 4.8 TB/s, and that's what inference with large models notices most, for the same reason as on the Raspberry Pi.

HBM is memory stacked next to the chip, much faster than a server's ordinary RAM. The B200's dense FP8 rate is a bit more than twice the H200's, and the card carries 180 GB of HBM3e as sold in HGX servers (NVIDIA announced 192 GB). In the full rack, the GB200 NVL72, 72 accelerators work as one, packing in so much power that direct liquid cooling is the minimum requirement. A data center built around air cooling has to be adapted before it can take one.

## Serving is the bill that never ends

Training a model is expensive, but you pay for it once. Serving it costs money every time someone uses it, including at three in the morning, and if the hardware is rented by the hour, the meter keeps running when nobody is using it at all.

A Barclays Research estimate, [reported by Primitiva](https://primitiva.substack.com/p/all-you-need-to-know-about-inference), gives a sense of scale: the compute to train the GPT-4 series cost about $150 million, and GPT-4's cumulative inference bill was projected to reach $2.3 billion by the end of 2024, about **15 times** as much. That's one estimate for one very heavily used model, and your ratio will depend on how much yours gets used. It's worth working out before you choose the hardware.

Part of the bill usually pays for machines sitting still. Cast AI found an [average GPU utilization of 5%](https://cast.ai/reports/kubernetes-optimization-report/) in the Kubernetes clusters it analyzed: when traffic is sporadic, the card is idle most of the time while the billing clock keeps going. The hourly price moves around too. An H100 went from roughly $8 an hour at the peak to about $2–3.50, a drop of between 56% and 75% ([Introl](https://introl.com/blog/gpu-cloud-price-collapse-h100-64-percent-drop-2025), [Latent Space](https://latent.space/p/gpu-bubble)), and then rates partly recovered in late 2025 and early 2026. Companies that signed long contracts at the peak ended up paying far more than the market that followed.

## Next to the data, a CPU skips the trip

Think of a model that works right alongside a database, an ERP, or a system of record. Move it to a GPU cluster and every query has to go out over the network and back. When that round trip takes longer than the time a GPU would save you, you're better off staying on the same server, with the CPU you already pay for to run the rest of the application.

CPUs never left AI, whatever people say about a comeback, and today's come with hardware built for it. Intel's Xeon 6 chips with P-cores, Granite Rapids, have Advanced Matrix Extensions (AMX) in every one of those cores, which multiply matrices where AVX-512 worked on vectors. In MLPerf Inference v6.0, a Lenovo server with two Xeon 6787P processors and no GPU served Llama 3.1 8B at [about 282 tokens per second](https://lenovopress.lenovo.com/lp2414-sr650-v4-scalable-enterprise-ai-performance-in-mlperf-60) in the Server scenario, added up across all the requests it was handling. That's enough for modest traffic, though not to replace a GPU cluster.

Memory has historically been the limit here too. MRDIMM modules at 8,800 MT/s ease it, without reaching the bandwidth of a GPU's HBM, and UPI 2.0 interconnects at 24 GT/s carry data from one processor to the other. Software helps from another direction. PyTorch 2.6 moved Float16 support on x86 to beta, including `torch.compile` with the Inductor backend, and since a Float16 number takes half the bytes of a Float32, there's half as much to read.

## People stay on GPUs for the software

What keeps people on NVIDIA is CUDA, twenty years of compilers, libraries, and documentation that no competitor has matched. To switch cards you just buy another one; to leave CUDA, a team has to learn a different way of working.

Much of that software works on the two stages we saw on the Raspberry Pi. Besides fusing layers and tuning kernels, TensorRT lets you use low-precision formats (INT8, FP4) that give up little accuracy and leave fewer bytes to read for each token. PagedAttention, which came from the open-source project vLLM, avoids nearly all KV-cache fragmentation. And Triton Inference Server can split prefill from decode, so that a long prompt gets less in the way of people who are already receiving their answer.

All of that works for models that have little in common, which is why the GPU is the default in research. When inference is massive and always the same, some of the flexibility goes to waste: dynamic branching starts to weigh, along with redundant copies over PCIe between host and card, and a specialized chip can get more tokens out of each watt.

## TPUs are built for traffic that never stops

Google built TPUs for its own systems, search, recommendation, and translation, where inference never pauses, and you can see it in the design. Matrix multiplications go through systolic arrays, grids of arithmetic-logic units that the data crosses in lockstep, so dot products are computed without a trip back to external memory for every operation. The bet is that, under continuous load, each operation will take less energy than it would on a general-purpose GPU.

It shows in the two generations that were on offer when I wrote this, in April 2026. Trillium (TPU v6) adds SparseCore v3, an accelerator dedicated to the embedding tables behind recommendation systems, and Ironwood, the v7, scales to pods of 9,216 chips joined by an optical network that can be reconfigured to route around some failures, which helps when the service can't stop. That same month Google [announced an eighth](https://blog.google/innovation-and-ai/infrastructure-and-cloud/google-cloud/eighth-generation-tpu-agentic-era/), split into a chip for training, the TPU 8t, and one for inference, the TPU 8i. They aren't compared here.

The example everyone cites for moving to TPUs is Midjourney, and it's worth reading slowly, because with convenient assumptions any cost argument works out. According to reporting first attributed to [The Information](https://www.theinformation.com/articles/midjourney-profitable-chasing-hardware-dreams-can-survive-google) and repeated by secondary sources such as [36Kr](https://eu.36kr.com/en/p/3826038055932547), the company moved its main inference cluster from NVIDIA GPUs to TPU v6e in 2025, and its monthly inference spend fell from about $2.1 million to under $700,000, a cut of about two thirds. The numbers come from the press, not from Midjourney or Google. With that caveat, the case suggests that depending on a single GPU vendor can get expensive, and that the alternative is viable.

The old objection was all that code written for CUDA, and that barrier is lower than it used to be. XLA compiles the computation JAX captures as a whole, fuses hundreds of operations into super-operators, and drops redundant transfers, while primitives like *pmap* and *shard_map* spread the same code over many chips with few changes. If you'd rather stay in PyTorch, there's Torchax, vLLM, and PyTorch/XLA 2.6, whose *scan* operator (inspired by *jax.lax.scan*) avoids the endless compile times that decode loops used to cause in large models. "We can't migrate because of the code" no longer works as an automatic answer.

## At the edge, energy is what runs short

Some applications can't wait for the cloud, and not all for the same reason. With a self-driving car or a surgical robot, the problem is latency. An industrial inspection may have no connection, and a security camera may not be allowed to send its footage anywhere. The field has moved away from squeezing hundred-billion-parameter models into miniature devices, and works instead with small language models (SLMs) and models that also read images (VLMs), which run on anything from a few watts to a few tens of watts.

Those watts are all there is. An inspection drone runs on a battery, and every watt spent on computing comes out of its flight time. A fanless enclosure has to shed heat on its own; when it can't keep up under sustained load, the chip slows itself down (*thermal throttling*), the frame rate drops, and the promised latency is at risk.

That leaves two ways out, computing less or moving less data. For the first, an early-exit network stops after the first few layers once its confidence passes a threshold, and DVFS (Dynamic Voltage and Frequency Scaling) lowers the chip's voltage and frequency when the task doesn't need more. For the second, Sony's IMX500 sensor runs inference on its own chip, stacked with the pixels, and can hand over the result instead of the frame.

| **Platform** | **Performance** | **Typical Power** | **Where it fits** |
| --- | --- | --- | --- |
| **NVIDIA Jetson AGX Orin** | 275 TOPS | 15–60 W | Industrial robotics, sensor fusion, when CUDA is a hard requirement |
| **Axelera Metis M.2 Max** | Up to 214 TOPS | 5–11 W (configurable) | High-resolution multi-camera, VLMs, visual IoT at scale |
| **NVIDIA Jetson Orin Nano** | 40–67 TOPS | 7–25 W | Drones, autonomous cameras, CUDA heritage in small form factor |
| **SiMa.ai MLSoC** | 50 TOPS | 10–15 W | Industrial edge where every milliampere counts |
| **Hailo-10H** | 40 TOPS (INT4) | 2.5 W typical, 8 W TDP | Local SLMs, fast prefill, private generative AI |
| **Hailo-8 / 8L** | 26 / 13 TOPS | 2.5 / 1.5 W typical | Always-on vision, low-cost smart cameras |

The TOPS are each manufacturer's peak figures, not always at the same precision, so they don't rank the chips by themselves. SiMa.ai stands out for energy per inference: in MLPerf Inference v3.0, on ResNet-50 Single Stream, it used [15.29 mJ against 22.19 mJ for the AGX Orin](https://sima.ai/blog/sima-ai-wins-mlperf-closed-edge-resnet50-benchmark-against-industry-ml-leader/). The Hailo family turns up mostly in vision. Husqvarna's Automower 430X and 450X NERA robotic mowers [use a Hailo-8](https://hailo.ai/resources/industries/robotics/smarter-autonomy-at-the-edge-husqvarna-automower-with-hailo-8/) to process it on the machine itself, and B&R's smart cameras [use one too](https://www.br-automation.com/en/about-us/press-room/ai-enhanced-machine-vision-09-11-2022/), to run deep learning inside the camera and read text on products, for example. In both cases the chip is built into the manufacturer's own hardware, with no Raspberry Pi in sight.

## Four questions before you buy

None of these architectures wins every time. Before comparing prices, answer four questions about your own workload.

**Does the model live next to the data?** Start your tests on a CPU with AMX, on that same machine, especially if traffic is light and you couldn't keep a GPU busy.

**Are you doing research, or running very different models side by side?** An NVIDIA GPU, with TensorRT-LLM and vLLM. CUDA is a de facto monopoly and, in many contexts, also the right tool. Just don't commit while prices are at their highest.

**Is it large-scale inference, predictable and nonstop?** A TPU, once you've tried it with your own workload. What's been reported about Midjourney suggests the switch can be worth it.

**Does it have to run on the device, with no cloud and a tight energy budget?** An edge accelerator: a Pi 5 with a Hailo-10H if the project is low-cost and there are a few watts to work with, a Jetson AGX Orin if CUDA is a requirement and you can spend up to 60 W.

That gives you a candidate. Before you pay for it, run your own model with your own prompts and write down, separately, how long it takes to read, how fast it writes, how much energy it uses, and how many hours go by with nobody asking it anything.

## Quick reference

| **If your case is…** | **Primary choice** | **Main reason** |
| --- | --- | --- |
| Inference next to a database or ERP | CPU + AMX (Xeon 6) | Skips the trip over the network and, with light traffic, leaves no GPU sitting idle |
| Research, changing models, legacy CUDA | GPU NVIDIA (Blackwell/Hopper) | Maximum flexibility, mature TensorRT ecosystem |
| Massive inference, high volume, predictable batch | Google TPU v6/v7 | Can lower the cost per request at scale; measure it with your own workload |
| Edge vision, heavy robotics, CUDA required | NVIDIA Jetson AGX Orin | 275 TOPS, complete JetPack ecosystem |
| Efficient industrial edge, 10–15 W | SiMa.ai MLSoC | Low energy per inference in vision (MLPerf v3.0) |
| Local SLM, privacy, fast prefill, low cost | Raspberry Pi 5 + Hailo-10H | 320 ms TTFT (reported by Hailo), 8 GB dedicated memory, no cloud bill |

## The CPU's figure is still unexplained

From the Raspberry Pi to the data center, TOPS and TFLOPS said less than the memory did. The H100 and the H200 tie at about 1,979 TFLOPS in dense FP8, and what separates them is how much they hold and how fast they read it. On the Pi, the first study puts the ceiling for a 1.5-billion-parameter model at about 22 tokens per second, and more TOPS wouldn't raise it. Comparing TOPS there would have picked the slower writer.

The Hailo's top figures are close in all three studies: 7.8, 6.3, and 6.9 tokens per second. The CPU goes from 12.7 in the first to about 0.3 in the second, and that swing is what decides who wins. The second study counts the wait in its average, but the wait doesn't cover a gap of some forty times, and the paper doesn't explain the rest. All these measurements are other people's, so I can't settle it here. Anyone with a Pi 5 and the HAT can help, by timing the same model on the CPU and on the Hailo and writing down the setup.

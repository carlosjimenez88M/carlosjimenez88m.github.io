---
author: Carlos Daniel Jiménez
title: "Edge Computing and Edge ML: Raspberry Pi 5 or Jetson Nano?"
date: 2024-10-14
description: "A brief introduction to edge computing and edge machine learning, and what each board is suited for."
categories: ["Edge Computing"]
tags: ["raspberry-pi", "jetson-nano", "edge-ai", "iot"]
series:
  - edge computing
images: ["/img/social/edge-computing.png"]
socialImageAlt: "Edge Computing and Edge ML: Raspberry Pi 5 or Jetson Nano?"
---

Push a Raspberry Pi 5's CPU hard and the board draws about 10 W. NVIDIA specifies 5 to 10 W for the Jetson Nano. With numbers that close, you might expect to be able to swap one for the other, but each has its strength in a different place: the Pi in a fast CPU, the Nano in a GPU with 128 CUDA cores and an older CPU beside it.

![A Jetson-class carrier board, an M.2 Wi-Fi card with antenna cable, and tools on a desk mat](/img/legacy/edge-computing.jpeg)

Data scientists usually have three ways to put a product into production: the cloud, edge computing, and the more recent variant, edge machine learning. These two boards belong to the last two, and to choose between them you first need to know where your model is going to do its math.

## The edge starts once the model has learned

In a [lecture in February 1947](https://www.vordenker.de/downloads/turing-vorlesung.pdf), Alan Turing said: "What we want is a machine that can learn from experience." That learning is usually over by the time the board comes in. First an ETL process has to produce an artifact, the data the model is going to learn from. Then the model is trained. Inference comes last, when somebody uses the model to make a decision, and that's the part the edge takes out of the cloud.

The cloud is the most popular choice because it saves you from buying GPUs or building a data center. It gets harder when you can't count on an internet connection, when power is scarce, or when the conditions in which you capture the information matter. **Edge computing** processes data near the device that captures it, which ties it to computer vision, NLP, audio classification, and IoT. When I say **edge machine learning**, I mean doing that with a GPU, which gets through more operations per second. The Raspberry Pi sits closer to the first, the Jetson Nano to the second.

## The Raspberry Pi 5 runs the model on its CPU

That CPU is a quad-core ARM Cortex-A76 at 2.4 GHz, a clear step up from earlier Pis. The board has a GPU too, the VideoCore VII, but it's designed for graphics and has no CUDA, so models normally run on the CPU or on an external accelerator.

It's perfect for software development and IoT. It has recently become popular for computer vision as well, within its limited power: with an inference accelerator like the Coral TPU, YOLO-based solutions can perform well, while more complex deep learning is too much for it.

## The Jetson Nano runs it on 128 CUDA cores

The Nano's GPU is a Maxwell with 128 CUDA cores, made for parallel computing, and the board is designed for deep learning and DeepStream. Its CPU is a quad-core ARM Cortex-A57 at 1.43 GHz, older and slower than the one in the Pi 5. You'll notice if the CPU is what holds your work up.

Memory is the other limit: 4 GB. For small deep learning models, computer vision above all, this board is a reliable companion. For LLMs it falls short, and there I would look at a Jetson Orin-class board, such as the Orin Nano Super with 8 GB.

## Watts and cache don't tell them apart

Raspberry Pi measured [about 3 W idle and 10 W under heavy CPU load](https://www.raspberrypi.com/news/reducing-raspberry-pis-carbon-footprint-with-the-right-low-power-modes/) on the Pi 5, with its fan fitted. The Nano's [5 to 10 W](https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-nano/product-development/) is the manufacturer's specification for the module. You can't compare a measurement and a specification down to the last watt, but it's enough to see that the two boards are in a similar range.

Cache, the small, fast memory a CPU keeps close at hand, comes out much the same. The Nano has 2 MB of level 2 (L2). The Pi 5 has 2 MB as well, split into 512 KB per core, plus a shared level 3 (L3). And both boards depend on Linux, which is essential for MLOps.

## Start from your workload, then measure it

If you're going to develop software, build something for IoT, or run a model the CPU can handle, start with the Raspberry Pi 5. If you have a small deep learning model that takes advantage of CUDA and fits in 4 GB, start with the Jetson Nano.

Then measure. How many frames per second you get depends on the model, its size, and the image resolution, and no spec sheet will list your combination. The test will cost you one board and the work of setting it up with your own model and your own images. Run it before you buy the rest.

Until next time!

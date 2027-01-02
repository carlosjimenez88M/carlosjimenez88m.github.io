---
author: Carlos Daniel Jiménez
title: "Raspberry Pi 5 or Jetson Nano: Similar Watts, Different Jobs"
date: 2024-10-14
lastmod: 2027-01-01
description: "A 2024 comparison of two small boards. NVIDIA has retired the Jetson Nano kit; what still helps is how to choose between a fast CPU and a CUDA GPU."
categories: ["Edge Computing"]
tags: ["raspberry-pi", "jetson-nano", "edge-ai", "iot"]
series:
  - edge computing
images: ["/img/social/edge-computing.png"]
socialImageAlt: "Raspberry Pi 5 or Jetson Nano: Similar Watts, Different Jobs"
editorialNote:
  date: "January 1, 2027"
  text: "NVIDIA lists the Jetson Nano Developer Kit as [end of life](https://developer.nvidia.com/embedded/lifecycle), and the module as available through January 2027. If you're buying a board today, look at the Jetson Orin family in its place. The reasoning about CPU, GPU, and memory hasn't changed."
readerGuide:
  summary: "A comparison from October 2024. It still helps you decide whether your model needs a fast CPU or a CUDA GPU, but not which board to buy today."
  scope: "An introduction from October 2024, built from manufacturers' specifications and one measurement by Raspberry Pi. I don't compare the speed of the two boards with the same model."
---

Push a Raspberry Pi 5's CPU hard and the board draws about 10 W. NVIDIA specifies 5 to 10 W for the Jetson Nano. With numbers that close, you might expect to be able to swap one for the other, but each has its strength in a different place: the Pi in a fast CPU, the Nano in a GPU with 128 CUDA cores and an older CPU beside it. CUDA is NVIDIA's platform for using its graphics processors (GPUs) for general calculations, such as those of a neural network.

![A Jetson-class carrier board, an M.2 Wi-Fi card with antenna cable, and tools on a desk mat](/img/legacy/edge-computing.jpeg)

Data scientists usually have three ways to put a product into production: the cloud, edge computing, and the more recent variant, edge machine learning. These two boards belong to the last two, and to choose between them you first need to know where your model is going to do its math.

## The edge starts once the model has learned

In a [lecture in February 1947](https://www.vordenker.de/downloads/turing-vorlesung.pdf), Alan Turing said: "What we want is a machine that can learn from experience." That learning is usually over by the time the board comes in. First an ETL process (extract, transform, load) has to produce the data the model is going to learn from. Then the model is trained. Inference comes last, when somebody uses the model to make a decision, and that's the part the edge takes out of the cloud.

The cloud is the most popular choice because it saves you from buying GPUs or building a data center. It gets harder when you can't count on an internet connection, when power is scarce, or when the conditions in which you capture the information matter. At the Yale School of Medicine, for example, I built a system that transcribed medical consultations on a local device, so the audio didn't leave the consulting room. **Edge computing** processes data near the device that captures it, which ties it to computer vision, language processing (NLP), audio classification, and connected devices (IoT). **Edge machine learning** is running a model there, with or without a GPU. With a GPU there are more operations per second to work with, and that's where the Jetson Nano comes in.

## The Raspberry Pi 5 runs the model on its CPU

That CPU is a quad-core ARM Cortex-A76 at 2.4 GHz, a clear step up from earlier Pis. The board has a GPU too, the VideoCore VII, but it's designed for graphics and has no CUDA, so models normally run on the CPU or on an external accelerator.

It works well for software development and IoT. It's also used for computer vision, within its limited power. An external inference accelerator helps with detection models such as YOLO, which find objects in an image; more complex deep learning is too much for it. In 2024 I suggested the Coral TPU here. Before you buy one, check that its library supports your version of Python: [on the Pi 5 it took a Python 3.9 environment](https://www.jeffgeerling.com/blog/2023/pcie-coral-tpu-finally-works-on-raspberry-pi-5/), older than the one in the system.

## The Jetson Nano runs it on 128 CUDA cores

The Nano's GPU is a Maxwell with 128 CUDA cores, made for parallel computing, and the board is designed for deep learning and for DeepStream, NVIDIA's video analysis toolkit. Its CPU is a quad-core ARM Cortex-A57 at 1.43 GHz, older and slower than the one in the Pi 5. You'll notice if the CPU is what holds your work up.

Memory is the other limit: 4 GB. For small deep learning models, computer vision above all, the board is enough. For language models (LLMs) it falls short, and there I would look at a Jetson Orin-class board, such as the Orin Nano Super with 8 GB.

## Watts and cache don't tell them apart

Raspberry Pi measured [about 3 W idle and 10 W under heavy CPU load](https://www.raspberrypi.com/news/reducing-raspberry-pis-carbon-footprint-with-the-right-low-power-modes/) on the Pi 5, with its fan fitted. The Nano's [5 to 10 W](https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-nano/product-development/) is the manufacturer's specification for the module. You can't compare a measurement and a specification down to the last watt, but it's enough to see that the two boards are in a similar range.

Cache, the small, fast memory a CPU keeps close at hand, comes out much the same. The Nano has 2 MB of level 2 (L2). The Pi 5 has 2 MB as well, split into 512 KB per core, plus a shared level 3 (L3). Both boards run Linux.

## What the spec sheets left undecided {#start-from-your-workload-then-measure-it}

Two boards with nearly the same power draw and the same 2 MB of L2 cache end up suited to different jobs, and one question separates them: where the model does its math. If the CPU can carry it, or if you're developing software or building something for IoT, that's the Raspberry Pi 5. If it's a small deep learning model that uses CUDA and fits in 4 GB, a Jetson Nano you already own will do.

The comparison of the chips has aged better than my recommendations. In 2024 this post recommended the Nano for every kind of AI, language models included, and the Coral TPU to speed up the Pi. Four gigabytes are too few for those models, NVIDIA has retired the Nano's kit, and on the Pi the Coral needed a Python older than the one in the system.

On speed I say less now than I did then. That first version also gave frames per second for both boards with YOLO, without saying which model size, what resolution, or where they'd been measured, so they're no longer here. No spec sheet lists your combination, and this post doesn't measure it either. If I were buying today I'd look at a Jetson Orin, and I'd get just one until my own model had run on it.

Until next time!

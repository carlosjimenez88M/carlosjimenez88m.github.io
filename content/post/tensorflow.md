---
title: "The TensorFlow I Met in Géron's Book Lost Ground to PyTorch"
date: 2025-05-12
lastmod: 2027-01-01
draft: false
description: "By 2022, almost 92% of the Hugging Face models available in only one of the two frameworks were in PyTorch. Why, and what to ask before choosing."
categories: ["MLOps", "Edge Computing"]
tags: ["tensorflow", "pytorch", "mlflow", "edge-ai", "deep-learning"]
images: ["/img/social/tensorflow-pytorch.png"]
socialImageAlt: "The TensorFlow I Met in Géron's Book Lost Ground to PyTorch"
readerGuide:
  summary: "An essay from May 2025. It still serves to understand why so much published work is in PyTorch, and what to ask before a team chooses a framework."
  scope: "An opinion essay from May 2025, with Google searches up to that month and model and paper counts from an analysis by AssemblyAI. Searches aren't usage. I haven't measured either framework here."
---

I own all three editions of *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow*, by Aurélien Géron, and I go back to them often, both as an MLOps engineer, when I'm optimizing models, and as an educator. Two questions from that book have stayed with me. How do you know when a model has reached its performance ceiling? And how do you update it when the data distribution shifts? It's also where I met TensorFlow, which I went on to use in my first edge machine learning projects, an area I'm still passionate about.

Here's what happened to that framework in Google searches from May 2020 to May 2025. The blue line is TensorFlow and the red one is PyTorch:

{{< figure class="wide" src="/img/comparative.png" alt="Google Trends chart of searches from May 2020 to May 2025: TensorFlow (blue) starts ahead, both run almost level through 2021 and 2022, and PyTorch (red) pulls ahead in 2023, peaks in 2024 and drops at the end while TensorFlow keeps falling" caption="Google Trends, searches from May 2020 to May 2025. The screenshot is from the Spanish interface: “Media” is the average." >}}

These are relative searches: 100 is the highest point of the period. The vertical line, in early 2022, marks a change in how Google collects the data, so the jump next to it may be partly that. TensorFlow was ahead in 2020, the two were almost level through 2021 and 2022, and PyTorch pulled clearly ahead during 2023. How does a well-documented framework with Google behind it lose that much ground?

## Too much friction between an idea and an experiment

TensorFlow 1.x used static graphs, which made debugging difficult, and its syntax lacked the clarity of idiomatic Python, so the learning curve was steep. TensorFlow 2.x fixed many of those problems, but TF1 projects didn't migrate smoothly, and that created more friction in the community. PyTorch had dynamic graphs, read like Python, and was easy to debug. When you're prototyping, what matters most is the time between an idea and its first experiment, and that's where it had the edge.

The lack of backward compatibility and the internal complexity both hurt, but to me the breaking point was the lack of Pythonic elegance. In a field where almost everyone writes Python, that weighed a lot.

## By 2022, the published models were in PyTorch

Of the Hugging Face models available in just one of the two frameworks, almost 92% were in PyTorch and about 8% in TensorFlow, according to [an analysis by AssemblyAI](https://www.assemblyai.com/blog/pytorch-vs-tensorflow-in-2023). In the eight research venues it looked at, PyTorch went from about 7% to almost 80% of the papers that use one of the two, in a few years. If you wanted to start from a published model, especially in NLP and later with LLMs, you'd most likely find it in PyTorch, and the hours you spent porting it to another framework came out of your time to experiment.

[The same analysis](https://www.assemblyai.com/blog/pytorch-vs-tensorflow-in-2023) gave TensorFlow the win on deployment, thanks to TensorFlow Serving and TensorFlow Lite. Having the better tools for getting to production wasn't enough to keep the researchers.

## OpenAI chose speed and shared code

Those percentages tell us where people went, but not why. In at least one case, the explanation is in writing. In [January 2020](https://openai.com/index/openai-pytorch/), OpenAI announced that it was standardizing on PyTorch. Until then it had picked a framework for each project based on its strengths, and settling on one would make it easier for the team to create and share implementations of its models. The main reason was to make large-scale research on GPUs more productive: in its work on generative modeling, the time between one iteration and the next had gone from weeks to days.

Neither reason has to do with which framework they liked better. They also left a door open, since they'd use a different one when there was a specific technical reason to.

Those two reasons, turned into questions, are what I'd ask a team that's about to choose a framework: how long it takes to get from an idea to a running experiment, and what stack it already shares.

## Google was moving to JAX, too

In parallel, Google was putting more of its research into JAX, its library for numerical computing on GPUs, and Flax, which adds neural networks to it. In May 2025 JAX hadn't reached mainstream adoption. What I saw from outside were two details: the official TensorFlow YouTube channel was publishing far less often, and newer Google research releases were being built with JAX. I read that as a move away from TensorFlow. I'm not citing a statement from Google here, because I don't have one.

Keras changed as well. Since version 3 it runs on TensorFlow, PyTorch, or JAX, and tools like Keras Tuner work with any of them. If Keras is the part you like, switching engines no longer means giving it up.

## PyTorch drops too, and Latin America still searches for TensorFlow

Something in the first chart caught my attention: PyTorch also goes down at the end, after its peak in 2024. I don't know if it has something to do with Rust, or with researchers and developers publishing less now that new model versions come out every day. I'd have to look into it.

The map by country caught my attention even more:

{{< figure class="wide" src="/img/tf2.png" alt="Google Trends map by country: TensorFlow (blue) leads in most of Latin America, India, Indonesia, Spain, Turkey, Ukraine and several African countries; PyTorch (red) leads in the United States, Canada, Russia, China and Australia. The list of regions with the most interest in TensorFlow shows Ecuador, Colombia, Iraq, Indonesia and Peru" caption="Google Trends by region, sorted by interest in TensorFlow. Part of the screenshot is in Spanish." >}}

TensorFlow, in blue, still leads the searches in most of Latin America, in the African countries with data, in India, and in part of Eastern Europe, such as Ukraine. The five places with the most interest in it are Ecuador, Colombia, Iraq, Indonesia, and Peru. These are searches, not usage in industry.

## On a team, taste comes later

TensorFlow didn't lack potential. It had Google behind it, good documentation, and the better tools for getting to production, and it still lost ground. As I read it, the gap opened earlier, between the idea and the first experiment: what people needed changed faster than the framework did. It isn't the first tool I've seen fade. R stayed mostly with statisticians and academics, and Flask has been giving way to FastAPI. TensorFlow's future might lie in areas like home automation and models that run on small devices.

I may personally enjoy working with TensorFlow, but in production environments, that choice could come at a cost if it's not aligned with the team's common stack.

What I can't explain yet is the map. Colombia, where I'm from, ranks second in interest in TensorFlow, between Ecuador and Iraq. It could be students following a course from years ago, or teams keeping alive a system they already had, and the searches don't tell them apart.

---
title: "Where to Start with MLOps If You're Coming from a Notebook"
date: 2024-06-15
lastmod: 2027-01-01
draft: false
description: "An index of the blog's MLOps posts: pipelines, MLflow, and Raspberry Pi, with a line on what each one covers."
categories: ["MLOps"]
tags: ["mlops", "machine-learning", "deployment", "mlflow"]
aliases:
  - /mlops/
images: ["/img/social/mlops-guide.png"]
socialImageAlt: "Where to Start with MLOps If You're Coming from a Notebook"
---

The same model, tested on the same 4,128 districts, is off by 20.40% on average when the data is prepared the way it was in training, and by 107.01% when the API prepares it its own way. Both runs finish without an error. MLOps, the work of getting a model into production and keeping it working, deals with gaps like that one.

The posts on this page were written between 2024 and 2026, at different depths, and you don't have to read them all. Start with the section closest to what you're doing. If you're coming from a notebook and don't know which one that is, read the first two in order.

## You want to repeat a run and get the same result

Start with [An Artifact Is a Contract Between Two Steps](/post/artifacts-designs/). It's the smallest example on the blog: one script that trains a classifier on the Iris dataset, its parameters declared with `argparse`, and an `MLproject` file that says how to run it. The idea to take with you is that an artifact is a contract between two steps. All you need is to be able to read Python.

## You have the steps and need them to become a system

The *Anatomy of an MLOps Pipeline* series takes a housing price model from downloading the data to serving predictions. It assumes you already know how to train models, it's long, and Parts 1, 3, and 4 describe the repository as it was in February 2026. Read it in order the first time:

1. [Part 1: gradient boosting won and a random forest got registered](/post/anatomia-pipeline-mlops-part-1-en/). Seven steps, each in its own folder, and what they leave in writing: how missing data was filled in, which model won the saved comparison, and which one was registered.
2. [Part 2: the last link between a price and its data didn't match](/post/anatomia-pipeline-mlops-part-2-en/). How to get from an API response back to the model, the search, and the data, with a run from December 2026.
3. [Part 3: the same price for 880 rooms as for 80](/post/anatomia-pipeline-mlops-part-3-en/). Where the 107.01% comes from, how it gets back down to 20.40%, and which test would have caught it.
4. [Part 4: the drift check compares the dataset with itself](/post/anatomia-pipeline-mlops-part-4-en/). What to save from the first request so you can tell whether a deployed model still works, and how the API starts when MLflow is down.

If you already have a model behind an API, go straight to Part 3 and compare how you prepare the data in training with how you prepare it when you serve.

## Your model is an LLM and what changes is the prompt

An LLM is a large language model, and the prompt is the instructions you give it. Read [A Perfect Score in MLflow with One of Three Replies Wrong](/post/2026-09-08-mlflow-prompt-engineering/) first. It covers versioning a prompt, evaluating it, and deciding what evidence it needs before it's released. It uses MLflow 3.16.0 and synthetic documentation, so it teaches a workflow and doesn't report improvements measured in production.

Two other posts from September 2026 apply MLflow to an experiment with agents, and they go together. [An Agent Saw Only the End of Abbey Road and Answered Anyway](/post/2026-09-11-langgraph-mlflow-album-memory/) compares four ways of giving an agent memory across 144 answers about music albums. [Thirteen Model Calls for One Question About Papa Roach](/post/2026-09-11-memory-is-not-context/) is the second part, and it follows the full cost of an answer: 2,326 tokens (pieces of text) of memory in the final context, out of 19,831 across thirteen calls.

[In MLflow, a Judge That Says Yes to Everything Also Gives a 1.0](/post/mlflow_genai/), from October 2025, is the earlier overview, with short snippets on tracing, evaluation, and versioning. It's useful for a quick look at the vocabulary. For current work, use the September 2026 posts.

## You want a machine of your own to practice on

A Raspberry Pi 5 is enough to run MLflow and Docker at home. [A Raspberry Pi 5 Behind the iPad](/post/mlops_raspberrypi5/) is the installation, step by step, with its commands revised in December 2026, up to opening VS Code from an iPad. Then [What Fits on a 16 GB Raspberry Pi 5, and How to Time It](/post/mlops-servers-raspberry/) explains what fits in 16 GB and how to measure a language model's writing speed on it. That board cost $120 when I wrote it and has cost $385 since November 2026. You can read these two whenever you like; the rest of the page doesn't depend on them.

## You're choosing a framework for a team

[The TensorFlow I Met in Géron's Book Lost Ground to PyTorch](/post/tensorflow/) stands on its own. It goes over what happened to TensorFlow between 2020 and 2025, and takes two questions from OpenAI's case to ask before you choose: how long your team needs to get from an idea to a running experiment, and what stack it already shares.

## What these posts keep running into

The gap at the top of this page isn't the only one that arrived without an error. In Part 1 of the series, January's random forest reached the registry without anyone asking which algorithm had won. In Part 2, the trail from a price back to its data broke at the last link. In Part 4, the drift check compares two parts of the same dataset, so it has nothing to find. None of the three announced itself, and the first two came to light when one record was compared with another.

Two gaps were still open in the code in December 2026: the algorithm was chosen on the test data, and the API didn't store the requests it answered.

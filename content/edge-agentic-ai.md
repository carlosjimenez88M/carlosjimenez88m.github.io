---
title: "Edge + Agentic AI"
layout: "hub"
description: "How edge machine learning, constrained hardware, and agentic AI intersect with practical AI system design."
hubTitle: "Posts on edge ML, inference, hardware, and autonomy"
hubDescription: "The pieces that connect constrained hardware, inference architecture, and the operational side of agentic systems."
hubCategories: ["Edge Computing"]
hubTags: ["edge-ai", "edge-computing", "raspberry-pi", "jetson-nano", "iot", "inference", "hardware", "hailo"]
---

## Why this matters

Most AI writing quietly assumes abundant cloud compute, stable connectivity, and a single centralized system boundary.

I am interested in a different class of problem: what happens when intelligence has to run closer to the device, under tighter hardware budgets, or inside workflows where autonomous components must coordinate under real constraints.

This is where **edge machine learning** and **agentic AI** become part of the same conversation.

On the edge, the questions are about latency, thermals, memory, power, offline behavior, deployment surface, and inference economics. In agentic systems, the questions shift toward context transfer, coordination, observability, recovery, and software architecture between semi-autonomous components.

Put differently: one line is constrained by hardware, the other by distributed cognition. Both are engineering problems.

---

## Reading path

### Start with the system boundary

- [AI Architecture - Notions on Training and Inference](/post/2026-04-05-ai-architecture-training-inference/)

### Then move to edge computing directly

- [Edge Computing and Edge Machine Learning](/post/edge-computing/)
- [Raspberry Pi 16GB, Servers, and MLOps](/post/mlops-servers-raspberry/)
- [MLops into Raspberry Pi 5](/post/mlops_raspberrypi5/)

---

## Open questions

- **Edge ML as production engineering:** which deployment, monitoring, and update practices hold up on small devices?
- **Inference under constraint:** when does local inference justify its cost, and what does it give up?
- **Agents beyond demos:** how do coordination, monitoring, and recovery behave when steps fail?
- **The overlap:** what changes when an agent's memory and inference run close to the device?

The posts above are earlier, practical notes rather than measured studies. For agent memory and trajectory costs measured end to end, read [Memory Is Not Context](/post/2026-09-11-memory-is-not-context/).

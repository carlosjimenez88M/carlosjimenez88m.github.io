---
title: "Work with me"
layout: "work"
hideMeta: true
ShowToc: false
description: "I review assistants and agents that answer from your documents: which answers are supported, which fail, and whether adding memory or a reranker improves them."
heroTitle: "I check whether your AI was given the passages it cites, and whether they back it up."
heroLead: "I read, one by one, the answers of assistants and agents that work from your documents (RAG), so you can decide whether to open them to more people or change something."
contactUrl: "mailto:danieljimenez88m@gmail.com?subject=An%20answer%20I%20don%27t%20trust&body=What%20the%20assistant%20does%3A%0D%0A%0D%0AThe%20answer%20I%20don%27t%20trust%20%28no%20names%20or%20sensitive%20data%29%3A%0D%0A%0D%0AWhat%20I%20have%20to%20decide%2C%20and%20when%3A%0D%0A"
background: "I work for the Government of El Salvador, where I designed the architecture of an assistant for citizens. It has launched, and we keep improving it with user feedback. I'm not authorized to share figures. At Globant I led the team of five that built Decomposer, a multi-agent system for migrating databases: preprocessing went from about six months to one week. Earlier, I was Machine Learning Tech Lead at Mercado Libre and a consultant for the Inter-American Development Bank. I live between Sweden and El Salvador, and I take on consulting work alongside my job."
proofTitle: "Two failures that turned up in my own studies"
proof:
  - title: "Eight answers whose citations looked fine"
    text: "In a study of song lyrics, 8 of 16 answers cited a passage the model never received: the question gave it the ID but not the text. Checking whether the ID existed would have passed them all. That rate doesn't predict yours."
    link_label: "Read the study"
    link: "/post/2026-10-16-when-a-motif-returns-embeddings-rag/"
  - title: "Valid citations for something the text doesn't say"
    text: "A model got the right lines of a song and accepted a description with actions that aren't in the lyric. The lines it cited were real. Comparing citations won't catch that; someone has to read. It's one case."
    link_label: "See the fourth test"
    link: "/post/2026-12-22-four-tests-before-trusting-a-retriever/"
services:
  - title: "Reliability diagnostic before a wider rollout"
    situation: "A made-up example: the assistant says the warranty lasts 24 months and cites clause 8. The clause exists, but the model was given clause 3. That's one of the [four things I check](/post/2026-12-22-four-tests-before-trusting-a-retriever/). The [sample report](/sample-report/) covers a study of mine and only checks what the model received; yours includes my reading of every answer."
    deliverables:
      - "Answer by answer, which passages were missing and which claims don't hold up."
      - "A test of whether your search confuses “may cancel” with “cancels.”"
      - "A report on what I'd fix before the rollout, or why the cases can't settle it, and 60 minutes to go over it with your team."
    scope: "One workflow, up to 30 cases, in English or Spanish. I estimate about two weeks. Someone on your team writes down the right answers and the passages that support them. I need the passages the model received. If you don't log them, write anyway: logging them comes first."
  - title: "Comparison before you adopt a change"
    situation: "You want to add memory, a reranker, or another model. In [one of my studies](/post/2026-09-11-memory-is-not-context/), adaptive memory and a plain search tied: a model accepted 18 of 20 answers from each and let errors through from both. On average, the memory used 3.8 times the tokens."
    deliverables:
      - "Correct answers, tokens, and time for both versions on the same questions, and where only one gets it right."
      - "A recommendation: change, don't change, or “this data can't tell.”"
    scope: "Both versions must already run, even if the new one is a prototype. Your team writes down the right answers. We agree on timeline and number of questions first."
faq:
  - question: "What does it cost?"
    answer: "It depends on how many cases or versions there are and whether you already log the passages the model receives. We agree on the price first. Building the fixes is separate."
  - question: "What can 30 cases tell you?"
    answer: "Which failures appear and where they start, not how often. Even 30 out of 30 on random cases can't rule out a 9% failure rate (95% confidence). Hand-picked cases tell you even less."
  - question: "What happens to my data?"
    answer: "We sign a data processing agreement before the first file. Only I read it, I send nothing to an external model without your written approval, and I delete my copies within 30 days of delivery. The details are in [How I handle your data](/data-handling/). At Yale I built a system that transcribed medical consultations without the audio leaving the room."
contactTitle: "Send me one answer you don't trust"
contactText: "Something like: “We asked the assistant whether unused vacation carries over. It said yes and cited the travel policy. In March we decide whether to open it company-wide.” Leave out names and sensitive data. I'll tell you whether I can help."
---

The results on this page come from experiments I published here and from my jobs, not from consulting clients. To start without me, [download the checklist](/examples/retriever-checklist.md).

---
title: "Work with me"
layout: "work"
hideMeta: true
ShowToc: false
description: "I review assistants and agents that answer from your documents: which answers are supported, which fail, and whether adding memory or a reranker improves them."
heroTitle: "I check whether your AI received the documents it cites, and if they say what it claims."
heroLead: "I read the answers of assistants and agents that work from your documents (RAG), one by one. I show you which ones fail and what to fix first."
contactUrl: "mailto:danieljimenez88m@gmail.com?subject=AI%20engineering%20%E2%80%94%20initial%20conversation&body=System%2Fworkflow%3A%0A%0AProblem%2Fexample%3A%0A%0ADecision%2Fgoal%3A%0A"
background: "I work for the Government of El Salvador on a citizen assistant, now a working beta 1 evaluated with user feedback; I'm not authorized to share figures. At Globant I led the team of five that built Decomposer, a multi-agent system for migrating databases: preprocessing went from about six months to weeks. Earlier, I was Machine Learning Tech Lead at Mercado Libre."
proofTitle: "Two failures I found in my own systems"
proof:
  - title: "Eight citations that looked fine"
    text: "In a study of song lyrics, 8 of 16 answers cited a passage the model never received. The question gave it the ID but not the text. Checking whether the ID existed would have passed them all. That rate doesn't predict yours."
    link_label: "See the citations"
    link: "/post/2026-12-22-four-tests-before-trusting-a-retriever/"
  - title: "The error wasn't in the model"
    text: "In an educational project, the same model's average error went from 20.40% to 107.01% because my API prepared the data differently. Nothing flagged it. It's now fixed."
    link_label: "See the bug"
    link: "/post/anatomia-pipeline-mlops-part-3-en/"
services:
  - title: "Diagnostic before you open your assistant to more people"
    situation: "A made-up example: the assistant says the warranty lasts 24 months and cites clause 8. The clause exists, but the model was given clause 3. I look for that failure with [four tests](/post/2026-12-22-four-tests-before-trusting-a-retriever/); here is [a sample report](/sample-report/) on one of my studies."
    deliverables:
      - "Every answer, reviewed by me: which passages the model received, which were missing, and whether they support what it says."
      - "A test of whether your search confuses “may cancel” with “cancels” and returns the wrong clause."
      - "A report on what I'd fix before opening it up, or why these cases can't settle it, and 60 minutes with your team."
    scope: "One workflow, up to 30 cases, about two weeks. I need the passages the model received and someone on your team to write down the right answers."
  - title: "Comparison before a change"
    situation: "You want to add memory, a reranker, or another model. In [one of my studies](/post/2026-09-11-memory-is-not-context/), adaptive memory and a plain search tied: a model accepted 18 of 20 answers from each and let errors through from both. On average, the memory used 3.8 times the tokens."
    deliverables:
      - "Correct answers, tokens, and time for both versions on the same questions, and the cases only one gets right."
      - "A recommendation: change, don't change, or “this data can't tell.”"
    scope: "Both versions must be runnable, and your team writes down the right answers. We agree on the timeline before I start."
faq:
  - question: "What does it cost?"
    answer: "I quote each project, and we agree on the price before I start. I need to know how many cases or versions there are and whether you log the passages the model receives."
  - question: "What can 30 cases tell you?"
    answer: "Which failures appear and where they start, not an exact rate. Even if 30 random cases came out fine, the system could still fail nearly 10% of the time (at 95% confidence). With cases picked for being hard, you can't say even that."
  - question: "What happens to my data?"
    answer: "Before I see any material, we agree on the cases, the access, and whether an external model may process it. At Yale I built a system that transcribed medical consultations without the audio leaving the room."
  - question: "Do you also fix it?"
    answer: "Not in these two services. If you want me to build the fix, we agree on that separately."
contactTitle: "Send me one answer you don't trust"
contactText: "Something like: “We asked the assistant whether unused vacation carries over. It said yes and cited the travel policy. Next month we decide whether to open it company-wide.” Leave out names and sensitive data. I'll tell you whether I can help and what I'd need to see."
---

The results on this page come from my studies and jobs, not from consulting clients. To start without me, [download the checklist](/examples/retriever-checklist.md).

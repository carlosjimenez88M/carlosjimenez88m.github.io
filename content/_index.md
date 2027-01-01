---
layout: front
description: "Carlos Daniel Jiménez, AI software engineer, tests AI with songs and with his own code, to find where it loses the thread. Essays, talks, and data."
featured: 2026-12-22-four-tests-before-trusting-a-retriever
home:
  title: "I test AI with songs and with my own code, to find where it loses the thread."
  who: "I'm Carlos Daniel Jiménez, an AI software engineer for the Government of El Salvador. Before that, I led Globant's AI-powered software design and engineering unit. [More about me](/about/)"
  audience: "If your team runs RAG or agents, these are tests you can use to find where your system fails. I can also [review it with you](/work-with-me/)."
  start: "Start with four tests"
  figure:
    title: "Two opposite searches, and the AI returns the same sentence"
    queries:
      - { label: "Search", text: "First the crew shut the hatch, and afterward the pressure fell.", verdict: "Wrong", right: false }
      - { label: "Opposite search", text: "First the pressure fell, and afterward the crew shut the hatch.", verdict: "Right", right: true }
    answerLabel: "The BGE-M3 model returns, both times"
    answer: "The pressure dropped before the crew sealed the hatch."
    caption: "It did so in 36 of 70 pairs; chance gives about 9. Synthetic sentences, no human validation."
    link: "Read the test"
    essay: 2026-12-29-two-opposite-queries-one-answer
  resultsTitle: "Three results"
  results:
    - value: "8 of 16"
      origin: "Experiment with song lyrics"
      text: "answers written from passages picked by similarity cited another whose text the model never received. The question gave it the ID and the ID was real, so checking that it exists wouldn't have caught it."
      link: "When a motif returns"
      essay: 2026-10-16-when-a-motif-returns-embeddings-rag
    - value: "20.40% → 107.01%"
      origin: "Project of my own, with house prices"
      text: "was the average error of one model with the data prepared as in training, and as its API prepared it. Nothing raised an error. It has since been fixed."
      link: "MLOps, part 3"
      essay: anatomia-pipeline-mlops-part-3-en
    - value: "35% → 17%"
      origin: "Study of 88 lyrics"
      text: "of the lines in a typical Queens of the Stone Age lyric repeat another, from the first album to the last. Counting was enough to see it; embeddings added little."
      link: "When the refrain drops out"
      essay: 2026-11-03-qotsa-from-loop-to-arc
  topicsTitle: "I can speak about"
  topics:
    - { title: "Four tests before you trust a retriever", anchor: "four-tests-before-you-trust-a-retriever" }
    - { title: "Same model, five times the error", anchor: "same-model-five-times-the-error" }
    - { title: "Read it backwards: a metric that can't tell the start from the end", anchor: "read-it-backwards" }
  givenTitle: "Talks I've given, with open material"
  latestTitle: "Latest essays"
  latestText: "Every essay is in English and in Spanish."
  contactTitle: "Write to me"
  contactText: "To invite me to a talk, discuss an essay, or tell me about a project."
  email: "Send an email"
---

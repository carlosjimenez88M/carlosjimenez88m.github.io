---
layout: front
description: "Carlos Daniel Jiménez looks for the idea that carries a song, and tests whether AI can find it. Essays, code, and open data."
featured: 2026-12-29-mana-first-tell-then-ask
home:
  title: "I look for the idea that carries a song, and test whether AI can find it."
  who: "I'm Carlos Daniel Jiménez, an AI software engineer living between Sweden and El Salvador. I study how ideas move through lyrics and novels, using embeddings and RAG. What those tools miss in a song shows me what to test in an AI system. [More about me](/about/)"
  start: "Read the Maná study"
  figure:
    title: "Play the song backwards: the verbs notice, the distance doesn't"
    pastLabel: "past tense"
    forwardLabel: "orders, pleas, futures"
    panels: ["As sung", "Backwards"]
    ends: ["start", "end"]
    past: [0.267, 0.212, 0.138, 0.160, 0.094]
    forward: [0.126, 0.170, 0.198, 0.201, 0.275]
    alts:
      - "From the first fifth of a lyric to the last, past-tense verbs fall from 27% to 9%; orders, pleas and futures rise from 13% to 28%."
      - "The same lyrics read backwards: the past rises from 9% to 27%, and orders, pleas and futures fall from 28% to 13%."
    rule: "Distance between stanzas: the same both ways, by definition."
    caption: "Share of verbs, by fifths of the lyric. Average of 94 Maná lyrics; verbs tagged by a program, not reviewed by a person. Pop shows the fall too, and in 42 of 88 songs the past is the same at both ends."
  resultsTitle: "What the numbers caught, and what they missed"
  results:
    - value: "100% → 51%"
      origin: "120 lyrics, in English and Spanish"
      text: "of each song's five nearest neighbors shared its language, before and after removing each language's mean (E5 large; chance is 51%). The map still didn't show whether the threat was outside or in the mind. For that, I had to write the question."
      link: "Ask before you trust the map"
      essay: 2026-12-29-ask-the-embedding-before-the-map
    - value: "36 of 70"
      origin: "70 pairs of sentences about what came first"
      text: "times, BGE-M3 returned the same sentence for two opposite searches; chance gives about 9. Each pair has exactly the same words in a different order. The sentences are synthetic, and no person has validated them yet."
      link: "Two opposite queries, one answer"
      essay: 2026-12-29-two-opposite-queries-one-answer
    - value: "8 of 16"
      origin: "RAG over eight songs"
      text: "answers cited a passage the model never received. Similarity had picked other passages, but the question named that one's ID. The ID was real, so checking that it exists wouldn't have caught it."
      link: "When a motif returns"
      essay: 2026-10-16-when-a-motif-returns-embeddings-rag
  latestTitle: "Latest essays"
  contactTitle: "Write to me"
  contactText: "About an essay, [a talk](/speaking/), or [a system you want tested](/work-with-me/)."
  email: "Send an email"
---

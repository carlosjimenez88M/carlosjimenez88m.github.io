---
layout: front
description: "Carlos Daniel Jiménez looks for the idea that carries a song, and tests whether AI can find it. Essays, code, and open data."
featured: 2026-12-29-mana-first-tell-then-ask
home:
  title: "I look for the idea that carries a song, and test whether AI can find it."
  who: "I'm Carlos Daniel Jiménez, an AI software engineer living between Sweden and El Salvador. I study songs and novels with embeddings, which turn a text into a point on a map where similar things sit close together. What that map misses in a lyric tells me [what to check when an AI searches documents](/work-with-me/) to answer a question. [More about me](/about/)"
  start: "Read the Maná study"
  figure:
    title: "Play 94 songs backwards: the verbs notice, the distance doesn't"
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
    caption: "Share of verbs, by fifths of the lyric. Average of 94 Maná lyrics; verbs tagged by a program, not reviewed by a person. An average isn't a song: in 42 of 88 the past is the same at both ends, and orders and pleas don't rise on the 2011 and 2015 albums."
  resultsTitle: "What the numbers caught, and what they missed"
  results:
    - value: "100% → 51%"
      origin: "120 lyrics, in English and Spanish"
      text: "of the songs closest together on the map were in the same language. We were looking for where each song puts the threat, and the map was sorting by language. With language discounted, the figure fell to what chance would give, and the threat still didn't show until we asked about it."
      link: "Ask the embedding before you trust the map"
      essay: 2026-12-29-ask-the-embedding-before-the-map
    - value: "36 of 70"
      origin: "70 pairs of sentences about what came first"
      text: "times, a search model returned the same sentence for four questions, although two asked for “A before B” and two for “B before A.” A coin would repeat itself about 9 times. The sentences were written for the test, and no person has validated them yet."
      link: "Two opposite queries, one answer"
      essay: 2026-12-29-two-opposite-queries-one-answer
    - value: "8 of 16"
      origin: "Eight songs, an AI that searches and answers"
      text: "answers cited a passage the model had never read. The citation was real, because the question named that passage. Checking only that it exists wouldn't have caught it."
      link: "When a motif returns"
      essay: 2026-10-16-when-a-motif-returns-embeddings-rag
  latestTitle: "Latest essays"
  contactTitle: "Write to me"
  contactText: "About an essay, [a talk](/speaking/), or [a system you want tested](/work-with-me/)."
  email: "Send an email"
---

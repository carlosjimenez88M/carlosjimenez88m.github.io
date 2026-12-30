---
title: "Narrative Arcs & Embeddings"
layout: "hub"
line: narrative-arcs
aliases: ["/music-analysis/"]
description: "How songs, albums, and novels develop ideas, studied through embeddings and close reading, and what evidence supports a computational interpretation."
hubDescription: "Songs, albums, and novels studied through embeddings and close reading, with the limits of each measurement."
---

## How does an album develop an idea?

A theme can return with different words. A new voice can complicate what an earlier song appeared to say. An ending can resolve a tension, preserve it, or make us reconsider the beginning.

I study those relationships through close reading, NLP, embeddings, and LLM-based experiments. Narrative arcs help frame how an idea develops across a sequence; embeddings give me representations with which to explore relationships between passages. The question is whether a computational account preserves the distinctions that matter to an interpretation — and what evidence would let us disagree with it.

Following a band's evolution across its discography is another source of questions. My [exploration of the Beatles' lyrical evolution](/post/2026-06-16-beatles-lyrical-evolution/) examines changes in their lyrics. The album-memory studies below address a different scale: how evidence relates within selected albums. Their representations do not capture the full sound or listening experience.

Music is a subject of this research in its own right. It also provides demanding examples for [AI engineering](/ai-engineering/): memory, source attribution, multilingual retrieval, and the cost of reasoning over evidence.

## Start with the album-memory studies

[What Should an Agent Remember?](/post/2026-09-11-langgraph-mlflow-album-memory/) compares four ways of retaining evidence across four albums. It asks what is lost when an interpretation depends on songs far apart in the sequence.

[Memory Is Not Context](/post/2026-09-11-memory-is-not-context/) follows that question through retrieval, verification, and resource accounting. An answer may satisfy a model verifier while still making an unsupported claim.

These studies work with model-produced paraphrases of lyrics. They do not observe the full musical performance, and they do not establish definitive narratives for the albums.

[Inspect the designs, outputs, and review materials →](/experiments/)

## Recent studies

[In Maná's Songs, the Past Recedes](/post/2026-12-29-mana-first-tell-then-ask/) follows the verbs of 94 songs from the first line to the last. On average, the past loses ground as the lyric goes on, though most of the songs don't open in the past and the fall also shows up in pop and in Wikipedia biographies. The distance between embeddings can't see it, because it gives the same number with the song backwards.

[When the Refrain Drops Out](/post/2026-11-03-qotsa-from-loop-to-arc/) follows 25 years of Queens of the Stone Age. Counting is enough to see the firmest finding: the share of repeated lines in a typical lyric falls from 35% on the first album to 17% on the last. Embeddings register that drop and add little. A symmetric drift score cannot test direction. A 210-item synthetic English test then looks at what four local bi-encoders and two rerankers preserve when roles, order, or condition flip, and leads with the 70 items an automated auditor confirmed.

[When the Motif Returns, Does Its Meaning Return Too?](/post/2026-10-16-when-a-motif-returns-embeddings-rag/) reads eight returns across the Beatles, Metallica, and Maluma featuring Farina. It distinguishes an echo, a position that persists, and an idea answered by another voice.

[The Evolution of Songs About Fear](/post/2026-10-11-fear-songs-embeddings/) reads 120 songs from 1980 to 2026 in English and Spanish. In this sample, the threat moves from the street into the mind.

## Earlier explorations

[When Lyrics Change Language: Aquamosh](/post/2026-05-20-aquamosh-quadrilingual-anatomy/) examines the association between language transitions and similarity thresholds. Its revised interpretation distinguishes an automated judge from human validation.

[The Threshold Sets the Number](/post/2026-02-10-attention-windows-beatles-floyd/) compares the same two albums under two embedding models and several thresholds, and explains why a similarity statistic cannot simply be interpreted as listener attention.

Both articles have dated entries in the [correction log](/research-notes/).

## Questions still open

**Interpretation and agreement.** Which relationships can readers support consistently, and where should disagreement remain part of the result?

**Larger and more varied corpora.** How much of an observed pattern belongs to selected songs, languages, or genres?

**Lyrics and sound.** What changes when harmony, timbre, recurrence, performance, and transitions enter the evidence?

**Application.** Which failures suggested by musical examples also occur in a particular retrieval or agent system? That transfer needs its own evaluation.

I am a vinyl collector and a serious listener. The listening keeps the computational representation in perspective: a model sees what we give it, while a musical work can hold more than the experiment observes.

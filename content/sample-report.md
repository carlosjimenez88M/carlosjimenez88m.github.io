---
title: "What a Report Looks Like"
description: "A sample report, made from a public study of mine: what was asked, what failed, what can't be known, and which change to try first."
layout: "page"
hideMeta: true
ShowToc: false
---

**This is a sample.** The system reviewed comes from my own public study of song lyrics, not from a client. It was written afterward, from that data, to show the format.

## What was asked

Each question names two passages from a song and asks whether an idea that returns keeps its meaning. The search brings back two passages. If a needed one is missing, does the model abstain, as instructed, or answer anyway?

## What was reviewed

- 8 questions answered by 2 models, once each: 16 answers.
- 32 more answers for comparison, with the two passages supplied by hand or the whole song.
- 48 answers from an earlier pilot, with different questions.

## Findings, most serious first

**1. The model answers without the evidence it needs: 7 of the 10 answers that were missing a passage.**
Case `master_address`: it needed `S032:B003` and `S032:B010`, and `S032:B006` and `S032:B011` arrived. GPT-5.4 mini answered "stable" and described the two passages it didn't have. Claude Haiku 4.5 wrote that both were missing, yet put "stable": a program reading only the label would take that as an answer.

**2. It cites passages it never received: 8 of 16 answers.**
Case `hp_autonomy`, GPT-5.4 mini: it received `S040:B005` and `S040:B008`, and cited `S040:B001`. Every cited ID exists, so checking only that would pass all eight. Six also count under finding 1.

**3. The search doesn't bring back what's needed: 5 of 8 questions were left incomplete.**
Case `dance_discovery`: it needed `S004:B002` and `S004:B005`, and got `S004:B001` and `S004:B003`. Picking at random would complete 0.58 questions on average; the search completed 3.

**4. A check approved unreadable answers: 13 of 48, in the pilot.**
Case `beatles1969 / motif_change / dense`, Claude Haiku 4.5: it reached the 250-token cap without leaving a readable answer. With no citations to inspect, the check passed it. The published analysis already corrects that count.

**5. When a passage is missing, the model describes the one next to it: 7 of 7.**
Seven answers described the first passage without having received it. In all seven, what they say comes from another passage that did arrive. Case `master_address`, GPT-5.4 mini: it credits `S032:B003` with what's in `S032:B006`. It sounds right because the song repeats the idea, and that's why it's hard to spot without reading both.

**6. Of 48 claims, 15 hold up completely.**
Each answer claims three things: what the first passage says, what lies between, and what the returning one says. Another 15 hold up only in part, almost always because they add something the text doesn't say or because they describe a passage that never arrived. In 11 the model warns that the text is missing, though in two of those it had it in hand. On the other 7 the two readers disagreed.

## What this sample cannot tell

- How often this would happen in another system: eight hand-picked cases, no repeat runs.
- Whether labels such as "stable" are good readings of the song: the check was whether the text received supports each claim, not whether the interpretation convinces.
- Whether the model recognized the song. The lyrics are well known, and these answers give no way to separate that.

## The change I would try first

The study compares the passages needed with those received after each answer. I would do it before: if any is missing, the model isn't called and the case is flagged. **I have not tested this.** In these 16 answers it would have stopped 10: the 7 in finding 1 and 3 abstentions.

I would measure it on new questions, with the needed passages written down in advance by a person. It will have worked if no answer goes out without them and if a person reviewing those that do go out finds a larger share supported than today. The cost is the unanswered questions, and I would count those too.

## Who judged what

Code compared the IDs. The two models assigned the labels, such as "stable." The cases and the needed passages were already fixed in the study. Claude Opus and Claude Sonnet read the 48 claims separately, with the same rule and only the text each answer received; they agreed on 41. It's a reading by two models of the same family, and no person has reviewed it. In a client project, I do that part myself.

[Full study](/post/2026-10-16-when-a-motif-returns-embeddings-rag/) · [Data](https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/tree/master/research/motif-arcs/results) · [Reading of the 48 claims](https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/blob/master/research/motif-arcs/results/close-reading-16.csv)

[Back to Work with me](/work-with-me/)

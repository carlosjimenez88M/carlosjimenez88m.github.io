---
author: Carlos Daniel Jiménez
date: 2026-09-11T00:00:00-05:00
lastmod: 2027-01-01
title: "An Agent Saw Only the End of Abbey Road and Answered Anyway"
description: "With only an album's last three songs, an agent got 3.22 out of 4 for coverage from a model judge; with all of it, 3.28. No answer cited the first half."
categories: ["Engineering", "Music Analysis"]
tags: ["LangGraph", "mlflow", "memory", "narrative", "music", "evaluation"]
draft: false
images: ["/img/social/album-memory.png"]
socialImageAlt: "An Agent Saw Only the End of Abbey Road and Answered Anyway"
gist:
  holds: "With only the last three songs, the agent used 74.4% fewer input tokens per answer. The judge's coverage score barely moved, although no answer cited the album's first half."
  fails: "That the coverage score can tell you what an agent remembers. The judge's support score did fall, from 2.81 to 2.19 out of 4."
  who: "One model wrote the song cards and another gave the scores. No person validated either."
readerGuide:
  summary: "Given only the last three songs of an album, an agent used 74.4% fewer input tokens per answer on average, and an automated judge gave it almost the same coverage score it earned with the whole album. None of its answers cited a song from the first half, though every question was built around a pair with one song from each half. The post proposes releasing each memory policy with a contract that says which evidence must survive."
  scope: "Four albums, twelve questions, lyric cards written by a model, and an automated judge. It doesn't measure sound or a listener's attention, and no person validated the cards. The design proposed at the end isn't measured here."
  resources:
    - label: "Download study materials"
      url: "/examples/album-memory-study.zip"
    - label: "Experiment index"
      url: "/experiments/"
---

Ask an agent to connect two distant songs on an album, and let it see notes on the last three songs only. It answers every time, fluently. A judge model gives it an average of 3.22 out of 4 for covering the question. With the whole album in front of it, the average was 3.28.

Three songs also cut the average input per answer by 74.4%, counted in tokens, the word fragments a model reads and is billed by. That looks like a bargain until you check the sources. Not one of its 36 answers cites a song from the first half. It didn't have any, and it never once abstained.

In my [previous post on MLflow](/post/2026-09-08-mlflow-prompt-engineering/), I argued that a prompt belongs in the release process because changing an instruction changes application behavior. Choosing what an agent remembers changes it too. In my research on musical narratives, the question becomes how much context we can remove before we lose the evidence that connects two distant songs, and how we'd find out.

## With three songs, almost the same coverage as the whole album

The pilot was built with LangGraph, a library that arranges an agent as a graph of steps, and recorded with MLflow, which keeps each run's prompts, outputs, and scores. It uses four albums and asks three questions about each: one about a distant return, one about a change in stance, and one looking for evidence against a single smooth story. Every question has a designated pair of songs, one from each half, at least four positions apart. Eight of the questions ask outright for a song from each half. The other four ask for two songs at least four positions apart. The last three songs on an album can't satisfy either request. The agent doesn't read lyrics. It reads one analytical card per song, and the policies differ only in how much of those cards gets through:

| Policy | Context supplied to the generator | Main risk |
| --- | --- | --- |
| Full archive | Every analytical card | More input tokens; possible distraction |
| Recent 3 | Only the last three cards | Early evidence is unavailable |
| Rolling summary | A sequentially updated summary capped at 300 tokens | Compression can erase a distinction or its provenance |
| Selective 6 | Opening card, last two cards, and query-relevant cards up to six total | Fixed anchors consume capacity; lexical retrieval can miss paraphrases |

All four policies share the same prompt, model, question, and output schema. An answer has to cite song IDs that are present in its memory, and abstain if that memory can't support both sides of the question. Three repetitions per question give 144 answers, 36 per policy. The repetitions measure how much the output varies; there are still only twelve questions.

A second model scores each answer from 0 to 4 on coverage (does it address both sides?) and support (is what it says grounded in the cards?). Designated evidence recall doesn't depend on that model. It counts how much of the intended pair shows up in the citations. The means collapse repetitions within each question, then questions within each album, and then weight the four albums equally.

| Memory | Input tokens / answer | Reduction vs. full | Designated evidence recall | Judge coverage / 4 | Judge support / 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full archive | 3,456.6 | — | 54.2% | 3.28 | 2.81 |
| Recent 3 | 886.3 | 74.4% | 16.7% | 3.22 | 2.19 |
| Selective 6 | 1,589.7 | 54.0% | 63.9% | 3.39 | 2.72 |
| Rolling summary | 395.3 | 88.6% | 12.5% | 2.86 | 2.03 |

{{< figure class="wide" link="/img/album-memory/tokens-coverage.svg" src="/img/album-memory/tokens-coverage.svg" alt="Three panels compare four memory policies. Judge coverage runs from 2.86 to 3.39 out of 4 and judge support from 2.03 to 2.81, while the designated evidence cited runs from 12.5 percent for the rolling summary to 63.9 percent for selective six. Each policy lists its input tokens per answer, from 395 to 3,457." caption="Pilot results. The small dots are the means of each album, not confidence intervals." >}}

Between the full archive and the recent three, coverage barely moves. Support does fall, from 2.81 to 2.19, and it's the only one of the two scores that gives any warning. Recall falls by more than two thirds, from 54.2% to 16.7%, though [part of that drop is debatable](#six-ids-didnt-match-the-references). For the rolling summary it's down to 12.5%, while the judge still records 2.86 for coverage.

Selective six is the promising candidate. It uses roughly half the full archive's input tokens and cites more of the designated evidence, 63.9%. It picks cards with TF-IDF, which matches words and gives the rare ones more weight, over single words and word pairs, with no extra model call or embedding service, then puts them back in album order. It doesn't win everywhere. Its support is slightly below the full archive's, and its recall runs from 72.2% on *De todas las flores* to 50% on *Californication*. The opening card and the last two take half the slots whatever the question is, and a search over words can miss a paraphrase. Six was a setting fixed for the experiment and never optimized. Since some cards are longer than others, it isn't a token budget either.

## None of those answers cited both halves

After looking at one of the cases, I added a **post-hoc diagnostic**, separate from the planned metrics, that counts the answers whose citations span both halves of the album. It's 77.8% for the full archive and 75.0% for selective six. For the recent three and the summary, it's 0%.

For the recent three that was unavoidable, since the last three songs are all in the second half. But the agent could have abstained, and the judge often rewarded a comparison built from songs near the end.

The count has limits. Citations that cross the album don't prove that the claims are right. Missing the designated pair isn't always a mistake, either, because some questions have other defensible pairs. But noticing that half the album is missing takes no interpretation at all.

### Six IDs didn't match the references

In six of the twelve questions, the reference answer described one song and gave the ID of another, always the one just before it. One puts the gratitude toward death on T09, and that card is T10. An answer that cited the song described got no credit for it. The six IDs were corrected on December 29, and the recall on this page was recomputed from the saved answers. The figures first published were 54.2% for the full archive, 25.0% for the recent three, 65.3% for selective six, and 5.6% for the summary. The judge had already read those references with the wrong IDs, and its scores are still the recorded ones.

Three of the six are debatable, two on *Infest* and one on *Abbey Road*, because the question also fits the song with the original ID. The one on *Abbey Road* asks for songs that use repetition, and of the two cards only the original mentions it. The agent saw the question and its memory, never the reference. In 27 answers to those questions it had both cards in view: 18 cited the original song and only one cited the song the reference describes. A lower recall there doesn't mean a worse answer. With only the other three corrected, the recent three would be at 29.2%; these take it down to 16.7%. The order of the four policies is the same with either ID, and the count of answers that cite both halves doesn't depend on the designated pairs.

## The missing songs never reached the model

It's tempting to say the agent forgot the beginning. It never got the beginning, and you can see that in the code. The generator receives a serialized `memory` field, not the complete graph state:

```python
def answer(state):
    key = (
        f"{state['album']}-{state['policy']}-"
        f"{state['probe']['kind']}-{state['repetition']}"
    )
    result = call(
        "generation",
        key,
        ANSWER_SYSTEM,
        dumps({
            "memory": state["memory"],
            "question": state["probe"]["question"],
        }),
        max_tokens=400,
        temperature=0.3,
    )
    return {
        "answer": result["output"],
        "generation": {k: v for k, v in result.items() if k != "output"},
    }
```

The graph, meanwhile, does hold the whole album. It connects `ingest → select → answer → validate`, and ingestion loops until every card is stored. The policy acts in `select`.

{{< figure class="wide" link="/img/album-memory/memory-architecture.svg" src="/img/album-memory/memory-architecture.svg" alt="Six steps in order: private lyrics, anonymous cards, an archive in LangGraph that stores every card, the selection where the policy acts, an answer written from what was selected, and a check by code and a judge model. MLflow records every run." caption="The experiment as it ran. What gets stored and what reaches the model are decided in different steps." >}}

Each combination of album, policy, question, and repetition runs in its own thread, so no case inherits another's memory:

```python
graph = build_graph(cards, final_summary)
result = graph.invoke(
    {
        "album": album_id,
        "policy": "selective6",
        "probe": probe,
        "repetition": 0,
        "archive": [],
        "cursor": 0,
    },
    {
        "configurable": {"thread_id": case_id},
        "recursion_limit": 100,
    },
)
```

These are excerpts from the experiment, not a standalone application. `build_graph`, the prompts, and the input files are in the downloadable code. Every case rebuilds its archive to make the isolation explicit, which costs local computation and checkpoint storage but no additional model calls. In production you'd normally ingest the album once and reuse it.

This is where a checkpointer, the piece that saves the graph's state at each step, can mislead you. The [LangGraph memory documentation](https://docs.langchain.com/oss/python/langgraph/add-memory) distinguishes a thread's state from memory shared across sessions, and that distinction needs a second one next to it: **stored state is not automatically model input**. A checkpoint can keep an entire album while the next call sees six cards. Adding one doesn't save tokens, and it doesn't guarantee that the evidence arrives. (The `InMemorySaver` in this pilot also lives inside the process and won't survive a restart.)

Calling this attention doesn't help either. People use that word for a listener's concentration, for the weights inside a transformer, and for whatever an application puts in front of its model. You can't see the first two from an API response. You can see the third: which cards arrived, how many tokens the provider reports, and what evidence made it into the answer.

That's enough to locate each loss. [*LongMemEval*](https://arxiv.org/abs/2410.10813), a benchmark for conversational memory, separates indexing, retrieval, and reading; I borrow the distinction, not its scores. The summary loses evidence as it's written, before there's a question. The recent three lose it at selection. With the full archive every card got through, so a missing citation can't be blamed on the memory. Reading a long context has problems of its own: [*Lost in the Middle*](https://arxiv.org/abs/2307.03172) found that performance on its tasks depended on where the information sat. This pilot didn't test whether the same thing happens here.

## A valid citation can point to the wrong song

The case that prompted that diagnostic comes from *Abbey Road*. Under the recent-three policy, the generator saw T15, T16, and T17. The question asked for one song from each half where the stance moves from pain toward something more hopeful. It answered with T15 and T16, and since both IDs were in its memory, the automatic check called them valid.

But the answer says that in T16 the narrator admires a woman. That description is on the card for T17, "Her Majesty." T16 is "The End." So the first half is missing, and on top of that one of the two songs is misattributed. The judge gave it 3 out of 4 for coverage and 2 out of 4 for support, and didn't flag any overclaiming.

There are two kinds of evidence at work, and neither is enough alone. The deterministic check knows whether an ID was available and whether the designated pair survived selection, but it doesn't read the claims. The judge does read them, with every card and a reference answer in view, and it can still reward a plausible contrast without checking where it came from. It doesn't see the policy label, though an abstention can give it a hint, and it shares a provider with the generator. Neither one checked the **link between each claim and its source**.

The case could be reconstructed because every run was recorded. [MLflow's LangGraph integration](https://mlflow.org/docs/latest/genai/tracing/integrations/listing/langgraph/) captures the graph's traces through `mlflow.langchain.autolog()`, and each run logs the policy, the models, the prompt version, the selected IDs, the output, the tokens, and the judge's scores. The scores were left as they came out, so the weakness stays visible.

## Each album's summary lost something different

The rolling summary is the cheapest policy to read, at 395.3 tokens per answer. Open the four final memories and each one fails in its own way:

| Album | What survived in the final summary | Why it matters |
| --- | --- | --- |
| *Californication* | Explicit references only to T14 and T15 | An evolving narrative paragraph displaced earlier evidence. |
| *Infest* | T12 plus unqualified C1/C2/C3 claim labels | Locally meaningful labels became ambiguous without their track provenance. |
| *Abbey Road* | A description focused on T17 followed by a list of every track ID | Identifier presence falsely suggested complete evidence availability. |
| *De todas las flores* | Material from T01 through T06 | Prefix truncation preserved earlier material while later updates failed to survive. |

The prompt asks for no more than 180 words, and after each update the code cuts the text to about 300 tokens, counted with a local tokenizer, keeping the beginning. If the model expands what it already had when it should be rewriting it, the cut can throw away the new material again and again. The final summary of *De todas las flores* reaches the 300-token cap and stops at T06, halfway through the album. It's a flaw in this design, and a different summary might not have it.

The *Abbey Road* summary is more treacherous. It keeps all 17 identifiers, so the availability check reports the designated pair as complete. None of its nine answers cited either of the two songs designated for its question. A summary can hold on to "T02" after losing what T02 said, like the index of a book whose pages have been torn out.

Seven of the 36 summary answers failed the ID check, all of them on *Infest*. They weren't inventing songs. Next to T12 they cited C1, C2, C3, or "Caution," labels that belong to the claims and the warning on a card. The summary had copied them without saying which song they came from, and the model took them for sources.

The summary was also the only policy that ever abstained, nine times, though not very consistently. In six of those nine, the judge still gave 4 out of 4 for coverage to an answer saying it couldn't identify the songs, so the summary's 2.86 is inflated. All of this argues against releasing this summary as the only memory for interpreting an album.

## The cards had already lost some of the evidence

Everything so far compares how much of the cards survives, and the cards had already lost something before the comparison began. The corpus is 56 units:

| Artist | Album | Analytical units |
| --- | --- | ---: |
| Red Hot Chili Peppers | *Californication* | 15 |
| Papa Roach | *Infest* | 12 |
| The Beatles | *Abbey Road* | 17 |
| Natalia Lafourcade | *De todas las flores* | 12 |

The twelve for *Infest* are the original eleven listed tracks plus the hidden song "Tightrope," indexed separately. These are four albums picked for contrast, and they don't stand for anyone's complete work.

The collector looks up each lyric on Genius, checks that artist and title match, and records the URL, the position, and a hash. Full lyrics stay in a private cache. A model gets the numbered lines without being told the album or the artist, and fills in the card: the stance, how the song moves, what's left unresolved, eight thematic ratings, three paraphrased claims with their line numbers, and a caution about the reading. These are **silver annotations**, evidence produced by a model that no person has validated. The "full archive" holds every card. It doesn't hold every possible reading of the lyrics.

There are other losses. Spanish lyrics are paraphrased in English so the task uses one language. Hiding the metadata doesn't stop a model from recognizing a famous song. And the music is missing: no melody, harmony, timbre, or production. Two songs can be joined by a transition the lyrics never mention. Natalia Lafourcade [describes *De todas las flores*](https://www.natalialafourcade.com.mx/en/de-todas-las-flores) in her own words, and I kept that text out on purpose, because afterward it would have been hard to tell whether a reading came from the lyrics or from her.

Another model wrote the questions from the complete cards before any answer ran, and a validator rejected pairs that broke the rules. It had been told to leave out positions and still left coarse hints like "first half." They don't reveal any IDs, and every policy got the same questions, but it's a deviation from the protocol and it's on record.

## What the memory of each album would have to keep

I use *arc* for a relationship between positions in an album: something that returns, a contrast, a change in stance, a tension left open. An argumentative arc asks for something more, a position that meets resistance. Either one is a hypothesis that needs particular songs to support it, and two of those songs may speak in different voices, or share a concern and disagree about it. Read that way, the cards suggest that each album needs something different remembered.

In *Californication*, the first card is about moving outward and connecting, "This Velvet Glove" is about a more intimate wish to be understood, and "Road Trippin'" goes back to companionship and travel. You could read that as a change of scale. But in between come the social criticism of the title track and the decline in "Porcelain." An agent that remembered only the ending would keep the trip and lose the vulnerability that makes the return interesting.

"Anguish" would fit all of *Infest* and hide what each song is up against: personal despair in "Last Resort," family rupture in "Broken Home," rejection of materialism in "Between Angels and Insects," loss of control in "Thrown Away." "Tightrope" doesn't close it with a simple resolution, either.

With *Abbey Road*, what matters is juxtaposition. "Maxwell's Silver Hammer" and "Polythene Pam" get very different annotations, and "Here Comes the Sun" and "Sun King" share an optimistic register that can't explain how the album is built. Near the end, "Carry That Weight" records a burden, "The End" love and connection, and then "Her Majesty" still turns up with its uncertain admiration. That coda has to stay, or the story closes one song early.

In *De todas las flores*, the cards move through solitude in "Vine solita," longing in "Pasan los días," healing in "María la curandera," gratitude toward death in "Muerte," and farewell in "Que te vaya bonito Nicolás." You could call that a recovery, except that the last songs still carry a loss. Nature seems to change roles along the way, from release to remedy to company at the goodbye.

{{< figure class="wide" link="/img/album-memory/theme-profiles.svg" src="/img/album-memory/theme-profiles.svg" alt="Four heatmaps display eight model-annotated themes in track order for Californication, Infest, Abbey Road, and De todas las flores. Ratings range from absent to central." caption="Model-annotated thematic profiles. These are ordinal readings of lyrics, not acoustic measurements or validated emotional trajectories." >}}

The numbers on the cards don't pick this up. The tension scale often gives the same value to very different situations, and a 3 can't say whether a song is confronting someone, grieving, or accepting death. The written claims tell you more. That points to what would be worth storing: **relations with provenance**, meaning what returns, what changes, what contradicts the proposed reading, and which songs support each one.

## Similar neighbors don't make an arc

There was a simpler way to look for an arc, which is to measure whether each song resembles the next. Neighboring songs were compared by cosine similarity over their eight theme ratings, and the calculation was repeated on 10,000 shuffled orders per album with a fixed seed.

| Album | Observed adjacency | Mean shuffled adjacency | Central 95% of shuffled orders |
| --- | ---: | ---: | ---: |
| *Californication* | 0.830 | 0.795 | 0.756–0.835 |
| *Infest* | 0.851 | 0.832 | 0.795–0.870 |
| *Abbey Road* | 0.623 | 0.633 | 0.560–0.710 |
| *De todas las flores* | 0.781 | 0.756 | 0.701–0.815 |

{{< figure class="wide" link="/img/album-memory/order-continuity.svg" src="/img/album-memory/order-continuity.svg" alt="The similarity between neighboring songs falls within the central 95 percent of shuffled-order reference values for each of the four albums." caption="The scale starts at 0.5. The ratings come from the lyrics, so the musical transitions between songs aren't counted." >}}

All four albums land inside the central range of their own shuffles. *Californication* sits near the top edge and *Abbey Road* a little below its mean, but four exploratory comparisons don't entitle anyone to pick the most striking one and call it a finding. These profiles barely separate the real order from other possible ones, and that says nothing about how good the albums are as narratives.

A contrast can carry an argument, and a return can matter more than the step from one song to the next. That's why the pilot's questions ask for distant evidence and give no credit for a smooth curve.

## The 88.6% leaves out the cost of building the summary

The token counts in this post come from provider receipts. `call` saves every completed call with its model, ID, usage, and latency:

```python
def call(kind, key, system, user, model=GEN, max_tokens=1200, temperature=0):
    payload = {
        "kind": kind, "key": key, "system": system, "user": user,
        "model": model, "max_tokens": max_tokens, "temperature": temperature,
    }
    digest = hashlib.sha256(dumps(payload).encode()).hexdigest()
    path = CALLS / f"{digest}.json"
    if path.exists():
        return read(path)
    start = time.monotonic()
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        response_format={"type": "json_object"},
        temperature=temperature,
        max_tokens=max_tokens,
    )
    result = {
        "kind": kind, "key": key, "request_sha256": digest,
        "model": response.model, "request_id": response.id,
        "usage": response.usage.model_dump(),
        "latency_s": time.monotonic() - start,
        "output": json.loads(response.choices[0].message.content),
    }
    write(path, result)
    return result
```

(`read`, `write`, and `dumps` are small JSON helpers, and `GEN` is `gpt-4o-mini`. It's reformatted for reading.) The key tells repetitions apart without putting their label in the prompt. If the experiment is interrupted, resuming it reuses the receipts, so running something twice never passes for new evidence.

| Stage | Completed calls | Input tokens | Output tokens |
| --- | ---: | ---: | ---: |
| Track annotations | 56 | 33,886 | 16,424 |
| Rolling updates | 56 | 27,875 | 11,815 |
| Question construction and corrections | 8 | 27,522 | 3,654 |
| All policy answers | 144 | 227,805 | 17,758 |
| Blind-policy judging | 144 | 482,350 | 10,633 |

Input per answer includes the instruction and the question, which is why the summary, capped at 300, averages 395.3. Output changed much less, averaging between 119 and 126 tokens depending on the policy. The eight question calls include sets that had to be regenerated. One earlier request was rejected over JSON formatting, returned no receipt, and isn't counted.

The 88.6% saving is about the answer's input. To answer the twelve questions once, the full archive would use 41,479 input tokens. The summary would use 4,744, plus the 27,875 it took to keep updating it: 32,619, or 21.4% less, before the annotation work that all policies share. That isn't a dollar figure, since it leaves out output, prices, caching discounts, and the judge. More questions would spread the preparation further. They wouldn't bring back the evidence lost when the summary was written.

What an agent's whole trajectory costs is the subject of [Part II](/post/2026-09-11-memory-is-not-context/).

## What a memory policy should promise before release

The previous post asked that a prompt reach production with a version and evaluations behind it. The proposal here is to ask the same of memory, with a contract written before anyone sees the results. For this task it would have three clauses:

1. Whatever the question requires has to be in memory, with its content and not only its ID. If it isn't, the agent fetches another card or abstains.
2. The citations cover the distance the question asks for: a song from each half, or two songs at least four positions apart.
3. Every claim matches the card it cites.

A good score from the judge doesn't make up for a breach. The recent three wouldn't get past the first clause, whether they scored 3.22 or 4. Even the full archive meets the second in only 77.8% of its answers, so the contract also has to say how often each clause must hold. The third wasn't measured in this pilot. The *Abbey Road* case only turned up by reading the answer.

The next agent would leave the full archive outside the context and keep, next to the cards, a short record of relations: a return, a change in stance, or a piece of counterevidence, with the IDs of the songs and claims that support it and a note on how uncertain it is. For *Infest* it would keep social rejection apart from personal loss of control; for *De todas las flores*, healing apart from farewell. When a question arrived, it would retrieve relations, open their cards within a token budget, check that the required positions are there, and, after writing, verify each claim. MLflow would record those decisions as part of the run.

That design has **not** been measured here; Part II tests one version of it, with relations and a context that can expand. To earn its place it would have to beat selective six on new questions, ideally written and judged by independent readers, with the budget fixed in advance. The questions that exposed these failures can't be the only proof that they've been fixed.

The judge consumed 482,350 tokens of input, more than all 144 answers together, and its coverage score came out almost the same with the whole album (3.28) as with the last three songs (3.22). Counting which half each citation came from used no tokens at all, and it did separate them: more than three quarters of the answers with the full archive cited both halves, and none of the ones with the recent three. The third clause stays open. Nobody has checked how many of the 144 answers credit one song with what another one says. And here every question came with its designated pair of songs, which a real application would seldom hand you: someone who knows the material would have to say, before seeing the answers, what evidence each one needs.

## Reproduce and inspect

The [experiment package](/examples/album-memory-study.zip) has the code, the lockfile, design and execution notes, the provenance manifest, the 56 cards, the final memories, the questions, the six corrected IDs with the reason for each, all 144 answer records, aggregate CSVs, figure generators, and a verification report. It leaves out full lyrics, credentials, the MLflow database, and local traces. The figures on this page were redrawn from the same data on January 1, 2027, in both languages and with a version for phones; the package keeps the original generators. You can open the [policy means](/examples/album-memory/policy_means.csv) and [album means](/examples/album-memory/album_means.csv) directly.

The pilot ran on MLflow 3.16.0, LangGraph 1.2.11, OpenAI Python 3.10.0, and Python 3.13. `gpt-4o-mini` annotated, summarized, and answered; `gpt-4.1-mini` wrote the questions and judged. The README explains how to fetch the lyrics with your own credentials and rerun each stage. You can redo the aggregation offline. A new run may give different results, because the models behind those aliases and the source pages change, which is why the resolved model and the output of every call were saved.

Verification covered the 56 hashes, the 144 planned combinations, the receipts, the MLflow runs and traces (144 for the graph and 144 for the judge), the bounds of the line numbers cited on the cards, and thread isolation. That establishes that the experiment happened as recorded. Whether the interpretations are any good is for someone who knows the albums to say.

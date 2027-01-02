---
author: Carlos Daniel Jiménez
date: 2026-09-11T00:00:00-05:00
lastmod: 2027-01-01
title: "Thirteen Model Calls for One Question About Papa Roach"
description: "Adaptive memory and a plain embedding search tied at 18 of 20 answers accepted by a model. The memory used 3.8 times the tokens, and both had errors it missed."
categories: ["Engineering", "Music Analysis"]
tags: ["LangGraph", "mlflow", "memory", "evaluation", "narrative", "context-engineering"]
draft: false
images: ["/img/social/memory-is-not-context.png"]
socialImageAlt: "Thirteen Model Calls for One Question About Papa Roach"
gist:
  holds: "Adaptive memory and a plain embedding search tied at 18 of 20 accepted answers. On average, the memory used 3.8 times the tokens per question."
  fails: "That 90% of either one's answers are correct. The model that graded them let errors through from both."
  who: "Models wrote the cards, the questions, the answers, and the verdicts, and an AI assistant reviewed 72 answers. No person has rated them."
readerGuide:
  summary: "An adaptive memory and a plain embedding search tied at 18 of 20 accepted answers, but the first used, on average, about 3.8 times the tokens of the second. The model grading them let mistakes through from both, so the tie says less than it seems to."
  scope: "Four albums, 24 questions, and a single run per question and setting. Models produced the source cards, the questions, and the verdicts. \"Accepted\" doesn't mean correct, and there are no human ratings yet."
  resources:
    - label: "Download study materials"
      url: "/examples/album-memory-v2-study.zip"
    - label: "Experiment index"
      url: "/experiments/"
---

An agent answered a question about Papa Roach's *Infest* with 2,326 tokens of memory in its final context. Getting there took thirteen model calls and 19,831 input and output tokens, the word fragments a model reads and writes and is billed by. The model that checked the answers accepted this one, even though one of its claims credited the album's first song with evidence from the fourth. Nothing in that last prompt shows the spending, and nothing in the score shows the mistake.

In [Part I](/post/2026-09-11-langgraph-mlflow-album-memory/), I examined how much evidence about an album survives different memory policies. That left another question. Suppose the agent also gets a map of how the songs relate, and permission to expand its context when it comes up short. Does it improve enough to pay for the extra work? Judging by the answers accepted, it didn't. It tied with an embedding search, which turns each text into a list of numbers and brings back the closest ones, and that search spent, on average, a little over a quarter as much.

## The same score for 3.8 times the tokens

Every setting answered the same 24 questions: 20 positive ones, and four built on a premise the sources don't establish, where the right move is to abstain.

| Policy | Positive answers accepted | Mean trajectory tokens |
| --- | ---: | ---: |
| Full source cards | 15/20 · 75% | 2,890 |
| Embedding retrieval · 1,200-token cap | 16/20 · 80% | 2,249 |
| Embedding retrieval · 1,600-token cap | 18/20 · 90% | 2,713 |
| Adaptive relational memory · threshold 3 | 18/20 · 90% | 10,336 |

The last column is the average, over all 24 questions, of the tokens used by every call behind an answer: deciding whether the evidence is enough, generating, and verifying. "Accepted" means the answer got past a model verifier and a gate, written in code, that checks its structure. An answer can get past both and still be wrong, like the one about *Infest*.

Adaptive memory got to the same 18, and its trajectories averaged about **3.8 times the tokens**. And the tie flatters it. Embeddings sat the exam once. When the verifier failed the adaptive agent, it could expand its context and sit the exam again, with the same teacher grading. Its 18 measures how often it managed to win that teacher over in a limited number of tries.

Embeddings had an advantage of their own. The 1,600-token cap was picked after seeing the results for every budget, so it's the best point observed, not a validated optimum. Nor did it take an embedding to get there: choosing cards by the words they share with the question (TF-IDF), with a cap of 2,400, also scored 18 of 20, at an average of 2,892 tokens per trajectory against 2,713.

{{< figure class="wide" link="/img/album-memory-v2/pareto-frontier.svg" src="/img/album-memory-v2/pareto-frontier.svg" alt="Accepted answers against mean tokens per trajectory for every setting. Embeddings with a 1,600 cap and adaptive memory both reach 18 of 20, the first at 2,713 tokens and the second at 10,336." caption="The chart describes what this verifier accepted in one run per question. It doesn't measure which answers read an album well." >}}

## The bet was on remembering how songs relate

My interest in musical and argumentative arcs starts from something retrieval systems tend to flatten: a theme can come back without going anywhere. Two songs can be about loss without being two stages of a recovery, and gratitude late in an album can coexist with grief. A similarity search may bring back both songs, but it won't say what one does to the other. The bet was to store that too.

The material is four albums, *Californication*, *Infest*, *Abbey Road*, and *De todas las flores*, split into 56 units ("Tightrope" is kept separate from "Thrown Away"). Each unit has a card with three paraphrased claims, and each claim has an address: `T04:C2` is the second claim about the fourth song. There are 168 of them. A model wrote them for Part I, and they aren't validated against the lyrics here. They also leave out harmony, timbre, and transitions, which in *Abbey Road* can carry the continuity while the lyrics change characters, and the ones for Natalia Lafourcade paraphrase Spanish lyrics in English, which adds another layer of interpretation. An agent with full context has all the cards, which is a good deal less than having the album.

The relation memory was built from those cards, twelve relations per album, before the questions existed. Each one links two claims, names the kind of link (return, contrast, transformation, or counterpoint), and explains it with a caution attached. It's a hypothesis derived from the cards, so it can't be used to confirm them.

{{< figure class="wide" link="/img/album-memory-v2/relation-memory.svg" src="/img/album-memory-v2/relation-memory.svg" alt="For each of the four albums, twelve arcs join pairs of songs, colored by type: return, contrast, transformation, or counterpoint." caption="The relation memory that was tested. With twelve relations per album, the one a question needs may be missing." >}}

It was up against simpler options: giving the agent every card, only the last three, or Part I's rolling summary; or choosing cards by their words (TF-IDF) or by semantic similarity (embeddings). The model that answers, the questions, and the cards were the same for all of them. The methods that choose, including the one that retrieves relations along with their cards, were tried at caps of 400, 800, 1,200, 1,600, and 2,400 tokens. Cards go in whole, and a relation's explanation counts against the same cap as the evidence. The instructions and the question are extra.

The adaptive version starts at 400 tokens. A model scores from zero to four whether the evidence looks sufficient. In the main run, a three is enough for the agent to answer; below that, the controller moves up to the next cap, and at the last one, the complete relational memory, the agent answers whatever the score. The verifier checks the answer unless the agent abstained. If the answer isn't accepted, the controller also moves up, as long as there's a cap left. It has a limit on rounds and none on cumulative tokens.

There are six questions per album, one of each kind: adjacent songs, distant songs, a transformation, a contradiction, three songs in order, and an unsupported premise. `gpt-4.1-mini` wrote them, along with their reference answers. In a separate call, the same model searched all the cards for anything that could answer the unsupported ones. Answers are asked to stay within 90 words and four claims, each citing exact addresses. The main grid has 456 trajectories, and two more thresholds add 48, for a total of 504. They're still **24 questions**, though, and each combination ran only once, so there's no telling how much a rerun would change.

(The split between indexing, retrieving, and reading comes from [LongMemEval](https://arxiv.org/abs/2410.10813); I borrow neither its benchmark nor its results. This study needed one more split, between reading a source and defending a relation between two of them.)

## The last prompt was hiding thirteen calls

This is the *Infest* run from the opening:

{{< figure class="wide" link="/img/album-memory-v2/mlflow-infest-trace.png" src="/img/album-memory-v2/mlflow-infest-trace.png" alt="Actual MLflow trace for the Infest distant adaptive case. Thirteen chat-model spans appear on the execution timeline; the header records 19,831 tokens. The first sufficiency response identifies missing second-half evidence." caption="The original Infest execution in MLflow 3.16.0, filtered to its thirteen chat-model calls. The first one, selected here, explains why retrieval has to expand; the header counts the complete trace. Success means the execution finished, not that its interpretation was correct." >}}

The first call did its job. It noticed there was no evidence from the second half of the album and declined to generate. At the caps that followed, the controller generated, verified, and expanded again. Those final 2,326 tokens are the memory from the last pass. They leave out the earlier contexts, the repeated instructions, the sufficiency decisions, the failed attempts, and the verdicts.

Adapting can also be cheap. A question of the same type about *Californication* was settled at the first cap, with 330 tokens of memory and a 2,305-token trajectory. But the policy averages 10,336, a long way from that short path.

{{< figure class="wide" link="/img/album-memory-v2/trajectory-economics.svg" src="/img/album-memory-v2/trajectory-economics.svg" alt="Mean tokens per trajectory for four policies, split into judging the evidence, writing the answer, and verifying it. Only adaptive memory has the first stage, with 4,881 of its 10,336 tokens." caption="Adaptive memory spends 4,881 tokens on average deciding whether the evidence is enough, more than the 3,818 it spends writing answers. Deciding and verifying are part of the system too: counting only the last generation would favor policies that push the work into other calls." >}}

That's why optimizing the context isn't the same as optimizing the agent. To see the difference you have to record the route: which evidence reached each call, what justified another round, which prompt version produced the verdict. Here that's done by `mlflow.langchain.autolog()` and `mlflow.openai.autolog()` under a root span, `context_allocation`, with one run per case and versioned prompts; [MLflow's LangGraph integration](https://mlflow.org/docs/latest/genai/tracing/integrations/listing/langgraph/) lets you add spans of your own. A complete trace shows how a verdict was reached, but it can't make the verdict right.

## It spent the most where it gained nothing

{{< figure class="wide" link="/img/album-memory-v2/task-acceptance-tokens.svg" src="/img/album-memory-v2/task-acceptance-tokens.svg" alt="Two heatmaps compare four policies across six task types: accepted responses out of four and mean whole-trajectory tokens." caption="Four questions per cell, one per album. The last row, questions with no support in the sources, counts correct refusals; the others count answers the verifier accepted. One changed answer moves a cell by 25 percentage points." >}}

Broken down by type of question, the tie looks different. Adaptive memory had one more answer accepted than embeddings on adjacent songs and one more on distant songs, and it lost two on contradictions. Those were also the most expensive: **15,803 tokens** on average against **2,773**, to end up at 2/4 against 4/4. On three-song questions it averaged 11,540 against 2,850, and both policies reached 4/4. On unsupported premises it averaged 11,813 and abstained correctly in 3/4, the same as embeddings.

So it gained no advantage on any of its three most expensive kinds of question. Refusing isn't free, either: in each of its three correct abstentions, the agent had gone up through every cap before it declined to answer.

Relational retrieval without the adaptive loop, at 2,400 tokens, shows another contrast: 4/4 on distant and three-song questions, 1/4 on transformation and contradiction. Maybe relations help with some questions and get in the way of others. With four questions per cell that's a lead to follow up, and embeddings also got 4/4 on three-song questions without needing a graph.

## Per accepted answer, 13,782 tokens against 3,617

Divide all the tokens, including those spent on failures and negative questions, by the number of accepted positive answers, and adaptive memory comes to about 13,782 apiece. Embeddings at 1,600 come to about 3,617. The verifier supplies the denominator, so the measure inherits its errors.

I use input plus output tokens because the provider's receipts make them auditable. In dollars the ratio might not be 3.8, since the generator and the verifier are different models, and input, cached input, and output can be priced differently. The calculation would be, per model and at prices from a specific date, **uncached input × input price + cached input × cached price + output × output price**, after subtracting cached input from total input so it isn't counted twice.

A trajectory includes every call a policy requires, even when rerunning the experiment reused a saved receipt, so it isn't always the same as what was billed. Preparation (embeddings, relations, and cards) is counted separately. Between concurrency and reused receipts, there's no clean way to compare latency.

It isn't enough for a memory to earn back what it cost, either. Building Part I's four summaries took 27,875 input tokens. At their average saving per answer, they pay for themselves after about 9.1 queries spread evenly across the four albums, or 2.3 per album on average, counting input only. Paid off or not, they don't keep the provenance this task requires.

## The judge approved things the sources didn't say

How much is that 18 out of 20 worth? After the experiment, an AI assistant, Codex, read the prose and the claims of the **72 final responses** from three policies (full context, embeddings at 1,600 tokens, and adaptive at threshold three), compared them with the complete cards, and left [case-by-case notes](/examples/album-memory-v2/editorial-audit.json). It isn't a human review, and it isn't blind either: Codex already knew how each policy had scored. So what follows are cases anyone can check against the source, with no new accuracy percentage.

### A valid address for a sentence that says something else

The expensive *Infest* answer attributes societal manipulation to T01 and cites `T04:C2`. The verifier accepted it. A filter in code that compares the song number with the citation does catch it, and brings adaptive memory down from 18 accepted answers to 17, or 85%. Embeddings stay at 90%.

That filter seems to name a winner, but look at the embedding answer to the three-song question about Natalia Lafourcade. It describes T08 as nostalgia and loss, and the source it cites, `T08:C1`, says that distance doesn't diminish closeness. The number matches, the address exists, and the filter sees nothing odd. The verifier did read both statements, and took one as support for the other. Under this verifier, embeddings are still the economical choice. They haven't shown that 90% of their answers are correct.

### Two different emotions aren't a contradiction

Another question asked for evidence against the idea that *De todas las flores* moves in a straight line. Full context and embeddings answered with the solitude of T01 and the gratitude of T10; adaptive memory, with the sorrow of T02 and the celebration of T12. Either pair can fit a straightforward story of recovery. To challenge that story you'd have to show a return, a persistence, a reversal, or two emotions living side by side. The songs were sensible choices, and retrieving more text wouldn't have supplied the missing argument.

The verifier also contradicted itself. The full-context and embedding answers have the same main text and the same claims, and differ only in the note on limitations. It accepted one and rejected the other for not citing two distinct, separated songs, when it cited the first and the tenth. That's a single case, and it doesn't measure how much the judge varies.

### The reference had the album in the wrong order

For the transformation question on *Abbey Road*, the reference answer compares the burden in T15 with the renewal in T07 and calls T07 the later song. It comes earlier. The answers from all three policies also read as a movement from burden to hope, and the verifier accepted all three.

The contrast between the two songs is legitimate, and the question allowed it. What the album doesn't support is the order. Correcting the answers alone would leave the reference as it is, along with a question that says "transformation" and so invites you to assume a direction. The next evaluation should name **contrast**, **ordered change**, and **continuity of a voice** separately.

It wasn't the only faulty reference. Across six of the 20 positive questions, seven IDs belonged to the song just before the one the reference describes. The verifier never saw the references, so the accepted answers and the tokens are the same. What was off, in the [complete results table](/examples/album-memory-v2/policy_means.csv), is how much of the evidence named in the references each policy retrieved and cited. With the IDs corrected, the full-context answers cite 61.4% of it, where the table said 68.2%. The whole drop comes from three questions about distant songs. In all three, the full-context answer cited the song with the original ID, which also fits the question. Two of them ask about something the card of the described song never mentions: mortality in one, repetition in the other. One more question, on *Californication*, asks for two songs next to each other, and its reference describes the fifth and the seventh.

### Three roles spread over four songs

On the three-song question about *Californication*, full context and embeddings describe a beginning, a middle, and an end, but cite four songs. The middle combines identity from T02 with societal pressure from T07. Each citation can be true on its own. The gate asks for at least three positions and some distance between the ends, and it has no way of knowing which song is the middle one, or whether the prose follows the order of the citations. A better contract would make the answer name the song for each role and check the sources against that role.

The unsupported-premise question on the same album asked whether its narrator resolves every feeling of rupture and longing by the final track. No card says so, and the three policies in the audit concluded that those feelings stay unresolved. The verifier accepted that too. It's a mistake much older than language models: taking the lack of proof for one thing as proof of the opposite.

In these cases the judge ran three questions together: whether the source says it, whether that's the relation the question asked for, and whether the story sounds right. The agreement with people that [LLM-as-a-judge](https://arxiv.org/abs/2306.05685) reports on other tasks doesn't validate this judge. So what's left of the tie? The tokens were spent whether or not the judge was right. The 18 against 18 depends on it.

## In conversation it did win, against a different rival

There was a separate test in which adaptive memory came out ahead. It consisted of eight four-turn conversations, one per album with full context and one with adaptive memory. In both, later turns received up to 250 tokens of earlier claims, treated as fallible.

{{< figure class="wide" link="/img/album-memory-v2/conversation-tradeoff.svg" src="/img/album-memory-v2/conversation-tradeoff.svg" alt="Full context has 11 of 16 accepted conversation turns and about 3286 tokens per turn; adaptive has 15 of 16 and about 8970 tokens per turn." caption="The turns in a conversation are linked and aren't independent samples." >}}

It had 15 of 16 turns accepted, against 11 for full context. Over those 16 turns it used 90,940 more tokens, or **22,735 for each additional accepted turn**. That describes this workload; it isn't the price of remembering better.

The rival, though, was full context. There was no conversation with embeddings, which is the comparison that mattered, and none without history. Adaptive memory changes what it retrieves, how it decides that's enough, and how many times it retries, all at once, and it's graded by the same verifier as before. From that you can't tell what helped, or whether it remembered anything over the long term. [LangGraph's documentation](https://docs.langchain.com/oss/python/langgraph/add-memory) distinguishes keeping a thread's state from sharing memory across sessions, and here everything lived inside the process. Besides, storing every card doesn't decide which ones go into the prompt.

## What the next memory has to beat

The starting point is modest: cards chosen by embeddings, with a cap of 1,600 tokens. A more elaborate memory should beat it on the same questions by retrieving and attributing the evidence more reliably, and the count should cover the whole trajectory. This controller needs two things before it can try: a limit on cumulative tokens, and a verifier that decides when to stop without also being the one that hands out the grade.

How much the tie at 18 of 20 is worth is still unknown. It comes from a judge that let errors through on both sides, while the spending, 3.8 times the tokens, comes straight from the provider's receipts. The [blind-review packet](/examples/album-memory-v2/human-review.html) already has the 72 responses, 24 per policy, shuffled and stripped of labels and scores, and no person has rated them yet. Whoever does will have to review the questions as well, because generating more answers doesn't fix a wrong reference.

I would stop this experiment here. Adding another policy would call for a new comparison, and it would be too easy to bend the question around whichever result came next. The next question is what an agent should retrieve, depending on the task, under a strict token budget. There is a plan for that Part III; as of January 1, 2027, none of it has been run.

The relation graph is still valuable to a researcher, because it puts a proposed return, a piece of counterevidence, or a disagreement between two readings where you can inspect it. Whether it helps an agent is a separate question. For the musical work, the most consequential failure was turning a comparison into a story, as in *Abbey Road*, where two songs became a passage from burden to hope that the album's order doesn't support. A better memory would leave room for the possibility that the arc isn't there.

## Data, code, and revision record

The [experiment package](/examples/album-memory-v2-study.zip) contains the cards, relations, questions, all 504 trajectories, the 32 conversation turns, the usage reported by the provider, the analysis scripts, the figures, and the review materials, and it keeps offline analysis separate from paid API runs. The [complete results table](/examples/album-memory-v2/policy_means.csv) keeps the original acceptance and the ID filter, and gives the evidence columns with the corrected IDs next to the original ones; the [task table](/examples/album-memory-v2/revision_task_table.csv) supports the heatmap.

The environment is pinned to MLflow 3.16.0 and LangGraph 1.2.11. Answers come from `gpt-4o-mini`; preparation, sufficiency, and verification use `gpt-4.1-mini`. Retrieval uses `text-embedding-3-small` on LangGraph's `InMemoryStore`, with separate namespaces for cards and relations. The relation ranking has a fixed preference for the types that suit each task, and no retriever receives the IDs in the reference answer. In MLflow, the [assessment API](https://mlflow.org/docs/latest/genai/assessments/feedback/) distinguishes whether a judgment comes from a model, from code, or from a person. The Codex audit comes from a model, not `HUMAN`, and it was kept in a separate file, leaving the original traces and scores untouched.

The complete table includes two controls that the one at the start leaves out. With the three most recent cards, 4/20 positive answers were accepted; with the original summary, none, because it doesn't keep addressable claims. That zero doesn't show that a summary that did keep them would fail. When the threshold is chosen by leaving one album out, adaptive memory reaches 18/20 at about 10,905 tokens per query, and 85% after the ID filter. That test only chooses thresholds; the corpus was already known and the embedding budget already picked.

**Revision, September 11, 2026:** the argument was reorganized around trajectory cost and evaluator validity. That version added the AI audit of 72 responses, the task-level and conversation figures, and a screenshot of the original *Infest* trace in MLflow. It didn't change any model outputs or include human judgments, and the proposed ablations haven't been run. Full lyrics, credentials, private trace databases, and the blind-review policy key remain excluded.

**Correction, December 29, 2026:** seven IDs, in six questions, pointed to the song before the one their reference describes. How much of that evidence reached the agent, and how much it cited, was recounted from the saved runs. No answer was generated or verified again. The original values stay in the table, in the `_as_run` columns. The package explains why each ID changed and shows how the results move under several alternatives.

**Figures, January 1, 2027:** redrawn from the same data, in both languages and with a version for phones. No number changed.

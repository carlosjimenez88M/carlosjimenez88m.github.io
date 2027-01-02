---
author: Carlos Daniel Jiménez
date: 2026-10-16T00:00:00-06:00
lastmod: 2027-01-01
title: "A Promise and Its Rejection in Maluma, the Closest of Eight Pairs"
description: "Of eight passages that return in the Beatles, Metallica, and Maluma, the pair two embedding models find most alike holds a promise and its rejection."
categories: ["Music Analysis", "Engineering"]
tags: ["embeddings", "music", "lyrics", "narrative", "RAG", "LangGraph", "evaluation"]
draft: false
images: ["/img/social/motif-returns.png"]
socialImageAlt: "A Promise and Its Rejection in Maluma, the Closest of Eight Pairs"
gist:
  holds: "Two passages being alike doesn't say whether the motif keeps its meaning: a promise and its refusal are the closest pair of the eight."
  fails: "The counts as general rules: these are eight hand-picked cases, and the failures belong to this setup."
  who: "An AI drafted the close readings and the 56 test sentences, and I checked them. One OpenAI model and one Anthropic model also classified the passages. No other person has reviewed any of it."
  listen:
    - { label: "Puesto Pa' Ti", url: "https://music.apple.com/us/album/puesto-pa-ti-feat-farina/1461912465?i=1461912747" }
    - { label: "And I Love Her", url: "https://music.apple.com/us/album/and-i-love-her/1441164416?i=1441164421" }
    - { label: "Welcome Home (Sanitarium)", url: "https://music.apple.com/us/album/welcome-home-sanitarium/1275600311?i=1275600556" }
readerGuide:
  summary: "In \"Puesto Pa' Ti,\" a promise and its rejection are the most similar pair of passages of the eight compared here. This essay reads eight returns in The Beatles, Metallica, and Maluma to see when a motif brings its meaning back, then tests how much of that is visible to a system that retrieves passages by similarity and hands them to a model."
  scope: "Eight returns chosen by hand on four albums (54 tracks, 53 with lyrics), two sizes of OpenAI embeddings, and one reader model each from OpenAI and Anthropic. The lyrics are read, not the music. The failure rates belong to this setup, and the models' labels don't measure accuracy."
  resources:
    - label: "Explore the eight returns and their evidence"
      url: "/research/motif-arcs/returns.html"
    - label: "Inspect convergence, divergence, and the sentence controls"
      url: "/research/motif-arcs/convergence.html"
---

Someone promises to change. A few passages later, the person hearing that promise answers that it's no longer enough. An embedding model, which turns each text into a list of numbers so that two texts can be compared, finds the two passages very much alike. Of the eight pairs compared for this essay, none has a similarity as high as that promise and its rejection.

The song is "Puesto Pa' Ti," by Maluma featuring Farina. I wanted to read it next to a declaration of love that persists in The Beatles and a command that returns after a protest in Metallica. In all three, something comes back and we know it by its words. The question is whether its meaning comes back too, and whether a system that looks for passages by resemblance could tell when it doesn't.

Following an album in order has that appeal: something that arrives later can send us back to what we thought we'd understood. The danger in handing the job to a model is that it may tell us, very fluently, about a reconciliation where there's only a promise. Something close to that happened here: given two other passages from the song, both models heard one person trying to make up, where two were arguing.

## To say something changed, you have to say what

In the earlier [study of songs about fear](/post/2026-10-11-fear-songs-embeddings/), I followed what songs fear and protect from one decade to the next. Here I stay inside the song. Knowing that a motif is about love or control tells us what to look for, but not what it's doing when it returns: reassuring, pleading, threatening, making excuses, arguing.

At first I left the question of what changes too loose. It can be the speaker's commitment, the purpose of what they say, or what a reader understands after hearing another voice. Peter Hühn, discussing [what counts as an event](https://www-archiv.fdm.uni-hamburg.de/lhn/node/39.html) in a narrative, separates changes in the represented world from the significance we give them when we interpret. With that distinction in hand, wanting to leave isn't having left, and remembering a loss doesn't make it happen at that moment. So for each return I look at four things: the words, what they do there, who says them, and what was learned or what happened that could change their force. The words don't have to be identical. A formula can come back negated and still be a return.

The passages come from the original editions of four albums: [13 tracks on *A Hard Day's Night*](https://www.thebeatles.com/hard-days-night-0), [17 on *Abbey Road*](https://www.thebeatles.com/abbey-road), [eight on *Master of Puppets*](https://www.metallica.com/releases/albums/master-of-puppets-album.html), and [16 on *11:11*](https://music.apple.com/us/album/11-11/1461912465). That's 54 tracks and 53 lyrics, because "Orion" is an instrumental. The lyrics are split into 369 ordered blocks of up to six lines, 363 of them unique. Single-word lines and section headings were removed, so a short hook may be missing here and there; when I say "all the blocks" below, I mean that processed text.

I chose the eight returns after a first reading, so that they'd show different mechanisms, and counting how many of them change would mostly describe my selection. These are also lyrics read on a page. [Elizabeth Margulis](https://collaborate.princeton.edu/en/publications/repetition/) studies how a repeated sound can be perceived differently, and none of that is measured here.

An AI drafted the eight close readings that follow, and I checked them; when I say "my reading," that's the one I mean. There are two others, one from an OpenAI model and one from an Anthropic model, which classify each return. They're small models, `gpt-5.4-mini` and Claude Haiku 4.5. The labels that come up most are *stable* and *recontextualized*, meaning that what surrounds the motif has changed its sense. I use them to argue with my reading, not to settle it.

## In The Beatles, two returns hold still and two come back with something more

"And I Love Her" resists any wish to find a drama in it, and that's why it comes first. The voice offers affection and receives tenderness; later it says the bond will last, and the declaration returns alongside images of the night sky. Between one appearance and the next there's no loss, no separation, no reconciliation. The permanence is something the singer claims, not an outcome the song has demonstrated, and it comes with a condition, which is staying near the person they love. Repeating the declaration already does something: it can reassure the other person or keep up the speaker's own confidence. But calling it a turn would explain less than accepting its constancy. Both readers classify it as stable, whether they receive only the two blocks of the return or all of them.

{{< figure class="wide" link="/img/motif-arcs/beatles-returns.svg" src="/img/motif-arcs/beatles-returns.svg" alt="Four Beatles close readings show stable assurance, acknowledgment of love, uncertainty about the future, and changed valuation of having no destination" caption="The close readings. Each row has the first appearance, the relevant context, and the chosen return, with the number of the block they come from (B002 is the song's second block). The context can lie inside the return itself, so these aren't three successive events." >}}

In "I'm Happy Just to Dance with You," dancing is enough at first, and the voice sets limits on physical intimacy. Near the end, the line that returns arrives with love beside it. I have to be careful about calling that a discovery, because the opening already anticipates it; the ending acknowledges it out loud. The limits still stand, and the dance remains most of what it was allowed to be, except that now it's also the occasion on which someone admits what they feel. Both readers call it recontextualized, with the two blocks or with all of them.

"Something" cost the essay a reading. The [lyric](https://www.thebeatles.com/something) states a wish to stay and later admits to not knowing whether love will grow. The first draft described that doubt as a qualification of the commitment that returns. But the commitment was about the present, and it had never promised to know the future. You can want to stay today without knowing what comes after, and the song says both things without letting one correct the other. With all the blocks, both readers call it stable. Their vote doesn't settle the interpretation, though it is a reason to distrust the enthusiasm for finding a turn.

The clearest change of the four is in "You Never Give Me Your Money." The phrase "nowhere to go" first appears among spent money and lost work. In the next block, it's paired with a positive description of that same condition. The circumstances don't need to be any different: having nowhere to go can be a closed future, and it can be freedom from obligations. The departure scene is a tempting explanation, but when the phrase returns the song hasn't gotten to it yet. It isn't certain, either, that the montage tells one person's life. Both readers call it recontextualized with any of the three contexts they were given.

## In Metallica, the command returns after the complaint, and it's still a command

In "Master of Puppets," the dominating force speaks in orders and boasts. Later, a dependent voice challenges the promise it was given. After that protest, the declaration of control returns. The master's position hasn't changed. What's changed is that we've now heard a complaint from inside the relationship.

A familiar narrative template would make that protest the beginning of an emancipation. The lyric doesn't give me that result. The command survives the challenge, and its repetition can carry what it's like to stay trapped after you've recognized the deception.

This was also the case that put my own framing to the hardest test. There were two passes over the eight returns. In the first, the reader could take another appearance of the motif as its target, and both providers called this return recontextualized when they had all the blocks. In the second, the two passages were fixed, and with the same blocks in view both called it stable. Between the passes, the definition of the target changed along with the instructions for binding the passages and for abstaining, so there's no telling which of those changes mattered. The difference still makes sense. If the question is about the master, he's where he was. If it's about the relationship, there's now an objection inside it. Unless I say otherwise, the labels in this essay come from the second pass.

{{< figure class="wide" link="/img/motif-arcs/metallica-returns.svg" src="/img/motif-arcs/metallica-returns.svg" alt="Master of Puppets places a dependent voice’s protest between returning commands; Sanitarium places a repeated plea within conflict over confinement and care" caption="In Sanitarium, the most explicit violent image comes after the chosen return, so it can't be what changes it." >}}

"Welcome Home (Sanitarium)" sets care against coercion. The plea to be left alone is surrounded by confinement, intrusive judgment, institutional reassurance, and collective resistance, and in that setting it can sound more defiant when it returns. A clean step from passivity to action would be too convenient, because the anger is there from early on, and the most explicit violent image only appears after the return.

With all the blocks, both readers call it recontextualized, and they disagree about whether the two pleas belong to the same voice. Some of their prose is harder to defend than their label. Even with the whole song in view, Anthropic's model calls the judgment of those watching the speaker correct and takes the isolation for a necessary protection, when that justification is exactly what the song disputes. In the first pass, also with all the blocks, it had gone from the confined person's plea to the group's resistance as if a single voice were changing.

## In "Puesto Pa' Ti," the promise comes back with a no inside it

"HP" is my control against wanting to see change everywhere. The narrator describes, several times, a woman who isn't looking for a boyfriend after a betrayal. There's tension in that, since the effort to forget is still organized around making the ex notice, but nothing shows her preference reversing. The observer's direct offer comes after the chosen refrain. I can ask what his own interest has to do with the way he tells us about her autonomy. I can't infer that she accepts. Both readers leave it as stable, with the two blocks of the return or with all of them.

{{< figure class="wide" link="/img/motif-arcs/maluma-returns.svg" src="/img/motif-arcs/maluma-returns.svg" alt="HP distinguishes a woman’s stated autonomy from an observer’s offer; Puesto Pa Ti places a negated reply after a promise and a recollection of abandonment" caption="In Puesto Pa’ Ti, someone else disputes the formula when it returns. In HP, the narrator’s closing offer doesn't show that the woman changes her preference." >}}

In "Puesto Pa' Ti" there is an answer. One voice apologizes and promises to change its habits and commit. The injured party recalls being abandoned, disputes that the apology is enough, and answers the formula with its negated version. The promise is recognizable when it returns, and by then it's part of a dispute over whether making an offer entitles you to reconciliation.

A sentiment score might tell us that one passage is more negative than the other. It wouldn't tell us that someone else is speaking now, and that this person is allowed to refuse. Whether either of them changes their mind is left open. What the song does show is two opposed roles. The returning block also mixes the refusal with the original pledge, so even one voice label per block isn't enough to describe it. With all the blocks, both readers call it recontextualized and attribute it to a role other than the one that made the promise.

So there are at least three ways to come back changed. In the money song, what changes is how much a condition is worth; in the master's, what we know about a command that stays the same; in the duet, another person answers. And in "And I Love Her" and "HP" the position persists, which is also an answer a method has to be able to give. How much of this can be seen without reading?

## A topic label doesn't say what the motif is doing

The first thing you can ask a model for is what each song is about. In an earlier pilot, the two providers annotated the songs on the four albums with a fixed list of motifs. The figure counts a motif once per song, as long as the annotation cites passages that exist.

{{< figure class="wide" link="/img/motif-arcs/en/convergence-theme-overlap.svg" src="/img/motif-arcs/en/convergence-theme-overlap.svg" alt="For each album and motif, the chart separates songs selected by both readers from those selected by only one, with intersection over union" caption="Three of the eight motifs on the list. Both readers coincide only when they pick the same motif in the same song; the share divides those songs by the ones at least one of them picked (Jaccard). A motif that wasn't picked may still be there." >}}

They agree less than the totals suggest. Of the 138 song–motif pairs that at least one of them picked, both picked 54, or 39%. How much they agree depends on the motif and the record. On *Master of Puppets*, OpenAI picks control in all seven songs with lyrics, and Anthropic in six of them. The two share the bond in nine of 13 songs on *A Hard Day's Night* and in eight of 15 on *11:11*, counting only the songs where at least one of them picked it. On *Abbey Road* the same motif drops to four of 12, and autonomy is in three songs for OpenAI and in 12 for Anthropic. The motif with the most overlap isn't in the figure. It's shelter, where they share five of six songs, too few to say much. And close totals can hide different songs: on *A Hard Day's Night*, OpenAI picks control in one song and Anthropic in two, and they don't share any.

Agreeing on the song and the motif isn't enough, either. Of the 54 song–motif pairs that both chose, only 36 get the same role. On *11:11* both often point to control, but OpenAI treats it mostly as a means or as something ambivalent, and Anthropic usually as an obstacle. Averaging them would give a cleaner figure and cover up exactly what I want to know, which is what the motif does.

## Similarity keeps the words while the claim changes

The other option is to skip the topic and measure the resemblance. Each passage becomes a vector, the list of numbers the embedding gives it, and cosine similarity compares the directions of two vectors: the closer to 1, the more alike that model finds them. The eight pairs were compared with `text-embedding-3-small` and `text-embedding-3-large`, both at 1,024 dimensions.

{{< figure class="wide" link="/img/motif-arcs/en/convergence-endpoints.svg" src="/img/motif-arcs/en/convergence-endpoints.svg" alt="Eight target-pair cosine comparisons for both encoders are placed alongside the proposed interpretive mechanisms and source IDs" caption="Puesto Pa’ Ti has the most similar pair in both models, and its second passage contains a refusal. Each model has its own scale, so a small score can't be compared with a large one." >}}

The closest pair is the same one in both models, and it's Maluma and Farina's: **0.896** in small and **0.885** in large. That doesn't prove the model fails to understand negation, because much of the phrasing recurs and the returning block carries the rejection mixed in with the apology. It does show that a very close neighbor can be the reply that disputes the first passage.

What if distance were the giveaway? With all the blocks, the two readers agree on four stable returns and four recontextualized ones. In small, the stable ones run from 0.619 to 0.855 and the recontextualized ones from 0.388 to 0.896; in large, from 0.690 to 0.848 and from 0.380 to 0.885. One range sits inside the other, and no cosine cutoff, in either direction, separates the two groups. These are eight chosen cases, too few to estimate anything in general, but in neither model does distance consistently warn us that something changed.

{{< figure class="wide" link="/img/motif-arcs/en/convergence-trajectories.svg" src="/img/motif-arcs/en/convergence-trajectories.svg" alt="Eight trajectories compare successive blocks with a fixed first appearance in both encoders; rings identify the selected target pair" caption="Each block is compared with the first chosen passage, which scores 1 against itself. The gray areas fall before or after the chosen pair. The curves show resemblance, not emotion." >}}

The figure fixes the first appearance and measures how much each later block resembles it. In "Puesto Pa' Ti," the curve climbs again at the block that contains the refusal. In "Master of Puppets" there's a peak in the middle, an echo outside the chosen pair. In "You Never Give Me Your Money" the return lands farther away, and there the reading does find a change in value. The curve is good for deciding which passages to open. To know who commands and who complains, you have to read.

It's also good for finding relatives across albums. If you average the four unique blocks of "And I Love Her" and compare them with the best block of each *Abbey Road* track, "Something" comes first in both models (0.651 and 0.678), although under that rule tracks with more blocks get more chances. One song is credited to [Lennon–McCartney](https://www.thebeatles.com/and-i-love-her) and the other to [George Harrison](https://www.thebeatles.com/something), so the resemblance is between two texts and doesn't tell us about any one songwriter's emotional life.

### A possibility can land closer than a paraphrase

Blocks mix voices. To look at negation by itself takes simpler sentences, and work like [SemAntoNeg](https://aclanthology.org/2022.blackboxnlp-1.20/) already poses the problem: telling a rewording from a change of meaning through negation or antonyms. An AI drafted sentences for four situations in English and Spanish, and I checked them. Each situation has a base statement, a paraphrase, a negation, and changes of participant, time, modality, and topic, 56 sentences in all, fixed before getting any vectors. "Elena wants to stay in this city this year," for example, is compared with its negation and with another way of saying the same thing. Denying it doesn't assert that Elena wants to leave.

{{< figure class="wide" link="/img/motif-arcs/en/convergence-controlled-negation.svg" src="/img/motif-arcs/en/convergence-controlled-negation.svg" alt="Eight bilingual templates compare paraphrase-to-base and negation-to-base cosine scores for small and large, with their paired margins" caption="The margin is the paraphrase's similarity minus the negation's. In small it's negative in three of the eight templates, one of them nearly a tie; in large, in none. These are four situations in two languages, not eight independent trials." >}}

In small, the negation lands closer to the statement than the paraphrase does in three of the eight templates: a near tie about staying, and both versions of a permission to leave. In large it never happens. That's an advantage for large on this criterion and these sentences, where the negation changes fewer words than the paraphrase and the translations share a situation.

With possibility, it happens in both models. In seven of the eight templates for each one, saying that something *might* be so lands closer to the statement than repeating it in other words. That someone might accept an apology doesn't show they've accepted it. It's the distinction a hurried reading loses when it turns a promise into a reconciliation. All 56 sentences, with their contrasts, are in the [convergence and divergence explorer](/research/motif-arcs/convergence.html).

### A song's average forgets the order

One loss comes before any of these comparisons. If you average the vectors of a song's blocks, you get the same result forward and backward. That's a property of the averaging (mean pooling), and it doesn't mean the model ignores word order inside a passage. But you can no longer ask that average what happened between one appearance and the next. A two-dimensional map loses something else. Reduced to the two directions in which they differ most (the first two principal components), these vectors keep 15.4% of their variation in small and 17.3% in large.

## The model can cite what it hasn't read

If similarity proposes the passages, what does a language model do with them? In retrieval-augmented generation (RAG), the model receives passages from the source and answers with those. In this experiment, each model answered three times about each return, once with each of three contexts: the two blocks chosen by a dense search within the song (the ones whose vectors are closest to a description of the motif), the two blocks of the return, picked by hand, or all the blocks. The question always named the IDs of the two passages to compare, even when their text hadn't arrived, and the instructions asked the model to abstain if evidence was missing.

{{< figure class="wide" link="/img/motif-arcs/targeted-langgraph-workflow.svg" src="/img/motif-arcs/targeted-langgraph-workflow.svg" alt="The executed LangGraph workflow retrieves candidate lyric blocks, chooses the context, fixes the pair of passages, asks each model for its interpretation, and checks the cited IDs before a separate comparison" caption="The workflow records which passages it supplied and checks the citations against them. That confirms the model had the text it cites, not that the text supports the interpretation." >}}

It's built with LangGraph, a library for chaining steps that call models, and it's a workflow in the sense of its [documentation](https://docs.langchain.com/oss/python/langgraph/workflows-agents): the steps are prescribed. What it adds is a trace showing which text each response received. What it compares is access to the evidence. It doesn't test order, which is what [ChronoRAG](https://arxiv.org/abs/2508.18748) and [NAREOR](https://arxiv.org/abs/2104.06669) study. Here the blocks always follow the order of the source, and from one context to another both the amount of text and its selection change, so it can't isolate the effect of an intervening verse either.

{{< figure class="wide" link="/img/motif-arcs/return-evidence-exposure.svg" src="/img/motif-arcs/return-evidence-exposure.svg" alt="For each of the eight songs, which blocks the model received with the dense search, with the chosen pair, and with all the blocks" caption="The dense search keeps both passages in three of eight cases. An empty gold ring is a passage the question names and the model never received. The other two contexts contain the pair by design." >}}

The search, run on the vectors from small, kept both passages in three of the eight cases. What happened in the others is in the first row:

| Context | Cases with both passages supplied | Responses citing a passage they didn't receive | Responses that cite only what they received and answer only with both passages |
| --- | ---: | ---: | ---: |
| Dense search, two blocks | 3/8 | 8/16 | 7/16 |
| The two blocks of the return | 8/8 by design | 0/16 | 16/16 |
| All the blocks | 8/8 by design | 0/16 | 16/16 |

**Eight of the sixteen** responses with dense search cite an ID whose text they never received. All eight are among the ten that were missing at least one of the two passages; seven of those ten gave a relation anyway, despite the instruction to abstain. Of the three that did abstain, two also cited material they didn't have.

The question carried the IDs, so a response could copy them. So where did the interpretation around them come from? It could have been memory, inference, or a familiar pattern, and this run can't tell us. What we can see is that asking for abstention wasn't enough, and that a check looking only at whether the ID exists in the corpus would have passed those citations. With the other two contexts it doesn't happen once, and there the passages arrive by design. The rate belongs to this setup, not to RAG in general: it's 48 responses to 42 distinct inputs, because in three songs the search chose the same two blocks as I did. Each response was capped at 1,000 tokens, the pieces of words models count in, and no repetition was planned to measure how much they vary.

### With two retrieved blocks, two voices became one

In the first pass, with only two similar blocks from "Puesto Pa' Ti," both providers merged the refusal and the appeal into a single voice moving toward reconciliation. They agreed, and they erased the disagreement in the song. A summary like that can keep all the vocabulary of love and forgiveness and lose track of who has the power to accept.

{{< figure class="wide" link="/img/motif-arcs/targeted-rag-comparison.svg" src="/img/motif-arcs/targeted-rag-comparison.svg" alt="Table of the eight returns with the labels for relation and voice that two models gave with each of the three contexts; responses that failed the source checks are framed in red" caption="Red frame: the response cites a passage it didn't receive, or answers without having both. That two models agree doesn't make the reading right." >}}

In the second pass, going from the two blocks of the return to the whole song leaves **14 of the 16** relation labels as they were. The two that change are both for "Puesto Pa' Ti": OpenAI goes from stable to recontextualized, and Anthropic from voice contrast to recontextualized. In several of the other songs, like the dancing one, the six-line blocks already carried the difference. More context changed the label for the relation only in the song where two people are arguing.

### Two readers can reach the same verdict for different reasons

With the whole song, the readers agree on the relation in all eight cases, one more than with the two blocks. At the same time, agreement about the voice drops from eight to seven, and about the event category, from three to two. In "Sanitarium" they arrive at the same label, and only OpenAI hears a distinct voice.

That they agree so little on events may say more about the question than about the readers. The options were `actual`, `recalled`, `quoted`, `hypothetical`, `none`, and `unclear`, and an event that's quoted or recalled may also have happened. The category forced a choice between things that can be true together. More votes won't fix that; the question has to be rebuilt. The [evidence explorer](/research/motif-arcs/returns.html) puts the passages, the contexts, the readings, and the failed citations side by side, with paraphrases in place of lyrics.

## To follow a motif, you need to know who is speaking {#write-down-who-is-speaking-and-check-what-the-model-was-given}

In these eight cases, the motif sometimes brings its meaning back and sometimes brings only the words. Similarity doesn't tell one from the other, and a model that cites the right passage may never have received it.

What I propose is to use similarity as a pointer to the passages worth opening. On top of that goes a second layer, a graph where each node is a claim with its speaker, and each edge says whether the claim reaffirms another, qualifies it, objects to it, answers it, or gives a reason for it. For each claim we'd need to note separately who makes it, what time it's about, and how much commitment it carries, which is what the event category was squeezing into one box.

{{< figure class="wide" link="/img/motif-arcs/en/convergence-argument-map.svg" src="/img/motif-arcs/en/convergence-argument-map.svg" alt="Editorial proposition maps for Something, Master of Puppets, and Puesto Pa Ti distinguish persistence, compatibility, and an objection from another role" caption="The arrows name relations I propose; they don't prove that one claim causes another. In Puesto Pa’ Ti I separated two voices that share a block. In Master of Puppets, I infer the role of whoever commands from how it addresses the person who depends on it." >}}

These maps come from the close readings; no embedding set their positions. In "Something," the two claims are about different times and can hold together. In "Master of Puppets," the command persists while someone objects to its authority. In "Puesto Pa' Ti," one voice rejects what the other offers, and keeping them apart prevents us from telling that exchange as one person's emotional growth.

The workflow that ran already checks each cited ID against the IDs of the passages the model received. Any RAG system should do that. It confirms the passage was available, not that it supports the interpretation. What's missing is to separate each speaker's turns and record their claims; when a voice it needs isn't there, to retrieve again or stop; and when the readers disagree about who's speaking, to keep both versions with their sources. That graph doesn't exist yet.

Neither do the comparisons that would tell us whether it works. All of them need the same pair of passages in every condition, and the criteria fixed before looking. One is to split the same utterances by speaker instead of every six lines, single-word hooks included, and see whether the refusal is recovered. Another is to supply the same passages in order and shuffled, with the same budget. We could also remove only the passage we credit with the reason, put in another of similar size, and see whether the interpretation loses its support. The sentence control needs more paraphrases, negations with other scopes, and cases set aside before anything is tuned. And there's the singing voice, which exists here only in writing: what changes when we add the music, or when we ask the people listening?

For now there are eight cases, and they pull in two directions. I went looking for change, and with the whole song in view both models leave four of the returns where they were. But the pair that both embedding models find closest is the one where somebody refuses. Given two similar passages from that song, both language models heard one person moving toward a reconciliation. In "Puesto Pa' Ti," the voice that got lost was the one saying no.

<details>
<summary><strong>Experiment record and practical limits</strong></summary>

The original pilot, which covered whole albums, is preserved alongside the two exploratory passes over the eight returns. It used `gpt-5.4-mini` and `claude-haiku-4-5-20251001`, 106 song annotations, 48 RAG responses about the albums, a controlled test of 64 responses about invented scenes, and two OpenAI embedding sizes at 1,024 dimensions. The original RAG output cap of 250 tokens truncated thirteen Anthropic responses; the two passes over the returns use a larger, equal cap. Provider comparisons here describe these specific configurations, not the providers' best available performance.

The original song annotations agreed least often on stance (21 of 51 pairs with valid values), and fifteen of 106 annotations failed at least one full-schema check. The motif figure above checks the cited passages for each motif separately, so a motif can count even if another field of the same annotation failed. Withheld metadata also did not fully anonymize familiar lyrics: providers identified eleven of sixteen samples in the recognition probe.

The two passes over the returns each have 48 cells and 42 distinct input conditions. Only the second fixed the pair of passages; in the first, the target was left open. The cases and the changes in instructions came after the pilot was inspected, so neither pass is a held-out confirmation. The queries start from descriptions of each motif written for this study, and the dense search uses the vectors of the original lyrics, not the pilot's annotations. The three contexts have different input budgets, so they aren't compared at equal token cost.

Together the two passes add 90 completed calls to the models. In each one, three duplicated requests went out at the same time before the first answer was saved, and three cells reused a saved one. Those duplicates are an accident and don't measure how much the answers vary. The sentence test added two embedding requests for 56 sentences written for it, with the design fixed before the vectors were obtained. The whole study cost about USD 0.60, estimated from the configured rates and not from an invoice.

Lyrics and raw provider receipts remain in the private cache. Public artifacts contain source metadata, metrics, categorical outputs, and short paraphrases, with fields echoing source wording omitted. I chose the four albums, and artist, era, language, and kind of album change together from one to the next, so this compares cases and can't say what any of those differences does. No model's vote serves as a reference for the interpretations, and nothing about the sound was measured.

</details>

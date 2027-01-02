---
author: Carlos Daniel Jiménez
date: 2026-10-16T00:00:00-06:00
title: "When the Motif Returns, Does Its Meaning Return Too?"
description: "Of eight passages that return in the Beatles, Metallica, and Maluma, the pair two embedding models find most alike holds a promise and its rejection."
categories: ["Music Analysis", "Engineering"]
tags: ["embeddings", "music", "lyrics", "narrative", "RAG", "LangGraph", "evaluation"]
draft: false
images: ["/img/social/motif-returns.png"]
socialImageAlt: "When the motif returns, does its meaning return too? The Beatles, Metallica, and Maluma featuring Farina."
gist:
  holds: "Two passages being alike doesn't say whether the motif keeps its meaning: a promise and its refusal are the closest pair of the eight."
  fails: "The counts as general rules: these are eight hand-picked cases, and the failures belong to this setup."
  who: "One OpenAI model and one Anthropic model read the passages. No one else has validated their labels."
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

Someone promises to change. A few passages later, the person hearing that promise answers that it's no longer enough. An embedding model compares the two passages and finds them very much alike. Of the eight pairs compared for this essay, none has a similarity as high as that promise and its rejection.

The song is "Puesto Pa' Ti," by Maluma featuring Farina. I wanted to read it next to a declaration of love that persists in The Beatles and a command that returns after a protest in Metallica. In all three, something comes back and we know it by its words. The question is whether its meaning comes back too, and whether a system that looks for passages by resemblance could tell when it doesn't.

Following an album in order has that appeal: something that arrives later can send us back to what we thought we'd understood. The danger in handing the job to a model is that it may tell us, very fluently, about a reconciliation where there's only a promise. Something close to that happened here: given two other passages from the song, both models heard one person trying to make up, where two were arguing.

## To say something changed, you have to say what

In the earlier [study of songs about fear](/post/2026-10-11-fear-songs-embeddings/), I followed what songs fear and protect from one decade to the next. Here I stay inside the song. Knowing that a motif is about love or control tells us what to look for, but not what it's doing when it returns: reassuring, pleading, threatening, making excuses, arguing.

At first I left the question of what changes too loose. It can be the speaker's commitment, the purpose of what they say, or what a reader understands after hearing another voice. Peter Hühn, discussing [what counts as an event](https://www-archiv.fdm.uni-hamburg.de/lhn/node/39.html) in a narrative, separates changes in the represented world from the significance we give them when we interpret. With that distinction in hand, wanting to leave isn't having left, and remembering a loss doesn't make it happen at that moment. So for each return I look at four things: the words, what they do there, who says them, and what was learned or what happened that could change their force. The words don't have to be identical. A formula can come back negated and still be a return.

The passages come from the original editions of four albums: [13 tracks on *A Hard Day's Night*](https://www.thebeatles.com/hard-days-night-0), [17 on *Abbey Road*](https://www.thebeatles.com/abbey-road), [eight on *Master of Puppets*](https://www.metallica.com/releases/albums/master-of-puppets-album.html), and [16 on *11:11*](https://music.apple.com/us/album/11-11/1461912465). That's 54 tracks and 53 lyrics, because "Orion" is an instrumental. The lyrics are split into 369 ordered blocks of up to six lines, 363 of them unique. Single-word lines and section headings were removed, so a short hook may be missing here and there; when I say "all the blocks" below, I mean that processed text.

I chose the eight returns after a first reading, so that they'd show different mechanisms, and counting how many of them change would mostly describe my selection. These are also lyrics read on a page. [Elizabeth Margulis](https://collaborate.princeton.edu/en/publications/repetition/) studies how a repeated sound can be perceived differently, and none of that is measured here.

Besides my reading there are two others, one from an OpenAI model and one from an Anthropic model, which classify each return. The labels that come up most are *stable* and *recontextualized*, meaning that what surrounds the motif has changed its sense. I use them to argue with my own reading, not to settle it.

## In The Beatles, two returns hold still and two come back with something more

"And I Love Her" resists my wish to find a drama in it, and that's why I start there. The voice offers affection and receives tenderness; later it says the bond will last, and the declaration returns alongside images of the night sky. Between one appearance and the next there's no loss, no separation, no reconciliation. The permanence is something the singer claims, not an outcome the song has demonstrated, and it comes with a condition, which is staying near the person they love. Repeating the declaration already does something: it can reassure the other person or keep up the speaker's own confidence. But calling it a turn would explain less than accepting its constancy. Both readers classify it as stable, whether they receive only the two blocks of the return or all of them.

{{< figure class="wide" link="/img/motif-arcs/beatles-returns.svg" src="/img/motif-arcs/beatles-returns.svg" alt="Four Beatles close readings show stable assurance, acknowledgment of love, uncertainty about the future, and changed valuation of having no destination" caption="Interpretations by the author, with source IDs. Each row identifies the earlier target, relevant context, and the specified return. Context can lie inside a target block. The columns do not represent three successive events." >}}

In "I'm Happy Just to Dance with You," dancing is enough at first, and the voice sets limits on physical intimacy. Near the end, the line that returns arrives with love beside it. I have to be careful about calling that a discovery, because the opening already anticipates it; the ending acknowledges it out loud. The limits still stand, and the dance remains most of what it was allowed to be, except that now it's also the occasion on which someone admits what they feel. Both readers call it recontextualized, with the two blocks or with all of them.

"Something" made me withdraw a reading I wanted to defend. The [lyric](https://www.thebeatles.com/something) states a wish to stay and later admits to not knowing whether love will grow. I first described that doubt as a qualification of the commitment that returns. But the commitment was about the present, and it had never promised to know the future. You can want to stay today without knowing what comes after, and the song says both things without letting one correct the other. With all the blocks, both readers call it stable. Their vote doesn't settle the interpretation, though it did give me a reason to distrust my enthusiasm for finding a turn.

The clearest change of the four is in "You Never Give Me Your Money." The phrase "nowhere to go" first appears among spent money and lost work. In the next block, it's paired with a positive description of that same condition. The circumstances don't need to be any different: having nowhere to go can be a closed future, and it can be freedom from obligations. The departure scene is a tempting explanation, but when the phrase returns the song hasn't gotten to it yet. It isn't certain, either, that the montage tells one person's life. Both readers call it recontextualized with any of the three contexts they were given.

## In Metallica, the command returns after the complaint, and it's still a command

In "Master of Puppets," the dominating force speaks in orders and boasts. Later, a dependent voice challenges the promise it was given. After that protest, the declaration of control returns. The master's position hasn't changed. What's changed is that we've now heard a complaint from inside the relationship.

A familiar narrative template would make that protest the beginning of an emancipation. The lyric doesn't give me that result. The command survives the challenge, and its repetition can carry what it's like to stay trapped after you've recognized the deception.

This was also the case that put my own framing to the hardest test. There were two passes over the eight returns. In the first, the reader could take another appearance of the motif as its target, and both providers called this return recontextualized when they had all the blocks. In the second, the two passages were fixed, and with the same blocks in view both called it stable. Between the passes, the definition of the target changed along with the instructions for binding the passages and for abstaining, so there's no telling which of those changes mattered. The difference still makes sense. If the question is about the master, he's where he was. If it's about the relationship, there's now an objection inside it. Unless I say otherwise, the labels in this essay come from the second pass.

{{< figure class="wide" link="/img/motif-arcs/metallica-returns.svg" src="/img/motif-arcs/metallica-returns.svg" alt="Master of Puppets places a dependent voice’s protest between returning commands; Sanitarium places a repeated plea within conflict over confinement and care" caption="The target pair is kept distinct from surrounding material. In Sanitarium, the more explicit violent imagery appears after the chosen return; it is not a preceding causal bridge." >}}

"Welcome Home (Sanitarium)" sets care against coercion. The plea to be left alone is surrounded by confinement, intrusive judgment, institutional reassurance, and collective resistance, and in that setting it can sound more defiant when it returns. A clean step from passivity to action would be too convenient, because the anger is there from early on, and the most explicit violent image only appears after the return.

With all the blocks, both readers call it recontextualized, and they disagree about whether the two pleas belong to the same voice. Some of their prose is harder to defend than their label. One reading with less context accepts what the institution says about itself as an accurate judgment, and others merge the voice of the person confined with the voice of the group.

## In "Puesto Pa' Ti," the promise comes back with a no inside it

"HP" is my control against wanting to see change everywhere. The narrator describes, several times, a woman who isn't looking for a boyfriend after a betrayal. There's tension in that, since the effort to forget is still organized around making the ex notice, but nothing shows her preference reversing. The observer's direct offer comes after the chosen refrain. I can ask what his own interest has to do with the way he tells us about her autonomy. I can't infer that she accepts. Both readers leave it as stable, with the two blocks of the return or with all of them.

{{< figure class="wide" link="/img/motif-arcs/maluma-returns.svg" src="/img/motif-arcs/maluma-returns.svg" alt="HP distinguishes a woman’s stated autonomy from an observer’s offer; Puesto Pa Ti places a negated reply after a promise and a recollection of abandonment" caption="The return in Puesto Pa’ Ti is the clearest selected case of a recurring formula being contested by another role. In HP, the narrator’s closing offer does not demonstrate that the woman changes her preference." >}}

In "Puesto Pa' Ti" there is an answer. One voice apologizes and promises to change its habits and commit. The injured party recalls being abandoned, disputes that the apology is enough, and answers the formula with its negated version. The promise is recognizable when it returns, and by then it's part of a dispute over whether making an offer entitles you to reconciliation.

A sentiment score might tell us that one passage is more negative than the other. It wouldn't tell us that someone else is speaking now, and that this person is allowed to refuse. Whether either of them changes their mind is left open. What the song does show is two opposed roles. The returning block also mixes the refusal with the original pledge, so even one voice label per block isn't enough to describe it. With all the blocks, both readers call it recontextualized and attribute it to a role other than the one that made the promise.

So there are at least three ways to come back changed. In the money song, what changes is how much a condition is worth; in the master's, what we know about a command that stays the same; in the duet, another person answers. And in "And I Love Her" and "HP" the position persists, which is also an answer a method has to be able to give. How much of this can be seen without reading?

## A topic label doesn't say what the motif is doing

The first thing you can ask a model for is what each song is about. In an earlier pilot, the two providers annotated the songs on the four albums with a fixed list of motifs. The figure counts a motif once per song, as long as the annotation cites passages that exist.

{{< figure class="wide" link="/img/motif-arcs/en/convergence-theme-overlap.svg" src="/img/motif-arcs/en/convergence-theme-overlap.svg" alt="For each album and motif, the chart separates songs selected by both readers from those selected by only one, with intersection over union" caption="A shared selection requires the same motif in the same song. Jaccard divides that intersection by the songs selected by either reader. Album denominators are 13, 17, seven songs with lyrics, and 16. An unselected motif is not demonstrated to be absent." >}}

In broad strokes, they see the same thing. OpenAI picks control in all seven songs with lyrics on *Master of Puppets* and Anthropic in six; the bond shows up in 13 and nine tracks of *A Hard Day's Night*, and in 14 and nine of *11:11*. Up close they separate. Autonomy is in three tracks of *Abbey Road* for one provider and in twelve for the other. And similar totals can hide different songs: on *A Hard Day's Night*, OpenAI picks control in one song and Anthropic in two, and they don't share any. On *Abbey Road*, the ten and six selections of the bond come down to four songs in common, out of twelve that either one picked.

Agreeing on the song and the motif isn't enough, either. Of the 54 song–motif pairs that both chose, only 36 get the same role. On *11:11* both often point to control, but OpenAI treats it mostly as a means or as something ambivalent, and Anthropic usually as an obstacle. Averaging them would give a cleaner figure and cover up exactly what I want to know, which is what the motif does.

## Similarity keeps the words while the claim changes

The other option is to skip the topic and measure the resemblance. An embedding represents a passage as a vector, and cosine similarity compares the directions of two vectors: a higher value means they're closer in that model's geometry. The eight pairs were compared with `text-embedding-3-small` and `text-embedding-3-large`, both at 1,024 dimensions.

{{< figure class="wide" link="/img/motif-arcs/en/convergence-endpoints.svg" src="/img/motif-arcs/en/convergence-endpoints.svg" alt="Eight target-pair cosine comparisons for both encoders are placed alongside the proposed interpretive mechanisms and source IDs" caption="Cases are not ranked by narrative quality. Puesto Pa’ Ti has the highest target-pair similarity in both encoders and contains a negated reply. Absolute scores from separate encoders are not calibrated against one another." >}}

The closest pair is the same one in both models, and it's Maluma and Farina's: **0.896** in small and **0.885** in large. That doesn't prove the model fails to understand negation, because much of the phrasing recurs and the returning block carries the rejection mixed in with the apology. It does show that a very close neighbor can be the reply that disputes the first passage.

What if distance were the giveaway? With all the blocks, the two readers agree on four stable returns and four recontextualized ones. In small, the stable ones run from 0.619 to 0.855 and the recontextualized ones from 0.388 to 0.896; in large, from 0.690 to 0.848 and from 0.380 to 0.885. One range sits inside the other, and no cosine cutoff, in either direction, separates the two groups. These are eight chosen cases and not a benchmark, but in neither model does distance consistently warn us that something changed.

{{< figure class="wide" link="/img/motif-arcs/en/convergence-trajectories.svg" src="/img/motif-arcs/en/convergence-trajectories.svg" alt="Eight trajectories compare successive blocks with a fixed first appearance in both encoders; rings identify the selected target pair" caption="Each song has a fixed anchor, whose similarity to itself is one. Gray regions fall outside the selected interval, preserving the location of later context. The curves show semantic echoes, not emotional arcs or agreement scores." >}}

The figure fixes the first appearance and measures how much each later block resembles it. In "Puesto Pa' Ti," the curve climbs again at the block that contains the refusal. In "Master of Puppets" there's a peak in the middle, an echo outside the chosen pair. In "You Never Give Me Your Money" the return lands farther away, and there the reading does find a change in value. The curve is good for deciding which passages to open. To know who commands and who complains, you have to read.

It's also good for finding relatives across albums. If you average the four unique blocks of "And I Love Her" and compare them with the best block of each *Abbey Road* track, "Something" comes first in both models (0.651 and 0.678), although under that rule tracks with more blocks get more chances. One song is credited to [Lennon–McCartney](https://www.thebeatles.com/and-i-love-her) and the other to [George Harrison](https://www.thebeatles.com/something), so the resemblance is between two texts and doesn't tell us about any one songwriter's emotional life.

### A possibility can land closer than a paraphrase

Blocks mix voices. To look at negation by itself takes simpler sentences, and work like [SemAntoNeg](https://aclanthology.org/2022.blackboxnlp-1.20/) already poses the problem: telling a rewording from a change of meaning through negation or antonyms. I wrote four situations in English and Spanish. Before getting any vectors, I fixed for each one a base statement, a paraphrase, a negation, and changes of participant, time, modality, and topic, 56 sentences in all. "Elena wants to stay in this city this year," for example, is compared with its negation and with another way of saying the same thing. Denying it doesn't assert that Elena wants to leave.

{{< figure class="wide" link="/img/motif-arcs/en/convergence-controlled-negation.svg" src="/img/motif-arcs/en/convergence-controlled-negation.svg" alt="Eight bilingual templates compare paraphrase-to-base and negation-to-base cosine scores for small and large, with their paired margins" caption="Margin is paraphrase cosine minus negation cosine. Small has three negative margins among eight templates, including one near tie; large has none. Four authored situations are translated into two languages. No threshold was fitted and the counts do not estimate general accuracy." >}}

In small, the negation lands closer to the statement than the paraphrase does in three of the eight templates: a near tie about staying, and both versions of a permission to leave. In large it never happens. That's an advantage for large on this criterion and these sentences, where the negation changes fewer words than the paraphrase and the translations share a situation.

With possibility, it happens in both models. In seven of the eight templates for each one, saying that something *might* be so lands closer to the statement than repeating it in other words. That someone might accept an apology doesn't show they've accepted it. It's the distinction a hurried reading loses when it turns a promise into a reconciliation. All 56 sentences, with their contrasts, are in the [convergence and divergence explorer](/research/motif-arcs/convergence.html).

### A song's average forgets the order

One loss comes before any of these comparisons. If you average the vectors of a song's blocks, you get the same result forward and backward. That's a property of the averaging (mean pooling), and it doesn't mean the model ignores word order inside a passage. But you can no longer ask that average what happened between one appearance and the next. A two-dimensional map loses something else: the first two principal components keep 15.4% and 17.3% of the variance.

{{< figure class="wide" link="/img/motif-arcs/pca-variance.svg" src="/img/motif-arcs/pca-variance.svg" alt="Cumulative explained variance of the first principal components in the two embedding models" caption="The first two principal components retain 15.4% and 17.3% of variance. A reduced-dimensional picture is a partial view; its axes do not automatically represent an argument." >}}

## The model can cite what it hasn't read

If similarity proposes the passages, what does a language model do with them? In retrieval-augmented generation (RAG), the model receives passages from the source and answers with those. In this experiment, for each return, each provider received one of three contexts: the two blocks chosen by a dense search within the song, the two blocks of the return, picked by hand, or all the blocks. The question always named the IDs of the two passages to compare, even when their text hadn't arrived, and the instructions asked the model to abstain if evidence was missing.

{{< figure class="wide" link="/img/motif-arcs/targeted-langgraph-workflow.svg" src="/img/motif-arcs/targeted-langgraph-workflow.svg" alt="The executed LangGraph workflow retrieves lyric candidates, applies an evidence policy, binds target passages, interprets and checks citation IDs before a separate comparison" caption="The implementation records exposed IDs and source checks. Checking a citation against the supplied IDs confirms that its source text was available to the model. It does not establish that the text entails the interpretation." >}}

It's a bounded workflow, in the sense of the [LangGraph documentation](https://docs.langchain.com/oss/python/langgraph/workflows-agents): the steps are prescribed, and what it adds is a trace showing which text each response received. What it compares is access to the evidence. It doesn't test order, which is what [ChronoRAG](https://arxiv.org/abs/2508.18748) and [NAREOR](https://arxiv.org/abs/2104.06669) study. Here the blocks always follow the order of the source, and from one context to another both the amount of text and its selection change, so it can't isolate the effect of an intervening verse either.

{{< figure class="wide" link="/img/motif-arcs/return-evidence-exposure.svg" src="/img/motif-arcs/return-evidence-exposure.svg" alt="Eight song-level exposure maps compare the retrieved top two blocks, selected endpoints and all retained song blocks" caption="Dense top-two retrieval retains both specified targets in three of eight cases. Empty gold rings identify a target whose text was not supplied. The other policies retain their targets by construction." >}}

The search, run on the vectors from small, kept both passages in three of the eight cases. What happened in the others is in the first row:

| Evidence policy | Both targets supplied, cases | Responses citing an unexposed ID | Responses passing citation-ID and target-binding checks |
| --- | ---: | ---: | ---: |
| Dense top two | 3/8 | 8/16 | 7/16 |
| Selected endpoints | 8/8 by design | 0/16 | 16/16 |
| All retained song blocks | 8/8 by design | 0/16 | 16/16 |

**Eight of the sixteen** responses with dense search cite an ID whose text they never received. Ten were missing at least one of the two passages, and seven of those ten gave a relation anyway, despite the instruction to abstain. Of the three that did abstain, two also cited material they didn't have.

The question carried the IDs, so a response could copy them. So where did the interpretation around them come from? It could have been memory, inference, or a familiar pattern, and this run can't tell us. What we can see is that asking for abstention wasn't enough, and that a check looking only at whether the ID exists in the corpus would have passed those citations. With the other two contexts it doesn't happen once, and there the passages arrive by design. The rate belongs to this setup, not to RAG in general: it's 48 cells with 42 distinct inputs, a cap of 1,000 tokens per response, and no planned repetition to measure how much they vary.

### With two retrieved blocks, two voices became one

In the first pass, with only two similar blocks from "Puesto Pa' Ti," both providers merged the refusal and the appeal into a single voice moving toward reconciliation. They agreed, and they erased the disagreement in the song. A summary like that can keep all the vocabulary of love and forgiveness and lose track of who has the power to accept.

{{< figure class="wide" link="/img/motif-arcs/targeted-rag-comparison.svg" src="/img/motif-arcs/targeted-rag-comparison.svg" alt="Eight-by-six comparison of raw relation labels and target-voice labels across three context policies and two providers, with failed source contracts outlined in red" caption="Red frames preserve the raw answer while marking failed citation or target-binding checks. Stable, recontextualized and distinct-voice labels answer different aspects of the reading; agreement is not an accuracy score." >}}

In the second pass, going from the two blocks of the return to the whole song leaves **14 of the 16** relation labels as they were. The two that change are both for "Puesto Pa' Ti": OpenAI goes from stable to recontextualized, and Anthropic from voice contrast to recontextualized. In several of the other songs, like the dancing one, the six-line blocks already carried the difference. More context changed the label for the relation only in the song where two people are arguing.

### Two readers can reach the same verdict for different reasons

{{< figure class="wide" link="/img/motif-arcs/en/convergence-agreement.svg" src="/img/motif-arcs/en/convergence-agreement.svg" alt="Provider agreement is compared by relation, voice, and event category: seven to eight, eight to seven, and three to two matching cases" caption="Each count concerns matching provider labels among eight cases under the two policies. These are neither repeated trials nor accuracy estimates. The inherited event categories mix dimensions and do not provide a clean measure of narrative understanding." >}}

With the whole song, the readers agree on the relation in all eight cases, one more than with the two blocks. At the same time, agreement about the voice drops from eight to seven, and about the event category, from three to two. In "Sanitarium" they arrive at the same label, and only OpenAI hears a distinct voice.

That they agree so little on events may say more about the question than about the readers. The options were `actual`, `recalled`, `quoted`, `hypothetical`, `none`, and `unclear`, and an event that's quoted or recalled may also have happened. The category forced a choice between things that can be true together. More votes won't fix that; the question has to be rebuilt. The [evidence explorer](/research/motif-arcs/returns.html) puts the passages, the contexts, the readings, and the failed citations side by side, with paraphrases in place of lyrics.

## Write down who is speaking, and check what the model was given

In these eight cases, the motif sometimes brings its meaning back and sometimes brings only the words. Similarity doesn't tell one from the other, and a model that cites the right passage may never have received it.

{{< figure class="wide" link="/img/motif-arcs/embeddings-to-rag.svg" src="/img/motif-arcs/embeddings-to-rag.svg" alt="A conceptual path connects ordered lyric passages, an embedding space, selected evidence and a checked narrative claim" caption="The three tasks remain connected: find a possible echo, recover the evidence around it, and justify the relation. An embedding neighbor supplies the first step." >}}

What I propose is to use similarity as a pointer to the passages worth opening. On top of that goes a second layer, a graph where each node is a claim with its speaker, and each edge says whether the claim reaffirms another, qualifies it, objects to it, answers it, or gives a reason for it. For each claim we'd need to note separately who makes it, what time it's about, and how much commitment it carries, which is what the event category was squeezing into one box.

{{< figure class="wide" link="/img/motif-arcs/en/convergence-argument-map.svg" src="/img/motif-arcs/en/convergence-argument-map.svg" alt="Editorial proposition maps for Something, Master of Puppets, and Puesto Pa Ti distinguish persistence, compatibility, and an objection from another role" caption="Source IDs support an interpretation by the author. Edges name proposed interpretive relations and do not prove causation. Puesto Pa’ Ti separates turns that share a block. In Master of Puppets, the controlling role is inferred from how it addresses the dependent person." >}}

These maps are drawn by hand; no model learned their positions. In "Something," the two claims are about different times and can hold together. In "Master of Puppets," the command persists while someone objects to its authority. In "Puesto Pa' Ti," one voice rejects what the other offers, and keeping them apart prevents us from telling that exchange as one person's emotional growth.

The workflow that ran already checks each cited ID against the IDs of the passages the model received. Any RAG system should do that. It confirms the passage was available, not that it supports the interpretation. What's missing is to separate each speaker's turns and record their claims; when a voice it needs isn't there, to retrieve again or stop; and when the readers disagree about who's speaking, to keep both versions with their sources. That graph doesn't exist yet.

Neither do the comparisons that would tell us whether it works. All of them need the same pair of passages in every condition, and the criteria fixed before looking. One is to split the same utterances by speaker instead of every six lines, single-word hooks included, and see whether the refusal is recovered. Another is to supply the same passages in order and shuffled, with the same budget. We could also remove only the passage we credit with the reason, put in another of similar size, and see whether the interpretation loses its support. The sentence control needs more paraphrases, negations with other scopes, and cases set aside before anything is tuned. And there's the singing voice, which exists here only in writing: what changes when we add the music, or when we ask the people listening?

All of this costs the work that similarity promised to save. Someone has to separate by hand the voices that share a block, and we have to accept a system that will sometimes say it's missing one and leave it there. In "Puesto Pa' Ti," the voice that got lost was the one saying no.

<details>
<summary><strong>Experiment record and practical limits</strong></summary>

The original album-wide pilot is preserved alongside the two exploratory passes over the eight returns. It used `gpt-5.4-mini` and `claude-haiku-4-5-20251001`, 106 song annotations, 48 album-RAG responses, a 64-cell authored synthetic harness, and two OpenAI embedding sizes at 1,024 dimensions. The original RAG output cap of 250 tokens truncated thirteen Anthropic responses; the two passes over the returns use a larger, equal cap. Provider comparisons here describe these specific configurations, not the providers' best available performance.

The original song annotations agreed least often on stance (21 of 51 pairs with valid values), and fifteen of 106 annotations failed at least one full-schema check. The motif profile above checks the source IDs for each motif separately; it does not quietly turn incomplete full annotations into literary ground truth. Withheld metadata also did not fully anonymize familiar lyrics: providers identified eleven of sixteen samples in the recognition probe.

The two passes over the returns each have 48 cells and 42 distinct input conditions. Only the second fixed the pair of passages; in the first, the target was left open. The cases and the changes in instructions came after the pilot was inspected, so neither pass is a held-out confirmation. Analyst-written motif descriptions guide the queries, and the dense search uses the vectors of the original lyrics, not the pilot's annotations. The three contexts have different input budgets, so they aren't compared at equal token cost.

Together the two passes add 90 completed provider calls: in each one, three identical concurrent requests were dispatched before the cache was populated, while three cells reused a result. Those incidental duplicates do not form a planned stochastic evaluation. The request helper now locks identical payloads to prevent that race in subsequent runs. The sentence diagnostic added two embedding requests for 56 original sentences, with the design fixed and reviewed before the vectors were obtained. Their estimated local cost was USD 0.0000993; the accumulated ledger is USD 0.59965462 under its configured rates, rather than a provider invoice.

Lyrics and raw provider receipts remain in the private cache. Public artifacts contain source metadata, metrics, categorical outputs, and short paraphrases, with fields echoing source wording omitted. The corpus was deliberately selected, and artist, era, language, and album form are confounded. These choices support comparison of cases, not population estimates. No model vote supplies independent reference labels for the interpretations, and no acoustic features were measured.

</details>

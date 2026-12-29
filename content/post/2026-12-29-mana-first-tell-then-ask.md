---
author: Carlos Daniel Jiménez
date: 2026-12-29T00:00:00-06:00
title: "First They Tell, Then They Ask: The Arc of 94 Maná Songs"
description: "In Maná's lyrics the past opens the song, and orders, pleas and futures close it. A word network and the distance between embeddings couldn't see it, which leads to a proposal: test every measure of text with a copy, with the same text backwards and with a neighbor that should say no."
categories: ["Music Analysis", "Engineering"]
tags: ["Maná", "lyrics", "narrative", "embeddings", "widyr", "tidygraph", "evaluation", "MIR"]
draft: false
primary_line: narrative-arcs
bridge_line: ai-engineering
images: ["/img/social/mana-tell-ask.png"]
socialImageAlt: "First they tell, then they ask: the arc of 94 Maná songs."
readerGuide:
  summary: "Maná's lyrics tend to begin by telling what happened and to end by asking, ordering or announcing. The pattern turned up in a group of 35 songs and held, less strongly, in another 59. A Wikipedia biography also leaves the past behind, but trades it for the present; in the songs, orders, pleas and futures take the place it leaves. A word network and the distance between embeddings missed it, for reasons you can check on any text."
  scope: "Lyrics from eight studio albums (1990–2015), compared with pop, rock, fables, letters, speeches and biographies in Spanish. The request is concentrated at the end: without the last four lines, a quarter of the rise is left. A program tagged the verbs and two language models assigned the themes; no person has reviewed either. The audio covers five songs from the 1995 album."
  resources:
    - label: "Measures by song: verbs, turn, themes and \"we\" (CSV)"
      url: "/research/mana-tell-ask/songs.csv"
    - label: "Beginning and end of each kind of text (JSON)"
      url: "/research/mana-tell-ask/profiles.json"
    - label: "Both networks, without lyrics (JSON)"
      url: "/research/mana-tell-ask/networks.json"
---

"Te lloré todo un río," Maná sings: I cried you a whole river. The next line is "Ahora llórame un mar," now cry me a sea. It's the same verb with a different job. *Lloré* reports a grief that's over; *llórame* sends the bill to whoever caused it. In the coda, while the voice keeps repeating that it cried a river, the only new things it says are two orders: "Piérdete en tu mar" (get lost in your sea) and "Llórame, llórame, llórame."

The song is "Te lloré un río," from 1992, and taken together, the band's lyrics do from beginning to end what it does in two lines. Across the 94 songs on the eight studio albums Maná released between 1990 and 2015, an average of 27% of the verbs in the first fifth of a lyric are in the past tense. By the last fifth it's 9%. Orders, pleas and futures go the other way, from 13% to 28%. First they tell, then they ask.

I was looking for something else. Listening to *Cuando los ángeles lloran* (When the Angels Cry), the 1995 album, I had the impression that wounded nature and lost love spoke the same language, one of rain and weeping. I wanted to measure it with a word network, with embeddings, which turn each stanza into a point on a map, and with the audio. The network and the audio mostly found the refrain, and the distance between those points doesn't care what comes first. Some of that shared language does exist, but it's in the verbs.

## The past opens the lyric and the request closes it

The count is simple. Each line goes in once, where it first appears, so the refrain doesn't get a new vote every time it returns. A program tags the tense and mood of every verb, and the lyric is cut into fifths. The pattern turned up in the first three of those albums, from 1990, 1992 and 1995. Before a single verb in the next five was counted, the prediction for them was written down: the past should fall and the requests should rise. They did, though less strongly.

{{< figure class="wide" link="/img/mana-tell-ask/tell-ask-profile.svg" src="/img/mana-tell-ask/tell-ask-profile.svg" alt="Two line charts. In the 35 songs from 1990 to 1995, past-tense verbs fall from 31 to 7 percent and orders, pleas and futures rise from 10 to 28. In the 59 from 1997 to 2015, the past falls from 24 to 11 and the requests rise from 14 to 27" caption="In the 59 test songs, the past falls and the requests rise by more than they would if the order didn't matter (p = 0.004 and p = 0.026)." >}}

The most literal case is also one of the best known. "¿Dónde jugarán los niños?" (1992) opens with what a grandfather tells, that as a boy he played among the trees, and arrives at a refrain that asks about the future: where will the children play?

"Asking" is a wide word here. It covers orders and pleas, which go from 8% to 16% of the verbs, and futures, which go from 5% to 12% and can be a promise or a threat. And most of the rise happens at the close. Cut the last four distinct lines off every lyric and the requests gain 4 points instead of 15; the past, which starts to withdraw earlier, still loses 10 of its 16. In the 59 songs from the next five albums less is left: the requests rise 2 points, the past falls 3, and both changes could be chance.

Not every song does it. In four lyrics the turn can't be measured: in three the program found neither past tense nor requests, and in the other it put every verb in the past. Of the other 90, 63 go from telling to asking, 25 go the opposite way and two stay in the middle. In 30 of those 63 you can see both halves, less past and more asking; in the rest, one of them does the work. "En el muelle de San Blas" (1997) goes on telling from "Ella despidió a su amor" (she said goodbye to her love) to "Sola, sola se quedó" (alone, she was left alone), and never asks anyone for anything. "No te rindas" (2011) opens by announcing "Va a amanecer" (dawn is coming) and doesn't have a single verb in the past.

## An encyclopedia also leaves the past, but it doesn't end up asking

The arc isn't unique to Maná. It shows up, fainter, in 128 pop songs and ballads and in 128 rock songs in Spanish. It doesn't even need music. Around 1135, [an anonymous manual from Bologna](https://medieval.ucdavis.edu/20B/Ars.Dictandi.html) taught letter writing in five parts; the third was the *narratio*, which tells the facts, and the fourth the *petitio*, which makes the request. The [collect](http://www.liturgiaetsacramenta.info/texts/tl%20misa.pdf) of the Catholic Mass often does the same in one sentence: it recalls something God did, or what God is like, and moves straight to "grant us."

What was missing was a way to know whether the count can tell a text that asks from one that only stops telling. That called for something that tells a great deal and has nothing to ask for, like a Wikipedia biography. With the rule written down before measuring, the songs were compared with 297 biographies, 109 letters and 19 speeches, all in Spanish.

The turn score didn't separate the biographies from the songs. It folds both halves into one subtraction, asking minus telling, and it goes up if the past merely goes down, so a biography gets nearly the same score as a song. Toward the end, where more than half of the articles have sections on legacy, honors or public image, the verbs move to the present, and the past loses 13 points, not far from the 16 it loses in Maná.

The difference appears when you ask what takes the place the past leaves. In the encyclopedia it's the present; orders and futures are around 1% of the verbs at the beginning and still around 1% at the end. In Maná, orders and futures take it, in almost equal parts. In the letters, the speeches and Samaniego's fables the request grows too, along with the subjunctive, which Spanish also uses for asking, or with the present tense of the moral.

{{< figure class="wide" link="/img/mana-tell-ask/what-replaces-the-past.svg" src="/img/mana-tell-ask/what-replaces-the-past.svg" alt="Bars showing what the verbs lose and gain between the beginning and the end of seven kinds of text. In Maná the past loses 16 points and orders, pleas and futures gain 15; in Wikipedia biographies the past loses 13 and the present gains 11, and requests barely change" caption="Only texts with verbs in both the first and the last fifth are included. Maná's requests gain 15 points more than the biographies' (p < 0.001). This count was made after seeing that the turn score didn't separate them, so it's exploratory." >}}

In 1977 Jonathan Culler [described two forces in poetry](https://doi.org/10.2307/464857): one that narrates and one that invokes, that speaks to someone who may not be able to answer. A loss that has been told is irreversible; when the voice speaks to it, it lifts the loss out of that line of time and into its own present. In "El reloj cucú," from the 1995 album, someone remembers his father kissing his forehead and turning off the light. Dad is gone, and the voice begs the cuckoo clock, "Prende la luz, que tengo miedo" (turn on the light, I'm scared), and questions the sky, which "no contesta nada," answers nothing. Maná's lyrics tend to set the two forces out like that, one after the other.

It's tempting to conclude that they tell *in order to* ask. That didn't hold up. If the story prepared the request, you'd expect the songs that tell the most at the beginning to be the ones that ask the most at the end. In Maná that relation doesn't appear, in pop it's in doubt and in rock it runs the other way. The order is there, and I still don't know why.

## The word network finds the song and loses the verb

Before counting verbs I started with the simplest thing I know that works, a word network. [widyr](https://github.com/juliasilge/widyr), an R package, measures how often two words turn up in the same stanzas, and a statistical test decides which links go beyond chance. On the 1995 album 28 do, and once they're drawn they look like topics: the black jungle, the rain in the heart, the falling angels.

{{< figure class="wide" link="/img/mana-tell-ask/word-network-1995.svg" src="/img/mana-tell-ask/word-network-1995.svg" alt="Ten separate clusters of words, each labeled with its song. Only two, in red, cross songs: pasar, qué and decir, and vivir and casa" caption="66 words from 116 distinct stanzas; the test corrects for the 2,145 pairs compared. Once near-identical stanzas, which are variants of a refrain, are merged, six of the 28 links are left." >}}

They're songs. Twenty-five of the 28 links live inside a single lyric, and something similar happens on the two albums before it. The test treats stanzas as interchangeable, but stanzas from one song share the refrain and its variations. You ask it whether two words go together, and it answers whether they come from the same song.

One of the three that cross songs is close to what I'd heard. *Pasar* and *qué* meet in "¿qué pasó?" (what happened?), which is asked in "Selva negra," about a forest under attack, and in "No ha parado de llover," about a break-up. It isn't enough as evidence: once you account for which song each stanza comes from and how many pairs were tested, it can't be told from chance.

With [tidygraph](https://tidygraph.data-imaginist.com/) you can build another network, where the nodes are the 94 songs and each one is linked to the three that share the most vocabulary with it. Eight groups come out, and the natural thing would be to name them. I didn't, because they fall apart. Rebuild the network with a random sample of those same words, and of every hundred pairs that shared a group an average of 23 are still together; by chance it would be 13.

{{< figure class="wide" link="/img/mana-tell-ask/song-network-resampled.svg" src="/img/mana-tell-ask/song-network-resampled.svg" alt="A network of 94 songs with eight colored groups and, beside it, the groups that come out of two other samples of words, whose rows mix the original colors" caption="Songs grouped by the distinctive words they share. These are groups in this particular network, and not topics in the band's work." >}}

Both networks are also missing the one thing that mattered here, and they lost it before they began. To count *lloré* and *llórame* as the same word, each is reduced to its dictionary form, *llorar*. It's a routine step. After it, the two lines at the top of this essay say almost the same thing: you keep what the lyric is about and lose who is speaking, to whom and when.

## Distance has no before or after

An embedding takes in the whole stanza, tenses included, and turns it into a point on a map where similar things sit close together. The usual way to look for an arc on that map is to measure whether the stanzas move apart as the text goes on. In Maná they do, and the measure still misses the turn: "Te lloré un río" has the second-strongest turn of the 90 lyrics and, by distance, ranks 72nd of 94.

The reason is geometric. The distance between two stanzas is the same in both directions, so a song read backwards gives the same number. It had already happened to me with the lyrics of [Queens of the Stone Age](/post/2026-11-03-qotsa-from-loop-to-arc/).

Those same points can be asked a question that does have a direction. Sixteen pairs of sentences, each about a single situation, set up an axis: "cerró la puerta" (she closed the door) on one side, "cierra la puerta, por favor" (close the door, please) on the other. Each stanza falls closer to one end or the other, and that way the embeddings follow the verbs song by song (a correlation of 0.66). Distance barely follows them (0.19).

{{< figure class="wide" link="/img/mana-tell-ask/distance-vs-question.svg" src="/img/mana-tell-ask/distance-vs-question.svg" alt="Two scatter plots of 90 songs. The distance between stanzas is barely related to the turn of the verbs, correlation 0.19; the tell-or-ask question is, 0.66" caption="The same three embedding models in both panels; only the question changes." >}}

The question came with a trap of its own. It says yes to the Wikipedia biographies about as strongly as it does to the songs: it mistakes no longer telling for asking. Someone who neither tells nor asks says things like "la puerta está cerrada" (the door is closed), and sentences of that kind were added to pull the two apart, but the biographies kept climbing toward "ask." That's why this essay rests on the verbs, counted one by one, and not on the embeddings.

## The music comes back with the refrain

There was audio for five songs from the 1995 album, and the question was whether two stanzas that are alike in their words also sound alike. The most striking result came from "Selva negra": the more two stanzas were alike in their words, the less they were alike in their chords. Four different calculations agreed, but all four boiled the chords of each stanza down to an average, and that way the refrain didn't recognize itself: its copies, or near copies, scored 0.77 out of 1 for similarity, and the rest of the passages 0.76. With the chords in order it's 0.90 and 0.79, and the result flips.

Measured that way, words and music go together, and what joins them is mostly the refrain. Without exact copies the relation holds. Take out the variants as well, the stanzas that share half their words or more, and the correlation drops from 0.37 to 0.24 for the chords and from 0.32 to 0.06 for the timbre.

{{< figure class="wide" link="/img/mana-tell-ask/lyrics-and-music.svg" src="/img/mana-tell-ask/lyrics-and-music.svg" alt="Two lines that fall as repetition is removed. With the chords the correlation goes from 0.37 to 0.34, 0.24 and 0.16; with timbre, from 0.32 to 0.24, 0.06 and −0.07" caption="Each dot is one of the five songs and the line is their mean. The steps that remove variants were decided after seeing the first results." >}}

The move from telling to asking, on the other hand, can't be heard, at least not with what was measured: vocal pitch, vocal presence, energy and brightness don't clearly follow it in these five songs. One coincidence is left. The lyric with the strongest turn on the whole album, "Como un perro enloquecido" (Like a Maddened Dog), is also the only one of the five that doesn't keep an almost fixed tempo, and it's sung by [the drummer](https://es.wikipedia.org/wiki/Cuando_los_%C3%A1ngeles_lloran). A single song isn't enough to say more.

## The forest and the break-up ask for the same thing

The impression I started with doesn't hold up in the words. Rain or weeping appears in five of the twelve songs from 1995, compared with four of twelve on the previous album, and "Selva negra" mentions neither. With a wider list of seas, rivers and drownings, adjusted after reading the lyrics, it's seven against eight.

{{< figure class="wide" link="/img/mana-tell-ask/lines-1995.svg" src="/img/mana-tell-ask/lines-1995.svg" alt="The twelve songs of 1995 as rows of cells, one per line, colored by whether the line tells in the past, asks or orders, has another verb or has none" caption="Each cell is a distinct line, in the order in which it appears. In nine of the twelve lyrics the turn goes from telling to asking; in six you can see both halves." >}}

In the verbs it holds up better. The band's social songs turn too, on average a little more than its love songs, though that difference could be chance. "Selva negra" is almost a fable: someone "iba de excursión" (was out on a trip) and meets an ant, she tells him that somebody wants to take her land, and later the voice gives her an order, "pícales la panza" (sting them in the belly). The title track opens with "A Chico Mendes lo mataron" (they killed Chico Mendes), about [the rubber tappers' leader](https://www.britannica.com/biography/Chico-Mendes) murdered in the Amazon in 1988. It tells his death in the past and uses only two different futures: the angel "no volverá" (won't come back) and, at the end, "lloverá" (it will rain).

Across the whole album only two songs say "dime" (tell me): "Selva negra," the one about the forest, and "No ha parado de llover," the one about the break-up. Both get to the same phrase, "dime qué pasó" (tell me what happened), and "Selva negra" ends with it: "dime qué pasó / en la selva negra," tell me what happened in the black jungle. It's an order that asks for a story, both halves of the arc at once. This was noticed while rereading the lyrics, so it's a reading and not a test, but it's a lot like what I thought I was hearing.

What those songs don't say is who should answer. In the twelve social songs the band recorded between 1990 and 1997 there isn't one verb with "we" as its subject; of the ten from 2002 to 2015, six have one. In the nineties the "we" was somewhere else: in the love of "Oye mi amor," "vamos juntando las almas" (let's bring our souls together), or in the family of "El reloj cucú," "crecimos juntos" (we grew up together).

{{< figure class="wide" link="/img/mana-tell-ask/we-in-social-songs.svg" src="/img/mana-tell-ask/we-in-social-songs.svg" alt="A list of the 22 social songs. Of the twelve from 1990 to 1997, none has a verb in the first person plural; of the ten from 2002 to 2015, six do" caption="The 1997 cut was chosen after seeing the data. With the other model that assigned themes, it's 0 of 9 and 5 of 12. “Somos más americanos” is a cover of Los Tigres del Norte." >}}

It's a small number of lyrics, and given how much the rock bands in the comparison vary, another band could produce a zero like that one time in ten. The question still seems a good one to me: whose job is it to look after the forest, in a song that gives orders to an ant?

## Before you trust a measure, give it three texts

The measures that failed along the way lead to a proposal, and it isn't only for songs. Before you trust a measure of text, whether the text is lyrics, contracts or an agent's memory, give it three where you already know what should come out.

The first is a **copy**: the same refrain, or the same paragraph, further on. A measure of similarity has to recognize it; the averaged chords couldn't, and the result that looked most stable fell with them. Then take out what repeats and count again: of the network's 28 links, six were left. In a document search system, that refrain is the template or the legal notice that comes back on every page.

The second is the same text **backwards**, with its parts in reverse order. If the original is going somewhere and the measure sees it, the number has to change. The distance between stanzas is the same both ways, and so is the word network.

The third is a **neighbor** that should say no: a text that has whatever might fool the measure, but not what you're looking for. It takes the sentence pairs from [Four Tests Before You Trust a Retriever](/post/2026-12-22-four-tests-before-trusting-a-retriever/) up to whole texts, and it's the one that changed this essay the most. The biographies leave the past without starting to ask, and both the turn score and the embedding axis were saying yes to them. They forced a count of what was taking the place of the past.

All three tests are cheap. What comes next isn't: someone has to read the verbs one by one. So far only a machine has, and in "El reloj cucú" it took the plea in "Prende la luz" for a plain present every time. Even when it's right that "lloverá" is in the future tense, someone who listens to the song has to decide whether it's a promise, a threat or a lament.

<details>
<summary><strong>Method, limits and reproduction</strong></summary>

**Who did what.** AI agents ran the analyses, and models from other families reviewed them. Their agreement isn't validation. The new measures use local models; the comparison between lyrics and audio reuses the OpenAI embeddings (`text-embedding-3-large`) from the earlier study of the album. Everywhere else, "the embeddings" means the average of BGE-M3, E5 and Qwen3. The lyrics come from LRCLIB, transcribed by users; the repository doesn't include them, and only fragments are quoted here, with their spelling corrected and a literal gloss.

**The turn.** Each lyric is cut into blocks of about four distinct lines. The turn measures how much the share of verbs that ask, minus the share that tell, grows over those blocks, and it's compared with the same blocks shuffled: zero is chance and the unit is one standard deviation. Not every lyric works for both tests. Of the 59 new ones, 43 can be used to measure the past, with a mean score of −0.48, and 54 to measure the requests, with 0.32; the p-values in the first figure come from those two tests, corrected for the six predictions in their group. Without the last block the scores become −0.29 (p = 0.054) and 0.17 (p = 0.23), and the full turn 0.29 (p = 0.03); in all 94, without that block, they're −0.38 (p = 0.002) and 0.23 (p = 0.04). Taken separately, in the 94 songs the rise in orders is clear (p = 0.006) and the rise in futures less so (p = 0.055); in the 59 new ones neither is clear (p = 0.14 and p = 0.54). The result holds without the refrain and with another transcription, which changes words in 29 lyrics. The percentages are averages over songs. spaCy tagged the verbs, with custom rules on top; a language model checked 243 of them and found six errors.

**What was predicted and failed.** Of the 16 predictions written down for the lyrics study, seven failed, among them that social songs would turn more in Maná than in rock. The ones about the turn held in the 59 new songs; they were set after those lyrics had been read to assign themes, and before their verbs were measured. In fifteen songs from the eighties, the past can be measured in only seven, where it also falls (p = 0.03), and the requests in eight, where they don't clearly rise (p = 0.37). Another part of the rule failed in the comparison with other texts. In the letters, the stretch of the axis that runs from neutral to asking was supposed to rise, and didn't clearly do so (p = 0.09). With the lead sections of 305 biographies, the whole axis was expected to rise, and it fell. In the body of the articles, 297 of which reach the 20 sentences the rule asked for, that stretch wasn't expected to rise, and it rose as it does in the songs; nor were orders and futures, and they went from 0.9% to 1.3% of the verbs. Both rules for the biographies were written after another review had seen, in 29 of them, that the axis mistook no longer telling for asking, and the second was written after the first result.

**What was decided afterwards.** Several counts were made with the data already in view, and they're for exploring, not for confirming: what takes the past's place, what's left without the last four distinct lines, orders and futures taken separately, and whether the songs that tell the most are the ones that ask the most. That last one is a rank correlation that discounts what they already asked in their first half, and it comes to −0.01 in Maná (p = 0.91), 0.17 in pop (p = 0.06) and −0.32 in rock (p < 0.001).

**The other texts.** The pop and rock are the first eight distinct songs that iTunes returns for each of 32 artists, with Spanish lyrics and without live versions or remixes, while Maná came in with full albums. Under that rule only seven of its songs can be measured, and their mean turn is 0.11, next to nothing; artist by artist, Maná doesn't stand apart from the rest. The fables, letters and speeches come from Wikisource. Most of the letters are from the 19th century, many are Chilean, and 31 come from just two authors; with the author as the unit, the result is the same. Each biography is a featured article on Spanish Wikipedia, sampled at 20 sentences spread from beginning to end, without its lists of works or its notes. The scores stay level when those 20 sentences are grouped into seven blocks, as many as a median song: 0.58 for the biographies and 0.56 for the songs.

**The networks.** If chance only reshuffles words within each song, none of the 28 links is left, but just six of the 2,145 pairs could have reached the threshold on their own, so that zero says little. Among the 301 pairs that could cross songs, 15 fall below p = 0.05, when about five were expected in this test, which is discrete. None survives the correction, and *pasar* and *qué* end up at q = 0.25. Half of the excess comes from variants of the refrain: merge them and it's 10, and that pair goes up to q = 1. The song network uses TF-IDF and Louvain communities. What brings two songs together was measured separately, over every pair: in TF-IDF, sharing a theme weighs more than sharing an album; in the embeddings, so does using the third person to a similar degree. Counting the length of the lyrics, those four factors explain 3% of the similarity in the first case and 7% in the second.

**The sound.** It's five tracks of twelve, in 128 kbps AAC and probably from a modern edition, so there's nothing to say about the album's dynamics. In "Selva negra," "copies, or near copies" are 15 pairs of stanzas with equal or nearly equal lyrics, against the 156 remaining pairs. With the chords in order, the correlation between lyrics and chords is 0.39 (p = 0.01), and with the averages it's −0.31; leaving the copies out, they're 0.30, which isn't clear on its own (p = 0.10), and −0.42. In "Como un perro enloquecido" the pulse strays from a fixed tempo by about 124 milliseconds, and in the other four by 5 to 7. The [preregistration](https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/blob/master/research/mana-angeles/PREREGISTRATION.md) for the remaining seven hasn't been evaluated, and one of its hypotheses came from the false "Selva negra" result.

**Themes and "we."** Two language models assigned the themes; they agree well on the first three albums (κ = 0.81) and only moderately on the others (κ = 0.52). The mean turn is 0.76 in the social songs and 0.53 in the love songs (p = 0.34). There's also an earlier counterexample to the zero of the nineties: "Queremos paz" (We Want Peace, 1987) already had a "we" in its title.

The [code, the dated hypotheses and the data without lyrics](https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/tree/master/research/mana-tell-ask) are in the repository.

</details>

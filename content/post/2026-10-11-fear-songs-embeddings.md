---
author: Carlos Daniel Jiménez
date: 2026-10-12T11:45:00-06:00
lastmod: 2027-01-01
title: "Fear Moves from the Street to the Mind in 120 Songs, 1980–2026"
description: "Of the eighties songs that carry fear in this hand-picked sample, seven in ten put it in the street, the state, or a war. By the 2020s its most common place is the mind, though that rests on two songs."
categories: ["Music Analysis", "Engineering"]
tags: ["embeddings", "music", "lyrics", "narrative", "semantic-axes", "evaluation"]
draft: false
images: ["/research/fear-lyrics/story/en/fear-locus-periods.png"]
socialImageAlt: "Fear Moves from the Street to the Mind in 120 Songs, 1980–2026"
gist:
  holds: "In this sample, the threat moves from the street into one's own mind, and the fear, once mostly someone else's, is now mostly the singer's own."
  fails: "That it's a trend in all popular music: these are 120 songs chosen on purpose, and 56 contain fear. Without the 24 I picked for their fear, the direction stays and the change could be chance."
  who: "Claude agents read each lyric twice, without artist, title, or year, though they recognized nearly all of them. No person has reviewed those readings."
  listen:
    - { label: "Thriller", url: "https://music.apple.com/us/album/thriller/269572838?i=269573303" }
    - { label: "Hurt", url: "https://music.apple.com/us/album/hurt/1440837096?i=1440838114" }
    - { label: "Ansiedad", url: "https://music.apple.com/us/album/ansiedad/1862321496?i=1862321497" }
readerGuide:
  summary: "Across 120 songs from 1980 to 2026, the threat moves from the street into one's own mind, and the fear, once mostly someone else's, is now mostly the singer's own. An embedding model sees part of that move when it's asked where the threat is, and it has trouble following what happens inside each song."
  scope: "120 songs chosen on purpose, half in English and half in Spanish; 56 carry fear. Lyrics only, no audio, cutoff October 11, 2026. The percentages describe this sample, and the readings come from a language model that recognizes almost every song."
  resources:
    - label: "Code and public results"
      url: "/examples/fear-lyrics-study.zip"
    - label: "Explorer: the 56 songs, their readings, and their arcs"
      url: "/research/fear-lyrics/story/en/explorer.html"
---

In *Thriller*, from 1982, the fear belongs to someone else. The voice is talking to a "you," and what's coming is a monster. In *Ansiedad*, from 2020, Carla Morrison sings a fear of her own, and the threat is in her head.

Two well-chosen songs can prove anything, so I looked for that change in 120 of them, twelve in English and twelve in Spanish for each period between 1980 and 2026. Of the eighties songs that carry fear, seven in ten put the threat in the street, the state, or a war. In the songs from 2020–26, the most frequent place is one's own mind, with two of the seven that carry fear.

Rather than criticize or praise any particular era, I want to see which feelings last from one decade to the next and which change shape. That's part of what draws me to following a band's evolution when I listen to its albums. Fear, as in the movies, first lived outside our doors and ended up as a mantra repeating inside. Here I try to turn that impression into something we can test.

The test runs two ways. A language model reads every lyric, and an embedding model turns each passage into a list of numbers, so that passages it finds similar sit close together on a kind of map. The map shows part of the move, but it shows something else first, which is the language. If you came for the engineering, that part has [a post of its own](/post/2026-12-29-ask-the-embedding-before-the-map/).

## The reader can't see the title, but it almost always knows the song

I picked the songs before seeing any results: candidates associated with fear, ambiguous cases, and controls with no obvious fear in them. They're hits of very uneven reach, spread over five periods (1980–89, 1990–99, 2000–09, 2010–19, and 2020–26, which isn't over). Since I put the list together, how many fear songs a decade has says nothing about the decade. What we can compare is what the fear is like in the songs that have it.

Six processes read them, Claude Opus 5.5 subagents running in Claude Code. Each lyric reached them without artist, title, or year, with its blocks in order and repeated choruses marked, and each got two separate readings. A reading notes whether there's fear, explicit or implied, and whether it's affirmed or denied; where the threat is, who's afraid, how they respond, and what they're protecting; and what state the voice is in at each block, from threat to control. The protocol is published [in English](https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/blob/master/research/fear-lyrics/story-reading-protocol.en.md) and [in Spanish](https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/blob/master/research/fear-lyrics/story-reading-protocol.md).

The two readings agree on whether there's fear in 95% of the songs (κ = 0.90, a measure where 0 is the agreement chance would give and 1 is perfect). In the 50 where both find it, they agree on where the threat is in 94% (κ = 0.92) and on the shape of the arc in 82% (κ = 0.76). The six readers are one assistant following one protocol, not six people, so that agreement measures how consistent the procedure is, not independent judgment. Six more songs carry fear in only one of their readings, and the 56 together are the ones I follow here. A fear named only to be denied also counts; in four of the 56, both readings hear it that way.

Taking the title off doesn't hide *Thriller* or *Anti-Hero*, either. In a separate test, given the same anonymized blocks, the same model named 110 of the 120 titles (92%), including every fear song from 1980 to 2019. The risk lands exactly where it matters most: a model that "knows" a 2019 song is about mental health can find mental health in it. The four fear songs it didn't recognize are all from 2020–26 (*Ansiedad*, *Tengo Un Pensamiento*, *Algo tú*, and *Die With a Smile*), too few to repeat the analysis on them alone.

That's the reason for a second measurement. Each block of lyrics becomes a vector with `multilingual-e5-large-instruct`, a local model, so in this step no lyric leaves the machine. An embedding encodes the text of the block and is less exposed to everything that's been written about the song. It isn't told where the readers put the threat. What it does take from them is which passages count as fear, and how much each one weighs. And neither measurement is independent of me: I chose the corpus, and the questions for the embedding space, which an AI drafted and I checked, were written knowing the hypothesis.

## The threat moves from the street to the mind, with a return in the 2010s

{{< figure class="wide" link="/research/fear-lyrics/story/en/fear-locus-timeline.svg" src="/research/fear-lyrics/story/en/fear-locus-timeline.svg" alt="Timeline from 1980 to 2026 with the 56 fear songs placed in six rows according to where the threat sits, from society to one's own mind" caption="Each dot is a fear song, in the year of its first release. The row shows where the two anonymized readings place the threat; a hollow dot means only one reading sees fear or the readings disagree on where." >}}

Each row is a place where the danger can be. The top one, the collective threat, clusters in the eighties and nineties. The bottom one, one's own mind, is empty until 1994 and fills up from 2000 on.

{{< figure class="wide" link="/research/fear-lyrics/story/en/fear-locus-periods.svg" src="/research/fear-lyrics/story/en/fear-locus-periods.svg" alt="Stacked bars by period: where the threat is and how the voice responds in fear songs" caption="Composition of the fear songs in each period. Equal weight for English and Spanish; a song with two different readings contributes half to each category." >}}

The percentages give English and Spanish the same weight. In parentheses is the number of songs behind each one, with halves when the two readings differ. It's a small number: there are between 6.5 and 13.5 fear songs per period.

In the eighties, fear has an address, and it's outside. Of the fear songs, 70% (9.5 of 13.5) put the threat in society, the state, or the street, and another 15% (2) in something supernatural, the monster of *Thriller* and the moon of *Hijo de la Luna*. *Sunday Bloody Sunday* sings about sectarian violence in Northern Ireland. *Livin' on a Prayer*, *Fast Car*, and, under its mandatory cheer, *Don't Worry, Be Happy* have debt, eviction, and lost jobs in the background. In *Somebody's Watching Me*, surveillance gets into the house and turns into paranoia. In Spanish there's the urban night of *Escuela de calor*, the Buenos Aires the voice is fleeing in *En la ciudad de la furia*, and the woman declared insane in *Dr. Psiquiatra*. The voice runs, gives in, or takes care of someone; it confronts in fewer than a third of the cases.

In the nineties the street is still there, in *Zombie*, *Matador*, and *Gangsta's Paradise*, but the fear of a loss grows beside it (37%; 2.5 of 8.5), as in *Don't Speak*. And for the first time in the corpus the threat shows up inside oneself, in *Losing My Religion* and *Hurt*. It barely shows. In the first, only one of the two readings sees it there; in the second both do, but one of them isn't sure there's fear at all. *Losing My Religion*, from 1991, ended up in the row for loss, and the row for the mind starts with *Hurt*.

In the 2000s the enemy sleeps at home. The collective threat falls to 11% (2 of 12.5), and what dominates is another person (37%; 5 songs). In three of the five it's a partner: *Toxic*, *Time Is Running Out*, and *Malo*, by Bebe, which came out in 2004, the year Spain passed its comprehensive law against gender violence. In *Numb* it's someone who controls and demands; in *Stan*, an obsessive fan. Meanwhile, nu-metal and gothic rock move the monster into the head with *Crawling* and *Bring Me to Life*, and pop does the same in *Disturbia*. In Latin America, crises are answered with hope or with prayer: *Color Esperanza*, whose album came out in November 2001, weeks before Argentina's collapse, and *A Dios Le Pido*.

If this were a straight line, the street would have kept emptying out. In the 2010s it comes back, to 25% (3.5 of 12), with *Alright*, *This Is America*, *Latinoamérica*, and *Stressed Out*, and in the first three the voice confronts it in the plural, as "we." Alongside that, mental health reaches the center of pop with *Demons*, *Chandelier*, and *bury a friend*, which Billie Eilish described as written [from the perspective of the monster under her bed, which is herself](https://www.rollingstone.com/music/music-news/billie-eilish-bury-a-friend-video-new-lp-786599/). In *Thriller* the monster was coming for somebody. Here it's the one singing.

From 2020 to 2026, one's own mind is the most frequent place, with 35% of what has an identified place (32.5% if you count a reading that left it uncertain). That's two songs out of 6.5, *Ansiedad* and *Anti-Hero*. One more or one fewer would move the percentage a lot, and it's the most fragile of the five periods. *Your Power* and *Ay Mamá* are about the body and other people's power. In *Tengo Un Pensamiento*, the fear is one moment inside a love song; in *Algo tú*, the voice names it only to deny it. *Die With a Smile* is a love song too, and only one of its readings hears fear.

Across the whole sample, the collective threat falls **12.9 percentage points per decade** (p = 0.01) and the inner one rises **8.2** (p = 0.02). In these slopes a song that only one reading hears as fear counts half, and each language has its own starting level. The p says how often shuffling the years within each language would give a slope at least that steep. They're also two of the 18 slopes that were tested; corrected for that many tries, the p becomes a q of 0.065 and 0.084.

### In English the mind appears in the nineties; in Spanish, with *Ansiedad*

English and Spanish don't follow the same path. In English, the mind comes in through rock (*Hurt*, *Crawling*, *Bring Me to Life*) and moves on to pop, from *Disturbia* to *Anti-Hero*. From 2000 on, it accounts for about a third of the fear songs. In Spanish it doesn't appear until 2020. Before that, intimate fear goes through the home and the partner (*Malo*, *La Puerta Violeta*) or through loss (*Miedo*, *A Dios Le Pido*).

Songs in Spanish also confront the threat or decide to act more often: since 2000, between 57% and 71% of the ones with fear do one or the other (2 to 2.5 of the 3.5 to 4 in each period), against 40–44% in English, and the gap shows up in every decade. With confronting alone, it's gone from 2000 on. With so few songs, this describes cases and estimates nothing. Did the fear of one's own head come late to Spanish, or did my list miss it? The nineties have only two Spanish songs with fear, and two can't tell us.

## Fear stops being someone else's

Where the threat sits is half of the change. The other half is who feels it, and here it helps to count readings first, without weighting by language. In the eighties, only 33% (9 of 27) give the fear to the voice that's singing. Much of the rest goes to a "you" being spoken to (30%; 8), as in *Thriller*, or to the characters of a story (26%; 7), as in *Cruz de Navajas* or *Hijo de la Luna*. In the 2000s the fear belongs to the singer in 80% of the readings (20 of 25). In the 2010s, 42% (10 of 24) find a "we": fear becomes collective again, and now the people living it are the ones singing.

Counting songs instead, with equal weight for each language and "I" and "we" added together, the fear belongs to the singer in 40% of the eighties songs (5.5 of 13.5) and in all of those from 2010–19 (12 of 12). Since 2000 it's about eight in ten overall. That's a rise of **12.7 points per decade** (p = 0.005; q = 0.065), the lowest p in the study.

Feeling the fear isn't the same as confessing it. The readers also noted how the voice responds, and confession shows no clear trend (p = 0.29): none in the eighties, around a quarter of the songs in the nineties, the 2000s, and 2020–26, and only 6% in 2010–19.

Studies that count words point in a similar direction. [DeWall and colleagues](https://uknow.uky.edu/research/hit-songs-offer-window-societys-psyche) saw "I," "me," and "my" increase in Billboard top-ten songs from 1980 to 2007, while "we," which my count includes, became less common. [Parada-Cabaleiro and colleagues](https://www.nature.com/articles/s41598-024-55742-x), with 353,320 lyrics in English from 1970 to 2020, counted pronouns of every kind and found more of them in four of the five genres they compared. Those lyrics also became more repetitive and more negative. Reading the lyrics adds whose fear it is when that first person shows up.

## Mental health was already there in the eighties, and it came from outside

{{< figure class="wide" link="/research/fear-lyrics/story/en/fear-subtopics-context.svg" src="/research/fear-lyrics/story/en/fear-subtopics-context.svg" alt="Heatmap of eleven fear subtopics by period and bars with the embeddings' AUC for recognizing each subtopic" caption="Left: share of fear songs whose context includes each subtopic, according to the readers (a song can have several). Right: whether a question to the embedding space distinguishes the songs with that subtopic." >}}

War, police, the street, poverty, and horror each reach their highest share in the eighties or the nineties. All of them except war come back in the 2010s, and none is left in the 6.5 songs from 2020–26. Mental health is there in every decade. In the eighties (22%; 3 of 13.5) it's something the world does to you: the alienation of *Mad World*, the paranoia of *Somebody's Watching Me*, the psychiatric confinement of *Dr. Psiquiatra*. From 2000 on (31–44%) the attacker is most often one's own mind: it is in 8 of the 14 songs that at least one reading links to mental health. In others, like *Numb* and *La Puerta Violeta*, it's still another person. A list of topics would say these songs were always about mental health, and it would miss that the attacker changed.

Love is always there too, between 35% and 43%. It's the most stable context for fear in this sample, and it comes back when we ask something else: what the person singing is afraid to lose.

{{< figure class="wide" link="/research/fear-lyrics/story/en/fear-values.svg" src="/research/fear-lyrics/story/en/fear-values.svg" alt="Six bar panels with the value at stake by period: staying safe, others' lives, the love bond, the self, dignity, healing" caption="Value at stake in the readers' paraphrases, coded with explicit keyword rules. A song can protect several things." >}}

In the eighties, what's most often at stake after love is staying safe: privacy, refuge, getting through the night (43%; 6 of 13.5). By 2020–26 that has disappeared. In the 2000s it's the self that grows: self-control, identity, feeling alive (22%; 4 songs, all in English), with *Crawling* and *Bring Me to Life*. In 2010–19, dignity, freedom, and voice reach 71%, with *Alright*, *This Is America*, *La Puerta Violeta*, and *Take Me to Church*. That's 7 of 12 songs, all of the Spanish ones and 3.5 of the 8.5 in English; the percentage sits above that fraction because each language counts equally. Healing and being accepted belong almost entirely to the last decade (32%; 2 of 6.5): being able to speak and breathe in *Ansiedad*, being loved in spite of one's flaws in *Anti-Hero*.

What gets protected goes from staying safe to dignity and, in the last decade, to healing. Love runs through all of it, between 35% and 57%, and it's what's protected most in four of the five decades. These values were coded with keyword rules over the same readers' paraphrases, so they don't count as separate evidence.

## Since 2000, more songs may be making it through the fear {#more-songs-may-be-making-it-through-the-fear}

So far each song has been a dot in a decade. But a song lasts a few minutes, and the voice doesn't always end where it began. We already know lyrics have arcs: [Alberhasky and Durkee](https://doi.org/10.1371/journal.pone.0303188), with 12,280 of them, found that they set the scene, move the plot forward, and concentrate the tension in the middle, like the stories studied by [Boyd, Blackburn, and Pennebaker](https://www.science.org/doi/10.1126/sciadv.aba2196). The question here is narrower: what happens to the fear along the way. The strips show the state each reader gave each block, from threat (red) to control (blue), in the order it's sung.

{{< figure class="wide" link="/research/fear-lyrics/story/en/fear-story-strips.svg" src="/research/fear-lyrics/story/en/fear-story-strips.svg" alt="Colored strips for twelve songs from 1982 to 2022 showing the state of the voice block by block according to two readings" caption="Each row holds two strips, one per anonymized reading, in lyric order with repeated choruses included. Red: threat or fear; dark blue: defiance or agency; lighter blues: desire, care or celebration." >}}

In *Thriller* and *Somebody's Watching Me* the fear grows; the first ends in threat and the second ends pleading. *Crawling*, *bury a friend*, and *Anti-Hero* go back and forth between red and pink and never get out, with the chorus as the obsession. *Malo* and *La Puerta Violeta* go from red to blue. So does *Lose Yourself*, after opening with a reflection. *Ansiedad* reaches the blue and then closes with one more confession, in both readings.

{{< figure class="wide" link="/research/fear-lyrics/story/en/fear-arcs.svg" src="/research/fear-lyrics/story/en/fear-arcs.svg" alt="Median trajectories of six arc shapes and their composition by period" caption="Top: how each arc shape moves along the lyric. Bottom: the share of fear songs with each shape in each period." >}}

From the eighties through the 2000s, about a third of the fear songs escalate to the end (4.5 of 13.5, 2 of 8.5, and 4 of 12.5). Since 2010, between 6% and 10% do (1 of 12 and 0.5 of 6.5). The turn to agency, where the voice goes from fear to confronting or deciding, barely exists before 2000 (0.5 of 13.5 songs, then none). It reaches 37% in 2000–09 and 42% in 2010–19, with 3.5 songs in each period, and drops to 22% in 2020–26 (1.5 of 6.5).

Those percentages lean on Spanish, which counts as much as English with far fewer songs: in those two decades the turn is in 4.5 of the 7 songs in Spanish and in 2.5 of the 17.5 in English. Count songs without that weight and the loop, where the fear comes back without resolving, is more common, with 5 in each decade. Per decade, escalation loses 7.7 points and the turn gains 6.5, with p = 0.06 and 0.08 and q = 0.155 for both. It's enough to suspect that more songs have found a way through the fear since 2000, and not enough to claim it.

Episodic fear, which shows up once and doesn't develop, has better support. It reaches 38% in 2020–26, with three songs of 6.5, all in Spanish (*Tengo Un Pensamiento*, *Algo tú*, and *Ay Mamá*), and rises 6.9 points per decade (p = 0.01; q = 0.065).

What stays is the loop, at least in English. It's the shape of 48% of the fear songs in the eighties (6.5 of 13.5), about half in each language, and of around 30% in every decade after that. But from the nineties on, that 30% is almost all English: 15 of its 26.5 songs are loops, against half a song out of 13 in Spanish. A chorus can also be a way of staying stuck.

## Asked where the threat is, an embedding sees part of the move too {#what-embeddings-see-and-what-they-miss}

Everything so far came from a reader that recognizes 92% of the songs. Did it find the move in the lyrics, or did it already know about it? The two can't be pulled apart. What can be checked is whether the move shows up in the passages it picked, using an embedding model that isn't told where the reader put the threat. That model doesn't answer on the first try. Left alone, it separates the songs by language; with the language removed, what ends up close together are passages that share a scene or a chorus. You have to ask it, with example sentences for both answers: a threat outside or inside, a voice that flees or one that confronts. How to ask, and how far to trust the answer, has [a post of its own](/post/2026-12-29-ask-the-embedding-before-the-map/). What matters here is that the question works: given a song the readers heard as inside and one they heard as outside, the axis puts them in the right order 89% of the time (AUC 0.89, 90% interval from 0.79 to 0.96).

{{< figure class="wide" link="/research/fear-lyrics/story/en/fear-compass.svg" src="/research/fear-lyrics/story/en/fear-compass.svg" alt="Scatter of the 56 fear songs on two semantic axes, colored by where the threat sits, and period means with intervals" caption="The axes were built without knowing where the readers put the threat; the colors show it. Songs the readers read as inside tend to sit on the right. Beside or below, period means: the outside→inside shift, with the street returning in the 2010s." >}}

Without knowing where the readers put the threat, the axis moves inward by **+0.23 standard deviations per decade** (p = 0.01; q = 0.065). All four versions tried (three models, one of them with and without an instruction) go the same way, between +0.20 and +0.27 (p ≤ 0.024), and the path repeats the zigzag of the readings: forward in the 2000s, back in the 2010s, forward again. That suggests the move is in the text of the passages the reader picked, and not only in what it already knew. The two measurements don't match in everything, though. Split by language, the axis moves clearly only in Spanish (+0.35, p = 0.01; in English, +0.15, p = 0.25), and the readers' inner threat rises more in English (10.9 points per decade against 4.3). The axis for fleeing or confronting barely moves (p = 0.21).

Inside a song it's much less help. There, that second axis has an average correlation of 0.15 with the state the readers gave the voice, over 116 songs, so what this essay says about arcs rests on the readings alone.

## Part of the contrast is mine, from choosing the songs

Of the 56 fear songs, 24 are in the corpus because I picked them for their fear. Without them, 32 are left. The inner threat then rises 3.5 points per decade instead of 8.2, the collective one falls 10.9, and the outside-to-inside axis moves +0.20 standard deviations. The direction is the same, but the p-values land between 0.07 and 0.37. Part of the contrast came from my selection, and what I stand behind is the direction of the change, not its size. The studies that count words support that direction in what they measure, which is pronouns and mood rather than where the threat is.

Other checks come out better. With only the 50 songs where both readings see fear, the trends hold or get stronger: +9.2 points per decade for the inner threat (p = 0.01) and −13.5 for the collective one (p = 0.008). With the Benjamini–Hochberg correction over the 18 slopes, the five strongest results (the first person, the collective threat, the outside-to-inside axis, episodic fear, and the inner threat) end up with q between 0.065 and 0.084, which is enough if you accept that about one in ten of the results you keep may be false, and not if you accept only one in twenty. Escalation, the turn to agency, and confronting or deciding as a response have p > 0.05 and are only suggestive.

And all of this is lyrics. There's no audio here, no performance, no audience, and the year a song comes out isn't the year people listen to it. To know the size of the change, we'd need songs drawn from the charts without looking at what they're about, and people reading at least some of them.

## Fear moved inside, and love stayed

In this sample's eighties, fear usually happened outside and the song told us about it. In the 2020s the most frequent place is inside, and the one who's afraid is usually the one singing. The path between the two isn't straight, because in the 2010s the street came back, and in three of the four songs that brought it the voice faces it as "we." What lasts is love, as the thing we're afraid to lose, and, in the English songs, the chorus that keeps circling without settling anything.

The reader may have known part of that already, since it could name 110 of the 120 songs. Only four of the ones with fear escaped it. One is *Ansiedad*, one of the two songs this essay opens with, and there too both readings placed the threat in her own mind. It's also the first song in Spanish on my list where the threat is there; in English it had been showing up since the nineties. I still can't tell whether that fear came late to Spanish or my list missed the songs that had it earlier.

<details>
<summary><strong>Method, data, and reproduction</strong></summary>

- **Corpus.** 120 lyrics with integrity hashes, from LRCLIB and Genius. The lyrics stay in a private cache; the public materials contain IDs, categories, scores, and short paraphrases without quotations. Year: first commercial release of the included recording.
- **Reading.** [Protocol in English](https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/blob/master/research/fear-lyrics/story-reading-protocol.en.md) ([original in Spanish](https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/blob/master/research/fear-lyrics/story-reading-protocol.md)). Six reader processes (Claude Opus 5.5 subagents in Claude Code, default sampling settings, temperature not set), 40 cases each, randomly assigned (seed 20261012), so every song has two readings from different readers. Recognition test: the same model, given the same anonymized blocks, named 110 of the 120 titles. A validator checks the schema, the IDs, and the order of the arc steps. Aggregation by fractional vote.
- **Blocks.** Up to eight lines and at least four words, in order: 1,333 blocks with repetitions, 1,137 unique.
- **Embeddings.** `intfloat/multilingual-e5-large-instruct` (1,024 dimensions, local), with and without the fear instruction. Multilingual MiniLM and E5 small for comparison. Language removed by centering (for neighborhoods and clustering) or by projecting out two directions estimated from parallel anchors (for axes and concepts).
- **Axes and concepts.** `semantic-anchors.json`, written before projecting the lyrics. Internal validation (held-out anchors) and external validation (AUC against the readings, with 90% bootstrap intervals and paired differences between encoders).
- **Trends.** Period means with equal weight per language. Slope per decade by weighted least squares, with language effects. p-values from 10,000 permutations of years within each language, with Benjamini–Hochberg q-values across the 18 slopes. 90% bootstrap intervals resampling songs.
- **Reproduce.** `embed_instruct.py` → `fear_story.py` → `visualize_story.py --lang en`. Public results are in `results/story-v3`.

</details>

---
author: Carlos Daniel Jiménez
date: 2026-11-03T00:00:00-06:00
lastmod: 2027-01-01
title: "The Refrain Loses Ground: 25 Years of Queens of the Stone Age Lyrics"
description: "Across 88 Queens of the Stone Age lyrics, repeated lines fall from 35% on the first three albums to 21% on the last three. But the score I used to ask whether the songs move forward gives the same number when they're read backwards."
categories: ["Music Analysis", "Engineering"]
tags: ["Queens of the Stone Age", "lyrics", "narrative", "embeddings", "evaluation"]
draft: false
images: ["/img/social/qotsa-loop-to-arc.png"]
socialImageAlt: "The refrain loses ground: 25 years of Queens of the Stone Age lyrics."
gist:
  holds: "The lyrics repeat fewer lines: from 35% on the first three albums to 21% on the last three. You can see it by counting, without AI."
  fails: "That the songs move toward something. The measure I used gives the same number with the lyric reversed, and only one song passes another test, barely."
  who: "The starting impression is mine. Two language models marked the arcs, and their agreement is weak. No person has reviewed them."
  listen:
    - { label: "Feel Good Hit of the Summer", url: "https://music.apple.com/us/album/feel-good-hit-of-the-summer/1440751505?i=1440751510" }
    - { label: "Fortress", url: "https://music.apple.com/us/album/fortress/1586488985?i=1586489514" }
    - { label: "Villains of Circumstance", url: "https://music.apple.com/us/album/villains-of-circumstance/1586488985?i=1586489524" }
readerGuide:
  summary: "On the first album, 35% of the lines in a typical lyric repeat another line; on the last, 17%. That's the study's firmest result, and counting is enough to see it: embeddings register the same thing and add little. That the songs also move toward something is a reading, and it hasn't been proven yet. The measure used to find out gives the same number when they're read backwards. With another one that can tell the two directions apart, only “Fortress” passes correction, by a hair, in one model out of four and on an axis written after reading it. Two automated readers agree on few arcs before 2013."
  scope: "Eight studio albums and 88 lyrics, cut every six lines into 513 blocks that the essay calls stanzas: the written words, without the recordings and with no human annotation yet. What it says about the catalog is exploratory, because the periods and several categories were chosen after seeing the data, and when albums rather than songs are compared, the count of repeated lines is what holds up best. The test with pairs of sentences that came out of this study has its own essay."
  resources:
    - label: "Album-level arcs, mechanisms and controls (JSON)"
      url: "/research/qotsa-evolution/arc-development.json"
    - label: "Stanza trajectories, PCA and embedding comparisons (JSON)"
      url: "/research/qotsa-evolution/arc-trajectories.json"
    - label: "Topic and subtopic time series (JSON)"
      url: "/research/qotsa-evolution/topics-timeline.json"
    - label: "Directional axes, reversal audit and FDR corrections (JSON)"
      url: "/research/qotsa-evolution/directional-axis-and-fdr.json"
    - label: "Sensitivity to where the lyrics are cut (JSON)"
      url: "/research/qotsa-evolution/cut-sensitivity.json"
    - label: "How far each result holds (JSON)"
      url: "/research/qotsa-evolution/robustness-checks.json"
---

Listening to Queens of the Stone Age straight through, I had the impression that their songs move from circling to advancing. "Feel Good Hit of the Summer" (2000) is a list of substances that loops like a riff, with no before or after. In "Fortress" (2017), an image changes owners: first the fortress is someone else's defense, then the voice offers its own in case that one falls. The song stops describing a state and starts proposing a deal.

I wanted to check it against the 88 lyrics on their eight studio albums, from 1998 to 2023. The first half of the impression, that the songs stop circling, shows up as soon as you count repeated lines. For the second half, that they advance, I used a measure that found nothing, and in the first version of this essay I blamed the embeddings. I'd skipped a very simple check: read each song backwards, from the last stanza to the first. The measure gives exactly the same number.

A number that contradicts what you hear can come from the wrong formula, from a model that doesn't understand, or from an ear that got carried away. I blamed the model before I'd checked the formula.

<span id="what-drops-out-is-the-refrain"></span>

## The refrain takes up less room

The study works from the written lyric, as transcribed by LRCLIB, an open lyrics database. The text is mute. It has no guitars, no groove, and no delivery, and it doesn't name the singer, who is sometimes Nick Oliveri or Mark Lanegan on the early albums and mostly Josh Homme on the later ones. What it does keep is how often a line comes back, and you don't need a model to count that.

On the first three albums, more than a third of the lines in a typical lyric repeat another line (the typical lyric here is the median one: half repeat more, half less). I hear it as a desert-rock inheritance, with the voice as another rhythm instrument and the refrain as a mantra. That's my ear, not something the lyrics can prove. From *Lullabies to Paralyze* (2005) on, repetition drops and the verses carry the exposition. No later album repeats as much as any of those three, and on the last one, *In Times New Roman...* (2023), 17% of the lines repeat, half as many as on the debut. *Villains* (2017), produced with Mark Ronson and built on groove, brings some of the repetition back and also has the longest lyrics: the music recovers the loop while the words keep arguing.

{{< figure class="wide" link="/img/qotsa-evolution/form-by-album.svg" src="/img/qotsa-evolution/form-by-album.svg" alt="Words per lyric and share of repeated lines for each album; median words rise and repetition falls, with a rebound on Villains" caption="Each dot is a lyric. Median words rise from 132 on the debut to 243 on Villains; repetition falls from 0.35 to 0.17, with a rebound in 2017." >}}

So the study's firmest result is that **the lyrics repeat fewer lines**: from 35% on the first three albums to 21% on the last three. It's also what holds up best when albums are compared instead of songs, a harder test to pass, because there are only eight of them. Calling those lines the refrain is an interpretation, since the transcription doesn't mark one. I chose the periods after seeing the whole series, so this comparison, like every other one I make between albums, is exploratory.

## The embeddings see the same thing and add little

Counting identical lines only goes so far, because a stanza can come back in different words. That's what embeddings are for: a model turns each passage into a list of numbers, a vector, and passages it finds similar get similar lists. The lyrics were cut every six lines, into 513 blocks that I'll call stanzas for convenience, though only 22 of them match one in the transcription. They went through five neural models, two of OpenAI's and three open ones, and through TF–IDF, which weights words and knows nothing about meaning.

A stanza's **novelty** is its distance to the earlier stanza it most resembles. In almost any song it falls as the lyric goes on, because there are more and more earlier stanzas to resemble. On the albums from 1998 to 2002 it falls much further in the last quarter, when the closing refrain shuts the loop. On the ones from 2013 to 2023 it falls too, but the last stanzas hold on to more that's new.

{{< figure class="wide" link="/img/qotsa-evolution/novelty-profile.svg" src="/img/qotsa-evolution/novelty-profile.svg" alt="Six panels, one per representation, show stanza novelty falling across the song; on the early albums it falls furthest in the last quarter" caption="Novelty: distance from each stanza to the most similar earlier stanza, scaled by the song's mean pairwise distance. Low novelty means returning to material already sung." >}}

All six representations see novelty rise from the early albums to the late ones, and in five, the share of stanzas that return falls by more than chance would explain. The most telling thing about that agreement is that TF–IDF is part of it. When a method that only weights words agrees with five neural models, what they're all seeing is on the surface. Discount the repeated lines, and about half of the rise is left, or less.

It also depends on where the lyric is cut, which makes no difference to the count. In the four representations where that was tried, the rise holds with blocks of three and four lines, weakens with the transcription's own stanzas, starts to slip with five or seven lines, and with eight it's gone. Start the six-line cut a little further down and the result loses strength; the one I published is the most favorable. The study has 116 main tests, and out of that many, some come out well by chance. Corrected for that, novelty survives in four of the six representations. When albums are compared instead of songs, even uncorrected, it stands out from chance in two. The vectors register the same thing as the count when the cut is fine enough, and they add little.

## The song backwards gives the same number

If the songs stop coming back, are they going somewhere? I tried to answer that with a measure I called **drift**. It takes every pair of stanzas and asks whether the ones that sit further apart in the lyric also sit further apart in vector space. It seemed reasonable: a song that advances should move away from its beginning more than a scrambled version of itself. There's no sign that drift changes over the years, and I read that null as evidence that embeddings can't perceive direction.

I was wrong. Drift uses two distances, one between vectors and one between positions in the lyric, and both are the same from A to B as from B to A. So a song and its exact reversal get the same drift, and would even with a perfect model. Finding nothing with this measure says nothing about whether embeddings notice direction.

Think of the mileage chart in a road atlas: it tells you how far apart any two towns are, and it says the same thing whether you're going or coming back. Across the 87 lyrics with at least three stanzas, turning the song around changes drift by 0.000 in the four models where this was checked.

I'd also drawn a smaller claim from drift: that in every era, neighboring stanzas resemble each other more than distant ones. With six-line blocks they do, and with the transcription's own stanzas it no longer shows. Most likely the cut was supplying the resemblance, by splitting a stanza in two and leaving the halves in neighboring blocks. I'm withdrawing that claim.

<span id="with-the-same-words-the-vector-can-barely-tell-what-happened-first"></span><span id="the-vector-notices-that-something-changed"></span>What a vector registers when the order changes is a different question, and a song can't answer it, because from one stanza to the next everything changes at once. The test that does ask it, with pairs of sentences that have the same words, now has its own essay: [Two Opposite Queries, One Answer](/post/2026-12-29-two-opposite-queries-one-answer/). What was tried with longer vectors is in [the study's methods](https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/blob/master/research/qotsa-evolution/methods.md#dimensions-and-albums).

## The only song that passes the test does so on an axis written after reading it

To talk about direction you need a measure that can tell going from coming back. One way is to set two poles, each described in original sentences rather than lyrics, and see whether the stanzas walk from one to the other. On a synthetic song, made of six vectors that go step by step from one pole to the other, that projection gives +1.000 forwards and −1.000 backwards. Drift gives 0.973 both ways.

{{< figure class="wide" link="/img/qotsa-evolution/directional-axis-check.svg" src="/img/qotsa-evolution/directional-axis-check.svg" alt="Left panel shows identical drift forward and reversed on synthetic songs while projection onto an axis flips sign; right panel shows six QOTSA close-reading songs, each on an axis written after reading it, across four local encoders" caption="On synthetic songs, drift gives 0.973 forward and backward, and the axis flips from +1.00 to −1.00. On the band's six songs: Spearman ρ, from −1 to 1, of stanza order along each song's axis, written after reading it, in four local encoders. Filled dots mark p < 0.05: one-sided for the expected turns, two-sided for the controls." >}}

It was tried on six closely read songs, three that were expected to turn and three controls. None of the twelve control tests raised a false alarm, although four of them couldn't have: they belong to "Feel Good Hit of the Summer," which has only four stanzas. "Un-Reborn Again" leans toward its turn and doesn't survive correction in any model. "I Sat by the Ocean" shows no heading. Two ships pass in silence, the line returns twice, and right after it comes the collision, which fits in a single line and gets lost among the returns. The repetition that confuses the measure is part of the meaning, because the collision carries weight from the distance that comes before it.

"Fortress" is the only one that survives. It moves toward the offered shelter in all four models, and it keeps doing so under the eleven other cuts that could be tried on it. But corrected across the twelve tests of a turn, three songs in four models, it passes in just one, BGE-M3, and by a hair: its corrected value, q, is 0.0496, and the limit is 0.05. It manages that with three of the twelve cuts, and if one stanza is dropped from the song, in eight cases out of nine it no longer does.

Nor does that progress confirm my reading by itself. The reading this essay opens with was already published when the axis entered the repository, and the two poles say the same thing in other words: one describes someone shut in behind a wall, the other someone offering shelter in case that wall falls. The test shows that the lyric passes from one vocabulary to the other in the order I had read it in, and TF–IDF is enough to notice that change of words. Nothing suggests that the vector notices who is protecting whom. For the test to say more than that, somebody who doesn't know the song would have to write the axis.

Across the whole catalog, nothing like that shows up: three broader axes were tried, and none of them separates the early albums from the late ones.

## Dropping the refrain wasn't enough

That leaves the impression I started with. No person has checked it yet, only two language models, GPT-5.4 mini and Claude Haiku 4.5 (Mini and Haiku from here on), which read each lyric with no title, band, or year. They marked the ones where something is attempted, a change is reported, or an image comes back with a different meaning, and I call that an arc. They give the same answer on 61 of the 88 lyrics, though chance alone would give about 47. Their κ, which measures that, is 0.34, where 0 is what chance would give and 1 is perfect agreement. And even if they agreed more, they're two language models that may share biases, and their agreement is no substitute for a person's judgment.

With that reservation, both of them see an arc in fourteen lyrics: 2 of the 34 from 1998–2002, 11 of the 29 from 2013–2023, and just one in between. It's tempting to join the two halves and say that the loop gave way to the arc, and that's what the first version of this essay was called, *From Loop to Arc*. The albums in between won't allow it. On *Lullabies to Paralyze* and *Era Vulgaris* repetition had already dropped, and that single arc is all the readers agree on across their 25 lyrics. Haiku on its own sees eleven, so a more gradual version is still possible. *Villains*, meanwhile, is the album with the most agreed arcs (5 in 9 lyrics) and also the one that repeats itself most since 2005: 29% of the lines in a typical lyric, not so far from the debut's 35%.

{{< figure class="wide" link="/img/qotsa-evolution/arcs-by-album.svg" src="/img/qotsa-evolution/arcs-by-album.svg" alt="Share of lyrics with an arc by album and reader, rising on the later albums, with a comparison by thirds of lyric length" caption="An arc is a post-hoc subtopic marked as attempted, changed, or revalued rather than sustained." >}}

Whatever changed around 2013, dropping the refrain wasn't enough to bring it about. There's one explanation that form can't see: *...Like Clockwork* came after Homme went through knee surgery with complications and a depression, [as he said himself at the time](https://www.rte.ie/entertainment/2013/0601/454022-qotsa-frontman-talks-depression-and-firing/). And there's a duller one, which is that the later lyrics are longer. Among lyrics of similar length the rise is still there, but it comes mostly from the long ones, and only four of the 34 early lyrics are that long. Once length and repetition are both controlled for, it can't be told apart from chance in either reader. Under another rubric, written earlier, Mini sees arcs rise and Haiku doesn't. The catalog axes don't back it up either: on two of the three, the fourteen lyrics move less than the rest, the opposite of what was predicted, though almost all of those differences may be chance.

## A promise isn't missing anything

The songs' broad topics change little. Averaging the two readers, desire and attachment appear in roughly 60% of the lyrics, on the first three albums and on the last three alike, and power and control goes from 59% to 69%. What grows is in the subtopics, written after reading and therefore exploratory: offered shelter rises from 4% to 29% of the lyrics, and credibility and promise from 50% to 79%. "Fortress" has both.

What's in dispute there is an offer. Haiku sees three attempts in "Fortress" (the shelter, the promise, and the effort to hold on to the other person). Mini sees the same positions, standing still, and that's why the song isn't one of the fourteen they agree on. The song whose change of owner seems clearest to me is exactly the one that splits the readers.

{{< figure class="wide" link="/img/qotsa-evolution/arc-swimlane.svg" src="/img/qotsa-evolution/arc-swimlane.svg" alt="Matrix of subtopics by album with the fourteen lyrics in which both readers see an arc, marking open arcs, asserted changes and disagreements about type" caption="The fourteen lyrics. Hollow circle: an open arc (an offer or attempt). Filled: a change treated as having happened. Half circle: the readers disagree on the type of development or, in “Go With the Flow” and “I Appear Missing,” on the subtopic." >}}

Six of those fourteen are attempts with no outcome: three try a remedy and three offer shelter, like "Villains of Circumstance," which promises to come back and never does. I had called them open arcs, as if they were missing an ending. For the ones that offer something, I no longer think anything is missing. A promise is made the moment it's spoken, and keeping it happens outside the song. The deal in "Fortress" is all there in the lyric, even though the lyric never says what the other person answered.

## Backwards, "Fortress" is another song

Read "Fortress" from the last stanza to the first. The voice starts by offering its fortress and ends by telling us the other person is shut away in theirs. The song begins by proposing a deal and winds up describing a state. It's a different song, and drift can't tell. It gives the same number both ways, and it would with 256 dimensions, with 3,072, or with a perfect model, because a distance is the same from either end. A deal isn't. Someone offers and someone receives, and there's a before.

That blindness belonged to the measure, and I pinned it on the vectors. About the band, my ear was too quick. I heard one change where there seem to be two, eight years apart: from 2005 on, the lyrics repeat less, and the arcs both readers agree on don't become common until 2013. I still don't know what brought the second one. And the tests don't confirm what I heard in "Fortress." Drift had no way to contradict me, and the axis that sees the song move forward was written after reading it.

The next time a measure tells you something about a text, ask what would have to happen for it to say something else. Give it the same text with the passages in reverse order. If the number doesn't move, find out whether any text could move it; with drift, none can. Then cut the text into pieces of another size and see whether the finding is still there. And before you rely on your own reading, get one from somebody who doesn't know what you were hoping to find. If you're going to measure along an axis, have somebody who hasn't read the text write its poles.

<span id="what-still-needs-human-eyes"></span>That's exactly what this study still needs: two or three people who don't know the album, the year, or what the models said. They'd read the fourteen lyrics, "Fortress," and the eight longest from 2005–2007, and before anyone asked them about an arc, they'd be asked what the voice is doing in each stanza, whether it's telling, asking, offering, or promising.

Reversing a text takes one line of code. Finding those people takes a good deal longer, and at the end of it you may have to take back something you've already published. This essay has taken back four conclusions, and the address of this page still carries one of them: *from loop to arc*.

*The full record (the cuts, the axes, the readers, the intervals, the limits, the versions, and the cost) is in [the study's methods](https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/blob/master/research/qotsa-evolution/methods.md#study-record), and the changes are in [Methods and Corrections](/research-notes/).*

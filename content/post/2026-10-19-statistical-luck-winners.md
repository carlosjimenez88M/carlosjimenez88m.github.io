---
author: Carlos Daniel Jiménez
date: 2026-10-12T08:00:00-05:00
publishDate: 2026-10-12T08:00:00-05:00
lastmod: 2027-01-01
title: "Nobody Got Worse: Why the Best of a Hundred Drops the Second Time"
description: "In a simulation, the best of a hundred candidates averaged 88.1 on the first test and 75.6 on the second. Nobody got worse: part of the first score was a good day."
categories: ["Applied Statistics"]
tags: ["statistics", "luck", "selection-bias", "machine-learning", "evaluation"]
series: ["A Statistical Account of Luck"]
slug: statistical-luck-winners
aliases: ["/post/2026-10-19-statistical-luck-winners/"]
draft: false
math: true
images: ["/img/luck/selection-and-regression.png"]
socialImageAlt: "Nobody Got Worse: Why the Best of a Hundred Drops the Second Time"
readerGuide:
  summary: "On average, the best of a hundred isn't as good as its score. This essay measures the gap in a simulation, shows how a filter can invent a relationship between two unrelated things, and looks at studies that manage to tell a lasting advantage from a good start."
  scope: "The populations and urns are invented. The studies of cultural markets and science funding are other people's, and they hold for their own settings. Nothing here calculates how much luck there is in a real career."
  resources:
    - label: "Download code, results, and research notes"
      url: "/examples/luck-study.zip"
---

Take a hundred candidates, score each of them once, and keep the best. Run that contest many times, as the simulation below does, and the winning score averages 88.1. Now give every winner a second test. The average falls to 75.6.

Nobody cheated, and the winners are as good as they ever were. The first time around we kept the highest number, and part of what made it the highest was a good day.

By the time we look at a leaderboard (a public ranking of systems by score), at the companies that survived, or at a list of classic albums, the choosing is already done. Sometimes all it does is inflate the winner's number. Sometimes it creates a relationship between two things that never had one. And there are cases where winning early changes what happens next, so that the first success helps produce the second. If you look only at the winner, the three are easy to mix up, and it takes different evidence to recognize each of them.

In the first essay I argued that to talk about luck with numbers you have to declare which prediction you're comparing against, and what lay outside the control of whoever was acting. Here the reference is the group the winner came from, including the ones who lost and whom we don't usually get to see.

{{< luck-series >}}

## A winner can be better and overrated

Picture a population of candidates. Each one has a stable average performance, $\theta_j$, and the score we write down adds whatever that day brought with it:

$$\theta_j\sim N(70,4^2),\qquad Y_j=\theta_j+\varepsilon_j,\qquad\varepsilon_j\sim N(0,6^2).$$

The means and the errors are drawn independently, and on a second test $\theta_j$ stays put while the error is drawn again. The numbers are made up. The model isn't fitted to anyone's talent, and it wouldn't suit accuracy percentages, which have a ceiling.

Say a candidate scores 88. What should you expect next time? The candidate's mean and its error are normal and independent, so there's an exact answer:

$$\mathbb E[\theta_j\mid Y_j=y]=70+\lambda(y-70),\qquad\lambda=\frac{4^2}{4^2+6^2}=\frac4{13}.$$

(It follows from $\operatorname{Cov}(\theta,Y)=16$ and $\operatorname{Var}(Y)=52$, using the conditional mean of a bivariate normal, and it also gives the expected score on the repeat.) That works out to about 75.54. The 88 is good evidence that the candidate is above the average of 70, but you'd also expect it to carry a fair amount of favorable error, which has no reason to come back. This is regression toward the mean, and it happens without anyone getting worse.

To see what the search itself does, I repeated the selection 20,000 times for each group size. Every time, the candidate with the highest first score won, and that winner was measured again. Latent performance is $\theta$, the stable average, which a simulation can see and a real test can't:

| Candidates considered | Mean winning first score | Mean selected latent performance | Mean fresh score |
| --- | ---: | ---: | ---: |
| 1 | 69.99 | 70.02 | 70.07 |
| 5 | 78.36 | 72.56 | 72.54 |
| 20 | 83.45 | 74.13 | 74.12 |
| 100 | 88.11 | 75.60 | 75.64 |

{{< figure src="/img/luck/selection-and-regression.svg" alt="As the number of candidates increases from one to one hundred, the winning observed score rises faster than the selected candidate's latent and repeat performance." caption="Synthetic results, seed 20261005. More candidates means more good candidates and more good days, and the one you pick tends to have both." >}}

Searching works. Going from one candidate to a hundred lifts the latent performance of the one you pick from 70.02 to 75.60 on average. Its score climbs much further, from 69.99 to 88.11, because a bigger group also has more good days to choose from. The gap between the two columns estimates the optimism that selection adds. With a single candidate there's nothing to choose, and the expected gap is zero.

We can be more precise. If the first scores are independent and share one distribution, $\Pr(\max_jY_j\le t)=F(t)^m$, so raising $m$ makes an impressive maximum more likely even if the population hasn't improved at all. And in this Gaussian model the average excess satisfies an exact identity:

$$\mathbb E[Y_{j^*}-\theta_{j^*}]=(1-\lambda)\mathbb E[Y_{j^*}-70].$$

The index $j^*$ marks the one that was picked. The identity comes from conditioning on all the first scores, and it describes an average over many selections, not any particular winner. With other noise, or with candidates that depend on one another, the excess would be different too.

## Less than a third of the variance comes back

With a single winner there's no way to separate what was theirs from what was the day's. The group can answer a different question, **how much of the variation we measured would show up again** if we measured a second time. That's what reliability theory is about. [Shrout and Fleiss (1979)](https://pubmed.ncbi.nlm.nih.gov/18839484/) distinguish several forms of the intraclass correlation, depending on how the measurement was designed and what it will be used for.

Suppose each unit is measured several times, and the error on one occasion has nothing to do with the error on the others:

$$Y_{ir}=\mu+B_i+\varepsilon_{ir},\qquad
\operatorname{Var}(Y_{ir})=\sigma_B^2+\sigma_\varepsilon^2,\qquad
\operatorname{Cov}(Y_{i1},Y_{i2})=\sigma_B^2.$$

Here B is a lasting difference between units, and the errors have zero conditional mean and are independent across occasions and across units. The correlation between two measurements of the same randomly chosen unit is

$$\mathrm{ICC}=\frac{\sigma_B^2}{\sigma_B^2+\sigma_\varepsilon^2}.$$

In our population that's 16/52, or **30.77%**. Less than a third of the variance in a single measurement comes from differences that persist; the rest belongs to the day. Averaging five measurements raises the reliability to 16/(16+36/5), or **68.97%**, so the figure also depends on how many times you measure. You can estimate it by repeating the test: the covariance between occasions estimates what lasts, and half the variance of the paired differences estimates the noise.

What persists isn't necessarily skill. It might come from training, from resources, or from an evaluator with a steady bias, and to call it skill you have to show what produces it. If a bad day hits everyone at once, the model needs another term. And that 30.77% belongs to this group. If the finalists are more alike and the noise is the same, their reliability will be lower.

## The record of attempts belongs in the result

In machine learning, the candidates might be hyperparameters (the settings chosen before training), prompts, checkpoints (the copies saved during it), memory policies, or evaluation rubrics. Try them all and publish the top score, and what you publish is the real improvement, if there was one, mixed with whatever favorable noise the search picked up along the way.

[Cawley and Talbot](https://www.jmlr.org/papers/v11/cawley10a.html) analyze how optimization can overfit a noisy selection criterion. In practice, it's the whole *selection procedure* that needs evaluating, on a test set the search never touched or with an appropriate nested design. And that test set stops being independent as soon as what it shows guides the next attempt.

My experiment shows the problem, but it doesn't offer a factor for correcting a real leaderboard. Real candidates share examples or infrastructure, their errors tend to be correlated, and that can change both what a search gains and what it exaggerates. To reconstruct a particular search you need the failed attempts and the rule that picked the winner, which is a good reason to save them even if nobody asks.

[Gelman and Carlin](https://stat.columbia.edu/~gelman/research/published/retropower_final.pdf) add another reason to distrust a huge result. When estimates are noisy compared with the effects you could reasonably expect, keeping only the statistically significant ones can exaggerate their size and sometimes even get the sign wrong. (They call these Type M and Type S errors, and define them over repeated sampling with assumed effect sizes.) Before believing a spectacular number, ask what sizes were plausible given what was already known.

## Selection can invent a relationship

Now take two quantities that have nothing to do with each other, $S$ and $U$, independent and standard normal, and let in only the cases where $S+U>2$. If they need names, call them lasting capacity and favorable circumstance, keeping in mind that this is a toy model with a threshold chosen to make the effect easy to see.

In 200,000 simulated cases, the correlation across the whole population was about −0.001. Among the 15,684 that got in, it was −0.733. Nothing happened between $S$ and $U$. It's just that getting in with little capacity took a lot of circumstance, and the other way around, so among those admitted one seems to make up for the other.

In statistics, admission is called a collider: it depends on both things at once, and looking only at the admitted brings out an association that the population doesn't have. Anyone who studies only the people who succeeded runs that risk, because the relationship they find between those people's traits may be the filter's doing.

[Jerker Denrell](https://pubsonline.informs.org/doi/10.1287/orsc.14.2.227.15164) studied a closely related problem. The practices of visible survivors can look more effective than they are, because the people who tried them and failed are missing from the record. The founder who bet everything on one risky idea tells us little about the people who did the same and disappeared. To judge the strategy we'd have to count them too, and compare where they started, how much exposure they had, and what failing cost them. Without that, a biography is doing the work of an experiment that never happened.

## Two different stories leave the same trace

In the opening experiment, the winner's good day didn't carry over to the second test. Some processes do hold on to an early advantage, because winning changes the opportunities that come next. The simplest model of that is the Pólya urn. Take two alternatives, A and B, each with a weight of one; choose one with probability proportional to its weight, then add one to the weight of whichever you chose. After $a$ selections of A and $b$ of B,

$$\Pr(\text{next is A}\mid a,b)=\frac{1+a}{2+a+b}.$$

A and B start out equal, with no difference in quality, and an early success still tilts what follows. If A ends up dominating, it's natural to say that its success fed on itself, and in this urn that's true. But another story would have left exactly the same trace. Any particular sequence, with $a$ choices of A and $b$ of B, has probability

$$\frac{B(1+a,1+b)}{B(1,1)}.$$

That's the same probability it would have if nothing were ever reinforced: if a fixed propensity $P\sim\operatorname{Beta}(1,1)$ had been drawn at the start and every choice after that were made independently with that same $P$. In the urn, A's first success changes the odds of its second. In the other story it changes nothing; it only gives us a clue about a $P$ that was already settled. Every sequence is exactly as likely in one story as in the other, so looking at what happened isn't enough to know which of them produced it.

You can tell that neither amounts to tossing a fair coin many times. On any single draw A has a probability of one half, but the draws depend on one another, and in the long run A's share can end up anywhere: its distribution is uniform on $[0,1]$. With independent, fair choices, that share converges to one half. After 500 selections in 20,000 simulated worlds, the standard deviations were 0.2894 and 0.0224. (The urn simulation uses the exact beta-binomial representation instead of iterating each draw.)

{{< figure src="/img/luck/reinforcement.svg" alt="Exact probabilities for the A share after five hundred selections: independent fair draws concentrate near one half, while every count from zero to five hundred is equally likely in the symmetric reinforced urn." caption="Exact model probabilities for 500 draws. In the urn, what happens early on stays; with independent, fair choices, it washes out in the average." >}}

So how do you tell the two stories apart? Watching doesn't help. If A wins the first draw, both of them expect the same share of A by draw 500, $(1+499\times2/3)/500=0.6673$. One way to separate them is to step in and **force the first choice to be A**, instead of waiting for A to win. In the urn, with its usual update, the weights become (2,1) and the expected share is still 0.6673. In the fixed-propensity story, a forced A says nothing about the $P$ already drawn and doesn't change it, and the expected share is $(1+499\times1/2)/500=0.501$.

That's why very unequal winners aren't enough to claim that a real process feeds on itself. You need evidence about the mechanism, and two studies show how to get it.

## Parallel worlds and cutoffs

The [Music Lab experiment](https://www.princeton.edu/~mjs3/salganik_dodds_watts06_full.pdf), by Salganik, Dodds, and Watts, created parallel markets instead of describing one that already existed. Participants came across unfamiliar songs under different conditions of social information. Where other people's influence was stronger, success turned out more unequal and harder to predict from one world to the next. A condition in which everyone chose on their own served as the reference for how appealing each song was, which isn't the same as its artistic worth.

[Bol, de Vaan, and van de Rijt](https://doi.org/10.1073/pnas.1719557115) couldn't create worlds, so they went looking for an edge. They compared applicants for science funding who had landed near a cutoff, just above it or just below, and found a cumulative advantage in the funding that came later, partly because the ones who fell just short were less likely to apply for the midcareer grant. The causal reading rests on the assumptions of a regression discontinuity, and it holds near that edge.

The simulation [*Talent versus Luck*](https://arxiv.org/html/1802.07068v3), by Pluchino, Biondo, and Rapisarda, answers a different question: how wealth ends up distributed if you stipulate certain encounters and let the rewards compound. It's a useful thought experiment, and it shows that a mechanism like that can concentrate wealth. It doesn't say whether real fortunes were made that way, because the spread of talent and the rules for accumulating money were the authors' choice.

## Better candidates, and better noise along with them {#what-to-ask-of-a-winner}

Going from one candidate to a hundred raised the winning score by about 18 points, and fewer than 6 of them were latent performance. The rest goes away on the second test, from 88.1 to 75.6. In a real search you see that gap by testing the winner again, on something the search never touched, and the attempts that lost are the only record of how hard anyone looked.

A second test doesn't catch everything. The urn that reinforces itself and the propensity settled at the start left the same trace, sequence by sequence, and what separated them was forcing the first choice: 0.6673 against 0.501. A winner whose victory opened doors that stayed closed to the others poses the same problem, because whoever takes the second test is already someone who won. To discount those doors you'd have to know what would have happened without that win, and a comparison like the one at the cutoff is one way to find out. Where there isn't one, we don't know how much the good start contributed.

The [study package](/examples/luck-study.zip) has the code, the full numerical results, and the notes on sources and assumptions.

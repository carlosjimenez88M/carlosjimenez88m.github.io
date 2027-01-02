---
author: Carlos Daniel Jiménez
date: 2026-10-05T09:00:00-05:00
publishDate: 2026-10-05T09:00:00-05:00
lastmod: 2027-01-01
title: "Scoring Fifteen out of Twenty Can Be a Rarity or an Ordinary Day"
description: "Fifteen right out of twenty is a 2% event if the usual rate is one half, and a 42% event if it is seven in ten. Luck depends on which you pick."
categories: ["Applied Statistics"]
tags: ["statistics", "luck", "uncertainty", "evaluation"]
series: ["A Statistical Account of Luck"]
slug: statistical-luck-reference
aliases: ["/post/2026-10-12-statistical-luck-reference/"]
draft: false
math: true
images: ["/img/luck/reference-distributions.png"]
socialImageAlt: "Scoring Fifteen out of Twenty Can Be a Rarity or an Ordinary Day"
readerGuide:
  summary: "Fifteen out of twenty can be a rarity or nothing special, depending on what you compare it with. This essay works out how far that choice moves a probability and, in a real case, even the sign of a difference, and asks what you'd have to declare before calling a result luck."
  scope: "Exact probability calculations, primary-source reading, and a reproducible analysis of the public Berkeley admissions counts from 1973. Nobody's luck gets measured here. The argument was reviewed by AI coding agents, not by another person."
  resources:
    - label: "Download code, results, and research notes"
      url: "/examples/luck-study.zip"
---

Someone gets fifteen right out of twenty. It's tempting to admire them, and we don't know anything else yet. Then we learn that the usual rate is one half, and we start talking about good fortune. Or we learn that it's seven in ten, and the same record looks almost ordinary.

The fifteen hasn't changed. What changed is the story we were ready to tell before seeing it, and we're the ones who supply that story: which population we compare it with, what we knew beforehand, which model describes it, which outcomes we cared about. When none of that is said, the word *luck* lends an explanation a precision it doesn't have.

This is the first of three essays. I'm looking for a defensible way to talk about luck with statistics, which isn't the same as a number that splits a life into an earned part and an unearned one. The second essay tests the idea when all we get to see is the winners, and the third asks what it should change in how we evaluate machine learning and AI systems.

{{< luck-series >}}

## The same fifteen, three probabilities

Suppose the twenty attempts are independent, and we know each one's probability of success, $p$. Then $K\sim\operatorname{Binomial}(20,p)$, with mean $20p$ and variance $20p(1-p)$, and the probability of getting to fifteen or more is a sum of six terms:

$$\Pr(K\ge15)=\sum_{k=15}^{20}{20\choose k}p^k(1-p)^{20-k}.$$

| Declared success probability | Expected successes | Observed excess at 15 | Probability of 15 or more |
| --- | ---: | ---: | ---: |
| 0.50 | 10 | 5 | 2.07% |
| 0.60 | 12 | 3 | 12.56% |
| 0.70 | 14 | 1 | 41.64% |

{{< figure src="/img/luck/reference-distributions.svg" alt="Three stacked binomial distributions for twenty attempts with success probabilities 0.5, 0.6, and 0.7. Bars at fifteen or more successes are highlighted; their probabilities are 2.07, 12.56, and 41.64 percent." caption="In orange, every outcome of fifteen or more successes (K ≥ 15). The distributions are stipulated references and don't estimate anyone's ability." >}}

The arithmetic is easy. Picking the row is harder. Should we compare this person with beginners, with experienced practitioners, or with people who had similar access to tools? Should an AI system be compared with another one on the same budget, or with the process it's meant to replace? Every row answers a different question, and the fifteen isn't going to tell us which one is ours.

It's also easy to cheat without meaning to. We could estimate $p$ from these same twenty outcomes and then ask how surprising they were, and the result would have written its own expectation. A forward-looking judgment needs a model fitted on earlier evidence, with the uncertainty of that fit preserved, and a reference that was frozen before the new data came in.

Or we could forget how many times we looked. With $p=0.50$, a group **chosen in advance** has a 2.07% chance of reaching fifteen or more. Test a hundred independent groups under the same rules, and the chance that *at least one* of them gets there is **87.65%**:

$$\Pr(\text{at least one qualifying group})=1-(1-0.0206947)^{100}\approx0.8765.$$

That group's fifteen is every bit as real, except that we stopped following one group and went searching through a hundred. [Diaconis and Mosteller](https://www.stat.berkeley.edu/~aldous/157/Papers/diaconis_mosteller.pdf) keep coming back to that denominator in their study of coincidences: how improbable something looks depends on how many chances there were to notice it, and on what we would have accepted as a coincidence. (The calculation with a hundred groups is this essay's, not theirs, and it would change if the groups depended on one another.)

## At Berkeley the difference changes sign

With real data, the reference can do more than shift a percentage. The [public UCBAdmissions table in R](https://search.r-project.org/R/refmans/datasets/html/UCBAdmissions.html) records 4,526 applications to six large Berkeley departments in 1973, a subset of everything the university received. [The original study, by Bickel, Hammel, and O'Connell](https://doi.org/10.1126/science.187.4175.398), examined how the mix of departments complicates aggregate comparisons. I go back to the published counts just to describe them.

Of 2,691 applications labeled Male, 1,198 were admitted; of 1,835 labeled Female, 557 were. That's 44.52% and 30.35%. How much of the gap would be left if both groups were summarized with the **same mix of departments**? To find out, give each department d the weight it has among all 4,526 applications, and apply those common weights to the admission rates each group had:

$$r_s^{\mathrm{common}}=\sum_d w_dp_{sd},\qquad
w_d=\frac{N_{\mathrm{Male},d}+N_{\mathrm{Female},d}}{4526}.$$

| Reference composition | Male admission rate | Female admission rate | Female minus male |
| --- | ---: | ---: | ---: |
| Each group's actual department mix | 44.52% | 30.35% | −14.16 percentage points |
| Same pooled department weights | 38.73% | 43.00% | +4.26 percentage points |

{{< figure src="/img/luck/reference-class-case.svg" alt="Berkeley admission rates under actual department mixes and common pooled weights; the aggregate female-minus-male contrast changes from minus 14.16 to plus 4.26 percentage points, while within-department differences have both signs." caption="Published counts for the 1973 cohort in six departments, with a standardization of our own that uses the pooled weights. Each department's rates are the same in both summaries; what changes is how much each one counts." >}}

Women go from fourteen points behind to four points ahead, and not a single application moved. The question did. The first pair of rates describes the applications as they were actually distributed, and the second compares the two groups under a common mix. Neither one replaces the other. Anyone studying fairness has to justify the composition they use, especially since access and prior inequality can influence which department people apply to.

The change of sign doesn't show that there was no discrimination. The table has nobody's qualifications in it, or anything about what would have been decided under other circumstances, and inside the departments the differences go both ways: the women's rate is higher in A, B, D, and F, the men's in C and E. The [downloadable analysis](/examples/luck-study.zip) keeps all twelve rows and computes both summaries with exact rational arithmetic. Predicting what would happen to future applicants would take another model, one that makes the case that the cohorts are comparable.

## Choosing a reference class takes an argument

This difficulty has a name, the **reference-class problem**. The same person belongs to several populations at once, and each of them can support a different probability; that's how [Venn](https://www.gutenberg.org/cache/epub/57359/pg57359-images.html) put it in Chapter IX of *The Logic of Chance*. Reichenbach proposed settling for the narrowest class with reliable statistics. [Hájek](https://www.fitelson.org/probability/hajek_rc.pdf) looks at what that leaves unresolved, since relevant classes don't always nest inside one another, and someone still has to justify calling a statistic reliable.

For a prediction, look for comparable mechanisms and a population that matters to the decision, and test how much the result changes under other defensible choices. Declaring the comparison in advance protects it from hindsight, but you still have to argue that it's the right one. A baseline with the same number of tokens, a person's performance, and the process an agent would replace answer different questions, even if all three are measured with the same score.

## Being surprised isn't being in control

We say *luck* when something surprises us for the better, when circumstances are out of a person's hands, and when someone takes a risk and lives with what follows. Those meanings overlap without being equivalent. Someone who inherits good access to education has an advantage that's highly predictable from their circumstances, and they still don't control it. A system can surprise us with a good answer because its evaluation left out an easy subgroup, in which case the surprise is telling us about a badly designed experiment. And a careful decision can turn out badly without having been a bad decision.

To keep them straight, it helps to write down what goes into an outcome:

$$Y=g(A,X,U).$$

Here $A$ is a specific action, $X$ is the set of circumstances we decide to represent, and $U$ is everything else. It would be hasty to call all of $U$ "luck," because it could include an ability nobody measured, an instrument's error, an institutional constraint we forgot about, or an event that really was unpredictable. Even the line between $A$ and $X$ moves depending on who's acting and over what period. A deployment team can change its evaluation protocol this month, but not which users existed last year.

There are two questions to ask about that outcome. One is **how favorable and unexpected it was under the declared prediction**, and to answer it you have to declare the outcome and the prediction before you observe. The other is **which consequential circumstances were outside the practical control of the person acting**, and that one asks you to describe the process, look for evidence about its mechanisms, and find out which feasible actions could change what happens. Starting out with plenty of resources can be predictable and still be beyond the recipient's control, and it's good fortune all the same. A team's deliberate improvement, on the other hand, can surprise a forecaster who didn't know the procedure had changed, and that surprise is no evidence of fortune. Control, besides, is usually partial.

{{< figure src="/img/luck/prediction-and-control.svg" alt="Conceptual diagram separates whether an input or circumstance is expected under the reference from whether it is within an actor's practical control." caption="Hypothetical sources of variation. What can be predicted depends on the information at hand; what can be controlled, on who is acting and over what stretch of time. In many real cases the control is partial." >}}

The question about surprise comes with a condition that [Frank Knight](https://www.econlib.org/library/Knight/knRUP.html?chapter_num=9) spelled out: a probability calculation assumes we can give a defensible account of the relevant possibilities, and a unique, poorly understood situation isn't a familiar gamble that repeats. In this series I express uncertain beliefs as probabilities anyway. That's a contemporary modeling choice, and his warning still stands.

The question about control comes with a limit, which I take from the opening of [Thomas Nagel's "Moral Luck"](https://www.cambridge.org/core/books/abs/mortal-questions/moral-luck/A3EEA631B0CA6F1A322A56E85FB77DB4). Moral judgment is in tension there with the consequences an agent doesn't control, and describing how those consequences are distributed can't decide, on its own, what a person deserves.

There's no agreement on what luck is, either. [Riggs](https://academic.oup.com/book/32937/chapter-abstract/278522547) defends an account based on control. [Pritchard](https://escholarship.org/content/qt4560725q/qt4560725q.pdf) would rather ask how easily an event could have failed to happen in nearby alternatives, with the relevant initial conditions held fixed, and by "nearby" he means similar, not likely. These are rival explanations, so you can't use them as two definitions of the same thing.

For applied work I add a third question, a close relative of Pritchard's: how fragile the result is under specific, credible perturbations. You can answer it by perturbing the system and counting failures. That frequency isn't a probability yet; to call it one, you have to say what distribution the perturbations came from, and it isn't enough that they seem nearby.

From here on, I'll use good or bad luck for whatever is favorable or unfavorable and lies outside practical control, and I'll read the statistical quantities as descriptions of the prediction. That doesn't cover everything philosophers call luck.

## How far it landed from what was expected

Let $I_0$ be the information available before observing, and $M$ the model's assumptions. The first thing to declare is the predictive distribution:

$$Y\mid A,I_0,M \sim F_0.$$

If higher values are better and the expectation exists, the simplest description of a result is

$$D=y-\mathbb E[Y\mid A,I_0,M].$$

I call $D$ the **predictive excess**: how far the result went beyond what was expected of it, in its own units. For our fifteen it's 5, 3, or 1, depending on the row of the first table. You can also divide it by the predictive standard deviation, if that's finite and nonzero. A positive excess isn't good luck by itself. It doesn't say what share of the success is owed to any one cause, and a different model can change it.

A percentile answers a different question, about where the result falls among the ones the reference considered possible. For a discrete outcome I use the mid-distribution rank:

$$R(y)=\Pr(Y\lt y\mid A,I_0,M)+\tfrac12\Pr(Y=y\mid A,I_0,M).$$

The half weight splits ties symmetrically, and the resulting ranks aren't exactly uniform. The tail probability, $\Pr(Y\ge y\mid A,I_0,M)$, tells you how often the reference produces results at least this high. You have to choose its direction beforehand. It says nothing about causes; for those you have to estimate something else.

When higher isn't always better, define the utility or the loss first. The same answer can be fast and harmful, expensive and accurate, or fine for one user and useless to another, and you won't see any of that in a good percentile on a convenient metric.

## Not knowing the probability widens the forecast

Up to here we knew $p$. Now suppose all we have is some earlier data, twelve successes in twenty trials, and that $p$ is fixed but unknown; given $p$, the earlier and later trials are independent Bernoulli draws. Start from a uniform prior, $p\sim\operatorname{Beta}(1,1)$, which before the data treats every value of $p$ as equally plausible. After the data, what we believe about $p$, the posterior, is $p\mid\text{earlier data}\sim\operatorname{Beta}(13,9)$. To predict a *new* batch of twenty trials, we integrate over it:

$$\Pr(K=k\mid\text{earlier data})={20\choose k}\frac{B(k+13,20-k+9)}{B(13,9)}.$$

The probability of fifteen or more comes to **19.09%**. Comparing that with the 12.56% in the first table would mix two changes, because the posterior mean is $13/22$, a little under 0.60. The step in between pulls them apart:

| Treatment of the probability | Mean successes in the new batch | Probability of 15 or more |
| --- | ---: | ---: |
| Fix p at the earlier proportion, 0.60 | 12.00 | 12.56% |
| Fix p at the posterior mean, 13/22 | 11.82 | 10.95% |
| Integrate over the posterior Beta(13,9) | 11.82 | 19.09% |

The last two rows expect the same number of successes. All that changes from one to the other is whether we take that mean as known or keep our doubt about it, and keeping the doubt raises the variance of the count from **4.83** to **8.83**. In general, for a posterior mean $m$ and variance $v$, the variance of $n$ new conditional Bernoulli trials is

$$\operatorname{Var}(K\mid\text{earlier data})=nm(1-m)+n(n-1)v.$$

The second term is the uncertainty all the predictions share. The trials haven't started influencing one another; what moves them together is what we don't know about $p$. (A larger variance doesn't enlarge every tail probability. In this case it enlarges the upper one.)

{{< figure src="/img/luck/posterior-predictive.svg" alt="Binomial predictions fixing p at 13/22 and beta-binomial predictions integrating Beta(13,9) have the same mean but upper-tail probabilities of 10.95 and 19.09 percent." caption="Both predictions have the same mean. The second one also allows for not knowing the probability. The shaded bars are fifteen or more successes in the new batch." >}}

The uniform prior and the fixed probability are commitments about both batches. Check what happens with another prior, or in a population that has changed, before you trust the prediction.

## A shared environment widens it too

Now imagine that each batch has its own environment, $P\sim\operatorname{Beta}(2.4,1.6)$, and that the twenty trials are independent only *given* that environment. On average the success probability is still $0.60$, but sharing the environment creates a correlation of $0.20$, and the variance of the count is

$$\operatorname{Var}(K)=np(1-p)\{1+(n-1)\rho\}=23.04,$$

compared with 4.80 if the trials were simply independent. The formulas look like the ones in the previous section, but they tell a different story. Back there we had a single probability that we didn't know; here there's one per environment, and they change. You can't tell which of the two produced a distribution just by seeing how wide it is.

{{< figure src="/img/luck/shared-environment.svg" alt="Independent Binomial(20,0.6) trials are concentrated near twelve successes; a shared Beta(2.4,1.6) environment spreads the distribution while preserving that mean." caption="Both models expect twelve successes. When the trials share an environment, their results rise and fall together: the count variances are 4.80 and 23.04." >}}

In AI evaluation, think of answers collected during the same outage, in the same session, or with an unusually easy batch of prompts. They share conditions that independent-trial arithmetic doesn't see. The correlation in this example was put in by hand and doesn't estimate any deployed system's, but the mechanism is one worth looking for.

## What data would separate the two stories

A single count won't help much with that. You need repeated, independent batches, each with its environment recorded and several trials in it, and you need to keep track of which batch is which instead of pooling all the successes. A hierarchical model represents them like this:

$$K_b\mid P_b\sim\operatorname{Binomial}(n,P_b),\qquad
P_b\sim\operatorname{Beta}(\alpha,\beta),\qquad
\mu=\mathbb E[P_b],\quad\tau^2=\operatorname{Var}(P_b).$$

With batches of equal size, the variance you'd observe in the counts is

$$\operatorname{Var}(K_b)=n\mu(1-\mu)+n(n-1)\tau^2.$$

The first term is ordinary Bernoulli variation, and the second is the excess that trials in the same batch share. Under this model, with a common beta and conditional independence, many independent batches of at least two trials let you estimate the mean and also that excess, and report **between-batch heterogeneity** separately from **uncertainty about the population mean**. Collecting more batches gets us closer to the mean, but it doesn't make different environments alike. If every batch had a single trial, there would be nothing inside it to identify the second term with.

With enough batches, this design can tell apart the two models we've described, a fixed probability and one that changes with the environment. Blaming the variation on an outage, on task difficulty, or on drift (a system that changes over time) requires having recorded those things, and crossing the same tasks with several environments helps separate them. So when you evaluate AI, save the task and session ids, the timestamps, the tool versions, and the occasion of every repetition. Those fields decide which comparisons you'll be able to make later.

## From control to intervention

Control becomes a practical question once we name a change we could make. Let A be a policy chosen before the outcome, X the conditions before the action, and U the external inputs. Reading the earlier equation as a structural model asks for one more commitment: that the mechanism behind the outcome still holds when we set the action differently. Then

$$Y(a)=g(a,X,U),\qquad
\Delta=\mathbb E[Y\mid\operatorname{do}(A=a_1)]-
\mathbb E[Y\mid\operatorname{do}(A=a_0)].$$

Setting an action is different from selecting the cases that happened to take it, and [Pearl](https://ftp.cs.ucla.edu/pub/stat_ser/r350.pdf) gives that difference a formal language in structural causal models. Before estimating the contrast, define which policies are feasible, with what budget, for which outcome, and in which population. Random assignment gives you evidence about a policy's effect. An observational comparison has to give a defensible account of confounding and of the overlap in prior conditions.

For an agent, the change could be its retry policy. Try several on independently sampled environments, with paired runs when a controlled test setup allows it; inject a specific failure into a tool, and measure whether recovery depends on the policy. That shows you which failures an action changes and what environmental variation remains under each one. What you get is the causal effect of a feasible intervention. How much of what happened was a person's own doing is another matter, and the experiment doesn't answer it. The protocol for re-running a recorded case, with its assumptions, is in the third essay.

## The reference has to be checked too

A declared model earns credibility from checks that resemble the way it will be used. If it's for prediction, hold back new batches and compare the forecasts with how often the events happen and how well the intervals cover. Look at the relevant subgroups and deployment conditions as well, since good calibration on average can hide a poor reference for the decision in front of you.

If the point is to diagnose the model, the question shifts a little. [Gelman, Meng, and Stern](https://stat.columbia.edu/~gelman/research/published/A6n41.pdf) compare the observed discrepancies with those in data replicated by the fitted model itself. In the batch example, that means keeping every batch's identity in the replications and looking at how they spread or cluster. Here it's legitimate to fit and check on the same data, although the resulting tail area can't be read as a prospective probability of surprise, or as an ordinary frequentist p-value with uniform calibration.

A check that fails gives you a clue about where to look next: maybe the mix of tasks changed, the environments vary, or the forecast left out a known constraint. Better information can explain more of the variation without the circumstances changing at all. That improves the prediction; on its own, it doesn't give us more control.

## The fifteen never moved {#before-saying-luck}

Getting fifteen or more out of twenty has a 2.07% chance if the usual rate is one half, and a 41.64% chance if it's seven in ten. Look through a hundred groups at one half, and the chance that at least one gets there is 87.65%. Not knowing the rate moves the figure too: with the same mean, going from a known probability to an uncertain one takes it from 10.95% to 19.09%. And at Berkeley the choice of reference changed the sign of a difference, from −14.16 to +4.26 points, without moving a single application.

So before anyone calls a result luck, I'd ask to see the reference, written down ahead of time, and how many places they looked. That tells us how surprising it was. It says nothing about its causes; for those we have to repeat, and intervene where we can.

Being surprised and being in control are still separate questions, and no figure in this essay answers both. There's no agreement on what luck is, either: Riggs explains it by control, and Pritchard by how easily the thing could have failed to happen. This series works with one meaning and leaves that argument where it was.

The [study package](/examples/luck-study.zip) has the calculations, the public admissions table and where it came from, the notes on sources, and the record of the critical review, done by AI agents. The next essay asks how much of what we see in a winner is performance that repeats, and how much it owes to the occasion.

---
author: Carlos Daniel Jiménez
date: 2026-10-19T08:00:00-05:00
publishDate: 2026-10-19T08:00:00-05:00
title: "A Statistical Framework for Luck in AI Evaluation"
description: "A practical synthesis for separating favorable runs, causal improvements, unequal exposure, and deployment risk—with a reproducible clustered-evaluation example."
categories: ["Applied Statistics", "Engineering"]
tags: ["statistics", "luck", "evaluation", "ai-engineering", "uncertainty"]
series: ["A Statistical Account of Luck"]
slug: statistical-luck-ai-evaluation
aliases: ["/post/2026-10-26-statistical-luck-ai-evaluation/"]
draft: false
math: true
images: ["/img/luck/evaluation-units.png"]
socialImageAlt: "Forty independent user averages support a wider interval than incorrectly treating 480 repeated differences as independent"
readerGuide:
  summary: "An evaluation can pile up 480 answers and know only what forty users can tell it. This essay simulates what happens when you count them wrong, goes through other ways of mistaking a lucky run for an improvement, and ends with seven decisions worth writing down before anything runs."
  scope: "A methodological proposal, not a validated luck metric. The score differences are synthetic and continuous, and no hosted-model benchmark was run."
  resources:
    - label: "Download code, results, and research notes"
      url: "/examples/luck-study.zip"
---

An agent finds a supported answer on its third attempt. The trace looks good: the result is useful, the tool call worked, and the judge approves. The team wants to know what got better. It could have been the memory policy, or the fact that the agent now gets to try again, or the conditions it happened to run under that time.

The question turns practical the day a deployment depends on the answer. The retry budget is the team's to set, and a temporary tool outage can be recorded and then reproduced in a test. A lenient judge, meanwhile, can make a bad policy look reliable. The word *luck* helps only if it leads us to an experiment that can tell these things apart.

This essay tries to put that experiment together. From the first one it takes the reference, fragility, and feasible interventions; from the second, winners and the advantages that persist. It starts with something that sounds administrative, which is counting how much evidence we have.

{{< luck-series >}}

## 480 answers, forty users

Suppose we compare two policies using a continuous, paired score difference. There are $n=40$ independently sampled users, $k=3$ tasks per user, and $r=4$ generations per task. That makes 480 differences, $D_{itr}$, generated like this:

$$D_{itr}=\Delta+U_i+V_{it}+E_{itr},$$

where $\Delta=0.02$ is the true advantage, $U_i\sim N(0,0.06^2)$ belongs to each user, $V_{it}\sim N(0,0.04^2)$ to each task, and $E_{itr}\sim N(0,0.04^2)$ to each generation. The components are independent, but a user's is repeated across all their tasks, and a task's across all its generations.

These are **continuous, synthetic score units**, not accuracy percentages or probabilities anyone observed. Because we made them up, we know the true mean and can check whether an interval finds it. The model is also simple enough to work out the uncertainty exactly:

$$\operatorname{Var}(\bar D)=\frac{\sigma_U^2}{n}+\frac{\sigma_V^2}{nk}+\frac{\sigma_E^2}{nkr}.$$

You get there by averaging each component separately. A user's component appears twelve times, but its coefficient in the grand mean is $1/n$. A task's appears four times, with $1/(nk)$. Only the generation component is spread over all the answers, with $1/(nkr)$. With the variances we stipulated, the standard deviation of the grand mean across new panels is **0.01033**.

The formula helps you decide what to spend on. Asking for more generations shrinks only the last term, adding tasks shrinks the middle one and the last, and adding independent users shrinks all three. An evaluation can produce a lot more text and still know almost the same amount about how a new user will do.

In one fixed panel, with seed 20261005, the observed mean difference is **0.03481**, and there are two ways to compute its interval. In the first, you average each user's twelve differences and build a Student $t$ interval from the forty averages; in this Gaussian model they're independent and share the same normal distribution, so the $t_{39}$ calculation is justified. In the second, you treat the 480 rows as if they were independent, with the ordinary standard error and a normal multiplier of 1.96.

| Calculation | Estimated standard error | 95% interval |
| --- | ---: | --- |
| Forty independent user averages | 0.01302 | [0.00847, 0.06116] |
| Incorrectly assume 480 independent differences | 0.00439 | [0.02621, 0.04342] |

{{< figure src="/img/luck/evaluation-units.svg" alt="The user-level interval includes the known synthetic mean difference 0.02; the incorrectly independent row-level interval excludes it." caption="One synthetic panel. Both intervals have the same estimated mean; how precise it looks depends on which observations are taken as independent." >}}

Both intervals are centered on the same mean, but the second is so narrow that it leaves out the true effect, 0.02. What fails is the independence assumption; the $t$ and normal multipliers are nearly the same. And that panel wasn't just bad luck. Over 4,000 new panels, the per-user intervals contained the true mean **94.65%** of the time, very close to what the label promises, and the naive ones **50.28%**. (The Monte Carlo standard errors are about 0.36 and 0.79 percentage points. These are frequencies from this simulation, not coverage estimates for a real product.)

Correcting for dependence doesn't always change the conclusion. In this panel both intervals sit above zero, so the direction is the same, and what changes is how much precision we think we have. If we had declared that only a gain of 0.025 justifies deploying, the naive lower bound would clear it and the other one wouldn't. (That threshold is an example of a decision rule; it doesn't come from the data.)

Counting by user can fail too. Shared sessions, overlapping organizations, or a shock that hits the evaluator across the board can break the independence between users. If some users have more tasks than others, giving every user the same weight and giving every answer the same weight estimate different quantities. With nonnormal outcomes and few clusters, the convenient exact justification is gone. And an unrepresentative sample, or a rubric that rewards unsupported answers, is still wrong once the interval is right.

## What a third attempt buys

Back to the agent that got it right on the third try. Code generation has a metric for that, pass@k, which counts a success when at least one of `k` candidates passes the specified tests. [Chen and colleagues](https://arxiv.org/html/2107.03374v1) study it in Section 3 and Appendix A of *Evaluating Large Language Models Trained on Code*. With `n ≥ k` candidates generated for a problem and `c` of them passing, their estimator is

$$\widehat{\mathrm{pass@}k}=1-\frac{\binom{n-c}{k}}{\binom{n}{k}}.$$

The ratio is the share of subsets of `k` candidates in which all of them fail, and it's zero when fewer than `k` failed. One minus that ratio is, for the candidates we recorded, the exact probability that at least one passes if we draw `k` of them at random without replacement. If the generations are also independent and identically distributed, it's an unbiased estimate of success in `k` new attempts as well. You can see why without a long calculation: every subset holds independent trials with the same probability of failing, so the indicator that all of them fail has expectation `(1 − p)^k`, and so does the average over subsets.

There's a tempting shortcut, which is to put `c/n` into the familiar formula for independent trials:

$$\widetilde{\mathrm{pass@}k}=1-(1-c/n)^k.$$

The difference is small, and it matters. With a budget of three attempts, `k = 3`, and ten candidates of which two pass, the subset estimator gives **0.5333** and the shortcut **0.4880**. For new pools with a true per-attempt probability of 0.20, their expected values are 0.4880 and **0.45056**, by exact finite sums; as soon as `k > 1`, the shortcut comes up short on average. The [calculation notes](/examples/luck-study.zip) give the proof and distinguish that bias from the error of any one estimate.

Starting from the benchmark's average doesn't work either. Two equally weighted problems, one impossible and one certain, average 0.50 under any budget, and the two-attempt formula applied to that average gives 0.75. When difficulty is uneven, compute pass@k for each problem and average afterwards, with the declared weights.

An agent that reads the failed test before repairing its answer is already in a different process, and a shared outage or a shared cache also ties one attempt to the next. The formula still describes the recorded pool. To know how an agent like that would do, you have to evaluate complete adaptive trajectories, with their policy specified. (The estimator also requires `k ≤ n`.)

The metric takes one last thing for granted, that someone can recognize the right candidate. If the product has to pick an answer without hidden tests, report how often the chosen one is right as well as how often a good one was available, and include every call, the latency, and the cost. A third attempt can be worth what it costs, and in that case the credit goes to the procedure with that budget, not to the answer that came out well.

## A test set can stop being new

A benchmark can be missing from today's tuning script and still have influenced the system: through exposure in training, through copied answer explanations, while the evaluator was being developed, or after many rounds of refining prompts. Saying that it was "held out" is a claim about that whole process, and you have to be able to back it up.

[Oren and colleagues](https://arxiv.org/html/2310.17623v2) propose a contamination test that compares the likelihood of the canonical sequence with that of shuffled ones, with guarantees under an exchangeability assumption. They point out themselves that nobody knows whether real benchmarks meet that assumption, and that contamination can go beyond verbatim exposure, so a negative result doesn't certify clean generalization. In practice, I would keep the dataset's provenance and notes on exposure, separate prompt and judge development from confirmation, and use freshly collected target tasks whenever possible.

A test set also gets used up without anyone training on it. We look at the failures and redefine the timeout, drop awkward tasks, replace the judge, or change what counts as support. [Gelman and Loken](https://stat.columbia.edu/~gelman/research/unpublished/p_hacking.pdf) call this the *garden of forking paths*, and they explain why choices that depend on the data create a multiplicity problem even if only one analysis is run in the end. An engineering team has to log those choices as development and then confirm the procedure with evidence that didn't guide them.

Existing data can still be used. A posterior predictive check or an exploratory error analysis needs it to ask where a model fails. The trouble comes from presenting that same evidence as untouched confirmation of the revision it helped produce.

## Each question needs its own evidence

A single "luck score" would jumble all of this together. A model can beat expectations one day without its policy having any advantage on average. A policy can raise the average and hurt a subgroup, and a low average error can coexist with an unacceptable rate of severe failures. Each question has a statistical object of its own:

| Question | Statistical object | Evidence needed |
| --- | --- | --- |
| Was this outcome favorable relative to our prediction? | A realized excess, rank, or tail under a frozen predictive distribution | A defensible prospective reference and a defined outcome |
| Which differences reproduce across occasions? | Population variance components and a design-specific reliability coefficient | Repeated units and occasions, with shared shocks represented |
| Does the result survive credible changes? | A policy contrast across specified perturbations | Matched task variants and an explicit perturbation set or sampling law |
| Does changing the policy improve expected outcomes? | A causal contrast such as $\mathbb E[Y(1)-Y(0)]$ | An intervention design or defensible identification assumptions |
| Who receives favorable exposure or starting conditions? | A distribution of access and outcomes across defined groups | Coverage of the opportunity process; causal evidence for mechanism claims |
| Is the policy acceptable under future variation? | Expected loss, tail risk, and specified failure probabilities | Relevant repeated evaluation, uncertainty, and an explicit decision rule |

The fourth one, the causal question, deserves a pause. In the language of potential outcomes, $Y_i(1)$ and $Y_i(0)$ are what unit $i$ would experience under each of the two policies, and for any given event we usually see only one. Randomized assignment can identify the average contrast, under suitable assumptions, but no sample is large enough to reveal the outcome each unit is missing. [*Causal Inference: What If*, by Hernán and Robins](https://miguelhernan.org/whatifbook), explains in Chapters 1–3 what its standard adjustment approach requires of observational data: exchangeability, positivity, and consistency, for well-specified interventions. (Other identification strategies use other assumptions.) If an AI experiment changes the model, the retriever, the budget, and the rubric all at once, it's testing the package, and without additional design you won't know which piece helped.

A paired benchmark doesn't settle one person's counterfactual either. We can run the same recorded prompt through both systems, but neither may reproduce what the user would have done in a live conversation. Pairing supports a bounded comparison, and taking it to deployment needs more assumptions.

## An experiment with four policies

Take a case. A support agent can use retrieved memory, and it can retry an operation that failed in a tool. A small factorial design crosses memory, off or on, with a budget of one or three calls. That gives four policies specified in advance, which is very different from describing, after the fact, whichever run went well. The model, the task instructions, and the outcome rules stay fixed, so that the contrasts isolate these two changes and their interaction.

Evaluation environments are sampled independently, and each one runs all four policies from the same initial snapshot, in random order and with the state restored in between. An environment includes the user's case, the version of the knowledge base, the state of the account, and the stipulated process for tool failures. Within that block, pair the runs using planned random inputs where the environment allows it; across blocks, sample new environments. If you repeat a favorable snapshot many times, you'll know how much execution varies on that snapshot, and you still won't know how the policy does on new cases.

| Design layer | Freeze or vary deliberately | Evidence retained |
| --- | --- | --- |
| Policy | Memory off/on × retry budget one/three; fixed stopping and selection rules | Policy hash, complete attempts, selected output, cost and violations |
| Independent environment | New cases and initial states from a declared sampling procedure | Case identity, snapshot hash, sampling weight, shared user or organization |
| Random inputs within a block | Separate tapes for tool faults, simulated responses, and generation when controllable | Event keys, random-input values, actual model outputs and tool results |
| Evaluator | Frozen rubric and judge configuration; blinded labels and balanced answer order | Each judgment, unresolved disagreement, reference evidence and human audit |

From there you estimate the memory contrast at each retry budget, the retry contrast with and without memory, and the interaction between the two. They're averaged over the target distribution of environments, with uncertainty clustered at the level that was sampled independently. Repeated judgments and extra generations are measurements inside that design and don't count as new worlds, for the reasons we saw with the shared environment in the first essay and with the 480 answers in this one.

### Perturbations decided in advance

Before confirmation, specify some plausible variations: equivalent wordings of a task, a bounded degradation in retrieval, defined delays, or a documented pattern of tool failures. Apply them equally to every policy and report which contrasts survive. A fixed set lets you talk about sensitivity, and about the worst case, within that set. Estimating a probability of failure also takes a sampling law, and weights that connect the variations to the target conditions; a handful of convenient perturbations won't get you that far.

### What a seed doesn't keep

If one policy makes an extra call, it may use up an extra random number, and the next draw will govern a different event in the other branch. The seed is the same, and the worlds no longer are. Use separate random streams for separate mechanisms and, where it makes sense, tie the environment's randomness to a stable identity for each event instead of the next position in a global generator. Document that coupling, which has to preserve the marginal environment process of each policy and can raise or lower the variance of the contrast. Sometimes the histories drift so far apart that events can't be matched. When that happens, acknowledge the limit rather than force two unrelated calls to share a draw.

A hosted model adds another limit. [Thinking Machines Lab's inference experiments](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) show how changing the batch size can alter the numerical results without any change in the request, so the caller's seed doesn't control every serving condition. Record the outputs you got back, the model identifiers, the request parameters, the timestamps, and the service revision if there is one, and report the reproduction fidelity you observed. Don't assume it's exact just because the temperature is zero or the seeds match.

### Re-running in a valid environment

For a recorded timeout, keep the request, the arguments, the tool version, the response or exception, the elapsed time, and the state before and after the call. Replaying those inputs is useful for verifying the test harness, but it doesn't yet reveal what another policy would have done.

To find that out you have to intervene. You restore a valid initial state, change the retry rule, or the rule for what to do with untrusted memory, and re-run the later decisions over several continuations, under the same failure conditions. (You can also remove a memory item, or replace the timeout with a successful response, but that answers a different question: what would have happened with a different memory, or without the failure.) A recorded tool response gets reused only when the request and the relevant state match. If the new policy asks a different question or modifies the account, use a stateful sandbox, or an explicitly specified simulator, that can produce a valid response. Feeding it the next response from the old branch can manufacture a counterfactual the environment would never have produced.

(A recent preprint, [Shah's *Causal Agent Replay*](https://arxiv.org/html/2606.08275v1), explores those distributions of continuations with synthetic causal validation and mocked tools. I leave it as further reading; it doesn't empirically validate this protocol.)

Re-running the later steps also redraws their randomness, unless a defensible coupling holds it fixed. Say whether the contrast is after a policy's total effect over fresh continuations or a more conditional intervention. A simulator can identify contrasts under its own mechanisms, but it can't reconstruct the trajectory of a real user who got a different response. Validate its important behaviors against held-out interactions and, where appropriate, confirm the gains that matter with prospective live assignment.

### The judge is frozen along with everything else

If a rubric gets chosen because it favors one policy on results we've already seen, the judge becomes one more selected winner. Freeze its model, its prompt, the rubric, the reference material, and the aggregation rule before confirmation. Hide the policy labels, balance the order of paired outputs, keep the replicate judgments, and decide ahead of time what you'll do with ties and disagreements. [Zheng and colleagues](https://arxiv.org/html/2306.05685v4) document position and verbosity biases in their settings. Repeating a judge lets you estimate how much it varies; its systematic errors repeat along with it.

Prefer executable checks for changes in tool state, and support that can be verified in the sources, when those match the outcome. Audit a blinded sample against independent human review. And keep performance uncertainty, evaluator disagreement, and counts of severe failures in view separately, because they get fixed in different ways.

## Letting the system say how unsure it is

The system can also state its own uncertainty, and that gets evaluated too. If it reports a probability $q$ for a binary event $Y$, the Brier loss is $(q-Y)^2$, and with a true probability $p$,

$$\mathbb E[(q-Y)^2]=p(1-p)+(q-p)^2.$$

The first term is the variation in the outcome, which is irreducible in this Bernoulli model. The second penalizes straying from the true probability, so the expected loss has a single minimum at $q=p$. On average, you do best by reporting the probability you believe. That's what makes a scoring rule proper, and [Gneiting and Raftery](https://sites.stat.washington.edu/people/raftery/Research/PDF/Gneiting2007jasa.pdf) give the general theory for predictive distributions. A rare event happening once doesn't make the earlier forecast wrong, and getting one outcome right doesn't make an overconfident forecast reliable.

In practice we don't know $p$. It takes repeated, held-out predictions, with their uncertainty, and calibration checks that dependence and shifting populations make harder. And how confident a language model sounds isn't automatically a calibrated probability. We need a defined event, and evidence connecting one with the other.

## Seven decisions to write down first

Out of all this come seven things the team can put in writing:

1. **What is measured, and in whom.** The unit, the horizon, which outcome is preferred, and which users and tasks the claim is about. An agent's final answer, its complete trajectory, the cost, and the severe failures are separate outcomes.
2. **What it's compared with.** The baseline, the budget, the information, the predictive assumptions, and the estimated uncertainty. Freezing them before confirmation keeps the result from choosing its own reference. Whether they're the ones that matter is a separate question, so other defensible references and task weights have to be tried too.
3. **What gets changed.** Memory, retries, abstention, or tool behavior, kept apart from the environmental variations that are there to stress the result. And which mechanisms the comparison assumes are fixed.
4. **What gets repeated.** The independent environments, the reused tasks, and the repeated generations, so that what reproduces and what belongs to the occasion can be estimated when the design allows it. A seed sweep only measures how execution varies on its own cases; [Bouthillier and colleagues](https://arxiv.org/html/2103.03098v1) demonstrate why a benchmark's sources of variance deserve to be examined separately.
5. **What gets saved.** The configurations, the failures, the exclusions, the stopping rules, and the evaluator's revisions. The selected procedure gets confirmed on evidence that search never touched, or with a design that accounts for the inspection: [Cawley and Talbot](https://www.jmlr.org/papers/v11/cawley10a.html) explain how selection overfits a noisy criterion.
6. **Who judges, and who checks the judge.** The frozen evaluator, the sample used to audit it, and the cases kept out of development where prediction and calibration get checked, including the subgroups that matter. Disagreement among judges isn't sampling uncertainty, and the two are reported separately.
7. **What will be decided.** The improvement that would matter, the failures that are unacceptable, the cost of gathering more evidence, and whether the decision survives changes in the reference, the dependence, and the target conditions.

## What the team could answer

With that design, the team behind the agent that got it right on the third try could say how much memory contributes and how much the retries do, which part of the variation reproduces, and which failures are avoided by a change that's in their hands. They couldn't say how much of that success was deserved. Reliability tells you what share of the variation persists; calling that share skill, or dividing a person's achievement into an earned part and an accidental one, takes a different argument.

A lucky run shows a possibility worth examining. Deploying takes knowing how often the complete procedure helps the intended users, what it costs, and how it behaves in the environments where it fails. And if the evidence falls short, look at where the uncertainty comes from before asking the model for more generations. In this example most of it comes from the users, and adding users, even if it costs more, is the only thing that shrinks all three terms of the formula.

The [study package](/examples/luck-study.zip) contains all the calculations, the summaries of the synthetic data, the figures, the notes on sources, and the decisions from the critical review.

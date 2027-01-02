"""Weighted log odds and beta posteriors, after two posts by Julia Silge.

log_odds: Monroe, Colaresi & Quinn (2008), as tidylo computes it: the log odds of a word in
one group against the others, with a Dirichlet prior, divided by its standard deviation.
beta_rates: empirical Bayes, as in "Bayesian blues": a beta prior fitted by the method of
moments to the raw rates, updated with each group's counts.
"""
import math
from collections import Counter
import numpy as np
from scipy import stats


def log_odds(groups, prior='data'):
    """groups: {name: Counter}. The same arithmetic as tidylo 0.2.0's bind_log_odds: prior='data' adds each
    word's pooled count (its default), prior=None adds 1. Each group is compared with everything together."""
    total = Counter()
    for c in groups.values(): total.update(c)
    y = {g: {w: n + (total[w] if prior == 'data' else 1) for w, n in c.items()} for g, c in groups.items()}
    both, size = Counter(), {g: sum(c.values()) for g, c in y.items()}
    for c in y.values(): both.update(c)
    N, out = sum(both.values()), {}
    for g, c in y.items():
        out[g] = {w: (math.log(v / (size[g] - v)) - math.log(both[w] / (N - both[w]))) / math.sqrt(1 / v + 1 / both[w]) for w, v in c.items()}
    return out


def beta_prior(hits, trials):
    x = np.array(hits) / np.array(trials)
    mu, var = x.mean(), x.var(ddof=1)
    a = ((1 - mu) / var - 1 / mu) * mu ** 2
    return a, a * (1 / mu - 1)


def beta_rates(hits, trials, prior=None):
    a, b = prior or beta_prior(hits, trials)
    return [dict(raw=h / n, rate=(h + a) / (n + a + b), low=stats.beta.ppf(.025, h + a, n - h + b), high=stats.beta.ppf(.975, h + a, n - h + b), a=h + a, b=n - h + b) for h, n in zip(hits, trials)]

---
math: true
author: Carlos Daniel Jiménez
date: 2026-12-29T06:00:00-06:00
lastmod: 2027-01-01
title: "Predicting Sales Doesn't Tell You Whether to Cut the Ads"
draft: false
description: "A regression that explains 89.7% of the variance in sales can't tell a manager whether to keep paying for newspaper ads."
categories: ["Statistical Learning"]
tags: ["causal-inference", "statistical-learning", "linear-regression", "islp", "sklearn"]
series:
  - Statistical Learning
  - Machine Learning
primary_line: ai-engineering
images: ["/img/social/what-happens-if-you-intervene.png"]
socialImageAlt: "Predicting Sales Doesn't Tell You Whether to Cut the Ads"
readerGuide:
  summary: "With TV and radio in the model, newspaper ads go from about 55 more units per extra thousand dollars to about one fewer, and the model explains 89.7% of the variance in sales. It still can't say what would happen if that budget were cut. For that, the cut has to be assigned to markets at random, or someone who knows the business has to defend a list of controls."
  scope: "A teaching essay with one small, well-known dataset and an invented simulation: the code shows one run, and the text says what happens in a thousand. No experiment was done with the advertising data, so it doesn't say whether the newspaper ads work."
---

Across 200 markets, sales go up with spending on newspaper ads: about 55 more units for every extra thousand dollars. Add the TV and radio budgets to the same model and that turns into about one unit fewer. The markets are the same, and so are the sales; the second model just has more to look at.

Should a manager go on paying for those ads? The second model explains 89.7% of the variance in sales, and it still can't say. It describes what goes together, and the manager wants to know what would happen if the budget changed.

Until December 29, 2026, this was a section of [Asking for More Data When the Petals Are What's Missing](/post/2026-03-12-statistical-learning-foundations/), a post about how wrong a model is and what would fix it.

## With TV and radio in the model, the newspaper coefficient drops to almost zero

Advertising is one of the datasets in *An Introduction to Statistical Learning with Applications in Python* (ISLP): the TV, radio, and newspaper budgets of 200 markets, in thousands of dollars, and their sales, in thousands of units. To see what each budget is doing in there, it helps to have a model you can read. Roughly speaking, linear regression is the most readable and the least flexible. Next come polynomial regression, generalized additive models (GAMs), and decision trees; random forests and gradient boosting gain flexibility and get harder to read, and neural networks sit at the far end.

Here's the linear regression of sales on the three channels:

```python
import pandas as pd
import numpy as np
import statsmodels.api as sm
import matplotlib.pyplot as plt

# Load Advertising dataset
# Source: https://www.statlearning.com/resources-python
url = "https://www.statlearning.com/s/Advertising.csv"
ads = pd.read_csv(url, index_col=0)

# Design matrix: TV + Radio + Newspaper
X = ads[["TV", "radio", "newspaper"]]
y = ads["sales"]

X_const = sm.add_constant(X)
model = sm.OLS(y, X_const).fit()

print(model.summary())
```

```
                            OLS Regression Results                            
==============================================================================
Dep. Variable:                  sales   R-squared:                       0.897
Model:                            OLS   Adj. R-squared:                  0.896
Method:                 Least Squares   F-statistic:                     570.3
Date:                Tue, 29 Dec 2026   Prob (F-statistic):           1.58e-96
Time:                        11:28:52   Log-Likelihood:                -386.18
No. Observations:                 200   AIC:                             780.4
Df Residuals:                     196   BIC:                             793.6
Df Model:                           3                                         
Covariance Type:            nonrobust                                         
==============================================================================
                 coef    std err          t      P>|t|      [0.025      0.975]
------------------------------------------------------------------------------
const          2.9389      0.312      9.422      0.000       2.324       3.554
TV             0.0458      0.001     32.809      0.000       0.043       0.049
radio          0.1885      0.009     21.893      0.000       0.172       0.206
newspaper     -0.0010      0.006     -0.177      0.860      -0.013       0.011
==============================================================================
Omnibus:                       60.414   Durbin-Watson:                   2.084
Prob(Omnibus):                  0.000   Jarque-Bera (JB):              151.241
Skew:                          -1.327   Prob(JB):                     1.44e-33
Kurtosis:                       6.332   Cond. No.                         454.
==============================================================================

Notes:
[1] Standard Errors assume that the covariance matrix of the errors is correctly specified.
```

On its own, newspaper spending correlates with sales (0.228) and has a slope of 0.055, the 55 units from the opening. With the other channels in the model, its coefficient is −0.001, and the 95% confidence interval runs from −0.013 to 0.011, so the data can't even settle the sign. What's going on is that radio and newspaper budgets are correlated (0.354), and in the first regression newspapers were mostly speaking for radio.

It's easy to write off the 10.3% the model doesn't explain as market noise, but not all of it is. With the same three budgets, a degree-3 polynomial [takes the mean squared error on unseen markets from 3.07 down to 0.74](/post/2026-03-12-statistical-learning-foundations/#in-advertising-most-of-the-remaining-error-was-bias). A high $R^2$ doesn't say what's in the part that's left, or whether the coefficients are effects.

## A model that predicts crime can't tell you to withdraw the patrols

It would be reasonable for the manager to move that money to TV or radio, but it would still be a bet, because the coefficient only describes an association. Judea Pearl sorts these questions into three levels:

| Level | Query | Example |
|-------|-------|---------|
| *Seeing* (observational) | $P(Y \mid X=x)$ | Do patients who take aspirin have fewer headaches? |
| *Doing* (interventional) | $P(Y \mid do(X=x))$ | Would giving aspirin *cause* fewer headaches? |
| *Imagining* (counterfactual) | $P(Y_x \mid X=x')$ | Would *this patient*’s headache have gone away if we had given aspirin? |

A model trained on observational data answers the first one, and that can be enough to predict very well. Think of police patrols: since more of them are sent to high-crime areas, a model will learn that police presence predicts crime. As a predictor it works. The mistake would be using it to decide that the patrols should be withdrawn.

## Of each market's two possible sales figures, you only see one

The manager's question belongs to the other two levels: how much would those same markets have sold with a different budget? Rubin gave us a way to write it. $Y_i(1)$ is what market $i$ would sell with high newspaper spending, $Y_i(0)$ is what it would sell with low spending, and depending on the treatment $T_i$ it received, we see one of them:

$$Y_i = T_i \cdot Y_i(1) + (1 - T_i) \cdot Y_i(0)$$

We never see both, so the effect on any particular market can't be computed. What we can define are averages, over the whole population or only over the treated:

$$\text{ATE} = E[Y(1) - Y(0)] \quad \text{(Average Treatment Effect)}$$
$$\text{ATT} = E[Y(1) - Y(0) \mid T = 1] \quad \text{(Average Treatment Effect on the Treated)}$$

Simply comparing the markets that spend a lot with the ones that spend little mixes that effect with something else:

$$\underbrace{E[Y \mid T=1] - E[Y \mid T=0]}_{\text{Naive association}} = \underbrace{ATT}_{\text{Causal effect}} + \underbrace{E[Y(0) \mid T=1] - E[Y(0) \mid T=0]}_{\text{Selection bias}}$$

The second term is **selection bias**, how different the two groups' sales would have been even if both had spent little on newspapers. If the bigger markets advertise more and also sell more for other reasons, it's positive and the comparison exaggerates the effect. For it to disappear, it's enough that treatment is independent of the potential outcomes, $T \perp (Y(0), Y(1))$, and then the comparison equals the ATT. Advertising doesn't say how the budgets were set, so there's no reason to expect that independence there.

## The data can't tell you which variables to control for

With observational data, the usual recourse is another assumption, **conditional independence** (CIA). Among units with the same covariates $X$, treatment no longer depends on the potential outcomes.

$$Y(0), Y(1) \perp T \mid X$$

If it holds, and there are treated and untreated units at every $X$, comparing within each group does measure an effect:

$$E[Y \mid X, T=1] - E[Y \mid X, T=0] = \text{ATE}(X)$$

In a regression, that assumption lets you read the coefficient $\alpha$ as a causal effect, provided the linear form is right as well:

$$Y = \alpha T + X\beta + \varepsilon$$

The assumption holds up if $X$ blocks every backdoor path from $T$ to $Y$ (the routes that join them through a common cause) and includes nothing that is a consequence of the treatment. A variable can predict $Y$ very well and still be a bad control: if it's a step between the treatment and the outcome (a mediator), adjusting for it hides part of the effect, and if both of them influence it (a collider), adjusting for it creates an association that wasn't there. No `statsmodels` output will tell you whether TV and radio meet those conditions. Someone who knows the business has to make the case.

## In a simulation with a true effect of 2, the estimate goes from 3.604 to 1.979

Once someone has made that case, machine learning becomes useful again. The Frisch-Waugh-Lovell theorem says you get the same $\alpha$ if you first use least squares to take out of $Y$ and $T$ whatever $X$ explains, and then regress what's left of $Y$ on what's left of $T$. It's algebra, and it won't make a coefficient causal if it wasn't already. The **Double Lasso** of Belloni, Chernozhukov, and Hansen (2014), in its partialling-out version, does those two first steps with LASSO, a regression that drives many coefficients to zero, and it works even with more controls than observations, as long as the ones that matter are among the candidates and there are relatively few of them.

**Doubly robust** estimation combines a model of the outcome, $\mu_t(X) = E[Y \mid X, T=t]$, with one of the probability of receiving the treatment, $p(X) = P(T=1 \mid X)$:

$$\widehat{\text{ATE}}_{DR} = \frac{1}{n}\sum_i \left[ \frac{T_i(Y_i - \hat{\mu}_1(X_i))}{\hat{p}(X_i)} + \hat{\mu}_1(X_i) \right] - \frac{1}{n}\sum_i \left[ \frac{(1-T_i)(Y_i - \hat{\mu}_0(X_i))}{1-\hat{p}(X_i)} + \hat{\mu}_0(X_i) \right]$$

Under the same CIA, and with treated and untreated units at every $X$, it's enough for one of the two models to be correctly specified for the estimator to be consistent, that is, for it to approach the true effect as the sample grows. This simulation puts it to work with a true effect of 2 and one variable that influences both the treatment and the outcome:

```python
import numpy as np
from sklearn.linear_model import LogisticRegression, LinearRegression

np.random.seed(42)
n = 500

# Confounder
X = np.random.normal(0, 1, (n, 1))
# Treatment (correlated with X — selection bias)
T = (X[:, 0] + np.random.normal(0, 1, n) > 0).astype(int)
# Outcome (true treatment effect = 2.0)
Y = 2.0 * T + 1.5 * X[:, 0] + np.random.normal(0, 1, n)

# Naive difference-in-means (biased)
naive_ate = Y[T == 1].mean() - Y[T == 0].mean()

# Propensity model
ps_model = LogisticRegression().fit(X, T)
ps = ps_model.predict_proba(X)[:, 1]

# Outcome models
mu1 = LinearRegression().fit(X[T == 1], Y[T == 1]).predict(X)
mu0 = LinearRegression().fit(X[T == 0], Y[T == 0]).predict(X)

# Doubly Robust ATE
dr_ate = np.mean(T * (Y - mu1) / ps + mu1) - np.mean((1 - T) * (Y - mu0) / (1 - ps) + mu0)

print(f"True ATE:         2.00")
print(f"Naive estimate:   {naive_ate:.3f}  ← biased by selection")
print(f"Doubly Robust:    {dr_ate:.3f}  ← near-unbiased")
```

```
True ATE:         2.00
Naive estimate:   3.604  ← biased by selection
Doubly Robust:    1.979  ← near-unbiased
```

Comparing means gives 3.604, almost double the true effect, because units with high $X$ receive the treatment more often and also have a higher outcome. The doubly robust estimate is 1.979, and it gets there with one of its two models slightly wrong. Within each group, the average outcome does follow a straight line in $X$, as the regressions assume, but the true probability of treatment follows a cumulative normal curve and the code fits a logistic one. One run could be luck, so the same code was repeated with seeds 0 to 999. The doubly robust estimate averages 2.00, with a standard deviation of 0.12, and the naive comparison stays around 3.69. That's one invented case, and we know the confounder and measure it in all of them, which with real data is precisely what you can't take for granted.

## This dataset can't say whether the newspaper ads work {#before-you-cut-the-ads-everywhere-cut-them-in-some-markets-at-random}

The 55 units from the opening were mostly radio's. With the other two channels in the model the coefficient is −0.001, and its interval, from −0.013 to 0.011, doesn't settle the sign. In the simulation the adjustment did find the effect: 2.00 on average over a thousand runs, where comparing means stayed around 3.69. It found it because we knew the confounder and had measured it. Advertising doesn't say how the budgets were set, so nobody can promise the same there.

If all you need is to estimate what a market will sell when its budget is set the usual way, predicting well is enough, and the polynomial does it better than the straight-line model. To find out what the ads do, the manager has a cleaner way out: pick at random the markets where the newspaper budget gets cut, and compare their sales with the rest. The draw gives you the independence that the observed data can't promise. If one market's newspapers aren't read in another, the difference between the two averages estimates the effect of the cut with no list of controls to defend, and the manager can set the lost sales, if there are any, against the money saved. While the test runs, some markets will keep paying for ads that may be doing nothing, and others will lose ads that may have been working.

Where nobody will allow a draw, someone who knows the business has to defend the list of what moves both the budget and the sales, and there have to be similar markets at both levels of spending. Only then is Double Lasso or a doubly robust estimate worth using, and neither one will warn you if something is missing.

## References

- James, G., Witten, D., Hastie, T., Tibshirani, R., & Taylor, J. (2023). *An Introduction to Statistical Learning with Applications in Python*. Springer.
- Rubin, D. B. (1974). Estimating causal effects of treatments in randomized and nonrandomized studies. *Journal of Educational Psychology*, 66(5), 688–701.
- Pearl, J. (2009). *Causality: Models, Reasoning, and Inference* (2nd ed.). Cambridge University Press.
- Pearl, J., Glymour, M., & Jewell, N. P. (2016). *Causal Inference in Statistics: A Primer*. Wiley.
- Belloni, A., Chernozhukov, V., & Hansen, C. (2014). High-dimensional methods and inference on structural and treatment effects. *Journal of Economic Perspectives*, 28(2), 29–50.
- Riascos, Á. J. (2026). *Econometría y Aprendizaje Estadístico: Identificación Causal y Métodos de Alta Dimensión*. Lecture notes.

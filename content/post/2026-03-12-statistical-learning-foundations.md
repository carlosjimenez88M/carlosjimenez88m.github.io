---
math: true
author: Carlos Daniel Jiménez
date: 2026-03-12
lastmod: 2027-01-01
title: "Asking for More Data When the Petals Are What's Missing"
draft: false
description: "Predicting diabetes progression from BMI with a straight line, only 0.6% of the test error was the part that more data can shrink."
categories: ["Statistical Learning"]
tags: ["statistical-learning", "bias-variance", "knn", "linear-regression", "islp", "sklearn", "stratified-sampling"]
series:
  - Statistical Learning
  - Machine Learning
images: ["/img/social/statistical-learning.png"]
socialImageAlt: "Asking for More Data When the Petals Are What's Missing"
readerGuide:
  summary: "With a fixed model, collecting more data only shrinks one part of the error. No curve beat a straight line at predicting how diabetes progresses from BMI; Advertising needed a more flexible model, and Iris needed the petals measured too. The walkthrough follows Chapter 2 of ISLP, with formulas and code."
  scope: "A teaching essay built on small, well-known datasets. Some results change with the random seed, and the KNN errors are slightly optimistic because they come from the same folds used to choose K."
---

To predict how diabetes progresses from body mass index (BMI), the first experiment tries fifteen models, from a straight line up to a degree-15 polynomial. The straight line wins. And only 0.6% of its test error is variance, the part that goes down when you collect more data. The other 99.4% would barely move with many more patients.

What is that 99.4% made of? Would another model fix it, or other variables, or nothing at all? The question comes from Chapter 2 of *An Introduction to Statistical Learning with Applications in Python* (ISLP), by Gareth James, Daniela Witten, Trevor Hastie, Robert Tibshirani, and Jonathan Taylor. Here we put it to three datasets, and each one gives a different answer.

## More data shrinks only part of the error

We observe a response $Y$ and some predictors $X$, and we assume they're connected by a function we don't know:

$$Y = f(X) + \varepsilon$$

The function $f$ is fixed, and the error $\varepsilon$ is random and independent of $X$, with mean zero and variance $\sigma^2$. Statistical learning is the job of estimating $f$ from the data at hand. If we hold the estimate $\hat{f}$ and the point $X$ fixed, the expected error has two parts:

$$E[(Y - \hat{f}(X))^2] = \underbrace{[f(X) - \hat{f}(X)]^2}_{\text{Reducible}} + \underbrace{\text{Var}(\varepsilon)}_{\text{Irreducible}}$$

The first can shrink, in principle, with a better model or more data. The second is a floor: even someone who knew $f$ couldn't predict any better. But $\varepsilon$ holds more than chance: everything that affects $Y$ and that we didn't measure is in there too, so the floor belongs to *these* variables, and it can drop the day we measure others.

On top of that, a different training sample would have produced a different $\hat{f}$. To account for that we average over many samples of the same size, and at a test point $x_0$, with $y_0 = f(x_0) + \varepsilon_0$, the error splits in three:

$$E\left[(y_0 - \hat{f}(x_0))^2\right] = \underbrace{\text{Var}\left(\hat{f}(x_0)\right)}_{\text{Variance}} + \underbrace{\left[\text{Bias}\left(\hat{f}(x_0)\right)\right]^2}_{\text{Bias}^2} + \underbrace{\text{Var}(\varepsilon)}_{\text{Irreducible}}$$

**Bias**, $E[\hat{f}(x_0)] - f(x_0)$, is how far off the average prediction is, and **variance** is how much the prediction moves from one sample to the next.

The derivation is short. Write $\hat{f}$ for $\hat{f}(x_0)$ and $f$ for $f(x_0)$, and let $\bar{f}$ be the average $E[\hat{f}]$. The noise at the new point has nothing to do with the estimate, so the cross term vanishes:

$$E\left[(y_0 - \hat{f})^2\right] = E\left[(f + \varepsilon - \hat{f})^2\right]$$
$$= E\left[(f - \hat{f})^2\right] + 2E\left[\varepsilon(f - \hat{f})\right] + E[\varepsilon^2]$$
$$= E\left[(f - \hat{f})^2\right] + \sigma^2 \quad \text{(since } \varepsilon \perp \hat{f}\text{)}$$

Then add and subtract $\bar{f}$, and the cross term vanishes again:

$$E\left[(f - \hat{f})^2\right] = E\left[(f - \bar{f} + \bar{f} - \hat{f})^2\right] = (f - \bar{f})^2 + E\left[(\hat{f} - \bar{f})^2\right]$$
$$= \text{Bias}^2 + \text{Var}(\hat{f})$$

A rigid model tends to have high bias and low variance: it misses in the same direction every time. A flexible one can be right on average and still change so much from sample to sample that you shouldn't trust the one you happened to get. The best model is the one that minimizes the sum. With finite, noisy data, nobody can promise zero for both without already knowing $f$.

As long as the model stays the same, what more data mostly buys you is lower variance. The trouble is that when we evaluate a model, the sum is all we see.

## With BMI alone, the straight line wins

The first experiment uses scikit-learn's diabetes dataset with a single variable, BMI. It sets aside 30% of the data for testing and trains each polynomial 100 times, each time on a different bootstrap resample of the rest: a sample of the same size drawn with replacement, so some patients repeat and others are left out. That shows how much the predictions change when the data do. (The code also adds a tiny penalty on large coefficients, only so that the high degrees can be computed.)

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split

np.random.seed(42)

# Use first feature only for clean 1D visualization
diabetes = load_diabetes()
X_raw = diabetes.data[:, 2].reshape(-1, 1)  # BMI index
y_raw = diabetes.target

# True test set (fixed)
X_train, X_test, y_train, y_test = train_test_split(
    X_raw, y_raw, test_size=0.3, random_state=42
)

degrees = range(1, 16)
n_bootstrap = 100  # Number of bootstrap training sets

bias2_list, var_list, mse_list = [], [], []

for deg in degrees:
    predictions = np.zeros((n_bootstrap, len(X_test)))

    for b in range(n_bootstrap):
        # Bootstrap resample of training data
        idx = np.random.choice(len(X_train), len(X_train), replace=True)
        X_b, y_b = X_train[idx], y_train[idx]

        pipe = Pipeline([
            ("poly", PolynomialFeatures(degree=deg)),
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=1e-3))  # tiny regularization for numerical stability
        ])
        pipe.fit(X_b, y_b)
        predictions[b, :] = pipe.predict(X_test)

    mean_pred = predictions.mean(axis=0)
    bias2 = np.mean((mean_pred - y_test) ** 2)
    var = np.mean(predictions.var(axis=0))
    mse = np.mean((predictions - y_test[np.newaxis, :]) ** 2)

    bias2_list.append(bias2)
    var_list.append(var)
    mse_list.append(mse)

# Plot
fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(degrees, bias2_list, 'b-o', label='Bias²', linewidth=2)
ax.plot(degrees, var_list, 'r-s', label='Variance', linewidth=2)
ax.plot(degrees, mse_list, 'k-^', label='Total MSE (≈ Bias² + Var)', linewidth=2, linestyle='--')
ax.axhline(y=min(mse_list), color='gray', linestyle=':', alpha=0.7, label='Optimal MSE')

ax.set_xlabel('Polynomial Degree (Model Complexity)', fontsize=13)
ax.set_ylabel('Error (Bootstrap Estimate)', fontsize=13)
ax.set_title('Bias-Variance Decomposition: Diabetes Dataset', fontsize=14)
ax.legend(fontsize=11)
ax.set_yscale('log')
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('bias_variance_tradeoff.png', dpi=150, bbox_inches='tight')
plt.show()

# Print optimal degree
opt_deg = degrees[np.argmin(mse_list)]
print(f"Optimal polynomial degree: {opt_deg}")
print(f"Min test MSE: {min(mse_list):.2f}")
print(f"At degree {opt_deg}: Bias²={bias2_list[opt_deg-1]:.2f}, Var={var_list[opt_deg-1]:.2f}")
```

```
Optimal polynomial degree: 1
Min test MSE: 3904.16
At degree 1: Bias²=3881.74, Var=22.42
```

{{< figure src="/img/statistical-learning/error-by-degree-en.png" class="wide" alt="Test error by polynomial degree on the diabetes dataset, on a log scale: the minimum is at degree 1, and from degree 7 on, variance outweighs the Bias² term." caption="Test error by polynomial degree. This figure and the ones that follow redraw the results of the code with larger text." >}}

The lowest mean squared error (MSE) on the test data, 3,904.16, belongs to the straight line. Only 22.42 of that is variance: a straight line only has two numbers to learn and comes out almost the same on any resample, so training it on more data would barely improve the result.

And the other 3,881.74? The code calls it Bias², but look at what it compares: the mean prediction against `y_test`, which contains noise. With real data we never observe $f(x_0)$, so that number holds squared bias and irreducible error together, and this experiment can't pull them apart.

What it does show is that bending the curve further doesn't help. The extra degrees bring in variance without removing enough bias to make up for it. The famous U-shaped error curve is the classical pattern, not a law every dataset must obey, and it doesn't show up here. The reasonable next step is to look for information outside BMI: the dataset has nine other variables, left out so that all this could be drawn in one dimension.

## The same curve is reliable in the middle and not at the edge

An average over all the patients hides where the curve is moving. The next block draws the resamples on top of one another, for degrees 1, 5, and 12, and computes the variance at each value of BMI. This time it resamples all 442 observations:

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

np.random.seed(42)

diabetes = load_diabetes()
X_raw = diabetes.data[:, 2].reshape(-1, 1)  # BMI feature
y_raw = diabetes.target

n_bootstrap = 30
degrees = [1, 5, 12]
x_range = np.linspace(X_raw.min(), X_raw.max(), 300).reshape(-1, 1)

fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=False)

for ax, deg in zip(axes, degrees):
    boot_preds = []
    for _ in range(n_bootstrap):
        idx = np.random.choice(len(X_raw), len(X_raw), replace=True)
        X_b, y_b = X_raw[idx], y_raw[idx]
        pipe = Pipeline([
            ("poly", PolynomialFeatures(degree=deg)),
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=1e-3))
        ])
        pipe.fit(X_b, y_b)
        boot_preds.append(pipe.predict(x_range))
    boot_preds = np.array(boot_preds)

    for curve in boot_preds:
        ax.plot(x_range, curve, alpha=0.2, color='steelblue', linewidth=0.8)
    ax.plot(x_range, boot_preds.mean(axis=0), color='navy', linewidth=2,
            label='Mean prediction')
    ax.scatter(X_raw, y_raw, alpha=0.2, color='gray', s=10)
    ax.set_title(f'Degree {deg}', fontsize=13)
    ax.set_xlabel('BMI (standardized)', fontsize=11)
    ax.set_ylim(-100, 400)
    ax.grid(True, alpha=0.3)

axes[0].set_ylabel('Diabetes Progression', fontsize=11)
fig.suptitle('Spaghetti Plot: Each Curve = One Bootstrap Training Set', fontsize=14)
plt.tight_layout()
plt.savefig('spaghetti_variance.png', dpi=150, bbox_inches='tight')
plt.show()

# Point-wise variance across input space
fig, ax = plt.subplots(figsize=(10, 5))

colors_pw = {'1': 'steelblue', '5': 'darkorange', '12': 'crimson'}
for deg in degrees:
    boot_preds = []
    for _ in range(100):
        idx = np.random.choice(len(X_raw), len(X_raw), replace=True)
        X_b, y_b = X_raw[idx], y_raw[idx]
        pipe = Pipeline([
            ("poly", PolynomialFeatures(degree=deg)),
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=1e-3))
        ])
        pipe.fit(X_b, y_b)
        boot_preds.append(pipe.predict(x_range))
    pw_var = np.array(boot_preds).var(axis=0)
    ax.plot(x_range.ravel(), pw_var, label=f'Degree {deg}',
            color=colors_pw[str(deg)], linewidth=2)
    center, spread = X_raw.mean(), X_raw.std()
    at = [pw_var[np.abs(x_range.ravel() - p).argmin()]
          for p in (center, center - 2 * spread, center + 2 * spread, X_raw.max())]
    print(f"Degree {deg:2d}: center={at[0]:.1f}, -2σ={at[1]:.1f}, "
          f"+2σ={at[2]:.1f}, max={at[3]:.3g}")

# Data density shadow
ax2 = ax.twinx()
ax2.hist(X_raw.ravel(), bins=30, alpha=0.15, color='gray', density=True)
ax2.set_ylabel('Training data density', fontsize=10, color='gray')
ax2.tick_params(axis='y', colors='gray')

ax.set_xlabel('BMI (standardized)', fontsize=12)
ax.set_ylabel('Point-wise Var($\\hat{f}(x_0)$)', fontsize=12)
ax.set_yscale('log')
ax.set_title('Variance is Heteroskedastic: Highest at Sparse Extremes', fontsize=13)
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('pointwise_variance.png', dpi=150, bbox_inches='tight')
plt.show()
```

```
Degree  1: center=7.9, -2σ=24.4, +2σ=42.7, max=108
Degree  5: center=25.1, -2σ=204.7, +2σ=91.3, max=1.01e+04
Degree 12: center=39.5, -2σ=178.0, +2σ=144.8, max=1.46e+09
```

{{< figure src="/img/statistical-learning/resampled-curves-en.png" class="wide" alt="Curves from 30 bootstrap resamples at degrees 1, 5, and 12: the straight lines nearly coincide, and the degree-12 curves scatter at the right edge." caption="Each blue curve comes from a different resample of the patients; the orange one is their mean." >}}

{{< figure src="/img/statistical-learning/variance-by-bmi-en.png" class="wide" alt="Variance of the prediction at each value of BMI, on a log scale, above a histogram of the patients: all three curves rise toward the edges, and the degree-12 one shoots up on the right, where few patients remain." caption="How much the prediction moves at each BMI, over 100 resamples. Below, how many patients there are at each value." >}}

At degree 1 the lines nearly cover one another. At degree 12 the curves run together through the middle and fly apart at the right edge. At ±2σ from the mean, that polynomial's variance is about 4 times what it is at the center. At the highest BMI it's millions of times larger, because there the curve is hanging from a handful of points. Even the straight line, the stable one, goes from 7.9 at the center to 108 at that edge.

The average MSE gives no warning of any of this. If the model is going to be used on people at the edge of the training data, that's where you have to look at the error.

## <span id="in-advertising-most-of-the-floor-was-bias"></span>In Advertising, most of the remaining error was bias

The second dataset, Advertising, has 200 markets with their TV, radio, and newspaper advertising budgets, in thousands of dollars, and their sales, in thousands of units. A linear model commits to a shape before it sees the data:

$$f(X) = \beta_0 + \beta_1 X_1 + \beta_2 X_2 + \cdots + \beta_p X_p$$

That commitment has a huge advantage, because instead of a whole function you only have to estimate a few numbers, the parameters. The risk is that the true $f$ doesn't have that shape. Non-parametric models avoid that risk and take on another: since they assume less, they need more data, and they more easily end up learning the noise in the sample, which is **overfitting**.

Training error won't reveal it. In a least squares regression it never goes up when you add terms, and a degree-200 polynomial can pass exactly through 200 points and be catastrophically wrong about the next one. You have to set it beside the test error and watch what both do as the sample grows. The code measures it with cross-validation: it splits the markets into five parts, called folds, and each one takes a turn as the test data.

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.model_selection import learning_curve

url = "https://www.statlearning.com/s/Advertising.csv"
ads = pd.read_csv(url, index_col=0)

X = ads[["TV", "radio", "newspaper"]].values
y = ads["sales"].values

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

for ax, deg, title in zip(
    axes,
    [1, 3],
    ['Linear (degree=1)', 'Polynomial (degree=3)']
):
    pipe = Pipeline([
        ("poly", PolynomialFeatures(degree=deg, include_bias=False)),
        ("lr", LinearRegression())
    ])

    train_sizes, train_scores, test_scores = learning_curve(
        pipe, X, y,
        train_sizes=np.linspace(0.1, 1.0, 15),
        cv=5,
        scoring='neg_mean_squared_error',
        n_jobs=-1
    )

    train_mse = -train_scores.mean(axis=1)
    test_mse = -test_scores.mean(axis=1)
    test_std = test_scores.std(axis=1)

    ax.plot(train_sizes, train_mse, 'b-o', label='Train MSE', linewidth=2)
    ax.plot(train_sizes, test_mse, 'r-s', label='CV Test MSE', linewidth=2)
    ax.fill_between(train_sizes,
                    test_mse - test_std,
                    test_mse + test_std,
                    alpha=0.15, color='red')
    ax.set_title(title, fontsize=13)
    ax.set_xlabel('Training Set Size', fontsize=11)
    ax.set_ylabel('MSE', fontsize=11)
    ax.legend()
    ax.grid(True, alpha=0.3)

plt.suptitle('Learning Curves: Advertising Dataset', fontsize=14, y=1.02)
plt.tight_layout()
plt.savefig('learning_curves.png', dpi=150, bbox_inches='tight')
plt.show()
```

{{< figure src="/img/statistical-learning/learning-curves-en.png" class="wide" alt="Learning curves on Advertising, on a log scale: the linear model levels off near an MSE of 3, and the degree-3 polynomial starts above 200 and drops below 1." caption="Mean error over the five folds. Both panels use the same scale, and each step up the axis multiplies the error by ten." >}}

With 160 markets, the linear model has an MSE of 2.75 in training and 3.07 in testing, and test MSE has barely moved since 36. Paying for more data would be a poor investment. The degree-3 polynomial takes another path: with 16 markets its test MSE is 208, and with 160 it's down to 0.74, against 0.58 in training. The distance between the two curves comes mostly from variance, which is why more data closes it. The height at which they flatten out is bias plus noise.

On the same folds, test error falls from 3.07 to 0.74. The noise is the same for both models, and a cubic varies more from sample to sample than a linear model, not less, so the improvement has to come from less bias. By this estimate, that bias was at least 2.33 of the 3.07, about three quarters of what the linear model got wrong. With only a few markets the polynomial needed data, while no number of markets was going to give the linear model the shape it lacked.

## In Iris, the petals were missing

Classification has a floor too. If we knew the probability of each class at $x_0$, the best possible rule would be to pick the most likely one:

$$\hat{Y}(x_0) = \arg\max_j\; Pr(Y = j \mid X = x_0)$$

That's the **Bayes classifier**, and on average nothing makes fewer mistakes. Its error rate is

$$\text{Bayes error rate} = 1 - E_{X}\left[\max_j Pr(Y = j \mid X)\right]$$

That's what remains when the classes overlap in the variables we measured. With real data you can't compute it, because you'd have to know those probabilities, so every classifier approaches it in its own way. Logistic regression assumes the log-odds are linear in the predictors, and that makes its boundary linear; quadratic discriminant analysis (QDA) assumes a quadratic one.

**K-nearest neighbors** (KNN) doesn't even fit parameters. It finds the $K$ training points closest to $x_0$, the neighborhood $\mathcal{N}_0$. To predict a number it averages their responses, and to predict a class it lets them vote:

$$\hat{f}(x_0) = \frac{1}{K} \sum_{x_i \in \mathcal{N}_0} y_i$$

$$\hat{Y}(x_0) = \arg\max_j \frac{1}{K}\sum_{x_i \in \mathcal{N}_0} \mathbf{1}(y_i = j)$$

Its "training" consists of storing the data and doing nothing else. It doesn't assume that $f$ is linear or that $Y$ follows a distribution; it only counts on neighbors being alike. And yet, as $n$ and $K$ grow without limit and $K/n \to 0$, its error approaches the Bayes rate, that of an oracle who knows every one of those probabilities.

With finite data you have to choose $K$. At 1, a single flower decides and the answer can change with every sample: that's variance. At $n$, every flower votes every time and the answer is the same for any flower, whatever its measurements: that's where bias comes from. The code tries values from 1 to 50 on Iris and, so that the result can be drawn, uses only sepal length and sepal width:

```python
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from sklearn.datasets import load_iris
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

iris = load_iris()
# Use only first two features for 2D visualization
X = iris.data[:, :2]
y = iris.target

X_scaled = StandardScaler().fit_transform(X)  # For training error and plots

# Evaluate K values: training vs. cross-validated test error
k_values = range(1, 51)
train_errors, cv_errors = [], []

for k in k_values:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_scaled, y)
    train_err = 1 - knn.score(X_scaled, y)
    # Inside CV, the scaler is fitted on the training folds only
    cv_knn = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k))
    cv_err = 1 - cross_val_score(cv_knn, X, y, cv=5).mean()
    train_errors.append(train_err)
    cv_errors.append(cv_err)

# Plot training vs. test error
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

ax = axes[0]
ax.plot(k_values, train_errors, 'b-', label='Training Error', linewidth=2)
ax.plot(k_values, cv_errors, 'r--', label='CV Test Error', linewidth=2)
ax.axvline(x=k_values[np.argmin(cv_errors)], color='green', linestyle=':', alpha=0.8,
           label=f'Optimal K={k_values[np.argmin(cv_errors)]}')
ax.set_xlabel('K (Number of Neighbors)', fontsize=12)
ax.set_ylabel('Error Rate', fontsize=12)
ax.set_title('KNN: Training vs. Cross-Validated Error — Iris', fontsize=13)
ax.legend()
ax.grid(True, alpha=0.3)

# Decision boundary for K=10
ax2 = axes[1]
x_min, x_max = X_scaled[:, 0].min() - 0.5, X_scaled[:, 0].max() + 0.5
y_min, y_max = X_scaled[:, 1].min() - 0.5, X_scaled[:, 1].max() + 0.5
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200),
                     np.linspace(y_min, y_max, 200))

colors = ['#AADAFF', '#FFAAAA', '#AAFFAA']
cmap_light = ListedColormap(colors)
cmap_bold = ListedColormap(['#1F77B4', '#D62728', '#2CA02C'])

k_plot = 10
knn_plot = KNeighborsClassifier(n_neighbors=k_plot)
knn_plot.fit(X_scaled, y)
Z = knn_plot.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)
ax2.contourf(xx, yy, Z, alpha=0.4, cmap=cmap_light)
scatter = ax2.scatter(X_scaled[:, 0], X_scaled[:, 1], c=y, cmap=cmap_bold,
                      edgecolors='k', s=40)
ax2.set_title(f'Decision Boundary — KNN (K={k_plot})', fontsize=13)
ax2.set_xlabel('Sepal Length (scaled)', fontsize=11)
ax2.set_ylabel('Sepal Width (scaled)', fontsize=11)

plt.tight_layout()
plt.savefig('knn_iris.png', dpi=150, bbox_inches='tight')
plt.show()

opt_k = k_values[np.argmin(cv_errors)]
print(f"Optimal K: {opt_k}")
print(f"Min CV error: {min(cv_errors):.4f}")
print(f"K=1 training error: {train_errors[0]:.4f}")
print(f"K=50 training error: {train_errors[49]:.4f}")
```

```
Optimal K: 29
Min CV error: 0.1867
K=1 training error: 0.0800
K=50 training error: 0.2067
```

{{< figure src="/img/statistical-learning/knn-sepals-en.png" class="wide" alt="Left, KNN error on Iris by K: cross-validation error falls unevenly until K=29. Right, the regions at K=10: one species stands apart and the other two are mixed together." caption="In the colored panel, each color is the species KNN would predict at that point. The points are the 150 flowers, and some cover others." >}}

The best $K$ was 29. Each fold trains on 120 flowers, so the classifier consults about a quarter of them for every prediction. Cross-validation error goes from 28% at $K=1$ to 18.7%. (Don't take the 29 literally: the curve is noisy, and several nearby values are practically tied.)

If it pays to ask that many flowers, the species probably overlap in these two measurements, and there's a more direct sign of it. At $K=1$, training error should be zero, because each flower is its own nearest neighbor. Instead it's 8%: ten pairs of sepal measurements appear in flowers of different species, and not even memorizing them tells those flowers apart.

Do we need another algorithm, or other measurements? The dataset also has petal length and petal width. This repeats the experiment with all four variables:

```python
from sklearn.model_selection import StratifiedKFold

# Re-run KNN with all 4 features and stratified CV
X_full = iris.data  # All 4 features

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_errors_full = []

for k in k_values:
    knn = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k))
    cv_err = 1 - cross_val_score(knn, X_full, y, cv=skf).mean()
    cv_errors_full.append(cv_err)

opt_k_full = k_values[np.argmin(cv_errors_full)]
print(f"4-feature KNN — Optimal K: {opt_k_full}")
print(f"4-feature KNN — Min CV error: {min(cv_errors_full):.4f}")
print(f"2-feature KNN — Min CV error: {min(cv_errors):.4f}")
print(f"Accuracy gain from adding petal features: {min(cv_errors) - min(cv_errors_full):.4f}")
```

```
4-feature KNN — Optimal K: 5
4-feature KNN — Min CV error: 0.0267
2-feature KNN — Min CV error: 0.1867
Accuracy gain from adding petal features: 0.1600
```

Error drops from 18.7% to 2.7%. The algorithm is the same and so are the flowers; almost all of the difference is information that had been left out. (Both experiments use stratified folds, because with a classifier `cv=5` already does that. What the explicit `StratifiedKFold` adds is shuffling with a fixed seed. On identical folds, the gap is 15.3 points without shuffling and 18 with it. And both errors are slightly optimistic, because $K$ was chosen on the same folds where its error is reported.)

That's no reason to add just any variable. Suppose the data are spread out uniformly over a cube with sides of length 1, in $p$ dimensions. For a smaller cube around $x_0$ to capture a fraction $q$ of them, its side $r$ has to be about

$$r \sim q^{1/p}$$

With $p = 10$ and $q = 0.01$, that gives $r \approx 0.63$: to gather 1% of the data you have to reach across more than half the range of each variable. At that distance they're hardly neighbors. This is the **curse of dimensionality**, and because of it the amount of data KNN needs grows exponentially with $p$. The two petal measurements made up for that cost because they help tell the species apart.

## A single split can't tell 2.10 from 2.05

All of these comparisons rest on an MSE or an error rate, and that number has variance too: it changes depending on which data landed in the test set. To see by how much, the next experiment splits Advertising 200 times, with 40 test markets, and records the linear model's MSE each time. It does this at random and also with stratification, keeping the proportion of sales quartiles the same on both sides.

Stratifying is a classic survey technique. If the population is divided into $H$ strata with weights $W_h = N_h / N$, you estimate the mean with

$$\bar{y}_{st} = \sum_{h=1}^H W_h \bar{y}_h$$

and its variance is

$$\text{Var}(\bar{y}_{st}) = \sum_{h=1}^H \frac{W_h^2 \, S_h^2}{n_h}$$

With a simple random sample it would be $S^2/n$. If each stratum contributes data in proportion to its size, stratifying wins when, on average, the strata are more homogeneous inside than the population as a whole. (When the strata only become known after the split, you can reweight the metric by their proportions, which is called post-stratification.)

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

np.random.seed(0)

url = "https://www.statlearning.com/s/Advertising.csv"
ads = pd.read_csv(url, index_col=0)

X = ads[["TV", "radio", "newspaper"]].values
y = ads["sales"].values

# Stratify by Sales quartile (4 strata)
sales_quartile = pd.qcut(y, q=4, labels=False)

n_reps = 200
mse_random, mse_stratified = [], []

for _ in range(n_reps):
    # Simple random split
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=40)
    lr = LinearRegression().fit(X_tr, y_tr)
    mse_random.append(mean_squared_error(y_te, lr.predict(X_te)))

    # Stratified split (preserve quartile proportions)
    X_tr_s, X_te_s, y_tr_s, y_te_s = train_test_split(
        X, y, test_size=40, stratify=sales_quartile
    )
    lr_s = LinearRegression().fit(X_tr_s, y_tr_s)
    mse_stratified.append(mean_squared_error(y_te_s, lr_s.predict(X_te_s)))

fig, ax = plt.subplots(figsize=(9, 5))
ax.hist(mse_random, bins=30, alpha=0.6, color='steelblue', label='Random split')
ax.hist(mse_stratified, bins=30, alpha=0.6, color='darkorange', label='Stratified split')
ax.axvline(np.mean(mse_random), color='steelblue', linestyle='--', linewidth=1.5,
           label=f'Random mean={np.mean(mse_random):.2f}, σ={np.std(mse_random):.2f}')
ax.axvline(np.mean(mse_stratified), color='darkorange', linestyle='--', linewidth=1.5,
           label=f'Stratified mean={np.mean(mse_stratified):.2f}, σ={np.std(mse_stratified):.2f}')
ax.set_xlabel('Test MSE', fontsize=12)
ax.set_ylabel('Frequency', fontsize=12)
ax.set_title('Evaluation Variance: Random vs. Stratified Train/Test Split\n(200 repetitions, n=40 test)', fontsize=13)
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('stratified_split_mse.png', dpi=150, bbox_inches='tight')
plt.show()

print(f"Random split:     mean MSE={np.mean(mse_random):.3f}, σ={np.std(mse_random):.3f}")
print(f"Stratified split: mean MSE={np.mean(mse_stratified):.3f}, σ={np.std(mse_stratified):.3f}")
print(f"Reduction in σ: {(1 - np.std(mse_stratified)/np.std(mse_random))*100:.1f}%")
```

```
Random split:     mean MSE=3.013, σ=1.065
Stratified split: mean MSE=2.957, σ=0.940
Reduction in σ: 11.8%
```

With seed 0, the standard deviation of the MSE goes from 1.065 down to 0.940. With others, the same code gives this:

| Seed | σ random | σ stratified | Change in σ |
|---:|---:|---:|---:|
| 0 | 1.065 | 0.940 | −11.8% |
| 1 | 1.033 | 0.932 | −9.8% |
| 2 | 1.148 | 0.856 | −25.4% |
| 3 | 0.957 | 0.832 | −13.1% |
| 4 | 0.875 | 1.024 | +17.0% |

{{< figure src="/img/statistical-learning/split-mse-en.png" class="wide" alt="Histogram of test MSE over 200 splits of Advertising: the random and the stratified ones overlap almost completely." caption="Test error of the same linear model on 200 random and 200 stratified splits, with seed 0." >}}

Stratifying reduced σ with four of the five seeds and increased it with the other. The strata were built from sales, but the MSE averages squared errors, and knowing which sales quartile a market is in says only a little about how far off the model is there. Proportional stratification introduces practically no bias, so there's little to lose, even when there's little to gain.

What matters is that σ is around 1 either way. If model A scores 2.10 and model B scores 2.05 on a single split, that 0.05 says nothing. What helps is testing both on the *same* splits, many times, and looking at the paired differences. The drop from 3.07 to 0.74 in the learning curves came from the same five folds, and it's far larger.

## Every model is a bet the data won't make for you

Linear regression bets on a shape. KNN bets on the neighbors. Ridge and LASSO, two linear regressions that penalize large coefficients, bet on those coefficients being small or on many of them being zero. In every case you're saying in advance what you think $f$ looks like; Bayesian statistics writes that down as a prior, and frequentist methods leave it implicit.

In ridge, which minimizes $\|Y - X\beta\|^2 + \lambda\|\beta\|^2$, the bet comes with a dial: at $\lambda = 0$ you're back to ordinary least squares, and as $\lambda \to \infty$ the coefficients shrink to zero, almost all the variance goes away, and what's left is bias and noise. To pick $\lambda$ you use cross-validation: you try several values and keep the one with the lowest error on data left out of the fit. In a neural network, training time works as another dial. Training error usually keeps falling, so you watch the error on a validation set and stop when it no longer improves, which accepts a little more bias in exchange for less variance. Validation helps you choose, but only among the bets you brought to the table.

This is Hume's problem of induction. No finite set of black ravens lets you deduce that all ravens are black; you have to assume the world is regular, and the ravens don't supply that assumption. It's a *necessary prejudice*, because without one there's no learning from finite data. What the decomposition adds is the consequences: if the assumption is wrong you get bias, and if you refuse to make one you get variance. The *no free lunch* theorem says it about algorithms: averaged over all possible worlds, no algorithm outperforms any other. When one of them wins, its bet suited the problem it was given.

The same thing happens outside regression. In [the essay on a Beatles album and a Pink Floyd album](/post/2026-02-10-attention-windows-beatles-floyd/), the one with the longer runs of similar lines changes when repeated lines are counted only once. The lyrics don't say whether a refrain should count; I had to.

And what does it cost to bet on something more flexible? PAC theory (Valiant, 1984) puts the price in data. The flexibility of a hypothesis class $\mathcal{H}$ is measured by its **VC dimension**, which sums up its capacity to fit arbitrary labels. If some hypothesis in the class makes no errors, and you keep one that gets every training example right, then for that one to be off by at most $\varepsilon$ with probability at least $1 - \delta$, a sample of this order is enough (here $\varepsilon$ is the error you'll tolerate, not the noise from before):

$$n = O\!\left(\frac{1}{\varepsilon}\left(\text{VC}(\mathcal{H}) \ln\frac{1}{\varepsilon} + \ln\frac{1}{\delta}\right)\right)$$

The requirement grows roughly in proportion to the VC dimension. When no hypothesis is perfect, which is the usual situation, $\varepsilon$ is how far you can end up above the best hypothesis in the class, and the dependence worsens from $1/\varepsilon$ to $1/\varepsilon^2$. These are worst-case bounds, and neural networks with far more parameters than examples generalize a good deal better than they suggest. Belkin and his coauthors (2019) describe how error can start falling again past the point where the model memorizes the sample, the *double descent*. Why it happens is still being studied.

## Each dataset was missing something different {#before-you-ask-for-more-data-find-out-which-error-you-have}

In Advertising, what was missing was the shape. On the same 200 markets, going from a linear model to a cubic took test error from 3.07 to 0.74. In Iris it was the petals: with them, KNN's error went from 18.7% to 2.7%. More rows of the same would have done little for the straight line on BMI or for the linear model on Advertising. The model that did need them was the cubic, whose error with 16 markets was 208.

None of that shows in a single score. It took the learning curves, and a second model tried on the same splits. Picture a hospital that's offered a model to predict which ICU patients will deteriorate in the next six hours, and it's right 89% of the time on data it wasn't trained on. That 89% doesn't say whether a bigger sample would improve it, or a more flexible model, or a measurement nobody has taken. It doesn't say how the model does on the patients at the edges, where even the straight line on BMI moved most. And if the question is what would happen if you changed a treatment, no test error can answer it: [you need an experiment, or assumptions](/post/2026-12-29-what-happens-if-you-intervene/) that someone at the hospital is willing to defend.

With BMI we still don't know what's missing. Of the 3,904.16, only 22.42 is variance, and this experiment can't say how much of the rest is bias and how much is noise. I'd go on with the nine variables that were left out, and with the next chapters of ISLP: linear regression (3), classification (4), resampling (5), and regularization (6). If the error drops when those variables go in, part of that remainder came from looking at BMI alone.

## References

- James, G., Witten, D., Hastie, T., Tibshirani, R., & Taylor, J. (2023). *An Introduction to Statistical Learning with Applications in Python*. Springer.
- Valiant, L. G. (1984). A theory of the learnable. *Communications of the ACM*, 27(11), 1134–1142.
- Geman, S., Bienenstock, E., & Doursat, R. (1992). Neural networks and the bias/variance dilemma. *Neural Computation*, 4(1), 1–58.
- Hume, D. (1748). *An Enquiry Concerning Human Understanding*. Oxford University Press.
- Belkin, M., Hsu, D., Ma, S., & Mandal, S. (2019). Reconciling modern machine-learning practice and the classical bias–variance trade-off. *PNAS*, 116(32), 15849–15854.

"""Redraw the six figures of the statistical learning essay.

Same data, seeds and models as the code printed in the essay. What changes is
the drawing: text in the language of each version, and a taller one for phones.
The asserts compare each result with the number published in the essay.

Usage: python3 figures_2027.py [path to Advertising.csv]
Writes static/img/statistical-learning/{name}-{en,es}{,-mobile}.png
"""
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes, load_iris
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import cross_val_score, learning_curve, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

OUT = Path(__file__).resolve().parents[2] / "static/img/statistical-learning"
ADS = sys.argv[1] if len(sys.argv) > 1 else "https://www.statlearning.com/s/Advertising.csv"
BLUE, ORANGE, INK, MUTED, GRID = "#23618b", "#c5652b", "#243745", "#5d6b75", "#e7edf1"
GREEN = "#3f7d5a"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 12, "text.color": INK,
    "axes.labelcolor": INK, "axes.labelsize": 12, "axes.titlesize": 13,
    "axes.titleweight": "bold", "axes.titlelocation": "left",
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 11.5, "ytick.labelsize": 11.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#cad4da",
    "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True,
    "legend.frameon": False, "legend.fontsize": 11.5, "savefig.facecolor": "white",
})


def poly(degree):
    return make_pipeline(PolynomialFeatures(degree), StandardScaler(), Ridge(alpha=1e-3))


# 1. Error by polynomial degree
diabetes = load_diabetes()
bmi, progression = diabetes.data[:, 2].reshape(-1, 1), diabetes.target
np.random.seed(42)
X_tr, X_te, y_tr, y_te = train_test_split(bmi, progression, test_size=.3, random_state=42)
degrees, bias2, variance, mse = range(1, 16), [], [], []
for d in degrees:
    p = np.zeros((100, len(X_te)))
    for b in range(100):
        i = np.random.choice(len(X_tr), len(X_tr), replace=True)
        p[b] = poly(d).fit(X_tr[i], y_tr[i]).predict(X_te)
    bias2.append(np.mean((p.mean(0) - y_te) ** 2))
    variance.append(np.mean(p.var(0)))
    mse.append(np.mean((p - y_te) ** 2))
assert np.argmin(mse) == 0 and round(mse[0], 2) == 3904.16 and round(variance[0], 2) == 22.42

# 2 and 3. Resampled curves and the variance at each BMI
np.random.seed(42)
grid = np.linspace(bmi.min(), bmi.max(), 300).reshape(-1, 1)


def resampled(degree, n):
    out = []
    for _ in range(n):
        i = np.random.choice(len(bmi), len(bmi), replace=True)
        out.append(poly(degree).fit(bmi[i], progression[i]).predict(grid))
    return np.array(out)


curves = {d: resampled(d, 30) for d in (1, 5, 12)}
pointwise = {d: resampled(d, 100).var(0) for d in (1, 5, 12)}
assert round(pointwise[1][-1]) == 108 and f"{pointwise[12][-1]:.3g}" == "1.46e+09"

# 4. Learning curves
ads = pd.read_csv(ADS, index_col=0)
channels, sales = ads[["TV", "radio", "newspaper"]].values, ads["sales"].values
learning = {}
for d in (1, 3):
    model = make_pipeline(PolynomialFeatures(d, include_bias=False), LinearRegression())
    n, train, test = learning_curve(model, channels, sales, train_sizes=np.linspace(.1, 1, 15),
                                    cv=5, scoring="neg_mean_squared_error")
    learning[d] = n, -train.mean(1), -test.mean(1)
assert round(learning[1][2][-1], 2) == 3.07 and round(learning[3][2][-1], 2) == .74

# 5. KNN on the two sepal measurements
iris = load_iris()
sepal, species = iris.data[:, :2], iris.target
scaled = StandardScaler().fit_transform(sepal)
ks = np.arange(1, 51)
knn_train = [1 - KNeighborsClassifier(k).fit(scaled, species).score(scaled, species) for k in ks]
knn_cv = [1 - cross_val_score(make_pipeline(StandardScaler(), KNeighborsClassifier(k)),
                              sepal, species, cv=5).mean() for k in ks]
assert ks[np.argmin(knn_cv)] == 29 and round(min(knn_cv), 4) == .1867

# 6. 200 random and 200 stratified splits
np.random.seed(0)
quartile = pd.qcut(sales, q=4, labels=False)
split_mse = {"random": [], "stratified": []}
for _ in range(200):
    for kind, strata in (("random", None), ("stratified", quartile)):
        a, b, ya, yb = train_test_split(channels, sales, test_size=40, stratify=strata)
        split_mse[kind].append(mean_squared_error(yb, LinearRegression().fit(a, ya).predict(b)))
assert round(np.std(split_mse["random"]), 3) == 1.065 and round(np.std(split_mse["stratified"]), 3) == .94


def draw(lang, mobile):
    def t(en, es):
        return es if lang == "es" else en

    def num(value, digits):
        s = f"{value:,.{digits}f}"
        return s.translate(str.maketrans(",.", ".,")) if lang == "es" else s

    comma = FuncFormatter(lambda v, _: f"{v:.2f}".replace("-", "−").replace(".", "," if lang == "es" else "."))
    percent = FuncFormatter(lambda v, _: f"{v*100:.0f}" + ("\u202f%" if lang == "es" else "%"))

    def save(fig, name):
        OUT.mkdir(parents=True, exist_ok=True)
        fig.savefig(OUT / f"{name}-{lang}{'-mobile' if mobile else ''}.png",
                    dpi=170, bbox_inches="tight", pad_inches=.12)
        plt.close(fig)

    def panels(count, wide, tall):
        return plt.subplots(*((count, 1) if mobile else (1, count)),
                            figsize=tall if mobile else wide, layout="constrained")

    one = (5.2, 4.9) if mobile else (8.6, 5)

    fig, ax = plt.subplots(figsize=one, layout="constrained")
    ax.plot(degrees, mse, color=INK, ls="--", marker="^", ms=5, label=t("Test MSE", "MSE de prueba"))
    ax.plot(degrees, bias2, color=BLUE, marker="o", ms=5,
            label=t("“Bias²” (includes the noise)", "«Bias²» (incluye el ruido)"))
    ax.plot(degrees, variance, color=ORANGE, marker="s", ms=5, label=t("Variance", "Varianza"))
    ax.set(yscale="log", xticks=[1, 3, 5, 7, 9, 11, 13, 15], xlabel=t("Degree of the polynomial", "Grado del polinomio"),
           ylabel=t("Error, log scale", "Error, escala logarítmica"))
    ax.legend(loc="upper left")
    save(fig, "error-by-degree")

    fig, axes = panels(3, (11, 4.1), (5.2, 10.5))
    for ax, d in zip(axes, curves):
        ax.scatter(bmi, progression, s=9, color=MUTED, alpha=.25, lw=0)
        ax.plot(grid, curves[d].T, color=BLUE, alpha=.28, lw=.9)
        ax.plot(grid, curves[d].mean(0), color=ORANGE, lw=2)
        ax.set(ylim=(-100, 400), title=t(f"Degree {d}", f"Grado {d}"), xticks=[-.05, 0, .05, .1, .15])
        ax.xaxis.set_major_formatter(comma)
        if mobile or d == 1:
            ax.set_ylabel(t("Diabetes progression", "Avance de la diabetes"))
        if d == 12 or not mobile:
            ax.set_xlabel(t("BMI (centered and scaled)", "IMC (centrado y escalado)"))
    save(fig, "resampled-curves")

    fig, (ax, low) = plt.subplots(2, 1, figsize=(5.2, 6) if mobile else (8.6, 5.8), sharex=True,
                                  layout="constrained", height_ratios=[3.2, 1])
    for d, color in ((12, ORANGE), (5, GREEN), (1, BLUE)):
        ax.plot(grid, pointwise[d], color=color, lw=2.2, label=t(f"Degree {d}", f"Grado {d}"))
    ax.set(yscale="log", ylabel=t("Variance, log scale", "Varianza, escala logarítmica"))
    ax.legend(loc="upper left")
    low.hist(bmi.ravel(), bins=30, color="#bbd3e2")
    low.set(ylabel=t("Patients", "Pacientes"), xlabel=t("BMI (centered and scaled)", "IMC (centrado y escalado)"))
    low.xaxis.set_major_formatter(comma)
    save(fig, "variance-by-bmi")

    fig, axes = panels(2, (9.6, 4.4), (5.2, 7.8))
    for ax, d, title in zip(axes, (1, 3), (t("Linear model", "Modelo lineal"), t("Degree-3 polynomial", "Polinomio de grado 3"))):
        n, train, test = learning[d]
        ax.plot(n, test, color=ORANGE, marker="s", ms=5, label=t("Test", "Prueba"))
        ax.plot(n, train, color=BLUE, marker="o", ms=5, label=t("Training", "Entrenamiento"))
        ax.set(yscale="log", ylim=(.008, 400), title=title, xlabel=t("Markets in training", "Mercados de entrenamiento"),
               yticks=[.01, .1, 1, 10, 100])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: num(v, 0 if v >= 1 else (1 if v > .05 else 2))))
        ax.set_xlim(8, 178)
        for values, color, offset in ((test, ORANGE, 9), (train, BLUE, -18)):
            ax.annotate(num(values[-1], 2), (n[-1], values[-1]), xytext=(0, offset), textcoords="offset points",
                        ha="center", color=color, fontsize=11.5)
        if mobile or d == 1:
            ax.set_ylabel(t("MSE, log scale", "MSE, escala logarítmica"))
        ax.legend(loc="upper right")
    save(fig, "learning-curves")

    fig, axes = panels(2, (10.2, 4.7), (5.2, 9.2))
    ax = axes[0]
    ax.plot(ks, knn_cv, color=ORANGE, lw=2, label=t("Cross-validation", "Validación cruzada"))
    ax.plot(ks, knn_train, color=BLUE, lw=2, label=t("Training", "Entrenamiento"))
    ax.axvline(29, color=MUTED, ls=(0, (3, 3)), lw=1.2)
    ax.text(29.8, .073, "K = 29", color=MUTED)
    ax.set(ylim=(.06, .32), title=t("Error for each K", "Error con cada K"),
           xlabel=t("K, neighbors that vote", "K, vecinos que votan"), ylabel=t("Error rate", "Tasa de error"))
    ax.yaxis.set_major_formatter(percent)
    ax.legend(loc="upper right")
    ax = axes[1]
    xx, yy = np.meshgrid(np.linspace(scaled[:, 0].min() - .5, scaled[:, 0].max() + .5, 300),
                         np.linspace(scaled[:, 1].min() - .5, scaled[:, 1].max() + .5, 300))
    z = KNeighborsClassifier(10).fit(scaled, species).predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    ax.contourf(xx, yy, z, levels=[-.5, .5, 1.5, 2.5], cmap=ListedColormap(["#d3e3ee", "#f5dccd", "#d5e6da"]))
    for s, (color, marker) in enumerate(((BLUE, "o"), (ORANGE, "s"), (GREEN, "^"))):
        ax.scatter(*scaled[species == s].T, s=30, color=color, marker=marker, edgecolor="white", lw=.5,
                   label=f"I. {iris.target_names[s]}")
    ax.grid(False)
    ax.set(title=t("Regions with K = 10", "Regiones con K = 10"), xlabel=t("Sepal length (standardized)", "Largo del sépalo (estandarizado)"),
           ylabel=t("Sepal width (standardized)", "Ancho del sépalo (estandarizado)"))
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.16), ncol=3, fontsize=10.5, handletextpad=.1, columnspacing=.8)
    save(fig, "knn-sepals")

    fig, ax = plt.subplots(figsize=one, layout="constrained")
    bins = np.linspace(1, 7.5, 27)
    for kind, color, label in (("random", BLUE, t("Random", "Al azar")), ("stratified", ORANGE, t("Stratified", "Estratificada"))):
        ax.hist(split_mse[kind], bins=bins, histtype="stepfilled", color=color, alpha=.22)
        ax.hist(split_mse[kind], bins=bins, histtype="step", color=color, lw=2,
                label=f"{label}: " + t("mean", "media") + f" {num(np.mean(split_mse[kind]), 3)}, σ {num(np.std(split_mse[kind]), 3)}")
    assert max(map(max, split_mse.values())) < 7.5 and min(map(min, split_mse.values())) > 1
    ax.set(xlabel=t("Test MSE", "MSE de prueba"), ylabel=t("Number of splits", "Número de particiones"), ylim=(0, 38))
    ax.legend(loc="upper right")
    save(fig, "split-mse")


for lang in ("en", "es"):
    for mobile in (False, True):
        draw(lang, mobile)

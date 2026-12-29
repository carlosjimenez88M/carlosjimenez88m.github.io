---
math: true
author: Carlos Daniel Jiménez
date: 2026-03-12
title: "Aprendizaje estadístico: fundamentos, sesgo-varianza y el arte de estimar"
draft: false
description: "Un recorrido riguroso por los fundamentos del capítulo 2 de ISLP, desde la definición formal de f(X) hasta la descomposición sesgo-varianza, los clasificadores de Bayes y KNN, con código en Python, datasets reales y conexiones con la epistemología y la teoría del aprendizaje."
categories: ["Statistical Learning"]
tags: ["statistical-learning", "bias-variance", "knn", "linear-regression", "islp", "sklearn", "stratified-sampling", "causal-inference"]
series:
  - Statistical Learning
  - Machine Learning
readerGuide:
  summary: "Con un modelo fijo, juntar más datos solo reduce una parte del error. Para predecir el avance de la diabetes con el BMI, ninguna curva le ganó a una recta; en Advertising hizo falta un modelo más flexible, y en Iris, medir también los pétalos. El recorrido sigue el capítulo 2 de ISLP, con fórmulas y código."
  scope: "Un ensayo didáctico con datasets pequeños y conocidos, más una simulación causal inventada. Algunos resultados cambian con la semilla, y los errores de KNN son algo optimistas porque salen de los mismos folds con los que se eligió K."
---

Para predecir cómo avanza la diabetes a partir del índice de masa corporal (BMI), el primer experimento prueba quince modelos, desde una recta hasta un polinomio de grado 15. Gana la recta. Y de su error de prueba, solo el 0,6 % es varianza, la parte que baja cuando se juntan más datos. El otro 99,4 % seguiría casi igual con muchos más pacientes.

¿De qué está hecho ese 99,4 %? ¿Se arregla con otro modelo, con otras variables, con nada? La pregunta sale del capítulo 2 de *An Introduction to Statistical Learning with Applications in Python* (ISLP), de Gareth James, Daniela Witten, Trevor Hastie, Robert Tibshirani y Jonathan Taylor. Aquí se la hacemos a tres datasets, y cada uno contesta algo distinto.

## Más datos solo reducen una parte del error

Observamos una respuesta $Y$ y unos predictores $X$, y suponemos que los une una función que no conocemos:

$$Y = f(X) + \varepsilon$$

La función $f$ es fija, y el error $\varepsilon$ es aleatorio, no depende de $X$ y tiene media cero y varianza $\sigma^2$. El aprendizaje estadístico consiste en estimar $f$ con los datos que hay. Si dejamos fijos la estimación $\hat{f}$ y el punto $X$, el error esperado tiene dos partes:

$$E[(Y - \hat{f}(X))^2] = \underbrace{[f(X) - \hat{f}(X)]^2}_{\text{Reducible}} + \underbrace{\text{Var}(\varepsilon)}_{\text{Irreducible}}$$

La primera puede achicarse, en principio, con un modelo mejor o con más datos. La segunda es un piso: ni siquiera quien conociera $f$ predeciría mejor. Pero en $\varepsilon$ hay más que azar: ahí cabe también todo lo que influye en $Y$ y no medimos, así que el piso es el de *estas* variables, y puede bajar el día que midamos otras.

Además, con otra muestra de entrenamiento habría salido otra $\hat{f}$. Para tenerlo en cuenta se promedia sobre muchas muestras del mismo tamaño, y en un punto de prueba $x_0$, con $y_0 = f(x_0) + \varepsilon_0$, el error queda partido en tres:

$$E\left[(y_0 - \hat{f}(x_0))^2\right] = \underbrace{\text{Var}\left(\hat{f}(x_0)\right)}_{\text{Varianza}} + \underbrace{\left[\text{Sesgo}\left(\hat{f}(x_0)\right)\right]^2}_{\text{Sesgo}^2} + \underbrace{\text{Var}(\varepsilon)}_{\text{Irreducible}}$$

El **sesgo**, $E[\hat{f}(x_0)] - f(x_0)$, es cuánto se equivoca la predicción promedio, y la **varianza**, cuánto se mueve la predicción de una muestra a otra.

La cuenta es corta. Escribe $\hat{f}$ en lugar de $\hat{f}(x_0)$, $f$ en lugar de $f(x_0)$ y llama $\bar{f}$ al promedio $E[\hat{f}]$. Como el ruido del punto nuevo no tiene que ver con la estimación, el término cruzado se anula:

$$E\left[(y_0 - \hat{f})^2\right] = E\left[(f + \varepsilon - \hat{f})^2\right]$$
$$= E\left[(f - \hat{f})^2\right] + 2E\left[\varepsilon(f - \hat{f})\right] + E[\varepsilon^2]$$
$$= E\left[(f - \hat{f})^2\right] + \sigma^2 \quad \text{(porque } \varepsilon \perp \hat{f}\text{)}$$

Después se suma y se resta $\bar{f}$, y el término cruzado vuelve a desaparecer:

$$E\left[(f - \hat{f})^2\right] = E\left[(f - \bar{f} + \bar{f} - \hat{f})^2\right] = (f - \bar{f})^2 + E\left[(\hat{f} - \bar{f})^2\right]$$
$$= \text{Sesgo}^2 + \text{Var}(\hat{f})$$

Un modelo rígido suele tener mucho sesgo y poca varianza: falla siempre hacia el mismo lado. Uno flexible puede acertar en promedio y, aun así, cambiar tanto de una muestra a otra que no convenga confiar en la que te tocó. El mejor es el que minimiza la suma. Con datos finitos y ruidosos, nadie puede prometer cero en ambos sin conocer ya $f$.

Si el modelo no cambia, tener más datos baja sobre todo la varianza. El problema es que, al evaluarlo, lo único que vemos es la suma.

## Con el BMI solo, gana la recta

El primer experimento usa el dataset de diabetes de scikit-learn con una sola variable, el BMI. Aparta el 30 % de los datos para la prueba y entrena cada polinomio 100 veces, cada vez con un remuestreo bootstrap distinto del resto. Así se ve cuánto cambian las predicciones cuando cambian los datos:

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

![Error de prueba según el grado del polinomio en el dataset de diabetes, en escala logarítmica: el mínimo está en el grado 1, y desde el grado 7 la varianza pesa más que el término Bias²](/tidytuesday/2026-03-12-statistical-learning/bias_variance_tradeoff.png)

El MSE de prueba más bajo, 3.904,16, es el de la recta. Solo 22,42 de ese total es varianza: una recta solo tiene dos números que aprender y sale casi igual con cualquier remuestreo, de modo que entrenarla con más datos apenas mejoraría el resultado.

¿Y los otros 3.881,74? El código los llama Bias², pero mira qué compara: la predicción media contra `y_test`, que trae ruido. Con datos reales nunca vemos $f(x_0)$, así que en ese número van juntos el sesgo al cuadrado y el error irreducible, y este experimento no puede separarlos.

Lo que sí muestra es que doblar más la curva no ayuda. Los grados extra traen varianza y no quitan suficiente sesgo para compensarla. La famosa U del error es el patrón clásico, no una ley que todo dataset deba obedecer, y aquí no aparece. Lo razonable sería buscar información fuera del BMI: el dataset tiene otras nueve variables, que se quedaron fuera para poder dibujarlo en una dimensión.

## La misma curva es confiable en el centro y no en el borde

Un promedio sobre todos los pacientes esconde en qué lugar se mueve la curva. El siguiente bloque dibuja los remuestreos uno encima de otro, para los grados 1, 5 y 12, y calcula la varianza en cada valor del BMI. Esta vez remuestrea las 442 observaciones:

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

![Curvas de 30 remuestreos bootstrap para los grados 1, 5 y 12: las rectas casi coinciden, y las curvas de grado 12 se dispersan en el extremo derecho](/tidytuesday/2026-03-12-statistical-learning/spaghetti_variance.png)

![Varianza de la predicción en cada valor del BMI, en escala logarítmica, sobre el histograma de los datos: las tres curvas suben hacia los extremos, y la de grado 12 se dispara a la derecha, donde quedan pocos pacientes](/tidytuesday/2026-03-12-statistical-learning/pointwise_variance.png)

En el grado 1 las rectas casi se tapan unas a otras. En el 12, las curvas van juntas por el medio y se abren en el extremo derecho. A ±2σ de la media, la varianza de ese polinomio es unas 4 veces la del centro. En el BMI más alto es millones de veces mayor, porque ahí la curva cuelga de un puñado de puntos. Hasta la recta, que es la estable, pasa de 7,9 en el centro a 108 en ese extremo.

El MSE promedio no avisa de nada de esto. Si el modelo se va a usar con personas que están en el borde de los datos de entrenamiento, hay que mirar el error ahí.

## En Advertising, la mayor parte del piso era sesgo

El segundo dataset, Advertising, trae 200 mercados con su presupuesto de publicidad en TV, radio y periódicos, en miles de dólares, y sus ventas, en miles de unidades. Un modelo lineal se compromete con una forma antes de ver los datos:

$$f(X) = \beta_0 + \beta_1 X_1 + \beta_2 X_2 + \cdots + \beta_p X_p$$

Comprometerse así tiene una ventaja enorme, porque en lugar de una función entera hay que estimar unos cuantos números, los parámetros. El riesgo es que la $f$ verdadera no tenga esa forma. Los modelos no paramétricos evitan ese riesgo y corren otro: como suponen menos, necesitan más datos y se aprenden con más facilidad el ruido de la muestra, que es el **overfitting**.

El error de entrenamiento no sirve para notarlo. En una regresión por mínimos cuadrados nunca sube cuando agregas términos, y un polinomio de grado 200 puede pasar exactamente por 200 puntos y fallar de forma catastrófica en el siguiente. Hay que ponerlo al lado del error de prueba y ver qué hacen los dos a medida que crece la muestra:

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

![Curvas de aprendizaje en Advertising: el modelo lineal se estabiliza cerca de un MSE de 3, y el polinomio de grado 3 empieza por encima de 200 y baja por debajo de 1](/tidytuesday/2026-03-12-statistical-learning/learning_curves.png)

Con 160 mercados, el modelo lineal tiene un MSE de 2,75 en entrenamiento y de 3,07 en prueba, y el de prueba apenas se ha movido desde los 36 mercados. Pagar por más datos sería una mala inversión. El polinomio de grado 3 recorre otro camino: con 16 mercados su MSE de prueba es de 208, y con 160 baja a 0,74, con 0,58 en entrenamiento. La distancia entre las dos curvas viene sobre todo de la varianza, y por eso se cierra con más datos. La altura a la que se aplanan es sesgo más ruido.

En los mismos folds, el error de prueba cae de 3,07 a 0,74. El ruido es el mismo para los dos modelos, y un polinomio de grado 3 varía más que un modelo lineal de una muestra a otra, no menos, así que la mejora tiene que venir de un sesgo menor. Al polinomio, con pocos mercados, le hacían falta datos, mientras que al lineal ninguna cantidad de mercados le iba a dar la forma que no tenía.

## En Iris faltaban los pétalos

Al clasificar también hay un piso. Si supiéramos la probabilidad de cada clase en $x_0$, la mejor regla posible sería elegir la más probable:

$$\hat{Y}(x_0) = \arg\max_j\; Pr(Y = j \mid X = x_0)$$

Es el **clasificador de Bayes**, y en promedio nadie se equivoca menos que él. Su tasa de error es

$$\text{Tasa de error de Bayes} = 1 - E_{X}\left[\max_j Pr(Y = j \mid X)\right]$$

Eso es lo que queda cuando las clases se solapan en las variables que medimos. Con datos reales no se puede calcular, porque exige conocer esas probabilidades, y cada clasificador se acerca a su manera. La regresión logística supone que la frontera es lineal en los log-odds; QDA, que es cuadrática.

**K vecinos más cercanos** (KNN) ni siquiera ajusta parámetros. Busca los $K$ puntos de entrenamiento más cercanos a $x_0$, el vecindario $\mathcal{N}_0$. Para predecir un número promedia sus respuestas, y para predecir una clase los pone a votar:

$$\hat{f}(x_0) = \frac{1}{K} \sum_{x_i \in \mathcal{N}_0} y_i$$

$$\hat{Y}(x_0) = \arg\max_j \frac{1}{K}\sum_{x_i \in \mathcal{N}_0} \mathbf{1}(y_i = j)$$

Su «entrenamiento» consiste en guardar los datos y no hacer nada más. No supone que $f$ sea lineal ni que $Y$ siga una distribución; solo cuenta con que los vecinos se parezcan. Y aun así, cuando $n$ y $K$ crecen sin límite y $K/n \to 0$, su error se acerca al de Bayes, el de un oráculo que conociera todas las probabilidades.

Con datos finitos hay que elegir $K$. Si es 1, cada predicción depende de una sola flor y la varianza es máxima; si es $n$, votan todas siempre y el sesgo es máximo. El código prueba los valores de 1 a 50 en Iris y, para poder dibujar el resultado, usa solo el largo y el ancho del sépalo:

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

![A la izquierda, el error de KNN en Iris según K: el de validación cruzada baja con oscilaciones hasta K=29. A la derecha, la frontera de decisión con K=10: una especie queda aparte y las otras dos se mezclan](/tidytuesday/2026-03-12-statistical-learning/knn_iris.png)

El mejor $K$ fue 29. Cada fold entrena con 120 flores, así que el clasificador consulta cerca de una cuarta parte de ellas en cada predicción. El error de validación cruzada pasa del 28 % con $K=1$ al 18,7 %. (No tomes el 29 al pie de la letra: la curva es ruidosa y varios valores cercanos están prácticamente empatados.)

Que convenga preguntarles a tantas flores sugiere que las especies se solapan en estas dos medidas, y hay una señal más directa. Con $K=1$, el error de entrenamiento debería ser cero, porque cada flor es su propia vecina. Pero es del 8 %: diez pares de medidas de sépalo aparecen en flores de especies distintas, y ni memorizándolas se separan.

¿Hace falta otro algoritmo, o hacen falta otras medidas? El dataset trae también el largo y el ancho del pétalo. Esto repite el experimento con las cuatro variables:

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

El error baja del 18,7 % al 2,7 %. El algoritmo es el mismo y las flores también; casi toda la diferencia es la información que se había quedado fuera. (Los dos experimentos usan folds estratificados, porque con un clasificador `cv=5` ya lo hace. Lo que agrega el `StratifiedKFold` explícito es barajar con una semilla fija. Y los dos errores son ligeramente optimistas, porque $K$ se eligió en los mismos folds donde se reporta.)

Eso no es una razón para agregar cualquier variable. Supón que los datos se reparten de manera uniforme en un cubo de lado 1, en $p$ dimensiones. Para que un cubo más pequeño alrededor de $x_0$ capture una fracción $q$ de ellos, su lado $r$ tiene que medir más o menos

$$r \sim q^{1/p}$$

Con $p = 10$ y $q = 0{,}01$ sale $r \approx 0{,}63$: para reunir el 1 % de los datos hay que abarcar más de la mitad del rango de cada variable. A esa distancia cuesta llamarlos vecinos. Es la **maldición de la dimensionalidad**, y por ella la cantidad de datos que KNN necesita crece exponencialmente con $p$. Las dos medidas del pétalo compensaron ese costo porque ayudan a separar las especies.

## Una sola partición no distingue un 2,10 de un 2,05

Todas estas comparaciones descansan en un MSE o en una tasa de error, y ese número también tiene varianza: cambia según qué datos cayeron en la prueba. Para ver cuánto, el siguiente experimento parte Advertising 200 veces, con 40 mercados de prueba, y anota cada vez el MSE del modelo lineal. Lo hace al azar y también de forma estratificada, conservando en cada lado la proporción de los cuartiles de ventas.

Estratificar es un recurso clásico de las encuestas. Si la población se divide en $H$ estratos con pesos $W_h = N_h / N$, la media se estima con

$$\bar{y}_{st} = \sum_{h=1}^H W_h \bar{y}_h$$

y su varianza es

$$\text{Var}(\bar{y}_{st}) = \sum_{h=1}^H \frac{W_h^2 \, S_h^2}{n_h}$$

Con una muestra aleatoria simple sería $S^2/n$. Si cada estrato aporta datos en proporción a su tamaño, estratificar gana cuando, en promedio, los estratos son más homogéneos por dentro que la población completa. (Cuando los estratos se conocen después de partir los datos, se puede reponderar la métrica con sus proporciones, y eso se llama posestratificación.)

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

Con la semilla 0, la desviación estándar del MSE baja de 1,065 a 0,940. Con otras, el mismo código da esto:

| Semilla | σ aleatoria | σ estratificada | Cambio en σ |
|---:|---:|---:|---:|
| 0 | 1,065 | 0,940 | −11,8 % |
| 1 | 1,033 | 0,932 | −9,8 % |
| 2 | 1,148 | 0,856 | −25,4 % |
| 3 | 0,957 | 0,832 | −13,1 % |
| 4 | 0,875 | 1,024 | +17,0 % |

![Histograma del MSE de prueba en 200 particiones de Advertising: las aleatorias y las estratificadas se solapan casi por completo](/tidytuesday/2026-03-12-statistical-learning/stratified_split_mse.png)

Estratificar redujo σ con cuatro de las cinco semillas y la aumentó con la otra. Los estratos se armaron con las ventas, pero el MSE promedia errores al cuadrado, y saber en qué cuartil de ventas está un mercado dice apenas un poco sobre cuánto se equivoca ahí el modelo. Hacerlo en proporción casi no introduce sesgo, así que hay poco que perder, incluso cuando se gana poco.

El dato importante es que σ ronda 1 de las dos maneras. Si el modelo A saca 2,10 y el B 2,05 en una sola partición, esos 0,05 no dicen nada. Lo que ayuda es probar los dos en las *mismas* particiones, muchas veces, y mirar las diferencias pareadas. La caída de 3,07 a 0,74 en las curvas de aprendizaje salió de los mismos cinco folds, y es mucho más grande.

## Predecir bien no dice qué pasa si intervienes

Hasta aquí la pregunta fue cuánto se equivoca un modelo. Pero un gerente que mira Advertising quiere saber otra cosa: ¿sirve de algo anunciar en periódicos?

Para eso hace falta un modelo que se pueda leer. A grandes rasgos, la regresión lineal es el más legible y el menos flexible. Después vienen la regresión polinómica, los modelos aditivos generalizados (GAM) y los árboles de decisión; random forest y gradient boosting ganan flexibilidad y se leen peor, y las redes neuronales están en la punta.

Esta es la regresión lineal de las ventas sobre los tres canales:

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

Por sí solo, el gasto en periódicos se correlaciona con las ventas (0,228) y tiene una pendiente de 0,055, unas 55 unidades vendidas más por cada mil dólares adicionales. Con los otros canales en el modelo, su coeficiente es −0,001, cerca de una unidad menos, y el intervalo de confianza del 95 % va de −0,013 a 0,011, de modo que los datos no alcanzan ni para decir el signo. Lo que ocurre es que los presupuestos de radio y periódicos están correlacionados (0,354), y los periódicos se estaban llevando un mérito que era de la radio.

Este modelo explica el 89,7 % de la varianza de las ventas, y es fácil tomar el 10,3 % restante por ruido del mercado. Las curvas de aprendizaje ya mostraron que no todo lo era, porque el polinomio, con las mismas variables, falla mucho menos. Un $R^2$ alto no dice qué hay en lo que falta, ni si los coeficientes son efectos.

Sería razonable que el gerente moviera ese dinero a la TV o a la radio, pero seguiría siendo una apuesta, porque el coeficiente solo describe una asociación. Judea Pearl ordena las preguntas en tres niveles:

| Nivel | Consulta | Ejemplo |
|-------|-------|---------|
| *Ver* (observacional) | $P(Y \mid X=x)$ | ¿Los pacientes que toman aspirina tienen menos dolores de cabeza? |
| *Hacer* (intervencional) | $P(Y \mid do(X=x))$ | ¿Dar aspirina *causaría* menos dolores de cabeza? |
| *Imaginar* (contrafactual) | $P(Y_x \mid X=x')$ | ¿Se habría recuperado *este paciente* si le hubiéramos dado aspirina? |

Un modelo entrenado con datos observacionales contesta la primera, y con ella se puede predecir muy bien. Piensa en las patrullas: como se envían más a las zonas con más crimen, un modelo aprenderá que la presencia policial predice el crimen. Como predictor funciona. El error sería usarlo para decidir que hay que retirar las patrullas.

La pregunta del gerente es de las otras dos: cuánto habrían vendido esos mismos mercados con otro presupuesto. Rubin propuso una manera de escribirlo. $Y_i(1)$ es lo que vendería el mercado $i$ con un gasto alto en periódicos, $Y_i(0)$ lo que vendería con uno bajo, y según el tratamiento $T_i$ que le tocó vemos uno de los dos:

$$Y_i = T_i \cdot Y_i(1) + (1 - T_i) \cdot Y_i(0)$$

Nunca vemos ambos, así que el efecto en un mercado concreto no se puede calcular. Sí se pueden definir promedios, en toda la población o solo entre los tratados:

$$\text{ATE} = E[Y(1) - Y(0)] \quad \text{(efecto promedio del tratamiento)}$$
$$\text{ATT} = E[Y(1) - Y(0) \mid T = 1] \quad \text{(efecto promedio del tratamiento en los tratados)}$$

Comparar sin más los mercados que gastan mucho con los que gastan poco mezcla ese efecto con otra cosa:

$$\underbrace{E[Y \mid T=1] - E[Y \mid T=0]}_{\text{Asociación ingenua}} = \underbrace{ATT}_{\text{Efecto causal}} + \underbrace{E[Y(0) \mid T=1] - E[Y(0) \mid T=0]}_{\text{Sesgo de selección}}$$

El segundo término es el **sesgo de selección**, lo distintas que habrían sido las ventas de los dos grupos aunque ambos hubieran gastado poco en periódicos. Si los mercados más grandes anuncian más y además venden más por otras razones, es positivo y la comparación exagera el efecto. Para que desaparezca basta con que el tratamiento sea independiente de los resultados potenciales, $T \perp (Y(0), Y(1))$, y entonces la comparación es igual al ATT. En Advertising es casi seguro que esa independencia no se cumple.

Con datos observacionales se suele recurrir a otro supuesto, la **independencia condicional** (CIA). Entre unidades con las mismas covariables $X$, el tratamiento ya no depende de los resultados potenciales.

$$Y(0), Y(1) \perp T \mid X$$

Si se cumple, y hay unidades tratadas y sin tratar para cada $X$, comparar dentro de cada grupo sí mide un efecto:

$$E[Y \mid X, T=1] - E[Y \mid X, T=0] = \text{ATE}(X)$$

En una regresión, ese supuesto permite leer el coeficiente $\alpha$ como un efecto causal, siempre que la forma lineal también sea correcta:

$$Y = \alpha T + X\beta + \varepsilon$$

El supuesto se sostiene si $X$ bloquea todos los caminos de puerta trasera (*backdoor paths*) de $T$ a $Y$ y no incluye nada que sea consecuencia del tratamiento. Una variable puede predecir $Y$ muy bien y ser un mal control: si es un paso intermedio entre el tratamiento y el resultado (un mediador), ajustar por ella esconde parte del efecto, y si los dos influyen en ella (un colisionador), ajustar por ella crea una asociación que no existía. Ninguna salida de `statsmodels` te dirá si la TV y la radio cumplen esas condiciones. Eso lo tiene que defender alguien que conozca el negocio.

Una vez que alguien lo defiende, el machine learning vuelve a ser útil. El teorema de Frisch-Waugh-Lovell dice que el mismo $\alpha$ sale si primero, por mínimos cuadrados, les quitas a $Y$ y a $T$ lo que explica $X$, y después haces la regresión de lo que queda de $Y$ sobre lo que queda de $T$. Es álgebra, y no vuelve causal a un coeficiente que no lo era. El **Double Lasso** de Belloni, Chernozhukov y Hansen (2014), en su versión de *partialling-out*, da esos dos primeros pasos con LASSO, y funciona incluso con más controles que observaciones, siempre que los que importan estén entre los candidatos y sean relativamente pocos.

La estimación **doblemente robusta** combina un modelo del resultado, $\mu_t(X) = E[Y \mid X, T=t]$, con uno de la probabilidad de recibir el tratamiento, $p(X) = P(T=1 \mid X)$:

$$\widehat{\text{ATE}}_{DR} = \frac{1}{n}\sum_i \left[ \frac{T_i(Y_i - \hat{\mu}_1(X_i))}{\hat{p}(X_i)} + \hat{\mu}_1(X_i) \right] - \frac{1}{n}\sum_i \left[ \frac{(1-T_i)(Y_i - \hat{\mu}_0(X_i))}{1-\hat{p}(X_i)} + \hat{\mu}_0(X_i) \right]$$

Bajo la misma CIA, basta con que uno de los dos modelos esté bien especificado para que el estimador sea consistente. Esta simulación lo pone en práctica con un efecto real de 2 y una variable que influye a la vez en el tratamiento y en el resultado:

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

Comparar medias da 3,604, casi el doble del efecto real, porque las unidades con $X$ alto reciben el tratamiento más a menudo y también tienen un resultado mayor. La estimación doblemente robusta da 1,979, y llega ahí con uno de sus dos modelos un poco equivocado. El resultado sí sigue una recta en $X$, como suponen las regresiones, pero la probabilidad real de recibir el tratamiento sigue una curva normal y el código ajusta una logística. Es una sola corrida, así que ilustra la propiedad y no la demuestra. Además, conocemos la variable de confusión y la medimos, y con datos reales eso es precisamente lo que no puedes dar por hecho.

## Todo modelo es una apuesta que los datos no hacen por ti

La regresión lineal apuesta por una forma. KNN apuesta por los vecinos, ridge por unos coeficientes pequeños y LASSO por que muchos sean cero. En todos los casos dices de antemano cómo crees que es $f$; la estadística bayesiana lo escribe como un *prior* y los métodos frecuentistas lo dejan implícito.

En ridge, que minimiza $\|Y - X\beta\|^2 + \lambda\|\beta\|^2$, la apuesta tiene una perilla: con $\lambda = 0$ vuelves a OLS, y cuando $\lambda \to \infty$ los coeficientes se encogen hasta cero, casi toda la varianza desaparece y quedan el sesgo y el ruido. Para elegir $\lambda$ se usa la validación cruzada: pruebas varios valores y te quedas con el que menos se equivoca en datos que no entraron en el ajuste. En una red neuronal, el tiempo de entrenamiento funciona como otra perilla. El error de entrenamiento suele seguir bajando, así que miras el de un conjunto de validación y paras cuando deja de mejorar, con lo que aceptas un poco más de sesgo a cambio de menos varianza. Validar ayuda a elegir, pero solo entre las apuestas que tú pusiste sobre la mesa.

Es el problema de la inducción de Hume. De ningún conjunto finito de cuervos negros se deduce que todos los cuervos son negros; hace falta suponer que el mundo es regular, y ese supuesto no lo ponen los cuervos. Es un *prejuicio necesario*, porque sin alguno no se puede aprender de datos finitos. La descomposición le agrega las consecuencias: si el supuesto es falso aparece sesgo, y si te niegas a suponer aparece varianza. El teorema *no free lunch* lo dice de los algoritmos: en promedio sobre todos los mundos posibles, ningún algoritmo supera a otro. Cuando uno gana, es porque su apuesta calzaba con el problema que le tocó.

Lo mismo pasa fuera de la regresión. El [post sobre las letras de los Beatles y Floyd](/es/post/2026-02-10-attention-windows-beatles-floyd/) se topa con algo parecido: cuánta similitud hay entre las líneas depende del modelo de embeddings y del umbral que eliges antes de mirar.

¿Y cuánto cuesta apostar por algo más flexible? La teoría PAC (Valiant, 1984) mide ese costo en la cantidad de datos que hacen falta. La flexibilidad de una clase de hipótesis $\mathcal{H}$ se mide con su **dimensión VC**, que resume su capacidad de ajustarse a etiquetas arbitrarias. Si alguna hipótesis de la clase no comete errores, para que la aprendida falle a lo sumo un $\varepsilon$ con probabilidad de al menos $1 - \delta$ basta una muestra de este orden (aquí $\varepsilon$ es el error que toleras, no el ruido de antes):

$$n = O\!\left(\frac{1}{\varepsilon}\left(\text{VC}(\mathcal{H}) \ln\frac{1}{\varepsilon} + \ln\frac{1}{\delta}\right)\right)$$

El requisito crece más o menos en proporción a la dimensión VC. Cuando ninguna hipótesis es perfecta, que es lo habitual, $\varepsilon$ es cuánto puedes quedar por encima de la mejor hipótesis de la clase, y la dependencia empeora de $1/\varepsilon$ a $1/\varepsilon^2$. Son cotas para el peor caso, y las redes neuronales con muchos más parámetros que ejemplos generalizan bastante mejor de lo que sugieren. Belkin y sus coautores (2019) describen cómo el error puede volver a bajar pasado el punto en que el modelo memoriza la muestra, el *double descent*. Todavía se investiga por qué ocurre.

## Antes de pedir más datos, averigua qué error tienes

Imagina que administras un hospital y te ofrecen un modelo que predice qué pacientes de la UCI se van a deteriorar en las próximas seis horas. Acierta el 89 % de las veces con datos que no usó para entrenar. ¿Pagarías por ampliar la muestra?

Primero pide las curvas de aprendizaje. Si el error de prueba está muy por encima del de entrenamiento y sigue bajando, como el del polinomio con pocos mercados, los datos nuevos pueden servir. Si los dos ya se juntaron, prueba un modelo más flexible en las mismas particiones; si el error baja, como en Advertising, una parte era sesgo. Si no baja, como con el BMI, busca una variable que falte, como los pétalos. Puede que nada funcione y estés en el piso, pero el error de prueba no te lo va a confirmar.

De paso, pide el error de los pacientes que están en los bordes. Y si lo que quieres saber es qué pasaría al cambiar un tratamiento, ninguna de estas pruebas alcanza: necesitas un experimento, o unos supuestos que alguien del hospital esté dispuesto a defender.

Todo esto cuesta. Hay que entrenar muchas veces lo mismo, ajustar un modelo que quizá descartes y, a veces, salir a medir algo que nadie había medido, que puede ser más caro que juntar más filas de lo mismo.

Si quieres seguir, el propio ISLP es el camino natural: regresión lineal en profundidad (capítulo 3), clasificación (capítulo 4), remuestreo (capítulo 5) y regularización (capítulo 6). La pregunta es la misma en todos: ¿qué estás suponiendo, y cómo se nota en el error cuando el supuesto es falso?

## Referencias

- James, G., Witten, D., Hastie, T., Tibshirani, R., & Taylor, J. (2023). *An Introduction to Statistical Learning with Applications in Python*. Springer.
- Valiant, L. G. (1984). A theory of the learnable. *Communications of the ACM*, 27(11), 1134–1142.
- Geman, S., Bienenstock, E., & Doursat, R. (1992). Neural networks and the bias/variance dilemma. *Neural Computation*, 4(1), 1–58.
- Hume, D. (1748). *An Enquiry Concerning Human Understanding*. Oxford University Press.
- Rubin, D. B. (1974). Estimating causal effects of treatments in randomized and nonrandomized studies. *Journal of Educational Psychology*, 66(5), 688–701.
- Pearl, J. (2009). *Causality: Models, Reasoning, and Inference* (2nd ed.). Cambridge University Press.
- Pearl, J., Glymour, M., & Jewell, N. P. (2016). *Causal Inference in Statistics: A Primer*. Wiley.
- Belloni, A., Chernozhukov, V., & Hansen, C. (2014). High-dimensional methods and inference on structural and treatment effects. *Journal of Economic Perspectives*, 28(2), 29–50.
- Riascos, Á. J. (2026). *Econometría y Aprendizaje Estadístico: Identificación Causal y Métodos de Alta Dimensión*. Notas de clase.
- Belkin, M., Hsu, D., Ma, S., & Mandal, S. (2019). Reconciling modern machine-learning practice and the classical bias–variance trade-off. *PNAS*, 116(32), 15849–15854.

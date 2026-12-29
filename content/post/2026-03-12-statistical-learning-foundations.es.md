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
  summary: "¿Qué puede aprender un modelo a partir de datos finitos y qué sigue siendo incierto? Este recorrido desarrolla la predicción, la estimación, el sesgo y la varianza, y la clasificación con explicaciones matemáticas y ejemplos en Python."
  scope: "Un ensayo didáctico sobre aprendizaje estadístico, con ejemplos y simulaciones. Los escenarios de la introducción no son recomendaciones de despliegue."
---

## Resumen

Imagina que administras un hospital y tienes que decidir si despliegas un modelo de machine learning que predice qué pacientes de la UCI se van a deteriorar en las próximas seis horas. Lo construyó un equipo talentoso, se entrenó con dos años de historias clínicas electrónicas y alcanza un 89 % de exactitud en un conjunto de prueba separado. La pregunta que de verdad necesitas responder no está en la model card: *¿qué es lo que el modelo no sabe, y qué es lo que no puede saber, por muchos más datos que le des?*

El aprendizaje estadístico es la disciplina que se ocupa de recuperar funciones desconocidas a partir de datos. La frase suena modesta. No lo es. Todo instrumento científico, todo modelo predictivo, toda prueba médica descansa en el supuesto de que los patrones observables llevan información sobre una estructura latente: que $Y$ codifica algo sobre $X$ más allá del ruido. La maquinaria formal que vuelve precisa esa idea, junto con los límites fundamentales de lo que se puede aprender, constituye la base del campo.

Este post cubre las ideas centrales del capítulo 2 de *An Introduction to Statistical Learning with Python* (ISLP, Hastie, Tibshirani, James y Taylor), pero con la mirada puesta en lo que el libro deja sin especificar del todo. Derivamos la descomposición sesgo-varianza desde primeros principios, la simulamos empíricamente, la conectamos con las perspectivas bayesiana y frecuentista, y la situamos dentro del problema epistemológico más amplio de la inducción.

**La tesis central:** el trade-off entre sesgo y varianza no es una molestia de ingeniería. Es la expresión matemática de una imposibilidad fundamental: la de aprender de muestras finitas sin supuestos previos. Ningún truco de selección de modelos, ningún esquema de regularización, ningún método de ensamble lo disuelve; solo reacomodan los términos. Entender *por qué* cambiará tu manera de leer cada paper de evaluación de modelos que encuentres.

---

## TL;DR

- El aprendizaje estadístico estima $f$ en $Y = f(X) + \varepsilon$; la predicción minimiza $E[(Y - \hat{f}(X))^2]$; la inferencia pregunta *cómo* afecta $X$ a $Y$
- El **error reducible** $= [f(X) - \hat{f}(X)]^2$ desaparece con una $f$ perfecta; el **error irreducible** $= \text{Var}(\varepsilon)$ nunca lo hace
- Descomposición sesgo-varianza: $\text{MSE}(\hat{f}(x_0)) = \text{Var}(\hat{f}(x_0)) + [\text{Sesgo}(\hat{f}(x_0))]^2 + \text{Var}(\varepsilon)$
- En los datos de diabetes (solo con el índice de masa corporal, BMI), más flexibilidad no rinde: el MSE de prueba más bajo con bootstrap está en el grado 1, y al llegar al grado 12 la varianza explota en los bordes de los datos
- El **clasificador de Bayes** alcanza el mínimo error de prueba posible, pero exige conocer $Pr(Y=j \mid X=x_0)$, que nunca conocemos
- KNN aproxima el clasificador de Bayes: $\hat{f}(x_0) = \frac{1}{K}\sum_{x_i \in \mathcal{N}_0} y_i$; $K$ pequeño → varianza alta, $K$ grande → sesgo alto
- **Datasets:** Advertising (TV + Radio + Newspaper → Sales), diabetes de sklearn, Iris de sklearn
- Las particiones estratificadas pueden reducir la varianza de la evaluación, pero la ganancia no está garantizada: en Advertising, σ(MSE) bajó un 11,8 % con una semilla y subió un 17,0 % con otra
- La varianza punto a punto es heterocedástica: máxima en los extremos con pocos datos, mínima en el centro del entrenamiento
- Cuando Var es una parte minúscula del error en el modelo óptimo, tener más datos no ayudará mucho: lo que queda es sesgo, ruido o ambos, y el error de prueba por sí solo no puede decirte cuál
- Que el coeficiente de Newspaper se desvanezca es un problema de confusión: $E[Y|T=1] - E[Y|T=0] \neq$ efecto causal cuando $T \not\perp (Y(0), Y(1))$; asociación ≠ causalidad, y esa brecha tiene un nombre formal: sesgo de selección
- **Double ML** (Frisch-Waugh-Lovell + LASSO) estima efectos causales en alta dimensión: residualiza tanto $Y$ como $T$ sobre los controles $X$ antes de la regresión; la maquinaria de predicción se pone al servicio de la identificación causal
- La estimación **doblemente robusta** del ATE es válida cuando *al menos uno* de los dos modelos, el de resultado o el de propensión, está bien especificado: la flexibilidad del ML sirve ahora como seguro contra la mala especificación del modelo

---

## ¿Qué es el aprendizaje estadístico?

### El planteamiento formal

Observamos $n$ datos $\{(x_1, y_1), \ldots, (x_n, y_n)\}$, donde cada $x_i \in \mathbb{R}^p$ es un vector de $p$ predictores e $y_i \in \mathbb{R}$ (o un conjunto discreto de etiquetas) es la respuesta. Suponemos:

$$Y = f(X) + \varepsilon$$

donde:
- $f : \mathbb{R}^p \to \mathbb{R}$ es una función **fija pero desconocida** que captura la relación sistemática
- $\varepsilon$ es un **término de error aleatorio**, independiente de $X$, con $E[\varepsilon] = 0$ y $\text{Var}(\varepsilon) = \sigma^2$

El aprendizaje estadístico es el problema de estimar $f$ a partir de los datos observados. Este planteamiento, de una sencillez engañosa, contiene todos los problemas de regresión, clasificación y estimación de densidad del campo.

### Dos objetivos fundamentalmente distintos

El objetivo determina el método. Siempre.

La **predicción** trata a $f$ como una caja negra: queremos que $\hat{Y} = \hat{f}(X)$ sea exacta y no nos importa si $\hat{f}$ es interpretable. Una red neuronal que predice la mortalidad en la UCI durante las próximas 24 horas a partir de 200 señales fisiológicas es un problema de predicción. El médico necesita el número, no el mecanismo.

La **inferencia** trata a $f$ como una ventana a la estructura causal: queremos entender *qué* predictores afectan a $Y$, *cuánto* y *en qué dirección*. ¿Aumentar 1.000 dólares el presupuesto de publicidad en TV aumenta las ventas? ¿En cuánto, si Radio se mantiene constante? Aquí la interpretabilidad no es un extra agradable: es todo el asunto.

La tensión entre estos objetivos es real e inevitable. Un modelo puede ser a la vez máximamente exacto y máximamente opaco (redes neuronales). O interpretable y modestamente exacto (regresión lineal). El arte está en saber en qué régimen vive tu problema.

### Error reducible frente a error irreducible

Dado cualquier estimador $\hat{f}$, el error de predicción esperado en el punto $x$ se descompone así:

$$E[(Y - \hat{f}(X))^2] = \underbrace{[f(X) - \hat{f}(X)]^2}_{\text{Reducible}} + \underbrace{\text{Var}(\varepsilon)}_{\text{Irreducible}}$$

El **error reducible** mide qué tan lejos está nuestra estimación de la $f$ verdadera. Con un modelo mejor o con más datos puede acercarse a cero, en principio. El **error irreducible** $\sigma^2$ es la varianza del proceso de ruido. Ningún estimador puede hacerlo mejor, por complejo que sea y por muchos datos que tengas. Es el piso de la incertidumbre de la predicción.

Esta descomposición tiene una implicación filosófica afilada: **ni siquiera un modelo perfecto puede predecir a la perfección**. Si el proceso que genera los datos contiene aleatoriedad genuina (ruido de medición, variables de confusión sin medir, estocasticidad a nivel cuántico), el error de predicción persiste. La pregunta es cuánto del error *reducible* podemos eliminar con los datos que tenemos.

Piensa en el pronóstico del tiempo. Los mejores modelos meteorológicos numéricos del mundo, alimentados con todas las mediciones atmosféricas disponibles, siguen sin poder decirte con certeza si lloverá en tu ciudad el próximo martes. No porque los modelos sean imperfectos (aunque lo son), sino porque la atmósfera es un sistema caótico: pequeñas perturbaciones en las condiciones iniciales se acumulan hasta convertirse en grandes errores de predicción en una escala de días. Ese caos inherente a la atmósfera es error irreducible. No es un fallo del modelo. Es el piso de lo que cualquier pronóstico puede lograr, y no se mueve por muchas observaciones satelitales que agregues.

---

## Estimar f: enfoques paramétricos y no paramétricos

### Enfoques paramétricos

Un **modelo paramétrico** supone que $f$ tiene una forma funcional específica, gobernada por un vector finito de parámetros $\theta \in \mathbb{R}^k$. El ejemplo canónico es el modelo lineal:

$$f(X) = \beta_0 + \beta_1 X_1 + \beta_2 X_2 + \cdots + \beta_p X_p$$

La estimación se reduce a encontrar $\hat{\beta}$ a partir de los datos, un problema de $k$ dimensiones sin importar cuántos puntos tengamos. Esa es la ventaja paramétrica: la **reducción de dimensionalidad**. Cambiamos el problema de dimensión infinita de estimar una función desconocida por el problema de dimensión finita de estimar $k$ números.

El riesgo: si la forma supuesta no aproxima bien a la $f$ verdadera, el modelo sufre un **error de especificación** (una forma de sesgo). Te estás comprometiendo con una forma antes de ver el panorama completo.

### Enfoques no paramétricos

Los **modelos no paramétricos** no hacen ningún supuesto explícito sobre la forma de $f$. Dejan hablar a los datos. El costo: sin supuestos necesitas *más* datos para estimar $f$ de forma fiable, y corres siempre el riesgo de **overfitting**, es decir, de ajustar el ruido del conjunto de entrenamiento en lugar de la señal.

### Python: OLS en el dataset Advertising

El dataset Advertising contiene 200 mercados con presupuestos de publicidad en TV, Radio y Newspaper (en miles de dólares) y Sales (en miles de unidades). Ajustamos un modelo lineal con `statsmodels`:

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

**Salida:**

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

Mira lo que acaba de pasar. Incluimos los tres canales de publicidad y le preguntamos a OLS: *¿cuál es el efecto condicional de cada uno si los demás se mantienen fijos?* La respuesta inquieta justo por donde debe.

**Newspaper no es estadísticamente significativo** ($p = 0.860$). Su intervalo de confianza del 95 % abarca $[-0.013, 0.011]$: los datos no informan nada sobre el signo del efecto de Newspaper. Esto ya sorprende si antes habías mirado la correlación marginal entre el gasto en Newspaper y Sales (que es positiva). Pero la revelación más profunda está en el signo mismo.

El coeficiente de Newspaper es **prácticamente cero** (−0,001) pese a una correlación marginal positiva con Sales (0,228). Por sí solo, Newspaper tiene una pendiente de 0,055; con Radio en el modelo, esa pendiente se desvanece. El signo menos no debe leerse como un daño, porque el intervalo incluye el cero. ¿Por qué se desvanece? Porque los presupuestos de Radio y Newspaper están correlacionados (0,354): los mercados que gastan mucho en uno tienden a gastar mucho en el otro. Por sí solo, Newspaper estaba cobrando un mérito que era de Radio.

Es la historia de una variable omitida, pero apunta a algo más profundo. El modelo nos está diciendo que *los efectos parciales no son efectos marginales*: lo que Newspaper le «hace» a Sales con Radio fija es completamente distinto de lo que Newspaper le «hace» a Sales cuando Radio puede variar libremente con él. Esta distinción no es una rareza de este dataset; es un rasgo inevitable de cualquier regresión observacional con predictores correlacionados.

Desde el punto de vista de una decisión de negocio: un gerente que mire solo la correlación marginal aumentaría el presupuesto de Newspaper junto con el de Radio, a la espera de una mejora. El modelo OLS dice: *dado lo que TV y Radio ya explican, no hay evidencia de que Newspaper agregue algo*. La recomendación práctica es reasignar el presupuesto de Newspaper a TV o Radio, donde los efectos condicionales son grandes y están estimados con precisión. Pero fíjate bien: sigue siendo una recomendación asociativa, no causal. La sección siguiente hará formal esa distinción.

$R^2 = 0.897$ significa que el modelo explica el 89,7 % de la varianza de Sales. En contraste, el 10,3 % restante refleja dos cosas fundamentalmente distintas: *error reducible* por variables omitidas (presupuestos de la competencia, precios, estacionalidad) y *error irreducible* por la aleatoriedad genuina de los resultados del mercado. Sin observaciones replicadas en la misma combinación $(TV, Radio, Newspaper)$, en distintos mercados o períodos, no podemos separar estas dos fuentes. Es una limitación fundamental de los datos observacionales de corte transversal, algo que el estadístico $R^2$ por sí solo no puede revelar.

### Del coeficiente a la causa: el problema de la identificación

La desaparición del efecto de Newspaper no es solo una curiosidad estadística. Es la puerta de entrada a una de las distinciones conceptuales con más consecuencias en la ciencia de datos aplicada: la diferencia entre una asociación y un efecto causal.

El coeficiente de OLS nos dice: *condicionado a TV y Radio*, un aumento de mil dólares en el presupuesto de Newspaper se asocia con un cambio de $-0.001$ miles de unidades en Sales, es decir, más o menos una unidad menos, e indistinguible de cero. Pero «se asocia con» no es lo mismo que «causa». Para afirmar un efecto causal tenemos que responder una pregunta contrafactual: *¿cuáles habrían sido las ventas de ese mismo mercado si el presupuesto de Newspaper fuera 1.000 dólares menor y todos los demás factores se mantuvieran exactamente iguales?*

Esa pregunta tiene un marco formal: el **modelo de resultados potenciales de Rubin**. Para cada mercado $i$, define:

- $Y_i(1)$ = Sales si el mercado está «tratado» (gasto alto en Newspaper)
- $Y_i(0)$ = Sales si el mercado está «sin tratar» (gasto bajo en Newspaper)

El **resultado observado** los combina mediante la asignación del tratamiento $T_i \in \{0,1\}$:

$$Y_i = T_i \cdot Y_i(1) + (1 - T_i) \cdot Y_i(0)$$

Este es el **problema fundamental de la inferencia causal**: para cada unidad observamos solo uno de los dos, $Y_i(0)$ o $Y_i(1)$, nunca ambos. El efecto causal para la unidad $i$ es $Y_i(1) - Y_i(0)$, una cantidad que nunca podemos calcular directamente.

Lo que sí podemos definir son estimandos a nivel de población:

$$\text{ATE} = E[Y(1) - Y(0)] \quad \text{(efecto promedio del tratamiento)}$$
$$\text{ATT} = E[Y(1) - Y(0) \mid T = 1] \quad \text{(efecto promedio del tratamiento en los tratados)}$$

La comparación ingenua $E[Y \mid T=1] - E[Y \mid T=0]$, la que calcularías con solo comparar mercados de gasto alto y bajo en Newspaper, es igual al ATT únicamente cuando el tratamiento es independiente de los resultados potenciales: $T \perp (Y(0), Y(1))$. En los datos de Advertising, esa condición casi seguro no se cumple. Los mercados que gastan mucho en Newspaper son sistemáticamente distintos de los que gastan poco: probablemente más grandes, más urbanos y con trayectorias de ventas de base diferentes. Eso es el **sesgo de selección**.

A partir del marco de resultados potenciales podemos descomponer la comparación ingenua en un efecto causal más un término de sesgo:

$$\underbrace{E[Y \mid T=1] - E[Y \mid T=0]}_{\text{Asociación ingenua}} = \underbrace{ATT}_{\text{Efecto causal}} + \underbrace{E[Y(0) \mid T=1] - E[Y(0) \mid T=0]}_{\text{Sesgo de selección}}$$

El término de sesgo de selección mide la *diferencia de base* entre las unidades tratadas y las no tratadas: qué tan distintos habrían sido los mercados de gasto alto en Newspaper de los de gasto bajo aunque ninguno hubiera publicado un solo anuncio en periódicos. Si los mercados más grandes anuncian más en periódicos y además venden más con independencia de la publicidad, este término es positivo y la comparación ingenua sobreestima el verdadero efecto causal de Newspaper.

La solución estándar es el **supuesto de independencia condicional (CIA, por sus siglas en inglés)**: dadas las covariables observadas $X$, la asignación del tratamiento es independiente de los resultados potenciales:

$$Y(0), Y(1) \perp T \mid X$$

Bajo CIA, el efecto promedio condicional del tratamiento queda identificado:

$$E[Y \mid X, T=1] - E[Y \mid X, T=0] = \text{ATE}(X)$$

En el contexto de OLS: $\alpha$ en $Y = \alpha T + X\beta + \varepsilon$ identifica el efecto causal de $T$ bajo CIA, es decir, solo si las covariables incluidas $X$ bloquean todos los caminos de puerta trasera (backdoor paths) de $T$ a $Y$. Que TV y Radio basten como controles depende de un conocimiento del dominio que no podemos derivar solo de los datos.

*El coeficiente de OLS es un número real que podemos calcular con precisión. Que represente un efecto causal depende de supuestos externos al modelo, y eso no es un defecto de OLS. Es un límite estructural de lo que los datos observacionales pueden decirnos, sin importar el estimador que usemos.*

---

## El trade-off entre sesgo y varianza

Esta sección es el corazón del post. Léela despacio.

### La descomposición completa

Para un punto de prueba fijo $x_0$, el MSE de prueba esperado sobre conjuntos de entrenamiento repetidos de tamaño $n$ es:

$$E\left[(y_0 - \hat{f}(x_0))^2\right] = \underbrace{\text{Var}\left(\hat{f}(x_0)\right)}_{\text{Varianza}} + \underbrace{\left[\text{Sesgo}\left(\hat{f}(x_0)\right)\right]^2}_{\text{Sesgo}^2} + \underbrace{\text{Var}(\varepsilon)}_{\text{Irreducible}}$$

Donde:
- **Varianza** $= E\left[\hat{f}(x_0)^2\right] - \left(E\left[\hat{f}(x_0)\right]\right)^2$: cuánto fluctúa $\hat{f}$ entre distintos conjuntos de entrenamiento
- **Sesgo** $= E\left[\hat{f}(x_0)\right] - f(x_0)$: brecha sistemática entre la predicción promedio y la verdad
- $y_0 = f(x_0) + \varepsilon_0$ con $E[\varepsilon_0] = 0$

**Esbozo de la derivación.** Sean $\hat{f} = \hat{f}(x_0)$, $f = f(x_0)$, $\bar{f} = E[\hat{f}]$. Entonces:

$$E\left[(y_0 - \hat{f})^2\right] = E\left[(f + \varepsilon - \hat{f})^2\right]$$
$$= E\left[(f - \hat{f})^2\right] + 2E\left[\varepsilon(f - \hat{f})\right] + E[\varepsilon^2]$$
$$= E\left[(f - \hat{f})^2\right] + \sigma^2 \quad \text{(porque } \varepsilon \perp \hat{f}\text{)}$$

Luego:
$$E\left[(f - \hat{f})^2\right] = E\left[(f - \bar{f} + \bar{f} - \hat{f})^2\right] = (f - \bar{f})^2 + E\left[(\hat{f} - \bar{f})^2\right]$$
$$= \text{Sesgo}^2 + \text{Var}(\hat{f})$$

*En palabras sencillas: el error de todo modelo se descompone en tres partes: cuánto se equivoca en promedio (sesgo), cuánto fluctúan sus predicciones entre distintos conjuntos de entrenamiento (varianza) y cuánto ruido tiene el mundo mismo (error irreducible). Puedes intervenir en las dos primeras. La tercera no la puedes tocar.*

Esto no es solo una identidad algebraica. Dice que **ningún estimador puede tener a la vez sesgo cero y varianza cero cuando se entrena con datos finitos**. Reducir el sesgo suele exigir un modelo más flexible, y eso aumenta la varianza. Ese es el trade-off fundamental.

### Intuición

- **Sesgo alto, varianza baja**: un modelo rígido (por ejemplo, $f(x) = \beta_0 + \beta_1 x$ cuando la verdad es no lineal). Falla el blanco siempre en la misma dirección. Estable pero equivocado.
- **Sesgo bajo, varianza alta**: un modelo flexible (por ejemplo, un polinomio de grado 15). Puede dar en el blanco en promedio, pero sus predicciones individuales se dispersan muchísimo según los datos de entrenamiento que vio. Exacto en esperanza, poco fiable en la práctica.
- **Error irreducible**: siempre está ahí. No se puede reducir.

El modelo óptimo minimiza la *suma* de sesgo² + varianza, no cada término por separado.

### Python: simular el trade-off

Simulamos la descomposición directamente con regresión polinómica de los grados 1 a 15 sobre el dataset de diabetes:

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

**Salida:**

```
Optimal polynomial degree: 1
Min test MSE: 3904.16
At degree 1: Bias²=3881.74, Var=22.42
```

![Trade-off entre sesgo y varianza: Sesgo² y varianza según el grado del polinomio en el dataset de diabetes](/tidytuesday/2026-03-12-statistical-learning/bias_variance_tradeoff.png)

**Solo el 0,6 % del MSE de prueba de este modelo es varianza.** En el grado óptimo, que es 1: Var = 22 de 3.904. El modelo no oscila entre distintos conjuntos de entrenamiento, y eso tiene una implicación práctica directa: agregar más datos de entrenamiento apenas mejoraría el rendimiento.

¿Y el otro 99,4 %? El código lo etiqueta como Bias², pero mira qué compara: la predicción media contra `y_test`, que contiene ruido. En datos reales nunca observamos $f(x_0)$, así que ese término es **sesgo² más error irreducible**, inseparables aquí. Llamarlo todo «sesgo» sería un error.

Con esta variable no hay forma de U que admirar: el error total es mínimo en el modelo más simple y crece desde ahí, porque cada grado extra agrega varianza sin quitar suficiente sesgo. La U es el patrón clásico, no una ley que todo dataset deba obedecer.

El piso lo pone lo que el BMI por sí solo puede decir sobre la progresión de la enfermedad. Subir el grado no lo baja, así que el siguiente paso razonable no es una curva más flexible sobre la misma variable, sino más información: el dataset tiene otras nueve variables que dejamos fuera para poder dibujar una gráfica de una dimensión.

El diagnóstico general es este: **cuando la varianza es una parte minúscula del error en la complejidad óptima, no tienes un problema de tamaño de datos**. Las curvas de aprendizaje muestran lo mismo desde otro ángulo: el MSE de entrenamiento y el de prueba convergen rápido y se estabilizan. Si ese piso es sesgo (un modelo mejor podría bajarlo) o ruido (nada puede) es una pregunta que este experimento no puede responder. *Más datos cierran la brecha de la varianza; no pueden bajar el piso.*

### Ver lo que «varianza» significa en realidad

La descomposición sesgo-varianza cuantifica la varianza con un solo número: la desviación cuadrática promedio de $\hat{f}(x_0)$ respecto de su media entre conjuntos de entrenamiento. Pero el número esconde *qué aspecto tiene* la varianza. El spaghetti plot lo hace concreto.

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

**Salida:**

```
Degree  1: center=7.9, -2σ=24.4, +2σ=42.7, max=108
Degree  5: center=25.1, -2σ=204.7, +2σ=91.3, max=1.01e+04
Degree 12: center=39.5, -2σ=178.0, +2σ=144.8, max=1.46e+09
```

![Spaghetti plot: cada curva es un conjunto de entrenamiento bootstrap, grados 1, 5 y 12](/tidytuesday/2026-03-12-statistical-learning/spaghetti_variance.png)

![Varianza punto a punto: máxima en los extremos con pocos datos, mínima en el centro del entrenamiento](/tidytuesday/2026-03-12-statistical-learning/pointwise_variance.png)

El spaghetti plot vuelve concreto el concepto abstracto: la varianza es, literalmente, la separación visual entre las curvas cuando reentrenas el modelo con datos distintos. En el grado 1, unas rectas casi paralelas confirman la estabilidad del modelo: dibuja casi la misma curva sin importar qué remuestreo de las 442 observaciones haya visto. En el grado 5 aparece una dispersión moderada. En el grado 12 las curvas divergen de forma drástica y a veces, en los extremos, se disparan muy lejos del rango de los datos.

La gráfica de varianza punto a punto revela algo que la curva agregada de sesgo-varianza oculta: **la varianza es heterocedástica a lo largo del espacio de entrada**. Cuando $x_0$ está dentro de la región densa del entrenamiento, hasta un polinomio de grado 12 tiene una varianza modesta: hay suficientes datos locales para restringirlo. En los extremos, donde los datos escasean, la varianza crece en todos los grados, y en los modelos flexibles explota. Por eso las predicciones cerca de la frontera de los datos de entrenamiento son sistemáticamente menos fiables, y por eso extrapolar siempre es más arriesgado que interpolar.

> En el grado 12, la varianza punto a punto a ±2σ de la media es unas 4 veces la del centro. En el BMI máximo observado es millones de veces mayor: ahí la curva cuelga de un puñado de puntos. El modelo es fiable en el medio y poco fiable en los bordes, un patrón invisible en la descomposición agregada del MSE.

### Lo que el libro no dice

El trade-off entre sesgo y varianza suele presentarse como una guía práctica para seleccionar modelos. Es algo más fundamental que eso.

La descomposición tiene un pariente cercano en el **teorema no free lunch**: en promedio sobre todas las distribuciones posibles que pueden generar los datos, ningún algoritmo de aprendizaje supera a otro. La flexibilidad ayuda en problemas con estructura; la rigidez ayuda cuando la estructura es simple. Como nunca conocemos la estructura verdadera, siempre estamos haciendo una apuesta.

Con más precisión, el trade-off se conecta con la **teoría de la regularización**: todo regularizador (la penalización ridge, lasso, weight decay, dropout) es un supuesto previo sobre $f$. Elegir la fuerza de la regularización es elegir en qué punto de la frontera sesgo-varianza te ubicas. El machine learning bayesiano lo hace explícito; los métodos frecuentistas lo dejan implícito. Pero la elección siempre está ahí.

---

## El clasificador de Bayes

### Definición

En clasificación, la regla de decisión óptima en el punto $x_0$ es:

$$\hat{Y}(x_0) = \arg\max_j\; Pr(Y = j \mid X = x_0)$$

Esta regla, el **clasificador de Bayes**, asigna cada observación a la clase más probable dados sus predictores. Se puede demostrar que es óptima: ningún clasificador puede lograr una tasa de error de prueba más baja *en esperanza* sobre la distribución que genera los datos. Su tasa de error se llama **tasa de error de Bayes**:

$$\text{Tasa de error de Bayes} = 1 - E_{X}\left[\max_j Pr(Y = j \mid X)\right]$$

Este es el error irreducible de la clasificación: la fracción de la población en la que las dos clases se solapan de verdad en el espacio de $X$, de modo que ni siquiera conocer $X$ a la perfección determina $Y$.

### Por qué es inalcanzable

El clasificador de Bayes exige conocer $Pr(Y = j \mid X = x_0)$ con exactitud para cada $x_0$. Esa es la distribución posterior de la clase dadas las variables. En la práctica nunca la conocemos: la estimamos a partir de los datos.

Todo algoritmo de clasificación es un intento de aproximar la frontera de decisión de Bayes. La regresión logística supone que la frontera es lineal en los log-odds. QDA supone que es cuadrática. Las redes neuronales la aproximan tan bien como se quiera a medida que crecen su profundidad y su anchura, pero a costa de varianza, interpretabilidad y gasto computacional.

La tasa de error de Bayes sirve como punto de calibración: si tu error de prueba la supera por mucho, hay margen para mejorar. Si la iguala, estás extrayendo toda la señal recuperable de $X$.

---

## K vecinos más cercanos (KNN)

### Definición formal

Para un punto de prueba $x_0$, la regresión KNN con un vecindario de tamaño $K$ produce:

$$\hat{f}(x_0) = \frac{1}{K} \sum_{x_i \in \mathcal{N}_0} y_i$$

donde $\mathcal{N}_0 = \{x_{(1)}, x_{(2)}, \ldots, x_{(K)}\}$ son los $K$ puntos de entrenamiento más cercanos a $x_0$ en el espacio de variables (normalmente con distancia euclidiana).

En clasificación, la predicción es el voto mayoritario de los $K$ vecinos:

$$\hat{Y}(x_0) = \arg\max_j \frac{1}{K}\sum_{x_i \in \mathcal{N}_0} \mathbf{1}(y_i = j)$$

### KNN como aproximación del clasificador de Bayes

Cuando $K \to 1$, el estimador KNN se vuelve máximamente flexible: cada punto de entrenamiento es su propia predicción, el error de entrenamiento es cero, pero la varianza es máxima. Cuando $K \to n$ (todos los puntos de entrenamiento), el estimador converge a la media global: sesgo máximo, varianza mínima. El $K$ óptimo está entre esos extremos.

Lo crucial es que, cuando $n \to \infty$ con $K/n \to 0$ y $K \to \infty$, el clasificador KNN converge al clasificador de Bayes. Si nunca te has detenido a pensar que esto es extraño, detente aquí un momento.

KNN no tiene parámetros que estimar. Su paso de «entrenamiento» consiste por completo en guardar los datos y no hacer nada más. No supone nada sobre la distribución de $Y$. No supone nada sobre la forma de $f$: ni linealidad, ni suavidad, ni separabilidad. En el sentido más literal, aquí no hay modelo. Solo un algoritmo de búsqueda perezoso.

Y aun así, con suficientes datos, converge al óptimo teórico. Al techo exacto de rendimiento que solo puede alcanzar un oráculo que conoce la verdadera posterior $Pr(Y=j \mid X=x_0)$ en cada punto del espacio. Un algoritmo sin parámetros, sin distribución y sin modelo iguala asintóticamente el rendimiento de un oráculo probabilístico perfecto.

Ese es el resultado notable. La trampa, como siempre, vive en «asintóticamente»: la cantidad de datos necesaria para lograr vecindarios locales densos crece exponencialmente con la dimensión $p$. Es la **maldición de la dimensionalidad**.

### Python: KNN en Iris, para ver la flexibilidad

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

**Salida:**

```
Optimal K: 29
Min CV error: 0.1867
K=1 training error: 0.0800
K=50 training error: 0.2067
```

![KNN: error de entrenamiento frente a error de CV y frontera de decisión en Iris (2 variables)](/tidytuesday/2026-03-12-statistical-learning/knn_iris.png)

En teoría, el clasificador con $K=1$ es un memorizador perfecto con error de entrenamiento cero. Aquí llega al 8 %, y la razón es instructiva: diez pares de medidas de sépalo aparecen en flores de especies distintas, así que ni memorizar las separa. Sus fronteras de decisión son irregulares, muy sensibles a puntos individuales. Aumentar $K$ suaviza la frontera y cambia esa exactitud de interpolación por una mejor generalización: el error de CV pasa del 28 % con $K=1$ al 18,7 % en el óptimo. Es la perilla sesgo-varianza, concreta y visible.

Mira lo que revela el K óptimo. Cada fold entrena con 120 flores, así que K=29 significa que el clasificador consulta cerca de una cuarta parte de ellas en cada predicción. Aunque parezca contraintuitivo, es un valor grande para un dataset tan estudiado como Iris. En un problema con clases bien separadas, K=1 debería destacar: si las clases son claramente distintas en el espacio de variables, el vecino más cercano casi siempre es de la clase correcta. Que K=29 supere a K=1 sugiere que las clases de Iris **se solapan de verdad** en el espacio 2D (longitud del sépalo, ancho del sépalo) que usamos aquí. El K óptimo te está diciendo algo sobre la geometría de los datos, no es solo una perilla que ajustas. Pero no tomes el 29 exacto al pie de la letra: la curva es ruidosa y varios valores cercanos están prácticamente empatados.

El error de CV del 18,7 % apunta en la misma dirección: es malo para lo habitual en Iris. La versión de 2 variables que usamos aquí descarta la longitud y el ancho del pétalo, que llevan mucha más señal para discriminar las clases que las dimensiones del sépalo. Es un recordatorio práctico sobre la reducción de dimensionalidad: quitar variables siempre tiene un costo en clasificación si las variables descartadas llevan señal relevante para la clase. El «modelo más simple para poder visualizar» cuesta 16 puntos porcentuales de exactitud, como muestra el bloque siguiente.

Para que el contraste sea concreto, esto repite el experimento con las 4 variables:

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

**Salida:**

```
4-feature KNN — Optimal K: 5
4-feature KNN — Min CV error: 0.0267
2-feature KNN — Min CV error: 0.1867
Accuracy gain from adding petal features: 0.1600
```

El error baja del 18,7 % al 2,7 %. El mismo algoritmo y las mismas flores: casi toda la diferencia es la información que descartamos al limitarnos a las medidas del sépalo.

Un detalle sobre los folds: con un clasificador, `cv=5` ya usa folds estratificados en scikit-learn, así que los dos experimentos conservan las proporciones de las clases. Lo que agrega el `StratifiedKFold` explícito es barajar con una semilla fija. Y en ambos casos el error reportado es ligeramente optimista, porque elegimos K y reportamos su error sobre los mismos folds.

### La maldición de la dimensionalidad

La convergencia de KNN al clasificador de Bayes depende de tener vecindarios locales densos. En $p$ dimensiones, el volumen de una bola de radio $r$ escala como $r^p$. Para capturar una fracción fija $q$ de los datos de entrenamiento dentro de una bola alrededor de $x_0$, el radio necesario $r$ cumple:

$$r \sim q^{1/p}$$

Para $p = 10$ y $q = 0.01$, esto da $r \approx 0.63$: tienes que abarcar más de la mitad del rango de cada variable para encontrar el 1 % de los datos. El «vecindario» ya no es local. Las predicciones de KNN se degradan hacia la media global y la aproximación al clasificador de Bayes se rompe.

Por eso el aprendizaje estadístico en $p$ dimensiones no puede simplemente escalar las intuiciones de 1 dimensión. Es un problema distinto.

---

## Predicción frente a inferencia: una tensión práctica

La distinción importa de maneras que los marcos de selección de modelos ocultan.

En **medicina y políticas públicas**, la inferencia es obligatoria. Si un modelo recomienda negar un préstamo, un regulador puede exigir una explicación. Si un modelo asigna respiradores durante una saturación de la UCI, los médicos necesitan saber qué factores clínicos mueven la decisión, tanto para confiar en el modelo como para detectar los modos de fallo que la validación con datos separados no puede ver. Aquí la interpretabilidad es un *requisito legal y ético*, no una preferencia.

En **recomendación y pronóstico**, domina la predicción. Netflix no necesita saber *por qué* te gustará una película, solo que te gustará. El mecanismo es interesante para la investigación, pero irrelevante para la experiencia del usuario. El objetivo es maximizar la exactitud, y cualquier pérdida de interpretabilidad es aceptable si la predicción mejora.

El espectro que va de lo interpretable a lo opaco es, más o menos:

| Modelo | Interpretabilidad | Flexibilidad |
|-------|-----------------|-------------|
| Regresión lineal | Alta | Baja |
| Regresión polinómica | Media | Media |
| Modelos aditivos generalizados (GAM) | Media | Media |
| Árboles de decisión | Media | Media |
| Random Forest | Baja | Alta |
| Gradient Boosting | Baja | Alta |
| Redes neuronales | Muy baja | Muy alta |

Ningún modelo es mejor en todos los casos. La elección correcta depende de la *función de pérdida* del problema en el sentido más amplio, que incluye los costos regulatorios, éticos y científicos.

---

## Evaluación de modelos: error de entrenamiento frente a error de prueba

### Por qué engaña el error de entrenamiento

El MSE de entrenamiento de un modelo siempre disminuye cuando aumenta la complejidad. Un polinomio de grado 200 ajustado a 200 puntos de entrenamiento logra un MSE de entrenamiento de cero por interpolación: es una tabla de consulta, no un modelo. Pero sus predicciones en puntos nuevos son catastróficas.

**El error de entrenamiento no es una estimación del error de generalización.** Mide qué tan bien memorizó el modelo el conjunto de entrenamiento. La diferencia entre el error de entrenamiento y el de prueba, la **brecha de generalización**, es la cantidad de interés fundamental en la evaluación de modelos.

### Python: curvas de aprendizaje en Advertising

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

![Curvas de aprendizaje: lineal frente a polinomio en el dataset Advertising](/tidytuesday/2026-03-12-statistical-learning/learning_curves.png)

La curva de aprendizaje del modelo lineal converge rápido, pero a una meseta más alta: con 160 mercados de entrenamiento, el MSE de entrenamiento es 2,75 y el de prueba 3,07, y el de prueba apenas se ha movido desde 36. El modelo polinómico empieza con un MSE de prueba de 208 con 16 mercados ($n$ pequeño, varianza alta) y termina en 0,74, con 0,58 en entrenamiento. La brecha refleja la contribución de la varianza; el nivel de la meseta refleja sesgo más ruido. Aquí la meseta lineal es claramente sesgo, porque un modelo más flexible queda muy por debajo de ella.

**Una observación clave:** agregar más datos suele ayudar con los modelos de varianza alta (cierra la brecha de generalización). Ayuda poco con los modelos de sesgo alto, cuya meseta la determina la familia del modelo y no el tamaño de la muestra. Esto tiene implicaciones prácticas directas: si tu modelo de sesgo alto ya llegó a su meseta, más datos son una mala inversión; necesitas una mejor familia de modelos.

---

## Muestreo estratificado y evaluación de modelos

Toda partición train/test es una decisión de muestreo. La partición aleatoria simple no garantiza nada sobre la representación de los estratos: si los valores de Sales se concentran en un rango estrecho, o si las etiquetas de clase están desbalanceadas, una partición aleatoria puede producir conjuntos de prueba sistemáticamente más fáciles o más difíciles que la población. La consecuencia no es solo una estimación inexacta en una ejecución; es una *varianza alta de la propia métrica de evaluación*: el número con el que comparas modelos puede fluctuar bastante según el random state que elegiste al llamar a `train_test_split`.

### La estadística

Para una población dividida en $H$ estratos con pesos $W_h = N_h / N$, el **estimador estratificado de la media** es:

$$\bar{y}_{st} = \sum_{h=1}^H W_h \bar{y}_h$$

Su varianza:

$$\text{Var}(\bar{y}_{st}) = \sum_{h=1}^H \frac{W_h^2 \, S_h^2}{n_h}$$

Compárala con la varianza de la muestra aleatoria simple (SRS), $\text{Var}(\bar{y}_{SRS}) = S^2/n$. El estimador estratificado gana siempre que la varianza dentro de los estratos cumpla $S_h^2 < S^2$, es decir, siempre que los estratos sean internamente homogéneos en relación con la población completa. Casi siempre es así cuando los estratos se eligen con sensatez (por ejemplo, cuantiles de Sales, etiquetas de clase, grupos demográficos). Las unidades de un mismo estrato se parecen más entre sí que a las de otros estratos, así que cada estrato aporta menos ruido por observación.

**Posestratificación:** cuando la estratificación se aplica *después* de la partición, por ejemplo, al reponderar predicciones o métricas de evaluación según proporciones conocidas de los estratos, se llama **posestratificación**. Reduce la varianza de la estimación del MSE de prueba sin exigir un diseño experimental balanceado al momento de recolectar los datos. Es útil cuando los datos de entrenamiento se recolectaron sin estratificar (algo común en la práctica), pero la pertenencia a los estratos se puede recuperar después.

### Python: particiones estratificadas frente a aleatorias en Advertising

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

**Salida:**

```
Random split:     mean MSE=3.013, σ=1.065
Stratified split: mean MSE=2.957, σ=0.940
Reduction in σ: 11.8%
```

Una mejora modesta, y depende de la semilla. Este es el mismo experimento, y solo cambia eso:

| Semilla | σ aleatoria | σ estratificada | Cambio en σ |
|---:|---:|---:|---:|
| 0 | 1,065 | 0,940 | −11,8 % |
| 1 | 1,033 | 0,932 | −9,8 % |
| 2 | 1,148 | 0,856 | −25,4 % |
| 3 | 0,957 | 0,832 | −13,1 % |
| 4 | 0,875 | 1,024 | +17,0 % |

> Estratificar por cuartil de Sales redujo σ en cuatro de cinco semillas y la aumentó en la otra. Aquí la estratificación tiende a ayudar, pero el efecto es pequeño comparado con lo que varía la propia σ de una semilla a otra.

Tiene sentido: estratificamos por Sales, pero lo que promedia el MSE de prueba son los *errores al cuadrado*, y saber el cuartil de ventas de un mercado dice apenas un poco sobre cuánto se equivoca ahí el modelo. La estratificación ayuda en la medida en que los estratos explican aquello que estás midiendo.

![Varianza de la evaluación: partición aleatoria frente a estratificada en 200 repeticiones](/tidytuesday/2026-03-12-statistical-learning/stratified_split_mse.png)

Esto importa al comparar modelos. Si el modelo A logra MSE = 2,10 y el modelo B logra MSE = 2,05 en una sola partición aleatoria, esa diferencia de 0,05 no dice nada cuando σ ronda 1. Estratificar no la rescata: σ sigue siendo 0,94. Lo que sí ayuda es comparar los dos modelos en las *mismas* particiones, muchas veces, y mirar la distribución de las diferencias pareadas. El protocolo de muestreo determina qué conclusiones respalda la evaluación.

### Por qué esto se conecta con el trade-off entre sesgo y varianza

La varianza del estimador del MSE de prueba es, a su vez, un problema de sesgo-varianza. Queremos una estimación de baja varianza del verdadero error de generalización. La partición aleatoria simple es un estimador insesgado pero de varianza alta de esa cantidad. La estratificación es una técnica de reducción de varianza que no se aplica al modelo, sino a la *evaluación*. La misma lógica que motiva la regularización de polinomios (aceptar un poco de sesgo para reducir la varianza de $\hat{f}$) motiva la estratificación en el diseño de la evaluación, con la diferencia de que la estratificación proporcional prácticamente no introduce sesgo, así que hay poco que perder al usarla, incluso cuando la ganancia es pequeña.

---

## Conexiones más allá del libro

### Predecir no es explicar: donde el ML se encuentra con la inferencia causal

Todos los modelos de este post (OLS, regresión polinómica, KNN) son máquinas de asociación. Aprenden patrones de los datos y los proyectan hacia adelante. Lo que no pueden hacer, por estructura, es responder una pregunta de la forma: *«¿Qué pasaría si interviniéramos?»* No es una limitación que podamos eliminar con ingeniería. Es una distinción categórica.

Judea Pearl lo formaliza con la **jerarquía causal**: tres niveles de preguntas que los datos por sí solos no pueden fundir en uno:

| Nivel | Consulta | Ejemplo |
|-------|-------|---------|
| *Ver* (observacional) | $P(Y \mid X=x)$ | ¿Los pacientes que toman aspirina tienen menos dolores de cabeza? |
| *Hacer* (intervencional) | $P(Y \mid do(X=x))$ | ¿Dar aspirina *causaría* menos dolores de cabeza? |
| *Imaginar* (contrafactual) | $P(Y_x \mid X=x')$ | ¿Se habría recuperado *este paciente* si le hubiéramos dado aspirina? |

El aprendizaje estadístico opera por completo en el nivel 1. La inferencia causal opera en los niveles 2 y 3. Un modelo entrenado con datos observacionales no puede subir esta escalera por sí mismo.

**Por qué el ML no puede subir la escalera solo.** Un modelo predictivo usará fielmente cualquier variable correlacionada con $Y$, incluidos mediadores, colisionadores y proxies de variables de confusión. Sus predicciones pueden ser excelentes mientras su interpretación causal es completamente errónea. Piensa en la asignación de patrullas policiales: los departamentos despliegan más agentes en las zonas de mayor criminalidad. Un modelo predictivo entrenado con esos datos aprenderá que la presencia policial *predice* el crimen. En la dirección equivocada. El modelo identificó correctamente una asociación; la asociación surge de la selección, no de la causalidad.

**Double ML como puente.** El teorema de Frisch-Waugh-Lovell (FWL), un resultado clásico de la econometría, ofrece una conexión rigurosa entre la maquinaria de predicción y la estimación causal. Establece que el coeficiente $\alpha$ del tratamiento $T$ en el modelo:

$$Y = \alpha T + X\beta + \varepsilon$$

se puede recuperar así:
1. Residualizar el resultado: $\tilde{Y} = Y - E[Y \mid X]$
2. Residualizar el tratamiento: $\tilde{T} = T - E[T \mid X]$
3. Hacer la regresión de $\tilde{Y}$ sobre $\tilde{T}$: $\hat{\alpha} = \text{Cov}(\tilde{Y}, \tilde{T}) / \text{Var}(\tilde{T})$

El teorema FWL dice: *el coeficiente causal del tratamiento es igual al coeficiente de la regresión del residuo de Y sobre el residuo de T, después de proyectar fuera de ambos los controles X*. De forma intuitiva, estás preguntando: una vez quitado todo lo que los controles explican tanto del resultado como del tratamiento, ¿qué queda en la relación entre ellos?

**Double Lasso** (Belloni, Chernozhukov y Hansen, 2014), en su versión de partialling-out, reemplaza la proyección lineal por LASSO y permite la estimación causal en escenarios de alta dimensión, donde $p > n$ hace inviable el OLS estándar:

1. Ajusta un LASSO de $Y$ sobre $X$; calcula los residuos $\tilde{Y}$
2. Ajusta un LASSO de $T$ sobre $X$; calcula los residuos $\tilde{T}$
3. Haz la regresión de $\tilde{Y}$ sobre $\tilde{T}$ para obtener $\hat{\alpha}$

La propiedad clave: al usar LASSO en los modelos auxiliares (las proyecciones sobre $X$, los nuisance models), Double Lasso logra una inferencia válida sobre $\alpha$ aunque la selección de controles sea imperfecta, siempre que los controles relevantes estén entre los candidatos. Aquí la flexibilidad del ML sirve directamente a la identificación causal.

**Estimación doblemente robusta.** Un enfoque complementario combina un modelo de resultado y un modelo de propensity score. Define $\mu_t(X) = E[Y \mid X, T=t]$ y $p(X) = P(T=1 \mid X)$. El estimador doblemente robusto del ATE es:

$$\widehat{\text{ATE}}_{DR} = \frac{1}{n}\sum_i \left[ \frac{T_i(Y_i - \hat{\mu}_1(X_i))}{\hat{p}(X_i)} + \hat{\mu}_1(X_i) \right] - \frac{1}{n}\sum_i \left[ \frac{(1-T_i)(Y_i - \hat{\mu}_0(X_i))}{1-\hat{p}(X_i)} + \hat{\mu}_0(X_i) \right]$$

Su propiedad clave: si *al menos uno* de los dos modelos auxiliares ($\hat{\mu}_t$ o $\hat{p}$) está bien especificado, el estimador es consistente para el ATE. ¿El modelo de resultado está mal? No pasa nada, siempre que la propensión esté bien. ¿La propensión está mal? No pasa nada, siempre que el modelo de resultado esté bien. Este seguro «doblemente robusto» es la razón por la que los estimadores DR son la opción por defecto en los pipelines modernos de inferencia causal.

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

**Salida:**

```
True ATE:         2.00
Naive estimate:   3.604  ← biased by selection
Doubly Robust:    1.979  ← near-unbiased
```

Comparar medias casi duplica el efecto real, porque las unidades con $X$ alto reciben el tratamiento más a menudo y también tienen un resultado mayor. Ajustar por $X$ recupera un valor cercano a 2. Es una sola simulación en la que conocemos la variable de confusión y la medimos: con datos reales, eso es precisamente lo que no puedes dar por hecho.

La conclusión no es que el ML esté mal. Es que el ML responde otra pregunta. La predicción pregunta: *dado lo que observo, ¿qué debería esperar?* La inferencia causal pregunta: *dado lo que hago, ¿qué va a pasar?* No son la misma pregunta. Construir un modelo para responder la primera y leerlo como si respondiera la segunda es uno de los errores con más consecuencias en la ciencia de datos aplicada, sobre todo cuando las decisiones afectan a personas.

### Sesgo-varianza como restricción epistemológica

El [post sobre las letras de los Beatles y Floyd](/es/post/2026-02-10-attention-windows-beatles-floyd/) se topa con un pariente de este problema: cuánta similitud hay entre las líneas depende del modelo de embeddings y del umbral que eliges antes de mirar. Los datos no toman esa decisión por ti.

El trade-off entre sesgo y varianza formaliza una idea parecida. Todo sistema de aprendizaje que haga inferencias a partir de datos finitos tiene que hacer supuestos previos sobre $f$ (sesgo) para no ajustar el ruido (varianza). Esos supuestos son siempre *externos a los datos*: no se pueden derivar solo de ellos. Los pones tú en el problema; los datos no pueden dártelos.

Esta es la expresión estadística del **problema de la inducción de Hume**: las observaciones pasadas subdeterminan lógicamente las predicciones futuras. No podemos deducir «todos los cuervos son negros» de ningún conjunto finito de observaciones de cuervos negros. Solo podemos hacer esa inferencia bajo un supuesto previo de regularidad. La descomposición sesgo-varianza cuantifica exactamente qué pasa cuando ese supuesto previo es erróneo (sesgo) o cuando nos negamos a hacer uno (varianza).

Vista así, la regularización no es un truco computacional. Es la inserción explícita de creencias previas en el proceso de aprendizaje: la única respuesta matemáticamente coherente al problema de la subdeterminación.

Esto replantea el sesgo: no es un enemigo que hay que minimizar, sino un *prejuicio necesario*, un supuesto previo sin el cual aprender es imposible. Un modelo con sesgo cero necesitaría infinitas observaciones para hacer cualquier predicción, porque se negaría a suponer nada sobre lo que no ha visto. Todo algoritmo de aprendizaje que generaliza tiene que comprometerse de antemano con alguna estructura: suavidad, linealidad, dispersión (sparsity), localidad. El sesgo es ese compromiso. El arte del machine learning es elegir compromisos que se equivoquen de la forma menos dañina: lo bastante erróneos para poder aprenderse con datos finitos, lo bastante acertados para generalizar más allá de ellos.

### Conexión con la teoría del aprendizaje PAC

La teoría del aprendizaje probablemente aproximadamente correcto (PAC; Valiant, 1984) pregunta: dada una clase de hipótesis $\mathcal{H}$, ¿cuántas muestras $n$ se necesitan para garantizar que, con probabilidad de al menos $1 - \delta$, la hipótesis aprendida tenga un error de a lo sumo $\varepsilon$ por encima de la mejor hipótesis de $\mathcal{H}$?

La respuesta depende de la **dimensión VC** de $\mathcal{H}$, una medida de la capacidad de la clase para ajustarse a etiquetados arbitrarios. Una dimensión VC alta significa modelos flexibles que pueden ajustarse a cualquier cosa (sesgo bajo, varianza alta). Una dimensión VC baja significa modelos rígidos que no pueden (sesgo alto, varianza baja).

En el caso más simple, cuando alguna hipótesis de $\mathcal{H}$ no comete errores (el caso *realizable*), basta una muestra de este orden:

$$n = O\!\left(\frac{1}{\varepsilon}\left(\text{VC}(\mathcal{H}) \ln\frac{1}{\varepsilon} + \ln\frac{1}{\delta}\right)\right)$$

Sin ese supuesto, que es la situación habitual, la dependencia de $\varepsilon$ empeora de $1/\varepsilon$ a $1/\varepsilon^2$.

Esto no es solo teoría: es el trade-off entre sesgo y varianza expresado como un enunciado sobre la complejidad muestral. Las clases de hipótesis más complejas requieren más datos para generalizar, y ese requisito crece de forma aproximadamente lineal con la dimensión VC. El mismo trade-off fundamental, en otro lenguaje matemático.

El deep learning moderno tensa esta imagen: las redes neuronales sobreparametrizadas (millones de parámetros, miles de ejemplos de entrenamiento) generalizan mucho mejor de lo que sugieren estas cotas de peor caso. Esa es la frontera actual de la investigación: el **benign overfitting**, la regularización implícita por SGD y el fenómeno del double descent. Pero el marco sesgo-varianza sigue siendo la base conceptual desde la cual hay que entender esas desviaciones.

### De la teoría a la práctica: el trade-off entre sesgo y varianza en MLOps

La imposibilidad de tener sesgo cero y varianza cero con datos finitos no es una preocupación meramente teórica: dicta de forma directa cómo se ajustan los modelos en producción.

El **ajuste de hiperparámetros** es, en el fondo, la búsqueda del punto óptimo en la frontera sesgo-varianza. La fuerza de regularización $\lambda$ en la regresión ridge ($\min_\beta \|Y - X\beta\|^2 + \lambda\|\beta\|^2$) es una perilla sesgo-varianza: $\lambda = 0$ recupera OLS (sesgo bajo, varianza alta en muestras pequeñas); $\lambda \to \infty$ encoge todos los coeficientes hasta cero (sesgo máximo, varianza cero). La validación cruzada selecciona el $\lambda$ con el mejor MSE en datos separados, pero lo que elige es dónde ubicarse en la frontera; no elimina el trade-off.

En contraste, el **early stopping** en el entrenamiento de redes neuronales aprovecha el mismo mecanismo de otra manera: la pérdida de entrenamiento baja de forma monótona, pero la de prueba sigue una forma de U. Detenerse antes equivale a elegir un modelo con más sesgo (subajustado respecto de los datos de entrenamiento) pero con menos varianza (predicciones más estables). Weight decay, dropout y batch normalization logran sus efectos de regularización al mover hacia adentro la frontera sesgo-varianza, es decir, al codificar supuestos estructurales sobre cómo son las buenas soluciones antes de ver ningún dato.

Retomo el punto anterior: la regularización es un supuesto previo, un prior. Ridge supone que $\beta$ es pequeño. LASSO supone que $\beta$ es disperso (sparse). El prior fija el sesgo; los datos lo ajustan. Elegir un regularizador es el mismo acto epistémico que elegir una clase de hipótesis, y no se puede evitar.

---

## Conclusión

Cubrimos el planteamiento formal del aprendizaje estadístico, derivamos la descomposición sesgo-varianza desde primeros principios, la simulamos empíricamente con datos reales, la conectamos con el clasificador de Bayes y KNN, y la situamos dentro del problema epistemológico más profundo que representa.

La idea clave para llevarte: **toda decisión de modelado es una apuesta sobre la forma de $f$**. Los modelos paramétricos apuestan por una forma funcional específica. La regularización apuesta por la suavidad o por la dispersión. La validación cruzada selecciona la apuesta con el mejor resultado empírico en datos separados. Pero ningún procedimiento escapa del trade-off fundamental; solo puede elegir en qué punto de la frontera sesgo-varianza ubicarse.

Si quieres seguir desde aquí, el propio ISLP es el camino natural: regresión lineal en profundidad (capítulo 3), clasificación (capítulo 4), remuestreo (capítulo 5) y regularización (capítulo 6). La pregunta que conviene llevar es la misma en todos: ¿qué estás suponiendo, y qué aspecto tiene el error cuando el supuesto es falso?

---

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

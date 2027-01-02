---
math: true
author: Carlos Daniel Jiménez
date: 2026-12-29T06:00:00-06:00
lastmod: 2027-01-01
title: "Predecir las ventas no te dice si quitar los anuncios"
draft: false
description: "Una regresión que explica el 89,7 % de la varianza de las ventas no le dice a un gerente si debe seguir pagando anuncios en periódicos."
categories: ["Statistical Learning"]
tags: ["causal-inference", "statistical-learning", "linear-regression", "islp", "sklearn"]
series:
  - Statistical Learning
  - Machine Learning
primary_line: ai-engineering
images: ["/img/social/what-happens-if-you-intervene.png"]
socialImageAlt: "Predecir las ventas no te dice si quitar los anuncios"
readerGuide:
  summary: "Con la TV y la radio en el modelo, los anuncios en periódicos pasan de unas 55 unidades más por cada mil dólares adicionales a cerca de una menos, y el modelo explica el 89,7 % de la varianza de las ventas. Aun así, no puede decir qué pasaría si se recortara ese presupuesto. Para eso hay que sortear en qué mercados se aplica el recorte, o que alguien que conozca el negocio defienda una lista de controles."
  scope: "Un ensayo didáctico con un dataset pequeño y conocido, más una simulación inventada: el código muestra una corrida y el texto dice qué pasa en mil. No se hizo ningún experimento con los datos de publicidad, así que no dice si los anuncios en periódicos funcionan."
---

En 200 mercados, las ventas suben con el gasto en anuncios de periódico: unas 55 unidades más por cada mil dólares adicionales. Si al mismo modelo se le agregan los presupuestos de TV y de radio, la cuenta pasa a cerca de una unidad menos. Los mercados son los mismos y las ventas también; el segundo modelo solo tiene más cosas que mirar.

¿Debería un gerente seguir pagando esos anuncios? El segundo modelo explica el 89,7 % de la varianza de las ventas y aun así no puede contestarle. Describe qué cosas van juntas, y el gerente quiere saber qué pasaría si cambiara el presupuesto.

Hasta el 29 de diciembre de 2026, esto era una sección de [Pedir más datos cuando lo que falta son los pétalos](/es/post/2026-03-12-statistical-learning-foundations/), un post sobre cuánto se equivoca un modelo y cómo se arregla.

## Con la TV y la radio en el modelo, el coeficiente de los periódicos queda casi en cero

Advertising es uno de los datasets de *An Introduction to Statistical Learning with Applications in Python* (ISLP): los presupuestos de TV, radio y periódicos de 200 mercados, en miles de dólares, y sus ventas, en miles de unidades. Para ver qué hace ahí cada presupuesto conviene un modelo que se pueda leer. A grandes rasgos, la regresión lineal es el más legible y el menos flexible. Después vienen la regresión polinómica, los modelos aditivos generalizados (GAM) y los árboles de decisión; random forest y gradient boosting ganan flexibilidad y se leen peor, y las redes neuronales están en la punta.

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

Por sí solo, el gasto en periódicos se correlaciona con las ventas (0,228) y tiene una pendiente de 0,055, las 55 unidades del principio. Con los otros canales en el modelo, su coeficiente es −0,001, y el intervalo de confianza del 95 % va de −0,013 a 0,011, de modo que los datos no alcanzan ni para decir el signo. Lo que ocurre es que los presupuestos de radio y periódicos están correlacionados (0,354), y en la primera regresión los periódicos estaban hablando, sobre todo, por la radio.

Es fácil tomar por ruido del mercado el 10,3 % que el modelo no explica, pero no todo lo es. Con esos mismos tres presupuestos, un polinomio de grado 3 [baja el error cuadrático medio, en mercados que no había visto, de 3,07 a 0,74](/es/post/2026-03-12-statistical-learning-foundations/#en-advertising-la-mayor-parte-del-error-que-quedaba-era-sesgo). Un $R^2$ alto no dice qué hay en lo que falta, ni si los coeficientes son efectos.

## Un modelo que predice el crimen no sirve para retirar las patrullas

Sería razonable que el gerente moviera ese dinero a la TV o a la radio, pero seguiría siendo una apuesta, porque el coeficiente solo describe una asociación. Judea Pearl ordena las preguntas en tres niveles:

| Nivel | Consulta | Ejemplo |
|-------|-------|---------|
| *Ver* (observacional) | $P(Y \mid X=x)$ | ¿Los pacientes que toman aspirina tienen menos dolores de cabeza? |
| *Hacer* (intervencional) | $P(Y \mid do(X=x))$ | ¿Dar aspirina *causaría* menos dolores de cabeza? |
| *Imaginar* (contrafactual) | $P(Y_x \mid X=x')$ | ¿Se le habría quitado el dolor a *este paciente* si le hubiéramos dado aspirina? |

Un modelo entrenado con datos observacionales contesta la primera, y con ella se puede predecir muy bien. Piensa en las patrullas: como se envían más a las zonas con más crimen, un modelo aprenderá que la presencia policial predice el crimen. Como predictor funciona. El error sería usarlo para decidir que hay que retirar las patrullas.

## De las dos ventas posibles de cada mercado, solo ves una

La pregunta del gerente está en los otros dos niveles: cuánto habrían vendido esos mismos mercados con otro presupuesto. Rubin propuso una manera de escribirlo. $Y_i(1)$ es lo que vendería el mercado $i$ con un gasto alto en periódicos, $Y_i(0)$ lo que vendería con uno bajo, y según el tratamiento $T_i$ que le tocó vemos uno de los dos:

$$Y_i = T_i \cdot Y_i(1) + (1 - T_i) \cdot Y_i(0)$$

Nunca vemos ambos, así que el efecto en un mercado concreto no se puede calcular. Sí se pueden definir promedios, en toda la población o solo entre los tratados:

$$\text{ATE} = E[Y(1) - Y(0)] \quad \text{(efecto promedio del tratamiento)}$$
$$\text{ATT} = E[Y(1) - Y(0) \mid T = 1] \quad \text{(efecto promedio del tratamiento en los tratados)}$$

Comparar sin más los mercados que gastan mucho con los que gastan poco mezcla ese efecto con otra cosa:

$$\underbrace{E[Y \mid T=1] - E[Y \mid T=0]}_{\text{Asociación ingenua}} = \underbrace{ATT}_{\text{Efecto causal}} + \underbrace{E[Y(0) \mid T=1] - E[Y(0) \mid T=0]}_{\text{Sesgo de selección}}$$

El segundo término es el **sesgo de selección**, lo distintas que habrían sido las ventas de los dos grupos aunque ambos hubieran gastado poco en periódicos. Si los mercados más grandes anuncian más y además venden más por otras razones, es positivo y la comparación exagera el efecto. Para que desaparezca basta con que el tratamiento sea independiente de los resultados potenciales, $T \perp (Y(0), Y(1))$, y entonces la comparación es igual al ATT. Advertising no dice cómo se fijaron los presupuestos, así que ahí no hay por qué esperar esa independencia.

## Los datos no te dicen qué variables controlar

Con datos observacionales se suele recurrir a otro supuesto, la **independencia condicional** (CIA). Entre unidades con las mismas covariables $X$, el tratamiento ya no depende de los resultados potenciales.

$$Y(0), Y(1) \perp T \mid X$$

Si se cumple, y hay unidades tratadas y sin tratar para cada $X$, comparar dentro de cada grupo sí mide un efecto:

$$E[Y \mid X, T=1] - E[Y \mid X, T=0] = \text{ATE}(X)$$

En una regresión, ese supuesto permite leer el coeficiente $\alpha$ como un efecto causal, siempre que la forma lineal también sea correcta:

$$Y = \alpha T + X\beta + \varepsilon$$

El supuesto se sostiene si $X$ bloquea todos los caminos de puerta trasera de $T$ a $Y$ (*backdoor paths*, las rutas que los unen a través de una causa común) y no incluye nada que sea consecuencia del tratamiento. Una variable puede predecir $Y$ muy bien y ser un mal control: si es un paso intermedio entre el tratamiento y el resultado (un mediador), ajustar por ella esconde parte del efecto, y si los dos influyen en ella (un colisionador), ajustar por ella crea una asociación que no existía. Ninguna salida de `statsmodels` te dirá si la TV y la radio cumplen esas condiciones. Eso lo tiene que defender alguien que conozca el negocio.

## En una simulación con un efecto real de 2, la estimación pasa de 3,604 a 1,979

Una vez que alguien defiende ese supuesto, el machine learning vuelve a ser útil. El teorema de Frisch-Waugh-Lovell dice que el mismo $\alpha$ sale si primero, por mínimos cuadrados, les quitas a $Y$ y a $T$ lo que explica $X$, y después haces la regresión de lo que queda de $Y$ sobre lo que queda de $T$. Es álgebra, y no vuelve causal a un coeficiente que no lo era. El **Double Lasso** de Belloni, Chernozhukov y Hansen (2014), en su versión de *partialling-out*, da esos dos primeros pasos con LASSO, una regresión que lleva muchos coeficientes a cero, y funciona incluso con más controles que observaciones, siempre que los que importan estén entre los candidatos y sean relativamente pocos.

La estimación **doblemente robusta** combina un modelo del resultado, $\mu_t(X) = E[Y \mid X, T=t]$, con uno de la probabilidad de recibir el tratamiento, $p(X) = P(T=1 \mid X)$:

$$\widehat{\text{ATE}}_{DR} = \frac{1}{n}\sum_i \left[ \frac{T_i(Y_i - \hat{\mu}_1(X_i))}{\hat{p}(X_i)} + \hat{\mu}_1(X_i) \right] - \frac{1}{n}\sum_i \left[ \frac{(1-T_i)(Y_i - \hat{\mu}_0(X_i))}{1-\hat{p}(X_i)} + \hat{\mu}_0(X_i) \right]$$

Bajo la misma CIA, y con unidades tratadas y sin tratar para cada $X$, basta con que uno de los dos modelos esté bien especificado para que el estimador sea consistente, es decir, para que se acerque al efecto real a medida que crece la muestra. Esta simulación lo pone en práctica con un efecto real de 2 y una variable que influye a la vez en el tratamiento y en el resultado:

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

Comparar medias da 3,604, casi el doble del efecto real, porque las unidades con $X$ alto reciben el tratamiento más a menudo y también tienen un resultado mayor. La estimación doblemente robusta da 1,979, y llega ahí con uno de sus dos modelos un poco equivocado. Dentro de cada grupo, el resultado promedio sí sigue una recta en $X$, como suponen las regresiones, pero la probabilidad real de recibir el tratamiento sigue la normal acumulada y el código ajusta una logística. Una corrida podría ser suerte, así que el mismo código se repitió con las semillas de 0 a 999. La estimación doblemente robusta promedia 2,00, con una desviación estándar de 0,12, y la comparación ingenua sigue alrededor de 3,69. Es un solo caso inventado, y en todas las corridas conocemos la variable de confusión y la medimos; con datos reales eso es precisamente lo que no puedes dar por hecho.

## Este dataset no puede decir si los anuncios en periódicos funcionan {#antes-de-quitar-los-anuncios-en-todas-partes-quítalos-en-algunos-mercados-al-azar}

Las 55 unidades del principio eran sobre todo de la radio. Con los otros dos canales en el modelo, el coeficiente es −0,001, y su intervalo, de −0,013 a 0,011, no decide ni el signo. En la simulación el ajuste sí encontró el efecto: 2,00 en promedio en mil corridas, mientras que comparar medias se quedaba alrededor de 3,69. Lo encontró porque conocíamos la variable de confusión y la habíamos medido. Advertising no dice cómo se fijaron los presupuestos, así que ahí nadie puede prometer lo mismo.

Si lo único que necesitas es calcular cuánto venderá un mercado que fija su presupuesto como siempre, basta con predecir bien, y el polinomio lo hace mejor que el modelo lineal. Para saber qué hacen los anuncios, el gerente tiene una salida más limpia: sortear en qué mercados se recorta el presupuesto de periódicos y comparar sus ventas con las del resto. El sorteo da la independencia que los datos observados no pueden prometer. Si los periódicos de un mercado no se leen en otro, la diferencia entre los dos promedios estima el efecto del recorte sin una lista de controles que defender, y el gerente puede poner las ventas perdidas, si las hay, al lado del dinero ahorrado. Mientras dura la prueba, unos mercados seguirán pagando anuncios que quizá no hacen nada, y otros perderán anuncios que quizá funcionaban.

Donde nadie permita un sorteo, alguien que conozca el negocio tiene que defender la lista de lo que mueve a la vez el presupuesto y las ventas, y tiene que haber mercados parecidos con gasto alto y con gasto bajo. Solo entonces vale la pena usar Double Lasso o una estimación doblemente robusta, y ninguna de las dos te va a avisar si falta algo.

## Referencias

- James, G., Witten, D., Hastie, T., Tibshirani, R., & Taylor, J. (2023). *An Introduction to Statistical Learning with Applications in Python*. Springer.
- Rubin, D. B. (1974). Estimating causal effects of treatments in randomized and nonrandomized studies. *Journal of Educational Psychology*, 66(5), 688–701.
- Pearl, J. (2009). *Causality: Models, Reasoning, and Inference* (2nd ed.). Cambridge University Press.
- Pearl, J., Glymour, M., & Jewell, N. P. (2016). *Causal Inference in Statistics: A Primer*. Wiley.
- Belloni, A., Chernozhukov, V., & Hansen, C. (2014). High-dimensional methods and inference on structural and treatment effects. *Journal of Economic Perspectives*, 28(2), 29–50.
- Riascos, Á. J. (2026). *Econometría y Aprendizaje Estadístico: Identificación Causal y Métodos de Alta Dimensión*. Notas de clase.

---
translationKey: "mlops-anatomy-3"
title: "La API daba el mismo precio con 880 habitaciones que con 80"
date: 2026-01-13
lastmod: 2027-01-01
draft: false
tags: ["mlops", "testing", "production"]
categories: ["MLOps", "Engineering"]
author: "Carlos Daniel Jiménez"
description: "El mismo modelo falló un 20,40 % en las pruebas y un 107,01 % cuando su API preparó los datos de otra manera. Una prueba de paridad lo habría detectado."
series: ["Anatomía de un Pipeline MLOps"]
editorialNote:
  date: "1 de enero de 2027"
  text: "Este artículo describe el proyecto en febrero de 2026, con la búsqueda de hiperparámetros en Weights & Biases y el error de la API sin corregir. Ese error ya se arregló ([pull request 1](https://github.com/carlosjimenez88M/mlops-hand-on-ML-and-pytorch/pull/1)): el preprocesamiento se registra junto con el modelo, una prueba de paridad corre en el CI y `schemas.py` está en git. Ahora todo se registra en MLflow y la búsqueda ya no elige con los datos de test. La [Parte 2](/es/post/anatomia-pipeline-mlops-parte-2/) cuenta el cambio, con una corrida nueva. Los 3,4 puntos entre las dos corridas guardadas se leían aquí como la distancia entre los dos algoritmos, y no lo son."
images: ["/img/social/mlops-part-3.png"]
socialImageAlt: "La API daba el mismo precio con 880 habitaciones que con 80"
gist:
  holds: "El mismo random forest se equivoca un 20,40 % con los datos preparados como en el entrenamiento y un 107,01 % con los datos como los preparaba su API, en 4.128 distritos."
  fails: "Que el error le haya llegado a un usuario real: la API no tiene tráfico. Pasar la prueba de paridad no dice que el modelo sea bueno, solo que es el que evaluaste."
  who: "El proyecto es mío. Algunos commits de enero y varios de los de diciembre se escribieron con Claude, y esos commits lo dicen. El que arregla el preprocesamiento de la API no menciona a Claude. La comparación de los dos caminos se hizo en local en diciembre de 2026, con un modelo que reproduce el registrado. Las correcciones del 1 de enero de 2027 las hizo un agente de IA (Claude)."
readerGuide:
  summary: "En este proyecto, dos corridas guardadas con algoritmos distintos se llevan 3,4 puntos de MAPE, y que la API prepare los datos de otra manera que el entrenamiento cuesta casi 87. De ahí sale una prueba de paridad que va antes de discutir qué modelo es mejor, y desde ahí se miran los tests y la selección de modelos."
  scope: "Un solo proyecto, con el dataset de California Housing y sin tráfico real. Las cifras vienen de la corrida guardada y de mediciones locales que la reproducen. El repositorio se describe como estaba en febrero de 2026 (commit 22f75b5), con el error en su API."
---

> **La serie:** [← Parte 1: ganó gradient boosting y se registró un random forest](/es/post/anatomia-pipeline-mlops-parte-1/) | [← Parte 2: el último eslabón entre un precio y sus datos no coincidía](/es/post/anatomia-pipeline-mlops-parte-2/) | **Parte 3 (actual)** | [Parte 4: el chequeo de drift compara el dataset consigo mismo →](/es/post/anatomia-pipeline-mlops-parte-4/)

El RandomForest que este proyecto registró en enero de 2026 se equivoca, en promedio, en un 20,40 % del valor que tiene que predecir. GradientBoosting, que también se probó, se equivoca en un 16,98 %. Entre las dos corridas guardadas hay 3,4 puntos de MAPE (el error porcentual absoluto medio). Ahora toma ese mismo RandomForest y pásale el test set tal como lo prepara la API que lo sirve. El error sube a 107,01 %.

El modelo es el mismo en las dos mediciones. Lo que cambia son los datos que recibe, porque el entrenamiento estandariza las columnas y la API no. Esa diferencia cuesta casi 87 puntos, frente a los 3,4 que hay entre las dos corridas guardadas.

Se nota al pedir un precio. En el dataset hay un distrito junto a la bahía de San Francisco cuyo valor registrado es de 452.600 dólares. Con sus 880 habitaciones, el camino de la API responde 352.009,54. Con 80 habitaciones responde 352.009,54, lo mismo hasta el último centavo. Nada lanza un error y el precio parece razonable. `/health` tampoco te avisaría, porque solo revisa si el modelo cargó.

Así que antes de preguntar qué modelo es mejor hay otra pregunta: ¿el modelo que responde es el mismo que evaluaste?

<a name="production-patterns"></a>
## La API prepara los datos de otra manera {#el-api-prepara-los-datos-de-otra-manera}

Me encantaría decirte que este pipeline evita el problema. No lo evita. En el repositorio de febrero de 2026 (commit `22f75b5`), el preprocesamiento está escrito dos veces, en dos clases que no se conocen entre sí:

| Transformación | Training (`feature_engineer.py`) | API (`preprocessor.py`) |
|---|---|---|
| 8 columnas numéricas | imputación por mediana + `StandardScaler` | valores crudos |
| `ocean_proximity` | `OneHotEncoder` | one-hot escrito a mano, mismas columnas |
| `cluster_label` | KMeans ajustado con los datos reales | KMeans sintético |

El Step 03 guarda la tabla ya transformada y el Step 07 registra el modelo solo. Las medias y las escalas que se calcularon en el camino no quedaron en ninguna parte, así que la API no tiene de dónde cargarlas.

El modelo aprendió con columnas estandarizadas, donde `total_rooms` se mide en desviaciones estándar respecto a la media, y la API le manda un 880. Para los árboles, 880 desviaciones estándar y 80 desviaciones estándar son lo mismo: un valor más allá de todos los umbrales que conocen. Por eso el distrito de la bahía cuesta igual con 880 habitaciones que con 80.

A esto se le llama **training/serving skew**: las features que el modelo recibe en producción no se construyen igual que aquellas con las que se entrenó. Huyen advierte en el capítulo 7 de *Designing Machine Learning Systems* que mantener dos pipelines, uno para entrenar y otro para inferir, es una fuente común de bugs. El ejemplo de libro cabe en una línea (es un ejemplo inventado, no de este proyecto):

```python
# En tu notebook de training
df['total_rooms_log'] = np.log1p(df['total_rooms'])

# 6 meses después, alguien implementa el API
# (sin leer el notebook completo)
features['total_rooms_log'] = np.log(features['total_rooms'])  # BUG: log vs log1p

# Con 880 habitaciones la diferencia es 0.001 y nadie se da cuenta.
# Con 0 habitaciones, log1p da 0 y log da -inf.
```

Ese bug se queda quieto hasta que aparece un distrito sin habitaciones. El de aquí afecta a todo el test set, donde el error promedio es mayor que el propio valor que había que predecir, y aun así nada lanza un error.

### El KMeans de la API es otro {#el-kmeans-del-api-es-otro}

En el Step 03 el pipeline entrena un KMeans con la latitud y la longitud, y el modelo recibe el resultado como una feature más, `cluster_label`. La corrida guardada usó 2 clusters, el valor con el silhouette más alto, una medida de qué tan separados están los grupos (0,7562, con 1 como máximo). Al llevar el modelo a producción aparece la pregunta con la que termina este código:

```python
# Durante training
kmeans = KMeans(n_clusters=2, random_state=42)
kmeans.fit(X_geo)  # Entrena con los 20.640 distritos del dataset
df['cluster_label'] = kmeans.predict(X_geo)

# Entrenas el modelo
model.fit(df, y)

# ¿Ahora qué? ¿Cómo llevas ese kmeans al API?
```

Tienta no llevarlo a ninguna parte: lo reconstruyes en la API y te ahorras un artifact que guardar, versionar y mantener sincronizado. Es lo que hace este proyecto en `api/app/core/preprocessor.py`:

```python
class HousingPreprocessor:
    def __init__(self, n_clusters: int = 10):
        self.n_clusters = n_clusters
        self.kmeans = None
        self._init_kmeans()

    def _init_kmeans(self):
        np.random.seed(42)

        # Crea datos sintéticos que representan la geografía de California
        n_samples = 1000
        lon_samples = np.random.uniform(-124, -114, n_samples)
        lat_samples = np.random.uniform(32, 42, n_samples)

        major_centers = np.array([
            [-118, 34],    # LA
            [-122, 37.5],  # SF
            [-117, 33],    # San Diego
            [-121, 38.5],  # Sacramento
            [-119, 36.5],  # Zona de Fresno
        ])

        # Repite los centros principales para darles más peso
        lon_samples[:50] = major_centers[:, 0].repeat(10)
        lat_samples[:50] = major_centers[:, 1].repeat(10)

        X_geo = np.column_stack([lon_samples, lat_samples])

        self.kmeans = KMeans(
            n_clusters=self.n_clusters,
            init="random",
            n_init=10,
            random_state=42,
        )
        self.kmeans.fit(X_geo)
```

Con el KMeans del entrenamiento comparte el seed y `n_init`, pero no los datos, ni el número de clusters, ni el orden de las coordenadas:

| | Training | API |
|---|---|---|
| Datos | 20.640 distritos reales | 950 puntos aleatorios uniformes + 50 en cinco ciudades |
| Clusters | 2 | 10 |
| Orden de coordenadas | latitud, longitud | longitud, latitud |

Un seed fija las decisiones aleatorias del algoritmo, no su resultado. Con otros datos y otro número de clusters, el cluster 1 de la API no tiene nada que ver con el cluster 1 del entrenamiento. ¿Qué tan distintos son? Una comparación local sobre el dataset público, con un RandomForest que reproduce exactamente las métricas de la corrida guardada, dio que el **98,2 %** de los distritos recibe otra etiqueta. Parte de eso es solo numeración, así que la comparación se repitió emparejando cada cluster del entrenamiento con uno solo de la API, de la forma que más lo favorece. Aun así, el 19,9 % no coincide, en buena parte porque la API divide el mapa en 10 grupos y el entrenamiento en 2. Si en cambio cada cluster de la API se asigna al del entrenamiento donde cae la mayoría de sus distritos, solo el 1,9 % queda en el equivocado.

En las predicciones, el cluster equivocado casi no se nota:

| Lo que recibe el modelo | MAPE en el test set |
|---|---:|
| Features preparadas como en el entrenamiento | 20,40 % |
| Las mismas features, pero con el `cluster_label` sintético de la API | 20,44 % |
| Todo lo que produce el preprocesador de la API, tal como está | **107,01 %** |

La segunda fila tranquiliza, y es una trampa. El MAPE apenas se mueve porque este modelo apenas usa esa feature, que tiene una importancia de 0,0048 frente a 0,4083 de `median_income`. El truco está mal en un lugar que pesa muy poco; en un modelo que sí dependiera de sus clusters no habría ese colchón. Lo que separa la segunda fila de la tercera es la estandarización que falta.

## Lo que aprendió el entrenamiento viaja con el modelo

El patrón que resuelve esto se llama Transform. En *Machine Learning Design Patterns*, de Lakshmanan, Robinson y Munn (O'Reilly, 2020, capítulo 6), significa lo contrario de reconstruir: las transformaciones, con todo lo que aprendieron de los datos de entrenamiento, se guardan junto con el modelo, para que se apliquen solas al momento de predecir.

¿Qué puedes recalcular entonces en la API? Lo que no aprende nada de los datos. Un ratio entre dos columnas, un `log1p` o las partes de una fecha dependen solo de la fila. Las medianas para imputar, las medias de un `StandardScaler`, las categorías de un `OneHotEncoder`, los clusters, un PCA o un target encoding dependen del training set. Son **estado aprendido**: no se pueden volver a calcular con la fila que llega, así que hay que guardarlos.

Guardarlo aquí sale barato. Todo el preprocesamiento ajustado ocupa 87 KB de un archivo de 23,5 MB, y transformar una fila tomó unos 4 ms en una laptop. Como viaja dentro del mismo artifact que el modelo, tampoco se pueden desincronizar.

### De 107,01 % a 20,40 % con un solo archivo {#de-10701--a-2040--con-un-solo-archivo}

El preprocesamiento se define una vez, en un módulo que importan los dos lados:

```python
# features.py: lo importan tanto training como el API
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC = ["longitude", "latitude", "housing_median_age", "total_rooms",
           "total_bedrooms", "population", "households", "median_income"]


class ClusterSimilarity(BaseEstimator, TransformerMixin):
    def __init__(self, n_clusters=2, random_state=42):
        self.n_clusters = n_clusters
        self.random_state = random_state

    def fit(self, X, y=None):
        self.kmeans_ = KMeans(n_clusters=self.n_clusters, n_init=10,
                              random_state=self.random_state).fit(X)
        return self

    def transform(self, X):
        return self.kmeans_.predict(X).reshape(-1, 1)


def build_preprocessing():
    return ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), NUMERIC),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]),
         ["ocean_proximity"]),
        ("geo", ClusterSimilarity(), ["latitude", "longitude"]),
    ])
```

El entrenamiento lo ajusta, lo une al modelo y guarda los dos en un solo archivo. También deja escritas las filas crudas del test set, cada una con la predicción que le corresponde:

```python
# train.py
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from features import build_preprocessing

df = pd.read_parquet("housing_imputed.parquet")  # el dataset, ya imputado por el Step 02
X_raw, y = df.drop(columns="median_house_value"), df["median_house_value"]

# Mismo orden que el repo: el Step 03 ajusta con todas las filas y el Step 04 divide después
preprocessing = build_preprocessing().fit(X_raw)
X_train, X_test, y_train, y_test = train_test_split(
    X_raw, y, test_size=0.2, random_state=42)

model = RandomForestRegressor(
    n_estimators=128, max_depth=23, min_samples_split=9, min_samples_leaf=9,
    max_features="log2", random_state=42, n_jobs=-1)
model.fit(preprocessing.transform(X_train), y_train)

# Un solo artifact: preprocesamiento ajustado + modelo ajustado
pipeline = Pipeline([("preprocessing", preprocessing), ("model", model)])
joblib.dump(pipeline, "housing_pipeline.joblib")

X_test.assign(median_house_value=y_test,
              training_prediction=pipeline.predict(X_test)).to_parquet("test_raw.parquet")
```

A la API ya no le hace falta un preprocesador propio. Carga el archivo y le pasa la fila cruda:

```python
pipeline = joblib.load("housing_pipeline.joblib")
prediction = pipeline.predict(raw_row)  # escala, codifica, agrupa y predice
```

Para saber si funciona, este script corre en un proceso aparte, compara los dos caminos sobre las 4.128 filas del test set y vuelve a preguntar por el distrito de la bahía:

```python
# serve.py
import joblib
import numpy as np
import pandas as pd

from app.core.preprocessor import HousingPreprocessor  # el API del repo, tal como está

test = pd.read_parquet("test_raw.parquet")
y = test.pop("median_house_value")
training_prediction = test.pop("training_prediction")
pipeline = joblib.load("housing_pipeline.joblib")


def mape(prediction):
    return np.mean(np.abs(prediction - y) / y) * 100


api_features = HousingPreprocessor().transform(test).to_numpy(dtype=float)
before = pipeline.named_steps["model"].predict(api_features)
after = pipeline.predict(test)  # entran filas crudas; el preprocesamiento ajustado va dentro

print(f"API preprocessor as written: MAPE {mape(before):.2f}%")
print(f"Serialized pipeline:         MAPE {mape(after):.2f}%")
print(f"Largest gap vs. training:    ${np.abs(after - training_prediction).max():.2f}")

house = pd.DataFrame([{
    "longitude": -122.23, "latitude": 37.88, "housing_median_age": 41,
    "total_rooms": 880, "total_bedrooms": 129, "population": 322,
    "households": 126, "median_income": 8.3252, "ocean_proximity": "NEAR BAY"}])
for rooms in (880, 80):
    row = house.assign(total_rooms=rooms)
    old = pipeline.named_steps["model"].predict(
        HousingPreprocessor().transform(row).to_numpy(dtype=float))[0]
    print(f"total_rooms={rooms}: API ${old:,.2f} | pipeline ${pipeline.predict(row)[0]:,.2f}")
```

```
API preprocessor as written: MAPE 107.01%
Serialized pipeline:         MAPE 20.40%
Largest gap vs. training:    $0.00
total_rooms=880: API $352,009.54 | pipeline $405,361.77
total_rooms=80: API $352,009.54 | pipeline $391,743.37
```

No hay ni un centavo de diferencia con las predicciones hechas durante el entrenamiento, y el número de habitaciones vuelve a importar.

Antes de que lo copies: la medición es local, sobre un modelo que reproduce exactamente la corrida guardada (MAPE de 20,40 %, RMSE de 53.277,02), y para lograrlo `KMeans` usa su inicialización por defecto, la que tenía el pipeline cuando se hizo esa corrida (la versión de febrero usa `init="random"`). La API de febrero usa `HousingPreprocessor`, y este es el cambio que necesitaba. Se hizo en diciembre.

`joblib` guarda una referencia a tu clase, no su código, de modo que la API necesita `features.py` en su imagen, y la misma versión de scikit-learn con la que entrenaste.

El script, por último, ajusta el preprocesamiento antes de dividir los datos, como hace el repo, para poder comparar con la corrida guardada. En un proyecto nuevo, llama a `fit` solo con `X_train`, para que el test set no se filtre en las medias.

### Un feature store resolvería lo mismo a otro precio

Un feature store (Feast, Tecton, Databricks) le da al entrenamiento y al serving la misma definición de cada feature. (Huyen los cubre en el capítulo 10.) Tiene sentido cuando varios equipos o varios modelos reutilizan features, como un `customer_lifetime_value` que consumen 10 modelos, o cuando conviven unas que se calculan cada día, como un puntaje de crédito, con otras que llegan en cada request, como una ubicación.

Este proyecto tiene un solo modelo, sus features salen de la fila que llega, y transformarla y predecir tomó unos 10 ms en una laptop. Un feature store pediría Redis o DynamoDB para servir, Spark para los procesos batch y servidores encendidos aunque no haya tráfico.

Habría que reconsiderarlo si aparece una feature como el precio medio por código postal, que obliga a consultar una base de datos, si llega un segundo modelo que reutilice buena parte de las features o si el preprocesamiento empieza a pesar en el tiempo de respuesta. Hasta entonces, YAGNI (*You Ain't Gonna Need It*).

## La prueba de paridad habría fallado en las 4.128 filas

Importar en la API el código del entrenamiento no basta. También hay que cargar lo que ese código aprendió, y esa es la mitad que deja fuera el mantra «Si no puedes importarlo, no puedes confiar en él». Las dos cosas se comprueban con una sola igualdad. Las predicciones servidas tienen que ser las del entrenamiento:

```python
import joblib
import numpy as np
import pandas as pd


def test_serving_reproduces_training_predictions():
    rows = pd.read_parquet("test_raw.parquet")
    expected = rows.pop("training_prediction")
    rows = rows.drop(columns="median_house_value")

    served = joblib.load("housing_pipeline.joblib").predict(rows)

    np.testing.assert_allclose(served, expected, rtol=1e-6)
```

Con el pipeline guardado, pasa. La misma comparación, hecha a través del preprocesador de la propia API, falla así:

```
E       Not equal to tolerance rtol=1e-06, atol=0
E       
E       Mismatched elements: 4128 / 4128 (100%)
```

Fallan todas. Y la prueba no necesitó que nadie decidiera cuánto error es aceptable, porque no juzga al modelo; solo comprueba que la API da las mismas respuestas que el modelo que evaluaste.

Por eso va primero. Mientras falle, las métricas del entrenamiento describen predicciones que la API no hace, y nadie sabe cuánto quedaría de esos 3,4 puntos cuando la API prepare los datos a su manera.

Para que proteja de verdad, tiene que entrar por la misma puerta que un request. Aquí `served` sale de cargar el archivo, así que solo prueba el archivo; en el repo tendría que salir de la función con la que la API predice, porque ahí está el error. Tampoco se entera de todo: un modelo mediocre pasa la prueba si se sirve tal cual, y los datos de producción pueden alejarse de los del entrenamiento sin que falle una sola fila.

<a name="testing"></a>
## El 80 % de cobertura era un solo step

¿Y los tests que ya había? Esta es la suite del repo, corrida sobre una copia limpia, sin credenciales de nube y sin red. Las variables son de relleno: sin `GCS_BUCKET_NAME`, la configuración del Step 01 falla al importarse y pytest ni siquiera recolecta los tests.

```bash
GCS_BUCKET_NAME=test-bucket GCP_PROJECT_ID=test-project \
WANDB_PROJECT=test WANDB_MODE=disabled \
pytest tests --cov=src --cov-report=term
```

```
Name                                      Stmts   Miss  Cover
-------------------------------------------------------------
src/data/01_download_data/config.py          26      2    92%
src/data/01_download_data/downloader.py     179     23    87%
src/data/01_download_data/models.py          71     13    82%
src/utils/__init__.py                         0      0   100%
src/utils/colored_logger.py                  23     23     0%
-------------------------------------------------------------
TOTAL                                       299     61    80%

======= 2 failed, 32 passed, 1 skipped, 31 warnings in 97.58s (0:01:37) ========
```

Los dos fallos vienen del entorno. Un test necesita Docker instalado y el otro espera el modelo entrenado, que no está en git. El que se salta descarga el dataset de GitHub.

El 80 % engaña, y se ve al mirar qué archivos incluye. En la tabla solo aparece el Step 01, porque coverage, por defecto, deja fuera los archivos que ningún test importa cuando están en carpetas sin `__init__.py`, y aquí esos son los Steps 02 a 07. Con `include_namespace_packages = true` en la sección `[report]` de su configuración, la misma suite da:

```
TOTAL                                                              2661   2423     9%
```

Es un **9 %**, con los Steps 02 a 07 en cero. Varios tests de la suite sí hablan de imputación o de feature engineering, pero ejercitan pandas y scikit-learn directamente, no las clases del pipeline. La API tiene sus propios tests, y no arrancan desde un clon limpio, porque una regla `models/` en `.gitignore` dejó `app/models/schemas.py` fuera de git. Ninguna de las dos versiones del preprocesamiento pasaba por un test que se pudiera correr desde ahí.

### Qué se le puede exigir a un modelo en un test

Esto no:

```python
def test_model_predicts_correct_value():
    model = load_model()
    assert model.predict([[1, 2, 3]]) == 452600.0  # ERROR: Esto es absurdo
```

Un modelo entrenado con seed fijo es determinístico, pero su número exacto cambia cada vez que lo reentrenas con otros datos u otros hiperparámetros. Fijarlo en un test te dice que algo cambió, no que algo se rompió. La prueba de paridad escapa a eso porque su valor esperado nace en el mismo entrenamiento que el modelo.

Sí puedes exigirle tipos correctos a la entrada y a la salida, predicciones dentro de un rango esperado y la misma respuesta para la misma entrada. Y al pipeline, que corra sin caerse y que sus componentes funcionen juntos. El Step 02, que rellena los valores que faltan, es un buen lugar para empezar. Las fixtures van en `conftest.py`: 100 distritos inventados, con 20 huecos en `total_bedrooms`, y dobles de GCS y de MLflow para no tocar la red.

```python
"""
Common fixtures for pytest
Autor: Carlos Daniel Jiménez
"""
import pytest
import pandas as pd
import numpy as np
from google.cloud import storage
from unittest.mock import MagicMock, Mock

@pytest.fixture
def sample_housing_data():
    """Crea datos sintéticos de vivienda."""
    np.random.seed(42)
    n_samples = 100

    data = {
        'longitude': np.random.uniform(-124, -114, n_samples),
        'latitude': np.random.uniform(32, 42, n_samples),
        'housing_median_age': np.random.randint(1, 53, n_samples),
        'total_rooms': np.random.randint(500, 5000, n_samples),
        'total_bedrooms': np.random.randint(100, 1000, n_samples),
        'population': np.random.randint(500, 3000, n_samples),
        'households': np.random.randint(100, 1000, n_samples),
        'median_income': np.random.uniform(0.5, 15, n_samples),
        'median_house_value': np.random.uniform(50000, 500000, n_samples)
    }

    df = pd.DataFrame(data)

    # Agregar missing values a total_bedrooms
    missing_indices = np.random.choice(n_samples, size=20, replace=False)
    df.loc[missing_indices, 'total_bedrooms'] = np.nan

    return df

@pytest.fixture
def mock_gcs_client():
    """Crea mock de GCS client."""
    mock_client = MagicMock(spec=storage.Client)
    mock_bucket = MagicMock(spec=storage.Bucket)
    mock_blob = MagicMock(spec=storage.Blob)

    mock_bucket.exists.return_value = True
    mock_bucket.blob.return_value = mock_blob
    mock_client.bucket.return_value = mock_bucket

    return {
        'client': mock_client,
        'bucket': mock_bucket,
        'blob': mock_blob
    }

@pytest.fixture
def mock_mlflow(monkeypatch):
    """Mocks MLflow functions."""
    mock_log_metric = Mock()
    mock_log_param = Mock()
    mock_log_artifact = Mock()

    monkeypatch.setattr('mlflow.log_metric', mock_log_metric)
    monkeypatch.setattr('mlflow.log_param', mock_log_param)
    monkeypatch.setattr('mlflow.log_artifact', mock_log_artifact)

    return {
        'log_metric': mock_log_metric,
        'log_param': mock_log_param,
        'log_artifact': mock_log_artifact
    }
```

Con esos distritos y la clase real del step, un test comprueba que el imputador no deje huecos en `total_bedrooms` ni toque las demás columnas. El otro compara los métodos de imputación dos veces con el mismo seed y espera los mismos errores:

```python
import pandas as pd
from imputation_analyzer import ImputationAnalyzer


def test_imputer_fills_the_gaps_and_nothing_else(sample_housing_data):
    analyzer = ImputationAnalyzer(sample_housing_data, target_column="total_bedrooms")
    results = analyzer.compare_all_methods()

    assert len(results) == 4  # mediana, media, KNN, iterativo
    assert analyzer.best_method in results
    assert all(result.rmse >= 0 for result in results.values())

    imputed = analyzer.apply_best_imputer(sample_housing_data)
    assert imputed["total_bedrooms"].isnull().sum() == 0

    others = sample_housing_data.columns.drop("total_bedrooms")
    pd.testing.assert_frame_equal(imputed[others], sample_housing_data[others])


def test_imputation_is_reproducible(sample_housing_data):
    first = ImputationAnalyzer(sample_housing_data.copy(), random_state=42)
    second = ImputationAnalyzer(sample_housing_data.copy(), random_state=42)
    a, b = first.compare_all_methods(), second.compare_all_methods()

    assert {name: r.rmse for name, r in a.items()} == {name: r.rmse for name, r in b.items()}
```

Un test de integración tampoco necesita la nube real. Basta con un bucket en memoria, donde lo que el step sube se puede descargar y revisar. Este cubre solo el Step 02, no los siete:

```python
import io

import pandas as pd
from preprocessor import DataPreprocessor

from models import PreprocessingConfig


class FakeBucket:
    """Bucket en memoria: lo que se sube se puede descargar."""

    def __init__(self):
        self.files = {}

    def exists(self):
        return True

    def blob(self, path):
        return FakeBlob(self.files, path)


class FakeBlob:
    def __init__(self, files, path):
        self.files, self.path = files, path

    def exists(self):
        return self.path in self.files

    def download_as_bytes(self):
        return self.files[self.path]

    def upload_from_string(self, data, content_type=None):
        self.files[self.path] = data


def test_step_02_from_bucket_to_bucket(monkeypatch, sample_housing_data):
    bucket = FakeBucket()
    bucket.files["raw.csv"] = sample_housing_data.to_csv(index=False).encode()

    def use_fake_bucket(self):
        self.bucket = bucket

    monkeypatch.setattr(DataPreprocessor, "_init_gcs_client", use_fake_bucket)

    config = PreprocessingConfig(
        input_artifact_name="housing_data_raw:latest",
        gcs_input_path="raw.csv",
        gcs_output_path="processed.parquet",
        bucket_name="test-bucket",
    )
    result = DataPreprocessor(config).run()

    assert result.success, result.error_message
    output = pd.read_parquet(io.BytesIO(bucket.files["processed.parquet"]))
    assert len(output) == len(sample_housing_data)
    assert output["total_bedrooms"].isnull().sum() == 0
```

Estos tres tests no estaban en la suite del repo en febrero. Corridos contra su código, en un solo archivo dentro de `tests/`, dan:

```
tests/test_step02_post.py::test_imputer_fills_the_gaps_and_nothing_else PASSED [ 33%]
tests/test_step02_post.py::test_imputation_is_reproducible PASSED        [ 66%]
tests/test_step02_post.py::test_step_02_from_bucket_to_bucket PASSED     [100%]

============================== 3 passed in 10.02s ==============================
```

<a name="model-strategies"></a>
## Con la paridad resuelta, los 3,4 puntos cuentan

Cuando la API sirve lo mismo que se evaluó, una mejora del modelo sí puede llegarle a quien lo usa, y entonces vale la pena buscarla. Este pipeline la busca en tres pasos:

```
Step 05: Model Selection
├── Compara 5 algoritmos con GridSearch (de 9 a 300 combos/modelo)
├── Objetivo: Comparar familias de modelos (Random Forest vs Gradient Boosting vs ...)
├── Métrica principal: MAPE (Mean Absolute Percentage Error)
└── Output: Mejor algoritmo + sus mejores parámetros del grid

Step 06: Hyperparameter Sweep
├── Optimiza UN algoritmo (en enero, siempre RandomForest)
├── Bayesian optimization con 60 runs (sweep_count en config.yaml)
├── Objetivo: Encontrar una buena configuración para ese algoritmo
├── Métrica principal: wMAPE (Weighted MAPE, menos sesgado)
└── Output: best_params.yaml con los mejores hiperparámetros del sweep

Step 07: Model Registration
├── Entrena modelo final con parámetros de Step 06
├── Registra en MLflow Model Registry con metadata rica
├── Asigna un alias (staging/production)
└── Output: Modelo versionado listo para deployment
```

(Desde febrero, el Step 06 ajusta el algoritmo que ganó en el Step 05.)

Los pasos van separados por lo que cuestan. Un sweep de 60 runs para cada uno de los 5 algoritmos serían 300 runs, la mayoría gastados en modelos que vas a descartar. Primero decides la estrategia (qué algoritmo) y después la táctica (qué hiperparámetros).

### Cinco algoritmos y 594 combinaciones

```python
def get_available_models() -> Dict[str, Any]:
    """Get dictionary of available regression models."""
    models = {
        "RandomForest": RandomForestRegressor(random_state=42),
        "GradientBoosting": GradientBoostingRegressor(random_state=42),
        "Ridge": Ridge(random_state=42),
        "Lasso": Lasso(random_state=42),
        "DecisionTree": DecisionTreeRegressor(random_state=42)
    }
    return models
```

RandomForest y GradientBoosting combinan muchos árboles. El segundo los entrena uno detrás de otro, y suele ser más preciso y más lento. Ridge y Lasso son regresiones lineales regularizadas, rápidas y fáciles de interpretar. El árbol solo está para comparar: tiene varianza alta y se sobreajusta con facilidad, así que si los dos que combinan muchos no le ganan a uno, algo está mal.

XGBoost y LightGBM quedaron fuera para no sumar dependencias; una red neuronal, porque sería demasiado para unas 20.000 filas tabulares; y SVR, porque es muy lento con datasets grandes.

```python
def get_default_param_grids() -> Dict[str, Dict[str, list]]:
    """
    Parameter grids for initial model selection.
    Refinados basados en domain knowledge.
    """
    param_grids = {
        "RandomForest": {
            "n_estimators": [50, 100, 200, 300],         # 4 opciones
            "max_depth": [10, 15, 20, 25, None],         # 5 opciones
            "min_samples_split": [2, 5, 10],             # 3 opciones
            "min_samples_leaf": [1, 2, 4],               # 3 opciones
        },
        # Total combinaciones: 4×5×3×3 = 180
        # Con 5-fold CV: 180×5 = 900 fits

        "GradientBoosting": {
            "n_estimators": [50, 100, 150, 200],         # 4 opciones
            "learning_rate": [0.01, 0.05, 0.1, 0.15, 0.2], # 5 opciones
            "max_depth": [3, 4, 5, 6, 7],                # 5 opciones
            "subsample": [0.8, 0.9, 1.0],                # 3 opciones
        },
        # Total: 4×5×5×3 = 300 combinaciones

        "Ridge": {
            "alpha": [0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0, 500.0],
        },
        # Total: 9 combinaciones (rápido)

        "Lasso": {
            "alpha": [0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0, 500.0],
        },
        # Total: 9 combinaciones

        "DecisionTree": {
            "max_depth": [5, 10, 15, 20, 25, None],      # 6 opciones
            "min_samples_split": [2, 5, 10, 20],         # 4 opciones
            "min_samples_leaf": [1, 2, 4, 8],            # 4 opciones
        }
        # Total: 6×4×4 = 96 combinaciones
    }
    return param_grids
```

En total son 180 + 300 + 9 + 9 + 96 = 594 combinaciones, es decir, 2.970 fits con 5 folds.

En RandomForest, el grid cuida sobre todo el overfitting. Un `max_depth` más bajo y un `min_samples_leaf` más alto impiden que cada árbol memorice ruido, y `None` deja crecer los árboles sin límite por si el dataset pide divisiones profundas:

```python
"max_depth": [10, 15, 20, 25, None],
"min_samples_leaf": [1, 2, 4],
```

En GradientBoosting hay que repartir el trabajo entre cuánto aprende cada árbol y cuántos árboles hay. Con un learning rate de 0,01 y 200 árboles se aprende despacio; con 0,2 y 50 se termina antes, a riesgo de perder precisión. El grid prueba los dos extremos. Aparte, un `subsample` de 0,8 o 0,9 entrena cada árbol con esa fracción de los datos, lo que también reduce el overfitting.

```python
"n_estimators": [50, 100, 150, 200],
"learning_rate": [0.01, 0.05, 0.1, 0.15, 0.2],
```

En Ridge y Lasso, `alpha` va de casi no regularizar (0,01) a empujar los coeficientes hacia 0 (500), en una escala más o menos logarítmica que cubre mejor el espacio que una lineal. Lasso deja algunos coeficientes exactamente en 0 y con eso descarta features; Ridge los achica y las conserva todas. Si gana Lasso, puede ser señal de que algunas features son ruido.

```python
"alpha": [0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0, 500.0],
```

Todos los algoritmos pasan por la misma función:

```python
def train_model_with_gridsearch(
    model: Any,
    param_grid: Dict[str, list],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: int = 5
) -> Tuple[Any, Dict[str, Any], float, Dict[str, float]]:
    """Train model with K-fold Cross-Validation via GridSearchCV."""

    start_time = time.time()

    grid_search = GridSearchCV(
        estimator=model,
        param_grid=param_grid,
        cv=cv,  # 5-fold cross-validation por defecto
        scoring='neg_mean_absolute_error',  # CRÍTICO
        n_jobs=-1,  # Paralelización
        verbose=0,
        return_train_score=True  # Para detectar overfitting
    )

    grid_search.fit(X_train, y_train)

    training_time = time.time() - start_time

    # Extract cross-validation results
    cv_metrics = {
        "mean_test_score": float(-grid_search.best_score_),
        "std_test_score": float(grid_search.cv_results_['std_test_score'][grid_search.best_index_]),
        "mean_train_score": float(-grid_search.cv_results_['mean_train_score'][grid_search.best_index_]),
        "std_train_score": float(grid_search.cv_results_['std_train_score'][grid_search.best_index_]),
    }

    return grid_search.best_estimator_, grid_search.best_params_, training_time, cv_metrics
```

Cuatro de sus argumentos deciden cómo busca. El primero es la métrica con la que se elige dentro de cada grid:

```python
scoring='neg_mean_absolute_error'
```

El MAE se lee en dólares. Con uno hipotético de 15.000 puedes decir que el modelo se equivoca en 15.000 dólares en promedio, mientras que con un R² de 0,85 todavía tienes que explicar qué significa para el negocio. El RMSE también está en dólares, pero los errores grandes pesan mucho más. El `neg_` aparece porque GridSearchCV siempre maximiza, y maximizar `-MAE` es lo mismo que minimizar el MAE. Por eso la función vuelve a invertir el signo al guardar los resultados.

```python
cv=5
```

```python
n_jobs=-1
```

Con 5 folds, cada vuelta entrena con el 80 % y valida con el 20 %. Con 10 habría menos sesgo y el doble de fits, algo que conviene cuando tienes pocos datos (menos de 1.000 filas); aquí hay 16.512. Y `n_jobs=-1` reparte los fits entre todos los núcleos. Si cada uno tardara 2 segundos, un valor hipotético, los 900 de RandomForest pasarían de 30 minutos a unos 4 con 8 núcleos y un reparto perfecto.

El último argumento guarda también el error en los datos de entrenamiento, y con los dos se mide la brecha:

```python
return_train_score=True
```

```python
# Los dos son MAE, así que más bajo es mejor: el overfitting se ve
# como un error de training mucho menor que el de validación.
ratio = cv_metrics['mean_test_score'] / cv_metrics['mean_train_score']
if ratio > 1.5:
    print(f"WARNING: validation MAE is {ratio:.2f}x train MAE")
```

Con los valores que el Step 05 guardó para su ganador (MAE de 16.663,88 en entrenamiento y de 30.908,51 en validación), imprime:

```
WARNING: validation MAE is 1.85x train MAE
```

El umbral de 1,5 es un corte arbitrario, no un estándar. Una brecha así no descalifica al modelo por sí sola, porque lo que cuenta es el error de validación, pero sí te dice que hay margen para regularizar.

### Cuatro maneras de promediar el mismo error

```python
def evaluate_model(model: Any, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, float]:
    """Evalúa modelo con métricas business-focused."""

    y_pred = model.predict(X_test)
    y_true = y_test.values

    # Traditional metrics
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    # Business-focused percentage error metrics
    mape = mean_absolute_percentage_error(y_true, y_pred)
    smape = symmetric_mean_absolute_percentage_error(y_true, y_pred)
    wmape = weighted_mean_absolute_percentage_error(y_true, y_pred)
    median_ape = median_absolute_percentage_error(y_true, y_pred)

    # Prediction accuracy at different thresholds
    within_5pct = predictions_within_threshold(y_true, y_pred, 0.05)
    within_10pct = predictions_within_threshold(y_true, y_pred, 0.10)
    within_15pct = predictions_within_threshold(y_true, y_pred, 0.15)

    return {
        "mae": float(mae),
        "rmse": float(rmse),
        "r2": float(r2),
        "mape": float(mape),
        "smape": float(smape),
        "wmape": float(wmape),
        "median_ape": float(median_ape),
        "within_5pct": float(within_5pct),
        "within_10pct": float(within_10pct),
        "within_15pct": float(within_15pct)
    }
```

Predecir 500.000 dólares cuando son 510.000 es un error del 2 %. Predecir 100.000 cuando son 110.000 es uno del 9 %. Los dos fallan por 10.000, y al MAPE le duele más el segundo, así que los distritos baratos pesan más en el promedio. De las otras tres medidas, solo el wMAPE cuenta igual esos dos errores:

```python
mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
```

```python
smape = np.mean(np.abs(y_true - y_pred) / ((np.abs(y_true) + np.abs(y_pred)) / 2)) * 100
```

```python
wmape = np.sum(np.abs(y_true - y_pred)) / np.sum(np.abs(y_true)) * 100
```

```python
median_ape = np.median(np.abs((y_true - y_pred) / y_true)) * 100
```

SMAPE divide entre el promedio del valor real y el predicho. Va de 0 a 200 %, mientras que el MAPE no tiene techo, así que una sola predicción desorbitada no dispara el resultado. A pesar del nombre no es perfectamente simétrico: con el mismo error en dólares, castiga un poco más predecir de menos.

wMAPE suma todos los errores y los divide entre la suma de los valores reales, de modo que 10.000 dólares pesan lo mismo en un distrito barato que en uno caro. Es la métrica que optimiza el Step 06, porque es más estable cuando los precios varían mucho. (El RandomForest registrado viene de un sweep anterior, `f73ao31m`, que todavía minimizaba el MAPE a secas.)

La mediana no se deja mover por los extremos. Si el 95 % de las predicciones falla por un 4 % y el otro 5 % falla por un 60 %, el MAPE es de 6,8 % y la mediana, de 4 %.

Para contárselo a alguien fuera del equipo hay una medida más fácil:

```python
within_5pct = predictions_within_threshold(y_true, y_pred, 0.05)
# Porcentaje de predicciones con error <5%
```

El ganador del Step 05 deja el 24,7 % de sus predicciones dentro de ese 5 %. Si subes el umbral al 10 %, son el 45,3 %. A los stakeholders eso les resulta más fácil de leer que un MAPE de 16,98 %.

### En enero, el ganador no llegó al Step 06

Dentro de cada algoritmo el grid elige por MAE, y entre los cinco gana el que tenga menor MAPE. El step guarda a su ganador en `best_model_summary.yaml`; este es el archivo guardado, sin las desviaciones de los 5 folds:

```yaml
best_model:
  best_model_name: GradientBoosting
  metrics:
    mae: 30165.953204020556
    rmse: 46096.54538979274
    r2: 0.8378451664971276
    mape: 16.982594727558084
    smape: 15.351920253241126
    wmape: 14.679273848181436
    median_ape: 11.255930380422164
    within_5pct: 24.709302325581394
    within_10pct: 45.32461240310077
    within_15pct: 60.876937984496124
  cv_metrics:
    mean_test_score: 30908.51392500937
    mean_train_score: 16663.880972609153
  best_params:
    learning_rate: 0.1
    max_depth: 7
    n_estimators: 200
    subsample: 0.9
  training_time: 677.9820940494537
  source_step: 05_model_selection
all_model_names:
- DecisionTree
- GradientBoosting
- Lasso
- RandomForest
- Ridge
```

Ganó GradientBoosting. El archivo solo conserva las métricas del ganador. La corrida de diciembre repitió la comparación con los mismos datos y guardó las de los cinco: el random forest quedó segundo, con 17,59 % ([tabla en la Parte 2](/es/post/anatomia-pipeline-mlops-parte-2/#model-choice)).

En enero, el Step 05 todavía no escribía ese archivo, y su ganador se quedó en el bucket. `main.py` no se lo pasaba al Step 06, que siempre afinaba un random forest, y ese es el modelo que se registró y que sigue la serie:

| Métrica en test | GradientBoosting (Step 05) | RandomForest (Step 06, registrado) | GradientBoosting (sweep posterior) |
|---|---:|---:|---:|
| MAPE | 16,98 % | 20,40 % | 16,55 % |
| RMSE | 46.096,55 | 53.277,02 | 45.076,44 |
| MAE | 30.165,95 | 36.119,02 | 29.325,18 |
| R² | 0,8378 | 0,7834 | 0,8449 |

GradientBoosting salió mejor las dos veces, en el Step 05 y en el sweep posterior. Pero los 3,4 puntos entre las dos primeras columnas no son lo que separa a los algoritmos, porque cada uno se ajustó de una manera distinta. Con la misma búsqueda para los dos, la de diciembre, la distancia es de 0,6 puntos. El repo no registra por qué la corrida de enero se quedó con RandomForest, y no me voy a inventar una razón. Si había un motivo, una línea en `config.yaml` habría bastado para dejarlo escrito.

En febrero el repo corrigió esa entrega. `main.py` ahora lee al ganador en `best_model_summary.yaml` y se lo pasa al Step 06, y el `RandomForest` de `config.yaml` solo se usa cuando ese archivo no se puede leer. Al preprocesamiento le hace falta lo mismo: que el paso que lo ajusta lo guarde y que la API lo cargue. Eso llegó en diciembre.

<a name="conclusions"></a>
<a name="conclusiones"></a>
## Primero correcto, después mejor

En febrero, este proyecto cumplía con casi todo lo que uno revisaría en una lista. Los datos están en GCS, el código y la configuración en git, los seeds son fijos y `uv.lock` fija las versiones del entorno de entrenamiento. Cada modelo del registry conserva sus parámetros y sus métricas. Los pull requests corren lint y tests, y para promover un modelo a Production se exige un R² mínimo y un MAPE máximo. El servicio valida las entradas con Pydantic y puede registrar en W&B unas métricas de cada request.

Y aun así, la API multiplicaba por cinco el error del modelo.

Todo ese orden no evitó el bug, pero permitió encontrarlo. El modelo, sus parámetros y sus métricas estaban guardados; los mismos datos y el mismo seed dieron el mismo modelo; había una cifra, 20,40 %, contra la cual comparar. Lo que falló fue la pieza de al lado del modelo, y no tenía tests.

### En qué orden arreglarlo

Esta es la lista de febrero. La primera fila se hizo en diciembre, y también se subió `schemas.py` a git.

| Qué | Por qué | Costo | Cuándo |
|---|---|---|---|
| Un solo preprocesamiento, sin `HousingPreprocessor`, y la prueba de paridad en el CI | 107,01 % de MAPE tal como se sirve, frente a 20,40 % | Bajo | Antes de servir una sola predicción |
| Tests para los Steps 02 a 07 y para la API, con `app/models/schemas.py` en git | La cobertura de `src/` es del 9 % | Medio | Ya, empezando por el preprocesamiento |
| Drift y error sobre requests reales ([Parte 4](/es/post/anatomia-pipeline-mlops-parte-4/)) | El modelo falla sin avisar | Medio | Guardar cada request con su predicción desde el día 1; las alertas, con tráfico |
| Deployment y rollback automáticos | Los dos se corren a mano | Medio | Cuando despliegues tan seguido que duela |
| Canary deployments | Poco impacto a esta escala | Alto | Si despliegas varias veces por semana |
| Feature store | Ninguno: las features son ligeras | Alto | Nunca, a menos que agregues features pesadas |

Redis para guardar predicciones en caché solo hace falta si la latencia llega a ser un problema. Yo dejaría fuera también Kafka, Kubernetes y servir varios modelos a la vez: un solo servicio HTTP en Cloud Run, que agrega instancias por su cuenta, es un comienzo más simple. Este proyecto no tiene prueba de carga, así que no puedo decir hasta dónde aguantaría.

También tardó meses en llegar a este estado, y no necesitas implementarlo entero el primer día. Mi regla es el sistema más simple que cumpla los requisitos, pero comprobando primero que los cumple.

### Con otro dataset, algunas decisiones cambiarían

El KMeans se eligió con el silhouette y no con la validación cruzada del modelo completo, que es más rigurosa y más lenta. Aquí importa poco, porque `cluster_label` pesa 0,0048. Si el clustering es importante en tu modelo, reconsidéralo.

Los 60 runs del sweep son un presupuesto razonable para un dataset de este tamaño, pero uno complejo, con muchas interacciones no lineales, podría pedir más de 200. Los steps corren uno después del otro, y los más lentos son los de búsqueda: en el Step 05, solo el grid de GradientBoosting tomó 678 segundos, algo más de 11 minutos. Si tu pipeline tarda horas, busca tareas en paralelo con Airflow o Prefect.

El MAPE funciona con estos precios, que van de unos 15.000 a 500.000 dólares y nunca son cero. Con valores cercanos a cero la división se dispara, y si lo que te preocupa son los errores grandes, usa RMSE.

### La primera versión de esta parte elogiaba el truco {#lo-que-cuesta-la-prueba-de-paridad}

Cuando salió esta parte, en enero, presentaba el KMeans sintético como un truco digno de copiar, y avisaba del riesgo: algunas etiquetas saldrían distintas y el MAPE se movería menos de un 0,3 %. Eso último se sostuvo. En el test set, los clusters equivocados cuestan 0,04 puntos.

Un poco más adelante, la misma versión decía que el preprocesamiento vivía en una sola clase, compartida por el entrenamiento y la API. El ejemplo que seguía a esa frase ya mostraba dos clases, con nombres distintos. Ahí estaba el error de casi 87 puntos, descrito como la garantía contra este mismo problema. El riesgo que quedó anotado resultó inofensivo, y el que hizo el daño estaba anotado como resuelto.

La prueba de paridad no depende de que alguien dude de la frase correcta. Pide poco: que cada entrenamiento deje guardadas unas filas crudas con sus predicciones, y que la API cargue el mismo módulo y la misma versión de scikit-learn que las produjeron. Con ella puesta, cuando alguien te traiga un modelo 3,4 puntos mejor, vas a poder decirle si esos puntos llegan a la API.

El 107,01 % no le llegó a nadie, porque la API no tiene tráfico. Los 32 tests que pasaban no tuvieron nada que ver con eso. Con tráfico, ¿quién se habría dado cuenta? Por ahí empieza la [Parte 4](/es/post/anatomia-pipeline-mlops-parte-4/).

## Referencias y recursos

**Libros:**
- Géron, A. (2022). *Hands-On Machine Learning with Scikit-Learn, Keras & TensorFlow* (3rd ed.). O'Reilly. El capítulo 2 es la base de este proyecto: el dataset de California Housing, el feature engineering y la selección de modelos. El libro se enfoca en el modelo, y esta serie agrega la infraestructura de producción.
- Huyen, C. (2022). *Designing Machine Learning Systems*. O'Reilly. El capítulo 7 trata del deployment y del peligro de mantener dos pipelines; el 10, de la infraestructura, incluidos los feature stores. Si solo lees un libro sobre MLOps, que sea este.
- Lakshmanan, V., Robinson, S. y Munn, M. (2020). *Machine Learning Design Patterns*. O'Reilly. El capítulo 6 reúne los patrones de reproducibilidad, incluido Transform.

**Herramientas:** [MLflow](https://mlflow.org/) para el registry y los experimentos, [Weights & Biases](https://wandb.ai/) para los sweeps, [Hydra](https://hydra.cc/) para la configuración, [FastAPI](https://fastapi.tiangolo.com/) para la API, [Streamlit](https://streamlit.io/) para el frontend, [Google Cloud Storage](https://cloud.google.com/storage) para los artifacts y [Docker](https://www.docker.com/) para los contenedores.

**Repositorio:** [github.com/carlosjimenez88M/mlops-hand-on-ML-and-pytorch](https://github.com/carlosjimenez88M/mlops-hand-on-ML-and-pytorch/tree/cap2-end_to_end/cap2-end_to_end)
- `/api`: FastAPI, que busca el modelo en varios lugares. La rama ya tiene el preprocesamiento corregido; [la versión de febrero](https://github.com/carlosjimenez88M/mlops-hand-on-ML-and-pytorch/tree/22f75b5aa8745f2413b020ab8452cf6977b1623a/cap2-end_to_end/api) tiene el error que se describe aquí
- `/src`: el pipeline modular (01-07) con MLflow tracking
- `/tests`: en febrero, tests del Step 01 y fixtures compartidas; en diciembre se agregaron pruebas de paridad
- `/.github/workflows` (en la raíz del repositorio): CI, entrenamiento, promoción y drift

---

**[← Parte 2: el último eslabón entre un precio y sus datos no coincidía](/es/post/anatomia-pipeline-mlops-parte-2/)** | **[Parte 4: el chequeo de drift compara el dataset consigo mismo →](/es/post/anatomia-pipeline-mlops-parte-4/)**


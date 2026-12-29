---
translationKey: "mlops-anatomy-3"
title: "Anatomía de un Pipeline MLOps - Parte 3: Testing, Training/Serving Skew y Preparación para Producción"
date: 2026-01-13
draft: false
tags: ["mlops", "testing", "production", "data-drift", "monitoring"]
categories: ["MLOps", "Engineering"]
author: "Carlos Daniel Jiménez"
description: "Parte 3: Selección de modelos, testing, training/serving skew medido y corregido, data drift, monitoreo del modelo y checklist de producción."
series: ["Anatomía de un Pipeline MLOps"]
readerGuide:
  summary: "¿Qué debe pasar después de entrenar el modelo? Esta parte examina la selección, el testing, el drift, el monitoreo y las comprobaciones operativas que necesita un sistema desplegado."
  scope: "Patrones de ingeniería y ejemplos. Elige los criterios de evaluación y los umbrales de monitoreo según tu aplicación y lo que cuestan sus errores."
---

> **Serie MLOps Completo:** [← Parte 1: Pipeline](/es/post/anatomia-pipeline-mlops-parte-1/) | [← Parte 2: Deployment](/es/post/anatomia-pipeline-mlops-parte-2/) | **Parte 3 (actual)**

<a name="model-strategies"></a>
## 11. Estrategias de Selección de Modelos y Parámetros

### El Flujo Completo: Selection → Sweep → Registration

Este pipeline implementa una **estrategia de tres fases** para optimización de modelos, cada una con un propósito específico:

```
Step 05: Model Selection
├── Compara 5 algoritmos con GridSearch (de 9 a 300 combos/modelo)
├── Objetivo: Comparar familias de modelos (Random Forest vs Gradient Boosting vs ...)
├── Métrica principal: MAPE (Mean Absolute Percentage Error)
└── Output: Mejor algoritmo + sus mejores parámetros del grid

Step 06: Hyperparameter Sweep
├── Optimiza UN algoritmo, el que indica config.yaml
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

**¿Por qué tres steps separados?** Un sweep de 60 runs para cada uno de los 5 algoritmos serían 300 runs, la mayoría gastados en modelos que vas a descartar. Primero decides **estrategia** (qué algoritmo), luego **tácticas** (qué hiperparámetros).

---

### Step 05: Model Selection - Comparación de Algoritmos

#### Los 5 Modelos Candidatos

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

**Por qué estos modelos:**

1. **RandomForest**: Ensemble de árboles, robusto, maneja no-linealidades
2. **GradientBoosting**: Boosting secuencial, a menudo más preciso que RF pero más lento de entrenar
3. **Ridge**: Regresión lineal con regularización L2, rápido, interpretable
4. **Lasso**: Regresión lineal con regularización L1, hace feature selection
5. **DecisionTree**: Baseline simple, útil para comparación

**Lo que falta (deliberadamente):**
- **XGBoost/LightGBM**: No incluidos para reducir dependencias, pero fácil de agregar
- **Neural Networks**: Overkill para este problema (20k muestras, features tabulares)
- **SVR**: Muy lento en datasets grandes, no escala bien

#### Parameter Grids: GridSearch Inicial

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

En total: 180 + 300 + 9 + 9 + 96 = **594 combinaciones**, es decir, 2,970 fits con 5 folds.

#### Decisiones de Diseño de los Grids

**1. RandomForest: Foco en Overfitting Control**

```python
"max_depth": [10, 15, 20, 25, None],
"min_samples_leaf": [1, 2, 4],
```

**Razonamiento:** Random Forest tiende a overfit en datasets pequeños. `max_depth` y `min_samples_leaf` controlan cuánto crece cada árbol: un `max_depth` **más bajo** y un `min_samples_leaf` **más alto** evitan que el modelo memorice ruido.

**None en max_depth:** Permite árboles de profundidad ilimitada. Útil cuando el dataset tiene patrones complejos que requieren splits profundos.

**2. GradientBoosting: Balance Learning Rate vs N_estimators**

```python
"n_estimators": [50, 100, 150, 200],
"learning_rate": [0.01, 0.05, 0.1, 0.15, 0.2],
```

**Trade-off clásico:**
- **Learning rate bajo (0.01) + muchos estimators (200):** Aprendizaje lento pero preciso
- **Learning rate alto (0.2) + pocos estimators (50):** Rápido pero puede divergir

GridSearch explora ambos extremos.

**subsample < 1.0:** Stochastic Gradient Boosting. Solo usa 80-90% de datos en cada iteración, reduce overfitting.

**3. Ridge/Lasso: Alpha en Escala Logarítmica**

```python
"alpha": [0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0, 500.0],
```

Alpha controla regularización:
- **Alpha bajo (0.01):** Casi sin regularización, modelo complejo
- **Alpha alto (500):** Regularización fuerte, modelo simple (coeficientes cercanos a 0)

Escala logarítmica cubre el espacio de manera más uniforme que escala lineal.

**Lasso vs Ridge:**
- **Lasso (L1):** Fuerza coeficientes a **exactamente 0** → feature selection automática
- **Ridge (L2):** Coeficientes pequeños pero **no cero** → mantiene todas las features

Si Lasso gana, puede ser señal de que algunas features son ruido.

**4. DecisionTree: Baseline de Comparación**

Un solo árbol tiene varianza alta y hace overfitting con facilidad, pero sirve para:
- Verificar que el pipeline funciona correctamente
- Marcar un mínimo: si RandomForest y GradientBoosting, que combinan muchos árboles, no superan a uno solo, algo está mal

#### La Función de Entrenamiento con GridSearch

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

#### Decisiones Críticas

**1. Scoring: neg_mean_absolute_error**

```python
scoring='neg_mean_absolute_error'
```

**¿Por qué MAE y no RMSE o R²?**

- **MAE (Mean Absolute Error)**: Penaliza errores linealmente
- **RMSE**: Penaliza errores cuadraticamente (errores grandes pesan mucho más)
- **R²**: Métrica relativa, difícil de interpretar en términos de negocio

Con números hipotéticos:
- MAE = $15,000 → "El modelo se equivoca $15k en promedio"
- R² = 0.85 → ¿Qué significa para el negocio?

**neg_mean_absolute_error:** GridSearchCV siempre **maximiza** el score. Como un MAE más bajo es mejor, scikit-learn le cambia el signo: maximizar `-MAE` es lo mismo que minimizar el MAE. Por eso la función de arriba vuelve a invertir el signo al guardar los resultados.

**2. Cross-Validation: 5 Folds**

```python
cv=5
```

**¿Por qué 5 y no 10?**

- **5-fold:** Balance entre bias (sesgo) y variance (varianza)
  - Cada fold tiene 80% training, 20% validation
  - Más rápido que 10-fold (2x menos fits)

- **10-fold:** Menos bias pero más costo computacional
  - Útil cuando tienes pocos datos (<1000 samples)

Con 16,512 training samples, 5-fold es suficiente.

**3. return_train_score=True**

```python
return_train_score=True
```

Esto loggea el score en **training set** además de validation set. Permite detectar overfitting:

```python
# Los dos son MAE, así que más bajo es mejor: el overfitting se ve
# como un error de training mucho menor que el de validación.
ratio = cv_metrics['mean_test_score'] / cv_metrics['mean_train_score']
if ratio > 1.5:
    print(f"WARNING: validation MAE is {ratio:.2f}x train MAE")
```

Con los valores que el Step 05 guardó para su ganador (MAE de 16,663.88 en training y de 30,908.51 en validación), imprime:

```
WARNING: validation MAE is 1.85x train MAE
```

El umbral de 1.5 es un corte arbitrario, no un estándar. Una brecha así no descalifica al modelo por sí sola, porque lo que cuenta es el error de validación, pero sí te dice que hay margen para regularizar.

**4. n_jobs=-1: Paralelización**

```python
n_jobs=-1
```

Usa todos los CPU cores disponibles. En una máquina con 8 cores, 180 combinaciones × 5 folds = 900 fits se distribuyen en paralelo.

Si cada fit tardara 2 segundos (un valor hipotético, para hacerse una idea):

- **Sin paralelización:** 900 fits × 2s = 30 minutos
- **Con 8 cores:** ~4 minutos, suponiendo un reparto perfecto

#### Métricas de Evaluación: Más Allá de MAPE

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

**Por Qué 4 Variantes de MAPE:**

**1. MAPE (Mean Absolute Percentage Error)**

```python
mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
```

**Problema:** Sesgado hacia valores bajos.

- Si predices $500k y el valor real es $510k → error = 2%
- Si predices $100k y el valor real es $110k → error = 9%

Ambos fallan por $10k, pero MAPE penaliza más el segundo.

**2. SMAPE (Symmetric MAPE)**

```python
smape = np.mean(np.abs(y_true - y_pred) / ((np.abs(y_true) + np.abs(y_pred)) / 2)) * 100
```

Usa el promedio de `y_true` y `y_pred` en el denominador:
- Rango: 0-200% (vs 0-∞% de MAPE), así que una sola predicción desorbitada no dispara el promedio
- A pesar del nombre, no es perfectamente simétrico: con el mismo error en dólares, penaliza un poco más predecir de menos

**3. wMAPE (Weighted MAPE)**

```python
wmape = np.sum(np.abs(y_true - y_pred)) / np.sum(np.abs(y_true)) * 100
```

Suma total de errores dividida por suma total de valores reales. Las casas baratas dejan de dominar el resultado, porque cada error pesa lo que vale en dólares.

**Es la métrica que optimiza el Step 06 (Sweep)**, porque es más estable que MAPE cuando los precios varían mucho. El RandomForest registrado viene de un sweep anterior, `f73ao31m`, que todavía minimizaba el MAPE a secas.

**4. Median APE**

```python
median_ape = np.median(np.abs((y_true - y_pred) / y_true)) * 100
```

Mediana en lugar de media. Robusto a outliers.

Ejemplo hipotético: el 95% de las predicciones falla por un 4% y el otro 5% falla por un 60%:
- **MAPE:** 6.8% (el promedio incluye los outliers)
- **Median APE:** 4% (los outliers no mueven la mediana)

**Within-X% Metrics**

```python
within_5pct = predictions_within_threshold(y_true, y_pred, 0.05)
# Porcentaje de predicciones con error <5%
```

**Interpretación de negocio:** "El 45% de nuestras predicciones está dentro de ±10% del valor real." Es el dato del ganador del Step 05, y a los stakeholders les resulta más fácil de leer que "MAPE = 16.98%".

#### Output del Step 05

El step guarda a su ganador en `best_model_summary.yaml`. Este es el archivo guardado, sin las desviaciones de los 5 folds:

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

**Ganó GradientBoosting**, con un MAPE de 16.98%. El archivo solo conserva las métricas del ganador, así que no puedo darte los números de los otros cuatro modelos.

#### El Modelo Que Sigue No Es el Que Ganó

El Step 06 no lee este resultado. Afina el algoritmo que indique `config.yaml`, y ahí dice `best_model_type: "RandomForest"`. Ese es el modelo que se afinó, se registró y se usa en el resto de esta serie:

| Métrica en test | GradientBoosting (Step 05) | RandomForest (Step 06, registrado) | GradientBoosting (sweep posterior) |
|---|---:|---:|---:|
| MAPE | 16.98% | 20.40% | 16.55% |
| RMSE | 46,096.55 | 53,277.02 | 45,076.44 |
| MAE | 30,165.95 | 36,119.02 | 29,325.18 |
| R² | 0.8378 | 0.7834 | 0.8449 |

GradientBoosting salió mejor las dos veces, antes y después del sweep. El repo no registra por qué se mantuvo RandomForest, así que no me voy a inventar una razón. Si reproduces este pipeline, los números dicen que cambies `best_model_type` a `GradientBoosting`.

---

### Lo Que Esta Estrategia Logra

**Sin model selection:**
- "Usé Random Forest porque lo usa todo el mundo"
- No tienes evidencia de cómo se compara con Gradient Boosting

**Con model selection:**
- "Comparé 5 algoritmos con 5-fold CV. Ganó GradientBoosting con un MAPE de 16.98%. Aquí está el resumen guardado."
- Tienes la evidencia, y también una forma de notar cuando una decisión posterior no la sigue

Comparar no basta: **hay que conectar el resultado con el siguiente paso, o dejar escrito por qué no se hizo.** Aquí habría bastado una línea en `config.yaml` con la razón.

---

<a name="testing"></a>
## 12. Testing: Fixtures, Mocking y Coverage Real

### Por Qué Testear ML Es Diferente

Los tests en ML no son como tests en web apps. No puedes hacer:

```python
def test_model_predicts_correct_value():
    model = load_model()
    assert model.predict([[1, 2, 3]]) == 452600.0  # ERROR: Esto es absurdo
```

Un modelo entrenado con seed fijo es determinístico, pero su número exacto cambia cada vez que lo reentrenas con otros datos u otros hiperparámetros. Fijarlo en un test solo te dice que algo cambió, no que algo se rompió.

**Lo que SÍ puedes testear:**

1. **Contratos de datos:** Inputs/outputs tienen los tipos correctos
2. **Invariantes:** Predicciones están en rango esperado
3. **Reproducibilidad:** Mismo input → mismo output (con seed fijo)
4. **Pipeline integrity:** Steps corren sin explotar
5. **Integración:** Components se comunican correctamente

### conftest.py: Fixtures Compartidas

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

### Test de Imputación: Contratos de Datos

Los dos tests usan la fixture anterior y la clase real del Step 02:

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

### Test de Integración: El Step 02 de Bucket a Bucket

Un test de integración no necesita la nube real. Basta con un bucket en memoria: lo que el step sube se puede descargar y revisar. Este cubre solo el Step 02, no los siete steps:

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

Estos tres tests no forman parte de la suite del repo. Corridos contra su código, en un solo archivo dentro de `tests/`, dan:

```
tests/test_step02_post.py::test_imputer_fills_the_gaps_and_nothing_else PASSED [ 33%]
tests/test_step02_post.py::test_imputation_is_reproducible PASSED        [ 66%]
tests/test_step02_post.py::test_step_02_from_bucket_to_bucket PASSED     [100%]

============================== 3 passed in 10.02s ==============================
```

### Coverage Real

Esta es la suite del repo, corrida sobre una copia limpia, sin credenciales de nube y sin red. Las variables son de relleno: sin `GCS_BUCKET_NAME`, la configuración del Step 01 falla al importarse y pytest ni siquiera recolecta los tests.

```bash
GCS_BUCKET_NAME=test-bucket GCP_PROJECT_ID=test-project \
WANDB_PROJECT=test WANDB_MODE=disabled \
pytest tests --cov=src --cov-report=term
```

La tabla de coverage y la línea final:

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

**Los dos fallos** vienen del entorno: un test necesita Docker instalado y el otro espera el modelo entrenado, que no está en git. El que se salta descarga el dataset de GitHub.

**El 80% engaña.** Mira la tabla: solo aparece el Step 01. Por defecto, coverage deja fuera los archivos que ningún test importa cuando están en carpetas sin `__init__.py`, y aquí esos son los Steps 02 a 07. Con `include_namespace_packages = true` en la sección `[report]` de la configuración de coverage, la misma suite da:

```
TOTAL                                                              2661   2423     9%
```

**9%**, con los Steps 02 a 07 en cero. Varios tests de la suite sí hablan de imputación o de feature engineering, pero ejercitan pandas y scikit-learn directamente, no las clases del pipeline. El API tiene sus propios tests, y no arrancan desde un clon limpio: una regla `models/` en `.gitignore` dejó `app/models/schemas.py` fuera de git.

### Lo Que Esto Logra

**Sin tests:** "Creo que funciona, corrí el notebook una vez y no explotó."

**Con tests, y una mirada honesta al coverage:** "El Step 01 está cubierto. Los Steps 02 a 07 y el API no, y sé por dónde empezar."

Los tests **no garantizan que el modelo sea bueno**. Solo responden por el código que de verdad ejecutan, así que antes de confiar en el porcentaje, mira qué archivos incluye.

---

<a name="production-patterns"></a>
## 13. Patrones de Producción Que Nadie Te Cuenta

### El Problema Real del Serving

Aquí está lo que pocos tutoriales te dicen: entrenar el modelo es la parte corta. La larga es hacer que ese modelo sirva predicciones confiables, día tras día, sin explotar.

Los cursos de ML terminan con `model.save('model.pkl')`. La realidad de producción empieza con preguntas como:

- ¿Qué pasa si el modelo necesita un KMeans entrenado para generar features?
- ¿Guardas el KMeans también? ¿Y si pesa 500MB?
- ¿Cómo garantizas que el preprocesamiento en producción es EXACTAMENTE igual al de entrenamiento?
- ¿Y si la distribución de datos cambia y tu modelo empieza a fallar silenciosamente?

Este pipeline responde bien a algunas de estas preguntas y se equivocó en una, la más cara. Vamos a diseccionarlas.

---

### 13.1. El Transform Pattern: En Qué Falla el Truco del KMeans Sintético

**Contexto:** En el Step 03 (Feature Engineering), el pipeline entrena un KMeans sobre latitud/longitud. En la corrida guardada usó 2 clusters, el valor con el silhouette más alto (0.7562). El modelo final necesita `cluster_label` como feature.

**Problema clásico:**

```python
# Durante training
kmeans = KMeans(n_clusters=2, random_state=42)
kmeans.fit(X_geo)  # Entrena con los 20,640 distritos del dataset
df['cluster_label'] = kmeans.predict(X_geo)

# Entrenas el modelo
model.fit(df, y)

# ¿Ahora qué? ¿Cómo llevas ese kmeans al API?
```

**La solución tentadora:** no llevarlo a ninguna parte. Lo reconstruyes en el API y te ahorras un artifact que guardar, versionar y mantener sincronizado con el modelo. Es lo que hace este proyecto en `api/app/core/preprocessor.py`:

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

Se ve elegante: cero artifacts adicionales y un API que no depende de nada. El problema es que **este no es el KMeans de training. Es otro.** Lo único que comparten es `random_state=42`:

| | Training | API |
|---|---|---|
| Datos | 20,640 distritos reales | 950 puntos aleatorios uniformes + 50 en cinco ciudades |
| Clusters | 2 | 10 |
| Orden de coordenadas | latitud, longitud | longitud, latitud |

Un seed fija las decisiones aleatorias del algoritmo, no su resultado. Con otros datos y otro número de clusters, el cluster 1 del API no tiene nada que ver con el cluster 1 de training.

**¿Qué tan distintos son?** Una comparación local sobre el dataset público, con un RandomForest que reproduce exactamente las métricas de la corrida guardada, da:

- El **98.2%** de los distritos recibe una etiqueta distinta a la de training.
- Parte de eso es solo numeración, así que la comparación se repitió con el emparejamiento de etiquetas que más favorece al API. Aun así, el **19.9%** no coincide.

Y esto es lo que les hace a las predicciones en el test set:

| Lo que recibe el modelo | MAPE |
|---|---:|
| Features preparadas como en training | 20.40% |
| Las mismas features, pero con el `cluster_label` sintético del API | 20.44% |
| Todo lo que produce el preprocesador del API, tal como está | **107.01%** |

La segunda fila tranquiliza, y es una trampa. El MAPE casi no se mueve porque este modelo apenas usa esa feature: `cluster_label` tiene una importancia de 0.0048, frente a 0.4083 de `median_income`. El truco no está bien; está mal en un lugar que pesa muy poco. En un modelo que sí dependiera de sus clusters, no habría ese colchón.

La tercera fila es otro problema, mucho más grande, y es el tema de la siguiente sección.

**Lo que dice de verdad el Transform pattern**

El nombre viene de *Machine Learning Design Patterns*, de Lakshmanan, Robinson y Munn (O'Reilly, 2020, capítulo 6), y significa lo contrario de reconstruir: las transformaciones, con todo lo que aprendieron de los datos de entrenamiento, se guardan **junto con el modelo**, para que se apliquen solas al momento de predecir.

Un KMeans ajustado es estado aprendido, igual que las medias de un `StandardScaler` o las categorías de un `OneHotEncoder`. **El estado aprendido se guarda. No se recrea.**

**¿Qué puedes recalcular entonces en el API?** Lo que no aprende nada de los datos:

- **Puedes recalcular:** ratios entre columnas, `log1p`, partes de una fecha. Solo dependen de la fila.
- **Tienes que guardar:** medianas para imputar, scalers, encoders, clusters, PCA, target encoding. Dependen del training set.

Y las excusas de siempre para no guardarlo aquí no se sostienen. En la corrección que verás más abajo, todo el preprocesamiento ajustado ocupa 87 KB de un archivo de 23.5 MB. Viaja dentro del mismo artifact que el modelo, así que no se pueden desincronizar. Transformar una fila tomó unos 4 ms en un portátil.

---

### 13.2. Training/Serving Skew: El Asesino Silencioso

El **training/serving skew** ocurre cuando las features que recibe el modelo en producción no se construyen igual que aquellas con las que se entrenó. Huyen advierte sobre esto en el capítulo 7: mantener dos pipelines separados, uno para training y otro para inferencia, es una fuente común de bugs.

**El ejemplo de libro** (hipotético, no es de este proyecto):

```python
# En tu notebook de training
df['total_rooms_log'] = np.log1p(df['total_rooms'])

# 6 meses después, alguien implementa el API
# (sin leer el notebook completo)
features['total_rooms_log'] = np.log(features['total_rooms'])  # BUG: log vs log1p

# Con 880 habitaciones la diferencia es 0.001 y nadie se da cuenta.
# Con 0 habitaciones, log1p da 0 y log da -inf.
```

**Cómo cayó este proyecto**

Me encantaría decirte que este pipeline evita el problema. No lo evita. El preprocesamiento está escrito dos veces, en dos clases que no se conocen entre sí:

| Transformación | Training (`feature_engineer.py`) | API (`preprocessor.py`) |
|---|---|---|
| 8 columnas numéricas | imputación por mediana + `StandardScaler` | valores crudos |
| `ocean_proximity` | `OneHotEncoder` | one-hot escrito a mano, mismas columnas |
| `cluster_label` | KMeans ajustado con los datos reales | KMeans sintético |

El modelo aprendió con columnas estandarizadas, donde `total_rooms` se mide en desviaciones estándar respecto a la media. El API le manda un 880. Para los árboles, 880 desviaciones estándar y 80 desviaciones estándar son lo mismo: un valor más allá de todos los umbrales que conocen.

Se ve al pedir un precio. Este es un distrito real del dataset, junto a la bahía de San Francisco, cuyo valor registrado es 452,600:

- Con `total_rooms=880`, el camino del API responde **$352,009.54**.
- Con `total_rooms=80`, responde **$352,009.54**. Lo mismo, hasta el último centavo.

En el test set completo, ese es el 107.01% de la tabla: en promedio, el error es mayor que el precio de la propia casa. Y nada falla. No hay excepción, `/health` dice que todo está bien y la respuesta es un precio que parece razonable. **Por eso se le llama silencioso.**

**La corrección: un solo artifact**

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

Training lo ajusta, lo une al modelo y guarda **los dos en un solo archivo**:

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

Y el API deja de tener un preprocesador propio. Carga el archivo y le pasa la fila cruda. Este script corre en un proceso aparte y compara los dos caminos sobre las 4,128 filas del test set:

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

El output:

```
API preprocessor as written: MAPE 107.01%
Serialized pipeline:         MAPE 20.40%
Largest gap vs. training:    $0.00
total_rooms=880: API $352,009.54 | pipeline $405,361.77
total_rooms=80: API $352,009.54 | pipeline $391,743.37
```

De 107.01% a 20.40%, y ni un centavo de diferencia con las predicciones hechas durante el entrenamiento. El número de habitaciones también vuelve a importar.

Tres notas antes de que lo copies:

- La medición es local, sobre un modelo que reproduce exactamente la corrida guardada (MAPE de 20.40%, RMSE de 53,277.02). Para lograrlo, `KMeans` usa su inicialización por defecto, la que tenía el pipeline cuando se hizo esa corrida. El API del repo todavía usa `HousingPreprocessor`, así que este es el cambio que necesita, no algo que ya haga.
- `joblib` guarda una referencia a tu clase, no su código. El API necesita `features.py` en su imagen, y la misma versión de scikit-learn con la que entrenaste.
- El script mantiene el orden del repo, que ajusta el preprocesamiento antes de dividir los datos, para poder comparar con la corrida guardada. En un proyecto nuevo, llama a `fit` solo con `X_train`, para que el test set no se filtre en las medias.

**El test que lo habría detectado**

Un solo test basta para protegerte de esto: las predicciones servidas tienen que ser las de training.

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

Con el pipeline serializado, pasa. Si haces la misma comparación a través del preprocesador actual del API, falla así:

```
E       Not equal to tolerance rtol=1e-06, atol=0
E       
E       Mismatched elements: 4128 / 4128 (100%)
```

**El mantra:**

"Si no puedes importarlo, no puedes confiar en él." Si tu preprocesamiento está copiado y pegado entre training y serving, **ya perdiste**. Y con importar el código tampoco basta: también hay que cargar lo que ese código aprendió.

---

### 13.3. Data Drift: El Enemigo Que Este Proyecto (Aún) No Monitorea

Ahora vamos a algo que este proyecto solo tiene a medias, pero que es crítico para sistemas en producción.

**Data drift** (deriva de datos) es cuando la distribución de tus features en producción cambia con respecto a training.

El repo incluye un script que calcula PSI (`scripts/monitor_drift.py`) y un workflow que lo corre cada semana. El detalle está en lo que comparan: por defecto, `train.parquet` contra `test.parquet`. Los dos salen de la misma división del mismo dataset, así que ese chequeo no puede encontrar drift. La pieza que falta es guardar los requests reales del API y comparar esos.

Huyen lo cubre en el capítulo 8 ("Data Distribution Shifts and Monitoring"). Hay tres tipos. Los valores de training son reales, del censo de 1990 del que viene este dataset. Los de producción son **hipotéticos**.

**1. Covariate Shift:** cambian los inputs, pero no su relación con el precio.

```python
# Datos de training (censo de 1990), median_income en decenas de miles de dólares
#   media = 3.87

# Datos de producción hipotéticos, tras años de subidas salariales
#   media = 5.50

# El modelo recibe muchos más distritos de ingresos altos que los que vio en training
```

**2. Label Shift:** cambia la distribución de lo que predices.

```python
# Datos de training (censo de 1990)
#   media de median_house_value = 206,856

# Datos de producción hipotéticos, tras un boom inmobiliario
#   media de median_house_value = 400,000

# Un RandomForest promedia precios que ya vio:
# no puede predecir por encima del más alto de training
```

**3. Concept Drift:** cambia la relación entre features y target.

```python
# Hipotético: con el trabajo remoto, estar cerca del mar deja
# de subir el precio tanto como en 1990

# Lo que el modelo aprendió sobre 'NEAR OCEAN' queda obsoleto,
# aunque los inputs se vean iguales
```

**Cómo detectar drift:**

Los ejemplos usan los archivos de la sección anterior: las filas de training como referencia y las de test como "producción", con una subida de ingresos simulada para que haya algo que detectar.

**Opciones 1 y 2: Kolmogorov-Smirnov y Population Stability Index (PSI)**

KS es un test estadístico. PSI, muy usado en banca, compara la proporción de datos en cada intervalo. La lectura habitual es:

- PSI < 0.1: sin drift significativo
- PSI entre 0.1 y 0.2: drift moderado
- PSI >= 0.2: drift significativo; investiga y considera reentrenar

```python
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


def calculate_psi(expected, actual, bins=10, eps=1e-6):
    # Los bordes salen de la referencia; los extremos quedan abiertos para
    # que también cuenten los valores nunca vistos en training.
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf

    expected_pct = np.histogram(expected, edges)[0] / len(expected) + eps
    actual_pct = np.histogram(actual, edges)[0] / len(actual) + eps
    return np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct))


income = pd.read_parquet("housing_imputed.parquet")["median_income"]
current = pd.read_parquet("test_raw.parquet")["median_income"]
reference = income.drop(current.index)

for name, sample in [("test set, untouched", current),
                     ("simulated +10% income", current * 1.10),
                     ("simulated +40% income", current * 1.40)]:
    p_value = ks_2samp(reference, sample).pvalue
    print(f"{name:22s} PSI={calculate_psi(reference, sample):.4f}  KS p-value={p_value:.2g}")
```

```
test set, untouched    PSI=0.0030  KS p-value=0.096
simulated +10% income  PSI=0.0325  KS p-value=1.2e-19
simulated +40% income  PSI=0.4680  KS p-value=8.7e-249
```

Mira la segunda fila. Con una subida del 10%, KS grita (p = 1.2e-19) y PSI ni se inmuta (0.03). Con miles de filas, KS detecta diferencias reales pero pequeñas, así que una alerta con `p < 0.05` sonaría a cada rato. Por eso usaría PSI para la alerta y KS para investigar.

**Opción 3: Evidently AI**

Si no quieres escribir cada test, Evidently elige uno por columna y arma el reporte (este es el API a partir de la versión 0.7):

```python
import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

current = pd.read_parquet("test_raw.parquet").drop(columns="training_prediction")
reference = pd.read_parquet("housing_imputed.parquet").drop(current.index)
current["median_income"] *= 1.40  # cambio simulado

result = Report([DataDriftPreset()]).run(current, reference)
result.save_html("drift_report.html")
print("drifted columns:", result.dict()["metrics"][0]["value"])
```

```
drifted columns: {'count': 1.0, 'share': 0.1}
```

Una columna de diez, la del cambio simulado. El HTML muestra el test usado, el score y las distribuciones de cada columna. Para generar un reporte no necesitas una base de datos, solo las dos tablas.

**Cuándo agregar drift detection:**

Empieza a guardar los inputs del API **desde el Día 1**. Es barato, y sin ellos no habrá nada que comparar. Las alertas pueden esperar, porque:
- Necesitas suficiente tráfico para que cada intervalo tenga datos
- Hay falsos positivos al inicio (gente probando el API con datos inventados)

Como regla general, **activa las alertas cuando:**
- Tienes varias semanas de tráfico real
- Observas que MAPE en producción > MAPE en test set
- El modelo lleva meses en producción sin reentrenar

**Ejemplo de alerting:**

```python
# W&B logger extension (lo que agregarías a wandb_logger.py)
class WandBLogger:
    def log_drift_alert(self, feature_name, psi_value, threshold=0.2):
        if psi_value > threshold:
            wandb.alert(
                title=f"DATA DRIFT: {feature_name}",
                text=f"PSI={psi_value:.3f} exceeds threshold {threshold}",
                level=wandb.AlertLevel.WARN
            )

            # Log to metrics
            wandb.log({
                f"drift/{feature_name}": psi_value,
                "drift/timestamp": datetime.now()
            })
```

**El costo de NO monitorear drift:**

Sin drift detection, tu modelo **falla silenciosamente**. Nadie se da cuenta hasta que:

- Un cliente se queja: "Sus predicciones están muy mal últimamente"
- Calculas MAPE retrospectivo y descubres que se duplicó
- Llevas 3 meses sirviendo predicciones basura

Con un chequeo semanal sobre datos reales, te enteras **en una semana**, no meses después.

---

### 13.4. Model Monitoring: Más Allá de Accuracy

El W&B Logger de este proyecto (`api/app/core/wandb_logger.py`) loggea métricas básicas:

```python
wandb.log({
    "prediction/count": len(predictions),
    "prediction/mean": sum(predictions) / len(predictions),
    "prediction/min": min(predictions),
    "prediction/max": max(predictions),
    "performance/response_time_ms": response_time_ms,
    "model/version": model_version,
})
```

**Esto es un buen comienzo, pero incompleto.** Estos números se guardan, pero nada los compara con training, y el skew de la Sección 13.2 estaba ahí mismo: en el test set, la predicción media pasa de 205,502 con las features correctas a 313,737 por el camino del API. Vigilar `prediction/mean` contra esa referencia habría bastado para sospechar.

En producción real, también necesitas monitorear:

#### 1. Business Metrics (lo más importante)

Necesitan el precio real, que suele llegar después. Cuando lo tengas:

```python
# ¿Cuántas predicciones están "muy mal"?
errors = np.abs(y_true - y_pred) / y_true
within_10pct = (errors < 0.10).mean()

wandb.log({
    "business/predictions_within_10pct": within_10pct,
    "business/predictions_within_20pct": (errors < 0.20).mean(),
    "business/mean_absolute_error_dollars": np.mean(np.abs(y_true - y_pred))
})

# Alert si la calidad cae
if within_10pct < 0.30:  # este modelo logra 36.2% en el test set
    send_alert("Model quality degraded: only {:.1%} within 10%".format(within_10pct))
```

#### 2. Prediction Distribution

```python
# ¿Está el modelo prediciendo siempre el mismo valor?
# (señal de un modelo roto o de features que llegan mal)

prediction_std = np.std(predictions)
prediction_range = np.max(predictions) - np.min(predictions)

wandb.log({
    "prediction/std": prediction_std,
    "prediction/range": prediction_range,
    "prediction/median": np.median(predictions)
})

# Red flag: Si std es muy bajo
if prediction_std < 10000:  # $10k
    alert("Model predictions have very low variance - model may be broken")
```

#### 3. Input Feature Distribution

```python
# ¿Estás recibiendo inputs fuera de training range?

for feature in NUMERIC_FEATURES:
    feature_values = [pred[feature] for pred in prediction_batch]

    wandb.log({
        f"input/{feature}/mean": np.mean(feature_values),
        f"input/{feature}/p95": np.percentile(feature_values, 95),
        f"input/{feature}/p05": np.percentile(feature_values, 5)
    })

    # Alert si hay outliers extremos
    if np.max(feature_values) > TRAINING_MAX[feature] * 2:
        alert(f"Extreme outlier detected in {feature}")
```

#### 4. Error Patterns

¿El modelo falla consistentemente en ciertos segmentos? Con el pipeline y el test set de la Sección 13.2:

```python
import joblib
import numpy as np
import pandas as pd

test = pd.read_parquet("test_raw.parquet").drop(columns="training_prediction")
y = test.pop("median_house_value")
errors = np.abs(joblib.load("housing_pipeline.joblib").predict(test) - y) / y * 100

print(errors.groupby(test["ocean_proximity"]).agg(["mean", "count"]).round(2)
      .rename(columns={"mean": "MAPE", "count": "houses"}))
```

```
                  MAPE  houses
ocean_proximity               
<1H OCEAN        17.94    1795
INLAND           23.08    1324
ISLAND           50.45       1
NEAR BAY         22.10     436
NEAR OCEAN       20.57     572
```

El 20.40% global esconde que el modelo falla más en los distritos del interior que cerca de la costa. Y mira `ISLAND`: el 50.45% alarma hasta que ves que es **una sola fila**. Publica siempre el conteo junto al error.

#### 5. Latency Percentiles

```python
# El logger actual guarda el tiempo de cada request
# Pero necesitas percentiles para detectar outliers

response_times = [...]  # últimos 100 requests

wandb.log({
    "latency/p50": np.percentile(response_times, 50),
    "latency/p95": np.percentile(response_times, 95),
    "latency/p99": np.percentile(response_times, 99),
    "latency/max": np.max(response_times)
})

# Alert si p99 excede threshold
if np.percentile(response_times, 99) > 200:  # 200ms
    alert("API latency p99 exceeds 200ms")
```

**Dashboard recomendado (W&B o Grafana).** Es un diseño ilustrativo, no una captura: los espacios en blanco son lo que tendrías que llenar con datos de producción, y las referencias son las reales del test set.

```
┌──────────────────────────────────────────────┐
│ MODEL HEALTH DASHBOARD (ilustrativo)         │
├──────────────────────────────────────────────┤
│ PREDICTIONS (last 24h)                       │
│   Total:        ____                         │
│   Within 10%:   ____   (test set: 36.2%)     │
│   MAPE:         ____   (test set: 20.40%)    │
├──────────────────────────────────────────────┤
│ DRIFT DETECTION (alerta si PSI >= 0.2)       │
│   median_income:     ____                    │
│   total_rooms:       ____                    │
│   ocean_proximity:   ____                    │
├──────────────────────────────────────────────┤
│ LATENCY                                      │
│   p50:   ____                                │
│   p95:   ____                                │
│   p99:   ____   (alerta si > 200 ms)         │
└──────────────────────────────────────────────┘
```

---

### 13.5. Fallback en Cascada: Resiliencia al Cargar el Modelo

Este proyecto sí implementa bien un patrón de resiliencia: al arrancar, el API busca el modelo en varios lugares, en orden, hasta que encuentra uno. Yo lo llamo fallback en cascada. No lo confundas con el patrón *Cascade* de *Machine Learning Design Patterns*, que es otra cosa: dividir un problema en varios modelos encadenados.

Mira el `ModelLoader` en `api/app/core/model_loader.py` (simplificado):

```python
def load_model(self) -> Any:
    """Load model with cascading fallback."""

    if self._model is not None:  # ya está cargado: no lo busca de nuevo
        return self._model

    # Priority 1: MLflow Registry (producción)
    if self.mlflow_model_name:
        try:
            self._model = self.load_from_mlflow(...)
            return self._model
        except Exception as e:
            logger.warning(f"MLflow load failed, trying GCS: {e}")

    # Priority 2: GCS (staging)
    if self.gcs_bucket and self.gcs_model_path:
        try:
            self._model = self.load_from_gcs(...)
            return self._model
        except Exception as e:
            logger.warning(f"GCS load failed, trying local: {e}")

    # Priority 3: Local (desarrollo/fallback)
    if self.local_model_path:
        self._model = self.load_from_local(self.local_model_path)
        return self._model

    raise ValueError("No model path configured")
```

**¿Qué logra esto?**

**Resilience ante fallos:**
- MLflow server caído al arrancar → API carga el modelo desde GCS
- GCS no responde → API usa el modelo local
- Con el modelo ya en memoria, MLflow o GCS pueden caerse sin afectar las predicciones

Tiene un costo: las tres fuentes pueden guardar versiones distintas, y el API arrancaría con un modelo viejo sin quejarse. Por eso importa que cada respuesta se registre con su `model_version`.

**Flexibilidad de deployment:**
- **Producción:** Usa MLflow (versionamiento robusto)
- **Staging:** Usa GCS (más simple)
- **Desarrollo local:** Usa archivo local (sin credenciales)

**Mismo código, tres ambientes:**

```bash
# Producción
docker run -e MLFLOW_MODEL_NAME=housing_price_model \
           -e MLFLOW_MODEL_STAGE=Production \
           housing-api

# Staging
docker run -e GCS_BUCKET=staging-bucket \
           -e GCS_MODEL_PATH=models/trained/housing_price_model.pkl \
           housing-api

# Local development
docker run -v $(pwd)/models:/app/models \
           -e LOCAL_MODEL_PATH=/app/models/housing_price_model.pkl \
           housing-api
```

**Lo que falta (y deberías agregar):**

#### 1. Circuit Breaker Pattern (Solo Si Consultas MLflow Más de Una Vez)

El API carga el modelo una sola vez, al arrancar. **No consulta MLflow en cada predicción**, así que hoy un circuit breaker no protegería nada. Tendría sentido si agregaras una tarea que revise cada cierto tiempo si hay una versión nueva:

```python
from circuitbreaker import circuit

@circuit(failure_threshold=5, recovery_timeout=60)
def find_production_version(model_name, tracking_uri):
    """
    Si MLflow falla 5 veces consecutivas, el circuito se abre
    y durante 60 segundos las llamadas fallan sin tocar la red.
    """
    client = MlflowClient(tracking_uri)
    return client.get_model_version_by_alias(model_name, "production").version
```

**Por qué:** sin él, cada revisión contra un MLflow caído espera el timeout completo. Con él, tras cinco fallos deja de intentarlo hasta que el servidor haya tenido tiempo de recuperarse, y el API sigue sirviendo el modelo que ya tiene.

#### 2. Retry with Exponential Backoff

```python
from tenacity import retry, stop_after_attempt, wait_exponential

@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=2, max=10)
)
def load_from_gcs(self, bucket_name, blob_path):
    """
    Retry con backoff exponencial:
    - Intento 1: inmediato
    - Intento 2: espera 2s
    - Intento 3: espera 4s
    """
    storage_client = storage.Client()
    bucket = storage_client.bucket(bucket_name)
    blob = bucket.blob(blob_path)
    return pickle.loads(blob.download_as_bytes())
```

**Por qué:** GCS puede tener fallos transitorios (rate limiting, network blips). Retry automático evita que un fallo momentáneo tumbe tu API.

#### 3. Timeout Configuration

El loader no configura ningún timeout, así que rigen los valores por defecto de MLflow: 120 segundos por request HTTP y hasta 7 reintentos. Con el servidor caído, tu API puede tardar minutos en arrancar antes de probar con GCS. Se cambia sin tocar el código:

```bash
docker run -e MLFLOW_HTTP_REQUEST_TIMEOUT=10 \
           -e MLFLOW_HTTP_REQUEST_MAX_RETRIES=2 \
           -e MLFLOW_MODEL_NAME=housing_price_model \
           housing-api
```

**Por qué:** Con un timeout corto fallas rápido y pasas a la siguiente fuente.

#### 4. Health Check Endpoint

El API ya tiene `/health`, que dice si el modelo está cargado. Falta uno que además revise las dependencias. `settings` y `model_loader` son los del propio API:

```python
from fastapi import APIRouter
from google.cloud import storage
from mlflow.tracking import MlflowClient

router = APIRouter()


def check(probe):
    try:
        probe()
        return "healthy"
    except Exception as e:
        return f"unavailable: {type(e).__name__}"


@router.get("/health/deep")
def deep_health_check():
    dependencies = {
        "mlflow": check(lambda: MlflowClient(settings.MLFLOW_TRACKING_URI)
                        .search_experiments(max_results=1)),
        "gcs": check(lambda: storage.Client().bucket(settings.GCS_BUCKET).exists()),
    }
    all_healthy = all(state == "healthy" for state in dependencies.values())
    return {
        "status": "healthy" if all_healthy else "degraded",
        "model_loaded": model_loader.is_loaded,
        "model_version": model_loader.model_version,
        "dependencies": dependencies,
    }
```

Con MLflow caído, sin credenciales de GCS y con un modelo simulado ya cargado, responde:

```json
{
  "status": "degraded",
  "model_loaded": true,
  "model_version": "models:/housing_price_model@production",
  "dependencies": {
    "mlflow": "unavailable: MlflowException",
    "gcs": "unavailable: DefaultCredentialsError"
  }
}
```

**Por qué:** Te dice a ti, que estás de guardia, qué está roto. Si MLflow está caído pero el modelo ya está en memoria, el API está "degraded" pero funciona. Por esa misma razón, deja `/health` como el chequeo que usan Cloud Run o Kubernetes: no quieres que reinicien un API sano porque se cayó MLflow.

---

### 13.6. Feature Store Anti-Pattern: Cuándo NO Necesitas Uno

Los Feature Stores (Feast, Tecton, Databricks) son muy populares, y Huyen los cubre en el capítulo 10, entre las herramientas de infraestructura. Pero para un proyecto con un solo modelo y pocas features, suelen ser **overkill**.

**Cuándo SÍ necesitas un Feature Store:**

1. **Reutilizas features entre múltiples modelos**
   - Ejemplo: `customer_lifetime_value` se usa en 10 modelos diferentes
   - Sin feature store: Cada modelo recalcula el mismo feature (waste)
   - Con feature store: Calculas una vez, sirves muchas veces

2. **Necesitas features con diferentes freshness**
   - Batch features: Calculadas diariamente (credit score)
   - Real-time features: Calculadas por request (current location)
   - Feature store orquesta ambos

3. **Muchos equipos comparten features y el skew es difícil de controlar**
   - El feature store da a training y serving la misma definición de cada feature

**Cuándo NO necesitas un Feature Store (como este proyecto):**

1. **Todas las features se computan on-the-fly**
   - Este proyecto: Features son directas (lat, lon, income, age)
   - El resto es escalado, one-hot y `cluster_label`, y caben dentro del pipeline serializado
   - No hay agregaciones complejas tipo "average income in last 30 days"

2. **Un solo modelo consume las features**
   - No hay reutilización entre modelos
   - Feature store añadiría complejidad sin beneficio

3. **La latencia no aprieta**
   - Transformar una fila y predecir tomó unos 10 ms en un portátil
   - Si necesitaras mucho menos que eso, pre-computar features valdría la pena

**El costo real de un Feature Store:**

- **Infraestructura:** Redis/DynamoDB para serving, Spark para batch processing
- **Costo:** Servidores encendidos aunque no haya tráfico
- **Complejidad:** Otro sistema que monitorear, debuggear, operar

**Alternativa lightweight:** el pipeline de la Sección 13.2, que computa las features on-the-fly con el estado que aprendió en training:

```python
pipeline = joblib.load("housing_pipeline.joblib")
prediction = pipeline.predict(raw_row)  # escala, codifica, agrupa y predice
```

Resuelve el skew sin agregar otro sistema.

**Cuándo reconsiderar:**

- Si agregas features tipo "average house price in zipcode" (requiere query a DB)
- Si el preprocesamiento empieza a pesar en tu tiempo de respuesta
- Si añades un segundo modelo que reutiliza buena parte de las features

Hasta entonces, YAGNI (You Ain't Gonna Need It).

---

### 13.7. Production Readiness: Un Checklist Honesto

Después de revisar el código y correrlo, aquí está el estado **real** de este proyecto:

#### Lo Que Este Proyecto Hace Bien

1. **Versionamiento completo**
   - Modelos en MLflow Registry con métricas, parámetros y tags
   - Data artifacts en GCS
   - Código en git
   - Config en YAML versionado

2. **Reproducibilidad**
   - Seeds fijos (`random_state=42`)
   - Dependencias fijadas (`uv.lock`)
   - Las métricas de la corrida guardada se reproducen exactamente desde el dataset público

3. **CI y promoción controlada**
   - Los push a las ramas principales y los pull requests corren lint, tests y un chequeo de MLflow
   - Entrenar, registrar y probar la imagen del API se lanza a mano desde GitHub Actions
   - Promover a Production también es manual, con umbrales de R² mínimo y MAPE máximo

4. **API Design**
   - Validación con Pydantic
   - Fallback en cascada (MLflow→GCS→Local)
   - Lifespan management (carga el modelo una vez, no por request)
   - Soporte para predicciones en batch

5. **Observability (Básica)**
   - W&B logging de predicciones, con la versión del modelo
   - Registro del tiempo de respuesta

#### Lo Que Falta (Y Cuándo Agregarlo)

1. **Un Solo Preprocesamiento para Training y Serving** [FALTA]
   - **Impacto:** Crítico (107.01% de MAPE tal como se sirve, frente a 20.40%)
   - **Costo:** Bajo (serializar el pipeline y agregar el test de paridad, Sección 13.2)
   - **Cuándo:** Antes de servir una sola predicción

2. **Tests para los Steps 02 a 07 y para el API** [FALTA]
   - **Impacto:** Alto (el coverage de `src/` es del 9%)
   - **Costo:** Medio
   - **Cuándo:** Ya, empezando por el preprocesamiento

3. **Data Drift Detection** [A MEDIAS]
   - **Impacto:** Alto (el modelo falla silenciosamente)
   - **Costo:** Medio (guardar los inputs del API y compararlos con training)
   - **Cuándo:** Guardar los inputs desde el Día 1; las alertas, cuando haya tráfico

4. **Model Performance Tracking** [FALTA]
   - **Impacto:** Alto (no sabes si el modelo degrada)
   - **Costo:** Bajo (extender W&B logger)
   - **Cuándo:** En cuanto tengas precios reales con los que comparar

5. **Deployment y Rollback Automatizados** [FALTA]
   - **Impacto:** Medio (desplegar a Cloud Run es un script que corres a mano, y volver a una versión anterior también)
   - **Costo:** Medio
   - **Cuándo:** Cuando despliegues tan seguido que duela

6. **Advanced Monitoring Dashboards** [FALTA]
   - **Impacto:** Medio (mejor debugging)
   - **Costo:** Medio (Grafana + Prometheus)
   - **Cuándo:** Cuando haya más de una persona de guardia

7. **Circuit Breakers** [FALTA]
   - **Impacto:** Bajo hoy (el modelo se carga una sola vez)
   - **Costo:** Bajo (librería `circuitbreaker`)
   - **Cuándo:** Si consultas MLflow mientras sirves

8. **Canary Deployments** [FALTA]
   - **Impacto:** Bajo a esta escala
   - **Costo:** Alto (requiere traffic splitting)
   - **Cuándo:** Si despliegas varias veces por semana

9. **Feature Store** [FALTA]
   - **Impacto:** Ninguno (las features son ligeras)
   - **Costo:** Alto
   - **Cuándo:** Nunca, a menos que agregues features pesadas

**Overkill Para Este Proyecto:**

- Multi-model orchestration (A/B testing)
- Real-time retraining
- Federated learning
- AutoML pipeline

#### Recomendaciones Priorizadas

**PRIMERO (Que sea correcto):**

1. Serializa el preprocesamiento junto con el modelo y elimina `HousingPreprocessor`
2. Agrega el test de paridad al CI
3. Sube `app/models/schemas.py` a git para que los tests del API puedan correr

**DESPUÉS (Estabilización):**

4. Cubre los Steps 02 a 07 con tests
5. Agrega el endpoint `/health/deep`, timeouts y retry con backoff
6. Guarda cada request con su predicción y la versión del modelo

**CON TRÁFICO REAL (Monitoring):**

7. Apunta el workflow de drift a los requests reales en lugar de `test.parquet`
8. Configura alertas en W&B cuando el MAPE supere con claridad el del test set (20.40%)
9. Decide qué hacer cuando PSI > 0.2: primero investigar, después reentrenar

**SI CRECE (Optimización):**

10. Automatiza el deployment y el rollback
11. Agrega Redis para prediction caching (si la latencia es un problema)
12. Configura un dashboard de Grafana para business metrics

**NO Hagas (Hasta Que Escales 10x):**

- No implementes Feature Store
- No agregues Kafka streaming
- No uses Kubernetes (Cloud Run es suficiente)
- No implementes multi-model serving (hasta tener caso de uso claro)

---

### 13.8. La Diferencia Entre "Funciona" y "Funciona en Producción"

Seguro te has topado con modelos en producción que tienen:

- Notebooks en lugar de scripts modulares
- Modelos guardados como `model_v3_FINAL_FINAL.pkl`
- Cero tests
- Deployment manual con `scp`
- Nada de monitoring

Este proyecto tiene:

- Código modular
- MLflow Registry con versiones numeradas y aliases
- CI en cada push, con tests que cubren el Step 01
- Deployment a Cloud Run con un script
- W&B monitoring básico

Y aun así, su API multiplica por cinco el error del modelo. Esa es la diferencia entre "funciona" y "funciona en producción": **todo responde, nada falla y las predicciones están mal.**

No todas las carencias pesan igual. El monitoring avanzado, los circuit breakers o los canary deployments **solo importan cuando tienes usuarios reales y tráfico significativo**, y no hace falta optimizar para problemas que aún no tienes. Que el API reciba las mismas features que el modelo importa desde la primera predicción.

Mi regla: el sistema más simple que cumpla los requisitos, pero comprobando primero que los cumple.

---

<a name="conclusions"></a>
<a name="conclusiones"></a>
## 14. Conclusiones: MLOps Como Disciplina de Ingeniería

### Lo Que Este Pipeline Implementa (Y Por Qué Importa)

Este no es un tutorial de scikit-learn. Es un sistema completo, de los datos crudos al API, que implementa:

1. **Versionamiento completo:** Datos (GCS), código (git), modelos (MLflow), configuración (YAML)
2. **Reproducibilidad:** Mismo código + mismo config + mismo seed = mismo modelo
3. **Observabilidad:** Logs estructurados, métricas en W&B, tracking en MLflow
4. **Testing:** una suite que cubre el Step 01 (80% de los archivos que importa, 9% de todo `src/`)
5. **CI/CD:** GitHub Actions con tests automáticos, y entrenamiento y promoción lanzados a mano
6. **Deployment:** API REST con FastAPI, frontend con Streamlit, Docker Compose listo
7. **Decisiones respaldadas por datos:** Cada elección (imputación, K clusters, hiperparámetros) tiene métricas cuantificables
8. **Patrones de producción:** fallback en cascada al cargar el modelo, y una lección pendiente sobre el Transform pattern

### Los Anti-Patterns Que Evita (Y Que Matan Proyectos)

**X Notebooks en producción:** Todo es Python modular y testeable. Los notebooks son geniales para exploración, terribles para sistemas confiables.

**X Configuración hardcodeada:** config.yaml versionado en git. Si cambias un parámetro, queda registrado en el commit, con fecha y autor.

**X "Usé median porque sí":** Comparó 4 estrategias de imputación con métricas cuantificables. La mejor (iterativa, con un RandomForest) obtuvo un RMSE de 48.80, frente a 450.53 de la mediana y 65.48 de KNN.

**X Modelos como `final_v3_REAL_final.pkl`:** MLflow Registry con versiones numeradas y metadata. Sabes qué hiperparámetros y qué métricas tiene cada versión.

**X "No sé qué hiperparámetros usé hace 3 meses":** Cada versión registrada conserva sus hiperparámetros, sus métricas en el test set y el número de features.

**X Deployment manual con scp:** Docker + un script que construye la imagen y la publica en Cloud Run. Alguien tiene que lanzarlo todavía, pero nadie copia archivos a un servidor.

**Y uno que no evitó, el Training/Serving Skew:** El preprocesamiento está escrito dos veces y las dos versiones no coinciden. La Sección 13.2 muestra cuánto cuesta y cómo se corrige.

### Los Trade-Offs Conscientes (Porque No Hay Soluciones Perfectas)

Este proyecto toma decisiones deliberadas. Aquí están los trade-offs y cuándo reconsiderarlos:

**1. Cluster optimization independiente del modelo final:**

Optimiza KMeans con silhouette score en lugar de cross-validation del modelo completo. **Más rápido pero menos riguroso.** Aquí importa poco, porque `cluster_label` tiene una importancia de 0.0048. Reconsidéralo si el clustering es una de las features importantes de tu modelo.

**2. 60 sweep runs en W&B:**

Es un presupuesto razonable para California Housing (dataset mediano, ~20k samples). **Podrías necesitar 200+ runs** en datasets complejos con muchas interacciones no lineales.

**3. Pipeline secuencial sin paralelización:**

Los steps corren uno después del otro. Los más lentos son los de búsqueda: en el Step 05, solo el grid de GradientBoosting tomó 678 segundos, algo más de 11 minutos. Si tu pipeline tarda horas, usa Airflow/Prefect con tasks paralelos.

**4. MAPE como métrica primaria:**

Funciona para este dataset (precios entre unos $15k y $500k, sin ceros). **No funciona** si tienes valores cercanos a cero (división por cero) o si quieres penalizar errores grandes desproporcionadamente (usa RMSE).

**5. Data drift detection a medias:**

El repo calcula PSI, pero entre dos pedazos del mismo dataset (Sección 13.3). Para que sirva, hay que guardar los inputs del API desde el Día 1 y comparar esos.

**6. KMeans sintético en el API:**

Este fue el trade-off que no salió a cuenta. Ahorró 87 KB y, a cambio, el 98.2% de los distritos recibe una etiqueta distinta (Sección 13.1). El MAPE no lo delata, pero solo porque el modelo apenas usa esa feature.

### Lo Que Falta (Y Cuándo Agregarlo)

El checklist completo está en la Sección 13.7. En orden:

1. **Que sea correcto, antes de servir nada:** un solo preprocesamiento serializado y el test de paridad
2. **Estabilización:** tests para los Steps 02 a 07, deep health check, timeouts y retries
3. **Monitoring, con tráfico real:** drift sobre los inputs del API y alertas de MAPE
4. **Optimización, si crece:** deployment y rollback automatizados, caching, dashboards

**NO hagas (hasta que escales 10x):**
- Feature Store (las features son ligeras)
- Kafka streaming (Cloud Run con HTTP es suficiente)
- Kubernetes (Cloud Run autoescala sin complejidad)
- Multi-model A/B testing (hasta tener caso de uso claro)

### La Verdad Incómoda Sobre MLOps

Muchos modelos nunca salen del notebook, y algunos de los que llegan a producción se rompen sin que nadie se dé cuenta.

**¿Por qué?**

No es porque los modelos son malos. Es porque:

- El ingeniero que entrenó el modelo ya no está en la empresa
- Nadie sabe qué hiperparámetros se usaron
- El preprocesamiento en producción es diferente al de training
- No hay tests, entonces cada cambio rompe algo
- El deployment depende de pasos que solo recuerda una persona
- No hay monitoring, el modelo falla silenciosamente por meses

Este proyecto evita varios de esos problemas y cayó de lleno en el tercero. Lo que permitió encontrarlo y medirlo fueron principios básicos de ingeniería de software:

- **Versionamiento:** El modelo, sus parámetros y sus métricas estaban guardados
- **Reproducibilidad:** Los mismos datos y el mismo seed dieron el mismo modelo
- **Observabilidad:** Había una cifra, 20.40%, contra la cual comparar

Y lo que lo habría evitado es lo que faltaba: **un test que compare lo que se entrena con lo que se sirve.**

### La Lección Más Importante

Este proyecto no usa el mejor modelo que probó. GradientBoosting logró un MAPE de 16.98% y RandomForest, el que está registrado, 20.40%.

Esos 3.4 puntos importan, y cambiar de algoritmo es una línea en `config.yaml`. Pero ponlos al lado de la otra cifra: **el preprocesamiento del API cuesta casi 87 puntos.** Ningún algoritmo compensa eso.

Por eso, antes de buscar un modelo mejor, comprobaría que el sistema:

- Sirve el mismo modelo que evaluaste, con las mismas features
- Registra qué versión respondió cada request
- Puede volver a una versión anterior, aunque sea a mano
- Lo puede entender y modificar alguien que no lo escribió
- Loggea suficiente información para debuggear problemas

**Una mejora de MAPE no vale nada si no llega al API.**

### Para Quién Es Este Post

Si eres:

- **Data Scientist** tratando de llevar tu primer modelo a producción → Este es tu roadmap
- **ML Engineer** explicando por qué "no puedes simplemente deployar el notebook" → Manda este post
- **Engineering Manager** evaluando si tu equipo hace MLOps correctamente → Usa la Sección 13.7 como checklist
- **Estudiante** queriendo aprender MLOps más allá de tutoriales → Este es código real, con sus errores incluidos

### El Siguiente Paso

Este post es largo porque no quise simplificar. MLOps es complejo. Hay trade-offs en cada decisión.

Pero no dejes que la complejidad te paralice. **Start simple, iterate, improve.**

1. **Semana 1:** Versionamiento básico (git + requirements.txt)
2. **Semana 2:** Tests básicos (al menos smoke tests)
3. **Semana 3:** Docker para deployment consistente
4. **Semana 4:** CI básico (GitHub Actions corriendo tests)
5. **Mes 2:** MLflow para model registry
6. **Mes 3:** Monitoring básico (W&B o Prometheus)

**No necesitas implementar todo el día 1.** Este proyecto tardó meses en llegar a este estado.

### La Última Palabra

**Ser MLOps engineer no es solo entrenar modelos—es construir sistemas donde los modelos son una pieza más.**

Lo que separa un proyecto de investigación de un producto en producción es:

- **Orden:** Cada cosa en su lugar (no "funciona en mi máquina")
- **Testing:** Lo que no se prueba, se rompe (y aquí se rompió justo donde no había tests)
- **Observabilidad:** Si no puedes medirlo, no puedes mejorarlo (W&B + MLflow)
- **Reproducibilidad:** Hoy y en 6 meses debe dar el mismo resultado (seeds fijos, Docker)
- **Automatización:** Los humanos son malos en tareas repetitivas (CI/CD)
- **Humildad:** Reconocer lo que falta y cuándo agregarlo (Sección 13.7)

Este post no te enseña a ser mejor en machine learning.

**Te enseña a ser mejor en machine learning engineering.**

Y esa diferencia es la que separa modelos en notebooks de modelos en producción creando valor real.

---

No necesitas implementar todo lo que hay en este post. Si solo te vas a llevar una cosa, que sea el test de paridad de la Sección 13.2. Para lo demás, usa el Checklist de Producción (Sección 13.7) para priorizar qué necesitas y cuándo.

---

## Referencias y Recursos

**Libros fundamentales:**
- Géron, A. (2022). *Hands-On Machine Learning with Scikit-Learn, Keras & TensorFlow* (3rd ed.). O'Reilly.
  - **Capítulo 2:** Base de este proyecto (California Housing dataset, feature engineering, model selection)
  - Enfoque en ML, este post agrega la infraestructura de producción
- Huyen, C. (2022). *Designing Machine Learning Systems*. O'Reilly.
  - **Capítulo 7:** Deployment de modelos y el peligro de mantener dos pipelines (Sección 13.2 de este post)
  - **Capítulo 8:** Data Distribution Shifts and Monitoring (Secciones 13.3 y 13.4)
  - **Capítulo 10:** Infraestructura y herramientas, incluidos los feature stores (Sección 13.6)
  - **Libro completo:** Si solo lees un libro sobre MLOps, que sea este
- Lakshmanan, V., Robinson, S. y Munn, M. (2020). *Machine Learning Design Patterns*. O'Reilly.
  - **Capítulo 6:** Patrones de reproducibilidad, incluido Transform (Sección 13.1)

**Herramientas (con enlaces a docs):**
- [MLflow](https://mlflow.org/): Model registry y experiment tracking
- [Weights & Biases](https://wandb.ai/): Sweep y visualización de experimentos
- [Hydra](https://hydra.cc/): Configuration management con composable configs
- [FastAPI](https://fastapi.tiangolo.com/): REST API framework con validación Pydantic
- [Streamlit](https://streamlit.io/): Frontend interactivo para ML apps
- [Google Cloud Storage](https://cloud.google.com/storage): Almacenamiento de artifacts
- [Evidently AI](https://evidentlyai.com/): Data drift detection (recomendado para producción)
- [Docker](https://www.docker.com/): Containerización y reproducibilidad

**Repositorio completo:**
- [github.com/carlosjimenez88M/mlops-hand-on-ML-and-pytorch](https://github.com/carlosjimenez88M/mlops-hand-on-ML-and-pytorch/tree/cap2-end_to_end/cap2-end_to_end)
  - `/api`: FastAPI con fallback en cascada, y el preprocesamiento que hay que reemplazar
  - `/src`: Pipeline modular (01-07) con MLflow tracking
  - `/tests`: Tests del Step 01 y fixtures compartidas
  - `/.github/workflows` (en la raíz del repositorio): CI, entrenamiento, promoción y drift

---

**Autor:** Carlos Daniel Jiménez
**Email:** danieljimenez88m@gmail.com
**LinkedIn:** [linkedin.com/in/djimenezm](https://www.linkedin.com/in/djimenezm)
**Fecha:** Enero 2026

---

## Navegación

**[← Parte 2: Deployment e Infraestructura](/es/post/anatomia-pipeline-mlops-parte-2/)** | **[← Parte 1: Pipeline y Orquestación](/es/post/anatomia-pipeline-mlops-parte-1/)**

**Serie completa:**
1. [Parte 1: Pipeline y Orquestación](/es/post/anatomia-pipeline-mlops-parte-1/)
2. [Parte 2: Deployment e Infraestructura](/es/post/anatomia-pipeline-mlops-parte-2/)
3. Parte 3: Testing, Training/Serving Skew y Preparación para Producción (actual)

**Repositorio:** [github.com/carlosjimenez88M/mlops-hand-on-ML-and-pytorch](https://github.com/carlosjimenez88M/mlops-hand-on-ML-and-pytorch/tree/cap2-end_to_end/cap2-end_to_end)


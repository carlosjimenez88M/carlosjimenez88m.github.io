---
translationKey: "mlops-anatomy-1"
title: "Anatomía de un Pipeline MLOps - Parte 1: Pipeline y Orquestación"
date: 2026-01-13
lastmod: 2026-12-29
draft: false
tags: ["mlops", "machine-learning", "python", "gcp", "mlflow", "wandb"]
categories: ["MLOps", "Engineering"]
author: "Carlos Daniel Jiménez"
description: "Parte 1: Filosofía, arquitectura del proyecto y orquestación con Hydra + MLflow. Steps de preprocessing, feature engineering, hyperparameter tuning y model registry."
series: ["Anatomía de un Pipeline MLOps"]
editorialNote:
  date: "29 de diciembre de 2026"
  text: "Este artículo describe el proyecto en febrero de 2026, con la búsqueda de hiperparámetros en Weights & Biases. Desde entonces todo se registra en MLflow y la búsqueda ya no elige con los datos de test. La [Parte 2](/es/post/anatomia-pipeline-mlops-parte-2/) cuenta el cambio, con una corrida nueva."
readerGuide:
  summary: "Un pipeline de siete pasos recuerda el orden que un notebook olvida, y cada paso deja por escrito lo que decidió. Gradient boosting ganó la comparación, con un MAPE de 16,98 %, y en enero se registró un random forest, con 20,40 %, sin que el sweep leyera al ganador. En febrero el orquestador empezó a leerlo, y el siguiente sweep llegó a 16,55 %."
  scope: "Un solo proyecto, con el dataset público de viviendas de California y el repositorio como estaba en febrero de 2026 (commit 22f75b5). Las métricas de los sweeps son algo optimistas, porque sus hiperparámetros se eligieron mirando el test. El API y los tests se tratan en las otras dos partes."
---

> **La serie:** [Parte 1 (actual)](/es/post/anatomia-pipeline-mlops-parte-1/) | [Parte 2: del precio a los datos →](/es/post/anatomia-pipeline-mlops-parte-2/) | [Parte 3: Producción →](/es/post/anatomia-pipeline-mlops-parte-3/) | [Parte 4: Drift y monitoreo →](/es/post/anatomia-pipeline-mlops-parte-4/)

Este pipeline comparó cinco algoritmos para predecir el valor mediano de las viviendas de un distrito, y ganó gradient boosting, con un error porcentual absoluto medio (MAPE) de 16,98 %. El modelo que quedó en el registro, en enero, es un random forest, y el suyo es de 20,40 %.

Lo sabemos porque los dos pasos dejaron escrito lo que hicieron. El ganador de la comparación está en un bucket, con su fecha. El random forest está en un registro de modelos, con sus hiperparámetros y el identificador de la búsqueda que los eligió. Lo que falló fue el relevo: el ganador estaba escrito y el paso siguiente no lo leyó. En febrero empezó a leerlo, y el siguiente sweep bajó a 16,55 %.

La mayoría de los posts sobre MLOps te enseñan a entrenar un random forest en un notebook y te dicen «ahora ponlo en producción». Aquí doy por hecho que ya sabes entrenar modelos. Quiero mostrarte la forma que toma ese trabajo cuando otra persona tiene que poder repetirlo, con el código de un pipeline real de siete pasos, desde la descarga de los datos hasta el registro del modelo.

La base es el capítulo 2 de *Hands-On Machine Learning*, de Aurélien Géron, un clásico que todos deberíamos leer. El libro se concentra en el modelo: imputar los datos, crear features, comparar algoritmos y evaluarlos. Yo me ocupo del sistema que lo rodea. En esta parte aparecen Google Cloud Storage (GCS) para guardar los datos, Weights & Biases (W&B) para seguir los experimentos y MLflow para registrar el modelo; en las siguientes, FastAPI, Docker y GitHub Actions. Todo el código está en [el repositorio](https://github.com/carlosjimenez88M/mlops-hand-on-ML-and-pytorch/tree/cap2-end_to_end/cap2-end_to_end). Lo describo como estaba en febrero de 2026 (commit `22f75b5`); varios bloques son de enero, y donde la diferencia importa lo digo.

## Qué hay en cada parte

En esta:

- [Ser ordenado importa más que ser inteligente](#filosofía)
- [Cada paso vive en su propia carpeta](#estructura)
- [El orden queda escrito en `main.py`](#orquestación)
- [Step 02: cómo rellenar los datos que faltan](#step-02)
- [Step 03: cuántos clusters necesita el modelo](#step-03)
- [Step 06: qué modelo ganó y cuál se registró](#step-06)
- [Step 07: lo que contesta un registro de modelos](#step-07)

En la [Parte 2: del precio a los datos](/es/post/anatomia-pipeline-mlops-parte-2/):

- [Lo que GitHub Actions no comprueba](/es/post/anatomia-pipeline-mlops-parte-2/#github-actions)
- [Cómo ir de un precio a sus datos](/es/post/anatomia-pipeline-mlops-parte-2/#mlops-value-proposition)
- [Por qué todo quedó en MLflow](/es/post/anatomia-pipeline-mlops-parte-2/#wandb-vs-mlflow)
- [Un servidor de MLflow y un solo `uv.lock`](/es/post/anatomia-pipeline-mlops-parte-2/#docker-mlflow)
- [El API que sirve el modelo](/es/post/anatomia-pipeline-mlops-parte-2/#api-architecture)

En la [Parte 3: Producción](/es/post/anatomia-pipeline-mlops-parte-3/):

- [Cómo se eligen el modelo y sus parámetros](/es/post/anatomia-pipeline-mlops-parte-3/#model-strategies)
- [Los tests: fixtures, mocks y cobertura](/es/post/anatomia-pipeline-mlops-parte-3/#testing)
- [Patrones de producción](/es/post/anatomia-pipeline-mlops-parte-3/#production-patterns)
- [Conclusiones de la serie](/es/post/anatomia-pipeline-mlops-parte-3/#conclusiones)

En la [Parte 4: Drift y monitoreo](/es/post/anatomia-pipeline-mlops-parte-4/):

- [Qué compara el chequeo de drift](/es/post/anatomia-pipeline-mlops-parte-4/#drift)
- [El error, segmento por segmento](/es/post/anatomia-pipeline-mlops-parte-4/#segments)
- [Cómo arranca el API sin MLflow](/es/post/anatomia-pipeline-mlops-parte-4/#fallback)

<a name="filosofía"></a>
## Ser ordenado importa más que ser inteligente

El quehacer de un MLOps engineer tiene dos cosas importantes. La primera, y siento que es la que más importa, es ser ordenado. Suena redundante, pero cada cosa debe ir en su lugar. Un notebook con 50 celdas ejecutadas en cualquier orden funciona mientras quien lo escribió lo tenga fresco en la cabeza. Pero cuando ese modelo necesita reentrenarse a las tres de la mañana, porque el data drift disparó una alerta, ¿quién se acuerda del orden correcto de las celdas?

La segunda es que lo que no se prueba no deja de ser un mock o un prototipo. Detrás de las dos, y más allá de los patrones de diseño, hay una idea que intentaré sembrar en este post: un pipeline es un producto que alguien más va a usar, y hacerlo es diseño de software.

Ese software tiene, eso sí, componentes probabilísticos. Para que hoy y dentro de seis meses dé el mismo resultado no basta con guardar el código; hay que saber también con qué datos corrió, con qué configuración y qué modelo salió de ahí.

<a name="estructura"></a>
## Cada paso vive en su propia carpeta

Este es el árbol del proyecto. Si vas a abrir solo unos cuantos archivos, empieza por los que llevan la marca (crítico), que son los que explican la arquitectura:

```
cap2-end_to_end/
├── main.py                                # Orquestador Hydra + MLflow
├── config.yaml                            # Single source of truth
├── pyproject.toml                         # Dependencias con UV
├── Makefile                               # CLI para operaciones comunes
├── Dockerfile                             # Pipeline containerizado
├── docker-compose.yaml                    # API + Streamlit + MLflow
├── pytest.ini                             # Configuración de tests
├── .env.example                           # Template de secrets
│
├── src/
│   ├── data/                              # Steps de procesamiento (01-04)
│   │   ├── 01_download_data/
│   │   │   ├── main.py                    # Download desde URL → GCS
│   │   │   ├── downloader.py              # Lógica de descarga
│   │   │   ├── models.py                  # Pydantic schemas
│   │   │   ├── MLproject                  # Entry point MLflow
│   │   │   └── conda.yaml                 # Dependencias aisladas
│   │   │
│   │   ├── 02_preprocessing_and_imputation/
│   │   │   ├── main.py
│   │   │   ├── preprocessor.py
│   │   │   ├── imputation_analyzer.py     # (crítico) Comparación de estrategias
│   │   │   └── utils.py
│   │   │
│   │   ├── 03_feature_engineering/
│   │   │   ├── main.py
│   │   │   ├── feature_engineer.py        # (crítico) KMeans clustering
│   │   │   └── utils.py                   # Optimización n_clusters
│   │   │
│   │   └── 04_segregation/
│   │       ├── main.py
│   │       ├── segregator.py              # Train/test split
│   │       └── models.py
│   │
│   ├── model/                             # Steps de modelado (05-07)
│   │   ├── 05_model_selection/
│   │   │   ├── main.py                    # Comparación de 5 algoritmos
│   │   │   ├── model_selector.py          # (crítico) GridSearch por modelo
│   │   │   └── utils.py
│   │   │
│   │   ├── 06_sweep/
│   │   │   ├── main.py                    # (crítico) W&B Bayesian optimization
│   │   │   ├── sweep_config.yaml          # Espacio de búsqueda
│   │   │   └── best_params.yaml           # Output (generado)
│   │   │
│   │   └── 07_registration/
│   │       ├── main.py                    # (crítico) Registro en MLflow
│   │       └── configs/
│   │           └── model_config.yaml      # Metadata (generado)
│   │
│   └── utils/
│       └── colored_logger.py              # Logging estructurado
│
├── api/                                   # FastAPI REST API
│   ├── app/
│   │   ├── main.py                        # FastAPI + lifespan
│   │   ├── core/
│   │   │   ├── config.py                  # Pydantic Settings
│   │   │   ├── model_loader.py            # Load desde MLflow/GCS/Local
│   │   │   └── wandb_logger.py            # Logging predicciones
│   │   ├── models/
│   │   │   └── schemas.py                 # Request/Response schemas
│   │   └── routers/
│   │       └── predict.py                 # POST /api/v1/predict
│   ├── Dockerfile                         # Imagen del API (port 8080)
│   └── requirements.txt
│
├── streamlit_app/                         # Frontend interactivo
│   ├── app.py                             # Aplicación Streamlit (450+ líneas)
│   ├── Dockerfile                         # Imagen Streamlit (port 8501)
│   └── requirements.txt
│
├── tests/                                 # Suite de tests
│   ├── conftest.py                        # Fixtures compartidas
│   ├── fixtures/
│   │   └── test_data_generator.py         # Datos sintéticos
│   ├── test_all_modules_realistic.py      # (crítico) Steps de datos con casos realistas
│   ├── test_downloader_realistic.py       # Archivos corruptos, timeouts
│   ├── test_integration_simple.py         # Entry point, config y archivos esperados
│   └── legacy/                            # Primera versión de la suite
│
├── QUICKSTART_GUIDE.md
└── TESTING_IMPROVEMENTS.md
```

### Qué se repite cuando algo cambia

La división entre `src/data` y `src/model` responde una pregunta práctica: si cambio algo, ¿qué tengo que volver a correr? Los pasos 01 a 04 producen artefactos que se reutilizan, como los datos imputados, las features y la división entre train y test. Los pasos 05 a 07 los leen. Si cambias los hiperparámetros, repites el 06 y el 07. Si cambias las features, repites del 03 al 07. Los datos no se descargan otra vez en ningún caso. A cambio tienes más archivos y más verbosidad, pero en un proyecto con varios data scientists ese aislamiento vale oro.

Cada carpeta es, además, un proyecto de MLflow con su propio manifiesto:

```yaml
# src/data/02_preprocessing_and_imputation/MLproject (simplificado)
name: preprocessing_and_imputation

conda_env: conda.yaml

entry_points:
  main:
    parameters:
      gcs_input_path: {type: string}
      gcs_output_path: {type: string}
    command: "python main.py --gcs_input_path={gcs_input_path} --gcs_output_path={gcs_output_path}"
```

Gracias a él, un paso se puede ejecutar solo, con `mlflow run src/data/02_preprocessing_and_imputation` y un `-P nombre=valor` por cada parámetro, y cada ejecución queda registrada por separado. MLflow también sabe construir un entorno para cada paso, de modo que dos de ellos podrían usar versiones distintas de scikit-learn. Es el mismo costo en archivos que tienen los microservicios, cada uno con su Dockerfile. El orquestador de este proyecto, sin embargo, llama a todos los pasos con `env_manager="local"`, que reutiliza el entorno activo: arranca más rápido, pero apaga ese aislamiento. Si lo necesitas, quita el argumento.

### Lo que se queda fuera de `src/`

El API es un proyecto hermano, con su `requirements.txt`, su Dockerfile y sus tests, porque se despliega por su cuenta. No necesita Hydra ni los pasos de entrenamiento. Sí necesita FastAPI, pydantic y todo lo que hace falta para cargar y alimentar el modelo: scikit-learn, pandas y el cliente de MLflow. Así su imagen lleva solo lo que usa al servir, y se publica a su propio ritmo.

Los tests están en la raíz porque miran el sistema, y no un módulo aislado. `test_integration_simple.py`, por ejemplo, comprueba que el entry point responde, que la configuración es válida y que existen los archivos que cada pieza espera. No entrena el pipeline completo.

Tampoco hay una carpeta `notebooks/`, y es a propósito. Los notebooks son excelentes para explorar y terribles para producción: sus diffs no se entienden, no hay cómo testearlos y es fácil ejecutarlos en desorden. Úsalos en tu computadora, pero no los comitees.

<a name="orquestación"></a>
## El orden queda escrito en `main.py`

Para un pipeline sencillo bastan unos comandos en fila:

```bash
python src/data/01_download_data/main.py
python src/data/02_preprocessing_and_imputation/main.py
python src/data/03_feature_engineering/main.py
# ...
```

Esto ya le gana al notebook, porque el orden está escrito en alguna parte. Se queda corto el día que quieres correr un solo paso para depurarlo, cambiar un parámetro sin editar código o averiguar con qué parámetros corrió cada cosa. Aquí la configuración la maneja Hydra, cada paso lo ejecuta MLflow, y `main.py` los une:

```python
"""
MLOps Pipeline Orchestrator
Ejecuta steps secuencialmente usando MLflow + Hydra
"""
import os
import sys
import mlflow
import hydra
from omegaconf import DictConfig
from pathlib import Path
import time

def validate_environment_variables() -> None:
    """Fail fast si faltan secrets críticos."""
    required_vars = {
        "GCP_PROJECT_ID": "Google Cloud Project ID",
        "GCS_BUCKET_NAME": "GCS Bucket name",
        "WANDB_API_KEY": "Weights & Biases API Key",
    }

    missing = []
    for var, description in required_vars.items():
        value = os.getenv(var)
        if not value or value in ["your-project-id", "your-key"]:
            missing.append(f"  ERROR: {var}: {description}")

    if missing:
        print("\n" + "="*70)
        print("ERROR: MISSING REQUIRED ENVIRONMENT VARIABLES")
        print("="*70)
        print("\n".join(missing))
        print("\nCreate .env file with:")
        print("  GCP_PROJECT_ID=your-project-id")
        print("  GCS_BUCKET_NAME=your-bucket")
        print("  WANDB_API_KEY=your-key")
        sys.exit(1)

def get_steps_to_execute(config: DictConfig) -> list[str]:
    """Convierte execute_steps de config a lista."""
    steps = config['main']['execute_steps']
    if isinstance(steps, str):
        return [s.strip() for s in steps.split(',')]
    return list(steps)

def run_step(step_name: str, step_path: Path, entry_point: str, parameters: dict):
    """Ejecuta un step como MLflow project."""
    print(f"\n{'='*70}")
    print(f"EXECUTING: {step_name}")
    print(f"{'='*70}")

    mlflow.run(
        uri=str(step_path),
        entry_point=entry_point,
        env_manager="local",
        parameters=parameters
    )

@hydra.main(config_path='.', config_name="config", version_base="1.3")
def go(config: DictConfig) -> None:
    """Entry point principal del pipeline."""

    validate_environment_variables()

    mlflow.set_experiment(config['main']['experiment_name'])
    steps_to_execute = get_steps_to_execute(config)
    root_path = Path(__file__).parent

    start_time = time.time()

    try:
        # Step 01: Download Data
        if "01_download_data" in steps_to_execute:
            run_step(
                "01 - Download Data",
                root_path / "src" / "data" / "01_download_data",
                "main",
                {
                    "file_url": config["download_data"]["file_url"],
                    "gcs_output_path": config["download_data"]["gcs_output_path"],
                }
            )

        # ... Steps 02-07 similar pattern ...

        elapsed = time.time() - start_time
        print(f"\nSUCCESS: PIPELINE COMPLETED ({elapsed:.1f}s)")

    except Exception as e:
        print(f"\nERROR: PIPELINE FAILED: {e}")
        raise

if __name__ == "__main__":
    go()
```

`main.py` no sabe descargar datos ni entrenar modelos. Sabe a quién llamar, en qué orden y con qué parámetros, y todos los parámetros salen de un mismo archivo:

```yaml
main:
  project_name: "housing-mlops-gcp"
  experiment_name: "end_to_end_pipeline"
  execute_steps:
    - "01_download_data"
    - "02_preprocessing_and_imputation"
    - "03_feature_engineering"
    - "04_segregation"
    - "05_model_selection"
    - "06_sweep"
    - "07_registration"

download_data:
  file_url: "https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.tgz"
  gcs_output_path: "data/01-raw/housing.parquet"

preprocessing:
  gcs_input_path: "data/01-raw/housing.parquet"
  gcs_output_path: "data/02-processed/housing_processed.parquet"
  imputation_strategy: "auto"  # Comparará 4 estrategias

feature_engineering:
  gcs_input_path: "data/02-processed/housing_processed.parquet"
  gcs_output_path: "data/03-features/housing_features.parquet"
  n_clusters: 10
  optimize_hyperparams: true  # Busca mejor K

segregation:
  gcs_input_path: "data/03-features/housing_features.parquet"
  gcs_train_output_path: "data/04-split/train/train.parquet"
  gcs_test_output_path: "data/04-split/test/test.parquet"
  test_size: 0.2
  target_column: "median_house_value"

model_selection:
  gcs_train_path: "data/04-split/train/train.parquet"
  gcs_test_path: "data/04-split/test/test.parquet"

sweep:
  best_model_type: "RandomForest"  # Fijado aquí, no se lee del Step 05
  sweep_count: 60  # Runs de Bayesian optimization
  # La métrica a optimizar vive en sweep_config.yaml

registration:
  registered_model_name: "housing_price_model"
  model_stage: "Staging"  # O "Production"
```

Mira las rutas de arriba abajo. El paso 02 deja `housing_processed.parquet` y el 03 lo abre; el 03 deja `housing_features.parquet` y el 04 lo divide. Cada paso lee lo que escribió el anterior. Hay una línea que no sigue esa regla, `best_model_type`, y su comentario describe enero. Desde febrero, `main.py` le pasa al Step 06 el ganador del 05, y ese valor escrito a mano queda de reserva.

Antes de gastar CPU, `main.py` comprueba que existan las variables de entorno que necesita. Si falta una, dice cuál es y qué debe contener el archivo `.env`. Sin la key de W&B, imprime esto:

```
======================================================================
ERROR: MISSING REQUIRED ENVIRONMENT VARIABLES
======================================================================
  ERROR: WANDB_API_KEY: Weights & Biases API Key

Create .env file with:
  GCP_PROJECT_ID=your-project-id
  GCS_BUCKET_NAME=your-bucket
  WANDB_API_KEY=your-key
```

A quien acaba de llegar al proyecto le ahorra un rato de frustración. Los separadores largos ayudan de una manera parecida, porque en un pipeline con muchos mensajes dejan encontrar de un vistazo el paso que falló.

### Al elegir pasos, nadie revisa los que te saltas

Para correr solo una parte basta con cambiar `config.yaml`, sin tocar el código ni comentar imports:

```yaml
execute_steps: ["03_feature_engineering", "05_model_selection"]
```

Es cómodo, y este mismo ejemplo tiene una trampa. El paso 05 lee los archivos de train y test que escribe el 04, y el 04 no está en la lista. Las features nuevas del 03 se quedarían esperando mientras el 05 entrena con la división que hubiera quedado de una ejecución anterior. `main.py` corre lo que le pides y no comprueba si falta un paso en medio, así que por ahora eso tienes que recordarlo tú.

<a name="step-02"></a>
## Step 02: la mediana tiene nueve veces el error del imputador iterativo

En California Housing cada fila es un distrito, y a cerca del 1 % le falta `total_bedrooms`, el número de dormitorios. Podrías borrar esas filas y perder los datos. Podrías poner la mediana, que es lo que hace todo el mundo, sin haber mirado cómo se distribuyen los valores. KNN supone que los distritos parecidos tienen dormitorios parecidos, y un `IterativeImputer`, que el valor se puede predecir a partir de las otras columnas. ¿Cuál es mejor? La respuesta incorrecta es «KNN siempre funciona». La correcta lleva números: la mediana tuvo un RMSE de 450,5 dormitorios, la media de 436,7, KNN de 65,5 y el imputador iterativo de 48,8.

Eso no se puede medir en las filas incompletas, porque nadie sabe qué valor tenían. El truco es tomar las que sí están completas, separarlas en dos grupos y esconder el dato en uno de ellos:

```python
train_set, val_set = train_test_split(housing_known, test_size=0.2)
val_set_missing = val_set.copy()
val_set_missing[self.target_column] = np.nan
y_val_true = val_set[self.target_column].copy()
```

Después cada imputador intenta reconstruir lo escondido y se compara con la verdad. Es una validación hold-out como la de cualquier modelo, aplicada al preprocesamiento. Esta clase lo hace con los cuatro métodos y se queda con el que menos se equivoca:

```python
"""
Imputation Analyzer - Compara estrategias automáticamente
Autor: Carlos Daniel Jiménez
"""
from dataclasses import dataclass
from typing import Dict, Tuple
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from sklearn.experimental import enable_iterative_imputer  # noqa: F401 (scikit-learn < 1.10)
from sklearn.impute import SimpleImputer, KNNImputer, IterativeImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

@dataclass
class ImputationResult:
    """Resultado de una estrategia de imputación."""
    method_name: str
    rmse: float
    imputed_values: np.ndarray
    imputer: object

class ImputationAnalyzer:
    """
    Analiza y compara estrategias de imputación.
    Selecciona automáticamente la mejor basándose en RMSE.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        target_column: str = "total_bedrooms",
        test_size: float = 0.2,
        random_state: int = 42
    ):
        self.df = df
        self.target_column = target_column
        self.test_size = test_size
        self.random_state = random_state
        self.results: Dict[str, ImputationResult] = {}
        self.best_method: str = None
        self.best_imputer: object = None

    def prepare_validation_set(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
        """
        Crea validation set masked para comparar estrategias.

        Strategy:
        1. Remove rows con target faltante (no podemos validar contra NaN)
        2. Split en train/val
        3. Maskear target en val set (simular missing values)
        4. Guardar ground truth

        Returns:
            (train_set, val_set_missing, y_val_true)
        """
        housing_numeric = self.df.select_dtypes(include=[np.number])
        housing_known = housing_numeric.dropna(subset=[self.target_column])

        train_set, val_set = train_test_split(
            housing_known,
            test_size=self.test_size,
            random_state=self.random_state
        )

        # Maskear target en val
        val_set_missing = val_set.copy()
        val_set_missing[self.target_column] = np.nan

        # Ground truth
        y_val_true = val_set[self.target_column].copy()

        return train_set, val_set_missing, y_val_true

    def evaluate_simple_imputer(
        self,
        train_set: pd.DataFrame,
        val_set_missing: pd.DataFrame,
        y_val_true: pd.Series,
        strategy: str = "median"
    ) -> ImputationResult:
        """Evalúa SimpleImputer con strategy dada."""
        imputer = SimpleImputer(strategy=strategy)
        imputer.fit(train_set)

        val_imputed = imputer.transform(val_set_missing)

        target_col_idx = train_set.columns.get_loc(self.target_column)
        y_val_pred = val_imputed[:, target_col_idx]

        rmse = np.sqrt(mean_squared_error(y_val_true, y_val_pred))

        return ImputationResult(
            method_name=f"Simple Imputer ({strategy})",
            rmse=rmse,
            imputed_values=y_val_pred,
            imputer=imputer
        )

    def evaluate_knn_imputer(
        self,
        train_set: pd.DataFrame,
        val_set_missing: pd.DataFrame,
        y_val_true: pd.Series,
        n_neighbors: int = 5
    ) -> ImputationResult:
        """
        Evalúa KNNImputer con scaling.

        CRÍTICO: KNN requiere features escaladas o explota con overflow.
        """
        import warnings
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', category=RuntimeWarning)

            # Scale data
            scaler = StandardScaler()
            train_scaled = scaler.fit_transform(train_set)
            val_scaled = scaler.transform(val_set_missing)

            # KNN imputation
            imputer = KNNImputer(n_neighbors=n_neighbors)
            imputer.fit(train_scaled)
            val_imputed_scaled = imputer.transform(val_scaled)

            # Inverse scale
            val_imputed = scaler.inverse_transform(val_imputed_scaled)

        target_col_idx = train_set.columns.get_loc(self.target_column)
        y_val_pred = val_imputed[:, target_col_idx]

        rmse = np.sqrt(mean_squared_error(y_val_true, y_val_pred))

        return ImputationResult(
            method_name=f"KNN Imputer (k={n_neighbors})",
            rmse=rmse,
            imputed_values=y_val_pred,
            imputer=(scaler, imputer)  # Store tuple!
        )

    def evaluate_iterative_imputer(
        self,
        train_set: pd.DataFrame,
        val_set_missing: pd.DataFrame,
        y_val_true: pd.Series
    ) -> ImputationResult:
        """Evalúa IterativeImputer con RandomForest estimator."""
        estimator = RandomForestRegressor(
            n_jobs=-1,
            random_state=self.random_state
        )
        imputer = IterativeImputer(
            estimator=estimator,
            random_state=self.random_state
        )

        imputer.fit(train_set)
        val_imputed = imputer.transform(val_set_missing)

        target_col_idx = train_set.columns.get_loc(self.target_column)
        y_val_pred = val_imputed[:, target_col_idx]

        rmse = np.sqrt(mean_squared_error(y_val_true, y_val_pred))

        return ImputationResult(
            method_name="Iterative Imputer (RF)",
            rmse=rmse,
            imputed_values=y_val_pred,
            imputer=imputer
        )

    def compare_all_methods(self) -> Dict[str, ImputationResult]:
        """Compara todas las estrategias y selecciona la mejor."""
        train_set, val_set_missing, y_val_true = self.prepare_validation_set()

        # Evaluar todos
        self.results['simple_median'] = self.evaluate_simple_imputer(
            train_set, val_set_missing, y_val_true, strategy="median"
        )

        self.results['simple_mean'] = self.evaluate_simple_imputer(
            train_set, val_set_missing, y_val_true, strategy="mean"
        )

        self.results['knn'] = self.evaluate_knn_imputer(
            train_set, val_set_missing, y_val_true, n_neighbors=5
        )

        self.results['iterative_rf'] = self.evaluate_iterative_imputer(
            train_set, val_set_missing, y_val_true
        )

        # Seleccionar mejor
        best_key = min(self.results, key=lambda k: self.results[k].rmse)
        self.best_method = best_key
        self.best_imputer = self.results[best_key].imputer

        # Print summary
        print("\n" + "="*70)
        print("IMPUTATION METHODS COMPARISON")
        print("="*70)
        for key, result in sorted(self.results.items(), key=lambda x: x[1].rmse):
            status = "[BEST]" if key == best_key else ""
            print(f"  {result.method_name:30s} RMSE: {result.rmse:8.4f} {status}")
        print("="*70)

        return self.results

    def apply_best_imputer(self, df: pd.DataFrame) -> pd.DataFrame:
        """Aplica el mejor imputer al dataset completo."""
        if self.best_imputer is None:
            raise ValueError("Run compare_all_methods() first")

        df_out = df.copy()
        numeric_df = df_out.select_dtypes(include=[np.number])

        import warnings
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', category=RuntimeWarning)

            # Check si es tuple (KNN con scaler)
            if isinstance(self.best_imputer, tuple):
                scaler, imputer = self.best_imputer
                numeric_scaled = scaler.transform(numeric_df)
                imputed_scaled = imputer.transform(numeric_scaled)
                imputed_array = scaler.inverse_transform(imputed_scaled)
            else:
                imputed_array = self.best_imputer.transform(numeric_df)

        target_col_idx = numeric_df.columns.get_loc(self.target_column)
        df_out[self.target_column] = imputed_array[:, target_col_idx]

        return df_out

    def create_comparison_plot(self) -> plt.Figure:
        """Crea bar plot comparando RMSE de métodos."""
        methods = [r.method_name for r in self.results.values()]
        rmses = [r.rmse for r in self.results.values()]

        fig, ax = plt.subplots(figsize=(10, 6))
        colors = ['green' if i == np.argmin(rmses) else 'skyblue'
                  for i in range(len(rmses))]
        bars = ax.bar(methods, rmses, color=colors)

        ax.set_xlabel('Imputation Method', fontweight='bold')
        ax.set_ylabel('RMSE', fontweight='bold')
        ax.set_title('Comparison of Imputation Strategies', fontsize=14)
        ax.grid(axis='y', alpha=0.3)

        # Value labels
        for bar, rmse in zip(bars, rmses):
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width()/2.,
                height,
                f'{rmse:.4f}',
                ha='center',
                va='bottom'
            )

        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()

        return fig
```

El dataset tiene 20.640 distritos, 207 de ellos sin el dato. La prueba escondió el valor en 4.087 de los completos, y esta es la salida de `compare_all_methods()`:

```
======================================================================
IMPUTATION METHODS COMPARISON
======================================================================
  Iterative Imputer (RF)         RMSE:  48.7973 [BEST]
  KNN Imputer (k=5)              RMSE:  65.4843 
  Simple Imputer (mean)          RMSE: 436.7079 
  Simple Imputer (median)        RMSE: 450.5325 
======================================================================
```

![Gráfico de barras del RMSE de reconstrucción de total_bedrooms: median 450,53; mean 436,71; KNN 65,48 e iterative imputer con random forest 48,80, el más bajo](/img/mlops-anatomy/imputation-comparison.png)

El error del imputador iterativo es un 89 % menor que el de la mediana y un 25 % menor que el de KNN. La medida es RMSE, y no MAE, porque castiga más los errores grandes, y poner 100 dormitorios donde había 3 deforma el dataset más que muchos errores pequeños.

Esa respuesta vale para la pregunta que se hizo, que era reconstruir una columna. Cuánto mejora con eso la predicción del precio no se midió, y son 207 filas de 20.640. Hay otro detalle que vigilar. El analizador usa todas las columnas numéricas, y una de ellas es `median_house_value`, el precio que el modelo final tiene que predecir. En producción no tendrás ese precio para imputar. Si tu API puede recibir valores faltantes, sácalo de la comparación.

### El paso elige un imputador y no lo guarda

KNN mide distancias, así que una columna que va de 0 a 10.000 domina por completo a otra que va de 0 a 1. Antes de usarlo hay que llevarlas a la misma escala:

```python
scaler = StandardScaler()
train_scaled = scaler.fit_transform(train_set)
```

El imputador iterativo usa un random forest, y a los árboles la escala les da igual. Pero si hubiera ganado KNN, tendrías que guardarlo junto con su scaler, porque los datos nuevos se escalan con las medias del entrenamiento, se imputan y se devuelven a su escala original. Si guardas solo el imputador, los datos nuevos le llegan en otra escala y elige mal a los vecinos. Por eso el analizador los mete en una tupla:

```python
if isinstance(self.best_imputer, tuple):
    scaler, imputer = self.best_imputer
    # ... apply both
```

Y así debería usarse dentro del pipeline:

```python
# En main.py del Step 02
import wandb
import mlflow

analyzer = ImputationAnalyzer(df, target_column="total_bedrooms")
results = analyzer.compare_all_methods()

# Log a W&B
comparison_plot = analyzer.create_comparison_plot()
wandb.log({
    "imputation/comparison": wandb.Image(comparison_plot),
    "imputation/best_method": analyzer.best_method,
    "imputation/best_rmse": results[analyzer.best_method].rmse,
})

# Aplicar al dataset completo
housing_clean = analyzer.apply_best_imputer(housing_df)

# Guardar imputer
import joblib
joblib.dump(analyzer.best_imputer, "artifacts/imputer.pkl")
mlflow.log_artifact("artifacts/imputer.pkl")
```

Las tres últimas líneas son lo que falta. El Step 02 del repositorio sube los datos ya imputados, pero no guarda el imputador ajustado. Si dentro de seis meses alguien pregunta por qué se eligió ese método, la comparación está en W&B. Si pregunta con qué objeto se rellenaron los datos, tendrá que ajustarlo otra vez.

<a name="step-03"></a>
## Step 03: al modelo casi no le importa cuántos clusters elijas

California tiene patrones geográficos fuertes: una casa en San Francisco no se comporta como una del valle central. A un modelo lineal, la latitud y la longitud crudas no le alcanzan para aprender que «esta zona es cara». La idea de este paso es agrupar los distritos por sus coordenadas con KMeans y entregarle al modelo el grupo como una feature más, `cluster_label`.

Para que el agrupamiento entre en un `Pipeline` de scikit-learn hace falta un transformer propio:

```python
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
import numpy as np

class ClusterSimilarity(BaseEstimator, TransformerMixin):
    """
    Custom transformer para clustering geográfico.

    Design: Transformer de scikit-learn para integrarse en Pipeline.
    """

    def __init__(self, n_clusters=10, gamma=1.0, random_state=None):
        self.n_clusters = n_clusters
        self.gamma = gamma  # Placeholder para RBF kernel (no usado actualmente)
        self.random_state = random_state

    def fit(self, X, y=None, sample_weight=None):
        """Fit KMeans en coordenadas geográficas."""
        self.kmeans_ = KMeans(
            self.n_clusters,
            n_init=10,
            random_state=self.random_state
        )
        self.kmeans_.fit(X, sample_weight=sample_weight)
        return self

    def transform(self, X):
        """Transforma coordenadas a cluster labels."""
        cluster_labels = self.kmeans_.predict(X)
        return np.expand_dims(cluster_labels, axis=1)

    def get_feature_names_out(self, names=None):
        """Retorna nombres de features para Pipeline."""
        return ["cluster_label"]
```

Con él se arma el preprocesamiento completo, que imputa y escala las columnas numéricas, codifica la categórica y agrupa las coordenadas:

```python
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

def create_preprocessing_pipeline(n_clusters=10):
    """
    Crea pipeline que procesa:
    - Numéricas: impute + scale
    - Categóricas: impute + one-hot
    - Geo: clustering
    """

    num_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("standardize", StandardScaler()),
    ])

    cat_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    num_attribs = [
        "longitude", "latitude", "housing_median_age",
        "total_rooms", "total_bedrooms", "population",
        "households", "median_income"
    ]

    cat_attribs = ["ocean_proximity"]

    preprocessing = ColumnTransformer([
        ("num", num_pipeline, num_attribs),
        ("cat", cat_pipeline, cat_attribs),
        ("geo", ClusterSimilarity(n_clusters=n_clusters, random_state=42),
         ["latitude", "longitude"]),
    ])

    return preprocessing
```

Hay un argumento ahí que decide qué pasa con una categoría que el encoder nunca vio:

```python
OneHotEncoder(handle_unknown="ignore")
```

Supón que en el entrenamiento solo aparecieron `["<1H OCEAN", "INLAND", "NEAR BAY"]` y un día llega `"ISLAND"`. Sin ese argumento, el encoder lanza un `ValueError`. Con él, escribe un vector de ceros: se pierde esa información, pero la fila sigue adelante.

### El silhouette elige dos

¿Y cuántos grupos? En enero, el paso probaba de 2 a 20 y se quedaba con el número que mejor los separaba, según el silhouette score (desde febrero usa otro índice, el de Calinski-Harabasz):

```python
from sklearn.metrics import silhouette_score, davies_bouldin_score

def optimize_n_clusters(
    df: pd.DataFrame,
    min_clusters=2,
    max_clusters=20
) -> Tuple[int, Dict]:
    """
    Busca el mejor K para KMeans usando silhouette score.

    Métricas:
    - Silhouette score (-1 a 1): Separación de clusters. Maximizar.
    - Davies-Bouldin index: Dispersión interna vs separación. Minimizar.
    """
    geo_features = df[["latitude", "longitude"]].values

    cluster_range = range(min_clusters, max_clusters + 1)
    silhouette_scores = []
    davies_bouldin_scores = []
    inertias = []

    for n in cluster_range:
        kmeans = KMeans(n_clusters=n, n_init=10, random_state=42)
        labels = kmeans.fit_predict(geo_features)

        silhouette_scores.append(silhouette_score(geo_features, labels))
        davies_bouldin_scores.append(davies_bouldin_score(geo_features, labels))
        inertias.append(kmeans.inertia_)

    # Seleccionar K con mejor silhouette
    optimal_n = cluster_range[np.argmax(silhouette_scores)]

    metrics = {
        "optimal_n_clusters": optimal_n,
        "best_silhouette": max(silhouette_scores),
        "cluster_range": list(cluster_range),
        "silhouette_scores": silhouette_scores,
        "davies_bouldin_scores": davies_bouldin_scores,
        "inertias": inertias,
    }

    return optimal_n, metrics
```

Esa función solo elige K. Las curvas las dibuja otra:

```python
def create_optimization_plots(metrics: Dict) -> Dict[str, plt.Figure]:
    """Crea plots de optimización de K."""

    # Plot 1: Elbow Method (Inertia)
    fig1, ax1 = plt.subplots(figsize=(10, 6))
    ax1.plot(metrics["cluster_range"], metrics["inertias"], 'bo-')
    ax1.axvline(
        metrics["optimal_n_clusters"],
        color='r',
        linestyle='--',
        label=f'Optimal K={metrics["optimal_n_clusters"]}'
    )
    ax1.set_xlabel('Number of Clusters (K)')
    ax1.set_ylabel('Inertia')
    ax1.set_title('Elbow Method - KMeans Optimization')
    ax1.legend()
    ax1.grid(True)

    # Plot 2: Silhouette Score
    fig2, ax2 = plt.subplots(figsize=(10, 6))
    ax2.plot(metrics["cluster_range"], metrics["silhouette_scores"], 'go-')
    ax2.axvline(
        metrics["optimal_n_clusters"],
        color='r',
        linestyle='--'
    )
    ax2.set_xlabel('Number of Clusters (K)')
    ax2.set_ylabel('Silhouette Score')
    ax2.set_title('Silhouette Score vs K')
    ax2.grid(True)

    return {"elbow_method": fig1, "silhouette_scores": fig2}
```

El script las une. Sus dos últimas líneas guardan el pipeline ajustado, y eso el repositorio no lo hace:

```python
# En main.py del Step 03
import wandb
import mlflow
import joblib

# Descargar datos desde GCS
df = download_from_gcs(bucket, "data/02-processed/housing_processed.parquet")

# Optimizar K
optimal_k, metrics = optimize_n_clusters(df, min_clusters=2, max_clusters=20)

print(f"Optimal K: {optimal_k}")
print(f"   Silhouette: {metrics['best_silhouette']:.4f}")

# Crear plots
plots = create_optimization_plots(metrics)

# Log a W&B
wandb.log({
    "optimization/optimal_k": optimal_k,
    "optimization/silhouette": metrics["best_silhouette"],
    "optimization/elbow_plot": wandb.Image(plots["elbow_method"]),
    "optimization/silhouette_plot": wandb.Image(plots["silhouette_scores"]),
})

# Crear pipeline con K óptimo
preprocessing_pipeline = create_preprocessing_pipeline(n_clusters=optimal_k)

# Fit pipeline
target_column = "median_house_value"
y = df[target_column]
X = df.drop(columns=[target_column])

preprocessing_pipeline.fit(X, y)

# Transform data
X_transformed = preprocessing_pipeline.transform(X)

# Reconstruir DataFrame con target
df_transformed = pd.DataFrame(
    X_transformed,
    columns=preprocessing_pipeline.get_feature_names_out()
)
df_transformed[target_column] = y.values

# Upload a GCS
upload_to_gcs(df_transformed, bucket, "data/03-features/housing_features.parquet")

# Guardar pipeline
joblib.dump(preprocessing_pipeline, "artifacts/preprocessing_pipeline.pkl")
mlflow.log_artifact("artifacts/preprocessing_pipeline.pkl")
```

Con los datos imputados en el Step 02, la búsqueda imprime:

```
Optimal K: 2
   Silhouette: 0.7562
```

![Silhouette score para K de 2 a 20: máximo en K=2 con 0,756, baja a 0,483 en K=8 y se mantiene entre 0,46 y 0,52 desde ahí](/img/mlops-anatomy/silhouette-by-k.png)

El silhouette va de −1 a 1. Cerca de 1 los grupos están bien separados, en 0 se solapan y por debajo hay puntos más cercanos a otro grupo que al suyo. K=2 sacó 0,7562 y K=3, que quedó segundo, 0,6472. El índice de Davies-Bouldin, que el código calcula pero no usa para decidir, también prefiere K=2 (0,3267). Es mejor respuesta que «usé K=10 porque leí que 10 clusters es bueno».

También sirve para bajar expectativas, porque esos dos grupos son el norte de California (con centro en 37,96; −121,72) y el sur (33,94; −118,01), y eso la latitud ya lo decía.

### El modelo contesta otra cosa

El silhouette mide qué tan separados están los grupos, y de precios no sabe nada. Para saber si importa cuántos sean hay que preguntarle al modelo. Primero se aparta el test, y con el resto (`X_train` y `y_train`) se hace validación cruzada, rellenando con la mediana lo que falte:

```python
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score

for k in range(2, 21):
    model = Pipeline([
        ("prep", create_preprocessing_pipeline(n_clusters=k)),
        ("rf", RandomForestRegressor(random_state=42, n_jobs=-1)),
    ])
    scores = -cross_val_score(
        model, X_train, y_train, cv=5,
        scoring="neg_mean_absolute_percentage_error",
    )
    print(f"K={k:2d}  MAPE={scores.mean()*100:.2f}%")
```

Son 95 modelos en lugar de 19 agrupamientos. La medida es otra vez el MAPE, y con bosques de 100 árboles la prueba dio:

```
K= 2  MAPE=17.93%
K= 3  MAPE=17.91%
K= 4  MAPE=17.90%
K= 5  MAPE=17.83%
K= 6  MAPE=17.79%
K= 7  MAPE=17.87%
K= 8  MAPE=17.84%
K= 9  MAPE=17.79%
K=10  MAPE=17.91%
K=11  MAPE=17.82%
K=12  MAPE=17.79%
K=13  MAPE=17.84%
K=14  MAPE=17.79%
K=15  MAPE=17.75%
K=16  MAPE=17.79%
K=17  MAPE=17.80%
K=18  MAPE=17.78%
K=19  MAPE=17.79%
K=20  MAPE=17.88%
```

La curva es casi plana. Entre 17,75 % y 17,93 % hay menos distancia que la que separa a un fold de otro, que ronda los 0,4 puntos. El silhouette no eligió mal: respondía una pregunta que el modelo no estaba haciendo. Todos los modelos llevan la etiqueta del cluster, así que la prueba no dice si estarían mejor sin ella. (Estas cifras no se comparan con las del Step 06, donde cambian los hiperparámetros, la imputación y la forma de evaluar.)

El pipeline prefirió la búsqueda rápida, y para este modelo da casi lo mismo. Con un dataset más complejo, corre la validación cruzada completa antes de decidir.

### El preprocesamiento también se ajusta, y aquí no se guarda

Las medianas, las medias del scaler y los centros de KMeans salieron de los datos, igual que los árboles del modelo. Quien reciba solo el modelo no sabrá qué features espera, en qué orden ni con qué transformaciones, así que hay que guardar también esto:

```python
joblib.dump(preprocessing_pipeline, "artifacts/preprocessing_pipeline.pkl")
```

En el repositorio de febrero, ese paso falta. El Step 03 sube los datos transformados, pero no el pipeline ajustado, y el Step 07 registra solo el modelo. El API reconstruye el preprocesamiento por su cuenta, y no coincide. La [Parte 3](/es/post/anatomia-pipeline-mlops-parte-3/#production-patterns) mide lo que eso cuesta y muestra cómo corregirlo.

Hay además un problema de orden, esta vez entre pasos. `preprocessing_pipeline.fit(X, y)` ve todas las filas, y la división entre train y test llega después, en el Step 04. El precio no entra al scaler ni a KMeans, pero las filas de test sí influyen en sus medias y en sus centros. Lo estricto es dividir primero, ajustar con train y a test solo transformarlo.

Esa división deja 80 % de las filas para entrenar (16.512) y 20 % para test (4.128), y el paso dibuja las dos distribuciones para detectar un reparto malo. La captura es de una ejecución corta de validación, con pocas filas, y de ahí que las barras se vean tan dispersas:

![Histogramas de train y test superpuestos para seis variables, entre ellas median_house_value, median_income y total_rooms, de un run con pocas filas](/mlops/img/imputation.png)

<a name="step-06"></a>
## Step 06: ganó gradient boosting y se registró un random forest

Es fácil entrenar un random forest en un notebook y ajustar algunos hiperparámetros hasta que el R² se ve «bien». Tres meses después alguien pregunta «¿por qué random forest y no XGBoost?», y eso no quedó escrito en ninguna celda.

Este pipeline parte esa decisión en dos. El Step 05 compara cinco algoritmos con GridSearch y validación cruzada de 5 folds. El Step 06 ajusta uno solo, a fondo, con una búsqueda bayesiana (un *sweep*) configurada para 60 ejecuciones. Hacer lo segundo con los cinco pediría un tiempo y un cómputo que no hay. W&B guarda también lo que gastó cada fase. En este run del Step 05, de unos 25 minutos, la GPU estuvo casi inactiva:

![Panel de sistema de W&B para un run de selección de modelos de unos 25 minutos, con la GPU casi inactiva, potencia del sistema entre unos 50 y 230 W y tráfico de red creciente](/mlops/img/hardware1.png)

### El sweep de enero no leyó al ganador

En el run guardado, el Step 05 eligió gradient boosting, con un MAPE de 16,98 %, un RMSE de 46.096,55 dólares y un R² de 0,8378. El 13 de enero, el ganador guardado en el bucket ya era un gradient boosting:

![Bucket de Google Cloud Storage, carpeta models/05-selection, con un solo archivo: gradientboosting_best.pkl, 313,8 KB, 13 de enero de 2026](/mlops/img/gcp2.png)

El sweep de enero ajustó otra cosa. Su código llamaba directamente al random forest, sin mirar qué había ganado, y un random forest fue lo que llegó al registro, con un MAPE de 20,40 %. El repositorio no guarda el motivo.

En febrero, el Step 05 empezó a escribir al ganador en `best_model_summary.yaml`, y `main.py` lo lee de ahí y se lo pasa al Step 06. El siguiente sweep, ya con gradient boosting, llegó a 16,55 %.

La serie sigue al random forest porque es el que se registró en enero, y no porque sea el mejor.

### Sesenta intentos entre más de cuatro millones

El sweep busca en este espacio:

```yaml
# =================================================================
# W&B Sweep Configuration for Random Forest
# Autor: Carlos Daniel Jiménez
# =================================================================

program: main.py
method: bayes  # Bayesian optimization, no random, no grid

metric:
  name: wmape  # Weighted MAPE (menos sesgado que MAPE)
  goal: minimize

parameters:
  n_estimators:
    min: 50
    max: 500

  max_depth:
    min: 5
    max: 30

  min_samples_split:
    min: 2
    max: 20

  min_samples_leaf:
    min: 1
    max: 10

  max_features:
    values: ['sqrt', 'log2']

# Early stopping: necesita varios logs por run (ver más abajo)
early_terminate:
  type: hyperband
  min_iter: 10   # Primera revisión en el log número 10 de un run
  eta: 3         # En cada revisión continúa cerca de 1/3 de los runs
  s: 2

name: housing-rf-sweep-improved
description: "Optimize Random Forest with wmape + feature tracking"
```

Son 451 × 26 × 19 × 10 × 2 = 4.455.880 combinaciones. Una grid search con apenas 5 valores para cada uno de los cuatro hiperparámetros numéricos, y 2 para `max_features`, ya pediría 5 × 5 × 5 × 5 × 2 = 1.250. Una búsqueda aleatoria prueba las que le pidas, pero no aprende de las anteriores. La bayesiana construye un modelo probabilístico del error y lo usa para decidir el siguiente intento, de modo que, si los árboles profundos vienen dando menos error, explora más por ahí. Con 60 intentos para todo ese espacio, importa que cada uno aprenda de los anteriores:

```yaml
method: bayes  # No random, no grid
```

El error que minimiza es el wMAPE:

```yaml
metric:
  name: wmape  # Weighted MAPE
```

El MAPE a secas castiga más los errores en las casas baratas. Si una casa vale 50.000 dólares y predices 60.000, el error es del 20 %. Si vale 500.000 y predices 510.000, es del 2 %, aunque en las dos te equivocaste por 10.000 dólares. El wMAPE pondera por el valor real y se inclina menos hacia los precios bajos. (En este dataset los precios van de unos 15.000 a 500.000 dólares, así que no hay casas de valor cero, que es donde el MAPE deja de funcionar.) El sweep guardado, `f73ao31m`, es anterior a ese cambio: minimizó el `mape` y su wMAPE no se registró. Por eso la cifra de esta serie es el MAPE.

Este es el paso completo, en su versión de enero. Fíjate en dos cosas: `_data_cache`, que deja los datos en una variable global, y la llamada a `train_random_forest`, que no le pregunta a nadie qué modelo ganó:

```python
"""
W&B Sweep for Random Forest Hyperparameter Optimization.
Autor: Carlos Daniel Jiménez
"""
import argparse
import yaml
import wandb
import logging
from pathlib import Path

from utils import (
    download_data_from_gcs,
    prepare_data,
    train_random_forest,
    evaluate_model,
    log_feature_importances
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Module-level data cache (cargado una vez, reusado en todos los runs)
_data_cache = {
    "X_train": None,
    "X_test": None,
    "y_train": None,
    "y_test": None,
    "feature_names": None
}

def train():
    """
    Training function llamada por W&B Sweep agent.
    Ejecutada para cada combinación de hiperparámetros.

    Usa module-level cache para evitar recargar datos en cada run.
    """
    run = wandb.init()
    config = wandb.config

    logger.info("="*70)
    logger.info(f"SWEEP RUN: {run.name}")
    logger.info("="*70)

    try:
        # Preparar parámetros
        params = {
            'n_estimators': int(config.n_estimators),
            'max_depth': int(config.max_depth) if config.max_depth else None,
            'min_samples_split': int(config.min_samples_split),
            'min_samples_leaf': int(config.min_samples_leaf),
            'max_features': config.max_features,
            'random_state': 42
        }

        # Train model usando cached data
        model = train_random_forest(
            _data_cache["X_train"],
            _data_cache["y_train"],
            params
        )

        # Evaluate model
        metrics = evaluate_model(
            model,
            _data_cache["X_test"],
            _data_cache["y_test"]
        )

        # Log feature importances
        feature_importances = log_feature_importances(
            model,
            _data_cache["feature_names"]
        )

        # Log todo a W&B
        wandb.log({
            **params,
            **metrics,
            **{f"feature_importance_{k}": v
               for k, v in list(feature_importances.items())[:10]}
        })

        logger.info(f"SUCCESS: MAPE={metrics['mape']:.2f}% | "
                   f"WMAPE={metrics['wmape']:.2f}%")

    except Exception as e:
        logger.error(f"ERROR: Run failed: {str(e)}")
        wandb.log({
            "error": str(e),
            "mape": 999.9,
            "wmape": 999.9
        })
        raise

    finally:
        run.finish()

def main():
    """Main function para inicializar y ejecutar el sweep."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--gcs_train_path", type=str, required=True)
    parser.add_argument("--gcs_test_path", type=str, required=True)
    parser.add_argument("--bucket_name", type=str, required=True)
    parser.add_argument("--wandb_project", type=str, required=True)
    parser.add_argument("--target_column", type=str, default="median_house_value")
    parser.add_argument("--sweep_count", type=int, default=50)
    parser.add_argument("--sweep_config", type=str, default="sweep_config.yaml")
    args = parser.parse_args()

    logger.info("="*70)
    logger.info("W&B SWEEP - HYPERPARAMETER OPTIMIZATION")
    logger.info("="*70)

    # Cargar datos UNA VEZ en module-level cache
    logger.info("\nLoading data into cache...")
    train_df = download_data_from_gcs(args.bucket_name, args.gcs_train_path)
    X_train, y_train = prepare_data(train_df, args.target_column)

    test_df = download_data_from_gcs(args.bucket_name, args.gcs_test_path)
    X_test, y_test = prepare_data(test_df, args.target_column)

    # Store in cache
    _data_cache["X_train"] = X_train
    _data_cache["X_test"] = X_test
    _data_cache["y_train"] = y_train
    _data_cache["y_test"] = y_test
    _data_cache["feature_names"] = X_train.columns.tolist()

    logger.info(f"Data cached: Train {X_train.shape}, Test {X_test.shape}")

    # Load sweep configuration
    sweep_config_path = Path(__file__).parent / args.sweep_config

    with open(sweep_config_path, 'r') as f:
        sweep_config = yaml.safe_load(f)

    logger.info(f"\nSweep config:")
    logger.info(f"  Method: {sweep_config['method']}")
    logger.info(f"  Metric: {sweep_config['metric']['name']} ({sweep_config['metric']['goal']})")

    # Initialize sweep
    sweep_id = wandb.sweep(
        sweep=sweep_config,
        project=args.wandb_project
    )

    logger.info(f"\nSweep created: {sweep_id}")
    logger.info(f"  View at: https://wandb.ai/{args.wandb_project}/sweeps/{sweep_id}")

    # Run sweep agent
    logger.info(f"\nStarting sweep agent ({args.sweep_count} runs)...")
    wandb.agent(
        sweep_id,
        function=train,
        count=args.sweep_count,
        project=args.wandb_project
    )

    logger.info("\n" + "="*70)
    logger.info("SWEEP COMPLETED")
    logger.info("="*70)

    # Guardar best params
    api = wandb.Api()
    sweep = api.sweep(f"{args.wandb_project}/{sweep_id}")
    best_run = sweep.best_run()

    best_params = {
        "sweep_id": sweep_id,
        "best_run_id": best_run.id,
        "best_run_name": best_run.name,
        "hyperparameters": {
            "n_estimators": int(best_run.config.get('n_estimators')),
            "max_depth": int(best_run.config.get('max_depth')) if best_run.config.get('max_depth') else None,
            "min_samples_split": int(best_run.config.get('min_samples_split')),
            "min_samples_leaf": int(best_run.config.get('min_samples_leaf')),
            "max_features": best_run.config.get('max_features'),
            "random_state": 42,
        },
        "metrics": {
            "mape": float(best_run.summary.get('mape')),
            "rmse": float(best_run.summary.get('rmse')),
            "r2": float(best_run.summary.get('r2')),
            "within_10pct": float(best_run.summary.get('within_10pct')),
        },
        "sweep_url": sweep.url,
    }

    # Guardar a YAML
    best_params_path = Path(__file__).parent / "best_params.yaml"
    with open(best_params_path, 'w') as f:
        yaml.dump(best_params, f, sort_keys=False)

    logger.info(f"\nBest params saved to: {best_params_path}")
    logger.info(f"   MAPE: {best_params['metrics']['mape']:.2f}%")

if __name__ == "__main__":
    main()
```

Las variables globales suelen ser código sucio, y aquí son la decisión correcta:

```python
_data_cache = {
    "X_train": None,
    "X_test": None,
    # ...
}
```

`wandb.agent()` llama a `train()` sin argumentos, una vez por run. Sin esa caché, cada run volvería a descargar los datos de GCS: segundos perdidos con unas 20.000 filas, minutos u horas con un dataset más grande. La alternativa limpia es envolver la función con un closure o con `functools.partial`. La caché, por su parte, solo vive mientras dura el proceso del sweep.

W&B dibuja el resultado así. Cada línea es un run, y el color es su RMSE:

![Coordenadas paralelas de W&B del sweep de Random Forest: max_depth, min_samples_leaf, max_features, MAE entre unos 33.000 y 43.000 y RMSE entre unos 50.000 y 74.000](/mlops/img/optimization.png)

### Hyperband no tuvo nada que detener

La configuración también pide detener temprano los runs malos:

```yaml
early_terminate:
  type: hyperband
  min_iter: 10
  eta: 3
```

Hyperband compara los runs a mitad de camino y corta los que se quedan atrás. Para eso tiene que verlos a mitad de camino, porque `min_iter` y `eta` cuentan los logs dentro de un run, y `train()` llama a `wandb.log()` con la métrica una sola vez, al final. Cuando Hyperband ve el primer valor, el run ya terminó. Para que ahorre algo habría que entrenar por etapas, por ejemplo con un random forest que agregue árboles con `warm_start=True`, y registrar la métrica después de cada una. Con este código, cada run se entrena completo.

### Casi dos tercios de las predicciones fallan por más del 10 %

Este es el archivo que guardó el sweep:

```yaml
sweep_id: f73ao31m
best_run_id: 5q1840qa
best_run_name: dry-sweep-5
hyperparameters:
  n_estimators: 128
  max_depth: 23
  min_samples_split: 9
  min_samples_leaf: 9
  max_features: log2
  random_state: 42
metrics:
  mape: 20.4002
  rmse: 53277.02271
  r2: 0.78339
  within_10pct: 36.2
sweep_url: https://wandb.ai/danieljimenez88m-carlosdanieljimenez-com/housing-mlops-gcp/sweeps/f73ao31m
```

En promedio, la predicción se aleja un 20,4 % del precio real, y hay errores mucho mayores. Solo el 36,2 % queda a menos de un 10 %. El RMSE es de 53.277,02 dólares, y el R² de 0,78 quiere decir que el modelo explica el 78 % de la varianza de los precios. El mejor run usó hojas bastante grandes (`min_samples_leaf=9`), que limitan el overfitting. `max_features=log2`, en cambio, no decide nada: con 14 features, `log2` y `sqrt` evalúan 3 en cada división.

Todas esas métricas son algo optimistas. El sweep eligió la configuración mirando el test, y las cifras salen de ese mismo test. Con el 16,55 % de febrero pasa lo mismo. Para una estimación limpia, saca de train un conjunto de validación para el sweep y usa test una sola vez, al final.

El random forest calcula además, sin costo extra, cuánto pesó cada feature, y el paso registra diez:

```python
feature_importances = log_feature_importances(model, feature_names)
wandb.log({
    **{f"feature_importance_{k}": v
       for k, v in list(feature_importances.items())[:10]}
})
```

La gráfica muestra las catorce del modelo registrado:

![Importancia de las features del Random Forest registrado: median_income 0,4083; ocean_proximity_INLAND 0,1498; longitude 0,1284; latitude 0,1088 y, casi al final, cluster_label 0,0048 y ocean_proximity_ISLAND 0,0000](/mlops/img/feature_selection.png)

`median_income` tiene una importancia de 0,4083. Le siguen `ocean_proximity_INLAND` (0,1498), `longitude` (0,1284) y `latitude` (0,1088). Y `cluster_label`, la feature en la que tanto trabajamos en el Step 03, se queda en 0,0048, penúltima de 14. Los árboles ya tenían las coordenadas y podían partir el mapa por su cuenta.

Con todo esto, a quien pregunte por qué `n_estimators=128`, y no el 100 que scikit-learn trae por defecto, se le puede pasar el enlace al [sweep f73ao31m](https://wandb.ai/danieljimenez88m-carlosdanieljimenez-com/housing-mlops-gcp/sweeps/f73ao31m) en W&B.

<a name="step-07"></a>
## Step 07: el registro contesta lo que un pickle no puede

La tentación, al llegar aquí, es esta:

```python
import joblib
joblib.dump(model, "best_model.pkl")
```

Funciona hasta que alguien pregunta con qué datos se entrenó ese modelo, qué métricas logró o cómo se vuelve a la versión anterior. Entonces abres la carpeta y encuentras `model_v3_final_FINAL_2.pkl`. El Model Registry de MLflow guarda el modelo junto con esas respuestas:

```python
"""
Registro de modelo en MLflow Model Registry.
Autor: Carlos Daniel Jiménez
"""
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient

def register_model_to_mlflow(
    model,
    model_name: str,
    model_stage: str,
    params: dict,
    metrics: dict,
    feature_columns: list,
    target_column: str,
    gcs_train_path: str,
    gcs_test_path: str
) -> tuple:
    """
    Registra modelo en MLflow Model Registry con metadata rica.

    Args:
        model: Trained sklearn model
        model_name: Nombre para registered model
        model_stage: Etiqueta (Staging/Production) que se usa como alias
        params: Hyperparameters
        metrics: Métricas de evaluación
        feature_columns: Lista de features
        target_column: Target column name
        gcs_train_path: Path a training data
        gcs_test_path: Path a test data

    Returns:
        (model_uri, model_version, run_id)
    """
    logger.info("="*70)
    logger.info("REGISTERING MODEL TO MLFLOW")
    logger.info("="*70)

    client = MlflowClient()
    run_id = mlflow.active_run().info.run_id
    model_uri = f"runs:/{run_id}/model"

    # Log model to MLflow
    mlflow.sklearn.log_model(model, "model")
    logger.info(f"Model logged: {model_uri}")

    # Create or get registered model
    try:
        client.create_registered_model(
            name=model_name,
            description="Housing price prediction - Random Forest"
        )
        logger.info(f"Created new registered model: {model_name}")
    except Exception as e:
        if "already exists" in str(e):
            logger.info(f"Model already exists: {model_name}")
        else:
            raise

    # Create model version
    model_version = client.create_model_version(
        name=model_name,
        source=model_uri,
        run_id=run_id
    )
    logger.info(f"Version created: {model_version.version}")

    # Apuntar el alias a esta versión
    deployment_alias = model_stage.strip().lower()  # "Staging" → "staging"
    client.set_registered_model_alias(
        name=model_name,
        alias=deployment_alias,
        version=model_version.version
    )
    logger.info(f"Alias assigned: {deployment_alias}")

    # Create comprehensive description (MARKDOWN)
    description = f"""
# Housing Price Prediction Model

**Algorithm:** Random Forest Regressor

## Hyperparameters
- n_estimators: {params['n_estimators']}
- max_depth: {params.get('max_depth', 'None')}
- min_samples_split: {params['min_samples_split']}
- min_samples_leaf: {params['min_samples_leaf']}
- max_features: {params.get('max_features', 'sqrt')}

## Performance Metrics
- MAPE: {metrics['mape']:.2f}%
- Within 10%: {metrics['within_10pct']:.1f}%
- RMSE: {metrics['rmse']:.2f}
- R²: {metrics['r2']:.4f}

## Features
- Number of features: {len(feature_columns)}
- Target: {target_column}

## Data Sources
- Training: {gcs_train_path}
- Testing: {gcs_test_path}
"""

    client.update_model_version(
        name=model_name,
        version=model_version.version,
        description=description
    )

    # Add searchable tags
    tags = {
        "algorithm": "RandomForest",
        "framework": "sklearn",
        "mape": f"{metrics['mape']:.2f}",
        "within_10pct": f"{metrics['within_10pct']:.1f}",
        "rmse": f"{metrics['rmse']:.2f}",
        "r2": f"{metrics['r2']:.4f}",
        "n_features": str(len(feature_columns)),
        "target": target_column,
    }

    for key, value in tags.items():
        client.set_model_version_tag(
            model_name,
            model_version.version,
            key,
            value
        )

    logger.info("Tags added to model version")
    logger.info("="*70)

    return model_uri, model_version.version, run_id
```

### Un nombre que se mueve de una versión a otra

Un artefacto suelto vive dentro de un run, y para usarlo necesitas el `run_id`:

```python
mlflow.sklearn.log_model(model, "model")  # Solo artifact
# Uso: mlflow.sklearn.load_model(f"runs:/{run_id}/model")
```

Un modelo registrado tiene nombre, versiones numeradas y alias que apuntan a una de ellas:

```python
client.create_model_version(name="housing_price_model", source=model_uri)
# Uso: mlflow.pyfunc.load_model("models:/housing_price_model@production")
```

En producción, el API carga `models:/housing_price_model@production`, y no `runs:/<run_id>/model`. Cuando registras una versión nueva, le mueves el alias, y el API la toma la próxima vez que carga el modelo, en un reinicio o un redeploy. El código no cambia, pero alguien tiene que reiniciarlo. El rollback es lo mismo en sentido contrario: el alias vuelve de la v3 a la v2 y se reinicia el API.

MLflow marcó los stages como obsoletos en la versión 2.9, a favor de los alias. Este paso los usó hasta febrero de 2026, y por eso la configuración todavía dice `Staging` y `Production` y el código los convierte en los alias `staging` y `production`.

### Una descripción para quien pregunte dentro de seis meses

La descripción de cada versión se escribe en markdown:

```python
description = f"""
# Housing Price Prediction Model

**Algorithm:** Random Forest

## Hyperparameters
- n_estimators: {params['n_estimators']}
...

## Performance Metrics
- MAPE: {metrics['mape']:.2f}%
...
"""
```

Quien abra `housing_price_model v3` en la interfaz de MLflow verá sus hiperparámetros, sus métricas y de dónde vinieron los datos, sin buscar en los logs ni preguntarle a quien lo entrenó. Los tags, por su parte, sirven para filtrar:

```python
tags = {
    "algorithm": "RandomForest",
    "mape": f"{metrics['mape']:.2f}",
    "r2": f"{metrics['r2']:.4f}",
}

for key, value in tags.items():
    client.set_model_version_tag(model_name, model_version.version, key, value)
```

`tag.algorithm = 'RandomForest'` funciona si etiquetaste siempre de la misma manera. Pero los tags son texto, así que no puedes pedirles los modelos con un MAPE menor que 20 %. Para eso se buscan los runs por métrica, con `mlflow.search_runs(filter_string="metrics.mape < 20")`.

### Los YAML dejan ver en git qué cambió

El mismo resumen va a un archivo que se registra en MLflow y también se guarda en el repositorio, en `configs/model_config.yaml`:

```python
model_config = {
    'model': {
        'name': model_name,
        'version': str(model_version),
        'stage': model_stage,
        'parameters': params,
        'mape': metrics['mape'],
        'rmse': metrics['rmse'],
        'mae': metrics['mae'],
        'r2_score': metrics['r2'],
        'feature_columns': feature_columns,
        'mlflow_run_id': run_id,
        'sweep_id': sweep_id
    }
}

config_path = Path("configs/model_config.yaml")
with open(config_path, 'w') as f:
    yaml.dump(model_config, f)

mlflow.log_artifact(str(config_path), artifact_path="config")
```

Estos son los campos principales del de enero, que quedó en la carpeta del Step 07. El de la raíz del proyecto ya describe el gradient boosting de febrero:

```yaml
model:
  name: housing_price_model
  version: '3'
  stage: Staging
  mape: 20.4002041040709
  rmse: 53277.02271475498
  mae: 36119.02402386175
  r2_score: 0.7833927272721485
  num_features: 14
  sweep_id: f73ao31m
```

Cualquiera que lea el repositorio, o un servicio sin acceso a MLflow, puede saber por él qué modelo se registró y qué features espera. El API de febrero no lo aprovecha: tiene las 14 columnas escritas a mano en su preprocesador, cuando podría leerlas de ahí.

Que sea YAML, y no pickle, se agradece al comparar versiones. Esto es un extracto del diff real de `best_params.yaml` entre el sweep de enero y el posterior:

```diff
-sweep_id: f73ao31m
+sweep_id: aadnfqki
+model_type: GradientBoosting
-  n_estimators: 128
-  max_depth: 23
+  n_estimators: 418
+  max_depth: 8
-  mape: 20.4002
-  rmse: 53277.02271
-  r2: 0.78339
+  rmse: 45076.44184790461
+  r2: 0.8449426367335227
+  mape: 16.54733293504644
```

Con un pickle, git solo podría decirte que un archivo binario cambió. Aquí se lee que cambió el algoritmo y cuánto bajó el error.

El recorrido completo, desde la selección hasta el registro, son tres pasos. Aquí van abreviados: faltan argumentos obligatorios, y el Step 07 recibe el archivo con `--best_params_path`:

```bash
# 1. Model Selection (Step 05)
python src/model/05_model_selection/main.py
# Output: GradientBoosting (MAPE 16.98%)

# 2. Hyperparameter Sweep (Step 06)
python src/model/06_sweep/main.py --sweep_count=60
# Output: best_params.yaml con hiperparámetros óptimos

# 3. Model Registration (Step 07)
python src/model/07_registration/main.py --params_file=best_params.yaml
# Output: Modelo registrado en MLflow Registry
```

Para correrlos de verdad, pídeselos a `main.py`, que pone los argumentos y le pasa el ganador al Step 06: `python main.py main.execute_steps='["05_model_selection","06_sweep","07_registration"]'`.

La versión queda registrada con el alias `staging`. Promoverla es un paso aparte. El repositorio tiene `scripts/promote_model.py`, que puede exigir antes unas métricas mínimas (la Parte 2 comenta sus límites), y también puedes mover el alias desde la interfaz o con el cliente:

```python
from mlflow.tracking import MlflowClient

MlflowClient().set_registered_model_alias(
    name="housing_price_model",
    alias="production",
    version="3",
)
```

## Que cada paso lea lo que decidió el anterior

A las tres de la mañana ya nadie tiene que acordarse del orden de las celdas, porque está en `main.py`. Lo que se perdió por el camino fue lo que un paso decidió o aprendió y otro necesitaba después. En enero, el Step 05 eligió gradient boosting y el sweep ajustó un random forest. En febrero, `main.py` empezó a leer al ganador, y el siguiente sweep llegó a 16,55 %. El otro relevo seguía abierto en esa versión: los Steps 02 y 03 ajustan un imputador y un preprocesamiento y no los guardan, así que el API reconstruye el preprocesamiento por su cuenta, con las 14 columnas copiadas a mano.

Yo haría con todos los relevos lo que el repositorio ya hizo con el primero. El paso que decide algo lo escribe en un archivo, el siguiente lo lee de ahí, y todo lo que se ajustó con los datos viaja con el modelo. Si un día quieres llevarle la contraria a un paso, y ajustar un random forest aunque haya ganado otro, que se pueda, pero con el motivo escrito al lado.

Eso tiene un precio. Los pasos quedan menos sueltos: si el Step 06 no puede leer el archivo del 05, vuelve al random forest de `config.yaml`, y solo lo avisa una línea en la consola. Y un ganador viejo se lee igual que uno nuevo: si cambias las features y no repites la comparación, el sweep va a obedecer a una decisión que ya caducó. A cambio, cuando alguien encuentre un random forest donde había ganado otro algoritmo, podrá leer por qué.

La [Parte 2: del precio a los datos con MLflow](/es/post/anatomia-pipeline-mlops-parte-2/) parte de una respuesta del API y vuelve hasta el modelo, la búsqueda y los datos. Para ver los demás posts, vuelve al [inicio](/es/post/).

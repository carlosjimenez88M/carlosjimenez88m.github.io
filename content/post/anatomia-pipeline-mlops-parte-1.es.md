---
translationKey: "mlops-anatomy-1"
title: "Ganó gradient boosting y se registró un random forest"
date: 2026-01-13
lastmod: 2027-01-01
draft: false
tags: ["mlops", "machine-learning", "python", "gcp", "mlflow", "wandb"]
categories: ["MLOps", "Engineering"]
author: "Carlos Daniel Jiménez"
description: "En la comparación guardada ganó gradient boosting, con un error del 16,98 %. El modelo registrado fue un random forest, con 20,40 %, porque el paso que lo ajustó no leía qué algoritmo había ganado."
series: ["Anatomía de un Pipeline MLOps"]
editorialNote:
  date: "1 de enero de 2027"
  text: "Un agente de IA (Claude) corrigió de qué corrida sale cada cifra: el 16,98 % se guardó en febrero, no en enero, y la ejecución del modelo registrado no aparece en la gráfica de W&B. El artículo describe el proyecto en febrero de 2026, con la búsqueda de hiperparámetros en Weights & Biases. Desde entonces todo se registra en MLflow y la búsqueda ya no elige con los datos de test. La [Parte 2](/es/post/anatomia-pipeline-mlops-parte-2/) cuenta el cambio, con una corrida nueva."
images: ["/img/social/mlops-part-1.png"]
socialImageAlt: "Ganó gradient boosting y se registró un random forest"
gist:
  holds: "Con los mismos 4.128 distritos de test, el ganador de la comparación guardada se equivoca un 16,98 % en promedio, y el random forest registrado, un 20,40 %. El paso de ajuste de enero entrenó un random forest sin leer qué algoritmo había ganado."
  fails: "Que 3,4 puntos separen a los dos algoritmos. En la comparación de diciembre, con los mismos datos, el random forest obtuvo 17,59 %. De la comparación de enero quedó un archivo con el modelo, pero no su error."
  who: "El proyecto es mío. Algunos commits de enero se escribieron con Claude, y los propios commits lo dicen. Las correcciones del 1 de enero de 2027, la corrida nueva de clustering que hay detrás de una gráfica y las cifras por fold del Step 03 las hizo un agente de IA (Claude)."
readerGuide:
  summary: "Un pipeline de siete pasos recuerda el orden que un notebook olvida, y cada paso deja por escrito lo que decidió. En la comparación guardada ganó gradient boosting, con un MAPE de 16,98 %, y el modelo que se registró en enero fue un random forest, con 20,40 %, porque el sweep no leía a ningún ganador. En febrero el orquestador empezó a leerlo, y el siguiente sweep llegó a 16,55 %."
  scope: "Un solo proyecto, con el dataset público de viviendas de California y el repositorio como estaba en febrero de 2026 (commit 22f75b5). Las métricas de los sweeps son algo optimistas, porque sus hiperparámetros se eligieron mirando el test. La API y los tests se tratan en las partes 2 y 3, y el monitoreo en la 4."
---

> **La serie:** [Parte 1 (actual)](/es/post/anatomia-pipeline-mlops-parte-1/) | [Parte 2: el último eslabón entre un precio y sus datos no coincidía →](/es/post/anatomia-pipeline-mlops-parte-2/) | [Parte 3: el mismo precio con 880 habitaciones que con 80 →](/es/post/anatomia-pipeline-mlops-parte-3/) | [Parte 4: el chequeo de drift compara el dataset consigo mismo →](/es/post/anatomia-pipeline-mlops-parte-4/)

Este pipeline compara cinco algoritmos para predecir el valor mediano de las viviendas de un distrito. En la comparación guardada ganó gradient boosting, con un error porcentual absoluto medio (MAPE) de 16,98 %. El modelo que quedó en el registro, en enero, es un random forest, y el suyo es de 20,40 %.

Lo sabemos porque los dos pasos dejaron rastro. La comparación guarda a su ganador. El random forest está en un registro de modelos, con sus hiperparámetros (los ajustes que se eligen antes de entrenar) y el identificador de la búsqueda que los encontró. Lo que faltaba era el relevo: la búsqueda ajustó un random forest sin leer qué algoritmo había ganado. En febrero empezó a leerlo, y la siguiente búsqueda, ya con gradient boosting, bajó a 16,55 %.

Muchos posts sobre MLOps te enseñan a entrenar un random forest en un notebook y te dicen «ahora ponlo en producción». Aquí doy por hecho que ya sabes entrenar modelos. Quiero mostrarte la forma que toma ese trabajo cuando otra persona tiene que poder repetirlo, con el código de un pipeline real de siete pasos, desde la descarga de los datos hasta el registro del modelo.

La base es el capítulo 2 de *Hands-On Machine Learning*, de Aurélien Géron, un clásico que todos deberíamos leer. El libro se concentra en el modelo: imputar los datos, crear features, comparar algoritmos y evaluarlos. Yo me ocupo del sistema que lo rodea. En esta parte aparecen Google Cloud Storage (GCS) para guardar los datos, Weights & Biases (W&B) para seguir los experimentos y MLflow para registrar el modelo; en las siguientes, FastAPI, Docker y GitHub Actions. Todo el código está en [el repositorio](https://github.com/carlosjimenez88M/mlops-hand-on-ML-and-pytorch/tree/cap2-end_to_end/cap2-end_to_end). Lo describo como estaba en febrero de 2026 (commit `22f75b5`); varios bloques son de enero, y donde la diferencia importa lo digo. Los más largos son extractos simplificados, con `# ...` donde falta algo, y el texto enlaza los archivos completos.

## Qué hay en cada parte

En esta:

- [Ser ordenado importa más que ser inteligente](#filosofía)
- [Cada paso vive en su propia carpeta](#estructura)
- [El orden queda escrito en `main.py`](#orquestación)
- [Step 02: cómo rellenar los datos que faltan](#step-02)
- [Step 03: cuántos clusters necesita el modelo](#step-03)
- [Step 06: qué modelo ganó y cuál se registró](#step-06)
- [Step 07: lo que contesta un registro de modelos](#step-07)

En la [Parte 2: el último eslabón entre un precio y sus datos no coincidía](/es/post/anatomia-pipeline-mlops-parte-2/):

- [Lo que GitHub Actions no comprueba](/es/post/anatomia-pipeline-mlops-parte-2/#github-actions)
- [Cómo ir de un precio a sus datos](/es/post/anatomia-pipeline-mlops-parte-2/#mlops-value-proposition)
- [Por qué todo quedó en MLflow](/es/post/anatomia-pipeline-mlops-parte-2/#wandb-vs-mlflow)
- [Un servidor de MLflow y un solo `uv.lock`](/es/post/anatomia-pipeline-mlops-parte-2/#docker-mlflow)
- [La API que sirve el modelo](/es/post/anatomia-pipeline-mlops-parte-2/#api-architecture)

En la [Parte 3: el mismo precio con 880 habitaciones que con 80](/es/post/anatomia-pipeline-mlops-parte-3/):

- [Cómo se eligen el modelo y sus parámetros](/es/post/anatomia-pipeline-mlops-parte-3/#model-strategies)
- [Los tests: fixtures, mocks y cobertura](/es/post/anatomia-pipeline-mlops-parte-3/#testing)
- [Patrones de producción](/es/post/anatomia-pipeline-mlops-parte-3/#production-patterns)
- [Conclusiones de la serie](/es/post/anatomia-pipeline-mlops-parte-3/#conclusiones)

En la [Parte 4: el chequeo de drift compara el dataset consigo mismo](/es/post/anatomia-pipeline-mlops-parte-4/):

- [Qué compara el chequeo de drift](/es/post/anatomia-pipeline-mlops-parte-4/#drift)
- [El error, segmento por segmento](/es/post/anatomia-pipeline-mlops-parte-4/#segments)
- [Cómo arranca la API sin MLflow](/es/post/anatomia-pipeline-mlops-parte-4/#fallback)

<a name="filosofía"></a>
## Ser ordenado importa más que ser inteligente

El quehacer de un MLOps engineer tiene dos cosas importantes. La primera, y siento que es la que más importa, es ser ordenado. Suena redundante, pero cada cosa debe ir en su lugar. Un notebook con 50 celdas ejecutadas en cualquier orden funciona mientras quien lo escribió lo tenga fresco en la cabeza. Pero cuando ese modelo necesita reentrenarse a las tres de la mañana, porque los datos que llegan ya no se parecen a los del entrenamiento (*data drift*) y saltó una alerta, ¿quién se acuerda del orden correcto de las celdas?

La segunda es que lo que no se prueba no deja de ser un mock o un prototipo. Detrás de las dos, y más allá de los patrones de diseño, hay una idea que intentaré sembrar en este post: un pipeline es un producto que alguien más va a usar, y hacerlo es diseño de software.

Ese software tiene, eso sí, componentes probabilísticos. Para que hoy y dentro de seis meses dé el mismo resultado no basta con guardar el código; hay que saber también con qué datos corrió, con qué configuración y qué modelo salió de ahí.

<a name="estructura"></a>
## Cada paso vive en su propia carpeta

Este es el árbol del proyecto, abreviado ([el completo](https://github.com/carlosjimenez88M/mlops-hand-on-ML-and-pytorch/tree/22f75b5aa8745f2413b020ab8452cf6977b1623a/cap2-end_to_end) está en el repositorio). Si vas a abrir solo unos cuantos archivos, empieza por los que llevan la marca (crítico), que son los que explican la arquitectura:

```
cap2-end_to_end/
├── main.py                            # Orquestador Hydra + MLflow
├── config.yaml                        # Single source of truth
├── src/
│   ├── data/                          # Steps de procesamiento (01-04)
│   │   ├── 01_download_data/
│   │   ├── 02_preprocessing_and_imputation/
│   │   │   └── imputation_analyzer.py # (crítico) Comparación de estrategias
│   │   ├── 03_feature_engineering/
│   │   │   └── feature_engineer.py    # (crítico) KMeans clustering
│   │   └── 04_segregation/            # Train/test split
│   └── model/                         # Steps de modelado (05-07)
│       ├── 05_model_selection/
│       │   └── model_selector.py      # (crítico) GridSearch por modelo
│       ├── 06_sweep/
│       │   ├── main.py                # (crítico) W&B Bayesian optimization
│       │   ├── sweep_config.yaml      # Espacio de búsqueda
│       │   └── best_params.yaml       # Output (generado)
│       └── 07_registration/
│           ├── main.py                # (crítico) Registro en MLflow
│           └── configs/
│               └── model_config.yaml  # Metadata (generado)
├── api/                               # FastAPI REST API (port 8080)
├── streamlit_app/                     # Frontend interactivo (port 8501)
└── tests/                             # Suite de tests
    └── test_all_modules_realistic.py  # (crítico) Steps de datos con casos realistas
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

La API es un proyecto hermano, con su `requirements.txt`, su Dockerfile y sus tests, porque se despliega por su cuenta. No necesita Hydra ni los pasos de entrenamiento. Sí necesita FastAPI, pydantic y todo lo que hace falta para cargar y alimentar el modelo: scikit-learn, pandas y el cliente de MLflow. Así su imagen lleva solo lo que usa al servir, y se publica a su propio ritmo.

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

Esto ya le gana al notebook, porque el orden está escrito en alguna parte. Se queda corto el día que quieres correr un solo paso para depurarlo, cambiar un parámetro sin editar código o averiguar con qué parámetros corrió cada cosa. Aquí la configuración la maneja Hydra, cada paso lo ejecuta MLflow, y [`main.py`](https://github.com/carlosjimenez88M/mlops-hand-on-ML-and-pytorch/blob/22f75b5aa8745f2413b020ab8452cf6977b1623a/cap2-end_to_end/main.py) los une:

```python
# ... validate_environment_variables() y get_steps_to_execute()

def run_step(step_name: str, step_path: Path, entry_point: str, parameters: dict):
    """Ejecuta un step como MLflow project."""
    # ...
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
```

`main.py` no sabe descargar datos ni entrenar modelos. Sabe a quién llamar, en qué orden y con qué parámetros, y todos los parámetros salen de [un mismo archivo](https://github.com/carlosjimenez88M/mlops-hand-on-ML-and-pytorch/blob/22f75b5aa8745f2413b020ab8452cf6977b1623a/cap2-end_to_end/conf/config.yaml):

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

Antes de gastar CPU, `main.py` comprueba que existan las variables de entorno que necesita. Si falta una, dice cuál es y qué debe contener el archivo `.env`. Sin la key de W&B, el mensaje es más o menos este:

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

Para correr solo una parte basta con cambiar `config.yaml` (desde febrero, la copia de `conf/`, que es la que lee Hydra), sin tocar el código ni comentar imports:

```yaml
execute_steps: ["03_feature_engineering", "05_model_selection"]
```

Es cómodo, y este mismo ejemplo tiene una trampa. El paso 05 lee los archivos de train y test que escribe el 04, y el 04 no está en la lista. Las features nuevas del 03 se quedarían esperando mientras el 05 entrena con la división que hubiera quedado de una ejecución anterior. `main.py` corre lo que le pides y no comprueba si falta un paso en medio, así que por ahora eso tienes que recordarlo tú.

<a name="step-02"></a>
## Step 02: la mediana tiene nueve veces el error del imputador iterativo

En California Housing cada fila es un distrito, y a cerca del 1 % le falta `total_bedrooms`, el número de dormitorios. Podrías borrar esas filas y perder los datos. Podrías poner la mediana, que es lo que hace todo el mundo, sin haber mirado cómo se distribuyen los valores. KNN rellena el hueco con los distritos más parecidos, y supone que tienen un número similar de dormitorios. Un `IterativeImputer` supone que el valor se puede predecir a partir de las otras columnas. ¿Cuál es mejor? Se puede medir con el RMSE, un error promedio en el que los fallos grandes pesan más. La mediana tuvo un RMSE de 450,5 dormitorios, la media de 436,7, KNN de 65,5 y el imputador iterativo de 48,8.

Eso no se puede medir en las filas incompletas, porque nadie sabe qué valor tenían. El truco es tomar las que sí están completas, separarlas en dos grupos y esconder el dato en uno de ellos:

```python
housing_numeric = self.df.select_dtypes(include=[np.number])
housing_known = housing_numeric.dropna(subset=[self.target_column])

train_set, val_set = train_test_split(housing_known, test_size=0.2, random_state=42)
val_set_missing = val_set.copy()
val_set_missing[self.target_column] = np.nan
y_val_true = val_set[self.target_column].copy()
```

Después cada imputador intenta reconstruir lo escondido y se compara con la verdad. Es una validación hold-out como la de cualquier modelo, aplicada al preprocesamiento. [Esta clase](https://github.com/carlosjimenez88M/mlops-hand-on-ML-and-pytorch/blob/22f75b5aa8745f2413b020ab8452cf6977b1623a/cap2-end_to_end/src/data/02_preprocessing_and_imputation/imputation_analyzer.py#L266-L350) lo hace con los cuatro métodos y se queda con el que menos se equivoca. Aquí se ve cómo prueba el método que ganó y cómo elige:

```python
# ...
from sklearn.experimental import enable_iterative_imputer  # noqa: F401 (scikit-learn < 1.10)
from sklearn.impute import SimpleImputer, KNNImputer, IterativeImputer
# ...
class ImputationAnalyzer:
    # ...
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
        # ... Devolver un ImputationResult con las predicciones, el RMSE y el imputador ajustado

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
        # ... Imprimir la comparación, ordenada por RMSE
        return self.results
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

![Gráfico de barras del RMSE al reconstruir total_bedrooms: mediana 450,5; media 436,7; KNN 65,5 e imputador iterativo con random forest 48,8, el más bajo](/img/mlops-anatomy/imputation-es.svg)

El error del imputador iterativo es un 89 % menor que el de la mediana y un 25 % menor que el de KNN. La medida es RMSE, y no MAE, porque castiga más los errores grandes, y poner 100 dormitorios donde había 3 deforma el dataset más que muchos errores pequeños.

Esa respuesta vale para la pregunta que se hizo, que era reconstruir una columna. Cuánto mejora con eso la predicción del precio no se midió, y son 207 filas de 20.640. Hay otro detalle que vigilar. El analizador usa todas las columnas numéricas, y una de ellas es `median_house_value`, el precio que el modelo final tiene que predecir. En producción no tendrás ese precio para imputar. Si tu API puede recibir valores faltantes, sácalo de la comparación.

### El paso elige un imputador y no lo guarda

KNN mide distancias, así que una columna que va de 0 a 10.000 domina por completo a otra que va de 0 a 1. Antes de usarlo hay que llevarlas a la misma escala:

```python
# Escalar los datos antes de KNN para evitar overflow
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

Hay un argumento ahí, `handle_unknown="ignore"`, que decide qué pasa con una categoría que el encoder nunca vio. Supón que en el entrenamiento solo aparecieron `["<1H OCEAN", "INLAND", "NEAR BAY"]` y un día llega `"ISLAND"`. Sin ese argumento, el encoder lanza un `ValueError`. Con él, escribe un vector de ceros: se pierde esa información, pero la fila sigue adelante.

### El silhouette elige dos

¿Y cuántos grupos? En enero, [el paso](https://github.com/carlosjimenez88M/mlops-hand-on-ML-and-pytorch/blob/0bb6a74b3654677258193eb41e644587d84e09b0/cap2-end_to_end/src/data/03_feature_engineering/feature_engineer.py#L247-L300) probaba de 2 a 20 y se quedaba con el número que mejor los separaba, según el silhouette score (desde febrero usa otro índice, el de Calinski-Harabasz):

```python
def optimize_n_clusters(
    df: pd.DataFrame,
    min_clusters=2,
    max_clusters=20
) -> Tuple[int, Dict]:
    # ...
    geo_features = df[["latitude", "longitude"]].values

    cluster_range = range(min_clusters, max_clusters + 1)
    # ...
    for n in cluster_range:
        kmeans = KMeans(n_clusters=n, n_init=10, random_state=42)
        labels = kmeans.fit_predict(geo_features)

        silhouette_scores.append(silhouette_score(geo_features, labels))
        davies_bouldin_scores.append(davies_bouldin_score(geo_features, labels))
        inertias.append(kmeans.inertia_)

    # Seleccionar K con mejor silhouette
    optimal_n = cluster_range[np.argmax(silhouette_scores)]
    # ...
    return optimal_n, metrics
```

Esa función solo elige K. Las curvas las dibuja otra, y el script llama a las dos. Sus dos últimas líneas guardan el pipeline ajustado, y eso el repositorio no lo hace:

```python
# En main.py del Step 03
# ...
# Descargar datos desde GCS
df = download_from_gcs(bucket, "data/02-processed/housing_processed.parquet")

# Optimizar K
optimal_k, metrics = optimize_n_clusters(df, min_clusters=2, max_clusters=20)

print(f"Optimal K: {optimal_k}")
print(f"   Silhouette: {metrics['best_silhouette']:.4f}")

# Crear plots
plots = create_optimization_plots(metrics)
# ... Registrar K, el silhouette y las gráficas en W&B

# Crear pipeline con K óptimo
preprocessing_pipeline = create_preprocessing_pipeline(n_clusters=optimal_k)

# Fit pipeline
target_column = "median_house_value"
y = df[target_column]
X = df.drop(columns=[target_column])

preprocessing_pipeline.fit(X, y)

# Transform data
X_transformed = preprocessing_pipeline.transform(X)
# ... Rearmar la tabla como df_transformed y devolverle el precio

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

![Silhouette score para K de 2 a 20: máximo en K=2 con 0,756, baja a 0,483 en K=8 y se mantiene entre 0,46 y 0,52 desde ahí](/img/mlops-anatomy/silhouette-es.svg)

El silhouette va de −1 a 1. Cerca de 1 los grupos están bien separados, en 0 se solapan y por debajo hay puntos más cercanos a otro grupo que al suyo. K=2 sacó 0,7562 y K=3, que quedó segundo, 0,6472. El índice de Davies-Bouldin, que el código calcula pero no usa para decidir, compara la dispersión dentro de los grupos con la separación entre ellos. Cuanto más bajo, mejor, y también prefiere K=2 (0,3267). Es mejor respuesta que «usé K=10 porque leí que 10 clusters es bueno».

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

La curva es casi plana. El mejor K es 15, con 17,75 %, y el peor es justo el que eligió el silhouette, 2, con 17,93 %. K=15 gana en los cinco folds, pero por poco: el modelo con K=2 va por sí solo de 17,39 % a 18,53 % según la quinta parte de los datos con la que se pruebe. El silhouette respondía otra pregunta, qué tan separados están los grupos. Todos los modelos llevan la etiqueta del cluster, así que la prueba no dice si estarían mejor sin ella. (Estas cifras no se comparan con las del Step 06, donde cambian los hiperparámetros, la imputación y la forma de evaluar.)

El pipeline prefirió la búsqueda rápida, y para este modelo da casi lo mismo. Con un dataset más complejo, corre la validación cruzada completa antes de decidir.

### El preprocesamiento también se ajusta, y aquí no se guarda

Las medianas, las medias del scaler y los centros de KMeans salieron de los datos, igual que los árboles del modelo. Quien reciba solo el modelo no sabrá qué features espera, en qué orden ni con qué transformaciones, así que hay que guardar también esto:

```python
joblib.dump(preprocessing_pipeline, "artifacts/preprocessing_pipeline.pkl")
```

En el repositorio de febrero, ese paso falta. El Step 03 sube los datos transformados, pero no el pipeline ajustado, y el Step 07 registra solo el modelo. La API reconstruye el preprocesamiento por su cuenta, y no coincide. La [Parte 3](/es/post/anatomia-pipeline-mlops-parte-3/#production-patterns) mide lo que eso cuesta y muestra cómo corregirlo.

Hay además un problema de orden, esta vez entre pasos. `preprocessing_pipeline.fit(X, y)` ve todas las filas, y la división entre train y test llega después, en el Step 04. El precio no entra al scaler ni a KMeans, pero las filas de test sí influyen en sus medias y en sus centros. Lo estricto es dividir primero, ajustar con train y a test solo transformarlo.

Esa división deja 80 % de las filas para entrenar (16.512) y 20 % para test (4.128), y el paso dibuja las dos distribuciones para detectar un reparto malo. La captura es de una ejecución corta de validación, con pocas filas, y de ahí que las barras se vean tan dispersas:

{{< figure class="wide" src="/mlops/img/imputation.png" alt="Histogramas de train y test superpuestos para seis variables, entre ellas median_house_value, median_income y total_rooms, de un run con pocas filas" caption="Filas de entrenamiento en morado y de test en naranja, en una ejecución con pocas filas." >}}

<a name="step-06"></a>
## Step 06: ganó gradient boosting y se registró un random forest

Es fácil entrenar un random forest en un notebook y ajustar algunos hiperparámetros hasta que el R² se ve «bien». Tres meses después alguien pregunta «¿por qué random forest y no XGBoost?», y eso no quedó escrito en ninguna celda.

Este pipeline parte esa decisión en dos. El Step 05 compara cinco algoritmos con GridSearch y validación cruzada de 5 folds. El Step 06 ajusta uno solo, a fondo, con una búsqueda bayesiana (un *sweep*) configurada para 60 ejecuciones. Hacer lo segundo con los cinco pediría un tiempo y un cómputo que no hay. W&B guarda también lo que gastó cada fase. En este run del Step 05, de unos 25 minutos, la GPU estuvo casi inactiva:

{{< figure class="wide" src="/mlops/img/hardware1.png" alt="Panel de sistema de W&B para un run de selección de modelos de unos 25 minutos, con la GPU casi inactiva, potencia del sistema entre unos 50 y 230 W y tráfico de red creciente" caption="Panel de sistema de W&B durante el Step 05. El uso de la GPU está abajo a la izquierda." >}}

### El sweep de enero no leyó al ganador

En [la comparación guardada en el repositorio](https://github.com/carlosjimenez88M/mlops-hand-on-ML-and-pytorch/blob/22f75b5aa8745f2413b020ab8452cf6977b1623a/cap2-end_to_end/src/model/05_model_selection/best_model_summary.yaml), el Step 05 eligió gradient boosting, con un MAPE de 16,98 %, un RMSE de 46.096,55 dólares y un R² de 0,8378. Ese archivo es del 18 de febrero. De enero queda un ganador en el bucket, también gradient boosting, sin su error:

{{< figure class="wide" src="/img/mlops-anatomy/bucket-winner.png" alt="Bucket de Google Cloud Storage, carpeta models/05-selection, con un solo archivo: gradientboosting_best.pkl, 313,8 KB, 13 de enero de 2026" caption="El ganador que dejó enero en el bucket, guardado el día 13 a las 10:28 de la noche." >}}

No es el modelo del 16,98 %. Con 313,8 KB es demasiado pequeño: un gradient boosting con la configuración del ganador de febrero, que tiene 200 árboles, ocupa unos 2,8 MB sin comprimir al reentrenarlo con los mismos datos (y un scikit-learn más nuevo que el del proyecto). Se guardó a las 10:28 de esa noche, horas después del commit con el random forest registrado, y probablemente viene de una ejecución de prueba: un commit de esa misma noche describe un modo de prueba con 100 filas.

El sweep de enero tampoco lo habría leído. Su código llamaba directamente al random forest, y un random forest fue lo que llegó al registro, con un MAPE de 20,40 %. El repositorio no guarda el motivo.

Los 3,4 puntos entre esas dos cifras no son la distancia entre los dos algoritmos. En la corrida de diciembre, con los mismos datos y el mismo reparto, el random forest de la comparación del Step 05 obtuvo 17,59 % ([la tabla está en la Parte 2](/es/post/anatomia-pipeline-mlops-parte-2/#model-choice)). Al sweep de enero le fue peor que a esa búsqueda más simple. Una de las cosas que cambian es que el sweep solo dejaba mirar 3 de las 14 features en cada división, y la comparación dejaba mirarlas todas. Cuánto de la diferencia viene de ahí no se midió.

En febrero, el Step 05 empezó a escribir al ganador en `best_model_summary.yaml`, y `main.py` lo lee de ahí y se lo pasa al Step 06. El siguiente sweep, ya con gradient boosting, llegó a 16,55 %.

La serie sigue al random forest porque es el que se registró en enero, y no porque sea el mejor.

### Sesenta intentos entre más de cuatro millones

Para el random forest, el sweep busca en este espacio, definido en [`sweep_config.yaml`](https://github.com/carlosjimenez88M/mlops-hand-on-ML-and-pytorch/blob/22f75b5aa8745f2413b020ab8452cf6977b1623a/cap2-end_to_end/src/model/06_sweep/sweep_config.yaml):

```yaml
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
# ...
```

Son 451 × 26 × 19 × 10 × 2 = 4.455.880 combinaciones. Una grid search con apenas 5 valores para cada uno de los cuatro hiperparámetros numéricos, y 2 para `max_features`, ya pediría 5 × 5 × 5 × 5 × 2 = 1.250. Una búsqueda aleatoria prueba las que le pidas, pero no aprende de las anteriores. La bayesiana construye un modelo probabilístico del error y lo usa para decidir el siguiente intento, de modo que, si los árboles profundos vienen dando menos error, explora más por ahí. Con 60 intentos para todo ese espacio, importa que cada uno aprenda de los anteriores.

El error que minimiza es el wMAPE. El MAPE a secas castiga más los errores en las casas baratas. Si una casa vale 50.000 dólares y predices 60.000, el error es del 20 %. Si vale 500.000 y predices 510.000, es del 2 %, aunque en las dos te equivocaste por 10.000 dólares. El wMAPE pondera por el valor real y se inclina menos hacia los precios bajos. (En este dataset los precios van de unos 15.000 a 500.000 dólares, así que no hay casas de valor cero, que es donde el MAPE deja de funcionar.) El sweep guardado, `f73ao31m`, es anterior a ese cambio: minimizó el `mape`, y el archivo que dejó ese día no trae el wMAPE. Por eso aquí comparo los modelos por su MAPE.

Esta es la parte central del [paso](https://github.com/carlosjimenez88M/mlops-hand-on-ML-and-pytorch/blob/b9efc01caefe98fe0bdcc14fb4b290338c50ad52/cap2-end_to_end/src/model/06_sweep/main.py), en su versión de enero. Fíjate en dos cosas: `_data_cache`, que deja los datos en una variable global, y la llamada a `train_random_forest`, que no le pregunta a nadie qué modelo ganó:

```python
# Module-level data cache (cargado una vez, reusado en todos los runs)
_data_cache = {
    "X_train": None,
    "X_test": None,
    "y_train": None,
    "y_test": None,
    "feature_names": None
}

def train():
    # ...
    run = wandb.init()
    config = wandb.config
    # ...
    try:
        # ... Armar params con los valores de config y random_state=42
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
        # ...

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
    # ...
    # Cargar datos UNA VEZ en module-level cache
    # ...
    _data_cache["X_train"] = X_train
    # ... Lo mismo con el resto; después, leer sweep_config del YAML

    # Initialize sweep
    sweep_id = wandb.sweep(
        sweep=sweep_config,
        project=args.wandb_project
    )
    # ...
    wandb.agent(
        sweep_id,
        function=train,
        count=args.sweep_count,
        project=args.wandb_project
    )
    # ... Guardar el ID, los parámetros y las métricas del mejor run en best_params.yaml
```

Las variables globales suelen ser código sucio, y aquí son la decisión correcta. `wandb.agent()` llama a `train()` sin argumentos, una vez por run. Sin esa caché, cada run volvería a descargar los datos de GCS: segundos perdidos con unas 20.000 filas, minutos u horas con un dataset más grande. La alternativa limpia es envolver la función con un closure o con `functools.partial`. La caché, por su parte, solo vive mientras dura el proceso del sweep.

W&B puede dibujar así los runs de un proyecto. Cada línea es un run, y el color es su RMSE:

{{< figure class="wide" src="/img/mlops-anatomy/wandb-parallel-coordinates.png" alt="Coordenadas paralelas de W&B con runs de random forest: max_depth, min_samples_leaf, max_features, MAE entre unos 33.000 y 43.000 y RMSE entre unos 50.000 y 74.000. Los errores más bajos salen de hojas de 1" caption="Runs de random forest del proyecto, en W&B. El repositorio no registra a qué sweep pertenecen." >}}

El run que se registró no está en esta gráfica. Tiene hojas de al menos 9 distritos y un MAE de 36.119, y aquí las líneas que salen del 9 terminan cerca de 42.900. También se ven random forests con un RMSE cercano a 50.000, más bajo que los 53.277 del modelo registrado. Salen de hojas de 1.

### Hyperband no tuvo nada que detener

La configuración también pide detener temprano los runs malos, en el bloque `early_terminate`. Hyperband compara los runs a mitad de camino y corta los que se quedan atrás. Para eso tiene que verlos a mitad de camino, porque `min_iter` y `eta` cuentan los logs dentro de un run, y `train()` llama a `wandb.log()` con la métrica una sola vez, al final. Cuando Hyperband ve el primer valor, el run ya terminó. Para que ahorre algo habría que entrenar por etapas, por ejemplo con un random forest que agregue árboles con `warm_start=True`, y registrar la métrica después de cada una. Con este código, cada run se entrena completo.

### Casi dos tercios de las predicciones fallan por más del 10 %

Este es [el archivo que guardó el sweep](https://github.com/carlosjimenez88M/mlops-hand-on-ML-and-pytorch/blob/0bb6a74b3654677258193eb41e644587d84e09b0/cap2-end_to_end/src/model/06_sweep/best_params.yaml):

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

En promedio, la predicción se aleja un 20,4 % del precio real, y hay errores mucho mayores. Solo el 36,2 % queda a menos de un 10 %. El RMSE es de 53.277,02 dólares, y el R² de 0,78 quiere decir que el modelo explica el 78 % de la varianza de los precios. El mejor run usó hojas bastante grandes (`min_samples_leaf=9`), que limitan el overfitting. `max_features=log2`, en cambio, no decide nada: con 14 features, `log2` y `sqrt` evalúan 3 en cada división.

Todas esas métricas son algo optimistas. El sweep eligió la configuración mirando el test, y las cifras salen de ese mismo test. Con el 16,55 % de febrero pasa lo mismo. Para una estimación limpia, saca de train un conjunto de validación para el sweep y usa test una sola vez, al final.

El random forest calcula además, sin costo extra, cuánto pesó cada feature. El paso registra diez, y la gráfica muestra las catorce del modelo registrado:

![Importancia de las features del random forest registrado: median_income 0,4083; INLAND 0,1498; longitude 0,1284; latitude 0,1088 y, casi al final, cluster_label 0,0048 e ISLAND 0,0000](/img/mlops-anatomy/importance-es.svg)

Los nombres en mayúsculas son los valores de `ocean_proximity`, cada uno en su columna.

`median_income` tiene una importancia de 0,4083. Le siguen `ocean_proximity_INLAND` (0,1498), `longitude` (0,1284) y `latitude` (0,1088). Y `cluster_label`, la feature en la que tanto trabajamos en el Step 03, se queda en 0,0048, penúltima de 14. Los árboles ya tenían las coordenadas y podían partir el mapa por su cuenta.

Con todo esto, a quien pregunte por qué `n_estimators=128`, y no el 100 que scikit-learn trae por defecto, se le puede pasar el enlace al [sweep f73ao31m](https://wandb.ai/danieljimenez88m-carlosdanieljimenez-com/housing-mlops-gcp/sweeps/f73ao31m) en W&B.

<a name="step-07"></a>
## Step 07: el registro contesta lo que un pickle no puede

La tentación, al llegar aquí, es esta:

```python
import joblib
joblib.dump(model, "best_model.pkl")
```

Funciona hasta que alguien pregunta con qué datos se entrenó ese modelo, qué métricas logró o cómo se vuelve a la versión anterior. Entonces abres la carpeta y encuentras `model_v3_final_FINAL_2.pkl`. El Model Registry de MLflow guarda el modelo junto con esas respuestas. El [Step 07](https://github.com/carlosjimenez88M/mlops-hand-on-ML-and-pytorch/blob/22f75b5aa8745f2413b020ab8452cf6977b1623a/cap2-end_to_end/src/model/07_registration/main.py#L73-L188) guarda el modelo en el run, registra el nombre si todavía no existe, crea una versión y le asigna un alias:

```python
client = MlflowClient()
run_id = mlflow.active_run().info.run_id
model_uri = f"runs:/{run_id}/model"

# Log model to MLflow
mlflow.sklearn.log_model(model, "model")
# ... Registrar el nombre, si es nuevo
# Create model version
model_version = client.create_model_version(
    name=model_name,
    source=model_uri,
    run_id=run_id
)
# ...
# Apuntar el alias a esta versión
deployment_alias = model_stage.strip().lower()  # "Staging" → "staging"
client.set_registered_model_alias(
    name=model_name,
    alias=deployment_alias,
    version=model_version.version
)
```

### Un nombre que se mueve de una versión a otra

Un artefacto suelto vive dentro de un run, y para cargarlo necesitas el `run_id`: `runs:/<run_id>/model`. Un modelo registrado tiene nombre, versiones numeradas y alias que apuntan a una de ellas.

En producción, la API carga `models:/housing_price_model@production`. Cuando registras una versión nueva, le mueves el alias, y la API la toma la próxima vez que carga el modelo, en un reinicio o un redeploy. El código no cambia, pero alguien tiene que reiniciarlo. El rollback es lo mismo en sentido contrario: el alias vuelve de la v3 a la v2 y se reinicia la API.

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

`tag.algorithm = 'RandomForest'` funciona si etiquetaste siempre de la misma manera. Pero los tags son texto, así que no puedes pedirles los modelos con un MAPE menor que 20 %. Para eso se buscan los runs por métrica, con `mlflow.search_runs(filter_string="metrics.mape < 20")`.

### Los YAML dejan ver en git qué cambió

El mismo resumen va a un archivo que se registra en MLflow y también se guarda en el repositorio, en `configs/model_config.yaml`. Estos son los campos principales del de enero, que quedó en la carpeta del Step 07 y trae además el ID del run y la lista de las 14 columnas. El de la raíz del proyecto ya describe el gradient boosting de febrero:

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

Cualquiera que lea el repositorio, o un servicio sin acceso a MLflow, puede saber por él qué modelo se registró y qué features espera. La API de febrero no lo aprovecha: tiene las 14 columnas escritas a mano en su preprocesador, cuando podría leerlas de ahí.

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

El recorrido completo, desde la selección hasta el registro, son tres pasos. Para correrlos, pídeselos a `main.py`, que pone los argumentos, le pasa el ganador al Step 06 y le da al Step 07, en `--best_params_path`, la ruta del `best_params.yaml` del 06: `python main.py main.execute_steps='["05_model_selection","06_sweep","07_registration"]'`.

La versión queda registrada con el alias `staging`. Promoverla es un paso aparte. El repositorio tiene `scripts/promote_model.py`, que puede exigir antes unas métricas mínimas (la Parte 2 comenta sus límites), y también puedes mover el alias desde la interfaz o con el cliente:

```python
from mlflow.tracking import MlflowClient

MlflowClient().set_registered_model_alias(
    name="housing_price_model",
    alias="production",
    version="3",
)
```

## El orden quedó escrito; el motivo, no {#que-cada-paso-lea-lo-que-decidió-el-anterior}

A las tres de la mañana ya nadie tiene que acordarse del orden de las celdas, porque está en `main.py`. Este pipeline tenía lo que pedí al principio, cada cosa en su lugar. La comparación dejó a su ganador en el bucket, y el registro conservó el modelo con sus parámetros y la búsqueda de la que salió. Aun así, en enero se registró un random forest sin que nadie preguntara qué algoritmo había ganado. Ningún paso comparaba un registro con el otro, y eso el orden no lo suple.

Comparar dejó ver otros dos resultados que ningún paso había señalado. El número de clusters que eligió el silhouette, 2, fue el peor de los diecinueve para el modelo, aunque por menos de dos décimas de punto. Y con el random forest, a la búsqueda bayesiana de enero le fue peor que a la de la comparación de diciembre, que era más simple: 20,40 % contra 17,59 %.

En febrero, `main.py` empezó a leer al ganador, y el siguiente sweep llegó a 16,55 %. Ese relevo sigue siendo frágil. Si el Step 06 no puede leer el archivo del 05, vuelve al random forest de `config.yaml`, y solo lo avisa una línea en la consola. Un ganador viejo, además, se lee igual que uno nuevo. El otro relevo todavía faltaba en esa versión: los Steps 02 y 03 ajustan un imputador y un preprocesamiento y no los guardan, así que la API reconstruye el preprocesamiento por su cuenta, con las 14 columnas copiadas a mano.

El repositorio sigue sin poder decir por qué enero se quedó con el random forest. Está bien llevarle la contraria a un paso, siempre que el motivo quede escrito al lado.

La [Parte 2: el último eslabón entre un precio y sus datos no coincidía](/es/post/anatomia-pipeline-mlops-parte-2/) parte de una respuesta de la API y vuelve hasta el modelo, la búsqueda y los datos. Los demás ensayos están en [la lista completa](/es/post/).

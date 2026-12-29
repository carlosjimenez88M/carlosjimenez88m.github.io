---
author: Carlos Daniel Jiménez
date: 2024-11-21
title: "Artefactos y pipelines en MLOps con MLflow Projects"
description: "Una introducción a los artefactos, el archivo MLproject y la forma en que se conectan los pasos de un pipeline de ML."
categories: ["MLOps"]
tags: ["mlflow", "artifacts", "pipeline", "mlproject", "argparse"]
series:
  - mlops
---
## Artefactos y pipelines en MLOps con MLflow Projects

En MLOps, la mayor parte del trabajo se concentra en la **etapa de inferencia**, en concreto en el desarrollo de microservicios. Sin embargo, el panorama completo va más allá: incluye desde las prácticas de programación hasta el uso de recursos, y todo eso hay que evaluarlo. Ahí es donde el rol de **Machine Learning DevOps Engineer** se vuelve crucial. En este post quiero hablar de ese perfil desde la perspectiva del diseño de un modelo.

Por lo general, en Data Science un pipeline se presenta así:

 

![Pipeline de ML: desde obtener y limpiar los datos hasta las comprobaciones de datos, la división en train y test, el entrenamiento, la prueba y el model registry](/img/legacy/artifacts-pipeline.png)

Para que este proceso sea reproducible tenemos que hablar de **artefactos**, que son en esencia «contratos» definidos por código. Por ejemplo, si tenemos un proceso ETL, el artefacto podría ser una nueva base de datos. Los artefactos nos ayudan a mantener un proceso organizado, modular y secuencial dentro de los pipelines. Además, simplifican los experimentos y el reentrenamiento de modelos, porque nos permiten definir reglas de entrenamiento para situaciones como nuevas versiones de los datos o un data drift significativo.

Aunque esto formaliza las prácticas de programación que implementan los científicos de datos, es, de hecho, una buena práctica, parecida a incluir pruebas unitarias para cada función o clase de nuestro código.

![Componentes y los artefactos que producen: dataset crudo, dataset v1 y dataset limpio](/img/legacy/artifacts.png)

El diagrama anterior ilustra el flujo de creación de un artefacto mediante contratos. Ahora bien, ¿de dónde salen esos contratos? Aquí entra en juego **MLflow**, y en concreto `MLproject`. Un `MLproject` funciona como un manifiesto de promesas hechas por el código o los componentes, a partir de condiciones predefinidas. La ventaja de usar un manifiesto así es que garantiza que cada artefacto sea **independiente y reproducible**. Su estructura básica incluye:

- **name**: el nombre del manifiesto.
- **conda_env**: el entorno de Conda que permite instalar los paquetes o librerías que requiere el contrato del componente.
- **entry_points**: define los pasos necesarios para ejecutar el pipeline.

Hasta aquí hemos definido dos componentes para desarrollar un artefacto: el `conda.yaml` y el `MLproject`. Ahora hablemos del código en sí, lo que nos lleva a las funciones de **argparse**.

---

Antes trabajábamos con código inmutable, muchas veces derivado de notebooks o scripts experimentales. Pero a medida que el versionado de datos se hizo más frecuente, fue necesario introducir flexibilidad en el manejo de parámetros. Ahí ganó importancia **argparse**. Veamos un ejemplo con el dataset Iris:

```python
#====================#
# ---- Libraries ----#
#====================#

import argparse
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

#=========================#
# ---- Main Function ---- #
#=========================#

def main(args):
    iris = load_iris()
    X, y = iris.data, iris.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.random_seed
    )

    model = LogisticRegression(max_iter=args.max_iter, 
                                random_state=args.random_seed)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    print(f"Model Accuracy: {accuracy:.2f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=iris.target_names))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a Logistic Regression model on the Iris dataset.")
    parser.add_argument("--test_size", type=float, default=0.2, help="Proportion of data to use for testing (default: 0.2)")
    parser.add_argument("--random_seed", type=int, default=42, help="Random seed for reproducibility (default: 42)")
    parser.add_argument("--max_iter", type=int, default=200, help="Maximum number of iterations for Logistic Regression (default: 200)")

    args = parser.parse_args()
    
    main(args)

```

---

### **Taxonomía del código**
1. Se define una función `main`.
2. Esta función acepta parámetros que se pueden modificar desde la línea de comandos o, como veremos más abajo, desde el `MLproject`.
3. Se inicializa un **parser de argumentos** (`parser`) para definir los parámetros y sus condiciones.
4. El comando `args = parser.parse_args()` sella estos contratos.
5. La función se ejecuta con las condiciones establecidas.

---

### **Manifiesto para este ejemplo**

Guarda el código como `train_iris.py` y, en la misma carpeta, crea el `MLproject`:

```yaml
name: iris-classifier

conda_env: conda.yaml

entry_points:
  main:
    parameters:
      test_size:
        type: float
        default: 0.2
        description: proportion split into general dataset
      random_seed:
        type: int
        default: 42
      max_iter:
        type: int
        default: 200
    command: >-
      python train_iris.py
      --test_size {test_size}
      --random_seed {random_seed}
      --max_iter {max_iter}
```

El entry point se llama `main` porque es el que busca `mlflow run .` cuando no nombras otro. Y `>-` ya une las líneas del comando en una sola, así que no necesitan barras invertidas, solo la misma indentación.

El tercer archivo es el `conda.yaml`:

```yaml
name: iris-classifier
channels:
  - conda-forge
dependencies:
  - python=3.12
  - scikit-learn
  - pip
  - pip:
      - mlflow
```

Este manifiesto define cómo se pasan los parámetros al código y cuáles son sus valores por defecto. Para ejecutar este componente, correrías:

```bash
mlflow run . -P test_size=0.3 -P max_iter=300
```

MLflow crea el entorno de Conda la primera vez. Si ya tienes los paquetes instalados, agrega `--env-manager local` para usar tu entorno actual. El comando que ejecuta por debajo es el mismo que podrías escribir a mano:

```bash
python train_iris.py --test_size 0.3 --random_seed 42 --max_iter 300
```

Y esto es lo que imprime el script:

```
Model Accuracy: 1.00

Classification Report:
              precision    recall  f1-score   support

      setosa       1.00      1.00      1.00        19
  versicolor       1.00      1.00      1.00        13
   virginica       1.00      1.00      1.00        13

    accuracy                           1.00        45
   macro avg       1.00      1.00      1.00        45
weighted avg       1.00      1.00      1.00        45
```

Con el `test_size` por defecto de 0,2, la accuracy también es de 1,00. Iris es un dataset pequeño y fácil (aquí el conjunto de prueba tiene 45 flores), así que lee esa cifra como una señal de que el componente funciona, no como prueba de un modelo perfecto.

---

### **Orquestación**

La idea de un pipeline no es ejecutar estos comandos a mano. En su lugar, debería bastar un solo comando (por ejemplo, `mlflow run .`). Para lograrlo hay que orquestar el proceso. Consideremos un ejemplo de pipeline con un componente de GitOps (simple, por ahora). Imagina que descargamos un dataset. Tendremos una carpeta con tres archivos: `MLproject`, `conda.yaml` y `main.py`.

#### **Script principal**
El archivo `main.py` descarga el dataset y lo registra como artefacto.

```python
#!/usr/bin/env python
'''
End-to-End Machine Learning Project
Step: Download Dataset
2024-11-21
'''

#=====================#
# ---- Libraries ---- #
#=====================#

import argparse
import logging
import pathlib
import tarfile
import urllib.request

import pandas as pd
import wandb

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

#=====================#
# ---- Functions ---- #
#=====================#

def load_housing_data(args):
    """
    Downloads the housing dataset, extracts it, registers it with W&B,
    and returns the loaded dataset as a pandas DataFrame.
    """
    data_dir = pathlib.Path("datasets")
    data_dir.mkdir(exist_ok=True)
    tarball_path = data_dir / "housing.tgz"

    urllib.request.urlretrieve(args.file_url, tarball_path)
    with tarfile.open(tarball_path) as tarball:
        tarball.extractall(path=data_dir, filter="data")

    csv_path = next(data_dir.rglob("housing.csv"))
    housing = pd.read_csv(csv_path)
    logger.info("Dataset loaded: %d rows, %d columns", *housing.shape)

    with wandb.init(project="housing", job_type="download_data") as run:
        artifact = wandb.Artifact(
            name=args.artifact_name,
            type=args.artifact_type,
            description=args.artifact_description,
        )
        artifact.add_file(str(csv_path))
        run.log_artifact(artifact)
        logger.info("Artifact logged: %s", args.artifact_name)

    return housing

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download the housing dataset and register it as an artifact.")
    parser.add_argument("--file_url", type=str, required=True, help="URL of the file to download")
    parser.add_argument("--artifact_name", type=str, required=True, help="Name of the artifact")
    parser.add_argument("--artifact_type", type=str, default="raw_data", help="Type of the artifact")
    parser.add_argument("--artifact_description", type=str, required=True, help="Description of the artifact")

    load_housing_data(parser.parse_args())
```

#### **Manifiesto**
```yaml
name: download_data
conda_env: conda.yaml

entry_points:
  main:
    parameters:
      file_url:
        description: URL of the file to download
        type: string
      artifact_name:
        description: Name of the artifact
        type: string
      artifact_type:
        description: Data to train the model
        type: string
        default: raw_data
      artifact_description:
        description: Artifact to train the model
        type: string
    command: >-
      python main.py
      --file_url {file_url}
      --artifact_name {artifact_name}
      --artifact_type {artifact_type}
      --artifact_description {artifact_description}
```

El `conda.yaml` es como el anterior, con `pandas` en lugar de `scikit-learn` y `wandb` junto a `mlflow` en la lista de `pip`.

---

Los parámetros que no tienen valor por defecto hay que pasarlos al ejecutarlo:

```bash
mlflow run . \
  -P file_url=https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.tgz \
  -P artifact_name=housing_raw \
  -P artifact_description="California housing, raw"
```

Con eso, el dataset se descarga y queda registrado como el primer artefacto del proyecto. W&B necesita una cuenta para subirlo; si solo quieres probar el componente, pon `WANDB_MODE=offline` antes del comando y el run se queda en tu computadora. Entre los mensajes de MLflow y W&B, el script imprime:

```
INFO: Dataset loaded: 20640 rows, 10 columns
INFO: Artifact logged: housing_raw
```

Para ver cómo crece esto hasta convertirse en un pipeline completo, con varios pasos encadenados, continúa con [Anatomía de un Pipeline MLOps, Parte 1](/es/post/anatomia-pipeline-mlops-parte-1/).

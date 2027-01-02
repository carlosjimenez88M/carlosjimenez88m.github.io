---
author: Carlos Daniel Jiménez
date: 2024-11-21
lastmod: 2027-01-01
title: "Un artefacto es un contrato entre dos pasos"
description: "Una introducción a los artefactos, el archivo MLproject y la forma en que se conectan los pasos de un pipeline de ML."
categories: ["MLOps"]
tags: ["mlflow", "artifacts", "pipeline", "mlproject", "argparse"]
series:
  - mlops
images: ["/img/social/mlflow-projects.png"]
socialImageAlt: "Un artefacto es un contrato entre dos pasos"
readerGuide:
  summary: "Una introducción de 2024 que todavía sirve como primer ejercicio: un script, sus parámetros y el archivo que le dice a MLflow cómo ejecutarlo."
  scope: "Una introducción de noviembre de 2024, con las salidas corridas de nuevo en diciembre de 2026. Todavía sirve para escribir tu primer `MLproject` y ver qué le promete un paso al siguiente. Iris es un dataset de práctica, así que la accuracy no dice nada de un problema real. Para un pipeline completo, ve a la [serie](/es/post/anatomia-pipeline-mlops-parte-1/)."
---

El script de este post entrena un clasificador con el dataset Iris y acierta las 45 flores de prueba. Para repetir esa corrida tal cual hay que saber tres números: qué fracción de los datos se apartó para probar, con qué semilla se repartieron y cuántas iteraciones se le permitieron al modelo. También hay que saber con qué librerías corrió. ¿Dónde queda escrito todo eso?

En MLOps, el trabajo de llevar modelos a producción, buena parte de la atención va a la inferencia: servir el modelo, casi siempre desde un microservicio. Pero un **Machine Learning DevOps Engineer** también se ocupa de cómo se programa y de cómo se usan los recursos. Aquí quiero mirar ese oficio desde el diseño de un modelo, donde cada paso le promete algo al siguiente.

## Un artefacto es un contrato entre dos pasos

En Data Science, un pipeline suele dibujarse así:

{{< figure class="wide" link="/img/artifacts-designs/es/pipeline-contracts.svg" src="/img/artifacts-designs/es/pipeline-contracts.svg" alt="Seis pasos con el artefacto que deja cada uno: descargar deja datos crudos; limpiar, datos limpios; comprobar y dividir, train y test; entrenar, un modelo; evaluar, métricas; registrar, una versión en el model registry. El test va directo a la evaluación" caption="El test sale en el tercer paso y nadie lo toca hasta el quinto. Esa espera también es parte del contrato." >}}

Las cajas redondeadas hacen algo; las rectangulares son lo que queda hecho. Eso que queda son los **artefactos**, en esencia contratos definidos por código. En un proceso ETL (extraer, transformar y cargar datos), por ejemplo, el artefacto podría ser una base de datos nueva: el paso que la produce se compromete a entregarla, y el que viene después trabaja a partir de ella. El segundo diagrama abre el paso de limpiar y muestra que por dentro también hay pasos y artefactos:

{{< figure class="wide" link="/img/artifacts-designs/es/cleaning-contracts.svg" src="/img/artifacts-designs/es/cleaning-contracts.svg" alt="Tres pasos y sus artefactos: descargar deja el dataset crudo, quitar caracteres especiales deja el dataset v1 y quitar duplicados deja el dataset limpio" >}}

Entre quitar los caracteres especiales y quitar los duplicados hay un dataset v1, con nombre propio. Si mañana cambia la forma de limpiar los caracteres, el segundo componente sigue esperando lo mismo. Con esos acuerdos el pipeline se mantiene modular, y se hace más fácil experimentar y reentrenar, porque puedes fijar de antemano qué reglas de entrenamiento valen cuando llega una versión nueva de los datos o cuando los datos cambiaron tanto que ya no se parecen a los que vio el modelo (*data drift*).

Es trabajo extra, como el de escribir pruebas unitarias.

## `parse_args()` sella el contrato

Antes trabajábamos con scripts que llevaban los valores escritos adentro, muchas veces sacados de un notebook o de un experimento. Cuando los datos empezaron a tener versiones, el mismo script tenía que correr con cada una, con otros parámetros y sin reescribirlo, y para eso sirve **argparse**. Este script, que puedes guardar como `train_iris.py`, declara los suyos al final:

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

Cada `add_argument` es una cláusula: da el nombre del parámetro, el tipo que acepta y el valor que rige si nadie dice otra cosa. La línea `args = parser.parse_args()` sella el contrato. En ese momento se leen los valores que llegaron por la línea de comandos, y si uno no cumple, por ejemplo una palabra donde iba un número, el script se detiene antes de entrenar. Con el contrato sellado, `main` trabaja con las condiciones acordadas.

## El manifiesto le dice a MLflow lo que promete el script

Hasta aquí el contrato vive dentro del script. Con `python train_iris.py --help` puedes leer sus condiciones, pero **MLflow** no las conoce. El `MLproject` se las entrega: es un manifiesto de las promesas que hace el código, en un archivo que MLflow sabe leer. Va en la misma carpeta:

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

`name` es el nombre del proyecto, `conda_env` señala el entorno que necesita el componente y `entry_points` define qué se puede ejecutar y con qué parámetros. El entry point se llama `main` porque es el que busca `mlflow run .` cuando no nombras otro. `command` le entrega los parámetros al script, y `>-` ya une esas líneas en una sola, así que no necesitan barras invertidas, solo la misma indentación.

Las cláusulas son las mismas del script, con los mismos valores por defecto. Como están escritas en dos sitios, si cambias una tienes que cambiar la otra.

El tercer archivo, `conda.yaml`, dice en qué entorno valen las promesas:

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

Aquí queda una cláusula abierta. El archivo pide Python 3.12, pero no dice qué versiones de `scikit-learn` y `mlflow`, así que un entorno creado dentro de un año puede traer otras. Para empezar basta. Si necesitas repetir una corrida exactamente, guarda la lista completa de versiones que se instalaron.

## Una accuracy de 1,00 solo dice que el componente corrió

Con los tres archivos en la carpeta, el componente se ejecuta con un comando:

```bash
mlflow run . -P test_size=0.3 -P max_iter=300
```

La primera vez, MLflow crea el entorno de Conda. Si ya tienes los paquetes instalados, agrega `--env-manager local` para usar tu entorno actual. Por debajo ejecuta lo mismo que podrías escribir a mano:

```bash
python train_iris.py --test_size 0.3 --random_seed 42 --max_iter 300
```

El 42 no lo escribiste tú: es la semilla que prometía el manifiesto. El script imprime esto:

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

Con el `test_size` por defecto, 0,2, la accuracy también es de 1,00. Iris es un dataset pequeño y fácil, y 45 flores son pocas, así que no leas en esa cifra un modelo perfecto. El contrato fija cómo se llama al componente y en qué condiciones corre, y eso se cumplió. Si el modelo es bueno con otros datos es una pregunta aparte.

## El siguiente contrato entrega un dataset

La idea de un pipeline es que no tengas que ejecutar estos comandos a mano, uno por paso, y que baste con un `mlflow run .`. Para eso hay que orquestarlo, y cada paso tiene que llegar con su propio contrato.

Imagina uno que descarga un dataset. Su carpeta tiene otra vez tres archivos: `MLproject`, `conda.yaml` y `main.py`, que descarga los datos y los registra como artefacto:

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

Este es su manifiesto:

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

Este contrato exige más que el de Iris. Solo `artifact_type` tiene un valor por defecto; quien lo ejecuta tiene que poner la URL, el nombre y la descripción:

```bash
mlflow run . \
  -P file_url=https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.tgz \
  -P artifact_name=housing_raw \
  -P artifact_description="California housing, raw"
```

El script guarda el artefacto en Weights & Biases (W&B), un servicio alojado que pide una cuenta. Si solo quieres probar el componente, pon `WANDB_MODE=offline` antes del comando y el run se queda en tu computadora. Entre los mensajes de MLflow y W&B, el script imprime:

```
INFO: Dataset loaded: 20640 rows, 10 columns
INFO: Artifact logged: housing_raw
```

Ese `housing_raw` es el primer artefacto del proyecto. Una vez subido a W&B, otro paso puede pedirlo por su nombre.

El comienzo preguntaba dónde quedan escritas las condiciones de esa corrida. Los tres números están en el `MLproject`, y la semilla viaja aunque nadie la escriba. Las librerías quedaron a medias, porque `conda.yaml` fija Python y deja abierto `scikit-learn`. La nota perfecta muestra hasta dónde llegan las promesas del manifiesto: el paso se ejecutó como decía el `MLproject`, y con 45 flores fáciles eso no dice nada del modelo.

El contrato de las viviendas deja abierta otra cláusula. Su URL apunta a la rama `master` de un repositorio ajeno, así que dice de dónde salieron los datos, pero no en qué versión estaban. La copia que se puede volver a pedir es la que el paso registra como `housing_raw`.

Aquí cada paso se ejecuta todavía a mano, con su propio comando. Lo que pasa cuando se encadenan siete, y uno no lee lo que decidió otro, está en [Anatomía de un Pipeline MLOps, Parte 1](/es/post/anatomia-pipeline-mlops-parte-1/).

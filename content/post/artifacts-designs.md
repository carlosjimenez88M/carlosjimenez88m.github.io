---
author: Carlos Daniel Jiménez
date: 2024-11-21
title: "Artifacts and Pipelines in MLOps with MLflow Projects"
description: "An introduction to artifacts, the MLproject file, and how the steps of an ML pipeline connect."
categories: ["MLOps"]
tags: ["mlflow", "artifacts", "pipeline", "mlproject", "argparse"]
series:
  - mlops
---
## Artifacts and Pipelines in MLOps with MLflow Projects

In MLOps, most of the work focuses on the **inference stage**, specifically the development of microservices. However, the broader picture goes beyond this—it includes aspects ranging from programming practices to resource utilization that need to be evaluated. This is where the role of a **Machine Learning DevOps Engineer** becomes crucial. In this post, I want to address this profile by approaching it from the perspective of designing a model.

Typically, in Data Science, a pipeline is presented as follows:

 

![ML pipeline from fetching and cleaning data through data checks, train/test split, training, testing, and model registry](/img/legacy/artifacts-pipeline.png)

To make this process reproducible, we need to discuss **artifacts**, which are essentially "contracts" defined by code. For example, if we have an ETL process, the artifact might be a new database. Artifacts help us maintain an organized, modular, and sequential process within pipelines. Moreover, artifacts simplify experiments and model retraining by allowing us to define training rules for scenarios such as new data versions or significant data drift.

Although this formalizes the programming practices that data scientists implement, it is, in fact, a good practice—similar to including unit tests for every function or class in our code.

![Components and the artifacts they produce: raw dataset, dataset v1, and clean dataset](/img/legacy/artifacts.png)

The above diagram illustrates the flow of creating an artifact through contracts. Now, where do these contracts come from? This is where **MLflow**—specifically, `MLproject`—comes into play. An `MLproject` serves as a manifesto of promises made by code or components, based on predefined conditions. The advantage of using such a manifesto is that it ensures each artifact is **independent and reproducible**. Its basic structure includes:

- **name**: The name of the manifesto.
- **conda_env**: The Conda environment that allows the installation of required packages or libraries for the component's contract.
- **entry_points**: Defines the steps required to execute the pipeline.

So far, we’ve defined two components for developing an artifact: the `conda.yaml` and the `MLproject`. Now, let’s talk about the code itself, which brings us to **argparse** functions.

---

Previously, we worked with immutable code, often derived from notebooks or experimental scripts. However, as data versioning became more frequent, it became necessary to introduce flexibility in parameter management. This is where **argparse** gained importance. Let’s see an example using the Iris dataset:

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

### **Taxonomy of the Code**
1. A `main` function is defined.
2. This function accepts parameters that can be modified via the command line or, as we'll see below, from the `MLproject`.
3. An **argument parser** (`parser`) is initialized to define the parameters and their conditions.
4. The `args = parser.parse_args()` command seals these contracts.
5. The function executes with the established conditions.

---

### **Manifesto for This Example**

Save the code as `train_iris.py` and, in the same folder, create the `MLproject`:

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

The entry point is called `main` because that is the one `mlflow run .` looks for when you don't name another. And `>-` already joins the lines of the command into one, so they need no backslashes, only the same indentation.

The third file is the `conda.yaml`:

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

This manifesto defines how the parameters are passed into the parsed code and their default values. To execute this component, you would run:

```bash
mlflow run . -P test_size=0.3 -P max_iter=300
```

MLflow creates the Conda environment the first time. If you already have the packages installed, add `--env-manager local` to use your current environment. The command it runs underneath is the same one you could type by hand:

```bash
python train_iris.py --test_size 0.3 --random_seed 42 --max_iter 300
```

And this is what the script prints:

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

With the default `test_size` of 0.2 the accuracy is also 1.00. Iris is a small and easy dataset (here the test set has 45 flowers), so read that figure as a sign that the component works, not as proof of a perfect model.

---

### **Orchestration**

The idea of a pipeline is not to execute these commands manually. Instead, a single command (e.g., `mlflow run .`) should suffice. To achieve this, the process must be orchestrated. Let’s consider an example pipeline with a GitOps component (kept simple for now). Imagine downloading a dataset. We’ll have a folder containing three files: `MLproject`, `conda.yaml`, and `main.py`.

#### **Main Script**
The `main.py` file downloads and registers the dataset as an artifact.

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

#### **Manifesto**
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

The `conda.yaml` is like the previous one, with `pandas` instead of `scikit-learn` and `wandb` next to `mlflow` in the `pip` list.

---

The parameters without a default value have to be passed when running it:

```bash
mlflow run . \
  -P file_url=https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.tgz \
  -P artifact_name=housing_raw \
  -P artifact_description="California housing, raw"
```

With that, the dataset is downloaded and registered as the first artifact of the project. W&B needs an account to upload it; if you only want to test the component, put `WANDB_MODE=offline` before the command and the run stays on your computer. Among the messages from MLflow and W&B, the script prints:

```
INFO: Dataset loaded: 20640 rows, 10 columns
INFO: Artifact logged: housing_raw
```

To see how this grows into a complete pipeline, with several steps chained together, continue with [Anatomy of an MLOps Pipeline, Part 1](/post/anatomia-pipeline-mlops-part-1-en/).
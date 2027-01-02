---
author: Carlos Daniel Jiménez
date: 2024-11-21
lastmod: 2027-01-01
title: "An Artifact Is a Contract Between Two Steps"
description: "An introduction to artifacts, the MLproject file, and how the steps of an ML pipeline connect."
categories: ["MLOps"]
tags: ["mlflow", "artifacts", "pipeline", "mlproject", "argparse"]
series:
  - mlops
images: ["/img/social/mlflow-projects.png"]
socialImageAlt: "An Artifact Is a Contract Between Two Steps"
readerGuide:
  summary: "A 2024 introduction that still works as a first exercise: one script, its parameters, and the file that tells MLflow how to run it."
  scope: "An introduction from November 2024, with its outputs rerun in December 2026. It's still good for writing your first `MLproject` and seeing what one step promises the next. Iris is a practice dataset, so the accuracy says nothing about a real problem. For a full pipeline, go to the [series](/post/anatomia-pipeline-mlops-part-1-en/)."
---

The script in this post trains a classifier on the Iris dataset and gets all 45 test flowers right. To repeat that exact run you need three numbers: how much of the data was held back for testing, which seed split it, and how many iterations the model was allowed. You also need to know which libraries it ran on. Where does all of that get written down?

In MLOps, the work of putting models into production, a lot of attention goes to inference: serving the model, usually from a microservice. But a **Machine Learning DevOps Engineer** also looks after how the code is written and how resources get used. Here I want to look at that job from the design of a model, where each step promises something to the next one.

## An artifact is a contract between two steps

In Data Science, a pipeline is usually drawn like this:

{{< figure class="wide" link="/img/artifacts-designs/pipeline-contracts.svg" src="/img/artifacts-designs/pipeline-contracts.svg" alt="Six steps and the artifact each one leaves: download leaves raw data; clean, clean data; check and split, train and test sets; train, a model; evaluate, metrics; register, a version in the model registry. The test set goes straight to the evaluation" caption="The test set comes out of the third step, and nobody touches it until the fifth. That wait is part of the contract too." >}}

The rounded boxes do something, and the rectangles are what's left when they finish. Those leftovers are the **artifacts**, which are essentially contracts defined by code. In an ETL process (extract, transform, and load data), for example, the artifact might be a new database: the step that produces it commits to delivering it, and the step after that works from it. The second diagram opens the cleaning step and shows that it, too, is made of steps and artifacts:

{{< figure class="wide" link="/img/artifacts-designs/cleaning-contracts.svg" src="/img/artifacts-designs/cleaning-contracts.svg" alt="Three steps and their artifacts: download leaves the raw dataset, removing special characters leaves dataset v1, and removing duplicates leaves the clean dataset" >}}

Between removing special characters and removing duplicates there's a dataset v1, with a name of its own. If you change how the characters get cleaned tomorrow, the second component still expects the same thing. Agreements like that keep the pipeline modular. They also make it easier to experiment and retrain, because you can decide ahead of time which training rules apply when a new version of the data arrives, or when the data has changed enough to stop looking like what the model learned from (*data drift*).

It's extra work, like writing unit tests.

## `parse_args()` seals the contract

We used to work with scripts that had their values written inside, often pulled out of a notebook or an experiment. Once the data started to have versions, the same script had to run on each of them, with different parameters and without being rewritten, and that's what **argparse** is for. This script, which you can save as `train_iris.py`, declares its parameters at the bottom:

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

Each `add_argument` is a clause. It gives the parameter's name, the type it accepts, and the value that applies if nobody says otherwise. The line `args = parser.parse_args()` seals the contract: that's when the values from the command line are read, and if one of them breaks the terms, say a word where a number should be, the script stops before any training happens. Once the contract is sealed, `main` works under the agreed conditions.

## The manifesto tells MLflow what the script promises

So far the contract lives inside the script. You can read its terms with `python train_iris.py --help`, but **MLflow** doesn't know them. The `MLproject` hands them over: it's a manifesto of promises made by code, in a file MLflow can read, and it goes in the same folder:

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

`name` is the name of the project, `conda_env` points to the environment the component needs, and `entry_points` defines what can be run and with which parameters. The entry point is called `main` because that's the one `mlflow run .` looks for when you don't name another. `command` is where the parameters are handed to the script, and `>-` already joins those lines into one, so they need no backslashes, only the same indentation.

The clauses are the ones in the script, with the same defaults. Since they're written in two places, changing one means changing the other.

The third file, `conda.yaml`, says which environment the promises hold in:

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

There's an open clause here. The file asks for Python 3.12 but doesn't say which versions of `scikit-learn` and `mlflow`, so an environment created a year from now may come with different ones. That's fine for getting started. If you need to repeat a run exactly, save the full list of versions that got installed.

## An accuracy of 1.00 only says the component ran

With the three files in the folder, one command runs the component:

```bash
mlflow run . -P test_size=0.3 -P max_iter=300
```

MLflow creates the Conda environment the first time. If you already have the packages installed, add `--env-manager local` to use your current environment. Underneath, it runs the same command you could type by hand:

```bash
python train_iris.py --test_size 0.3 --random_seed 42 --max_iter 300
```

You didn't type the 42. That's the seed the manifesto promised. And this is what the script prints:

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

With the default `test_size` of 0.2, the accuracy is also 1.00. Iris is a small, easy dataset and 45 flowers aren't many, so don't read a perfect model into that figure. The contract sets how the component is called and the conditions it runs under, and those were met. Whether the model is any good on other data is a separate question.

## The next contract delivers a dataset

The idea of a pipeline is that you don't run these commands by hand, one per step, and that a single `mlflow run .` is enough. For that, the process has to be orchestrated, and every step has to show up with its own contract.

Imagine one that downloads a dataset. Its folder has three files again: `MLproject`, `conda.yaml`, and `main.py`, which downloads the data and registers it as an artifact:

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

This is its manifesto:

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

This contract asks for more than the Iris one did. Only `artifact_type` has a default, so whoever runs it has to supply the URL, the name, and the description:

```bash
mlflow run . \
  -P file_url=https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.tgz \
  -P artifact_name=housing_raw \
  -P artifact_description="California housing, raw"
```

The script stores the artifact in Weights & Biases (W&B), a hosted service that needs an account. If you only want to test the component, put `WANDB_MODE=offline` before the command and the run stays on your computer. Among the messages from MLflow and W&B, the script prints:

```
INFO: Dataset loaded: 20640 rows, 10 columns
INFO: Artifact logged: housing_raw
```

That `housing_raw` is the first artifact of the project. Once it's uploaded to W&B, another step can ask for it by name.

The opening asked where the conditions of that run get written down. The three numbers are in the `MLproject`, and the seed is passed along even when nobody types it. The libraries are only half there, because `conda.yaml` fixes Python and leaves `scikit-learn` open. The perfect score shows how far the manifesto's promises go: the step ran the way the `MLproject` said, and on 45 easy flowers that tells you nothing about the model.

The housing contract leaves another clause open. Its URL points to the `master` branch of someone else's repository, so it says where the data came from and not which version it was. The copy you can ask for again is the one the step registers as `housing_raw`.

Here each step still runs by hand, with its own command. What happens when seven of them are chained together, and one doesn't read what another decided, is in [Anatomy of an MLOps Pipeline, Part 1](/post/anatomia-pipeline-mlops-part-1-en/).

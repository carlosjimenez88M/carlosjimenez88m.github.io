---
translationKey: "mlops-anatomy-3"
title: "Anatomy of an MLOps Pipeline - Part 3: Testing, Serving Skew, and Production Readiness"
date: 2026-01-13
lastmod: 2026-12-29
draft: false
tags: ["mlops", "testing", "production", "data-drift", "monitoring"]
categories: ["MLOps", "Engineering"]
author: "Carlos Daniel Jiménez"
description: "Part 3: Model selection, testing, training/serving skew measured and fixed, data drift, model monitoring, and a production readiness checklist."
series: ["Anatomy of an MLOps Pipeline"]
aliases:
  - /mlops/anatomia-pipeline-mlops-part-3-en/
editorialNote:
  date: "December 29, 2026"
  text: "This article describes the project in February 2026, with the hyperparameter search in Weights & Biases and the API bug still in place. That bug has since been fixed ([pull request 1](https://github.com/carlosjimenez88M/mlops-hand-on-ML-and-pytorch/pull/1)): the preprocessing is registered together with the model, a parity test runs in CI, and `schemas.py` is in git. Everything is now recorded in MLflow, and the search no longer chooses on the test data. [Part 2](/post/anatomia-pipeline-mlops-part-2-en/) covers the change, with a new run."
readerGuide:
  summary: "In this project, two saved runs with different algorithms are 3.4 points of MAPE apart, while an API that prepares the data differently from training costs almost 87. That leads to a parity test, run before anyone argues about which model is better, and to a second look at the tests, the model selection, and the monitoring."
  scope: "One project, on the California Housing dataset, with no real traffic. The figures come from the saved run and from local measurements that reproduce it. The repository is described as of February 2026 (commit 22f75b5), with the bug in its API, and the alert thresholds are starting points that depend on your application."
---

> **Complete MLOps Series:** [← Part 1: Pipeline](/post/anatomia-pipeline-mlops-part-1-en/) | [← Part 2: From a Price Back to Its Data](/post/anatomia-pipeline-mlops-part-2-en/) | **Part 3 (current)**

The RandomForest this project registered in January 2026 misses, on average, by 20.40% of the value it's trying to predict. GradientBoosting, which was also tried, misses by 16.98%. Between the two saved runs there are 3.4 points of MAPE (mean absolute percentage error). Now take that same RandomForest and hand it the test set prepared the way its own API prepares it. The error goes up to 107.01%.

It's the same model in both measurements. What changes is the data it receives, because training standardizes the columns and the API doesn't. That difference costs almost 87 points, far more than what separates the two algorithms.

You can see it by asking for a price. The dataset has a district next to San Francisco Bay with a recorded value of $452,600. With its 880 rooms, the API's path answers $352,009.54. With 80 rooms it answers $352,009.54, the same to the cent. Nothing raises an error, and the price looks reasonable. `/health` wouldn't warn you either, because all it checks is whether the model loaded.

So there's a question that comes before which model is better. Is the model that answers the one you evaluated?

<a name="production-patterns"></a>
## The API prepares the data its own way

I'd love to tell you that this pipeline avoids the problem. It doesn't. In the repository as of February 2026 (commit `22f75b5`), preprocessing is written twice, in two classes that don't know about each other:

| Transformation | Training (`feature_engineer.py`) | API (`preprocessor.py`) |
|---|---|---|
| 8 numeric columns | median imputation + `StandardScaler` | raw values |
| `ocean_proximity` | `OneHotEncoder` | one-hot written by hand, same columns |
| `cluster_label` | KMeans fitted on the real data | synthetic KMeans |

Step 03 saves the table after transforming it, and Step 07 registers the model by itself. The means and scales worked out along the way weren't saved anywhere, so the API has nowhere to load them from.

The model learned from standardized columns, where `total_rooms` is measured in standard deviations from the mean, and the API sends it an 880. To the trees, 880 standard deviations and 80 standard deviations are the same thing: a value beyond every threshold they know. That's why the district by the bay costs the same with 880 rooms as with 80.

This is called **training/serving skew**: the features the model receives in production aren't built the way the ones it trained on were. In Chapter 7 of *Designing Machine Learning Systems*, Huyen warns that keeping two pipelines, one for training and one for inference, is a common source of bugs. The textbook example fits on one line (it's hypothetical, not from this project):

```python
# In your training notebook
df['total_rooms_log'] = np.log1p(df['total_rooms'])

# 6 months later, someone implements the API
# (without reading the complete notebook)
features['total_rooms_log'] = np.log(features['total_rooms'])  # BUG: log vs log1p

# With 880 rooms the difference is 0.001 and nobody notices.
# With 0 rooms, log1p gives 0 and log gives -inf.
```

That bug sits quietly until a district with no rooms comes along. The one here affects the whole test set, where the average error is larger than the value being predicted, and still nothing raises an error.

### The API's KMeans is a different one

In Step 03 the pipeline trains a KMeans on latitude and longitude, and the model gets the result as one more feature, `cluster_label`. The saved run used 2 clusters, the value with the highest silhouette (0.7562). Taking the model to production raises the question this code ends with:

```python
# During training
kmeans = KMeans(n_clusters=2, random_state=42)
kmeans.fit(X_geo)  # Trains on the 20,640 districts in the dataset
df['cluster_label'] = kmeans.predict(X_geo)

# Train the model
model.fit(df, y)

# Now what? How do you get that kmeans to the API?
```

It's tempting not to take it anywhere: you rebuild it in the API, and there's one less artifact to store, version, and keep in sync. That's what this project does in `api/app/core/preprocessor.py`:

```python
class HousingPreprocessor:
    def __init__(self, n_clusters: int = 10):
        self.n_clusters = n_clusters
        self.kmeans = None
        self._init_kmeans()

    def _init_kmeans(self):
        np.random.seed(42)

        # Create synthetic data representing California's geography
        n_samples = 1000
        lon_samples = np.random.uniform(-124, -114, n_samples)
        lat_samples = np.random.uniform(32, 42, n_samples)

        major_centers = np.array([
            [-118, 34],    # LA
            [-122, 37.5],  # SF
            [-117, 33],    # San Diego
            [-121, 38.5],  # Sacramento
            [-119, 36.5],  # Fresno area
        ])

        # Add major centers multiple times for proper weighting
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

It shares the seed and `n_init` with the training KMeans, but not the data, the number of clusters, or the order of the coordinates:

| | Training | API |
|---|---|---|
| Data | 20,640 real districts | 950 uniform random points + 50 on five cities |
| Clusters | 2 | 10 |
| Coordinate order | latitude, longitude | longitude, latitude |

A seed fixes the algorithm's random choices, not its result. With other data and another number of clusters, cluster 1 in the API has nothing to do with cluster 1 in training. How different are they? In a local comparison on the public dataset, with a RandomForest that reproduces the saved run's metrics exactly, **98.2%** of the districts got a different label. Part of that is just numbering, so the comparison was repeated with the pairing of labels that favors the API the most. Even then, 19.9% don't match.

In the predictions, though, the wrong cluster hardly shows:

| What the model receives | MAPE on the test set |
|---|---:|
| Features prepared as in training | 20.40% |
| Same features, but with the API's synthetic `cluster_label` | 20.44% |
| Everything the API's preprocessor produces, as written | **107.01%** |

The second row looks reassuring, and it's a trap. The MAPE barely moves because this model barely uses the feature, which has an importance of 0.0048 against 0.4083 for `median_income`. The trick is wrong in a place that weighs very little, and a model that did rely on its clusters wouldn't have that cushion. What separates the second row from the third is the missing standardization.

## What training learned travels with the model

The pattern that solves this is called Transform. In *Machine Learning Design Patterns*, by Lakshmanan, Robinson, and Munn (O'Reilly, 2020, Chapter 6), it means the opposite of rebuilding: the transformations, with everything they learned from the training data, are saved together with the model, so that they're applied automatically at prediction time.

What can you recompute in the API, then? Whatever learns nothing from the data. A ratio between two columns, a `log1p`, or the parts of a date depend only on the row. Medians for imputation, the means of a `StandardScaler`, the categories of a `OneHotEncoder`, clusters, a PCA, or a target encoding depend on the training set. They're **learned state**: you can't work them out again from one incoming row, so they have to be saved.

Saving it is cheap here. The complete fitted preprocessing takes up 87 KB of a 23.5 MB file, and transforming one row took about 4 ms on a laptop. Since it travels in the same artifact as the model, the two can't get out of sync either.

### From 107.01% to 20.40% with a single file

Preprocessing is defined once, in a module that both sides import:

```python
# features.py: imported by both training and the API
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

Training fits it, joins it to the model, and saves the two in one file. It also writes out the raw rows of the test set, each with the prediction that belongs to it:

```python
# train.py
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from features import build_preprocessing

df = pd.read_parquet("housing_imputed.parquet")  # the dataset, imputed by Step 02
X_raw, y = df.drop(columns="median_house_value"), df["median_house_value"]

# Same order as the repo: Step 03 fits on every row, Step 04 splits afterwards
preprocessing = build_preprocessing().fit(X_raw)
X_train, X_test, y_train, y_test = train_test_split(
    X_raw, y, test_size=0.2, random_state=42)

model = RandomForestRegressor(
    n_estimators=128, max_depth=23, min_samples_split=9, min_samples_leaf=9,
    max_features="log2", random_state=42, n_jobs=-1)
model.fit(preprocessing.transform(X_train), y_train)

# One artifact: fitted preprocessing + fitted model
pipeline = Pipeline([("preprocessing", preprocessing), ("model", model)])
joblib.dump(pipeline, "housing_pipeline.joblib")

X_test.assign(median_house_value=y_test,
              training_prediction=pipeline.predict(X_test)).to_parquet("test_raw.parquet")
```

The API no longer needs a preprocessor of its own. It loads the file and hands it the raw row:

```python
pipeline = joblib.load("housing_pipeline.joblib")
prediction = pipeline.predict(raw_row)  # scales, encodes, clusters, and predicts
```

To find out whether that works, this script runs in a separate process, compares both paths over the 4,128 rows of the test set, and asks again about the district by the bay:

```python
# serve.py
import joblib
import numpy as np
import pandas as pd

from app.core.preprocessor import HousingPreprocessor  # the repo's API, as written

test = pd.read_parquet("test_raw.parquet")
y = test.pop("median_house_value")
training_prediction = test.pop("training_prediction")
pipeline = joblib.load("housing_pipeline.joblib")


def mape(prediction):
    return np.mean(np.abs(prediction - y) / y) * 100


api_features = HousingPreprocessor().transform(test).to_numpy(dtype=float)
before = pipeline.named_steps["model"].predict(api_features)
after = pipeline.predict(test)  # raw rows in, fitted preprocessing applied inside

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

There isn't a cent of difference from the predictions made during training, and the number of rooms matters again.

Before you copy it: the measurement is local, on a model that reproduces the saved run exactly (MAPE of 20.40%, RMSE of 53,277.02), and to get there `KMeans` uses its default initialization, the one the pipeline had at the time of that run (the February version uses `init="random"`). The API in the repo uses `HousingPreprocessor`. This is the change it needs, not something it already does.

`joblib` stores a reference to your class, not its code, so the API needs `features.py` in its image, along with the same scikit-learn version you trained with.

Finally, the script fits the preprocessing before splitting the data, as the repo does, so that it can be compared with the saved run. In a new project, call `fit` with `X_train` only, so the test set doesn't leak into the means.

### A feature store would solve the same thing at another price

A feature store (Feast, Tecton, Databricks) gives training and serving the same definition of each feature. (Huyen covers them in Chapter 10.) It makes sense when several teams or several models reuse features, like a `customer_lifetime_value` that 10 models consume, or when some features are calculated daily, like a credit score, and others arrive with each request, like a location.

This project has one model, its features come from the incoming row, and transforming that row and predicting took about 10 ms on a laptop. A feature store would ask for Redis or DynamoDB for serving, Spark for the batch jobs, and servers that stay on when there's no traffic.

It would be worth reconsidering if a feature like the average house price in a zip code shows up, which means querying a database, if a second model comes along that reuses a good part of the features, or if preprocessing starts to weigh on the response time. Until then, YAGNI (*You Ain't Gonna Need It*).

## The parity test would have failed on all 4,128 rows

Importing the training code into the API isn't enough. You also have to load what that code learned, and that's the half the mantra "If you can't import it, you can't trust it" leaves out. One equality checks both. The served predictions have to be the training ones:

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

With the saved pipeline, it passes. The same comparison through the API's own preprocessor fails like this:

```
E       Not equal to tolerance rtol=1e-06, atol=0
E       
E       Mismatched elements: 4128 / 4128 (100%)
```

Every row fails. And nobody had to decide how much error is acceptable, because the test doesn't judge the model; it only checks that the API gives the same answers as the model you evaluated.

That's why it goes first. As long as it fails, the training metrics describe predictions the API doesn't make, and nobody knows how much of those 3.4 points would be left once the API prepared the data its own way.

For it to protect you, it has to come in through the same door as a request. Here `served` comes from loading the file, so it only tests the file. In the repo it would have to come from the function the API predicts with, because that's where the bug is. There are things it won't notice, too. A mediocre model passes if it's served faithfully, and production data can drift away from the training data without a single row failing.

<a name="testing"></a>
## The 80% coverage was a single step

What about the tests that were already there? This is the repo's suite, run on a clean copy, with no cloud credentials and no network. The variables are dummies: without `GCS_BUCKET_NAME`, Step 01's configuration fails on import and pytest doesn't even collect the tests.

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

The two failures come from the environment. One test needs Docker installed, and the other expects the trained model, which isn't in git. The skipped one downloads the dataset from GitHub.

The 80% is misleading, and you can tell by looking at which files it includes. Only Step 01 appears in the table, because by default coverage leaves out files that no test imports when they live in folders without `__init__.py`, and here those are Steps 02 to 07. With `include_namespace_packages = true` in the `[report]` section of its configuration, the same suite gives:

```
TOTAL                                                              2661   2423     9%
```

That's **9%**, with Steps 02 to 07 at zero. Several tests in the suite do talk about imputation or feature engineering, but they exercise pandas and scikit-learn directly, not the pipeline's classes. The API has its own tests, and they don't start from a clean clone, because a `models/` rule in `.gitignore` left `app/models/schemas.py` out of git. Neither version of the preprocessing went through a test you could run from there.

### What you can ask of a model in a test

Not this:

```python
def test_model_predicts_correct_value():
    model = load_model()
    assert model.predict([[1, 2, 3]]) == 452600.0  # ERROR: This is absurd
```

A model trained with a fixed seed is deterministic, but its exact number changes every time you retrain with other data or other hyperparameters. Pinning it in a test tells you that something changed, not that something broke. The parity test gets around that because its expected value comes out of the same training run as the model.

You can ask for the right types on the way in and out, predictions within an expected range, and the same output for the same input. You can also ask the pipeline to run without crashing and its components to work together. Step 02, which fills in missing values, is a good place to start. The fixtures go in `conftest.py`: 100 made-up districts, with 20 gaps in `total_bedrooms`, and stand-ins for GCS and MLflow so that nothing touches the network.

```python
"""
Common fixtures for pytest
Author: Carlos Daniel Jiménez
"""
import pytest
import pandas as pd
import numpy as np
from google.cloud import storage
from unittest.mock import MagicMock, Mock

@pytest.fixture
def sample_housing_data():
    """Creates synthetic housing data."""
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

    # Add missing values to total_bedrooms
    missing_indices = np.random.choice(n_samples, size=20, replace=False)
    df.loc[missing_indices, 'total_bedrooms'] = np.nan

    return df

@pytest.fixture
def mock_gcs_client():
    """Creates GCS client mock."""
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

With those districts and the step's real class, one test checks that the imputer leaves no gaps in `total_bedrooms` and doesn't touch the other columns. The other compares the imputation methods twice with the same seed and expects the same errors:

```python
import pandas as pd
from imputation_analyzer import ImputationAnalyzer


def test_imputer_fills_the_gaps_and_nothing_else(sample_housing_data):
    analyzer = ImputationAnalyzer(sample_housing_data, target_column="total_bedrooms")
    results = analyzer.compare_all_methods()

    assert len(results) == 4  # median, mean, KNN, iterative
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

An integration test doesn't need the real cloud either. An in-memory bucket is enough, because whatever the step uploads can be downloaded and inspected. This one covers Step 02 only, not all seven:

```python
import io

import pandas as pd
from preprocessor import DataPreprocessor

from models import PreprocessingConfig


class FakeBucket:
    """In-memory bucket: what gets uploaded can be downloaded."""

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

These three tests aren't part of the repo's suite. Run against its code, in a single file inside `tests/`, they give:

```
tests/test_step02_post.py::test_imputer_fills_the_gaps_and_nothing_else PASSED [ 33%]
tests/test_step02_post.py::test_imputation_is_reproducible PASSED        [ 66%]
tests/test_step02_post.py::test_step_02_from_bucket_to_bucket PASSED     [100%]

============================== 3 passed in 10.02s ==============================
```

<a name="model-strategies"></a>
## Once parity holds, the 3.4 points count

When the API serves what was evaluated, an improvement in the model can reach the people who use it, and then it's worth looking for one. This pipeline looks for it in three steps:

```
Step 05: Model Selection
├── Compares 5 algorithms with GridSearch (from 9 to 300 combos/model)
├── Objective: Compare model families (Random Forest vs Gradient Boosting vs ...)
├── Primary metric: MAPE (Mean Absolute Percentage Error)
└── Output: Best algorithm + its best grid parameters

Step 06: Hyperparameter Sweep
├── Optimizes ONE algorithm (January: always RandomForest)
├── Bayesian optimization with 60 runs (sweep_count in config.yaml)
├── Objective: Find a good configuration for that algorithm
├── Primary metric: wMAPE (Weighted MAPE, less biased)
└── Output: best_params.yaml with the sweep's best hyperparameters

Step 07: Model Registration
├── Trains final model with parameters from Step 06
├── Registers in MLflow Model Registry with rich metadata
├── Assigns an alias (staging/production)
└── Output: Versioned model ready for deployment
```

(Since February, Step 06 has tuned the algorithm that won Step 05.)

The steps are separate because of what they cost. A 60-run sweep for each of the 5 algorithms would be 300 runs, most of them spent on models you're going to discard. First you decide the strategy (which algorithm), then the tactics (which hyperparameters).

### Five algorithms and 594 combinations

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

RandomForest and GradientBoosting combine many trees. The second one trains them one after another, and it's often more accurate and slower. Ridge and Lasso are regularized linear regressions, fast and easy to interpret. The single tree is there for comparison: it has high variance and overfits easily, so if the two that combine many can't beat one, something's wrong.

XGBoost and LightGBM were left out to avoid adding dependencies; a neural network, because it would be overkill for about 20,000 tabular rows; and SVR, because it's very slow on large datasets.

```python
def get_default_param_grids() -> Dict[str, Dict[str, list]]:
    """
    Parameter grids for initial model selection.
    Refined based on domain knowledge.
    """
    param_grids = {
        "RandomForest": {
            "n_estimators": [50, 100, 200, 300],         # 4 options
            "max_depth": [10, 15, 20, 25, None],         # 5 options
            "min_samples_split": [2, 5, 10],             # 3 options
            "min_samples_leaf": [1, 2, 4],               # 3 options
        },
        # Total combinations: 4×5×3×3 = 180
        # With 5-fold CV: 180×5 = 900 fits

        "GradientBoosting": {
            "n_estimators": [50, 100, 150, 200],         # 4 options
            "learning_rate": [0.01, 0.05, 0.1, 0.15, 0.2], # 5 options
            "max_depth": [3, 4, 5, 6, 7],                # 5 options
            "subsample": [0.8, 0.9, 1.0],                # 3 options
        },
        # Total: 4×5×5×3 = 300 combinations

        "Ridge": {
            "alpha": [0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0, 500.0],
        },
        # Total: 9 combinations (fast)

        "Lasso": {
            "alpha": [0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0, 500.0],
        },
        # Total: 9 combinations

        "DecisionTree": {
            "max_depth": [5, 10, 15, 20, 25, None],      # 6 options
            "min_samples_split": [2, 5, 10, 20],         # 4 options
            "min_samples_leaf": [1, 2, 4, 8],            # 4 options
        }
        # Total: 6×4×4 = 96 combinations
    }
    return param_grids
```

In total that's 180 + 300 + 9 + 9 + 96 = 594 combinations, or 2,970 fits with 5 folds.

For RandomForest, the grid is mostly about keeping overfitting in check. A lower `max_depth` and a higher `min_samples_leaf` keep each tree from memorizing noise, and `None` lets the trees grow without a limit in case the dataset calls for deep splits:

```python
"max_depth": [10, 15, 20, 25, None],
"min_samples_leaf": [1, 2, 4],
```

For GradientBoosting, the work has to be divided between how much each tree learns and how many trees there are. A learning rate of 0.01 with 200 trees learns slowly; 0.2 with 50 finishes sooner, at some risk to accuracy. The grid tries both extremes. Separately, a `subsample` of 0.8 or 0.9 trains each tree on that fraction of the data, which also reduces overfitting.

```python
"n_estimators": [50, 100, 150, 200],
"learning_rate": [0.01, 0.05, 0.1, 0.15, 0.2],
```

For Ridge and Lasso, `alpha` goes from hardly regularizing at all (0.01) to pushing the coefficients toward 0 (500), on a roughly logarithmic scale that covers the space better than a linear one. Lasso leaves some coefficients at exactly 0, which drops features; Ridge shrinks them and keeps every one. If Lasso wins, it may be a sign that some features are noise.

```python
"alpha": [0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0, 500.0],
```

All the algorithms go through the same function:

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
        cv=cv,  # 5-fold cross-validation by default
        scoring='neg_mean_absolute_error',  # CRITICAL
        n_jobs=-1,  # Parallelization
        verbose=0,
        return_train_score=True  # To detect overfitting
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

Four of its arguments decide how it searches. The first is the metric used to choose within each grid:

```python
scoring='neg_mean_absolute_error'
```

You read the MAE in dollars. With a hypothetical one of $15,000 you can say the model is off by $15,000 on average, while an R² of 0.85 still leaves you explaining what it means for the business. The RMSE is in dollars too, but large errors weigh much more in it. The `neg_` is there because GridSearchCV always maximizes, and maximizing `-MAE` is the same as minimizing the MAE. That's why the function flips the sign back when it saves the results.

```python
cv=5
```

```python
n_jobs=-1
```

With 5 folds, each round trains on 80% and validates on 20%. Going to 10 would mean less bias and twice as many fits, which pays off when you have little data (under 1,000 rows); here there are 16,512. And `n_jobs=-1` spreads the fits over every core. If each one took 2 seconds, a hypothetical figure, RandomForest's 900 would go from 30 minutes to about 4 with 8 cores and a perfect split.

The last argument also saves the error on the training data, and with both you can measure the gap:

```python
return_train_score=True
```

```python
# Both are MAE, so lower is better: overfitting shows up as a
# train error much lower than the validation error.
ratio = cv_metrics['mean_test_score'] / cv_metrics['mean_train_score']
if ratio > 1.5:
    print(f"WARNING: validation MAE is {ratio:.2f}x train MAE")
```

With the values Step 05 saved for its winner (MAE of 16,663.88 in training and 30,908.51 in validation), it prints:

```
WARNING: validation MAE is 1.85x train MAE
```

The 1.5 threshold is an arbitrary cutoff, not a standard. A gap like that doesn't disqualify the model on its own, because what counts is the validation error, but it does tell you there's room to regularize.

### Four ways to average the same error

```python
def evaluate_model(model: Any, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, float]:
    """Evaluates model with business-focused metrics."""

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

Predicting $500,000 when the value is $510,000 is a 2% error. Predicting $100,000 when it's $110,000 is a 9% one. Both are off by $10,000, and the second hurts the MAPE more, so cheap districts weigh more in the average. Of the other three measures, only wMAPE counts those two errors the same:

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

SMAPE divides by the average of the actual and the predicted value. It runs from 0 to 200%, while MAPE has no ceiling, so one huge overprediction can't blow up the result. Despite the name it isn't perfectly symmetric: for the same error in dollars, it penalizes predicting too low a bit more.

wMAPE adds up all the errors and divides them by the sum of the actual values, so $10,000 weighs the same in a cheap district as in an expensive one. It's the metric Step 06 optimizes, because it's more stable when prices vary a lot. (The registered RandomForest comes from an earlier sweep, `f73ao31m`, which still minimized plain MAPE.)

The median doesn't let the extremes move it. If 95% of the predictions miss by 4% and the other 5% miss by 60%, the MAPE is 6.8% and the median is 4%.

For telling someone outside the team there's an easier one:

```python
within_5pct = predictions_within_threshold(y_true, y_pred, 0.05)
# Percentage of predictions with error <5%
```

Step 05's winner puts 24.7% of its predictions within that 5%. Widen the threshold to 10% and it's 45.3%. Stakeholders find that easier to read than a MAPE of 16.98%.

### In January, the winner never reached Step 06

Within each algorithm the grid chooses by MAE, and among the five the one with the lowest MAPE wins. The step saves its winner in `best_model_summary.yaml`; this is the saved file, without the 5-fold deviations:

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

GradientBoosting won. The file only keeps the winner's metrics, so I can't give you the other four models' numbers.

In January, Step 05 didn't write that file yet, and its winner stayed in the bucket. `main.py` didn't pass it to Step 06, which always tuned a random forest, and that's the model that was registered and that the series follows:

| Test metric | GradientBoosting (Step 05) | RandomForest (Step 06, registered) | GradientBoosting (later sweep) |
|---|---:|---:|---:|
| MAPE | 16.98% | 20.40% | 16.55% |
| RMSE | 46,096.55 | 53,277.02 | 45,076.44 |
| MAE | 30,165.95 | 36,119.02 | 29,325.18 |
| R² | 0.8378 | 0.7834 | 0.8449 |

GradientBoosting scored better both times, in Step 05 and in the later sweep. The repo doesn't record why the January run kept RandomForest, and I won't make up a reason. If there was one, it would have fit in a one-line comment in `config.yaml`.

In February the repo fixed that handoff. `main.py` now reads the winner from `best_model_summary.yaml` and passes it to Step 06, and the `RandomForest` in `config.yaml` is only used when the file can't be read. The preprocessing needs the same thing: the step that fits it saves it, and the API loads it.

## The API can log the clue, but nothing compares it

Once the model is deployed, what's left is watching how it answers. This project's W&B Logger (`api/app/core/wandb_logger.py`) saves a few figures if you give it an API key:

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

The skew would show up there. On the test set, the mean prediction is 205,502 with the correct features and 313,737 through the API's path. With enough requests, `prediction/mean` would settle a long way from that baseline, but nothing in the repo compares the two.

### The drift check compares the dataset with itself

**Data drift** is when the distribution of your features in production changes compared with training. The repo includes a script that calculates PSI (`scripts/monitor_drift.py`) and a weekly workflow, whose schedule doesn't run because the file isn't on the default branch. Out of the box they compare `train.parquet` with `test.parquet`, and both come from the same split of the same dataset, so that check can't find drift. The missing piece is saving the API's real requests and comparing those.

In Chapter 8, Huyen distinguishes three changes, and they don't all show up in the same place. Suppose incomes rise but a given income still goes with the same price. That's *covariate shift*, and you see it in the inputs. (The training values in these examples are real, from the 1990 census the dataset comes from; the production ones are hypothetical.)

```python
# Training data (1990 census), median_income in tens of thousands of dollars
#   mean = 3.87

# Hypothetical production data, after years of rising wages
#   mean = 5.50

# The model receives many more high-income districts than it saw in training
```

If the prices themselves go up, what moves is the distribution of what you're predicting, and it's called *label shift*:

```python
# Training data (1990 census)
#   mean median_house_value = 206,856

# Hypothetical production data, after a real estate boom
#   mean median_house_value = 400,000

# A RandomForest averages prices it has already seen:
# it can't predict above the highest one in training
```

In *concept drift*, the same district is no longer worth the same, even though its features haven't changed:

```python
# Hypothetical: with remote work, being near the ocean stops
# raising the price as much as it did in 1990

# What the model learned about 'NEAR OCEAN' is obsolete,
# even if the inputs look the same
```

The measurement below only moves `median_income`, so it's an example of the first. You won't see the third one by watching inputs; that takes actual prices.

There are two usual tools for the inputs. Kolmogorov-Smirnov (KS) is a statistical test. The Population Stability Index (PSI), widely used in banking, compares the proportion of data in each bin. Below 0.1 it's usually read as no significant drift; between 0.1 and 0.2, as moderate drift; and from 0.2 up, as significant drift, which needs looking into and may call for retraining.

The example uses the files from the fix. The training rows are the reference and the test rows stand in for production, with a simulated rise in income so there's something to detect:

```python
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


def calculate_psi(expected, actual, bins=10, eps=1e-6):
    # Bin edges come from the reference; the outer ones are open so that
    # values never seen in training still count.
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

Look at the second row. With a 10% increase, KS shouts (p = 1.2e-19) and PSI doesn't flinch (0.03). With thousands of rows, KS detects differences that are real but small, and a `p < 0.05` alert would go off all the time. That's why I'd use PSI for the alert and KS to investigate.

If you don't want to write each test, Evidently picks one per column and builds the report (this is its API from version 0.7 on):

```python
import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

current = pd.read_parquet("test_raw.parquet").drop(columns="training_prediction")
reference = pd.read_parquet("housing_imputed.parquet").drop(current.index)
current["median_income"] *= 1.40  # simulated shift

result = Report([DataDriftPreset()]).run(current, reference)
result.save_html("drift_report.html")
print("drifted columns:", result.dict()["metrics"][0]["value"])
```

```
drifted columns: {'count': 1.0, 'share': 0.1}
```

That's one column out of ten, the one with the simulated shift. The HTML shows the test used, the score, and the distributions for each column.

Start saving the API's inputs from day 1. It's cheap, and without them there'll be nothing to compare. The alerts can wait until each bin has enough data and people stop trying the API out with made-up districts. As a rule of thumb, turn them on when you have several weeks of real traffic, when the MAPE in production goes above the test set's, or when the model has gone months without retraining:

```python
# W&B logger extension (what you would add to wandb_logger.py)
class WandBLogger:
    def log_drift_alert(self, feature_name, psi_value, threshold=0.2):
        if psi_value >= threshold:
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

With a weekly check on real data, a shift that crosses the threshold shows up that same week. Without it, you hear about it from a customer, or when you go back and work out the MAPE of old predictions.

### The 20.40% hides the inland districts

The actual price usually arrives after the prediction. Once it does, you can measure the error in production, and this alert goes off when fewer than 30% of the predictions land within 10% of the actual value (on the test set, the model gets 36.2%):

```python
# How many predictions are "very wrong"?
errors = np.abs(y_true - y_pred) / y_true
within_10pct = (errors < 0.10).mean()

wandb.log({
    "business/predictions_within_10pct": within_10pct,
    "business/predictions_within_20pct": (errors < 0.20).mean(),
    "business/mean_absolute_error_dollars": np.mean(np.abs(y_true - y_pred))
})

# Alert if quality drops
if within_10pct < 0.30:  # this model gets 36.2% on the test set
    send_alert("Model quality degraded: only {:.1%} within 10%".format(within_10pct))
```

That error needs splitting by segment. With the fixed pipeline and its test set:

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

The overall average hides that the model misses more in the inland districts than near the coast. And look at `ISLAND`: 50.45% is alarming until you see that it's a single row. Always publish the count next to the error.

Some faults can be caught before the actual prices arrive. If the predictions hardly vary, the model may be broken or the features may be arriving wrong. An input far above the training maximum deserves a warning too. Latency calls for percentiles, because the slowest requests get lost in an average.

```python
# Is the model always predicting the same value?
# (sign of a broken model or of features that arrive wrong)

prediction_std = np.std(predictions)
prediction_range = np.max(predictions) - np.min(predictions)

wandb.log({
    "prediction/std": prediction_std,
    "prediction/range": prediction_range,
    "prediction/median": np.median(predictions)
})

# Red flag: If std is very low
if prediction_std < 10000:  # $10k
    alert("Model predictions have very low variance - model may be broken")
```

```python
# Are you receiving inputs outside training range?

for feature in NUMERIC_FEATURES:
    feature_values = [pred[feature] for pred in prediction_batch]

    wandb.log({
        f"input/{feature}/mean": np.mean(feature_values),
        f"input/{feature}/p95": np.percentile(feature_values, 95),
        f"input/{feature}/p05": np.percentile(feature_values, 5)
    })

    # Alert if there are extreme outliers
    if np.max(feature_values) > TRAINING_MAX[feature] * 2:
        alert(f"Extreme outlier detected in {feature}")
```

```python
# The current logger saves the time of each request
# But you need percentiles to detect outliers

response_times = [...]  # last 100 requests

wandb.log({
    "latency/p50": np.percentile(response_times, 50),
    "latency/p95": np.percentile(response_times, 95),
    "latency/p99": np.percentile(response_times, 99),
    "latency/max": np.max(response_times)
})

# Alert if p99 exceeds threshold
if np.percentile(response_times, 99) > 200:  # 200ms
    alert("API latency p99 exceeds 200ms")
```

All of that fits on a W&B or Grafana dashboard. This is an illustrative layout, not a screenshot: the blanks get filled in with production data, and the baselines are the real ones from the test set.

```
┌──────────────────────────────────────────────┐
│ MODEL HEALTH DASHBOARD (illustrative)        │
├──────────────────────────────────────────────┤
│ PREDICTIONS (last 24h)                       │
│   Total:        ____                         │
│   Within 10%:   ____   (test set: 36.2%)     │
│   MAPE:         ____   (test set: 20.40%)    │
├──────────────────────────────────────────────┤
│ DRIFT DETECTION (alert if PSI >= 0.2)        │
│   median_income:     ____                    │
│   total_rooms:       ____                    │
│   ocean_proximity:   ____                    │
├──────────────────────────────────────────────┤
│ LATENCY                                      │
│   p50:   ____                                │
│   p95:   ____                                │
│   p99:   ____   (alert if > 200 ms)          │
└──────────────────────────────────────────────┘
```

## The API starts even when MLflow is down

This resilience pattern is well solved. When it starts, the API looks for the model in several places, in order, until it finds one. This is how the `ModelLoader` in `api/app/core/model_loader.py` does it (simplified):

```python
def load_model(self) -> Any:
    """Load model with cascading fallback."""

    if self._model is not None:  # already loaded: don't look for it again
        return self._model

    # Priority 1: MLflow Registry (production)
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

    # Priority 3: Local (development/fallback)
    if self.local_model_path:
        self._model = self.load_from_local(self.local_model_path)
        return self._model

    raise ValueError("No model path configured")
```

I call it a cascading fallback. Don't confuse it with the *Cascade* pattern from *Machine Learning Design Patterns*, which is something else: splitting a problem into several chained models.

If MLflow is down at startup, the API loads the model from GCS, and if GCS doesn't respond, it uses the local one. With the model already in memory, both can go down without affecting predictions. The same code also covers three environments, and only the variables change:

```bash
# Production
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

The cost looks a lot like the problem this post started with. The three sources may hold different versions, and the API would start with an old model without complaining. That's why each response should be logged with an exact version. The `model_version` the API logs doesn't always have one: when the model comes from GCS or from disk, it's just the file name.

### When the network fails, starting up can take minutes

The loader doesn't set any timeout, so MLflow's defaults apply: 120 seconds per HTTP request and up to 7 retries. With the server down, your API can take minutes to start before it tries GCS. You can change that without touching the code:

```bash
docker run -e MLFLOW_HTTP_REQUEST_TIMEOUT=10 \
           -e MLFLOW_HTTP_REQUEST_MAX_RETRIES=2 \
           -e MLFLOW_MODEL_NAME=housing_price_model \
           housing-api
```

GCS has transient failures too, and a retry that waits a little longer each time keeps one of them from bringing down the startup:

```python
from tenacity import retry, stop_after_attempt, wait_exponential

@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=2, max=10)
)
def load_from_gcs(self, bucket_name, blob_path):
    """
    Retry with exponential backoff:
    - Attempt 1: immediate
    - Attempt 2: wait 2s
    - Attempt 3: wait 4s
    """
    storage_client = storage.Client()
    bucket = storage_client.bucket(bucket_name)
    blob = bucket.blob(blob_path)
    return pickle.loads(blob.download_as_bytes())
```

The API already has `/health`, which says whether the model is loaded. What's missing is one that also checks the dependencies (`settings` and `model_loader` are the API's own):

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

With MLflow down, no GCS credentials, and a simulated model already loaded, it responds:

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

That tells you, the person on call, what's broken. For Cloud Run or Kubernetes, keep using `/health`, because a "degraded" API with the model in memory still works, and you don't want it restarted because MLflow went down.

A circuit breaker, on the other hand, would protect nothing here: the API loads the model a single time and doesn't query MLflow for each prediction. It'd make sense if you added a task that checks every so often for a new version. Without the breaker, each check against a downed MLflow waits out the whole timeout. With it, after five failures the task stops trying for 60 seconds, and the API keeps serving the model it already has.

```python
from circuitbreaker import circuit

@circuit(failure_threshold=5, recovery_timeout=60)
def find_production_version(model_name, tracking_uri):
    """
    If MLflow fails 5 consecutive times, the circuit opens
    and for 60 seconds the calls fail without touching the network.
    """
    client = MlflowClient(tracking_uri)
    return client.get_model_version_by_alias(model_name, "production").version
```

<a name="conclusions"></a>
<a name="conclusiones"></a>
## Correct first, better later

This project would pass most checklists. The data is in GCS, the code and configuration are in git, the seeds are fixed, and `uv.lock` pins the training environment. Each model in the registry keeps its parameters and metrics. Pull requests run lint and tests, and promoting a model to Production requires a minimum R² and a maximum MAPE. The service validates its inputs with Pydantic and can log each request to W&B.

Even so, the API multiplies the model's error by five.

All that order didn't prevent the bug, but it made it possible to find. The model, its parameters, and its metrics had been saved; the same data and the same seed gave the same model; there was a figure, 20.40%, to compare against. Being an MLOps engineer means building systems where models are one more piece, and what broke here was the piece next to it, where there were no tests.

### What order to fix it in

| What | Why | Cost | When |
|---|---|---|---|
| A single preprocessing, without `HousingPreprocessor`, and the parity test in CI | 107.01% MAPE as served, versus 20.40% | Low | Before serving a single prediction |
| Tests for Steps 02 to 07 and for the API, with `app/models/schemas.py` in git | Coverage of `src/` is 9% | Medium | Now, starting with the preprocessing |
| Drift on the real inputs instead of `test.parquet` | The model fails without warning | Medium | Save each request with its prediction from day 1; alerts, once there's traffic |
| Tracking the error in production | You don't know whether the model is degrading | Low | As soon as you have actual prices, with an alert if the MAPE clearly exceeds 20.40% |
| Automated deployment and rollback | Both are run by hand | Medium | When you deploy often enough for it to hurt |
| Dashboards with Grafana and Prometheus | Easier debugging | Medium | When more than one person is on call |
| Circuit breaker | Little impact: the model is loaded once | Low | If you query MLflow while serving |
| Canary deployments | Little impact at this scale | High | If you deploy several times a week |
| Feature store | None: the features are lightweight | High | Never, unless you add heavy features |

The `/health/deep` endpoint, the timeouts, and the retries come right after the tests. When PSI goes above 0.2, investigate first and retrain later. Redis for caching predictions is only needed if latency becomes a problem. And until you scale 10x, leave out Kafka, Kubernetes, and serving several models at once, because Cloud Run with HTTP is enough and autoscales on its own.

### With another dataset, some choices would change

The KMeans was chosen with the silhouette and not with cross-validation of the complete model, which is more rigorous and slower. It matters little here, because `cluster_label` weighs 0.0048. If clustering is important in your model, reconsider it.

The sweep's 60 runs are a reasonable budget for a dataset this size, but a complex one, with many non-linear interactions, might need more than 200. The steps run one after another, and the slowest are the search ones: in Step 05, GradientBoosting's grid alone took 678 seconds, a little over 11 minutes. If your pipeline takes hours, look at parallel tasks with Airflow or Prefect.

MAPE works with these prices, which go from about $15,000 to $500,000 and are never zero. With values close to zero the division blows up, and if large errors are what worries you, use RMSE.

### What the parity test costs

The test fits in a few lines, but it asks for something in return. Every training run has to leave behind some raw rows with their predictions, and the API has to load the same module and the same scikit-learn version that produced them.

Almost everything else can wait. This project took months to reach this state, and you don't need to implement all of it on the first day. Start by versioning with git and a `requirements.txt`, and write a few smoke tests, with this one among the first. After that come Docker, CI, MLflow, and monitoring, in that order. My rule is the simplest system that meets the requirements, but first check that it meets them.

With the test in place, when someone brings you a model that's 3.4 points better, you'll be able to tell them whether those points make it to the API.

## References and resources

**Books:**
- Géron, A. (2022). *Hands-On Machine Learning with Scikit-Learn, Keras & TensorFlow* (3rd ed.). O'Reilly. Chapter 2 is the base of this project: the California Housing dataset, the feature engineering, and the model selection. The book focuses on the model, and this series adds the production infrastructure.
- Huyen, C. (2022). *Designing Machine Learning Systems*. O'Reilly. Chapter 7 deals with deployment and the danger of keeping two pipelines; Chapter 8, with drift and monitoring; Chapter 10, with infrastructure, including feature stores. If you only read one book about MLOps, make it this one.
- Lakshmanan, V., Robinson, S., & Munn, M. (2020). *Machine Learning Design Patterns*. O'Reilly. Chapter 6 collects the reproducibility patterns, including Transform.

**Tools:** [MLflow](https://mlflow.org/) for the registry and experiments, [Weights & Biases](https://wandb.ai/) for the sweeps, [Hydra](https://hydra.cc/) for configuration, [FastAPI](https://fastapi.tiangolo.com/) for the API, [Streamlit](https://streamlit.io/) for the frontend, [Google Cloud Storage](https://cloud.google.com/storage) for the artifacts, [Evidently AI](https://evidentlyai.com/) for drift, and [Docker](https://www.docker.com/) for the containers.

**Repository:** [github.com/carlosjimenez88M/mlops-hand-on-ML-and-pytorch](https://github.com/carlosjimenez88M/mlops-hand-on-ML-and-pytorch/tree/cap2-end_to_end/cap2-end_to_end)
- `/api`: FastAPI with the cascading fallback, and the preprocessing that needs replacing
- `/src`: the modular pipeline (01-07) with MLflow tracking
- `/tests`: tests for Step 01 and shared fixtures
- `/.github/workflows` (at the root of the repository): CI, training, promotion, and drift

**Author:** Carlos Daniel Jiménez
**Email:** danieljimenez88m@gmail.com
**LinkedIn:** [linkedin.com/in/djimenezm](https://www.linkedin.com/in/djimenezm)
**Date:** January 2026

## Navigation

**[← Part 2: From a Price Back to Its Data with MLflow](/post/anatomia-pipeline-mlops-part-2-en/)** | **[← Part 1: Pipeline and Orchestration](/post/anatomia-pipeline-mlops-part-1-en/)**

**Complete series:**
1. [Part 1: Pipeline and Orchestration](/post/anatomia-pipeline-mlops-part-1-en/)
2. [Part 2: From a Price Back to Its Data with MLflow](/post/anatomia-pipeline-mlops-part-2-en/)
3. Part 3: Testing, Serving Skew, and Production Readiness (current)

**Repository:** [github.com/carlosjimenez88M/mlops-hand-on-ML-and-pytorch](https://github.com/carlosjimenez88M/mlops-hand-on-ML-and-pytorch/tree/cap2-end_to_end/cap2-end_to_end)

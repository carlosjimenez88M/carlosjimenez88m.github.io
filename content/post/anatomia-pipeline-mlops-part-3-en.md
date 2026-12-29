---
translationKey: "mlops-anatomy-3"
title: "Anatomy of an MLOps Pipeline - Part 3: Testing, Serving Skew, and Production Readiness"
date: 2026-01-13
draft: false
tags: ["mlops", "testing", "production", "data-drift", "monitoring"]
categories: ["MLOps", "Engineering"]
author: "Carlos Daniel Jiménez"
description: "Part 3: Model selection, testing, training/serving skew measured and fixed, data drift, model monitoring, and a production readiness checklist."
series: ["Anatomy of an MLOps Pipeline"]
aliases:
  - /mlops/anatomia-pipeline-mlops-part-3-en/
readerGuide:
  summary: "What should happen after the model is trained? This part examines selection, testing, drift, monitoring, and the operational checks needed to maintain a deployed system."
  scope: "Engineering patterns and examples. Choose evaluation criteria and monitoring thresholds for the application and its failure costs."
---

> **Complete MLOps Series:** [← Part 1: Pipeline](/post/anatomia-pipeline-mlops-part-1-en/) | [← Part 2: Deployment](/post/anatomia-pipeline-mlops-part-2-en/) | **Part 3 (current)**

<a name="model-strategies"></a>
## 11. Model and Parameter Selection Strategies

### The Complete Flow: Selection → Sweep → Registration

This pipeline implements a **three-phase strategy** for model optimization, each with a specific purpose:

```
Step 05: Model Selection
├── Compares 5 algorithms with GridSearch (from 9 to 300 combos/model)
├── Objective: Compare model families (Random Forest vs Gradient Boosting vs ...)
├── Primary metric: MAPE (Mean Absolute Percentage Error)
└── Output: Best algorithm + its best grid parameters

Step 06: Hyperparameter Sweep
├── Optimizes ONE algorithm, the one set in config.yaml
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

**Why three separate steps?** A 60-run sweep for each of the 5 algorithms would be 300 runs, most of them spent on models you're going to discard. First decide **strategy** (which algorithm), then **tactics** (which hyperparameters).

---

### Step 05: Model Selection - Algorithm Comparison

#### The 5 Candidate Models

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

**Why these models:**

1. **RandomForest**: Tree ensemble, robust, handles non-linearities
2. **GradientBoosting**: Sequential boosting, often more accurate than RF but slower to train
3. **Ridge**: Linear regression with L2 regularization, fast, interpretable
4. **Lasso**: Linear regression with L1 regularization, does feature selection
5. **DecisionTree**: Simple baseline, useful for comparison

**What's missing (deliberately):**
- **XGBoost/LightGBM**: Not included to reduce dependencies, but easy to add
- **Neural Networks**: Overkill for this problem (20k samples, tabular features)
- **SVR**: Very slow on large datasets, doesn't scale well

#### Parameter Grids: Initial GridSearch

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

In total: 180 + 300 + 9 + 9 + 96 = **594 combinations**, or 2,970 fits with 5 folds.

#### Grid Design Decisions

**1. RandomForest: Focus on Overfitting Control**

```python
"max_depth": [10, 15, 20, 25, None],
"min_samples_leaf": [1, 2, 4],
```

**Reasoning:** Random Forest tends to overfit on small datasets. `max_depth` and `min_samples_leaf` control how far each tree grows: a **lower** `max_depth` and a **higher** `min_samples_leaf` keep the model from memorizing noise.

**None in max_depth:** Allows unlimited depth trees. Useful when the dataset has complex patterns requiring deep splits.

**2. GradientBoosting: Balance Learning Rate vs N_estimators**

```python
"n_estimators": [50, 100, 150, 200],
"learning_rate": [0.01, 0.05, 0.1, 0.15, 0.2],
```

**Classic trade-off:**
- **Low learning rate (0.01) + many estimators (200):** Slow but accurate learning
- **High learning rate (0.2) + few estimators (50):** Fast but may diverge

GridSearch explores both extremes.

**subsample < 1.0:** Stochastic Gradient Boosting. Only uses 80-90% of data in each iteration, reduces overfitting.

**3. Ridge/Lasso: Alpha in Logarithmic Scale**

```python
"alpha": [0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0, 500.0],
```

Alpha controls regularization:
- **Low alpha (0.01):** Almost no regularization, complex model
- **High alpha (500):** Strong regularization, simple model (coefficients close to 0)

Logarithmic scale covers the space more uniformly than linear scale.

**Lasso vs Ridge:**
- **Lasso (L1):** Forces coefficients to **exactly 0** → automatic feature selection
- **Ridge (L2):** Small coefficients but **not zero** → keeps all features

If Lasso wins, it may be a sign that some features are noise.

**4. DecisionTree: Comparison Baseline**

A single tree has high variance and overfits easily, but it serves to:
- Verify that the pipeline works correctly
- Set a floor: if RandomForest and GradientBoosting, which combine many trees, don't beat a single one, something's wrong

#### Training Function with GridSearch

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

#### Critical Decisions

**1. Scoring: neg_mean_absolute_error**

```python
scoring='neg_mean_absolute_error'
```

**Why MAE and not RMSE or R²?**

- **MAE (Mean Absolute Error)**: Penalizes errors linearly
- **RMSE**: Penalizes errors quadratically (large errors weigh much more)
- **R²**: Relative metric, difficult to interpret in business terms

With hypothetical numbers:
- MAE = $15,000 → "The model is off by $15k on average"
- R² = 0.85 → What does this mean for the business?

**neg_mean_absolute_error:** GridSearchCV always **maximizes** the score. Since a lower MAE is better, scikit-learn negates it: maximizing `-MAE` is the same as minimizing MAE. That's why the function above flips the sign back when it saves the results.

**2. Cross-Validation: 5 Folds**

```python
cv=5
```

**Why 5 and not 10?**

- **5-fold:** Balance between bias and variance
  - Each fold has 80% training, 20% validation
  - Faster than 10-fold (2x fewer fits)

- **10-fold:** Less bias but higher computational cost
  - Useful when you have few samples (<1000 samples)

With 16,512 training samples, 5-fold is sufficient.

**3. return_train_score=True**

```python
return_train_score=True
```

This logs the score on **training set** in addition to validation set. Allows detecting overfitting:

```python
# Both are MAE, so lower is better: overfitting shows up as a
# train error much lower than the validation error.
ratio = cv_metrics['mean_test_score'] / cv_metrics['mean_train_score']
if ratio > 1.5:
    print(f"WARNING: validation MAE is {ratio:.2f}x train MAE")
```

With the values Step 05 saved for its winner (train MAE of 16,663.88 and validation MAE of 30,908.51), it prints:

```
WARNING: validation MAE is 1.85x train MAE
```

The 1.5 threshold is an arbitrary cutoff, not a standard. A gap like that doesn't disqualify the model on its own, because what counts is the validation error, but it does tell you there's room to regularize.

**4. n_jobs=-1: Parallelization**

```python
n_jobs=-1
```

Uses all available CPU cores. On an 8-core machine, 180 combinations × 5 folds = 900 fits are distributed in parallel.

If each fit took 2 seconds (a hypothetical figure, to get an idea):

- **Without parallelization:** 900 fits × 2s = 30 minutes
- **With 8 cores:** ~4 minutes, assuming a perfect split

#### Evaluation Metrics: Beyond MAPE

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

**Why 4 Variants of MAPE:**

**1. MAPE (Mean Absolute Percentage Error)**

```python
mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
```

**Problem:** Biased towards low values.

- If you predict $500k and the actual value is $510k → error = 2%
- If you predict $100k and the actual value is $110k → error = 9%

Both are off by $10k, but MAPE penalizes the second more.

**2. SMAPE (Symmetric MAPE)**

```python
smape = np.mean(np.abs(y_true - y_pred) / ((np.abs(y_true) + np.abs(y_pred)) / 2)) * 100
```

Uses the average of `y_true` and `y_pred` in the denominator:
- Range: 0-200% (vs 0-∞% for MAPE), so one huge overprediction can't blow up the average
- Despite the name, it isn't perfectly symmetric: for the same error in dollars, it penalizes underprediction a bit more

**3. wMAPE (Weighted MAPE)**

```python
wmape = np.sum(np.abs(y_true - y_pred)) / np.sum(np.abs(y_true)) * 100
```

Total sum of errors divided by total sum of actual values. Cheap houses stop dominating the result, because each error weighs what it's worth in dollars.

**Used in Step 06 (Sweep)** as the metric to optimize, because it's more stable than MAPE when prices vary a lot. The registered RandomForest comes from an earlier sweep, `f73ao31m`, which still minimized plain MAPE.

**4. Median APE**

```python
median_ape = np.median(np.abs((y_true - y_pred) / y_true)) * 100
```

Median instead of mean. Robust to outliers.

Hypothetical example: 95% of predictions miss by 4% and the other 5% miss by 60%:
- **MAPE:** 6.8% (the average includes the outliers)
- **Median APE:** 4% (the outliers don't move the median)

**Within-X% Metrics**

```python
within_5pct = predictions_within_threshold(y_true, y_pred, 0.05)
# Percentage of predictions with error <5%
```

**Business interpretation:** "45% of our predictions are within ±10% of the actual value." That's the figure for Step 05's winner, and stakeholders find it easier to read than "MAPE = 16.98%".

#### Step 05 Output

The step saves its winner in `best_model_summary.yaml`. This is the saved file, without the 5-fold deviations:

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

**GradientBoosting won**, with a MAPE of 16.98%. The file only keeps the winner's metrics, so I can't give you the other four models' numbers.

#### The Model That Continues Isn't the One That Won

Step 06 doesn't read this result. It tunes whichever algorithm `config.yaml` sets, and there it says `best_model_type: "RandomForest"`. That's the model that was tuned, registered, and used in the rest of this series:

| Test metric | GradientBoosting (Step 05) | RandomForest (Step 06, registered) | GradientBoosting (later sweep) |
|---|---:|---:|---:|
| MAPE | 16.98% | 20.40% | 16.55% |
| RMSE | 46,096.55 | 53,277.02 | 45,076.44 |
| MAE | 30,165.95 | 36,119.02 | 29,325.18 |
| R² | 0.8378 | 0.7834 | 0.8449 |

GradientBoosting scored better both times, before and after the sweep. The repo doesn't record why RandomForest was kept, so I won't make up a reason. If you reproduce this pipeline, the numbers say to change `best_model_type` to `GradientBoosting`.

---

### What This Strategy Achieves

**Without model selection:**
- "I used Random Forest because everyone uses it"
- You have no evidence of how it compares with Gradient Boosting

**With model selection:**
- "I compared 5 algorithms with 5-fold CV. GradientBoosting won with a MAPE of 16.98%. Here's the saved summary."
- You have the evidence, and also a way to notice when a later decision doesn't follow it

Comparing isn't enough: **you have to connect the result to the next step, or write down why you didn't.** One line in `config.yaml` with the reason would have been enough here.

---

<a name="testing"></a>
## 12. Testing: Fixtures, Mocking and Real Coverage

### Why Testing ML Is Different

Tests in ML are not like tests in web apps. You can't do:

```python
def test_model_predicts_correct_value():
    model = load_model()
    assert model.predict([[1, 2, 3]]) == 452600.0  # ERROR: This is absurd
```

A trained model with a fixed seed is deterministic, but its exact number changes every time you retrain with other data or other hyperparameters. Pinning it in a test only tells you that something changed, not that something broke.

**What you CAN test:**

1. **Data contracts:** Inputs/outputs have correct types
2. **Invariants:** Predictions are in expected range
3. **Reproducibility:** Same input → same output (with fixed seed)
4. **Pipeline integrity:** Steps run without exploding
5. **Integration:** Components communicate correctly

### conftest.py: Shared Fixtures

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

### Imputation Test: Data Contracts

The two tests use the previous fixture and Step 02's real class:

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

### Integration Test: Step 02 from Bucket to Bucket

An integration test doesn't need the real cloud. An in-memory bucket is enough: what the step uploads can be downloaded and inspected. This one covers Step 02 only, not the seven steps:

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

### Real Coverage

This is the repo's suite, run on a clean copy, with no cloud credentials and no network. The variables are dummies: without `GCS_BUCKET_NAME`, Step 01's configuration fails on import and pytest doesn't even collect the tests.

```bash
GCS_BUCKET_NAME=test-bucket GCP_PROJECT_ID=test-project \
WANDB_PROJECT=test WANDB_MODE=disabled \
pytest tests --cov=src --cov-report=term
```

The coverage table and the final line:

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

**The two failures** come from the environment: one test needs Docker installed and the other expects the trained model, which isn't in git. The skipped one downloads the dataset from GitHub.

**The 80% is misleading.** Look at the table: only Step 01 appears. By default, coverage leaves out the files that no test imports when they live in folders without `__init__.py`, and here those are Steps 02 to 07. With `include_namespace_packages = true` in the `[report]` section of the coverage configuration, the same suite gives:

```
TOTAL                                                              2661   2423     9%
```

**9%**, with Steps 02 to 07 at zero. Several tests in the suite do talk about imputation or feature engineering, but they exercise pandas and scikit-learn directly, not the pipeline's classes. The API has its own tests, and they don't start from a clean clone: a `models/` rule in `.gitignore` left `app/models/schemas.py` out of git.

### What This Achieves

**Without tests:** "I think it works, I ran the notebook once and it didn't explode."

**With tests, and an honest look at coverage:** "Step 01 is covered. Steps 02 to 07 and the API aren't, and I know where to start."

Tests **don't guarantee the model is good**. They only vouch for the code they actually run, so before trusting the percentage, look at which files it includes.

---

<a name="production-patterns"></a>
## 13. Production Patterns Nobody Tells You About

### The Real Problem of Serving

Here's what few tutorials tell you: training the model is the short part. The long part is making that model serve reliable predictions, day after day, without exploding.

ML courses end with `model.save('model.pkl')`. The reality of production starts with questions like:

- What if the model needs a trained KMeans to generate features?
- Do you save the KMeans too? What if it weighs 500MB?
- How do you guarantee that preprocessing in production is EXACTLY the same as in training?
- What if the data distribution changes and your model starts failing silently?

This pipeline answers some of these questions well and got one of them wrong, the most expensive one. Let's dissect them.

---

### 13.1. The Transform Pattern: What the Synthetic KMeans Trick Gets Wrong

**Context:** In Step 03 (Feature Engineering), the pipeline trains a KMeans on latitude/longitude. In the saved run it used 2 clusters, the value with the highest silhouette (0.7562). The final model needs `cluster_label` as a feature.

**Classic problem:**

```python
# During training
kmeans = KMeans(n_clusters=2, random_state=42)
kmeans.fit(X_geo)  # Trains on the 20,640 districts in the dataset
df['cluster_label'] = kmeans.predict(X_geo)

# Train the model
model.fit(df, y)

# Now what? How do you get that kmeans to the API?
```

**The tempting solution:** don't take it anywhere. Rebuild it in the API and save yourself an artifact to store, version, and keep in sync with the model. That's what this project does in `api/app/core/preprocessor.py`:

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

It looks elegant: zero extra artifacts and an API that doesn't depend on anything. The problem is that **this isn't the training KMeans. It's a different one.** The only thing they share is `random_state=42`:

| | Training | API |
|---|---|---|
| Data | 20,640 real districts | 950 uniform random points + 50 on five cities |
| Clusters | 2 | 10 |
| Coordinate order | latitude, longitude | longitude, latitude |

A seed fixes the algorithm's random choices, not its result. With other data and another number of clusters, cluster 1 in the API has nothing to do with cluster 1 in training.

**How different are they?** A local comparison on the public dataset, with a RandomForest that reproduces the saved run's metrics exactly, gives:

- **98.2%** of the districts get a different label than in training.
- Part of that is just numbering, so the comparison was repeated with the pairing of labels that favors the API the most. Even then, **19.9%** don't match.

And this is what it does to the predictions on the test set:

| What the model receives | MAPE |
|---|---:|
| Features prepared as in training | 20.40% |
| Same features, but with the API's synthetic `cluster_label` | 20.44% |
| Everything the API's preprocessor produces, as written | **107.01%** |

The second row looks reassuring, and it's a trap. The MAPE barely moves because this model hardly uses the feature: `cluster_label` has an importance of 0.0048, against 0.4083 for `median_income`. The trick isn't right, it's just wrong somewhere that weighs very little. In a model that did rely on its clusters, there'd be no such cushion.

The third row is another problem, a much bigger one, and it's the subject of the next section.

**What the Transform pattern really says**

The name comes from *Machine Learning Design Patterns*, by Lakshmanan, Robinson, and Munn (O'Reilly, 2020, Chapter 6), and it means the opposite of rebuilding: the transformations, with everything they learned from the training data, are saved **together with the model**, so that they're applied automatically at prediction time.

A fitted KMeans is learned state, just like the means of a `StandardScaler` or the categories of a `OneHotEncoder`. **Learned state gets saved. It doesn't get recreated.**

**What can you recompute in the API, then?** Whatever learns nothing from the data:

- **You can recompute:** ratios between columns, `log1p`, parts of a date. They only depend on the row.
- **You have to save:** medians for imputation, scalers, encoders, clusters, PCA, target encoding. They depend on the training set.

And the usual excuses for not saving it don't hold up here. In the fix you'll see below, the complete fitted preprocessing takes 87 KB out of a 23.5 MB file. It travels inside the same artifact as the model, so they can't get out of sync. Transforming one row took about 4 ms on a laptop.

---

### 13.2. Training/Serving Skew: The Silent Killer

**Training/serving skew** is when the features the model receives in production aren't built the same way as the ones it was trained on. Huyen warns about it in Chapter 7: keeping two separate pipelines, one for training and one for inference, is a common source of bugs.

**The textbook example** (hypothetical, it's not from this project):

```python
# In your training notebook
df['total_rooms_log'] = np.log1p(df['total_rooms'])

# 6 months later, someone implements the API
# (without reading the complete notebook)
features['total_rooms_log'] = np.log(features['total_rooms'])  # BUG: log vs log1p

# With 880 rooms the difference is 0.001 and nobody notices.
# With 0 rooms, log1p gives 0 and log gives -inf.
```

**How this project fell into it**

I'd love to tell you that this pipeline avoids the problem. It doesn't. Preprocessing is written twice, in two classes that don't know about each other:

| Transformation | Training (`feature_engineer.py`) | API (`preprocessor.py`) |
|---|---|---|
| 8 numeric columns | median imputation + `StandardScaler` | raw values |
| `ocean_proximity` | `OneHotEncoder` | one-hot written by hand, same columns |
| `cluster_label` | KMeans fitted on the real data | synthetic KMeans |

The model learned with standardized columns, where `total_rooms` is measured in standard deviations from the mean. The API sends it an 880. For the trees, 880 standard deviations and 80 standard deviations are the same thing: a value beyond every threshold they know.

You can see it by asking for a price. This is a real district from the dataset, next to San Francisco Bay, whose recorded value is 452,600:

- With `total_rooms=880`, the API's path answers **$352,009.54**.
- With `total_rooms=80`, it answers **$352,009.54**. The same, to the cent.

On the full test set, that's the 107.01% from the table: on average, the error is larger than the price of the house itself. And nothing fails. There's no exception, `/health` says everything is fine, and the response is a price that looks reasonable. **That's why it's called silent.**

**The fix: a single artifact**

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

Training fits it, joins it to the model, and saves **both in one file**:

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

And the API stops having a preprocessor of its own. It loads the file and passes it the raw row. This script runs in a separate process and compares both paths over the 4,128 rows of the test set:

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

The output:

```
API preprocessor as written: MAPE 107.01%
Serialized pipeline:         MAPE 20.40%
Largest gap vs. training:    $0.00
total_rooms=880: API $352,009.54 | pipeline $405,361.77
total_rooms=80: API $352,009.54 | pipeline $391,743.37
```

From 107.01% to 20.40%, and not a single cent of difference from the predictions made during training. The number of rooms matters again, too.

Three notes before you copy it:

- The measurement is local, on a model that reproduces the saved run exactly (MAPE of 20.40%, RMSE of 53,277.02). To get that, `KMeans` uses its default initialization, the one the pipeline had at the time of that run. The API in the repo still uses `HousingPreprocessor`, so this is the change it needs, not something it already does.
- `joblib` stores a reference to your class, not its code. The API needs `features.py` in its image, and the same scikit-learn version you trained with.
- The script keeps the repo's order, which fits the preprocessing before splitting the data, so that it can be compared against the saved run. In a new project, call `fit` with `X_train` only, so the test set doesn't leak into the means.

**The test that would have caught it**

A single test is enough to protect this: the served predictions must be the training ones.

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

With the serialized pipeline, it passes. If you run the same comparison through the API's current preprocessor, it fails like this:

```
E       Not equal to tolerance rtol=1e-06, atol=0
E       
E       Mismatched elements: 4128 / 4128 (100%)
```

**The mantra:**

"If you can't import it, you can't trust it." If your preprocessing is copy/pasted between training and serving, **you've already lost**. And importing the code isn't enough either: you also have to load what that code learned.

---

### 13.3. Data Drift: The Enemy This Project (Still) Doesn't Monitor

Now let's talk about what this project only has halfway but is critical for production systems.

**Data drift** is when the distribution of your features in production changes compared to training.

The repo includes a script that calculates PSI (`scripts/monitor_drift.py`) and a workflow that runs it every week. The catch is what they compare: by default, `train.parquet` against `test.parquet`. Both come from the same split of the same dataset, so that check can't find drift. The piece that's missing is saving the API's real requests and comparing those.

Huyen covers this in Chapter 8 ("Data Distribution Shifts and Monitoring"). There are three types. The training values are real, from the 1990 census that this dataset comes from. The production ones are **hypothetical**.

**1. Covariate Shift:** the inputs change, but not their relationship with the price.

```python
# Training data (1990 census), median_income in tens of thousands of dollars
#   mean = 3.87

# Hypothetical production data, after years of rising wages
#   mean = 5.50

# The model receives many more high-income districts than it saw in training
```

**2. Label Shift:** the distribution of what you predict changes.

```python
# Training data (1990 census)
#   mean median_house_value = 206,856

# Hypothetical production data, after a real estate boom
#   mean median_house_value = 400,000

# A RandomForest averages prices it has already seen:
# it can't predict above the highest one in training
```

**3. Concept Drift:** the relationship between features and target changes.

```python
# Hypothetical: with remote work, being near the ocean stops
# raising the price as much as it did in 1990

# What the model learned about 'NEAR OCEAN' is obsolete,
# even if the inputs look the same
```

**How to detect drift:**

The examples use the files from the previous section: the training rows as the reference and the test rows as "production", with a simulated income increase so there's something to detect.

**Options 1 and 2: Kolmogorov-Smirnov and Population Stability Index (PSI)**

KS is a statistical test. PSI, widely used in banking, compares the proportion of data in each bin. The usual reading is:

- PSI < 0.1: no significant drift
- PSI between 0.1 and 0.2: moderate drift
- PSI >= 0.2: significant drift, look into it and consider retraining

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

Look at the second row. With a 10% increase, KS shouts (p = 1.2e-19) and PSI doesn't flinch (0.03). With thousands of rows, KS detects differences that are real but small, so a `p < 0.05` alert would go off all the time. That's why I'd use PSI for the alert and KS to investigate.

**Option 3: Evidently AI**

If you don't want to write each test, Evidently picks one per column and builds the report (this is the API from version 0.7 on):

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

One column out of ten, the one with the simulated shift. The HTML shows the test used, the score, and the distributions for each column. To produce a report you don't need a database, only the two tables.

**When to add drift detection:**

Start saving the API's inputs **from Day 1**. It's cheap, and without them there'll be nothing to compare. The alerts can wait, because:
- You need enough traffic for each bin to have data
- There are false positives at the beginning (people testing the API with made-up data)

As a rule of thumb, **turn on the alerts when:**
- You have several weeks of real traffic
- You observe that production MAPE > test set MAPE
- The model has been in production for months without retraining

**Example alerting:**

```python
# W&B logger extension (what you would add to wandb_logger.py)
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

**The cost of NOT monitoring drift:**

Without drift detection, your model **fails silently**. Nobody notices until:

- A customer complains: "Your predictions are very wrong lately"
- You calculate retrospective MAPE and discover it doubled
- You've spent 3 months serving garbage predictions

With a weekly check on real data, you find out **within a week**, not months later.

---

### 13.4. Model Monitoring: Beyond Accuracy

This project's W&B Logger (`api/app/core/wandb_logger.py`) logs basic metrics:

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

**This is a good start, but incomplete.** These numbers are saved, but nothing compares them with training, and the skew from Section 13.2 was right there: on the test set, the mean prediction goes from 205,502 with the correct features to 313,737 through the API's path. Watching `prediction/mean` against that baseline would have been enough to get suspicious.

In real production, you also need to monitor:

#### 1. Business Metrics (most important)

They need the actual price, which usually arrives later. When you have it:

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

#### 2. Prediction Distribution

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

#### 3. Input Feature Distribution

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

#### 4. Error Patterns

Does the model consistently fail on certain segments? With the pipeline and the test set from Section 13.2:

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

The overall 20.40% hides that the model misses more in the inland districts than near the coast. And look at `ISLAND`: 50.45% is alarming until you see that it's **a single row**. Always publish the count next to the error.

#### 5. Latency Percentiles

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

**Recommended dashboard (W&B or Grafana).** This is an illustrative layout, not a screenshot: the blanks are what you'd have to fill in with production data, and the baselines are the real ones from the test set.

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

---

### 13.5. Cascading Fallback: Resilience When Loading the Model

This project does implement a resilience pattern well: when it starts, the API looks for the model in several places, in order, until it finds one. I call it a cascading fallback. Don't confuse it with the *Cascade* pattern from *Machine Learning Design Patterns*, which is something else: splitting a problem into several chained models.

Look at the `ModelLoader` in `api/app/core/model_loader.py` (simplified):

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

**What does this achieve?**

**Resilience to failures:**
- MLflow server down at startup → API loads the model from GCS
- GCS doesn't respond → API uses the local model
- Once the model is in memory, MLflow or GCS can go down without affecting predictions

It has a cost: the three sources may hold different versions, and the API would start with an old model without complaining. That's why it matters that each response is logged with its `model_version`.

**Deployment flexibility:**
- **Production:** Uses MLflow (robust versioning)
- **Staging:** Uses GCS (simpler)
- **Local development:** Uses local file (no credentials)

**Same code, three environments:**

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

**What's missing (and you should add):**

#### 1. Circuit Breaker Pattern (Only If You Query MLflow More Than Once)

The API loads the model a single time, at startup. **It doesn't query MLflow for each prediction**, so today a circuit breaker would protect nothing. It'd make sense if you added a task that checks every so often whether there's a new version:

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

**Why:** without it, each check against a downed MLflow waits for the whole timeout. With it, after five failures it stops trying until the server has had time to recover, and the API keeps serving the model it already has.

#### 2. Retry with Exponential Backoff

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

**Why:** GCS can have transient failures (rate limiting, network blips). Automatic retry prevents a momentary failure from bringing down your API.

#### 3. Timeout Configuration

The loader doesn't set any timeout, so MLflow's defaults apply: 120 seconds per HTTP request and up to 7 retries. With the server down, your API can take minutes to start before trying GCS. You can change it without touching the code:

```bash
docker run -e MLFLOW_HTTP_REQUEST_TIMEOUT=10 \
           -e MLFLOW_HTTP_REQUEST_MAX_RETRIES=2 \
           -e MLFLOW_MODEL_NAME=housing_price_model \
           housing-api
```

**Why:** A short timeout fails fast and moves on to the next source.

#### 4. Health Check Endpoint

The API already has `/health`, which says whether the model is loaded. What's missing is one that also checks the dependencies. `settings` and `model_loader` are the API's own:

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

**Why:** It tells you, the person on call, what's broken. If MLflow is down but the model is already in memory, the API is "degraded" but functional. For that same reason, leave `/health` as the probe that Cloud Run or Kubernetes uses: you don't want them to restart a healthy API because MLflow went down.

---

### 13.6. Feature Store Anti-Pattern: When You DON'T Need One

Feature Stores (Feast, Tecton, Databricks) are very popular, and Huyen covers them in Chapter 10, among the infrastructure tools. But for a project with one model and few features, they're usually **overkill**.

**When you DO need a Feature Store:**

1. **You reuse features across multiple models**
   - Example: `customer_lifetime_value` is used in 10 different models
   - Without feature store: Each model recalculates the same feature (waste)
   - With feature store: Calculate once, serve many times

2. **You need features with different freshness**
   - Batch features: Calculated daily (credit score)
   - Real-time features: Calculated per request (current location)
   - Feature store orchestrates both

3. **Many teams share features and skew is hard to control**
   - Feature store gives training and serving the same definition of each feature

**When you DON'T need a Feature Store (like this project):**

1. **All features are computed on-the-fly**
   - This project: Features are straightforward (lat, lon, income, age)
   - The rest is scaling, one-hot, and `cluster_label`, and they fit inside the serialized pipeline
   - No complex aggregations like "average income in last 30 days"

2. **Single model consumes the features**
   - No reuse across models
   - Feature store would add complexity without benefit

3. **Latency isn't tight**
   - Transforming a row and predicting took about 10 ms on a laptop
   - If you needed much less than that, pre-computing features would be worthwhile

**Real cost of a Feature Store:**

- **Infrastructure:** Redis/DynamoDB for serving, Spark for batch processing
- **Cost:** Servers that stay on even when there's no traffic
- **Complexity:** Another system to monitor, debug, operate

**Lightweight alternative:** the pipeline from Section 13.2, which computes the features on-the-fly with the state it learned in training:

```python
pipeline = joblib.load("housing_pipeline.joblib")
prediction = pipeline.predict(raw_row)  # scales, encodes, clusters, and predicts
```

It solves the skew without adding another system.

**When to reconsider:**

- If you add features like "average house price in zipcode" (requires DB query)
- If preprocessing starts to weigh in your response time
- If you add a second model that reuses a good part of the features

Until then, YAGNI (You Ain't Gonna Need It).

---

### 13.7. Production Readiness: An Honest Checklist

After going through the code and running it, here's the **real** state of this project:

#### What This Project Does Well

1. **Complete versioning**
   - Models in MLflow Registry with metrics, parameters, and tags
   - Data artifacts in GCS
   - Code in git
   - Config in versioned YAML

2. **Reproducibility**
   - Fixed seeds (`random_state=42`)
   - Pinned dependencies (`uv.lock`)
   - The metrics of the saved run can be reproduced exactly from the public dataset

3. **CI and controlled promotion**
   - Pushes to the main branches and pull requests run lint, tests, and an MLflow check
   - Training, registering, and testing the API image is launched by hand from GitHub Actions
   - Promoting to Production is manual too, with minimum R² and maximum MAPE thresholds

4. **API Design**
   - Pydantic validation
   - Cascading fallback (MLflow→GCS→Local)
   - Lifespan management (load model once, not per request)
   - Batch prediction support

5. **Observability (Basic)**
   - W&B logging of predictions, with the model version
   - Response time tracking

#### What's Missing (And When To Add It)

1. **A Single Preprocessing for Training and Serving** [MISSING]
   - **Impact:** Critical (107.01% MAPE as served, versus 20.40%)
   - **Cost:** Low (serialize the pipeline and add the parity test, Section 13.2)
   - **When:** Before serving a single prediction

2. **Tests for Steps 02 to 07 and for the API** [MISSING]
   - **Impact:** High (coverage of `src/` is 9%)
   - **Cost:** Medium
   - **When:** Now, starting with the preprocessing

3. **Data Drift Detection** [HALFWAY]
   - **Impact:** High (model fails silently)
   - **Cost:** Medium (save the API's inputs and compare them with training)
   - **When:** Save the inputs from Day 1, alerts once there's traffic

4. **Model Performance Tracking** [MISSING]
   - **Impact:** High (don't know if model degrades)
   - **Cost:** Low (extend W&B logger)
   - **When:** As soon as you have actual prices to compare

5. **Automated Deployment and Rollback** [MISSING]
   - **Impact:** Medium (deploying to Cloud Run is a script you run by hand, and so is going back to an earlier version)
   - **Cost:** Medium
   - **When:** When you deploy often enough for it to hurt

6. **Advanced Monitoring Dashboards** [MISSING]
   - **Impact:** Medium (better debugging)
   - **Cost:** Medium (Grafana + Prometheus)
   - **When:** When more than one person is on call

7. **Circuit Breakers** [MISSING]
   - **Impact:** Low today (the model is loaded only once)
   - **Cost:** Low (`circuitbreaker` library)
   - **When:** If you query MLflow while serving

8. **Canary Deployments** [MISSING]
   - **Impact:** Low at this scale
   - **Cost:** High (requires traffic splitting)
   - **When:** If you deploy several times a week

9. **Feature Store** [MISSING]
   - **Impact:** None (features are lightweight)
   - **Cost:** High
   - **When:** Never, unless you add heavy features

**Overkill For This Project:**

- Multi-model orchestration (A/B testing)
- Real-time retraining
- Federated learning
- AutoML pipeline

#### Prioritized Recommendations

**FIRST (Correctness):**

1. Serialize the preprocessing together with the model and delete `HousingPreprocessor`
2. Add the parity test to CI
3. Commit `app/models/schemas.py` so the API's tests can run

**THEN (Stabilization):**

4. Cover Steps 02 to 07 with tests
5. Add the `/health/deep` endpoint, timeouts, and retry with backoff
6. Save each request with its prediction and model version

**WITH REAL TRAFFIC (Monitoring):**

7. Point the drift workflow at the real requests instead of `test.parquet`
8. Configure alerts in W&B when MAPE clearly exceeds the test set's (20.40%)
9. Decide what to do when PSI > 0.2: investigate first, retrain later

**IF IT GROWS (Optimization):**

10. Automate deployment and rollback
11. Add Redis for prediction caching (if latency is an issue)
12. Configure Grafana dashboard for business metrics

**DON'T Do (Until You Scale 10x):**

- Don't implement Feature Store
- Don't add Kafka streaming
- Don't use Kubernetes (Cloud Run is sufficient)
- Don't implement multi-model serving (until clear use case)

---

### 13.8. The Difference Between "Works" and "Works in Production"

You've probably run into models in production that have:

- Notebooks instead of modular scripts
- Models saved as `model_v3_FINAL_FINAL.pkl`
- Zero tests
- Manual deployment with `scp`
- No monitoring

This project has:

- Modular code
- MLflow Registry with numbered versions and aliases
- CI on each push, with tests that cover Step 01
- Scripted deployment to Cloud Run
- Basic W&B monitoring

And even so, its API multiplies the model's error by five. That's the difference between "works" and "works in production": **everything responds, nothing fails, and the predictions are wrong.**

Not all the gaps weigh the same. Advanced monitoring, circuit breakers, or canary deployments **only matter when you have real users and significant traffic**, and there's no need to optimize for problems you don't have yet. That the API receives the same features as the model matters from the first prediction.

My rule: the simplest system that meets the requirements, but first check that it meets them.

---

<a name="conclusions"></a>
<a name="conclusiones"></a>
## 14. Conclusions: MLOps As an Engineering Discipline

### What This Pipeline Implements (And Why It Matters)

This is not a scikit-learn tutorial. It's a complete system, from the raw data to the API, that implements:

1. **Complete versioning:** Data (GCS), code (git), models (MLflow), configuration (YAML)
2. **Reproducibility:** Same code + same config + same seed = same model
3. **Observability:** Structured logs, metrics in W&B, tracking in MLflow
4. **Testing:** a suite that covers Step 01 (80% of the files it imports, 9% of all of `src/`)
5. **CI/CD:** GitHub Actions with automated tests, and training and promotion launched by hand
6. **Deployment:** REST API with FastAPI, frontend with Streamlit, Docker Compose ready
7. **Data-backed decisions:** Every choice (imputation, K clusters, hyperparameters) has quantifiable metrics
8. **Production patterns:** cascading fallback when loading the model, and a pending lesson about the Transform pattern

### The Anti-Patterns It Avoids (That Kill Projects)

**X Notebooks in production:** Everything is modular and testable Python. Notebooks are great for exploration, terrible for reliable systems.

**X Hardcoded configuration:** config.yaml versioned in git. If you change a parameter, it's recorded in the commit, with date and author.

**X "I used median because yes":** Compared 4 imputation strategies with quantifiable metrics. The best one (iterative, with a RandomForest) got an RMSE of 48.80, versus 450.53 for the median and 65.48 for KNN.

**X Models as `final_v3_REAL_final.pkl`:** MLflow Registry with numbered versions and metadata. You know what hyperparameters and what metrics each version has.

**X "I don't know what hyperparameters I used 3 months ago":** Each registered version keeps its hyperparameters, its test set metrics, and the number of features.

**X Manual deployment with scp:** Docker + a script that builds the image and publishes it to Cloud Run. Somebody still has to launch it, but nobody copies files to a server.

**And one it didn't avoid, Training/Serving Skew:** Preprocessing is written twice and the two versions don't match. Section 13.2 shows what it costs and how to fix it.

### Conscious Trade-Offs (Because There Are No Perfect Solutions)

This project makes deliberate decisions. Here are the trade-offs and when to reconsider them:

**1. Cluster optimization independent of final model:**

Optimizes KMeans with silhouette score instead of cross-validation of complete model. **Faster but less rigorous.** Here it matters little, because `cluster_label` has an importance of 0.0048. Reconsider if clustering is one of your model's important features.

**2. 60 sweep runs in W&B:**

It's a reasonable budget for California Housing (medium dataset, ~20k samples). **You might need 200+ runs** on complex datasets with many non-linear interactions.

**3. Sequential pipeline without parallelization:**

Steps run one after another. The slowest are the search ones: in Step 05, GradientBoosting's grid alone took 678 seconds, a little over 11 minutes. If your pipeline takes hours, use Airflow/Prefect with parallel tasks.

**4. MAPE as primary metric:**

Works for this dataset (prices between roughly $15k and $500k, no zeros). **Doesn't work** if you have values close to zero (division by zero) or if you want to penalize large errors disproportionately (use RMSE).

**5. Data drift detection halfway:**

The repo calculates PSI, but between two pieces of the same dataset (Section 13.3). To make it useful, you have to save the API's inputs from Day 1 and compare those.

**6. Synthetic KMeans in the API:**

This was the trade-off that didn't pay off. It saved 87 KB and in exchange 98.2% of the districts get a different label (Section 13.1). The MAPE doesn't show it, but only because the model hardly uses that feature.

### What's Missing (And When To Add It)

The complete checklist is in Section 13.7. In order:

1. **Correctness, before serving anything:** a single serialized preprocessing and the parity test
2. **Stabilization:** tests for Steps 02 to 07, deep health check, timeouts, and retries
3. **Monitoring, with real traffic:** drift on the API's inputs and alerts on MAPE
4. **Optimization, if it grows:** automated deployment and rollback, caching, dashboards

**DON'T do (until you scale 10x):**
- Feature Store (features are lightweight)
- Kafka streaming (Cloud Run with HTTP is sufficient)
- Kubernetes (Cloud Run autoscales without complexity)
- Multi-model A/B testing (until clear use case)

### The Uncomfortable Truth About MLOps

Plenty of models never leave the notebook, and some of the ones that do reach production break without anyone noticing.

**Why?**

Not because the models are bad. It's because:

- The engineer who trained the model is no longer at the company
- Nobody knows what hyperparameters were used
- Preprocessing in production is different from training
- There are no tests, so every change breaks something
- Deployment depends on steps that only one person remembers
- There's no monitoring, model fails silently for months

This project avoids several of those problems and fell squarely into the third one. What made it possible to find it and measure it were basic software engineering principles:

- **Versioning:** The model, its parameters, and its metrics were saved
- **Reproducibility:** The same data and the same seed gave the same model
- **Observability:** There was a figure, 20.40%, to compare against

And what would have prevented it is the one that was missing: **a test comparing what's trained with what's served.**

### The Most Important Lesson

This project doesn't use the best model it tried. GradientBoosting got a MAPE of 16.98% and RandomForest, the one that's registered, 20.40%.

Those 3.4 points matter, and changing the algorithm is one line in `config.yaml`. But put them next to the other figure: **the preprocessing in the API costs almost 87 points.** No algorithm makes up for that.

That's why, before looking for a better model, I'd check that the system:

- Serves the same model you evaluated, with the same features
- Records which version answered each request
- Can go back to an earlier version, even if it's by hand
- Can be understood and modified by someone who didn't write it
- Logs enough information to debug problems

**An improvement in MAPE is worth nothing if it doesn't make it to the API.**

### Who This Post Is For

If you are:

- **Data Scientist** trying to take your first model to production → This is your roadmap
- **ML Engineer** explaining why "you can't just deploy the notebook" → Send this post
- **Engineering Manager** evaluating if your team does MLOps correctly → Use Section 13.7 as checklist
- **Student** wanting to learn MLOps beyond tutorials → This is real code, with its mistakes included

### The Next Step

This post is long because I didn't want to simplify. MLOps is complex. There are trade-offs in every decision.

But don't let complexity paralyze you. **Start simple, iterate, improve.**

1. **Week 1:** Basic versioning (git + requirements.txt)
2. **Week 2:** Basic tests (at least smoke tests)
3. **Week 3:** Docker for consistent deployment
4. **Week 4:** Basic CI (GitHub Actions running tests)
5. **Month 2:** MLflow for model registry
6. **Month 3:** Basic monitoring (W&B or Prometheus)

**You don't need to implement everything on Day 1.** This project took months to reach this state.

### The Last Word

**Being an MLOps engineer is not just training models—it's building systems where models are one more piece.**

What separates a research project from a production product is:

- **Order:** Everything in its place (not "works on my machine")
- **Testing:** What isn't tested, breaks (and here it broke right where there were no tests)
- **Observability:** If you can't measure it, you can't improve it (W&B + MLflow)
- **Reproducibility:** Today and in 6 months should give the same result (fixed seeds, Docker)
- **Automation:** Humans are bad at repetitive tasks (CI/CD)
- **Humility:** Recognizing what's missing and when to add it (Section 13.7)

This post doesn't teach you to be better at machine learning.

**It teaches you to be better at machine learning engineering.**

And that difference is what separates models in notebooks from models in production creating real value.

---

You don't need to implement everything in this post. If you're only going to take one thing with you, make it the parity test from Section 13.2. For the rest, use the Production Checklist (Section 13.7) to prioritize what you need and when.

---

## References and Resources

**Fundamental books:**
- Géron, A. (2022). *Hands-On Machine Learning with Scikit-Learn, Keras & TensorFlow* (3rd ed.). O'Reilly.
  - **Chapter 2:** Base of this project (California Housing dataset, feature engineering, model selection)
  - Focus on ML, this post adds production infrastructure
- Huyen, C. (2022). *Designing Machine Learning Systems*. O'Reilly.
  - **Chapter 7:** Model deployment and the danger of keeping two pipelines (Section 13.2 of this post)
  - **Chapter 8:** Data Distribution Shifts and Monitoring (Sections 13.3 and 13.4)
  - **Chapter 10:** Infrastructure and tooling, including feature stores (Section 13.6)
  - **Complete book:** If you only read one book about MLOps, make it this one
- Lakshmanan, V., Robinson, S., & Munn, M. (2020). *Machine Learning Design Patterns*. O'Reilly.
  - **Chapter 6:** Reproducibility patterns, including Transform (Section 13.1)

**Tools (with links to docs):**
- [MLflow](https://mlflow.org/): Model registry and experiment tracking
- [Weights & Biases](https://wandb.ai/): Sweep and experiment visualization
- [Hydra](https://hydra.cc/): Configuration management with composable configs
- [FastAPI](https://fastapi.tiangolo.com/): REST API framework with Pydantic validation
- [Streamlit](https://streamlit.io/): Interactive frontend for ML apps
- [Google Cloud Storage](https://cloud.google.com/storage): Artifact storage
- [Evidently AI](https://evidentlyai.com/): Data drift detection (recommended for production)
- [Docker](https://www.docker.com/): Containerization and reproducibility

**Complete repository:**
- [github.com/carlosjimenez88M/mlops-hand-on-ML-and-pytorch](https://github.com/carlosjimenez88M/mlops-hand-on-ML-and-pytorch/tree/cap2-end_to_end/cap2-end_to_end)
  - `/api`: FastAPI with cascading fallback, and the preprocessing that needs replacing
  - `/src`: Modular pipeline (01-07) with MLflow tracking
  - `/tests`: Tests for Step 01 and shared fixtures
  - `/.github/workflows` (at the root of the repository): CI, training, promotion, and drift

---

**Author:** Carlos Daniel Jiménez
**Email:** danieljimenez88m@gmail.com
**LinkedIn:** [linkedin.com/in/djimenezm](https://www.linkedin.com/in/djimenezm)
**Date:** January 2026

---

## Navigation

**[← Part 2: Deployment and Infrastructure](/post/anatomia-pipeline-mlops-part-2-en/)** | **[← Part 1: Pipeline and Orchestration](/post/anatomia-pipeline-mlops-part-1-en/)**

**Complete series:**
1. [Part 1: Pipeline and Orchestration](/post/anatomia-pipeline-mlops-part-1-en/)
2. [Part 2: Deployment and Infrastructure](/post/anatomia-pipeline-mlops-part-2-en/)
3. Part 3: Testing, Serving Skew, and Production Readiness (current)

**Repository:** [github.com/carlosjimenez88M/mlops-hand-on-ML-and-pytorch](https://github.com/carlosjimenez88M/mlops-hand-on-ML-and-pytorch/tree/cap2-end_to_end/cap2-end_to_end)

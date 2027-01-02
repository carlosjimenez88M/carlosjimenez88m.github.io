---
translationKey: "mlops-anatomy-1"
title: "Gradient Boosting Won and a Random Forest Got Registered"
date: 2026-01-13
lastmod: 2027-01-01
draft: false
tags: ["mlops", "machine-learning", "python", "gcp", "mlflow", "wandb"]
categories: ["MLOps", "Engineering"]
author: "Carlos Daniel Jiménez"
description: "In the saved comparison, gradient boosting won with a 16.98% error. The registered model was a random forest at 20.40%, because the tuning step never read which algorithm had won."
series: ["Anatomy of an MLOps Pipeline"]
aliases:
  - /mlops/anatomia-pipeline-mlops-part-1-en/
editorialNote:
  date: "January 1, 2027"
  text: "An AI agent (Claude) corrected which run each figure comes from: the 16.98% was saved in February, not January, and the registered model's run isn't in the W&B chart. The article describes the project in February 2026, with the hyperparameter search in Weights & Biases. Since then everything is recorded in MLflow, and the search no longer chooses on the test data. [Part 2](/post/anatomia-pipeline-mlops-part-2-en/) covers the change, with a new run."
images: ["/img/social/mlops-part-1.png"]
socialImageAlt: "Gradient Boosting Won and a Random Forest Got Registered"
gist:
  holds: "On the same 4,128 test districts, the winner of the saved comparison misses by 16.98% on average and the registered random forest by 20.40%. January's tuning step trained a random forest without reading which algorithm had won."
  fails: "That 3.4 points separate the two algorithms. In the December comparison, with the same data, the random forest got 17.59%. January's own comparison left a model file but no error figure."
  who: "The project is mine. Some January commits were written with Claude, and the commits say so. The January 1, 2027 corrections, the new clustering run behind one chart, and the fold-by-fold figures in Step 03 were done by an AI agent (Claude)."
readerGuide:
  summary: "A seven-step pipeline remembers the order a notebook forgets, and each step writes down what it decided. In the saved comparison gradient boosting won, with a MAPE of 16.98%, and the model registered in January was a random forest, at 20.40%, because the sweep never read a winner. In February the orchestrator started reading it, and the next sweep reached 16.55%."
  scope: "One project, using the public California housing dataset and the repository as it was in February 2026 (commit 22f75b5). The sweeps' metrics are somewhat optimistic, because their hyperparameters were chosen by looking at the test set. The API and the tests are covered in Parts 2 and 3, and monitoring in Part 4."
---

> **The series:** [Part 1 (current)](/post/anatomia-pipeline-mlops-part-1-en/) | [Part 2: the last link between a price and its data didn't match →](/post/anatomia-pipeline-mlops-part-2-en/) | [Part 3: the same price for 880 rooms as for 80 →](/post/anatomia-pipeline-mlops-part-3-en/) | [Part 4: the drift check compares the dataset with itself →](/post/anatomia-pipeline-mlops-part-4-en/)

This pipeline compares five algorithms for predicting the median house value in a district. In the saved comparison gradient boosting won, with a mean absolute percentage error (MAPE) of 16.98%. The model that ended up in the registry, in January, is a random forest, and its error is 20.40%.

We know this because both steps left something behind. The comparison saves its winner. The random forest is in a model registry, along with its hyperparameters (the settings chosen before training) and the ID of the search that picked them. What was missing was the handoff: the search tuned a random forest without reading which algorithm had won. In February it started to read it, and the next search, this time over gradient boosting, got down to 16.55%.

Many MLOps posts teach you to train a random forest in a notebook and then tell you "now put it in production." I'm assuming you already know how to train models. What I want to show you is the shape that work takes when someone else has to be able to repeat it, using the code of a real seven-step pipeline that goes from downloading the data to registering the model.

It's based on chapter 2 of Aurélien Géron's *Hands-On Machine Learning*, a classic we should all read. The book concentrates on the model: imputing data, building features, comparing algorithms, evaluating them. I'm after the system around it. This part uses Google Cloud Storage (GCS) to hold the data, Weights & Biases (W&B) to follow the experiments, and MLflow to register the model; FastAPI, Docker, and GitHub Actions come in the next two. All the code is in [the repository](https://github.com/carlosjimenez88M/mlops-hand-on-ML-and-pytorch/tree/cap2-end_to_end/cap2-end_to_end). I describe it as it was in February 2026 (commit `22f75b5`); several of the code blocks are from January, and I say so where the difference matters. The longest ones are simplified excerpts, with `# ...` where something is left out, and the text links to the full files.

## What's in each part

In this one:

- [Being organized matters more than being smart](#philosophy)
- [Every step lives in its own folder](#structure)
- [The order is written down in `main.py`](#orchestration)
- [Step 02: how to fill in missing data](#step-02)
- [Step 03: how many clusters the model needs](#step-03)
- [Step 06: which model won, and which one was registered](#step-06)
- [Step 07: what a model registry can answer](#step-07)

In [Part 2: the last link between a price and its data didn't match](/post/anatomia-pipeline-mlops-part-2-en/):

- [What GitHub Actions doesn't check](/post/anatomia-pipeline-mlops-part-2-en/#github-actions)
- [How to get from a price to its data](/post/anatomia-pipeline-mlops-part-2-en/#mlops-value-proposition)
- [Why everything ended up in MLflow](/post/anatomia-pipeline-mlops-part-2-en/#wandb-vs-mlflow)
- [An MLflow server and a single `uv.lock`](/post/anatomia-pipeline-mlops-part-2-en/#docker-mlflow)
- [The API that serves the model](/post/anatomia-pipeline-mlops-part-2-en/#api-architecture)

In [Part 3: the same price for 880 rooms as for 80](/post/anatomia-pipeline-mlops-part-3-en/):

- [How the model and its parameters get chosen](/post/anatomia-pipeline-mlops-part-3-en/#model-strategies)
- [The tests: fixtures, mocks, and coverage](/post/anatomia-pipeline-mlops-part-3-en/#testing)
- [Production patterns](/post/anatomia-pipeline-mlops-part-3-en/#production-patterns)
- [Conclusions for the series](/post/anatomia-pipeline-mlops-part-3-en/#conclusions)

In [Part 4: the drift check compares the dataset with itself](/post/anatomia-pipeline-mlops-part-4-en/):

- [What the drift check compares](/post/anatomia-pipeline-mlops-part-4-en/#drift)
- [The error, segment by segment](/post/anatomia-pipeline-mlops-part-4-en/#segments)
- [How the API starts without MLflow](/post/anatomia-pipeline-mlops-part-4-en/#fallback)

<a name="philosophy"></a>
## Being organized matters more than being smart

Two things matter in an MLOps engineer's work. The first, and the one I feel is most important, is being organized. It sounds redundant, but everything has to go in its place. A notebook with 50 cells run in any old order works for as long as the person who wrote it has it fresh in their head. But when that model needs to be retrained at three in the morning, because the incoming data stopped looking like the training data (*data drift*) and set off an alert, who remembers the right order of the cells?

The second is that whatever isn't tested is still a mock or a prototype. Behind both of them, and beyond design patterns, is an idea I'll try to plant in this post: a pipeline is a product someone else is going to use, and building one is software design.

It does happen to be software with probabilistic components. For it to give the same result today and six months from now, keeping the code isn't enough. You also need to know what data it ran on, with what configuration, and which model came out.

<a name="structure"></a>
## Every step lives in its own folder

This is the project tree, abridged ([the complete one](https://github.com/carlosjimenez88M/mlops-hand-on-ML-and-pytorch/tree/22f75b5aa8745f2413b020ab8452cf6977b1623a/cap2-end_to_end) is in the repository). If you're only going to open a few files, start with the ones marked (critical), which are the ones that explain the architecture:

```
cap2-end_to_end/
├── main.py                            # Hydra + MLflow orchestrator
├── config.yaml                        # Single source of truth
├── src/
│   ├── data/                          # Processing steps (01-04)
│   │   ├── 01_download_data/
│   │   ├── 02_preprocessing_and_imputation/
│   │   │   └── imputation_analyzer.py # (critical) Strategy comparison
│   │   ├── 03_feature_engineering/
│   │   │   └── feature_engineer.py    # (critical) KMeans clustering
│   │   └── 04_segregation/            # Train/test split
│   └── model/                         # Modeling steps (05-07)
│       ├── 05_model_selection/
│       │   └── model_selector.py      # (critical) GridSearch per model
│       ├── 06_sweep/
│       │   ├── main.py                # (critical) W&B Bayesian optimization
│       │   ├── sweep_config.yaml      # Search space
│       │   └── best_params.yaml       # Output (generated)
│       └── 07_registration/
│           ├── main.py                # (critical) MLflow registration
│           └── configs/
│               └── model_config.yaml  # Metadata (generated)
├── api/                               # FastAPI REST API (port 8080)
├── streamlit_app/                     # Interactive frontend (port 8501)
└── tests/                             # Test suite
    └── test_all_modules_realistic.py  # (critical) Data steps with realistic cases
```

### What gets rerun when something changes

Splitting `src/data` from `src/model` answers a practical question: if I change something, what do I have to run again? Steps 01 to 04 produce artifacts that get reused, such as the imputed data, the features, and the train/test split. Steps 05 to 07 read them. Change the hyperparameters and you rerun 06 and 07. Change the features and you rerun 03 through 07. Either way, the data doesn't get downloaded again. In exchange you have more files and more verbosity, but on a project with several data scientists that isolation pays for itself.

Each folder is also an MLflow project with its own manifest:

```yaml
# src/data/02_preprocessing_and_imputation/MLproject (simplified)
name: preprocessing_and_imputation

conda_env: conda.yaml

entry_points:
  main:
    parameters:
      gcs_input_path: {type: string}
      gcs_output_path: {type: string}
    command: "python main.py --gcs_input_path={gcs_input_path} --gcs_output_path={gcs_output_path}"
```

That's what lets you run a step by itself, with `mlflow run src/data/02_preprocessing_and_imputation` and a `-P name=value` for each parameter, and have each run recorded separately. MLflow can also build an environment for each step, so two of them could use different versions of scikit-learn. You pay for it in files, the same way you do with microservices and their Dockerfiles. This project's orchestrator, though, calls every step with `env_manager="local"`, which reuses the active environment. It starts faster, but it turns that isolation off. If you need it, remove the argument.

### What stays out of `src/`

The API is a sibling project, with its own `requirements.txt`, Dockerfile, and tests, because it's deployed on its own. It doesn't need Hydra or the training steps. It does need FastAPI, pydantic, and everything required to load and feed the model: scikit-learn, pandas, and the MLflow client. Its image carries only what it uses for serving, and it's released on its own schedule.

The tests sit at the root because they look at the system and not at one isolated module. `test_integration_simple.py`, for instance, checks that the entry point responds, that the configuration is valid, and that the files each piece expects are there. It doesn't train the full pipeline.

There's no `notebooks/` folder either, and that's on purpose. Notebooks are excellent for exploring and terrible for production: their diffs are unreadable, there's no way to test them, and it's easy to run them out of order. Use them on your own machine, but don't commit them.

<a name="orchestration"></a>
## The order is written down in `main.py`

For a simple pipeline, a few commands in a row will do:

```bash
python src/data/01_download_data/main.py
python src/data/02_preprocessing_and_imputation/main.py
python src/data/03_feature_engineering/main.py
# ...
```

This already beats the notebook, because the order is written somewhere. It falls short the day you want to run a single step to debug it, change a parameter without editing code, or find out which parameters each thing ran with. Here Hydra handles the configuration, MLflow runs each step, and [`main.py`](https://github.com/carlosjimenez88M/mlops-hand-on-ML-and-pytorch/blob/22f75b5aa8745f2413b020ab8452cf6977b1623a/cap2-end_to_end/main.py) ties them together:

```python
# ... validate_environment_variables() and get_steps_to_execute()

def run_step(step_name: str, step_path: Path, entry_point: str, parameters: dict):
    """Executes a step as MLflow project."""
    # ...
    mlflow.run(
        uri=str(step_path),
        entry_point=entry_point,
        env_manager="local",
        parameters=parameters
    )

@hydra.main(config_path='.', config_name="config", version_base="1.3")
def go(config: DictConfig) -> None:
    """Main pipeline entry point."""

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

`main.py` doesn't know how to download data or train models. It knows whom to call, in what order, and with which parameters, and all the parameters come from [the same file](https://github.com/carlosjimenez88M/mlops-hand-on-ML-and-pytorch/blob/22f75b5aa8745f2413b020ab8452cf6977b1623a/cap2-end_to_end/conf/config.yaml):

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
  imputation_strategy: "auto"  # Will compare 4 strategies

feature_engineering:
  gcs_input_path: "data/02-processed/housing_processed.parquet"
  gcs_output_path: "data/03-features/housing_features.parquet"
  n_clusters: 10
  optimize_hyperparams: true  # Find best K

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
  best_model_type: "RandomForest"  # Fixed here, not read from Step 05
  sweep_count: 60  # Bayesian optimization runs
  # The metric to optimize lives in sweep_config.yaml

registration:
  registered_model_name: "housing_price_model"
  model_stage: "Staging"  # Or "Production"
```

Follow the paths from top to bottom. Step 02 leaves `housing_processed.parquet` and 03 opens it; 03 leaves `housing_features.parquet` and 04 splits it. Every step reads what the one before it wrote. One line breaks that rule, `best_model_type`, and its comment describes January. Since February, `main.py` has passed Step 05's winner to Step 06, and that handwritten value is only the fallback.

Before spending any CPU, `main.py` checks that the environment variables it needs exist. If one is missing, it says which, and what the `.env` file has to contain. Without the W&B key, the message is roughly this:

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

That saves some frustration for anyone who has just joined the project. The long separators help in a similar way, because in a pipeline that prints a lot they let you spot the failed step at a glance.

### Nobody checks the steps you skip

To run only part of it, you change `config.yaml` (since February, the copy in `conf/`, which is the one Hydra reads), without touching the code or commenting out imports:

```yaml
execute_steps: ["03_feature_engineering", "05_model_selection"]
```

It's convenient, and this very example has a trap in it. Step 05 reads the train and test files that 04 writes, and 04 isn't on the list. The new features from 03 would sit there waiting while 05 trained on whatever split was left over from an earlier run. `main.py` runs what you ask for and doesn't check whether a step is missing in between, so for now that's something you have to remember.

<a name="step-02"></a>
## Step 02: the median has nine times the error of the iterative imputer

In California Housing each row is a district, and about 1% of them are missing `total_bedrooms`, the number of bedrooms. You could drop those rows and lose the data. You could fill them with the median, which is what everyone does, without having looked at how the values are distributed. KNN fills the gap from the most similar districts, and assumes they have similar numbers of bedrooms. An `IterativeImputer` assumes the value can be predicted from the other columns. Which one is better? You can measure it, with the RMSE, an average error in which large misses weigh more. The median had an RMSE of 450.5 bedrooms, the mean 436.7, KNN 65.5, and the iterative imputer 48.8.

You can't measure that on the incomplete rows, because nobody knows what value they had. The trick is to take the complete ones, split them into two groups, and hide the value in one of them:

```python
housing_numeric = self.df.select_dtypes(include=[np.number])
housing_known = housing_numeric.dropna(subset=[self.target_column])

train_set, val_set = train_test_split(housing_known, test_size=0.2, random_state=42)
val_set_missing = val_set.copy()
val_set_missing[self.target_column] = np.nan
y_val_true = val_set[self.target_column].copy()
```

Then each imputer tries to reconstruct what was hidden, and you compare it with the truth. It's the same hold-out validation you'd use for a model, applied to preprocessing. [This class](https://github.com/carlosjimenez88M/mlops-hand-on-ML-and-pytorch/blob/22f75b5aa8745f2413b020ab8452cf6977b1623a/cap2-end_to_end/src/data/02_preprocessing_and_imputation/imputation_analyzer.py#L266-L350) does it with all four methods and keeps the one that's off by the least. Here is how it tests the one that won, and how it chooses:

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
        """Evaluates IterativeImputer with RandomForest estimator."""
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
        # ... Return an ImputationResult with the predictions, the RMSE, and the fitted imputer

    def compare_all_methods(self) -> Dict[str, ImputationResult]:
        """Compares all strategies and selects the best."""
        train_set, val_set_missing, y_val_true = self.prepare_validation_set()

        # Evaluate all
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

        # Select best
        best_key = min(self.results, key=lambda k: self.results[k].rmse)
        self.best_method = best_key
        self.best_imputer = self.results[best_key].imputer
        # ... Print the comparison, sorted by RMSE
        return self.results
```

The dataset has 20,640 districts, and 207 of them lack the value. The test hid it in 4,087 of the complete ones, and this is what `compare_all_methods()` prints:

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

![Bar chart of reconstruction RMSE for total_bedrooms: median 450.5, mean 436.7, KNN 65.5 and iterative imputer with random forest 48.8, the lowest](/img/mlops-anatomy/imputation-en.svg)

The iterative imputer's error is 89% lower than the median's and 25% lower than KNN's. The measure is RMSE rather than MAE because it punishes large errors harder, and putting 100 bedrooms where there were 3 distorts the dataset more than a lot of small errors do.

That answer holds for the question that was asked, which was how to reconstruct a column. How much it improves the price prediction wasn't measured, and it's 207 rows out of 20,640. There's one more detail to watch. The analyzer uses every numeric column, and one of them is `median_house_value`, the price the final model has to predict. In production you won't have that price to impute with. If your API can receive missing values, leave it out of the comparison.

### The step picks an imputer and doesn't save it

KNN measures distances, so a column that runs from 0 to 10,000 completely dominates one that runs from 0 to 1. Before using it you have to put them on the same scale:

```python
# Scale data before KNN to avoid overflow issues
scaler = StandardScaler()
train_scaled = scaler.fit_transform(train_set)
```

The iterative imputer uses a random forest, and trees don't care about scale. But if KNN had won, you'd have to save it together with its scaler, because new data gets scaled with the training means, imputed, and then returned to its original scale. If you save only the imputer, new data reaches it on a different scale and it picks the wrong neighbors. That's why the analyzer puts them in a tuple:

```python
if isinstance(self.best_imputer, tuple):
    scaler, imputer = self.best_imputer
    # ... apply both
```

And this is how it should be used inside the pipeline:

```python
# In Step 02 main.py
import wandb
import mlflow

analyzer = ImputationAnalyzer(df, target_column="total_bedrooms")
results = analyzer.compare_all_methods()

# Log to W&B
comparison_plot = analyzer.create_comparison_plot()
wandb.log({
    "imputation/comparison": wandb.Image(comparison_plot),
    "imputation/best_method": analyzer.best_method,
    "imputation/best_rmse": results[analyzer.best_method].rmse,
})

# Apply to complete dataset
housing_clean = analyzer.apply_best_imputer(housing_df)

# Save imputer
import joblib
joblib.dump(analyzer.best_imputer, "artifacts/imputer.pkl")
mlflow.log_artifact("artifacts/imputer.pkl")
```

The last three lines are the part that's missing. Step 02 in the repository uploads the imputed data, but it doesn't save the fitted imputer. If someone asks six months from now why that method was chosen, the comparison is in W&B. If they ask for the object that filled in the data, they'll have to fit it again.

<a name="step-03"></a>
## Step 03: the model hardly cares how many clusters you choose

California has strong geographic patterns: a house in San Francisco doesn't behave like one in the Central Valley. Raw latitude and longitude aren't enough for a linear model to learn that "this area is expensive." The idea in this step is to group the districts by their coordinates with KMeans and hand the model the group as one more feature, `cluster_label`.

For the clustering to fit into a scikit-learn `Pipeline`, it needs a transformer of its own:

```python
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
import numpy as np

class ClusterSimilarity(BaseEstimator, TransformerMixin):
    """
    Custom transformer for geographic clustering.

    Design: Scikit-learn transformer to integrate into Pipeline.
    """

    def __init__(self, n_clusters=10, gamma=1.0, random_state=None):
        self.n_clusters = n_clusters
        self.gamma = gamma  # Placeholder for RBF kernel (not currently used)
        self.random_state = random_state

    def fit(self, X, y=None, sample_weight=None):
        """Fit KMeans on geographic coordinates."""
        self.kmeans_ = KMeans(
            self.n_clusters,
            n_init=10,
            random_state=self.random_state
        )
        self.kmeans_.fit(X, sample_weight=sample_weight)
        return self

    def transform(self, X):
        """Transform coordinates to cluster labels."""
        cluster_labels = self.kmeans_.predict(X)
        return np.expand_dims(cluster_labels, axis=1)

    def get_feature_names_out(self, names=None):
        """Returns feature names for Pipeline."""
        return ["cluster_label"]
```

With that, the full preprocessing comes together. It imputes and scales the numeric columns, encodes the categorical one, and clusters the coordinates:

```python
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

def create_preprocessing_pipeline(n_clusters=10):
    """
    Creates pipeline that processes:
    - Numeric: impute + scale
    - Categorical: impute + one-hot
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

One argument in there, `handle_unknown="ignore"`, decides what happens to a category the encoder never saw. Suppose training only ever saw `["<1H OCEAN", "INLAND", "NEAR BAY"]`, and one day `"ISLAND"` arrives. Without that argument, the encoder raises a `ValueError`. With it, the encoder writes a vector of zeros. You lose that piece of information, but the row goes through.

### The silhouette picks two

So how many groups? In January, [the step](https://github.com/carlosjimenez88M/mlops-hand-on-ML-and-pytorch/blob/0bb6a74b3654677258193eb41e644587d84e09b0/cap2-end_to_end/src/data/03_feature_engineering/feature_engineer.py#L247-L300) tried 2 through 20 and kept the number that separated them best, according to the silhouette score (since February it has used another index, Calinski-Harabasz):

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

    # Select K with best silhouette
    optimal_n = cluster_range[np.argmax(silhouette_scores)]
    # ...
    return optimal_n, metrics
```

That function only picks K. Another one draws the curves, and the script calls both. Its last two lines save the fitted pipeline, which the repository doesn't do:

```python
# In Step 03 main.py
# ...
# Download data from GCS
df = download_from_gcs(bucket, "data/02-processed/housing_processed.parquet")

# Optimize K
optimal_k, metrics = optimize_n_clusters(df, min_clusters=2, max_clusters=20)

print(f"Optimal K: {optimal_k}")
print(f"   Silhouette: {metrics['best_silhouette']:.4f}")

# Create plots
plots = create_optimization_plots(metrics)
# ... Log K, the silhouette, and the plots to W&B

# Create pipeline with optimal K
preprocessing_pipeline = create_preprocessing_pipeline(n_clusters=optimal_k)

# Fit pipeline
target_column = "median_house_value"
y = df[target_column]
X = df.drop(columns=[target_column])

preprocessing_pipeline.fit(X, y)

# Transform data
X_transformed = preprocessing_pipeline.transform(X)
# ... Rebuild the table as df_transformed and put the price back

# Upload to GCS
upload_to_gcs(df_transformed, bucket, "data/03-features/housing_features.parquet")

# Save pipeline
joblib.dump(preprocessing_pipeline, "artifacts/preprocessing_pipeline.pkl")
mlflow.log_artifact("artifacts/preprocessing_pipeline.pkl")
```

With the data imputed in Step 02, the search prints:

```
Optimal K: 2
   Silhouette: 0.7562
```

![Silhouette score for K from 2 to 20: highest at K=2 with 0.756, down to 0.483 at K=8, and between 0.46 and 0.52 from there on](/img/mlops-anatomy/silhouette-en.svg)

The silhouette runs from −1 to 1. Near 1 the groups are well separated, at 0 they overlap, and below that some points are closer to another group than to their own. K=2 scored 0.7562, and K=3, in second place, 0.6472. The Davies-Bouldin index, which the code calculates but doesn't use for the decision, weighs the spread inside the groups against the separation between them. Lower is better, and it also prefers K=2 (0.3267). That's a better answer than "I used K=10 because I read that 10 clusters is good."

It's also good for lowering expectations, because those two groups are northern California (centered at 37.96, −121.72) and southern California (33.94, −118.01), and latitude was already telling us that.

### The model gives a different answer

The silhouette measures how far apart the groups are, and it knows nothing about prices. To find out whether the number of groups matters, you have to ask the model. Set the test rows aside first, then cross-validate on the rest (`X_train` and `y_train`), filling in what's missing with the median:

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

That's 95 models instead of 19 clusterings. The measure is MAPE again, and with 100-tree forests the test gave:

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

The curve is almost flat. The best K, 15, gets 17.75%, and the worst is the one the silhouette picked, 2, with 17.93%. K=15 does better in all five folds, but the gap is small: the K=2 model alone goes from 17.39% to 18.53% depending on which fifth of the data it's tested on. The silhouette was answering another question, how far apart the groups are. Every one of these models has the cluster label, so the test can't say whether they'd do better without it. (These figures aren't comparable with the ones in Step 06, where the hyperparameters, the imputation, and the way of evaluating are all different.)

The pipeline went with the quick search, and for this model it makes almost no difference. With a more complex dataset, run the full cross-validation before you decide.

### Preprocessing gets fitted too, and here it isn't saved

The medians, the scaler's means, and the KMeans centers all came from the data, just like the trees in the model. Anyone who receives only the model won't know which features it expects, in what order, or with what transformations, so this has to be saved as well:

```python
joblib.dump(preprocessing_pipeline, "artifacts/preprocessing_pipeline.pkl")
```

In the February repository, that step is missing. Step 03 uploads the transformed data but not the fitted pipeline, and Step 07 registers only the model. The API rebuilds the preprocessing on its own, and it doesn't match. [Part 3](/post/anatomia-pipeline-mlops-part-3-en/#production-patterns) measures what that costs and shows how to fix it.

There's an ordering problem too, this time between steps. `preprocessing_pipeline.fit(X, y)` sees all the rows, and the train/test split comes later, in Step 04. The price never enters the scaler or KMeans, but the test rows do influence their means and centers. The strict way is to split first, fit on train, and only transform test.

That split leaves 80% of the rows for training (16,512) and 20% for test (4,128), and the step draws both distributions so that a bad split can be caught. The screenshot comes from a short validation run with few rows, which is why the bars look so sparse:

{{< figure class="wide" src="/mlops/img/imputation.png" alt="Train and test histograms overlaid for six variables, including median_house_value, median_income and total_rooms, from a run with few rows" caption="Training rows in purple, test rows in orange, in a run with few rows." >}}

<a name="step-06"></a>
## Step 06: gradient boosting won and a random forest got registered

It's easy to train a random forest in a notebook and adjust a few hyperparameters until the R² looks "good." Three months later someone asks "why random forest and not XGBoost?", and nothing in the notebook says.

This pipeline breaks that decision in two. Step 05 compares five algorithms with GridSearch and 5-fold cross-validation. Step 06 tunes a single one in depth, with a Bayesian search (a *sweep*) configured for 60 runs. Doing that for all five would take time and compute that nobody has. W&B also keeps track of what each phase used. In this Step 05 run of about 25 minutes, the GPU sat nearly idle:

{{< figure class="wide" src="/mlops/img/hardware1.png" alt="W&B system panel for a model selection run of about 25 minutes, with GPU nearly idle, system power between about 50 and 230 W, and growing network traffic" caption="W&B system panel during Step 05. The GPU is at the bottom left." >}}

### The January sweep didn't read the winner

In [the comparison saved in the repository](https://github.com/carlosjimenez88M/mlops-hand-on-ML-and-pytorch/blob/22f75b5aa8745f2413b020ab8452cf6977b1623a/cap2-end_to_end/src/model/05_model_selection/best_model_summary.yaml), Step 05 chose gradient boosting, with a MAPE of 16.98%, an RMSE of $46,096.55, and an R² of 0.8378. That file dates from February 18. What's left from January is a winner in the bucket, also gradient boosting, with no error figure:

{{< figure class="wide" src="/img/mlops-anatomy/bucket-winner.png" alt="Google Cloud Storage bucket, folder models/05-selection, with a single file: gradientboosting_best.pkl, 313.8 KB, 13 January 2026" caption="The winner January left in the bucket, saved on the 13th at 10:28 PM." >}}

It isn't the 16.98% model. At 313.8 KB it's too small: a gradient boosting model with the February winner's settings, 200 trees among them, takes up about 2.8 MB uncompressed when retrained on the same data (with a newer scikit-learn than the project's). It was saved at 10:28 that night, hours after the registered random forest was committed, and it probably comes from a test run: a commit from that same night describes a test mode with 100 rows.

The January sweep wouldn't have read it anyway. Its code called the random forest directly, and a random forest is what reached the registry, with a MAPE of 20.40%. The repository doesn't record why.

The 3.4 points between those two figures aren't the distance between the two algorithms. In the December run, with the same data and the same split, the random forest from the Step 05 comparison got 17.59% ([the table is in Part 2](/post/anatomia-pipeline-mlops-part-2-en/#model-choice)). The January sweep did worse than that simpler search. One thing that changed is that the sweep only let each split look at 3 of the 14 features, and the comparison let it look at all of them. How much of the gap comes from there wasn't measured.

In February, Step 05 started writing the winner to `best_model_summary.yaml`, and `main.py` reads it from there and passes it to Step 06. The next sweep, now with gradient boosting, reached 16.55%.

The series follows the random forest because it's the one that got registered in January, not because it's the best.

### Sixty attempts out of more than four million

This is the space the sweep searches for the random forest, in [`sweep_config.yaml`](https://github.com/carlosjimenez88M/mlops-hand-on-ML-and-pytorch/blob/22f75b5aa8745f2413b020ab8452cf6977b1623a/cap2-end_to_end/src/model/06_sweep/sweep_config.yaml):

```yaml
program: main.py
method: bayes  # Bayesian optimization, not random, not grid

metric:
  name: wmape  # Weighted MAPE (less biased than MAPE)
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

# Early stopping: needs several logs per run (see below)
early_terminate:
  type: hyperband
  min_iter: 10   # First check at the 10th log of a run
  eta: 3         # At each check, about 1/3 of the runs continue
  s: 2
# ...
```

That's 451 × 26 × 19 × 10 × 2 = 4,455,880 combinations. A grid search with just 5 values for each of the four numeric hyperparameters, and 2 for `max_features`, would already need 5 × 5 × 5 × 5 × 2 = 1,250. A random search tries as many as you ask for, but it learns nothing from the earlier ones. The Bayesian one builds a probabilistic model of the error and uses it to decide what to try next, so if deep trees keep giving a lower error, it explores more in that direction. With 60 attempts for a space that size, it matters that each one learns from the ones before.

The error it minimizes is wMAPE. Plain MAPE punishes errors on cheap houses more. If a house is worth $50,000 and you predict $60,000, the error is 20%. If it's worth $500,000 and you predict $510,000, it's 2%, even though you were off by $10,000 both times. wMAPE weights by the actual value and leans less toward low prices. (Prices in this dataset run from about $15,000 to $500,000, so there are no zero-value houses, which is where MAPE stops working.) The saved sweep, `f73ao31m`, predates that change: it minimized `mape`, and the file it saved that day has no wMAPE. That's why I compare models here by MAPE.

This is the core of [the step](https://github.com/carlosjimenez88M/mlops-hand-on-ML-and-pytorch/blob/b9efc01caefe98fe0bdcc14fb4b290338c50ad52/cap2-end_to_end/src/model/06_sweep/main.py), in its January version. Two things to look for: `_data_cache`, which keeps the data in a global variable, and the call to `train_random_forest`, which doesn't ask anyone which model won:

```python
# Module-level data cache (loaded once, reused in all runs)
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
        # ... Build params from config, with random_state=42
        # Train model using cached data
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

        # Log everything to W&B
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
    # Load data ONCE into module-level cache
    # ...
    _data_cache["X_train"] = X_train
    # ... The same for the rest, then read sweep_config from the YAML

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
    # ... Save the best run's ID, parameters, and metrics to best_params.yaml
```

Global variables are usually dirty code, and here they're the right decision. `wandb.agent()` calls `train()` with no arguments, once per run. Without that cache, every run would download the data from GCS again: wasted seconds with some 20,000 rows, minutes or hours with a larger dataset. The clean alternative is to wrap the function in a closure or `functools.partial`. The cache, for its part, only lives as long as the sweep's process.

W&B can draw the runs of a project like this. Each line is a run, and the color is its RMSE:

{{< figure class="wide" src="/img/mlops-anatomy/wandb-parallel-coordinates.png" alt="W&B parallel coordinates of random forest runs: max_depth, min_samples_leaf, max_features, MAE between about 33,000 and 43,000, and RMSE between about 50,000 and 74,000. The lowest errors come from leaves of 1" caption="Random forest runs from the project, in W&B. The repository doesn't record which sweep they belong to." >}}

The run that got registered isn't in this chart. It has leaves of at least 9 districts and an MAE of 36,119, and here the lines that start from 9 end near 42,900. The chart also shows random forests with an RMSE close to 50,000, lower than the registered model's 53,277. They start from leaves of 1.

### Hyperband had nothing to stop

The configuration also asks for bad runs to be stopped early, in the `early_terminate` block. Hyperband compares runs partway through and cuts the ones that are falling behind. For that it has to see them partway through, because `min_iter` and `eta` count the logs within a run, and `train()` calls `wandb.log()` with the metric only once, at the end. By the time Hyperband sees the first value, the run is over. For it to save anything you'd have to train in stages, for example with a random forest that adds trees using `warm_start=True`, and log the metric after each one. As written, every run trains to the end.

### Almost two thirds of the predictions miss by more than 10%

This is [the file the sweep saved](https://github.com/carlosjimenez88M/mlops-hand-on-ML-and-pytorch/blob/0bb6a74b3654677258193eb41e644587d84e09b0/cap2-end_to_end/src/model/06_sweep/best_params.yaml):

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

On average, the prediction is off by 20.4% of the real price, and some errors are much larger. Only 36.2% land within 10%. The RMSE is $53,277.02, and the R² of 0.78 means the model explains 78% of the variance in prices. The best run used fairly large leaves (`min_samples_leaf=9`), which limit overfitting. `max_features=log2`, on the other hand, decides nothing: with 14 features, `log2` and `sqrt` both evaluate 3 per split.

All of these metrics are somewhat optimistic. The sweep chose the configuration by looking at the test set, and the figures come from that same test set. The same goes for February's 16.55%. For a clean estimate, take a validation set out of train for the sweep, and use test only once, at the end.

The random forest also works out, at no extra cost, how much each feature weighed. The step logs ten of them, and the chart shows all fourteen for the registered model:

![Feature importances of the registered random forest: median_income 0.4083, INLAND 0.1498, longitude 0.1284, latitude 0.1088, and near the end cluster_label 0.0048 and ISLAND 0.0000](/img/mlops-anatomy/importance-en.svg)

The names in capitals are the values of `ocean_proximity`, one column each.

`median_income` has an importance of 0.4083. After it come `ocean_proximity_INLAND` (0.1498), `longitude` (0.1284), and `latitude` (0.1088). And `cluster_label`, the feature we worked so hard on in Step 03, sits at 0.0048, second to last out of 14. The trees already had the coordinates and could carve up the map on their own.

With all this in hand, when someone asks why `n_estimators=128` and not scikit-learn's default of 100, you can send them the link to [sweep f73ao31m](https://wandb.ai/danieljimenez88m-carlosdanieljimenez-com/housing-mlops-gcp/sweeps/f73ao31m) in W&B.

<a name="step-07"></a>
## Step 07: the registry answers what a pickle can't

The temptation, once you get here, is this:

```python
import joblib
joblib.dump(model, "best_model.pkl")
```

It works until someone asks what data that model was trained on, what metrics it reached, or how to get back to the previous version. Then you open the folder and find `model_v3_final_FINAL_2.pkl`. The MLflow Model Registry keeps the model together with those answers. [Step 07](https://github.com/carlosjimenez88M/mlops-hand-on-ML-and-pytorch/blob/22f75b5aa8745f2413b020ab8452cf6977b1623a/cap2-end_to_end/src/model/07_registration/main.py#L73-L188) saves the model in the run, registers its name if it's new, creates a version, and gives that version an alias:

```python
client = MlflowClient()
run_id = mlflow.active_run().info.run_id
model_uri = f"runs:/{run_id}/model"

# Log model to MLflow
mlflow.sklearn.log_model(model, "model")
# ... Register the name, if it's new
# Create model version
model_version = client.create_model_version(
    name=model_name,
    source=model_uri,
    run_id=run_id
)
# ...
# Point the alias at this version
deployment_alias = model_stage.strip().lower()  # "Staging" → "staging"
client.set_registered_model_alias(
    name=model_name,
    alias=deployment_alias,
    version=model_version.version
)
```

### A name that moves from one version to another

A loose artifact lives inside a run, and to load it you need the `run_id`: `runs:/<run_id>/model`. A registered model has a name, numbered versions, and aliases that point to one of them.

In production, the API loads `models:/housing_price_model@production`. When you register a new version you move the alias to it, and the API picks it up the next time it loads the model, on a restart or a redeploy. The code doesn't change, but someone has to restart it. A rollback is the same thing in reverse: the alias goes back from v3 to v2, and the API is restarted.

MLflow deprecated stages in version 2.9 in favor of aliases. This step used stages until February 2026, which is why the settings still say `Staging` and `Production` and the code turns them into the aliases `staging` and `production`.

### A description for whoever asks in six months

Each version's description is written in markdown:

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

Anyone who opens `housing_price_model v3` in the MLflow UI will see its hyperparameters, its metrics, and where the data came from, without digging through logs or asking whoever trained it. Tags are for filtering:

```python
tags = {
    "algorithm": "RandomForest",
    "mape": f"{metrics['mape']:.2f}",
    "r2": f"{metrics['r2']:.4f}",
}

for key, value in tags.items():
    client.set_model_version_tag(model_name, model_version.version, key, value)
```

`tag.algorithm = 'RandomForest'` works if you always tagged the same way. But tags are text, so you can't ask them for the models with a MAPE under 20%. For that you search the runs by metric, with `mlflow.search_runs(filter_string="metrics.mape < 20")`.

### YAML files let git show what changed

The same summary goes into a file that's logged to MLflow and also kept in the repository, at `configs/model_config.yaml`. These are the main fields of January's, which stayed in Step 07's folder and also lists the run ID and the 14 columns. The one at the project root already describes February's gradient boosting:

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

From it, anyone reading the repository, or a service without access to MLflow, can tell which model was registered and which features it expects. The February API doesn't take advantage of that: it has the 14 columns typed by hand in its preprocessor, when it could read them from there.

You'll be glad it's YAML and not a pickle when you compare versions. This is an excerpt from the real diff of `best_params.yaml` between the January sweep and the later one:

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

With a pickle, all git could tell you is that a binary file changed. Here you can read that the algorithm changed, and how far the error came down.

The full route, from selection to registration, is three steps. To run them, ask `main.py`, which fills in the arguments, passes the winner to Step 06, and passes Step 07 the path to 06's `best_params.yaml` in `--best_params_path`: `python main.py main.execute_steps='["05_model_selection","06_sweep","07_registration"]'`.

The version is registered with the `staging` alias. Promoting it is a separate step. The repository has `scripts/promote_model.py`, which can require minimum metrics first (Part 2 comments on its limits), and you can also move the alias from the UI or with the client:

```python
from mlflow.tracking import MlflowClient

MlflowClient().set_registered_model_alias(
    name="housing_price_model",
    alias="production",
    version="3",
)
```

## The order was written down; the reason wasn't {#let-each-step-read-what-the-last-one-decided}

At three in the morning, nobody has to remember the order of the cells anymore, because it's in `main.py`. This pipeline had what I asked for at the beginning, everything in its place. The comparison left its winner in the bucket, and the registry kept the model with its parameters and the search it came from. Even so, in January a random forest got registered without anyone asking which algorithm had won. No step compared one record with the other, and good order didn't make up for that.

Comparing turned up two other results that no step had flagged. The number of clusters the silhouette chose, 2, was the worst of the nineteen for the model, though by less than two tenths of a point. And with the random forest, January's Bayesian search did worse than the simpler one in the December comparison: 20.40% against 17.59%.

In February, `main.py` started reading the winner, and the next sweep reached 16.55%. That handoff is still fragile. If Step 06 can't read the file from 05, it goes back to the random forest in `config.yaml`, and only a line in the console says so. An old winner also reads just like a new one. The other handoff was still missing in that version: Steps 02 and 03 fit an imputer and a preprocessing pipeline and don't save them, so the API rebuilds the preprocessing on its own, with the 14 columns copied by hand.

The repository still can't say why January stayed with the random forest. Overruling a step is fine, as long as the reason is written next to it.

[Part 2: the last link between a price and its data didn't match](/post/anatomia-pipeline-mlops-part-2-en/) starts from an API response and goes back to the model, the search, and the data. The other essays are in [the full list](/post/).

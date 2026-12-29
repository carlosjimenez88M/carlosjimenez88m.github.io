---
translationKey: "mlops-anatomy-2"
title: "Anatomy of an MLOps Pipeline - Part 2: Deployment and Infrastructure"
date: 2026-01-13
draft: false
tags: ["mlops", "ci-cd", "docker", "fastapi", "github-actions", "wandb", "mlflow"]
categories: ["MLOps", "Engineering"]
author: "Carlos Daniel Jiménez"
description: "Part 2: CI/CD with GitHub Actions, W&B vs MLflow comparison, containerization with Docker, and a FastAPI service, including what it still lacks before production."
series: ["Anatomy of an MLOps Pipeline"]
aliases:
  - /mlops/anatomia-pipeline-mlops-part-2-en/
readerGuide:
  summary: "This pipeline checks the code, registers the models, builds the image and starts the API, and the API still returns wrong prices with a 200. The tour looks at what each piece lets you check (GitHub Actions, W&B, MLflow, Docker and FastAPI) and proposes the test that's missing."
  scope: "One project, the California Housing one from this series, with its saved RandomForest and the files on its repository's `cap2-end_to_end` branch as of February 2026 (commit `22f75b5`). The API has no real traffic and no load test, and the Cloud Run examples are a starting point that needs its own configuration."
---

> **Complete MLOps Series:** [← Part 1: Pipeline](/post/anatomia-pipeline-mlops-part-1-en/) | **Part 2 (current)** | [Part 3: Production →](/post/anatomia-pipeline-mlops-part-3-en/)

Send this project's API the census data for a district by San Francisco Bay and it returns a price: 352,009.54 dollars. The status code is 200 and the JSON is well formed. Give the same model the same district, prepared the way training prepares it, and the price is 405,361.77. The dataset says 452,600.

Almost everything around that number is in order. The code goes through a linter and tests before anything trains. The model has a version, its metrics and the ID of the sweep it came from. The Docker image starts, and the server reports that it's healthy. Which of those pieces should have warned us?

You build an MLOps pipeline so that someone else, or you in six months, can find out what happened without asking whoever wrote it. The one in this series manages that in several places and falls short in others, and you can almost always point to the line where a check stops looking. The code is the `cap2-end_to_end` branch as of February 2026 (commit `22f75b5`).

<a name="github-actions"></a>
## Every change to the code gets checked; training has to be asked for

A single workflow, `.github/workflows/mlops-complete-pipeline.yml`, covers the whole route. The cheap checks run on every change to the pipeline's code. The expensive part, which means GCP, W&B and a sweep, runs when somebody asks for it:

```
Pull request / push                 Manual run (workflow_dispatch)
        ↓                                       ↓
┌───────────────────────────────────────────────────────────────┐
│ QUALITY GATE (always)                                         │
│   uv sync --frozen → ruff → pytest → API tests → MLflow smoke │
└───────────────────────────────────────────────────────────────┘
                                ↓  only if run_training_pipeline
              ┌───────────────────────────────────┐
              │ TRAIN, SWEEP AND REGISTER         │
              │   steps 01-07 in one mlflow run   │
              │   uploads training-run-artifacts  │
              └───────────────────────────────────┘
                  ↓                           ↓
   ┌─────────────────────────────┐  ┌──────────────────────┐
   │ PROMOTE TO PRODUCTION       │  │ DOCKER API SMOKE     │
   │ only if                     │  │ build, run, /health  │
   │ promote_to_production       │  │                      │
   │ guardrails: min R², max MAPE│  │                      │
   └─────────────────────────────┘  └──────────────────────┘
                  ↓                           ↓
              ┌───────────────────────────────────┐
              │ SUMMARY (always)                  │
              └───────────────────────────────────┘
```

An earlier version gave each step its own job, and both captures in this section come from it. The current one runs all seven steps inside a single job.

![GitHub Actions run number 10 of an earlier version of the workflow, in progress: setup, linting, tests and steps 1 to 4 are finished and step 5, model selection, is running](/mlops/img/action.png)

*Run #10, captured while it was still in progress, on the earlier version with one job per step.*

A pull request or a push runs the quality gate and a closing summary. The manual route goes through that same gate first. If you ask for training, it also tests Docker, and promotion has a box of its own:

```yaml
on:
  pull_request:
    branches: [main, master, cap2-end_to_end]
    paths:
      - "cap2-end_to_end/**"
      - ".github/workflows/mlops-complete-pipeline.yml"
      - ".github/workflows/mlops-model-monitoring.yml"
  push:
    branches: [main, master, cap2-end_to_end]
    paths:
      - "cap2-end_to_end/**"
      - ".github/workflows/mlops-complete-pipeline.yml"
      - ".github/workflows/mlops-model-monitoring.yml"
  workflow_dispatch:
    inputs:
      run_training_pipeline:
        description: "Run full 7-step pipeline in GCP/W&B"
        required: true
        type: boolean
        default: false
      sweep_count:
        description: "W&B Bayesian sweep runs (step 06)"
        required: true
        type: string
        default: "20"
      promote_to_production:
        description: "Promote latest Staging model to Production after registration"
        required: true
        type: boolean
        default: false
      min_r2:
        description: "Promotion guardrail: minimum r2 tag"
        required: true
        type: string
        default: "0.40"
      max_mape:
        description: "Promotion guardrail: maximum mape tag"
        required: true
        type: string
        default: "30.0"
```

GitHub has a condition that's easy to forget: `workflow_dispatch` only works if the workflow file exists on the default branch. In my repo the file lives on `cap2-end_to_end` and the default branch is `master`, so the manual route needs the file there first. The same goes for the second workflow, `mlops-model-monitoring.yml`, which checks for data drift every Monday.

```yaml
env:
  WORKING_DIR: "cap2-end_to_end"
  PYTHON_VERSION: "3.12"
  WANDB_PROJECT: "housing-mlops-gcp"

concurrency:
  group: mlops-${{ github.workflow }}-${{ github.ref }}
  cancel-in-progress: true
```

You change the Python version here and the whole file picks it up. That's almost true of the working directory too, except that the Docker job still has the path written by hand. `concurrency` cancels the run in progress when another push reaches the same branch. You want that for checks, and you don't want it for a manual training run, so don't push to the branch while one is going.

### The quality gate checks a made-up price

```yaml
quality-gate:
  name: Quality Gate
  runs-on: ubuntu-latest

  steps:
    # checkout, setup-python and setup-uv (with its cache enabled)

    - name: Install dependencies
      working-directory: ${{ env.WORKING_DIR }}
      run: uv sync --extra dev --extra api --frozen

    - name: Ruff lint
      working-directory: ${{ env.WORKING_DIR }}
      run: uv run ruff check src tests api streamlit_app

    - name: Ruff format check
      working-directory: ${{ env.WORKING_DIR }}
      run: uv run ruff format --check src tests api streamlit_app

    - name: Run pipeline tests
      working-directory: ${{ env.WORKING_DIR }}
      run: uv run pytest tests -q

    - name: Run API tests
      working-directory: ${{ env.WORKING_DIR }}
      run: uv run --extra api pytest api/tests -q

    - name: MLflow smoke test
      working-directory: ${{ env.WORKING_DIR }}
      env:
        GCP_PROJECT_ID: "ci-project"
        GCS_BUCKET_NAME: "ci-bucket"
        WANDB_API_KEY: "ci-key"
        WANDB_PROJECT: "ci-project"
      run: |
        uv run mlflow run . --env-manager local -P hydra_overrides="main.execute_steps=[]"
```

`uv sync --frozen` installs exactly what `uv.lock` says and refuses to change it. No command ends in `|| true`, so a lint error or a failing test takes the job down, and since every other job depends on this one, nothing trains on top of broken code. The MLflow smoke test starts the orchestrator with an empty list of steps and fake credentials. That checks that the configuration loads and the entry point works, without touching GCP.

So whoever reviews a pull request knows the code is clean, the tests pass and the pipeline starts. They also know the API returned a price, and that price is made up. The API test sends the very district this post opens with, its 880 rooms included, to a stand-in model that answers 250,000 dollars to any district. The real preprocessing never runs, and all the test asks is that the answer have the right shape and the price be above zero.

The check doesn't force anyone's hand either. A red gate blocks the merge only if the branch has a protection rule that requires it, and you set that in the repository, outside the YAML. And there's one thing to fix before any of this works: the repo's `.gitignore` has a `models/` rule that also excludes `api/app/models/schemas.py`. Without that file the API can't be imported and its tests stop there, on your machine and in CI, which starts from the same clone. The contents are [further down](#api-architecture).

### Training from CI starts with an empty registry

```yaml
train-register:
  name: Train, Sweep and Register
  needs: quality-gate
  if: github.event_name == 'workflow_dispatch' && inputs.run_training_pipeline
  runs-on: ubuntu-latest

  steps:
    # checkout, setup-python, setup-uv and uv sync --frozen

    - name: Authenticate to Google Cloud
      uses: google-github-actions/auth@v3
      with:
        credentials_json: ${{ secrets.GCP_SA_KEY }}

    - name: Run full pipeline with MLflow
      working-directory: ${{ env.WORKING_DIR }}
      env:
        GCP_PROJECT_ID: ${{ secrets.GCP_PROJECT_ID }}
        GCS_BUCKET_NAME: ${{ secrets.GCS_BUCKET_NAME }}
        WANDB_API_KEY: ${{ secrets.WANDB_API_KEY }}
        WANDB_ENTITY: ${{ secrets.WANDB_ENTITY }}
        WANDB_PROJECT: ${{ env.WANDB_PROJECT }}
        WANDB_CONSOLE: wrap
        WANDB__SERVICE_WAIT: "300"
      run: |
        uv run mlflow run . --env-manager local -P hydra_overrides="sweep.sweep_count=${{ inputs.sweep_count }}"

    - name: Validate registration outputs
      working-directory: ${{ env.WORKING_DIR }}
      run: |
        test -f src/model/06_sweep/best_params.yaml
        test -f configs/model_config.yaml
        test -f models/trained/housing_price_model.pkl

    - name: Upload pipeline artifacts
      uses: actions/upload-artifact@v6
      with:
        name: training-run-artifacts
        path: |
          ${{ env.WORKING_DIR }}/mlruns
          ${{ env.WORKING_DIR }}/mlflow.db
          ${{ env.WORKING_DIR }}/models/trained
          ${{ env.WORKING_DIR }}/configs/model_config.yaml
          ${{ env.WORKING_DIR }}/src/model/06_sweep/best_params.yaml
          ${{ env.WORKING_DIR }}/artifacts
        if-no-files-found: error
        retention-days: 30
```

The `if` asks for two things, the manual trigger and the ticked box, so a push can't launch a sweep by accident. `sweep_count` travels from the form to Hydra: a small number to check that everything connects, a larger one for a real search. At the end, three `test -f` lines look for the files that the sweep and the registration should have left.

Two of them prove nothing, because those YAML files are already in the repo. The third looks for the pickle in `models/trained/`, and step 07 writes it inside its own folder, in `src/model/07_registration/models/trained/`. Going by the code, even when the gate passes, a clean checkout stops there, and promotion and Docker never start. The missing step was known: `README_FINAL.md` tells you to copy the pickle from one folder to the other with `cp`, on a line that a person reads and the workflow doesn't.

`GCP_SA_KEY` is a long-lived service account key, stored in Actions secrets. GitHub masks it in the logs, but a transformed value may slip through, so be careful with `cat` and `echo`. The same `auth` action supports Workload Identity Federation, which avoids storing a key at all, and the workflow already requests the permission it needs, `id-token: write`.

This job is missing a variable. Because it doesn't set `MLFLOW_TRACKING_URI`, MLflow writes to a SQLite file inside the runner, and every run finds an empty registry and starts numbering from 1 again. To keep a single history, point that variable at a [tracking server](#docker-mlflow).

![GitHub Actions run number 13 of the same earlier version, in progress: the seven pipeline steps are finished and the Docker Build and Test job is running](/mlops/img/action2.png)

*Run #13, also in progress and also on the earlier version: the seven steps finished, the Docker job still running.*

### The default guardrails let a mediocre model through

```yaml
promote-to-production:
  name: Promote Model to Production
  needs: train-register
  if: github.event_name == 'workflow_dispatch' && inputs.run_training_pipeline && inputs.promote_to_production
  runs-on: ubuntu-latest
  environment:
    name: production

  steps:
    # checkout, Python, uv, dependencies and artifact download

    - name: Promote model version with guardrails
      working-directory: ${{ env.WORKING_DIR }}
      env:
        MLFLOW_TRACKING_URI: sqlite:///${{ github.workspace }}/cap2-end_to_end/mlflow.db
      run: |
        uv run python scripts/promote_model.py \
          --model-name "${{ needs.train-register.outputs.model_name }}" \
          --from-stage Staging \
          --to-stage Production \
          --min-r2 "${{ inputs.min_r2 }}" \
          --max-mape "${{ inputs.max_mape }}" \
          --archive-existing-production \
          --report-path artifacts/promotion/promotion_report.json
```

The script finds the version with the `staging` alias, reads its `r2` and `mape` tags and compares them with the two limits. If both pass, it moves the `production` alias to that version. If one fails, it writes down why and exits with code 1, which fails the job. In a test against a local registry, where version 3 carried the metrics of this series' RandomForest, it promoted the model with the default limits. With `--max-mape 15.0` it turned it down and left this report:

```json
{
  "promoted": false,
  "model_name": "housing_price_model",
  "from_stage": "Staging",
  "to_stage": "Production",
  "candidate_version": "3",
  "reason": "mape guardrail failed (20.4000 > 15.0000)",
  "r2": 0.7834,
  "mape": 20.4,
  "promoted_at": "2026-12-29T17:32:47.118493+00:00"
}
```

That file answers anyone who asks tomorrow why the model wasn't promoted: the version, the numbers, the limit and the time. In CI it gets lost. The same code 1 that fails the job skips the next step, the one that uploads the report, because it has no `if: always()`.

The limits are also loose. A minimum R² of 0.40 and a maximum MAPE of 30% stop a broken model and wave a mediocre one through; take yours from the model you already have in production. If you want a person to approve it too, add required reviewers to the `production` environment in GitHub, because without them the job just runs.

Step 07 calculates both tags on the test set, with the data prepared as in training. The script never asks the API anything.

### The Docker job accepts an API with no model

```yaml
docker-api-smoke:
  name: Docker API Smoke Test
  needs: train-register
  if: github.event_name == 'workflow_dispatch' && inputs.run_training_pipeline
  runs-on: ubuntu-latest

  steps:
    # checkout, artifact download and Buildx setup

    - name: Build API image
      uses: docker/build-push-action@v6
      with:
        context: ./cap2-end_to_end/api
        push: false
        load: true
        tags: housing-mlops-api:test

    - name: Run API container and health check
      run: |
        docker run -d --name housing-api-test \
          -p 8080:8080 \
          -v "${PWD}/cap2-end_to_end/models/trained:/app/models/trained" \
          -e LOCAL_MODEL_PATH="/app/models/trained/housing_price_model.pkl" \
          housing-mlops-api:test

        for _ in $(seq 1 30); do
          if curl -fsS http://localhost:8080/health > /tmp/health.json; then
            break
          fi
          sleep 2
        done

        # then it reads /tmp/health.json, prints the logs and removes the container
```

You add a library to the API, update `pyproject.toml`, test locally, and it works. The image installs from `requirements.txt`, which you forgot to touch, so it builds without the library and the server dies on the import. With this job you find out here and not in production. `load: true` is needed because Buildx builds in its own container, and without that line `docker run` can't find `housing-mlops-api:test`. The `-p 8080:8080` has to point at the port the API listens on, or `curl` never gets an answer.

The end of the job, summarized in the snippet, accepts either `healthy` or `degraded` as the status, and `/health` returns `degraded` when no model is loaded. Green therefore means the image builds and the server answers. To learn something about the model, you'd have to require `healthy` or send it a real prediction.

To get this far, the manual route needs `schemas.py` in Git and the pickle where CI looks for it. Then it needs two more repairs. `upload-artifact` takes the folder all the paths share as its root, here `cap2-end_to_end`, and strips it from the names. The promotion and Docker jobs download with `path: .`, so the files land outside the folder where the jobs look for them; `path: ${{ env.WORKING_DIR }}` puts them back. And the Docker job calls `uv run` without having installed `uv`: add the setup step, or use `python3` directly.

```yaml
summary:
  name: Summary
  runs-on: ubuntu-latest
  if: always()
  needs:
    - quality-gate
    - train-register
    - promote-to-production
    - docker-api-smoke

  steps:
    - name: Publish run summary
      run: |
        echo "## MLOps CI/CD Summary" >> "$GITHUB_STEP_SUMMARY"
        echo "" >> "$GITHUB_STEP_SUMMARY"
        echo "| Job | Status |" >> "$GITHUB_STEP_SUMMARY"
        echo "|---|---|" >> "$GITHUB_STEP_SUMMARY"
        echo "| quality-gate | ${{ needs.quality-gate.result }} |" >> "$GITHUB_STEP_SUMMARY"
        echo "| train-register | ${{ needs.train-register.result }} |" >> "$GITHUB_STEP_SUMMARY"
        echo "| promote-to-production | ${{ needs.promote-to-production.result }} |" >> "$GITHUB_STEP_SUMMARY"
        echo "| docker-api-smoke | ${{ needs.docker-api-smoke.result }} |" >> "$GITHUB_STEP_SUMMARY"
```

The summary always runs, even when something failed. A second step, "Enforce final status", marks the run as failed if the gate failed, or if a job you asked for didn't finish well. On a normal push the other jobs show up as `skipped`, which is fine. None of them deploys: the image is built with `push: false`, and nothing publishes it to Cloud Run. Going back isn't a matter of `git revert` either. You [move an alias](#wandb-vs-mlflow) and restart the API.

### The workflow also runs other people's code

| Action | Version | Purpose |
|--------|---------|---------|
| `actions/checkout` | `@v6` | Clone the repository |
| `actions/setup-python` | `@v6` | Install Python |
| `astral-sh/setup-uv` | `@v7` | Install uv and cache its downloads |
| `actions/upload-artifact` | `@v6` | Upload job artifacts |
| `actions/download-artifact` | `@v7` | Download them in another job |
| `google-github-actions/auth` | `@v3` | GCP authentication |
| `docker/setup-buildx-action` | `@v3` | Set up Docker Buildx |
| `docker/build-push-action` | `@v6` | Build the API image |

Every row is code somebody else wrote, and the version column says how far you trust them. With a branch (`@main`) you always get the latest, including the breaking change that takes your pipeline down at 3 a.m. With a major version (`@v6`) you get the fixes while breaking changes wait for the next one, though the tag can still be moved. With a commit's full SHA the code can't change without your knowing. That's what GitHub's security guide recommends, and the cost is updating it by hand or with Dependabot. This pipeline uses major versions, a reasonable balance here. For a workflow with production credentials, the SHA is safer.

A new major version of `auth` can lock you out of the cloud, and a new one of the artifact actions can change where files end up, so read the notes and test on a branch:

```bash
# Create update branch
git checkout -b chore/update-actions

# Edit .github/workflows/mlops-complete-pipeline.yml
# and bump one action at a time

# Push, open a pull request and watch the quality gate
git push origin chore/update-actions
```

The gate only uses three of these actions. You test the rest with a manual run from the branch.

### After thirty days there's nothing left to rebuild the model from

A model you deployed eight months ago starts acting strangely. Can you recreate it? With this workflow alone, no. GitHub deletes the artifacts after 30 days, and the SQLite registry and the model file go with them. To be able to, you need to keep four things somewhere that outlives the runner:

1. The commit, which recovers the code, `config.yaml` and `uv.lock`.
2. The hyperparameters and the seed, in a registry with its own tracking server.
3. The exact Parquet files it was trained on, for example with Object Versioning on the bucket.
4. The sweep ID, `f73ao31m` in our case, to see what else was tried.

With all four you can retrain and compare the new metrics with the old ones. Without the third, you're training the same recipe on different data.

<a name="mlops-value-proposition"></a>
## The record says which model it is, not why it was chosen

"Why should I invest time in all this when I can train a model in a notebook in 30 minutes?" Every MLOps engineer has heard that question, and for a model you train once, the notebook may be enough. The trouble starts when it has to be trained again, by you or by somebody else, and the notebook is all there is to go on.

### In a notebook, a doubled logarithm leaves no trace

```python
# notebook.ipynb

# Cell 1
import numpy as np
import pandas as pd
df = pd.read_csv('housing.csv')

# Cell 2
df['median_income'] = np.log(df['median_income'])

# Cell 3
from sklearn.ensemble import RandomForestRegressor
model = RandomForestRegressor(n_estimators=100)
model.fit(X_train, y_train)

# Cell 4
import pickle
pickle.dump(model, open('model.pkl', 'wb'))

# Cell 5
# Wait, did I transform the right column?
# Let me rerun cell 2... oh no, I ran it twice
# Now it's the log of a log, and nothing failed
```

Look at the last cell. Somebody ran the second one twice, the column became the logarithm of a logarithm, and nothing failed. Whoever inherits that `model.pkl` has no way of knowing. Step 07 of this pipeline does the same job and leaves a record:

```python
# src/model/07_registration/main.py (simplified)

# Data from GCS (single source of truth)
train_df = repository.download_dataframe(config.gcs_train_path)
test_df = repository.download_dataframe(config.gcs_test_path)
x_train, y_train = prepare_data(train_df, config.target_column)
x_test, y_test = prepare_data(test_df, config.target_column)

# Hyperparameters from the sweep's file, not typed by hand
best_params = load_best_params(config.best_params_path)

with mlflow.start_run(run_name="model_registration"):
    model = train_final_model(
        x_train=x_train,
        y_train=y_train,
        params=best_params.hyperparameters,
        model_type=best_params.model_type,
    )
    metrics = evaluate_model(model=model, x_test=x_test, y_test=y_test)

    # Everything needed to audit it later
    mlflow.log_params(best_params.hyperparameters)
    mlflow.log_metrics(metrics)
    mlflow.log_param("sweep_id", best_params.sweep_id)
    mlflow.sklearn.log_model(model, "model")
```

The data comes from a known path and the hyperparameters from the file the sweep wrote. The parameters, the metrics and the `sweep_id` stay with the model. Since it's a Python file, you can test it and read its changes in a `git diff`. And when something fails, you look in that step's folder instead of reading 300 lines of notebook to find the 20 that matter:

```bash
# Bug is in preprocessing → only edit src/data/02_preprocessing_and_imputation/
# Check it → pytest tests/
# Fix → re-run only steps 02-07, not 01
```

### Each step leaves a file someone else can open

```
models/
├── model_v1.pkl
├── model_v2.pkl
├── model_final.pkl
├── model_final_FINAL.pkl
├── model_final_REAL.pkl
├── model_production_2024_01_15.pkl  # Is this the production one?
└── model_old_backup.pkl  # Can I delete this?
```

Which hyperparameters trained `model_final_REAL.pkl`? On what data? The name doesn't say. Here, data and models have a fixed path in the bucket:

```
gs://bucket-name/
├── data/
│   ├── 01-raw/housing.parquet
│   ├── 02-processed/housing_processed.parquet
│   ├── 03-features/housing_features.parquet
│   └── 04-split/
│       ├── train/train.parquet
│       └── test/test.parquet
└── models/
    ├── 05-selection/                             # Step 05 candidate
    └── 07-registration/housing_price_model.pkl   # Registered model
```

The steps read `01-raw/` and never edit it, so you can always start over from there, and the whole team works on the same data without passing a CSV around on Slack. The fixed path has a downside: a new run overwrites the previous one unless you turn on Object Versioning for the bucket.

Notice what isn't in that tree: the fitted imputer and scaler. The pipeline saves the transformed data and not the objects that transformed it. The [wrong price](#api-architecture) at the top of this post comes out of that gap.

Splitting the work into steps also lets you rerun only what changed. In a single script, a failure in `train_model()` sends you back to the download, which is slow:

```python
# run_all.py (500 lines)

def main():
    # Download data
    df = download_data()

    # Preprocess
    df = preprocess(df)

    # Feature engineering
    df = add_features(df)

    # Train model
    model = train_model(df)

    # Deploy
    deploy_model(model)
```

```bash
# Run everything
make run-pipeline

# Run only preprocessing
make run-preprocessing

# Run from feature engineering onwards
python main.py 'main.execute_steps=[03_feature_engineering,04_segregation,05_model_selection]'

# Debugging: run only the step that failed
python main.py 'main.execute_steps=[03_feature_engineering]'
```

Each step reads from one GCS path, writes to another and logs what it did. With that contract you can test it on its own, or replace it without touching the others:

```python
# Step 03: Feature Engineering (simplified)
def run(config):
    # Input
    df = load_from_gcs(config.gcs_input_path)

    # Transform
    df_transformed = apply_feature_engineering(df)

    # Output
    save_to_gcs(df_transformed, config.gcs_output_path)

    # Side effects
    wandb.log({"optimized_n_clusters": 2})
```

At the end the model is in MLflow, and every attempt of the sweep is in W&B:

```python
# Step 07 logs three things explicitly
mlflow.log_params(params)      # n_estimators=128, max_depth=23, ...
mlflow.log_metrics(metrics)    # mape=20.4002, r2=0.78339, ...
mlflow.sklearn.log_model(model, "model")

# Load the version that carries the "production" alias
model = mlflow.sklearn.load_model("models:/housing_price_model@production")
```

```python
# Each sweep run logs its hyperparameters and metrics.
# These are the values of the run this series registers:
wandb.log({
    "n_estimators": 128,
    "max_depth": 23,
    "mape": 20.4002,
    "r2": 0.78339,
    # ... the rest of the metrics and the top 10 feature importances
})

# W&B dashboard:
# - Table with one row per run
# - Filter and sort by any metric
# - Parallel coordinates plot: hyperparameters against the metric
# - Compare several runs side-by-side
```

`log_model` saves the model and its dependencies. The hyperparameters and metrics are there because the code logs them. If you forget, nobody does it for you.

### Contain the error first, understand it later

If a model in production starts making bad predictions and there's no record, you have to work out which code and data were used, find the previous pickle, if anyone kept it, and copy it to the server over SSH. With the registry you can start from the other end: point the `production` alias at the previous version, restart the API, and investigate afterward with the hyperparameters, the metrics and the sweep ID in front of you.

The project doesn't measure how long either route takes, so there's no figure for hours saved. To get your own, time two things before and after: how long it takes you to reproduce a model, and how long to go back to the previous version.

### GradientBoosting scored better, and the repo doesn't say why RandomForest stayed

"I used Random Forest with `n_estimators=100` because that's what everyone does." The pipeline can give a better answer than that. To impute `total_bedrooms` it compared the median, the mean, KNN and IterativeImputer by hiding known values and predicting them. IterativeImputer won with an RMSE of 48.80 bedrooms; KNN had 65.48 and the median 450.53. For the geographic clusters it tried K from 2 to 20 and settled on 2, which had the highest silhouette (0.7562). The Bayesian sweep `f73ao31m` looked for the lowest MAPE, and its best run, `5q1840qa`, supplied this model's hyperparameters: `n_estimators=128, max_depth=23, min_samples_split=9, min_samples_leaf=9, max_features=log2`.

It compared algorithms too, in step 05 and on the same split. GradientBoosting got a MAPE of 16.98% and an R² of 0.8378. The RandomForest this series follows gives 20.40% and 0.7834. In January the sweep tuned the forest directly, without looking at that result, and the repo doesn't record why.

In February that changed. Step 06 now reads the winner from the file step 05 writes, and a later sweep, `aadnfqki`, took GradientBoosting to a MAPE of 16.55%.

When somebody asks in six months "why are we using this model?", you'll be able to show what was compared and by how much, and the numbers will tell them to look at the other one. The reason has to be written down the day you decide. The model version's description is a good place for it.

<a name="wandb-vs-mlflow"></a>
## W&B shows the search; MLflow says which model is in use

W&B is the lab and MLflow is the production line. In the lab, dozens of runs go by and almost all of them get thrown away, so you need to compare them. On the line there are only a few versions, and you need to know which one the API should load.

### The sweep lets you see what was tried

```python
# src/model/06_sweep/main.py (simplified)

# In the repo this lives in sweep_config.yaml
sweep_config = {
    "method": "bayes",
    "metric": {
        "name": "wmape",
        "goal": "minimize"
    },
    "early_terminate": {
        "type": "hyperband",
        "min_iter": 10,
        "eta": 3,
        "s": 2
    },
    "parameters": {
        "n_estimators": {"min": 50, "max": 500},
        "max_depth": {"min": 5, "max": 30},
        "min_samples_split": {"min": 2, "max": 20},
        "min_samples_leaf": {"min": 1, "max": 10},
        "max_features": {"values": ["sqrt", "log2"]}
    }
}

# Initialize sweep
sweep_id = wandb.sweep(sweep=sweep_config, project="housing-mlops-gcp")

# Training function that the W&B agent calls once per run
def train():
    run = wandb.init()  # W&B assigns the hyperparameters

    params = dict(wandb.config)
    model = RandomForestRegressor(**params, random_state=42)
    model.fit(X_train, y_train)

    metrics = evaluate_model(model, X_test, y_test)

    # The metric must have the same name as in sweep_config: "wmape"
    wandb.log({**params, **metrics})

    run.finish()

# config.yaml asks for 60 runs
wandb.agent(sweep_id, function=train, count=60)
```

The repo's configuration minimizes `wmape`. `f73ao31m`, the sweep behind this series' model, ran before that change and minimized `mape`. W&B builds a probabilistic model from the previous runs and uses it to pick the next hyperparameters.

The configuration also asks for Hyperband, which stops runs that are doing badly at certain checkpoints, and here it does nothing. Hyperband counts how many times a run logs the metric, and each of ours logs it once, at the end, when the forest is already trained. It would help a neural network, which reports progress every epoch.

There's a more serious problem in that code. The sweep picks its winner on the test set, and the metrics we report come from that same set, so they're a little optimistic. The right way is to choose with cross-validation or a validation split and touch the test set once.

![W&B parallel coordinates plot of a RandomForest sweep: each line is a run that crosses the axes max_depth, min_samples_leaf, max_features, MAE and RMSE, colored by RMSE from 50,000 to 74,000](/mlops/img/optimization.png)

*A RandomForest sweep of this project in W&B. The capture doesn't show the sweep ID, so it can't be tied to `f73ao31m`.*

Each line is a run, colored by its RMSE. Almost all the runs with the lowest RMSE go through small values of `min_samples_leaf`, from 1 to 3, and the worst through 5 or more; `max_depth` separates them much less. That's a hint about where to keep looking. In `f73ao31m`, which was after the lowest MAPE, the winner had `min_samples_leaf=9` and `max_depth=23`.

You can watch the plot while the sweep runs. You go for a coffee, see on your phone that the best runs share a low `min_samples_leaf`, stop the sweep and relaunch it with a narrower range. Training doesn't wait for the network, because `wandb.log()` writes to a local file and a separate process uploads it.

The winner is written to `best_params.yaml`:

```bash
# Run the sweep
make run-sweep

# In W&B you see:
# - One row per run
# - Parallel coordinates plot
# - The best run: 5q1840qa (dry-sweep-5)
```

```yaml
sweep_id: f73ao31m  # Link to W&B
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
```

Step 06 leaves it in `src/model/06_sweep/`, and it's no longer there: `aadnfqki` overwrote it, the fixed path again. This one survives because the repo keeps the RandomForest's copy in `src/model/07_registration/`.

W&B doesn't store the model that wins the selection in step 05 either. It records its `gs://...` address and the file stays in GCS, so you don't pay twice to keep it:

```python
# src/model/05_model_selection/main.py (simplified)

# Upload model to GCS
model_gcs_uri = upload_model_to_gcs(model, f"models/05-selection/{model_name}_best.pkl")

# Log reference in W&B (does NOT upload the pickle, only the URI)
artifact = wandb.Artifact(
    name="best_model_selection",
    type="model",
    description=f"Best model selected: {model_name}"
)
artifact.add_reference(model_gcs_uri, name="best_model.pkl")  # Only the URI
run.log_artifact(artifact)
```

### Going back means moving an alias and restarting

```python
# src/model/07_registration/main.py (simplified)

with mlflow.start_run(run_name="model_registration") as run:
    # Log params and metrics
    mlflow.log_params({
        "n_estimators": 128,
        "max_depth": 23,
        "min_samples_split": 9,
        "min_samples_leaf": 9,
        "max_features": "log2",
        "random_state": 42
    })
    mlflow.log_metrics({
        "mape": 20.4002,
        "rmse": 53277.02,
        "mae": 36119.02,
        "r2": 0.78339
    })
    mlflow.log_param("sweep_id", "f73ao31m")  # The way back to W&B

    # Log model
    mlflow.sklearn.log_model(model, "model")

    client = MlflowClient()

    # Create registered model (the repo ignores the error if it already exists)
    client.create_registered_model(
        name="housing_price_model",
        description="Housing price prediction model using RandomForest"
    )

    # Create new version
    model_version = client.create_model_version(
        name="housing_price_model",
        source=f"runs:/{run.info.run_id}/model",
        run_id=run.info.run_id
    )
    # In our run: version 3

    # Point the alias at it
    client.set_registered_model_alias(
        name="housing_price_model",
        alias="staging",
        version=model_version.version
    )
```

Step 07 registers the model under the next number, version 3 in our run, and gives it the `staging` alias. Older tutorials would move it through `None → Staging → Production → Archived`; MLflow has deprecated those stages and is going to remove them. An alias is a name that points to a version, and you move it whenever you like. (The repo's configuration still says `Staging` and `Production`, and the code turns them into `staging` and `production`.) With it you load the model without knowing where it lives or what number it has:

   ```
   v2  ← production   (the API loads this one)
   v3  ← staging      (being validated)
   ```

   ```python
   model = mlflow.sklearn.load_model("models:/housing_price_model@production")
   ```

Rolling back is a single call:

   ```python
   from mlflow import MlflowClient

   client = MlflowClient()

   # Problem: v3 in production has a bug. Go back to v2:
   client.set_registered_model_alias("housing_price_model", "production", "2")
   ```

Then restart the API, which loads the model at startup and doesn't watch the registry. In a test with three versions in a local registry, after the alias moved from v3 to v2, the model already in memory kept answering as v3, and a fresh load answered as v2.

The full route, from the sweep's file to production and back, has four steps:

```bash
# Step 07 reads best_params.yaml
python main.py 'main.execute_steps=[07_registration]'

# Step 07:
# 1. Trains the model with best_params
# 2. Registers it as version 3 of housing_price_model
# 3. Gives it the "staging" alias
# 4. Saves the metadata (including sweep_id)
```

```bash
# The API loads the version with the "staging" alias
docker run -p 8080:8080 \
  -e MLFLOW_TRACKING_URI=https://mlflow.example.com \
  -e MLFLOW_MODEL_NAME=housing_price_model \
  -e MLFLOW_MODEL_STAGE=Staging \
  housing-api:latest

# Run tests, validate metrics, review predictions
```

```python
from mlflow import MlflowClient

client = MlflowClient()

candidate = client.get_model_version_by_alias("housing_price_model", "staging")
client.set_registered_model_alias("housing_price_model", "production", candidate.version)

# Restart the API so it loads the new version
```

```python
# Back to the previous version, and restart the API
client.set_registered_model_alias("housing_price_model", "production", "2")
```

In the repo nobody promotes by hand: `scripts/promote_model.py` checks the limits first. Write down which version was in production before you promote, because MLflow moves the alias and doesn't keep a "previous" one for you.

Each version also carries tags and a description:

   ```python
   # Tags you can search, and that the promotion script reads
   for key, value in {"algorithm": "RandomForest", "r2": "0.7834", "mape": "20.40"}.items():
       client.set_model_version_tag("housing_price_model", version, key, value)

   # Description in Markdown
   client.update_model_version(
       name="housing_price_model",
       version=version,
       description="""
   # Housing Price Prediction Model

   **Algorithm:** RandomForest
   **Metrics:** MAPE 20.40%, R² 0.7834
   """
   )
   ```

The promotion script reads the tags. A person reads the description, and it's missing the reason: why this model and not the GradientBoosting one.

### The steps show up as separate runs

```python
# main.py (simplified)

@hydra.main(config_path="conf", config_name="config", version_base="1.3")
def go(config: DictConfig) -> None:
    # MLflow launches each step as a project

    # Step 01: Download
    mlflow.run(
        uri="src/data/01_download_data",
        entry_point="main",
        env_manager="local",
        parameters={
            "file_url": config.download_data.file_url,
            "gcs_output_path": config.download_data.gcs_output_path,
            # ...
        }
    )

    # Step 02: Preprocessing
    mlflow.run(
        uri="src/data/02_preprocessing_and_imputation",
        entry_point="main",
        env_manager="local",
        parameters={
            "gcs_input_path": config.preprocessing.gcs_input_path,
            # ...
        }
    )

    # ... Steps 03-07
```

MLflow launches the pipeline too, and each step becomes its own run, with the parameters it received. `main.py` doesn't group them, so they appear one after another in the list. To see the whole execution as a tree, open a parent run around the calls:

```python
with mlflow.start_run(run_name="end_to_end_pipeline"):
    ...  # the mlflow.run(...) calls go here and show up as child runs
```

### Either tool could do most of the other's job

| Responsibility | We use | Could the other one do it? |
|-----------------|--------|----------------------------|
| **Bayesian hyperparameter search** | W&B Sweeps | Yes, MLflow with Optuna |
| **Dashboards while the sweep runs** | W&B | Yes, the MLflow UI, if you host the server |
| **Parallel coordinates** | W&B | Yes |
| **Model registry** | MLflow | Yes, W&B Registry |
| **Loading the model in the API** | MLflow | Yes, downloading a W&B artifact |
| **Rollback** | MLflow aliases | Yes, W&B aliases |
| **Launching the pipeline steps** | MLflow Projects | Partly, W&B Launch |
| **Storing data** | Neither: GCS | — |
| **API prediction logs** | W&B | Yes |

With W&B alone, you'd have to change how the API loads the model and launch the steps some other way. With MLflow alone, you'd replace the sweep with Optuna or something like it, log every trial, and host the tracking server if the team wants to see it from anywhere. What MLflow doesn't bring is the hosted service that hands out hyperparameters to each agent, and that's what W&B is for. The registry stays in MLflow because that tool already launches the pipeline and because you can host it yourself.

Having both costs you two places to look and two sets of credentials. W&B has a free plan and paid plans per user, with limits and prices that change. MLflow is open source, and what you pay for is a server, a database, the storage and the time to maintain them, which almost never shows up in the comparison. If somebody on your team already looks after servers, that's cheap; if not, the hosted service may be the cheaper one. Starting from scratch, begin with one and add the other when you miss it.

<a name="docker-mlflow"></a>
## The history lives in the container and goes away with it

The project has three Dockerfiles: one trains, another serves the predictions, and the third shows the form. The same image runs on your laptop, in CI and in production. Rebuild it without pinning the versions and the base image, and you'll get a different one.

### The training image carries compilers just in case

```dockerfile
# =================================================================
# Dockerfile for MLOps Pipeline Execution
# Purpose: Run the complete training pipeline in containerized environment
# =================================================================

FROM python:3.12-slim

LABEL maintainer="danieljimenez88m@gmail.com"
LABEL description="Housing Price Prediction - MLOps Pipeline"

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for better caching
COPY pyproject.toml ./
COPY requirements.txt* ./

# Install Python dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir uv && \
    uv pip install --system -e .

# Copy application code
COPY . .

# Set environment variables
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# Create necessary directories
RUN mkdir -p mlruns outputs models

# Default command runs the pipeline
CMD ["python", "main.py"]
```

```dockerfile
RUN apt-get install -y gcc g++ git curl
```

`gcc` and `g++` are there for packages that compile C or C++ code when they install. The big ones (numpy, scipy, scikit-learn) publish prebuilt wheels for Linux, so with `python:3.12-slim` on a common architecture you often don't need them. Try taking them out. If the build passes, they weren't doing anything.

```dockerfile
# Copy requirements first for better caching
COPY pyproject.toml ./
COPY requirements.txt* ./
RUN pip install ...

# Copy application code AFTER
COPY . .
```

The dependencies are copied before the code to make use of the cache. As long as only your Python changes, Docker reuses the install layer, which is the slow one.

```dockerfile
RUN mkdir -p mlruns outputs models
```

The folders make it clear where to mount volumes. MLflow would create `mlruns/` on its own, `outputs/` holds plots and intermediate analysis, and `models/` holds the models before they go up to GCS.

### Without a volume, the registry lasts as long as the container

```python
# main.py (simplified)
import os
from pathlib import Path

import mlflow

PROJECT_ROOT = Path(__file__).parent

# If MLFLOW_TRACKING_URI is configured, use that server
tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
if not tracking_uri:
    tracking_uri = f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').resolve()}"
    os.environ["MLFLOW_TRACKING_URI"] = tracking_uri  # The steps inherit it

mlflow.set_tracking_uri(tracking_uri)
```

```bash
docker run --env-file .env housing-pipeline:latest

# MLflow writes to /app/mlflow.db inside the container
```

If you don't set `MLFLOW_TRACKING_URI`, the runs, the metrics and the registry go to a SQLite file, `mlflow.db`, next to the code. Delete the container and you lose the history and the registered versions, exactly what somebody would want to look up later. On a single machine it's enough to mount two folders, one for the database and one for the artifacts. Mounting only `mlruns/` won't do, because the history is in the database:

```bash
# Build
docker build -t housing-pipeline:latest .

# Run, keeping the MLflow history on your machine
mkdir -p mlflow-data mlruns
docker run \
  --env-file .env \
  -e MLFLOW_TRACKING_URI=sqlite:////app/mlflow-data/mlflow.db \
  -v "$(pwd)/mlflow-data:/app/mlflow-data" \
  -v "$(pwd)/mlruns:/app/mlruns" \
  housing-pipeline:latest

# Run with specific steps
docker run \
  --env-file .env \
  housing-pipeline:latest \
  python main.py 'main.execute_steps=[03_feature_engineering,05_model_selection]'

# See logs in real-time
docker logs -f <container-id>
```

A team needs a separate server. The repo has one in `deployment/mlflow-docker-compose.yaml`, apart from the main Compose file, and with the same problem: no volume, so its database goes away with the container. This is a way to add it to the main file and keep the history:

```yaml
# docker-compose.yaml
services:
  mlflow:
    image: ghcr.io/mlflow/mlflow:v3.8.1
    container_name: mlflow-server
    ports:
      - "127.0.0.1:5000:5000"
    volumes:
      - mlflow-data:/mlflow
    command: >
      mlflow server
      --backend-store-uri sqlite:////mlflow/mlflow.db
      --artifacts-destination /mlflow/artifacts
      --host 0.0.0.0
      --port 5000
      --allowed-hosts "mlflow:5000,localhost:*"

  pipeline:
    build: .
    environment:
      - MLFLOW_TRACKING_URI=http://mlflow:5000
      - GCP_PROJECT_ID=${GCP_PROJECT_ID}
      - GCS_BUCKET_NAME=${GCS_BUCKET_NAME}
      - WANDB_API_KEY=${WANDB_API_KEY}
      - WANDB_PROJECT=${WANDB_PROJECT}
    depends_on:
      - mlflow

volumes:
  mlflow-data:
```

Version 3.8.1 is the one in `uv.lock`. Keep client and server close: the pipeline's Dockerfile installs from `pyproject.toml`, which only asks for `mlflow>=2.10.0`, so pin it there too. Without `--allowed-hosts`, MLflow 3.8.1 answers `403 Invalid Host header` to anyone who calls it `mlflow:5000`, which is the very name the pipeline uses. The port is bound to `127.0.0.1` because the server has no login, and that way only your machine can open the UI. If you'd rather keep the artifacts in GCS, change `--artifacts-destination` to `gs://your-bucket/mlflow` and build an image with `google-cloud-storage`, which the official one doesn't include.

The same server can live on Cloud Run. The repo doesn't do this, and what follows is a starting point:

```bash
# IMAGE is your own: the official one plus google-cloud-storage and psycopg2-binary
gcloud run deploy mlflow-server \
  --image "$IMAGE" \
  --region us-central1 \
  --port 5000 \
  --no-allow-unauthenticated \
  --service-account "$MLFLOW_SERVICE_ACCOUNT" \
  --set-secrets "MLFLOW_BACKEND_STORE_URI=mlflow-db-uri:latest" \
  --command mlflow \
  --args "server,--host=0.0.0.0,--port=5000,--artifacts-destination=gs://your-bucket/mlflow,--allowed-hosts=*"
```

With a public MLflow, anyone who has the URL can read your experiments and move the `production` alias; `--no-allow-unauthenticated` leaves access to IAM. The database address contains a password, so it comes in from Secret Manager with `--set-secrets`. The database has to be external, such as PostgreSQL, because Cloud Run's disk disappears with each instance and SQLite would go with it. `--allowed-hosts=*` is acceptable only because IAM already filters who gets in; once you know the service URL, put that host there. Clients identify themselves with a token:

```bash
export MLFLOW_TRACKING_URI=$(gcloud run services describe mlflow-server \
  --region us-central1 --format 'value(status.url)')
export MLFLOW_TRACKING_TOKEN=$(gcloud auth print-identity-token)
```

That token expires, so a long pipeline has to renew it.

### `/health` answers 200 with no model loaded

```dockerfile
# =================================================================
# Dockerfile for Housing Price Prediction API
# Purpose: Production-ready FastAPI service for Cloud Run deployment
# =================================================================

FROM python:3.12-slim

LABEL maintainer="danieljimenez88m@gmail.com"
LABEL description="Housing Price Prediction API - FastAPI Service"

WORKDIR /app

# Install system dependencies (only curl for healthcheck)
RUN apt-get update && apt-get install -y \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for better caching
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY app/ ./app/

# Create models directory
RUN mkdir -p models

# Set environment variables
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV PORT=8080

# Expose port
EXPOSE 8080

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD curl -f http://localhost:8080/health || exit 1

# Run the application
CMD exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT}
```

The API image installs neither compilers nor `git`, and the only system package is `curl`, for the health check. That leaves less to download and less software to keep up to date, though your Cloud Run bill doesn't go down: you pay for the CPU and memory you assign to the service, and according to Google the size of the image doesn't count toward memory or startup time. The last line reads the port Cloud Run injects in `PORT`, 8080 by default. With `exec`, uvicorn replaces the shell, receives the SIGTERM directly and can shut down in order:

```dockerfile
ENV PORT=8080
CMD exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT}
```

Docker checks that the API is up, with this instruction. Cloud Run and Kubernetes ignore it and use their own probes, which the repo configures in `api/cloudrun.yaml`:

```dockerfile
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD curl -f http://localhost:8080/health || exit 1
```

```yaml
startupProbe:
  httpGet:
    path: /health
    port: 8080
  initialDelaySeconds: 30
  periodSeconds: 10
  timeoutSeconds: 5
  failureThreshold: 3
livenessProbe:
  httpGet:
    path: /health
    port: 8080
  periodSeconds: 30
  timeoutSeconds: 5
  failureThreshold: 3
```

Docker marks the container "unhealthy" after 3 failures in a row, not counting those in the first 40 seconds, which are there for loading the model. You can see it in `docker ps`, and Compose can use it to order the startup. It doesn't restart the container for that: `restart: unless-stopped` only reacts when the process ends.

They all ask `/health`, and the answer there is misleading. When the model doesn't load, the body says `degraded` and the code is still 200, which to a probe is a healthy container. If you don't want traffic without a model, return a 503 in that case.

### The frontend waits for the API to start, not to be ready

```dockerfile
# =================================================================
# Dockerfile for Streamlit Frontend
# Purpose: Interactive web interface for housing price predictions
# =================================================================

FROM python:3.12-slim

LABEL maintainer="danieljimenez88m@gmail.com"
LABEL description="Housing Price Prediction - Streamlit Frontend"

WORKDIR /app

RUN apt-get update && apt-get install -y curl && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

COPY app.py .

# Create .streamlit directory for config
RUN mkdir -p .streamlit

# Streamlit configuration
RUN echo '\
[server]\n\
port = 8501\n\
address = "0.0.0.0"\n\
headless = true\n\
enableCORS = false\n\
enableXsrfProtection = true\n\
\n\
[browser]\n\
gatherUsageStats = false\n\
\n\
[theme]\n\
primaryColor = "#FF4B4B"\n\
backgroundColor = "#FFFFFF"\n\
secondaryBackgroundColor = "#F0F2F6"\n\
textColor = "#262730"\n\
font = "sans serif"\n\
' > .streamlit/config.toml

ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD curl -f http://localhost:8501/_stcore/health || exit 1

CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
```

The Streamlit configuration is generated when the image is built: listen on `0.0.0.0`, don't open a browser, and the theme colors. One line does nothing: Streamlit doesn't accept `enableCORS = false` together with `enableXsrfProtection = true` and turns CORS protection back on, which is fine for this app. Its health check, `/_stcore/health`, comes built in and returns 200 if the app is running:

```dockerfile
RUN echo '...' > .streamlit/config.toml
```

```toml
[theme]
primaryColor = "#FF4B4B"
backgroundColor = "#FFFFFF"
secondaryBackgroundColor = "#F0F2F6"
textColor = "#262730"
```

```dockerfile
HEALTHCHECK CMD curl -f http://localhost:8501/_stcore/health || exit 1
```

The app looks for the API at the address you give it in `API_URL`:

```python
# streamlit_app/app.py (simplified)

import os
from typing import Any, Dict, Optional

import requests
import streamlit as st

# Read API URL from environment variable
API_URL = os.getenv("API_URL", "http://localhost:8080")
API_PREDICT_ENDPOINT = f"{API_URL}/api/v1/predict"

def make_prediction(features: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Call API to get prediction."""
    payload = {"instances": [features]}

    try:
        response = requests.post(
            API_PREDICT_ENDPOINT,
            json=payload,
            timeout=10
        )
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        st.error(f"API Error: {e}")
        return None

# Streamlit UI
st.title("Housing Price Prediction")

with st.form("prediction_form"):
    longitude = st.number_input("Longitude", value=-122.23)
    latitude = st.number_input("Latitude", value=37.88)
    # ... more inputs

    submitted = st.form_submit_button("Predict")

    if submitted:
        features = {
            "longitude": longitude,
            "latitude": latitude,
            # ... all nine fields the API requires
        }

        result = make_prediction(features)

        if result:
            prediction = result["predictions"][0]["predicted_price"]
            st.success(f"Predicted Price: ${prediction:,.2f}")
```

```bash
# Docker Compose: Use service name
docker-compose up
# Streamlit automatically receives API_URL=http://api:8080

# Local development: Use localhost
API_URL=http://localhost:8080 streamlit run app.py

# Production: Use Cloud Run URL
API_URL=https://housing-api-xyz.run.app streamlit run app.py
```

Compose brings up the two services that stay on. The training one isn't there, because it runs, leaves a model and finishes:

```yaml
# docker-compose.yaml (shortened)
services:
  api:
    build:
      context: ./api
      dockerfile: Dockerfile
    container_name: housing-price-api
    ports:
      - "8080:8080"
    environment:
      - PORT=8080
      - LOCAL_MODEL_PATH=/app/models/trained/housing_price_model.pkl
      - WANDB_API_KEY=${WANDB_API_KEY}
    volumes:
      - ./models:/app/models:ro
    restart: unless-stopped
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8080/health"]
      interval: 30s
      timeout: 10s
      retries: 3
    networks:
      - mlops-network

  streamlit:
    build:
      context: ./streamlit_app
      dockerfile: Dockerfile
    container_name: housing-streamlit
    ports:
      - "8501:8501"
    environment:
      - API_URL=http://api:8080
    depends_on:
      - api
    restart: unless-stopped
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8501/_stcore/health"]
      interval: 30s
      timeout: 10s
      retries: 3
    networks:
      - mlops-network

networks:
  mlops-network:
    driver: bridge
    name: housing-mlops-network
```

```yaml
networks:
  - mlops-network
```

```yaml
volumes:
  - ./models:/app/models:ro
```

```yaml
depends_on:
  - api
```

On the shared network, Streamlit calls the API by its service name, `http://api:8080`. The model is mounted read-only (`:ro`) so an attacker who gets into the container can't overwrite it. That matters more than usual here, because it's a pickle, and loading a pickle runs code.

`depends_on`, written like this, waits for the API's container to start. To make it wait until the API answers, ask for the healthcheck that already exists:

```yaml
depends_on:
  api:
    condition: service_healthy
```

That healthcheck asks the same `/health`, so an API with no model counts as ready too.

Watch step 2 below. The training container leaves the pickle in step 07's folder, outside the one you mount, so until that's fixed the API starts with no model:

```bash
# 1. Build the API and Streamlit images
docker-compose build

# 2. Train the model (its image isn't in Compose)
docker build -t housing-pipeline:latest .
docker run --env-file .env -v "$(pwd)/models:/app/models" housing-pipeline:latest

# 3. Start API + Streamlit
docker-compose up -d

# 4. Verify health
curl http://localhost:8080/health
curl http://localhost:8501/_stcore/health

# 5. See logs
docker-compose logs -f

# 6. Stop everything
docker-compose down
```

![Streamlit form with the fields of a district: median age 18, 880 rooms, a map of California with the location and the Predict House Price button](/mlops/img/app1.png)

![Result in Streamlit: a predicted value of $337,393.51, a radar chart that compares the district with typical values, and the table with the inputs that were sent](/mlops/img/app2.png)

*The frontend before and after asking for a prediction. The inputs aren't the ones from the district at the top, so the price is different.*

<a name="api-architecture"></a>
## The API answers 200 with the wrong price

The wrong price comes out of a small project, split into layers. `routers` receives the nine fields, and `core` loads the model and prepares the data, which is where things go wrong:

```
api/
├── app/
│   ├── main.py                    # FastAPI app + lifespan management
│   ├── core/
│   │   ├── config.py              # Pydantic Settings (env vars)
│   │   ├── model_loader.py        # Multi-source model loading
│   │   ├── wandb_logger.py        # Prediction logging
│   │   └── preprocessor.py        # Raw features → model columns
│   ├── routers/
│   │   └── predict.py             # Prediction endpoints
│   └── models/
│       └── schemas.py             # Pydantic request/response models
├── requirements.txt
├── Dockerfile
└── tests/
```

### The model loads once, from the first source that answers

```python
# BAD: Load model on every request
@app.post("/predict")
def predict(features):
    model = pickle.load(open("model.pkl", "rb"))  # Every single request
    return model.predict(features)
```

Written that way, every request opens the pickle, and ten at once are ten copies of the model in memory. The API loads it a single time, before it starts taking requests, and hands it to the router and to `/health`:

```python
# api/app/main.py (simplified)

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifecycle manager for the FastAPI application.
    Loads the model on startup and cleans up on shutdown.
    """
    logger.info("Starting up API...")

    # STARTUP: Load model ONCE
    wandb_logger = WandBLogger(project=settings.WANDB_PROJECT, enabled=True)
    predict.set_wandb_logger(wandb_logger)

    model_loader = ModelLoader(
        local_model_path=settings.LOCAL_MODEL_PATH,
        gcs_bucket=settings.GCS_BUCKET or None,
        gcs_model_path=settings.GCS_MODEL_PATH if settings.GCS_BUCKET else None,
        mlflow_model_name=settings.MLFLOW_MODEL_NAME or None,
        mlflow_model_stage=settings.MLFLOW_MODEL_STAGE,
        mlflow_tracking_uri=settings.MLFLOW_TRACKING_URI or None,
    )

    try:
        logger.info("Loading model...")
        model_loader.load_model()
        logger.info(f"Model loaded: {model_loader.model_version}")

        # Hand the loader to the router: without this line, /predict returns 500
        predict.set_model_loader(model_loader)

        # And keep it in the app state, where /health looks for it
        app.state.model_loader = model_loader
        app.state.wandb_logger = wandb_logger

    except Exception as e:
        logger.error(f"Failed to load model: {str(e)}")
        logger.warning("API will start but predictions will fail")

    yield  # API runs here

    # SHUTDOWN: Cleanup
    logger.info("Shutting down API...")
    wandb_logger.close()


# Use lifespan in FastAPI
app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    lifespan=lifespan  # CRITICAL
)

app.include_router(predict.router)
```

In exchange it takes longer to start, and a new model doesn't get in until you restart it. The repo doesn't include a load test, so there's no response time to quote.

Environment variables decide where the model comes from. Pydantic converts and validates them at startup: if you add `PORT: int` and somebody writes `PORT=abc`, the API won't come up. An empty `MLFLOW_MODEL_NAME` means "skip MLflow."

```python
# api/app/core/config.py

from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    PROJECT_NAME: str = "Housing Price Prediction API"
    VERSION: str = "1.0.0"
    API_V1_STR: str = "/api/v1"

    # Model - MLflow (priority 1)
    MLFLOW_MODEL_NAME: str = ""
    MLFLOW_MODEL_STAGE: str = "Production"
    MLFLOW_TRACKING_URI: str = ""

    # Model - GCS (priority 2)
    GCS_BUCKET: str = ""
    GCS_MODEL_PATH: str = "models/trained/housing_price_model.pkl"

    # Model - Local (priority 3, fallback)
    LOCAL_MODEL_PATH: str = "models/trained/housing_price_model.pkl"

    # Weights & Biases
    WANDB_API_KEY: str = ""
    WANDB_PROJECT: str = "housing-mlops-api"

    model_config = SettingsConfigDict(
        env_file=".env",      # Read from .env automatically
        case_sensitive=True,  # MLFLOW_MODEL_NAME != mlflow_model_name
        extra="ignore",       # Other variables in .env don't break it
    )
```

```python
from app.core.config import Settings

settings = Settings()  # Read env vars + .env

if settings.MLFLOW_MODEL_NAME:  # Type-safe check
    model = load_from_mlflow(settings.MLFLOW_MODEL_NAME)
```

There are three sources, tried in order. The same image works for production, staging and development without an `if ENVIRONMENT == "production"` in the code:

```
1. MLflow Registry   if MLFLOW_MODEL_NAME is set
        ↓ fails
2. GCS               if GCS_BUCKET is set
        ↓ fails
3. Local file        LOCAL_MODEL_PATH
```

```
Try to load from:
1. MLflow Registry (if MLFLOW_MODEL_NAME is configured)
   ↓ If fails
2. GCS (if GCS_BUCKET is configured)
   ↓ If fails
3. Local filesystem (last resort)
   ↓ If fails
4. API starts but `/predict` returns 500 and `/health` says "degraded"
```

```bash
# Production (.env.production)
MLFLOW_MODEL_NAME=housing_price_model
MLFLOW_MODEL_STAGE=Production
MLFLOW_TRACKING_URI=https://mlflow.company.com
# GCS_BUCKET stays empty → GCS is skipped

# Staging (.env.staging)
MLFLOW_MODEL_NAME=housing_price_model
MLFLOW_MODEL_STAGE=Staging
# Same setup, different alias

# Local development (.env.local)
LOCAL_MODEL_PATH=models/trained/housing_price_model.pkl
# Without MLflow or GCS → load from local directly
```

```bash
# Production: Load from MLflow (the "production" alias)
docker run -p 8080:8080 \
  -e MLFLOW_TRACKING_URI=https://mlflow.example.com \
  -e MLFLOW_MODEL_NAME=housing_price_model \
  -e MLFLOW_MODEL_STAGE=Production \
  housing-api:latest

# Staging: Load from GCS
docker run -p 8080:8080 \
  -e GCS_BUCKET=my-bucket \
  -e GCS_MODEL_PATH=models/trained/housing_price_model.pkl \
  housing-api:latest

# Development: Load from local
docker run -p 8080:8080 \
  -v $(pwd)/models:/app/models \
  -e LOCAL_MODEL_PATH=/app/models/trained/housing_price_model.pkl \
  housing-api:latest
```

The loader is that cascade written in Python:

```python
# api/app/core/model_loader.py (simplified)

class ModelLoader:
    """Handles loading ML models from various sources."""

    def __init__(
        self,
        local_model_path: Optional[str] = None,
        gcs_bucket: Optional[str] = None,
        gcs_model_path: Optional[str] = None,
        mlflow_model_name: Optional[str] = None,
        mlflow_model_stage: Optional[str] = None,
        mlflow_tracking_uri: Optional[str] = None
    ):
        self.local_model_path = local_model_path
        self.gcs_bucket = gcs_bucket
        self.gcs_model_path = gcs_model_path
        self.mlflow_model_name = mlflow_model_name
        self.mlflow_model_stage = mlflow_model_stage
        self.mlflow_tracking_uri = mlflow_tracking_uri
        self._model: Optional[Any] = None  # Cached in memory
        self._model_version: str = "unknown"
        self._preprocessor = HousingPreprocessor()

    def load_from_mlflow(self, name: str, stage: str, tracking_uri: Optional[str]) -> Any:
        """Resolve the alias and load the model."""
        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)

        alias = stage.strip().lower()  # "Production" → "production"
        model_uri = f"models:/{name}@{alias}"
        model = mlflow.sklearn.load_model(model_uri)
        self._model_version = model_uri
        return model

    # load_from_gcs and load_from_local download or open the pickle,
    # and use the file name as the version

    def load_model(self) -> Any:
        """Load model with cascade fallback strategy."""
        if self._model is not None:
            return self._model  # Already loaded: it doesn't check the registry again

        # Priority 1: MLflow Registry
        if self.mlflow_model_name:
            try:
                logger.info(f"Attempting MLflow load: {self.mlflow_model_name}/{self.mlflow_model_stage}")
                self._model = self.load_from_mlflow(
                    self.mlflow_model_name,
                    self.mlflow_model_stage,
                    self.mlflow_tracking_uri
                )
                return self._model
            except Exception as e:
                logger.warning(f"MLflow load failed: {str(e)}, trying GCS...")

        # Priority 2: GCS
        if self.gcs_bucket and self.gcs_model_path:
            try:
                logger.info(f"Attempting GCS load: gs://{self.gcs_bucket}/{self.gcs_model_path}")
                self._model = self.load_from_gcs(self.gcs_bucket, self.gcs_model_path)
                return self._model
            except Exception as e:
                logger.warning(f"GCS load failed: {str(e)}, trying local...")

        # Priority 3: Local filesystem
        if self.local_model_path and Path(self.local_model_path).exists():
            logger.info(f"Attempting local load: {self.local_model_path}")
            self._model = self.load_from_local(self.local_model_path)
            return self._model

        # All strategies failed
        raise RuntimeError(
            "Could not load model from any source. "
            "Check MLflow/GCS/local configuration."
        )

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        """Make predictions with preprocessing."""
        if not self.is_loaded:
            raise RuntimeError("Model not loaded")

        # One-hot encoding, cluster label and column order.
        # It does NOT scale the features as training does
        processed_features = self._preprocessor.transform(features)

        # Predict
        predictions = self._model.predict(processed_features)

        return predictions

    @property
    def model_version(self) -> str:
        """Where the loaded model came from."""
        return self._model_version

    @property
    def is_loaded(self) -> bool:
        """Check if model is loaded."""
        return self._model is not None
```

MLflow goes first because it resolves the alias, wherever the file is stored, and because the version arrives with its dependencies, metrics and tags. The other two sources give you a pickle and nothing else:

```python
# MLflow load
model = mlflow.sklearn.load_model("models:/housing_price_model@production")
```

```python
# GCS load
from google.cloud import storage
client = storage.Client()
bucket = client.bucket("my-bucket")
blob = bucket.blob("models/trained/housing_price_model.pkl")
model_bytes = blob.download_as_bytes()
model = pickle.loads(model_bytes)
```

```python
# Local load
with open("models/trained/housing_price_model.pkl", "rb") as f:
    model = pickle.load(f)
```

The file in GCS is always "the latest," and nothing says whether it's staging or production. It may be enough if you have a single model and don't want to host MLflow. The local file is for development, for debugging, for the CI smoke test and for Compose, which in this repo uses it as the main source.

The cascade can also hide an error. `LOCAL_MODEL_PATH` always has a value, so if MLflow fails in production and the image has an old pickle at that path, the API serves it and leaves only a warning in the logs. After each deployment, check `model_version` in the response, or `/api/v1/model/info`.

### Pydantic stops a longitude of −200

```python
# BAD: Manual validation prone to errors
@app.post("/predict")
def predict(request: dict):
    if "longitude" not in request:
        return {"error": "missing longitude"}
    if not isinstance(request["longitude"], (int, float)):
        return {"error": "longitude must be number"}
    if request["longitude"] < -180 or request["longitude"] > 180:
        return {"error": "longitude out of range"}
    # ... 50 more lines of manual validation
```

Validating by hand means repeating that field by field, with messages that don't match one another. With Pydantic, the rules go in a class. (This is the file the `.gitignore` leaves out. If you cloned the repo, create it with the classes in this section.)

```python
# api/app/models/schemas.py

from typing import List, Optional

from pydantic import BaseModel, Field, field_validator

class HousingFeatures(BaseModel):
    """Input features for housing price prediction."""

    longitude: float = Field(
        ...,  # Required
        description="Longitude coordinate",
        ge=-180,  # greater or equal
        le=180    # less or equal
    )
    latitude: float = Field(..., description="Latitude coordinate", ge=-90, le=90)
    housing_median_age: float = Field(..., description="Median age of houses", ge=0)
    total_rooms: float = Field(..., description="Total number of rooms", ge=0)
    total_bedrooms: float = Field(..., description="Total number of bedrooms", ge=0)
    population: float = Field(..., description="Block population", ge=0)
    households: float = Field(..., description="Number of households", ge=0)
    median_income: float = Field(..., description="Median income", ge=0)
    ocean_proximity: str = Field(..., description="Proximity to ocean")

    @field_validator('ocean_proximity')
    @classmethod
    def validate_ocean_proximity(cls, v: str) -> str:
        """Validate ocean proximity values."""
        valid_values = ['<1H OCEAN', 'INLAND', 'ISLAND', 'NEAR BAY', 'NEAR OCEAN']
        if v.upper() not in valid_values:
            raise ValueError(
                f"ocean_proximity must be one of: {', '.join(valid_values)}"
            )
        return v.upper()  # Normalize to uppercase

    model_config = {
        "json_schema_extra": {
            "examples": [{
                "longitude": -122.23,
                "latitude": 37.88,
                "housing_median_age": 41.0,
                "total_rooms": 880.0,
                "total_bedrooms": 129.0,
                "population": 322.0,
                "households": 126.0,
                "median_income": 8.3252,
                "ocean_proximity": "NEAR BAY"
            }]
        }
    }
```

Text where a number goes, a longitude of −200 or an unknown `ocean_proximity` never gets to the model:

   ```json
   {"longitude": "not a number"}  // Rejected: 422
   ```

   ```json
   {"longitude": -200}  // Rejected: 422, "Input should be greater than or equal to -180"
   ```

   ```json
   {"ocean_proximity": "INVALID"}  // Rejected: 422, "ocean_proximity must be one of: ..."
   ```

The `/docs` page comes from the same class, with the fields, the examples and a form to try them. Inside the code, each field arrives with its type:

   ```python
   features = HousingFeatures(**request_json)
   features.longitude  # Type: float (not Optional[Any])
   ```

One request can carry several districts. That's fewer HTTP calls, and the forest predicts the whole table at once:

```python
class PredictionRequest(BaseModel):
    """Request model for single or batch predictions."""

    instances: List[HousingFeatures] = Field(
        ...,
        description="List of housing features for prediction",
        min_length=1  # At least one instance
    )
```

```json
{
  "instances": [
    {"longitude": -122.23, ...},  // Predict house 1
    {"longitude": -118.45, ...},  // Predict house 2
    {"longitude": -121.89, ...}   // Predict house 3
  ]
}
```

A very large batch takes longer, uses more memory and can hit a timeout. The repo doesn't set a limit, so add one:

```python
instances: List[HousingFeatures] = Field(
    ...,
    min_length=1,
    max_length=100  # Pick yours by measuring
)
```

The response and the errors have their own classes too:

```python
class PredictionResult(BaseModel):
    """Individual prediction result."""
    predicted_price: float = Field(..., description="Predicted median house value")
    confidence_interval: Optional[dict] = Field(
        None,
        description="Confidence interval (if available)"
    )

class PredictionResponse(BaseModel):
    """Response model for predictions."""
    predictions: List[PredictionResult] = Field(..., description="List of predictions")
    model_version: str = Field(..., description="Model version used")

    model_config = {
        "json_schema_extra": {
            "examples": [{
                "predictions": [{
                    "predicted_price": 352009.54,
                    "confidence_interval": None
                }],
                "model_version": "housing_price_model"
            }]
        }
    }


class ErrorResponse(BaseModel):
    """Body of the 400 and 500 errors."""
    error: str
    detail: Optional[str] = None


class HealthResponse(BaseModel):
    """What /health returns."""
    status: str
    model_loaded: bool
    version: str
```

`confidence_interval` is always `null`, because the API doesn't calculate one. `model_version` says less than it promises. If the model came from a file, it's the file's name (`housing_price_model`); if it came from MLflow, it's the address with the alias (`models:/housing_price_model@production`), and the alias moves. Neither gives you the version number. To know which one answered, resolve the alias when you load the model and return the number.

### A 422 never reaches our code

```python
# api/app/routers/predict.py

from fastapi import APIRouter, HTTPException, status

router = APIRouter(prefix="/api/v1", tags=["predictions"])

# Global instances (set by main.py)
model_loader: ModelLoader = None
wandb_logger: WandBLogger = None

def set_model_loader(loader: ModelLoader) -> None:
    """Called from the lifespan, once the model is loaded."""
    global model_loader
    model_loader = loader

def set_wandb_logger(logger_instance: WandBLogger) -> None:
    global wandb_logger
    wandb_logger = logger_instance
```

```
/api/v1/predict  ← Version 1 of the API
/api/v2/predict  ← Version 2 (breaking changes)
```

The `/api/v1` prefix lets you publish an incompatible v2 and keep v1 until nobody uses it. This is the main endpoint:

```python
@router.post(
    "/predict",
    response_model=PredictionResponse,
    status_code=status.HTTP_200_OK,
    responses={
        400: {"model": ErrorResponse, "description": "Invalid input data"},
        500: {"model": ErrorResponse, "description": "Prediction failed"},
    },
    summary="Predict housing prices",
    description="Make predictions for housing prices based on input features"
)
def predict(request: PredictionRequest) -> PredictionResponse:
    """
    Predict housing prices for given features.
    """
    # 1. Check model loaded
    if model_loader is None or not model_loader.is_loaded:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Model not loaded"
        )

    start_time = time.time()

    try:
        # 2. Convert Pydantic models to DataFrame
        features_list = [instance.model_dump() for instance in request.instances]
        df = pd.DataFrame(features_list)

        # 3. Make predictions
        predictions = model_loader.predict(df)

        # 4. Calculate metrics
        response_time_ms = (time.time() - start_time) * 1000

        # 5. Format response
        results = [
            PredictionResult(predicted_price=float(pred))
            for pred in predictions
        ]

        # 6. Log to W&B
        if wandb_logger:
            wandb_logger.log_prediction(
                features=features_list,
                predictions=[float(p) for p in predictions],
                model_version=model_loader.model_version,
                response_time_ms=response_time_ms
            )

        return PredictionResponse(
            predictions=results,
            model_version=model_loader.model_version
        )

    except ValueError as e:
        # The preprocessing couldn't handle the data
        if wandb_logger:
            wandb_logger.log_error("validation_error", str(e), features_list)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid input data: {str(e)}"
        )

    except Exception as e:
        # Unexpected error (e.g., corrupted model, OOM)
        if wandb_logger:
            wandb_logger.log_error("prediction_error", str(e))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed: {str(e)}"
        )
```

| Code | Who returns it | When |
|---|---|---|
| **422** | FastAPI, before entering the function | The body doesn't match the schema: a missing field, a type or range error, an invalid `ocean_proximity` |
| **400** | Our `except ValueError` | The data passed the schema but the preprocessing rejected it |
| **500** | Our `except Exception`, or no model loaded | Something broke on our side |

The 400 and the 422 are the client's fault, and sending the same thing again won't help. The 500 is ours, and the client can retry. W&B logs the 400s and 500s that come out of the prediction. FastAPI returns the 422 before entering the function, so if a client sends `ocean_proximity="INVALID"` a thousand times, W&B never hears about it. To count them, add a handler for `RequestValidationError` or look at the access logs.

The snippet changes one thing from the repo, which declares the function with `async def`. `model.predict()` keeps the CPU busy and has no `await` in it, so there it blocks the event loop: while a prediction runs, the API answers nobody else, not even `/health`. With a plain `def`, FastAPI runs it in a separate thread.

### Without the scaler, the error goes from 20% to 107%

This is the request from the top of the post, with the route it takes inside and the real response, obtained with the model loaded from a local file:

```bash
curl -X POST http://localhost:8080/api/v1/predict \
  -H "Content-Type: application/json" \
  -d '{
    "instances": [{
      "longitude": -122.23,
      "latitude": 37.88,
      "housing_median_age": 41,
      "total_rooms": 880,
      "total_bedrooms": 129,
      "population": 322,
      "households": 126,
      "median_income": 8.3252,
      "ocean_proximity": "NEAR BAY"
    }]
  }'
```

```
1. FastAPI receives the request
   └─ Router match: POST /api/v1/predict

2. Pydantic validation (a failure here returns 422)
   ├─ Parse JSON → PredictionRequest object
   ├─ Validate types and ranges (longitude: -122.23, within [-180, 180] ✓)
   └─ Custom validator (ocean_proximity: "NEAR BAY" → valid ✓)

3. Endpoint handler: predict()
   ├─ Check model_loader.is_loaded
   ├─ Convert Pydantic → DataFrame
   ├─ Preprocessing
   │   ├─ One-hot encode ocean_proximity
   │   ├─ Assign cluster_label with the synthetic KMeans
   │   └─ Put the columns in the training order (no scaling)
   ├─ RandomForest.predict(processed_features)
   ├─ Format the response
   └─ Log to W&B

4. FastAPI serializes the response
   └─ PredictionResponse → JSON
```

```json
{
  "predictions": [
    {
      "predicted_price": 352009.5380420117,
      "confidence_interval": null
    }
  ],
  "model_version": "housing_price_model"
}
```

![Swagger UI after running a prediction: the request body, the equivalent curl command and a 200 response with predicted_price 352009.5380420117, confidence_interval null and model_version housing_price_model](/mlops/img/api.png)

*The same endpoint from `/docs`. This capture sends 80 rooms instead of 880, and the price comes out identical.*

It's already strange that 80 rooms and 880 give the same price, down to the last decimal. The explanation is in step 3, which prepares the data before predicting:

```python
self._preprocessor = HousingPreprocessor()

def predict(self, features: pd.DataFrame) -> np.ndarray:
    processed_features = self._preprocessor.transform(features)
    predictions = self._model.predict(processed_features)
    return predictions
```

The client sends 9 fields and the model expects 14 columns in a fixed order. `HousingPreprocessor` turns `ocean_proximity` into 5 columns, works out `cluster_label` with a 10-cluster KMeans, fitted at startup on 1,000 synthetic points spread over California, and orders everything as in training. It's missing one step. Training passes the 8 numeric columns through a `StandardScaler`, and the API sends them unscaled. The model learned to split at values like 0.5 or −1.2, and it receives 880 rooms. It would treat 80 the same way, because both numbers are far above any threshold it knows.

On the 4,128 rows of the test set, the measurement gave this:

| What the model receives | MAPE |
|---|---|
| Features exactly as in training | 20.40% |
| Scaled, but with the API's synthetic cluster | 20.44% |
| What the API sends today (unscaled) | 107.01% |

The made-up cluster hardly matters. Without the scaler, though, the error is on average larger than the value the model had to predict, and the API is no use for any real decision. This is called **training-serving skew**, and [Part 3](/post/anatomia-pipeline-mlops-part-3-en/#production-patterns) explains where it comes from, how to detect it and how it's fixed: by saving the fitted preprocessing together with the model.

Which of the pieces should have warned us? None of them compared that price with anything. The gate sent this same district and accepted the stand-in's 250,000. Promotion reads the scores from step 07, where the data was prepared properly. The smoke test asks whether the server answers, and Pydantic asks whether the rooms are a number that isn't negative.

What if the client prepared the data?

```python
# Client sends raw features
{"ocean_proximity": "NEAR BAY", "longitude": -122.23, ...}

# API applies preprocessing
processed = preprocessor.transform(raw_features)

# Model receives processed features
predictions = model.predict(processed)
```

```python
# Client must know exact preprocessing
processed = client_side_preprocessing(raw_features)  # What does this do?

# API only does inference
predictions = model.predict(processed)
```

The API would be simpler, and every client would have to repeat training's steps without a mistake. In a public API the preprocessing always goes on this side, because clients shouldn't know the model's internals. In an internal one, another service you control could do it, and then you have two places where it can drift.

### The log keeps the price without knowing whether it's right

```python
# api/app/core/wandb_logger.py (simplified)

class WandBLogger:
    def __init__(self, project: str = "housing-mlops-api", enabled: bool = True):
        self.project = project
        self.enabled = enabled and bool(os.getenv("WANDB_API_KEY"))

        if self.enabled:
            self._run = wandb.init(
                project=self.project,
                job_type="api-inference",  # Distinguish from training runs
                config={
                    "environment": os.getenv("ENVIRONMENT", "production"),
                    "model_version": os.getenv("MODEL_VERSION", "unknown")
                },
                reinit=True  # Allow multiple init() in same process
            )

    def log_prediction(
        self,
        features: List[Dict],
        predictions: List[float],
        model_version: str,
        response_time_ms: float
    ) -> None:
        if not self.enabled:
            return

        # Aggregated metrics
        wandb.log({
            "prediction/count": len(predictions),
            "prediction/mean": sum(predictions) / len(predictions),
            "prediction/min": min(predictions),
            "prediction/max": max(predictions),
            "performance/response_time_ms": response_time_ms,
            "model/version": model_version,
            "timestamp": datetime.now().isoformat()
        })

        # Detail per house, only in requests of up to 100
        if len(features) <= 100:
            for i, (feat, pred) in enumerate(zip(features, predictions)):
                wandb.log({
                    f"features/instance_{i}/median_income": feat["median_income"],
                    f"predictions/instance_{i}": pred
                })
```

Uvicorn's logs say which endpoint was called, with what code and how long it took. W&B also keeps the prices that went out and, district by district, the income and the age of the houses that the client sent. If somebody reports that "predictions have been really high lately," you can see that `prediction/mean` went up and so did the `median_income` in the requests. Maybe the model is the same and clients are asking about more expensive areas.

The detail per district is only saved for requests of up to 100. For larger ones you get the count, the mean, the minimum and the maximum. `wandb.log()` doesn't wait for the network, but it isn't free either: a request with 100 districts makes 101 calls. `job_type="api-inference"` separates these predictions from the training runs, and `reinit=True` lets you start another run in the same process. If your model receives personal data, decide beforehand what you send to a third party.

| Metric | What it is | What to look for |
|---|---|---|
| `prediction/count` | Houses in each request (not requests per minute) | A change in how clients use the API |
| `prediction/mean` | Average price in the request | A jump with no change in the inputs |
| `performance/response_time_ms` | Preprocessing and prediction time | A slow rise, or peaks with large batches |
| `error/type` | Errors inside the prediction | Any repetition |

The table has no alert thresholds because this API has no real traffic to take them from. Let it run for a few days, see what's normal for you and set them from there. Requests per minute and total latency are in the metrics of Cloud Run or your load balancer.

Without the scaler, this dashboard would show steady, believable, wrong prices. To know whether they're right you have to compare them with real ones.

### CORS doesn't protect the API

```python
# api/app/main.py

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",     # Local frontend
        "http://localhost:8080",
        "http://127.0.0.1:3000",
        "http://127.0.0.1:8080",
    ],
    allow_credentials=False,  # No cookies
    allow_methods=["GET", "POST"],  # Only necessary methods
    allow_headers=["Content-Type", "Authorization"],
    max_age=3600,  # Cache preflight requests for 1 hour
)
```

CORS tells the browser which other websites can read this API's responses from their JavaScript. `curl`, a script or another server ignores it completely, so it won't stop anyone from burning through your quota, sending garbage or attempting a denial of service. Our Streamlit doesn't need it either, because it calls the API from the server.

What would protect it isn't there yet: authentication (IAM on Cloud Run or an API key), rate limiting in a gateway or load balancer, and a maximum for districts per batch and for instances. There's no load test either. Each request is independent, so you can add instances without changing the code, and that test would tell you how many.

## The missing test is a district with a known price

Once the freshly trained pickle reaches the smoke test, what's missing is to send it the district by the bay and compare the answer with the price the pipeline gives when it prepares that same data. With this series' RandomForest that would be 352,009.54 against 405,361.77, and the job would go red.

And promotion has to wait for that answer. Both jobs depend only on training and run in parallel, so the `production` alias can move while the smoke test is failing. It takes one change: `promote-to-production` should also list `docker-api-smoke` in its `needs`.

The rest is more work. The expected price changes with each model, so step 07 would have to calculate it and store it with the version. And one district would have been enough to catch this error in this RandomForest, but another model could give the same price with and without the scaler on that row. That's why the comparison over the whole test set, which is in [Part 3](/post/anatomia-pipeline-mlops-part-3-en/#production-patterns), is still needed.

The other gaps take less code to close. The registry and the data have to live outside the runner, or in eight months there'll be nothing to rebuild the model from. The reason for choosing RandomForest goes in the version's description, and as long as the repo doesn't have it, anyone who looks at the metrics will be right to ask about GradientBoosting. And next to each check, write a line that says what it looks at, so whoever comes later and finds everything green knows what they still have to check.

---

**[← Part 1: Pipeline and Orchestration](/post/anatomia-pipeline-mlops-part-1-en/)** | **[Part 3: Testing, Serving Skew, and Production Readiness →](/post/anatomia-pipeline-mlops-part-3-en/)**

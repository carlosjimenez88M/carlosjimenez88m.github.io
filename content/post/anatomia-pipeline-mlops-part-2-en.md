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
  summary: "Move from a training pipeline to a deployable service. This part covers automation, experiment tracking, containers, and a FastAPI interface, connecting deployment choices to reproducibility and operations."
  scope: "Implementation examples require environment-specific configuration and testing; they do not establish reliability for a new deployment."
---

> **Complete MLOps Series:** [← Part 1: Pipeline](/post/anatomia-pipeline-mlops-part-1-en/) | **Part 2 (current)** | [Part 3: Production →](/post/anatomia-pipeline-mlops-part-3-en/)

<a name="github-actions"></a>
## 8. CI/CD with GitHub Actions: The Philosophy of Automated MLOps

### The Philosophical Foundation: Why Automation Isn't Optional

Before diving into YAML, let's address the fundamental question: **why do we automate ML pipelines?**

The naive answer is "to save time." The real answer is more profound: **because human memory is unreliable, manual processes don't scale, and production systems demand reproducibility.**

Consider this scenario: You trained a model 6 months ago. It's in production. Now there's a bug. You need to retrain with the exact same configuration. Can you do it?

- **Without a record:** You search through Slack messages, local notebooks, commented code. You find 3 different sets of hyperparameters. You don't know which one is the real one. You guess. You're wrong. The model behaves differently. Production breaks.

- **With a record:** The commit pins the code, the lockfile pins the dependencies, and the registry stores the hyperparameters, the metrics and the sweep they came from. You retrain from those, instead of from memory.

**This is not about convenience. This is about engineering rigor.**

### The Complete Pipeline: From Commit to a Tested Image

This project implements a **single workflow**, `.github/workflows/mlops-complete-pipeline.yml`, that covers the checks on every change and, when you ask for it, the training. Let's dissect it.

#### The Architecture: 4 Jobs and a Summary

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

**Key insight:** The cheap checks run on every change. The expensive part (GCP, W&B, a sweep) runs only when someone asks for it.

An earlier version of this workflow split every pipeline step into its own job, and the two screenshots in this section come from it. The current one runs the seven steps inside a single job, so there are no artifacts to pass from step to step.

![GitHub Actions run number 10 of an earlier version of the workflow, in progress: setup, linting, tests and steps 1 to 4 are finished and step 5, model selection, is running](/mlops/img/action.png)

*Run #10, captured while it was still in progress, on the earlier version with one job per step.*

### Anatomy of the Workflow

Let's examine the critical sections. The excerpts below come from that file, without the repeated setup steps.

#### 1. Triggers: When Does This Run?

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

**Two ways in:**

1. **Pull request or push:** only the quality gate runs. It never trains.
2. **Manual (`workflow_dispatch`):** the quality gate runs first; training, promotion and the Docker test depend on the inputs you choose.

One GitHub rule to remember: `workflow_dispatch` only works if the workflow file exists on the repository's **default branch**. In my repo the file lives on `cap2-end_to_end` and the default branch is `master`, so the manual path needs the file there first. The same goes for the second workflow, `mlops-model-monitoring.yml`, which checks for data drift every Monday: scheduled runs only start from the default branch.

**Philosophy:** Automation doesn't mean "always run everything." It means "make it trivial to run everything when needed."

#### 2. Environment Variables: Single Source of Truth

```yaml
env:
  WORKING_DIR: "cap2-end_to_end"
  PYTHON_VERSION: "3.12"
  WANDB_PROJECT: "housing-mlops-gcp"

concurrency:
  group: mlops-${{ github.workflow }}-${{ github.ref }}
  cancel-in-progress: true
```

**Why define these globally?**

- **Python version:** Change once, apply everywhere.
- **Working directory:** If the repo structure changes, most jobs follow. The Docker job still has the path written by hand, so check that one too.
- **`concurrency`:** A new push to the same branch cancels the run in progress. That's what you want for checks. It also applies to a manual training run on that branch, so don't push while one is running.

**This is not DRY for the sake of DRY. This is defense against configuration drift.**

#### 3. Job 1: Quality Gate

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

**What's happening here:**

1. **`uv sync --frozen`:** installs exactly what `uv.lock` says and refuses to change it. Same lockfile, same dependencies.
2. **No `|| true`:** a lint error or a failing test fails the job. Every other job needs this one, so nothing trains on top of broken code.
3. **MLflow smoke test:** starts the orchestrator with an empty list of steps and dummy credentials. It checks that the configuration loads and the entry point works, without touching GCP.

**Does this mean nobody can skip the tests?** No. The gate runs on its own, but a red check only blocks a merge if the branch has a protection rule that requires it. That's a repository setting, not something the YAML can enforce.

**One thing to fix if you clone the repo:** its `.gitignore` has a `models/` rule that also excludes `api/app/models/schemas.py`. Without that file the API doesn't import, and the API tests stop there. Its contents are in [section 10.5](#api-architecture).

#### 4. Job 2: Train, Sweep and Register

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

**Critical patterns:**

1. **Conditional execution:** the `if` needs both a manual trigger and the checkbox. A push can't start a sweep by accident.

2. **Secret management:** `${{ secrets.GCP_SA_KEY }}`
   - Secrets are configured in GitHub Settings → Secrets and variables → Actions
   - GitHub masks them in logs, but be careful with `cat` or `echo`: a transformed value may not be masked
   - This one is a **long-lived service account key**. The same `auth` action supports Workload Identity Federation, which avoids storing a key at all. The workflow already asks for `id-token: write`, the permission that method needs.

3. **Dynamic parameters:** `sweep.sweep_count=${{ inputs.sweep_count }}` passes the form value to Hydra. A small number to check that everything connects, a larger one for a real search.

4. **Artifact verification:** three `test -f` lines check that the sweep and the registration left their files. Silent failures are the worst kind of failure.

5. **Artifact upload:** GitHub keeps this bundle for **30 days**. After that it's gone, so it's a handoff between jobs and a short-term backup, not your model archive.

**A detail about the registry:** the job doesn't set `MLFLOW_TRACKING_URI`, so MLflow writes to a SQLite file on the runner. Each run starts with an empty registry, and version numbers start again at 1. To keep one history across runs, point that variable at a tracking server ([section 10](#docker-mlflow)).

![GitHub Actions run number 13 of the same earlier version, in progress: the seven pipeline steps are finished and the Docker Build and Test job is running](/mlops/img/action2.png)

*Run #13, also in progress and also on the earlier version: the seven steps finished, the Docker job still running.*

#### 5. Job 3: Promotion with Guardrails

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

The script finds the version that carries the `staging` alias, reads its `r2` and `mape` tags, and compares them with the two limits. If both pass, it moves the `production` alias to that version. If one fails, it writes the reason and exits with code 1, which fails the job.

Run against a local registry where version 3 carries the metrics of this series' RandomForest, the script promotes it with the default limits. With `--max-mape 15.0` it doesn't, and it writes this report:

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

**Look at those defaults:** a minimum R² of 0.40 and a maximum MAPE of 30% are loose. They stop a broken model, not a mediocre one. Set them from the model you already have in production.

**`environment: production`:** if you add required reviewers to that environment in GitHub, the job waits for a person to approve it. Without that setting it just runs.

#### 6. Job 4: Docker API Smoke Test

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

**Why test Docker in CI?**

**Scenario:** You add a new Python dependency. You update `pyproject.toml`. You test locally. It works. The Docker build fails because the API image installs from `requirements.txt`, and you forgot to update it.

**With Docker testing in CI:** You find out here, not in production.

**Two lines that matter:**

- **`load: true`:** Buildx builds in its own container, so the image doesn't show up in the local Docker by default. Without this line, `docker run` can't find `housing-mlops-api:test`.
- **`-p 8080:8080`:** the port the API listens on. If you map another one, the check never gets an answer.

**What it proves, and what it doesn't:** the job accepts `healthy` or `degraded` as the status, and `/health` returns `degraded` when no model is loaded. So a green check means the image builds and the server answers. To test the model as well, require `healthy` or send a real prediction.

**Before you rely on the manual path, two more things need fixing:**

1. **Where the artifacts land.** `upload-artifact` takes the common folder of all the paths as the root, here `cap2-end_to_end`, and drops it from the names. Jobs 3 and 4 download to `path: .`, so the files end up outside that folder, where neither the promotion nor the Docker mount looks. `path: ${{ env.WORKING_DIR }}` puts them back.
2. **`uv` in the Docker job.** It calls `uv run` to read the health file but never sets up `uv`, unlike the other jobs. Add the setup step or use plain `python3`.

#### 7. Pipeline Summary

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

`if: always()` makes it run even when something failed. A second step, "Enforce final status", then fails the run if the gate failed, or if you asked for training or promotion and it didn't succeed. On a normal push the other jobs show up as `skipped`, and that's fine.

**This is the "control tower" view of your pipeline.**

### Version Management: When to Update GitHub Actions

You've probably noticed version tags like `@v6`, `@v7`, `@v3`. Let's address this philosophically.

#### The Actions We Use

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

#### The Philosophy of Version Pinning

**Three options:**

1. **A branch (`@main`)**
   - **Pro:** Always the latest
   - **Con:** A breaking change can break your pipeline at 3 AM

2. **A major version (`@v6`)**
   - **Pro:** You get fixes, and breaking changes wait for the next major
   - **Con:** The tag can move, so you're trusting whoever controls it

3. **A full commit SHA**
   - **Pro:** The code can't change under you. It's what GitHub's security guide recommends
   - **Con:** You update by hand, or let Dependabot do it

**This pipeline uses major versions.** It's a reasonable balance here. For a workflow that holds production credentials, pinning by SHA is safer.

#### When to Update Versions

**Update immediately:**
1. **A security vulnerability is announced** (GitHub Dependabot alerts you)
2. **An action is deprecated** (GitHub shows warnings in the Actions UI)
3. **A bug affects your workflow** (check the action's GitHub Issues)

**Never update blindly:** a new major of `auth` can break your cloud access, and one of the artifact actions can change how files are laid out. Read the release notes and test in a branch:

```bash
# Create update branch
git checkout -b chore/update-actions

# Edit .github/workflows/mlops-complete-pipeline.yml
# and bump one action at a time

# Push, open a pull request and watch the quality gate
git push origin chore/update-actions
```

The quality gate only uses three of these actions. To try the others, start a manual run from the branch.

### What CI/CD Solves in MLOps

**Without CI/CD:**
- "Works on my machine" syndrome
- Inconsistent testing (someone skips pytest to save time)
- No history of what was checked and when
- Each team member has their own ritual

**With this workflow:**
- The same checks run on every pull request
- Training from CI uses the same command as on your laptop
- A model only gets the `production` alias if it passes the guardrails
- Each run leaves its inputs, logs and results in the Actions UI

**What it doesn't do:** deploy. It builds and tests the API image with `push: false`, and nothing here publishes it to Cloud Run. Going back to an earlier model isn't a `git revert` either: you move the alias in the registry and restart the API ([section 9.5](#wandb-vs-mlflow)).

### The Real Value: Rebuilding an Old Model

Here's the ultimate test of an MLOps system:

**Scenario:** A model deployed 8 months ago is behaving strangely. You need to debug it.

**Question:** Can you recreate it?

**What this workflow alone gives you:** not enough. The artifacts are deleted after 30 days, and so are the SQLite registry and the model file inside them.

**What you need to keep somewhere permanent:**
1. **The commit:** it brings back the code, `config.yaml` and `uv.lock`
2. **The hyperparameters and the seed:** in the registry, on a tracking server that outlives the runner
3. **The training data:** the exact Parquet files, for example with Object Versioning on the bucket
4. **The sweep ID:** `f73ao31m` in our case, to see what else was tried

With those four you can retrain and compare the new metrics with the old ones. Without the third, you'll train the same recipe on different data.

**Without this setup:** You search through Slack, local files, old notebooks. You guess. You're wrong. You give up.

### Final Philosophy: Automate Everything You'll Regret Doing Manually

**A good rule of thumb:**

If a task:
1. Must be done more than twice, AND
2. Has more than 3 steps, AND
3. Failures are costly (wrong model in prod, broken deployment)

**→ Automate it.**

This workflow automates:
- Linting, formatting and tests
- The seven pipeline steps, from download to registration
- Promotion, with metric limits
- The Docker build and a basic health check

**What it doesn't automate:**
- Deployment to production
- Data labeling (still requires human judgment)
- Model interpretability analysis (exploratory, not deterministic)

**The line between automated and manual is not arbitrary—it's where deterministic processes end and human judgment begins.**

---

<a name="mlops-value-proposition"></a>
## 9. The Value of MLOps: Why This Matters

### The Central Question

"Why should I invest time in all this when I can train a model in a notebook in 30 minutes?"

This is the question every MLOps engineer has heard. The short answer: **because notebooks don't scale.**

The long answer is what this section covers.

### The Real Problem: Research Code vs Production Code

#### Research Code (Notebook)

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

**Problems:**
- Not reproducible (execution order matters)
- Not testable
- Not versionable (git diffs are unreadable)
- Not scalable (what happens with 100GB of data?)
- Not auditable (what params did you use?)

#### Production Code (This Pipeline)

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

**Benefits:**
- Reproducible (same data, config, dependencies and seed)
- Testable (pure functions, mocking)
- Versionable (readable git diff)
- Portable (the same command runs on a laptop or in CI)
- Auditable (MLflow tracking)

### Value #1: Code Modularization

#### Why It Matters

**Scenario:** Your model has a bug in preprocessing. In a notebook, preprocessing is mixed with feature engineering, training, and evaluation in 300 lines.

**In this pipeline:**

```bash
# Bug is in preprocessing → only edit src/data/02_preprocessing_and_imputation/
# Check it → pytest tests/
# Fix → re-run only steps 02-07, not 01
```

**What you save:** Reading 300 lines to find the 20 that matter, and downloading the data again.

#### Separation of Concerns

This pipeline separates:

1. **Data steps (01-04):** Produce reusable artifacts
2. **Model steps (05-07):** Consume artifacts, produce models
3. **API:** Consumes models, produces predictions
4. **Frontend:** Consumes API, produces UX

**Benefit:** Teams can work in parallel. The data scientist modifies feature engineering without touching the API. The frontend engineer modifies UI without understanding Random Forests.

### Value #2: Working with Artifacts

#### The Problem: "Where is model_final_v3.pkl?"

Without artifact management:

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

**Problems:**
- You don't know what hyperparameters each one uses
- You don't know what metrics it achieved
- You don't know what data it was trained on
- Rollback = searching for the correct file

#### The Solution: Artifact Storage + Metadata

**1. Google Cloud Storage for data:**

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

**Benefits:**
- **Separation:** Later steps read `01-raw/` and never edit it, so you can always re-run the pipeline from there
- **Known paths:** Each step reads and writes a fixed path. The flip side is that a new run overwrites the previous one: turn on Object Versioning on the bucket if you want to keep both
- **Sharing:** The whole team accesses the same data, not "send me the CSV via Slack"

**What's missing in that tree:** the fitted imputer and scaler. The pipeline saves the transformed data, not the objects that transformed it, and that has consequences when the API has to repeat the same steps ([section 10.5](#api-architecture)).

**2. MLflow for models:**

```python
# Step 07 logs three things explicitly
mlflow.log_params(params)      # n_estimators=128, max_depth=23, ...
mlflow.log_metrics(metrics)    # mape=20.4002, r2=0.78339, ...
mlflow.sklearn.log_model(model, "model")

# Load the version that carries the "production" alias
model = mlflow.sklearn.load_model("models:/housing_price_model@production")
```

`log_model` saves the model and its dependencies. The hyperparameters and the metrics are there because the code logs them: if you forget, nobody does it for you.

**Benefits:**
- **Incremental versions:** v1, v2, v3, with aliases (`staging`, `production`) that point to one of them
- **Rich metadata:** You know exactly what each version is
- **Simple rollback:** Point `production` at the previous version and restart the API
- **Comparison:** MLflow UI shows a table comparing the versions

**3. W&B for experiments:**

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

**Benefits:**
- **Visualization:** Interactive plots of how each hyperparameter affects metrics
- **Collaboration:** Your team sees your experiments in real-time
- **Traceability:** Each run has its own page with its configuration and results

### Value #3: Pipeline Architecture

#### Why A Pipeline, Not A Script

**Single script (run_all.py):**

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

**Problems:**
- If it fails in train_model(), you re-run EVERYTHING (including slow download)
- You can't run just feature engineering to experiment
- You can't reuse the output of a step that did finish
- No intermediate checkpoints

**Modular pipeline:**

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

**Benefits:**
- **Selective execution:** Only re-run what changed
- **Fast debugging:** Test a step in isolation
- **Checkpointing:** If step 05 fails, steps 01-04 are already done

#### The Contract Between Steps

Each step:
- **Input:** Path to artifact in GCS (example: `data/02-processed/housing_processed.parquet`)
- **Output:** Path to new artifact in GCS (example: `data/03-features/housing_features.parquet`)
- **Side effects:** Logs to MLflow/W&B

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

This **contract** allows each step to be:
- Tested independently
- Developed by different people
- Replaced without affecting other steps

### Value #4: Production-Ready vs Research Code

#### Production-Ready Checklist

| Feature | Research Code | This Pipeline |
|---------|---------------|---------------|
| **Versioning** | Git (badly, notebooks) | Git + GCS + MLflow |
| **Testing** | Manual ("ran it once") | pytest + CI |
| **Configuration** | Hardcoded | Versioned YAML |
| **Secrets** | Exposed in code | .env + GitHub Secrets |
| **Logs** | print() statements | Structured logging |
| **Monitoring** | "Hope it works" | W&B prediction logs + a drift check in GitHub Actions |
| **Deployment** | Copying a pickle | Image tested in CI, published by hand |
| **Rollback** | Panic debugging | Move an alias in MLflow and restart |
| **Documentation** | Outdated README | Self-documented code + Markdown in MLflow |
| **Collaboration** | "Run these 10 cells in order" | `make run-pipeline` |

#### The Real Cost of Not Doing MLOps

**Scenario:** A model in production has a bug that causes incorrect predictions.

**Without MLOps (Research Code):**
1. **Detect it:** a user reports it
2. **Reproduce it:** search for which code and which data were used
3. **Contain it:** find the previous pickle, if someone kept it
4. **Fix it:** run the notebook locally
5. **Deploy it:** SSH, copy the pickle, restart the server, test by hand

**With MLOps (This Pipeline):**
1. **Detect it:** the prediction logs and the drift check give you a chance to see it first
2. **Contain it:** point the `production` alias at the previous version and restart the API
3. **Reproduce it:** the registry has the hyperparameters, the metrics and the sweep ID
4. **Fix it:** change one step, and the quality gate checks it
5. **Deploy it:** a manual run of the workflow has already built the image and checked that it starts

The project doesn't measure how long either path takes, so there's no honest figure for hours saved. The difference that matters is the order: with a registry you can contain the problem **before** you understand it.

### Value #5: Data-Driven Decisions

#### The Anti-Pattern

"I used Random Forest with `n_estimators=100` because that's what everyone does."

**Problem:** You have no evidence it's the best choice.

#### This Pipeline

Every decision has quantifiable metrics:

**1. Imputation:**
- Compared 4 strategies (median, mean, KNN, IterativeImputer) by hiding known values of `total_bedrooms` and predicting them
- IterativeImputer won with an RMSE of 48.80 bedrooms, against 450.53 for the median and 65.48 for KNN

**2. Feature Engineering:**
- Tried K from 2 to 20 for the geographic clusters
- K=2 had the highest silhouette score (0.7562), so the pipeline chose it

**3. Model selection:**
- Step 05 compared the candidates on the same split, and **GradientBoosting scored better**: MAPE 16.98% and R² 0.8378
- The model this series follows is the RandomForest: MAPE 20.40% and R² 0.7834
- The repo doesn't record why RandomForest was kept. That's a gap: the comparison is there, the reason isn't

**4. Hyperparameter Tuning:**
- Bayesian sweep `f73ao31m`, minimizing MAPE (the repo's configuration switched to wMAPE later)
- Best run, `5q1840qa`: `n_estimators=128, max_depth=23, min_samples_split=9, min_samples_leaf=9, max_features=log2`

**Benefit:** Six months later, when the stakeholder asks "why do we use this model?", you can show what was compared and by how much. And the third point is the lesson: the metrics don't answer that question by themselves. **Write the reason down too**, in the model version's description.

### The ROI of MLOps

**Initial investment:**
- Setup of GCS, MLflow, W&B and CI/CD
- Refactoring notebook code into a modular pipeline

**Return:**
- Less time looking for which code, data and parameters produced a model
- Fewer manual steps between a change and a tested image
- New engineers start from `make run-pipeline`, not from someone's memory
- Team confidence: "Hope it works" → "I know what I checked"

**Does it pay off?** It depends on how often you retrain, how many people touch the code and what a bad prediction costs you. For a model you train once, a notebook may be enough. Measure your own before and after: time to reproduce a model and time to roll back are two good ones to start with.

### The Final Lesson For MLOps Engineers

**It's not about the tools.** You can replace:
- GCS → S3 → Azure Blob
- MLflow → Neptune → Comet
- W&B → TensorBoard → MLflow
- GitHub Actions → GitLab CI → Jenkins

**It's about the principles:**

1. **Modularization:** Code in testable modules, not monolithic notebooks
2. **Artifact Management:** Versioned data and models, not `model_final_v3.pkl`
3. **Automation:** CI/CD eliminates toil
4. **Observability:** Logs, metrics, tracking
5. **Reproducibility:** Same data, code and seed → same model
6. **Data-driven decisions:** Every choice backed by metrics, and its reason written down

**When you understand this, you're an MLOps engineer. When you implement it, you're a good MLOps engineer.**

---

<a name="wandb-vs-mlflow"></a>
## 9.5. W&B vs MLflow: Why Both, Not One or the Other

### The Uncomfortable Question

"Why do you have Weights & Biases AND MLflow? Aren't they the same?"

This question reveals a fundamental misunderstanding about what each tool does. They're not competitors—they're **allies with different responsibilities**. Understanding this separates a data scientist who experiments from an MLOps engineer who builds systems.

The short answer: **W&B is your research lab. MLflow is your production line.**

The long answer is what this section covers, with examples from this project's actual code.

---

### The Real Problem: Experimentation vs Governance

#### Phase 1: Experimentation (many runs, most of them thrown away)

When you're in experimentation phase:
- You run dozens of sweep runs testing hyperparameter combinations
- You need to see **in real-time** how each run evolves
- You want to visually compare 20 runs simultaneously
- You need to see convergence plots, feature distributions, confusion matrices
- Logging can't slow down the training

**What this project uses:** Weights & Biases

#### Phase 2: Governance and Deployment (few models, each one matters)

When you promote a model to production:
- You need numbered versions (v1, v2, v3)
- You need to mark which one is in staging and which one in production
- You need rich metadata (what hyperparameters? what data? what commit?)
- You need an API to load models (`models:/housing_price_model@production`)
- You need a simple rollback (point `production` at v2)

**What this project uses:** MLflow Model Registry

**The uncomfortable truth:** Today each tool can do part of the other's job. W&B has a registry, and MLflow works with optimizers like Optuna. So this is a choice, not an obligation.

---

### How This Project Uses W&B

#### 1. Hyperparameter Sweep (Step 06): Bayesian Optimization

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

**This is the repo's current configuration.** `f73ao31m`, the sweep behind this series' model, ran before the metric changed: it minimized `mape`.

**One warning about this design:** the sweep picks its winner with the test set, and we report the metrics on that same test set. They're a bit optimistic. The clean way is to choose with cross-validation or a validation split, and touch the test set once.

**What W&B gives us here:**

1. **Bayesian Optimization**: W&B builds a probabilistic model from the previous runs and uses it to choose the next hyperparameters. It's not random and it's not a grid.

2. **Early Termination (Hyperband)**: W&B can stop a run that's going badly at certain checkpoints. The configuration asks for it, but **here it does nothing**: Hyperband counts how many times a run logs the metric, and each of our runs logs it once, at the end, when the forest is already trained. It makes sense for models that report progress, such as a neural network by epochs.

3. **Parallel Coordinates Plot**: An interactive view of which hyperparameter combinations go with which result.

![W&B parallel coordinates plot of a RandomForest sweep: each line is a run that crosses the axes max_depth, min_samples_leaf, max_features, MAE and RMSE, colored by RMSE from 50,000 to 74,000](/mlops/img/optimization.png)

*A RandomForest sweep of this project in W&B. The capture doesn't show the sweep ID, so it can't be tied to `f73ao31m`: read it as an example of the plot.*

   **How to read it:** each line is a run, and its color is the RMSE. In this capture most of the runs with the lowest RMSE go through small values of `min_samples_leaf` (1 to 3), and the worst ones through 5 or more. `max_depth` separates them much less. It's a hint about where to look next, not proof of an optimum.

4. **Logging that doesn't wait for the network**: `wandb.log()` writes to a local file, and a separate process uploads it.

**And MLflow?** It covers a good part of this: it logs Optuna searches, its UI also has parallel coordinates, and its logging calls accept `synchronous=False`. What it doesn't give you is the hosted service that hands out the hyperparameters to each agent. That's what we use W&B for.

---

#### 2. Real-Time Monitoring: See Runs While They Run

In the W&B web dashboard you can:
- See every run of the sweep in an interactive table
- Filter by a metric and keep only the runs that interest you
- Compare a few runs side-by-side
- Check whether the best result is still improving or has stalled

**When it's useful:** you start a sweep and go get a coffee. From your phone you see that the best runs share a narrow range of `max_depth`. You stop the sweep, adjust the range and start again.

**Value:** Immediate feedback without SSH to the server, without reading terminal logs. Experimentation is **interactive**, not batch.

---

#### 3. Lightweight Artifact Tracking (References to GCS)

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

**W&B doesn't store the model**—it only saves the URI `gs://...`. The model lives in GCS.

**Advantage:** You don't pay for double storage (GCS + W&B). W&B is the index, GCS is the warehouse.

---

### How This Project Uses MLflow

#### 1. Model Registry (Step 07): Versions and Aliases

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

**Why aliases and not stages?** Older tutorials move a model through `None → Staging → Production → Archived`. MLflow deprecated those stages and will remove them. An **alias** is a name that points to one version, and you move it when you want. In this repo the settings still say `Staging` and `Production`, but the code turns them into the aliases `staging` and `production`.

**What MLflow gives us here:**

1. **Incremental versions**: Each model is version 1, 2, 3 of `housing_price_model`. They're not random IDs.

2. **Aliases**: You see at a glance which version does what. For example:

   ```
   v2  ← production   (the API loads this one)
   v3  ← staging      (being validated)
   ```

3. **One address to load it**:

   ```python
   model = mlflow.sklearn.load_model("models:/housing_price_model@production")
   ```

   **You don't need to know:**
   - Where the model is physically located
   - What version it is (MLflow resolves the alias)

4. **Rollback in one call**:

   ```python
   from mlflow import MlflowClient

   client = MlflowClient()

   # Problem: v3 in production has a bug. Go back to v2:
   client.set_registered_model_alias("housing_price_model", "production", "2")
   ```

   **Then restart the API.** It loads the model once, at startup, and doesn't watch the registry. In a test with three versions in a local registry, after moving the alias from v3 to v2, the model already in memory kept answering as v3, and a fresh load answered as v2.

5. **Metadata with Tags and Description**:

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

   **Result:** 6 months later, when a stakeholder asks "what model is in production?", you open the MLflow UI and it's there, not in a lost Slack thread. It's also the right place for the reason the repo doesn't record: why this model and not the GradientBoosting.

**And W&B?** It has its own Registry too, with versions, aliases and lineage. It would work here. What tips the balance towards MLflow in this project is that the same tool already launches the pipeline, and that you can host it yourself.

---

#### 2. Pipeline Orchestration (main.py)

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

**Each step is its own MLflow run**, with the parameters it received. If you'd like to see the whole execution as a tree, open a parent run around the calls and MLflow links the steps to it:

```python
with mlflow.start_run(run_name="end_to_end_pipeline"):
    ...  # the mlflow.run(...) calls go here and show up as child runs
```

The current `main.py` doesn't do it, so the steps appear one after another in the list.

**W&B has its own way of launching jobs** (Launch), but here it only tracks: MLflow does the launching.

---

### The Division of Labor in This Project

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

---

### The Complete Flow: W&B → MLflow

**1. Experimentation (W&B)**

```bash
# Run the sweep
make run-sweep

# In W&B you see:
# - One row per run
# - Parallel coordinates plot
# - The best run: 5q1840qa (dry-sweep-5)
```

**Output:** `best_params.yaml`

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

Step 06 writes this file in `src/model/06_sweep/`. The one shown here is the RandomForest's, which the repo keeps in `src/model/07_registration/`: the copy in `06_sweep/` was overwritten by a later GradientBoosting sweep. That's the problem with fixed paths again.

**2. Registration (MLflow)**

```bash
# Step 07 reads best_params.yaml
python main.py 'main.execute_steps=[07_registration]'

# Step 07:
# 1. Trains the model with best_params
# 2. Registers it as version 3 of housing_price_model
# 3. Gives it the "staging" alias
# 4. Saves the metadata (including sweep_id)
```

**3. Staging Validation**

```bash
# The API loads the version with the "staging" alias
docker run -p 8080:8080 \
  -e MLFLOW_TRACKING_URI=https://mlflow.example.com \
  -e MLFLOW_MODEL_NAME=housing_price_model \
  -e MLFLOW_MODEL_STAGE=Staging \
  housing-api:latest

# Run tests, validate metrics, review predictions
```

**4. Promotion to Production**

```python
from mlflow import MlflowClient

client = MlflowClient()

candidate = client.get_model_version_by_alias("housing_price_model", "staging")
client.set_registered_model_alias("housing_price_model", "production", candidate.version)

# Restart the API so it loads the new version
```

In the repo you don't do it by hand: `scripts/promote_model.py` checks the guardrails from section 8 first.

**5. If something fails:**

```python
# Back to the previous version, and restart the API
client.set_registered_model_alias("housing_price_model", "production", "2")
```

Write down which version was in production before you promote. MLflow moves the alias, but it doesn't keep a "previous" one for you.

---

### Why Both, in This Project

**Question:** "Can I use only W&B?"

**Answer:** Yes. W&B Registry would cover the versions and the aliases. You'd have to:
- Change how the API loads the model
- Launch the steps another way, because here `mlflow.run()` does it

**Question:** "Can I use only MLflow?"

**Answer:** Yes. You'd have to:
- Replace the sweep with Optuna or something similar, and log each trial
- Host the tracking server yourself if the team wants to see it from anywhere

**So why both?** Because each one saves us from building something. The price is two places to look at and two sets of credentials. If you're starting from zero, start with one and add the other when you miss it.

---

### The Real Cost

**W&B:**
- A hosted service with a free plan and paid plans per user. Check the limits and the price on their page before you decide: they change

**MLflow:**
- Open source, free
- You pay for hosting: a server, a database and the storage for the artifacts
- And for the time to maintain it, which rarely shows up in the comparison

**How to compare them:** don't start with the subscription. Start with what your team already runs. If you have someone who maintains servers, MLflow is cheap. If you don't, the hosted service may be.

---

### The Lesson For MLOps Engineers

**Don't choose tools by hype or popularity.** Choose by **clear responsibilities**:

1. **Fast, interactive experimentation:** W&B, Neptune, Comet
2. **Registry and deployment:** MLflow, W&B Registry, Seldon, BentoML
3. **Artifact storage:** GCS, S3, Azure Blob (not tracking tools)

**This project uses:**
- **W&B:** For the Bayesian sweep and the prediction logs
- **MLflow:** For the registry and for launching the steps
- **GCS:** For the data and the models

**There is some redundancy. What matters is knowing what you get in exchange for it.**

When you understand this, you stop asking "W&B or MLflow?" and start asking "what problem am I solving?"

**That's the difference between using tools and building systems.**

---

<a name="docker-mlflow"></a>
## 10. Docker and MLflow: Containerizing the Complete Ecosystem

### The Three-Container Architecture

This project uses **three distinct Dockerfiles**, each optimized for its specific purpose:

1. **Pipeline Container (`Dockerfile`)**: Runs the complete training pipeline with MLflow tracking
2. **API Container (`api/Dockerfile`)**: Serves predictions with FastAPI in production
3. **Streamlit Container (`streamlit_app/Dockerfile`)**: Provides interactive web interface

This separation is not accidental—it's an architectural decision that reflects the different requirements of each component.

---

### 1. Pipeline Container: Training with MLflow Tracking

#### Pipeline Dockerfile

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

#### Critical Technical Decisions

**1. Why `gcc` and `g++`**

```dockerfile
RUN apt-get install -y gcc g++ git curl
```

They're there for packages that have to compile C/C++ code when they install. The big ones (numpy, scipy, scikit-learn) publish wheels that are already compiled for Linux, so with `python:3.12-slim` on a common architecture you often don't need them. They matter when a dependency has no wheel for your platform or your Python version.

**Trade-off:** A bigger image in exchange for not getting stuck on "error: command 'gcc' failed". Try removing them: if the build passes, you don't need them.

**2. Layer Caching Strategy**

```dockerfile
# Copy requirements first for better caching
COPY pyproject.toml ./
COPY requirements.txt* ./
RUN pip install ...

# Copy application code AFTER
COPY . .
```

Docker caches layers. If you change Python code but not dependencies, Docker reuses the install layer, which is the slow one, and only recopies the code.

**Without this optimization:** Every code change requires reinstalling all dependencies.

**3. Directory Creation for MLflow**

```dockerfile
RUN mkdir -p mlruns outputs models
```

MLflow uses `mlruns/` for the artifacts when there's no remote server. The folder doesn't need to exist beforehand, MLflow creates it. Having it in the image makes it clear where to mount the volume.

**`outputs/`**: For plots and intermediate analysis
**`models/`**: For model checkpoints before uploading to GCS

#### How to Enable MLflow Tracking

**Option 1: Local MLflow (Default)**

If you don't set `MLFLOW_TRACKING_URI`, `main.py` uses a SQLite file, `mlflow.db`, next to the code. That's where the runs, the metrics and the registry go:

```bash
docker run --env-file .env housing-pipeline:latest

# MLflow writes to /app/mlflow.db inside the container
```

**Limitation:** That file lives in the container. When you delete the container, you lose the history and the registered versions.

**Option 2: MLflow Remote Tracking Server**

To persist runs, configure a separate MLflow server:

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

The repo's `docker-compose.yaml` doesn't include this server; this is a way to add it. Three details:

- **The version:** 3.8.1 is the one in the project's `uv.lock`. Keep the client and the server close: the pipeline's Dockerfile installs from `pyproject.toml`, which only asks for `mlflow>=2.10.0`, so pin it there too.
- **`--allowed-hosts`:** without it, MLflow 3.8.1 answers `403 Invalid Host header` to anyone who calls it `mlflow:5000`, and that's exactly the name the pipeline uses.
- **`127.0.0.1` in the port:** the server has no login. This way only your machine can open the UI.

To store the artifacts in GCS instead of the volume, change `--artifacts-destination` to `gs://your-bucket/mlflow` and build an image with `google-cloud-storage` installed: the official one doesn't bring it.

**Configuration in code:**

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

**Option 3: MLflow in the Cloud (Production)**

You can host that same server on Cloud Run. This is a starting point, not something the repo includes:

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

**What you shouldn't skip:**

- **`--no-allow-unauthenticated`:** with a public MLflow, anyone with the URL can read your experiments and move the `production` alias. Leave access to IAM.
- **`--set-secrets`:** the database address carries a password. It goes in Secret Manager, not in the command or in a visible environment variable.
- **An external database:** Cloud Run's disk disappears with each instance, so SQLite doesn't work here. PostgreSQL does.
- **`--allowed-hosts=*`:** acceptable here only because IAM already filters who gets in. Once you know the service URL, put that host instead.

The clients need an identity token to get in. For a test from your machine:

```bash
export MLFLOW_TRACKING_URI=$(gcloud run services describe mlflow-server \
  --region us-central1 --format 'value(status.url)')
export MLFLOW_TRACKING_TOKEN=$(gcloud auth print-identity-token)
```

That token expires, so a long pipeline needs to renew it.

#### Pipeline Container Execution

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

**Volume Mounts (`-v`)**: The first one keeps the database with the runs and the registry; the second, the artifacts. Mounting only `mlruns/` isn't enough, because the history is in the database.

---

### 2. API Container: Production Inference

#### API Dockerfile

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

#### Critical Technical Decisions

**1. Fewer System Packages**

Compared to the pipeline container:
- **Doesn't install `gcc`/`g++`**: Its dependencies come as compiled wheels
- **Doesn't install `git`**: Doesn't clone repos
- **Only `curl`**: For the healthcheck

**Why it matters:** Less to download when you build and push, and less software to keep patched. What it doesn't do is lower the Cloud Run bill: you pay for the CPU and memory you **assign** to the service, and according to Google the image size doesn't count towards the memory or the startup time.

**2. Native Health Check**

```dockerfile
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD curl -f http://localhost:8080/health || exit 1
```

Docker marks the container as "unhealthy" if the `/health` endpoint fails 3 consecutive times. You see it in `docker ps`, and Compose can use it to order the startup. Docker doesn't restart the container because of it: `restart: unless-stopped` only reacts when the process ends.

**Cloud Run and Kubernetes don't use this instruction.** They have their own probes, and you configure them separately. The repo does it in `api/cloudrun.yaml`:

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

**start-period=40s**: For the first 40 seconds, failures don't count. It gives the API time to load the model.

**A trap in this `/health`:** when the model doesn't load, it answers `degraded` but still with a 200 code. For the probes that's a healthy container. If you don't want traffic without a model, return a 503 in that case.

**3. Flexible Port Configuration**

```dockerfile
ENV PORT=8080
CMD exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT}
```

Cloud Run injects `PORT` as an env var (8080 by default, but you can change it). The API must read this value, not hardcode it.

**`exec`**: Replaces the shell process with uvicorn, allowing Docker to send signals (SIGTERM) directly to uvicorn for graceful shutdown.

#### How the API Loads the Model

The API has **three model loading strategies** with automatic fallback:

```
1. MLflow Registry   if MLFLOW_MODEL_NAME is set
        ↓ fails
2. GCS               if GCS_BUCKET is set
        ↓ fails
3. Local file        LOCAL_MODEL_PATH
```

The code is in [section 10.5](#api-architecture). From the outside, all you choose is the environment variables.

**Configuration with env vars:**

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

---

### 3. Streamlit Container: Interactive Frontend

#### Streamlit Dockerfile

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

#### Critical Technical Decisions

**1. Embedded Configuration**

```dockerfile
RUN echo '...' > .streamlit/config.toml
```

In a container Streamlit has to listen on `0.0.0.0` and not try to open a browser (headless mode). Instead of committing a `config.toml` file to the repo, we generate it at build time.

**Advantages:**
- One less file in the repo
- Configuration versioned with the Dockerfile

**Watch out for one line:** the file asks for `enableCORS = false` together with `enableXsrfProtection = true`. Streamlit doesn't accept that pair and turns CORS protection back on. For this app that's fine, so you can delete the line.

**2. Streamlit Health Check**

```dockerfile
HEALTHCHECK CMD curl -f http://localhost:8501/_stcore/health || exit 1
```

Streamlit automatically exposes `/_stcore/health`. This endpoint returns 200 if the app is running.

**3. Custom Theme**

```toml
[theme]
primaryColor = "#FF4B4B"
backgroundColor = "#FFFFFF"
secondaryBackgroundColor = "#F0F2F6"
textColor = "#262730"
```

The theme defines button colors, backgrounds, etc. This gives visual consistency without needing custom CSS in each component.

#### How Streamlit Connects to the API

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

**API URL configuration:**

```bash
# Docker Compose: Use service name
docker-compose up
# Streamlit automatically receives API_URL=http://api:8080

# Local development: Use localhost
API_URL=http://localhost:8080 streamlit run app.py

# Production: Use Cloud Run URL
API_URL=https://housing-api-xyz.run.app streamlit run app.py
```

---

### Docker Compose: The API and the Frontend Together

The training container isn't here: it runs, finishes and leaves a model. Compose keeps the two services that stay up.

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

**Critical Decisions:**

**1. Network Isolation**

```yaml
networks:
  - mlops-network
```

Both containers are in the same Docker network, allowing Streamlit to call the API using `http://api:8080` (service name as hostname).

**Without this:** You'd have to use `http://host.docker.internal:8080` (only works on Docker Desktop) or the host IP.

**2. Read-Only Volume Mount**

```yaml
volumes:
  - ./models:/app/models:ro
```

The API mounts `models/` in **read-only mode (`:ro`)**. The container can read the model but not modify it.

**Why:** Security. If the container is compromised, an attacker can't overwrite that file from inside it. It matters more than usual here because the model is a pickle, and loading a pickle runs code.

**3. Dependency Order**

```yaml
depends_on:
  - api
```

Docker Compose starts the API container before Streamlit's.

**Limitation:** Written like this, `depends_on` only waits for the container to **start**, not for the API to be **ready**. Since the API already has a healthcheck, you can ask for it:

```yaml
depends_on:
  api:
    condition: service_healthy
```

This is the frontend, before and after asking for a prediction:

![Streamlit form with the fields of a block: median age 18, 880 rooms, a map of California with the location and the Predict House Price button](/mlops/img/app1.png)

![Result in Streamlit: a predicted value of $337,393.51, a radar chart that compares the block with typical values, and the table with the inputs that were sent](/mlops/img/app2.png)

*The inputs in this capture aren't the ones in the `curl` example of section 10.5, so the price is different.*

---

### Complete Execution Commands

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

---

### What This Architecture Solves

**Without containers:**
- "Works on my machine" syndrome
- Conflicting dependencies (Python 3.9 vs 3.12)
- Manual setup in every environment (dev, staging, prod)

**With this architecture:**
- **Reproducibility:** The same image runs on your laptop, in CI and in production. If you rebuild it, pin the versions and the base image, or you'll get a different one
- **Isolation:** API doesn't interfere with Streamlit, pipeline doesn't interfere with API
- **Deployment:** `docker push` → `gcloud run deploy`
- **Rollback:** Deploy the previous image tag. For the model, move the alias
- **Observability:** A health endpoint and logs in one place

**The real value:** You don't have to configure virtual environments, systemd or nginx on each server. Docker doesn't remove the rest of the work: secrets, permissions, networks and monitoring are still yours.

---

<a name="api-architecture"></a>
## 10.5. API Architecture: FastAPI in Production

### Why This Section Matters

You've seen training pipelines, hyperparameter sweeps, and model registry. But **a model spends most of its life serving predictions, not training.**

A poorly designed API is the bottleneck between an excellent model and a useful product. This section breaks down how this project builds its API, and points out what's still missing.

---

### The General Architecture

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

**Architectural decision:** Separation of concerns by layers:

1. **Core**: Business logic (load model, logging, config)
2. **Routers**: HTTP endpoints (routes, request validation)
3. **Models**: Data schemas (Pydantic)

**Why not everything in `main.py`?** Because when the API grows (adding authentication, rate limiting, multiple models), each layer extends independently without touching the rest.

---

### 1. Lifespan Management: The Pattern That Avoids First-Request Latency

#### The Problem It Solves

**Common anti-pattern:**

```python
# BAD: Load model on every request
@app.post("/predict")
def predict(features):
    model = pickle.load(open("model.pkl", "rb"))  # Every single request
    return model.predict(features)
```

**Problems:**
- The first request waits for the model to load
- So does every other one (no caching)
- 10 concurrent requests → 10 copies of the model in memory

#### The Solution: asynccontextmanager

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

**What it does:**

1. **Startup (before `yield`):**
   - Loads the model into memory, **only once**
   - Initializes the W&B logger
   - Passes both to the router and saves them in `app.state`

2. **Running (while it's stopped at `yield`):**
   - All requests use the model that's already in memory

3. **Shutdown (after `yield`):**
   - Closes the W&B run, which sends whatever is pending

**Trade-off:** The API takes longer to start, and a new model doesn't come in until you restart it. In exchange, no request pays for loading the model.

**How fast is it?** The repo doesn't include a load test, so there's no number to quote. Measure yours with your model and your machine: the size of the forest and the CPU change it a lot.

---

### 2. Configuration Management: Pydantic Settings with Priorities

#### The Pattern: Settings-as-Code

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

**Why Pydantic Settings:**

1. **Type Safety**: `settings.VERSION` is `str`, not `Optional[Any]`
2. **Validation**: Values are converted and checked at startup, not on the first request. If you add `PORT: int` and someone writes `PORT=abc`, the API doesn't start
3. **Auto .env loading**: You don't have to call `load_dotenv()`
4. **Default values**: `LOCAL_MODEL_PATH` has one, and an empty `MLFLOW_MODEL_NAME` means "skip MLflow"

**Usage in code:**

```python
from app.core.config import Settings

settings = Settings()  # Read env vars + .env

if settings.MLFLOW_MODEL_NAME:  # Type-safe check
    model = load_from_mlflow(settings.MLFLOW_MODEL_NAME)
```

#### The Priority Strategy (Cascade Fallback)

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

**Configuration by environment:**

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

**Value:** One codebase, multiple environments. No `if ENVIRONMENT == "production"` in the code.

**Careful with a silent fallback:** `LOCAL_MODEL_PATH` always has a value. If MLflow fails in production and the image has an old pickle at that path, the API serves it with only a warning in the logs. Check `model_version` in the response, or `/api/v1/model/info`, after every deployment.

---

### 3. Model Loader: Multi-Source with Intelligent Fallback

#### The Loader Architecture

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

#### Critical Technical Decisions

**1. Why MLflow Is Priority 1**

```python
# MLflow load
model = mlflow.sklearn.load_model("models:/housing_price_model@production")
```

**Advantages over GCS/Local:**
- **Model URI abstracts storage**: The model can be in S3, GCS, HDFS—MLflow resolves it
- **Alias resolution**: `production` resolves to whichever version you pointed it at
- **Metadata included**: Next to the model, MLflow stores its `requirements.txt`, and the version has its metrics and tags
- **Simple rollback**: Move the alias, restart the API

**2. GCS As Fallback (Not Primary)**

```python
# GCS load
from google.cloud import storage
client = storage.Client()
bucket = client.bucket("my-bucket")
blob = bucket.blob("models/trained/housing_price_model.pkl")
model_bytes = blob.download_as_bytes()
model = pickle.loads(model_bytes)
```

**Why not primary:**
- **No model versions:** `models/trained/housing_price_model.pkl` is always the "latest"—you can't load v1 vs v2 without changing the path
- **No metadata:** You only get the pickle, without its metrics or where it came from
- **No aliases:** Nothing says which file is staging and which is production

**When to use GCS as primary:**
- MLflow is unavailable (outage)
- Simple setup (only one model, don't need registry)
- Budget constraint (avoid hosting MLflow)

**3. Local As Last Resort**

```python
# Local load
with open("models/trained/housing_price_model.pkl", "rb") as f:
    model = pickle.load(f)
```

**Only for:**
- Local development (don't want to depend on GCS/MLflow)
- Debugging (broken model in GCS, test with local copy)
- CI/CD (the Docker smoke test mounts the model it has just trained)
- Docker Compose, which in this repo uses it as its main source

**In production it's better not to depend on it**: nothing tells you which version that file is.

**4. Preprocessing Inside the API**

```python
self._preprocessor = HousingPreprocessor()

def predict(self, features: pd.DataFrame) -> np.ndarray:
    processed_features = self._preprocessor.transform(features)
    predictions = self._model.predict(processed_features)
    return predictions
```

**Why critical:** The model expects 14 columns in a fixed order. The client sends 9. `HousingPreprocessor` does three things to get from one to the other:

1. **One-hot encoding** of `ocean_proximity`: 5 columns
2. **`cluster_label`:** a KMeans with 10 clusters, fitted at startup on 1,000 **synthetic** points spread over California
3. **Column order:** the same one as in training

**What it doesn't do is the important part.** Training passes the 8 numeric columns through a `StandardScaler`, and the API sends them **unscaled**. The model learned to split on values like 0.5 or -1.2 and receives 880 rooms. It doesn't fail: it answers with a price, and the price is wrong.

Measured on the 4,128 rows of the test set:

| What the model receives | MAPE |
|---|---|
| Features exactly as in training | 20.40% |
| Scaled, but with the API's synthetic cluster | 20.44% |
| What the API sends today (unscaled) | 107.01% |

The synthetic cluster barely matters. The missing scaler makes the API unusable for real decisions. It's called **training-serving skew**, and [Part 3](/post/anatomia-pipeline-mlops-part-3-en/#production-patterns) explains where it comes from and how to fix it: save the fitted preprocessing together with the model.

**Implementation options:**

**A) Preprocessing in the API (this project):**
```python
# Client sends raw features
{"ocean_proximity": "NEAR BAY", "longitude": -122.23, ...}

# API applies preprocessing
processed = preprocessor.transform(raw_features)

# Model receives processed features
predictions = model.predict(processed)
```

**B) Preprocessing in the client (bad for public APIs):**
```python
# Client must know exact preprocessing
processed = client_side_preprocessing(raw_features)  # What does this do?

# API only does inference
predictions = model.predict(processed)
```

**Trade-offs:**

| Approach | Advantage | Disadvantage |
|----------|---------|------------|
| **Preprocessing in API** | Client doesn't need to know preprocessing | The API must repeat training's steps exactly |
| **Preprocessing in client** | Simple API | Every client must repeat them exactly |

**For public APIs:** Always preprocessing in the API. Clients shouldn't know internal model details.

**For internal APIs:** Depends. If the client is another service you control, you can do preprocessing there, but then you have two places where it can drift.

---

### 4. Request/Response Validation: Pydantic Schemas

#### The Anti-Pattern: Manual Validation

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

**Problems:**
- Repetitive and fragile code
- Inconsistent errors (`"missing longitude"` vs `"longitude is required"`)
- No automatic documentation (OpenAPI)
- Hard to test

#### The Solution: Pydantic Schemas

This is the file that the repo's `.gitignore` leaves out. If you cloned it, create it with the classes in this section.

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

**What this automatically provides:**

1. **Type validation:**
   ```json
   {"longitude": "not a number"}  // Rejected: 422
   ```

2. **Range validation:**
   ```json
   {"longitude": -200}  // Rejected: 422, "Input should be greater than or equal to -180"
   ```

3. **Custom validation:**
   ```json
   {"ocean_proximity": "INVALID"}  // Rejected: 422, "ocean_proximity must be one of: ..."
   ```

4. **Automatic documentation at `/docs`:**
   - Swagger UI shows all fields
   - Descriptions, constraints, examples
   - Try-it-out works out-of-the-box

5. **Type-safe serialization:**
   ```python
   features = HousingFeatures(**request_json)
   features.longitude  # Type: float (not Optional[Any])
   ```

#### Batch Predictions Support

```python
class PredictionRequest(BaseModel):
    """Request model for single or batch predictions."""

    instances: List[HousingFeatures] = Field(
        ...,
        description="List of housing features for prediction",
        min_length=1  # At least one instance
    )
```

**Usage:**

```json
{
  "instances": [
    {"longitude": -122.23, ...},  // Predict house 1
    {"longitude": -118.45, ...},  // Predict house 2
    {"longitude": -121.89, ...}   // Predict house 3
  ]
}
```

**Why support batch:**
- **Fewer HTTP calls:** One request with 100 houses instead of 100 requests, each with its headers and its validation
- **Efficient inference:** The forest predicts the whole table in one call

**Trade-off:** A very large batch takes longer, uses more memory and can hit a timeout. The repo doesn't set a limit; it's worth adding one:

```python
instances: List[HousingFeatures] = Field(
    ...,
    min_length=1,
    max_length=100  # Pick yours by measuring
)
```

#### Response Schema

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

`confidence_interval` is always `null`: the API doesn't calculate one. The field is there for when it does.

**`model_version` in response:** Crucial for debugging, but look at what it contains. If the model came from a file, it's the file name (`housing_price_model`). If it came from MLflow, it's the address with the alias (`models:/housing_price_model@production`). **Neither tells you the version number**, and the alias moves. If you need to know which one answered, resolve the alias when you load the model and return the number.

---

### 5. Router Pattern: Endpoints and Error Handling

#### The Router Structure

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

**Why `prefix="/api/v1"`:**

```
/api/v1/predict  ← Version 1 of the API
/api/v2/predict  ← Version 2 (breaking changes)
```

You can run both versions simultaneously during migration:
- Legacy clients use `/api/v1/`
- New clients use `/api/v2/`
- Retire v1 when nobody uses it

**Without versioning:** Breaking change → all clients break at the same time.

#### The Main Endpoint: POST /api/v1/predict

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

**Why `def` and not `async def`:** The repo declares it with `async def`, and it's worth changing. `model.predict()` keeps the CPU busy and has no `await`, so inside an `async def` it blocks the event loop: while one prediction runs, the API answers nobody else, not even `/health`. With a normal `def`, FastAPI runs it in a separate thread.

**Error handling decisions:**

| Code | Who returns it | When |
|---|---|---|
| **422** | FastAPI, before entering the function | The body doesn't match the schema: a missing field, a type or range error, an invalid `ocean_proximity` |
| **400** | Our `except ValueError` | The data passed the schema but the preprocessing rejected it |
| **500** | Our `except Exception`, or no model loaded | Something broke on our side |

**Why distinguish them:**
- **400 and 422:** Client's fault. Sending the same thing again won't help.
- **500:** Server's fault. The client can retry.

**What gets logged in W&B:** The 400 and the 500 raised by the prediction. The 422 **never reaches our code**, so if a client sends `ocean_proximity="INVALID"` a thousand times, W&B doesn't know. To count those, add a handler for `RequestValidationError` or look at the access logs.

---

### 6. W&B Logging: Production Observability

#### Why Log Predictions

**Question:** "Why log every prediction if I already have uvicorn logs?"

**Answer:** Uvicorn logs tell you:
- What endpoint was called
- HTTP status code
- How long it took

W&B logs tell you:
- **What features** were used
- **What prediction** was made
- **Distribution of predictions** (are they all in the same range? are there outliers?)
- **Response time** of each request
- **Errors** inside the prediction

**Example:** A stakeholder reports "predictions are too high lately". You open W&B and see that `prediction/mean` went up, and so did the `median_income` that clients are sending.

**Possible conclusion:** The model didn't change; the questions did. Clients are asking about more expensive areas. Without the inputs next to the predictions, you'd start by looking for a bug in the code.

#### The Implementation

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

**Why `job_type="api-inference"`:** In W&B you can filter by job type, so production predictions don't get mixed with training runs. The registration step, for example, uses `registration`.

**Why `reinit=True`:** It allows starting another W&B run in the same process, for example when the tests start the application several times.

**What happens with large requests:** With more than 100 houses, it logs only the aggregates: count, mean, minimum and maximum. **It isn't a sample of the first 100**: the detail isn't saved at all. If you want a sample, loop over `features[:100]` and remove the `if`.

**Does it slow down the response?** `wandb.log()` writes to a local file and a separate process uploads it, so it doesn't wait for the network. It isn't free either: a request with 100 houses makes 101 calls.

**Before you log user data:** here they're features of a block. If your model receives personal data, decide what you send to a third party before you turn this on.

#### What to Watch in the Dashboard

| Metric | What it is | What to look for |
|---|---|---|
| `prediction/count` | Houses in each request (not requests per minute) | A change in how clients use the API |
| `prediction/mean` | Average price in the request | A jump with no change in the inputs |
| `performance/response_time_ms` | Preprocessing and prediction time | A slow rise, or peaks with large batches |
| `error/type` | Errors inside the prediction | Any repetition |

There are no alert thresholds here because this API has no real traffic to take them from. Leave it running for a few days, look at what's normal for you and set them from there. For requests per minute and the total latency, use the metrics of Cloud Run or your load balancer.

And remember the skew: with the scaler missing, this dashboard would show steady, plausible prices that are wrong. **Logging predictions doesn't tell you whether they're right.** For that you need to compare them with real prices.

---

### 7. CORS and Security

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

**What CORS does:** It tells the **browser** which other websites can read this API's responses from their JavaScript. If you have a web frontend, add its domain to the list and leave the others out.

**What CORS doesn't do:** Protect the API. `curl`, a script or another server ignore it completely. It doesn't stop someone from using up your quota, sending junk or attempting a denial of service. Our Streamlit doesn't need it either, because it calls the API from the server, not from the browser.

**What does protect it, and this project doesn't have yet:**
- **Authentication:** IAM on Cloud Run, or an API key
- **Rate limiting:** in a gateway or a load balancer
- **Limits:** a maximum batch size and a maximum number of instances

**Why `allow_credentials=False`:** This API doesn't use cookies or sessions, so there's no reason to let the browser send them.

---

### 8. The Complete Flow of A Request

**Request:**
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

**The internal journey:**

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

**Response** (with the model loaded from a local file):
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

**Don't trust that price.** It's the real response of the API, and it's skewed by the missing scaler. With the features scaled as in training, the same model gives **405,361.77 dollars** for this block, and the value in the dataset is **452,600**. That's why 80 rooms and 880 rooms can give the same answer: without scaling, both are far beyond every threshold the model learned.

A 200 code, valid JSON and a believable number. That's what makes this kind of error dangerous, and [Part 3](/post/anatomia-pipeline-mlops-part-3-en/#production-patterns) is about how to catch it.

---

### 9. What This Architecture Achieves

**Without this architecture (naive API):**
- Load model on every request
- Manual validation prone to errors
- No observability (debugging is guessing)
- No API versioning (breaking changes break clients)

**With this architecture:**
- **Startup:** The model loads once, and requests find it in memory
- **Validation:** Pydantic rejects malformed requests before they reach the model
- **Observability:** W&B keeps the inputs, the predictions and the errors
- **Maintainability:** Separation of concerns (core/routers/models)
- **Versioning:** `/api/v1/` allows evolving the API without breaking clients

**What's missing before real production:**
- Apply training's scaler, which is the first thing to fix
- Authentication and rate limiting
- A load test, to know how much each instance can take
- A `/health` that fails when there's no model

**The real value:** Each request is independent, so you can add instances behind a load balancer without changing the code. How many you need is something a load test will tell you, not the architecture.

---

## Navigation

**[← Part 1: Pipeline and Orchestration](/post/anatomia-pipeline-mlops-part-1-en/)** | **[Part 3: Testing, Serving Skew, and Production Readiness →](/post/anatomia-pipeline-mlops-part-3-en/)**

In Part 3 we will cover:
- Model selection and parameter strategies
- Testing: Fixtures, mocking, and real coverage
- Production patterns (Transform Pattern, Data Drift, Feature Stores)
- Production Readiness Checklist

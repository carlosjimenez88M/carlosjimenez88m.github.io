---
translationKey: "mlops-anatomy-2"
title: "The Last Link Between a Price and Its Data Didn't Match"
date: 2026-01-13
lastmod: 2027-01-01
draft: false
tags: ["mlops", "mlflow", "optuna", "uv", "docker", "fastapi", "github-actions"]
categories: ["MLOps", "Engineering"]
author: "Carlos Daniel Jiménez"
description: "Part 2: an API returns a price, and the trail leads back to the model version, the hyperparameter search, and the data, all in MLflow. Which link broke when I tried it, and what still goes unchecked."
series: ["Anatomy of an MLOps Pipeline"]
aliases:
  - /mlops/anatomia-pipeline-mlops-part-2-en/
editorialNote:
  date: "December 29, 2026"
  text: "This article was rewritten. The earlier version described the project in February 2026, with the search in Weights & Biases and an API that prepared the data wrongly. Everything is now in MLflow, the API is fixed, and the figures come from a new run. Parts 1, 3, and 4 still describe the February repository."
images: ["/img/social/mlops-part-2.png"]
socialImageAlt: "The Last Link Between a Price and Its Data Didn't Match"
gist:
  holds: "From the `model_version` line in a response you can get back to the 60 trials and the training data, and the API gives the same 4,128 prices as training, to within a millionth of a dollar."
  fails: "That every future change will show. The data digest only looks at the first 10,000 rows, and step 5 still chooses the algorithm on the test data."
  who: "The project is mine. Most of the December 2026 commits to the code were written with Claude, and those commits say so. The one that fixes the API's preprocessing doesn't mention Claude."
readerGuide:
  summary: "Starting from a price the API returns, you can reach the model version, the 60 trials it was chosen from, and the data it was trained on. The first time I walked that path, the last link didn't match, and with a server in the middle, the API wouldn't start. Neither of them made the pipeline fail."
  scope: "One project, the California Housing one from this series, with one complete run on December 29, 2026, on a laptop and with a Google Cloud Storage emulator. The API has no real traffic and no load test, and the Cloud Run deployment wasn't tested."
  resources:
    - label: "The run's 73 MLflow runs, exported (JSON)"
      url: "/research/mlops-part-2/runs.json"
---

> **The series:** [← Part 1: gradient boosting won and a random forest got registered](/post/anatomia-pipeline-mlops-part-1-en/) | **Part 2 (current)** | [Part 3: the same price for 880 rooms as for 80 →](/post/anatomia-pipeline-mlops-part-3-en/) | [Part 4: the drift check compares the dataset with itself →](/post/anatomia-pipeline-mlops-part-4-en/)

A district by San Francisco Bay goes into this project's API and comes out as 445,521.63 dollars. The value in the dataset is 452,600. Next to the price there's one more line:

```json
{
  "predictions": [{"predicted_price": 445521.6260711843, "confidence_interval": null}],
  "model_version": "models:/housing_price_model/1"
}
```

Suppose that six months from now someone asks where that number came from. What data was the model trained on? What else did it compete against? Who decided it was the best, and by looking at what?

The answer should be written down, and that last line should be enough to find it. The first time I followed it, I got to the end and the last link didn't match.

<a name="wandb-vs-mlflow"></a>
## One place to look

Until recently this project kept its history in two places. Weights & Biases had the hyperparameter search and the API logs; MLflow had the model versions. To get from a version to the search that produced it, you copied an identifier from one tool and pasted it into the other, with two sets of credentials. The first version of this part defended that split: W&B to experiment, MLflow to govern the models.

Now everything is in MLflow. A pipeline run is a tree: one parent run, a child for each of the seven steps and, inside steps 5 and 6, a run (MLflow's record of one execution) for every model that was tried. The one from December 29 has 73 and took 57 minutes, of which 40 went into comparing algorithms and 16 into the search.

```
end_to_end_pipeline
├── 01_download_data
├── 02_preprocessing_and_imputation
├── 03_feature_engineering
├── 04_segregation              digests of train and test
├── 05_model_selection
│   ├── RandomForest            and four other algorithms
│   └── ...
├── 06_sweep                    winner: trial-059
│   ├── trial-000
│   └── ...                     60 trials
└── 07_registration             version 1, alias staging
```

The change has a cost. W&B gives you a hosted page, and you can watch the search from your phone. With MLflow, you set up that server and you look after it. For a team with nobody to look after servers, W&B can still be the cheap option. Here, being able to answer the question without switching tools weighed more.

<a name="mlops-value-proposition"></a>
## From the price to the data

`models:/housing_price_model/1` is a name and a number. With that, the MLflow client covers the rest:

```python
from mlflow import MlflowClient

client = MlflowClient()

version = client.get_model_version("housing_price_model", "1")
registration = client.get_run(version.run_id)
sweep = client.get_run(registration.data.params["sweep_id"])
winner = client.get_run(sweep.data.tags["best_run_id"])

for entry in registration.inputs.dataset_inputs:
    print(entry.dataset.name, entry.dataset.digest)
```

The version leads to the run that registered it. That run keeps the identifier of the search, and the search keeps the winning trial's. `dataset_inputs` brings the data's digest: a short summary MLflow computes from its content. Step 4, which splits the data into training and test, records its own. If the two match, the model was trained on that split and not on another.

This was the result:

```
version       1 ['staging'] GradientBoosting wMAPE 14.52
registration  6c300ed2 commit efc7f8c
sweep         e2f05f14 60 trials, winner trial-059
train data    ebedb5e0 same as step 04: False
```

`False`. Step 4 had recorded `59a58052` for the same file.

The data was the same, row by row. Splitting leaves the rows shuffled, and each one keeps its original number. Step 4 computed the digest with those numbers, and the Parquet file is saved without them. The later steps read the file, with rows numbered from zero again, and got a different digest. The fix is to renumber the rows before saving, and with it all three steps record `ebedb5e0`.

What interests me about the error is how quiet it was. Both records existed, both were correct in their own way, and nothing failed. Without comparing one with the other, I would have written here that the model could be traced back to its data. Now a test checks it: it saves a split, reads it back, and requires the same digest.

The digest has limits too. For a pandas table, MLflow 3.8.1 looks only at the first 10,000 rows, plus the number of rows and the column names. The training set has 16,512, so a change in the last one would go unnoticed. And the digest recognizes the data, it doesn't keep it: the file lives at a fixed path in the bucket, and the next run overwrites it unless you turn on object versioning.

<a name="model-choice"></a>
## Who chose this model, and by looking at what

Step 5 compares five algorithms. The error is MAPE, the average percentage by which each prediction misses, measured on the 4,128 test districts:

| Algorithm | Test MAPE | Time |
|---|---:|---:|
| GradientBoosting | 16.98% | 18 min |
| RandomForest | 17.59% | 22 min |
| DecisionTree | 20.76% | 5 s |
| Ridge | 28.87% | under 1 s |
| Lasso | 28.87% | under 1 s |

The times come from a laptop that was doing other things at once, and are only good for comparing orders of magnitude.

Step 6 takes the winner and looks for better hyperparameters with [Optuna](https://optuna.org/), which uses earlier trials to propose the next one. Something more important than the tool changed here. In February, the search chose its winner on the test data, and then reported the error on that same data. Now each candidate is evaluated by cross-validation, on the training data only, and the test set is used once, at the end, with the winner:

```python
# src/model/06_sweep/main.py (simplified)
def objective(trial):
    params = suggest_params(trial, search_space)
    scores = []
    with mlflow.start_run(run_name=f"trial-{trial.number:03d}", nested=True):
        mlflow.log_params(params)
        for fold, (fit, validation) in enumerate(folds.split(x_train)):
            model = train_model(x_train.iloc[fit], y_train.iloc[fit], params)
            scores.append(wmape(model, x_train.iloc[validation], y_train.iloc[validation]))
            trial.report(np.mean(scores), step=fold)
            if fold + 1 < cv_folds and trial.should_prune():
                raise optuna.TrialPruned()
        mlflow.log_metric("cv_wmape", np.mean(scores))
    return np.mean(scores)
```

The search minimizes wMAPE, a variant that punishes errors in cheap districts less. The best trial, `trial-059`, scored 15.00 in cross-validation and 14.52 on the test set. Its MAPE is 16.64%.

In February, the earlier search had reached 16.55%. That's a better number, and I trust the new one more: the old one was chosen by looking at the answer. Even so, the difference is a tenth of a point and the two searches explored differently, so it says nothing about which tool searches better.

It's also worth not overstating what the search gained. It went from 16.98% to 16.64% in 16 minutes. The best trial was also the last of the 60, so there may be something better a little further on.

The code above also drops bad candidates early: if after the first of three folds one is doing worse than the median, it's abandoned. Eight of the 60 trials ended that way. The earlier configuration had a similar mechanism that never acted, because each trial reported its result only once, at the end. Here it acts, and saves little: those eight took 28 seconds, and finishing them would have cost, by my estimate, about a minute more.

One gap remains. Step 5 still chooses the algorithm on the test data, and step 3 fits the scaling on all the districts, including the test ones. That's why the 16.64% is still somewhat optimistic.

<a name="docker-mlflow"></a>
## The server nobody had put in between

Everything above works with a SQLite database and a folder on the same disk. As soon as the API lives on another machine, or in a container, you need a server:

```bash
mlflow server --host 0.0.0.0 --port 5000 \
  --backend-store-uri sqlite:////data/mlflow.db \
  --artifacts-destination /data/artifacts \
  --allowed-hosts 'localhost:*,host.docker.internal:*'
```

The database keeps the runs and the versions, and the other folder keeps the models. Both have to outlive the process: if the server runs in a container without a volume, the history is deleted with it. `--allowed-hosts` lists the names it will be called by, because MLflow rejects the others. This server asks for no password and listens on the whole network, so don't expose it without something in front that controls who gets in.

With that server in between, the API stopped starting. The pipeline had registered the model without a complaint, and the container had spent 45 seconds trying to download it without giving an error.

The cause was the address. Step 7 registered the model as `runs:/<run_id>/model`, its usual place inside the run. MLflow 3 stores models separately. With local files it finds its way anyway. Through the server, the download answered 500 and the client tried again. `log_model` returns the right address, and using it was enough:

```python
# src/model/07_registration/main.py (simplified)
logged = mlflow.sklearn.log_model(pipeline, name="model")
version = client.create_model_version(
    name="housing_price_model",
    source=logged.model_uri,      # before: f"runs:/{run_id}/model"
    run_id=run_id,
    model_id=logged.model_id,
)
client.set_registered_model_alias("housing_price_model", "staging", version.version)
```

With the change, the API started in 3 seconds. Versions already registered keep the old address, and have to be registered again.

### The same versions everywhere

At one point the API's image installed MLflow 3.19.0 while training used 3.8.1. Each image resolved its own dependencies, and the API's `requirements.txt` didn't pin MLflow's version. Now the three images, the tests, and the laptop install from the same `uv.lock`, and each image takes only the dependency group it needs:

```dockerfile
COPY --from=ghcr.io/astral-sh/uv:0.12.17 /uv /bin/uv
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project --only-group serve
```

`--frozen` forces the install to use what the file says, without resolving anything again. Since `uv.lock` is at the root of the project, the image is built from there: `docker build -f api/Dockerfile .`

<a name="api-architecture"></a>
## The API no longer prepares the data on its own

In February, this same district got 352,009.54 dollars from the API, and 405,361.77 if the data was prepared as in training. The API had its own version of the preprocessing, without the scaling, and answered with a 200, the code for a request that went well. [Part 3](/post/anatomia-pipeline-mlops-part-3-en/#production-patterns) measures that error and explains where it comes from.

Now what gets registered is a single object, with the fitted preprocessing and the model inside. The API passes it the nine fields as they arrive. To check it, I sent the 4,128 test districts to the container and compared each price with the one the model gives during training. They're equal in every case, except for differences below a millionth of a dollar. The MAPE is 16.64% either way.

The `model_version` line changed too. It used to return the alias, `models:/housing_price_model@production`, and an alias is a label that gets moved from one version to another. Now the API finds out which number it points to when it loads the model, and answers with the number.

Going back to an earlier version means moving the alias and restarting:

```python
client.set_registered_model_alias("housing_price_model", "production", "1")
```

The restart isn't optional. I moved `staging` from version 1 to version 2 with the API running, and it kept answering `models:/housing_price_model/1`. After a restart, it answered 2. At least it says so: every response carries the version that computed it, even if the registry already points to another.

### The API leaves its own trail

With an MLflow address in `MLFLOW_TRACKING_URI`, the API opens a run every time it starts, in a separate experiment, `housing-api-predictions`, and tags it with the version it loaded. For each request it records how many prices it gave, the mean, the minimum and the maximum, the districts' mean income, and how long it took. It doesn't store each district's data. If the variable is empty, which is how the repository ships it, it records nothing.

This lets you see that prices went up, and whether the income of the districts being queried went up too. It doesn't say whether the prices are right. For that you need the real value, which almost always arrives later, or never.

There's another answer that reassures more than it should. If the model doesn't load, the API starts anyway, and `/health` answers `{"status": "degraded", "model_loaded": false}` with a 200. An orchestrator that only looks at the code takes it as healthy. If you don't want to send it traffic in that state, it has to return a 503.

<a name="github-actions"></a>
## What GitHub Actions doesn't check

Every pull request installs the dependencies in `uv.lock`, runs the linter, and runs the tests. One of them trains a small model on synthetic data, serves it, and requires the prices to match. The February error would no longer get through.

Training, promoting, and testing the image only run when someone asks, and that path still has gaps:

- **There's no MLflow server.** Each run starts with an empty registry and numbers from 1. It wouldn't have seen the model address failure.
- **It looks for the model where it isn't.** Step 7 writes it inside its own folder, and the workflow expects it in `models/trained/`.
- **The Docker test accepts `degraded`.** An image that loads no model at all passes it.
- **Promotion doesn't wait for that test.** Both jobs depend only on training, and the `production` alias can move while the image is failing.
- **The limits are wide.** By default, any model with an R² of 0.40 and a MAPE of up to 30% is approved. Ridge and Lasso, the two worst in the table, meet them.

The fourth is fixed with one line, and the third by requiring `healthy`. The first means deciding where the registry is going to live, and almost everything else in this article depends on that decision.

## Walking the path backwards

The two failures in this run have something in common. The pipeline finished fine, the tests were green, and the records were complete. The failures showed up when I used those records for what they're kept for: taking a price and trying to get back to the data, loading the model from another machine.

But that was done knowing the project. What's still missing is to take any response from the API, give the `model_version` line to someone who wasn't involved, and see how far they get. And even if they reach the end, what's waiting there is a digest that looked at 10,000 of the 16,512 training rows.

The code is on the repository's [`cap2-end_to_end` branch](https://github.com/carlosjimenez88M/mlops-hand-on-ML-and-pytorch/tree/cap2-end_to_end/cap2-end_to_end), and the two fixes are in [pull request 4](https://github.com/carlosjimenez88M/mlops-hand-on-ML-and-pytorch/pull/4).

---

**[← Part 1: gradient boosting won and a random forest got registered](/post/anatomia-pipeline-mlops-part-1-en/)** | **[Part 3: the same price for 880 rooms as for 80 →](/post/anatomia-pipeline-mlops-part-3-en/)**

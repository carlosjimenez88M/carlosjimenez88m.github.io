---
translationKey: "mlops-anatomy-4"
title: "The Drift Check Compares the Dataset with Itself"
date: 2026-12-29T08:00:00-06:00
lastmod: 2027-01-01
draft: false
tags: ["mlops", "production", "data-drift", "monitoring"]
categories: ["MLOps", "Engineering"]
author: "Carlos Daniel Jiménez"
description: "Part 4: What to watch once a model is in production. Drift with PSI and Kolmogorov-Smirnov, the error by segment, how the API can start without MLflow, and why to save every request from day one."
series: ["Anatomy of an MLOps Pipeline"]
images: ["/img/social/mlops-drift-check.png"]
socialImageAlt: "The Drift Check Compares the Dataset with Itself"
editorialNote:
  date: "December 29, 2026"
  text: "This article describes the project in February 2026, when the API logged its figures to Weights & Biases. The bug in the API has since been fixed ([pull request 1](https://github.com/carlosjimenez88M/mlops-hand-on-ML-and-pytorch/pull/1)), and those figures now go to MLflow, with the model's version number when it's loaded from the registry. What this part proposes was still missing on December 29, 2026: the drift check compares the same two files, and the API doesn't store the requests. [Part 2](/post/anatomia-pipeline-mlops-part-2-en/) covers the move to MLflow, with a new run."
gist:
  holds: "As it ships, the drift check compares two parts of the same dataset, so it can't say anything about production. With a simulated 40% rise in income, PSI goes from 0.003 to 0.468."
  fails: "That the 0.2 threshold suits your case, or that the alerts work in production. The drift is simulated and the API has no traffic."
  who: "The project is mine. Some January commits and several of the December ones were written with Claude, and those commits say so. The commit that fixes the API's preprocessing doesn't mention Claude. The figures were measured locally in December 2026, with the corrected pipeline from Part 3. The January 1, 2027 corrections were made by an AI agent (Claude)."
readerGuide:
  summary: "This project's API can log its average prediction, and nothing compares it with the test set's. The weekly drift check isn't active, and what it would compare are two parts of the same dataset. To find out whether a deployed model still works, you need the requests it received, each with its prediction and the exact version that answered."
  scope: "One project, on the California Housing dataset, with no real traffic: the drift is simulated and the dashboard is a sketch. The figures are local measurements on the test set. The repository is described as of February 2026 (commit 22f75b5), and the alert thresholds are starting points that depend on your application."
---

> **The series:** [← Part 1: gradient boosting won and a random forest got registered](/post/anatomia-pipeline-mlops-part-1-en/) | [← Part 2: the last link between a price and its data didn't match](/post/anatomia-pipeline-mlops-part-2-en/) | [← Part 3: the same price for 880 rooms as for 80](/post/anatomia-pipeline-mlops-part-3-en/) | **Part 4 (current)**

On average, this project's model values the districts in its test set at $205,502. Prepare those same districts the way its API did and the average comes out at $313,737. [Part 3](/post/anatomia-pipeline-mlops-part-3-en/) measures that bug and fixes it.

If it happened in production, who would notice?

Part 3 asks whether the model that answers is the one you evaluated. Here the question is whether it still works once real requests come in.

## The API can log the clue, but nothing compares it

This project's logger for Weights & Biases (`api/app/core/wandb_logger.py`) saves a few figures from each request if you give it an API key:

```python
wandb.log({
    "prediction/count": len(predictions),
    "prediction/mean": sum(predictions) / len(predictions),
    "prediction/min": min(predictions),
    "prediction/max": max(predictions),
    "performance/response_time_ms": response_time_ms,
    "model/version": model_version,
    # ...
})
```

The bug would show up there. Across all those districts, the average prediction would be $313,737, and nothing in the repo compares it with the test set's $205,502.

For requests of up to 100 districts, the logger also saves each predicted price with two of the district's nine fields, income and housing age. That isn't enough to run the row through the model again.

## The drift check compares the dataset with itself {#drift}

**Data drift** is when the distribution of your features in production changes compared with training. The repo includes a script that calculates PSI (`scripts/monitor_drift.py`) and a weekly workflow, whose schedule doesn't run because the file isn't on the default branch. Out of the box they compare `train.parquet` with `test.parquet`, and both come from the same split of the same dataset, so that check can't find drift. The missing piece is saving the API's real requests and comparing those.

In Chapter 8 of *Designing Machine Learning Systems*, Huyen distinguishes three changes, and they don't all show up in the same place. Suppose incomes rise but a given income still goes with the same price. That's *covariate shift*, and you see it in the inputs. (The training values in these examples are real, from the 1990 census the dataset comes from; the production ones are hypothetical.)

```python
# Training data (1990 census), median_income in tens of thousands of dollars
#   mean = 3.88

# Hypothetical production data, after years of rising wages
#   mean = 5.50

# The model receives many more high-income districts than it saw in training
```

If the prices themselves go up, what moves is the distribution of what you're predicting, and it's called *label shift*:

```python
# Training data (1990 census)
#   mean median_house_value = 207,195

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

The example uses `housing_imputed.parquet`, from Step 02, and `test_raw.parquet`, from [the fix in Part 3](/post/anatomia-pipeline-mlops-part-3-en/#from-10701-to-2040-with-a-single-file). The training rows are the reference and the test rows stand in for production, with a simulated rise in income so there's something to detect:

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

Look at the second row. With a 10% increase, KS gives p = 1.2e-19, as clear a signal as you could ask for, and PSI stays at 0.03, well below its lowest threshold. With thousands of rows, KS detects differences that are real but small, and a `p < 0.05` alert would go off all the time. That's why I'd use PSI for the alert and KS to investigate.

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

The alerts can wait until each bin has enough data and people stop trying the API out with made-up districts. As a rule of thumb, turn them on when you have several weeks of real traffic, when the MAPE (the mean absolute percentage error) in production goes above the test set's 20.40%, or when the model has gone months without retraining:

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

## The 20.40% hides the inland districts {#segments}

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

That error needs splitting by segment. With the corrected pipeline from Part 3 and its test set (to load it, Python has to find that part's `features.py`):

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

The overall average, 20.40%, hides a range. In the districts less than an hour from the ocean (`<1H OCEAN`) the error is 17.94%, and inland it's 23.08%. By the bay it's almost as high, 22.10%. And look at `ISLAND`: 50.45% is alarming until you see that it's a single row. Always publish the count next to the error.

Some faults can be caught before the actual prices arrive. If the predictions hardly vary, the model may be broken or the features may be arriving wrong. An input far above the training maximum deserves a warning too. Latency, the time each request takes, calls for percentiles, because the slowest requests get lost in an average. The 99th percentile (p99) is the time that 99 of every 100 requests stay under. Half stay under the p50.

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

## The API starts even when MLflow is down {#fallback}

This part of the API does work. When it starts, the API looks for the model in several places, in order, until it finds one. This is how the `ModelLoader` in `api/app/core/model_loader.py` does it (simplified):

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

If MLflow is down at startup, the API loads the model from Google Cloud Storage (GCS), and if GCS doesn't respond, it uses the local one, as long as you've configured them. With the model already in memory, both can go down without affecting predictions. The same code also covers three environments, and only the variables change:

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

The cost looks a lot like the problem in Part 3. The three sources may hold different versions, and the API would start with an old model without complaining. That's why each response should be logged with an exact version. The `model_version` the February API logs often isn't exact. With the production setup above it's the alias, `models:/housing_price_model@production`, which can move to another version. When the model comes from GCS or from disk, it's just the file name.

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

## Save each request with its prediction from day 1

That means the row as it came in, what the model answered, and the exact version that answered. It's cheap, and without it there'll be nothing to compare. You also need a way to match that answer with the actual price, which arrives later. The rest can wait for traffic, for actual prices, or for a second person on call:

| What | Why | Cost | When |
|---|---|---|---|
| Drift on the real inputs instead of `test.parquet` | The model fails without warning | Medium | The requests, from day 1; the alerts, once there's traffic |
| Tracking the error in production | You don't know whether the model is degrading | Low | As soon as you have actual prices, with an alert if the MAPE clearly exceeds 20.40% |
| Dashboards with Grafana and Prometheus | Easier debugging | Medium | When more than one person is on call |
| Circuit breaker | Little impact: the model is loaded once | Low | If you query MLflow while serving |

`/health/deep`, the timeouts, and the retries come right after [the tests](/post/anatomia-pipeline-mlops-part-3-en/#testing). When PSI goes above 0.2, investigate first and retrain later.

## Watching the inputs would have missed this bug too

Put real requests in the place of `test.parquet`, and a drift check on the inputs still wouldn't see the bug in Part 3. The districts reached the API intact and were spoiled inside it. With those same 4,128 districts, the PSI for income stays at 0.003, as if nothing had happened, while the average price goes from $205,502 to $313,737. What gave it away was the answer. The logger could already save that figure, and nothing compared it.

With each row saved next to its prediction, the two cases can be told apart. The day the average moves, you run those rows through the pipeline you evaluated. If the predictions match, the change came from outside: other districts, or the same columns in other units. If they don't, the API isn't serving what you evaluated, which is what happened here.

Two things are still open. The 0.2 threshold has only been tried on a simulated rise in income, and with a 10% rise it said nothing. And on December 29, 2026, the API still wasn't storing its requests, and the check was still comparing the same two files. The question at the beginning was who would notice. For now, not the drift check.

## References and resources

- Huyen, C. (2022). *Designing Machine Learning Systems*. O'Reilly. Chapter 8 deals with drift and monitoring.
- Lakshmanan, V., Robinson, S., & Munn, M. (2020). *Machine Learning Design Patterns*. O'Reilly. This is where the *Cascade* pattern comes from.
- [Evidently AI](https://evidentlyai.com/) for the drift report, [Weights & Biases](https://wandb.ai/) for what the API logged, and [MLflow](https://mlflow.org/) for the registry.
- The code as of February 2026: [`wandb_logger.py`](https://github.com/carlosjimenez88M/mlops-hand-on-ML-and-pytorch/blob/22f75b5aa8745f2413b020ab8452cf6977b1623a/cap2-end_to_end/api/app/core/wandb_logger.py), [`monitor_drift.py`](https://github.com/carlosjimenez88M/mlops-hand-on-ML-and-pytorch/blob/22f75b5aa8745f2413b020ab8452cf6977b1623a/cap2-end_to_end/scripts/monitor_drift.py) and [its workflow](https://github.com/carlosjimenez88M/mlops-hand-on-ML-and-pytorch/blob/22f75b5aa8745f2413b020ab8452cf6977b1623a/.github/workflows/mlops-model-monitoring.yml), and [`model_loader.py`](https://github.com/carlosjimenez88M/mlops-hand-on-ML-and-pytorch/blob/22f75b5aa8745f2413b020ab8452cf6977b1623a/cap2-end_to_end/api/app/core/model_loader.py).

---

**[← Part 3: the same price for 880 rooms as for 80](/post/anatomia-pipeline-mlops-part-3-en/)** | **[Part 1: gradient boosting won and a random forest got registered](/post/anatomia-pipeline-mlops-part-1-en/)**

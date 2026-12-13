# Architecture

> The bundled model is trained on **SYNTHETIC DEMO DATA**. Nothing here is a statement about the real
> Astana housing market until the pipeline is run on real data.

## Overview

```mermaid
flowchart LR
    subgraph Offline["Offline: training"]
        CSV[("CSV<br/>documented schema")] --> VAL["validation.py<br/>types, ranges, categories,<br/>duplicates, missing"]
        VAL --> CLEAN["preprocessing.py<br/>drop bad rows, cast types"]
        CLEAN --> SPLIT["80/20 split<br/>seed 42"]
        SPLIT --> CV["5-fold CV:<br/>Ridge, RandomForest, LightGBM"]
        CV --> BEST["select best by CV MAE"]
        SPLIT --> Q["LightGBM quantile models<br/>0.1 and 0.9"]
        BEST --> ART
        Q --> ART[("models/<br/>model.joblib, q10, q90,<br/>model_card.json,<br/>district_stats.json")]
        BEST --> REP[("reports/<br/>metrics.json, md, figures")]
    end
    subgraph Online["Online: serving"]
        ART --> LOAD["PricePredictor.load()<br/>once at startup"]
        LOAD --> API["FastAPI<br/>/predict /health /model-info<br/>/districts /stats/districts"]
        API --> UI["Static UI at /<br/>vanilla JS + Chart.js"]
        USER(("User")) --> UI
        CLIENT(("API client")) --> API
    end
```

## Components

| Module | Responsibility |
|---|---|
| `config.py` | Single source of truth: schema, allowed values, ranges, seeds, provenance labels |
| `data/validation.py` | Schema validation and a readable report (also a CLI) |
| `data/loading.py`, `data/preprocessing.py` | Load, drop invalid rows/duplicates, build the sklearn `Pipeline` |
| `features.py` | Engineered features, embedded in the pipeline so training and serving cannot drift |
| `train.py` | End-to-end training CLI, writes all artifacts and reports |
| `evaluate.py` | Metrics on the KZT scale, CV, plots |
| `predict.py` | Loads artifacts, returns point estimate and 80% interval |
| `schemas.py` | Pydantic v2 request/response models with examples |
| `api/main.py` | FastAPI app factory, error envelope, logging, CORS, static UI |
| `api/static/*` | Russian single-page UI (HTML, CSS variables, vanilla JS) |

## Request flow for `POST /predict`

1. Pydantic validates ranges, categories and cross-field rules (`floor <= floors_total`,
   kitchen smaller than the apartment). Failures become `422` with `{"error": {...}}`.
2. The validated payload becomes a one-row DataFrame with the raw feature columns.
3. The saved pipeline adds engineered features, one-hot encodes categoricals and predicts `log(price)`.
4. Two quantile pipelines predict the 10th and 90th percentile; all three are converted with `exp()`.
5. The interval is clamped so `low <= estimate <= high`, values are rounded to 1000 KZT,
   and the response includes `model_version` and `data_source_label`.

## Key design decisions

* **One pipeline object holds everything.** Feature engineering + `ColumnTransformer` + model are one
  scikit-learn `Pipeline`, so the API passes raw fields and gets exactly the training-time preprocessing.
* **`log(price)` target.** Prices are right-skewed; log-space training optimises relative error.
  Metrics are always computed after `exp()`, on the KZT scale.
* **Selection by cross-validation, not by the test set.** The test set is only used for the final report.
  The saved model is trained on the 80% training split, so the reported test metrics describe
  exactly the artifact that is served.
* **Prediction intervals via quantile regression.** Two shallow, regularised LightGBM quantile models.
  Deeper ones were tried and gave about 60% coverage for a nominal 80%; the shipped ones reach about 81%
  on the (synthetic) test set. Coverage is stored in the model card.
* **Fail fast on missing model.** `create_app()` loads artifacts in the lifespan hook; a missing model
  stops startup with the exact command to train one.
* **Provenance is data, not decoration.** The label `SYNTHETIC DEMO DATA` is stored in the model card
  and flows to `/model-info`, `/predict`, the UI banner/footer, the reports and the training logs.
* **Docker bakes the model in.** The builder stage trains on the bundled sample, so the image is
  self-contained. Mount `models/` as a volume to serve your own artifacts instead.
* **No frontend build.** Static files served by FastAPI keep deployment to a single process.

## Not in scope (yet)

Authentication, rate limiting, a model registry, drift monitoring, batch prediction endpoint,
database storage, horizontal scaling. See the roadmap in the root README.

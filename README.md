# Astana Price Estimator

[![CI](https://github.com/yamuratoj-prog/astana-apartment-price/actions/workflows/ci.yml/badge.svg)](https://github.com/yamuratoj-prog/astana-apartment-price/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![Data](https://img.shields.io/badge/data-synthetic%20demo-orange)


A web service that estimates the price of an apartment in Astana, Kazakhstan. You enter the district,
area, floor, year built and a few other details, and get a price in tenge plus a range in which the real
price most likely falls.

I built it as a complete small ML project: data schema and validation, model training and comparison,
a REST API, a Russian-language web page, Docker and CI.

![Light theme](docs/screenshots/ui-light.png)

> **The data is synthetic.** The CSV in this repo and the model trained on it are generated, not collected
> from real listings. All metrics below are **not real-world performance**. The label `SYNTHETIC DEMO DATA`
> is shown in the UI, returned by the API and written into every report, so it cannot be missed. See
> [Using real data](#using-real-data) to swap it out.

## Contents

[Quick start](#quick-start) · [What it does](#what-it-does) · [API](#api) · [How it works](#how-it-works) ·
[Results](#results) · [Using real data](#using-real-data) · [Development](#development) ·
[Project structure](#project-structure) · [Design decisions](#design-decisions) ·
[Limitations](#limitations) · [Roadmap](#roadmap) · [Troubleshooting](#troubleshooting) ·
[Talking about it in an interview](#talking-about-it-in-an-interview)

## Quick start

You need Python 3.11 or newer. The first run downloads the dependencies (1-3 minutes).

### Windows (PowerShell or Explorer)

The easiest way: **double-click `run.bat`**. Or from PowerShell, in the project folder:

```powershell
.\run.ps1
```

The script creates `.venv`, installs the dependencies, generates the data, trains the model if there is none
and opens <http://localhost:8000> in your browser. Press `Ctrl+C` to stop it. Use `.\run.ps1 -Retrain`
to train again.

If PowerShell says that running scripts is disabled, use `run.bat`, or:

```powershell
powershell -ExecutionPolicy Bypass -File .\run.ps1
```

Prefer to run the steps yourself? They are plain commands (no `make`, no `&&`):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:PYTHONPATH = "src"
python scripts\generate_synthetic_data.py
python -m astana_price.train --data data\sample\apartments_synthetic.csv
uvicorn astana_price.api.main:app --port 8000
```

### macOS / Linux

```bash
./run.sh              # same as run.ps1; ./run.sh --retrain to train again
```

or, if you have `make`: `make install data train run`.

### Docker

```bash
docker compose up --build
```

The image trains the model while it is being built, so the container is ready as soon as it starts.
Then open <http://localhost:8000>. Interactive API docs are at <http://localhost:8000/docs>.

## What it does

* Estimates the price from 10 inputs and shows the result as a number, a price per m², a range bar
  (low / estimate / high) and a chart that compares your apartment with the district averages.
* The range is an 80% prediction interval: about 8 out of 10 real prices should fall inside it.
* Russian interface, light and dark theme (follows the system, with a manual toggle), works on a phone,
  validates the form while you type, keyboard friendly.
* The same model is available through a REST API, with strict validation and the same error format everywhere.

## API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/predict` | Estimate a price |
| `GET` | `/health` | Is the service up, which model is loaded |
| `GET` | `/model-info` | Model card: training date, data source, metrics, features, library versions |
| `GET` | `/districts` | Allowed districts, building types and conditions with Russian labels |
| `GET` | `/stats/districts` | Average price per m² by district (from the training data) |
| `GET` | `/docs` | Swagger UI |

Request fields: `district` (`Алматы`, `Есиль`, `Сарыарка`, `Байконур`, `Нура`), `total_area_m2` (15-400),
`kitchen_area_m2` (3-100, smaller than the total area), `rooms` (1-10), `floor` (not above `floors_total`),
`floors_total`, `year_built` (1950 to current year + 3), `building_type` (`panel`, `brick`, `monolith`),
`condition` (`needs_repair`, `standard`, `renovated`, `designer`), `has_parking` (true/false).

**PowerShell** (`curl` in Windows PowerShell is an alias of `Invoke-WebRequest`, so use `Invoke-RestMethod`):

```powershell
$body = @{
    district = "Есиль"; total_area_m2 = 78.5; kitchen_area_m2 = 14; rooms = 3
    floor = 7; floors_total = 16; year_built = 2020
    building_type = "monolith"; condition = "renovated"; has_parking = $true
} | ConvertTo-Json

# Send the body as UTF-8 bytes, otherwise Windows PowerShell 5.1 mangles the Cyrillic district name
Invoke-RestMethod -Uri http://localhost:8000/predict -Method Post `
    -ContentType "application/json; charset=utf-8" `
    -Body ([System.Text.Encoding]::UTF8.GetBytes($body))

Invoke-RestMethod http://localhost:8000/health
Invoke-RestMethod http://localhost:8000/model-info
```

**curl** (macOS, Linux, Git Bash, or `curl.exe` on Windows):

```bash
curl -s -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{
  "district": "Есиль", "total_area_m2": 78.5, "kitchen_area_m2": 14, "rooms": 3,
  "floor": 7, "floors_total": 16, "year_built": 2020,
  "building_type": "monolith", "condition": "renovated", "has_parking": true
}'
```

Response:

```json
{
  "price_kzt": 106747000,
  "price_low_kzt": 69896000,
  "price_high_kzt": 126279000,
  "price_per_m2_kzt": 1360000,
  "model_version": "lightgbm-20261209-4fc8689b",
  "data_source_label": "SYNTHETIC DEMO DATA"
}
```

Errors always look like this (HTTP 422 for bad input):

```json
{"error": {"code": "validation_error", "message": "Request validation failed",
           "details": [{"field": "floor", "message": "floor must not exceed floors_total"}]}}
```

## How it works

```mermaid
flowchart LR
    CSV[("CSV with a documented schema")] --> V["Validation"]
    V --> T["Training: Ridge, RandomForest, LightGBM<br/>+ two quantile models"]
    T --> A[("models/ and reports/")]
    A --> P["FastAPI"]
    P --> U["Web UI"]
    P --> C["curl / other clients"]
```

1. **Data.** Any CSV with the 11 columns from [`data/README.md`](data/README.md). `validation.py` checks types, ranges,
   allowed values, missing values and duplicates and prints a readable report.
2. **Features.** Besides the raw columns the model gets `floor_ratio`, `is_first_floor`, `is_last_floor`,
   `building_age`, `kitchen_ratio` and `area_per_room`.
3. **Model.** The target is `log(price)`. Ridge, RandomForest and LightGBM are compared with 5-fold
   cross-validation; the one with the lowest CV error is saved, and the test set is touched only once at the end.
   Everything (feature engineering, encoding, model) is one scikit-learn `Pipeline`, so the API passes raw
   fields and training and serving can't drift apart.
4. **Interval.** Two extra LightGBM models predict the 10th and 90th percentile.
5. **Serving.** FastAPI loads the model once at startup. If the files are missing it stops and prints the exact
   command to train one.

More in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) and [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md).

## Results

**SYNTHETIC DEMO DATA, not real-world performance.** 5000 generated rows, 80/20 split (seed 42),
CV is 5-fold on the training part. The full table is in `reports/model_comparison.md`.

| Model | CV MAE (KZT) | Test MAE (KZT) | Test MAPE | Test RMSE (KZT) | Test R² |
|---|---:|---:|---:|---:|---:|
| Ridge (baseline) | 4,365,254 | 4,276,982 | 7.84% | 6,543,403 | 0.930 |
| RandomForest | 4,947,290 | 4,948,077 | 9.16% | 7,078,216 | 0.918 |
| **LightGBM (selected)** | **3,759,761** | **3,702,078** | **6.80%** | **5,560,107** | **0.949** |

The 80% interval contained 81.2% of the test apartments. My first version of the quantile models was
too confident (about 61% coverage), so I made them shallower and more regularised.

The numbers look good because the synthetic prices follow a handful of simple rules plus noise, which models
learn easily. Real listings are messier, so expect a larger error. Plots (predicted vs actual, residuals,
feature importance, error by district) are in `reports/figures/`.

## Using real data

1. Put your CSV in `data/raw/` with exactly the columns from [`data/README.md`](data/README.md).
   `scripts/collect_listings_template.py` helps to map your own export to that schema. It does **not** scrape
   any site. If you collect data from a website, you are responsible for its terms of use and `robots.txt`,
   for rate limiting, and for not storing personal data.
2. Check it:

   ```powershell
   python -m astana_price.data.validation data\raw\listings.csv
   ```
3. Train with a label that says where the data came from (the SYNTHETIC warnings disappear on their own):

   ```powershell
   python -m astana_price.train --data data\raw\listings.csv --data-label "Listings 2026-01, own export"
   ```
4. Restart the server (`.\run.ps1`) or rebuild the Docker image, then look at `reports/model_comparison.md`.

## Development

Install the dev tools once: `pip install -r requirements-dev.txt`.

| Task | Windows PowerShell | With make (Linux/macOS) |
|---|---|---|
| Tests with coverage | `$env:PYTHONPATH="src"; python -m pytest` | `make test` |
| Lint and format check | `ruff check .` then `ruff format --check .` | `make lint` |
| Fix formatting | `ruff check . --fix; ruff format .` | `make format` |
| Generate data | `python scripts\generate_synthetic_data.py` | `make data` |
| Train | `python -m astana_price.train` | `make train` |
| Run the server | `uvicorn astana_price.api.main:app --reload` | `make run` |

The test suite has 85 tests and about 99% coverage of `src/` (the build fails below 80%). CI runs lint, tests and
a Docker build. Settings come from environment variables with the `APS_` prefix; see `.env.example`.

## Project structure

```
astana-price-estimator/
├── run.bat  run.ps1  run.sh      # one-click start
├── src/astana_price/
│   ├── config.py                 # schema, allowed values, ranges, seeds
│   ├── data/                     # loading, validation, preprocessing
│   ├── features.py               # feature engineering (part of the pipeline)
│   ├── train.py                  # python -m astana_price.train
│   ├── evaluate.py               # metrics, cross-validation, plots
│   ├── predict.py                # point estimate + interval
│   ├── schemas.py                # API request/response models
│   ├── settings.py  stats.py
│   └── api/                      # main.py and static/ (index.html, styles.css, app.js)
├── scripts/                      # synthetic data generator, listings template
├── data/                         # schema docs + sample CSV
├── models/  reports/             # generated artifacts, metrics and figures
├── notebooks/01_eda.ipynb
├── tests/  docs/
├── Dockerfile  docker-compose.yml  Makefile  pyproject.toml
└── requirements.txt  requirements-dev.txt  .env.example
```

## Design decisions

* **One pipeline object** for features, encoding and model. The API sends raw fields; there is no second copy
  of the preprocessing to keep in sync.
* **`log(price)` as the target**, but every metric is computed in tenge. Prices are right-skewed, and the
  log makes the model care about relative error.
* **Model selection by cross-validation**, not by the test set.
* **Shallow quantile models** for the interval; deeper ones were overconfident.
* **The model is baked into the Docker image** so the container is self-contained. To serve your own
  artifacts, mount `models/` as a volume instead.
* **No frontend build step.** Plain HTML, CSS and JS served by FastAPI; Chart.js comes from a CDN.

## Limitations

* The data is synthetic, so nothing here says how accurate the model is on the real market.
* No time dimension. Prices drift, so real data needs a date and a time-based validation split.
* Real scraped data is usually asking prices, which are higher than sale prices.
* Location is only the district. No coordinates, no distance to anything.
* The interval coverage has to be checked again on real data.
* Saved models need the same scikit-learn and LightGBM versions (they are listed in `model_card.json`).
* No authentication or rate limiting.
* I developed and tested everything on Python 3.12 on Linux. CI and the Docker image use Python 3.11; the
  Dockerfile and the GitHub Actions workflow were written carefully but I did not get to run them myself.
  The same goes for `run.ps1` on a real Windows machine.

## Roadmap

- Real, dated data and a time-based split
- Location features (coordinates, distance to the centre, transport)
- Conformal prediction for better calibrated intervals
- Batch endpoint, API keys, rate limiting
- Public deployment with HTTPS
- Monitoring, drift checks, scheduled retraining; MLflow for model versions

## Troubleshooting

| Problem | Fix |
|---|---|
| `running scripts is disabled on this system` | Use `run.bat`, or `powershell -ExecutionPolicy Bypass -File .\run.ps1` |
| `make` is not recognized (Windows) | Not needed: use `run.ps1` or the PowerShell commands above |
| `&&` is not a valid statement separator | Windows PowerShell 5.1 has no `&&`; run the commands one per line, or use `;` |
| `source` is not recognized | That is bash. In PowerShell activate with `.\.venv\Scripts\Activate.ps1` |
| `Python was not found` | Install Python 3.11+ from python.org and tick "Add python.exe to PATH" |
| `ModuleNotFoundError: astana_price` | Set `$env:PYTHONPATH = "src"` (PowerShell) or run via `run.ps1` |
| Port 8000 is busy | `.\run.ps1 -Port 8001`, or `uvicorn ... --port 8001` |
| Garbled Cyrillic in the console | `$env:PYTHONUTF8 = "1"` (already set by `run.ps1`) |
| `Model artifacts missing` at startup | Train first: `python -m astana_price.train` |
| Chart is empty | Chart.js loads from a CDN; check your internet connection |

## Talking about it in an interview

* **Problem.** Estimate an apartment's price from basic characteristics and give a range, not just one number,
  because a single number without any uncertainty is misleading.
* **Data.** A documented CSV schema with a strict validator, so real data can be dropped in later. For the demo I
  generated synthetic data with believable price logic and labelled it everywhere to avoid passing it off as real.
* **Model.** I compared Ridge, RandomForest and LightGBM with 5-fold CV on `log(price)`. LightGBM won and handles
  categorical and interacting features well. Two quantile models give the 80% interval, and I checked its
  coverage after the first version turned out to be too narrow.
* **Serving.** FastAPI with Pydantic validation, the sklearn pipeline loaded once at startup, one error format,
  a framework-free UI, a multi-stage Docker image with a non-root user, CI with lint, tests and an image build.
* **Next steps.** Real dated data with a time split, location features, conformal intervals, monitoring, and a
  public deployment.


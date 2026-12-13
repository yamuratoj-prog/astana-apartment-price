# Model card: Astana Price Estimator

> ## SYNTHETIC DEMO DATA
> The model described here was trained on artificially generated data. All numbers below are
> **not real-world performance**. They show that the pipeline works, not how accurate it is on the
> real market. Retrain on real data and regenerate this card from `models/model_card.json`.

## Summary

| | |
|---|---|
| Task | Regression: total price of an apartment in Astana, KZT |
| Target | `log(price_kzt)`, converted back with `exp()` |
| Selected model | LightGBM regressor inside a scikit-learn `Pipeline` (selected by 5-fold CV MAE) |
| Interval | 80% prediction interval from LightGBM quantile models (0.1, 0.9) |
| Training data | `data/sample/apartments_synthetic.csv`, 5000 rows, seed 42 (**synthetic**) |
| Split | 80% train / 20% test, `random_state=42` |
| Libraries | Python 3.12 (trained locally; the Docker image uses 3.11), scikit-learn 1.5.2, LightGBM 4.5.0, pandas 2.2.3 |

## Intended use

* Demonstration and portfolio use; a template for a price-estimation service.
* After retraining on real, representative data: a rough, non-binding estimate for a single apartment.

## Out of scope

* Not a certified valuation, and not for mortgage, tax or legal decisions.
* Not for apartments outside Astana, or outside the documented ranges (area 15-400 m², built 1950 onwards).
* Not trained on or evaluated for commercial property, houses, or new-build pre-sales.

## Features

Raw: `district`, `total_area_m2`, `kitchen_area_m2`, `rooms`, `floor`, `floors_total`, `year_built`,
`building_type`, `condition`, `has_parking`.
Engineered: `floor_ratio`, `is_first_floor`, `is_last_floor`, `building_age`, `kitchen_ratio`, `area_per_room`.
`building_age` uses a reference year fixed at training time and stored in the model card.

## Results (SYNTHETIC DEMO DATA)

Metrics on the KZT scale. CV = 5-fold on the training split; test = 1000 held-out rows.

| Model | CV MAE (KZT) | Test MAE (KZT) | Test MAPE | Test RMSE (KZT) | Test R² |
|---|---:|---:|---:|---:|---:|
| Ridge (baseline) | 4,365,254 | 4,276,982 | 7.84% | 6,543,403 | 0.930 |
| RandomForest | 4,947,290 | 4,948,077 | 9.16% | 7,078,216 | 0.918 |
| **LightGBM (selected)** | **3,759,761** | **3,702,078** | **6.80%** | **5,560,107** | **0.949** |

Prediction interval: nominal coverage 80%, empirical 81.2% on the test set, mean width about 17.9M KZT.

Why these numbers are optimistic: the synthetic prices are generated from a few multiplicative rules plus
about 7% log-normal noise. A model can recover such rules almost perfectly. Real listings have hidden
factors (exact location, view, seller urgency, photos) that these 10 columns cannot capture, so expect
considerably worse error on real data.

## Limitations and risks

* **Synthetic training data**: no real-world validity claim at all.
* **No time dimension**: prices drift; a model must be retrained regularly and the data should carry a date.
* **Asking vs sold prices**: real scraped data usually contains asking prices, which are biased upwards.
* **Coarse location**: only 5 districts, no coordinates, no distance to the centre, schools or transport.
* **Tree models do not extrapolate**: very large or very unusual apartments get conservative estimates.
* **Interval calibration is dataset-specific**: coverage must be re-checked on real data.
* **Pickle compatibility**: artifacts must be loaded with the same scikit-learn/LightGBM versions
  (recorded in `model_card.json`).
* **Fairness**: the model uses no personal attributes, but district-level price differences may mirror
  socio-economic segregation; do not use outputs to make decisions about people.

## Maintenance

Retrain with `python -m astana_price.train --data <your.csv> --data-label "<provenance>"`.
`reports/metrics.json` and `models/model_card.json` are regenerated automatically.

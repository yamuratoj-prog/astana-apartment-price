> **SYNTHETIC DEMO DATA: the model was trained on artificially generated data. Metrics and prices are NOT real-world performance until it is trained on real data.**

# Model comparison

Data source: **SYNTHETIC DEMO DATA** | rows: 5000 (train 4000 / test 1000) | 5-fold CV on the training split.

| Model | CV MAE (KZT) | CV MAPE (%) | Test MAE (KZT) | Test MAPE (%) | Test RMSE (KZT) | Test R2 |
|---|---:|---:|---:|---:|---:|---:|
| Ridge | 4,365,254 +- 146,220 | 7.87 | 4,276,982 | 7.84 | 6,543,403 | 0.930 |
| RandomForest | 4,947,290 +- 132,628 | 9.10 | 4,948,077 | 9.16 | 7,078,216 | 0.918 |
| LightGBM (selected) | 3,759,761 +- 114,357 | 6.88 | 3,702,078 | 6.80 | 5,560,107 | 0.949 |

Selection criterion: lowest cross-validated MAE (KZT). Selected: **LightGBM**.

Prediction interval (LightGBM quantiles 0.1/0.9): nominal coverage 80%, empirical coverage on the test set 81.2%, mean width 17,908,072 KZT.

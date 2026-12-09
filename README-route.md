# NYC Taxi ML MVP

Estimate taxi trip duration from pickup zone, destination zone and departure hour. Explore long-trip alerts and pickup activity clusters.

[Live demo](https://nyc-taxi-mvp-tjky5anhrmef8ar7t3kft3.streamlit.app/)

## Current duration estimator

The app uses historical median duration by route and pickup hour. Groups require at least 30 training trips. When a group has insufficient data, prediction falls back to the route median and then the global training median (13 minutes). The app displays the lookup level used.

The destination selected by the user is treated as the intended drop-off zone. During evaluation, the recorded destination is used as its proxy.

### Data and evaluation

Source is NYC TLC Yellow Taxi trip data. Retain pickup and destination zone IDs 1–263 and durations 1–180 minutes. Training and validation trips must finish before their split boundary.

| Split | Period | Retained trips |
|---|---|---:|
| Training | April 1–20, 2024 | 2,394,460 |
| Validation | April 21–25, 2024 | 514,936 |
| Final test | May 1–31, 2024 | 3,640,898 |

All route statistics are computed from training data only. May test trips must finish before June 1.

| Duration method | Full April validation MAE | Full May test MAE |
|---|---:|---:|
| Global training median | 8.537 min | 9.318 min |
| Route median with fallback | 4.841 min | 5.442 min |
| Route-and-hour median with fallback | 4.603 min | 5.088 min |

The selected method reduces May test MAE by about 45.4% relative to the global median. On May data, route coverage is 95.9% and route-and-hour coverage is 72.0%. Errors include trips using fallback predictions.

On a shared 20,000-trip validation sample, route-and-hour lookup achieved MAE 4.548 minutes, route lookup 4.790, Ridge 6.699 and Random Forest 6.813. Lookup statistics used all training trips, while these two learned models used 100,000 training trips.

## Earlier pickup-only regression experiment

Ridge and Random Forest were trained using pickup zone, hour and weekday. Ridge was selected on validation MAE. This experiment used 50,000 training trips and 20,000 trips each for validation and test.

| Model | April validation MAE | April test MAE |
|---|---:|---:|
| Global median | 8.645 min | 8.442 min |
| Ridge | 7.525 min | 7.396 min |
| Random Forest | 7.699 min | — |

These results use a different evaluation dataset from the May route experiment.

## Long-trip classification

Logistic Regression uses pickup zone, hour and weekday to estimate whether duration exceeds 30 minutes. The alert threshold of 0.29 was selected by validation F1. Destination is used by the duration estimator; the alert currently uses pickup information and time.

| April test metric, 20,000 trips | Value |
|---|---:|
| Baseline average precision | 0.113 |
| Model average precision | 0.536 |
| Precision | 0.622 |
| Recall | 0.506 |
| F1 | 0.558 |

| Actual outcome | No alert | Alert |
|---|---:|---:|
| Duration ≤ 30 minutes | 17,048 | 695 |
| Duration > 30 minutes | 1,115 | 1,142 |

## Zone clustering

Six features describe each zone's pickup shares across four-hour windows. StandardScaler and K-means are fitted on April 1–20 profiles. Zones need 500 training trips or 125 validation trips. The local script uses PyArrow batches and pandas for aggregation.

Training silhouette selected 3 clusters from k=2 through k=6, with silhouette 0.352. Of 92 zones matched in April 21–25 validation, 84 (91.3%) retained their cluster. Weekday composition differs between the two periods.

| Cluster | Zones | Highest average pickup share |
|---|---:|---|
| 0 | 18 | 20:00–24:00, 31.9% |
| 1 | 29 | 08:00–12:00, 25.9% |
| 2 | 54 | 16:00–20:00, 26.9% |

## Run locally

The local app was checked with Python 3.12. The original supervised models were exported from Python 3.13.18. Keep the pinned package versions when loading the artifacts; the cloud deployment instructions use Python 3.13.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local URL printed by Streamlit.

## Reproduce and inspect

- `nyc_taxi_ml.ipynb` contains the original PySpark preparation, regression and classification experiments.
- The route upgrade was run in a separate Colab notebook. Add its export as `nyc_taxi_route_ml.ipynb` to reproduce route statistics and the May test. The currently checked local notebook does not include those cells.
- Run `train_clustering.py` with the app dependencies plus `pyarrow` to regenerate clustering artifacts. It downloads the April source data into `data/raw`.
- `route_medians.csv`, `route_hour_medians.csv`, `route_settings.json` and `route_metrics.json` supply the route estimator and evaluation summary.

## Validation performed locally

- Reproduced direct model predictions through Streamlit for weekday conversion and both classification branches.
- Checked all three duration lookup levels through the Streamlit interface.
- Checked lookup key uniqueness and finite median values.
- Reloaded K-means and reproduced all 101 training-zone labels.
- Checked cluster filters return 18, 29 and 54 zones.

## Limitations

The estimator describes historical patterns and uses hour-level time resolution. It omits live traffic, weather and exact street addresses. Pickup-only alerts can differ from route-based duration estimates. Classification recall is about 50.6% on its April test sample. Further tuning based on the May results requires another holdout for final evaluation.

[NYC TLC dataset and data dictionaries](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page)

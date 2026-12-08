# NYC Taxi ML MVP

A deployed machine learning demo for estimating NYC yellow taxi trip
duration, flagging trips likely to exceed 30 minutes, and exploring
pickup activity patterns across taxi zones.

[Open the live demo](https://nyc-taxi-mvp-tjky5anhrmef8ar7t3kft3.streamlit.app/)

## Features

- Estimate trip duration using Ridge regression.
- Estimate the probability of a trip lasting more than 30 minutes
  using Logistic Regression.
- Display an alert using a threshold selected on validation data.
- Explore taxi-zone activity groups created with K-means.

The prediction inputs are pickup zone, pickup hour, and day of week.
Dates and times are interpreted as New York local time.

## Data and processing

The project uses NYC TLC Yellow Taxi data for April 2024.

- Original dataset contains 3,514,289 trips.
- Initial cleaning retains 3,460,797 trips.
- Trips must start in April 2024, last between 1 and 180 minutes,
  and have a pickup zone ID between 1 and 263.
- Trips crossing a split boundary are excluded from that split.

The chronological split is:

| Split | Pickup dates |
|---|---|
| Training | April 1–20, 2024 |
| Validation | April 21–25, 2024 |
| Test | April 26–30, 2024 |

The notebook uses PySpark for data processing and feature creation.
Supervised models use samples of 50,000 training trips,
20,000 validation trips, and 20,000 test trips.

Pickup zone, hour, and weekday are one-hot encoded.
Drop-off time is used to calculate the duration target.

[NYC TLC data source](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page)

## Regression results

MAE is measured in minutes.

| Model | Validation MAE | Test MAE |
|---|---:|---:|
| Training-median baseline | 8.645 | 8.442 |
| Ridge | 7.525 | 7.396 |
| Random Forest | 7.699 | — |

Ridge was selected using validation MAE.
On the test sample, it reduced MAE by approximately 12.4%
relative to the median baseline.

## Classification results

The positive label is a trip duration greater than 30 minutes.
The alert threshold is 0.29, selected by validation F1.

| Test metric | Value |
|---|---:|
| Positive-class prevalence | 11.285% |
| Baseline average precision | 0.113 |
| Logistic Regression average precision | 0.536 |
| Precision | 0.622 |
| Recall | 0.506 |
| F1 | 0.558 |

Test confusion matrix:

| Actual outcome | No alert | Alert |
|---|---:|---:|
| Duration ≤ 30 minutes | 17,048 | 695 |
| Duration > 30 minutes | 1,115 | 1,142 |

Duration estimates and long-trip probabilities come from separate models.

## Clustering results

The clustering script reads Parquet in PyArrow batches,
aggregates zone profiles with pandas, and runs scikit-learn K-means.

Each zone is represented by six pickup shares covering four-hour windows.
StandardScaler is fitted on training-zone profiles.

Zones require at least 500 training trips or 125 validation trips.
Values of k from 2 to 6 were compared using training silhouette.

- Selected clusters: 3
- Training zones: 101
- Silhouette score: 0.352
- Validation zones matched to training zones: 92
- Zones retaining their cluster assignment: 84 of 92, or 91.3%

| Cluster | Zones | Highest average pickup share |
|---|---:|---|
| 0 | 18 | 20:00–24:00, 31.9% |
| 1 | 29 | 08:00–12:00, 25.9% |
| 2 | 54 | 16:00–20:00, 26.9% |

Cluster profiles give each zone equal weight.
Training and validation cover different weekday compositions,
which can affect assignment stability.

## Run the app locally

Use Python 3.13 and install the pinned dependencies.

```bash
python -m venv .venv
```

On Windows PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## Reproduce the experiments

1. Open `nyc_taxi_ml.ipynb` in Google Colab.
2. Run the final data preparation and modeling cells in order.
3. Review the time splits, baseline comparisons, and test metrics.
4. Export the supervised model artifacts.

To reproduce clustering in the local virtual environment:

```powershell
.\.venv\Scripts\python.exe -m pip install pyarrow
.\.venv\Scripts\python.exe train_clustering.py
```

The clustering script downloads the source data into `data/raw`
and generates the clustering model, CSV summaries, metrics, and report.

## Validation performed

- Saved and reloaded the supervised model pipelines.
- Compared local Streamlit outputs with direct model predictions.
- Checked weekday conversion for Sunday, Monday, and Saturday.
- Tested both alert and below-threshold classification cases.
- Reloaded the clustering model and reproduced all 101 zone assignments.
- Checked the three cluster filters against 18, 29, and 54 zones.

## Limitations

- Evaluation covers April 2024 and a sample of held-out trips.
- Duration estimates use pickup information and omit destination,
  live traffic, and weather.
- The initial cleaning scope excludes trips outside 1–180 minutes.
- Classification test recall is approximately 50.6%.
- Clustering describes historical pickup patterns.
- Further model changes require a fresh holdout for final evaluation.

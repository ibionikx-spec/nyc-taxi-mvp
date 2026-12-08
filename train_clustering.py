"""Build taxi-zone activity clusters from April 2024 TLC data."""

import json
from pathlib import Path
from urllib.request import urlretrieve

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
FEATURES = [f"share_{hour:02d}_{hour + 4:02d}" for hour in range(0, 24, 4)]
SOURCE = "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-04.parquet"


def build_profiles():
    data_dir = ROOT / "data" / "raw"
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / "yellow_tripdata_2024-04.parquet"
    if not path.exists():
        partial = path.with_suffix(".parquet.part")
        urlretrieve(SOURCE, partial)
        partial.replace(path)

    counts = {name: np.zeros((264, 6), dtype=np.int64) for name in ("train", "valid")}
    periods = {
        "train": (pd.Timestamp("2024-04-01"), pd.Timestamp("2024-04-21")),
        "valid": (pd.Timestamp("2024-04-21"), pd.Timestamp("2024-04-26")),
    }
    columns = ["tpep_pickup_datetime", "tpep_dropoff_datetime", "PULocationID"]
    for batch in pq.ParquetFile(path).iter_batches(batch_size=100000, columns=columns):
        frame = batch.to_pandas()
        pickup = frame[columns[0]]
        dropoff = frame[columns[1]]
        duration = (dropoff - pickup).dt.total_seconds() / 60
        eligible = duration.between(1, 180) & frame[columns[2]].between(1, 263)
        for name, (start, end) in periods.items():
            selected = eligible & pickup.ge(start) & pickup.lt(end) & dropoff.lt(end)
            zones = frame.loc[selected, columns[2]].astype(int).to_numpy()
            bins = (pickup.loc[selected].dt.hour // 4).to_numpy()
            np.add.at(counts[name], (zones, bins), 1)

    profiles = {}
    for name, minimum in [("train", 500), ("valid", 125)]:
        totals = counts[name].sum(axis=1)
        eligible = totals >= minimum
        profile = pd.DataFrame(counts[name][eligible] / totals[eligible, None], columns=FEATURES)
        profile.insert(0, "zone", np.flatnonzero(eligible))
        profile["trip_count"] = totals[eligible]
        assert np.allclose(profile[FEATURES].sum(axis=1), 1)
        profiles[name] = profile
    return profiles


def main():
    profiles = build_profiles()
    train, valid = profiles["train"], profiles["valid"]
    scaler = StandardScaler()
    vectors = scaler.fit_transform(train[FEATURES])
    models, scores = {}, []
    for k in range(2, min(7, len(train))):
        model = KMeans(n_clusters=k, n_init=20, random_state=42)
        labels = model.fit_predict(vectors)
        models[k] = model
        scores.append({"k": k, "silhouette": silhouette_score(vectors, labels),
                       "smallest_cluster": int(np.bincount(labels).min())})
    score_table = pd.DataFrame(scores)
    chosen_k = int(score_table.loc[score_table.silhouette.idxmax(), "k"])
    clusterer = models[chosen_k]
    train["cluster"] = clusterer.labels_
    valid["cluster"] = clusterer.predict(scaler.transform(valid[FEATURES]))
    matched = train[["zone", "cluster"]].merge(valid[["zone", "cluster"]], on="zone", suffixes=("_train", "_valid"))
    stability = float((matched.cluster_train == matched.cluster_valid).mean())
    summary = train.groupby("cluster")[FEATURES].mean()
    summary.insert(0, "zone_count", train.groupby("cluster").size())
    lookup = pd.read_csv(ROOT / "taxi_zone_lookup.csv")
    report = train.merge(lookup[["LocationID", "Borough", "Zone"]], left_on="zone", right_on="LocationID", how="left")
    report.to_csv(ROOT / "zone_clusters.csv", index=False)
    summary.to_csv(ROOT / "cluster_profiles.csv")
    score_table.to_csv(ROOT / "cluster_scores.csv", index=False)
    joblib.dump({"scaler": scaler, "model": clusterer, "features": FEATURES}, ROOT / "clustering.joblib")
    metrics = {"chosen_k": chosen_k, "silhouette": float(score_table.silhouette.max()),
               "train_zones": len(train), "validation_zones": len(valid),
               "matched_zones": len(matched), "same_cluster_rate": stability,
               "source": SOURCE, "processing": "PyArrow batches and pandas; scikit-learn KMeans",
               "train_period": "2024-04-01 to 2024-04-20", "validation_period": "2024-04-21 to 2024-04-25"}
    (ROOT / "cluster_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    lines = ["# Taxi-zone clustering", "", "Processing uses PyArrow batches, pandas and scikit-learn.",
             "Training covers April 1-20, 2024. Validation covers April 21-25.",
             "Trips last 1-180 minutes and must finish before their split boundary.",
             "Zones need 500 training trips or 125 validation trips.",
             "Six features describe each zone's share of pickups in four-hour windows.",
             "StandardScaler is fitted on training zones. K is selected by training silhouette over 2-6 clusters.", "",
             f"Selected k: {chosen_k}. Silhouette: {metrics['silhouette']:.3f}.",
             f"Matched zones: {len(matched)}. Unchanged cluster: {stability:.1%}.", "",
             "## Cluster profiles", ""]
    for cluster, row in summary.iterrows():
        peak = row[FEATURES].idxmax()
        lines.append(f"- Cluster {cluster}: {int(row.zone_count)} zones; highest average share at {peak[6:8]}:00-{peak[9:11]}:00 ({row[peak]:.1%}).")
    lines += ["", "Profile averages give equal weight to each zone. Cluster IDs are arbitrary.",
              "Validation has a different weekday composition from training, so assignment changes can reflect both sampling and behavior.",
              "These profiles describe April 2024 pickup patterns. Selection by silhouette is exploratory and may favor a coarse grouping.",
              "", "Reproduce with the app dependencies plus pyarrow, then run `python train_clustering.py`."]
    (ROOT / "clustering_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(score_table.to_string(index=False))
    print(json.dumps(metrics, indent=2))
    print(summary.to_string())


if __name__ == "__main__":
    main()

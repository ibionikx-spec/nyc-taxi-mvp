# Taxi-zone clustering

Processing uses PyArrow batches, pandas and scikit-learn.
Training covers April 1-20, 2024. Validation covers April 21-25.
Trips last 1-180 minutes and must finish before their split boundary.
Zones need 500 training trips or 125 validation trips.
Six features describe each zone's share of pickups in four-hour windows.
StandardScaler is fitted on training zones. K is selected by training silhouette over 2-6 clusters.

Selected k: 3. Silhouette: 0.352.
Matched zones: 92. Unchanged cluster: 91.3%.

## Cluster profiles

- Cluster 0: 18 zones; highest average share at 20:00-24:00 (31.9%).
- Cluster 1: 29 zones; highest average share at 08:00-12:00 (25.9%).
- Cluster 2: 54 zones; highest average share at 16:00-20:00 (26.9%).

Profile averages give equal weight to each zone. Cluster IDs are arbitrary.
Validation has a different weekday composition from training, so assignment changes can reflect both sampling and behavior.
These profiles describe April 2024 pickup patterns. Selection by silhouette is exploratory and may favor a coarse grouping.

Reproduce with the app dependencies plus pyarrow, then run `python train_clustering.py`.

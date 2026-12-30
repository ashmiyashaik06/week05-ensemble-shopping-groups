# Clustering observations

## Data and methods
- `shopping_30_points.csv`: 30 synthetic observations with two features (`visits`, `spending`), generated with seed 42.
- K-Means: `n_clusters=3`, `n_init=20`, `random_state=42`.
- DBSCAN on the 30-point data: `eps=9.0`, `min_samples=3`.
- A separate 180-row, two-feature synthetic shopping dataset was standardized using `StandardScaler` before K-Means, Ward hierarchical clustering, and DBSCAN.
- PCA was fit to standardized features to create two-dimensional representation coordinates.

## Observations
- K-Means assigns every point to one of three clusters because the requested cluster count is fixed.
- DBSCAN identifies dense regions and may mark points as noise (`-1`). Its result is sensitive to `eps` and `min_samples`.
- Standardization is important for the second dataset because visits and spending use different numeric scales.
- Hierarchical clustering returns the requested three groups; unlike DBSCAN, it does not label observations as noise in this configuration.
- PCA plots show a two-component representation. They are exploratory visualizations and do not prove the existence of real customer types.

## Measured output
See `outputs/clustering_metrics.csv`, `outputs/shopping30_cluster_labels.csv`, and `outputs/shopping_algorithm_comparison.csv`.
The plots are in `outputs/plots/`.

## Limitations
All shopping data are synthetic. Cluster numbers are arbitrary, unlabeled groups and must not be described as proven customer categories. The silhouette score is omitted (NaN) when the label structure does not support a valid calculation.

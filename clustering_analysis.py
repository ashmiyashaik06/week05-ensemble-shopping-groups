from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "outputs"
PLOTS = OUT / "plots"
REPORTS = ROOT / "reports"
for p in (DATA, OUT, PLOTS, REPORTS):
    p.mkdir(parents=True, exist_ok=True)

SEED = 42

def safe_silhouette(X, labels):
    labels = np.asarray(labels)
    keep = labels != -1
    unique = np.unique(labels[keep])
    if len(unique) < 2 or keep.sum() <= len(unique):
        return np.nan
    return float(silhouette_score(X[keep], labels[keep]))

def plot_clusters(X2, labels, title, path, xlabel="Feature 1", ylabel="Feature 2"):
    plt.figure(figsize=(7, 5))
    plt.scatter(X2[:, 0], X2[:, 1], c=labels, cmap="tab10", s=55, edgecolor="black", linewidth=0.4)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()

def main():
    rng = np.random.default_rng(SEED)

    # Assignment item 1: exactly 30 synthetic two-dimensional observations.
    centers = np.array([[3.0, 25.0], [8.0, 70.0], [14.0, 42.0]])
    group = np.repeat([0, 1, 2], 10)
    visits = np.concatenate([rng.normal(centers[g, 0], 1.1, 10) for g in range(3)])
    spend = np.concatenate([rng.normal(centers[g, 1], 8.0, 10) for g in range(3)])
    shopping30 = pd.DataFrame({"visits": visits, "spending": spend})
    shopping30.to_csv(DATA / "shopping_30_points.csv", index=False)

    # K-Means and DBSCAN comparison on the original two features.
    km = KMeans(n_clusters=3, random_state=SEED, n_init=20)
    km_labels = km.fit_predict(shopping30[["visits", "spending"]])
    db = DBSCAN(eps=9.0, min_samples=3)
    db_labels = db.fit_predict(shopping30[["visits", "spending"]])
    pd.DataFrame({"visits": visits, "spending": spend,
                  "kmeans_cluster": km_labels, "dbscan_cluster": db_labels}).to_csv(
                      OUT / "shopping30_cluster_labels.csv", index=False)
    plot_clusters(shopping30.to_numpy(), km_labels, "30 shopping points — K-Means",
                  PLOTS / "shopping30_kmeans.png", "Visits", "Spending")
    plot_clusters(shopping30.to_numpy(), db_labels, "30 shopping points — DBSCAN",
                  PLOTS / "shopping30_dbscan.png", "Visits", "Spending")

    # PCA coordinates of the first 30-point dataset.
    scaled30 = StandardScaler().fit_transform(shopping30)
    pca30 = PCA(n_components=2, random_state=SEED)
    pca_coords30 = pca30.fit_transform(scaled30)
    pd.DataFrame({"PC1": pca_coords30[:, 0], "PC2": pca_coords30[:, 1],
                  "kmeans_cluster": km_labels, "dbscan_cluster": db_labels}).to_csv(
                      OUT / "shopping30_pca_coordinates.csv", index=False)
    plot_clusters(pca_coords30, km_labels, "PCA representation — 30 points (K-Means labels)",
                  PLOTS / "shopping30_pca.png", "PC1", "PC2")

    # Assignment item 7: separate two-feature shopping dataset with different scales.
    n = 180
    latent = rng.choice(3, size=n, p=[0.34, 0.33, 0.33])
    centers2 = np.array([[2.0, 180.0], [7.0, 650.0], [13.0, 350.0]])
    visits2 = rng.normal(centers2[latent, 0], 1.35)
    spend2 = rng.normal(centers2[latent, 1], 85.0)
    shopping = pd.DataFrame({"visits_per_month": visits2, "monthly_spend": spend2})
    shopping.to_csv(DATA / "shopping_scaled_comparison.csv", index=False)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(shopping)
    km2 = KMeans(n_clusters=3, random_state=SEED, n_init=20)
    km2_labels = km2.fit_predict(X_scaled)
    agg = AgglomerativeClustering(n_clusters=3, linkage="ward")
    agg_labels = agg.fit_predict(X_scaled)
    db2 = DBSCAN(eps=0.42, min_samples=5)
    db2_labels = db2.fit_predict(X_scaled)

    pd.DataFrame({
        "visits_per_month": visits2, "monthly_spend": spend2,
        "kmeans_cluster": km2_labels, "hierarchical_cluster": agg_labels,
        "dbscan_cluster": db2_labels
    }).to_csv(OUT / "shopping_algorithm_comparison.csv", index=False)

    pca = PCA(n_components=2, random_state=SEED)
    pcs = pca.fit_transform(X_scaled)
    pd.DataFrame({"PC1": pcs[:, 0], "PC2": pcs[:, 1],
                  "kmeans_cluster": km2_labels, "hierarchical_cluster": agg_labels,
                  "dbscan_cluster": db2_labels}).to_csv(OUT / "shopping_pca_coordinates.csv", index=False)

    plot_clusters(pcs, km2_labels, "Scaled shopping data — K-Means (PCA)",
                  PLOTS / "shopping_scaled_kmeans_pca.png", "PC1", "PC2")
    plot_clusters(pcs, agg_labels, "Scaled shopping data — Hierarchical (PCA)",
                  PLOTS / "shopping_scaled_hierarchical_pca.png", "PC1", "PC2")
    plot_clusters(pcs, db2_labels, "Scaled shopping data — DBSCAN (PCA)",
                  PLOTS / "shopping_scaled_dbscan_pca.png", "PC1", "PC2")

    summary = pd.DataFrame([
        {"algorithm": "K-Means (30 points)", "clusters_excluding_noise": len(set(km_labels)), "noise_points": 0,
         "silhouette": safe_silhouette(shopping30.to_numpy(), km_labels)},
        {"algorithm": "DBSCAN (30 points)", "clusters_excluding_noise": len(set(db_labels) - {-1}),
         "noise_points": int(np.sum(db_labels == -1)), "silhouette": safe_silhouette(shopping30.to_numpy(), db_labels)},
        {"algorithm": "K-Means (scaled dataset)", "clusters_excluding_noise": len(set(km2_labels)), "noise_points": 0,
         "silhouette": safe_silhouette(X_scaled, km2_labels)},
        {"algorithm": "Hierarchical (scaled dataset)", "clusters_excluding_noise": len(set(agg_labels)), "noise_points": 0,
         "silhouette": safe_silhouette(X_scaled, agg_labels)},
        {"algorithm": "DBSCAN (scaled dataset)", "clusters_excluding_noise": len(set(db2_labels) - {-1}),
         "noise_points": int(np.sum(db2_labels == -1)), "silhouette": safe_silhouette(X_scaled, db2_labels)}
    ])
    summary.to_csv(OUT / "clustering_metrics.csv", index=False)

    report = f"""# Clustering observations

## Data and methods
- `shopping_30_points.csv`: 30 synthetic observations with two features (`visits`, `spending`), generated with seed {SEED}.
- K-Means: `n_clusters=3`, `n_init=20`, `random_state={SEED}`.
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
"""
    (REPORTS / "clustering_report.md").write_text(report, encoding="utf-8")
    print("Clustering analysis complete.")

if __name__ == "__main__":
    main()

# Week 05 — Ensemble and Shopping Groups

## Project overview
This project contains two separate practical reports:
1. **Clustering report:** synthetic shopping data, K-Means, DBSCAN, hierarchical clustering, scaling, and PCA plots.
2. **Classification report:** Iris classification using a Decision Tree, Random Forest, AdaBoost, and Gradient Boosting, including stratified development-fold comparisons.

The scripts create the datasets, metrics, plots, and reports in `outputs/` and `reports/`.

## Requirements
- Python 3.10 or newer recommended
- Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Run
From the project root:

```bash
python src/run_all.py
```

Or run an individual analysis:

```bash
python src/clustering_analysis.py
python src/classification_analysis.py
```

## Folder structure
```text
week05_ensemble_shopping_groups/
├── data/                   # Generated CSV datasets
├── outputs/
│   ├── plots/              # PNG visualizations
│   └── *.csv               # Cluster labels and classification metrics
├── reports/
│   ├── clustering_report.md
│   └── classification_report.md
├── src/
│   ├── clustering_analysis.py
│   ├── classification_analysis.py
│   └── run_all.py
├── requirements.txt
└── README.md
```

## Data provenance
- Shopping datasets are **self-generated synthetic data** using fixed random seeds. They are not real customer records and do not establish real customer categories.
- Iris is the built-in dataset bundled with scikit-learn (`sklearn.datasets.load_iris`).

## Reproducibility
Random seed: `42` (where applicable). Main clustering settings and classification settings are recorded in the reports and CSV outputs. Results may vary slightly across library versions.

## Important note about the supplied walkthrough
The assignment screenshot says to reproduce the walkthrough using the sample data/code from **Sheet 3 — Hands-On Code Walkthrough**. Sheet 3 was not included with the screenshots provided, so its exact inputs and expected output cannot be verified here. This repository includes a clearly labeled, self-contained reproducible example instead. To reproduce the exact Sheet 3 walkthrough, add the Sheet 3 inputs or code and update the walkthrough section accordingly.

## Interpretation cautions
- Cluster IDs are arbitrary labels, not proven customer segments.
- DBSCAN label `-1` means noise under the selected density settings; it is not a customer category.
- PCA is used for visualization/representation, not as evidence that clusters are objectively true.
- Classification metrics are measured on the Iris dataset, not on shopping data.

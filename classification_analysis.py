from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report
from sklearn.base import clone

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "outputs"
PLOTS = OUT / "plots"
REPORTS = ROOT / "reports"
for p in (DATA, OUT, PLOTS, REPORTS):
    p.mkdir(parents=True, exist_ok=True)

SEED = 42

def main():
    iris = load_iris(as_frame=True)
    X, y = iris.data, iris.target
    df = X.copy()
    df["target"] = y
    df["species"] = y.map(dict(enumerate(iris.target_names)))
    df.to_csv(DATA / "iris_dataset.csv", index=False)

    # Separate tree-versus-forest comparison on Iris.
    models = {
        "Decision Tree": DecisionTreeClassifier(random_state=SEED, max_depth=4),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=SEED)
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows = []
    for name, model in models.items():
        scores = cross_validate(model, X, y, cv=cv,
                                scoring=["accuracy", "precision_macro", "recall_macro", "f1_macro"])
        rows.append({"model": name, **{f"{k}_mean": float(np.mean(v)) for k, v in scores.items() if k.startswith("test_")},
                     **{f"{k}_std": float(np.std(v)) for k, v in scores.items() if k.startswith("test_")}})
    tree_forest = pd.DataFrame(rows)
    tree_forest.to_csv(OUT / "iris_tree_vs_forest_cv.csv", index=False)

    # Fit and plot a representative decision tree.
    tree = clone(models["Decision Tree"]).fit(X, y)
    plt.figure(figsize=(15, 8))
    plot_tree(tree, feature_names=list(X.columns), class_names=list(iris.target_names),
              filled=True, rounded=True, fontsize=8)
    plt.title("Decision Tree trained on Iris")
    plt.tight_layout()
    plt.savefig(PLOTS / "iris_decision_tree.png", dpi=160)
    plt.close()

    # Assignment item 6: four classifiers compared with stratified development folds.
    ensemble_models = {
        "Decision Tree": DecisionTreeClassifier(random_state=SEED, max_depth=4),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=SEED),
        "AdaBoost": AdaBoostClassifier(n_estimators=100, learning_rate=0.5, random_state=SEED),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, learning_rate=0.1,
                                                         max_depth=2, random_state=SEED)
    }
    results = []
    for name, model in ensemble_models.items():
        scores = cross_validate(model, X, y, cv=cv,
                                scoring=["accuracy", "precision_macro", "recall_macro", "f1_macro"])
        results.append({
            "model": name,
            "accuracy_mean": np.mean(scores["test_accuracy"]),
            "accuracy_std": np.std(scores["test_accuracy"]),
            "precision_macro_mean": np.mean(scores["test_precision_macro"]),
            "recall_macro_mean": np.mean(scores["test_recall_macro"]),
            "f1_macro_mean": np.mean(scores["test_f1_macro"]),
            "f1_macro_std": np.std(scores["test_f1_macro"])
        })
    metrics = pd.DataFrame(results).sort_values("f1_macro_mean", ascending=False)
    metrics.to_csv(OUT / "iris_four_model_development_folds.csv", index=False)

    # Full-data fit used only for descriptive training diagnostics, not generalization claims.
    best_name = metrics.iloc[0]["model"]
    best_model = clone(ensemble_models[best_name]).fit(X, y)
    pred = best_model.predict(X)
    pd.DataFrame(confusion_matrix(y, pred), index=iris.target_names,
                 columns=iris.target_names).to_csv(OUT / "best_model_training_confusion_matrix.csv")
    (OUT / "best_model_training_classification_report.txt").write_text(
        classification_report(y, pred, target_names=iris.target_names), encoding="utf-8")

    report = f"""# Classification observations

## Dataset and evaluation
- Dataset: built-in Iris dataset from scikit-learn (150 observations, four numeric features, three species classes).
- Data provenance: `sklearn.datasets.load_iris`; the dataset is included with scikit-learn.
- Development-fold evaluation: 5-fold stratified cross-validation, shuffled with `random_state={SEED}`.
- Metrics: accuracy, macro precision, macro recall, and macro F1. Mean and standard deviation are saved where applicable.

## Tree versus forest
A Decision Tree (`max_depth=4`) and Random Forest (`n_estimators=200`) were compared using the same stratified folds. See `outputs/iris_tree_vs_forest_cv.csv`.

## Four-model comparison
A single Decision Tree, Random Forest, AdaBoost, and Gradient Boosting were compared using identical folds. Parameters:
- Decision Tree: `max_depth=4`, `random_state={SEED}`
- Random Forest: `n_estimators=200`, `random_state={SEED}`
- AdaBoost: `n_estimators=100`, `learning_rate=0.5`, `random_state={SEED}`
- Gradient Boosting: `n_estimators=100`, `learning_rate=0.1`, `max_depth=2`, `random_state={SEED}`

The measured fold averages are in `outputs/iris_four_model_development_folds.csv`. The top row is the highest mean macro-F1 under this run; small differences should not be overinterpreted on this small dataset.

## Observation / error discussion
A single tree is easy to inspect but can be sensitive to the particular training sample. A forest averages many trees and can reduce variance. Boosting methods build learners sequentially, emphasizing errors made by earlier learners. Cross-validation gives a more defensible estimate than reporting only training-set performance.

`outputs/best_model_training_confusion_matrix.csv` and `outputs/best_model_training_classification_report.txt` are training-set diagnostics for the highest-ranked cross-validation model, not independent test results. Training scores may be optimistic.

## Outputs
- `outputs/iris_tree_vs_forest_cv.csv`
- `outputs/iris_four_model_development_folds.csv`
- `outputs/iris_decision_tree.png`
- `outputs/best_model_training_confusion_matrix.csv`
"""
    (REPORTS / "classification_report.md").write_text(report, encoding="utf-8")
    print("Classification analysis complete.")

if __name__ == "__main__":
    main()

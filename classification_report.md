# Classification observations

## Dataset and evaluation
- Dataset: built-in Iris dataset from scikit-learn (150 observations, four numeric features, three species classes).
- Data provenance: `sklearn.datasets.load_iris`; the dataset is included with scikit-learn.
- Development-fold evaluation: 5-fold stratified cross-validation, shuffled with `random_state=42`.
- Metrics: accuracy, macro precision, macro recall, and macro F1. Mean and standard deviation are saved where applicable.

## Tree versus forest
A Decision Tree (`max_depth=4`) and Random Forest (`n_estimators=200`) were compared using the same stratified folds. See `outputs/iris_tree_vs_forest_cv.csv`.

## Four-model comparison
A single Decision Tree, Random Forest, AdaBoost, and Gradient Boosting were compared using identical folds. Parameters:
- Decision Tree: `max_depth=4`, `random_state=42`
- Random Forest: `n_estimators=200`, `random_state=42`
- AdaBoost: `n_estimators=100`, `learning_rate=0.5`, `random_state=42`
- Gradient Boosting: `n_estimators=100`, `learning_rate=0.1`, `max_depth=2`, `random_state=42`

The measured fold averages are in `outputs/iris_four_model_development_folds.csv`. The top row is the highest mean macro-F1 under this run; small differences should not be overinterpreted on this small dataset.

## Observation / error discussion
A single tree is easy to inspect but can be sensitive to the particular training sample. A forest averages many trees and can reduce variance. Boosting methods build learners sequentially, emphasizing errors made by earlier learners. Cross-validation gives a more defensible estimate than reporting only training-set performance.

`outputs/best_model_training_confusion_matrix.csv` and `outputs/best_model_training_classification_report.txt` are training-set diagnostics for the highest-ranked cross-validation model, not independent test results. Training scores may be optimistic.

## Outputs
- `outputs/iris_tree_vs_forest_cv.csv`
- `outputs/iris_four_model_development_folds.csv`
- `outputs/iris_decision_tree.png`
- `outputs/best_model_training_confusion_matrix.csv`

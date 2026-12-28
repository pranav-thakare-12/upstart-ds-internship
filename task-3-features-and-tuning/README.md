# Task 3: Features and Tuning

## Objective
Improve model performance through domain-relevant feature engineering and hyperparameter search, evaluated honestly using **5-Fold Stratified Cross-Validation** (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`) rather than a single train/test split.

## Engineered Features (3 New Features)
Using the `scikit-learn` Breast Cancer Wisconsin dataset (569 samples, 30 original features → 33 features):
1. **`area_worst_to_mean_ratio`**: `worst area / (mean area + 1e-6)` — captures the irregularity/severity of the largest cell nuclei relative to the average.
2. **`compactness_x_concavity_mean`**: `mean compactness * mean concavity` — captures boundary complexity interaction.
3. **`perimeter_to_area_mean`**: `mean perimeter / (mean area + 1e-6)` — acts as a shape/roughness indicator.

## Hyperparameter Tuning
Used `GridSearchCV` with 5-Fold Stratified CV optimizing for **`roc_auc`** inside a `Pipeline` (`StandardScaler` + `LogisticRegression`):
- **Search Space:** `C` in `[0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0]`, `penalty` in `["l1", "l2"]`, `solver` in `["liblinear", "saga"]`
- **Best Hyperparameters Found:** `{'model__C': 0.5, 'model__penalty': 'l2', 'model__solver': 'liblinear'}`

## Before vs After Results (5-Fold Stratified CV Mean)
| Stage | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Before (Baseline Features, Default LR) | 0.9737 | 0.9683 | 0.9916 | 0.9794 | 0.9953 |
| After (Engineered Features + Tuned LR) | 0.9772 | 0.9732 | 0.9916 | 0.9821 | 0.9967 |
| **Change (After - Before)** | **+0.0035** | **+0.0050** | **0.0000** | **+0.0026** | **+0.0014** |

## Key Decisions & Observations
- **Preventing Data Leakage:** Placed `StandardScaler` inside a `scikit-learn` `Pipeline` so scaling is fitted independently on each cross-validation fold.
- **Measured Improvement:** Adding the 3 engineered features and tuning regularization (`C=0.5`, `l2`, `liblinear`) improved Accuracy (`+0.0035`), Precision (`+0.0050`), F1-Score (`+0.0026`), and ROC-AUC (`+0.0014`), while maintaining the strong Recall (`0.9916`).
- **Visualization:** The before-vs-after comparison bar chart is included inside `features_and_tuning.ipynb`.

## How to Run
1. Open `features_and_tuning.ipynb` in Google Colab or Jupyter Notebook.
2. Ensure `pandas`, `numpy`, `matplotlib`, `seaborn`, and `scikit-learn` are installed.
3. Run all cells sequentially to reproduce the feature engineering, grid search, CV comparison table, and chart.
```[cite: 3]

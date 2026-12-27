# Task 2: Train and Compare Models

## Objective
Train and compare three different machine learning algorithms on the exact same train/test split used in Task 1 (`scikit-learn` Breast Cancer Wisconsin dataset, `test_size=0.2`, `random_state=42`, `stratify=y`, yielding 455 training and 114 test samples).

## Why Not Just Accuracy?
For a medical diagnosis problem like breast cancer classification, accuracy alone can be misleading. **Recall** (minimizing false negatives) and **F1-Score / ROC-AUC** are better evaluation metrics because missing a positive case carries a much higher cost than a false alarm.

## Models Compared
1. **Logistic Regression** (with `StandardScaler` pipeline, `max_iter=1000`, `random_state=42`)
2. **SVM (RBF Kernel)** (with `StandardScaler` pipeline, `probability=True`, `random_state=42`)
3. **Random Forest Classifier** (`n_estimators=200`, `random_state=42`)

## Comparison Table
| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 0.9825 | 0.9861 | 0.9861 | 0.9861 | 0.9954 |
| SVM (RBF Kernel) | 0.9825 | 0.9861 | 0.9861 | 0.9861 | 0.9950 |
| Random Forest | 0.9561 | 0.9589 | 0.9722 | 0.9655 | 0.9931 |

## Key Observations & Decisions
- **Top Performers:** **Logistic Regression** and **SVM (RBF Kernel)** tied across Accuracy (`0.9825`), Precision (`0.9861`), Recall (`0.9861`), and F1-Score (`0.9861`), with Logistic Regression slightly ahead on ROC-AUC (`0.9954` vs `0.9950`).
- **Random Forest:** Scored `0.9561` Accuracy and `0.9931` ROC-AUC, slightly behind the scaled linear/kernel models on this high-dimensional numeric dataset.
- **Preventing Data Leakage:** `StandardScaler` was placed inside a scikit-learn `Pipeline` only for scale-sensitive models (`Logistic Regression` and `SVM`), while `Random Forest` was trained directly on unscaled features.
- **Visualizations:** Comparison bar chart, ROC curves, and confusion matrices for all three models are saved inside `model_comparison.ipynb`.

## How to Run
1. Open `model_comparison.ipynb` in Google Colab or Jupyter Notebook.
2. Ensure `pandas`, `matplotlib`, `seaborn`, and `scikit-learn` are installed.
3. Run all cells sequentially to reproduce the identical split, comparison table, and plots.
```[cite: 1]

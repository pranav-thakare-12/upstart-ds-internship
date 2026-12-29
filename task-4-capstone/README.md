# Task 4: Capstone — End-to-End Model

## Objective
Take a binary classification problem (Breast Cancer Wisconsin dataset, 569 samples, 30 raw features) from raw data to a single, runnable, defensible end-to-end machine learning pipeline with error analysis, assumptions, and limitations.

## Pipeline Architecture
Built inside a single `scikit-learn` `Pipeline` that accepts raw feature DataFrames directly and outputs predictions:
1. **Feature Engineering (`FunctionTransformer`)**: Adds 3 domain-relevant features derived from cell nuclei measurements:
   - `area_worst_to_mean_ratio` = `worst area / (mean area + 1e-6)`
   - `compactness_x_concavity_mean` = `mean compactness * mean concavity`
   - `perimeter_to_area_mean` = `mean perimeter / (mean area + 1e-6)`
2. **Feature Scaling (`StandardScaler`)**: Fitted strictly on training folds inside the pipeline to prevent data leakage.
3. **Model (`LogisticRegression`)**: Tuned hyperparameters from Task 3 (`C=0.5`, `penalty='l2'`, `solver='liblinear'`, `max_iter=5000`, `random_state=42`).
4. **Serialization (`joblib`)**: Saved as `breast_cancer_pipeline.joblib` for reproducible raw-input inference.

## Performance Summary
| Evaluation | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **5-Fold Stratified CV (Train Set)** | 0.9780 (±0.0098) | 0.9759 (±0.0082) | 0.9895 (±0.0140) | 0.9825 (±0.0079) | 0.9957 (±0.0041) |
| **Holdout Test Set (114 Samples)** | **0.9825** | **0.9861** | **0.9861** | **0.9861** | **0.9974** |

### Class-Wise Test Report
- **Malignant (Class 0, n=42):** Precision `0.98`, Recall `0.98`, F1-Score `0.98`
- **Benign (Class 1, n=72):** Precision `0.99`, Recall `0.99`, F1-Score `0.99`

## Error Analysis (2 Misclassified Cases out of 114)
| Sample Index | Actual | Predicted | Error Type | Prob (Benign) | Mean Radius | Mean Area | Worst Area | Mean Concavity |
| :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **541** | benign | malignant | False Negative (Benign flagged Malignant) | 0.4080 | 14.47 | 656.4 | 808.9 | 0.10090 |
| **73** | malignant | benign | False Positive (Missed Malignant!) | 0.8219 | 13.80 | 584.1 | 812.4 | 0.07789 |

### Key Error Insights
- **Sample 541** is a borderline case (`prob_benign = 0.4080`, close to the `0.50` threshold) where the model erred on the safer side by flagging a benign tumor as malignant.
- **Sample 73** is the more critical clinical error (`prob_benign = 0.8219`): a malignant tumor with moderate mean size (`mean radius = 13.80`, `mean area = 584.1`) and relatively lower concavity (`0.07789`) that resembled typical benign samples in feature space.
- Lowering the decision threshold (or applying class-weighted penalties) would reduce missed malignant cases at the cost of slightly more benign samples flagged for follow-up.

## Assumptions & Limitations
### Assumptions
- The dataset features extracted from digitized fine-needle aspirate (FNA) images accurately represent the underlying cell nuclei morphology.
- The training and test distributions are drawn from the same patient population (`stratify=y`, `random_state=42`).
- Linear decision boundaries in the scaled, feature-engineered space remain appropriate for separating benign and malignant cases.

### Limitations
- **Small Sample Size:** With 569 total samples (114 in the holdout test set), a single misclassified case shifts overall accuracy by ~0.88%.
- **Clinical Deployment:** This model is built for educational/portfolio purposes only and is not validated for real-world clinical diagnosis; it lacks external hospital validation, patient demographic metadata, and clinician-in-the-loop review.
- **Fixed Threshold:** A default probability threshold of `0.5` treats both error types equally, whereas in medical screening missing a malignant case carries a far higher cost than a false alarm.

## How to Run
1. Open `capstone_end_to_end.ipynb` in Google Colab or Jupyter Notebook.
2. Ensure `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, and `joblib` are installed.
3. Run all cells sequentially to train the pipeline, inspect the CV/test metrics and error analysis plots, save `breast_cancer_pipeline.joblib`, and verify raw inference.
```[cite: 4]

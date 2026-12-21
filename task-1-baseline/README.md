# Data Preparation and Baseline Model (Level 1)

This repository contains a clean, simple machine learning baseline created as part of the Upstart internship warm-up task.

## Dataset
* **Name:** Breast Cancer Wisconsin (Diagnostic) Dataset (loaded directly from `scikit-learn`).
* **Task:** Binary Classification (0 = Malignant, 1 = Benign).
* **Size:** 569 samples, 30 numeric features.

## Key Decisions
1. **Train-Test Split First:** The 80/20 split (`random_state=42`, `stratify=y`) is performed immediately after loading the data, before any scaling or modeling, to prevent data leakage.
2. **Trivial Baseline:** A `DummyClassifier(strategy="most_frequent")` is used to establish a simple benchmark accuracy score that any real model must beat.
3. **Simple Model:** A `Pipeline` combining `StandardScaler` and `LogisticRegression` is used so that feature scaling is fitted strictly on the training set.

## How to Run
1. Open `baseline.ipynb` in **Google Colab** or **Jupyter Notebook**.
2. If running locally, install the required libraries:
   ```bash
   pip install pandas scikit-learn jupyter

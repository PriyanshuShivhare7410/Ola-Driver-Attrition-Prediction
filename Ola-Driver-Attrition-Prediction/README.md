# Ola Driver Attrition Prediction

**End-to-end driver attrition analysis and machine-learning case study** using Python, exploratory data analysis, driver-level feature engineering, KNN imputation, SMOTE, Bagging and Gradient Boosting.

## Business problem

Driver acquisition and replacement can be costly. This project studies historical monthly driver records to identify patterns associated with driver attrition and compares ensemble classifiers that can help prioritize retention outreach.

The target is defined at driver level:

- `Target = 1`: the driver has a recorded `LastWorkingDate` in the supplied history.
- `Target = 0`: no `LastWorkingDate` is recorded.

`LastWorkingDate` is used only to create the label and is not included as a model predictor.

## Dataset

The supplied source CSV contains **19,104 monthly observations** and **2,381 unique drivers**. The source data includes demographic, city, joining, income, business-value and quarterly-rating fields. Exact target counts and derived driver-level row counts are calculated from the CSV at runtime and saved under `outputs/tables/`.

The raw CSV is not included in the public repository because it contains driver-level information. Obtain the authorized source file separately and place it at `data/raw/ola_driver_scaler.csv`. See [`data/README.md`](data/README.md).

## Project workflow

1. Load and validate the source data; parse monthly and joining/departure dates.
2. Profile schema, duplicate rows and missing values.
3. Explore driver attrition, age, income, business value, city and quarterly-rating patterns.
4. Aggregate the monthly panel to one row per `Driver_ID`.
5. Engineer tenure, income movement, quarterly-rating movement, grade change and longitudinal business-value features.
6. Create one binary attrition target per driver.
7. Inspect descriptive statistics and feature correlations.
8. Apply KNN imputation and standardization to numeric predictors; impute and one-hot encode categorical predictors.
9. Apply SMOTE only within model-training folds.
10. Tune and compare a Bagging classifier and a Gradient Boosting classifier using stratified cross-validation and ROC-AUC.
11. Evaluate the held-out test set with ROC-AUC, accuracy, precision, recall, F1, a classification report and a confusion matrix.
12. Translate descriptive and model results into cautious retention recommendations.

## Results from the supplied CSV

The current reproducible run (25% stratified held-out test set; five-fold stratified CV for tuning; `random_state=42`) produced the following metrics:

| Model | Accuracy | Precision | Recall | F1 | Held-out ROC-AUC | Best CV ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Gradient Boosting | 0.9094 | 0.9249 | 0.9432 | 0.9340 | 0.9466 | 0.9461 |
| Bagging (Decision Tree) | 0.8792 | 0.9280 | 0.8914 | 0.9093 | 0.9408 | 0.9407 |

Driver-level label counts in this CSV: **1,616 left** and **765 retained** (2,381 unique drivers; attrition 67.87%). These results supersede the values shown in the earlier PDF reference, because the updated implementation keeps all 2,381 unique drivers in the aggregated dataset and applies preprocessing/resampling within training folds.

Treat the metrics as retrospective case-study results, not proof of live early-warning performance. See the leakage and prediction-cutoff limitations below.

## Repository structure

```text
Ola-Driver-Attrition-Prediction/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   └── README.md
├── notebooks/
│   └── Ola_Driver_Attrition_Analysis.ipynb
├── src/
│   ├── data_processing.py
│   ├── modeling.py
│   └── run_analysis.py
├── outputs/
│   ├── figures/
│   └── tables/
├── reports/
│   └── Project_Summary.md
└── tests/
    └── test_data_processing.py
```

## Run locally

### 1. Create and activate a virtual environment (recommended)

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Windows Command Prompt:

```bat
python -m venv .venv
.venv\Scripts\activate.bat
```

### 2. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Add the source CSV

Place the authorized `ola_driver_scaler.csv` file in `data/raw/`.

### 4. Run the complete pipeline

From the project root:

```bash
python src/run_analysis.py
```

This creates EDA figures, derived tables, model comparison metrics, the classification report and confusion matrix under `outputs/`.

### 5. Open the notebook

```bash
jupyter notebook notebooks/Ola_Driver_Attrition_Analysis.ipynb
```

Run the cells from top to bottom.

## Evaluation design

- Stratified 75% training / 25% held-out test split.
- Five-fold `StratifiedKFold` cross-validation for hyperparameter selection.
- KNN imputation and scaling are fitted inside each training fold through a scikit-learn preprocessing pipeline.
- SMOTE is placed inside an imbalanced-learn pipeline, so synthetic samples are generated only for training folds, never for validation or test rows.
- `random_state=42` is used for reproducibility.

## Important interpretation and limitations

- This is a retrospective case-study dataset. A driver with a recorded last-working date is labelled as having left; the analysis does not prove why that driver left.
- The source contains repeated monthly records per driver. The modeling grain is one row per driver, so the effective modeling sample size is the unique driver count, not the 19,104 monthly rows.
- Driver-level aggregation uses the available observation history. Since the source does not supply a separate, explicit prediction cut-off for every driver, the model results should be interpreted as an educational retrospective classification exercise, not as a validated live early-warning system.
- City, income, rating and business-value patterns are associations, not causal effects. Small city-level groups should be interpreted carefully.
- Model performance is a held-out estimate on this dataset and may not generalize to other periods, cities or platforms.
- `LastWorkingDate` is never used as a predictor. Data preprocessing, scaling, KNN imputation and SMOTE are fitted within training folds to reduce information leakage.

## Outputs

The pipeline writes:

- `outputs/figures/`: EDA plots, ROC curves, confusion matrix and feature importance.
- `outputs/tables/model_comparison.csv`: held-out model metrics and best cross-validation ROC-AUC.
- `outputs/tables/classification_report.csv`: per-class precision, recall and F1.
- `outputs/tables/confusion_matrix.csv`: held-out confusion matrix.
- `outputs/tables/gradient_boosting_feature_importance.csv`: feature-importance ranking.
- `outputs/tables/data_quality_summary.json`: source and driver-level validation counts.

## Tests

Run the lightweight unit tests from the project root:

```bash
pytest -q
```

## Tools

Python · Pandas · NumPy · Matplotlib · Seaborn · Scikit-learn · Imbalanced-learn · Jupyter Notebook

---

**Project type:** Personal / academic case study. This repository does not contain proprietary Ola production data or claim production deployment.

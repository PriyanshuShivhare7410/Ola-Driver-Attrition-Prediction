# Ola Driver Attrition Prediction — Project Summary

## Business objective

Use historical monthly driver records to understand attrition patterns and compare ensemble classifiers that can support investigation and prioritization of retention outreach.

## Dataset and target

- Source records: 19,104 monthly observations
- Unique drivers: 2,381
- Driver-level attrition labels: 1,616 left (67.87%); 765 retained (32.13%)
- Duplicate full source rows: 0
- Missing source values: Age 61, Gender 52, LastWorkingDate 17,488 (the departure-date field is used for label construction, not imputed as a predictor)

Target definition: `Target = 1` if any monthly record for a driver has a `LastWorkingDate`; otherwise `Target = 0`.

## Descriptive findings

- Drivers whose last observed quarterly rating was 1 had an 82.11% attrition rate; the corresponding rates were 40.33% for rating 2, 16.67% for rating 3 and 9.35% for rating 4.
- Drivers whose quarterly rating increased over their observed history had a 22.91% attrition rate, compared with 75.83% among drivers without a rating increase.
- Some city groups show higher observed attrition, but group sizes vary. City-level percentages should always be considered alongside driver counts.

These are descriptive associations from this dataset and do not establish that rating, city or income changes cause drivers to leave.

## Modeling methodology

1. Parse monthly, joining and last-working date fields.
2. Aggregate monthly rows into one record per `Driver_ID`.
3. Engineer tenure, rating movement, income movement, grade change, and longitudinal business-value measures.
4. Exclude `Driver_ID` and `LastWorkingDate` from the predictors.
5. Use a stratified 75/25 train/test split and five-fold stratified cross-validation.
6. Fit numeric scaling and KNN imputation, categorical imputation and one-hot encoding inside the model pipeline.
7. Apply SMOTE inside the training pipeline only.
8. Tune Bagging (Decision Tree) and Gradient Boosting against cross-validation ROC-AUC.
9. Evaluate the selected model on the held-out test split with ROC-AUC, precision, recall, F1 and a confusion matrix.

## Held-out results

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Best CV ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Gradient Boosting | 0.9094 | 0.9249 | 0.9432 | 0.9340 | 0.9466 | 0.9461 |
| Bagging (Decision Tree) | 0.8792 | 0.9280 | 0.8914 | 0.9093 | 0.9408 | 0.9407 |

The model selected by cross-validation ROC-AUC was Gradient Boosting. Its held-out confusion matrix was:

| | Predicted retained | Predicted left |
|---|---:|---:|
| Actual retained | 160 | 31 |
| Actual left | 23 | 382 |

## Practical recommendations

- Investigate low or declining quarterly ratings with supportive coaching and engagement conversations.
- Review city-level rates together with sample sizes and operational context.
- Explore income and business-value patterns with operations teams before designing targeted retention interventions.
- Use risk scores to prioritize human review; do not use them for automated penalties or employment decisions.
- Pilot interventions and measure retention uplift before claiming business impact.

## Critical limitation

This dataset is retrospective and does not contain a separate, explicit prediction cut-off for every driver. Some model predictors (such as final observed business value, final observed tenure and months observed) are built from the complete observed history, which may include information recorded near the driver's final observed period. The high ROC-AUC is therefore a retrospective classification result, not proof of prospective early-warning performance. A production-grade attrition model would need point-in-time feature snapshots, a clear prediction horizon, time-based validation and intervention outcome measurement.

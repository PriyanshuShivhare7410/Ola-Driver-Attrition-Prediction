"""Leakage-aware preprocessing, model tuning and evaluation."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import BaggingClassifier, GradientBoostingClassifier
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42
TARGET_COL = "Target"
ID_COL = "Driver_ID"
CATEGORICAL_FEATURES = ["City", "Gender"]


def get_feature_columns(driver_df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Identify numeric and categorical predictors, excluding ID and target."""
    excluded = {ID_COL, TARGET_COL}
    feature_cols = [c for c in driver_df.columns if c not in excluded]
    categorical = [c for c in CATEGORICAL_FEATURES if c in feature_cols]
    numeric = [c for c in feature_cols if c not in categorical]
    return numeric, categorical


def build_preprocessor(numeric_features: list[str], categorical_features: list[str]) -> ColumnTransformer:
    """KNN-impute numeric fields and one-hot encode categorical fields.

    Scaling is fitted only within each training fold. Gender is treated as a
    categorical field because its 0/1 values are category codes, not a metric.
    """
    numeric_pipe = ImbPipeline(steps=[
        ("scale_for_knn", StandardScaler()),
        ("knn_imputer", KNNImputer(n_neighbors=5, weights="distance")),
        ("scale", StandardScaler()),
    ])
    categorical_pipe = ImbPipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer(transformers=[
        ("numeric", numeric_pipe, numeric_features),
        ("categorical", categorical_pipe, categorical_features),
    ], remainder="drop", verbose_feature_names_out=False)


def train_models(
    driver_df: pd.DataFrame,
    output_dir: str | Path,
    quick: bool = False,
) -> dict[str, Any]:
    """Tune Bagging and Gradient Boosting and write evaluation artifacts.

    SMOTE is inside each imbalanced-learn pipeline, so it is applied to each
    training fold only and never to validation/test rows.
    """
    output_dir = Path(output_dir)
    figures_dir = output_dir / "figures"
    tables_dir = output_dir / "tables"
    figures_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    numeric_features, categorical_features = get_feature_columns(driver_df)
    X = driver_df.drop(columns=[ID_COL, TARGET_COL]).copy()
    y = driver_df[TARGET_COL].astype(int).copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    preprocessor_bag = build_preprocessor(numeric_features, categorical_features)
    bag_pipeline = ImbPipeline(steps=[
        ("preprocess", preprocessor_bag),
        ("smote", SMOTE(random_state=RANDOM_STATE)),
        ("model", BaggingClassifier(
            estimator=DecisionTreeClassifier(random_state=RANDOM_STATE),
            random_state=RANDOM_STATE,
            n_jobs=1,
        )),
    ])
    preprocessor_gb = build_preprocessor(numeric_features, categorical_features)
    gb_pipeline = ImbPipeline(steps=[
        ("preprocess", preprocessor_gb),
        ("smote", SMOTE(random_state=RANDOM_STATE)),
        ("model", GradientBoostingClassifier(random_state=RANDOM_STATE)),
    ])

    if quick:
        bag_grid = {"model__n_estimators": [60], "model__estimator__max_depth": [None]}
        gb_grid = {"model__n_estimators": [80], "model__learning_rate": [0.1]}
    else:
        bag_grid = {
            "model__n_estimators": [60, 100],
            "model__estimator__max_depth": [None, 6],
        }
        gb_grid = {
            "model__n_estimators": [80, 120],
            "model__learning_rate": [0.05, 0.1],
        }

    searches = {
        "Bagging (Decision Tree)": GridSearchCV(
            bag_pipeline, bag_grid, scoring="roc_auc", cv=cv, n_jobs=-1,
            refit=True, return_train_score=False,
        ),
        "Gradient Boosting": GridSearchCV(
            gb_pipeline, gb_grid, scoring="roc_auc", cv=cv, n_jobs=-1,
            refit=True, return_train_score=False,
        ),
    }

    records: list[dict[str, Any]] = []
    fitted: dict[str, Any] = {}
    probabilities: dict[str, np.ndarray] = {}
    for name, search in searches.items():
        search.fit(X_train, y_train)
        best_model = search.best_estimator_
        pred = best_model.predict(X_test)
        prob = best_model.predict_proba(X_test)[:, 1]
        fitted[name] = best_model
        probabilities[name] = prob
        records.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred, zero_division=0),
            "Recall": recall_score(y_test, pred, zero_division=0),
            "F1": f1_score(y_test, pred, zero_division=0),
            "ROC_AUC": roc_auc_score(y_test, prob),
            "Best_CV_ROC_AUC": search.best_score_,
            "Best_Parameters": str(search.best_params_),
        })

    metrics_df = pd.DataFrame(records).sort_values("Best_CV_ROC_AUC", ascending=False)
    metrics_df.to_csv(tables_dir / "model_comparison.csv", index=False)

    # Detailed classification report and confusion matrix for the highest test ROC-AUC model.
    best_name = metrics_df.iloc[0]["Model"]  # selected using CV score; test set remains held out
    best_model = fitted[best_name]
    best_pred = best_model.predict(X_test)
    report = classification_report(y_test, best_pred, target_names=["Retained (0)", "Left (1)"],
                                   output_dict=True, zero_division=0)
    pd.DataFrame(report).transpose().to_csv(tables_dir / "classification_report.csv")
    cm = confusion_matrix(y_test, best_pred)
    pd.DataFrame(cm, index=["Actual retained", "Actual left"],
                 columns=["Predicted retained", "Predicted left"]).to_csv(
                     tables_dir / "confusion_matrix.csv")

    # ROC curves.
    plt.figure(figsize=(8, 6))
    for name, prob in probabilities.items():
        fpr, tpr, _ = roc_curve(y_test, prob)
        auc = roc_auc_score(y_test, prob)
        plt.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Random baseline")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve — Model Comparison")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(figures_dir / "roc_curve_comparison.png", dpi=160)
    plt.close()

    # Confusion matrix heatmap.
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=["Retained", "Left"], yticklabels=["Retained", "Left"])
    plt.title(f"Confusion Matrix — {best_name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(figures_dir / "confusion_matrix.png", dpi=160)
    plt.close()

    # Feature importance for Gradient Boosting, where feature dimensions map directly.
    gb = fitted["Gradient Boosting"]
    gb_pre = gb.named_steps["preprocess"]
    feature_names = gb_pre.get_feature_names_out()
    importances = pd.Series(gb.named_steps["model"].feature_importances_,
                            index=feature_names).sort_values(ascending=False)
    importance_df = importances.rename_axis("Feature").reset_index(name="Importance")
    importance_df.to_csv(tables_dir / "gradient_boosting_feature_importance.csv", index=False)
    plt.figure(figsize=(9, 7))
    top = importances.head(15).sort_values()
    top.plot(kind="barh")
    plt.title("Top 15 Feature Importances — Gradient Boosting")
    plt.xlabel("Feature importance")
    plt.tight_layout()
    plt.savefig(figures_dir / "feature_importance_gradient_boosting.png", dpi=160)
    plt.close()

    # Save a compact JSON-compatible run summary.
    summary = {
        "random_state": RANDOM_STATE,
        "test_size": 0.25,
        "cv_folds": 5,
        "smote_applied_inside_training_pipeline_only": True,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "selected_model_by_cv_roc_auc": best_name,
        "best_test_roc_auc": float(metrics_df.iloc[0]["ROC_AUC"]),
        "models": metrics_df.drop(columns=["Best_Parameters"]).to_dict(orient="records"),
        "classification_report_model": best_name,
        "confusion_matrix": cm.tolist(),
    }
    return {
        "metrics": metrics_df,
        "models": fitted,
        "probabilities": probabilities,
        "best_model_name": best_name,
        "best_model": best_model,
        "X_test": X_test,
        "y_test": y_test,
        "summary": summary,
        "feature_importance": importance_df,
    }

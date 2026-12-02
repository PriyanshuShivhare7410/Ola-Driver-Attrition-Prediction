"""Run the complete Ola Driver Attrition analysis from the project root."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from data_processing import load_raw_data, build_driver_level_dataset, build_data_quality_summary
from modeling import train_models

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "ola_driver_scaler.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs"


def make_eda_plots(raw_df: pd.DataFrame, driver_df: pd.DataFrame) -> None:
    figs = OUTPUT_DIR / "figures"
    figs.mkdir(parents=True, exist_ok=True)

    # Source-level missingness: LastWorkingDate missingness is label-related,
    # not a predictor missingness problem.
    miss = raw_df.isna().sum().drop(labels=["LastWorkingDate"], errors="ignore")
    plt.figure(figsize=(9, 5))
    miss[miss > 0].sort_values().plot(kind="barh")
    plt.title("Missing Values in Source Predictors")
    plt.xlabel("Missing values")
    plt.tight_layout()
    plt.savefig(figs / "missing_values_predictors.png", dpi=160)
    plt.close()

    plt.figure(figsize=(6, 5))
    counts = driver_df["Target"].value_counts().reindex([0, 1], fill_value=0)
    plt.bar(["Retained (0)", "Left (1)"], counts.values)
    plt.title("Driver Attrition Distribution")
    plt.ylabel("Number of drivers")
    plt.tight_layout()
    plt.savefig(figs / "driver_attrition_distribution.png", dpi=160)
    plt.close()

    for col, filename, title in [
        ("Age_Mean", "age_distribution.png", "Driver Age Distribution"),
        ("Income_Mean", "income_distribution.png", "Average Monthly Income Distribution"),
        ("Total_Business_Value_Mean", "business_value_distribution.png", "Average Monthly Business Value Distribution"),
    ]:
        plt.figure(figsize=(7, 5))
        plt.hist(driver_df[col].dropna(), bins=30, edgecolor="black")
        plt.title(title)
        plt.xlabel(col)
        plt.tight_layout()
        plt.savefig(figs / filename, dpi=160)
        plt.close()

    # Survival/attrition by latest quarterly rating.
    by_rating = driver_df.groupby("Quarterly_Rating_Last")["Target"].agg(["mean", "count"])
    by_rating["attrition_pct"] = by_rating["mean"] * 100
    by_rating.reset_index().to_csv(OUTPUT_DIR / "tables" / "attrition_by_quarterly_rating.csv", index=False)
    plt.figure(figsize=(7, 5))
    rating_plot = by_rating.reset_index()
    plt.bar(rating_plot["Quarterly_Rating_Last"].astype(str), rating_plot["attrition_pct"])
    plt.title("Driver Attrition by Last Observed Quarterly Rating")
    plt.xlabel("Last quarterly rating")
    plt.ylabel("Attrition rate (%)")
    plt.tight_layout()
    plt.savefig(figs / "attrition_by_quarterly_rating.png", dpi=160)
    plt.close()

    # Rating movement.
    movement = driver_df.groupby("Quarterly_Rating_Increased")["Target"].agg(["mean", "count"])
    movement["attrition_pct"] = movement["mean"] * 100
    movement.reset_index().to_csv(OUTPUT_DIR / "tables" / "attrition_by_rating_movement.csv", index=False)
    plt.figure(figsize=(7, 5))
    movement_plot = movement.reset_index()
    plt.bar(movement_plot["Quarterly_Rating_Increased"].astype(str), movement_plot["attrition_pct"])
    plt.title("Driver Attrition by Quarterly Rating Movement")
    plt.xlabel("Rating increased (0 = No, 1 = Yes)")
    plt.ylabel("Attrition rate (%)")
    plt.tight_layout()
    plt.savefig(figs / "attrition_by_rating_movement.png", dpi=160)
    plt.close()

    # Income movement.
    income_movement = driver_df.groupby("Income_Increased")["Target"].agg(["mean", "count"])
    income_movement["attrition_pct"] = income_movement["mean"] * 100
    income_movement.reset_index().to_csv(OUTPUT_DIR / "tables" / "attrition_by_income_movement.csv", index=False)
    income_plot = income_movement.reset_index()
    plt.figure(figsize=(7, 5))
    plt.bar(income_plot["Income_Increased"].astype(str), income_plot["attrition_pct"])
    plt.title("Driver Attrition by Income Movement")
    plt.xlabel("Income increased (0 = No, 1 = Yes)")
    plt.ylabel("Attrition rate (%)")
    plt.tight_layout()
    plt.savefig(figs / "attrition_by_income_movement.png", dpi=160)
    plt.close()

    # Grade-level rates. Counts are exported to prevent rate-only interpretation.
    grade = driver_df.groupby("Grade_Last")["Target"].agg(["mean", "count"])
    grade["attrition_pct"] = grade["mean"] * 100
    grade.reset_index().to_csv(OUTPUT_DIR / "tables" / "attrition_by_grade.csv", index=False)
    grade_plot = grade.reset_index()
    plt.figure(figsize=(7, 5))
    plt.bar(grade_plot["Grade_Last"].astype(str), grade_plot["attrition_pct"])
    plt.title("Driver Attrition by Last Observed Grade")
    plt.xlabel("Last observed grade")
    plt.ylabel("Attrition rate (%)")
    plt.tight_layout()
    plt.savefig(figs / "attrition_by_grade.png", dpi=160)
    plt.close()

    # City-level rates, with counts retained for cautious interpretation.
    city = driver_df.groupby("City")["Target"].agg(["mean", "count"]).sort_values("mean", ascending=False)
    city.rename(columns={"mean": "attrition_rate", "count": "driver_count"}).to_csv(
        OUTPUT_DIR / "tables" / "attrition_by_city.csv"
    )
    top_city = city.head(12).reset_index()
    plt.figure(figsize=(9, 6))
    plt.barh(top_city["City"], top_city["mean"] * 100)
    plt.title("12 Highest Attrition-Rate Cities (Driver Counts Also Available)")
    plt.xlabel("Attrition rate (%)")
    plt.ylabel("City code")
    plt.tight_layout()
    plt.savefig(figs / "attrition_by_city_top12.png", dpi=160)
    plt.close()

    # Correlation heatmap for numeric derived features (descriptive, not causal).
    numeric = driver_df.select_dtypes(include="number").drop(columns=["Driver_ID"], errors="ignore")
    corr = numeric.corr(numeric_only=True)
    plt.figure(figsize=(14, 10))
    plt.imshow(corr, aspect="auto", vmin=-1, vmax=1)
    plt.colorbar(label="Correlation")
    plt.xticks(range(len(corr.columns)), corr.columns, rotation=90, fontsize=7)
    plt.yticks(range(len(corr.columns)), corr.columns, fontsize=7)
    plt.title("Correlation Heatmap — Driver-Level Numeric Features")
    plt.tight_layout()
    plt.savefig(figs / "correlation_heatmap.png", dpi=160)
    plt.close()


def main() -> None:
    (OUTPUT_DIR / "tables").mkdir(parents=True, exist_ok=True)
    raw_df = load_raw_data(DATA_PATH)
    driver_df = build_driver_level_dataset(raw_df)
    driver_df.to_csv(OUTPUT_DIR / "tables" / "driver_level_dataset.csv", index=False)

    quality = build_data_quality_summary(raw_df, driver_df)
    with (OUTPUT_DIR / "tables" / "data_quality_summary.json").open("w", encoding="utf-8") as f:
        json.dump(quality, f, indent=2)

    make_eda_plots(raw_df, driver_df)
    results = train_models(driver_df, OUTPUT_DIR, quick=False)
    with (OUTPUT_DIR / "tables" / "model_run_summary.json").open("w", encoding="utf-8") as f:
        json.dump(results["summary"], f, indent=2, default=str)

    print("\nDATA QUALITY SUMMARY")
    for key, value in quality.items():
        print(f"{key}: {value}")
    print("\nMODEL COMPARISON")
    print(results["metrics"].drop(columns=["Best_Parameters"]).to_string(index=False))
    print(f"\nModel selected by best CV ROC-AUC: {results['best_model_name']}")
    print(f"Outputs written to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

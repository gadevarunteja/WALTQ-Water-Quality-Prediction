"""
Training script for VOIS AICTE Major Project:
Water Quality Prediction and Analysis Using Machine Learning.

Loads water_potability.csv, inspects missing values and duplicates,
trains Logistic Regression, Decision Tree, and Random Forest pipelines
using median imputation (to prevent data leakage), evaluates all models,
saves charts and confusion matrices, and exports the best model via Joblib.
"""

from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

# Paths
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "water_potability.csv"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
CHARTS_DIR = RESULTS_DIR / "charts"
CM_DIR = RESULTS_DIR / "confusion_matrices"

# Consistent white and light-blue visual theme
sns.set_theme(style="whitegrid")
BLUE_PRIMARY = "#1E6BB8"
BLUE_LIGHT = "#5FCBEF"
TEAL_ACCENT = "#2E946B"
SLATE_DARK = "#2C3C43"


def ensure_directories() -> None:
    """Create output directories if they do not exist."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    CM_DIR.mkdir(parents=True, exist_ok=True)


def inspect_dataset(df: pd.DataFrame) -> None:
    """Print dataset shape, missing values, duplicates, and class distribution."""
    print("=" * 60)
    print("DATASET INSPECTION")
    print("=" * 60)
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"Duplicate rows: {df.duplicated().sum()}")
    print("\nMissing values per column:")
    missing = df.isnull().sum()
    for col, count in missing.items():
        pct = (count / len(df)) * 100
        print(f"  {col:<18}: {count:>4} ({pct:.2f}%)")

    print("\nPotability class distribution:")
    counts = df["Potability"].value_counts().sort_index()
    for label, count in counts.items():
        name = "Non-Potable (0)" if label == 0 else "Potable (1)"
        print(f"  {name:<18}: {count:>4} ({count / len(df) * 100:.2f}%)")


def save_eda_charts(df: pd.DataFrame) -> None:
    """Generate and save exploratory dataset charts."""
    # 1. Potability class distribution
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    counts = df["Potability"].value_counts().sort_index()
    labels = ["Non-Potable (0)", "Potable (1)"]
    colors = ["#4A90D9", "#5FCBEF"]
    bars = ax.bar(labels, counts.values, color=colors, width=0.52, edgecolor=SLATE_DARK, linewidth=0.8)
    for bar, count in zip(bars, counts.values):
        pct = count / len(df) * 100
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 35,
            f"{count:,}\n({pct:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            color=SLATE_DARK,
        )
    ax.set_title("Water Potability Class Distribution", fontsize=13, fontweight="bold", color=SLATE_DARK, pad=12)
    ax.set_ylabel("Number of Samples", fontsize=10, color=SLATE_DARK)
    ax.set_ylim(0, max(counts.values) * 1.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "potability_distribution.png", dpi=200)
    plt.close()

    # 2. Missing values chart
    missing_df = df.isnull().sum().sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    bar_colors = [BLUE_PRIMARY if v > 0 else "#CBD5E1" for v in missing_df.values]
    bars = ax.barh(missing_df.index, missing_df.values, color=bar_colors, edgecolor=SLATE_DARK, linewidth=0.6)
    for bar, val in zip(bars, missing_df.values):
        if val > 0:
            pct = val / len(df) * 100
            ax.text(val + 12, bar.get_y() + bar.get_height() / 2, f"{val} ({pct:.2f}%)", va="center", fontsize=9.5, color=SLATE_DARK)
    ax.set_title("Missing Values per Feature", fontsize=13, fontweight="bold", color=SLATE_DARK, pad=12)
    ax.set_xlabel("Missing Record Count", fontsize=10, color=SLATE_DARK)
    ax.set_xlim(0, max(missing_df.values) * 1.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "missing_values.png", dpi=200)
    plt.close()

    # 3. Correlation heatmap
    fig, ax = plt.subplots(figsize=(8.2, 6.2))
    corr = df.corr(numeric_only=True)
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
        ax=ax,
        annot_kws={"size": 8.5},
    )
    ax.set_title("Feature Correlation Heatmap", fontsize=13, fontweight="bold", color=SLATE_DARK, pad=12)
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "correlation_heatmap.png", dpi=200)
    plt.close()


def build_pipelines() -> dict[str, Pipeline]:
    """Create Scikit-learn pipelines for the three classification models."""
    return {
        "Logistic Regression": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
            ]
        ),
        "Decision Tree": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("classifier", DecisionTreeClassifier(class_weight="balanced", random_state=42)),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("classifier", RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42)),
            ]
        ),
    }


def save_confusion_matrix_plot(cm: np.ndarray, model_name: str, filename: str) -> None:
    """Save an individual confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(4.8, 4.0))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Non-Potable (0)", "Potable (1)"],
        yticklabels=["Non-Potable (0)", "Potable (1)"],
        annot_kws={"size": 12, "weight": "bold"},
        ax=ax,
    )
    ax.set_title(f"{model_name}\nConfusion Matrix", fontsize=11.5, fontweight="bold", color=SLATE_DARK)
    ax.set_xlabel("Predicted Label", fontsize=10, color=SLATE_DARK)
    ax.set_ylabel("Actual Label", fontsize=10, color=SLATE_DARK)
    plt.tight_layout()
    plt.savefig(CM_DIR / filename, dpi=200)
    plt.close()


def save_combined_confusion_matrices(cms: dict[str, np.ndarray]) -> None:
    """Save a 1x3 combined confusion matrix comparison figure."""
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    for ax, (name, cm) in zip(axes, cms.items()):
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["Non-Potable (0)", "Potable (1)"],
            yticklabels=["Non-Potable (0)", "Potable (1)"],
            annot_kws={"size": 12, "weight": "bold"},
            ax=ax,
        )
        ax.set_title(name, fontsize=12, fontweight="bold", color=SLATE_DARK, pad=10)
        ax.set_xlabel("Predicted", fontsize=10, color=SLATE_DARK)
        ax.set_ylabel("Actual", fontsize=10, color=SLATE_DARK)
    plt.suptitle("Confusion Matrices Across All Three Models (Test Set = 656 Samples)", fontsize=13.5, fontweight="bold", color=SLATE_DARK, y=1.02)
    plt.tight_layout()
    plt.savefig(CM_DIR / "cm_all_models.png", dpi=200, bbox_inches="tight")
    plt.close()


def save_model_comparison_chart(results_df: pd.DataFrame) -> None:
    """Save grouped bar chart comparing evaluation metrics across models."""
    metrics = ["Accuracy", "Precision", "Recall", "F1_Score"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1-Score"]
    melted = results_df.melt(id_vars="Model", value_vars=metrics, var_name="Metric", value_name="Score")
    melted["Metric"] = melted["Metric"].replace(dict(zip(metrics, metric_labels)))

    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    palette = ["#1E6BB8", "#5FCBEF", "#2E946B", "#94A3B8"]
    sns.barplot(data=melted, x="Metric", y="Score", hue="Model", palette=palette[:3], ax=ax, edgecolor=SLATE_DARK, linewidth=0.6)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", fontsize=8.5, padding=2, color=SLATE_DARK)
    ax.set_ylim(0, 0.82)
    ax.set_title("Model Performance Comparison on Test Set", fontsize=13, fontweight="bold", color=SLATE_DARK, pad=12)
    ax.set_ylabel("Score", fontsize=10, color=SLATE_DARK)
    ax.set_xlabel("")
    ax.legend(title="Model", frameon=True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "model_comparison.png", dpi=200)
    plt.close()


def save_feature_importance_chart(
    feature_names: list[str],
    dt_pipeline: Pipeline,
    rf_pipeline: Pipeline,
) -> pd.DataFrame:
    """Save feature importance chart for Decision Tree and Random Forest."""
    dt_imp = dt_pipeline.named_steps["classifier"].feature_importances_
    rf_imp = rf_pipeline.named_steps["classifier"].feature_importances_

    imp_df = pd.DataFrame(
        {
            "Feature": feature_names,
            "Random Forest": rf_imp,
            "Decision Tree": dt_imp,
        }
    ).sort_values("Random Forest", ascending=True)

    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    y_pos = np.arange(len(imp_df))
    height = 0.36
    ax.barh(y_pos + height / 2, imp_df["Random Forest"], height=height, label="Random Forest", color=BLUE_PRIMARY, edgecolor=SLATE_DARK, linewidth=0.5)
    ax.barh(y_pos - height / 2, imp_df["Decision Tree"], height=height, label="Decision Tree", color=BLUE_LIGHT, edgecolor=SLATE_DARK, linewidth=0.5)
    for i, rf_val in enumerate(imp_df["Random Forest"]):
        ax.text(rf_val + 0.003, i + height / 2, f"{rf_val:.3f}", va="center", fontsize=8.5, color=SLATE_DARK)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(imp_df["Feature"], fontsize=10)
    ax.set_xlim(0, max(imp_df[["Random Forest", "Decision Tree"]].max()) * 1.22)
    ax.set_xlabel("Feature Importance Score", fontsize=10, color=SLATE_DARK)
    ax.set_title("Feature Importance for Tree-Based Models", fontsize=13, fontweight="bold", color=SLATE_DARK, pad=12)
    ax.legend(frameon=True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "feature_importance.png", dpi=200)
    plt.close()

    return imp_df.sort_values("Random Forest", ascending=False).reset_index(drop=True)


def main() -> None:
    """Run complete training, evaluation, chart generation, and model export."""
    ensure_directories()

    df = pd.read_csv(DATA_PATH)
    inspect_dataset(df)
    save_eda_charts(df)

    X = df.drop("Potability", axis=1)
    y = df["Potability"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\nTrain samples: {len(X_train)}, Test samples: {len(X_test)}")

    pipelines = build_pipelines()
    rows = []
    cms = {}

    cm_filenames = {
        "Logistic Regression": "cm_logistic_regression.png",
        "Decision Tree": "cm_decision_tree.png",
        "Random Forest": "cm_random_forest.png",
    }

    print("\n" + "=" * 60)
    print("MODEL TRAINING AND EVALUATION")
    print("=" * 60)

    for name, pipe in pipelines.items():
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        cm = confusion_matrix(y_test, y_pred)
        tn, fp, fn, tp = cm.ravel()

        rows.append(
            {
                "Model": name,
                "Accuracy": round(acc, 4),
                "Precision": round(prec, 4),
                "Recall": round(rec, 4),
                "F1_Score": round(f1, 4),
                "TN": int(tn),
                "FP": int(fp),
                "FN": int(fn),
                "TP": int(tp),
            }
        )
        cms[name] = cm
        save_confusion_matrix_plot(cm, name, cm_filenames[name])
        print(f"{name:<20} | Acc={acc:.4f} | Prec={prec:.4f} | Rec={rec:.4f} | F1={f1:.4f}")

    results_df = pd.DataFrame(rows).sort_values("F1_Score", ascending=False).reset_index(drop=True)
    results_df.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)

    save_combined_confusion_matrices(cms)
    save_model_comparison_chart(results_df)
    imp_df = save_feature_importance_chart(
        list(X.columns), pipelines["Decision Tree"], pipelines["Random Forest"]
    )

    best_model_name = results_df.iloc[0]["Model"]
    best_pipeline = pipelines[best_model_name]
    best_model_path = MODELS_DIR / "best_model.joblib"
    joblib.dump(best_pipeline, best_model_path)

    print("\n" + "=" * 60)
    print(f"BEST MODEL (by F1-Score): {best_model_name}")
    print(f"Saved model to: {best_model_path}")
    print("\nTop 5 Features (Random Forest):")
    print(imp_df.head(5).to_string(index=False))
    print("=" * 60)


if __name__ == "__main__":
    main()

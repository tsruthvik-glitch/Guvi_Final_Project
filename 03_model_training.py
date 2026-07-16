"""
=============================================================================
03 - Model Training & Evaluation Pipeline
=============================================================================
This script handles:
1. Loading preprocessed data
2. Feature engineering (technical + sentiment + temporal)
3. Training ML models (Logistic Regression, Random Forest, XGBoost, LightGBM)
4. Model evaluation and comparison
5. SHAP explainability analysis
6. Saving models and reports

Usage:
    python notebooks/03_model_training.py
=============================================================================
"""

import os
import sys
import io

# Force UTF-8 output on Windows
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd
import numpy as np
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve

from src.feature_engineer import FeatureEngineer
from src.model_trainer import ModelTrainer
from src.explainer import ModelExplainer


def main():
    """Run the model training and evaluation pipeline."""
    print("=" * 70)
    print("   🤖 STEP 3: MODEL TRAINING & EVALUATION PIPELINE")
    print("=" * 70)

    # ── Configuration ──
    PROCESSED_DIR = "data/processed"
    MODELS_DIR = "models"
    REPORTS_DIR = "reports"
    PLOTS_DIR = "reports/model_plots"
    SHAP_DIR = "reports/shap_plots"
    PRIMARY_TICKER = "AAPL"

    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)
    os.makedirs(SHAP_DIR, exist_ok=True)

    # ══════════════════════════════════════════════════════════════════════
    # SECTION 1: Load Preprocessed Data
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "─" * 50)
    print("  SECTION 1: Loading Data")
    print("─" * 50)

    # Try loading merged data with sentiment
    merged_path = os.path.join(PROCESSED_DIR, f"{PRIMARY_TICKER}_with_sentiment.csv")
    processed_path = os.path.join(PROCESSED_DIR, f"{PRIMARY_TICKER}_processed.csv")

    if os.path.exists(merged_path):
        stock_df = pd.read_csv(merged_path)
        print(f"  ✅ Loaded merged data (with sentiment): {stock_df.shape}")
        has_sentiment = True
    elif os.path.exists(processed_path):
        stock_df = pd.read_csv(processed_path)
        print(f"  ✅ Loaded processed data (without sentiment): {stock_df.shape}")
        has_sentiment = False
    else:
        print("  ❌ No preprocessed data found. Run previous pipeline steps first.")
        return

    stock_df["Date"] = pd.to_datetime(stock_df["Date"])

    # Load VADER sentiment data if available
    daily_sentiment = None
    vader_path = os.path.join(PROCESSED_DIR, "daily_vader_sentiment.csv")
    if os.path.exists(vader_path):
        daily_sentiment = pd.read_csv(vader_path)
        daily_sentiment["Date"] = pd.to_datetime(daily_sentiment["Date"])
        print(f"  ✅ Loaded VADER sentiment: {daily_sentiment.shape}")

    # ══════════════════════════════════════════════════════════════════════
    # SECTION 2: Feature Engineering
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "─" * 50)
    print("  SECTION 2: Feature Engineering")
    print("─" * 50)

    engineer = FeatureEngineer()
    featured_df = engineer.engineer_all_features(stock_df, daily_sentiment)

    # Get feature names
    feature_names = engineer.get_feature_names("all")
    print(f"\n  Total features for modeling: {len(feature_names)}")

    # Save featured dataset
    featured_path = os.path.join(PROCESSED_DIR, f"{PRIMARY_TICKER}_featured.csv")
    featured_df.to_csv(featured_path, index=False)
    print(f"  💾 Saved featured dataset: {featured_df.shape}")

    # ══════════════════════════════════════════════════════════════════════
    # SECTION 3: Prepare Training Data
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "─" * 50)
    print("  SECTION 3: Preparing Training Data")
    print("─" * 50)

    trainer = ModelTrainer(models_dir=MODELS_DIR)

    X_train, X_test, X_train_scaled, X_test_scaled, y_train, y_test = trainer.prepare_data(
        featured_df, feature_names, target_col="Target", test_size=0.2
    )

    # ══════════════════════════════════════════════════════════════════════
    # SECTION 4: Train Models
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "─" * 50)
    print("  SECTION 4: Training Models")
    print("─" * 50)

    trainer.train_all_models(
        X_train, X_test, X_train_scaled, X_test_scaled, y_train, y_test
    )

    # ══════════════════════════════════════════════════════════════════════
    # SECTION 5: Cross-Validation
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "─" * 50)
    print("  SECTION 5: Cross-Validation")
    print("─" * 50)

    # Use all data for CV
    X_all = featured_df[feature_names].values
    y_all = featured_df["Target"].values

    cv_results = trainer.cross_validate(X_all, y_all, n_splits=5)

    # ══════════════════════════════════════════════════════════════════════
    # SECTION 6: Model Comparison Visualizations
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "─" * 50)
    print("  SECTION 6: Model Comparison Visualizations")
    print("─" * 50)

    # Comparison table
    comparison = trainer.get_comparison_table()
    print("\n  📊 Model Comparison:")
    print(comparison.to_string(index=False))

    # Plot 1: Model Metrics Comparison Bar Chart
    fig, ax = plt.subplots(figsize=(12, 7))
    metrics_data = []
    for name, result in trainer.results.items():
        for metric, value in result["metrics"].items():
            metrics_data.append({"Model": name, "Metric": metric.upper(), "Value": value})

    metrics_df = pd.DataFrame(metrics_data)
    models = list(trainer.results.keys())
    metrics_list = ["ACCURACY", "PRECISION", "RECALL", "F1", "ROC_AUC"]
    x = np.arange(len(metrics_list))
    width = 0.18
    colors = ["#2196F3", "#4CAF50", "#FF9800", "#9C27B0"]

    for i, model in enumerate(models):
        model_data = metrics_df[metrics_df["Model"] == model]
        values = [model_data[model_data["Metric"] == m]["Value"].values[0] for m in metrics_list]
        ax.bar(x + i * width, values, width, label=model, color=colors[i % len(colors)], edgecolor="black", alpha=0.85)

    ax.set_xlabel("Metric", fontsize=12)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Model Performance Comparison", fontsize=14, fontweight="bold")
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(metrics_list, fontsize=10)
    ax.legend(fontsize=10)
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "model_comparison.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✅ Generated model comparison chart")

    # Plot 2: ROC Curves
    fig, ax = plt.subplots(figsize=(10, 8))
    colors_roc = ["#2196F3", "#4CAF50", "#FF9800", "#9C27B0"]

    for i, (name, result) in enumerate(trainer.results.items()):
        fpr, tpr, _ = roc_curve(y_test, result["y_pred_proba"])
        auc = result["metrics"]["roc_auc"]
        ax.plot(fpr, tpr, color=colors_roc[i % len(colors_roc)],
                linewidth=2, label=f"{name} (AUC={auc:.4f})")

    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, linewidth=1, label="Random Baseline")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curves - All Models", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "roc_curves.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✅ Generated ROC curves")

    # Plot 3: Confusion Matrices
    fig, axes = plt.subplots(1, len(trainer.results), figsize=(5 * len(trainer.results), 5))
    if len(trainer.results) == 1:
        axes = [axes]

    for i, (name, result) in enumerate(trainer.results.items()):
        cm = np.array(result["confusion_matrix"])
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Down", "Up"], yticklabels=["Down", "Up"],
            ax=axes[i], cbar=False,
        )
        axes[i].set_title(f"{name}", fontsize=12, fontweight="bold")
        axes[i].set_ylabel("Actual" if i == 0 else "")
        axes[i].set_xlabel("Predicted")

    plt.suptitle("Confusion Matrices", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "confusion_matrices.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✅ Generated confusion matrices")

    # Plot 4: Feature Importance (Best Model)
    fi_df = trainer.get_feature_importance(trainer.best_model_name)
    if not fi_df.empty:
        fig, ax = plt.subplots(figsize=(10, 10))
        top_20 = fi_df.head(20)
        ax.barh(range(len(top_20)), top_20["Importance"].values, color="#2196F3", edgecolor="black")
        ax.set_yticks(range(len(top_20)))
        ax.set_yticklabels(top_20["Feature"].values, fontsize=10)
        ax.invert_yaxis()
        ax.set_xlabel("Feature Importance", fontsize=12)
        ax.set_title(f"Top 20 Features - {trainer.best_model_name}", fontsize=14, fontweight="bold")
        ax.grid(True, alpha=0.3, axis="x")
        plt.tight_layout()
        plt.savefig(os.path.join(PLOTS_DIR, "feature_importance.png"), dpi=150, bbox_inches="tight")
        plt.close()
        print("  ✅ Generated feature importance chart")

    # ══════════════════════════════════════════════════════════════════════
    # SECTION 7: SHAP Explainability
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "─" * 50)
    print("  SECTION 7: SHAP Explainability Analysis")
    print("─" * 50)

    explainer = ModelExplainer(output_dir=SHAP_DIR)

    # Use best model for SHAP
    best_model = trainer.models[trainer.best_model_name]

    # For tree-based models, use raw features
    if trainer.best_model_name == "Logistic Regression":
        X_shap = X_test_scaled
    else:
        X_shap = X_test

    try:
        explainer.compute_shap_values(
            best_model, X_shap, feature_names, trainer.best_model_name
        )

        explainer.generate_all_plots(X_shap)

        # Save SHAP importance table
        shap_importance = explainer.get_feature_importance_table()
        if not shap_importance.empty:
            shap_importance.to_csv(os.path.join(REPORTS_DIR, "shap_feature_importance.csv"), index=False)
            print(f"\n  📊 Top 10 SHAP Features:")
            print(shap_importance.head(10).to_string(index=False))

        # Category analysis
        category_summary = explainer.analyze_category_importance()
        if not category_summary.empty:
            category_summary.to_csv(os.path.join(REPORTS_DIR, "shap_category_importance.csv"), index=False)
            print(f"\n  📊 Feature Category Contributions:")
            print(category_summary.to_string())
    except Exception as e:
        print(f"  ⚠️ SHAP analysis error: {e}")
        print("  Continuing without SHAP analysis...")

    # ══════════════════════════════════════════════════════════════════════
    # SECTION 8: Save Everything
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "─" * 50)
    print("  SECTION 8: Saving Models & Results")
    print("─" * 50)

    trainer.save_models()

    # Save CV results
    cv_path = os.path.join(REPORTS_DIR, "cv_results.json")
    with open(cv_path, "w") as f:
        json.dump(cv_results, f, indent=2)
    print(f"  💾 Saved cross-validation results")

    # ══════════════════════════════════════════════════════════════════════
    # SECTION 9: Generate Model Evaluation Report
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "─" * 50)
    print("  SECTION 9: Generating Evaluation Report")
    print("─" * 50)

    report_lines = [
        "# Model Evaluation Report",
        f"\n**Generated:** {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"**Stock:** {PRIMARY_TICKER}",
        f"**Features:** {len(feature_names)}",
        f"**Training samples:** {len(X_train)}",
        f"**Test samples:** {len(X_test)}",
        f"\n## Best Model: {trainer.best_model_name}",
        f"\nF1 Score: {trainer.results[trainer.best_model_name]['metrics']['f1']:.4f}",
        f"\n## Model Comparison\n",
        "| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |",
        "|-------|----------|-----------|--------|-----|---------|",
    ]

    for name, result in trainer.results.items():
        m = result["metrics"]
        marker = " [BEST]" if name == trainer.best_model_name else ""
        report_lines.append(
            f"| {name}{marker} | {m['accuracy']:.4f} | {m['precision']:.4f} | "
            f"{m['recall']:.4f} | {m['f1']:.4f} | {m['roc_auc']:.4f} |"
        )

    report_lines.extend([
        f"\n## Cross-Validation Results (5-fold TimeSeriesSplit)\n",
        "| Model | Accuracy (mean±std) | F1 (mean±std) | ROC-AUC (mean±std) |",
        "|-------|---------------------|---------------|---------------------|",
    ])

    for name, cv in cv_results.items():
        report_lines.append(
            f"| {name} | {cv['accuracy']['mean']:.4f}±{cv['accuracy']['std']:.4f} | "
            f"{cv['f1']['mean']:.4f}±{cv['f1']['std']:.4f} | "
            f"{cv['roc_auc']['mean']:.4f}±{cv['roc_auc']['std']:.4f} |"
        )

    if not fi_df.empty:
        report_lines.extend([
            f"\n## Top 15 Important Features ({trainer.best_model_name})\n",
            "| Rank | Feature | Importance |",
            "|------|---------|------------|",
        ])
        for idx, row in fi_df.head(15).iterrows():
            report_lines.append(f"| {idx + 1} | {row['Feature']} | {row['Importance']:.6f} |")

    report_text = "\n".join(report_lines)
    report_path = os.path.join(REPORTS_DIR, "model_evaluation_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_text)
    print(f"  💾 Saved evaluation report: {report_path}")

    # ── Final Summary ──
    print("\n" + "=" * 70)
    print("   ✅ MODEL TRAINING & EVALUATION COMPLETE")
    print("=" * 70)
    print(f"\n   🏆 Best Model: {trainer.best_model_name}")
    best = trainer.results[trainer.best_model_name]["metrics"]
    print(f"      Accuracy:  {best['accuracy']:.4f}")
    print(f"      F1 Score:  {best['f1']:.4f}")
    print(f"      ROC-AUC:   {best['roc_auc']:.4f}")
    print(f"\n   📁 Models saved to: {MODELS_DIR}/")
    print(f"   📁 Reports saved to: {REPORTS_DIR}/")
    print(f"   📁 Plots saved to: {PLOTS_DIR}/")
    print(f"   📁 SHAP plots saved to: {SHAP_DIR}/")
    print("=" * 70)


if __name__ == "__main__":
    main()

"""
Explainer Module
=================
Uses SHAP (SHapley Additive exPlanations) to provide interpretable
explanations for model predictions and feature importance analysis.
"""

import os
import pandas as pd
import numpy as np
import shap
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for saving plots
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings("ignore")


class ModelExplainer:
    """
    Provides SHAP-based explanations for financial prediction models.
    """

    def __init__(self, output_dir: str = "reports/shap_plots"):
        self.output_dir = output_dir
        self.explainer = None
        self.shap_values = None
        self.feature_names = None
        os.makedirs(output_dir, exist_ok=True)

    def compute_shap_values(
        self,
        model,
        X_test: np.ndarray,
        feature_names: list,
        model_name: str = "Model",
    ):
        """
        Compute SHAP values for a given model.

        Uses TreeExplainer for tree-based models (fast),
        falls back to KernelExplainer for others.
        """
        print(f"Computing SHAP values for {model_name}...")

        self.feature_names = feature_names

        # Create SHAP explainer based on model type
        try:
            # Tree-based models (Random Forest, XGBoost, LightGBM)
            self.explainer = shap.TreeExplainer(model)
            self.shap_values = self.explainer.shap_values(X_test)

            # Handle different SHAP output formats:
            # - list of arrays (older SHAP): [array_class0, array_class1]
            # - 3D array (newer SHAP): (n_samples, n_features, n_classes)
            # - 2D array: (n_samples, n_features) — already correct
            if isinstance(self.shap_values, list):
                # List of arrays — take class 1 (price goes up)
                self.shap_values = self.shap_values[1]
            elif isinstance(self.shap_values, np.ndarray) and self.shap_values.ndim == 3:
                # 3D array (n_samples, n_features, n_classes) — take class 1
                self.shap_values = self.shap_values[:, :, 1]

        except Exception:
            # Fallback to KernelExplainer (works for any model, slower)
            print("  Using KernelExplainer (may take longer)...")
            # Use a sample for background data
            background = shap.sample(X_test, min(100, len(X_test)))
            self.explainer = shap.KernelExplainer(model.predict_proba, background)
            self.shap_values = self.explainer.shap_values(
                X_test[:min(200, len(X_test))]
            )
            if isinstance(self.shap_values, list):
                self.shap_values = self.shap_values[1]
            elif isinstance(self.shap_values, np.ndarray) and self.shap_values.ndim == 3:
                self.shap_values = self.shap_values[:, :, 1]

        # Ensure 2D
        if self.shap_values.ndim != 2:
            print(f"  Warning: Unexpected SHAP shape {self.shap_values.shape}, attempting reshape...")
            if self.shap_values.ndim == 3:
                self.shap_values = self.shap_values[:, :, -1]

        print(f"  SHAP values computed: {self.shap_values.shape}")

        return self.shap_values

    def plot_summary(self, X_test: np.ndarray, save: bool = True):
        """Create SHAP summary plot (beeswarm plot)."""
        print("📊 Generating SHAP summary plot...")

        fig, ax = plt.subplots(figsize=(12, 8))
        shap.summary_plot(
            self.shap_values,
            X_test[:len(self.shap_values)],
            feature_names=self.feature_names,
            show=False,
            max_display=20,
        )
        plt.title("SHAP Feature Importance (Top 20 Features)", fontsize=14, pad=15)
        plt.tight_layout()

        if save:
            path = os.path.join(self.output_dir, "shap_summary.png")
            plt.savefig(path, dpi=150, bbox_inches="tight")
            print(f"  ✅ Saved to {path}")

        plt.close()

    def plot_bar_importance(self, X_test: np.ndarray, save: bool = True):
        """Create SHAP bar plot of mean absolute SHAP values."""
        print("📊 Generating SHAP bar importance plot...")

        fig, ax = plt.subplots(figsize=(12, 8))
        shap.summary_plot(
            self.shap_values,
            X_test[:len(self.shap_values)],
            feature_names=self.feature_names,
            plot_type="bar",
            show=False,
            max_display=20,
        )
        plt.title("Mean |SHAP Value| - Feature Importance", fontsize=14, pad=15)
        plt.tight_layout()

        if save:
            path = os.path.join(self.output_dir, "shap_bar_importance.png")
            plt.savefig(path, dpi=150, bbox_inches="tight")
            print(f"  ✅ Saved to {path}")

        plt.close()

    def plot_dependence(
        self,
        feature_name: str,
        X_test: np.ndarray,
        interaction_feature: str = None,
        save: bool = True,
    ):
        """Create SHAP dependence plot for a specific feature."""
        print(f"📊 Generating SHAP dependence plot for {feature_name}...")

        if feature_name not in self.feature_names:
            print(f"  ⚠️ Feature '{feature_name}' not found")
            return

        feature_idx = self.feature_names.index(feature_name)

        fig, ax = plt.subplots(figsize=(10, 6))

        interaction_idx = None
        if interaction_feature and interaction_feature in self.feature_names:
            interaction_idx = self.feature_names.index(interaction_feature)

        shap.dependence_plot(
            feature_idx,
            self.shap_values,
            X_test[:len(self.shap_values)],
            feature_names=self.feature_names,
            interaction_index=interaction_idx,
            show=False,
            ax=ax,
        )
        plt.title(f"SHAP Dependence: {feature_name}", fontsize=14)
        plt.tight_layout()

        if save:
            safe_name = feature_name.replace("/", "_").replace(" ", "_")
            path = os.path.join(self.output_dir, f"shap_dependence_{safe_name}.png")
            plt.savefig(path, dpi=150, bbox_inches="tight")
            print(f"  ✅ Saved to {path}")

        plt.close()

    def plot_force_single(
        self,
        X_test: np.ndarray,
        index: int = 0,
        save: bool = True,
    ):
        """Create SHAP force plot for a single prediction."""
        print(f"📊 Generating SHAP force plot for sample {index}...")

        if self.explainer is None:
            print("  ⚠️ Run compute_shap_values first")
            return

        try:
            expected_value = self.explainer.expected_value
            if isinstance(expected_value, (list, np.ndarray)):
                expected_value = expected_value[1] if len(expected_value) > 1 else expected_value[0]

            force_plot = shap.force_plot(
                expected_value,
                self.shap_values[index],
                X_test[index],
                feature_names=self.feature_names,
                matplotlib=True,
                show=False,
            )

            if save:
                path = os.path.join(self.output_dir, f"shap_force_sample_{index}.png")
                plt.savefig(path, dpi=150, bbox_inches="tight")
                print(f"  ✅ Saved to {path}")

            plt.close()
        except Exception as e:
            print(f"  ⚠️ Force plot error: {e}")

    def get_feature_importance_table(self) -> pd.DataFrame:
        """Get a table of features ranked by mean absolute SHAP value."""
        if self.shap_values is None:
            return pd.DataFrame()

        mean_abs_shap = np.mean(np.abs(self.shap_values), axis=0)

        importance_df = pd.DataFrame({
            "Feature": self.feature_names[:len(mean_abs_shap)],
            "Mean_SHAP": mean_abs_shap,
            "Abs_SHAP": mean_abs_shap,
        }).sort_values("Abs_SHAP", ascending=False).reset_index(drop=True)

        # Classify feature type
        def classify_feature(name):
            technical = ["SMA", "EMA", "RSI", "MACD", "BB_", "ATR", "Volume", "OBV",
                         "High_Low", "Close_Position", "Price_SMA", "EMA_12_26"]
            sentiment = ["Compound", "Pos_", "Neg_", "Neu_", "Sentiment", "VADER",
                         "News_Volume", "Pos_Neg", "Positive", "Negative", "Neutral",
                         "Net_Sentiment", "Total_News"]
            temporal = ["Day_of_Week", "Is_Monday", "Is_Friday", "Month", "Quarter",
                        "Rolling_Volatility", "Prev_Day", "Cumulative"]

            for keyword in sentiment:
                if keyword in name:
                    return "Sentiment"
            for keyword in temporal:
                if keyword in name:
                    return "Temporal"
            for keyword in technical:
                if keyword in name:
                    return "Technical"
            return "Other"

        importance_df["Category"] = importance_df["Feature"].apply(classify_feature)

        return importance_df

    def analyze_category_importance(self) -> pd.DataFrame:
        """Analyze aggregated importance by feature category."""
        importance = self.get_feature_importance_table()
        if importance.empty:
            return pd.DataFrame()

        category_summary = importance.groupby("Category").agg(
            Total_SHAP=("Abs_SHAP", "sum"),
            Mean_SHAP=("Abs_SHAP", "mean"),
            Count=("Feature", "count"),
            Top_Feature=("Feature", "first"),
        ).sort_values("Total_SHAP", ascending=False)

        # Percentage contribution
        total = category_summary["Total_SHAP"].sum()
        category_summary["Contribution_Pct"] = (
            category_summary["Total_SHAP"] / total * 100
        ).round(1)

        return category_summary

    def generate_all_plots(self, X_test: np.ndarray, top_n_dependence: int = 5):
        """Generate all SHAP visualization plots."""
        print("\n" + "=" * 60)
        print("📊 GENERATING SHAP EXPLANABILITY PLOTS")
        print("=" * 60)

        # Summary plot
        self.plot_summary(X_test)

        # Bar importance
        self.plot_bar_importance(X_test)

        # Dependence plots for top features
        importance = self.get_feature_importance_table()
        if not importance.empty:
            top_features = importance["Feature"].head(top_n_dependence).tolist()
            for feature in top_features:
                try:
                    self.plot_dependence(feature, X_test)
                except Exception as e:
                    print(f"  ⚠️ Skipped dependence plot for {feature}: {e}")

        # Force plot for first sample
        try:
            self.plot_force_single(X_test, index=0)
        except Exception as e:
            print(f"  ⚠️ Skipped force plot: {e}")

        # Category analysis
        category_summary = self.analyze_category_importance()
        if not category_summary.empty:
            print("\n📊 Feature Category Importance:")
            print(category_summary.to_string())

        print(f"\n✅ All SHAP plots saved to: {self.output_dir}")


if __name__ == "__main__":
    print("Run this module through the pipeline scripts.")

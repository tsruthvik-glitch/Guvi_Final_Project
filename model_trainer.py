"""
Model Trainer Module
=====================
Trains and evaluates multiple ML models for stock price movement prediction.
Supports Logistic Regression, Random Forest, XGBoost, and LightGBM.
Uses time-series aware splitting to prevent data leakage.
"""

import os
import pandas as pd
import numpy as np
import joblib
import json
from datetime import datetime

from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
    roc_curve,
)
import xgboost as xgb
import lightgbm as lgb
import warnings

warnings.filterwarnings("ignore")


class ModelTrainer:
    """
    Trains and evaluates multiple ML models for binary stock movement prediction.
    """

    def __init__(self, models_dir: str = "models", random_state: int = 42):
        self.models_dir = models_dir
        self.random_state = random_state
        self.models = {}
        self.results = {}
        self.scaler = StandardScaler()
        self.best_model_name = None
        self.feature_names = []

        os.makedirs(models_dir, exist_ok=True)

    def prepare_data(
        self,
        df: pd.DataFrame,
        feature_names: list,
        target_col: str = "Target",
        test_size: float = 0.2,
    ) -> tuple:
        """
        Prepare data for training with time-series aware split.

        IMPORTANT: Uses chronological split (no shuffling) to prevent data leakage.
        """
        print("📋 Preparing data for training...")

        self.feature_names = feature_names

        # Ensure all features exist
        available_features = [f for f in feature_names if f in df.columns]
        missing_features = [f for f in feature_names if f not in df.columns]

        if missing_features:
            print(f"  ⚠️ Missing features (skipped): {missing_features[:5]}...")

        X = df[available_features].values
        y = df[target_col].values

        # Time-series split (chronological order, no shuffle)
        split_idx = int(len(X) * (1 - test_size))
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]

        # Scale features (fit on training data only)
        self.scaler.fit(X_train)
        X_train_scaled = self.scaler.transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        self.feature_names = available_features

        print(f"  ✅ Training set: {X_train.shape[0]} samples")
        print(f"  ✅ Test set: {X_test.shape[0]} samples")
        print(f"  ✅ Features: {X_train.shape[1]}")
        print(f"  📊 Train target distribution: {np.mean(y_train):.2%} positive")
        print(f"  📊 Test target distribution: {np.mean(y_test):.2%} positive")

        return X_train, X_test, X_train_scaled, X_test_scaled, y_train, y_test

    def _define_models(self) -> dict:
        """Define the models to train."""
        models = {
            "Logistic Regression": LogisticRegression(
                max_iter=1000,
                random_state=self.random_state,
                C=1.0,
                solver="lbfgs",
            ),
            "Random Forest": RandomForestClassifier(
                n_estimators=200,
                max_depth=10,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=self.random_state,
                n_jobs=-1,
            ),
            "XGBoost": xgb.XGBClassifier(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=self.random_state,
                eval_metric="logloss",
                use_label_encoder=False,
            ),
            "LightGBM": lgb.LGBMClassifier(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=self.random_state,
                verbose=-1,
            ),
        }
        return models

    def train_all_models(
        self,
        X_train,
        X_test,
        X_train_scaled,
        X_test_scaled,
        y_train,
        y_test,
    ):
        """
        Train all models and evaluate performance.
        """
        print("\n" + "=" * 60)
        print("🤖 MODEL TRAINING")
        print("=" * 60)

        model_definitions = self._define_models()

        for name, model in model_definitions.items():
            print(f"\n{'─' * 40}")
            print(f"  Training: {name}")
            print(f"{'─' * 40}")

            # Use scaled data for Logistic Regression, raw for tree-based
            if name == "Logistic Regression":
                X_tr, X_te = X_train_scaled, X_test_scaled
            else:
                X_tr, X_te = X_train, X_test

            # Train
            model.fit(X_tr, y_train)

            # Predict
            y_pred = model.predict(X_te)
            y_pred_proba = model.predict_proba(X_te)[:, 1]

            # Evaluate
            metrics = self._evaluate_model(y_test, y_pred, y_pred_proba)

            # Store results
            self.models[name] = model
            self.results[name] = {
                "metrics": metrics,
                "y_pred": y_pred,
                "y_pred_proba": y_pred_proba,
                "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
            }

            # Print results
            print(f"  Accuracy:  {metrics['accuracy']:.4f}")
            print(f"  Precision: {metrics['precision']:.4f}")
            print(f"  Recall:    {metrics['recall']:.4f}")
            print(f"  F1 Score:  {metrics['f1']:.4f}")
            print(f"  ROC-AUC:   {metrics['roc_auc']:.4f}")

        # Determine best model (by F1 score)
        best_name = max(self.results, key=lambda k: self.results[k]["metrics"]["f1"])
        self.best_model_name = best_name

        print(f"\n{'=' * 60}")
        print(f"🏆 Best Model: {best_name} (F1: {self.results[best_name]['metrics']['f1']:.4f})")
        print(f"{'=' * 60}")

    def _evaluate_model(self, y_true, y_pred, y_pred_proba) -> dict:
        """Calculate evaluation metrics."""
        return {
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "f1": f1_score(y_true, y_pred, zero_division=0),
            "roc_auc": roc_auc_score(y_true, y_pred_proba),
        }

    def cross_validate(
        self, X, y, n_splits: int = 5
    ) -> dict:
        """
        Perform time-series cross-validation for model robustness assessment.
        """
        print("\n📊 Running Time-Series Cross-Validation...")

        tscv = TimeSeriesSplit(n_splits=n_splits)
        cv_results = {}

        for name, model in self._define_models().items():
            scores = {"accuracy": [], "f1": [], "roc_auc": []}

            for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):
                X_tr, X_val = X[train_idx], X[val_idx]
                y_tr, y_val = y[train_idx], y[val_idx]

                # Scale for Logistic Regression
                if name == "Logistic Regression":
                    scaler = StandardScaler()
                    X_tr = scaler.fit_transform(X_tr)
                    X_val = scaler.transform(X_val)

                model.fit(X_tr, y_tr)
                y_pred = model.predict(X_val)
                y_proba = model.predict_proba(X_val)[:, 1]

                scores["accuracy"].append(accuracy_score(y_val, y_pred))
                scores["f1"].append(f1_score(y_val, y_pred, zero_division=0))
                scores["roc_auc"].append(roc_auc_score(y_val, y_proba))

            cv_results[name] = {
                metric: {
                    "mean": np.mean(values),
                    "std": np.std(values),
                }
                for metric, values in scores.items()
            }

            print(f"  {name}:")
            print(f"    Accuracy: {cv_results[name]['accuracy']['mean']:.4f} ± {cv_results[name]['accuracy']['std']:.4f}")
            print(f"    F1:       {cv_results[name]['f1']['mean']:.4f} ± {cv_results[name]['f1']['std']:.4f}")
            print(f"    ROC-AUC:  {cv_results[name]['roc_auc']['mean']:.4f} ± {cv_results[name]['roc_auc']['std']:.4f}")

        return cv_results

    def get_feature_importance(self, model_name: str = None) -> pd.DataFrame:
        """Get feature importance from tree-based models."""
        if model_name is None:
            model_name = self.best_model_name

        model = self.models.get(model_name)
        if model is None:
            return pd.DataFrame()

        if hasattr(model, "feature_importances_"):
            importance = model.feature_importances_
        elif hasattr(model, "coef_"):
            importance = np.abs(model.coef_[0])
        else:
            return pd.DataFrame()

        fi_df = pd.DataFrame({
            "Feature": self.feature_names[:len(importance)],
            "Importance": importance,
        }).sort_values("Importance", ascending=False)

        return fi_df

    def save_models(self):
        """Save all trained models and metadata."""
        print("\n💾 Saving models...")

        for name, model in self.models.items():
            filename = name.lower().replace(" ", "_") + ".joblib"
            filepath = os.path.join(self.models_dir, filename)
            joblib.dump(model, filepath)
            print(f"  ✅ {name} → {filepath}")

        # Save scaler
        scaler_path = os.path.join(self.models_dir, "scaler.joblib")
        joblib.dump(self.scaler, scaler_path)
        print(f"  ✅ Scaler → {scaler_path}")

        # Save feature names
        features_path = os.path.join(self.models_dir, "feature_names.json")
        with open(features_path, "w") as f:
            json.dump(self.feature_names, f, indent=2)
        print(f"  ✅ Feature names → {features_path}")

        # Save results summary
        results_summary = {}
        for name, result in self.results.items():
            results_summary[name] = result["metrics"]

        results_path = os.path.join(self.models_dir, "results_summary.json")
        with open(results_path, "w") as f:
            json.dump(results_summary, f, indent=2)
        print(f"  ✅ Results → {results_path}")

        # Save metadata
        metadata = {
            "best_model": self.best_model_name,
            "training_date": datetime.now().isoformat(),
            "n_features": len(self.feature_names),
            "results": results_summary,
        }
        metadata_path = os.path.join(self.models_dir, "metadata.json")
        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=2)
        print(f"  ✅ Metadata → {metadata_path}")

    def load_model(self, model_name: str):
        """Load a saved model."""
        filename = model_name.lower().replace(" ", "_") + ".joblib"
        filepath = os.path.join(self.models_dir, filename)
        return joblib.load(filepath)

    def get_comparison_table(self) -> pd.DataFrame:
        """Create a comparison table of all model results."""
        rows = []
        for name, result in self.results.items():
            row = {"Model": name}
            row.update(result["metrics"])
            rows.append(row)

        comparison = pd.DataFrame(rows)
        comparison = comparison.sort_values("f1", ascending=False).reset_index(drop=True)

        # Format as percentages
        metric_cols = ["accuracy", "precision", "recall", "f1", "roc_auc"]
        for col in metric_cols:
            comparison[col] = comparison[col].map(lambda x: f"{x:.4f}")

        return comparison

    def get_roc_data(self, y_test) -> dict:
        """Get ROC curve data for all models."""
        roc_data = {}
        for name, result in self.results.items():
            fpr, tpr, thresholds = roc_curve(y_test, result["y_pred_proba"])
            roc_data[name] = {
                "fpr": fpr.tolist(),
                "tpr": tpr.tolist(),
                "auc": result["metrics"]["roc_auc"],
            }
        return roc_data


if __name__ == "__main__":
    print("Run this module through the pipeline scripts.")

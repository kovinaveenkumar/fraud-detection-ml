"""Train and evaluate fraud-detection models on imbalanced transaction data.

Compares Logistic Regression, Random Forest, and Gradient Boosting, with class
imbalance handled via class weighting. Reports Precision, Recall, F1, ROC-AUC,
and PR-AUC (the right metric for rare-event fraud), then saves the best model.
"""
import json
import os

import joblib
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from data import load_data

OUT = os.path.join(os.path.dirname(__file__), "..", "outputs")
os.makedirs(OUT, exist_ok=True)
SEED = 42


def build_models():
    return {
        "LogisticRegression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, max_depth=12, class_weight="balanced_subsample",
            n_jobs=-1, random_state=SEED),
        "GradientBoosting": GradientBoostingClassifier(random_state=SEED),
    }


def main():
    df = load_data(SEED)
    fraud_rate = df["Class"].mean()
    print(f"Rows: {len(df):,} | Fraud: {df['Class'].sum():,} ({fraud_rate:.3%})")

    X = df.drop(columns=["Class"])
    y = df["Class"].values
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=SEED)

    results = {}
    best_name, best_model, best_prauc = None, None, -1.0

    for name, clf in build_models().items():
        pipe = Pipeline([("scaler", StandardScaler()), ("clf", clf)])
        pipe.fit(X_train, y_train)
        proba = pipe.predict_proba(X_test)[:, 1]
        pred = (proba >= 0.5).astype(int)

        metrics = {
            "precision": round(precision_score(y_test, pred, zero_division=0), 4),
            "recall": round(recall_score(y_test, pred), 4),
            "f1": round(f1_score(y_test, pred), 4),
            "roc_auc": round(roc_auc_score(y_test, proba), 4),
            "pr_auc": round(average_precision_score(y_test, proba), 4),
        }
        results[name] = metrics
        print(f"\n=== {name} ===")
        for k, v in metrics.items():
            print(f"  {k:>10}: {v}")
        if metrics["pr_auc"] > best_prauc:
            best_prauc, best_name, best_model = metrics["pr_auc"], name, pipe

    print(f"\nBest model (by PR-AUC): {best_name} ({best_prauc})")
    print("\nConfusion matrix (best model, threshold=0.5):")
    cm = confusion_matrix(y_test, (best_model.predict_proba(X_test)[:, 1] >= 0.5).astype(int))
    print(cm)
    print("\n" + classification_report(y_test, best_model.predict(X_test), digits=3))

    joblib.dump(best_model, os.path.join(OUT, "model.joblib"))
    with open(os.path.join(OUT, "metrics.json"), "w") as f:
        json.dump({"fraud_rate": round(float(fraud_rate), 5),
                   "best_model": best_name, "results": results}, f, indent=2)
    print(f"\nSaved model + metrics to {OUT}/")


if __name__ == "__main__":
    main()

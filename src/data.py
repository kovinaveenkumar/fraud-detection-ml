"""Data loading for the fraud-detection pipeline.

If data/creditcard.csv (the public Kaggle credit-card fraud dataset) is present,
it is used. Otherwise a realistic, highly imbalanced synthetic transaction
dataset is generated so the project runs end-to-end with zero external setup.
"""
import os
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

REAL_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "creditcard.csv")


def load_data(random_state: int = 42) -> pd.DataFrame:
    if os.path.exists(REAL_PATH):
        print(f"Loading real dataset: {REAL_PATH}")
        return pd.read_csv(REAL_PATH)
    print("Real dataset not found - generating synthetic imbalanced transactions.")
    return _synthetic(random_state)


def _synthetic(random_state: int, n: int = 60000, fraud_rate: float = 0.0173) -> pd.DataFrame:
    X, y = make_classification(
        n_samples=n, n_features=20, n_informative=10, n_redundant=4,
        weights=[1 - fraud_rate], flip_y=0.01, class_sep=0.9,
        random_state=random_state,
    )
    cols = [f"V{i}" for i in range(1, 21)]
    df = pd.DataFrame(X, columns=cols)
    rng = np.random.default_rng(random_state)
    # Add transaction-like fields to make it read like real fraud data
    df["Amount"] = np.round(np.abs(rng.gamma(2.0, 40.0, size=n)), 2)
    df["Time"] = np.sort(rng.integers(0, 172800, size=n))  # seconds over 2 days
    df["Class"] = y  # 1 = fraud
    return df

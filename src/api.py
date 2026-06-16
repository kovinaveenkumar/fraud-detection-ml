"""Real-time fraud-scoring API (FastAPI).

Loads the trained model and exposes a /score endpoint that returns a fraud
probability and decision for a single transaction - mirroring how a fraud model
serves real-time decisions in production.

Run:  uvicorn api:app --reload   (from the src/ directory)
"""
import os
from typing import List

import joblib
from fastapi import FastAPI
from pydantic import BaseModel

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "outputs", "model.joblib")
THRESHOLD = 0.5

app = FastAPI(title="Fraud Detection API", version="1.0")
_model = None


def get_model():
    global _model
    if _model is None:
        _model = joblib.load(MODEL_PATH)
    return _model


class Transaction(BaseModel):
    # 20 anonymized features V1..V20 + Amount + Time (matches training schema)
    features: List[float]


@app.get("/")
def health():
    return {"status": "ok", "model": "fraud-detection", "threshold": THRESHOLD}


@app.post("/score")
def score(txn: Transaction):
    model = get_model()
    proba = float(model.predict_proba([txn.features])[0][1])
    return {
        "fraud_probability": round(proba, 4),
        "decision": "FLAG" if proba >= THRESHOLD else "APPROVE",
    }

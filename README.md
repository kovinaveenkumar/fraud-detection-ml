# Fraud Detection ML Pipeline

An end-to-end machine-learning pipeline that detects fraudulent transactions in
highly **imbalanced** data and serves predictions through a real-time scoring
API. Built to mirror how fraud and financial-risk models are developed and
productionized: data → featurization → model training → evaluation → serving.

## Why this project
Fraud is a rare-event problem (~2% of transactions), so accuracy is misleading
and the real challenge is catching fraud **without** drowning analysts in false
positives. This project handles class imbalance, compares models, and evaluates
on the metrics that matter for fraud — **Precision, Recall, and PR-AUC**.

## What it does
- Loads the public Kaggle credit-card fraud dataset if present, otherwise
  generates a realistic, highly imbalanced synthetic transaction dataset so the
  project runs end-to-end with **zero setup**.
- Trains and compares **Logistic Regression, Random Forest, and Gradient
  Boosting**, with class-imbalance handling via class weighting.
- Evaluates with Precision, Recall, F1, ROC-AUC, and **PR-AUC** (the right
  metric for rare-event detection), and reports a confusion matrix.
- Selects the best model by PR-AUC and saves it.
- Serves real-time predictions via a **FastAPI** `/score` endpoint.

## Results (synthetic dataset, 60,000 transactions, 2.2% fraud)
| Model | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.052 | 0.658 | 0.096 | 0.750 | 0.108 |
| **Random Forest (best)** | **0.886** | **0.348** | **0.500** | **0.878** | **0.596** |
| Gradient Boosting | 0.850 | 0.235 | 0.368 | 0.864 | 0.453 |

The Random Forest flags fraud with **89% precision** at the default threshold —
when it raises an alert, it is almost always right — and the decision threshold
can be tuned to trade precision for higher recall depending on business cost.

> Swap in the real dataset by placing `creditcard.csv` in `data/` (download from
> Kaggle: "Credit Card Fraud Detection"). The pipeline auto-detects and uses it.

## Tech stack
Python · scikit-learn · pandas · NumPy · FastAPI · joblib

## Project structure
```
fraud-detection-ml/
├── src/
│   ├── data.py     # data loading (real or synthetic)
│   ├── train.py    # train, evaluate, compare, save best model
│   └── api.py      # FastAPI real-time scoring endpoint
├── outputs/        # saved model + metrics.json
├── requirements.txt
└── README.md
```

## How to run
```bash
pip install -r requirements.txt

# 1) Train + evaluate (saves best model to outputs/)
cd src
python train.py

# 2) Serve real-time predictions
uvicorn api:app --reload
# POST a transaction (22 features: V1..V20, Amount, Time) to /score
# curl -X POST localhost:8000/score -H "Content-Type: application/json" \
#   -d '{"features":[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,50.0,12345]}'
```

## Skills demonstrated
- Handling imbalanced classification and choosing fraud-appropriate metrics
- Model comparison, feature scaling, and threshold tuning
- Writing clean, production-style Python and serving a model via a REST API
- End-to-end ML lifecycle: data → model → evaluation → deployment

## Author
Naveen Kumar Kovi — M.S. Computer Science, NJIT

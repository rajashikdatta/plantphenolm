import os
import json
import joblib
import numpy as np
from typing import List, Dict, Any, Tuple

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


def train_baseline_classifier(X, y) -> Tuple[Pipeline, LabelEncoder]:
    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    clf = Pipeline([
        ("scaler", StandardScaler(with_mean=True, with_std=True)),
        ("lr", LogisticRegression(max_iter=4000, n_jobs=-1))
    ])
    # Convert to numpy to avoid feature name mismatch warnings at inference
    X_arr = X.to_numpy() if hasattr(X, "to_numpy") else np.asarray(X)
    clf.fit(X_arr, y_enc)
    return clf, le


def predict_proba_topk(clf: Pipeline, le: LabelEncoder, X_row, k: int = 5) -> List[Dict[str, Any]]:
    # Convert to numpy to match training and avoid feature name warnings
    X_arr = X_row.to_numpy() if hasattr(X_row, "to_numpy") else np.asarray(X_row)
    probs = clf.predict_proba(X_arr)[0]
    idx = np.argsort(-probs)[:k]
    return [{"genotype": le.inverse_transform([i])[0], "prob": float(probs[i])} for i in idx]


def save_artifacts(
    out_dir: str,
    clf: Pipeline,
    le: LabelEncoder,
    schema_columns: List[str],
    feature_cols: List[str],
) -> None:
    os.makedirs(out_dir, exist_ok=True)
    joblib.dump(clf, os.path.join(out_dir, "baseline_model.pkl"))
    joblib.dump(le, os.path.join(out_dir, "label_encoder.pkl"))
    with open(os.path.join(out_dir, "schema_columns.json"), "w", encoding="utf-8") as f:
        json.dump(schema_columns, f, indent=2)
    with open(os.path.join(out_dir, "numeric_feature_cols.json"), "w", encoding="utf-8") as f:
        json.dump(feature_cols, f, indent=2)


def load_artifacts(out_dir: str):
    clf = joblib.load(os.path.join(out_dir, "baseline_model.pkl"))
    le = joblib.load(os.path.join(out_dir, "label_encoder.pkl"))
    with open(os.path.join(out_dir, "schema_columns.json"), "r", encoding="utf-8") as f:
        schema_columns = json.load(f)
    with open(os.path.join(out_dir, "numeric_feature_cols.json"), "r", encoding="utf-8") as f:
        numeric_feature_cols = json.load(f)
    return clf, le, schema_columns, numeric_feature_cols

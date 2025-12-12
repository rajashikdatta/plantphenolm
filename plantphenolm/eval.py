import json
from typing import Dict, Any, List, Tuple, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix


def topk_accuracy_from_proba(y_true: List[str], proba_topk: List[List[Dict[str, Any]]], k: int = 5) -> float:
    """
    proba_topk[i] = list of {genotype, prob}, length >= k
    """
    correct = 0
    for yt, candidates in zip(y_true, proba_topk):
        topk = [c["genotype"] for c in candidates[:k]]
        if yt in topk:
            correct += 1
    return correct / max(1, len(y_true))


def eval_classifier_predictions(y_true: List[str], y_pred: List[str]) -> Dict[str, Any]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "report": classification_report(y_true, y_pred, output_dict=True),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def answer_distribution(labels: List[str]) -> Dict[str, float]:
    s = pd.Series(labels)
    dist = (s.value_counts(normalize=True)).to_dict()
    # ensure keys exist
    dist.setdefault("yes", 0.0)
    dist.setdefault("no", 0.0)
    return {k: float(v) for k, v in dist.items()}


# ---------------- Bridge-style logical QA diagnostics ----------------

def compute_transitivity_consistency(dialogue_df: pd.DataFrame) -> Dict[str, Any]:
    """
    dialogue_df must have: dialogue_id, order_in_dialogue (1..3), llm_answer
    Consistency rule:
      if Q1==Q2==yes => expect Q3==yes
      if Q1==Q2==no  => expect Q3==no
      else undefined
    """
    eligible = 0
    consistent = 0

    for did, g in dialogue_df.groupby("dialogue_id"):
        g = g.sort_values("order_in_dialogue")
        if len(g) != 3:
            continue
        a1 = str(g.iloc[0]["llm_answer"]).lower().strip()
        a2 = str(g.iloc[1]["llm_answer"]).lower().strip()
        a3 = str(g.iloc[2]["llm_answer"]).lower().strip()

        if a1 != a2:
            continue

        eligible += 1
        if a1 == "yes" and a3 == "yes":
            consistent += 1
        elif a1 == "no" and a3 == "no":
            consistent += 1

    return {
        "eligible_dialogues": eligible,
        "consistency_rate": (consistent / eligible) if eligible > 0 else None
    }


def summarize_results_csv(path: str) -> Dict[str, Any]:
    """
    For your existing results_*.csv (from earlier logic benchmark)
    """
    df = pd.read_csv(path)
    out = {}
    for mode, g in df.groupby("mode"):
        out[mode] = {
            "overall_accuracy": float(g["correct"].mean()),
            "answer_dist": g["llm_answer"].value_counts(normalize=True).to_dict(),
            "transitivity": compute_transitivity_consistency(g),
        }
    return out

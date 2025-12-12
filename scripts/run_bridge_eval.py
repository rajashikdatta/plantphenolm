import os
import sys
import json
import argparse
import pandas as pd
from tqdm import tqdm

# Add parent directory to path so plantphenolm can be imported
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from plantphenolm.models import load_artifacts, predict_proba_topk
from plantphenolm.eval import eval_classifier_predictions, topk_accuracy_from_proba


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", type=str, default="artifacts")
    ap.add_argument("--topk", type=int, default=5)
    args = ap.parse_args()

    X_test = pd.read_csv(os.path.join(args.artifacts, "X_test.csv"), index_col=0)
    y_test = pd.read_csv(os.path.join(args.artifacts, "y_test.csv"), index_col=0).iloc[:, 0].astype(str)

    clf, le, schema_columns, numeric_feature_cols = load_artifacts(args.artifacts)

    y_pred = le.inverse_transform(clf.predict(X_test)).tolist()
    base_metrics = eval_classifier_predictions(y_test.tolist(), y_pred)

    # top-k
    topk_lists = []
    for i in range(len(X_test)):
        topk_lists.append(predict_proba_topk(clf, le, X_test.iloc[[i]], k=args.topk))
    topk_acc = topk_accuracy_from_proba(y_test.tolist(), topk_lists, k=args.topk)

    out = {
        "baseline": base_metrics,
        f"top{args.topk}_accuracy": float(topk_acc),
        "n_test": int(len(X_test)),
    }

    with open(os.path.join(args.artifacts, "bridge_eval_baseline.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

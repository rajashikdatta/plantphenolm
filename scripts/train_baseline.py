import os
import sys
import json
import argparse

# Add parent directory to path so plantphenolm can be imported
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pandas as pd

from plantphenolm.data import DataConfig, load_table, coerce_basic_types, infer_numeric_feature_cols, split_plants
from plantphenolm.features import plant_level_vectorize
from plantphenolm.models import train_baseline_classifier, save_artifacts
from plantphenolm.eval import eval_classifier_predictions
from plantphenolm.data import save_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default="Height-Width Data.xlsx")
    ap.add_argument("--artifacts", type=str, default="artifacts")
    ap.add_argument("--test_size", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    cfg = DataConfig(data_path=args.data)

    df = load_table(cfg.data_path)
    df = coerce_basic_types(df, cfg)

    numeric_feature_cols = infer_numeric_feature_cols(df, cfg)

    X_df, y = plant_level_vectorize(
        df,
        plant_col=cfg.plant_col,
        day_col=cfg.day_col,
        genotype_col=cfg.genotype_col,
        feature_cols=numeric_feature_cols,
    )

    X_train, X_test, y_train, y_test = split_plants(X_df, y, test_size=args.test_size, random_state=args.seed)

    clf, le = train_baseline_classifier(X_train, y_train)

    # Evaluate
    y_pred = le.inverse_transform(clf.predict(X_test))
    metrics = eval_classifier_predictions(y_test.tolist(), y_pred.tolist())

    os.makedirs(args.artifacts, exist_ok=True)

    # Save artifacts + schema
    save_artifacts(
        out_dir=args.artifacts,
        clf=clf,
        le=le,
        schema_columns=X_train.columns.tolist(),
        feature_cols=numeric_feature_cols,
    )

    # Save train/test splits for later scripts
    X_train.to_csv(os.path.join(args.artifacts, "X_train.csv"))
    y_train.to_csv(os.path.join(args.artifacts, "y_train.csv"))
    X_test.to_csv(os.path.join(args.artifacts, "X_test.csv"))
    y_test.to_csv(os.path.join(args.artifacts, "y_test.csv"))

    save_json(metrics, os.path.join(args.artifacts, "baseline_eval.json"))

    # Genotype profiles (centroid vectors)
    profiles = {}
    for gname, grp in X_train.join(y_train.rename("genotype")).groupby("genotype"):
        centroid = grp.drop(columns=["genotype"]).mean(axis=0)
        # store top-10 absolute centroid features for interpretability
        top = centroid.abs().sort_values(ascending=False).head(10)
        profiles[str(gname)] = {
            "top_features": [{"feature": f, "value": float(centroid[f])} for f in top.index]
        }
    with open(os.path.join(args.artifacts, "genotype_profiles.json"), "w", encoding="utf-8") as f:
        json.dump(profiles, f, indent=2)

    print("Saved artifacts to:", args.artifacts)
    print("Baseline accuracy:", metrics["accuracy"])
    print("Baseline macro-F1:", metrics["macro_f1"])


if __name__ == "__main__":
    main()

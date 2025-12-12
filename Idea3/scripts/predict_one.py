import os
import sys
import json
import argparse
import pandas as pd

# Add parent directory to path so plantphenolm can be imported
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from plantphenolm.data import DataConfig, load_table, coerce_basic_types
from plantphenolm.data import load_json
from plantphenolm.models import load_artifacts, predict_proba_topk
from plantphenolm.features import vectorize_single_plant
from plantphenolm.tools import PlantPhenoTools
from plantphenolm.agent import PlantPhenoLM, PlantPhenoLMConfig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default="Height-Width Data.xlsx")
    ap.add_argument("--artifacts", type=str, default="artifacts")
    ap.add_argument("--plant_id", type=str, default=None, help="PlantID to predict; if omitted, picks the first")
    ap.add_argument("--use_llm", type=int, default=0)
    ap.add_argument("--model", type=str, default="gpt-4o-mini")
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--nnk", type=int, default=5)
    args = ap.parse_args()

    cfg = DataConfig(data_path=args.data)
    df = load_table(cfg.data_path)
    df = coerce_basic_types(df, cfg)

    # load schema + numeric feature cols
    clf, le, schema_columns, numeric_feature_cols = load_artifacts(args.artifacts)

    # choose plant
    if args.plant_id is None:
        args.plant_id = str(df[cfg.plant_col].astype(str).iloc[0])

    dfp = df[df[cfg.plant_col].astype(str) == str(args.plant_id)].copy()
    if dfp.empty:
        raise ValueError(f"PlantID not found in data: {args.plant_id}")

    x_row = vectorize_single_plant(
        dfp,
        plant_id=str(args.plant_id),
        plant_col=cfg.plant_col,
        day_col=cfg.day_col,
        genotype_col=cfg.genotype_col,
        feature_cols=numeric_feature_cols,
        schema_columns=schema_columns,
    )

    if args.use_llm == 0:
        topk = predict_proba_topk(clf, le, x_row, k=args.topk)
        print(json.dumps({"plant_id": args.plant_id, "topk": topk}, indent=2))
        return

    # LLM mode
    X_train = pd.read_csv(os.path.join(args.artifacts, "X_train.csv"), index_col=0)
    y_train = pd.read_csv(os.path.join(args.artifacts, "y_train.csv"), index_col=0, header=None).iloc[:, 0]
    y_train.index = y_train.index.astype(str)

    tools = PlantPhenoTools(
        artifacts_dir=args.artifacts,
        X_train=X_train,
        y_train=y_train,
    )

    agent = PlantPhenoLM(
        PlantPhenoLMConfig(model_name=args.model, enable_api=True),
        tools=tools
    )

    result = agent.predict(x_row, topk_k=args.topk, nn_k=args.nnk)
    result["plant_id"] = args.plant_id
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

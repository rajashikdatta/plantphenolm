# scripts/run_kfold_eval.py
"""
Run k-fold cross-validation for robust evaluation with mean ± std reporting.
This addresses the N=9 small sample size issue.

Usage:
    python scripts/run_kfold_eval.py --data "Height-Width Data.xlsx" --k 5 --out kfold_results.csv
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import json
import pandas as pd
import numpy as np
from tqdm import tqdm
from sklearn.model_selection import KFold
from openai import OpenAI

from plantphenolm.data import DataConfig, load_table, coerce_basic_types
from plantphenolm.features import plant_level_vectorize
from plantphenolm.models import train_baseline_classifier, predict_proba_topk
from plantphenolm.retrieval import build_nn_index
from plantphenolm.agent import PlantPhenoLM, PlantPhenoLMConfig
from plantphenolm.tools import PlantPhenoTools

client = OpenAI()


def llm_choose_from_candidates(topk, mode="single"):
    """Choose genotype from candidates using LLM only (no tools)."""
    prompt = {
        "role": "user",
        "content": (
            "You must choose one genotype ONLY from this candidate list.\n"
            "Return JSON: {\"predicted_genotype\": \"...\", \"rationale\": \"...\"}\n\n"
            f"CANDIDATES:\n{json.dumps(topk, indent=2)}"
        )
    }

    def call_once(messages):
        r = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            temperature=0.0,
            max_tokens=200,
        )
        txt = r.choices[0].message.content
        try:
            obj = json.loads(txt)
        except Exception:
            i, j = txt.find("{"), txt.rfind("}")
            obj = json.loads(txt[i:j+1]) if i != -1 and j != -1 else {}
        return obj

    obj1 = call_once([{"role": "system", "content": "Return JSON only."}, prompt])
    pred1 = str(obj1.get("predicted_genotype", "")).strip()

    if mode == "single":
        return pred1

    check = {
        "role": "user",
        "content": (
            "Check if your chosen genotype is in the candidate list. "
            "If not, replace it with the closest valid candidate.\n"
            "Return JSON: {\"predicted_genotype\": \"...\", \"rationale\": \"...\"}"
        )
    }
    obj2 = call_once([
        {"role": "system", "content": "Return JSON only."},
        prompt,
        {"role": "assistant", "content": json.dumps(obj1)},
        check
    ])
    pred2 = str(obj2.get("predicted_genotype", "")).strip()
    return pred2


def decide_uncertainty_from_topk(topk, tau_prob=0.90):
    """No-tools decision: based only on top1 prob."""
    p1 = float(topk[0]["prob"]) if topk else 0.0
    return "certain" if p1 >= tau_prob else "uncertain"


def hit_at_k(gold, candidates, k):
    """Check if gold is in top-k candidates."""
    topk = [str(c["genotype"]) for c in candidates[:k]]
    return int(str(gold) in topk)


def evaluate_fold(X_train, y_train, X_test, y_test, mode, verbose=False):
    """Evaluate one fold for a specific mode."""
    # Train classifier
    clf, le = train_baseline_classifier(X_train, y_train)
    
    results = []
    
    if mode == "baseline":
        # Baseline: always commits
        for pid in X_test.index:
            row = X_test.loc[[pid]]
            topk = predict_proba_topk(clf, le, row, k=5)
            pred = topk[0]["genotype"]
            gold = str(y_test.loc[pid])
            results.append({
                "plant_id": pid,
                "pred": pred,
                "gold": gold,
                "correct": pred == gold,
                "decision": "certain",
                "confidence": float(topk[0]["prob"]),
                "hit@3": hit_at_k(gold, topk, 3),
                "hit@5": hit_at_k(gold, topk, 5),
                "candidates": json.dumps(topk),
            })
    
    elif mode in ["no_tools_single", "no_tools_multi"]:
        # No-tools LLM modes
        for pid in tqdm(X_test.index, desc=f"{mode}", disable=not verbose):
            row = X_test.loc[[pid]]
            topk = predict_proba_topk(clf, le, row, k=5)
            pred = llm_choose_from_candidates(topk, mode="multi" if "multi" in mode else "single")
            gold = str(y_test.loc[pid])
            decision = decide_uncertainty_from_topk(topk)
            results.append({
                "plant_id": pid,
                "pred": pred,
                "gold": gold,
                "correct": pred == gold,
                "decision": decision,
                "confidence": float(topk[0]["prob"]),
                "hit@3": hit_at_k(gold, topk, 3),
                "hit@5": hit_at_k(gold, topk, 5),
                "candidates": json.dumps(topk),
            })
    
    elif mode == "tools_multi":
        # Tools-based LLM mode - need to create temporary artifacts
        import tempfile
        import os
        from plantphenolm.models import save_artifacts
        from plantphenolm.retrieval import save_nn_index
        
        # Create temporary directory for artifacts
        temp_dir = tempfile.mkdtemp()
        
        # Save temporary artifacts
        save_artifacts(temp_dir, clf, le, X_train.columns.tolist(), X_train.columns.tolist())
        nn_index = build_nn_index(X_train.to_numpy(), metric="euclidean", n_neighbors=min(20, len(X_train)))
        save_nn_index(nn_index, temp_dir)
        
        # Create tools with temporary artifacts
        tools = PlantPhenoTools(artifacts_dir=temp_dir, X_train=X_train, y_train=y_train)
        agent = PlantPhenoLM(PlantPhenoLMConfig(model_name="gpt-4o-mini", enable_api=True), tools=tools)
        
        for pid in tqdm(X_test.index, desc="tools_multi", disable=not verbose):
            agent.state = {}
            row = X_test.loc[[pid]]
            out = agent.predict(row)
            pred = out.get("predicted_genotype", "")
            gold = str(y_test.loc[pid])
            candidates = out.get("candidates", [])
            evidence = out.get("evidence", {})
            neighbors = evidence.get("nearest_neighbors", [])
            results.append({
                "plant_id": pid,
                "pred": pred,
                "gold": gold,
                "correct": pred == gold,
                "decision": out.get("decision", "uncertain"),
                "confidence": float(out.get("confidence", 0.0)),
                "hit@3": hit_at_k(gold, candidates, 3),
                "hit@5": hit_at_k(gold, candidates, 5),
                "candidates": json.dumps(candidates),
                "neighbors": json.dumps(neighbors[:5]),
            })
        
        # Clean up temporary directory
        import shutil
        shutil.rmtree(temp_dir, ignore_errors=True)
    
    return pd.DataFrame(results)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, required=True)
    ap.add_argument("--k", type=int, default=5, help="Number of folds")
    ap.add_argument("--out", type=str, default="kfold_summary.csv")
    ap.add_argument("--out_all", type=str, default="kfold_results_all_modes.csv",
                    help="Output file for per-example results across all folds")
    ap.add_argument("--modes", type=str, default="all",
                    help="Comma-separated: baseline,no_tools_single,no_tools_multi,tools_multi")
    args = ap.parse_args()

    # Load and prepare data
    cfg = DataConfig(data_path=args.data)
    df = load_table(args.data)
    df = coerce_basic_types(df, cfg)
    
    X, y = plant_level_vectorize(
        df,
        plant_col=cfg.plant_col,
        day_col=cfg.day_col,
        genotype_col=cfg.genotype_col
    )
    pids = X.index.tolist()

    if args.modes == "all":
        modes = ["baseline", "no_tools_single", "no_tools_multi", "tools_multi"]
    else:
        modes = [m.strip() for m in args.modes.split(",")]

    # K-fold cross-validation
    kf = KFold(n_splits=args.k, shuffle=True, random_state=42)
    
    all_fold_results = []
    
    for fold_idx, (train_idx, test_idx) in enumerate(kf.split(pids), start=1):
        print(f"\n=== Fold {fold_idx}/{args.k} ===")
        train_pids = [pids[i] for i in train_idx]
        test_pids = [pids[i] for i in test_idx]
        
        X_train = X.loc[train_pids]
        y_train = y.loc[train_pids]
        X_test = X.loc[test_pids]
        y_test = y.loc[test_pids]
        
        for mode in modes:
            print(f"  Mode: {mode}")
            fold_results = evaluate_fold(X_train, y_train, X_test, y_test, mode, verbose=True)
            fold_results["fold"] = fold_idx
            fold_results["mode"] = mode
            all_fold_results.append(fold_results)
    
    # Aggregate results
    all_results = pd.concat(all_fold_results, ignore_index=True)
    
    # Save per-example results for plotting
    all_results.to_csv(args.out_all, index=False)
    print(f"\nSaved per-example results: {args.out_all}")
    
    # Compute summary statistics
    summary = []
    for mode in modes:
        mode_df = all_results[all_results["mode"] == mode]
        certain = mode_df[mode_df["decision"] == "certain"]
        uncertain = mode_df[mode_df["decision"] == "uncertain"]
        
        summary.append({
            "mode": mode,
            "n": len(mode_df),
            "top1_acc_mean": mode_df["correct"].mean(),
            "top1_acc_std": mode_df["correct"].std(),
            "top3_acc_mean": mode_df["hit@3"].mean(),
            "top3_acc_std": mode_df["hit@3"].std(),
            "top5_acc_mean": mode_df["hit@5"].mean(),
            "top5_acc_std": mode_df["hit@5"].std(),
            "coverage_certain_mean": (mode_df["decision"] == "certain").mean(),
            "coverage_certain_std": (mode_df["decision"] == "certain").std(),
            "acc_at_certain_mean": certain["correct"].mean() if len(certain) > 0 else None,
            "acc_at_certain_std": certain["correct"].std() if len(certain) > 0 else None,
            "top5_at_uncertain_mean": uncertain["hit@5"].mean() if len(uncertain) > 0 else None,
            "top5_at_uncertain_std": uncertain["hit@5"].std() if len(uncertain) > 0 else None,
        })
    
    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(args.out, index=False)
    print(f"\n=== K-Fold Summary (saved to {args.out}) ===")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()

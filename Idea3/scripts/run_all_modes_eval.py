# scripts/run_all_modes_eval.py
"""
Run evaluation across all modes (no_tools_single_turn, no_tools_multi_turn, tools_multi_turn)
and generate results_all_modes.csv for paper figures.

Usage:
    python scripts/run_all_modes_eval.py --data "Height-Width Data.xlsx" --artifacts artifacts --out results_all_modes.csv
"""
import os
import sys
import json
import argparse
import pandas as pd
from tqdm import tqdm
from openai import OpenAI

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from plantphenolm.data import DataConfig, load_table
from plantphenolm.models import load_artifacts, predict_proba_topk
from plantphenolm.retrieval import load_nn_index, query_nn
from plantphenolm.agent import PlantPhenoLM, PlantPhenoLMConfig
from plantphenolm.tools import PlantPhenoTools

client = OpenAI()


def llm_choose_from_candidates(topk, mode="single"):
    """
    Choose genotype from candidates using LLM only (no tools).
    topk: list of {genotype, prob}
    mode: 'single' or 'multi'
    returns: (chosen_genotype, rationale)
    """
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
            # best-effort extraction
            i, j = txt.find("{"), txt.rfind("}")
            obj = json.loads(txt[i:j+1]) if i != -1 and j != -1 else {}
        return obj

    # 1) propose
    obj1 = call_once([{"role": "system", "content": "Return JSON only."}, prompt])
    pred1 = str(obj1.get("predicted_genotype", "")).strip()

    if mode == "single":
        return pred1, str(obj1.get("rationale", "")).strip()

    # 2) self-check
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
    return pred2, str(obj2.get("rationale", "")).strip()


def decide_uncertainty_from_topk(topk, tau_prob=0.90):
    """
    No-tools decision: based only on top1 prob.
    Uses stricter threshold (0.90) since no neighbor evidence.
    """
    p1 = float(topk[0]["prob"]) if topk else 0.0
    if p1 >= tau_prob:
        return "certain", f"high_prob ({p1:.3f} >= τ_prob={tau_prob})"
    return "uncertain", f"low_prob ({p1:.3f} < τ_prob={tau_prob})"


def run_baseline_only(clf, le, X_test, y_test, plant_ids):
    """Baseline classifier predictions (no LLM). Always commits (decision=certain)."""
    results = []
    for pid in plant_ids:
        row = X_test.loc[[pid]]
        topk = predict_proba_topk(clf, le, row, k=5)
        pred = topk[0]["genotype"]
        gold = str(y_test.loc[pid])
        results.append({
            "plant_id": pid,
            "mode": "baseline_classifier",
            "gold_genotype": gold,
            "predicted_genotype": pred,
            "correct_top1": pred == gold,
            "decision": "certain",
            "decision_reason": "baseline_always_commit",
            "confidence": float(topk[0]["prob"]),
            "candidates": json.dumps(topk),
            "rationale": "baseline classifier top-1",
            "neighbors": "[]",  # No neighbors for baseline
        })
    return results


def run_llm_mode(agent, clf, le, X_test, y_test, plant_ids, mode_name, use_tools=True, multi_turn=True):
    """Run LLM-based predictions in a specific mode."""
    results = []
    for pid in tqdm(plant_ids, desc=mode_name):
        try:
            x_row = X_test.loc[[pid]]
            gold = str(y_test.loc[pid])

            # Always compute classifier candidates for a consistent base across modes
            topk = predict_proba_topk(clf, le, x_row, k=5)

            if use_tools:
                # tools_multi_turn: call PlantPhenoLM agent (tool-grounded)
                agent.state = {}  # Reset state per plant
                out = agent.predict(x_row, topk_k=5, nn_k=5)
                pred = out.get("predicted_genotype", "")
                decision = out.get("decision", "uncertain")
                decision_reason = out.get("decision_reason", "")
                confidence = float(out.get("confidence", 0.0))
                candidates = out.get("candidates", topk)
                rationale = out.get("rationale", "")
                evidence = out.get("evidence", {})
                neighbors = evidence.get("nearest_neighbors", [])
            else:
                # no-tools: let LLM pick ONLY from classifier topk
                pred, rationale = llm_choose_from_candidates(topk, mode=("multi" if multi_turn else "single"))
                decision, decision_reason = decide_uncertainty_from_topk(topk, tau_prob=0.90)
                confidence = float(topk[0]["prob"])
                candidates = topk
                neighbors = []

            results.append({
                "plant_id": pid,
                "mode": mode_name,
                "gold_genotype": gold,
                "predicted_genotype": pred,
                "correct_top1": (pred == gold),
                "decision": decision,
                "decision_reason": decision_reason,
                "confidence": confidence,
                "candidates": json.dumps(candidates),
                "rationale": rationale,
                "neighbors": json.dumps(neighbors[:5]),  # Store top 5 neighbors
            })
        except Exception as e:
            print(f"Error on {pid}: {e}")
            results.append({
                "plant_id": pid,
                "mode": mode_name,
                "gold_genotype": gold,
                "predicted_genotype": "ERROR",
                "correct_top1": False,
                "decision": "error",
                "decision_reason": str(e),
                "confidence": 0.0,
                "candidates": "[]",
                "rationale": "error",
                "neighbors": "[]",
            })
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, required=True, help="Path to Excel data file")
    ap.add_argument("--artifacts", type=str, default="artifacts")
    ap.add_argument("--out", type=str, default="results_all_modes.csv")
    ap.add_argument("--sample", type=int, default=0, help="Sample N plants (0 = all)")
    ap.add_argument("--modes", type=str, default="all",
                    help="Comma-separated modes: baseline,no_tools_single,no_tools_multi,tools_multi or 'all'")
    args = ap.parse_args()

    # Load data
    cfg = DataConfig(data_path=args.data)
    df = load_table(args.data)

    # Load artifacts
    clf, le, schema_columns, numeric_feature_cols = load_artifacts(args.artifacts)
    nn_index = load_nn_index(args.artifacts)

    X_test = pd.read_csv(os.path.join(args.artifacts, "X_test.csv"), index_col=0)
    y_test = pd.read_csv(os.path.join(args.artifacts, "y_test.csv"), index_col=0).iloc[:, 0].astype(str)
    X_train = pd.read_csv(os.path.join(args.artifacts, "X_train.csv"), index_col=0)
    y_train = pd.read_csv(os.path.join(args.artifacts, "y_train.csv"), index_col=0).iloc[:, 0].astype(str)

    plant_ids = list(X_test.index)
    if args.sample > 0:
        plant_ids = plant_ids[:args.sample]

    print(f"Evaluating {len(plant_ids)} plants...")

    # Determine which modes to run
    if args.modes == "all":
        modes = ["baseline", "no_tools_single", "no_tools_multi", "tools_multi"]
    else:
        modes = [m.strip() for m in args.modes.split(",")]

    all_results = []

    # Baseline classifier
    if "baseline" in modes:
        print("\n=== Baseline Classifier ===")
        baseline_results = run_baseline_only(clf, le, X_test, y_test, plant_ids)
        all_results.extend(baseline_results)
        acc = sum(r["correct_top1"] for r in baseline_results) / len(baseline_results)
        print(f"Baseline accuracy: {acc:.4f}")

    # LLM modes require agent
    llm_modes = [m for m in modes if m != "baseline"]
    if llm_modes:
        tools = PlantPhenoTools(
            artifacts_dir=args.artifacts,
            X_train=X_train,
            y_train=y_train,
        )
        agent = PlantPhenoLM(
            PlantPhenoLMConfig(model_name="gpt-4o-mini", enable_api=True),
            tools=tools
        )

        if "no_tools_single" in modes:
            print("\n=== No Tools, Single Turn ===")
            results = run_llm_mode(agent, clf, le, X_test, y_test, plant_ids, "no_tools_single_turn",
                                   use_tools=False, multi_turn=False)
            all_results.extend(results)
            acc = sum(r["correct_top1"] for r in results) / len(results)
            print(f"Accuracy: {acc:.4f}")

        if "no_tools_multi" in modes:
            print("\n=== No Tools, Multi Turn ===")
            results = run_llm_mode(agent, clf, le, X_test, y_test, plant_ids, "no_tools_multi_turn",
                                   use_tools=False, multi_turn=True)
            all_results.extend(results)
            acc = sum(r["correct_top1"] for r in results) / len(results)
            print(f"Accuracy: {acc:.4f}")

        if "tools_multi" in modes:
            print("\n=== Tools, Multi Turn ===")
            results = run_llm_mode(agent, clf, le, X_test, y_test, plant_ids, "tools_multi_turn",
                                   use_tools=True, multi_turn=True)
            all_results.extend(results)
            acc = sum(r["correct_top1"] for r in results) / len(results)
            print(f"Accuracy: {acc:.4f}")

    # Save results
    results_df = pd.DataFrame(all_results)
    results_df.to_csv(args.out, index=False)
    print(f"\nSaved: {args.out}")

    # Summary with selective prediction metrics
    print("\n=== Summary ===")
    results_df["is_certain"] = (results_df["decision"].astype(str).str.lower() == "certain")

    def hit_at_k(row, k=5):
        try:
            cands = json.loads(row["candidates"])
            topk = [str(c["genotype"]) for c in cands[:k]]
            return int(str(row["gold_genotype"]) in topk)
        except:
            return 0

    results_df["hit@5"] = results_df.apply(hit_at_k, axis=1)

    summary = results_df.groupby("mode").apply(lambda g: pd.Series({
        "n": len(g),
        "top1_acc": g["correct_top1"].mean(),
        "top5_acc": g["hit@5"].mean(),
        "coverage_certain": g["is_certain"].mean(),
        "acc@certain": g.loc[g["is_certain"], "correct_top1"].mean() if g["is_certain"].any() else None,
        "top5_acc@uncertain": g.loc[~g["is_certain"], "hit@5"].mean() if (~g["is_certain"]).any() else None,
    })).reset_index()
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()

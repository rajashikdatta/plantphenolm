# scripts/plot_answer_distribution.py
"""
Generate Figure: predicted vs gold label distribution per mode.
Reproduces 'model says yes/no vs ground truth yes/no' for paper.

Usage:
    python scripts/plot_answer_distribution.py --csv results_all_modes.csv --out answer_dist.png
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import pandas as pd
import matplotlib.pyplot as plt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=str, default="results_all_modes.csv",
                    help="Path to results CSV with columns: mode, gold_answer, llm_answer")
    ap.add_argument("--out", type=str, default="answer_dist.png",
                    help="Output figure path")
    ap.add_argument("--mode", type=str, default="all",
                    help="all | no_tools_single_turn | no_tools_multi_turn | tools_multi_turn")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    df["gold_answer"] = df["gold_answer"].astype(str).str.lower().str.strip()
    df["llm_answer"] = df["llm_answer"].astype(str).str.lower().str.strip()

    modes = sorted(df["mode"].unique()) if args.mode == "all" else [args.mode]

    # Build a small summary table: counts of yes/no in gold and predictions
    rows = []
    for m in modes:
        d = df[df["mode"] == m]
        gold = d["gold_answer"].value_counts()
        pred = d["llm_answer"].value_counts()
        rows.append({
            "mode": m,
            "gold_yes": int(gold.get("yes", 0)),
            "gold_no": int(gold.get("no", 0)),
            "pred_yes": int(pred.get("yes", 0)),
            "pred_no": int(pred.get("no", 0)),
        })
    s = pd.DataFrame(rows)

    # Plot: grouped bars (Gold vs Pred) per mode
    fig, ax = plt.subplots(figsize=(9, 4.8))

    x = range(len(s))
    width = 0.2
    ax.bar([i - 1.5 * width for i in x], s["gold_yes"], width=width, label="Gold: yes")
    ax.bar([i - 0.5 * width for i in x], s["gold_no"], width=width, label="Gold: no")
    ax.bar([i + 0.5 * width for i in x], s["pred_yes"], width=width, label="Pred: yes")
    ax.bar([i + 1.5 * width for i in x], s["pred_no"], width=width, label="Pred: no")

    ax.set_xticks(list(x))
    ax.set_xticklabels(s["mode"], rotation=15, ha="right")
    ax.set_ylabel("Count")
    ax.set_title("Answer Distribution (Predicted vs Gold)")
    ax.legend(loc="upper right")

    plt.tight_layout()
    plt.savefig(args.out, dpi=300)
    print(f"Saved: {args.out}")
    print(s.to_string(index=False))


if __name__ == "__main__":
    main()

# scripts/plot_topk_accuracy.py
"""
Generate top-k accuracy bar chart for k=1,3,5 by mode.
Shows that top-5 recall is high even when top-1 accuracy varies.

Usage:
    python scripts/plot_topk_accuracy.py --csv results_all_modes.csv --out topk_accuracy.png
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import json
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


def hit_at_k(row, k):
    """Check if gold genotype is in top-k candidates."""
    try:
        cands = json.loads(row["candidates"])
        topk = [str(c["genotype"]) for c in cands[:k]]
        # Handle both 'gold_genotype' and 'gold' columns
        gold = str(row.get("gold_genotype", row.get("gold", "")))
        return int(gold in topk)
    except:
        return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=str, default="results_all_modes.csv")
    ap.add_argument("--out", type=str, default="topk_accuracy.png")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)

    # Compute top-k accuracy for k=1,3,5
    # Handle both column name variations
    df["hit@1"] = df.get("correct_top1", df.get("correct", 0))
    df["hit@3"] = df.apply(lambda r: hit_at_k(r, 3), axis=1)
    df["hit@5"] = df.apply(lambda r: hit_at_k(r, 5), axis=1)

    # Aggregate by mode
    summary = df.groupby("mode").agg({
        "hit@1": "mean",
        "hit@3": "mean",
        "hit@5": "mean",
    }).reset_index()

    # Sort modes for consistent display
    mode_order = ["baseline_classifier", "no_tools_single_turn", "no_tools_multi_turn", "tools_multi_turn"]
    summary["mode"] = pd.Categorical(summary["mode"], categories=mode_order, ordered=True)
    summary = summary.sort_values("mode")

    # Plot
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(summary))
    width = 0.25

    ax.bar(x - width, summary["hit@1"], width, label="Top-1", alpha=0.9)
    ax.bar(x, summary["hit@3"], width, label="Top-3", alpha=0.9)
    ax.bar(x + width, summary["hit@5"], width, label="Top-5", alpha=0.9)

    ax.set_xlabel("Mode")
    ax.set_ylabel("Accuracy")
    ax.set_title("Top-k Accuracy by Mode")
    ax.set_xticks(x)
    ax.set_xticklabels([m.replace("_", " ").title() for m in summary["mode"]], rotation=15, ha="right")
    ax.set_ylim(0, 1.1)
    ax.legend()
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(args.out, dpi=300, bbox_inches='tight')
    print(f"Saved: {args.out}")
    print("\nTop-k Accuracy Summary:")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()

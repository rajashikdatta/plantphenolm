# scripts/plot_topk_accuracy_kfold_ci.py
"""
Generate top-k accuracy bar chart from k-fold summary with 95% confidence intervals.
Uses Wilson score interval for more accurate CI on proportions.

Usage:
    python scripts/plot_topk_accuracy_kfold_ci.py --csv kfold_summary.csv --out topk_kfold_ci.png
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import math
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


def wilson_ci(k, n, z=1.96):
    """Wilson score confidence interval for proportions."""
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    denom = 1 + z*z/n
    center = (p + z*z/(2*n)) / denom
    half = z * math.sqrt((p*(1-p) + z*z/(4*n)) / n) / denom
    return center - half, center + half


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=str, default="kfold_summary.csv")
    ap.add_argument("--out", type=str, default="topk_kfold_ci.png")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    mode_order = ["baseline", "no_tools_single", "no_tools_multi", "tools_multi"]
    df["mode"] = pd.Categorical(df["mode"], categories=mode_order, ordered=True)
    df = df.sort_values("mode")

    ks = [1, 3, 5]
    means = {k: [] for k in ks}
    errs_low = {k: [] for k in ks}
    errs_high = {k: [] for k in ks}
    labels = []

    for _, r in df.iterrows():
        n = int(r["n"])
        labels.append(r["mode"])
        for k in ks:
            m = float(r[f"top{k}_acc_mean"])
            succ = int(round(m * n))
            lo, hi = wilson_ci(succ, n)
            means[k].append(m)
            errs_low[k].append(m - lo)
            errs_high[k].append(hi - m)

    x = np.arange(len(labels))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 5))
    for idx, k in enumerate(ks):
        ax.bar(
            x + (idx-1)*width,
            means[k],
            width,
            yerr=[errs_low[k], errs_high[k]],
            capsize=4,
            label=f"Top-{k}",
            alpha=0.9
        )

    ax.set_xticks(x)
    ax.set_xticklabels([str(m).replace("_"," ").title() for m in labels], rotation=15, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Accuracy / Recall@k")
    ax.set_title("Top-k Performance (K-Fold with 95% CI)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(args.out, dpi=300, bbox_inches="tight")
    print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()

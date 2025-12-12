# scripts/plot_confidence_calibration.py
"""
Generate confidence vs correctness visualization:
1. Scatter plot: confidence vs correctness (with jitter)
2. Reliability diagram: binned confidence vs empirical accuracy

Shows whether the model's confidence scores are calibrated.

Usage:
    python scripts/plot_confidence_calibration.py --csv results_all_modes.csv --out confidence_calibration.png
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=str, default="results_all_modes.csv")
    ap.add_argument("--out", type=str, default="confidence_calibration.png")
    ap.add_argument("--mode", type=str, default="tools_multi_turn",
                    help="Mode to plot (or 'all' for combined)")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)

    if args.mode != "all":
        df = df[df["mode"] == args.mode]

    # Handle both column name variations
    correct_col = "correct_top1" if "correct_top1" in df.columns else "correct"

    # Create figure with 2 subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Subplot 1: Scatter with jitter
    correct = df[df[correct_col] == True]
    incorrect = df[df[correct_col] == False]

    jitter = 0.03
    ax1.scatter(
        correct["confidence"],
        np.ones(len(correct)) + np.random.uniform(-jitter, jitter, len(correct)),
        alpha=0.6, s=80, label="Correct", marker='o'
    )
    ax1.scatter(
        incorrect["confidence"],
        np.zeros(len(incorrect)) + np.random.uniform(-jitter, jitter, len(incorrect)),
        alpha=0.6, s=80, label="Incorrect", marker='x'
    )

    ax1.set_xlabel("Confidence (Classifier Probability)", fontsize=11)
    ax1.set_ylabel("Correctness", fontsize=11)
    ax1.set_yticks([0, 1])
    ax1.set_yticklabels(["Incorrect", "Correct"])
    ax1.set_title("Confidence vs Correctness (Jittered)", fontsize=12)
    ax1.legend()
    ax1.grid(alpha=0.3)
    ax1.set_xlim(-0.05, 1.05)

    # Subplot 2: Reliability diagram (binned)
    bins = np.linspace(0, 1, 11)  # 10 bins
    bin_centers = (bins[:-1] + bins[1:]) / 2
    bin_accuracies = []
    bin_counts = []

    for i in range(len(bins) - 1):
        mask = (df["confidence"] >= bins[i]) & (df["confidence"] < bins[i+1])
        bin_df = df[mask]
        if len(bin_df) > 0:
            bin_accuracies.append(bin_df[correct_col].mean())
            bin_counts.append(len(bin_df))
        else:
            bin_accuracies.append(0)
            bin_counts.append(0)

    # Bar plot with bin counts
    ax2.bar(bin_centers, bin_accuracies, width=0.08, alpha=0.7, 
            label="Empirical accuracy", edgecolor='black')
    
    # Perfect calibration line
    ax2.plot([0, 1], [0, 1], 'r--', linewidth=2, label="Perfect calibration")

    ax2.set_xlabel("Confidence Bin", fontsize=11)
    ax2.set_ylabel("Empirical Accuracy", fontsize=11)
    ax2.set_title("Reliability Diagram", fontsize=12)
    ax2.set_xlim(-0.05, 1.05)
    ax2.set_ylim(0, 1.05)
    ax2.legend()
    ax2.grid(alpha=0.3)

    # Add bin counts as text
    for i, (x, acc, cnt) in enumerate(zip(bin_centers, bin_accuracies, bin_counts)):
        if cnt > 0:
            ax2.text(x, acc + 0.05, f"n={cnt}", ha='center', fontsize=8)

    plt.tight_layout()
    plt.savefig(args.out, dpi=300, bbox_inches='tight')
    print(f"Saved: {args.out}")
    print(f"\nPlotted mode: {args.mode}")
    print(f"Total samples: {len(df)}")


if __name__ == "__main__":
    main()

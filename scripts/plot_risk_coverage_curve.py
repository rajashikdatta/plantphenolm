# scripts/plot_risk_coverage_curve.py
"""
Generate risk-coverage curve by sweeping certainty thresholds.
X-axis: coverage (fraction predicted as certain)
Y-axis: accuracy @ certain predictions

This is the key AAAI Bridge figure showing selective prediction quality.

Usage:
    python scripts/plot_risk_coverage_curve.py --csv results_all_modes.csv --out risk_coverage.png
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import json
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


def compute_risk_coverage(df, threshold_col="confidence", thresholds=None):
    """
    Sweep thresholds and compute (coverage, accuracy@certain) pairs.
    """
    if thresholds is None:
        thresholds = np.linspace(0.0, 1.0, 20)
    
    # Handle both column name variations
    correct_col = "correct_top1" if "correct_top1" in df.columns else "correct"
    
    points = []
    for tau in thresholds:
        certain = df[df[threshold_col] >= tau]
        if len(certain) > 0:
            coverage = len(certain) / len(df)
            accuracy = certain[correct_col].mean()
            points.append((coverage, accuracy, tau))
    
    return points


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=str, default="results_all_modes.csv")
    ap.add_argument("--out", type=str, default="risk_coverage.png")
    ap.add_argument("--modes", type=str, default="all",
                    help="Comma-separated modes or 'all'")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)

    if args.modes == "all":
        modes = df["mode"].unique()
    else:
        modes = [m.strip() for m in args.modes.split(",")]

    # Plot
    fig, ax = plt.subplots(figsize=(8, 6))

    for mode in modes:
        mode_df = df[df["mode"] == mode]
        points = compute_risk_coverage(mode_df, threshold_col="confidence")
        
        if points:
            # Sort by coverage to avoid zig-zag lines
            points = sorted(points, key=lambda x: x[0])
            coverages = [p[0] for p in points]
            accuracies = [p[1] for p in points]
            label = mode.replace("_", " ").title()
            ax.plot(coverages, accuracies, marker='o', label=label, linewidth=2, markersize=4)

    # Reference line: overall unselective accuracy
    correct_col = "correct_top1" if "correct_top1" in df.columns else "correct"
    overall_acc = df[correct_col].mean()
    ax.plot([0, 1], [overall_acc] * 2, 
            linestyle='--', color='gray', alpha=0.5, 
            label=f'Unselective accuracy ({overall_acc:.3f})')

    ax.set_xlabel("Coverage (Fraction Certain)", fontsize=12)
    ax.set_ylabel("Accuracy @ Certain", fontsize=12)
    ax.set_title("Risk-Coverage Curve: Selective Prediction Quality", fontsize=13)
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(args.out, dpi=300, bbox_inches='tight')
    print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()

# scripts/plot_entropy_vs_decision.py
"""
Plot candidate entropy vs decision (certain/uncertain).
Shows that abstention (uncertain) correlates with high entropy (ambiguity).

Entropy = -sum(p_i * log(p_i)) over top-k candidate probabilities.

Usage:
    python scripts/plot_entropy_vs_decision.py --csv results_all_modes.csv --out entropy_decision.png
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import json
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


def compute_entropy(candidates):
    """Compute Shannon entropy of candidate probabilities."""
    try:
        if isinstance(candidates, str):
            cands = json.loads(candidates)
        else:
            cands = candidates
        probs = np.array([float(c["prob"]) for c in cands])
        # Normalize to sum to 1
        probs = probs / probs.sum()
        # Remove zeros to avoid log(0)
        probs = probs[probs > 0]
        return -np.sum(probs * np.log2(probs))
    except:
        return np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=str, default="results_all_modes.csv")
    ap.add_argument("--out", type=str, default="entropy_decision.png")
    ap.add_argument("--mode", type=str, default="tools_multi_turn",
                    help="Mode to plot")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    df = df[df["mode"] == args.mode].copy()

    # Compute entropy for each prediction
    df["entropy"] = df["candidates"].apply(compute_entropy)
    df = df.dropna(subset=["entropy"])

    # Split by decision
    certain = df[df["decision"] == "certain"]
    uncertain = df[df["decision"] == "uncertain"]

    # Create figure
    fig, ax = plt.subplots(figsize=(9, 6))

    # Box plot
    data = [certain["entropy"], uncertain["entropy"]]
    labels = [f"Certain\n(n={len(certain)})", f"Uncertain\n(n={len(uncertain)})"]
    
    bp = ax.boxplot(data, labels=labels, patch_artist=True, widths=0.6)
    
    # Color boxes
    colors = ['lightgreen', 'lightcoral']
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    # Scatter overlay with jitter
    jitter = 0.15
    for i, d in enumerate([certain, uncertain], start=1):
        x = np.random.normal(i, jitter, size=len(d))
        ax.scatter(x, d["entropy"], alpha=0.5, s=60, color='black', zorder=3)

    ax.set_ylabel("Candidate Entropy (bits)", fontsize=12)
    ax.set_title(f"Candidate Entropy vs Decision\n({args.mode.replace('_', ' ').title()})", fontsize=13)
    ax.grid(axis='y', alpha=0.3)

    # Add mean lines
    for i, d in enumerate([certain, uncertain], start=1):
        mean_val = d["entropy"].mean()
        ax.hlines(mean_val, i - 0.3, i + 0.3, colors='red', linestyles='--', linewidth=2)

    plt.tight_layout()
    plt.savefig(args.out, dpi=300, bbox_inches='tight')
    print(f"Saved: {args.out}")
    print(f"\nMode: {args.mode}")
    print(f"Certain entropy: mean={certain['entropy'].mean():.3f}, median={certain['entropy'].median():.3f}")
    print(f"Uncertain entropy: mean={uncertain['entropy'].mean():.3f}, median={uncertain['entropy'].median():.3f}")


if __name__ == "__main__":
    main()

# scripts/generate_decision_card.py
"""
Generate a qualitative "decision card" figure showing:
- Candidates table (genotype/prob/score)
- Neighbor evidence
- Decision + reasoning
- Confidence

This creates a publication-quality figure for the paper.

Usage:
    python scripts/generate_decision_card.py --csv results_all_modes.csv --plant_id "Plant104-24" --out decision_card_plant104.png
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import json
import hashlib
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


def anonymize_id(plant_id):
    """Hash plant ID to prevent label leakage."""
    return hashlib.sha256(str(plant_id).encode()).hexdigest()[:10]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=str, default="results_all_modes.csv")
    ap.add_argument("--plant_id", type=str, required=True, help="PlantID to visualize")
    ap.add_argument("--mode", type=str, default="tools_multi_turn")
    ap.add_argument("--out", type=str, required=True, help="Output figure path")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    row = df[(df["plant_id"] == args.plant_id) & (df["mode"] == args.mode)]
    
    if row.empty:
        print(f"Error: Plant {args.plant_id} not found in mode {args.mode}")
        return

    row = row.iloc[0]

    # Parse data
    candidates = json.loads(row["candidates"])[:5]  # Top 5
    neighbors = json.loads(row.get("neighbors", "[]"))[:5]  # Top 5 neighbors
    gold = row["gold_genotype"]
    pred = row["predicted_genotype"]
    confidence = row["confidence"]
    decision = row["decision"]
    decision_reason = row["decision_reason"]
    correct = row["correct_top1"]
    rationale = row.get("rationale", "")

    # Create figure with more space for neighbors
    fig = plt.figure(figsize=(12, 10))
    has_neighbors = len(neighbors) > 0
    if has_neighbors:
        gs = fig.add_gridspec(5, 1, height_ratios=[1, 2, 1.5, 1.5, 0.8], hspace=0.4)
    else:
        gs = fig.add_gridspec(4, 1, height_ratios=[1, 2, 1.5, 0.8], hspace=0.4)

    # Header
    ax_header = fig.add_subplot(gs[0])
    ax_header.axis('off')
    
    status = "✓ CORRECT" if correct else "✗ INCORRECT"
    status_color = "green" if correct else "red"
    
    header_text = (
        f"Plant: {anonymize_id(args.plant_id)}\n"
        f"Predicted: {pred} | Gold: {gold} | {status}"
    )
    ax_header.text(0.5, 0.5, header_text, ha='center', va='center',
                   fontsize=12, fontweight='bold',
                   bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))

    # Candidates table
    ax_cands = fig.add_subplot(gs[1])
    ax_cands.axis('off')
    
    cand_data = []
    for i, c in enumerate(candidates, start=1):
        marker = "→" if c["genotype"] == pred else ""
        gold_marker = "★" if c["genotype"] == gold else ""
        score = c.get("score", c["prob"])
        cand_data.append([
            f"{marker} {i}",
            c["genotype"],
            f"{c['prob']:.3f}",
            f"{float(score):.2f}",
            gold_marker
        ])
    
    table = ax_cands.table(
        cellText=cand_data,
        colLabels=["Rank", "Genotype", "Prob", "Score", "Gold"],
        cellLoc='center',
        loc='center',
        bbox=[0, 0, 1, 1]
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)
    
    # Color predicted row
    for i, c in enumerate(candidates, start=1):
        if c["genotype"] == pred:
            for j in range(5):
                table[(i, j)].set_facecolor('#d4edda')

    ax_cands.set_title("Top-5 Candidates", fontsize=11, fontweight='bold', pad=10)

    # Neighbors table (if available)
    if has_neighbors:
        ax_neighbors = fig.add_subplot(gs[2])
        ax_neighbors.axis('off')
        
        neighbor_data = []
        for i, n in enumerate(neighbors, start=1):
            neighbor_data.append([
                i,
                anonymize_id(n.get("plant_id", "unknown")),
                f"{n.get('distance', 0.0):.3f}",
                n.get("genotype", "?")
            ])
        
        neighbor_table = ax_neighbors.table(
            cellText=neighbor_data,
            colLabels=["#", "Neighbor ID", "Distance", "Genotype"],
            cellLoc='center',
            loc='center',
            bbox=[0, 0, 1, 1]
        )
        neighbor_table.auto_set_font_size(False)
        neighbor_table.set_fontsize(9)
        neighbor_table.scale(1, 1.8)
        ax_neighbors.set_title("Nearest Neighbors (Evidence)", fontsize=11, fontweight='bold', pad=10)

    # Decision info
    decision_idx = 3 if has_neighbors else 2
    ax_decision = fig.add_subplot(gs[decision_idx])
    ax_decision.axis('off')
    
    decision_color = '#d4edda' if decision == "certain" else '#fff3cd'
    decision_text = (
        f"Decision: {decision.upper()}\n"
        f"Confidence: {confidence:.3f}\n"
        f"Reason: {decision_reason}\n\n"
        f"Rationale:\n{rationale[:200]}..."
    )
    
    ax_decision.text(0.5, 0.5, decision_text, ha='center', va='center',
                     fontsize=10, wrap=True,
                     bbox=dict(boxstyle='round', facecolor=decision_color, alpha=0.8))

    # Footer
    footer_idx = 4 if has_neighbors else 3
    ax_footer = fig.add_subplot(gs[footer_idx])
    ax_footer.axis('off')
    footer_text = f"Mode: {args.mode.replace('_', ' ').title()}"
    ax_footer.text(0.5, 0.5, footer_text, ha='center', va='center',
                   fontsize=9, style='italic', color='gray')

    plt.savefig(args.out, dpi=300, bbox_inches='tight')
    print(f"Saved decision card: {args.out}")


if __name__ == "__main__":
    main()

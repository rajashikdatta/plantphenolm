# PlantPhenoLM: Tool-Grounded LLM for Plant Genotype Prediction

A research project exploring **selective prediction** and **tool-augmented reasoning** in LLM-based plant phenotype-to-genotype inference. This system combines classical machine learning with large language models to make reliable predictions while knowing when to abstain.

## Overview

PlantPhenoLM addresses a fundamental challenge in AI-assisted plant science: making accurate genotype predictions from phenotypic measurements while maintaining calibrated confidence and selective prediction capabilities. The system demonstrates how tool-grounded LLMs can improve both accuracy and reliability compared to standalone approaches.

### Key Features

- **Evidence-Based Reranking**: Combines classifier probabilities with neighbor voting using distance-weighted evidence from similar plants
- **Selective Prediction**: Learns when to abstain from uncertain predictions using threshold-based certainty detection
- **Tool-Augmented Reasoning**: LLM with function-calling access to nearest-neighbor retrieval and baseline classifier
- **Privacy-Preserving**: Anonymizes plant IDs using SHA256 hashing to prevent label leakage
- **Calibrated Confidence**: Evaluates reliability through risk-coverage curves and calibration plots

## Architecture

```
Input: Phenotypic features (Height, Width, Day)
   ↓
1. Baseline Classifier (Logistic Regression)
   ↓
2. Candidate Generation (Top-k genotypes)
   ↓
3. LLM Agent (Optional: with tools)
   ├─→ Tool 1: Nearest Neighbor Retrieval
   └─→ Tool 2: Query Classifier
   ↓
4. Evidence Fusion & Reranking
   α × P(classifier) + (1-α) × P(neighbor_votes)
   ↓
5. Certainty Assessment
   ↓
Output: {prediction, confidence, decision, evidence}
```

## Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/PlantPhenoLM.git
cd PlantPhenoLM

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Set up OpenAI API key
echo "OPENAI_API_KEY=your_key_here" > .env
```

## Quick Start

### 1. Prepare Data

Place your plant phenotype dataset (Excel format) in the project root. Expected columns:
- `Plant ID`: Unique identifier
- `Genotype`: Target label
- `Height`, `Width`, `Day`: Phenotypic features

### 2. Train Baseline Model

```bash
python scripts/train_baseline.py \
    --data "Height-Width Data.xlsx" \
    --artifacts artifacts/
```

### 3. Build Retrieval Index

```bash
python scripts/build_index.py \
    --artifacts artifacts/ \
    --metric euclidean \
    --n_neighbors 20
```

### 4. Run Single Prediction

```bash
python scripts/predict_one.py \
    --artifacts artifacts/ \
    --plant_id "PLANT_001"
```

### 5. Evaluate with K-Fold Cross-Validation

```bash
python scripts/run_kfold_eval.py \
    --data "Height-Width Data.xlsx" \
    --k 5 \
    --out kfold_summary.csv \
    --out_all kfold_results_all_modes.csv
```

## Evaluation Modes

The system supports four evaluation modes for ablation studies:

1. **Baseline**: Direct classifier predictions (always "certain")
2. **No-Tools Single-Turn**: LLM chooses from candidates without tools (single prompt)
3. **No-Tools Multi-Turn**: LLM with multi-turn reasoning but no tools
4. **Tools Multi-Turn**: Full system with nearest-neighbor and classifier tools

## Visualization

Generate publication-quality figures:

```bash
# Top-k accuracy with confidence intervals
python scripts/plot_topk_accuracy_kfold_ci.py \
    --csv kfold_summary.csv \
    --out topk_kfold_ci.png

# Risk-coverage curve
python scripts/plot_risk_coverage_curve.py \
    --csv kfold_results_all_modes.csv \
    --out risk_coverage_kfold.png

# Confidence calibration
python scripts/plot_confidence_calibration.py \
    --csv kfold_results_all_modes.csv \
    --mode tools_multi \
    --out calibration_kfold.png

# Entropy analysis
python scripts/plot_entropy_vs_decision.py \
    --csv kfold_results_all_modes.csv \
    --mode tools_multi \
    --out entropy_kfold.png

# Qualitative decision card
python scripts/generate_decision_card.py \
    --csv kfold_results_all_modes.csv \
    --plant_id <anonymous_id> \
    --out decision_card.png
```

## Project Structure

```
PlantPhenoLM/
├── plantphenolm/          # Core package
│   ├── __init__.py
│   ├── data.py           # Data loading and preprocessing
│   ├── features.py       # Feature vectorization
│   ├── models.py         # Baseline classifier training
│   ├── retrieval.py      # Nearest neighbor search
│   ├── tools.py          # LLM tool definitions
│   ├── logic.py          # Reranking and certainty logic
│   ├── agent.py          # LLM agent orchestration
│   └── eval.py           # Evaluation utilities
├── scripts/               # Execution scripts
│   ├── train_baseline.py
│   ├── build_index.py
│   ├── predict_one.py
│   ├── run_all_modes_eval.py
│   ├── run_kfold_eval.py
│   ├── plot_topk_accuracy.py
│   ├── plot_topk_accuracy_kfold_ci.py
│   ├── plot_risk_coverage_curve.py
│   ├── plot_confidence_calibration.py
│   ├── plot_entropy_vs_decision.py
│   └── generate_decision_card.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Certainty Thresholds

The system uses mode-specific thresholds for selective prediction:

### Baseline
- Always predicts (no abstention)

### No-Tools Modes
- **Certain** if: `P(top_1) ≥ 0.90`

### Tools Mode
- **Certain** if either:
  - `P(top_1) ≥ 0.85` AND `vote_fraction ≥ 0.60`, OR
  - `P(top_1) ≥ 0.90` AND `probability_margin ≥ 0.20` AND `vote_fraction ≥ 0.55`

## Evidence-Based Reranking

Final candidate scores combine classifier probabilities with neighbor evidence:

```
score = α × P_classifier + (1-α) × P_neighbors

where:
  α = 0.7 (classifier weight)
  P_neighbors = Σ (1 / distance_i) × vote_i / Σ (1 / distance_i)
```

## Dependencies

- Python 3.8+
- OpenAI API (gpt-4o-mini)
- scikit-learn
- pandas
- numpy
- matplotlib
- openpyxl
- python-dotenv
- tqdm

See `requirements.txt` for specific versions.

## Citation

If you use this code in your research, please cite:

```bibtex
@inproceedings{plantphenolm2025,
  title={Tool-Grounded LLMs for Plant Genotype Prediction with Selective Prediction},
  author={[Your Name]},
  booktitle={AAAI Bridge Program},
  year={2025}
}
```

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

This work explores the intersection of classical ML, tool-augmented LLMs, and selective prediction for reliable AI-assisted plant science.

## Contact

For questions or collaborations, please open an issue or contact [your email].

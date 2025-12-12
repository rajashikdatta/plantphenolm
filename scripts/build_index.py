import os
import sys
import argparse
import pandas as pd

# Add parent directory to path so plantphenolm can be imported
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from plantphenolm.retrieval import build_nn_index, save_nn_index


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", type=str, default="artifacts")
    ap.add_argument("--metric", type=str, default="euclidean")
    ap.add_argument("--n_neighbors", type=int, default=20)
    args = ap.parse_args()

    X_train_path = os.path.join(args.artifacts, "X_train.csv")
    if not os.path.exists(X_train_path):
        raise FileNotFoundError("Run train_baseline.py first to create X_train.csv")

    X_train = pd.read_csv(X_train_path, index_col=0)
    nn = build_nn_index(X_train.values, metric=args.metric, n_neighbors=args.n_neighbors)
    save_nn_index(nn, args.artifacts)

    print("Saved NN index to:", os.path.join(args.artifacts, "nn_index.pkl"))


if __name__ == "__main__":
    main()

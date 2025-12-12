import os
import joblib
from typing import List, Dict, Any

import numpy as np
from sklearn.neighbors import NearestNeighbors


def build_nn_index(X_train, metric: str = "euclidean", n_neighbors: int = 20) -> NearestNeighbors:
    nn = NearestNeighbors(metric=metric, n_neighbors=n_neighbors)
    nn.fit(X_train)
    return nn


def query_nn(nn: NearestNeighbors, X_train, train_ids: List[str], x_row, k: int = 5, exclude_plant_id: str = None) -> List[Dict[str, Any]]:
    # Query more neighbors to account for filtering
    query_k = k * 2 if exclude_plant_id else k
    dists, idxs = nn.kneighbors(x_row, n_neighbors=min(query_k, len(train_ids)))
    out = []
    for dist, idx in zip(dists[0], idxs[0]):
        plant_id = str(train_ids[idx])
        # Filter out self-neighbor to prevent leakage
        if exclude_plant_id and plant_id == exclude_plant_id:
            continue
        out.append({"plant_id": plant_id, "distance": float(dist)})
        if len(out) >= k:
            break
    return out


def save_nn_index(nn: NearestNeighbors, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    joblib.dump(nn, os.path.join(out_dir, "nn_index.pkl"))


def load_nn_index(out_dir: str) -> NearestNeighbors:
    return joblib.load(os.path.join(out_dir, "nn_index.pkl"))

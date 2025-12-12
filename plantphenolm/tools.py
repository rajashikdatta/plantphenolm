import os
import json
import hashlib
from typing import Dict, Any, List, Optional

import pandas as pd

from .models import load_artifacts, predict_proba_topk
from .retrieval import load_nn_index, query_nn


def _anonymize_plant_id(pid: str) -> str:
    """Anonymize plant ID to prevent label leakage through ID naming."""
    return hashlib.sha256(pid.encode("utf-8")).hexdigest()[:10]


class PlantPhenoTools:
    """
    Exposes deterministic tools for the LLM (and for non-LLM inference):
      - top-k genotype prediction from a plant vector
      - nearest-neighbor retrieval for evidence
      - genotype profiles (centroids) for interpretability
    """

    def __init__(
        self,
        artifacts_dir: str,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        genotype_profiles: Optional[Dict[str, Any]] = None,
    ):
        self.artifacts_dir = artifacts_dir
        self.clf, self.le, self.schema_columns, self.numeric_feature_cols = load_artifacts(artifacts_dir)
        self.nn = load_nn_index(artifacts_dir)

        self.X_train = X_train
        self.y_train = y_train

        if genotype_profiles is None:
            profiles_path = os.path.join(artifacts_dir, "genotype_profiles.json")
            if os.path.exists(profiles_path):
                with open(profiles_path, "r", encoding="utf-8") as f:
                    genotype_profiles = json.load(f)
            else:
                genotype_profiles = {}

        self.genotype_profiles = genotype_profiles

    def get_topk_genotypes(self, x_row_df: pd.DataFrame, k: int = 5) -> List[Dict[str, Any]]:
        return predict_proba_topk(self.clf, self.le, x_row_df, k=k)

    def get_nearest_plants(self, x_row_df: pd.DataFrame, k: int = 5, exclude_plant_id: str = None) -> List[Dict[str, Any]]:
        return query_nn(
            self.nn,
            self.X_train.values,
            self.X_train.index.astype(str).tolist(),
            x_row_df.values,
            k=k,
            exclude_plant_id=exclude_plant_id,
        )

    def attach_neighbor_labels(self, neighbors: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        out = []
        y = self.y_train.copy()
        y.index = y.index.astype(str)
        for n in neighbors:
            pid = str(n["plant_id"])
            out.append({
                "plant_id": _anonymize_plant_id(pid),  # anonymized to prevent label leakage
                "distance": float(n["distance"]),
                "genotype": str(y.loc[pid]) if pid in y.index else "UNKNOWN",
            })
        return out

    def get_genotype_profile(self, genotype: str) -> Dict[str, Any]:
        """
        Returns a centroid/profile if available (top important aggregated features etc.).
        """
        return self.genotype_profiles.get(genotype, {})

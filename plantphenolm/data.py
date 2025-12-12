import os
import json
from dataclasses import dataclass
from typing import Optional, Tuple, List, Dict

import pandas as pd
from sklearn.model_selection import train_test_split


@dataclass
class DataConfig:
    data_path: str = "Height-Width Data.xlsx"
    plant_col: str = "PlantID"
    day_col: str = "Day"
    genotype_col: str = "Category"


def load_table(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Data file not found: {path}")

    lower = path.lower()
    if lower.endswith(".xlsx") or lower.endswith(".xls"):
        df = pd.read_excel(path)
    elif lower.endswith(".csv"):
        df = pd.read_csv(path)
    else:
        raise ValueError(f"Unsupported file type: {path}")

    return df


def coerce_basic_types(df: pd.DataFrame, cfg: DataConfig) -> pd.DataFrame:
    df = df.copy()
    if cfg.day_col in df.columns:
        # Extract numeric day from strings like "005.png" or handle already numeric values
        if df[cfg.day_col].dtype == 'object':
            df[cfg.day_col] = df[cfg.day_col].astype(str).str.extract(r'(\d+)')[0]
        df[cfg.day_col] = pd.to_numeric(df[cfg.day_col], errors="coerce")
        df = df[df[cfg.day_col].notna()]
        df[cfg.day_col] = df[cfg.day_col].astype(int)

    if cfg.plant_col in df.columns:
        # keep as string for robustness
        df[cfg.plant_col] = df[cfg.plant_col].astype(str)

    if cfg.genotype_col in df.columns:
        df[cfg.genotype_col] = df[cfg.genotype_col].astype(str).str.strip()
        # Normalize labels: remove trailing .0 for cleaner representation (3.0 -> 3)
        df[cfg.genotype_col] = df[cfg.genotype_col].str.replace(r'\.0$', '', regex=True)

    return df


def infer_numeric_feature_cols(df: pd.DataFrame, cfg: DataConfig) -> List[str]:
    excluded = {cfg.plant_col, cfg.day_col, cfg.genotype_col}
    cols = []
    for c in df.columns:
        if c in excluded:
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            cols.append(c)
        else:
            # try coercion
            s = pd.to_numeric(df[c], errors="coerce")
            if s.notna().sum() > 0:
                cols.append(c)
    return cols


def split_plants(
    X_df: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    idx = X_df.index.to_numpy()
    y_aligned = y.loc[X_df.index]

    train_idx, test_idx = train_test_split(
        idx,
        test_size=test_size,
        random_state=random_state,
        stratify=y_aligned,
    )
    X_train = X_df.loc[train_idx]
    X_test = X_df.loc[test_idx]
    y_train = y_aligned.loc[train_idx]
    y_test = y_aligned.loc[test_idx]
    return X_train, X_test, y_train, y_test


def save_json(obj: Dict, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def load_json(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

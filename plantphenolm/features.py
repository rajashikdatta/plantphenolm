import numpy as np
import pandas as pd
from typing import List, Tuple, Optional


def plant_level_vectorize(
    df: pd.DataFrame,
    plant_col: str = "PlantID",
    day_col: str = "DayNumber",
    genotype_col: str = "Category",
    feature_cols: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Convert per-day phenotype rows into a fixed-length per-plant vector.

    Returns:
      X_df: index = PlantID, columns = aggregated features
      y: genotype per PlantID
    """
    if feature_cols is None:
        excluded = {plant_col, day_col, genotype_col}
        feature_cols = [c for c in df.columns if c not in excluded]
        feature_cols = [c for c in feature_cols if pd.to_numeric(df[c], errors="coerce").notna().sum() > 0]

    rows = []
    labels = []

    for pid, g in df.groupby(plant_col):
        g = g.sort_values(day_col)

        y = g[genotype_col].iloc[0] if genotype_col in g.columns else None
        feats = {plant_col: pid}

        for f in feature_cols:
            s = pd.to_numeric(g[f], errors="coerce").dropna().to_numpy()
            if len(s) == 0:
                continue

            feats[f"{f}_mean"] = float(np.mean(s))
            feats[f"{f}_std"] = float(np.std(s))
            feats[f"{f}_min"] = float(np.min(s))
            feats[f"{f}_max"] = float(np.max(s))
            feats[f"{f}_first"] = float(s[0])
            feats[f"{f}_last"] = float(s[-1])
            feats[f"{f}_slope"] = float((s[-1] - s[0]) / max(1, (len(s) - 1)))
            feats[f"{f}_range"] = float(np.max(s) - np.min(s))

        rows.append(feats)
        labels.append(y)

    X_df = pd.DataFrame(rows).set_index(plant_col).fillna(0.0)
    y = pd.Series(labels, index=X_df.index, name=genotype_col)
    return X_df, y


def vectorize_single_plant(
    df_single_plant: pd.DataFrame,
    plant_id: str,
    plant_col: str = "PlantID",
    day_col: str = "DayNumber",
    genotype_col: str = "Category",
    feature_cols: Optional[List[str]] = None,
    schema_columns: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Vectorize one plant (a dataframe containing only this plant's rows).
    Returns a 1-row DataFrame aligned to schema_columns if provided.
    """
    df_single_plant = df_single_plant.copy()
    df_single_plant[plant_col] = df_single_plant[plant_col].astype(str)
    df_single_plant[day_col] = pd.to_numeric(df_single_plant[day_col], errors="coerce").astype(int)

    X_df, _ = plant_level_vectorize(
        df_single_plant,
        plant_col=plant_col,
        day_col=day_col,
        genotype_col=genotype_col,
        feature_cols=feature_cols,
    )
    # Ensure the row exists
    if plant_id not in X_df.index:
        # If plant_id mismatch, just take the first row
        row = X_df.iloc[[0]].copy()
        row.index = [plant_id]
        X_df = row

    if schema_columns is not None:
        X_df = X_df.reindex(columns=schema_columns, fill_value=0.0)

    return X_df

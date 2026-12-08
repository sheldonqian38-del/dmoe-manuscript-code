"""Load precomputed sequence covariates by strain and trial year."""

import os
from pathlib import Path

import numpy as np
import pandas as pd


def load_ha_features():
    path = os.environ.get("DMOE_HA_FEATURES")
    if not path or not Path(path).is_file():
        raise ValueError("Provide the approved HA covariate table via --ha-features.")

    features = pd.read_csv(path)
    keys = ["year", "Strain"]
    expected = {(year, strain) for year in (2012, 2014, 2015)
                for strain in ("H1N1", "H3N2", "B")}
    principal_components = [f"Seq_PC{i}" for i in range(1, 4)]
    if not {*keys, "Strain_Name", *principal_components}.issubset(features.columns):
        raise ValueError("HA covariates require year, Strain, Strain_Name and Seq_PC1–3.")
    if features.duplicated(keys).any() or set(features[keys].itertuples(index=False, name=None)) != expected:
        raise ValueError("HA covariates must have one row for each trial year and strain.")

    columns = [c for c in features.columns if c.startswith("Seq_PC")]
    features[columns] = features[columns].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(features[columns].to_numpy()).all():
        raise ValueError("HA covariates must contain finite numeric values.")
    return features[[*keys, "Strain_Name", *columns]]

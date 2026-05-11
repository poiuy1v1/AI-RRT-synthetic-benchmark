from __future__ import annotations

import pandas as pd

PXRD_COLS = [f"pxrd_peak_pos_{i}" for i in range(8)] + [f"pxrd_peak_int_{i}" for i in range(8)]
SHG_COLS = ["shg_scalar"]
ISO_COLS = [f"iso_uptake_{i}" for i in range(10)]
ALL_FEATURE_COLS = PXRD_COLS + SHG_COLS + ISO_COLS
TARGET_COLS = ["a", "b", "c", "pore_diameter", "surface_area", "defect_fraction"]

MODALITY_COLS = {
    "pxrd": PXRD_COLS,
    "pxrd_shg": PXRD_COLS + SHG_COLS,
    "pxrd_shg_iso": ALL_FEATURE_COLS,
}


def select_xy(df: pd.DataFrame, modality_set: str):
    cols = MODALITY_COLS[modality_set]
    x = df[cols].to_numpy(float)
    y_disc = df["topology_id"].to_numpy(int)
    y_cont = df[TARGET_COLS].to_numpy(float)
    return x, y_disc, y_cont

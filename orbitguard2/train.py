"""
train.py
---------
Train Random Forest collision models from Celestrak dataset.

Usage:
    python train.py                          # train all orbit types
    python train.py --orbit LEO             # train LEO only
    python train.py --data data/dataset.csv
"""

import sys
import logging
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from models.rf_model import RFCollisionModel, FEATURE_COLS

log = logging.getLogger("train")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def load_data(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    log.info(f"Loaded {len(df)} rows from {csv_path}")

    # Drop rows missing critical features
    df = df.dropna(subset=["miss_distance_km", "rel_velocity_kms", "risk_label"])
    df = df[df["miss_distance_km"] > 0]
    df = df[df["rel_velocity_kms"] > 0]

    log.info(f"After cleaning: {len(df)} rows")
    log.info(f"Class balance — Safe: {(df['risk_label']==0).sum()} | Risky: {(df['risk_label']==1).sum()}")
    return df


def get_X_y(df: pd.DataFrame) -> tuple:
    available = [c for c in FEATURE_COLS if c in df.columns]
    missing   = [c for c in FEATURE_COLS if c not in df.columns]
    if missing:
        log.warning(f"Missing features (will be zero-padded): {missing}")

    X = df[available].fillna(0).values.astype(np.float32)
    y = df["risk_label"].values.astype(int)
    return X, y, available


def train_orbit(df: pd.DataFrame, orbit_type: str, output_dir: str) -> RFCollisionModel:
    """Train one model for a given orbit type."""

    if orbit_type != "ALL" and "orbit_type_label" in df.columns:
        subset = df[df["orbit_type_label"] == orbit_type]
        if len(subset) < 50:
            log.warning(f"Only {len(subset)} samples for {orbit_type} — using ALL data instead.")
            subset = df
    else:
        subset = df

    X, y, feat_names = get_X_y(subset)

    if len(np.unique(y)) < 2:
        log.warning(f"Only one class present for {orbit_type} — skipping.")
        return None

    model = RFCollisionModel(orbit_type=orbit_type)
    model.train(X, y, feature_names=feat_names)

    path = f"{output_dir}/rf_{orbit_type.lower()}.pkl"
    model.save(path)
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",   default="data/dataset.csv",  help="Training CSV")
    parser.add_argument("--orbit",  default="ALL",               help="LEO | GEO | POLAR | MEO | ALL")
    parser.add_argument("--output", default="models/saved",      help="Output directory")
    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        print(f"\n  ERROR: Dataset not found at '{args.data}'")
        print("  Run this first:")
        print("    python data/build_dataset.py\n")
        return

    df = load_data(args.data)
    Path(args.output).mkdir(parents=True, exist_ok=True)

    orbit_types = (
        ["ALL", "LEO", "GEO", "POLAR", "MEO"]
        if args.orbit == "ALL"
        else [args.orbit]
    )

    trained = []
    for orbit in orbit_types:
        log.info(f"\n{'='*50}\n  Training: {orbit}\n{'='*50}")
        model = train_orbit(df, orbit, args.output)
        if model:
            trained.append(orbit)

    print(f"\n✓ Training complete.")
    print(f"  Models saved to: {args.output}/")
    print(f"  Trained: {trained}")
    # print(f"\n  Next step — start the API:")
    # print(f"    uvicorn api.server:app --host 0.0.0.0 --port 8000\n")


if __name__ == "__main__":
    main()

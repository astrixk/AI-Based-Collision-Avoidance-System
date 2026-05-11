"""
models/rf_model.py
-------------------
Random Forest collision probability model.
One model per orbit type (LEO, GEO, POLAR, MEO) + a catch-all.
"""

import logging
import numpy as np
import joblib
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    roc_auc_score, classification_report,
    confusion_matrix, brier_score_loss
)

log = logging.getLogger("rf_model")

# Feature columns the model expects — must match build_dataset.py
FEATURE_COLS = [
    "miss_distance_km",
    "rel_velocity_kms",
    "time_to_tca_hours",
    "sigma1_km",
    "sigma2_km",
    "sigma_combined_km",
    "Mahalanobis_distance",
    "HBR_km",
    "miss_r_km",
    "miss_t_km",
    "miss_n_km",
    "encounter_angle_deg",
    "log_miss_distance",
    "log_rel_velocity",
    "Pc_geometric",
    "approach_rate",
    "primary_alt_km",
    "secondary_alt_km",
    "alt_difference_km",
    "primary_inclination",
    "secondary_inclination",
    "inc_difference_deg",
    "primary_period_min",
    "secondary_period_min",
    "orbit_type_primary",
    "orbit_type_secondary",
    "same_orbit_type",
]

# Tuned hyperparams per orbit type
RF_PARAMS = {
    "LEO":   dict(n_estimators=300, max_depth=12, min_samples_leaf=3, class_weight="balanced", n_jobs=-1, random_state=42),
    "POLAR": dict(n_estimators=300, max_depth=12, min_samples_leaf=3, class_weight="balanced", n_jobs=-1, random_state=42),
    "MEO":   dict(n_estimators=200, max_depth=10, min_samples_leaf=5, class_weight="balanced", n_jobs=-1, random_state=42),
    "GEO":   dict(n_estimators=200, max_depth=10, min_samples_leaf=5, class_weight="balanced", n_jobs=-1, random_state=42),
    "ALL":   dict(n_estimators=300, max_depth=12, min_samples_leaf=3, class_weight="balanced", n_jobs=-1, random_state=42),
}


class RFCollisionModel:

    def __init__(self, orbit_type: str = "ALL"):
        self.orbit_type    = orbit_type
        self.model         = None
        self.feature_names = []
        self.is_trained    = False

    # ── Training ──────────────────────────────────────────────────────────────

    def train(self, X: np.ndarray, y: np.ndarray,
              feature_names: list = None) -> dict:
        """
        Train calibrated RF. Returns evaluation metrics on held-out test set.
        """
        log.info(f"Training {self.orbit_type} RF — {len(X)} samples, "
                 f"positive rate: {y.mean():.2%}")

        self.feature_names = feature_names or FEATURE_COLS[:X.shape[1]]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=42
        )

        params = RF_PARAMS.get(self.orbit_type, RF_PARAMS["ALL"])
        rf     = RandomForestClassifier(**params)

        # Isotonic calibration — makes RF output true probabilities
        self.model = CalibratedClassifierCV(rf, method="isotonic", cv=5)
        self.model.fit(X_train, y_train)
        self.is_trained = True

        # Evaluate
        metrics = self._evaluate(X_test, y_test)
        return metrics

    def _evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> dict:
        y_prob = self.predict_Pc(X_test)
        y_pred = (y_prob >= 0.5).astype(int)

        roc_auc = roc_auc_score(y_test, y_prob) if len(np.unique(y_test)) > 1 else 0.0
        brier   = brier_score_loss(y_test, y_prob)

        cm      = confusion_matrix(y_test, y_pred)
        tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)

        print(f"\n── {self.orbit_type} Model Results ──")
        print(f"  ROC-AUC    : {roc_auc:.4f}")
        print(f"  Brier Score: {brier:.4f}  (lower = better calibrated)")
        print(f"  True Pos   : {tp}  |  False Neg (missed!): {fn}")
        print(f"  False Pos  : {fp}  |  True Neg           : {tn}")
        print(classification_report(y_test, y_pred, target_names=["Safe", "Risky"], digits=3))

        # Feature importances
        self._print_feature_importance()

        return {"roc_auc": roc_auc, "brier": brier, "tp": tp, "fn": fn, "fp": fp, "tn": tn}

    def _print_feature_importance(self, top_n: int = 10):
        try:
            base_estimators = [e.estimator for e in self.model.calibrated_classifiers_]
            importances     = np.mean([e.feature_importances_ for e in base_estimators], axis=0)
            indices         = np.argsort(importances)[::-1][:top_n]
            print(f"\n  Top {top_n} features:")
            for i in indices:
                name = self.feature_names[i] if i < len(self.feature_names) else f"f{i}"
                bar  = "█" * int(importances[i] * 40)
                print(f"    {name:<30} {bar}  {importances[i]:.4f}")
        except Exception:
            pass

    # ── Inference ─────────────────────────────────────────────────────────────

    def predict_Pc(self, X: np.ndarray) -> np.ndarray:
        """Predict collision probability. Returns array of Pc in [0, 1]."""
        if not self.is_trained:
            raise RuntimeError("Model not trained.")
        return self.model.predict_proba(X)[:, 1]

    def predict_single(self, feature_dict: dict) -> float:
        """Predict Pc from a feature dictionary (for API use)."""
        import pandas as pd
        import math

        row = dict(feature_dict)

        # Ensure derived features are present
        miss_d    = row.get("miss_distance_km", 1.0)
        rel_v     = row.get("rel_velocity_kms", 1.0)
        sigma_c   = row.get("sigma_combined_km", 0.2)
        HBR       = row.get("HBR_km", 0.010)

        row.setdefault("log_miss_distance", math.log1p(miss_d))
        row.setdefault("log_rel_velocity",  math.log1p(rel_v))
        row.setdefault("Pc_geometric",      min(1.0, (HBR / (miss_d + 1e-9)) ** 2))
        row.setdefault("approach_rate",     rel_v / (miss_d + 1e-9))
        row.setdefault("Mahalanobis_distance", miss_d / (sigma_c + 1e-9))

        available = [c for c in FEATURE_COLS if c in row]
        X = np.array([[row[c] for c in available]], dtype=np.float32)

        if X.shape[1] != len(FEATURE_COLS):
            # Pad missing features with 0
            full_X = np.zeros((1, len(FEATURE_COLS)), dtype=np.float32)
            for i, col in enumerate(FEATURE_COLS):
                if col in row:
                    full_X[0, i] = row[col]
            X = full_X

        return float(self.predict_Pc(X)[0])

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            "model":         self.model,
            "orbit_type":    self.orbit_type,
            "feature_names": self.feature_names,
        }, path)
        log.info(f"Saved {self.orbit_type} model → {path}")

    @classmethod
    def load(cls, path: str) -> "RFCollisionModel":
        data             = joblib.load(path)
        obj              = cls(orbit_type=data["orbit_type"])
        obj.model        = data["model"]
        obj.feature_names = data["feature_names"]
        obj.is_trained   = True
        log.info(f"Loaded {obj.orbit_type} model from {path}")
        return obj

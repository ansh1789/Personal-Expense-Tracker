"""
anomaly_detector.py
--------------------
Unsupervised anomaly detection using Scikit-learn's Isolation Forest.

How it works (interview-ready)
-------------------------------
Isolation Forest builds an ensemble of random trees.  Anomalies are
observations that require fewer splits to isolate from the rest – they
sit in sparse regions of the feature space.  The algorithm does NOT need
labelled data and scales well to high dimensions.

Key parameter: contamination – the assumed fraction of anomalies.
A higher value flags more transactions; tune based on domain knowledge.

IMPORTANT: "anomaly" ≠ "fraud".  Anomalies are statistically unusual
transactions.  They may be legitimate large purchases, data entry errors,
or genuinely suspicious events – human review is always required.
"""

from __future__ import annotations

from typing import Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


# ── Constants ──────────────────────────────────────────────────────────────────
DEFAULT_CONTAMINATION = 0.05   # 5 % of transactions flagged as anomalies
RANDOM_STATE = 42
MIN_SAMPLES = 10               # minimum rows needed to run the detector


# ── Public API ─────────────────────────────────────────────────────────────────

class AnomalyDetector:
    """
    Wraps Isolation Forest with feature engineering and clear output columns.
    """

    def __init__(self, contamination: float = DEFAULT_CONTAMINATION) -> None:
        self.contamination = contamination
        self.model: Optional[IsolationForest] = None
        self.scaler: Optional[StandardScaler] = None
        self.is_fitted: bool = False

    # ── Fitting ────────────────────────────────────────────────────────────────

    def fit_predict(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, str]:
        """
        Fit the Isolation Forest on expense transactions and return
        the input DataFrame with two added columns:

            anomaly_score  : float  – lower = more anomalous
            is_anomaly     : bool   – True when flagged

        Parameters
        ----------
        df : pd.DataFrame
            Cleaned, feature-engineered dataframe.  Must contain
            'is_expense', 'absolute_amount', 'log_amount', 'day_of_week'.

        Returns
        -------
        (annotated_df, message)
        """
        expenses = df[df["is_expense"]].copy()

        if len(expenses) < MIN_SAMPLES:
            msg = (
                f"Anomaly detection requires at least {MIN_SAMPLES} expense "
                f"transactions. Found {len(expenses)}. Skipping."
            )
            df = df.copy()
            df["anomaly_score"] = np.nan
            df["is_anomaly"] = False
            return df, msg

        # ── Feature matrix ─────────────────────────────────────────────────────
        features = _build_features(expenses)

        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(features)

        self.model = IsolationForest(
            contamination=self.contamination,
            random_state=RANDOM_STATE,
            n_estimators=100,
        )
        raw_scores = self.model.fit(X_scaled).score_samples(X_scaled)
        predictions = self.model.predict(X_scaled)   # 1 = normal, -1 = anomaly

        expenses["anomaly_score"] = raw_scores
        expenses["is_anomaly"]    = predictions == -1

        self.is_fitted = True

        # Merge results back into full dataframe
        out = df.copy()
        out["anomaly_score"] = np.nan
        out["is_anomaly"]    = False
        out.loc[expenses.index, "anomaly_score"] = expenses["anomaly_score"]
        out.loc[expenses.index, "is_anomaly"]    = expenses["is_anomaly"]

        n_flagged = int(expenses["is_anomaly"].sum())
        msg = (
            f"Isolation Forest trained on {len(expenses)} expense transactions. "
            f"{n_flagged} transaction(s) flagged as statistically unusual "
            f"(contamination={self.contamination:.0%}). "
            "Anomalies are not necessarily fraud or errors – please review manually."
        )
        return out, msg

    # ── Accessors ──────────────────────────────────────────────────────────────

    def get_anomalies(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return only anomalous rows from an annotated DataFrame."""
        if "is_anomaly" not in df.columns:
            return pd.DataFrame()
        return df[df["is_anomaly"]].copy()


# ── Helpers ────────────────────────────────────────────────────────────────────

def _build_features(expenses: pd.DataFrame) -> pd.DataFrame:
    """Build the numerical feature matrix for Isolation Forest."""
    features = pd.DataFrame()
    features["amount"]       = expenses["absolute_amount"]
    features["log_amount"]   = expenses["log_amount"]
    features["day_of_week"]  = expenses["day_of_week"]
    features["day"]          = expenses["day"]
    features["month"]        = expenses["month"]
    return features.fillna(0)

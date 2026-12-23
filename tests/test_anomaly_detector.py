"""
tests/test_anomaly_detector.py
--------------------------------
Tests for the Isolation Forest anomaly detection module.
"""

import os
import sys
import pytest
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.anomaly_detector import AnomalyDetector, MIN_SAMPLES
from src.feature_engineering import add_time_features, add_log_amount


def make_expense_df(n: int = 50, seed: int = 42) -> pd.DataFrame:
    """Generate n synthetic expense rows."""
    rng = np.random.default_rng(seed)
    dates  = pd.date_range("2025-11-01", periods=n, freq="D")
    amounts = rng.normal(500, 100, n)
    amounts = np.clip(amounts, 50, 5000)

    df = pd.DataFrame({
        "date":             dates,
        "description":      [f"Transaction {i}" for i in range(n)],
        "category":         ["Groceries"] * n,
        "amount":           amounts,
        "absolute_amount":  amounts,
        "transaction_type": ["Expense"] * n,
        "payment_method":   ["UPI"] * n,
        "is_expense":       True,
        "is_income":        False,
    })
    df = add_time_features(df)
    df = add_log_amount(df)
    return df


class TestAnomalyDetector:

    def test_fit_predict_adds_anomaly_columns(self):
        df  = make_expense_df(50)
        det = AnomalyDetector(contamination=0.05)
        out, msg = det.fit_predict(df)
        assert "is_anomaly" in out.columns
        assert "anomaly_score" in out.columns

    def test_is_anomaly_is_boolean(self):
        df  = make_expense_df(50)
        det = AnomalyDetector(contamination=0.05)
        out, _ = det.fit_predict(df)
        assert out["is_anomaly"].dtype == bool

    def test_contamination_5pct_flags_roughly_5pct(self):
        df  = make_expense_df(100)
        det = AnomalyDetector(contamination=0.05)
        out, _ = det.fit_predict(df)
        pct = out[out["is_expense"]]["is_anomaly"].mean()
        # Allow ±3% tolerance
        assert 0.02 <= pct <= 0.08

    def test_too_few_samples_returns_message(self):
        df  = make_expense_df(5)   # fewer than MIN_SAMPLES
        det = AnomalyDetector(contamination=0.05)
        out, msg = det.fit_predict(df)
        assert "requires at least" in msg.lower() or str(MIN_SAMPLES) in msg

    def test_all_anomaly_flags_false_when_insufficient(self):
        df  = make_expense_df(5)
        det = AnomalyDetector(contamination=0.05)
        out, _ = det.fit_predict(df)
        assert out["is_anomaly"].sum() == 0

    def test_income_rows_not_flagged_as_anomaly(self):
        df  = make_expense_df(50)
        # Add income rows
        income_row = df.iloc[0].copy()
        income_row["is_expense"] = False
        income_row["is_income"]  = True
        income_row["transaction_type"] = "Income"
        df_with_income = pd.concat([df, pd.DataFrame([income_row])], ignore_index=True)

        det = AnomalyDetector(contamination=0.05)
        out, _ = det.fit_predict(df_with_income)
        income_anomalies = out[~out["is_expense"]]["is_anomaly"].sum()
        assert income_anomalies == 0

    def test_get_anomalies_returns_subset(self):
        df  = make_expense_df(60)
        det = AnomalyDetector(contamination=0.10)
        out, _ = det.fit_predict(df)
        anomalies = det.get_anomalies(out)
        assert (anomalies["is_anomaly"] == True).all()
        assert len(anomalies) <= len(out)

    def test_higher_contamination_flags_more_transactions(self):
        df   = make_expense_df(100)
        det1 = AnomalyDetector(contamination=0.05)
        det2 = AnomalyDetector(contamination=0.15)
        out1, _ = det1.fit_predict(df)
        out2, _ = det2.fit_predict(df)
        n1 = out1["is_anomaly"].sum()
        n2 = out2["is_anomaly"].sum()
        assert n2 >= n1

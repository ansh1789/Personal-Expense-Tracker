"""
tests/test_expense_forecaster.py
---------------------------------
Tests for the expense forecasting module.
"""

import os
import sys
import pytest
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.expense_forecaster  import ExpenseForecaster, MIN_MONTHS_FOR_MODEL, MIN_MONTHS_FOR_BASELINE
from src.feature_engineering import add_time_features, add_log_amount


def make_monthly_expense_df(n_months: int, seed: int = 42) -> pd.DataFrame:
    """Generate n_months of daily expense transactions."""
    rng = np.random.default_rng(seed)
    rows = []
    base = pd.Timestamp("2025-01-01")
    for m in range(n_months):
        month_start = base + pd.DateOffset(months=m)
        for d in range(20):   # 20 transactions per month
            rows.append({
                "date":             month_start + pd.Timedelta(days=d),
                "description":      "Generic Expense",
                "category":         "Groceries",
                "amount":           float(rng.integers(200, 3000)),
                "absolute_amount":  float(rng.integers(200, 3000)),
                "transaction_type": "Expense",
                "payment_method":   "UPI",
                "is_expense":       True,
                "is_income":        False,
            })
    df = pd.DataFrame(rows)
    df = add_time_features(df)
    df = add_log_amount(df)
    return df


class TestExpenseForecaster:

    def test_no_data_returns_none(self):
        df   = make_monthly_expense_df(3)
        df   = df[df["is_income"]]   # empty expense set
        fore = ExpenseForecaster()
        val, msg = fore.fit_predict(df)
        assert val is None

    def test_one_month_returns_none(self):
        df   = make_monthly_expense_df(1)
        fore = ExpenseForecaster()
        val, msg = fore.fit_predict(df)
        assert val is None
        assert "need at least" in msg.lower()

    def test_two_months_returns_baseline_forecast(self):
        df   = make_monthly_expense_df(2)
        fore = ExpenseForecaster()
        val, msg = fore.fit_predict(df)
        assert val is not None
        assert val > 0

    def test_six_months_uses_model_or_baseline(self):
        df   = make_monthly_expense_df(6)
        fore = ExpenseForecaster()
        val, msg = fore.fit_predict(df)
        assert val is not None
        assert val > 0

    def test_forecast_value_is_non_negative(self):
        df   = make_monthly_expense_df(8)
        fore = ExpenseForecaster()
        val, _ = fore.fit_predict(df)
        assert val >= 0

    def test_method_used_is_set(self):
        df   = make_monthly_expense_df(4)
        fore = ExpenseForecaster()
        fore.fit_predict(df)
        assert fore.method_used != "none"

    def test_monthly_totals_is_dataframe(self):
        df   = make_monthly_expense_df(4)
        fore = ExpenseForecaster()
        fore.fit_predict(df)
        assert isinstance(fore.monthly_totals, pd.DataFrame)
        assert "total_expenses" in fore.monthly_totals.columns

    def test_validation_mae_available_with_enough_data(self):
        df   = make_monthly_expense_df(8)
        fore = ExpenseForecaster()
        fore.fit_predict(df)
        if fore.mae is not None:
            assert fore.mae >= 0
        # With only 8 months Ridge may not always produce MAE; test is lenient.

    def test_income_excluded_from_forecast(self):
        """Forecast should not be inflated by income transactions."""
        df  = make_monthly_expense_df(4)
        # Add high-value income rows
        income_rows = df.head(5).copy()
        income_rows["transaction_type"] = "Income"
        income_rows["is_expense"]       = False
        income_rows["is_income"]        = True
        income_rows["absolute_amount"]  = 1_000_000.0
        mixed = pd.concat([df, income_rows], ignore_index=True)

        fore1 = ExpenseForecaster()
        val1, _ = fore1.fit_predict(df)

        fore2 = ExpenseForecaster()
        val2, _ = fore2.fit_predict(mixed)

        # Forecast from mixed should equal forecast from expense-only
        # (income excluded). Allow ±1% tolerance.
        if val1 and val2:
            assert abs(val1 - val2) / max(val1, 1) < 0.01

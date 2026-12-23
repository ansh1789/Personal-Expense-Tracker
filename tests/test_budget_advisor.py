"""
tests/test_budget_advisor.py
------------------------------
Tests for the rule-based budget advisor.
"""

import os
import sys
import pytest
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.budget_advisor      import BudgetConfig, run_advisor, CRITICAL_THRESHOLD, WARNING_THRESHOLD
from src.feature_engineering import add_time_features, add_log_amount


def make_df(expense_amount: float, category: str = "Groceries") -> pd.DataFrame:
    df = pd.DataFrame([{
        "date":             pd.Timestamp("2025-11-01"),
        "description":      "Test Txn",
        "category":         category,
        "amount":           expense_amount,
        "absolute_amount":  expense_amount,
        "transaction_type": "Expense",
        "payment_method":   "UPI",
        "is_expense":       True,
        "is_income":        False,
    }])
    df = add_time_features(df)
    return df


class TestBudgetAdvisor:

    def test_over_budget_generates_recommendation(self):
        df     = make_df(5000, "Shopping")
        config = BudgetConfig(category_budgets={"Shopping": 3000})
        result = run_advisor(df, config)
        over = [s for s in result.category_statuses if s.category == "Shopping" and s.is_over]
        assert len(over) > 0
        assert any("Shopping" in r for r in result.recommendations)

    def test_under_budget_no_over_flag(self):
        df     = make_df(1000, "Groceries")
        config = BudgetConfig(category_budgets={"Groceries": 3000})
        result = run_advisor(df, config)
        over = [s for s in result.category_statuses if s.is_over]
        assert len(over) == 0

    def test_warning_at_80pct(self):
        df     = make_df(2400, "Groceries")   # 80% of 3000
        config = BudgetConfig(category_budgets={"Groceries": 3000})
        result = run_advisor(df, config)
        warn = [s for s in result.category_statuses if s.is_warning]
        assert len(warn) > 0

    def test_total_budget_over_generates_recommendation(self):
        df     = make_df(40000, "Shopping")
        config = BudgetConfig(total_budget=35000)
        result = run_advisor(df, config)
        assert any("exceeded" in r.lower() or "exceed" in r.lower() for r in result.recommendations)

    def test_savings_gap_positive_when_under_target(self):
        df     = make_df(45000, "Shopping")
        config = BudgetConfig(
            monthly_income=50000,
            savings_target_pct=20,   # target: ₹10000 savings
        )
        result = run_advisor(df, config)
        # Spent 45000 on income of 50000 → savings = 5000, gap = 10000-5000 = 5000
        assert result.savings_gap is not None and result.savings_gap > 0

    def test_savings_on_track_no_gap(self):
        df     = make_df(30000, "Shopping")   # savings = 20000
        config = BudgetConfig(
            monthly_income=50000,
            savings_target_pct=20,   # target: 10000
        )
        result = run_advisor(df, config)
        # savings = 50000 - 30000 = 20000 > 10000 → on track
        assert result.savings_gap is not None and result.savings_gap <= 0

    def test_no_income_no_savings_gap(self):
        df     = make_df(5000, "Groceries")
        config = BudgetConfig()   # no income configured
        result = run_advisor(df, config)
        assert result.savings_gap is None

    def test_total_spent_correct(self):
        df     = make_df(1234.56, "Groceries")
        config = BudgetConfig()
        result = run_advisor(df, config)
        assert result.total_spent == pytest.approx(1234.56, rel=1e-3)

    def test_budget_utilisation_calculated(self):
        df     = make_df(1500, "Groceries")
        config = BudgetConfig(total_budget=3000)
        result = run_advisor(df, config)
        assert result.budget_utilisation == pytest.approx(0.5, rel=1e-3)

    def test_empty_expense_df_has_zero_spent(self):
        df     = make_df(1000, "Shopping")
        df     = df[df["is_income"]]   # empty
        config = BudgetConfig()
        # Should not crash; total_spent should be 0
        result = run_advisor(df, config)
        assert result.total_spent == 0.0

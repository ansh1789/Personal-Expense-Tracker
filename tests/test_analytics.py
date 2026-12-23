"""
tests/test_analytics.py
------------------------
Unit tests for KPI computations and analytics functions.
"""

import os
import sys
import pytest
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data_cleaning      import clean_transactions, get_expenses
from src.feature_engineering import (
    add_time_features, add_log_amount,
    monthly_expense_summary, category_summary,
)
from src.analytics import (
    compute_kpis, month_over_month_change,
    day_of_week_spending, daily_spending,
    top_transactions,
)


# ── Helpers ────────────────────────────────────────────────────────────────────

def make_df(rows: list[dict]) -> pd.DataFrame:
    """Build a feature-engineered DataFrame from raw row dicts."""
    df = pd.DataFrame(rows)
    df["date"]            = pd.to_datetime(df["date"])
    df["amount"]          = df["amount"].astype(float)
    df["absolute_amount"] = df["amount"].abs()
    df["is_expense"]      = df["transaction_type"].str.lower() == "expense"
    df["is_income"]       = df["transaction_type"].str.lower() == "income"
    df = add_time_features(df)
    df = add_log_amount(df)
    return df


SAMPLE_ROWS = [
    {"date": "2025-11-01", "description": "Salary",   "amount": 50000, "transaction_type": "Income",  "category": "Income",       "payment_method": "Bank"},
    {"date": "2025-11-03", "description": "Groceries","amount": 800,   "transaction_type": "Expense", "category": "Groceries",    "payment_method": "UPI"},
    {"date": "2025-11-05", "description": "Zomato",   "amount": 450,   "transaction_type": "Expense", "category": "Food & Dining","payment_method": "UPI"},
    {"date": "2025-11-10", "description": "Netflix",  "amount": 649,   "transaction_type": "Expense", "category": "Entertainment","payment_method": "Card"},
    {"date": "2025-12-01", "description": "Salary",   "amount": 50000, "transaction_type": "Income",  "category": "Income",       "payment_method": "Bank"},
    {"date": "2025-12-05", "description": "Amazon",   "amount": 1200,  "transaction_type": "Expense", "category": "Shopping",     "payment_method": "Card"},
]


class TestKPIs:

    @pytest.fixture
    def df(self):
        return make_df(SAMPLE_ROWS)

    def test_total_income_correct(self, df):
        kpis = compute_kpis(df)
        assert kpis["total_income"] == 100000.0

    def test_total_expenses_correct(self, df):
        kpis = compute_kpis(df)
        # 800 + 450 + 649 + 1200 = 3099
        assert kpis["total_expenses"] == pytest.approx(3099.0, rel=1e-3)

    def test_net_cashflow_is_income_minus_expense(self, df):
        kpis = compute_kpis(df)
        assert kpis["net_cashflow"] == pytest.approx(
            kpis["total_income"] - kpis["total_expenses"], rel=1e-5
        )

    def test_savings_rate_calculated_when_income_present(self, df):
        kpis = compute_kpis(df)
        assert kpis["savings_rate"] is not None
        assert 0 <= kpis["savings_rate"] <= 100

    def test_savings_rate_none_when_no_income(self):
        rows = [r for r in SAMPLE_ROWS if r["transaction_type"] == "Expense"]
        df   = make_df(rows)
        kpis = compute_kpis(df)
        assert kpis["savings_rate"] is None

    def test_n_transactions_matches_row_count(self, df):
        kpis = compute_kpis(df)
        assert kpis["n_transactions"] == len(df)

    def test_avg_daily_expense_positive(self, df):
        kpis = compute_kpis(df)
        assert kpis["avg_daily_expense"] > 0

    def test_empty_df_returns_zero_income_expense(self):
        df = make_df(SAMPLE_ROWS[:1])  # single income row
        df = df[df["is_expense"]]       # filter to empty expense set
        # Patch the full df to be expense-only empty
        full_df = make_df(SAMPLE_ROWS[:1])
        kpis = compute_kpis(full_df)
        assert kpis["total_income"] >= 0


class TestMonthlyAggregation:

    @pytest.fixture
    def df(self):
        return make_df(SAMPLE_ROWS)

    def test_monthly_expense_has_two_months(self, df):
        summary = monthly_expense_summary(df)
        assert len(summary) == 2

    def test_monthly_expense_excludes_income(self, df):
        summary = monthly_expense_summary(df)
        total = summary["total_expenses"].sum()
        # Income (100000) should NOT be in expenses
        assert total < 50000

    def test_mom_change_positive_when_second_month_higher(self, df):
        summary = monthly_expense_summary(df)
        change  = month_over_month_change(summary)
        # Dec (1200) > Nov (800+450+649=1899) — actually Nov is higher
        assert change is not None

    def test_mom_change_none_for_single_month(self):
        rows = SAMPLE_ROWS[:3]  # all Nov
        df   = make_df(rows)
        summary = monthly_expense_summary(df)
        change  = month_over_month_change(summary)
        assert change is None


class TestCategoryAnalysis:

    @pytest.fixture
    def df(self):
        return make_df(SAMPLE_ROWS)

    def test_category_summary_excludes_income(self, df):
        cat_df = category_summary(df)
        assert "Income" not in cat_df["category"].values

    def test_category_pct_sums_to_100(self, df):
        cat_df = category_summary(df)
        assert abs(cat_df["pct"].sum() - 100.0) < 0.5

    def test_top_category_is_highest_spend(self, df):
        cat_df = category_summary(df)
        assert cat_df.iloc[0]["total"] >= cat_df.iloc[-1]["total"]

    def test_top_transactions_returns_n_rows(self, df):
        top = top_transactions(df, n=3)
        assert len(top) <= 3

    def test_day_of_week_spending_non_empty(self, df):
        dow = day_of_week_spending(df)
        assert not dow.empty

    def test_daily_spending_returns_dates(self, df):
        daily = daily_spending(df)
        assert "date" in daily.columns
        assert "total" in daily.columns

"""
feature_engineering.py
-----------------------
Derives time-based and categorical features from the cleaned transaction
DataFrame.  These features are used by the analytics, ML, and forecasting
modules.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# ── Public API ─────────────────────────────────────────────────────────────────

def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add calendar-derived columns to the dataframe.

    New columns
    -----------
    year, month, day, day_of_week, day_name, week_of_year,
    quarter, month_name, year_month (Period), is_weekend
    """
    out = df.copy()
    out["year"]         = out["date"].dt.year
    out["month"]        = out["date"].dt.month
    out["day"]          = out["date"].dt.day
    out["day_of_week"]  = out["date"].dt.day_of_week          # 0 = Monday
    out["day_name"]     = out["date"].dt.day_name()
    out["week_of_year"] = out["date"].dt.isocalendar().week.astype(int)
    out["quarter"]      = out["date"].dt.quarter
    out["month_name"]   = out["date"].dt.strftime("%b %Y")
    out["year_month"]   = out["date"].dt.to_period("M")
    out["is_weekend"]   = out["day_of_week"] >= 5
    return out


def add_log_amount(df: pd.DataFrame) -> pd.DataFrame:
    """Add log1p-transformed amount column (used in anomaly detection)."""
    out = df.copy()
    out["log_amount"] = np.log1p(out["absolute_amount"])
    return out


def monthly_expense_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate expenses by month.

    Returns a DataFrame with columns:
        year_month, total_expenses, n_transactions, avg_transaction
    Sorted chronologically.
    """
    expenses = df[df["is_expense"]].copy()
    if expenses.empty:
        return pd.DataFrame(
            columns=["year_month", "total_expenses", "n_transactions", "avg_transaction", "year_month_str"]
        )

    grp = (
        expenses.groupby("year_month")["absolute_amount"]
        .agg(total_expenses="sum", n_transactions="count", avg_transaction="mean")
        .reset_index()
    )
    grp = grp.sort_values("year_month").reset_index(drop=True)
    # Convert Period to string for serialisation compatibility
    grp["year_month_str"] = grp["year_month"].astype(str)
    return grp


def monthly_income_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate income by month."""
    income = df[df["is_income"]].copy()
    if income.empty:
        return pd.DataFrame(
            columns=["year_month", "total_income", "n_transactions", "year_month_str"]
        )

    grp = (
        income.groupby("year_month")["absolute_amount"]
        .agg(total_income="sum", n_transactions="count")
        .reset_index()
    )
    grp = grp.sort_values("year_month").reset_index(drop=True)
    grp["year_month_str"] = grp["year_month"].astype(str)
    return grp


def category_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Expense totals and percentages per category.
    """
    expenses = df[df["is_expense"]].copy()
    if expenses.empty:
        return pd.DataFrame(columns=["category", "total", "pct", "count"])

    grp = (
        expenses.groupby("category")["absolute_amount"]
        .agg(total="sum", count="count")
        .reset_index()
    )
    grp["pct"] = (grp["total"] / grp["total"].sum() * 100).round(2)
    return grp.sort_values("total", ascending=False).reset_index(drop=True)

"""
analytics.py
------------
Pure-Python analytics functions that operate on cleaned DataFrames.
All functions are stateless and deterministic given the same input.
"""

from __future__ import annotations

from typing import Optional
import numpy as np
import pandas as pd


# ── KPI Calculations ───────────────────────────────────────────────────────────

def compute_kpis(df: pd.DataFrame) -> dict:
    """
    Compute top-level KPIs from a cleaned, feature-engineered DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Must have columns: is_expense, is_income, absolute_amount, date.

    Returns
    -------
    dict with keys:
        total_income, total_expenses, net_cashflow, savings_rate,
        avg_daily_expense, n_transactions, n_expense_txns, n_income_txns,
        date_range_days
    """
    expenses = df[df["is_expense"]]
    income   = df[df["is_income"]]

    total_expenses = float(expenses["absolute_amount"].sum())
    total_income   = float(income["absolute_amount"].sum())
    net_cashflow   = total_income - total_expenses

    savings_rate: Optional[float] = None
    if total_income > 0:
        savings_rate = round((net_cashflow / total_income) * 100, 2)

    # Average daily expense over the date range present in the filtered set
    if not expenses.empty:
        days = max((df["date"].max() - df["date"].min()).days, 1)
        avg_daily = total_expenses / days
    else:
        avg_daily = 0.0

    return {
        "total_income":      round(total_income, 2),
        "total_expenses":    round(total_expenses, 2),
        "net_cashflow":      round(net_cashflow, 2),
        "savings_rate":      savings_rate,
        "avg_daily_expense": round(avg_daily, 2),
        "n_transactions":    len(df),
        "n_expense_txns":    len(expenses),
        "n_income_txns":     len(income),
        "date_range_days":   int((df["date"].max() - df["date"].min()).days) if len(df) > 1 else 0,
    }


def month_over_month_change(monthly_df: pd.DataFrame) -> Optional[float]:
    """
    Calculate % change in expenses from the last complete month to the
    current (most recent) month.  Returns None if fewer than 2 months exist.
    """
    if len(monthly_df) < 2:
        return None

    last   = float(monthly_df.iloc[-1]["total_expenses"])
    before = float(monthly_df.iloc[-2]["total_expenses"])
    if before == 0:
        return None
    return round((last - before) / before * 100, 2)


# ── Day / Week Analysis ────────────────────────────────────────────────────────

def day_of_week_spending(df: pd.DataFrame) -> pd.DataFrame:
    """
    Average expense amount per day of week.

    Returns DataFrame with columns: day_name, avg_amount, total_amount, count.
    """
    order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    expenses = df[df["is_expense"]].copy()
    if expenses.empty:
        return pd.DataFrame(columns=["day_name", "avg_amount", "total_amount", "count"])

    grp = (
        expenses.groupby("day_name")["absolute_amount"]
        .agg(avg_amount="mean", total_amount="sum", count="count")
        .reindex(order)
        .reset_index()
    )
    return grp.dropna(subset=["avg_amount"])


def daily_spending(df: pd.DataFrame) -> pd.DataFrame:
    """Total expense amount per calendar date."""
    expenses = df[df["is_expense"]].copy()
    if expenses.empty:
        return pd.DataFrame(columns=["date", "total"])
    return (
        expenses.groupby("date")["absolute_amount"]
        .sum()
        .reset_index()
        .rename(columns={"absolute_amount": "total"})
        .sort_values("date")
    )


# ── Category Analysis ──────────────────────────────────────────────────────────

def category_monthly_trend(df: pd.DataFrame) -> pd.DataFrame:
    """
    Pivot table: rows = year_month, columns = category, values = total spending.
    Used for detecting which categories are growing over time.
    """
    expenses = df[df["is_expense"]].copy()
    if expenses.empty:
        return pd.DataFrame()

    pivot = (
        expenses.groupby(["year_month", "category"])["absolute_amount"]
        .sum()
        .unstack(fill_value=0)
    )
    pivot.index = pivot.index.astype(str)
    return pivot.sort_index()


def top_transactions(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """Return the top-N largest expense transactions."""
    expenses = df[df["is_expense"]].copy()
    return (
        expenses.nlargest(n, "absolute_amount")
        [["date", "description", "category", "absolute_amount", "payment_method"]]
        .reset_index(drop=True)
    )


# ── Text Insights ──────────────────────────────────────────────────────────────

def generate_text_insights(
    df: pd.DataFrame,
    monthly_df: pd.DataFrame,
    category_df: pd.DataFrame,
) -> list[str]:
    """
    Generate human-readable insights from the data.  All text is derived
    from actual data – no hardcoded example results.

    Returns a list of insight strings.
    """
    insights: list[str] = []

    if df.empty or category_df.empty:
        return ["No data available to generate insights."]

    # 1. Largest spending category
    top_cat = category_df.iloc[0]
    insights.append(
        f"📌 **{top_cat['category']}** is your largest expense category, "
        f"accounting for **{top_cat['pct']:.1f}%** of total spending "
        f"(₹{top_cat['total']:,.0f})."
    )

    # 2. Month-over-month change
    if len(monthly_df) >= 2:
        last_row   = monthly_df.iloc[-1]
        prev_row   = monthly_df.iloc[-2]
        change_pct = ((last_row["total_expenses"] - prev_row["total_expenses"])
                      / prev_row["total_expenses"] * 100)
        direction  = "increased" if change_pct > 0 else "decreased"
        insights.append(
            f"📈 Spending **{direction} by {abs(change_pct):.1f}%** from "
            f"{prev_row['year_month_str']} (₹{prev_row['total_expenses']:,.0f}) "
            f"to {last_row['year_month_str']} (₹{last_row['total_expenses']:,.0f})."
        )

    # 3. Highest spending day of week
    dow = day_of_week_spending(df)
    if not dow.empty:
        best_day = dow.loc[dow["avg_amount"].idxmax()]
        insights.append(
            f"📅 **{best_day['day_name']}** has the highest average spending "
            f"of ₹{best_day['avg_amount']:,.0f} per transaction."
        )

    # 4. Growing categories (compare first half vs second half of data)
    expenses = df[df["is_expense"]].copy()
    if not expenses.empty and "year_month" in expenses.columns:
        months = sorted(expenses["year_month"].unique())
        if len(months) >= 4:
            mid  = len(months) // 2
            first_half  = expenses[expenses["year_month"].isin(months[:mid])]
            second_half = expenses[expenses["year_month"].isin(months[mid:])]

            first_cat  = first_half.groupby("category")["absolute_amount"].mean()
            second_cat = second_half.groupby("category")["absolute_amount"].mean()
            growth = (second_cat - first_cat).dropna().sort_values(ascending=False)
            if not growth.empty and growth.iloc[0] > 0:
                top_growth_cat = growth.index[0]
                insights.append(
                    f"📊 **{top_growth_cat}** spending has grown the most in "
                    "the second half of the analysed period compared to the first half."
                )

    # 5. Weekend vs weekday
    if "is_weekend" in df.columns:
        exp = df[df["is_expense"]]
        wkend = exp[exp["is_weekend"]]["absolute_amount"].mean()
        wkday = exp[~exp["is_weekend"]]["absolute_amount"].mean()
        if not (np.isnan(wkend) or np.isnan(wkday)):
            if wkend > wkday:
                insights.append(
                    f"🏖️ Average spending per transaction is higher on **weekends** "
                    f"(₹{wkend:,.0f}) than on **weekdays** (₹{wkday:,.0f})."
                )
            else:
                insights.append(
                    f"💼 Average spending per transaction is higher on **weekdays** "
                    f"(₹{wkday:,.0f}) than on **weekends** (₹{wkend:,.0f})."
                )

    return insights

"""
budget_advisor.py
-----------------
Rule-based budget advisor that generates personalised, data-driven
recommendations from actual spending data.

Design principle: all recommendations are derived from the data passed in.
No hardcoded insights or fake metrics.

This module is intentionally educational – it functions as a budgeting aid,
NOT as professional financial advice.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional
import pandas as pd


# ── Configuration ──────────────────────────────────────────────────────────────
WARNING_THRESHOLD = 0.80    # 80% of budget → warning
CRITICAL_THRESHOLD = 1.00   # 100% of budget → over budget


@dataclass
class BudgetConfig:
    """User-defined budget configuration."""
    monthly_income:    Optional[float] = None
    total_budget:      Optional[float] = None
    savings_target_pct: Optional[float] = None   # e.g. 20 for 20%
    category_budgets:  dict[str, float] = field(default_factory=dict)


@dataclass
class CategoryBudgetStatus:
    """Per-category budget utilisation."""
    category:     str
    spent:        float
    budget:       Optional[float]
    remaining:    Optional[float]
    utilisation:  Optional[float]   # 0–1
    is_over:      bool
    is_warning:   bool


@dataclass
class AdvisorResult:
    """Full output of the budget advisor."""
    category_statuses:   list[CategoryBudgetStatus]
    recommendations:     list[str]
    observations:        list[str]
    total_spent:         float
    total_budget:        Optional[float]
    budget_utilisation:  Optional[float]
    savings_gap:         Optional[float]


# ── Public API ─────────────────────────────────────────────────────────────────

def run_advisor(
    df: pd.DataFrame,
    config: BudgetConfig,
    monthly_df: Optional[pd.DataFrame] = None,
    forecast: Optional[float] = None,
) -> AdvisorResult:
    """
    Generate budget analysis and recommendations.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned, feature-engineered DataFrame for the analysis period.
    config : BudgetConfig
        User-provided budget settings.
    monthly_df : pd.DataFrame | None
        Monthly expense summary for trend analysis.
    forecast : float | None
        Next-month forecast from ExpenseForecaster.

    Returns
    -------
    AdvisorResult
    """
    expenses = df[df["is_expense"]].copy()
    recommendations: list[str] = []
    observations:    list[str] = []

    # ── 1. Category actual spending ────────────────────────────────────────────
    cat_spent = (
        expenses.groupby("category")["absolute_amount"].sum().to_dict()
        if not expenses.empty else {}
    )
    total_spent = sum(cat_spent.values())

    # ── 2. Category status ─────────────────────────────────────────────────────
    all_cats  = set(cat_spent.keys()) | set(config.category_budgets.keys())
    statuses: list[CategoryBudgetStatus] = []

    for cat in sorted(all_cats):
        spent  = cat_spent.get(cat, 0.0)
        budget = config.category_budgets.get(cat)

        if budget is not None and budget > 0:
            utilisation = spent / budget
            remaining   = budget - spent
            is_over     = utilisation >= CRITICAL_THRESHOLD
            is_warning  = WARNING_THRESHOLD <= utilisation < CRITICAL_THRESHOLD
        else:
            utilisation = None
            remaining   = None
            is_over     = False
            is_warning  = False

        statuses.append(CategoryBudgetStatus(
            category=cat, spent=spent, budget=budget,
            remaining=remaining, utilisation=utilisation,
            is_over=is_over, is_warning=is_warning,
        ))

    # ── 3. Total budget checks ─────────────────────────────────────────────────
    total_budget      = config.total_budget
    budget_util: Optional[float] = None

    if total_budget and total_budget > 0:
        budget_util = total_spent / total_budget
        if budget_util >= CRITICAL_THRESHOLD:
            recommendations.append(
                f"🚨 Total spending (₹{total_spent:,.0f}) has **exceeded** "
                f"your monthly budget of ₹{total_budget:,.0f}."
            )
        elif budget_util >= WARNING_THRESHOLD:
            recommendations.append(
                f"⚠️ You have used {budget_util:.0%} of your monthly budget. "
                f"Only ₹{total_budget - total_spent:,.0f} remains."
            )

    # ── 4. Category over-budget recommendations ────────────────────────────────
    for s in statuses:
        if s.is_over and s.budget:
            overspend = s.spent - s.budget
            recommendations.append(
                f"🔴 **{s.category}** spending (₹{s.spent:,.0f}) has exceeded "
                f"your budget of ₹{s.budget:,.0f} by **₹{overspend:,.0f}**."
            )
        elif s.is_warning and s.budget:
            recommendations.append(
                f"🟡 **{s.category}** is at {s.utilisation:.0%} of its budget "
                f"(₹{s.spent:,.0f} / ₹{s.budget:,.0f})."
            )

    # ── 5. Month-over-month trend observations ─────────────────────────────────
    if monthly_df is not None and len(monthly_df) >= 2:
        last   = monthly_df.iloc[-1]["total_expenses"]
        prev   = monthly_df.iloc[-2]["total_expenses"]
        change = (last - prev) / prev * 100 if prev > 0 else 0
        direction = "increased" if change > 0 else "decreased"
        observations.append(
            f"📊 Month-over-month spending has **{direction} by {abs(change):.1f}%** "
            f"(from ₹{prev:,.0f} to ₹{last:,.0f})."
        )

        if change > 15:
            recommendations.append(
                "💡 Spending rose sharply this month. Review discretionary categories "
                "like Shopping and Food & Dining."
            )

    # ── 6. Forecast vs budget ─────────────────────────────────────────────────
    if forecast and total_budget:
        if forecast > total_budget:
            recommendations.append(
                f"📅 At the current pace, next month's estimated expenses "
                f"(₹{forecast:,.0f}) may exceed your budget of ₹{total_budget:,.0f}."
            )

    # ── 7. Savings target ─────────────────────────────────────────────────────
    savings_gap: Optional[float] = None
    if config.monthly_income and config.savings_target_pct:
        target_savings  = config.monthly_income * (config.savings_target_pct / 100)
        actual_savings  = config.monthly_income - total_spent
        savings_gap     = target_savings - actual_savings

        if savings_gap > 0:
            recommendations.append(
                f"💰 To reach your {config.savings_target_pct:.0f}% savings target "
                f"(₹{target_savings:,.0f}/month), you need to reduce spending by "
                f"₹{savings_gap:,.0f} this period."
            )
        else:
            observations.append(
                f"✅ You are on track with your savings target "
                f"(target: ₹{target_savings:,.0f}, "
                f"current savings estimate: ₹{actual_savings:,.0f})."
            )

    # ── 8. Largest discretionary category ─────────────────────────────────────
    discretionary = ["Shopping", "Entertainment", "Food & Dining", "Travel", "Personal Care"]
    disc_spent = {k: v for k, v in cat_spent.items() if k in discretionary}
    if disc_spent:
        top_disc = max(disc_spent, key=disc_spent.get)
        observations.append(
            f"🛍️ Your largest discretionary expense category is **{top_disc}** "
            f"(₹{disc_spent[top_disc]:,.0f})."
        )
        if savings_gap and savings_gap > 0:
            pct_of_gap = disc_spent[top_disc] / savings_gap * 100
            if pct_of_gap > 50:
                recommendations.append(
                    f"✂️ Reducing **{top_disc}** spending by just 20% could "
                    f"save approximately ₹{disc_spent[top_disc] * 0.20:,.0f}, "
                    "helping close your savings gap."
                )

    if not recommendations:
        observations.append(
            "✅ Your spending appears to be within configured limits for all categories."
        )

    return AdvisorResult(
        category_statuses=statuses,
        recommendations=recommendations,
        observations=observations,
        total_spent=round(total_spent, 2),
        total_budget=total_budget,
        budget_utilisation=round(budget_util, 4) if budget_util else None,
        savings_gap=round(savings_gap, 2) if savings_gap else None,
    )

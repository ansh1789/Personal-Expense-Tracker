"""
visualizations.py
-----------------
All chart-rendering functions for the dashboard.
Each function accepts a cleaned DataFrame and returns a Matplotlib Figure
(or Plotly Figure where noted).  Charts use ₹ formatting and follow a
consistent dark-theme colour palette.
"""

from __future__ import annotations

from typing import Optional
import matplotlib
matplotlib.use("Agg")   # non-interactive backend for Streamlit

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px

# ── Palette ────────────────────────────────────────────────────────────────────
PALETTE = [
    "#6366F1", "#38BDF8", "#10B981", "#F59E0B", "#EC4899",
    "#8B5CF6", "#F43F5E", "#14B8A6", "#FBBF24", "#818CF8",
]
INCOME_COLOR  = "#10B981"   # emerald green
EXPENSE_COLOR = "#F43F5E"   # vibrant rose
BG_COLOR      = "#0B0F19"   # deep canvas dark
PLOT_BG       = "#111827"   # plot area dark
CARD_BG       = "#151D2E"   # legend and card container
TEXT_COLOR    = "#F8FAFC"   # high-contrast pure white
MUTED_TEXT    = "#94A3B8"   # clean secondary slate
BORDER_COLOR  = "#1E293B"   # subtle crisp border

_INR = lambda v: f"₹{v:,.0f}"


def _apply_dark_style(fig: plt.Figure, ax_list: list) -> None:
    """Apply consistent dark background styling to a matplotlib figure."""
    fig.patch.set_facecolor(BG_COLOR)
    for ax in ax_list:
        ax.set_facecolor(PLOT_BG)
        ax.tick_params(colors=TEXT_COLOR, labelsize=9)
        ax.xaxis.label.set_color(TEXT_COLOR)
        ax.yaxis.label.set_color(TEXT_COLOR)
        ax.title.set_color("#FFFFFF")
        for spine in ax.spines.values():
            spine.set_edgecolor(BORDER_COLOR)
        ax.grid(True, linestyle="--", alpha=0.15, color="#94A3B8")
        ax.yaxis.set_major_formatter(
            mticker.FuncFormatter(lambda x, _: _INR(x))
        )


# ── 1. Monthly Income vs Expenses ──────────────────────────────────────────────

def plot_monthly_income_vs_expenses(
    monthly_expense: pd.DataFrame,
    monthly_income:  pd.DataFrame,
) -> plt.Figure:
    """Grouped bar chart of monthly income vs expenses."""
    fig, ax = plt.subplots(figsize=(10, 4))

    months = sorted(
        set(monthly_expense["year_month_str"].tolist())
        | set(monthly_income["year_month_str"].tolist())
    )
    n = len(months)
    x = np.arange(n)
    w = 0.38

    exp_vals = [
        monthly_expense.set_index("year_month_str")["total_expenses"].get(m, 0)
        for m in months
    ]
    inc_vals = [
        monthly_income.set_index("year_month_str")["total_income"].get(m, 0)
        for m in months
    ]

    ax.bar(x - w / 2, inc_vals,  w, label="Income",   color=INCOME_COLOR,  alpha=0.92)
    ax.bar(x + w / 2, exp_vals,  w, label="Expenses", color=EXPENSE_COLOR, alpha=0.92)
    ax.set_xticks(x)
    ax.set_xticklabels(months, rotation=45, ha="right", fontsize=8, color=TEXT_COLOR)
    ax.set_title("Monthly Income vs Expenses", fontweight="bold")
    ax.set_ylabel("Amount (₹)")
    ax.legend(facecolor=CARD_BG, edgecolor=BORDER_COLOR, labelcolor=TEXT_COLOR, fontsize=9)
    _apply_dark_style(fig, [ax])
    fig.tight_layout()
    return fig


# ── 2. Category Bar Chart ──────────────────────────────────────────────────────

def plot_category_bar(category_df: pd.DataFrame) -> plt.Figure:
    """Horizontal bar chart of spending by category."""
    fig, ax = plt.subplots(figsize=(8, max(3, len(category_df) * 0.5)))
    cats    = category_df["category"].tolist()[::-1]
    totals  = category_df["total"].tolist()[::-1]
    colors  = [PALETTE[i % len(PALETTE)] for i in range(len(cats))]

    bars = ax.barh(cats, totals, color=colors, alpha=0.9)
    ax.bar_label(bars, labels=[_INR(v) for v in totals],
                 color=TEXT_COLOR, fontsize=8, padding=4)
    ax.set_xlabel("Total Amount (₹)")
    ax.set_title("Spending by Category", fontweight="bold")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: _INR(x)))
    # Override y-axis formatter before _apply_dark_style so INR formatter
    # does not overwrite category names on the y-axis
    ax.yaxis.set_major_formatter(mticker.ScalarFormatter())
    _apply_dark_style(fig, [ax])
    # Restore category labels with correct colour after dark style is applied
    ax.set_yticks(range(len(cats)))
    ax.set_yticklabels(cats, color=TEXT_COLOR, fontsize=9)
    fig.tight_layout()
    return fig


# ── 3. Donut Chart ─────────────────────────────────────────────────────────────

def plot_category_donut(category_df: pd.DataFrame) -> go.Figure:
    """Plotly donut chart of category spending share."""
    fig = px.pie(
        category_df,
        values="total",
        names="category",
        hole=0.45,
        color_discrete_sequence=PALETTE,
        title="Category Spending Share",
    )
    fig.update_traces(
        textinfo="percent+label",
        hovertemplate="<b>%{label}</b><br>₹%{value:,.0f}<br>%{percent}<extra></extra>",
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color=TEXT_COLOR,
        legend=dict(bgcolor=CARD_BG, font_color=TEXT_COLOR, bordercolor=BORDER_COLOR, borderwidth=1),
    )
    return fig


# ── 4. Daily Spending Trend ────────────────────────────────────────────────────

def plot_daily_trend(daily_df: pd.DataFrame) -> go.Figure:
    """Plotly line chart of daily spending with a 7-day rolling average."""
    daily_df = daily_df.sort_values("date").copy()
    daily_df["rolling_7"] = daily_df["total"].rolling(7, min_periods=1).mean()

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=daily_df["date"], y=daily_df["total"],
        mode="lines", name="Daily",
        line=dict(color=EXPENSE_COLOR, width=1),
        opacity=0.6,
    ))
    fig.add_trace(go.Scatter(
        x=daily_df["date"], y=daily_df["rolling_7"],
        mode="lines", name="7-day avg",
        line=dict(color=PALETTE[0], width=2.5),
    ))
    fig.update_layout(
        title="Daily Spending Trend",
        xaxis_title="Date",
        yaxis_title="Amount (₹)",
        yaxis_tickprefix="₹",
        yaxis_tickformat=",.0f",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=PLOT_BG,
        font_color=TEXT_COLOR,
        legend=dict(bgcolor=CARD_BG, font_color=TEXT_COLOR, bordercolor=BORDER_COLOR, borderwidth=1),
        hovermode="x unified",
    )
    return fig


# ── 5. Day-of-Week Analysis ────────────────────────────────────────────────────

def plot_day_of_week(dow_df: pd.DataFrame) -> plt.Figure:
    """Bar chart of average expense per day of week."""
    fig, ax = plt.subplots(figsize=(7, 3.5))
    colors  = [PALETTE[i % len(PALETTE)] for i in range(len(dow_df))]
    bars    = ax.bar(dow_df["day_name"], dow_df["avg_amount"], color=colors, alpha=0.92)
    ax.bar_label(bars, labels=[_INR(v) for v in dow_df["avg_amount"]],
                 color="#FFFFFF", fontsize=7.5, padding=2)
    ax.set_title("Average Spending by Day of Week", fontweight="bold")
    ax.set_ylabel("Avg Amount (₹)")
    ax.set_xticklabels(dow_df["day_name"], rotation=30, ha="right", color=TEXT_COLOR)
    _apply_dark_style(fig, [ax])
    fig.tight_layout()
    return fig


# ── 6. Monthly Heatmap ─────────────────────────────────────────────────────────

def plot_monthly_heatmap(df: pd.DataFrame) -> plt.Figure:
    """Heatmap of daily spending with months as rows and days as columns."""
    expenses = df[df["is_expense"]].copy()
    if expenses.empty:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "No data", ha="center", va="center", color=TEXT_COLOR)
        _apply_dark_style(fig, [ax])
        return fig

    pivot = (
        expenses.groupby(["month_name", "day"])["absolute_amount"]
        .sum()
        .unstack(fill_value=0)
    )
    # Order months chronologically
    month_order = expenses.sort_values("date")["month_name"].unique()
    pivot = pivot.reindex([m for m in month_order if m in pivot.index])

    fig, ax = plt.subplots(figsize=(14, max(3, len(pivot) * 0.55)))
    sns.heatmap(
        pivot, ax=ax, cmap="YlOrRd",
        linewidths=0.5, linecolor=BORDER_COLOR,
        cbar_kws={"format": mticker.FuncFormatter(lambda x, _: _INR(x))},
        annot=False,
    )
    ax.set_title("Monthly Spending Heatmap (by Day)", fontweight="bold")
    ax.set_xlabel("Day of Month")
    ax.set_ylabel("")
    ax.tick_params(axis="y", colors=TEXT_COLOR, labelsize=9)
    ax.tick_params(axis="x", colors=TEXT_COLOR, labelsize=8)
    ax.title.set_color("#FFFFFF")
    fig.patch.set_facecolor(BG_COLOR)
    ax.set_facecolor(PLOT_BG)
    fig.tight_layout()
    return fig


# ── 7. Payment Method Distribution ────────────────────────────────────────────

def plot_payment_method(df: pd.DataFrame) -> plt.Figure:
    """Pie chart of payment method usage for expenses."""
    expenses = df[df["is_expense"]].copy()
    if expenses.empty:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "No data", ha="center", va="center", color=TEXT_COLOR)
        _apply_dark_style(fig, [ax])
        return fig

    pm_counts = expenses["payment_method"].value_counts()
    fig, ax   = plt.subplots(figsize=(5.5, 5))
    wedges, texts, autotexts = ax.pie(
        pm_counts.values,
        labels=pm_counts.index,
        autopct="%1.1f%%",
        colors=[PALETTE[i % len(PALETTE)] for i in range(len(pm_counts))],
        startangle=90,
        pctdistance=0.80,
    )
    for t in texts + autotexts:
        t.set_color("#FFFFFF")
        t.set_fontsize(9)
    ax.set_title("Payment Method Distribution", fontweight="bold", color="#FFFFFF")
    _apply_dark_style(fig, [ax])
    ax.yaxis.set_major_formatter(mticker.NullFormatter())
    fig.patch.set_facecolor(BG_COLOR)
    fig.tight_layout()
    return fig


# ── 8. Top Spending Categories (horizontal bar) ────────────────────────────────

def plot_top_categories(category_df: pd.DataFrame, top_n: int = 8) -> go.Figure:
    """Plotly horizontal bar for top-N categories."""
    data = category_df.head(top_n)
    fig  = px.bar(
        data, x="total", y="category", orientation="h",
        color="pct", color_continuous_scale=["#6366F1", "#F43F5E"],
        title=f"Top {top_n} Spending Categories",
        labels={"total": "Total (₹)", "category": "", "pct": "Share (%)"},
    )
    fig.update_traces(
        hovertemplate="<b>%{y}</b><br>₹%{x:,.0f}<extra></extra>"
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor=PLOT_BG,
        font_color=TEXT_COLOR, yaxis=dict(autorange="reversed"),
        xaxis_tickprefix="₹", xaxis_tickformat=",.0f",
    )
    return fig


# ── 9. Largest Transactions ────────────────────────────────────────────────────

def plot_largest_transactions(top_df: pd.DataFrame) -> go.Figure:
    """Plotly bar chart for top-N individual transactions."""
    fig = px.bar(
        top_df,
        x="absolute_amount",
        y=top_df["description"].str[:30] + " (" + top_df["date"].dt.strftime("%d %b") + ")",
        orientation="h",
        color="category",
        color_discrete_sequence=PALETTE,
        title="Largest Individual Transactions",
        labels={"x": "Amount (₹)", "y": ""},
    )
    fig.update_traces(hovertemplate="<b>%{y}</b><br>₹%{x:,.0f}<extra></extra>")
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor=PLOT_BG,
        font_color=TEXT_COLOR, yaxis=dict(autorange="reversed"),
        xaxis_tickprefix="₹", xaxis_tickformat=",.0f",
        showlegend=True,
        legend=dict(bgcolor=CARD_BG, font_color=TEXT_COLOR, bordercolor=BORDER_COLOR, borderwidth=1),
    )
    return fig


# ── 10. Recurring Expense Summary ─────────────────────────────────────────────

def plot_recurring_expenses(df: pd.DataFrame, min_occurrences: int = 3) -> Optional[go.Figure]:
    """
    Identify and plot likely recurring expenses (same description, ≥N occurrences).
    Returns None if no recurring expenses are found.
    """
    expenses = df[df["is_expense"]].copy()
    if expenses.empty:
        return None

    counts = expenses.groupby("description").agg(
        occurrences=("absolute_amount", "count"),
        avg_amount =("absolute_amount", "mean"),
        total      =("absolute_amount", "sum"),
    ).reset_index()

    recurring = counts[counts["occurrences"] >= min_occurrences].sort_values(
        "total", ascending=False
    ).head(15)

    if recurring.empty:
        return None

    fig = px.bar(
        recurring, x="total", y="description", orientation="h",
        color="occurrences", color_continuous_scale="Purples",
        title=f"Recurring Expenses (≥{min_occurrences} occurrences)",
        labels={"total": "Total Spent (₹)", "description": "", "occurrences": "Count"},
    )
    fig.update_traces(hovertemplate="<b>%{y}</b><br>Total: ₹%{x:,.0f}<extra></extra>")
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor=PLOT_BG,
        font_color=TEXT_COLOR, yaxis=dict(autorange="reversed"),
        xaxis_tickprefix="₹", xaxis_tickformat=",.0f",
    )
    return fig


# ── Forecast Chart ─────────────────────────────────────────────────────────────

def plot_forecast(monthly_df: pd.DataFrame, forecast_val: float, method: str) -> go.Figure:
    """Line chart showing historical monthly expenses with next-month forecast."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=monthly_df["year_month_str"],
        y=monthly_df["total_expenses"],
        mode="lines+markers",
        name="Actual Expenses",
        line=dict(color=EXPENSE_COLOR, width=2.5),
        marker=dict(size=7),
    ))
    # Forecast point
    last_month_str = monthly_df["year_month_str"].iloc[-1]
    # Compute next month label
    last_period = monthly_df["year_month"].iloc[-1]
    next_period = last_period + 1
    next_label  = str(next_period)

    fig.add_trace(go.Scatter(
        x=[last_month_str, next_label],
        y=[monthly_df["total_expenses"].iloc[-1], forecast_val],
        mode="lines+markers",
        name="Forecast",
        line=dict(color=PALETTE[3], width=2.5, dash="dash"),
        marker=dict(size=9, symbol="diamond"),
    ))
    fig.add_annotation(
        x=next_label, y=forecast_val,
        text=f"₹{forecast_val:,.0f}",
        showarrow=True, arrowhead=2,
        font=dict(color="#FFFFFF", size=11),
        bgcolor=CARD_BG,
        bordercolor=BORDER_COLOR,
        borderwidth=1,
        borderpad=4,
        ax=40, ay=-40,
    )
    fig.update_layout(
        title=f"Expense Forecast — {method}",
        xaxis_title="Month",
        yaxis_title="Expenses (₹)",
        yaxis_tickprefix="₹",
        yaxis_tickformat=",.0f",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=PLOT_BG,
        font_color=TEXT_COLOR,
        legend=dict(bgcolor=CARD_BG, font_color=TEXT_COLOR, bordercolor=BORDER_COLOR, borderwidth=1),
        hovermode="x unified",
    )
    return fig


# ── Anomaly Chart ──────────────────────────────────────────────────────────────

def plot_anomaly_scatter(df: pd.DataFrame) -> go.Figure:
    """Scatter of expense amounts over time, anomalies highlighted in red."""
    expenses = df[df["is_expense"]].copy()
    if expenses.empty or "is_anomaly" not in expenses.columns:
        fig = go.Figure()
        fig.update_layout(title="No anomaly data available.")
        return fig

    normal   = expenses[~expenses["is_anomaly"]]
    anomalies = expenses[expenses["is_anomaly"]]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=normal["date"], y=normal["absolute_amount"],
        mode="markers", name="Normal",
        marker=dict(color=PALETTE[0], size=6, opacity=0.7),
        hovertemplate="<b>%{customdata}</b><br>₹%{y:,.0f}<extra></extra>",
        customdata=normal["description"],
    ))
    fig.add_trace(go.Scatter(
        x=anomalies["date"], y=anomalies["absolute_amount"],
        mode="markers", name="Anomaly",
        marker=dict(color="#F43F5E", size=11, symbol="x", line=dict(width=2, color="#FFFFFF")),
        hovertemplate="<b>%{customdata}</b><br>₹%{y:,.0f}<extra></extra>",
        customdata=anomalies["description"],
    ))
    fig.update_layout(
        title="Transaction Anomaly Detection",
        xaxis_title="Date",
        yaxis_title="Amount (₹)",
        yaxis_tickprefix="₹", yaxis_tickformat=",.0f",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor=PLOT_BG,
        font_color=TEXT_COLOR,
        legend=dict(bgcolor=CARD_BG, font_color=TEXT_COLOR, bordercolor=BORDER_COLOR, borderwidth=1),
    )
    return fig


# ── Budget Gauge ───────────────────────────────────────────────────────────────

def plot_budget_gauge(spent: float, budget: float, label: str) -> go.Figure:
    """Plotly gauge showing budget utilisation."""
    pct = min(spent / budget * 100, 120) if budget > 0 else 0
    color = "#F43F5E" if pct >= 100 else ("#F59E0B" if pct >= 80 else "#10B981")

    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=spent,
        delta={"reference": budget, "valueformat": ",.0f"},
        title={"text": label, "font": {"color": "#FFFFFF", "size": 14, "weight": 600}},
        number={"prefix": "₹", "valueformat": ",.0f", "font": {"color": "#FFFFFF", "size": 26}},
        gauge={
            "axis":  {"range": [0, budget * 1.2], "tickprefix": "₹",
                      "tickformat": ",.0f", "tickcolor": TEXT_COLOR, "tickfont": {"color": MUTED_TEXT}},
            "bar":   {"color": color},
            "bgcolor": PLOT_BG,
            "bordercolor": BORDER_COLOR,
            "steps": [
                {"range": [0, budget * 0.8],  "color": "rgba(16, 185, 129, 0.15)"},
                {"range": [budget * 0.8, budget], "color": "rgba(245, 158, 11, 0.15)"},
            ],
            "threshold": {
                "line": {"color": "#F43F5E", "width": 3},
                "thickness": 0.75,
                "value": budget,
            },
        },
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", font_color=TEXT_COLOR, height=230,
        margin=dict(l=20, r=20, t=40, b=20),
    )
    return fig

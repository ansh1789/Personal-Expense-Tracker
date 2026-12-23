"""
app.py
------
Personal Expense Analyzer & Budget Advisor — Streamlit application entry point.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import io
import sys
import os

# Ensure the project root is on the path so `src` can be imported
sys.path.insert(0, os.path.dirname(__file__))

import pandas as pd
import streamlit as st

# ── Page config (must be first Streamlit call) ─────────────────────────────────
st.set_page_config(
    page_title="Personal Expense Analyzer",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Project imports ────────────────────────────────────────────────────────────
from src.data_loader       import load_sample_data, load_uploaded_csv
from src.data_cleaning     import clean_transactions, get_expenses, get_income
from src.feature_engineering import (
    add_time_features, add_log_amount,
    monthly_expense_summary, monthly_income_summary, category_summary,
)
from src.analytics         import (
    compute_kpis, month_over_month_change,
    day_of_week_spending, daily_spending,
    category_monthly_trend, top_transactions, generate_text_insights,
)
from src.expense_categorizer import ExpenseCategorizer, train_and_save_categorizer
from src.anomaly_detector    import AnomalyDetector
from src.expense_forecaster  import ExpenseForecaster
from src.budget_advisor      import BudgetConfig, run_advisor
import src.visualizations as viz

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"], .stMarkdown, p, span, div, li, label, input, textarea {
    font-family: 'Plus Jakarta Sans', 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    color: #E2E8F0;
}

/* Headings with crisp white color & refined typography */
h1, h2, h3, h4, h5, h6 {
    color: #FFFFFF !important;
    font-weight: 700 !important;
    letter-spacing: -0.02em !important;
}

h1 { font-size: 2.1rem !important; margin-bottom: 0.8rem !important; }
h2 { font-size: 1.6rem !important; margin-bottom: 0.6rem !important; }
h3 { font-size: 1.25rem !important; margin-bottom: 0.5rem !important; }
h4 { font-size: 1.05rem !important; color: #F1F5F9 !important; font-weight: 600 !important; }

/* Markdown text & elements */
strong, b {
    color: #FFFFFF !important;
    font-weight: 600 !important;
}

blockquote {
    background: rgba(30, 41, 59, 0.5) !important;
    border-left: 4px solid #6366F1 !important;
    border-radius: 0 8px 8px 0 !important;
    padding: 12px 18px !important;
    margin: 14px 0 !important;
    color: #E2E8F0 !important;
}
blockquote p {
    color: #E2E8F0 !important;
    margin: 0 !important;
}

/* Markdown Tables */
table {
    width: 100% !important;
    border-collapse: separate !important;
    border-spacing: 0 !important;
    border-radius: 10px !important;
    overflow: hidden !important;
    border: 1px solid rgba(255, 255, 255, 0.1) !important;
    margin: 16px 0 !important;
    background: rgba(17, 24, 39, 0.7) !important;
}
thead tr {
    background: #151D2E !important;
}
th {
    color: #F8FAFC !important;
    font-weight: 600 !important;
    font-size: 0.82rem !important;
    text-transform: uppercase !important;
    letter-spacing: 0.05em !important;
    padding: 12px 16px !important;
    border-bottom: 1px solid rgba(255, 255, 255, 0.12) !important;
}
td {
    color: #CBD5E1 !important;
    font-size: 0.9rem !important;
    padding: 11px 16px !important;
    border-bottom: 1px solid rgba(255, 255, 255, 0.05) !important;
}
tbody tr:hover {
    background: rgba(99, 102, 241, 0.08) !important;
}

code {
    background: rgba(99, 102, 241, 0.16) !important;
    color: #A5B4FC !important;
    border: 1px solid rgba(99, 102, 241, 0.25) !important;
    border-radius: 5px !important;
    padding: 2px 7px !important;
    font-size: 0.85em !important;
}

/* Page Canvas Background with ambient glow */
.stApp {
    background: 
        radial-gradient(circle at 10% 0%, rgba(99, 102, 241, 0.14) 0%, transparent 45%),
        radial-gradient(circle at 90% 12%, rgba(14, 165, 233, 0.10) 0%, transparent 40%),
        radial-gradient(circle at 50% 95%, rgba(139, 92, 246, 0.08) 0%, transparent 50%),
        #0A0D14 !important;
}

/* Sidebar styling */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0D121F 0%, #070A10 100%) !important;
    border-right: 1px solid rgba(255, 255, 255, 0.08) !important;
}
[data-testid="stSidebar"] h1, 
[data-testid="stSidebar"] h2, 
[data-testid="stSidebar"] h3 {
    color: #FFFFFF !important;
}
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] label {
    color: #CBD5E1 !important;
}

/* Sidebar radio buttons as interactive navigation items */
[data-testid="stSidebar"] .stRadio div[role="radiogroup"] {
    gap: 6px !important;
}
[data-testid="stSidebar"] .stRadio div[role="radiogroup"] > label {
    background: rgba(255, 255, 255, 0.03) !important;
    border: 1px solid rgba(255, 255, 255, 0.06) !important;
    border-radius: 8px !important;
    padding: 8px 14px !important;
    margin: 0 !important;
    transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1) !important;
    cursor: pointer !important;
    display: flex !important;
    align-items: center !important;
}
[data-testid="stSidebar"] .stRadio div[role="radiogroup"] > label:hover {
    background: rgba(99, 102, 241, 0.15) !important;
    border-color: rgba(99, 102, 241, 0.35) !important;
    transform: translateX(2px) !important;
}
[data-testid="stSidebar"] .stRadio div[role="radiogroup"] > label:has(input:checked) {
    background: linear-gradient(135deg, rgba(99, 102, 241, 0.35) 0%, rgba(79, 70, 229, 0.45) 100%) !important;
    border-color: #6366F1 !important;
    box-shadow: 0 4px 14px rgba(99, 102, 241, 0.3) !important;
}
[data-testid="stSidebar"] .stRadio div[role="radiogroup"] > label p {
    color: #F8FAFC !important;
    font-weight: 500 !important;
    margin: 0 !important;
}

/* Metric Cards */
[data-testid="metric-container"] {
    background: linear-gradient(135deg, rgba(21, 28, 44, 0.95) 0%, rgba(15, 20, 32, 0.98) 100%) !important;
    border: 1px solid rgba(99, 102, 241, 0.25) !important;
    border-radius: 14px !important;
    padding: 16px 20px !important;
    box-shadow: 0 8px 24px -4px rgba(0, 0, 0, 0.4), inset 0 1px 0 rgba(255, 255, 255, 0.08) !important;
    transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease !important;
}
[data-testid="metric-container"]:hover {
    transform: translateY(-2px) !important;
    border-color: rgba(99, 102, 241, 0.5) !important;
    box-shadow: 0 12px 28px -4px rgba(99, 102, 241, 0.25), inset 0 1px 0 rgba(255, 255, 255, 0.12) !important;
}
[data-testid="metric-container"] label {
    color: #94A3B8 !important;
    font-size: 0.78rem !important;
    font-weight: 600 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.06em !important;
}
[data-testid="metric-container"] [data-testid="stMetricValue"] {
    font-size: 1.85rem !important;
    font-weight: 700 !important;
    color: #FFFFFF !important;
    letter-spacing: -0.02em !important;
}
[data-testid="stMetricDelta"] {
    font-size: 0.82rem !important;
    font-weight: 600 !important;
}

/* Section Header */
.section-header {
    font-size: 1.35rem;
    font-weight: 700;
    color: #FFFFFF !important;
    padding: 12px 20px;
    background: linear-gradient(90deg, rgba(99, 102, 241, 0.18) 0%, rgba(14, 165, 233, 0.05) 100%);
    border-left: 4px solid #6366F1;
    border-radius: 8px;
    margin-bottom: 20px;
    letter-spacing: -0.01em;
    box-shadow: 0 4px 14px rgba(0, 0, 0, 0.2);
}

/* Insight Box */
.insight-box {
    background: linear-gradient(135deg, rgba(23, 31, 48, 0.85) 0%, rgba(15, 22, 36, 0.9) 100%) !important;
    border: 1px solid rgba(255, 255, 255, 0.08) !important;
    border-left: 4px solid #6366F1 !important;
    border-radius: 10px !important;
    padding: 14px 18px !important;
    margin: 10px 0 !important;
    color: #E2E8F0 !important;
    font-size: 0.92rem !important;
    line-height: 1.55 !important;
    box-shadow: 0 4px 16px rgba(0, 0, 0, 0.2) !important;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, #6366F1 0%, #4F46E5 100%) !important;
    color: #FFFFFF !important;
    border: 1px solid rgba(255, 255, 255, 0.18) !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    font-size: 0.9rem !important;
    padding: 9px 20px !important;
    box-shadow: 0 4px 14px rgba(99, 102, 241, 0.35) !important;
    transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1) !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 22px rgba(99, 102, 241, 0.5) !important;
    border-color: rgba(255, 255, 255, 0.3) !important;
}
.stButton > button:active {
    transform: translateY(0px) !important;
}

/* Download buttons */
.stDownloadButton > button {
    background: linear-gradient(135deg, #0EA5E9 0%, #0284C7 100%) !important;
    color: #FFFFFF !important;
    border: 1px solid rgba(255, 255, 255, 0.18) !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    box-shadow: 0 4px 14px rgba(14, 165, 233, 0.3) !important;
    transition: all 0.2s ease !important;
}
.stDownloadButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 22px rgba(14, 165, 233, 0.45) !important;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 8px !important;
    background: rgba(15, 23, 42, 0.6) !important;
    padding: 6px !important;
    border-radius: 12px !important;
    border: 1px solid rgba(255, 255, 255, 0.08) !important;
}
.stTabs [data-baseweb="tab"] {
    background: transparent !important;
    border-radius: 8px !important;
    color: #94A3B8 !important;
    padding: 8px 18px !important;
    font-weight: 500 !important;
    border: none !important;
    transition: all 0.2s ease !important;
}
.stTabs [data-baseweb="tab"]:hover {
    color: #F8FAFC !important;
    background: rgba(255, 255, 255, 0.05) !important;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #6366F1 0%, #4F46E5 100%) !important;
    color: #FFFFFF !important;
    font-weight: 600 !important;
    box-shadow: 0 4px 14px rgba(99, 102, 241, 0.4) !important;
}

/* Inputs, Selectboxes, Datepickers */
.stTextInput > div > div,
.stNumberInput > div > div,
.stSelectbox > div > div,
.stMultiSelect > div > div,
.stDateInput > div > div {
    background: rgba(21, 28, 44, 0.85) !important;
    border: 1px solid rgba(255, 255, 255, 0.12) !important;
    border-radius: 8px !important;
    color: #F8FAFC !important;
}
.stTextInput input, .stNumberInput input {
    color: #F8FAFC !important;
}
.stSelectbox [data-baseweb="select"] * {
    color: #F8FAFC !important;
}

/* Dataframe styling */
[data-testid="stDataFrame"] {
    border-radius: 10px;
    border: 1px solid rgba(255, 255, 255, 0.08);
    overflow: hidden;
}

/* Expanders */
[data-testid="stExpander"] {
    background: rgba(18, 24, 38, 0.55) !important;
    border: 1px solid rgba(255, 255, 255, 0.08) !important;
    border-radius: 10px !important;
}
[data-testid="stExpander"] summary {
    color: #F8FAFC !important;
    font-weight: 600 !important;
}

/* Hero & Feature Components */
.hero-card {
    background: linear-gradient(135deg, rgba(30, 41, 64, 0.75) 0%, rgba(15, 23, 42, 0.85) 100%);
    border: 1px solid rgba(99, 102, 241, 0.25);
    border-radius: 16px;
    padding: 30px 34px;
    margin-bottom: 22px;
    box-shadow: 0 12px 32px -8px rgba(0, 0, 0, 0.5), inset 0 1px 0 rgba(255, 255, 255, 0.1);
    backdrop-filter: blur(10px);
}
.hero-tag {
    display: inline-block;
    background: rgba(99, 102, 241, 0.2);
    border: 1px solid rgba(99, 102, 241, 0.4);
    color: #A5B4FC;
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    padding: 4px 12px;
    border-radius: 20px;
    margin-bottom: 12px;
}
.hero-title {
    font-size: 2.1rem !important;
    font-weight: 800 !important;
    color: #FFFFFF !important;
    letter-spacing: -0.03em !important;
    line-height: 1.25 !important;
    margin: 0 0 10px 0 !important;
}
.hero-desc {
    color: #CBD5E1 !important;
    font-size: 1.02rem !important;
    line-height: 1.6 !important;
    margin: 0 !important;
    max-width: 820px;
}
.action-card {
    background: rgba(21, 28, 44, 0.65);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 12px;
    padding: 16px 20px;
    margin-bottom: 10px;
}
.action-card-header {
    display: flex;
    align-items: center;
    gap: 14px;
}
.feature-box {
    background: rgba(21, 28, 44, 0.6);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 12px;
    padding: 20px 18px;
    height: 100%;
    transition: transform 0.2s ease, border-color 0.2s ease;
}
.feature-box:hover {
    transform: translateY(-3px);
    border-color: rgba(99, 102, 241, 0.4);
}
.feature-icon {
    font-size: 28px;
    margin-bottom: 10px;
}
.feature-title {
    color: #FFFFFF;
    font-weight: 700;
    font-size: 1rem;
    margin-bottom: 6px;
}
.feature-text {
    color: #94A3B8;
    font-size: 0.85rem;
    line-height: 1.45;
}
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# ── Helpers ────────────────────────────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════

def fmt_inr(value: float) -> str:
    """Format a number as Indian Rupees."""
    if abs(value) >= 1_00_000:
        return f"₹{value / 1_00_000:.2f}L"
    return f"₹{value:,.0f}"


@st.cache_data(show_spinner=False)
def cached_load_sample() -> tuple:
    result = load_sample_data()
    return result.df, result.success, result.errors, result.warnings


def apply_filters(df: pd.DataFrame) -> pd.DataFrame:
    """Apply sidebar filters to the dataframe and return filtered copy."""
    out = df.copy()

    # Date range
    if "filter_date_range" in st.session_state:
        d_min, d_max = st.session_state["filter_date_range"]
        out = out[(out["date"].dt.date >= d_min) & (out["date"].dt.date <= d_max)]

    # Categories
    if st.session_state.get("filter_categories"):
        out = out[out["category"].isin(st.session_state["filter_categories"])]

    # Transaction type
    if st.session_state.get("filter_types"):
        out = out[out["transaction_type"].isin(st.session_state["filter_types"])]

    # Payment method
    if st.session_state.get("filter_payment"):
        out = out[out["payment_method"].isin(st.session_state["filter_payment"])]

    return out


# ═══════════════════════════════════════════════════════════════════════════════
# ── Session-state initialisation ───────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════

def init_session_state() -> None:
    defaults = {
        "raw_df":           None,
        "clean_df":         None,
        "feat_df":          None,
        "duplicate_df":     None,
        "categorizer":      None,
        "anomaly_detector": None,
        "forecaster":       None,
        "data_loaded":      False,
        "ml_trained":       False,
        "anomaly_run":      False,
        "forecast_run":     False,
        "budget_config":    BudgetConfig(),
        "user_corrections": {},     # {transaction_id: corrected_category}
        "reviewed_anomalies": set(),
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


# ═══════════════════════════════════════════════════════════════════════════════
# ── Data Loading ───────────────────────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════

def load_and_process(raw_df: pd.DataFrame) -> None:
    """Clean, feature-engineer, and store the DataFrame in session state."""
    from src.data_cleaning import clean_transactions
    clean_res = clean_transactions(raw_df)

    for note in clean_res.notes:
        st.info(note)

    feat_df = add_time_features(clean_res.df)
    feat_df = add_log_amount(feat_df)

    st.session_state["raw_df"]       = raw_df
    st.session_state["clean_df"]     = clean_res.df
    st.session_state["feat_df"]      = feat_df
    st.session_state["duplicate_df"] = clean_res.duplicate_df
    st.session_state["data_loaded"]  = True
    # Reset ML state on new data load
    st.session_state["ml_trained"]   = False
    st.session_state["anomaly_run"]  = False
    st.session_state["forecast_run"] = False
    st.session_state["categorizer"]  = None


# ═══════════════════════════════════════════════════════════════════════════════
# ── Sidebar ────────────────────────────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════

def render_sidebar() -> str:
    """Render sidebar and return the selected page name."""
    with st.sidebar:
        st.markdown("""
        <div style="display:flex; align-items:center; gap:12px; margin: 4px 0 16px 0;">
            <div style="background: linear-gradient(135deg, #6366F1, #8B5CF6); width:42px; height:42px; border-radius:12px; display:flex; align-items:center; justify-content:center; font-size:22px; box-shadow: 0 4px 14px rgba(99,102,241,0.35); flex-shrink:0;">💰</div>
            <div>
                <div style="font-size:1.15rem; font-weight:800; color:#FFFFFF; letter-spacing:-0.02em; line-height:1.2;">FinTrack AI</div>
                <div style="font-size:0.75rem; color:#94A3B8; font-weight:500;">Expense & Budget Advisor</div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        st.markdown("---")

        # ── Data source ───────────────────────────────────────────────────────
        st.markdown("### 📂 Data Source")
        data_source = st.radio(
            "Choose data source",
            ["Use Sample Data", "Upload My CSV"],
            key="data_source_radio",
            label_visibility="collapsed",
        )

        if data_source == "Use Sample Data":
            if st.button("▶ Load Sample Data", use_container_width=True):
                with st.spinner("Loading sample data…"):
                    df, ok, errors, warnings = cached_load_sample()
                    if not ok:
                        for e in errors:
                            st.error(e)
                    else:
                        for w in warnings:
                            st.warning(w)
                        load_and_process(df)
                        st.success(f"Loaded {len(df)} transactions.")

        else:
            uploaded = st.file_uploader(
                "Upload transactions CSV",
                type=["csv"],
                key="csv_uploader",
                help="Must have columns: transaction_id, date, description, amount, transaction_type, category, payment_method",
            )
            if uploaded:
                with st.spinner("Validating and loading…"):
                    result = load_uploaded_csv(uploaded)
                    if not result.success:
                        for e in result.errors:
                            st.error(e)
                    else:
                        for w in result.warnings:
                            st.warning(w)
                        load_and_process(result.df)
                        st.success(f"Loaded {len(result.df)} transactions.")

            # Download sample template
            st.markdown("---")
            sample_csv = (
                "transaction_id,date,description,amount,transaction_type,category,payment_method\n"
                "TXN00001,2025-11-01,Monthly Salary,50000,Income,Income,Net Banking\n"
                "TXN00002,2025-11-03,Big Bazaar,850,Expense,Groceries,UPI\n"
                "TXN00003,2025-11-05,Metro Recharge,500,Expense,Transport,UPI\n"
            )
            st.download_button(
                "⬇ Download Sample Template",
                data=sample_csv,
                file_name="sample_template.csv",
                mime="text/csv",
                use_container_width=True,
            )

        st.markdown("---")

        # ── Filters (only when data is loaded) ────────────────────────────────
        if st.session_state["data_loaded"]:
            df = st.session_state["feat_df"]
            st.markdown("### 🔍 Filters")

            # Date range
            min_date = df["date"].min().date()
            max_date = df["date"].max().date()
            date_range = st.date_input(
                "Date range",
                value=(min_date, max_date),
                min_value=min_date,
                max_value=max_date,
                key="filter_date_range",
            )

            # Categories
            all_cats = sorted(df["category"].unique().tolist())
            st.multiselect(
                "Categories",
                options=all_cats,
                default=[],
                key="filter_categories",
                placeholder="All categories",
            )

            # Transaction type
            all_types = sorted(df["transaction_type"].unique().tolist())
            st.multiselect(
                "Transaction type",
                options=all_types,
                default=[],
                key="filter_types",
                placeholder="All types",
            )

            # Payment method
            all_pm = sorted(df["payment_method"].unique().tolist())
            st.multiselect(
                "Payment method",
                options=all_pm,
                default=[],
                key="filter_payment",
                placeholder="All methods",
            )

        st.markdown("---")

        # ── Navigation ────────────────────────────────────────────────────────
        st.markdown("### 🗺️ Navigation")
        page = st.radio(
            "Go to",
            [
                "🏠 Overview",
                "📊 Spending Analytics",
                "🔍 Transaction Explorer",
                "🤖 ML Categorizer",
                "🚨 Anomaly Detection",
                "📈 Expense Forecast",
                "💡 Budget Advisor",
            ],
            key="nav_page",
            label_visibility="collapsed",
        )

        st.markdown("---")
        st.caption("⚠️ All processing is done locally. No data leaves your device.")

    return page


# ═══════════════════════════════════════════════════════════════════════════════
# ── Page: Overview ─────────────────────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════

def page_overview(df: pd.DataFrame) -> None:
    st.markdown('<div class="section-header">🏠 Overview Dashboard</div>', unsafe_allow_html=True)

    kpis = compute_kpis(df)
    monthly_exp = monthly_expense_summary(df)
    mom_change  = month_over_month_change(monthly_exp)

    # ── KPI Row ───────────────────────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("💵 Total Income",    fmt_inr(kpis["total_income"]))
    c2.metric("💸 Total Expenses",  fmt_inr(kpis["total_expenses"]))
    net = kpis["net_cashflow"]
    c3.metric("📊 Net Cash Flow",   fmt_inr(net),
              delta=fmt_inr(net), delta_color="normal")

    if kpis["savings_rate"] is not None:
        c4.metric("💰 Savings Rate",
                  f"{kpis['savings_rate']:.1f}%",
                  delta=f"{kpis['savings_rate']:.1f}% of income")
    else:
        c4.metric("💰 Savings Rate", "N/A", help="Add income transactions to calculate.")

    c5, c6, c7, c8 = st.columns(4)
    c5.metric("📅 Avg Daily Expense", fmt_inr(kpis["avg_daily_expense"]))
    c6.metric("🔢 Total Transactions", f"{kpis['n_transactions']:,}")
    c7.metric("📉 Expense Txns", f"{kpis['n_expense_txns']:,}")
    if mom_change is not None:
        arrow = "🔺" if mom_change > 0 else "🔻"
        c8.metric("📆 MoM Change", f"{arrow} {abs(mom_change):.1f}%",
                  delta=f"{mom_change:.1f}%",
                  delta_color="inverse")
    else:
        c8.metric("📆 MoM Change", "N/A", help="Need ≥2 months of data.")

    st.markdown("---")

    # ── Mini charts ───────────────────────────────────────────────────────────
    col_left, col_right = st.columns([1.6, 1])

    with col_left:
        st.markdown("#### Monthly Income vs Expenses")
        monthly_inc = monthly_income_summary(df)
        if not monthly_exp.empty:
            fig = viz.plot_monthly_income_vs_expenses(monthly_exp, monthly_inc)
            st.pyplot(fig, use_container_width=True)
        else:
            st.info("No data to display.")

    with col_right:
        st.markdown("#### Category Breakdown")
        cat_df = category_summary(df)
        if not cat_df.empty:
            donut = viz.plot_category_donut(cat_df)
            st.plotly_chart(donut, use_container_width=True)
        else:
            st.info("No expense data.")

    # ── Text insights ─────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("#### 💡 Key Insights")
    cat_df = category_summary(df)
    insights = generate_text_insights(df, monthly_exp, cat_df)
    for ins in insights:
        st.markdown(f'<div class="insight-box">{ins}</div>', unsafe_allow_html=True)

    # ── Duplicates warning ────────────────────────────────────────────────────
    dup_df = st.session_state.get("duplicate_df", pd.DataFrame())
    if dup_df is not None and not dup_df.empty:
        with st.expander(f"⚠️ {len(dup_df)} Potential Duplicate Transactions Removed"):
            st.dataframe(
                dup_df[["date", "description", "amount", "category"]].reset_index(drop=True),
                use_container_width=True,
            )


# ═══════════════════════════════════════════════════════════════════════════════
# ── Page: Spending Analytics ───────────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════

def page_spending_analytics(df: pd.DataFrame) -> None:
    st.markdown('<div class="section-header">📊 Spending Analytics</div>', unsafe_allow_html=True)

    cat_df     = category_summary(df)
    daily_df   = daily_spending(df)
    dow_df     = day_of_week_spending(df)
    monthly_exp = monthly_expense_summary(df)
    monthly_inc = monthly_income_summary(df)
    top_txns    = top_transactions(df, n=10)

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📅 Monthly", "🏷️ By Category", "📆 By Day", "🗓️ Heatmap", "💳 Other"
    ])

    with tab1:
        st.markdown("#### Monthly Income vs Expenses")
        if not monthly_exp.empty:
            st.pyplot(viz.plot_monthly_income_vs_expenses(monthly_exp, monthly_inc), use_container_width=True)
        st.markdown("#### Daily Spending Trend")
        if not daily_df.empty:
            st.plotly_chart(viz.plot_daily_trend(daily_df), use_container_width=True)

    with tab2:
        if not cat_df.empty:
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("#### Spending by Category")
                st.pyplot(viz.plot_category_bar(cat_df), use_container_width=True)
            with col2:
                st.markdown("#### Category Share")
                st.plotly_chart(viz.plot_category_donut(cat_df), use_container_width=True)

            st.markdown("#### Top Categories")
            st.plotly_chart(viz.plot_top_categories(cat_df), use_container_width=True)

            st.markdown("#### Category Data")
            display_df = cat_df.copy()
            display_df["total"] = display_df["total"].apply(fmt_inr)
            display_df["pct"]   = display_df["pct"].apply(lambda x: f"{x:.1f}%")
            st.dataframe(display_df, use_container_width=True, hide_index=True)
        else:
            st.info("No expense data in selected range.")

    with tab3:
        if not dow_df.empty:
            st.markdown("#### Avg Spending by Day of Week")
            st.pyplot(viz.plot_day_of_week(dow_df), use_container_width=True)

    with tab4:
        st.markdown("#### Monthly Spending Heatmap")
        st.pyplot(viz.plot_monthly_heatmap(df), use_container_width=True)

    with tab5:
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("#### Payment Method Distribution")
            st.pyplot(viz.plot_payment_method(df), use_container_width=True)
        with col2:
            st.markdown("#### Largest Transactions")
            if not top_txns.empty:
                st.plotly_chart(viz.plot_largest_transactions(top_txns), use_container_width=True)

        st.markdown("#### Recurring Expenses")
        rec_fig = viz.plot_recurring_expenses(df)
        if rec_fig:
            st.plotly_chart(rec_fig, use_container_width=True)
        else:
            st.info("No recurring patterns detected with current filters (need ≥3 occurrences of same description).")

    # ── Insights ──────────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("#### 💡 Analytics Insights")
    insights = generate_text_insights(df, monthly_exp, cat_df)
    for ins in insights:
        st.markdown(f'<div class="insight-box">{ins}</div>', unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# ── Page: Transaction Explorer ─────────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════

def page_transaction_explorer(df: pd.DataFrame) -> None:
    st.markdown('<div class="section-header">🔍 Transaction Explorer</div>', unsafe_allow_html=True)

    # ── Search and secondary filters ──────────────────────────────────────────
    col1, col2, col3 = st.columns([2, 1, 1])
    with col1:
        search = st.text_input("🔎 Search description", placeholder="e.g. Zomato, Netflix…", key="txn_search")
    with col2:
        sort_col = st.selectbox("Sort by", ["date", "absolute_amount"], key="txn_sort_col")
    with col3:
        sort_asc = st.selectbox("Order", ["Descending", "Ascending"], key="txn_sort_order")

    # Apply search
    display = df.copy()
    if search.strip():
        display = display[display["description"].str.contains(search.strip(), case=False, na=False)]

    # Sort
    display = display.sort_values(sort_col, ascending=(sort_asc == "Ascending"))

    # Add ML predictions if available
    if st.session_state.get("ml_trained") and st.session_state.get("categorizer"):
        cat_model: ExpenseCategorizer = st.session_state["categorizer"]
        expense_mask = display["is_expense"]
        if expense_mask.any():
            preds = cat_model.predict(display.loc[expense_mask, "description"].tolist())
            display.loc[expense_mask, "ML Category"]  = [p["predicted_category"] for p in preds]
            display.loc[expense_mask, "ML Confidence"] = [f"{p['confidence']:.0%}" for p in preds]
            display.loc[expense_mask, "Uncertain"]    = [p["is_uncertain"] for p in preds]
        display["ML Category"]   = display.get("ML Category", pd.Series("", index=display.index)).fillna("")
        display["ML Confidence"] = display.get("ML Confidence", pd.Series("", index=display.index)).fillna("")

    # Add anomaly flags
    if "is_anomaly" in display.columns:
        display["⚠️ Anomaly"] = display["is_anomaly"].map({True: "🚨 Yes", False: ""})

    # Show columns
    show_cols = ["date", "description", "category", "absolute_amount",
                 "transaction_type", "payment_method"]
    if "ML Category" in display.columns:
        show_cols += ["ML Category", "ML Confidence"]
    if "⚠️ Anomaly" in display.columns:
        show_cols.append("⚠️ Anomaly")

    st.markdown(f"**Showing {len(display):,} transactions**")
    st.dataframe(
        display[show_cols].rename(columns={"absolute_amount": "Amount (₹)"}),
        use_container_width=True,
        hide_index=True,
    )

    # ── Export ────────────────────────────────────────────────────────────────
    csv_bytes = display[show_cols].to_csv(index=False).encode()
    st.download_button(
        "⬇ Download filtered transactions (CSV)",
        data=csv_bytes,
        file_name="filtered_transactions.csv",
        mime="text/csv",
    )

    # ── Category correction ───────────────────────────────────────────────────
    if st.session_state.get("ml_trained"):
        with st.expander("✏️ Correct ML Category Predictions"):
            st.caption("Select a transaction and assign the correct category.")
            sel_txn = st.selectbox(
                "Transaction ID",
                options=display["transaction_id"].tolist()[:50],
                key="correction_txn_id",
            )
            all_cats = sorted(df["category"].unique().tolist())
            correct_cat = st.selectbox("Correct category", all_cats, key="correction_cat")
            if st.button("Save Correction", key="save_correction"):
                st.session_state["user_corrections"][sel_txn] = correct_cat
                st.success(f"Correction saved: {sel_txn} → {correct_cat}")

        if st.session_state["user_corrections"]:
            st.markdown(f"**{len(st.session_state['user_corrections'])} user corrections saved this session.**")


# ═══════════════════════════════════════════════════════════════════════════════
# ── Page: ML Categorizer ───────────────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════

def page_ml_categorizer(df: pd.DataFrame) -> None:
    st.markdown('<div class="section-header">🤖 ML Expense Categorizer</div>', unsafe_allow_html=True)

    st.markdown("""
    This module trains a **TF-IDF + Logistic Regression** text classifier on your
    transaction descriptions to predict expense categories.

    > **How it works:** TF-IDF converts each description into a weighted word vector.
    > Logistic Regression learns a decision boundary between categories in that vector
    > space.  The pipeline is fit *only* on training data to prevent data leakage.
    """)

    col1, col2 = st.columns([1, 2])
    with col1:
        test_size = st.slider("Test split size", 0.1, 0.4, 0.2, 0.05, key="cat_test_size")
        train_btn = st.button("🚀 Train / Retrain Model", key="train_cat_btn", use_container_width=True)

    if train_btn:
        with st.spinner("Training classifier…"):
            cat, ok, msg = train_and_save_categorizer(df)
            if ok:
                st.session_state["categorizer"] = cat
                st.session_state["ml_trained"]  = True
                st.success(msg)
            else:
                st.error(msg)

    if not st.session_state.get("ml_trained"):
        # Try loading saved model
        cat = ExpenseCategorizer()
        if cat.load():
            st.session_state["categorizer"] = cat
            st.session_state["ml_trained"]  = True
            st.info("Loaded previously trained model from disk.")

    if st.session_state.get("ml_trained"):
        cat: ExpenseCategorizer = st.session_state["categorizer"]

        st.markdown("---")
        st.markdown("#### 📋 Model Evaluation")
        report = cat.eval_report

        col1, col2, col3 = st.columns(3)
        acc = report.get("classification_report", {}).get("accuracy", 0)
        col1.metric("Accuracy", f"{acc:.1%}")
        col2.metric("Training samples", report.get("n_train", "—"))
        col3.metric("Test samples", report.get("n_test", "—"))

        # Classification report table
        cr = report.get("classification_report", {})
        cr_rows = [
            {"Class": k, "Precision": f"{v.get('precision', 0):.2f}",
             "Recall": f"{v.get('recall', 0):.2f}", "F1": f"{v.get('f1-score', 0):.2f}",
             "Support": int(v.get("support", 0))}
            for k, v in cr.items()
            if isinstance(v, dict) and k not in ("accuracy",)
        ]
        if cr_rows:
            st.dataframe(pd.DataFrame(cr_rows), use_container_width=True, hide_index=True)

        # Model limitations
        with st.expander("⚠️ Model Limitations"):
            st.markdown("""
            - The model is trained on the **synthetic sample dataset**.  Performance on real data
              may differ.
            - Logistic Regression assumes linear separability in TF-IDF space.
            - Short or generic descriptions (e.g. "Cash") will have low confidence.
            - Categories with fewer than 2 examples are excluded from training.
            - Always review **uncertain** (confidence < 50%) predictions manually.
            """)

        # Live prediction
        st.markdown("---")
        st.markdown("#### 🔮 Try a Prediction")
        test_desc = st.text_input("Transaction description", "Zomato Order", key="pred_input")
        if st.button("Predict Category", key="pred_btn"):
            result = cat.predict_single(test_desc)
            col_a, col_b = st.columns(2)
            col_a.metric("Predicted Category", result["predicted_category"])
            col_b.metric("Confidence",         f"{result['confidence']:.0%}")
            if result["is_uncertain"]:
                st.warning("Low confidence — please review this prediction manually.")


# ═══════════════════════════════════════════════════════════════════════════════
# ── Page: Anomaly Detection ────────────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════

def page_anomaly_detection(df: pd.DataFrame) -> None:
    st.markdown('<div class="section-header">🚨 Anomaly Detection</div>', unsafe_allow_html=True)

    st.markdown("""
    Uses **Isolation Forest** — an unsupervised algorithm that identifies transactions
    in sparse, unusual regions of the feature space.

    > ⚠️ **Important:** An anomaly is a *statistically unusual* transaction.
    > It is **not** automatically fraud, an error, or anything negative.
    > Always review flagged transactions in context.
    """)

    col1, col2 = st.columns([1, 2])
    with col1:
        contamination = st.slider(
            "Contamination (% flagged)",
            min_value=1, max_value=20, value=5, step=1,
            key="contamination_slider",
            help="Approximate % of transactions to flag as anomalies.",
        )
        run_btn = st.button("🔍 Run Anomaly Detection", key="run_anomaly", use_container_width=True)

    if run_btn:
        with st.spinner("Running Isolation Forest…"):
            detector = AnomalyDetector(contamination=contamination / 100)
            annotated_df, msg = detector.fit_predict(df)
            st.session_state["feat_df"]      = annotated_df
            st.session_state["anomaly_run"]  = True
            st.session_state["anomaly_detector"] = detector
            st.info(msg)

    if not st.session_state.get("anomaly_run"):
        st.info("Click 'Run Anomaly Detection' to analyse your transactions.")
        return

    feat_df = st.session_state["feat_df"]
    if "is_anomaly" not in feat_df.columns:
        st.warning("Run anomaly detection first.")
        return

    anomalies = feat_df[feat_df["is_anomaly"]]

    # ── Scatter chart ─────────────────────────────────────────────────────────
    st.plotly_chart(viz.plot_anomaly_scatter(feat_df), use_container_width=True)

    # ── Anomaly table ─────────────────────────────────────────────────────────
    st.markdown(f"#### 🚨 {len(anomalies)} Flagged Transactions")
    if anomalies.empty:
        st.success("No anomalies detected with current settings.")
    else:
        show = anomalies[["date", "description", "category",
                           "absolute_amount", "payment_method", "anomaly_score"]].copy()
        show["anomaly_score"] = show["anomaly_score"].round(4)
        show = show.rename(columns={"absolute_amount": "Amount (₹)"})
        st.dataframe(show.reset_index(drop=True), use_container_width=True, hide_index=True)

        # Mark as reviewed
        reviewed = st.session_state.get("reviewed_anomalies", set())
        with st.expander("✅ Mark Anomalies as Reviewed"):
            sel = st.multiselect(
                "Select transactions to mark as 'Not unusual'",
                options=anomalies["transaction_id"].tolist(),
                default=[t for t in anomalies["transaction_id"] if t in reviewed],
                key="review_select",
            )
            if st.button("Save reviews", key="save_reviews"):
                st.session_state["reviewed_anomalies"] = set(sel)
                st.success(f"{len(sel)} transaction(s) marked as reviewed.")


# ═══════════════════════════════════════════════════════════════════════════════
# ── Page: Expense Forecast ─────────────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════

def page_expense_forecast(df: pd.DataFrame) -> None:
    st.markdown('<div class="section-header">📈 Expense Forecast</div>', unsafe_allow_html=True)

    st.markdown("""
    Forecasts **next month's total expenses** using:
    1. **Baseline:** Rolling 3-month average (used when data is limited).
    2. **Ridge Regression** on lag features (lag-1, lag-2, lag-3, rolling mean) when
       ≥6 months of history are available.

    > Forecasts are **estimates based on historical patterns**, not guarantees.
    > Validation uses a **chronological holdout** — future data is never used to train.
    """)

    run_btn = st.button("📊 Run Forecast", key="run_forecast_btn", use_container_width=True)

    if run_btn:
        with st.spinner("Forecasting…"):
            forecaster = ExpenseForecaster()
            forecast_val, msg = forecaster.fit_predict(df)
            st.session_state["forecaster"]    = forecaster
            st.session_state["forecast_run"] = True
            if forecast_val is not None:
                st.success(msg)
            else:
                st.warning(msg)

    if not st.session_state.get("forecast_run"):
        st.info("Click 'Run Forecast' to predict next month's expenses.")
        return

    forecaster: ExpenseForecaster = st.session_state["forecaster"]
    if forecaster.forecast_value is None:
        st.warning("Forecasting could not complete. Check the message above.")
        return

    # ── KPIs ──────────────────────────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("📅 Forecast",       fmt_inr(forecaster.forecast_value))
    c2.metric("🔧 Method",          forecaster.method_used.split("(")[0].strip())
    if forecaster.mae is not None:
        c3.metric("📉 Validation MAE",  fmt_inr(forecaster.mae))
        c4.metric("📉 Validation RMSE", fmt_inr(forecaster.rmse))

    # ── Chart ─────────────────────────────────────────────────────────────────
    monthly_df = forecaster.monthly_totals
    if monthly_df is not None and not monthly_df.empty:
        monthly_df["year_month_str"] = monthly_df["year_month"].astype(str)
        fig = viz.plot_forecast(monthly_df, forecaster.forecast_value, forecaster.method_used)
        st.plotly_chart(fig, use_container_width=True)

    # ── Validation table ──────────────────────────────────────────────────────
    if forecaster.validation_df is not None:
        st.markdown("#### Holdout Validation Results")
        val = forecaster.validation_df.copy()
        val["actual"]    = val["actual"].apply(fmt_inr)
        val["predicted"] = val["predicted"].apply(fmt_inr)
        st.dataframe(val, use_container_width=True, hide_index=True)

    st.caption(
        "⚠️ Forecasts are educational estimates. Do not use them as the sole basis "
        "for financial decisions. Past spending patterns may not reflect future behaviour."
    )


# ═══════════════════════════════════════════════════════════════════════════════
# ── Page: Budget Advisor ───────────────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════

def page_budget_advisor(df: pd.DataFrame) -> None:
    st.markdown('<div class="section-header">💡 Budget Advisor</div>', unsafe_allow_html=True)

    st.markdown("""
    Configure your budget targets below.  The advisor generates **data-driven
    observations and recommendations** based on your actual spending.

    > 📢 This tool is for **educational budgeting purposes** only and is not
    > professional financial advice.
    """)

    # ── Budget configuration ──────────────────────────────────────────────────
    with st.expander("⚙️ Budget Configuration", expanded=True):
        col1, col2, col3 = st.columns(3)
        with col1:
            monthly_income = st.number_input(
                "Monthly income (₹)", min_value=0, value=50000, step=1000, key="budget_income"
            )
        with col2:
            total_budget = st.number_input(
                "Total monthly budget (₹)", min_value=0, value=35000, step=500, key="budget_total"
            )
        with col3:
            savings_target = st.number_input(
                "Savings target (%)", min_value=0, max_value=100, value=20, key="budget_savings_pct"
            )

        st.markdown("**Category-wise budgets (₹ per month)**")
        cats = sorted(df[df["is_expense"]]["category"].unique())
        cat_cols = st.columns(min(4, len(cats)))
        category_budgets = {}
        for i, cat in enumerate(cats):
            with cat_cols[i % len(cat_cols)]:
                category_budgets[cat] = st.number_input(
                    cat, min_value=0, value=3000, step=500, key=f"budget_{cat}"
                )

    run_btn = st.button("▶ Generate Recommendations", key="advisor_run", use_container_width=True)

    if run_btn:
        config = BudgetConfig(
            monthly_income=float(monthly_income) if monthly_income > 0 else None,
            total_budget=float(total_budget) if total_budget > 0 else None,
            savings_target_pct=float(savings_target) if savings_target > 0 else None,
            category_budgets={k: float(v) for k, v in category_budgets.items() if v > 0},
        )
        st.session_state["budget_config"] = config

        forecast_val = None
        if st.session_state.get("forecast_run"):
            fc: ExpenseForecaster = st.session_state["forecaster"]
            forecast_val = fc.forecast_value

        monthly_exp = monthly_expense_summary(df)
        result = run_advisor(df, config, monthly_df=monthly_exp, forecast=forecast_val)

        # ── Results ────────────────────────────────────────────────────────────
        st.markdown("---")

        # Top metrics
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Spent", fmt_inr(result.total_spent))
        if result.total_budget:
            c2.metric("Total Budget", fmt_inr(result.total_budget))
            util = result.budget_utilisation or 0
            c3.metric("Budget Used", f"{util:.0%}",
                      delta=f"{(util - 1) * 100:.0f}% over" if util > 1 else f"{(1 - util) * 100:.0f}% remaining",
                      delta_color="inverse")

        # Budget gauges
        if result.total_budget:
            st.markdown("#### Budget Gauge")
            st.plotly_chart(
                viz.plot_budget_gauge(result.total_spent, result.total_budget, "Total Monthly Budget"),
                use_container_width=True,
            )

        # Category status table
        st.markdown("#### Category Budget Status")
        rows = []
        for s in result.category_statuses:
            status = "🔴 Over" if s.is_over else ("🟡 Warning" if s.is_warning else "🟢 OK")
            rows.append({
                "Category":    s.category,
                "Spent":       fmt_inr(s.spent),
                "Budget":      fmt_inr(s.budget) if s.budget else "—",
                "Remaining":   fmt_inr(s.remaining) if s.remaining is not None else "—",
                "Used":        f"{s.utilisation:.0%}" if s.utilisation is not None else "—",
                "Status":      status,
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        # Recommendations
        if result.recommendations:
            st.markdown("#### 🎯 Recommendations")
            for rec in result.recommendations:
                st.markdown(f'<div class="insight-box" style="border-left-color:#F43F5E">{rec}</div>',
                            unsafe_allow_html=True)

        # Observations
        if result.observations:
            st.markdown("#### 📋 Observations")
            for obs in result.observations:
                st.markdown(f'<div class="insight-box">{obs}</div>', unsafe_allow_html=True)

        # Export
        budget_csv = pd.DataFrame(rows).to_csv(index=False).encode()
        st.download_button(
            "⬇ Download Budget Report (CSV)",
            data=budget_csv,
            file_name="budget_report.csv",
            mime="text/csv",
        )


# ═══════════════════════════════════════════════════════════════════════════════
# ── Main ───────────────────────────────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    init_session_state()
    page = render_sidebar()

    if not st.session_state["data_loaded"]:
        st.markdown("""
        <div class="hero-card">
            <div class="hero-tag">✨ AI-POWERED FINANCIAL INTELLIGENCE</div>
            <h1 class="hero-title">Personal Expense Analyzer & Budget Advisor</h1>
            <p class="hero-desc">
                Transform raw transactions into rich financial clarity. Automate categorization with NLP, 
                detect statistical anomalies with Isolation Forest, and forecast monthly outflows with machine learning.
            </p>
        </div>
        """, unsafe_allow_html=True)

        # Quick action row
        c_act1, c_act2 = st.columns(2)
        with c_act1:
            st.markdown("""
            <div class="action-card">
                <div class="action-card-header">
                    <span style="font-size:26px;">🚀</span>
                    <div>
                        <div style="font-weight:700; color:#FFFFFF; font-size:1.05rem;">Quick Start with Sample Data</div>
                        <div style="color:#94A3B8; font-size:0.84rem;">Explore 1,500 real-world simulated transactions across 12 months</div>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)
            if st.button("▶ Load 1,500 Sample Transactions", key="hero_load_sample_btn", use_container_width=True):
                with st.spinner("Loading sample dataset…"):
                    df, ok, errors, warnings = cached_load_sample()
                    if ok:
                        load_and_process(df)
                        st.rerun()

        with c_act2:
            st.markdown("""
            <div class="action-card">
                <div class="action-card-header">
                    <span style="font-size:26px;">📁</span>
                    <div>
                        <div style="font-weight:700; color:#FFFFFF; font-size:1.05rem;">Upload Your Own CSV</div>
                        <div style="color:#94A3B8; font-size:0.84rem;">100% private and offline — your financial data never leaves your device</div>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)
            st.markdown("""
            <div style="padding: 7px 0 0 0; color:#CBD5E1; font-size:0.88rem;">
                Select <strong>"Upload My CSV"</strong> in the left sidebar to upload your statement.
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<div style='height: 18px;'></div>", unsafe_allow_html=True)

        # 4 feature cards
        f1, f2, f3, f4 = st.columns(4)
        with f1:
            st.markdown("""
            <div class="feature-box">
                <div class="feature-icon">📊</div>
                <div class="feature-title">Spending Analytics</div>
                <div class="feature-text">Analyze cash flow, category breakdowns, day-of-week habits, and calendar heatmaps.</div>
            </div>
            """, unsafe_allow_html=True)
        with f2:
            st.markdown("""
            <div class="feature-box">
                <div class="feature-icon">🤖</div>
                <div class="feature-title">ML Categorizer</div>
                <div class="feature-text">TF-IDF + Logistic Regression text classification to predict categories for bank descriptions.</div>
            </div>
            """, unsafe_allow_html=True)
        with f3:
            st.markdown("""
            <div class="feature-box">
                <div class="feature-icon">🚨</div>
                <div class="feature-title">Anomaly Detection</div>
                <div class="feature-text">Isolation Forest flags unusual transactions and outliers needing manual verification.</div>
            </div>
            """, unsafe_allow_html=True)
        with f4:
            st.markdown("""
            <div class="feature-box">
                <div class="feature-icon">💡</div>
                <div class="feature-title">Smart Budget Advisor</div>
                <div class="feature-text">Predictive expense forecasting and automated category recommendations for savings targets.</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<div style='height: 18px;'></div>", unsafe_allow_html=True)

        # CSV format guide in an expander
        with st.expander("📋 CSV Format & Required Schema", expanded=False):
            st.markdown("""
            | Column | Type | Example | Description |
            | :--- | :--- | :--- | :--- |
            | `transaction_id` | String | `TXN00001` | Unique transaction ID |
            | `date` | YYYY-MM-DD | `2025-11-15` | Transaction date |
            | `description` | String | `Swiggy Order` | Merchant name or description |
            | `amount` | Float | `450.00` | Positive numerical value |
            | `transaction_type` | String | `Expense` / `Income` | Cash flow type |
            | `category` | String | `Food & Dining` | Category name |
            | `payment_method` | String | `UPI` / `Credit Card` | Payment mode |
            """)
        return

    # Apply sidebar filters
    filtered_df = apply_filters(st.session_state["feat_df"])

    if filtered_df.empty:
        st.warning("No transactions match the current filters. Adjust the sidebar filters.")
        return

    # Route to the selected page
    page_map = {
        "🏠 Overview":            page_overview,
        "📊 Spending Analytics":  page_spending_analytics,
        "🔍 Transaction Explorer": page_transaction_explorer,
        "🤖 ML Categorizer":      page_ml_categorizer,
        "🚨 Anomaly Detection":   page_anomaly_detection,
        "📈 Expense Forecast":    page_expense_forecast,
        "💡 Budget Advisor":      page_budget_advisor,
    }
    render_fn = page_map.get(page)
    if render_fn:
        render_fn(filtered_df)


if __name__ == "__main__":
    main()

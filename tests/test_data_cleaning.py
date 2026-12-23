"""
tests/test_data_cleaning.py
----------------------------
Unit tests for data loading and cleaning functions.
"""

import io
import os
import sys
import pytest
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data_loader  import load_uploaded_csv, load_csv_from_path, REQUIRED_COLUMNS
from src.data_cleaning import clean_transactions, get_expenses, get_income


# ── Fixtures ───────────────────────────────────────────────────────────────────

def make_csv(rows: list[dict]) -> io.BytesIO:
    """Build an in-memory CSV from a list of dicts."""
    import csv, io
    fieldnames = list(rows[0].keys()) if rows else list(REQUIRED_COLUMNS)
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)
    return io.BytesIO(buf.getvalue().encode())


VALID_ROW = {
    "transaction_id":   "TXN00001",
    "date":             "2025-11-01",
    "description":      "Zomato Order",
    "amount":           "350.00",
    "transaction_type": "Expense",
    "category":         "Food & Dining",
    "payment_method":   "UPI",
}

INCOME_ROW = {
    "transaction_id":   "TXN00002",
    "date":             "2025-11-05",
    "description":      "Monthly Salary",
    "amount":           "50000",
    "transaction_type": "Income",
    "category":         "Income",
    "payment_method":   "Net Banking",
}


# ── Data Loader Tests ──────────────────────────────────────────────────────────

class TestDataLoader:

    def test_valid_csv_loads_successfully(self):
        f = make_csv([VALID_ROW])
        f.read = f.read    # already a file-like
        result = load_uploaded_csv(f)
        assert result.success is True
        assert result.df is not None
        assert len(result.df) == 1

    def test_missing_required_column_fails(self):
        row = {k: v for k, v in VALID_ROW.items() if k != "amount"}
        f = make_csv([row])
        result = load_uploaded_csv(f)
        assert result.success is False
        assert any("amount" in e.lower() for e in result.errors)

    def test_invalid_date_is_excluded_with_warning(self):
        bad_row = dict(VALID_ROW, date="not-a-date")
        f = make_csv([bad_row])
        result = load_uploaded_csv(f)
        # Row with bad date is dropped → 0 rows remain → should fail or warn
        assert len(result.warnings) > 0 or not result.success

    def test_invalid_amount_is_excluded_with_warning(self):
        bad_row = dict(VALID_ROW, amount="not_a_number")
        f = make_csv([bad_row])
        result = load_uploaded_csv(f)
        assert len(result.warnings) > 0 or not result.success

    def test_transaction_type_normalised_to_title_case(self):
        row = dict(VALID_ROW, transaction_type="expense")
        f = make_csv([row])
        result = load_uploaded_csv(f)
        assert result.success
        assert result.df.iloc[0]["transaction_type"] == "Expense"

    def test_multiple_rows_load_correctly(self):
        rows = [VALID_ROW, INCOME_ROW]
        f = make_csv(rows)
        result = load_uploaded_csv(f)
        assert result.success
        assert len(result.df) == 2

    def test_empty_csv_fails_gracefully(self):
        buf = io.BytesIO(b"transaction_id,date,description,amount,transaction_type,category,payment_method\n")
        result = load_uploaded_csv(buf)
        assert not result.success or (result.df is not None and len(result.df) == 0)

    def test_sample_data_loads(self):
        """Integration test: sample dataset should load without errors."""
        sample_path = os.path.join(os.path.dirname(__file__), "..", "data", "sample_transactions.csv")
        if not os.path.exists(sample_path):
            pytest.skip("Sample data not yet generated.")
        result = load_csv_from_path(sample_path)
        assert result.success
        assert len(result.df) >= 100


# ── Data Cleaning Tests ────────────────────────────────────────────────────────

class TestDataCleaning:

    @pytest.fixture
    def clean_df(self):
        rows = [VALID_ROW, INCOME_ROW]
        f = make_csv(rows)
        result = load_uploaded_csv(f)
        assert result.success
        return result.df

    def test_clean_returns_clean_result(self, clean_df):
        res = clean_transactions(clean_df)
        assert res.df is not None
        assert len(res.df) > 0

    def test_expense_filter(self, clean_df):
        res = clean_transactions(clean_df)
        expenses = get_expenses(res.df)
        assert all(expenses["is_expense"])
        assert not any(expenses["is_income"])

    def test_income_filter(self, clean_df):
        res = clean_transactions(clean_df)
        income = get_income(res.df)
        assert all(income["is_income"])

    def test_duplicate_detection(self):
        dup_rows = [VALID_ROW, VALID_ROW]  # identical rows
        f = make_csv(dup_rows)
        result = load_uploaded_csv(f)
        assert result.success
        clean_res = clean_transactions(result.df)
        assert clean_res.n_duplicates_removed >= 1
        assert not clean_res.duplicate_df.empty

    def test_absolute_amount_derived(self, clean_df):
        res = clean_transactions(clean_df)
        assert "absolute_amount" in res.df.columns
        assert (res.df["absolute_amount"] >= 0).all()

    def test_income_not_counted_as_expense(self, clean_df):
        res = clean_transactions(clean_df)
        expenses = get_expenses(res.df)
        assert "Monthly Salary" not in expenses["description"].values

    def test_sorted_by_date(self, clean_df):
        res = clean_transactions(clean_df)
        dates = res.df["date"].tolist()
        assert dates == sorted(dates)

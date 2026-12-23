"""
data_loader.py
--------------
Handles loading transaction data from CSV files with column validation,
type coercion, and informative error / warning messages.
"""

from __future__ import annotations

import io
import os
import pandas as pd
from dataclasses import dataclass, field
from typing import Optional

# ── Constants ──────────────────────────────────────────────────────────────────
REQUIRED_COLUMNS = {
    "transaction_id", "date", "description", "amount",
    "transaction_type", "category", "payment_method",
}

VALID_TRANSACTION_TYPES = {"Expense", "Income"}

SAMPLE_DATA_PATH = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "data",
    "sample_transactions.csv",
)


@dataclass
class LoadResult:
    """Container returned by every load function."""
    df: Optional[pd.DataFrame] = None          # raw loaded dataframe
    success: bool = False
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


# ── Public API ─────────────────────────────────────────────────────────────────

def load_sample_data() -> LoadResult:
    """Load the bundled synthetic dataset."""
    if not os.path.exists(SAMPLE_DATA_PATH):
        return LoadResult(
            success=False,
            errors=[
                f"Sample data not found at {SAMPLE_DATA_PATH}. "
                "Run `python generate_sample_data.py` to create it."
            ],
        )
    return _load_csv_path(SAMPLE_DATA_PATH)


def load_uploaded_csv(uploaded_file) -> LoadResult:
    """
    Load a CSV from a Streamlit UploadedFile object (or any file-like object).

    Parameters
    ----------
    uploaded_file : file-like object
        Provides a .read() method returning bytes or str.

    Returns
    -------
    LoadResult
    """
    try:
        raw_bytes = uploaded_file.read()
        # Try UTF-8 first, then fall back to latin-1
        try:
            content = raw_bytes.decode("utf-8")
        except UnicodeDecodeError:
            content = raw_bytes.decode("latin-1")

        df = pd.read_csv(io.StringIO(content))
        return _validate_and_coerce(df)

    except Exception as exc:  # noqa: BLE001
        return LoadResult(success=False, errors=[f"Could not read file: {exc}"])


def load_csv_from_path(path: str) -> LoadResult:
    """Load a CSV from a filesystem path (used in tests)."""
    return _load_csv_path(path)


# ── Internal helpers ───────────────────────────────────────────────────────────

def _load_csv_path(path: str) -> LoadResult:
    try:
        df = pd.read_csv(path, encoding="utf-8")
        return _validate_and_coerce(df)
    except FileNotFoundError:
        return LoadResult(success=False, errors=[f"File not found: {path}"])
    except Exception as exc:  # noqa: BLE001
        return LoadResult(success=False, errors=[f"Error reading CSV: {exc}"])


def _validate_and_coerce(df: pd.DataFrame) -> LoadResult:
    """
    Validate column presence, coerce types, and emit structured diagnostics.
    """
    result = LoadResult()
    warnings: list[str] = []
    errors:   list[str] = []

    # ── 1. Column check ────────────────────────────────────────────────────────
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
    missing_cols = REQUIRED_COLUMNS - set(df.columns)
    if missing_cols:
        errors.append(
            f"Missing required columns: {', '.join(sorted(missing_cols))}. "
            "Please check the CSV format against the sample template."
        )
        result.errors = errors
        return result

    # Rename to canonical casing
    df = df.rename(
        columns={
            "transaction_id":  "transaction_id",
            "date":            "date",
            "description":     "description",
            "amount":          "amount",
            "transaction_type": "transaction_type",
            "category":        "category",
            "payment_method":  "payment_method",
        }
    )

    # ── 2. Date parsing ────────────────────────────────────────────────────────
    original_len = len(df)
    df["date"] = pd.to_datetime(df["date"], errors="coerce", dayfirst=False)
    bad_dates = df["date"].isna().sum()
    if bad_dates > 0:
        warnings.append(
            f"{bad_dates} row(s) had unparseable dates and will be excluded."
        )
        df = df.dropna(subset=["date"])

    # ── 3. Amount coercion ─────────────────────────────────────────────────────
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
    bad_amounts = df["amount"].isna().sum()
    if bad_amounts > 0:
        warnings.append(
            f"{bad_amounts} row(s) had non-numeric amounts and will be excluded."
        )
        df = df.dropna(subset=["amount"])

    # Negative amounts → warn, convert to absolute value for expense analysis
    negative_mask = df["amount"] < 0
    if negative_mask.any():
        n = int(negative_mask.sum())
        warnings.append(
            f"{n} row(s) have negative amounts. "
            "Amounts are stored as-is; use absolute values for expense analysis."
        )

    # ── 4. Transaction type normalisation ──────────────────────────────────────
    df["transaction_type"] = df["transaction_type"].str.strip().str.title()
    invalid_types = ~df["transaction_type"].isin(VALID_TRANSACTION_TYPES)
    if invalid_types.any():
        n = int(invalid_types.sum())
        warnings.append(
            f"{n} row(s) have unrecognised transaction_type values "
            f"(expected 'Income' or 'Expense'). They will be kept as-is "
            "but excluded from income/expense calculations."
        )

    # ── 5. Missing values in text columns ─────────────────────────────────────
    for col in ("description", "category", "payment_method", "transaction_id"):
        nulls = df[col].isna().sum()
        if nulls > 0:
            warnings.append(
                f"Column '{col}' has {nulls} missing value(s). "
                "Rows will be kept; missing text filled with 'Unknown'."
            )
            df[col] = df[col].fillna("Unknown")

    # ── 6. Strip whitespace from text columns ──────────────────────────────────
    for col in ("description", "category", "payment_method", "transaction_id"):
        df[col] = df[col].astype(str).str.strip()

    excluded = original_len - len(df)
    if excluded > 0:
        warnings.append(f"{excluded} row(s) total were excluded during loading.")

    if len(df) == 0:
        errors.append(
            "No valid rows remain after validation. "
            "Please check your CSV file."
        )
        result.errors = errors
        result.warnings = warnings
        return result

    result.df = df.reset_index(drop=True)
    result.success = True
    result.warnings = warnings
    result.errors = errors
    return result

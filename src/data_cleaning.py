"""
data_cleaning.py
----------------
Cleaning and deduplication of raw transaction DataFrames.
The original dataframe is never mutated; all functions return new frames.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import pandas as pd


@dataclass
class CleanResult:
    """Holds the cleaned dataframe plus audit information."""
    df: pd.DataFrame
    duplicate_df: pd.DataFrame              # potential duplicate rows shown to user
    n_duplicates_removed: int = 0
    notes: list[str] = field(default_factory=list)


# ── Public API ─────────────────────────────────────────────────────────────────

def clean_transactions(df: pd.DataFrame) -> CleanResult:
    """
    Clean a validated raw transaction DataFrame.

    Steps
    -----
    1. Sort by date ascending.
    2. Detect duplicate transactions (same date + description + amount).
    3. Optionally exclude extreme outlier amounts that look like data errors.
    4. Normalise category and description casing.
    5. Derive absolute_amount for expense analysis.

    Parameters
    ----------
    df : pd.DataFrame
        Output from data_loader._validate_and_coerce (already has proper dtypes).

    Returns
    -------
    CleanResult
    """
    notes: list[str] = []

    # Work on a copy – never mutate caller's frame
    cleaned = df.copy()

    # ── 1. Sort ────────────────────────────────────────────────────────────────
    cleaned = cleaned.sort_values("date").reset_index(drop=True)

    # ── 2. Duplicate detection ────────────────────────────────────────────────
    dup_mask = cleaned.duplicated(
        subset=["date", "description", "amount"], keep="first"
    )
    duplicate_df = cleaned[dup_mask].copy()
    n_dups = int(dup_mask.sum())

    if n_dups > 0:
        notes.append(
            f"{n_dups} potential duplicate row(s) found "
            "(same date + description + amount). "
            "They have been removed from the cleaned dataset. "
            "Review them in the 'Duplicates' section below."
        )
        cleaned = cleaned[~dup_mask].reset_index(drop=True)

    # ── 3. Normalise text columns ──────────────────────────────────────────────
    cleaned["description"] = cleaned["description"].str.strip()
    cleaned["category"]    = cleaned["category"].str.strip().str.title()
    cleaned["payment_method"] = cleaned["payment_method"].str.strip().str.title()

    # ── 4. Derive absolute_amount ──────────────────────────────────────────────
    # Some bank exports mark debits as negative; we use the absolute value
    # for expense analysis while preserving the original sign in 'amount'.
    cleaned["absolute_amount"] = cleaned["amount"].abs()

    # ── 5. Flag income vs expense ──────────────────────────────────────────────
    cleaned["is_expense"] = cleaned["transaction_type"].str.lower() == "expense"
    cleaned["is_income"]  = cleaned["transaction_type"].str.lower() == "income"

    notes.append(f"Cleaned dataset contains {len(cleaned)} rows.")

    return CleanResult(
        df=cleaned,
        duplicate_df=duplicate_df,
        n_duplicates_removed=n_dups,
        notes=notes,
    )


def get_expenses(df: pd.DataFrame) -> pd.DataFrame:
    """Return only expense rows from a cleaned dataframe."""
    return df[df["is_expense"]].copy()


def get_income(df: pd.DataFrame) -> pd.DataFrame:
    """Return only income rows from a cleaned dataframe."""
    return df[df["is_income"]].copy()

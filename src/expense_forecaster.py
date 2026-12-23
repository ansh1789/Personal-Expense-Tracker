"""
expense_forecaster.py
---------------------
Next-month expense forecasting module.

Approach (interview-ready)
--------------------------
1. Aggregate historical expenses by month.
2. Baseline: rolling 3-month average – simple, interpretable.
3. Model: Ridge Regression on lag features when ≥6 months of data exist.
4. Validation: chronological holdout (last 2 months) to avoid look-ahead bias.
5. Metrics: MAE and RMSE on holdout set.
6. Output: forecast for the next calendar month.

Time-series note: random train-test splits must NEVER be used for
forecasting – they would allow future information to leak into training.
"""

from __future__ import annotations

from typing import Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error


# ── Constants ──────────────────────────────────────────────────────────────────
MIN_MONTHS_FOR_MODEL    = 6    # minimum months before training Ridge
MIN_MONTHS_FOR_BASELINE = 2    # minimum months for rolling baseline
RANDOM_STATE            = 42


# ── Public API ─────────────────────────────────────────────────────────────────

class ExpenseForecaster:
    """Forecasts next-month total expenses."""

    def __init__(self) -> None:
        self.model: Optional[Ridge] = None
        self.monthly_totals: Optional[pd.DataFrame] = None
        self.forecast_value: Optional[float] = None
        self.method_used: str = "none"
        self.mae: Optional[float] = None
        self.rmse: Optional[float] = None
        self.validation_df: Optional[pd.DataFrame] = None
        self.message: str = ""

    def fit_predict(self, df: pd.DataFrame) -> Tuple[Optional[float], str]:
        """
        Fit the forecaster and predict next month's expenses.

        Parameters
        ----------
        df : pd.DataFrame
            Cleaned, feature-engineered dataframe.

        Returns
        -------
        (forecast_amount, message)
        """
        # ── 1. Monthly totals ──────────────────────────────────────────────────
        expenses = df[df["is_expense"]].copy()
        if expenses.empty:
            self.message = "No expense data available for forecasting."
            return None, self.message

        monthly = (
            expenses.groupby("year_month")["absolute_amount"]
            .sum()
            .reset_index()
            .sort_values("year_month")
            .reset_index(drop=True)
        )
        monthly.columns = ["year_month", "total_expenses"]
        self.monthly_totals = monthly.copy()

        n_months = len(monthly)

        if n_months < MIN_MONTHS_FOR_BASELINE:
            self.message = (
                f"Need at least {MIN_MONTHS_FOR_BASELINE} months of data "
                f"to forecast. Only {n_months} month(s) found."
            )
            return None, self.message

        # ── 2. Baseline: rolling 3-month average ───────────────────────────────
        window = min(3, n_months)
        baseline_forecast = float(monthly["total_expenses"].iloc[-window:].mean())

        if n_months < MIN_MONTHS_FOR_MODEL:
            self.forecast_value = round(baseline_forecast, 2)
            self.method_used    = f"Rolling {window}-month average (baseline)"
            self.message = (
                f"Used rolling {window}-month baseline "
                f"(need ≥{MIN_MONTHS_FOR_MODEL} months for Ridge Regression). "
                f"Forecast: ₹{self.forecast_value:,.0f}. "
                "This is an estimate based on recent spending patterns, not a guarantee."
            )
            return self.forecast_value, self.message

        # ── 3. Ridge Regression on lag features ───────────────────────────────
        X, y = _build_lag_features(monthly)

        # Chronological split: last 2 months for validation
        val_size = min(2, len(X) - 2)
        if val_size < 1:
            # Fallback to baseline
            self.forecast_value = round(baseline_forecast, 2)
            self.method_used    = "Rolling 3-month average (fallback – insufficient data for Ridge)"
            self.message = f"Forecast: ₹{self.forecast_value:,.0f} (baseline)."
            return self.forecast_value, self.message

        X_train, X_val = X[:-val_size], X[-val_size:]
        y_train, y_val = y[:-val_size], y[-val_size:]

        self.model = Ridge(alpha=1.0, random_state=RANDOM_STATE)
        self.model.fit(X_train, y_train)
        y_val_pred = self.model.predict(X_val)

        self.mae  = round(float(mean_absolute_error(y_val, y_val_pred)), 2)
        self.rmse = round(float(np.sqrt(mean_squared_error(y_val, y_val_pred))), 2)

        # Validation summary for display
        self.validation_df = pd.DataFrame({
            "month":    monthly["year_month"].astype(str).iloc[-val_size:].values,
            "actual":   y_val.round(2),
            "predicted": y_val_pred.round(2),
        })

        # Predict next month
        last_row   = X[-1:]
        next_pred  = float(self.model.predict(last_row)[0])

        # Compare with baseline; if Ridge is wildly off on validation, use baseline
        if self.mae > baseline_forecast * 0.5 and n_months < 12:
            self.forecast_value = round(baseline_forecast, 2)
            self.method_used    = "Rolling 3-month average (preferred – Ridge validation error was high)"
        else:
            self.forecast_value = round(max(next_pred, 0), 2)
            self.method_used    = "Ridge Regression on lag features"

        self.message = (
            f"Method: {self.method_used}. "
            f"Forecast: ₹{self.forecast_value:,.0f}. "
            f"Validation MAE: ₹{self.mae:,.0f}, RMSE: ₹{self.rmse:,.0f}. "
            "Forecasts are estimates based on historical patterns."
        )
        return self.forecast_value, self.message


# ── Helpers ────────────────────────────────────────────────────────────────────

def _build_lag_features(monthly: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build a feature matrix with lag-1, lag-2, lag-3, and rolling-mean features.
    """
    amounts = monthly["total_expenses"].values.astype(float)
    X_rows, y_rows = [], []

    for i in range(3, len(amounts)):
        lag1 = amounts[i - 1]
        lag2 = amounts[i - 2]
        lag3 = amounts[i - 3]
        roll_mean = np.mean([lag1, lag2, lag3])
        X_rows.append([lag1, lag2, lag3, roll_mean])
        y_rows.append(amounts[i])

    return np.array(X_rows), np.array(y_rows)

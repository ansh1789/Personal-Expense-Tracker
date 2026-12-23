"""End-to-end smoke test — run with: python smoke_test.py"""
import sys
sys.path.insert(0, ".")

from src.data_loader import load_sample_data
from src.data_cleaning import clean_transactions
from src.feature_engineering import add_time_features, add_log_amount
from src.analytics import compute_kpis
from src.expense_categorizer import train_and_save_categorizer
from src.anomaly_detector import AnomalyDetector
from src.expense_forecaster import ExpenseForecaster
from src.budget_advisor import BudgetConfig, run_advisor

res = load_sample_data()
assert res.success, res.errors
print(f"Loaded {len(res.df)} rows")

cr = clean_transactions(res.df)
print(f"Cleaned: {len(cr.df)} rows, {cr.n_duplicates_removed} dups removed")

df = add_time_features(cr.df)
df = add_log_amount(df)

kpis = compute_kpis(df)
print(f"Income: {kpis['total_income']:,.0f}, Expenses: {kpis['total_expenses']:,.0f}")

cat, ok, msg = train_and_save_categorizer(df)
print(f"Categorizer: {msg}")
pred = cat.predict_single("Zomato Order")
print(f"Prediction: {pred}")

det = AnomalyDetector(0.05)
ann_df, amsg = det.fit_predict(df)
print(f"Anomaly: {amsg[:80]}...")

fore = ExpenseForecaster()
val, fmsg = fore.fit_predict(df)
print(f"Forecast value: {val:,.0f}" if val is not None else f"Forecast value: None ({fmsg})")

config = BudgetConfig(monthly_income=50000, total_budget=35000, savings_target_pct=20)
result = run_advisor(df, config)
print(f"Budget: Spent {result.total_spent:,.0f}, {len(result.recommendations)} recommendations")

print("\nAll end-to-end checks PASSED")

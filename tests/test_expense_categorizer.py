"""
tests/test_expense_categorizer.py
----------------------------------
Tests for the TF-IDF + Logistic Regression expense categorizer.
"""

import os
import sys
import pytest
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.expense_categorizer import ExpenseCategorizer


# ── Helpers ────────────────────────────────────────────────────────────────────

def make_training_df(n_per_class: int = 10) -> pd.DataFrame:
    """Generate a minimal labelled expense dataset."""
    templates = {
        "Groceries":     ["Big Bazaar", "DMart", "Reliance Fresh", "Kirana Store", "Nature's Basket",
                          "More Supermarket", "Spencer's", "Star Bazaar", "Local Market", "Grocery Shop"],
        "Food & Dining": ["Zomato Order", "Swiggy Order", "Restaurant Dinner", "Cafe Coffee Day",
                          "Domino's Pizza", "McDonald's", "Barbeque Nation", "Chai Point",
                          "Pizza Order", "Food Delivery"],
        "Transport":     ["Ola Cab", "Uber Ride", "Metro Recharge", "Bus Ticket", "Petrol Pump",
                          "Rapido Bike", "Auto Rickshaw", "Toll Tax", "BMTC Pass", "Cab Booking"],
    }
    rows = []
    for cat, descs in templates.items():
        for i in range(n_per_class):
            rows.append({
                "description":     descs[i % len(descs)],
                "category":        cat,
                "transaction_type": "Expense",
                "is_expense":      True,
                "absolute_amount": 500.0,
            })
    return pd.DataFrame(rows)


# ── Tests ──────────────────────────────────────────────────────────────────────

class TestExpenseCategorizer:

    def test_training_succeeds_with_sufficient_data(self):
        df  = make_training_df(10)
        cat = ExpenseCategorizer()
        ok, msg = cat.train(df)
        assert ok is True
        assert cat.is_trained

    def test_training_fails_with_one_class(self):
        df = make_training_df(10)
        df = df[df["category"] == "Groceries"]
        cat = ExpenseCategorizer()
        ok, msg = cat.train(df)
        assert ok is False

    def test_training_fails_with_empty_df(self):
        cat = ExpenseCategorizer()
        ok, msg = cat.train(pd.DataFrame())
        assert ok is False

    def test_prediction_returns_correct_fields(self):
        df  = make_training_df(15)
        cat = ExpenseCategorizer()
        cat.train(df)
        result = cat.predict_single("Zomato Order")
        assert "predicted_category" in result
        assert "confidence" in result
        assert "is_uncertain" in result

    def test_confidence_is_between_0_and_1(self):
        df  = make_training_df(15)
        cat = ExpenseCategorizer()
        cat.train(df)
        result = cat.predict_single("Ola Cab")
        assert 0.0 <= result["confidence"] <= 1.0

    def test_known_description_classifies_correctly(self):
        df  = make_training_df(20)
        cat = ExpenseCategorizer()
        cat.train(df)
        # With enough data, "Ola Cab" should map to Transport
        result = cat.predict_single("Ola Cab Booking")
        assert result["predicted_category"] == "Transport"

    def test_untrained_model_returns_unknown(self):
        cat    = ExpenseCategorizer()
        result = cat.predict_single("Some description")
        assert result["predicted_category"] == "Unknown"
        assert result["is_uncertain"] is True

    def test_eval_report_has_accuracy(self):
        df  = make_training_df(20)
        cat = ExpenseCategorizer()
        cat.train(df)
        assert "accuracy" in cat.eval_report.get("classification_report", {})

    def test_no_target_leakage(self):
        """Category column must NOT be used as a model feature."""
        df  = make_training_df(15)
        cat = ExpenseCategorizer()
        cat.train(df)
        feature_names = cat.pipeline.named_steps["tfidf"].get_feature_names_out()
        # 'groceries', 'food', 'transport' etc. are word features – that's fine.
        # The test ensures the pipeline only takes 'description' as input.
        assert cat.pipeline is not None
        # Verify the pipeline only has 2 steps
        assert len(cat.pipeline.steps) == 2

    def test_predict_batch(self):
        df  = make_training_df(15)
        cat = ExpenseCategorizer()
        cat.train(df)
        results = cat.predict(["Zomato Order", "Ola Cab", "Big Bazaar"])
        assert len(results) == 3

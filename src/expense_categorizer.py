"""
expense_categorizer.py
-----------------------
Supervised text classification pipeline for predicting expense categories.

Algorithm
---------
  Input:  transaction description (text)
  Step 1: TF-IDF vectorisation (fit only on train split to avoid leakage)
  Step 2: Logistic Regression classifier
  Model:  sklearn Pipeline(TfidfVectorizer, LogisticRegression)

Interview-ready explanation
---------------------------
TF-IDF converts each description into a vector of term-importance weights.
Logistic Regression then learns decision boundaries between categories in
that high-dimensional space.  The Pipeline ensures that the vectoriser is
fit only on training data, preventing data leakage.
"""

from __future__ import annotations

import os
from typing import Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer

# ── Constants ──────────────────────────────────────────────────────────────────
MODEL_PATH = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "models", "categorizer.joblib"
)
MIN_SAMPLES_PER_CLASS = 2   # minimum labelled examples needed to train
RANDOM_STATE = 42


# ── Public API ─────────────────────────────────────────────────────────────────

class ExpenseCategorizer:
    """
    Wraps the sklearn Pipeline for training, evaluation, prediction, and
    persistence.
    """

    def __init__(self) -> None:
        self.pipeline: Optional[Pipeline] = None
        self.classes_: list[str] = []
        self.is_trained: bool = False
        self.eval_report: dict = {}

    # ── Training ───────────────────────────────────────────────────────────────

    def train(
        self, df: pd.DataFrame, test_size: float = 0.2
    ) -> Tuple[bool, str]:
        """
        Train the classification pipeline on expense transactions.

        Parameters
        ----------
        df : pd.DataFrame
            Cleaned dataframe with 'description' and 'category' columns.
            Only expense rows are used.
        test_size : float
            Fraction of data held out for evaluation.

        Returns
        -------
        (success: bool, message: str)
        """
        if df.empty or "is_expense" not in df.columns:
            return False, "No expense transactions found for training."

        # Use only expense rows; exclude 'Income' category
        expenses = df[df["is_expense"]].copy()
        expenses = expenses[expenses["category"].str.lower() != "income"]

        if expenses.empty:
            return False, "No expense transactions found for training."

        class_counts = expenses["category"].value_counts()
        valid_classes = class_counts[class_counts >= MIN_SAMPLES_PER_CLASS].index
        expenses = expenses[expenses["category"].isin(valid_classes)]

        if len(valid_classes) < 2:
            return False, (
                f"Need at least 2 categories with ≥{MIN_SAMPLES_PER_CLASS} "
                "examples each. Add more transactions."
            )

        X = expenses["description"].astype(str).to_numpy(dtype=str)
        y = expenses["category"].to_numpy(dtype=str)

        # Stratified split – keeps class proportions in both sets
        try:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=RANDOM_STATE, stratify=y
            )
        except ValueError:
            # Fall back to non-stratified if any class has too few examples
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=RANDOM_STATE
            )

        # Build pipeline – vectoriser fit only on training data
        self.pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(
                ngram_range=(1, 2),
                min_df=1,
                max_features=5000,
                strip_accents="unicode",
                lowercase=True,
            )),
            ("clf", LogisticRegression(
                max_iter=1000,
                random_state=RANDOM_STATE,
                C=1.0,
            )),
        ])
        self.pipeline.fit(X_train, y_train)
        self.classes_ = list(self.pipeline.classes_)
        self.is_trained = True

        # Evaluate
        y_pred = self.pipeline.predict(X_test)
        self.eval_report = {
            "classification_report": classification_report(
                y_test, y_pred, output_dict=True, zero_division=0
            ),
            "classification_report_text": classification_report(
                y_test, y_pred, zero_division=0
            ),
            "confusion_matrix": confusion_matrix(y_test, y_pred,
                                                  labels=self.classes_).tolist(),
            "labels": self.classes_,
            "n_train": len(X_train),
            "n_test":  len(X_test),
        }

        acc = self.eval_report["classification_report"]["accuracy"]
        return True, f"Model trained. Test accuracy: {acc:.2%}"

    # ── Prediction ─────────────────────────────────────────────────────────────

    def predict(self, descriptions: list[str]) -> list[dict]:
        """
        Predict categories for a list of descriptions.

        Returns
        -------
        List of dicts with keys: predicted_category, confidence, is_uncertain.
        """
        if not self.is_trained or self.pipeline is None:
            return [
                {"predicted_category": "Unknown", "confidence": 0.0, "is_uncertain": True}
                for _ in descriptions
            ]

        proba = self.pipeline.predict_proba(descriptions)
        preds = self.pipeline.predict(descriptions)

        results = []
        for pred, prob_row in zip(preds, proba):
            confidence = float(np.max(prob_row))
            results.append({
                "predicted_category": pred,
                "confidence":         round(confidence, 3),
                "is_uncertain":       confidence < 0.5,
            })
        return results

    def predict_single(self, description: str) -> dict:
        """Convenience wrapper for a single description."""
        return self.predict([description])[0]

    # ── Persistence ────────────────────────────────────────────────────────────

    def save(self, path: str = MODEL_PATH) -> None:
        """Serialise the trained pipeline with Joblib."""
        if not self.is_trained:
            raise RuntimeError("Cannot save: model has not been trained.")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump({
            "pipeline":   self.pipeline,
            "classes_":   self.classes_,
            "eval_report": self.eval_report,
        }, path)

    def load(self, path: str = MODEL_PATH) -> bool:
        """Load a previously saved pipeline. Returns True on success."""
        if not os.path.exists(path):
            return False
        data = joblib.load(path)
        self.pipeline    = data["pipeline"]
        self.classes_    = data["classes_"]
        self.eval_report = data.get("eval_report", {})
        self.is_trained  = True
        return True


# ── Convenience function ───────────────────────────────────────────────────────

def train_and_save_categorizer(df: pd.DataFrame) -> Tuple[ExpenseCategorizer, bool, str]:
    """Train a fresh categorizer on df and save it. Returns (model, success, msg)."""
    cat = ExpenseCategorizer()
    ok, msg = cat.train(df)
    if ok:
        cat.save()
    return cat, ok, msg

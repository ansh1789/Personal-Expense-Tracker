# 💰 Personal Expense Analyzer & Budget Advisor

> A portfolio-quality personal finance analytics application built with Python, Streamlit, and Scikit-learn. Designed for learning, resume showcase, and interview discussions.

---

## 📌 Problem Statement

Managing personal finances is a common challenge. Most people don't know where their money goes each month. This project solves that by providing an end-to-end data pipeline that loads transaction history, cleans it, analyzes spending patterns, predicts categories using machine learning, detects unusual transactions, forecasts next month's expenses, and offers personalized budget recommendations — all running locally without any paid APIs or cloud services.

---

## ✨ Features

| Feature | Description |
|---|---|
| **CSV Upload & Validation** | Upload your own transaction file or use the bundled 520-transaction synthetic dataset |
| **Overview Dashboard** | 8 KPI cards: income, expenses, net cash flow, savings rate, daily avg, MoM change |
| **Spending Analytics** | 10 chart types: monthly bar, category bar, donut, daily trend, heatmap, dow analysis, payment pie, top categories, largest transactions, recurring expenses |
| **Transaction Explorer** | Searchable, sortable, filterable table with ML predictions and anomaly flags |
| **ML Expense Categorizer** | TF-IDF + Logistic Regression with confidence scores, classification report, category corrections |
| **Anomaly Detection** | Isolation Forest with configurable contamination, scatter chart, review workflow |
| **Expense Forecasting** | Rolling baseline + Ridge Regression with chronological validation, MAE/RMSE |
| **Budget Advisor** | Configurable income/category budgets, savings targets, data-driven recommendations |
| **Data Privacy** | All processing is local; no external API calls; sensitive data never stored |

---

## 🛠️ Technology Stack

| Layer | Technology |
|---|---|
| UI | Streamlit 1.35+ |
| Data | Pandas 2.2+, NumPy 1.26+ |
| Visualization | Matplotlib, Seaborn, Plotly |
| Machine Learning | Scikit-learn 1.4+ |
| Model Persistence | Joblib |
| Testing | Pytest 8+ |
| Language | Python 3.11+ |

---

## 🗂️ Project Architecture

```
personal-expense-analyzer/
├── app.py                      # Streamlit entry point (UI and routing)
├── generate_sample_data.py     # One-time script to create sample_transactions.csv
├── requirements.txt
├── README.md
├── .gitignore
├── data/
│   └── sample_transactions.csv # 520 synthetic Indian transactions (12 months)
├── src/
│   ├── __init__.py
│   ├── data_loader.py          # CSV loading, column validation, type coercion
│   ├── data_cleaning.py        # Deduplication, normalisation, income/expense split
│   ├── feature_engineering.py  # Time features, log amounts, monthly aggregations
│   ├── analytics.py            # KPIs, text insights, aggregation functions
│   ├── expense_categorizer.py  # TF-IDF + Logistic Regression pipeline
│   ├── anomaly_detector.py     # Isolation Forest anomaly detection
│   ├── expense_forecaster.py   # Rolling baseline + Ridge Regression forecasting
│   ├── budget_advisor.py       # Rule-based budget recommendations
│   └── visualizations.py       # All Matplotlib/Seaborn/Plotly chart functions
├── models/
│   ├── .gitkeep
│   └── categorizer.joblib      # Saved ML pipeline (generated at runtime)
└── tests/
    ├── test_data_cleaning.py
    ├── test_analytics.py
    ├── test_expense_categorizer.py
    ├── test_anomaly_detector.py
    ├── test_expense_forecaster.py
    └── test_budget_advisor.py
```

**Design principle:** Each module has a single responsibility. The Streamlit app (`app.py`) only handles UI and routing — it delegates all computation to the `src/` modules.

---

## 🚀 Installation (Windows)

### Prerequisites
- Python 3.11 or newer (download from [python.org](https://www.python.org))
- Git (download from [git-scm.com](https://git-scm.com))

### Step 1 — Clone the repository
```powershell
git clone <your-repo-url>
cd personal-expense-analyzer
```

### Step 2 — Create a virtual environment
```powershell
python -m venv .venv
```

### Step 3 — Activate the virtual environment
```powershell
.venv\Scripts\activate
```
Your prompt should now show `(.venv)`.

### Step 4 — Install dependencies
```powershell
pip install -r requirements.txt
```

### Step 5 — Generate the sample dataset
```powershell
python generate_sample_data.py
```
This creates `data/sample_transactions.csv` with 520 synthetic transactions.

### Step 6 — Run the application
```powershell
streamlit run app.py
```
The app opens automatically at `http://localhost:8501`.

---

## 📋 CSV Schema

Your CSV file must contain these columns:

| Column | Type | Description | Example |
|---|---|---|---|
| `transaction_id` | string | Unique identifier | `TXN00001` |
| `date` | date | YYYY-MM-DD format | `2025-11-03` |
| `description` | string | Merchant or description | `Zomato Order` |
| `amount` | float | Positive number in ₹ | `450.00` |
| `transaction_type` | string | `Income` or `Expense` | `Expense` |
| `category` | string | Spending category | `Food & Dining` |
| `payment_method` | string | Payment mode | `UPI` |

### Supported categories
Groceries, Food & Dining, Transport, Bills & Utilities, Shopping, Entertainment, Health & Medical, Education, Personal Care, Travel, Investments, Income

### Supported payment methods
UPI, Credit Card, Debit Card, Net Banking, Cash

---

## 🤖 Machine Learning Components

### 1. Expense Category Classifier (Supervised Learning)

**Algorithm:** TF-IDF Vectorizer → Logistic Regression (sklearn Pipeline)

**How it works:**
1. Each transaction description is converted to a TF-IDF vector. TF-IDF measures how important each word is relative to the full corpus — common words get low weight, distinctive words get high weight.
2. Logistic Regression learns a linear decision boundary between categories in the high-dimensional TF-IDF space.
3. The pipeline is wrapped in sklearn's `Pipeline` object, ensuring the vectorizer is fit **only** on training data (preventing data leakage).

**Evaluation metrics:**
- Accuracy, Precision, Recall, F1-score (per class and macro-average)
- Confusion matrix
- Per-prediction confidence score (softmax probability)

**Limitations:**
- Short or generic descriptions (e.g. "Cash") yield low confidence.
- Performance degrades on categories with fewer than ~5 training examples.
- Trained on synthetic data — fine-tune with your own labelled data for best results.

---

### 2. Anomaly Detection (Unsupervised Learning)

**Algorithm:** Isolation Forest

**How it works:**
Isolation Forest builds an ensemble of random decision trees. Each tree randomly selects a feature and a split value to isolate observations. Anomalies are observations that are isolated in **fewer splits** — they sit in sparse, unusual regions of the feature space and are statistically unusual.

**Features used:** transaction amount, log(amount), day of week, day of month, month.

**Key parameter:** `contamination` — the assumed fraction of anomalies. Increase this to flag more transactions; decrease to be more conservative.

**Important disclaimer:** An anomaly is a *statistically unusual* transaction. It is NOT automatically fraud or an error. A large but legitimate purchase (e.g., flight booking) will be flagged. Always review anomalies manually.

---

### 3. Expense Forecasting (Time Series)

**Algorithms:** Rolling 3-month average (baseline) + Ridge Regression on lag features

**How it works:**
1. Monthly expenses are aggregated chronologically.
2. **Baseline:** Rolling average of the last 3 months. Simple but robust with limited data.
3. **Ridge Regression:** When ≥6 months of data are available, a Ridge model is trained on lag-1, lag-2, lag-3, and rolling-mean features. Ridge adds L2 regularisation to prevent overfitting.
4. **Validation:** Always chronological holdout (last 2 months) — never a random split, which would cause look-ahead bias.
5. **Fallback:** If Ridge validation error (MAE) exceeds 50% of the baseline forecast, the baseline is preferred.

**Metrics:** MAE (Mean Absolute Error) and RMSE (Root Mean Square Error) on the holdout set.

**Disclaimer:** Forecasts are estimates based on historical patterns. Actual spending may differ due to unexpected expenses or income changes.

---

## 📊 Evaluation Metrics Explained

| Metric | Formula | What it means |
|---|---|---|
| Accuracy | correct / total | Overall classification correctness |
| Precision | TP / (TP + FP) | Of all "Groceries" predictions, how many were right? |
| Recall | TP / (TP + FN) | Of all actual Groceries, how many did we catch? |
| F1-score | 2 × P × R / (P + R) | Harmonic mean of precision and recall |
| MAE | mean(|actual - predicted|) | Average forecasting error in ₹ |
| RMSE | √mean((actual - predicted)²) | Penalises large errors more than MAE |

---

## 🧪 Running Tests

```powershell
# Run all tests
pytest -q

# Run with verbose output
pytest -v

# Run a specific test file
pytest tests/test_analytics.py -v

# Run a specific test
pytest tests/test_expense_categorizer.py::TestExpenseCategorizer::test_confidence_is_between_0_and_1 -v
```

**Test coverage:** 70 tests across 5 modules covering data loading, cleaning, KPIs, categorization, anomaly detection, forecasting, and budget recommendations.

---

## 📸 Screenshots

> Add screenshots here after launching the app.

To add screenshots:
1. Launch the app: `streamlit run app.py`
2. Load the sample data
3. Navigate to each page and take screenshots
4. Save to `screenshots/` folder and reference below

```
![Overview Dashboard](screenshots/overview.png)
![Spending Analytics](screenshots/analytics.png)
![ML Categorizer](screenshots/ml_categorizer.png)
![Anomaly Detection](screenshots/anomaly.png)
![Budget Advisor](screenshots/budget.png)
```

---

## ⚠️ Known Limitations

1. **Forecasting accuracy:** With only 2–5 months of data, the rolling baseline is the only option. Ridge Regression needs ≥6 months.
2. **Category classifier:** Trained on synthetic descriptions. Upload more labelled data and retrain for real-world accuracy.
3. **Anomaly detection:** No labelled ground truth. Cannot compute precision/recall for fraud specifically.
4. **No multi-currency:** Designed for INR (₹). Currency symbol is hardcoded but amounts are currency-agnostic.
5. **No real-time data:** Manual CSV upload only. No bank API integration.
6. **Session state:** All settings reset when the browser tab is closed. There is no persistent user database.

---

## 🔮 Future Improvements

1. **Multi-currency support** with real-time exchange rates.
2. **PDF report generation** with charts and recommendations.
3. **Goal tracking** for specific savings targets (vacation, emergency fund).
4. **Bank statement parsers** for common Indian banks (SBI, HDFC, ICICI).
5. **SQLite persistence** for multi-session tracking.
6. **Fine-tuning UI** for category corrections to improve the ML model over time.
7. **Category budgeting heatmap** showing month-by-month budget utilisation.
8. **WhatsApp/email alerts** when spending exceeds budget thresholds.

---

## 🔒 Data Privacy

- All transaction data is processed **locally on your machine**.
- No data is sent to external servers or APIs.
- Uploaded files are held in memory only for the current session.
- Sample data is entirely synthetic — no real financial records.
- The `.gitignore` excludes uploaded files and personal data from version control.

---

## 📄 License

MIT License — free to use, modify, and distribute.

---

*Built as a portfolio project by a B.Tech student. Not professional financial advice.*

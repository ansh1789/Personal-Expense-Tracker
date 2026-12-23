"""
generate_sample_data.py
-----------------------
Script to generate a realistic synthetic transaction dataset for the
Personal Expense Analyzer project.  Run once during project setup.

    python generate_sample_data.py
"""

import random
import csv
import os
from datetime import date, timedelta

SEED = 42
random.seed(SEED)

# ── Configuration ──────────────────────────────────────────────────────────────
START_DATE = date(2025, 11, 1)   # ~12 months before October 2026
END_DATE   = date(2026, 10, 25)
OUTPUT_PATH = os.path.join(os.path.dirname(__file__), "data", "sample_transactions.csv")

CATEGORIES = [
    "Groceries", "Food & Dining", "Transport", "Bills & Utilities",
    "Shopping", "Entertainment", "Health & Medical", "Education",
    "Personal Care", "Travel", "Investments", "Income",
]

EXPENSE_CATEGORIES = [c for c in CATEGORIES if c != "Income"]

PAYMENT_METHODS = ["UPI", "Credit Card", "Debit Card", "Net Banking", "Cash"]

DESCRIPTIONS = {
    "Groceries":        ["Big Bazaar", "DMart", "Reliance Fresh", "Local Kirana", "Nature's Basket",
                         "More Supermarket", "Spencer's", "Star Bazaar"],
    "Food & Dining":    ["Zomato Order", "Swiggy Order", "Restaurant Dinner", "Cafe Coffee Day",
                         "Domino's Pizza", "McDonald's", "Barbeque Nation", "Haldiram's",
                         "Chai Point", "Office Canteen"],
    "Transport":        ["Ola Cab", "Uber Ride", "Metro Recharge", "Bus Ticket", "Petrol Pump",
                         "Rapido Bike", "Auto Rickshaw", "Toll Tax", "BMTC Pass"],
    "Bills & Utilities":["Electricity Bill", "Gas Cylinder", "Water Bill", "Internet Recharge",
                         "Mobile Recharge", "OTT Subscription", "Piped Gas Bill",
                         "Society Maintenance"],
    "Shopping":         ["Amazon Purchase", "Flipkart Order", "Myntra Shopping", "H&M Store",
                         "Zara Purchase", "Lifestyle Store", "Max Fashion", "Nykaa Order",
                         "Decathlon Store", "Ajio Shopping"],
    "Entertainment":    ["Movie Tickets", "Netflix", "Prime Video", "Spotify Premium",
                         "Concert Tickets", "BookMyShow", "Gaming Purchase", "Disney+ Hotstar"],
    "Health & Medical": ["Apollo Pharmacy", "Gym Membership", "Doctor Consultation",
                         "Lab Tests", "Medplus Pharmacy", "Yoga Classes",
                         "Health Insurance Premium", "Dental Clinic"],
    "Education":        ["Udemy Course", "Coursera Subscription", "Books Purchase",
                         "Coaching Fees", "Stationery", "Online Workshop", "Library Fee"],
    "Personal Care":    ["Salon Visit", "Haircut", "Grooming Products", "Skincare Products",
                         "Barbershop", "Manicure/Pedicure"],
    "Travel":           ["Flight Booking", "Hotel Stay", "Airbnb", "Holiday Package",
                         "Train Ticket", "Bus Booking (Redbus)", "Travel Insurance"],
    "Investments":      ["SIP – Mutual Fund", "Stock Purchase", "PPF Deposit", "RD Installment",
                         "Gold ETF"],
    "Income":           ["Monthly Salary", "Freelance Payment", "Rental Income",
                         "Dividend Credit", "Interest Credit", "Part-time Income"],
}

AMOUNT_RANGES = {
    "Groceries":        (200,  3000),
    "Food & Dining":    (100,  2000),
    "Transport":        (50,   1500),
    "Bills & Utilities":(200,  3500),
    "Shopping":         (300,  8000),
    "Entertainment":    (100,  2500),
    "Health & Medical": (200,  5000),
    "Education":        (200,  5000),
    "Personal Care":    (100,  1500),
    "Travel":           (500, 25000),
    "Investments":      (500, 10000),
    "Income":           (25000, 75000),
}

# Monthly recurring expenses: (description, category, amount, day_of_month)
RECURRING = [
    ("Monthly Salary",        "Income",           50000, 1),
    ("Electricity Bill",       "Bills & Utilities", 1200, 5),
    ("Internet Recharge",      "Bills & Utilities",  799, 6),
    ("Mobile Recharge",        "Bills & Utilities",  299, 6),
    ("Netflix",                "Entertainment",      649, 7),
    ("Spotify Premium",        "Entertainment",      119, 7),
    ("Society Maintenance",    "Bills & Utilities", 2500, 10),
    ("Gym Membership",         "Health & Medical",  1200, 2),
    ("SIP – Mutual Fund",      "Investments",       5000, 5),
    ("Gas Cylinder",           "Bills & Utilities",  900, 15),
    ("Piped Gas Bill",         "Bills & Utilities",  350, 20),
]


def random_amount(cat: str) -> float:
    lo, hi = AMOUNT_RANGES[cat]
    return round(random.uniform(lo, hi), 2)


def daterange(start: date, end: date):
    for n in range((end - start).days + 1):
        yield start + timedelta(n)


def generate_transactions() -> list[dict]:
    txns = []
    txn_id = 1

    all_dates = list(daterange(START_DATE, END_DATE))

    # ── Recurring transactions ─────────────────────────────────────────────────
    current = START_DATE
    while current <= END_DATE:
        for desc, cat, amt, dom in RECURRING:
            try:
                txn_date = date(current.year, current.month, dom)
            except ValueError:
                continue  # e.g., Feb 30 – skip
            if START_DATE <= txn_date <= END_DATE:
                # Add small jitter ±5% to amounts (except income)
                jitter = 1.0 if cat == "Income" else random.uniform(0.95, 1.05)
                txns.append({
                    "transaction_id":  f"TXN{txn_id:05d}",
                    "date":            txn_date.isoformat(),
                    "description":     desc,
                    "amount":          round(amt * jitter, 2),
                    "transaction_type": "Income" if cat == "Income" else "Expense",
                    "category":        cat,
                    "payment_method":  random.choice(PAYMENT_METHODS),
                })
                txn_id += 1
        # Move to next month
        month = current.month + 1
        year  = current.year + (1 if month > 12 else 0)
        month = month if month <= 12 else 1
        current = date(year, month, 1)

    # ── Random daily transactions ──────────────────────────────────────────────
    target_total = 520
    remaining    = target_total - len(txns)

    for _ in range(remaining):
        d   = random.choice(all_dates)
        cat = random.choice(EXPENSE_CATEGORIES)
        txns.append({
            "transaction_id":  f"TXN{txn_id:05d}",
            "date":            d.isoformat(),
            "description":     random.choice(DESCRIPTIONS[cat]),
            "amount":          random_amount(cat),
            "transaction_type": "Expense",
            "category":        cat,
            "payment_method":  random.choice(PAYMENT_METHODS),
        })
        txn_id += 1

    # ── Sort by date, then re-assign sequential IDs ────────────────────────────
    txns.sort(key=lambda r: r["date"])
    for i, t in enumerate(txns, 1):
        t["transaction_id"] = f"TXN{i:05d}"

    return txns


def write_csv(txns: list[dict], path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fieldnames = ["transaction_id", "date", "description", "amount",
                  "transaction_type", "category", "payment_method"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(txns)
    print(f"[OK] Wrote {len(txns)} transactions -> {path}")


if __name__ == "__main__":
    txns = generate_transactions()
    write_csv(txns, OUTPUT_PATH)

"""Synthetic monthly expense dataset generator for Personal Expense Budget Advisor (AI-07).

Generates a realistic, reproducible 115-record Indian monthly expense CSV at
``data/monthly_expenses.csv`` without any real personal or financial data.
"""

from __future__ import annotations

import random
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

ALLOWED_CATEGORIES = ["Food", "Travel", "Bills", "Shopping", "Health", "Other"]
PAYMENT_MODES = ["UPI", "Card", "Cash"]

# Realistic Indian transaction templates: (description, true_category, min_amt, max_amt, preferred_modes)
TRANSACTION_TEMPLATES: list[tuple[str, str, int, int, list[str]]] = [
    # Food
    ("Swiggy food order - dinner", "Food", 160, 480, ["UPI", "Card"]),
    ("Zomato lunch order", "Food", 140, 420, ["UPI", "Card"]),
    ("Swiggy Instamart groceries", "Food", 220, 780, ["UPI"]),
    ("DMart monthly grocery purchase", "Food", 650, 2200, ["UPI", "Card"]),
    ("Local kirana store groceries", "Food", 95, 450, ["UPI", "Cash"]),
    ("Udupi restaurant breakfast", "Food", 85, 240, ["UPI", "Cash"]),
    ("Darshini coffee and masala dosa", "Food", 60, 160, ["UPI", "Cash"]),
    ("Barbeque restaurant dinner bill", "Food", 750, 1650, ["Card", "UPI"]),
    ("College canteen lunch", "Food", 55, 140, ["UPI", "Cash"]),
    ("Fresh fruits and vegetables market", "Food", 120, 380, ["Cash", "UPI"]),
    ("BigBasket weekly groceries", "Food", 420, 1250, ["UPI", "Card"]),
    ("Chai Point evening snacks", "Food", 70, 180, ["UPI"]),
    # Travel
    ("IndianOil petrol bunk payment", "Travel", 300, 1100, ["UPI", "Card"]),
    ("HPCL petrol refill", "Travel", 350, 950, ["UPI", "Cash"]),
    ("Uber Auto ride to college", "Travel", 75, 220, ["UPI", "Cash"]),
    ("Uber Cab airport drop", "Travel", 380, 720, ["UPI", "Card"]),
    ("Rapido bike taxi ride", "Travel", 45, 145, ["UPI", "Cash"]),
    ("Metro rail smart card top-up", "Travel", 200, 500, ["UPI", "Card"]),
    ("BMTC bus daily pass", "Travel", 70, 140, ["Cash", "UPI"]),
    ("RedBus weekend intercity ticket", "Travel", 480, 980, ["UPI", "Card"]),
    # Bills
    ("BESCOM monthly electricity bill", "Bills", 780, 1650, ["UPI"]),
    ("Jio prepaid mobile recharge", "Bills", 299, 719, ["UPI"]),
    ("Airtel postpaid mobile bill", "Bills", 470, 699, ["UPI", "Card"]),
    ("ACT Fibernet broadband bill", "Bills", 799, 1099, ["UPI", "Card"]),
    ("Indane LPG cooking gas cylinder", "Bills", 850, 950, ["UPI", "Cash"]),
    ("DTH television recharge", "Bills", 250, 420, ["UPI"]),
    ("Municipal water bill payment", "Bills", 180, 350, ["UPI"]),
    # Shopping
    ("Amazon purchase - USB-C cable and mouse", "Shopping", 349, 1299, ["Card", "UPI"]),
    ("Amazon purchase - backpack", "Shopping", 899, 1799, ["Card", "UPI"]),
    ("Flipkart casual sneakers order", "Shopping", 799, 1999, ["UPI", "Card"]),
    ("Myntra cotton t-shirts", "Shopping", 599, 1499, ["Card", "UPI"]),
    ("Reliance Trends apparel shopping", "Shopping", 850, 2100, ["Card", "UPI"]),
    ("Decathlon sports water bottle", "Shopping", 299, 699, ["UPI", "Card"]),
    ("Local stationery and notebooks", "Shopping", 90, 320, ["Cash", "UPI"]),
    # Health
    ("Apollo Pharmacy prescription medicines", "Health", 180, 760, ["UPI", "Card"]),
    ("MedPlus pharmacy cold and fever tablets", "Health", 120, 390, ["UPI", "Cash"]),
    ("1mg online medicine order", "Health", 280, 890, ["UPI", "Card"]),
    ("City clinic doctor consultation fee", "Health", 400, 700, ["UPI", "Cash"]),
    ("Diagnostic lab blood test", "Health", 550, 1200, ["UPI", "Card"]),
    ("Local gym monthly membership", "Health", 800, 1500, ["UPI", "Card"]),
    # Other
    ("College semester exam fee", "Other", 650, 1500, ["UPI", "Card"]),
    ("College library printouts and binding", "Other", 85, 280, ["Cash", "UPI"]),
    ("BookMyShow PVR movie tickets", "Other", 320, 780, ["UPI", "Card"]),
    ("INOX movie ticket and popcorn", "Other", 420, 890, ["Card", "UPI"]),
    ("Placement prep reference textbook", "Other", 350, 720, ["UPI", "Cash"]),
    ("Haircut and grooming salon", "Other", 150, 380, ["Cash", "UPI"]),
    ("Hostel laundry service", "Other", 120, 280, ["UPI", "Cash"]),
]

# Ambiguous transactions that reasonably span two categories
AMBIGUOUS_TRANSACTIONS: list[tuple[str, str, int, str]] = [
    ("Amazon Fresh grocery and pantry order", "", 640, "UPI"),      # Food vs Shopping
    ("Apollo Pharmacy protein nutrition bar", "", 320, "UPI"),      # Health vs Food
    ("Metro card auto-recharge payment", "", 300, "UPI"),           # Travel vs Bills
    ("Campus bookstore coffee and project notebook", "", 245, "Cash"),  # Food vs Shopping/Other
]

# Negative amounts representing refunds (do not count as additional spending)
REFUND_TRANSACTIONS: list[tuple[str, str, int, str]] = [
    ("Swiggy refund - cancelled order item", "Food", -185, "UPI"),
    ("Amazon refund - returned wireless mouse", "Shopping", -549, "Card"),
    ("Rapido refund - duplicate ride charge", "", -95, "UPI"),
    ("Apollo Pharmacy refund - returned syrup", "Health", -140, "UPI"),
]


def generate_monthly_expenses(
    num_records: int = 115,
    seed: int = 42,
    year: int = 2026,
    month: int = 11,
) -> pd.DataFrame:
    """Create a synthetic monthly expense DataFrame with realistic Indian transactions.

    Args:
        num_records: Total number of rows to generate (must be >= 100).
        seed: Random seed for reproducible output.
        year: Calendar year for transaction dates.
        month: Calendar month (1-12) for transaction dates.

    Returns:
        DataFrame with columns: date, description, amount, payment_mode, category.
    """
    if num_records < 100:
        raise ValueError("Dataset must contain at least 100 records.")

    rng = random.Random(seed)
    start_date = date(year, month, 1)
    # Determine number of days in the target month
    if month == 12:
        next_month = date(year + 1, 1, 1)
    else:
        next_month = date(year, month + 1, 1)
    days_in_month = (next_month - start_date).days

    records: list[dict[str, object]] = []

    # Reserve slots for ambiguous descriptions and refunds
    special_count = len(AMBIGUOUS_TRANSACTIONS) + len(REFUND_TRANSACTIONS)
    regular_count = num_records - special_count

    for idx in range(regular_count):
        template = TRANSACTION_TEMPLATES[idx % len(TRANSACTION_TEMPLATES)]
        if idx >= len(TRANSACTION_TEMPLATES):
            template = rng.choice(TRANSACTION_TEMPLATES)

        desc, true_category, min_amt, max_amt, modes = template
        tx_date = start_date + timedelta(days=rng.randint(0, days_in_month - 1))
        amount = round(float(rng.randint(min_amt, max_amt)), 2)
        payment_mode = rng.choice(modes)

        # Leave ~75% of categories blank for AI categorisation; keep ~25% pre-filled
        category = true_category if rng.random() < 0.25 else ""

        records.append(
            {
                "date": tx_date.strftime("%Y-%m-%d"),
                "description": desc,
                "amount": amount,
                "payment_mode": payment_mode,
                "category": category,
            }
        )

    # Add ambiguous transactions (always blank so AI must disambiguate)
    for desc, cat, amt, mode in AMBIGUOUS_TRANSACTIONS:
        tx_date = start_date + timedelta(days=rng.randint(2, days_in_month - 2))
        records.append(
            {
                "date": tx_date.strftime("%Y-%m-%d"),
                "description": desc,
                "amount": round(float(amt), 2),
                "payment_mode": mode,
                "category": cat,
            }
        )

    # Add refund transactions (negative amounts)
    for desc, cat, amt, mode in REFUND_TRANSACTIONS:
        tx_date = start_date + timedelta(days=rng.randint(5, days_in_month - 1))
        records.append(
            {
                "date": tx_date.strftime("%Y-%m-%d"),
                "description": desc,
                "amount": round(float(amt), 2),
                "payment_mode": mode,
                "category": cat,
            }
        )

    df = pd.DataFrame(records, columns=["date", "description", "amount", "payment_mode", "category"])
    df = df.sort_values(by="date", kind="stable").reset_index(drop=True)
    return df


def main() -> None:
    """Generate and save the sample monthly expense CSV file."""
    project_root = Path(__file__).resolve().parent
    output_path = project_root / "data" / "monthly_expenses.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = generate_monthly_expenses(num_records=115, seed=42)
    df.to_csv(output_path, index=False)

    blank_count = int((df["category"].fillna("").str.strip() == "").sum())
    refund_count = int((df["amount"] < 0).sum())
    print(f"Generated {len(df)} transactions at: {output_path}")
    print(f"Blank categories for AI categorisation: {blank_count}")
    print(f"Refund transactions (negative amounts): {refund_count}")


if __name__ == "__main__":
    main()

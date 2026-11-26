import csv
import random
import time
from datetime import datetime
from pathlib import Path


# Location of the continuously updated CSV
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
LIVE_CSV = DATA_DIR / "live_data.csv"

DATA_DIR.mkdir(parents=True, exist_ok=True)


PRODUCTS = {
    "Laptop": ("Electronics", 45000, 90000),
    "Phone": ("Electronics", 15000, 70000),
    "Headphones": ("Electronics", 1000, 12000),
    "Shoes": ("Fashion", 1500, 10000),
    "T-Shirt": ("Fashion", 500, 3000),
    "Backpack": ("Fashion", 800, 5000),
    "Coffee": ("Grocery", 150, 800),
    "Chocolate": ("Grocery", 100, 600),
}

REGIONS = [
    "North",
    "South",
    "East",
    "West",
]


def create_file_if_needed():
    """Create the CSV with headers if it does not exist."""

    if not LIVE_CSV.exists():

        with open(
            LIVE_CSV,
            "w",
            newline="",
            encoding="utf-8",
        ) as file:

            writer = csv.writer(file)

            writer.writerow([
                "Timestamp",
                "Transaction_ID",
                "Product",
                "Category",
                "Region",
                "Quantity",
                "Unit_Price",
                "Revenue",
            ])


def generate_transaction(transaction_number):

    product = random.choice(
        list(PRODUCTS.keys())
    )

    category, min_price, max_price = PRODUCTS[
        product
    ]

    quantity = random.randint(1, 5)

    unit_price = random.randint(
        min_price,
        max_price,
    )

    revenue = quantity * unit_price

    return [
        datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        ),
        f"TXN-{transaction_number:06d}",
        product,
        category,
        random.choice(REGIONS),
        quantity,
        unit_price,
        revenue,
    ]


def append_transaction(transaction):

    with open(
        LIVE_CSV,
        "a",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.writer(file)

        writer.writerow(transaction)


def get_next_transaction_number():

    if not LIVE_CSV.exists():
        return 1

    with open(
        LIVE_CSV,
        "r",
        encoding="utf-8",
    ) as file:

        row_count = sum(
            1 for _ in file
        )

    # subtract header
    return max(1, row_count)


def main():

    create_file_if_needed()

    transaction_number = (
        get_next_transaction_number()
    )

    print(
        f"Live CSV: {LIVE_CSV}"
    )

    print(
        "Generating transactions..."
    )

    print(
        "Press Ctrl+C to stop."
    )

    while True:

        transaction = generate_transaction(
            transaction_number
        )

        append_transaction(
            transaction
        )

        print(
            f"Added {transaction[1]} | "
            f"{transaction[2]} | "
            f"{transaction[7]}"
        )

        transaction_number += 1

        time.sleep(5)


if __name__ == "__main__":
    main()
"""
Sample Dataset Generator for AI Data Analyst.
Generates realistic multi-domain datasets (E-Commerce and HR Performance)
to demonstrate dynamic schema adaptation without hardcoded columns.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from src.config import DATA_DIR


def generate_ecommerce_dataset(num_rows: int = 250) -> pd.DataFrame:
    """Generate realistic E-Commerce Sales transaction dataset."""
    np.random.seed(42)
    categories = ["Electronics", "Home & Kitchen", "Apparel", "Books", "Beauty & Health", "Sports & Outdoors"]
    regions = ["North America", "Europe", "Asia Pacific", "Latin America", "Middle East"]
    payment_methods = ["Credit Card", "PayPal", "Bank Transfer", "Crypto", "Apple Pay"]
    
    dates = pd.date_range(start="2025-01-01", end="2026-06-30", periods=num_rows)
    
    data = {
        "order_id": [f"ORD-{1000 + i}" for i in range(num_rows)],
        "order_date": dates.strftime("%Y-%m-%d"),
        "customer_segment": np.random.choice(["Consumer", "Corporate", "Small Business"], size=num_rows, p=[0.5, 0.3, 0.2]),
        "product_category": np.random.choice(categories, size=num_rows),
        "region": np.random.choice(regions, size=num_rows),
        "quantity": np.random.randint(1, 12, size=num_rows),
        "unit_price": np.round(np.random.uniform(15.0, 850.0, size=num_rows), 2),
        "discount_pct": np.round(np.random.choice([0.0, 0.05, 0.10, 0.15, 0.20, 0.25], size=num_rows, p=[0.3, 0.25, 0.2, 0.15, 0.05, 0.05]), 2),
        "customer_rating": np.round(np.random.uniform(2.5, 5.0, size=num_rows), 1),
        "payment_method": np.random.choice(payment_methods, size=num_rows),
        "is_returned": np.random.choice([0, 1], size=num_rows, p=[0.92, 0.08]),
    }
    
    df = pd.DataFrame(data)
    df["total_revenue"] = np.round(df["quantity"] * df["unit_price"] * (1 - df["discount_pct"]), 2)
    df["profit_margin_pct"] = np.round(np.random.uniform(8.0, 42.0, size=num_rows), 1)
    return df


def generate_employee_dataset(num_rows: int = 200) -> pd.DataFrame:
    """Generate realistic HR & Employee Performance dataset."""
    np.random.seed(101)
    departments = ["Engineering", "Data & AI", "Product Management", "Marketing", "Sales", "Human Resources"]
    education_levels = ["Bachelor's", "Master's", "PhD", "Associate's"]
    remote_options = ["Fully Remote", "Hybrid", "On-Site"]
    
    dates = pd.date_range(start="2020-01-15", end="2026-01-15", periods=num_rows)
    
    data = {
        "employee_id": [f"EMP-{500 + i}" for i in range(num_rows)],
        "department": np.random.choice(departments, size=num_rows),
        "hire_date": dates.strftime("%Y-%m-%d"),
        "education": np.random.choice(education_levels, size=num_rows, p=[0.55, 0.35, 0.05, 0.05]),
        "annual_salary": np.random.randint(55000, 175000, size=num_rows),
        "bonus_pct": np.round(np.random.uniform(5.0, 25.0, size=num_rows), 1),
        "performance_score": np.round(np.random.uniform(2.8, 5.0, size=num_rows), 2),
        "satisfaction_index": np.random.randint(50, 100, size=num_rows),
        "projects_completed": np.random.randint(2, 35, size=num_rows),
        "overtime_hours_monthly": np.random.randint(0, 40, size=num_rows),
        "work_model": np.random.choice(remote_options, size=num_rows, p=[0.4, 0.45, 0.15]),
    }
    
    return pd.DataFrame(data)


def initialize_sample_files():
    """Ensure sample CSV files exist on disk in the data directory."""
    ecommerce_path = DATA_DIR / "sample_ecommerce.csv"
    employee_path = DATA_DIR / "sample_employees.csv"
    
    if not ecommerce_path.exists():
        df_ecom = generate_ecommerce_dataset()
        df_ecom.to_csv(ecommerce_path, index=False)
        
    if not employee_path.exists():
        df_emp = generate_employee_dataset()
        df_emp.to_csv(employee_path, index=False)


if __name__ == "__main__":
    initialize_sample_files()
    print("Sample datasets successfully initialized.")
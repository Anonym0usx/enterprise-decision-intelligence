
from pathlib import Path

import pandas as pd

# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed"

OUTPUT = DATA / "customer_repeat_training.parquet"

# --------------------------------------------------
# 2. Load processed datasets
# --------------------------------------------------

orders = pd.read_parquet(DATA / "orders_cleaned.parquet")
customers = pd.read_parquet(DATA / "customers.parquet")
items = pd.read_parquet(DATA / "order_items.parquet")
payments = pd.read_parquet(DATA / "payments_cleaned.parquet")
products = pd.read_parquet(DATA / "products_cleaned.parquet")

# --------------------------------------------------
# 3. Prepare delivered orders
# --------------------------------------------------

orders["order_purchase_timestamp"] = pd.to_datetime(
    orders["order_purchase_timestamp"]
)

delivered = orders[
    orders["order_status"] == "delivered"
].copy()

delivered = delivered.merge(
    customers[["customer_id", "customer_unique_id", "customer_state"]],
    on="customer_id",
    how="left"
)

delivered = delivered.dropna(
    subset=["customer_unique_id", "order_purchase_timestamp"]
)

dataset_end = delivered["order_purchase_timestamp"].max()

# --------------------------------------------------
# 4. Identify first delivered purchase per customer
# --------------------------------------------------

delivered = delivered.sort_values(
    "order_purchase_timestamp"
)

first_orders = (
    delivered
    .drop_duplicates("customer_unique_id", keep="first")
    .copy()
)

first_orders = first_orders.rename(
    columns={
        "order_id": "first_order_id",
        "order_purchase_timestamp": "first_purchase_date"
    }
)

# Keep customers with at least 180 days of follow-up
first_orders["followup_end"] = (
    first_orders["first_purchase_date"]
    + pd.Timedelta(days=180)
)

first_orders = first_orders[
    first_orders["followup_end"] <= dataset_end
].copy()


# --------------------------------------------------
# DIAGNOSTIC: Validate repeat-purchase labels
# --------------------------------------------------

check = delivered.merge(
    first_orders[
        [
            "customer_unique_id",
            "first_purchase_date",
            "first_order_id"
        ]
    ],
    on="customer_unique_id",
    how="inner"
)

check["days_after_first_purchase"] = (
    check["order_purchase_timestamp"]
    - check["first_purchase_date"]
).dt.total_seconds() / 86400

check["is_repeat_90"] = (
    (check["order_id"] != check["first_order_id"])
    & (check["days_after_first_purchase"] > 0)
    & (check["days_after_first_purchase"] <= 90)
)

check["is_repeat_180"] = (
    (check["order_id"] != check["first_order_id"])
    & (check["days_after_first_purchase"] > 0)
    & (check["days_after_first_purchase"] <= 180)
)

print("\nREPEAT PURCHASE DIAGNOSTICS")
print("---------------------------")
print("Dataset end:", dataset_end)
print("Eligible customers:", len(first_orders))

print(
    "Customers with repeat within 90 days:",
    check.groupby("customer_unique_id")["is_repeat_90"].any().sum()
)

print(
    "Customers with repeat within 180 days:",
    check.groupby("customer_unique_id")["is_repeat_180"].any().sum()
)

print(
    "Delivered orders joined to eligible customers:",
    len(check)
)

print(
    "Repeat order rows within 90 days:",
    check["is_repeat_90"].sum()
)


# --------------------------------------------------
# 5. Calculate repeat purchase target
# --------------------------------------------------

repeat_orders = delivered.merge(
    first_orders[
        ["customer_unique_id", "first_order_id", "first_purchase_date"]
    ],
    on="customer_unique_id",
    how="inner"
)

# Calculate exact elapsed time, not whole calendar days
repeat_orders["elapsed_time"] = (
    repeat_orders["order_purchase_timestamp"]
    - repeat_orders["first_purchase_date"]
)

# Identify subsequent delivered orders within 90 days
repeat_orders = repeat_orders[
    (repeat_orders["order_id"] != repeat_orders["first_order_id"])
    & (repeat_orders["elapsed_time"] > pd.Timedelta(0))
    & (repeat_orders["elapsed_time"] <= pd.Timedelta(days=90))
]

# One positive label per customer, regardless of repeat order count
repeat_customer_ids = repeat_orders["customer_unique_id"].unique()

first_orders["repeat_within_90_days"] = (
    first_orders["customer_unique_id"]
    .isin(repeat_customer_ids)
    .astype(int)
)


# --------------------------------------------------
# 6. Aggregate first-order item features
# --------------------------------------------------

first_items = items.merge(
    first_orders[["first_order_id"]],
    left_on="order_id",
    right_on="first_order_id",
    how="inner"
)

item_features = (
    first_items
    .groupby("order_id")
    .agg(
        first_order_item_count=("order_item_id", "count"),
        first_order_product_revenue=("price", "sum"),
        first_order_freight=("freight_value", "sum"),
        first_order_average_item_price=("price", "mean"),
        first_order_unique_products=("product_id", "nunique")
    )
    .reset_index()
    .rename(columns={"order_id": "first_order_id"})
)

# --------------------------------------------------
# 7. Aggregate first-order product categories
# --------------------------------------------------

first_items = first_items.merge(
    products[["product_id", "product_category_name"]],
    on="product_id",
    how="left"
)

category_features = (
    first_items
    .groupby("order_id")
    .agg(
        first_order_category_count=(
            "product_category_name", "nunique"
        )
    )
    .reset_index()
    .rename(columns={"order_id": "first_order_id"})
)

# --------------------------------------------------
# 8. Aggregate first-order payment features
# --------------------------------------------------

first_payments = payments.merge(
    first_orders[["first_order_id"]],
    left_on="order_id",
    right_on="first_order_id",
    how="inner"
)

payment_features = (
    first_payments
    .groupby("order_id")
    .agg(
        first_order_payment_value=("payment_value", "sum"),
        first_order_installments=("payment_installments", "max"),
        first_order_payment_type=("payment_type", "first")
    )
    .reset_index()
    .rename(columns={"order_id": "first_order_id"})
)

# --------------------------------------------------
# 9. Assemble customer-level dataset
# --------------------------------------------------

features = first_orders[
    [
        "customer_unique_id",
        "first_order_id",
        "first_purchase_date",
        "customer_state",
        "repeat_within_90_days"
    ]
].copy()

for feature_df in [
    item_features,
    category_features,
    payment_features
]:
    features = features.merge(
        feature_df,
        on="first_order_id",
        how="left"
    )

features["purchase_month"] = (
    features["first_purchase_date"].dt.month
)

features["purchase_day_of_week"] = (
    features["first_purchase_date"].dt.day_of_week
)

# --------------------------------------------------
# 10. Final validation
# --------------------------------------------------

features = features.drop(
    columns=["first_order_id", "first_purchase_date"]
)

features["customer_state"] = (
    features["customer_state"].fillna("Unknown")
)

features["first_order_payment_type"] = (
    features["first_order_payment_type"].fillna("Unknown")
)

numeric_columns = features.select_dtypes(
    include="number"
).columns

features[numeric_columns] = features[numeric_columns].fillna(0)

features = features.drop_duplicates(
    subset=["customer_unique_id"]
)

print("\nCUSTOMER REPEAT PURCHASE DATASET")
print("--------------------------------")
print("Total customers:", len(features))

print("\nTarget distribution:")
print(features["repeat_within_90_days"].value_counts())

print("\nTarget percentage:")
print(
    features["repeat_within_90_days"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

print("\nDataset columns:")
print(features.columns.tolist())

print("\nMissing values:")
print(features.isnull().sum())

# Save dataset
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
features.to_parquet(OUTPUT, index=False)

print("\nSaved dataset to:", OUTPUT)

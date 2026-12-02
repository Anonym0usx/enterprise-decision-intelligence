
from pathlib import Path

import pandas as pd
import numpy as np


# ==================================================
# 1. PATHS
# ==================================================

ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "data" / "processed"

OUTPUT = DATA / "customer_repeat_training_v2.parquet"


# ==================================================
# 2. LOAD DATA
# ==================================================

orders = pd.read_parquet(DATA / "orders_cleaned.parquet")
customers = pd.read_parquet(DATA / "customers.parquet")
items = pd.read_parquet(DATA / "order_items.parquet")
payments = pd.read_parquet(DATA / "payments_cleaned.parquet")
products = pd.read_parquet(DATA / "products_cleaned.parquet")
sellers = pd.read_parquet(DATA / "sellers.parquet")


# ==================================================
# 3. PREPARE DELIVERED ORDERS
# ==================================================

orders["order_purchase_timestamp"] = pd.to_datetime(
    orders["order_purchase_timestamp"]
)

delivered = orders[
    orders["order_status"] == "delivered"
].copy()

delivered = delivered.merge(
    customers[
        [
            "customer_id",
            "customer_unique_id",
            "customer_state",
        ]
    ],
    on="customer_id",
    how="left",
)

delivered = delivered.dropna(
    subset=[
        "customer_unique_id",
        "order_purchase_timestamp",
    ]
)

dataset_end = delivered[
    "order_purchase_timestamp"
].max()


# ==================================================
# 4. FIRST PURCHASE PER CUSTOMER
# ==================================================

delivered = delivered.sort_values(
    ["order_purchase_timestamp", "order_id"]
)

first_orders = (
    delivered
    .drop_duplicates(
        "customer_unique_id",
        keep="first",
    )
    .copy()
)

first_orders = first_orders.rename(
    columns={
        "order_id": "first_order_id",
        "order_purchase_timestamp": "first_purchase_date",
    }
)

first_orders["followup_end"] = (
    first_orders["first_purchase_date"]
    + pd.Timedelta(days=180)
)

first_orders = first_orders[
    first_orders["followup_end"] <= dataset_end
].copy()


# ==================================================
# 5. VALIDATED 90-DAY TARGET
# ==================================================

repeat_orders = delivered.merge(
    first_orders[
        [
            "customer_unique_id",
            "first_order_id",
            "first_purchase_date",
        ]
    ],
    on="customer_unique_id",
    how="inner",
)

repeat_orders["elapsed_time"] = (
    repeat_orders["order_purchase_timestamp"]
    - repeat_orders["first_purchase_date"]
)

repeat_orders = repeat_orders[
    (repeat_orders["order_id"] != repeat_orders["first_order_id"])
    & (repeat_orders["elapsed_time"] > pd.Timedelta(0))
    & (repeat_orders["elapsed_time"] <= pd.Timedelta(days=90))
]

repeat_customer_ids = (
    repeat_orders["customer_unique_id"].unique()
)

first_orders["repeat_within_90_days"] = (
    first_orders["customer_unique_id"]
    .isin(repeat_customer_ids)
    .astype(int)
)


# ==================================================
# 6. FIRST-ORDER ITEM FEATURES
# ==================================================

first_items = items.merge(
    first_orders[["first_order_id"]],
    left_on="order_id",
    right_on="first_order_id",
    how="inner",
)

# Add product information
first_items = first_items.merge(
    products[
        [
            "product_id",
            "product_category_name",
            "product_weight_g",
            "product_length_cm",
            "product_height_cm",
            "product_width_cm",
        ]
    ],
    on="product_id",
    how="left",
)

# Add seller information
first_items = first_items.merge(
    sellers[
        [
            "seller_id",
            "seller_state",
            "seller_city",
        ]
    ],
    on="seller_id",
    how="left",
)

first_items["product_category_name"] = (
    first_items["product_category_name"]
    .fillna("Unknown")
)

first_items["seller_state"] = (
    first_items["seller_state"]
    .fillna("Unknown")
)

# Product and seller aggregates
item_features = (
    first_items
    .groupby("order_id")
    .agg(
        first_order_item_count=("order_item_id", "count"),

        first_order_product_revenue=("price", "sum"),

        first_order_freight=("freight_value", "sum"),

        first_order_average_item_price=("price", "mean"),

        first_order_unique_products=("product_id", "nunique"),

        first_order_unique_sellers=("seller_id", "nunique"),

        first_order_category_count=(
            "product_category_name", "nunique"
        ),

        first_order_average_weight_g=(
            "product_weight_g", "mean"
        ),

        first_order_average_length_cm=(
            "product_length_cm", "mean"
        ),

        first_order_average_height_cm=(
            "product_height_cm", "mean"
        ),

        first_order_average_width_cm=(
            "product_width_cm", "mean"
        ),

        first_order_seller_state_count=(
            "seller_state", "nunique"
        ),
    )
    .reset_index()
    .rename(columns={"order_id": "first_order_id"})
)


# ==================================================
# 7. DOMINANT PRODUCT CATEGORY
# ==================================================

category_counts = (
    first_items
    .groupby(
        ["order_id", "product_category_name"]
    )
    .size()
    .reset_index(name="category_item_count")
)

category_counts = category_counts.sort_values(
    [
        "order_id",
        "category_item_count",
        "product_category_name",
    ],
    ascending=[True, False, True],
)

dominant_category = (
    category_counts
    .drop_duplicates("order_id")
    [["order_id", "product_category_name"]]
    .rename(
        columns={
            "order_id": "first_order_id",
            "product_category_name": "dominant_product_category",
        }
    )
)


# ==================================================
# 8. DOMINANT SELLER STATE
# ==================================================

seller_state_counts = (
    first_items
    .groupby(["order_id", "seller_state"])
    .size()
    .reset_index(name="seller_item_count")
)

seller_state_counts = seller_state_counts.sort_values(
    [
        "order_id",
        "seller_item_count",
        "seller_state",
    ],
    ascending=[True, False, True],
)

dominant_seller_state = (
    seller_state_counts
    .drop_duplicates("order_id")
    [["order_id", "seller_state"]]
    .rename(
        columns={
            "order_id": "first_order_id",
            "seller_state": "dominant_seller_state",
        }
    )
)


# ==================================================
# 9. PAYMENT FEATURES
# ==================================================

first_payments = payments.merge(
    first_orders[["first_order_id"]],
    left_on="order_id",
    right_on="first_order_id",
    how="inner",
)

first_payments["payment_type"] = (
    first_payments["payment_type"]
    .fillna("Unknown")
)

payment_features = (
    first_payments
    .groupby("order_id")
    .agg(
        first_order_payment_value=("payment_value", "sum"),

        first_order_max_installments=(
            "payment_installments", "max"
        ),

        first_order_payment_type_count=(
            "payment_type", "nunique"
        ),
    )
    .reset_index()
    .rename(columns={"order_id": "first_order_id"})
)


# ==================================================
# 10. DOMINANT PAYMENT TYPE
# ==================================================

payment_type_counts = (
    first_payments
    .groupby(["order_id", "payment_type"])
    .size()
    .reset_index(name="payment_type_count")
)

payment_type_counts = payment_type_counts.sort_values(
    [
        "order_id",
        "payment_type_count",
        "payment_type",
    ],
    ascending=[True, False, True],
)

dominant_payment = (
    payment_type_counts
    .drop_duplicates("order_id")
    [["order_id", "payment_type"]]
    .rename(
        columns={
            "order_id": "first_order_id",
            "payment_type": "dominant_payment_type",
        }
    )
)


# ==================================================
# 11. ASSEMBLE CUSTOMER DATASET
# ==================================================

features = first_orders[
    [
        "customer_unique_id",
        "first_order_id",
        "first_purchase_date",
        "customer_state",
        "repeat_within_90_days",
    ]
].copy()

feature_tables = [
    item_features,
    dominant_category,
    dominant_seller_state,
    payment_features,
    dominant_payment,
]

for table in feature_tables:
    features = features.merge(
        table,
        on="first_order_id",
        how="left",
    )


# ==================================================
# 12. ENGINEER BUSINESS FEATURES
# ==================================================

features["first_order_total_value"] = (
    features["first_order_product_revenue"]
    + features["first_order_freight"]
)

features["first_order_freight_ratio"] = (
    features["first_order_freight"]
    / features["first_order_product_revenue"].replace(0, np.nan)
)

features["first_order_freight_per_item"] = (
    features["first_order_freight"]
    / features["first_order_item_count"].replace(0, np.nan)
)

features["first_order_payment_per_item"] = (
    features["first_order_payment_value"]
    / features["first_order_item_count"].replace(0, np.nan)
)

features["customer_seller_state_match"] = (
    features["customer_state"]
    == features["dominant_seller_state"]
).astype(int)

features["purchase_month"] = (
    features["first_purchase_date"].dt.month
)

features["purchase_day_of_week"] = (
    features["first_purchase_date"].dt.day_of_week
)


# ==================================================
# 13. CLEAN CATEGORICAL FEATURES
# ==================================================

categorical_columns = [
    "customer_state",
    "dominant_product_category",
    "dominant_seller_state",
    "dominant_payment_type",
]

for column in categorical_columns:
    features[column] = (
        features[column]
        .fillna("Unknown")
        .astype(str)
    )


# ==================================================
# 14. FINAL DATASET
# ==================================================

features = features.drop(
    columns=["first_order_id"]
)

features = features.replace(
    [np.inf, -np.inf],
    np.nan,
)

numeric_columns = features.select_dtypes(
    include="number"
).columns

features[numeric_columns] = (
    features[numeric_columns].fillna(0)
)

features = features.drop_duplicates(
    subset=["customer_unique_id"]
)

# Retain first purchase date for chronological splitting.
# It must not be used as a model predictor.


# ==================================================
# 15. VALIDATION
# ==================================================

print("\nEDIP CUSTOMER DATASET V2")
print("========================")

print("Total customers:", len(features))

print("\nTarget distribution:")
print(features["repeat_within_90_days"].value_counts())

print("\nTarget percentages:")
print(
    features["repeat_within_90_days"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

print("\nNumber of features:", len(features.columns) - 2)

print("\nMissing values:")
print(features.isnull().sum())

print("\nDuplicate customers:")
print(features["customer_unique_id"].duplicated().sum())

print("\nDate range:")
print(features["first_purchase_date"].min())
print(features["first_purchase_date"].max())


# ==================================================
# 16. SAVE
# ==================================================

OUTPUT.parent.mkdir(
    parents=True,
    exist_ok=True,
)

features.to_parquet(
    OUTPUT,
    index=False,
)

print("\nSaved dataset:", OUTPUT)

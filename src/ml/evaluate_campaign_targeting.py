
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

V1_DATA = ROOT / "data/processed/customer_repeat_training.parquet"
V2_DATA = ROOT / "data/processed/customer_repeat_training_v2.parquet"

V1_MODEL = ROOT / "models/v1_baseline.joblib"
V3_MODEL = ROOT / "models/v3_financial_context.joblib"

OUTPUT = ROOT / "docs/campaign_targeting_comparison.csv"

ID = "customer_unique_id"
DATE = "first_purchase_date"
TARGET = "repeat_within_90_days"

FINANCIAL_FEATURES = [
    "first_order_payment_value",
    "first_order_average_item_price",
    "first_order_product_revenue",
    "first_order_freight",
    "first_order_installments",
]

CONTEXT_FEATURES = [
    "customer_state",
    "purchase_month",
    "purchase_day_of_week",
]

TOP_PERCENTAGES = [5, 10, 15, 20, 30]


# --------------------------------------------------
# 1. LOAD AND ALIGN DATASETS
# --------------------------------------------------

v1 = pd.read_parquet(V1_DATA)
v2 = pd.read_parquet(V2_DATA)

date_lookup = v2[[ID, DATE]].copy()

v1 = v1.merge(
    date_lookup,
    on=ID,
    how="left",
    validate="one_to_one"
)

v1[DATE] = pd.to_datetime(v1[DATE])

v1 = v1.sort_values(
    [DATE, ID],
    kind="stable"
).reset_index(drop=True)

v2 = v2.sort_values(
    [DATE, ID],
    kind="stable"
).reset_index(drop=True)

assert v1[ID].tolist() == v2[ID].tolist()
assert v1[TARGET].tolist() == v2[TARGET].tolist()


# --------------------------------------------------
# 2. RECREATE TEST SPLIT
# --------------------------------------------------

n = len(v1)

train_end = int(n * 0.70)
validation_end = train_end + int(n * 0.15)

v1_test = v1.iloc[validation_end:].copy()
v2_test = v2.iloc[validation_end:].copy()

y_test = v1_test[TARGET].reset_index(drop=True)

# Predictor columns
v1_features = [
    col for col in v1.columns
    if col not in [ID, DATE, TARGET]
]

v3_features = FINANCIAL_FEATURES + CONTEXT_FEATURES

X_v1 = v1_test[v1_features]
X_v3 = v2_test[
    [
        "first_order_payment_value",
        "first_order_average_item_price",
        "first_order_product_revenue",
        "first_order_freight",
        "first_order_max_installments",
        "customer_state",
        "purchase_month",
        "purchase_day_of_week",
    ]
].copy()

# Match the column name expected by the fitted V3 pipeline.
X_v3 = X_v3.rename(
    columns={
        "first_order_max_installments": "first_order_installments"
    }
)

# Load fitted models
model_v1 = joblib.load(V1_MODEL)
model_v3 = joblib.load(V3_MODEL)

prob_v1 = model_v1.predict_proba(X_v1)[:, 1]
prob_v3 = model_v3.predict_proba(X_v3)[:, 1]


# --------------------------------------------------
# 3. CAMPAIGN TARGETING EVALUATION
# --------------------------------------------------

def evaluate_targeting(model_name, probabilities):

    ranking = pd.DataFrame({
        "actual_repeat": y_test.to_numpy(),
        "predicted_probability": probabilities
    })

    ranking = ranking.sort_values(
        "predicted_probability",
        ascending=False
    ).reset_index(drop=True)

    results = []

    overall_rate = y_test.mean()
    total_customers = len(ranking)
    total_repeaters = y_test.sum()

    for percentage in TOP_PERCENTAGES:

        target_count = int(
            np.ceil(total_customers * percentage / 100)
        )

        targeted = ranking.head(target_count)

        captured = int(targeted["actual_repeat"].sum())

        precision = captured / target_count
        recall = captured / total_repeaters

        lift = (
            precision / overall_rate
            if overall_rate > 0 else 0
        )

        results.append({
            "model": model_name,
            "target_percentage": percentage,
            "customers_targeted": target_count,
            "actual_repeat_customers": captured,
            "precision": precision,
            "recall": recall,
            "lift": lift
        })

    return results


results = []

results.extend(
    evaluate_targeting("V1 Baseline", prob_v1)
)

results.extend(
    evaluate_targeting("V3 Financial + Context", prob_v3)
)

results_df = pd.DataFrame(results)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
results_df.to_csv(OUTPUT, index=False)

print("\nCAMPAIGN TARGETING COMPARISON")
print("=" * 75)

print(
    results_df.to_string(
        index=False,
        formatters={
            "precision": "{:.2%}".format,
            "recall": "{:.2%}".format,
            "lift": "{:.2f}x".format
        }
    )
)

print(f"\nSaved to: {OUTPUT}")


from pathlib import Path

import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.inspection import permutation_importance


# --------------------------------------------------
# 1. PATHS AND SETTINGS
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[2]

V1_PATH = ROOT_DIR / "data/processed/customer_repeat_training.parquet"
V2_PATH = ROOT_DIR / "data/processed/customer_repeat_training_v2.parquet"
MODEL_PATH = ROOT_DIR / "models/v1_random_forest.joblib"

OUTPUT_DIR = ROOT_DIR / "docs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ID = "customer_unique_id"
DATE = "first_purchase_date"
TARGET = "repeat_within_90_days"

RANDOM_STATE = 42


# --------------------------------------------------
# 2. LOAD DATA AND MODEL
# --------------------------------------------------

print("Loading datasets and model...")

v1 = pd.read_parquet(V1_PATH)
v2 = pd.read_parquet(V2_PATH)

model = joblib.load(MODEL_PATH)

# Use V2 to establish the common chronological order.
common_order = (
    v2.sort_values(DATE)[ID].tolist()
)

v1 = (
    v1.set_index(ID)
    .loc[common_order]
    .reset_index()
)

v2 = (
    v2.set_index(ID)
    .loc[common_order]
    .reset_index()
)

assert v1[ID].tolist() == v2[ID].tolist()
assert v1[TARGET].tolist() == v2[TARGET].tolist()


# --------------------------------------------------
# 3. RECREATE THE ORIGINAL CHRONOLOGICAL SPLIT
# --------------------------------------------------

X = v1.drop(columns=[ID, TARGET])
y = v1[TARGET]

total_rows = len(v1)

train_end = int(total_rows * 0.70)
validation_end = train_end + int(total_rows * 0.15)

X_test = X.iloc[validation_end:]
y_test = y.iloc[validation_end:]

print(f"Test observations: {len(X_test):,}")
print(f"Test repeat rate: {y_test.mean():.2%}")


# --------------------------------------------------
# 4. CALCULATE PERMUTATION IMPORTANCE
# --------------------------------------------------

print("\nCalculating permutation importance...")
print("Scoring metric: Average Precision (PR-AUC)")
print("This may take a few minutes.")

results = permutation_importance(
    estimator=model,
    X=X_test,
    y=y_test,
    scoring="average_precision",
    n_repeats=10,
    random_state=RANDOM_STATE,
    n_jobs=-1
)


# --------------------------------------------------
# 5. CREATE RESULTS TABLE
# --------------------------------------------------

importance_df = pd.DataFrame({
    "feature": X_test.columns,
    "importance_mean": results.importances_mean,
    "importance_std": results.importances_std
})

importance_df = importance_df.sort_values(
    "importance_mean",
    ascending=False
).reset_index(drop=True)

importance_df["importance_mean"] = (
    importance_df["importance_mean"].round(6)
)

importance_df["importance_std"] = (
    importance_df["importance_std"].round(6)
)

print("\nPERMUTATION IMPORTANCE RESULTS")
print("=" * 65)

print(importance_df.to_string(index=False))


# --------------------------------------------------
# 6. SAVE CSV
# --------------------------------------------------

csv_path = OUTPUT_DIR / "permutation_importance_v1.csv"

importance_df.to_csv(csv_path, index=False)

print(f"\nCSV saved: {csv_path}")


# --------------------------------------------------
# 7. CREATE CHART
# --------------------------------------------------

plot_df = importance_df.sort_values(
    "importance_mean",
    ascending=True
)

plt.figure(figsize=(10, 7))

plt.barh(
    plot_df["feature"],
    plot_df["importance_mean"],
    xerr=plot_df["importance_std"]
)

plt.axvline(0, linewidth=0.8)

plt.xlabel("Decrease in PR-AUC after permutation")
plt.ylabel("Feature")
plt.title("V1 Random Forest - Permutation Importance")

plt.tight_layout()

chart_path = OUTPUT_DIR / "permutation_importance_v1.png"

plt.savefig(chart_path, dpi=300, bbox_inches="tight")
plt.close()

print(f"Chart saved: {chart_path}")

print("\nPERMUTATION IMPORTANCE ANALYSIS COMPLETED.")


from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# --------------------------------------------------
# 1. PATHS AND CONFIGURATION
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT_DIR / "data/processed/customer_repeat_training.parquet"
V2_PATH = ROOT_DIR / "data/processed/customer_repeat_training_v2.parquet"

MODEL_DIR = ROOT_DIR / "models"
DOCS_DIR = ROOT_DIR / "docs"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
DOCS_DIR.mkdir(parents=True, exist_ok=True)

ID = "customer_unique_id"
DATE = "first_purchase_date"
TARGET = "repeat_within_90_days"

RANDOM_STATE = 42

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

THRESHOLDS = [
    0.01, 0.02, 0.03, 0.04, 0.05,
    0.075, 0.10, 0.15, 0.20, 0.30, 0.50
]


# --------------------------------------------------
# 2. LOAD AND ALIGN DATA
# --------------------------------------------------

print("Loading datasets...")

v1 = pd.read_parquet(DATA_PATH)
v2 = pd.read_parquet(V2_PATH)

# Use V2 only to obtain the chronological date and
# establish a common customer ordering.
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

assert v1[ID].is_unique
assert v1[DATE].notna().all()

print(f"Total customers: {len(v1):,}")
print(f"Overall repeat rate: {v1[TARGET].mean():.2%}")


# --------------------------------------------------
# 3. CHRONOLOGICAL TRAIN / VALIDATION / TEST SPLIT
# --------------------------------------------------

total_rows = len(v1)

train_end = int(total_rows * 0.70)
validation_end = train_end + int(total_rows * 0.15)

train_df = v1.iloc[:train_end].copy()
validation_df = v1.iloc[train_end:validation_end].copy()
test_df = v1.iloc[validation_end:].copy()

print("\nCHRONOLOGICAL SPLIT")
print("-------------------")
print(f"Training:   {len(train_df):,}")
print(f"Validation: {len(validation_df):,}")
print(f"Testing:    {len(test_df):,}")

print("\nRepeat rates:")
print(f"Training:   {train_df[TARGET].mean():.2%}")
print(f"Validation: {validation_df[TARGET].mean():.2%}")
print(f"Testing:    {test_df[TARGET].mean():.2%}")


# --------------------------------------------------
# 4. DEFINE EXPERIMENTS
# --------------------------------------------------

baseline_features = [
    column for column in v1.columns
    if column not in [ID, DATE, TARGET]
]

experiments = {
    "V1_Baseline": baseline_features,
    "V3_Financial": FINANCIAL_FEATURES,
    "V3_Financial_Context": (
        FINANCIAL_FEATURES + CONTEXT_FEATURES
    ),
}

# Verify all requested columns exist.
for experiment, features in experiments.items():
    missing = set(features) - set(v1.columns)

    if missing:
        raise ValueError(
            f"{experiment} is missing columns: {sorted(missing)}"
        )


# --------------------------------------------------
# 5. BUILD MODEL PIPELINE
# --------------------------------------------------

def build_pipeline(X_train):

    numeric_features = X_train.select_dtypes(
        include=["number", "bool"]
    ).columns.tolist()

    categorical_features = [
        column for column in X_train.columns
        if column not in numeric_features
    ]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "encoder",
            OneHotEncoder(handle_unknown="ignore")
        )
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])

    classifier = RandomForestClassifier(
        n_estimators=300,
        max_depth=10,
        min_samples_leaf=10,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    return pipeline, numeric_features, categorical_features


# --------------------------------------------------
# 6. EVALUATION FUNCTION
# --------------------------------------------------

def evaluate_experiment(name, features):

    print("\n" + "=" * 65)
    print(name)
    print("=" * 65)

    X_train = train_df[features]
    y_train = train_df[TARGET]

    X_val = validation_df[features]
    y_val = validation_df[TARGET]

    X_test = test_df[features]
    y_test = test_df[TARGET]

    model, numeric_features, categorical_features = (
        build_pipeline(X_train)
    )

    print(f"Predictors: {len(features)}")
    print(f"Numeric: {len(numeric_features)}")
    print(f"Categorical: {len(categorical_features)}")

    model.fit(X_train, y_train)

    # Select classification threshold using validation data.
    val_probabilities = model.predict_proba(X_val)[:, 1]

    best_threshold = 0.50
    best_f1 = -1

    for threshold in THRESHOLDS:

        val_predictions = (
            val_probabilities >= threshold
        ).astype(int)

        score = f1_score(
            y_val,
            val_predictions,
            zero_division=0
        )

        if score > best_f1:
            best_f1 = score
            best_threshold = threshold

    # Final test evaluation.
    test_probabilities = model.predict_proba(X_test)[:, 1]

    test_predictions = (
        test_probabilities >= best_threshold
    ).astype(int)

    roc_auc = roc_auc_score(
        y_test,
        test_probabilities
    )

    pr_auc = average_precision_score(
        y_test,
        test_probabilities
    )

    precision = precision_score(
        y_test,
        test_predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        test_predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        test_predictions,
        zero_division=0
    )

    # Top 10% customer ranking.
    top_count = max(1, int(np.ceil(len(test_probabilities) * 0.10)))

    ranked_positions = np.argsort(
        test_probabilities
    )[::-1][:top_count]

    top10_actual = y_test.iloc[ranked_positions]

    top10_precision = top10_actual.mean()
    top10_recall = (
        top10_actual.sum() / y_test.sum()
        if y_test.sum() > 0 else 0
    )

    top10_lift = (
        top10_precision / y_test.mean()
        if y_test.mean() > 0 else 0
    )

    print(f"\nSelected threshold: {best_threshold}")
    print(f"ROC-AUC: {roc_auc:.4f}")
    print(f"PR-AUC: {pr_auc:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1: {f1:.4f}")
    print(f"Top 10% precision: {top10_precision:.4f}")
    print(f"Top 10% recall: {top10_recall:.4f}")
    print(f"Top 10% lift: {top10_lift:.2f}x")

    # Save the trained model.
    model_path = MODEL_DIR / f"{name.lower()}.joblib"
    joblib.dump(model, model_path)

    return {
        "experiment": name,
        "predictor_count": len(features),
        "selected_threshold": best_threshold,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "top_10_precision": top10_precision,
        "top_10_recall": top10_recall,
        "top_10_lift": top10_lift,
        "model_path": str(model_path),
    }


# --------------------------------------------------
# 7. RUN EXPERIMENTS
# --------------------------------------------------

results = []

for experiment_name, feature_list in experiments.items():

    result = evaluate_experiment(
        experiment_name,
        feature_list
    )

    results.append(result)


# --------------------------------------------------
# 8. SAVE AND DISPLAY COMPARISON
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_path = DOCS_DIR / "model_comparison_v1_v3.csv"

results_df.to_csv(results_path, index=False)

print("\n" + "=" * 65)
print("FINAL V1 VS V3 COMPARISON")
print("=" * 65)

print(
    results_df[
        [
            "experiment",
            "predictor_count",
            "roc_auc",
            "pr_auc",
            "f1",
            "top_10_lift",
        ]
    ].to_string(index=False)
)

print(f"\nComparison saved: {results_path}")
print(f"Models saved in: {MODEL_DIR}")
print("\nV3 EXPERIMENTS COMPLETED.")


from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
)
from pathlib import Path

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# --------------------------------------------------
# 1. Paths and configuration
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    ROOT / "data" / "processed"
    / "customer_repeat_training.parquet"
)

MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "repeat_within_90_days"

# --------------------------------------------------
# 2. Load data
# --------------------------------------------------

df = pd.read_parquet(DATA_PATH)

# Use the first-purchase date for chronological splitting.
# We recreate it from the original orders if needed.
orders = pd.read_parquet(
    ROOT / "data" / "processed" / "orders_cleaned.parquet"
)

customers = pd.read_parquet(
    ROOT / "data" / "processed" / "customers.parquet"
)

orders = orders[
    orders["order_status"] == "delivered"
].merge(
    customers[["customer_id", "customer_unique_id"]],
    on="customer_id",
    how="left"
)

orders["order_purchase_timestamp"] = pd.to_datetime(
    orders["order_purchase_timestamp"]
)

first_dates = (
    orders.groupby("customer_unique_id")[
        "order_purchase_timestamp"
    ]
    .min()
    .rename("first_purchase_date")
)

df = df.merge(
    first_dates,
    on="customer_unique_id",
    how="left"
)

df = df.sort_values("first_purchase_date").reset_index(drop=True)

# --------------------------------------------------
# 3. Chronological train / validation / test split
# --------------------------------------------------

excluded = [
    TARGET,
    "customer_unique_id",
    "first_purchase_date",
]

X = df.drop(columns=excluded)
y = df[TARGET]

n = len(df)

train_end = int(n * 0.70)
validation_end = int(n * 0.85)

X_train = X.iloc[:train_end]
X_val = X.iloc[train_end:validation_end]
X_test = X.iloc[validation_end:]

y_train = y.iloc[:train_end]
y_val = y.iloc[train_end:validation_end]
y_test = y.iloc[validation_end:]

print("TRAINING DATA")
print("-------------")
print("Training:", len(X_train))
print("Validation:", len(X_val))
print("Testing:", len(X_test))

print("Training positive rate:", round(y_train.mean() * 100, 2))
print("Validation positive rate:", round(y_val.mean() * 100, 2))
print("Testing positive rate:", round(y_test.mean() * 100, 2))

# --------------------------------------------------
# 4. Identify feature types
# --------------------------------------------------

categorical_features = [
    "customer_state",
    "first_order_payment_type",
]

numeric_features = [
    col for col in X.columns
    if col not in categorical_features
]

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore")),
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features),
])

# --------------------------------------------------
# 5. Define models
# --------------------------------------------------

models = {
    "Logistic Regression": LogisticRegression(
        class_weight="balanced",
        max_iter=2000,
        random_state=42,
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        max_depth=10,
        min_samples_leaf=10,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    ),
}

# --------------------------------------------------
# 6. Train, tune threshold and evaluate
# --------------------------------------------------

results = []

for name, classifier in models.items():

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier),
    ])

    pipeline.fit(X_train, y_train)

    # Validation probabilities
    val_probabilities = pipeline.predict_proba(X_val)[:, 1]

    # Test probabilities
    test_probabilities = pipeline.predict_proba(X_test)[:, 1]

    # Select threshold using validation F1
    thresholds = [
        0.01, 0.02, 0.03, 0.04, 0.05,
        0.075, 0.10, 0.15, 0.20, 0.30, 0.50
    ]

    threshold_results = []

    for threshold in thresholds:

        val_predictions = (
            val_probabilities >= threshold
        ).astype(int)

        precision = precision_score(
            y_val, val_predictions, zero_division=0
        )

        recall = recall_score(
            y_val, val_predictions, zero_division=0
        )

        f1 = f1_score(
            y_val, val_predictions, zero_division=0
        )

        threshold_results.append({
            "threshold": threshold,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        })

    threshold_df = pd.DataFrame(threshold_results)

    best_row = threshold_df.loc[
        threshold_df["f1"].idxmax()
    ]

    best_threshold = best_row["threshold"]

    # Evaluate once on untouched test data
    test_predictions = (
        test_probabilities >= best_threshold
    ).astype(int)

    roc_auc = roc_auc_score(
        y_test, test_probabilities
    )

    pr_auc = average_precision_score(
        y_test, test_probabilities
    )

    print("\n" + "=" * 55)
    print(name)
    print("=" * 55)

    print("Selected threshold:", best_threshold)

    print("\nValidation performance:")
    print("Precision:", round(best_row["precision"], 4))
    print("Recall:", round(best_row["recall"], 4))
    print("F1:", round(best_row["f1"], 4))

    print("\nTest performance:")
    print("ROC-AUC:", round(roc_auc, 4))
    print("PR-AUC:", round(pr_auc, 4))

        # --------------------------------------------------
    # Business targeting: lift and gains analysis
    # --------------------------------------------------

    if name == "Random Forest":

        ranked_indices = sorted(
            range(len(test_probabilities)),
            key=lambda i: test_probabilities[i],
            reverse=True
        )

        test_prevalence = y_test.mean()

        print("\nCUSTOMER TARGETING ANALYSIS")
        print("---------------------------")
        print(
            "Overall test repeat rate:",
            round(test_prevalence * 100, 2), "%"
        )

        for share in [0.05, 0.10, 0.20]:

            top_n = max(
                1,
                int(len(ranked_indices) * share)
            )

            top_indices = ranked_indices[:top_n]

            actual_repeats = int(
                y_test.iloc[top_indices].sum()
            )

            precision = actual_repeats / top_n

            recall = actual_repeats / int(y_test.sum())

            lift = precision / test_prevalence

            print(f"\nTop {int(share * 100)}% of customers")
            print("Customers selected:", top_n)
            print("Actual repeat customers:", actual_repeats)
            print("Precision:", round(precision * 100, 2), "%")
            print("Recall:", round(recall * 100, 2), "%")
            print("Lift:", round(lift, 2), "x")

    print("\nTest classification report:")
    print(classification_report(
        y_test,
        test_predictions,
        zero_division=0,
    ))

    print("Test confusion matrix:")
    print(confusion_matrix(
        y_test,
        test_predictions
    ))

    results.append({
        "model": name,
        "threshold": best_threshold,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "validation_f1": best_row["f1"],
    })

    joblib.dump(
        pipeline,
        MODEL_DIR / (
            name.lower().replace(" ", "_")
            + ".joblib"
        ),
    )

# --------------------------------------------------
# 7. Compare models
# --------------------------------------------------

results_df = pd.DataFrame(results)

print("\nMODEL COMPARISON")
print("----------------")
print(results_df.to_string(index=False))

results_df.to_csv(
    ROOT / "docs" / "model_comparison.csv",
    index=False,
)

print("\nModels saved in:", MODEL_DIR)

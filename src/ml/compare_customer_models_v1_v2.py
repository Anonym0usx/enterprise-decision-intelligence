
from pathlib import Path

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ==================================================
# 1. PATHS
# ==================================================

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "repeat_within_90_days"
ID = "customer_unique_id"
DATE = "first_purchase_date"


# ==================================================
# 2. LOAD DATASETS
# ==================================================

v1 = pd.read_parquet(
    DATA / "customer_repeat_training.parquet"
)

v2 = pd.read_parquet(
    DATA / "customer_repeat_training_v2.parquet"
)

print("DATASET VALIDATION")
print("------------------")
print("V1 customers:", len(v1))
print("V2 customers:", len(v2))

# Check customer populations
assert set(v1[ID]) == set(v2[ID]), (
    "V1 and V2 customer populations do not match."
)

# Check target labels
target_check = v1[[ID, TARGET]].merge(
    v2[[ID, TARGET]],
    on=ID,
    suffixes=("_v1", "_v2"),
)

assert (
    target_check[f"{TARGET}_v1"]
    == target_check[f"{TARGET}_v2"]
).all(), "V1 and V2 target labels do not match."

print("Customer populations match.")
print("Target labels match.")

# Use V2 dates as the common chronological reference
dates = v2[[ID, DATE]].copy()

v1 = v1.merge(dates, on=ID, how="inner")

v1 = v1.sort_values(DATE).reset_index(drop=True)
v2 = v2.sort_values(DATE).reset_index(drop=True)

# Align V1 to the exact customer order in V2.
# This avoids differences caused by sorting records with identical timestamps.

common_order = v2[ID].tolist()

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

print("Customer records aligned successfully.")


# ==================================================
# 3. COMMON CHRONOLOGICAL SPLIT
# ==================================================

n = len(v2)

train_end = int(n * 0.70)
validation_end = int(n * 0.85)

print("\nCHRONOLOGICAL SPLIT")
print("-------------------")
print("Training:", train_end)
print("Validation:", validation_end - train_end)
print("Testing:", n - validation_end)


# ==================================================
# 4. MODEL CONFIGURATION
# ==================================================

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

thresholds = [
    0.01, 0.02, 0.03, 0.04, 0.05,
    0.075, 0.10, 0.15, 0.20, 0.30, 0.50,
]


# ==================================================
# 5. TRAIN AND EVALUATE FUNCTION
# ==================================================

def evaluate_dataset(dataset, version):

    X = dataset.drop(
        columns=[ID, DATE, TARGET]
    )

    y = dataset[TARGET]

    X_train = X.iloc[:train_end]
    X_val = X.iloc[train_end:validation_end]
    X_test = X.iloc[validation_end:]

    y_train = y.iloc[:train_end]
    y_val = y.iloc[train_end:validation_end]
    y_test = y.iloc[validation_end:]

    categorical_features = X.select_dtypes(
        include=["object", "category", "string"]
    ).columns.tolist()

    numeric_features = [
        col for col in X.columns
        if col not in categorical_features
    ]

    preprocessor = ColumnTransformer([
        (
            "numeric",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]),
            numeric_features,
        ),
        (
            "categorical",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore")),
            ]),
            categorical_features,
        ),
    ])

    print(f"\n{'=' * 60}")
    print(f"DATASET {version}")
    print(f"{'=' * 60}")
    print("Predictor count:", len(X.columns))
    print("Categorical predictors:", len(categorical_features))
    print("Numeric predictors:", len(numeric_features))
    print("Test repeat rate:", round(y_test.mean() * 100, 2), "%")

    results = []

    for model_name, classifier in models.items():

        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ])

        pipeline.fit(X_train, y_train)

        val_probabilities = pipeline.predict_proba(X_val)[:, 1]
        test_probabilities = pipeline.predict_proba(X_test)[:, 1]

        # Select threshold on validation data only
        threshold_scores = []

        for threshold in thresholds:

            val_predictions = (
                val_probabilities >= threshold
            ).astype(int)

            threshold_scores.append({
                "threshold": threshold,
                "f1": f1_score(
                    y_val,
                    val_predictions,
                    zero_division=0,
                ),
            })

        threshold_df = pd.DataFrame(threshold_scores)

        best = threshold_df.loc[
            threshold_df["f1"].idxmax()
        ]

        best_threshold = float(best["threshold"])

        test_predictions = (
            test_probabilities >= best_threshold
        ).astype(int)

        precision = precision_score(
            y_test,
            test_predictions,
            zero_division=0,
        )

        recall = recall_score(
            y_test,
            test_predictions,
            zero_division=0,
        )

        f1 = f1_score(
            y_test,
            test_predictions,
            zero_division=0,
        )

        roc_auc = roc_auc_score(
            y_test,
            test_probabilities,
        )

        pr_auc = average_precision_score(
            y_test,
            test_probabilities,
        )

        # Top 10% customer targeting analysis
        top_n = max(1, int(len(test_probabilities) * 0.10))

        ranked_positions = (
            pd.Series(test_probabilities)
            .sort_values(ascending=False)
            .index[:top_n]
        )

        top_repeats = int(
            y_test.iloc[ranked_positions].sum()
        )

        top_precision = top_repeats / top_n
        top_recall = top_repeats / int(y_test.sum())
        lift = top_precision / y_test.mean()

        print(f"\n{model_name}")
        print("-" * 40)
        print("Selected threshold:", best_threshold)
        print("ROC-AUC:", round(roc_auc, 4))
        print("PR-AUC:", round(pr_auc, 4))
        print("Precision:", round(precision, 4))
        print("Recall:", round(recall, 4))
        print("F1:", round(f1, 4))
        print("Top 10% precision:", round(top_precision, 4))
        print("Top 10% recall:", round(top_recall, 4))
        print("Top 10% lift:", round(lift, 2), "x")

        results.append({
            "dataset": version,
            "model": model_name,
            "predictors": len(X.columns),
            "threshold": best_threshold,
            "roc_auc": roc_auc,
            "pr_auc": pr_auc,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "top_10_precision": top_precision,
            "top_10_recall": top_recall,
            "top_10_lift": lift,
        })

        joblib.dump(
            pipeline,
            MODEL_DIR / (
                f"{version.lower()}_"
                f"{model_name.lower().replace(' ', '_')}.joblib"
            ),
        )

    return results


# ==================================================
# 6. RUN V1 AND V2
# ==================================================

all_results = []

all_results.extend(
    evaluate_dataset(v1, "V1")
)

all_results.extend(
    evaluate_dataset(v2, "V2")
)


# ==================================================
# 7. SAVE COMPARISON
# ==================================================

comparison = pd.DataFrame(all_results)

output = ROOT / "docs" / "model_comparison_v1_v2.csv"

output.parent.mkdir(parents=True, exist_ok=True)

comparison.to_csv(output, index=False)

print("\nFINAL V1 VS V2 COMPARISON")
print("=========================")

print(
    comparison[
        [
            "dataset",
            "model",
            "roc_auc",
            "pr_auc",
            "f1",
            "top_10_lift",
        ]
    ].to_string(index=False)
)

print("\nComparison saved to:", output)
print("Models saved in:", MODEL_DIR)

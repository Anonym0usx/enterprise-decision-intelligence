
from pathlib import Path

import joblib
import pandas as pd
import matplotlib.pyplot as plt


# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = ROOT_DIR / "models" / "v1_random_forest.joblib"
OUTPUT_DIR = ROOT_DIR / "docs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. LOAD MODEL
# --------------------------------------------------

print("Loading V1 Random Forest model...")

pipeline = joblib.load(MODEL_PATH)

# The final step in the pipeline should be the classifier.
classifier = pipeline.steps[-1][1]

if not hasattr(classifier, "feature_importances_"):
    raise ValueError(
        "The final pipeline step does not expose feature_importances_."
    )

importances = classifier.feature_importances_


# --------------------------------------------------
# 3. EXTRACT FEATURE NAMES
# --------------------------------------------------

# Get the fitted preprocessing step.
preprocessor = pipeline[:-1]

try:
    feature_names = preprocessor.get_feature_names_out()
except Exception as exc:
    raise RuntimeError(
        "Could not extract transformed feature names. "
        "Check the preprocessing pipeline."
    ) from exc

if len(feature_names) != len(importances):
    raise ValueError(
        f"Feature count mismatch: {len(feature_names)} names "
        f"but {len(importances)} importance values."
    )


# --------------------------------------------------
# 4. CREATE FEATURE IMPORTANCE TABLE
# --------------------------------------------------

importance_df = pd.DataFrame({
    "feature": feature_names,
    "importance": importances
})

# Remove preprocessing prefixes for readability.
importance_df["feature"] = (
    importance_df["feature"]
    .str.replace("num__", "", regex=False)
    .str.replace("cat__", "", regex=False)
)

importance_df = importance_df.sort_values(
    "importance",
    ascending=False
).reset_index(drop=True)

importance_df["importance_percentage"] = (
    importance_df["importance"] * 100
).round(2)


# --------------------------------------------------
# 5. DISPLAY TOP 20
# --------------------------------------------------

print("\nTOP 20 FEATURE IMPORTANCES")
print("=" * 65)

print(
    importance_df.head(20).to_string(
        index=False,
        formatters={
            "importance": "{:.5f}".format,
            "importance_percentage": "{:.2f}%".format
        }
    )
)


# --------------------------------------------------
# 6. SAVE CSV
# --------------------------------------------------

csv_path = OUTPUT_DIR / "feature_importance_v1.csv"

importance_df.to_csv(csv_path, index=False)

print(f"\nFeature importance CSV saved: {csv_path}")


# --------------------------------------------------
# 7. CREATE VISUALISATION
# --------------------------------------------------

top_features = importance_df.head(20).sort_values(
    "importance",
    ascending=True
)

plt.figure(figsize=(11, 8))

plt.barh(
    top_features["feature"],
    top_features["importance"] * 100
)

plt.xlabel("Feature Importance (%)")
plt.ylabel("Feature")
plt.title("V1 Random Forest - Top 20 Feature Importances")

plt.tight_layout()

chart_path = OUTPUT_DIR / "feature_importance_v1.png"

plt.savefig(chart_path, dpi=300, bbox_inches="tight")
plt.close()

print(f"Feature importance chart saved: {chart_path}")

print("\nFEATURE IMPORTANCE ANALYSIS COMPLETED.")

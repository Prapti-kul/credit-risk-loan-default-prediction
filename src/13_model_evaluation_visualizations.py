
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    roc_curve,
    precision_recall_curve,
    confusion_matrix
)

print("\n========== STEP 21: MODEL EVALUATION VISUALIZATIONS ==========")

# --------------------------------------------------
# 1. Load test dataset
# --------------------------------------------------

test_df = pd.read_csv("data/processed/test.csv")

y_test = test_df["loan_status"]

X_test_with_grade = test_df.drop(columns=["loan_status"])
X_test_without_grade = test_df.drop(
    columns=["loan_status", "loan_grade"]
)

# --------------------------------------------------
# 2. Load saved models and preprocessors
# --------------------------------------------------

logistic_model = joblib.load("models/logistic_regression.joblib")
rf_model = joblib.load("models/random_forest.joblib")
final_model = joblib.load("models/random_forest_without_grade.joblib")

preprocessor = joblib.load("models/preprocessor.joblib")
preprocessor_without_grade = joblib.load(
    "models/preprocessor_without_grade.joblib"
)

# --------------------------------------------------
# 3. Transform test data
# --------------------------------------------------

X_test_processed = preprocessor.transform(X_test_with_grade)

X_test_without_grade_processed = (
    preprocessor_without_grade.transform(X_test_without_grade)
)

# --------------------------------------------------
# 4. Generate prediction probabilities
# --------------------------------------------------

models = {
    "Logistic Regression": (
        logistic_model,
        X_test_processed
    ),
    "Random Forest (With Grade)": (
        rf_model,
        X_test_processed
    ),
    "Random Forest (Without Grade)": (
        final_model,
        X_test_without_grade_processed
    )
}

results = {}
comparison = []

for name, (model, X_data) in models.items():

    probabilities = model.predict_proba(X_data)[:, 1]
    predictions = (probabilities >= 0.50).astype(int)

    results[name] = {
        "probabilities": probabilities,
        "predictions": predictions
    }

    comparison.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1 Score": f1_score(
            y_test, predictions, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(y_test, probabilities),
        "Average Precision": average_precision_score(
            y_test, probabilities
        )
    })

comparison_df = pd.DataFrame(comparison)

print("\n========== MODEL COMPARISON ==========")
print(comparison_df.round(4).to_string(index=False))

comparison_df.to_csv(
    "reports/model_comparison.csv",
    index=False
)

# --------------------------------------------------
# 5. ROC Curve
# --------------------------------------------------

plt.figure(figsize=(9, 6))

for name, result in results.items():

    fpr, tpr, thresholds = roc_curve(
        y_test,
        result["probabilities"]
    )

    auc = roc_auc_score(
        y_test,
        result["probabilities"]
    )

    plt.plot(
        fpr,
        tpr,
        label=f"{name} (AUC = {auc:.3f})"
    )

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Model Comparison")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "reports/figures/13_roc_curve.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# --------------------------------------------------
# 6. Precision-Recall Curve
# --------------------------------------------------

plt.figure(figsize=(9, 6))

for name, result in results.items():

    precision_values, recall_values, thresholds = (
        precision_recall_curve(
            y_test,
            result["probabilities"]
        )
    )

    ap = average_precision_score(
        y_test,
        result["probabilities"]
    )

    plt.plot(
        recall_values,
        precision_values,
        label=f"{name} (AP = {ap:.3f})"
    )

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve - Model Comparison")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "reports/figures/14_precision_recall_curve.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# --------------------------------------------------
# 7. Final Model Confusion Matrix
# --------------------------------------------------

final_predictions = results[
    "Random Forest (Without Grade)"
]["predictions"]

cm = confusion_matrix(
    y_test,
    final_predictions
)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["No Default", "Default"],
    yticklabels=["No Default", "Default"]
)

plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.title("Final Random Forest - Confusion Matrix (Threshold 0.50)")

plt.tight_layout()

plt.savefig(
    "reports/figures/15_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# --------------------------------------------------
# 8. Model Metrics Comparison Chart
# --------------------------------------------------

metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1 Score",
    "ROC-AUC"
]

comparison_plot = comparison_df.set_index("Model")[metrics]

comparison_plot.plot(
    kind="bar",
    figsize=(12, 6)
)

plt.title("Model Performance Comparison")
plt.ylabel("Score")
plt.ylim(0, 1)
plt.xticks(rotation=15, ha="right")
plt.legend(loc="lower right")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    "reports/figures/16_model_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\n========== GENERATED FILES ==========")
print("reports/model_comparison.csv")
print("reports/figures/13_roc_curve.png")
print("reports/figures/14_precision_recall_curve.png")
print("reports/figures/15_confusion_matrix.png")
print("reports/figures/16_model_comparison.png")

print("\n========== STEP 21 COMPLETED ==========")


import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

print("\n========== FINAL HOLDOUT EVALUATION ==========")

# 1. Load untouched test dataset
test_df = pd.read_csv("data/processed/test.csv")

X_test = test_df.drop(
    columns=["loan_status", "loan_grade"]
)
y_test = test_df["loan_status"]

# 2. Load saved model and preprocessor
model = joblib.load(
    "models/random_forest_without_grade.joblib"
)

preprocessor = joblib.load(
    "models/preprocessor_without_grade.joblib"
)

# 3. Transform test data
X_test_processed = preprocessor.transform(X_test)

# 4. Generate default probabilities
y_probability = model.predict_proba(
    X_test_processed
)[:, 1]

print("\nTest records:", len(X_test))
print("ROC-AUC:", round(
    roc_auc_score(y_test, y_probability), 4
))

# 5. Evaluate selected thresholds
results = []

for threshold in [0.50, 0.55]:

    y_pred = (y_probability >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test, y_pred, labels=[0, 1]
    ).ravel()

    results.append({
        "Threshold": threshold,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(
            y_test, y_pred, zero_division=0
        ),
        "Recall": recall_score(
            y_test, y_pred, zero_division=0
        ),
        "F1 Score": f1_score(
            y_test, y_pred, zero_division=0
        ),
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp
    })

    print(f"\n========== THRESHOLD {threshold:.2f} ==========")
    print(classification_report(
        y_test, y_pred, zero_division=0
    ))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

# 6. Display and save comparison
results_df = pd.DataFrame(results)

print("\n========== FINAL COMPARISON ==========")
print(results_df.round(4).to_string(index=False))

results_df.to_csv(
    "reports/final_model_comparison.csv",
    index=False
)

print("\nResults saved to reports/final_model_comparison.csv")
print("\n========== STEP 19 COMPLETED ==========")

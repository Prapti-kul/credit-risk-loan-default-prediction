
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

print("\n========== INTEREST RATE SENSITIVITY EXPERIMENT ==========")

# 1. Load training data only
train_df = pd.read_csv("data/processed/train.csv")

X = train_df.drop(columns=["loan_status", "loan_grade"])
y = train_df["loan_status"]

# 2. Create internal training and validation sets
X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Validation records:", len(X_val))

# 3. Define both feature scenarios
feature_scenarios = {
    "Model A - With Interest Rate": [],
    "Model B - Without Interest Rate": ["loan_int_rate"]
}

results = []

# 4. Train and evaluate each model
for model_name, columns_to_remove in feature_scenarios.items():

    print(f"\n========== {model_name} ==========")

    X_train_model = X_train.drop(columns=columns_to_remove)
    X_val_model = X_val.drop(columns=columns_to_remove)

    numerical_features = X_train_model.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_features = X_train_model.select_dtypes(
        include=["object", "str", "category"]
    ).columns.tolist()

    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("num", numerical_pipeline, numerical_features),
        ("cat", categorical_pipeline, categorical_features)
    ])

    # Fit preprocessing only on internal training data
    X_train_processed = preprocessor.fit_transform(X_train_model)
    X_val_processed = preprocessor.transform(X_val_model)

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=15,
        min_samples_split=10,
        min_samples_leaf=4,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train_processed, y_train)

    # Evaluate at the same 0.50 threshold
    probabilities = model.predict_proba(X_val_processed)[:, 1]
    predictions = (probabilities >= 0.50).astype(int)

    metrics = {
        "Model": model_name,
        "Accuracy": accuracy_score(y_val, predictions),
        "Precision": precision_score(
            y_val, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_val, predictions, zero_division=0
        ),
        "F1 Score": f1_score(
            y_val, predictions, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(y_val, probabilities),
        "Average Precision": average_precision_score(
            y_val, probabilities
        )
    }

    results.append(metrics)

    print("\nMetrics:")
    for metric, value in metrics.items():
        if metric != "Model":
            print(f"{metric}: {value:.4f}")

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_val, predictions))

# 5. Compare both models
comparison = pd.DataFrame(results)

print("\n========== FINAL COMPARISON ==========")
print(comparison.to_string(index=False))

# 6. Save comparison report
comparison.to_csv(
    "reports/interest_rate_sensitivity.csv",
    index=False
)

print("\nComparison saved to:")
print("reports/interest_rate_sensitivity.csv")

print("\n========== EXPERIMENT COMPLETED ==========")

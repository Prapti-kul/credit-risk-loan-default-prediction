
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

print("\n========== RANDOM FOREST ==========")

# 1. Load datasets
train_df = pd.read_csv("data/processed/train.csv")
test_df = pd.read_csv("data/processed/test.csv")

X_train = train_df.drop(columns=["loan_status"])
y_train = train_df["loan_status"]

X_test = test_df.drop(columns=["loan_status"])
y_test = test_df["loan_status"]

# 2. Load preprocessing pipeline
preprocessor = joblib.load("models/preprocessor.joblib")

# 3. Transform datasets
X_train_processed = preprocessor.transform(X_train)
X_test_processed = preprocessor.transform(X_test)

print("\nTraining data shape:", X_train_processed.shape)
print("Testing data shape:", X_test_processed.shape)

# 4. Create Random Forest model
model = RandomForestClassifier(
    n_estimators=300,
    max_depth=15,
    min_samples_split=10,
    min_samples_leaf=4,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

# 5. Train model
print("\nTraining Random Forest model...")

model.fit(X_train_processed, y_train)

print("Model training completed!")

# 6. Make predictions
y_pred = model.predict(X_test_processed)
y_probability = model.predict_proba(X_test_processed)[:, 1]

# 7. Evaluate model
print("\n========== MODEL EVALUATION ==========")

print("Accuracy:", round(accuracy_score(y_test, y_pred), 4))
print("Precision:", round(precision_score(y_test, y_pred), 4))
print("Recall:", round(recall_score(y_test, y_pred), 4))
print("F1 Score:", round(f1_score(y_test, y_pred), 4))
print("ROC-AUC:", round(roc_auc_score(y_test, y_probability), 4))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# 8. Save model
joblib.dump(model, "models/random_forest.joblib")

print("\nModel saved successfully!")
print("Location: models/random_forest.joblib")

print("\n========== STEP 15 COMPLETED ==========")
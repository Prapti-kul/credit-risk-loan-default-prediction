
import pandas as pd
import joblib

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
    roc_auc_score
)

print("\n========== LEAKAGE INVESTIGATION ==========")

# 1. Load datasets
train_df = pd.read_csv("data/processed/train.csv")
test_df = pd.read_csv("data/processed/test.csv")

X_train = train_df.drop(columns=["loan_status", "loan_grade"])
y_train = train_df["loan_status"]

X_test = test_df.drop(columns=["loan_status", "loan_grade"])
y_test = test_df["loan_status"]

print("\nRemoved feature: loan_grade")
print("Remaining training features:", X_train.shape[1])

# 2. Identify numerical and categorical features
numerical_features = X_train.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = X_train.select_dtypes(
    include=["object", "str", "category"]
).columns.tolist()

print("\nNumerical features:", numerical_features)
print("\nCategorical features:", categorical_features)

# 3. Create numerical preprocessing
numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

# 4. Create categorical preprocessing
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# 5. Combine preprocessing
preprocessor = ColumnTransformer([
    ("num", numerical_pipeline, numerical_features),
    ("cat", categorical_pipeline, categorical_features)
])

# 6. Fit preprocessing on training data only
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

print("\nProcessed training shape:", X_train_processed.shape)
print("Processed testing shape:", X_test_processed.shape)

# 7. Train Random Forest
model = RandomForestClassifier(
    n_estimators=300,
    max_depth=15,
    min_samples_split=10,
    min_samples_leaf=4,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

print("\nTraining model without loan_grade...")
model.fit(X_train_processed, y_train)

# 8. Evaluate
y_pred = model.predict(X_test_processed)
y_probability = model.predict_proba(X_test_processed)[:, 1]

print("\n========== MODEL RESULTS WITHOUT LOAN_GRADE ==========")

results = {
    "Accuracy": accuracy_score(y_test, y_pred),
    "Precision": precision_score(y_test, y_pred),
    "Recall": recall_score(y_test, y_pred),
    "F1 Score": f1_score(y_test, y_pred),
    "ROC-AUC": roc_auc_score(y_test, y_probability)
}

for metric, value in results.items():
    print(f"{metric}: {value:.4f}")

# 9. Save model and preprocessor separately
joblib.dump(model, "models/random_forest_without_grade.joblib")
joblib.dump(preprocessor, "models/preprocessor_without_grade.joblib")

print("\nModel and preprocessor saved successfully!")
print("\n========== STEP 17 COMPLETED ==========")

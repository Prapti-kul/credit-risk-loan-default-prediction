
import os
import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ==========================================
# 1. LOAD TRAINING AND TESTING DATA
# ==========================================

TRAIN_PATH = "data/processed/train.csv"
TEST_PATH = "data/processed/test.csv"

train_df = pd.read_csv(TRAIN_PATH)
test_df = pd.read_csv(TEST_PATH)

print("\n========== PREPROCESSING PIPELINE ==========")

# Separate input features and target variable
X_train = train_df.drop(columns=["loan_status"])
y_train = train_df["loan_status"]

X_test = test_df.drop(columns=["loan_status"])
y_test = test_df["loan_status"]


# ==========================================
# 2. IDENTIFY NUMERICAL AND CATEGORICAL FEATURES
# ==========================================

numeric_features = X_train.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = X_train.select_dtypes(
    include=["object", "str", "category"]
).columns.tolist()

print("\nNumerical features:")
print(numeric_features)

print("\nCategorical features:")
print(categorical_features)


# ==========================================
# 3. CREATE NUMERICAL PREPROCESSING PIPELINE
# ==========================================

numeric_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]
)


# ==========================================
# 4. CREATE CATEGORICAL PREPROCESSING PIPELINE
# ==========================================

categorical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]
)


# ==========================================
# 5. COMBINE BOTH PIPELINES
# ==========================================

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_pipeline, numeric_features),
        ("cat", categorical_pipeline, categorical_features)
    ]
)


# ==========================================
# 6. FIT ON TRAINING DATA ONLY
# ==========================================

print("\nFitting preprocessing pipeline on training data...")

X_train_processed = preprocessor.fit_transform(X_train)

print("Training data preprocessing completed!")

# Transform testing data without fitting again
X_test_processed = preprocessor.transform(X_test)

print("Testing data preprocessing completed!")


# ==========================================
# 7. DISPLAY RESULTS
# ==========================================

print("\n========== PREPROCESSING RESULTS ==========")

print("Original training shape:", X_train.shape)
print("Original testing shape:", X_test.shape)

print("Processed training shape:", X_train_processed.shape)
print("Processed testing shape:", X_test_processed.shape)

print("\nTraining target shape:", y_train.shape)
print("Testing target shape:", y_test.shape)


# ==========================================
# 8. SAVE PREPROCESSING PIPELINE
# ==========================================

os.makedirs("models", exist_ok=True)

joblib.dump(
    preprocessor,
    "models/preprocessor.joblib"
)

print("\nPreprocessing pipeline saved successfully!")
print("Location: models/preprocessor.joblib")

print("\n========== STEP 13 COMPLETED ==========")


import pandas as pd

from sklearn.model_selection import train_test_split

# Load cleaned dataset
DATA_PATH = "data/processed/credit_risk_cleaned.csv"

df = pd.read_csv(DATA_PATH)

print("\n========== TRAIN TEST SPLIT ==========")

# Separate features and target
X = df.drop(columns=["loan_status"])
y = df["loan_status"]

# Stratified split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Display results
print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

print("\nTraining target distribution:")
print(y_train.value_counts())

print("\nTesting target distribution:")
print(y_test.value_counts())

print("\nTraining default percentage:")
print(round(y_train.mean() * 100, 2), "%")

print("\nTesting default percentage:")
print(round(y_test.mean() * 100, 2), "%")

# Save separate datasets
X_train.assign(loan_status=y_train).to_csv(
    "data/processed/train.csv",
    index=False
)

X_test.assign(loan_status=y_test).to_csv(
    "data/processed/test.csv",
    index=False
)

print("\nTraining and testing datasets saved successfully!")


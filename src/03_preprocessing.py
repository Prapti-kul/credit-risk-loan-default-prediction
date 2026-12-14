
import os
import pandas as pd

# -----------------------------------------
# 1. CONFIGURATION
# -----------------------------------------

INPUT_PATH = "data/processed/credit_risk_from_mysql.csv"
OUTPUT_PATH = "data/processed/credit_risk_cleaned.csv"

os.makedirs("data/processed", exist_ok=True)

# -----------------------------------------
# 2. LOAD ORIGINAL DATA
# -----------------------------------------

df = pd.read_csv(INPUT_PATH)

print("\n========== DATA PREPROCESSING ==========")

print("Original records:", len(df))

# -----------------------------------------
# 3. REMOVE EXACT DUPLICATES
# -----------------------------------------

duplicate_count = df.duplicated().sum()

df = df.drop_duplicates().copy()

print("\nExact duplicate records removed:", duplicate_count)
print("Records after duplicate removal:", len(df))

# -----------------------------------------
# 4. HANDLE INVALID AGE VALUES
# -----------------------------------------

invalid_age = df["person_age"] >= 100

print("\nInvalid age records:", invalid_age.sum())

df.loc[invalid_age, "person_age"] = float("nan")

# -----------------------------------------
# 5. HANDLE INVALID EMPLOYMENT LENGTH
# -----------------------------------------

invalid_employment = (
    (df["person_emp_length"] < 0) |
    (df["person_emp_length"] > df["person_age"])
)

print(
    "Invalid employment-length records:",
    invalid_employment.sum()
)

df.loc[
    invalid_employment,
    "person_emp_length"
] = float("nan")

# -----------------------------------------
# 6. CHECK MISSING VALUES
# -----------------------------------------

print("\nMissing values after cleaning:")

print(
    df.isnull().sum()[
        df.isnull().sum() > 0
    ]
)

# -----------------------------------------
# 7. VERIFY TARGET VARIABLE
# -----------------------------------------

print("\nLoan status distribution:")

print(df["loan_status"].value_counts())

# -----------------------------------------
# 8. SAVE CLEANED DATASET
# -----------------------------------------

df.to_csv(OUTPUT_PATH, index=False)

print("\n========== PREPROCESSING SUMMARY ==========")

print("Final records:", len(df))
print("Final columns:", len(df.columns))

print("\nCleaned dataset saved to:")
print(OUTPUT_PATH)

print("\nPreprocessing completed successfully!")

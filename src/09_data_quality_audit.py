
import pandas as pd
import numpy as np

# Load dataset
DATA_PATH = "data/processed/credit_risk_from_mysql.csv"

df = pd.read_csv(DATA_PATH)

print("\n========== DATA QUALITY AUDIT ==========\n")

# 1. Numerical summary
print("NUMERICAL FEATURE SUMMARY")

columns = [
    "person_age",
    "person_income",
    "person_emp_length",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_cred_hist_length"
]

print(
    df[columns].describe(
        percentiles=[0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99]
    ).T
)

# 2. Investigate unusual ages
print("\n========== AGE INVESTIGATION ==========")

age_outliers = df[df["person_age"] >= 100]

print("Records with age >= 100:", len(age_outliers))
print(age_outliers[
    ["person_age", "person_income", "loan_status"]
].to_string(index=False))

# 3. Investigate unusual employment lengths
print("\n========== EMPLOYMENT LENGTH INVESTIGATION ==========")

employment_outliers = df[df["person_emp_length"] > 50]

print("Records with employment length > 50:",
      len(employment_outliers))

print(employment_outliers[
    ["person_age", "person_emp_length", "loan_status"]
].to_string(index=False))

# 4. Investigate unusually high incomes
print("\n========== INCOME INVESTIGATION ==========")

income_outliers = df[df["person_income"] > 1_000_000]

print("Records with income > 1,000,000:",
      len(income_outliers))

print(income_outliers[
    ["person_age", "person_income", "loan_status"]
].to_string(index=False))

# 5. Missing values by target class
print("\n========== MISSING VALUES BY LOAN STATUS ==========")

for column in ["loan_int_rate", "person_emp_length"]:
    print(f"\n{column}")

    print(
        df.groupby("loan_status")[column]
        .apply(lambda x: x.isnull().mean() * 100)
        .round(2)
    )

# 6. Duplicate investigation
print("\n========== DUPLICATE INVESTIGATION ==========")

print("Exact duplicate rows:", df.duplicated().sum())

print("\n========== AUDIT COMPLETED ==========")

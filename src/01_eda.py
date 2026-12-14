
import os
import warnings

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore", category=FutureWarning)

# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

DATA_PATH = "data/processed/credit_risk_from_mysql.csv"
FIGURE_DIR = "reports/figures"

os.makedirs(FIGURE_DIR, exist_ok=True)

sns.set_theme(style="whitegrid")


# --------------------------------------------------
# 2. LOAD DATASET
# --------------------------------------------------

print("\n========== CREDIT RISK DATASET EDA ==========\n")

df = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully!")

print("Number of rows:", df.shape[0])
print("Number of columns:", df.shape[1])


# --------------------------------------------------
# 3. DATASET INFORMATION
# --------------------------------------------------

print("\n========== DATASET INFORMATION ==========\n")

print(df.info())

print("\nFirst 5 records:")
print(df.head())

print("\nStatistical summary:")
print(df.describe(include="all").T)


# --------------------------------------------------
# 4. MISSING VALUE ANALYSIS
# --------------------------------------------------

print("\n========== MISSING VALUE ANALYSIS ==========\n")

missing = pd.DataFrame({
    "Missing_Count": df.isnull().sum(),
    "Missing_Percentage": (
        df.isnull().mean() * 100
    ).round(2)
})

missing = missing.sort_values(
    by="Missing_Percentage",
    ascending=False
)

print(missing)

missing_plot = missing[
    missing["Missing_Count"] > 0
]

if not missing_plot.empty:
    plt.figure(figsize=(9, 5))

    sns.barplot(
        x=missing_plot.index,
        y=missing_plot["Missing_Percentage"]
    )

    plt.title("Missing Values by Column")
    plt.xlabel("Columns")
    plt.ylabel("Missing Values (%)")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()

    plt.savefig(
        f"{FIGURE_DIR}/01_missing_values.png",
        dpi=300
    )
    plt.close()


# --------------------------------------------------
# 5. DUPLICATE ANALYSIS
# --------------------------------------------------

print("\n========== DUPLICATE ANALYSIS ==========\n")

duplicate_count = df.duplicated().sum()

print("Duplicate records:", duplicate_count)


# --------------------------------------------------
# 6. TARGET VARIABLE DISTRIBUTION
# --------------------------------------------------

print("\n========== LOAN STATUS DISTRIBUTION ==========\n")

print(df["loan_status"].value_counts())

print(
    "\nDefault percentage:",
    round(df["loan_status"].mean() * 100, 2),
    "%"
)

plt.figure(figsize=(7, 5))

sns.countplot(
    data=df,
    x="loan_status"
)

plt.title("Loan Default Distribution")
plt.xlabel("Loan Status (0 = No Default, 1 = Default)")
plt.ylabel("Number of Borrowers")

plt.tight_layout()
plt.savefig(
    f"{FIGURE_DIR}/02_loan_status_distribution.png",
    dpi=300
)
plt.close()


# --------------------------------------------------
# 7. AGE DISTRIBUTION
# --------------------------------------------------

plt.figure(figsize=(9, 5))

sns.histplot(
    data=df,
    x="person_age",
    bins=40,
    kde=True
)

plt.title("Customer Age Distribution")
plt.xlabel("Age")
plt.ylabel("Frequency")

plt.tight_layout()
plt.savefig(
    f"{FIGURE_DIR}/03_age_distribution.png",
    dpi=300
)
plt.close()


# --------------------------------------------------
# 8. ANNUAL INCOME DISTRIBUTION
# --------------------------------------------------

plt.figure(figsize=(9, 5))

sns.histplot(
    data=df,
    x="person_income",
    bins=50,
    kde=True
)

plt.title("Annual Income Distribution")
plt.xlabel("Annual Income (Dataset Units)")
plt.ylabel("Frequency")

plt.tight_layout()
plt.savefig(
    f"{FIGURE_DIR}/04_income_distribution.png",
    dpi=300
)
plt.close()


# --------------------------------------------------
# 9. LOAN AMOUNT DISTRIBUTION
# --------------------------------------------------

plt.figure(figsize=(9, 5))

sns.histplot(
    data=df,
    x="loan_amnt",
    bins=40,
    kde=True
)

plt.title("Loan Amount Distribution")
plt.xlabel("Loan Amount (Dataset Units)")
plt.ylabel("Frequency")

plt.tight_layout()
plt.savefig(
    f"{FIGURE_DIR}/05_loan_amount_distribution.png",
    dpi=300
)
plt.close()


# --------------------------------------------------
# 10. INTEREST RATE DISTRIBUTION
# --------------------------------------------------

plt.figure(figsize=(9, 5))

sns.histplot(
    data=df,
    x="loan_int_rate",
    bins=40,
    kde=True
)

plt.title("Loan Interest Rate Distribution")
plt.xlabel("Interest Rate (%)")
plt.ylabel("Frequency")

plt.tight_layout()
plt.savefig(
    f"{FIGURE_DIR}/06_interest_rate_distribution.png",
    dpi=300
)
plt.close()


# --------------------------------------------------
# 11. DEFAULT RATE BY LOAN GRADE
# --------------------------------------------------

grade_default = (
    df.groupby("loan_grade")["loan_status"]
    .mean()
    .mul(100)
    .sort_index()
)

print("\n========== DEFAULT RATE BY LOAN GRADE ==========\n")
print(grade_default.round(2))

plt.figure(figsize=(8, 5))

sns.barplot(
    x=grade_default.index,
    y=grade_default.values
)

plt.title("Default Rate by Loan Grade")
plt.xlabel("Loan Grade")
plt.ylabel("Default Rate (%)")

plt.tight_layout()
plt.savefig(
    f"{FIGURE_DIR}/07_default_rate_by_grade.png",
    dpi=300
)
plt.close()


# --------------------------------------------------
# 12. DEFAULT RATE BY HOME OWNERSHIP
# --------------------------------------------------

ownership_default = (
    df.groupby("person_home_ownership")["loan_status"]
    .mean()
    .mul(100)
    .sort_values(ascending=False)
)

print("\n========== DEFAULT RATE BY HOME OWNERSHIP ==========\n")
print(ownership_default.round(2))

plt.figure(figsize=(8, 5))

sns.barplot(
    x=ownership_default.index,
    y=ownership_default.values
)

plt.title("Default Rate by Home Ownership")
plt.xlabel("Home Ownership")
plt.ylabel("Default Rate (%)")

plt.tight_layout()
plt.savefig(
    f"{FIGURE_DIR}/08_default_rate_by_home_ownership.png",
    dpi=300
)
plt.close()


# --------------------------------------------------
# 13. CORRELATION HEATMAP
# --------------------------------------------------

numeric_df = df.select_dtypes(include=np.number)

correlation = numeric_df.corr()

plt.figure(figsize=(11, 8))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)

plt.title("Numerical Feature Correlation Heatmap")

plt.tight_layout()
plt.savefig(
    f"{FIGURE_DIR}/09_correlation_heatmap.png",
    dpi=300
)
plt.close()


# --------------------------------------------------
# 14. FINAL SUMMARY
# --------------------------------------------------

print("\n========== EDA COMPLETED ==========\n")

print("Total records:", len(df))
print("Total columns:", len(df.columns))
print("Duplicate records:", duplicate_count)

print("\nCharts saved in:", FIGURE_DIR)

print("\nGenerated chart files:")

for file in sorted(os.listdir(FIGURE_DIR)):
    if file.endswith(".png"):
        print(file)

print("\nEDA script executed successfully!")

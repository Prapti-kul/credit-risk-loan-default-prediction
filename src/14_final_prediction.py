
import pandas as pd
import joblib

print("\n========== LOAN DEFAULT PREDICTION SYSTEM ==========")

# --------------------------------------------------
# 1. Load final model and preprocessing pipeline
# --------------------------------------------------

model = joblib.load(
    "models/random_forest_without_grade.joblib"
)

preprocessor = joblib.load(
    "models/preprocessor_without_grade.joblib"
)

print("\nModel and preprocessing pipeline loaded successfully!")

# --------------------------------------------------
# 2. Collect applicant information
# --------------------------------------------------

print("\nEnter Applicant Details")

person_age = float(input("Applicant age: "))
person_income = float(input("Annual income (dataset units): "))
person_home_ownership = input(
    "Home ownership (RENT / OWN / MORTGAGE / OTHER): "
).upper()

person_emp_length = float(
    input("Employment length in years: ")
)

loan_intent = input(
    "Loan intent (PERSONAL / EDUCATION / MEDICAL / VENTURE / HOMEIMPROVEMENT / DEBTCONSOLIDATION): "
).upper()

loan_amnt = float(input("Loan amount (dataset units): "))
loan_int_rate = float(input("Loan interest rate: "))

loan_percent_income = float(
    input("Loan percent income (example: 0.25): ")
)

cb_person_default_on_file = input(
    "Previous default on file (Y / N): "
).upper()

cb_person_cred_hist_length = float(
    input("Credit history length in years: ")
)

# --------------------------------------------------
# 3. Create applicant DataFrame
# --------------------------------------------------

applicant = pd.DataFrame([{
    "person_age": person_age,
    "person_income": person_income,
    "person_home_ownership": person_home_ownership,
    "person_emp_length": person_emp_length,
    "loan_intent": loan_intent,
    "loan_amnt": loan_amnt,
    "loan_int_rate": loan_int_rate,
    "loan_percent_income": loan_percent_income,
    "cb_person_default_on_file": cb_person_default_on_file,
    "cb_person_cred_hist_length": cb_person_cred_hist_length
}])

# --------------------------------------------------
# 4. Transform applicant data
# --------------------------------------------------

applicant_processed = preprocessor.transform(applicant)

# --------------------------------------------------
# 5. Predict default probability
# --------------------------------------------------

default_probability = model.predict_proba(
    applicant_processed
)[0][1]

# --------------------------------------------------
# 6. Classification using threshold 0.50
# --------------------------------------------------

threshold = 0.50

if default_probability >= threshold:
    prediction = "DEFAULT"
else:
    prediction = "NO DEFAULT"

# --------------------------------------------------
# 7. Assign demonstration risk category
# --------------------------------------------------

if default_probability < 0.30:
    risk_category = "LOW RISK"

elif default_probability < 0.60:
    risk_category = "MEDIUM RISK"

else:
    risk_category = "HIGH RISK"

# --------------------------------------------------
# 8. Display results
# --------------------------------------------------

print("\n========== PREDICTION RESULT ==========")

print(
    f"Default Probability: {default_probability:.2%}"
)

print(
    f"Predicted Outcome: {prediction}"
)

print(
    f"Risk Category: {risk_category}"
)

print(
    f"Classification Threshold: {threshold:.2f}"
)

print("\n========== PREDICTION COMPLETED ==========")

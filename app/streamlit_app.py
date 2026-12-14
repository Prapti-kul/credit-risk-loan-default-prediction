
import streamlit as st
import pandas as pd
import joblib

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Credit Risk Prediction",
    page_icon="🏦",
    layout="wide"
)

st.title("🏦 Credit Risk Analytics")
st.subheader("Loan Default Prediction System")

st.write(
    "Enter applicant information to estimate the probability "
    "of loan default."
)

# --------------------------------------------------
# LOAD MODEL AND PREPROCESSOR
# --------------------------------------------------

@st.cache_resource
def load_artifacts():
    model = joblib.load(
        "models/random_forest_without_grade.joblib"
    )

    preprocessor = joblib.load(
        "models/preprocessor_without_grade.joblib"
    )

    return model, preprocessor


try:
    model, preprocessor = load_artifacts()
    st.success("Prediction model loaded successfully.")

except Exception as error:
    st.error(f"Could not load model files: {error}")
    st.stop()

# --------------------------------------------------
# APPLICANT INPUT FORM
# --------------------------------------------------

st.header("Applicant Information")

with st.form("applicant_form"):

    col1, col2 = st.columns(2)

    with col1:
        person_age = st.number_input(
            "Applicant Age",
            min_value=18,
            max_value=100,
            value=25
        )

        person_income = st.number_input(
            "Annual Income (dataset units)",
            min_value=0.0,
            value=60000.0
        )

        person_home_ownership = st.selectbox(
            "Home Ownership",
            ["RENT", "OWN", "MORTGAGE", "OTHER"]
        )

        person_emp_length = st.number_input(
            "Employment Length (years)",
            min_value=0.0,
            value=2.0
        )

        loan_intent = st.selectbox(
            "Loan Purpose",
            [
                "PERSONAL",
                "EDUCATION",
                "MEDICAL",
                "VENTURE",
                "HOMEIMPROVEMENT",
                "DEBTCONSOLIDATION"
            ]
        )

    with col2:
        loan_amnt = st.number_input(
            "Loan Amount (dataset units)",
            min_value=0.0,
            value=12000.0
        )

        loan_int_rate = st.number_input(
            "Interest Rate (%)",
            min_value=0.0,
            max_value=100.0,
            value=11.0
        )

        loan_percent_income = st.number_input(
            "Loan-to-Income Ratio",
            min_value=0.0,
            max_value=1.0,
            value=0.20,
            step=0.01
        )

        cb_person_default_on_file = st.selectbox(
            "Previous Default on File",
            ["N", "Y"]
        )

        cb_person_cred_hist_length = st.number_input(
            "Credit History Length (years)",
            min_value=0.0,
            value=3.0
        )

    submitted = st.form_submit_button(
        "Predict Loan Default",
        use_container_width=True
    )

# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

if submitted:

    if person_emp_length > person_age:
        st.error(
            "Employment length cannot exceed applicant age."
        )
        st.stop()

    if cb_person_cred_hist_length > person_age:
        st.error(
            "Credit history length cannot exceed applicant age."
        )
        st.stop()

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

    try:
        processed_data = preprocessor.transform(applicant)

        probability = model.predict_proba(
            processed_data
        )[0][1]

        threshold = 0.50

        if probability >= threshold:
            prediction = "DEFAULT"
        else:
            prediction = "NO DEFAULT"

        if probability < 0.30:
            risk = "LOW RISK"
        elif probability < 0.60:
            risk = "MEDIUM RISK"
        else:
            risk = "HIGH RISK"

        st.divider()
        st.header("Prediction Results")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Default Probability",
            f"{probability:.2%}"
        )

        col2.metric(
            "Predicted Outcome",
            prediction
        )

        col3.metric(
            "Risk Category",
            risk
        )

        st.progress(float(probability))

        if prediction == "DEFAULT":
            st.warning(
                "The model predicts a higher likelihood of default."
            )
        else:
            st.success(
                "The model predicts a lower likelihood of default."
            )

        st.caption(
            "Classification threshold: 50%. "
            "Risk bands are illustrative and are not validated "
            "lending policy thresholds."
        )

    except Exception as error:
        st.error(f"Prediction failed: {error}")

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Educational Credit Risk Analytics Project | "
    "Built using Python, Scikit-learn and Streamlit"
)

st.caption(
    "This model is trained on a public Kaggle dataset, "
    "not actual Bajaj Finance customer data. "
    "Predictions must not be used as real lending decisions."
)

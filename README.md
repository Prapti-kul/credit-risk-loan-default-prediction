# Credit Risk Analytics & Loan Default Prediction System

## 1. Project Overview

An end-to-end Credit Risk Analytics and Loan Default Prediction System built using Python, SQL, Machine Learning, SHAP and Streamlit.

The project analyzes historical loan applicant information, identifies patterns associated with loan defaults, compares machine learning models, explains predictions and provides an interactive prediction application.

**Project context:** Financial services and credit risk analytics portfolio project relevant to Data Scientist / Associate Data Scientist roles, including Bajaj Finance and Bajaj Finserv.

**Dataset:** Public Kaggle Credit Risk Dataset. This project does not use actual Bajaj Finance customer data.

## 2. Business Problem

Financial institutions need to evaluate credit risk when assessing loan applications.

This project explores how historical applicant and loan information can help:

- Identify applicants with a higher likelihood of default.
- Understand factors associated with loan repayment risk.
- Compare machine learning classification models.
- Explain model predictions using SHAP.
- Explore classification threshold trade-offs.
- Demonstrate an interactive loan default prediction application.

## 3. Dataset Information

- Total original records: 32,581
- Original features: 12
- Target variable: `loan_status`

Target definition:

- `0` = No Default
- `1` = Default

### Features

- `person_age`
- `person_income`
- `person_home_ownership`
- `person_emp_length`
- `loan_intent`
- `loan_grade`
- `loan_amnt`
- `loan_int_rate`
- `loan_status`
- `loan_percent_income`
- `cb_person_default_on_file`
- `cb_person_cred_hist_length`

Data cleaning includes missing-value handling, duplicate analysis and checks for implausible values.

## 4. Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Analysis | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Database | MySQL |
| Machine Learning | Scikit-learn |
| Explainability | SHAP |
| Web Application | Streamlit |
| Model Persistence | Joblib |
| Development | VS Code, Git, GitHub |

## 5. Project Workflow

1. Exploratory Data Analysis.
2. MySQL database creation and data import.
3. SQL-based credit risk analysis.
4. Data quality audit and cleaning.
5. Stratified train-test splitting.
6. Missing-value imputation and categorical encoding.
7. Logistic Regression model development.
8. Random Forest model development.
9. Feature importance analysis.
10. Loan-grade sensitivity experiment.
11. Classification threshold analysis.
12. Final holdout evaluation.
13. SHAP explainability analysis.
14. Model evaluation visualizations.
15. Final prediction system.
16. Streamlit application.
17. Interest-rate sensitivity experiment.

## 6. Model Performance

The final holdout test set contains 6,484 records.

### Model comparison

| Metric | Logistic Regression | Random Forest with Grade | Random Forest without Grade |
|---|---:|---:|---:|
| Accuracy | 81.46% | 91.96% | 90.36% |
| Precision | 55.48% | 85.51% | 80.02% |
| Recall | 77.08% | 76.16% | 74.54% |
| F1 Score | 64.52% | 80.57% | 77.18% |
| ROC-AUC | 0.8696 | 0.9276 | 0.9209 |
| Average Precision | 0.7187 | 0.8791 | 0.8620 |

### Selected model

Random Forest without Loan Grade is retained as the provisional final model.

Reasons:

- ROC-AUC of 0.9209 on the holdout test set.
- Does not depend on the loan-grade feature.
- Provides a useful balance between precision and recall.
- Can be integrated into the prediction application.

Removing loan grade reduces predictive performance slightly. This experiment alone does not establish that loan grade causes data leakage.

## 7. Classification Threshold Analysis

Two classification thresholds were evaluated on the final model.

| Metric | Threshold 0.50 | Threshold 0.55 |
|---|---:|---:|
| Accuracy | 90.36% | 91.19% |
| Precision | 80.02% | 85.44% |
| Recall | 74.54% | 72.00% |
| F1 Score | 77.18% | 78.15% |
| False Positives | 264 | 174 |
| False Negatives | 361 | 397 |

A threshold of 0.55 improves precision and reduces false positives, but also misses more actual defaulters.

The current demonstration application uses a threshold of 0.50. A real lending threshold would require business cost analysis and risk-policy approval.

## 8. SHAP Explainability

SHAP (SHapley Additive exPlanations) was used to investigate the influence of features on model predictions.

Top features by mean absolute SHAP value included:

1. Loan interest rate.
2. Loan-to-income ratio.
3. Annual income.
4. Home ownership: RENT.
5. Loan intent: VENTURE.

SHAP explains model behaviour, but feature importance does not establish causation.

## 9. Interest-Rate Sensitivity Experiment

An additional experiment compared two Random Forest models using the same internal validation split from the training dataset.

- Model A: Includes `loan_int_rate`.
- Model B: Excludes `loan_int_rate`.

| Metric | With Interest Rate | Without Interest Rate |
|---|---:|---:|
| Accuracy | 89.45% | 85.98% |
| Precision | 76.14% | 67.62% |
| Recall | 75.40% | 68.87% |
| F1 Score | 75.76% | 68.24% |
| ROC-AUC | 0.9223 | 0.8772 |
| Average Precision | 0.8589 | 0.7900 |

The experiment suggests that interest rate contains useful predictive information in this dataset.

However, its availability at the actual loan decision stage must be verified before using it in a pre-approval prediction system.

**Note:** These are internal validation results, not final holdout test results. They should not be directly compared with the holdout metrics in Section 6 as if they came from the same evaluation set.

## 10. Streamlit Application

The project includes an interactive Streamlit application.

Users can enter applicant information and obtain:

- Predicted default probability.
- Predicted outcome.
- Demonstration risk category.

The application uses the saved Random Forest model and preprocessing pipeline.

## 11. Project Structure

```text
Loan_Default_Prediction_final/
|
|-- data/
|   |-- raw/
|   |-- processed/
|
|-- sql/
|   |-- create_database.sql
|   |-- import_data.sql
|   |-- analysis_queries.sql
|
|-- src/
|   |-- 01_eda.py
|   |-- 02_sql_connection.py
|   |-- 03_preprocessing.py
|   |-- 03_import_to_mysql.py
|   |-- 04_train_test_split.py
|   |-- 05_preprocessing_pipeline.py
|   |-- 06_logistic_regression.py
|   |-- 07_random_forest.py
|   |-- 08_feature_importance.py
|   |-- 09_model_without_loan_grade.py
|   |-- 09_data_quality_audit.py
|   |-- 10_threshold_analysis.py
|   |-- 11_final_holdout_evaluation.py
|   |-- 12_shap_analysis.py
|   |-- 13_model_evaluation_visualizations.py
|   |-- 14_final_prediction.py
|   |-- 15_interest_rate_sensitivity.py
|
|-- models/
|-- reports/
|   |-- figures/
|-- app/
|   |-- streamlit_app.py
|
|-- requirements.txt
|-- README.md
|-- .gitignore
```

## 12. Installation and Execution

### Step 1: Clone the repository

```bash
git clone https://github.com/Prapti-kul/credit-risk-loan-default-prediction.git
cd credit-risk-loan-default-prediction
```

### Step 2: Create a virtual environment

```bash
python -m venv .venv
```

### Step 3: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Prepare the dataset

Download the public Kaggle Credit Risk Dataset and place the CSV file at:

```text
data/raw/credit_risk_dataset.csv
```

### Step 5: Prepare the model artifacts

The trained model and preprocessing files are excluded from GitHub.

Run the required training and preprocessing scripts to regenerate them. The Streamlit application requires:

```text
models/random_forest_without_grade.joblib
models/preprocessor_without_grade.joblib
```

### Step 6: Run the Streamlit application

```bash
streamlit run app/streamlit_app.py
```

## 13. Key Learning Outcomes

- Exploratory data analysis and data quality auditing.
- SQL database integration and analytical queries.
- Data preprocessing and feature engineering.
- Logistic Regression and Random Forest.
- Classification metrics and threshold selection.
- Feature sensitivity analysis.
- SHAP-based model explainability.
- Model persistence and prediction pipelines.
- Streamlit application development.
- Git and GitHub version control.

## 14. Limitations and Future Improvements

- Verify feature availability at the actual loan decision stage, particularly interest rate.
- Perform probability calibration and deeper validation.
- Evaluate fairness and potential bias across applicant groups.
- Develop business-cost-based threshold selection.
- Add automated input validation and monitoring.
- Evaluate on representative, appropriately governed lending data before real-world use.

## 15. Disclaimer

This is an educational portfolio project built using a public Kaggle dataset. It is not an official Bajaj Finance project and does not use actual Bajaj Finance customer information.

Predictions and risk categories are illustrative and must not be used to approve or reject real loan applications.
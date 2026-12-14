# Credit Risk Analytics & Loan Default Prediction System

## 1. Project Overview

This project develops an end-to-end Credit Risk Analytics and Loan Default Prediction System using Python, SQL, Machine Learning and Streamlit.

The objective is to analyze loan applicant information, identify patterns associated with loan defaults, train machine learning models, explain model predictions and build an interactive application for estimating default probability.

**Project context:** Designed as a learning and portfolio project relevant to Data Scientist / Associate Data Scientist roles in financial services, including Bajaj Finance and Bajaj Finserv.

**Dataset:** Public Kaggle Credit Risk Dataset. This project does not use actual Bajaj Finance customer data.

## 2. Business Problem

Financial institutions need to assess credit risk when evaluating loan applications.

This project explores how historical applicant and loan information can be used to:

- Identify applicants with a higher likelihood of default.
- Understand factors associated with loan repayment risk.
- Compare different machine learning classification models.
- Explain model predictions using SHAP.
- Demonstrate a reusable loan default prediction application.

## 3. Dataset Information

The dataset contains 32,581 loan records and 12 original columns.

The target variable is `loan_status`:

- `0` = No Default
- `1` = Default

### Dataset features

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

The dataset contains missing values and duplicate records, which are handled during data cleaning.

## 4. Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Analysis | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Database | MySQL |
| Machine Learning | Scikit-learn |
| Model Explainability | SHAP |
| Web Application | Streamlit |
| Model Persistence | Joblib |
| Development Environment | VS Code |

## 5. Project Workflow

1. Data understanding and exploratory data analysis.
2. MySQL database creation and CSV data import.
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
13. SHAP model explainability.
14. Model evaluation visualizations.
15. Final prediction system development.
16. Streamlit application development.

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

- It achieves a ROC-AUC of 0.9209.
- It avoids relying on the loan-grade feature.
- It provides a useful balance of precision and recall.
- It can be integrated into the prediction application.

Removing loan grade reduces performance slightly. This is a feature sensitivity experiment, not proof that the original feature caused data leakage.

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

A threshold of 0.55 improves precision and reduces false positives, but it also misses more actual defaulters.

The 0.50 threshold is used in the current demonstration application. A real lending threshold would require business cost analysis and risk-policy approval.

## 8. Model Explainability

SHAP (SHapley Additive exPlanations) was used to understand the influence of model features.

The top features by mean absolute SHAP value were:

1. Loan interest rate
2. Loan-to-income ratio
3. Annual income
4. Home ownership: RENT
5. Loan intent: VENTURE

SHAP helps explain model behaviour, but feature importance does not establish causation.

## 9. Streamlit Application

The project includes an interactive web application.

Users can enter applicant information and obtain:

- Predicted default probability.
- Predicted outcome.
- Demonstration risk category.

The application uses the saved Random Forest model and preprocessing pipeline.

## 10. Project Structure

```text
Loan_Default_Prediction_final/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── sql/
│   ├── create_database.sql
│   ├── import_data.sql
│   └── analysis_queries.sql
│
├── src/
│   ├── 01_eda.py
│   ├── 02_sql_connection.py
│   ├── 03_preprocessing.py
│   ├── 03_import_to_mysql.py
│   ├── 04_train_test_split.py
│   ├── 05_preprocessing_pipeline.py
│   ├── 06_logistic_regression.py
│   ├── 07_random_forest.py
│   ├── 08_feature_importance.py
│   ├── 09_model_without_loan_grade.py
│   ├── 09_data_quality_audit.py
│   ├── 10_threshold_analysis.py
│   ├── 11_final_holdout_evaluation.py
│   ├── 12_shap_analysis.py
│   ├── 13_model_evaluation_visualizations.py
│   └── 14_final_prediction.py
│
├── models/
│
├── reports/
│   ├── figures/
│   └── model_comparison.csv
│
├── app/
│   └── streamlit_app.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

## 11. Installation and Execution

### Step 1: Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Loan_Default_Prediction_final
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

Place the downloaded Kaggle dataset at:

```text
data/raw/credit_risk_dataset.csv
```

### Step 5: Run the Streamlit application

```bash
streamlit run app/streamlit_app.py
```

The trained model and preprocessing files must also be available in the `models/` directory.

## 12. Key Learning Outcomes

- Practical SQL database integration.
- Exploratory data analysis and data quality checks.
- Handling missing values and duplicate records.
- Machine learning classification.
- Model comparison and evaluation.
- Classification threshold trade-offs.
- Feature importance and SHAP explainability.
- Saving and reusing trained ML models.
- Building an interactive Streamlit application.

## 13. Limitations and Future Improvements

- Validate feature availability at the actual loan decision stage, especially interest rate.
- Perform probability calibration and deeper validation.
- Evaluate fairness and potential bias across applicant groups.
- Develop business-cost-based threshold selection.
- Add automated input validation and monitoring.
- Evaluate the model on representative, appropriately governed lending data before any real-world use.

## 14. Disclaimer

This is an educational portfolio project built using a public Kaggle dataset. It is not an official Bajaj Finance project and does not use actual Bajaj Finance customer information.

The predictions and risk categories are illustrative and must not be used to approve or reject real loan applications.

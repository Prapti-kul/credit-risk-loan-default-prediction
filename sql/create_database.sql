
-- ==================================================
-- CREDIT RISK ANALYTICS PROJECT
-- Database Creation
-- ==================================================

CREATE DATABASE IF NOT EXISTS credit_risk_db;

USE credit_risk_db;

-- ==================================================
-- Create raw loan application table
-- ==================================================

CREATE TABLE IF NOT EXISTS loan_applications_raw (

    person_age INT,

    person_income BIGINT,

    person_home_ownership VARCHAR(30),

    person_emp_length DECIMAL(6,2),

    loan_intent VARCHAR(50),

    loan_grade VARCHAR(5),

    loan_amnt BIGINT,

    loan_int_rate DECIMAL(7,4),

    loan_status TINYINT,

    loan_percent_income DECIMAL(8,4),

    cb_person_default_on_file CHAR(1),

    cb_person_cred_hist_length INT

);

-- ==================================================
-- Verify database and table
-- ==================================================

SELECT DATABASE();

SHOW TABLES;

DESCRIBE loan_applications_raw;
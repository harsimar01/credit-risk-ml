# Credit Risk Prediction using Machine Learning

## Overview

This project builds an end-to-end machine learning pipeline to predict
loan default risk using structured financial data. The goal is to help
financial institutions identify high-risk borrowers and make data-driven
lending decisions.

## Problem Statement

Loan default prediction is a critical task in banking and financial
services. Accurately identifying high-risk borrowers helps: - Reduce
financial losses\
- Improve credit risk management\
- Optimize lending strategies

## Approach

### Data Preprocessing

-   Removed unrealistic values (e.g., age \> 80, employment length \>
    60)
-   Handled missing values
-   Encoded categorical variables using Label Encoding
-   Ensured all features were numeric for model compatibility

### Model Development

Trained and compared three models: - Logistic Regression (baseline,
interpretable) - Random Forest (non-linear model) - XGBoost (advanced
boosting model)

### Evaluation Metric

-   Used ROC-AUC instead of accuracy due to class imbalance
-   Focused on ranking ability for default risk

## Results

  Model                 ROC-AUC
  --------------------- ---------
  Logistic Regression   0.847
  Random Forest         0.906
  XGBoost               0.945

XGBoost achieved the best performance, effectively capturing complex
non-linear relationships in financial data.

## Key Insights

-   Loan grade is the most significant predictor of default risk\
-   Loan-to-income ratio strongly impacts repayment ability\
-   Home ownership status indicates financial stability\
-   Tree-based models outperform linear models for this problem

## Business Impact

This model can be used to: - Predict probability of loan default\
- Assist in loan approval decisions\
- Enable risk-based pricing\
- Improve portfolio risk management

## Tech Stack

-   Python\
-   Pandas, NumPy\
-   Scikit-learn\
-   XGBoost\
-   Matplotlib

## Project Structure

credit-risk-ml/ ├── data/ ├── notebook/ ├── src/ ├── requirements.txt
├── README.md

## How to Run

pip install -r requirements.txt python src/train.py

## Future Improvements

-   Apply advanced imbalance handling techniques\
-   Perform hyperparameter tuning\
-   Evaluate model without potential leakage features\
-   Deploy as a web application

## Author

Harsimar Singh
